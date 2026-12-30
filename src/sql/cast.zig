//! Conversion of SQL values between types, and to and from text, with the rules of PostgreSQL.
//!
//! A value that the type cannot hold is an error. It never turns into NULL or another value.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const array_part = @import("array_part.zig");
const ast = @import("ast.zig");
const catalog = @import("catalog.zig");
const composite_mod = @import("composite.zig");
const Enumeration = @import("enumeration.zig").Enumeration;
const Label = @import("enumeration.zig").Label;
const halfToEven = @import("arithmetic.zig").halfToEven;
const infinity = @import("infinity.zig");
const interrupt = @import("interrupt.zig");
const json = @import("json.zig");
const cast_failure = @import("cast_failure.zig");
const json_path = @import("json_path.zig");
const network_mod = @import("network.zig");
const Network = network_mod.Network;
const numeric_mod = @import("numeric.zig");
const Numeric = numeric_mod.Numeric;
const Place = @import("hidden_column.zig").Place;
const range_mod = @import("range.zig");
const reason = @import("reason.zig");
const record_mod = @import("record.zig");
const search_query = @import("search_query.zig");
const search_vector = @import("search_vector.zig");
const time_zone = @import("time_zone.zig");
const Value = @import("executor.zig").Value;

pub const ColumnType = catalog.ColumnType;
const ObjectType = catalog.ObjectType;
const TypeModifier = catalog.TypeModifier;

pub const Error = error{
    OutOfMemory,
    /// The text does not stand for a value of the type.
    InvalidValue,
    /// The text is no `tsvector` or `tsquery`.
    InvalidSearchText,
    /// The value has too many digits or characters for the type.
    ValueOutOfRange,
    /// There is no conversion between the two types.
    TypeError,
};

/// Why a value changes its type.
pub const Context = enum {
    /// `CAST(value AS type)`. Allows all conversions.
    explicit,
    /// The value goes into a column. Some conversions need a CAST, and text can be too long.
    assignment,
};

pub const Target = struct {
    column_type: ColumnType,
    modifier: TypeModifier = .{},

    pub fn fromAst(data_type: ast.DataType, modifier: ast.TypeModifier) Target {
        return .{
            .column_type = catalog.columnTypeFromAst(data_type),
            .modifier = .fromAst(data_type, modifier),
        };
    }

    /// The type of the values of a domain. Another type stays as it is.
    pub fn withoutDomain(target: Target) Target {
        var result = target;
        result.modifier.domain = null;
        return result;
    }

    /// The type for a CAST that only changes the type of a value. Null if there is none.
    pub fn toAst(target: Target) ?ast.TypeName {
        if (target.column_type == .untyped and target.modifier.precision > 0) {
            // `anyelement` or its like.
            const precision = target.modifier.precision;
            return .{ .data_type = .type_polymorphic, .modifier = .{ .precision = precision } };
        }
        return .{
            .data_type = dataType(target.column_type, target.modifier) orelse return null,
            .modifier = .{
                .element = dataType(target.modifier.element, target.modifier),
                .length = target.modifier.length,
                .precision = if (target.saysAll()) 0 else target.modifier.precision,
                .scale = target.modifier.scale,
                .enumeration = target.modifier.enumeration,
                .composite = target.modifier.composite,
            },
        };
    }

    /// Whether the name of the type in a statement stands for the precision.
    fn saysAll(target: Target) bool {
        const has_number = target.objectType() != null or target.rangeKind() != null;
        return target.hasNamedPrecision() and !has_number;
    }

    /// The type of the elements of an array.
    pub fn element(array: Target) Target {
        var modifier = array.modifier;
        modifier.element = .untyped;
        modifier.domain = null;
        return .{ .column_type = array.modifier.element, .modifier = modifier };
    }

    /// The type of an array of values of this one.
    pub fn arrayOf(target: Target) Target {
        var modifier = target.modifier;
        modifier.element = target.column_type;
        modifier.domain = null;
        return .{ .column_type = .array, .modifier = modifier };
    }

    /// Whether both are types that CREATE TYPE has made, and not the same.
    pub fn isOtherEnum(a: Target, b: Target) bool {
        const left = a.modifier.enumeration orelse return false;
        const right = b.modifier.enumeration orelse return false;
        return !std.mem.eql(u8, left.name, right.name);
    }

    /// As `isOtherEnum`, also for the types of rows. These can be compared all the same.
    pub fn isOtherOwn(a: Target, b: Target) bool {
        if (a.rangeKind()) |kind| if (b.rangeKind()) |other| return kind != other;
        const left = a.modifier.composite orelse return a.isOtherEnum(b);
        const right = b.modifier.composite orelse return false;
        return !std.mem.eql(u8, left.name, right.name);
    }

    /// Whether it is an INTEGER or an array of them.
    pub fn hasIntegers(target: Target) bool {
        return target.column_type == .integer or target.modifier.element == .integer;
    }

    /// Whether the precision is no limit, but says which type it is, or its elements are.
    pub fn hasNamedPrecision(target: Target) bool {
        const inner = target.innerType();
        return inner == .integer or inner == .text or inner == .real or
            inner == .range or inner == .multirange;
    }

    fn innerType(target: Target) ColumnType {
        return if (target.column_type == .array) target.modifier.element else target.column_type;
    }

    /// The kind of a range, of a multirange or of the elements of an array of them.
    pub fn rangeKind(target: Target) ?range_mod.Kind {
        const inner = target.innerType();
        if (inner != .range and inner != .multirange) return null;
        return .of(target.modifier.precision);
    }

    /// Whether it is a CHAR or an array of them. These have no spaces at the end here, and get
    /// those that PostgreSQL has when a client reads them.
    pub fn hasCharacters(target: Target) bool {
        return (target.column_type == .text or target.modifier.element == .text) and
            target.modifier.precision == TypeModifier.character;
    }

    /// Whether it is a CITEXT or an array of them.
    pub fn isCaseless(target: Target) bool {
        return target.column_type == .citext or
            (target.column_type == .array and target.modifier.element == .citext);
    }

    /// If it is one of these, or an array of them.
    pub fn objectType(target: Target) ?ObjectType {
        const inner = if (target.column_type == .array) target.element() else target;
        return .of(inner.column_type, inner.modifier);
    }

    /// Whether it is an `int2vector` or an `oidvector`.
    pub fn isVector(target: Target) bool {
        return target.column_type == .array and target.modifier.element == .integer and
            target.modifier.scale == TypeModifier.vector;
    }

    /// Whether it is an array whose first element has the number 0.
    pub fn beginsAtZero(target: Target) bool {
        return target.isVector() or target.column_type == .array and
            target.modifier.element == .integer and
            target.modifier.scale == TypeModifier.from_zero;
    }

    /// Whether it is a text of some kind, or an array of them.
    pub fn isText(target: Target) bool {
        const inner = if (target.column_type == .array) target.element() else target;
        return inner.column_type == .text or inner.column_type == .citext;
    }

    pub fn isName(target: Target) bool {
        return target.column_type == .text and target.modifier.precision == TypeModifier.name;
    }

    fn dataType(column_type: ColumnType, modifier: TypeModifier) ?ast.DataType {
        return switch (column_type) {
            .untyped => null,
            .record => if (modifier.composite != null) .type_composite else null,
            .integer => switch (modifier.precision) {
                0 => .type_bigint,
                2 => .type_smallint,
                4 => .type_integer,
                else => .type_object,
            },
            .text => switch (modifier.precision) {
                0 => .type_text,
                TypeModifier.varchar => .type_varchar,
                TypeModifier.character => .type_char,
                TypeModifier.name => .type_name,
                TypeModifier.code => .type_code,
                TypeModifier.place => .type_text,
                TypeModifier.cursor => .type_refcursor,
                else => unreachable,
            },
            .real => if (modifier.precision == TypeModifier.real) .type_real else .type_double,
            inline else => |tag| @field(ast.DataType, "type_" ++ @tagName(tag)),
        };
    }

    /// The type of a value, for a text that is compared with it. A label does not say which enum
    /// it is one of.
    pub fn ofValue(value: Value) Target {
        if (value != .array) return .{ .column_type = typeOf(value) };
        const element_type = elementTypeOf(value.array);
        return .{ .column_type = .array, .modifier = .{ .element = element_type } };
    }

    /// The type of the elements that are no lists of more elements.
    fn elementTypeOf(elements: []const Value) ColumnType {
        return for (elements) |found| {
            const own = if (found == .array) elementTypeOf(found.array) else typeOf(found);
            if (own != .untyped) break own;
        } else .untyped;
    }

    pub fn ofColumn(column: *const catalog.ColumnInfo) Target {
        return .{ .column_type = column.column_type, .modifier = column.modifier };
    }
};

/// The value as a value of the type. The caller owns the result. If there is none, the statement
/// says why.
pub fn cast(gpa: Allocator, value: Value, target: Target, context: Context) Error!Value {
    const reasons = reason.total();
    return convert(gpa, value, target, context) catch |err| {
        const is_told = reason.total() != reasons;
        return if (is_told) err else cast_failure.tell(value, target, err);
    };
}

/// As `cast`, for a try that can fail.
pub fn convert(gpa: Allocator, value: Value, target: Target, context: Context) Error!Value {
    if (value == .null_value) return .null_value;
    // From here on, a CITEXT is a text as any other one.
    if (value == .citext) return convert(gpa, .{ .text = value.citext }, target, context);
    if (value == .jsonb and context == .explicit) {
        if (try scalarOfJsonb(gpa, value.jsonb, target)) |scalar| return scalar;
    }
    if (target.column_type == .time and infinity.isValue(value)) return .null_value;
    return switch (target.column_type) {
        .untyped => try value.dupe(gpa),
        .integer => .{ .integer = try toNumber(value, target, context) },
        .real => .{ .real = try toReal(value) },
        .text => .{ .text = try toText(gpa, value, target.modifier, context) },
        .citext => .{ .citext = try toText(gpa, value, .{}, context) },
        .blob => .{ .blob = try toBlob(gpa, value) },
        .boolean => .{ .boolean = try toBoolean(value, context) },
        .date => .{ .date = try toDate(value) },
        .time => .{ .time = @intCast(roundedMicros(try toTime(value), target.modifier)) },
        .timestamp => .{ .timestamp = try roundedMoment(try toTimestamp(value), target.modifier) },
        .timestamptz => .{
            .timestamptz = try roundedMoment(try toInstant(value), target.modifier),
        },
        .interval => .{ .interval = try toInterval(value, target.modifier) },
        .numeric => .{ .numeric = try toNumeric(gpa, value, target.modifier) },
        .uuid => .{ .uuid = switch (value) {
            .uuid => |bytes| bytes,
            .text => |text| try parseUuid(text),
            else => return Error.TypeError,
        } },
        .range => .{
            .range = try range_mod.convert(gpa, value, target.rangeKind() orelse
                return Error.TypeError),
        },
        .multirange => .{
            .multirange = try range_mod.convertAll(gpa, value, target.rangeKind() orelse
                return Error.TypeError),
        },
        .inet => .{ .inet = switch (value) {
            .inet, .cidr => |network| network,
            .text => |text| Network.parseInet(text) catch return Error.InvalidValue,
            else => return Error.TypeError,
        } },
        .cidr => .{ .cidr = switch (value) {
            .inet, .cidr => |network| network.masked(),
            .text => |text| Network.parseCidr(text) catch |err| return refuseCidr(text, err),
            else => return Error.TypeError,
        } },
        .array => .{ .array = try toArray(gpa, value, target.element(), context) },
        .@"enum" => .{ .@"enum" = try toLabel(gpa, value, target.modifier.enumeration) },
        .record => if (target.modifier.composite) |composite|
            .{ .record = try composite_mod.convert(gpa, value, composite, context) }
        else if (value == .record) try value.dupe(gpa) else return Error.TypeError,
        .json => .{ .json = try toJson(gpa, value, context) },
        .jsonpath => .{ .jsonpath = switch (value) {
            .text => |text| try json_path.normalized(gpa, text),
            .jsonpath => |text| try gpa.dupe(u8, text),
            else => return Error.TypeError,
        } },
        .jsonb => .{ .jsonb = try toJsonb(gpa, value, context) },
        .tsvector => .{ .tsvector = try toVector(gpa, value) },
        .tsquery => .{ .tsquery = try toQuery(gpa, value) },
    };
}

/// Whether PostgreSQL makes values of one type into those of another without a CAST, when a column
/// takes them. Text goes nowhere, and everything goes into text.
pub fn isAssignable(from: Target, to: Target) bool {
    const old = from.column_type;
    if (old == .untyped or to.column_type == .untyped) return true;
    if (old == .array and to.column_type == .array) {
        return isAssignable(from.element(), to.element());
    }
    if (old == to.column_type) return !from.isOtherOwn(to);
    return switch (to.column_type) {
        .text, .citext => true,
        .integer, .real, .numeric => old == .integer or old == .real or old == .numeric,
        .date => old == .timestamp or old == .timestamptz,
        .timestamp => old == .date or old == .timestamptz,
        .timestamptz => old == .date or old == .timestamp,
        .time => old == .timestamp or old == .timestamptz or old == .interval,
        .interval => old == .time,
        .inet, .cidr => old == .inet or old == .cidr,
        .json => old == .jsonb,
        .jsonb => old == .json,
        else => false,
    };
}

/// Whether each value of one type is as it is one of the other type too.
pub fn keepsAll(old: Target, new: Target) bool {
    if (old.column_type != new.column_type) return false;
    if (new.modifier.domain) |domain| {
        if (old.modifier.domain != domain and !domain.takesAll()) return false;
    }
    const from = old.withoutDomain();
    const to = new.withoutDomain();
    if (std.meta.eql(from.modifier, to.modifier)) return true;
    return switch (to.column_type) {
        .integer => to.modifier.precision == 0 or
            (from.modifier.precision != 0 and from.modifier.precision < to.modifier.precision),
        .text => (from.hasCharacters() or !to.hasCharacters()) and (to.modifier.length == 0 or
            (from.modifier.length != 0 and from.modifier.length <= to.modifier.length)),
        .real => true,
        .numeric => to.modifier.precision == 0 or (from.modifier.precision != 0 and
            from.modifier.scale == to.modifier.scale and
            from.modifier.precision <= to.modifier.precision),
        else => false,
    };
}

/// The value as a value of the type, or null if it would lose something, such as the .6 of 1.6 for
/// an INTEGER. The caller owns the result.
pub fn withoutLoss(gpa: Allocator, value: Value, target: Target) error{OutOfMemory}!?Value {
    if (value == .citext) return withoutLoss(gpa, .{ .text = value.citext }, target);
    if (value == .text and target.column_type == .blob) {
        return .{ .blob = try gpa.dupe(u8, value.text) }; // A \\ in it is two characters.
    }
    const result = convert(gpa, value, target, .explicit) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    if (value == .@"enum" and result == .text) return result;
    const is_kept = if (value == .text)
        keepsText(value.text, result)
    else is_kept: {
        const back = convert(gpa, result, .ofValue(value), .explicit) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => break :is_kept false,
        };
        defer back.free(gpa);
        break :is_kept back.eql(value);
    };
    if (is_kept) return result;
    result.free(gpa);
    return null;
}

/// Whether a value has all that its text says. A number drops the zeros at the start of 007, a REAL
/// digits after the 17th, a DATE a time, and all of DATE, TIME and TIMESTAMP a time zone.
fn keepsText(text: []const u8, value: Value) bool {
    switch (value) {
        .date => |days| {
            const start = midnight(days) catch return false;
            const micros = toTimestamp(.{ .text = text }) catch return false;
            return micros == start and !hasTimeZone(text) and !namesToday(text);
        },
        .time, .timestamp => return !hasTimeZone(text) and !namesToday(text),
        .integer, .numeric => return !startsWithZeros(text),
        .real => |real| {
            if (startsWithZeros(text)) return false;
            if (!std.math.isFinite(real)) return true;
            // Of 400 digits, there is no REAL that has all.
            var buffer: [2048]u8 = undefined;
            var fixed: std.heap.FixedBufferAllocator = .init(&buffer);
            const number = parseNumeric(fixed.allocator(), text) catch return false;
            const kept = numericOfReal(fixed.allocator(), real) catch return false;
            return numeric_mod.compare(number, kept) == .eq;
        },
        else => return true,
    }
}

/// Whether the text of a number has zeros that say nothing about the number, as codes have.
fn startsWithZeros(text: []const u8) bool {
    const digits = std.mem.trimStart(u8, trimmed(text), "+-");
    return digits.len > 1 and digits[0] == '0' and std.ascii.isDigit(digits[1]);
}

/// Whether there is a time zone other than UTC in the text of a DATE, a TIME or a TIMESTAMP.
fn hasTimeZone(text: []const u8) bool {
    const colon = std.mem.findScalar(u8, text, ':') orelse return false;
    const time_end = std.mem.findNonePos(u8, text, colon, ":.0123456789") orelse return false;
    var words = std.mem.tokenizeScalar(u8, text[time_end..], ' ');
    return while (words.next()) |word| {
        const is_utc = for ([_][]const u8{ "Z", "UTC", "GMT", "Zulu", "AD", "BC" }) |name| {
            if (std.ascii.eqlIgnoreCase(name, word)) break true;
        } else false;
        if (!is_utc and std.mem.findNone(u8, word, "+-:0") != null) break true;
    } else false;
}

/// The type of a value. NULL has none.
pub fn typeOf(value: Value) ColumnType {
    return switch (value) {
        .null_value => .untyped,
        .integer => .integer,
        .real => .real,
        .text => .text,
        .blob => .blob,
        .boolean => .boolean,
        .date => .date,
        .time => .time,
        .timestamp => .timestamp,
        .timestamptz => .timestamptz,
        .interval => .interval,
        .numeric => .numeric,
        .uuid => .uuid,
        .inet => .inet,
        .cidr => .cidr,
        .range => .range,
        .multirange => .multirange,
        .citext => .citext,
        .array => .array,
        .tsvector => .tsvector,
        .tsquery => .tsquery,
        .json => .json,
        .jsonpath => .jsonpath,
        .jsonb => .jsonb,
        .@"enum" => .@"enum",
        .record => .record,
    };
}

/// Whether a value is what a column of the type holds. NULL is, in every column.
pub fn isOfType(value: Value, column_type: ColumnType) bool {
    if (value == .null_value) return true;
    return switch (column_type) {
        .untyped => true,
        else => typeOf(value) == column_type,
    };
}

fn toVector(gpa: Allocator, value: Value) Error![]u8 {
    if (value == .tsvector) return gpa.dupe(u8, value.tsvector);
    if (value != .text) return error.TypeError;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const vector: search_vector.Vector = try .parse(arena.allocator(), value.text);
    return vector.toText(gpa);
}

fn toQuery(gpa: Allocator, value: Value) Error![]u8 {
    if (value == .tsquery) return gpa.dupe(u8, value.tsquery);
    if (value != .text) return error.TypeError;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const query: search_query.Query = try .parse(arena.allocator(), value.text);
    return query.toText(gpa);
}

fn trimmed(text: []const u8) []const u8 {
    return std.mem.trim(u8, text, " \t\r\n");
}

// ── Numbers ────────────────────────

fn toNumber(value: Value, target: Target, context: Context) Error!i64 {
    if (target.objectType() == .tid and value == .text) {
        const place = Place.parse(trimmed(value.text)) orelse return error.InvalidValue;
        return place.number();
    }
    return inBytes(try toInteger(value, context), target.modifier);
}

/// The number, if it fits into an INTEGER with so many bytes.
fn inBytes(number: i64, modifier: TypeModifier) Error!i64 {
    const is_in_range = switch (modifier.precision) {
        0 => true,
        2 => std.math.cast(i16, number) != null,
        4 => std.math.cast(i32, number) != null,
        @backingInt(ObjectType.tid) => Place.ofNumber(number) != null,
        else => std.math.cast(u32, number) != null, // Another `ObjectType`.
    };
    return if (is_in_range) number else Error.ValueOutOfRange;
}

fn toInteger(value: Value, context: Context) Error!i64 {
    switch (value) {
        .integer => |v| return v,
        .real => |v| {
            const rounded = halfToEven(v); // A NUMERIC goes away from 0, as in PostgreSQL.
            const is_in_range = rounded >= -0x1p63 and rounded < 0x1p63; // False for NaN.
            return if (is_in_range) @intFromFloat(rounded) else Error.ValueOutOfRange;
        },
        .numeric => |v| {
            return numeric_mod.toWhole(i64, v, .nearest) orelse Error.ValueOutOfRange;
        },
        .boolean => |v| return if (context == .explicit) @intFromBool(v) else Error.TypeError,
        .text => |text| return parseWhole(i64, trimmed(text)),
        else => return Error.TypeError,
    }
}

pub fn toReal(value: Value) Error!f64 {
    switch (value) {
        .integer => |v| return @floatFromInt(v),
        .real => |v| return v,
        .numeric => |v| {
            const real = numeric_mod.toReal(v);
            const is_out = if (std.math.isInf(real)) v.isFinite() else real == 0 and !v.isZero();
            return if (is_out) Error.ValueOutOfRange else real;
        },
        .text => |text| {
            const number = trimmed(text);
            if (std.mem.findScalar(u8, number, '_') != null) return Error.InvalidValue;
            const result = std.fmt.parseFloat(f64, number) catch return Error.InvalidValue;
            const has_digit = std.mem.findAny(u8, number, "0123456789") != null;
            if (std.math.isInf(result) and has_digit) return Error.ValueOutOfRange;
            return result;
        },
        else => return Error.TypeError,
    }
}

fn refuseCidr(text: []const u8, err: network_mod.Error) Error {
    if (err != error.BitsBehindMask) return Error.InvalidValue;
    const why = "invalid cidr value: \"{s}\"";
    const refused = reason.give(Error.InvalidValue, "22P02", why, .{text});
    reason.explain("Value has bits set to right of mask.", .{});
    return refused;
}

fn toBoolean(value: Value, context: Context) Error!bool {
    switch (value) {
        .boolean => |v| return v,
        .integer => |v| return if (context == .explicit) v != 0 else Error.TypeError,
        .text => |text| return parseBoolean(trimmed(text)) orelse Error.InvalidValue,
        else => return Error.TypeError,
    }
}

/// Any start of true, false, yes, no, on and off that only one of them has, and 1 and 0.
fn parseBoolean(text: []const u8) ?bool {
    const Word = struct { text: []const u8, length_min: usize, value: bool };
    const words = [_]Word{
        .{ .text = "true", .length_min = 1, .value = true },
        .{ .text = "false", .length_min = 1, .value = false },
        .{ .text = "yes", .length_min = 1, .value = true },
        .{ .text = "no", .length_min = 1, .value = false },
        .{ .text = "on", .length_min = 2, .value = true },
        .{ .text = "off", .length_min = 2, .value = false },
        .{ .text = "1", .length_min = 1, .value = true },
        .{ .text = "0", .length_min = 1, .value = false },
    };
    for (words) |word| {
        if (text.len < word.length_min or text.len > word.text.len) continue;
        if (std.ascii.eqlIgnoreCase(text, word.text[0..text.len])) return word.value;
    }
    return null;
}

/// The decimal that a real is shown as. The caller owns it.
pub fn numericOfReal(gpa: Allocator, real: f64) Error!Numeric {
    if (std.math.isNan(real)) return .nan;
    if (std.math.isInf(real)) return if (real < 0) .minus_infinity else .infinity;
    var buffer: [64]u8 = undefined;
    // SAFETY: the shortest text of an f64 has at most 24 characters.
    const text = std.fmt.bufPrint(&buffer, "{e}", .{real}) catch unreachable;
    return parseNumeric(gpa, text);
}

/// The 15 digits of a real that are sure, as in PostgreSQL: 0.1 + 0.2 becomes 0.3. The caller owns
/// the number.
fn sureNumericOfReal(gpa: Allocator, real: f64) Error!Numeric {
    const float = std.fmt.float;
    if (!std.math.isFinite(real) or real == 0) return numericOfReal(gpa, real);
    const bits: u64 = @bitCast(@abs(real));
    const tables = float.Backend64_TablesSmall;
    const shown = float.binaryToDecimal(u64, bits, 52, 11, false, tables);
    const extra = std.fmt.count("{d}", .{shown.mantissa}) -| 15;
    const unit = std.math.pow(u64, 10, extra);
    var number = shown.mantissa / unit;
    const twice = shown.mantissa % unit * 2;
    const order = if (twice == unit) orderOfShown(real) else std.math.order(twice, unit);
    if (order == .gt or (order == .eq and number % 2 == 1)) number += 1;
    var exponent = @as(i64, shown.exponent) + @as(i64, @intCast(extra));
    while (number % 10 == 0) : (exponent += 1) number /= 10;

    var buffer: [20]u8 = undefined;
    // SAFETY: a u64 has at most 20 digits.
    const digits = std.fmt.bufPrint(&buffer, "{d}", .{number}) catch unreachable;
    return numeric_mod.ofDigits(gpa, real < 0, digits, -exponent);
}

/// On which side of the text that shows a real its bits are, without the sign.
fn orderOfShown(real: f64) std.math.Order {
    var buffer: [64]u8 = undefined;
    // SAFETY: the shortest text of an f64 has at most 24 characters.
    const text = std.fmt.bufPrint(&buffer, "{e}", .{@abs(real)}) catch unreachable;
    // SAFETY: it is the text of a number.
    const middle = std.fmt.parseFloat(f128, text) catch unreachable;
    return std.math.order(@as(f128, @abs(real)), middle);
}

fn toNumeric(gpa: Allocator, value: Value, modifier: TypeModifier) Error!Numeric {
    const number: Numeric = switch (value) {
        .numeric => |v| if (modifier.precision == 0)
            return v.dupe(gpa)
        else
            return numeric_mod.fitted(gpa, v, modifier.precision, modifier.scale),
        .integer => |v| .ofInteger(v),
        .real => |v| try sureNumericOfReal(gpa, v),
        .text => |text| try parseNumeric(gpa, text),
        else => return Error.TypeError,
    };
    if (modifier.precision == 0) return number;
    defer number.free(gpa);
    return numeric_mod.fitted(gpa, number, modifier.precision, modifier.scale);
}

/// The text as a NUMERIC with all of its digits. The caller owns it.
pub fn parseNumeric(gpa: Allocator, text: []const u8) Error!Numeric {
    const own = trimmed(text);
    if (infiniteOf(own)) |special| return special;
    var scanner: Scanner = .{ .text = own };
    const is_negative = scanner.takeSign();
    if (baseOf(own[scanner.at..])) |base| return numericOfBase(gpa, own, base);

    const start = scanner.at;
    var value: u128 = 0;
    var is_short = true;
    var exponent: i64 = 0;
    var digits_count: usize = 0;
    var is_fraction = false;
    while (scanner.peek()) |character| : (scanner.at += 1) switch (character) {
        '0'...'9' => {
            const moved, const is_far = @mulWithOverflow(value, 10);
            value, const is_over = @addWithOverflow(moved, character - '0');
            if (is_far | is_over != 0) is_short = false;
            if (is_fraction) exponent -= 1;
            digits_count += 1;
        },
        '.' => {
            if (is_fraction) return Error.InvalidValue;
            is_fraction = true;
        },
        else => if (!scanner.isGap(10)) break,
    };
    if (digits_count == 0) return Error.InvalidValue;
    const mantissa = own[start..scanner.at];
    if (scanner.take('e') or scanner.take('E')) {
        const is_small = scanner.takeSign();
        const power = try scanner.power();
        exponent += if (is_small) -power else power;
    }
    if (!scanner.isAtEnd()) return Error.InvalidValue;

    if (is_short and exponent <= 0 and -exponent <= numeric_mod.short_digits_max) {
        if (std.math.cast(i128, value)) |digits| {
            return .of(if (is_negative) -digits else digits, @intCast(-exponent));
        }
    }
    const digits = try gpa.alloc(u8, digits_count);
    defer gpa.free(digits);
    var count: usize = 0;
    for (mantissa) |character| if (std.ascii.isDigit(character)) {
        digits[count] = character;
        count += 1;
    };
    return numeric_mod.ofDigits(gpa, is_negative, digits, -exponent);
}

/// `NaN`, `Infinity` or `-inf`, in any case.
pub fn infiniteOf(text: []const u8) ?Numeric {
    if (std.ascii.eqlIgnoreCase(text, "nan")) return .nan;
    var scanner: Scanner = .{ .text = text };
    const is_negative = scanner.takeSign();
    const word = text[scanner.at..];
    if (!std.ascii.eqlIgnoreCase(word, "infinity") and !std.ascii.eqlIgnoreCase(word, "inf")) {
        return null;
    }
    return if (is_negative) .minus_infinity else .infinity;
}

/// `0xff` and the like, which can have as many digits as they want.
fn numericOfBase(gpa: Allocator, text: []const u8, base: u8) Error!Numeric {
    if (parseWhole(i128, text)) |whole| return .of(whole, 0) else |err| switch (err) {
        error.ValueOutOfRange => {},
        else => |other| return other,
    }
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const arena = scratch.allocator();
    const is_negative = text[0] == '-';
    const digits = std.mem.trimStart(u8, text, "+-")[2..];
    const plain = try std.mem.replaceOwned(u8, arena, digits, "_", "");
    var big: std.math.big.int.Managed = try .init(arena);
    big.setString(base, plain) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.InvalidCharacter, error.InvalidBase => Error.InvalidValue,
    };
    if (is_negative) big.negate();
    return numeric_mod.ofBig(gpa, &big, 0);
}

/// A whole number as SQL has it: `1_000`, `0x3e8`, `0o1750` or `0b1111101000`, and a sign.
pub fn parseWhole(comptime T: type, text: []const u8) Error!T {
    var scanner: Scanner = .{ .text = text };
    const is_negative = scanner.takeSign();
    const base: u8 = if (baseOf(text[scanner.at..])) |base| base else 10;
    if (base != 10) scanner.at += 2;
    if (base != 10 and scanner.peek() == '_') scanner.at += 1;
    if (scanner.isAtEnd()) return Error.InvalidValue;
    var value: T = 0;
    var is_small_enough = true;
    while (scanner.peek()) |character| : (scanner.at += 1) {
        const digit = std.fmt.charToDigit(character, base) catch {
            if (scanner.isGap(base)) continue;
            return Error.InvalidValue;
        };
        const moved, const is_far = @mulWithOverflow(value, base);
        const next, const is_over = if (is_negative)
            @subWithOverflow(moved, digit)
        else
            @addWithOverflow(moved, digit);
        if (is_far | is_over != 0) is_small_enough = false;
        value = next;
    }
    return if (is_small_enough) value else Error.ValueOutOfRange;
}

/// The base that the start of a number says, or null for a number of base 10.
pub fn baseOf(number: []const u8) ?u8 {
    if (number.len < 2 or number[0] != '0') return null;
    return switch (number[1]) {
        'x', 'X' => 16,
        'o', 'O' => 8,
        'b', 'B' => 2,
        else => null,
    };
}

// ── Text and bytes ─────────────────────

fn toText(gpa: Allocator, value: Value, modifier: TypeModifier, context: Context) Error![]u8 {
    if (modifier.precision == TypeModifier.code) return toShortText(gpa, value, 1, .explicit);
    const text = try toShortText(gpa, value, modifier.length, context);
    if (modifier.precision != TypeModifier.character) return text;
    const kept = std.mem.trimEnd(u8, text, " ");
    if (kept.len == text.len) return text;
    defer gpa.free(text);
    return try gpa.dupe(u8, kept);
}

/// What a cast to TEXT gives. It differs from what a query shows for an address, which has the bits
/// of its network here even if they are all.
pub fn asText(gpa: Allocator, value: Value) Error![]u8 {
    if (value == .inet) return network_mod.format(gpa, value.inet, .always);
    return format(gpa, value);
}

/// The text of a value with `length_max` characters, or without a limit if that is 0.
fn toShortText(gpa: Allocator, value: Value, length_max: u32, context: Context) Error![]u8 {
    const text = try asText(gpa, value);
    if (length_max == 0) return text;
    const bytes_count = characterStart(text, length_max) orelse return text;
    defer gpa.free(text);
    const is_blank = std.mem.trimStart(u8, text[bytes_count..], " ").len == 0;
    if (context == .assignment and !is_blank) return Error.ValueOutOfRange;
    return try gpa.dupe(u8, text[0..bytes_count]);
}

/// Where the character with an index begins. Null if the text has only so many characters.
fn characterStart(text: []const u8, index: u32) ?usize {
    var characters_count: u32 = 0;
    for (text, 0..) |byte, at| {
        if (byte & 0xc0 == 0x80) continue; // Inside of a character.
        if (characters_count == index) return at;
        characters_count += 1;
    }
    return null;
}

fn toBlob(gpa: Allocator, value: Value) Error![]u8 {
    return switch (value) {
        .blob => |bytes| try gpa.dupe(u8, bytes),
        .text => |text| try parseBytes(gpa, text),
        else => Error.TypeError,
    };
}

/// `\x` with hexadecimal digits, or the bytes themselves with `\\` and `\` with three octal
/// digits.
fn parseBytes(gpa: Allocator, text: []const u8) Error![]u8 {
    if (std.mem.startsWith(u8, text, "\\x")) return parseHex(gpa, text[2..]);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(gpa);
    var at: usize = 0;
    while (at < text.len) {
        if (text[at] != '\\') {
            try bytes.append(gpa, text[at]);
            at += 1;
        } else if (std.mem.startsWith(u8, text[at..], "\\\\")) {
            try bytes.append(gpa, '\\');
            at += 2;
        } else {
            if (at + 4 > text.len) return Error.InvalidValue;
            const digits = text[at + 1 ..][0..3];
            const byte = std.fmt.parseInt(u8, digits, 8) catch return Error.InvalidValue;
            try bytes.append(gpa, byte);
            at += 4;
        }
    }
    return bytes.toOwnedSlice(gpa);
}

/// The bytes of pairs of hexadecimal digits.
pub fn parseHex(gpa: Allocator, digits: []const u8) Error![]u8 {
    for (digits, 0..) |digit, i| if (!std.ascii.isHex(digit)) {
        const length = std.unicode.utf8ByteSequenceLength(digit) catch 1;
        const text = digits[i..@min(i + length, digits.len)];
        const format_text = "invalid hexadecimal digit: \"{s}\"";
        return reason.give(Error.InvalidValue, "22023", format_text, .{text});
    };
    if (digits.len % 2 != 0) {
        const text = "invalid hexadecimal data: odd number of digits";
        return reason.give(Error.InvalidValue, "22023", text, .{});
    }
    const bytes = try gpa.alloc(u8, digits.len / 2);
    errdefer gpa.free(bytes);
    _ = std.fmt.hexToBytes(bytes, digits) catch return Error.InvalidValue;
    return bytes;
}

fn toJson(gpa: Allocator, value: Value, context: Context) Error![]u8 {
    switch (value) {
        .json, .jsonb => |text| return try gpa.dupe(u8, text),
        .text => |text| {
            try json.check(text);
            return try gpa.dupe(u8, text);
        },
        .integer, .real, .numeric, .boolean => {
            return if (context == .explicit) try format(gpa, value) else Error.TypeError;
        },
        else => return Error.TypeError,
    }
}

fn toJsonb(gpa: Allocator, value: Value, context: Context) Error![]u8 {
    if (value == .jsonb) return gpa.dupe(u8, value.jsonb);
    const text = try toJson(gpa, value, context);
    defer gpa.free(text);
    return json.normalized(gpa, text);
}

/// The number or the truth value that a JSONB has. Null if the type is no type of numbers and not
/// BOOLEAN.
fn scalarOfJsonb(gpa: Allocator, jsonb: []const u8, target: Target) Error!?Value {
    const is_boolean = target.column_type == .boolean;
    const text: Value = .{ .text = jsonb };
    const kind = json.kindOf(jsonb);
    switch (target.column_type) {
        .boolean, .integer, .real, .numeric => {},
        else => return null,
    }
    if (kind != @as(json.Kind, if (is_boolean) .boolean else .number)) return Error.InvalidValue;
    return switch (target.column_type) {
        .boolean => .{ .boolean = try toBoolean(text, .explicit) },
        .real => .{ .real = try toReal(text) },
        .numeric => .{ .numeric = try toNumeric(gpa, text, target.modifier) },
        else => integer: {
            const number: Value = .{ .numeric = try toNumeric(gpa, text, .{}) };
            defer number.free(gpa);
            const whole = try toInteger(number, .explicit);
            break :integer .{ .integer = try inBytes(whole, target.modifier) };
        },
    };
}

// ── Dates and times ─────────────────────

const micros_per_second: i64 = 1_000_000;
const micros_per_minute: i64 = 60 * micros_per_second;
const micros_per_hour: i64 = 60 * micros_per_minute;
const micros_per_day: i64 = 24 * micros_per_hour;

pub fn toDate(value: Value) Error!i32 {
    return switch (value) {
        .date => |days| days,
        .timestamp => |micros| daysOf(micros),
        .timestamptz => |instant| daysOf(try time_zone.localOf(instant)),
        .text => |text| (try parseDateTime(text)).days,
        else => Error.TypeError,
    };
}

fn toTime(value: Value) Error!i64 {
    return switch (value) {
        .time => |micros| micros,
        .timestamp => |micros| @mod(micros, micros_per_day),
        .timestamptz => |instant| @mod(try time_zone.localOf(instant), micros_per_day),
        .interval => |interval| @mod(interval.micros, micros_per_day),
        .text => |text| try parseTime(text),
        else => Error.TypeError,
    };
}

/// What clocks show, in the zone of the session for a TIMESTAMPTZ. A TIMESTAMP has no time zone. As
/// in PostgreSQL, one in a text does not change it.
pub fn toTimestamp(value: Value) Error!i64 {
    return switch (value) {
        .timestamp => |micros| micros,
        .timestamptz => |instant| try time_zone.localOf(instant),
        .date => |days| try midnight(days),
        .text => |text| (try parseDateTime(text)).timestamp(),
        else => Error.TypeError,
    };
}

/// The time in UTC of a TIMESTAMPTZ. A value that names no zone has the one of the session.
pub fn toInstant(value: Value) Error!i64 {
    switch (value) {
        .timestamptz => |instant| return instant,
        .text => |text| {
            const parsed = try parseDateTime(text);
            const offset_s = parsed.offset_s orelse
                return time_zone.instantOf(try parsed.timestamp());
            const offset = @as(i64, offset_s) * micros_per_second;
            return inRange(std.math.sub(i64, try parsed.timestamp(), offset) catch
                return Error.ValueOutOfRange);
        },
        else => return time_zone.instantOf(try toTimestamp(value)),
    }
}

/// The moment that a text names, in UTC.
pub fn momentText(gpa: Allocator, text: []const u8) Error![]u8 {
    return formatTimestamp(gpa, try toInstant(.{ .text = text }), "+00");
}

/// Whether a text of a time says `now`, or a day such as `tomorrow`. It is another one every day.
pub fn namesToday(text: []const u8) bool {
    var scanner: Scanner = .{ .text = trimmed(text) };
    const word = scanner.word();
    return std.ascii.eqlIgnoreCase(word, "now") or distanceOf(word) != null;
}

/// Whether a text says in which time zone it is. No if it is no time.
pub fn namesZone(text: []const u8) bool {
    const parsed = parseDateTime(text) catch return false;
    return parsed.offset_s != null;
}

/// A TIMESTAMP of the calendar cannot be before the first DATE, and the last number is `infinity`.
pub fn inRange(micros: i64) error{ValueOutOfRange}!i64 {
    const is_in_range = micros >= day_first * micros_per_day and !infinity.is(micros);
    return if (is_in_range) micros else error.ValueOutOfRange;
}

fn toInterval(value: Value, modifier: TypeModifier) Error!Value.Interval {
    var interval: Value.Interval = switch (value) {
        .interval => |given| given,
        .time => |micros| .{ .months = 0, .days = 0, .micros = micros },
        .text => |text| try parseInterval(text),
        else => return Error.TypeError,
    };
    interval.micros = std.math.cast(i64, roundedMicros(interval.micros, modifier)) orelse
        return Error.ValueOutOfRange;
    return interval;
}

/// The microseconds with as many digits of the second as the type has. A half goes away from 0.
fn roundedMicros(micros: i128, modifier: TypeModifier) i128 {
    if (modifier.precision == 0) return micros;
    const unit = std.math.pow(i128, 10, @intCast(second_digits_max - modifier.scale));
    const half = @divTrunc(unit, 2);
    const moved = if (micros < 0) micros - half else micros + half;
    return moved - @rem(moved, unit);
}

/// The digits that a time can have after the point.
pub const second_digits_max = 6;

/// As in PostgreSQL, where the time is counted from the year 2000, a half goes away from that.
fn roundedMoment(micros: i64, modifier: TypeModifier) Error!i64 {
    if (infinity.is(micros)) return micros;
    const start = @as(i128, dateToDays(2000, 1, 1)) * micros_per_day;
    return std.math.cast(i64, roundedMicros(micros - start, modifier) + start) orelse
        Error.ValueOutOfRange;
}

/// The first and the last DATE, as in PostgreSQL: 4714-11-24 BC and 5874897-12-31.
pub const day_first = -2_440_588;
pub const day_last = 2_145_042_905;
pub const year_last = 5_874_897;

/// The TIMESTAMP at the beginning of a day. After the year 294246 there is none.
pub fn midnight(days: i32) error{ValueOutOfRange}!i64 {
    if (infinity.is(days)) return infinity.as(i64, days);
    return std.math.mul(i64, days, micros_per_day) catch error.ValueOutOfRange;
}

/// The day of a timestamp, as days since 1970-01-01.
pub fn daysOf(micros: i64) i32 {
    if (infinity.is(micros)) return infinity.as(i32, micros);
    // An i64 of microseconds has about 107 million days on each side.
    return @intCast(@divFloor(micros, micros_per_day));
}

const DateTime = struct {
    days: i32,
    micros: i64,
    /// How far the zone is ahead of UTC, in seconds, if the text has one.
    offset_s: ?i32,

    fn timestamp(self: DateTime) Error!i64 {
        const start = try midnight(self.days);
        if (infinity.is(start)) return start;
        return inRange(std.math.add(i64, start, self.micros) catch return Error.ValueOutOfRange);
    }

    /// The words that say all of a moment.
    fn named(name: []const u8) Error!?DateTime {
        if (infinity.read(name)) |days| return .{ .days = days, .micros = 0, .offset_s = null };
        if (std.ascii.eqlIgnoreCase(name, "epoch")) {
            return .{ .days = 0, .micros = 0, .offset_s = 0 };
        }
        return if (std.ascii.eqlIgnoreCase(name, "now")) try now() else null;
    }

    /// When the transaction has begun, as now() has it.
    fn now() Error!DateTime {
        const instant = interrupt.transactionTime() orelse return Error.InvalidValue;
        const clock = time_zone.session.clockAt(@divFloor(instant, micros_per_second));
        const local = instant + clock.offset();
        return .{
            .days = daysOf(local),
            .micros = @mod(local, micros_per_day),
            .offset_s = clock.offset_s,
        };
    }
};

/// How many days the day that a word names is away from today.
fn distanceOf(name: []const u8) ?i32 {
    for ([_][]const u8{ "yesterday", "today", "tomorrow" }, 0..) |day, i| {
        if (std.ascii.eqlIgnoreCase(name, day)) return @as(i32, @intCast(i)) - 1;
    }
    return null;
}

/// `YYYY-MM-DD`, with or without a time and a time zone. AD or BC can be behind each of the three.
/// There are also words for some days, and for moments.
fn parseDateTime(text: []const u8) Error!DateTime {
    var scanner: Scanner = .{ .text = trimmed(text) };
    if (try DateTime.named(scanner.text)) |moment| return moment;
    var date = try scanner.date();
    if (date.year == 0) return Error.ValueOutOfRange;
    var era = scanner.era();
    var micros: i64 = 0;
    var zone: ZoneText = .none;
    if (!scanner.isAtEnd()) {
        const has_t = scanner.take('T');
        const is_apart = has_t or scanner.skipBlanks();
        const next = scanner.peek() orelse return Error.InvalidValue;
        if (is_apart and std.ascii.isDigit(next)) {
            micros = try scanner.timeOfDay();
            era = era orelse scanner.era();
        } else if (has_t or (next == '-' and !is_apart)) return Error.InvalidValue;
        zone = try scanner.timeZone();
        era = era orelse scanner.era();
        if (!scanner.isAtEnd()) return Error.InvalidValue;
    }
    if (era == .bc) date.year = 1 - date.year;
    const days = try dayOf(date.year, date.month, date.day);
    const local_s = @as(i64, days) * (24 * 60 * 60) + @divFloor(micros, micros_per_second);
    return .{ .days = days, .micros = micros, .offset_s = switch (zone) {
        .none => null,
        .offset_s => |offset_s| offset_s,
        .name => |name| time_zone.offsetOf(name, local_s) orelse return unknownZone(name),
    } };
}

/// Whether a text names a day of the calendar that is too far away for a DATE or a TIMESTAMP.
pub fn isTooFar(text: []const u8) bool {
    var scanner: Scanner = .{ .text = trimmed(text) };
    const date = scanner.date() catch return false;
    if (date.year == 0 or date.month < 1 or date.month > 12) return false;
    const year = if (scanner.era() == .bc) 1 - date.year else date.year;
    if (date.day < 1 or date.day > daysInMonth(@intCast(date.month), @intCast(year))) return false;
    const days = dayOf(year, date.month, date.day) catch return true;
    return if (midnight(days)) |_| false else |_| true;
}

fn unknownZone(name: []const u8) Error {
    const shown = name[0..@min(name.len, 64)];
    var buffer: [64]u8 = undefined;
    const lower = std.ascii.lowerString(&buffer, shown);
    return reason.give(Error.InvalidValue, "22023", "time zone \"{s}\" not recognized", .{lower});
}

/// The time zone in a text: hours to the east, or the name of a place or of a clock.
const ZoneText = union(enum) { none, offset_s: i32, name: []const u8 };

fn parseTime(text: []const u8) Error!i64 {
    var scanner: Scanner = .{ .text = trimmed(text) };
    if (std.ascii.eqlIgnoreCase(scanner.text, "now")) return (try DateTime.now()).micros;
    if (std.ascii.eqlIgnoreCase(scanner.text, "allballs")) return 0; // 00:00:00, all zeros.
    const micros = try scanner.timeOfDay();
    const zone = try scanner.timeZone(); // As in PostgreSQL, it does not change a TIME.
    if (zone == .name and time_zone.offsetOf(zone.name, 0) == null) return unknownZone(zone.name);
    if (!scanner.isAtEnd()) return Error.InvalidValue;
    return micros;
}

/// Numbers with units, such as `1 day 2 hours`, and `hours:minutes:seconds`, in any order. A number
/// can stand without a unit in three places: `5 04:05` has days, `1-2` years and months, and the
/// last number is seconds. As in PostgreSQL, each unit can come only once.
fn parseInterval(text: []const u8) Error!Value.Interval {
    var scanner: Scanner = .{ .text = trimmed(text) };
    if (scanner.isAtEnd()) return Error.InvalidValue;
    var sum: IntervalSum = .{};
    while (!scanner.isAtEnd()) {
        try sum.takePart(&scanner);
        if (!scanner.skipBlanks() and !scanner.isAtEnd()) return Error.InvalidValue;
        if (std.ascii.eqlIgnoreCase(scanner.text[scanner.at..], "ago")) {
            sum = .{ .months = -sum.months, .days = -sum.days, .micros = -sum.micros };
            break;
        }
    }
    return .{
        .months = std.math.cast(i32, sum.months) orelse return Error.ValueOutOfRange,
        .days = std.math.cast(i32, sum.days) orelse return Error.ValueOutOfRange,
        .micros = std.math.cast(i64, sum.micros) orelse return Error.ValueOutOfRange,
    };
}

const IntervalSum = struct {
    months: i128 = 0,
    days: i128 = 0,
    micros: i128 = 0,
    /// The units there have been, by their index in `units`.
    used: std.StaticBitSet(units.len) = .empty,

    const Unit = struct {
        names: []const []const u8,
        months: i64 = 0,
        days: i64 = 0,
        micros: i64 = 0,
    };

    const units = [_]Unit{
        .{ .names = &.{ "s", "sec", "secs", "second", "seconds" }, .micros = micros_per_second },
        .{ .names = &.{ "m", "min", "mins", "minute", "minutes" }, .micros = micros_per_minute },
        .{ .names = &.{ "h", "hr", "hrs", "hour", "hours" }, .micros = micros_per_hour },
        .{ .names = &.{ "ms", "msec", "msecs", "millisecond", "milliseconds" }, .micros = 1000 },
        .{ .names = &.{ "us", "usec", "usecs", "microsecond", "microseconds" }, .micros = 1 },
        .{ .names = &.{ "d", "day", "days" }, .days = 1 },
        .{ .names = &.{ "w", "week", "weeks" }, .days = 7 },
        .{ .names = &.{ "mon", "mons", "month", "months" }, .months = 1 },
        .{ .names = &.{ "y", "yr", "yrs", "year", "years" }, .months = 12 },
        .{ .names = &.{ "decade", "decades" }, .months = 120 },
        .{ .names = &.{ "century", "centuries" }, .months = 1200 },
        .{ .names = &.{ "millennium", "millennia" }, .months = 12_000 },
    };

    /// Read one number with its unit and add it.
    fn takePart(sum: *IntervalSum, scanner: *Scanner) Error!void {
        const is_negative = scanner.takeSign();
        const sign: i64 = if (is_negative) -1 else 1;
        const number = scanner.digits(1, 9) orelse return Error.InvalidValue;
        if (scanner.peek() == ':') {
            for ([_][]const u8{ "hour", "minute", "second" }) |name| _ = try sum.use(name);
            const micros = number * micros_per_hour + try scanner.minutesAndSeconds();
            sum.micros += sign * micros;
            return;
        }
        if (scanner.take('-')) {
            const months = scanner.digits(1, 2) orelse return Error.InvalidValue;
            if (months > 11) return Error.ValueOutOfRange;
            for ([_][]const u8{ "year", "month" }) |name| _ = try sum.use(name);
            sum.months += sign * (number * 12 + months);
            return;
        }
        const millionths = scanner.fraction() orelse return Error.InvalidValue;
        const has_blank = scanner.skipBlanks();
        const unit = if (scanner.isAtEnd())
            try sum.use("second")
        else if (has_blank and scanner.isBeforeTime())
            try sum.use("day")
        else
            try sum.use(scanner.word());
        sum.add(unit, sign * number, sign * millionths);
        // The rest looks for the blank after a number without a unit.
        if (scanner.text[scanner.at - 1] == ' ') scanner.at -= 1;
    }

    fn use(sum: *IntervalSum, name: []const u8) Error!Unit {
        for (units, 0..) |unit, i| {
            for (unit.names) |unit_name| {
                if (!std.ascii.eqlIgnoreCase(unit_name, name)) continue;
                if (sum.used.isSet(i)) return Error.InvalidValue;
                sum.used.set(i);
                return unit;
            }
        }
        return Error.InvalidValue;
    }

    /// Add `number + millionths / 1_000_000` units.
    fn add(sum: *IntervalSum, unit: Unit, number: i64, millionths: i64) void {
        sum.months += number * unit.months;
        sum.days += number * unit.days;
        sum.micros += number * unit.micros + @divTrunc(millionths * unit.micros, 1_000_000);
        if (unit.months > 1) {
            sum.months += @divTrunc(millionths * unit.months, 1_000_000);
        } else {
            // A part of a month is so many of 30 days. A part of a day is a time.
            const days_millionths = millionths * (unit.days + unit.months * 30);
            sum.days += @divTrunc(days_millionths, 1_000_000);
            const rest = @rem(days_millionths, 1_000_000);
            sum.micros += @divTrunc(rest * micros_per_day, 1_000_000);
        }
    }
};

fn isLeapYear(year: i32) bool {
    return (@mod(year, 4) == 0 and @mod(year, 100) != 0) or @mod(year, 400) == 0;
}

pub fn daysInMonth(month: u8, year: i32) u8 {
    assert(month >= 1 and month <= 12);
    if (month == 2 and isLeapYear(year)) return 29;
    return ([_]u8{ 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 })[month - 1];
}

/// The days from 1970-01-01 to a date, if there is such a DATE. The year 0 is 1 BC.
pub fn dayOf(year: i64, month: i64, day: i64) error{ValueOutOfRange}!i32 {
    if (year < -4713 or year > year_last) return error.ValueOutOfRange;
    if (month < 1 or month > 12) return error.ValueOutOfRange;
    if (day < 1 or day > daysInMonth(@intCast(month), @intCast(year))) return error.ValueOutOfRange;
    const days = dateToDays(@intCast(year), @intCast(month), @intCast(day));
    assert(days <= day_last);
    return if (days < day_first) error.ValueOutOfRange else days;
}

/// The days from 1970-01-01 to a date. Years begin in March here, so that a leap day is the last
/// day of a year.
pub fn dateToDays(year: i32, month: u8, day: u8) i32 {
    const y = if (month <= 2) year - 1 else year;
    const era = @divFloor(y, 400);
    const year_of_era = y - era * 400;
    const month_index = @as(i32, month) + @as(i32, if (month > 2) -3 else 9);
    const day_of_year = @divFloor(153 * month_index + 2, 5) + day - 1;
    const leap_days = @divFloor(year_of_era, 4) - @divFloor(year_of_era, 100);
    return era * 146097 + year_of_era * 365 + leap_days + day_of_year - 719468;
}

pub const Date = struct { year: i32, month: u8, day: u8 };

pub fn daysToDate(days: i32) Date {
    const z = days + 719468;
    const era = @divFloor(z, 146097);
    const day_of_era = z - era * 146097;
    const year_of_era = @divFloor(day_of_era - @divFloor(day_of_era, 1460) +
        @divFloor(day_of_era, 36524) - @divFloor(day_of_era, 146096), 365);
    const day_of_year = day_of_era -
        (365 * year_of_era + @divFloor(year_of_era, 4) - @divFloor(year_of_era, 100));
    const month_index = @divFloor(5 * day_of_year + 2, 153);
    const month = month_index + @as(i32, if (month_index < 10) 3 else -9);
    return .{
        .year = year_of_era + era * 400 + @as(i32, if (month <= 2) 1 else 0),
        .month = @intCast(month),
        .day = @intCast(day_of_year - @divFloor(153 * month_index + 2, 5) + 1),
    };
}

/// Reads the parts of a text one after the other.
const Scanner = struct {
    text: []const u8,
    at: usize = 0,

    fn isAtEnd(scanner: *const Scanner) bool {
        return scanner.at == scanner.text.len;
    }

    fn peek(scanner: *const Scanner) ?u8 {
        return if (scanner.isAtEnd()) null else scanner.text[scanner.at];
    }

    fn take(scanner: *Scanner, character: u8) bool {
        if (scanner.peek() != character) return false;
        scanner.at += 1;
        return true;
    }

    /// Whether there is a minus. Also takes a plus.
    fn takeSign(scanner: *Scanner) bool {
        if (scanner.take('-')) return true;
        _ = scanner.take('+');
        return false;
    }

    fn skipBlanks(scanner: *Scanner) bool {
        const start = scanner.at;
        while (scanner.take(' ')) {}
        return scanner.at > start;
    }

    /// Whether `hours:minutes` is next.
    fn isBeforeTime(scanner: Scanner) bool {
        var ahead = scanner;
        _ = ahead.takeSign();
        return ahead.digits(1, 9) != null and ahead.peek() == ':';
    }

    fn word(scanner: *Scanner) []const u8 {
        const start = scanner.at;
        while (scanner.peek()) |character| : (scanner.at += 1) {
            if (!std.ascii.isAlphabetic(character)) break;
        }
        return scanner.text[start..scanner.at];
    }

    /// A number with so many digits, or null.
    fn digits(scanner: *Scanner, count_min: usize, count_max: usize) ?i64 {
        assert(count_max <= 18);
        const start = scanner.at;
        var number: i64 = 0;
        while (scanner.peek()) |character| : (scanner.at += 1) {
            if (!std.ascii.isDigit(character)) break;
            if (scanner.at - start == count_max) return null;
            number = number * 10 + (character - '0');
        }
        return if (scanner.at - start < count_min) null else number;
    }

    /// Whether a `_` between two digits is next, as in `1_000`.
    fn isGap(scanner: *const Scanner, base: u8) bool {
        const at = scanner.at;
        if (at == 0 or at + 1 >= scanner.text.len or scanner.text[at] != '_') return false;
        for ([_]u8{ scanner.text[at - 1], scanner.text[at + 1] }) |character| {
            _ = std.fmt.charToDigit(character, base) catch return false;
        }
        return true;
    }

    /// The digits behind the `e` of a number.
    fn power(scanner: *Scanner) Error!i32 {
        const start = scanner.at;
        var number: i32 = 0;
        while (scanner.peek()) |character| : (scanner.at += 1) {
            if (scanner.isGap(10)) continue;
            if (!std.ascii.isDigit(character)) break;
            number = number * 10 + (character - '0');
            if (number > 999_999) return Error.ValueOutOfRange;
        }
        return if (scanner.at == start) Error.InvalidValue else number;
    }

    /// The millionths of a decimal fraction, rounded, and 0 without a fraction. Null if there is a
    /// point and no digit.
    fn fraction(scanner: *Scanner) ?i64 {
        if (!scanner.take('.')) return 0;
        const start = scanner.at;
        var number: i64 = 0;
        while (scanner.peek()) |character| : (scanner.at += 1) {
            if (!std.ascii.isDigit(character)) break;
            const index = scanner.at - start;
            if (index < 6) number = number * 10 + (character - '0');
            if (index == 6 and character >= '5') number += 1;
        }
        const digits_count = scanner.at - start;
        if (digits_count == 0) return null;
        for (@min(digits_count, 6)..6) |_| number *= 10;
        return number;
    }

    fn date(scanner: *Scanner) Error!struct { year: i64, month: i64, day: i64 } {
        const name = scanner.word();
        if (name.len > 0) {
            const distance = distanceOf(name) orelse return Error.InvalidValue;
            const day = daysToDate((try DateTime.now()).days + distance);
            return .{ .year = day.year, .month = day.month, .day = day.day };
        }
        const year = scanner.digits(4, 7) orelse return Error.InvalidValue;
        if (!scanner.take('-')) return Error.InvalidValue;
        const month = scanner.digits(1, 2) orelse return Error.InvalidValue;
        if (!scanner.take('-')) return Error.InvalidValue;
        const day = scanner.digits(1, 2) orelse return Error.InvalidValue;
        return .{ .year = year, .month = month, .day = day };
    }

    /// AD or BC, if it is next.
    fn era(scanner: *Scanner) ?enum { ad, bc } {
        var ahead = scanner.*;
        _ = ahead.skipBlanks();
        const name = ahead.word();
        const is_ad = std.ascii.eqlIgnoreCase(name, "ad");
        if (!is_ad and !std.ascii.eqlIgnoreCase(name, "bc")) return null;
        scanner.* = ahead;
        return if (is_ad) .ad else .bc;
    }

    /// Microseconds since midnight. 24:00 is the end of the day.
    fn timeOfDay(scanner: *Scanner) Error!i64 {
        const hours = scanner.digits(1, 2) orelse return Error.InvalidValue;
        if (scanner.peek() != ':') return Error.InvalidValue;
        const micros = hours * micros_per_hour + try scanner.minutesAndSeconds();
        return if (micros > micros_per_day) Error.ValueOutOfRange else micros;
    }

    /// `:minutes` or `:minutes:seconds`, in microseconds.
    fn minutesAndSeconds(scanner: *Scanner) Error!i64 {
        assert(scanner.peek() == ':');
        scanner.at += 1;
        const minutes = scanner.digits(1, 2) orelse return Error.InvalidValue;
        if (minutes > 59) return Error.ValueOutOfRange;
        if (!scanner.take(':')) return minutes * micros_per_minute;
        const seconds = scanner.digits(1, 2) orelse return Error.InvalidValue;
        if (seconds > 59) return Error.ValueOutOfRange;
        const millionths = scanner.fraction() orelse return Error.InvalidValue;
        return minutes * micros_per_minute + seconds * micros_per_second + millionths;
    }

    /// A sign with `HH`, `HHMM`, `HH:MM` or `HH:MM:SS`, or a name, such as `EST`, `Asia/Seoul` or
    /// `UTC+9`.
    fn timeZone(scanner: *Scanner) Error!ZoneText {
        _ = scanner.skipBlanks();
        const first = scanner.peek() orelse return .none;
        if (first != '+' and first != '-') {
            const start = scanner.at;
            if (!std.ascii.isAlphabetic(first)) return .none;
            while (scanner.peek()) |character| : (scanner.at += 1) if (character == ' ') break;
            return .{ .name = scanner.text[start..scanner.at] };
        }
        const is_behind = scanner.takeSign();
        const start = scanner.at;
        var hours = scanner.digits(1, 4) orelse return Error.InvalidValue;
        var minutes: i64 = 0;
        var seconds: i64 = 0;
        if (scanner.at - start > 2) {
            minutes = @rem(hours, 100);
            hours = @divTrunc(hours, 100);
        } else if (scanner.take(':')) {
            minutes = scanner.digits(2, 2) orelse return Error.InvalidValue;
            if (scanner.take(':')) seconds = scanner.digits(2, 2) orelse return Error.InvalidValue;
        }
        if (hours > 15 or minutes > 59 or seconds > 59) return Error.ValueOutOfRange;
        const offset_s: i32 = @intCast((hours * 60 + minutes) * 60 + seconds);
        return .{ .offset_s = if (is_behind) -offset_s else offset_s };
    }
};

// ── UUID ─────────────────────────

/// 32 hexadecimal digits. There can be a hyphen after each four, and braces around all.
pub fn parseUuid(text: []const u8) Error![16]u8 {
    var digits = trimmed(text);
    if (digits.len > 2 and digits[0] == '{' and digits[digits.len - 1] == '}') {
        digits = digits[1 .. digits.len - 1];
    }
    var hex: [32]u8 = undefined;
    var count: usize = 0;
    for (digits, 0..) |character, i| {
        if (character == '-') {
            const is_allowed = count > 0 and count % 4 == 0 and digits[i - 1] != '-';
            if (!is_allowed or count == hex.len) return Error.InvalidValue;
            continue;
        }
        if (count == hex.len) return Error.InvalidValue;
        hex[count] = character;
        count += 1;
    }
    if (count != hex.len) return Error.InvalidValue;
    var bytes: [16]u8 = undefined;
    _ = std.fmt.hexToBytes(&bytes, &hex) catch return Error.InvalidValue;
    return bytes;
}

// ── Enumerations ───────────────────────

/// Spaces and the case of the letters count, as in PostgreSQL.
fn toLabel(gpa: Allocator, value: Value, enumeration: ?*const Enumeration) Error!Label {
    const text = switch (value) {
        .text => |text| text,
        .@"enum" => |label| label.text,
        else => return Error.TypeError,
    };
    const label = (enumeration orelse return Error.TypeError).find(text) orelse
        return Error.InvalidValue;
    return .{ .text = try gpa.dupe(u8, label.text), .place = label.place };
}

// ── Arrays ────────────────────────

fn toArray(gpa: Allocator, value: Value, element: Target, context: Context) Error![]Value {
    return switch (value) {
        .array => |elements| try castElements(gpa, elements, element, context),
        .text => |text| try parseArray(gpa, text, element),
        else => Error.TypeError,
    };
}

fn castElements(
    gpa: Allocator,
    elements: []const Value,
    target: Target,
    context: Context,
) Error![]Value {
    const results = try gpa.alloc(Value, elements.len);
    var count: usize = 0;
    errdefer {
        for (results[0..count]) |result| result.free(gpa);
        gpa.free(results);
    }
    for (results, elements) |*result, element| {
        // The elements of a list of lists have the type, not the lists.
        result.* = if (element == .array)
            .{ .array = try castElements(gpa, element.array, target, context) }
        else
            try cast(gpa, element, target, context);
        count += 1;
    }
    return results;
}

/// `{1,2,NULL}`. An element with quotes is always text.
pub fn parseArray(gpa: Allocator, text: []const u8, element: Target) Error![]Value {
    var scanner: Scanner = .{ .text = trimmed(text) };
    var shape: array_part.Shape = .{};
    const elements = try parseElements(gpa, &scanner, element, &shape, 0);
    errdefer {
        for (elements) |value| value.free(gpa);
        gpa.free(elements);
    }
    if (!scanner.isAtEnd()) return Error.InvalidValue;
    return elements;
}

fn parseElements(
    gpa: Allocator,
    scanner: *Scanner,
    target: Target,
    shape: *array_part.Shape,
    level: usize,
) Error![]Value {
    if (level == array_part.dimensions_max) return array_part.tooManyDimensions(level + 1);
    if (!scanner.take(array_start)) return Error.InvalidValue;
    var elements: std.ArrayList(Value) = .empty;
    errdefer {
        for (elements.items) |value| value.free(gpa);
        elements.deinit(gpa);
    }
    _ = scanner.skipBlanks();
    if (level == 0 and scanner.take(array_end)) return elements.toOwnedSlice(gpa);
    while (true) {
        _ = scanner.skipBlanks();
        try elements.ensureUnusedCapacity(gpa, 1);
        const is_list = scanner.peek() == array_start;
        if (is_list != shape.hasLists(level, is_list)) return Error.InvalidValue;
        elements.appendAssumeCapacity(if (is_list)
            .{ .array = try parseElements(gpa, scanner, target, shape, level + 1) }
        else
            try parseElement(gpa, scanner, target));
        _ = scanner.skipBlanks();
        if (scanner.take(array_end)) break;
        if (!scanner.take(',')) return Error.InvalidValue;
    }
    if (!shape.takesLength(level, elements.items.len)) return Error.InvalidValue;
    return elements.toOwnedSlice(gpa);
}

// The two that hold an array, with names so that no function has one of them alone.
pub const array_start = '{';
pub const array_end = '}';

fn parseElement(gpa: Allocator, scanner: *Scanner, target: Target) Error!Value {
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    const has_quotes = scanner.take('"');
    while (scanner.peek()) |character| {
        if (has_quotes) {
            if (character == '"') break;
        } else switch (character) {
            ',', array_end => break,
            array_start, '"' => return Error.InvalidValue,
            else => {},
        }
        scanner.at += 1;
        const is_escape = character == '\\';
        if (is_escape and scanner.isAtEnd()) return Error.InvalidValue;
        try text.append(gpa, if (is_escape) scanner.text[scanner.at] else character);
        if (is_escape) scanner.at += 1;
    }
    if (has_quotes) {
        if (!scanner.take('"')) return Error.InvalidValue;
        return cast(gpa, .{ .text = text.items }, target, .assignment);
    }
    const word = trimmed(text.items);
    if (word.len == 0) return Error.InvalidValue;
    if (std.ascii.eqlIgnoreCase(word, "NULL")) return .null_value;
    if (target.column_type == .untyped) return guess(gpa, word);
    return cast(gpa, .{ .text = word }, target, .assignment);
}

/// An element of an array whose elements have no known type.
fn guess(gpa: Allocator, word: []const u8) Error!Value {
    if (std.fmt.parseInt(i64, word, 10)) |integer| return .{ .integer = integer } else |_| {}
    if (std.fmt.parseFloat(f64, word)) |real| return .{ .real = real } else |_| {}
    return .{ .text = try gpa.dupe(u8, word) };
}

// ── The text of a value ────────────────────

/// The value as text, in the form that can be read back. NULL has none. The caller owns it.
pub fn format(gpa: Allocator, value: Value) error{OutOfMemory}![]u8 {
    return switch (value) {
        .null_value => unreachable,
        .integer => |v| std.fmt.allocPrint(gpa, "{d}", .{v}),
        .real => |v| formatReal(gpa, v),
        .boolean => |v| gpa.dupe(u8, if (v) "true" else "false"),
        .text, .citext, .tsvector, .tsquery, .json, .jsonb, .jsonpath => |text| {
            return gpa.dupe(u8, text);
        },
        .@"enum" => |label| gpa.dupe(u8, label.text),
        .blob => |bytes| std.fmt.allocPrint(gpa, "\\x{x}", .{bytes}),
        .date => |v| formatDate(gpa, v),
        .time => |v| formatTime(gpa, v),
        .timestamp => |v| formatTimestamp(gpa, v, ""),
        .timestamptz => |v| formatInstant(gpa, v, .shortest),
        .interval => |v| formatInterval(gpa, v),
        .numeric => |v| numeric_mod.format(gpa, v),
        .uuid => |v| formatUuid(gpa, v),
        .inet, .cidr => |v| network_mod.format(gpa, v, if (value == .cidr) .always else .if_needed),
        .array => |v| formatArray(gpa, v),
        .record => |v| record_mod.format(gpa, v),
        .range => |v| range_mod.format(gpa, v),
        .multirange => |v| range_mod.formatAll(gpa, v),
    };
}

/// A REAL of 4 bytes as one of 8. It has the digits that PostgreSQL shows: 0.1 stays 0.1.
pub fn ofShortReal(value: f32) f64 {
    var buffer: [64]u8 = undefined;
    const text = std.fmt.bufPrint(&buffer, "{e}", .{value}) catch
        unreachable; // SAFETY: a sign, nine digits and an exponent have room there.
    return std.fmt.parseFloat(f64, text) catch
        unreachable; // SAFETY: the text is a number.
}

/// The fewest digits that give the number back, with an exponent where PostgreSQL has one: `1e+15`
/// and `1e-05`, but `123456789012345` and `0.0001`.
fn formatReal(gpa: Allocator, value: f64) error{OutOfMemory}![]u8 {
    if (std.math.isNan(value)) return gpa.dupe(u8, "NaN");
    if (std.math.isInf(value)) return gpa.dupe(u8, if (value < 0) "-Infinity" else "Infinity");
    var buffer: [64]u8 = undefined;
    // SAFETY: the shortest text of an f64 has at most 24 characters.
    const text = std.fmt.bufPrint(&buffer, "{e}", .{value}) catch unreachable;
    const digits, const power = std.mem.cutScalarLast(u8, text, 'e').?;
    // SAFETY: that is how `{e}` ends.
    const exponent = std.fmt.parseInt(i32, power, 10) catch unreachable;
    if (exponent >= -4 and exponent < 15) return std.fmt.allocPrint(gpa, "{d}", .{value});
    const sign = if (exponent < 0) "-" else "+";
    return std.fmt.allocPrint(gpa, "{s}e{s}{d:0>2}", .{ digits, sign, @abs(exponent) });
}

pub fn formatDate(gpa: Allocator, days: i32) error{OutOfMemory}![]u8 {
    if (infinity.is(days)) return gpa.dupe(u8, infinity.textOf(days));
    return formatDay(gpa, days, "", "");
}

/// A date with a time behind it. The year before the year 1 is `0001 BC`, and the BC is the last.
fn formatDay(
    gpa: Allocator,
    days: i32,
    separator: []const u8,
    time: []const u8,
) error{OutOfMemory}![]u8 {
    const date = daysToDate(days);
    const is_ad = date.year > 0;
    const year: u32 = @intCast(if (is_ad) date.year else 1 - date.year);
    return std.fmt.allocPrint(
        gpa,
        "{d:0>4}-{d:0>2}-{d:0>2}{s}{s}{s}",
        .{ year, date.month, date.day, separator, time, if (is_ad) "" else " BC" },
    );
}

/// `HH:MM:SS`, and the fraction of the second if there is one.
pub fn formatTime(gpa: Allocator, micros: i64) error{OutOfMemory}![]u8 {
    assert(micros >= 0);
    const hours: u64 = @intCast(@divTrunc(micros, micros_per_hour));
    const minutes: u64 = @intCast(@rem(@divTrunc(micros, micros_per_minute), 60));
    const seconds: u64 = @intCast(@rem(@divTrunc(micros, micros_per_second), 60));
    const millionths: u64 = @intCast(@rem(micros, micros_per_second));
    var buffer: [7]u8 = undefined;
    // SAFETY: a point and six digits fill the buffer.
    const fraction = if (millionths == 0) "" else std.mem.trimEnd(
        u8,
        std.fmt.bufPrint(&buffer, ".{d:0>6}", .{millionths}) catch unreachable,
        "0",
    );
    return std.fmt.allocPrint(
        gpa,
        "{d:0>2}:{d:0>2}:{d:0>2}{s}",
        .{ hours, minutes, seconds, fraction },
    );
}

/// The zone comes before the BC of a year before the year 1.
fn formatTimestamp(gpa: Allocator, micros: i64, zone: []const u8) error{OutOfMemory}![]u8 {
    if (infinity.is(micros)) return gpa.dupe(u8, infinity.textOf(micros));
    const time = try formatTime(gpa, @mod(micros, micros_per_day));
    defer gpa.free(time);
    const with_zone = try std.mem.concat(gpa, u8, &.{ time, zone });
    defer gpa.free(with_zone);
    return formatDay(gpa, daysOf(micros), " ", with_zone);
}

/// What clocks in the zone of the session show, and how far they are ahead of UTC.
pub fn formatInstant(
    gpa: Allocator,
    instant: i64,
    form: time_zone.OffsetForm,
) error{OutOfMemory}![]u8 {
    if (infinity.is(instant)) return formatTimestamp(gpa, instant, "");
    const clock = time_zone.session.clockAt(@divFloor(instant, micros_per_second));
    var buffer: [time_zone.offset_text_max]u8 = undefined;
    const local = std.math.add(i64, instant, clock.offset()) catch
        return formatTimestamp(gpa, instant, "+00"); // At the end of all times.
    return formatTimestamp(gpa, local, time_zone.writeOffset(&buffer, clock.offset_s, form));
}

/// Such as `1 year 2 mons 3 days 04:05:06`.
pub fn formatInterval(gpa: Allocator, interval: Value.Interval) error{OutOfMemory}![]u8 {
    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(gpa);
    const parts = [_]struct { number: i32, unit: []const u8 }{
        .{ .number = @divTrunc(interval.months, 12), .unit = "year" },
        .{ .number = @rem(interval.months, 12), .unit = "mon" },
        .{ .number = interval.days, .unit = "day" },
    };
    var is_negative_before = false;
    for (parts) |part| {
        if (part.number == 0) continue;
        // After a negative part, a positive one has its sign, so that it is not read as negative.
        const sign = if (is_negative_before and part.number > 0) "+" else "";
        const plural = if (part.number == 1) "" else "s";
        try text.print(gpa, "{s}{d} {s}{s} ", .{ sign, part.number, part.unit, plural });
        is_negative_before = part.number < 0;
    }
    if (interval.micros == 0 and text.items.len > 0) {
        _ = text.pop(); // The blank at the end.
        return text.toOwnedSlice(gpa);
    }
    if (interval.micros < 0) try text.append(gpa, '-');
    if (interval.micros > 0 and is_negative_before) try text.append(gpa, '+');
    const time = try formatTime(gpa, @intCast(@abs(interval.micros)));
    defer gpa.free(time);
    try text.appendSlice(gpa, time);
    return text.toOwnedSlice(gpa);
}

pub fn formatUuid(gpa: Allocator, bytes: [16]u8) error{OutOfMemory}![]u8 {
    return std.fmt.allocPrint(gpa, "{x}-{x}-{x}-{x}-{x}", .{
        bytes[0..4], bytes[4..6], bytes[6..8], bytes[8..10], bytes[10..16],
    });
}

/// As `toExpr`, for a value of a column.
pub fn columnToExpr(
    arena: Allocator,
    value: Value,
    column: Target,
) error{OutOfMemory}!ast.Expr {
    const modifier = &column.modifier;
    const has_own_type = modifier.enumeration != null or modifier.composite != null;
    if (value == .null_value or !has_own_type) return toExpr(arena, value);
    const text = try arena.create(ast.Expr);
    text.* = .{ .string_literal = try format(arena, value) };
    const target = column.toAst().?;
    return .{ .cast = .{
        .expr = text,
        .target_type = target.data_type,
        .modifier = target.modifier,
    } };
}

/// An expression that has the value and the type of a variable, also for NULL.
pub fn variableToExpr(
    arena: Allocator,
    value: Value,
    target: Target,
) error{OutOfMemory}!ast.Expr {
    const type_name = target.withoutDomain().toAst() orelse return toExpr(arena, value);
    const own = try arena.create(ast.Expr);
    own.* = switch (value) {
        .integer, .real, .boolean, .blob, .null_value => try toExpr(arena, value),
        .text, .tsvector, .tsquery => |text| .{ .string_literal = text },
        .@"enum" => |label| .{ .string_literal = label.text },
        .array => |elements| .{ .string_literal = try formatArray(arena, elements) },
        else => .{ .string_literal = try format(arena, value) },
    };
    return .{ .cast = .{
        .expr = own,
        .target_type = type_name.data_type,
        .modifier = type_name.modifier,
    } };
}

/// An expression that has the value, and the type of it. The label of an enum is a text that takes
/// its type from its place, as an array and a range do.
pub fn toExpr(arena: Allocator, value: Value) error{OutOfMemory}!ast.Expr {
    const target: ast.DataType = switch (value) {
        .integer => |integer| return .{ .integer_literal = integer },
        .real => |real| return .{ .float_literal = real },
        .tsvector, .tsquery => |text| return .{ .string_literal = text },
        .blob => |bytes| return .{ .blob_literal = bytes },
        .null_value => return .null_literal,
        .boolean => |boolean| return .{ .boolean_literal = boolean },
        .array => |elements| return .{ .string_literal = try formatArray(arena, elements) },
        .record => |record| {
            const values = try arena.alloc(*const ast.Expr, record.values.len);
            for (values, record.values) |*to, field| {
                const own = try arena.create(ast.Expr);
                own.* = try toExpr(arena, field);
                to.* = own;
            }
            return .{ .record = .{ .names = record.names, .values = values } };
        },
        .@"enum" => |label| return .{ .string_literal = label.text },
        .range, .multirange => return .{ .string_literal = try format(arena, value) },
        .text => .type_text,
        .json => .type_json,
        .jsonpath => .type_jsonpath,
        .jsonb => .type_jsonb,
        .date => .type_date,
        .time => .type_time,
        .timestamp => .type_timestamp,
        .timestamptz => .type_timestamptz,
        .interval => .type_interval,
        .numeric => .type_numeric,
        .uuid => .type_uuid,
        .inet => .type_inet,
        .cidr => .type_cidr,
        .citext => .type_citext,
    };
    const text = try arena.create(ast.Expr);
    text.* = .{ .string_literal = if (value == .text) value.text else try format(arena, value) };
    return .{ .cast = .{ .expr = text, .target_type = target } };
}

pub fn formatArray(gpa: Allocator, elements: []const Value) error{OutOfMemory}![]u8 {
    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(gpa);
    try text.append(gpa, '{');
    for (elements, 0..) |element, i| {
        if (i > 0) try text.append(gpa, ',');
        switch (element) {
            .null_value => try text.appendSlice(gpa, "NULL"),
            .boolean => |v| try text.append(gpa, if (v) 't' else 'f'),
            else => {
                const element_text = try format(gpa, element);
                defer gpa.free(element_text);
                if (element != .array and needsQuotes(element_text)) {
                    try appendQuoted(gpa, &text, element_text);
                } else {
                    try text.appendSlice(gpa, element_text);
                }
            },
        }
    }
    try text.append(gpa, '}');
    return text.toOwnedSlice(gpa);
}

fn needsQuotes(text: []const u8) bool {
    if (text.len == 0 or std.ascii.eqlIgnoreCase(text, "NULL")) return true;
    return std.mem.findAny(u8, text, "{},\"\\ \t\r\n\x0b\x0c") != null;
}

fn appendQuoted(gpa: Allocator, text: *std.ArrayList(u8), element: []const u8) !void {
    try text.append(gpa, '"');
    for (element) |character| {
        if (character == '"' or character == '\\') try text.append(gpa, '\\');
        try text.append(gpa, character);
    }
    try text.append(gpa, '"');
}

// ── Tests ────────────────────────

const testing = std.testing;

const TextCase = struct { ColumnType, []const u8, ?[]const u8 };

// The answers are those of `text::type::text` in PostgreSQL 16.
const text_cases = [_]TextCase{
    .{ .integer, "12", "12" },
    .{ .integer, " -7 ", "-7" },
    .{ .integer, "+5", "5" },
    .{ .integer, "0x1F", "31" },
    .{ .integer, "1_000", "1000" },
    .{ .integer, "", null },
    .{ .integer, "abc", null },
    .{ .integer, "1.5", null },
    .{ .integer, "9223372036854775807", "9223372036854775807" },
    .{ .integer, "9223372036854775808", null },
    .{ .integer, "-9223372036854775808", "-9223372036854775808" },
    .{ .integer, "1e3", null },
    .{ .real, "1.5", "1.5" },
    .{ .real, " -2e3 ", "-2000" },
    .{ .real, ".5", "0.5" },
    .{ .real, "5.", "5" },
    .{ .real, "nan", "NaN" },
    .{ .real, "-Infinity", "-Infinity" },
    .{ .real, "1e999", null },
    .{ .real, "abc", null },
    .{ .real, "", null },
    .{ .real, "1_0", null },
    .{ .boolean, "t", "true" },
    .{ .boolean, "TRUE", "true" },
    .{ .boolean, "fa", "false" },
    .{ .boolean, " yes ", "true" },
    .{ .boolean, "n", "false" },
    .{ .boolean, "on", "true" },
    .{ .boolean, "of", "false" },
    .{ .boolean, "o", null },
    .{ .boolean, "1", "true" },
    .{ .boolean, "0", "false" },
    .{ .boolean, "2", null },
    .{ .boolean, "truee", null },
    .{ .boolean, "", null },
    .{ .numeric, "1.50", "1.50" },
    .{ .numeric, "-0.001", "-0.001" },
    .{ .numeric, "1e3", "1000" },
    .{ .numeric, "1.5e-3", "0.0015" },
    .{ .numeric, ".5", "0.5" },
    .{ .numeric, "5.", "5" },
    .{ .numeric, "+7", "7" },
    .{ .numeric, "abc", null },
    .{ .numeric, "1.2.3", null },
    .{ .numeric, "", null },
    .{ .numeric, "-", null },
    .{ .numeric, "1e", null },
    .{ .numeric, "12345678901234567890.123456789", "12345678901234567890.123456789" },
    .{ .date, "2024-03-15", "2024-03-15" },
    .{ .date, "2024-3-5", "2024-03-05" },
    .{ .date, "2024-03-15 10:20:30", "2024-03-15" },
    .{ .date, " 1970-01-01 ", "1970-01-01" },
    .{ .date, "0001-01-01", "0001-01-01" },
    .{ .date, "2024-02-30", null },
    .{ .date, "2023-02-29", null },
    .{ .date, "2024-02-29", "2024-02-29" },
    .{ .date, "2024-13-01", null },
    .{ .date, "not-a-date", null },
    .{ .date, "", null },
    .{ .date, "2024-03-15x", null },
    .{ .date, "1969-12-31", "1969-12-31" },
    .{ .time, "14:30:45", "14:30:45" },
    .{ .time, "14:30", "14:30:00" },
    .{ .time, "00:00:00.5", "00:00:00.5" },
    .{ .time, "12:34:56.123456", "12:34:56.123456" },
    .{ .time, "12:34:56.1234567", "12:34:56.123457" },
    .{ .time, "24:00:00", "24:00:00" },
    .{ .time, "24:00:01", null },
    .{ .time, "23:59:60.5", null },
    .{ .time, "25:00:00", null },
    .{ .time, "12:60", null },
    .{ .time, "12", null },
    .{ .time, "", null },
    .{ .time, "10:20:30Z", "10:20:30" },
    .{ .time, "1:2:3", "01:02:03" },
    .{ .timestamp, "2024-03-15 14:30:45", "2024-03-15 14:30:45" },
    .{ .timestamp, "2024-03-15T14:30:45.25", "2024-03-15 14:30:45.25" },
    .{ .timestamp, "2024-03-15", "2024-03-15 00:00:00" },
    .{ .timestamp, "1969-12-31 12:00:00.5", "1969-12-31 12:00:00.5" },
    .{ .timestamp, "2024-03-15 14:30:45+09", "2024-03-15 14:30:45" },
    .{ .timestamp, "2024-03-15 14:30:45 +09:30", "2024-03-15 14:30:45" },
    .{ .timestamp, "2024-03-15 14:30:45Z", "2024-03-15 14:30:45" },
    .{ .timestamp, "2024-03-15 24:00:00", "2024-03-16 00:00:00" },
    .{ .timestamp, "2024-03-15 ", "2024-03-15 00:00:00" },
    .{ .timestamp, "2024-03-15 14", null },
    .{ .timestamp, "2024-03-15 14:30:45 x", null },
    .{ .timestamp, "1900-01-01 00:00:01", "1900-01-01 00:00:01" },
    .{ .interval, "1 day", "1 day" },
    .{ .interval, "2 hours 30 minutes", "02:30:00" },
    .{ .interval, "1 year 2 mons 3 days 04:05:06", "1 year 2 mons 3 days 04:05:06" },
    .{ .interval, "-1 day", "-1 days" },
    .{ .interval, "-1 day 2:00", "-1 days +02:00:00" },
    .{ .interval, "1.5 hours", "01:30:00" },
    .{ .interval, "1.5 days", "1 day 12:00:00" },
    .{ .interval, "1.5 months", "1 mon 15 days" },
    .{ .interval, "1.5 years", "1 year 6 mons" },
    .{ .interval, "1 week", "7 days" },
    .{ .interval, "90 minutes", "01:30:00" },
    .{ .interval, "100:00:00", "100:00:00" },
    .{ .interval, "-00:00:01.5", "-00:00:01.5" },
    .{ .interval, "5", "00:00:05" },
    .{ .interval, "3 days ago", "-3 days" },
    .{ .interval, "1 fortnight", null },
    .{ .interval, "", null },
    .{ .interval, "1 day x", null },
    .{ .interval, "-14 months", "-1 years -2 mons" },
    .{ .interval, "1 mon -2 days", "1 mon -2 days" },
    .{ .interval, "250 ms", "00:00:00.25" },
    .{ .interval, "1.25 seconds", "00:00:01.25" },
    .{ .uuid, "550e8400-e29b-41d4-a716-446655440000", "550e8400-e29b-41d4-a716-446655440000" },
    .{ .uuid, "550E8400E29B41D4A716446655440000", "550e8400-e29b-41d4-a716-446655440000" },
    .{ .uuid, "{550e8400-e29b-41d4-a716-446655440000}", "550e8400-e29b-41d4-a716-446655440000" },
    .{ .uuid, "550e8400-e29b-41d4-a716", null },
    .{ .uuid, "not-a-uuid", null },
    .{ .uuid, "550e8400-e29b-41d4-a716-4466554400001", null },
    .{ .uuid, "5-50e8400e29b41d4a716446655440000", null },
    .{ .blob, "abc", "\\x616263" },
    .{ .blob, "\\x4142", "\\x4142" },
    .{ .blob, "\\x4", null },
    .{ .blob, "\\xzz", null },
    .{ .blob, "a\\\\b", "\\x615c62" },
    .{ .blob, "a\\101b", "\\x614162" },
    .{ .blob, "a\\9", null },
    .{ .json, "{\"a\": 1}", "{\"a\": 1}" },
    .{ .json, "[1,2]", "[1,2]" },
    .{ .json, "\"x\"", "\"x\"" },
    .{ .json, "5", "5" },
    .{ .json, "abc", null },
    .{ .json, "{a:1}", null },
    .{ .json, "", null },
};

test "text becomes a value and the value becomes text" {
    const gpa = testing.allocator;
    for (text_cases) |case| {
        const column_type, const input, const expected = case;
        errdefer std.debug.print("case: {t} '{s}'\n", .{ column_type, input });
        const target: Target = .{ .column_type = column_type };
        const value = cast(gpa, .{ .text = input }, target, .assignment) catch |err| {
            try testing.expect(err == Error.InvalidValue or err == Error.ValueOutOfRange);
            try testing.expectEqual(null, expected);
            continue;
        };
        defer value.free(gpa);
        const output = try format(gpa, value);
        defer gpa.free(output);
        try testing.expectEqualStrings(expected orelse return error.NoErrorFound, output);
    }
}

test "an old value converts only if it keeps everything" {
    const gpa = testing.allocator;
    const cases = [_]struct { ColumnType, Value, ?[]const u8 }{
        .{ .integer, .{ .text = " 12 " }, "12" },
        .{ .integer, .{ .text = "0" }, "0" },
        .{ .integer, .{ .text = "-7" }, "-7" },
        .{ .integer, .{ .text = "007" }, null },
        .{ .integer, .{ .text = "1.5" }, null },
        .{ .integer, .{ .real = 2 }, "2" },
        .{ .integer, .{ .real = 1.6 }, null },
        .{ .real, .{ .integer = 5 }, "5" },
        .{ .real, .{ .integer = (1 << 53) + 1 }, null },
        .{ .real, .{ .text = "1.50" }, "1.5" },
        .{ .real, .{ .text = "1e20" }, "1e+20" },
        .{ .real, .{ .text = "0.12345678901234567890" }, null },
        .{ .real, .{ .text = "00.5" }, null },
        .{ .real, .{ .text = "NaN" }, "NaN" },
        .{ .numeric, .{ .text = "0.50" }, "0.50" },
        .{ .numeric, .{ .text = "0123" }, null },
        .{ .numeric, .{ .real = 0.1 }, "0.1" },
        .{ .boolean, .{ .integer = 1 }, "true" },
        .{ .boolean, .{ .integer = 7 }, null },
        .{ .text, .{ .integer = 12 }, "12" },
        .{ .date, .{ .text = "2024-01-31" }, "2024-01-31" },
        .{ .date, .{ .text = "2024-01-31 10:00" }, null },
        .{ .timestamp, .{ .text = "2024-01-31" }, "2024-01-31 00:00:00" },
        .{ .timestamp, .{ .text = "2024-01-31 10:00+09" }, null },
        .{ .time, .{ .text = "10:20" }, "10:20:00" },
        .{ .blob, .{ .text = "a\\\\b" }, "\\x615c5c62" },
        .{ .blob, .{ .text = "\\x41" }, "\\x5c783431" },
    };
    for (cases) |case| {
        const column_type, const value, const expected = case;
        errdefer std.debug.print("case: {t} {any}\n", .{ column_type, value });
        const result = try withoutLoss(gpa, value, .{ .column_type = column_type }) orelse {
            try testing.expectEqual(null, expected);
            continue;
        };
        defer result.free(gpa);
        try testing.expect(isOfType(result, column_type));
        const output = try format(gpa, result);
        defer gpa.free(output);
        try testing.expectEqualStrings(expected orelse return error.NoErrorFound, output);
    }
}

test "arrays with a type for the elements" {
    const gpa = testing.allocator;
    const cases = [_]TextCase{
        .{ .integer, "{1, 2,NULL}", "{1,2,NULL}" },
        .{ .integer, "{ }", "{}" },
        .{ .integer, "{1,a}", null },
        .{ .integer, "{1,,2}", null },
        .{ .integer, "{1,2", null },
        .{ .integer, "1,2", null },
        .{ .integer, "{1,2}x", null },
        .{ .text, "{a, b c ,\"d,e\",\"\",\"NULL\"}", "{a,\"b c\",\"d,e\",\"\",\"NULL\"}" },
        .{ .text, "{\"a\\\"b\",c\\\\d}", "{\"a\\\"b\",\"c\\\\d\"}" },
        .{ .text, "{a\"b}", null },
        .{ .boolean, "{true,f}", "{t,f}" },
        .{ .date, "{2024-1-2}", "{2024-01-02}" },
        .{ .untyped, "{1,2.5,a}", "{1,2.5,a}" },
    };
    for (cases) |case| {
        const element, const input, const expected = case;
        errdefer std.debug.print("case: {t} '{s}'\n", .{ element, input });
        const target: Target = .{ .column_type = .array, .modifier = .{ .element = element } };
        const value = cast(gpa, .{ .text = input }, target, .assignment) catch |err| {
            try testing.expectEqual(Error.InvalidValue, err);
            try testing.expectEqual(null, expected);
            continue;
        };
        defer value.free(gpa);
        const output = try format(gpa, value);
        defer gpa.free(output);
        try testing.expectEqualStrings(expected orelse return error.NoErrorFound, output);
    }
}

test "a conversion that fails frees its memory" {
    const S = struct {
        fn run(gpa: Allocator) !void {
            const target: Target = .{ .column_type = .array, .modifier = .{ .element = .text } };
            const value = try cast(gpa, .{ .text = "{a,\"b c\",NULL}" }, target, .explicit);
            defer value.free(gpa);
            const copy = try cast(gpa, value, target, .assignment);
            defer copy.free(gpa);
            gpa.free(try format(gpa, copy));
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, S.run, .{});
}

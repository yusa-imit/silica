//! Values in the form that they have in the messages of PostgreSQL: which number a type has there,
//! and its text and binary formats.
//!
//! Reference: https://www.postgresql.org/docs/current/protocol-overview.html#PROTOCOL-FORMAT-CODES
//! and the send and receive functions of each type in PostgreSQL's src/backend/utils/adt.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const silica = @import("silica");
const array_part = silica.array_part;
const cast = silica.cast;
const infinity = silica.infinity;
const ObjectType = silica.catalog.ObjectType;
const Place = silica.hidden_column.Place;
const TypeModifier = silica.catalog.TypeModifier;
const Target = cast.Target;
const Network = silica.network.Network;
const numeric_mod = silica.numeric;
const extended = silica.extended;
const range_mod = silica.range;
const search_format = @import("search_format.zig");
const single_byte = silica.single_byte;
const Range = range_mod.Range;
const Value = silica.executor.Value;
const ColumnType = @FieldType(Target, "column_type");

pub const Format = enum(i16) { text = 0, binary = 1 };

pub const Error = cast.Error || error{
    /// A client sent a value in the binary format of a type that has none here.
    UnsupportedBinaryType,
    /// The bytes are not a value of their type.
    InvalidBinaryValue,
    /// The bytes are not UTF-8, or have a zero, which no text of PostgreSQL has.
    InvalidEncoding,
};

/// The numbers that PostgreSQL gives to its types, in `pg_type.dat`.
pub const oid = struct {
    pub const boolean = 16;
    pub const bytea = 17;
    pub const code = 18;
    pub const name = 19;
    pub const int8 = 20;
    pub const int2 = 21;
    pub const int4 = 23;
    pub const regproc = 24;
    pub const text = 25;
    pub const object_id = 26;
    pub const tid = 27;
    pub const xid = 28;
    pub const cid = 29;
    pub const json = 114;
    pub const float4 = 700;
    pub const float8 = 701;
    pub const unknown = 705;
    pub const bpchar = 1042;
    pub const varchar = 1043;
    pub const date = 1082;
    pub const time = 1083;
    pub const timestamp = 1114;
    pub const timestamptz = 1184;
    pub const interval = 1186;
    pub const numeric = 1700;
    pub const refcursor = 1790;
    pub const uuid = 2950;
    pub const inet = 869;
    pub const cidr = 650;
    pub const tsvector = 3614;
    pub const tsquery = 3615;
    pub const record = 2249;
    pub const records = 2287;
    pub const jsonb = 3802;
    pub const jsonpath = 4072;
};

/// The arrays that a client can send or get, with the types of their elements.
const arrays = base_arrays ++ arraysOfRanges() ++ arraysOfExtended();

const ArrayType = struct { array: i32, element: i32 };

fn arraysOfRanges() [2 * std.enums.values(range_mod.Kind).len]ArrayType {
    var result: [2 * std.enums.values(range_mod.Kind).len]ArrayType = undefined;
    for (std.enums.values(range_mod.Kind), 0..) |kind, i| {
        const numbers = kind.numbers();
        result[2 * i] = .{ .array = numbers.ranges, .element = numbers.range };
        result[2 * i + 1] = .{ .array = numbers.multiranges, .element = numbers.multirange };
    }
    return result;
}

fn arraysOfExtended() [std.enums.values(extended.Kind).len]ArrayType {
    var result: [std.enums.values(extended.Kind).len]ArrayType = undefined;
    for (&result, std.enums.values(extended.Kind)) |*to, kind| {
        const numbers = kind.numbers();
        to.* = .{ .array = numbers.array, .element = numbers.type };
    }
    return result;
}

const base_arrays = [_]ArrayType{
    .{ .array = 1000, .element = oid.boolean },
    .{ .array = 1001, .element = oid.bytea },
    .{ .array = 1016, .element = oid.int8 },
    .{ .array = 1005, .element = oid.int2 },
    .{ .array = 1007, .element = oid.int4 },
    .{ .array = 1002, .element = oid.code },
    .{ .array = 1003, .element = oid.name },
    .{ .array = 2201, .element = oid.refcursor },
    .{ .array = 1009, .element = oid.text },
    .{ .array = 1028, .element = oid.object_id },
    .{ .array = 1010, .element = oid.tid },
    .{ .array = 1011, .element = oid.xid },
    .{ .array = 1012, .element = oid.cid },
    .{ .array = 199, .element = oid.json },
    .{ .array = 1021, .element = oid.float4 },
    .{ .array = 1022, .element = oid.float8 },
    .{ .array = 1015, .element = oid.varchar },
    .{ .array = 1014, .element = oid.bpchar },
    .{ .array = 1182, .element = oid.date },
    .{ .array = 1183, .element = oid.time },
    .{ .array = 1115, .element = oid.timestamp },
    .{ .array = 1185, .element = oid.timestamptz },
    .{ .array = 1187, .element = oid.interval },
    .{ .array = 1231, .element = oid.numeric },
    .{ .array = 2951, .element = oid.uuid },
    .{ .array = 1041, .element = oid.inet },
    .{ .array = 651, .element = oid.cidr },
    .{ .array = 3807, .element = oid.jsonb },
    .{ .array = 4073, .element = oid.jsonpath },
    .{ .array = oid.records, .element = oid.record },
    .{ .array = 3643, .element = oid.tsvector },
    .{ .array = 3645, .element = oid.tsquery },
};

/// What a client is told about a type of silica.
pub fn oidOf(target: Target) i32 {
    return switch (target.column_type) {
        .integer => switch (target.modifier.precision) {
            0 => oid.int8,
            2 => oid.int2,
            4 => oid.int4,
            @backingInt(ObjectType.tid) => oid.tid,
            @backingInt(ObjectType.xid) => oid.xid,
            @backingInt(ObjectType.cid) => oid.cid,
            else => oid.object_id,
        },
        .real => oid.float8,
        .text => switch (target.modifier.precision) {
            0 => oid.text,
            TypeModifier.varchar => oid.varchar,
            TypeModifier.character => oid.bpchar,
            TypeModifier.name => oid.name,
            TypeModifier.code => oid.code,
            TypeModifier.place => oid.tid,
            TypeModifier.cursor => oid.refcursor,
            else => unreachable,
        },
        // The number of an enum is one that no client knows, and most read it as a text.
        .untyped, .@"enum", .citext => oid.text,
        // Clients that know a type of an extension ask for its number.
        .extended => if (target.extendedKind()) |kind|
            @intCast(kind.numbers().type)
        else
            oid.text,
        .blob => oid.bytea,
        .boolean => oid.boolean,
        .date => oid.date,
        .time => oid.time,
        .timestamp => oid.timestamp,
        .timestamptz => oid.timestamptz,
        .interval => oid.interval,
        .numeric => oid.numeric,
        .uuid => oid.uuid,
        .inet => oid.inet,
        .cidr => oid.cidr,
        .range, .multirange => @intCast(silica.system_types.numberOf(target) orelse oid.text),
        .json => oid.json,
        .jsonb => oid.jsonb,
        .jsonpath => oid.jsonpath,
        .tsvector => oid.tsvector,
        .tsquery => oid.tsquery,
        // So is that of a type for rows that has a name.
        .record => if (target.modifier.composite == null) oid.record else oid.text,
        .array => {
            const element = oidOf(target.element());
            for (arrays) |pair| if (pair.element == element) return pair.array;
            return oid.text;
        },
    };
}

/// The type of silica for a type that a client names. `untyped` if it says nothing about the value.
pub fn typeOf(type_oid: i32) Target {
    for (arrays) |pair| if (pair.array == type_oid) {
        const element = typeOf(pair.element);
        var array: Target = .{ .column_type = .array, .modifier = element.modifier };
        array.modifier.element = element.column_type;
        return array;
    };
    if (rangeOf(type_oid)) |target| return target;
    if (extended.Kind.ofNumber(@bitCast(type_oid))) |kind| return kind.target(0);
    switch (type_oid) {
        oid.int2 => return .{ .column_type = .integer, .modifier = .{ .precision = 2 } },
        oid.int4 => return .{ .column_type = .integer, .modifier = .{ .precision = 4 } },
        oid.object_id => return objectTarget(.oid),
        oid.tid => return objectTarget(.tid),
        oid.xid => return objectTarget(.xid),
        oid.cid => return objectTarget(.cid),
        oid.varchar => return textTarget(TypeModifier.varchar),
        oid.bpchar => return textTarget(TypeModifier.character),
        oid.name => return textTarget(TypeModifier.name),
        oid.code => return textTarget(TypeModifier.code),
        oid.refcursor => return textTarget(TypeModifier.cursor),
        else => {},
    }
    return .{ .column_type = switch (type_oid) {
        oid.boolean => .boolean,
        oid.bytea => .blob,
        oid.int8 => .integer,
        oid.float4, oid.float8 => .real,
        oid.text => .text,
        oid.date => .date,
        oid.time => .time,
        oid.timestamp => .timestamp,
        oid.timestamptz => .timestamptz,
        oid.interval => .interval,
        oid.numeric => .numeric,
        oid.uuid => .uuid,
        oid.inet => .inet,
        oid.cidr => .cidr,
        oid.json => .json,
        oid.jsonb => .jsonb,
        oid.jsonpath => .jsonpath,
        oid.record => .record,
        oid.tsvector => .tsvector,
        oid.tsquery => .tsquery,
        else => .untyped,
    } };
}

fn rangeOf(type_oid: i32) ?Target {
    return for (std.enums.values(range_mod.Kind)) |kind| {
        const numbers = kind.numbers();
        if (type_oid == numbers.range) break kind.range();
        if (type_oid == numbers.multirange) break kind.multirange();
    } else null;
}

fn textTarget(precision: u8) Target {
    return .{ .column_type = .text, .modifier = .{ .precision = precision } };
}

fn objectTarget(object: ObjectType) Target {
    return .{ .column_type = .integer, .modifier = .{ .precision = @backingInt(object) } };
}

/// The number that PostgreSQL has for the limits of a type, `pg_attribute.atttypmod`. -1 for none.
pub fn modifierOf(target: Target) i32 {
    return silica.system_types.limitsOf(target);
}

/// How many bytes a value has in memory in PostgreSQL, or -1 if that differs.
pub fn sizeOf(type_oid: i32) i16 {
    return switch (type_oid) {
        oid.boolean, oid.code => 1,
        oid.int2 => 2,
        oid.int4, oid.float4, oid.date, oid.object_id, oid.xid, oid.cid => 4,
        oid.tid => 6,
        oid.int8, oid.float8, oid.time, oid.timestamp, oid.timestamptz => 8,
        oid.interval, oid.uuid => 16,
        else => -1,
    };
}

// ── To the client ──

/// The bytes of a value for a column of the type `target`, or null for NULL. An error if the value
/// is not one of the type and cannot be made one without a loss. `arena` owns the result.
pub fn encode(arena: Allocator, value: Value, target: Target, format: Format) Error!?[]const u8 {
    if (value == .null_value) return null;
    const fitting = try fit(arena, value, target);
    var output: std.Io.Writer.Allocating = .init(arena);
    const is_text = format == .text or target.column_type == .untyped;
    if (is_text) return try textOf(arena, fitting);
    writeBinary(arena, &output.writer, fitting, target) catch |err| switch (err) {
        error.WriteFailed => return error.OutOfMemory,
        else => |other| return other,
    };
    return output.written();
}

fn fit(arena: Allocator, value: Value, target: Target) Error!Value {
    if (value == .null_value) return value; // An element of an array.
    if (target.column_type == .untyped) {
        return if (value == .text) value else .{ .text = try textOf(arena, value) };
    }
    if (!cast.isOfType(value, target.column_type)) {
        return try cast.withoutLoss(arena, value, target) orelse error.TypeError;
    }
    // Silica computes with eight bytes, also where the client was told that there are less.
    if (value == .integer) return cast.cast(arena, value, target, .assignment);
    if (value == .text and target.hasCharacters()) {
        return .{ .text = try padded(arena, value.text, target.modifier.length) };
    }
    if (value != .array) return value;
    const elements = try arena.alloc(Value, value.array.len);
    for (elements, value.array) |*to, element| {
        // The elements of a list of lists have the type, not the lists.
        to.* = try fit(arena, element, if (element == .array) target else target.element());
    }
    return .{ .array = elements };
}

/// The value of a CHAR(length_min) as PostgreSQL has it, with spaces at the end.
fn padded(arena: Allocator, text: []const u8, length_min: u32) error{OutOfMemory}![]const u8 {
    var length: u32 = 0;
    for (text) |byte| {
        if (byte & 0xc0 != 0x80) length += 1; // The first byte of a character.
    }
    if (length >= length_min) return text;
    const bytes = try arena.alloc(u8, text.len + length_min - length);
    @memcpy(bytes[0..text.len], text);
    @memset(bytes[text.len..], ' ');
    return bytes;
}

/// The answer of the output function of the type in PostgreSQL.
pub fn textOf(arena: Allocator, value: Value) error{OutOfMemory}![]const u8 {
    return switch (value) {
        .boolean => |is_true| if (is_true) "t" else "f",
        .text => |text| text,
        else => cast.format(arena, value),
    };
}

const WriteError = Error || std.Io.Writer.Error;

fn writeBinary(
    arena: Allocator,
    writer: *std.Io.Writer,
    value: Value,
    target: Target,
) WriteError!void {
    switch (value) {
        .null_value => unreachable, // The length says that it is NULL.
        .integer => |integer| switch (target.modifier.precision) {
            0 => try writer.writeInt(i64, integer, .big),
            2 => try writer.writeInt(i16, @intCast(integer), .big), // `fit` has looked.
            4 => try writer.writeInt(i32, @intCast(integer), .big),
            else => try writer.writeInt(u32, @intCast(integer), .big),
        },
        .real => |real| try writer.writeInt(u64, @bitCast(real), .big),
        .boolean => |is_true| try writer.writeByte(@intFromBool(is_true)),
        .text => |text| try writeText(writer, text, target),
        .citext, .json, .blob => |bytes| try writer.writeAll(bytes),
        .extended => |bytes| try extended.writeBinary(writer, bytes),
        .@"enum" => |label| try writer.writeAll(label.text),
        .jsonb, .jsonpath => |text| {
            try writer.writeByte(json_version);
            try writer.writeAll(text);
        },
        .date => |days| {
            const since_2000 = if (infinity.is(days))
                days
            else
                std.math.sub(i32, days, days_to_2000) catch return error.ValueOutOfRange;
            try writer.writeInt(i32, since_2000, .big);
        },
        .time => |micros| try writer.writeInt(i64, micros, .big),
        .timestamp, .timestamptz => |micros| {
            const since_2000 = if (infinity.is(micros))
                micros
            else
                std.math.sub(i64, micros, micros_to_2000) catch return error.ValueOutOfRange;
            try writer.writeInt(i64, since_2000, .big);
        },
        .interval => |interval| {
            try writer.writeInt(i64, interval.micros, .big);
            try writer.writeInt(i32, interval.days, .big);
            try writer.writeInt(i32, interval.months, .big);
        },
        .numeric => |numeric| try writeNumeric(writer, numeric),
        .uuid => |bytes| try writer.writeAll(&bytes),
        .range => |range| try writeRange(arena, writer, range, target),
        .multirange => |ranges| {
            const kind = target.rangeKind() orelse return error.UnsupportedBinaryType;
            try writer.writeInt(i32, @intCast(ranges.len), .big);
            for (ranges) |*range| {
                try writeField(arena, writer, .{ .range = range }, kind.range());
            }
        },
        .inet, .cidr => |network| try writeNetwork(writer, network, value == .cidr),
        .array => |elements| try writeArray(arena, writer, elements, target),
        .record => |record| {
            if (target.modifier.composite == null) {
                return writeRecord(arena, writer, record.values);
            }
            try writer.writeAll(try textOf(arena, value));
        },
        .tsvector => |text| try search_format.writeVector(arena, writer, text),
        .tsquery => |text| try search_format.writeQuery(arena, writer, text),
    }
}

fn writeText(writer: *std.Io.Writer, text: []const u8, target: Target) WriteError!void {
    switch (target.modifier.precision) {
        TypeModifier.place => {
            const place = Place.parse(text) orelse return error.InvalidBinaryValue;
            try writer.writeInt(u32, place.block, .big);
            try writer.writeInt(u16, place.offset, .big);
        },
        TypeModifier.code => try writer.writeByte(single_byte.byteOf(text)),
        else => try writer.writeAll(text),
    }
}

/// What the first byte of a range says of it.
const RangeFlags = packed struct(u8) {
    is_empty: bool = false,
    has_lower: bool = false,
    has_upper: bool = false,
    is_open_below: bool = false,
    is_open_above: bool = false,
    unused: u3 = 0,
};

/// The flags, and the ends that there are, each with its length before it.
fn writeRange(
    arena: Allocator,
    writer: *std.Io.Writer,
    range: *const Range,
    target: Target,
) WriteError!void {
    const kind = target.rangeKind() orelse return error.UnsupportedBinaryType;
    if (range.is_empty) return writer.writeByte(@bitCast(RangeFlags{ .is_empty = true }));
    try writer.writeByte(@bitCast(RangeFlags{
        .has_lower = range.has_lower,
        .has_upper = range.has_upper,
        .is_open_below = range.lower == .null_value,
        .is_open_above = range.upper == .null_value,
    }));
    for ([_]Value{ range.lower, range.upper }) |end| {
        if (end != .null_value) try writeField(arena, writer, end, kind.element());
    }
}

/// What PostgreSQL has for the two kinds of addresses, whatever the system calls them.
const family_v4 = 2;
const family_v6 = 3;

fn writeNetwork(writer: *std.Io.Writer, network: Network, is_cidr: bool) std.Io.Writer.Error!void {
    const bytes = network.bytes();
    const family: u8 = if (network.is_v6) family_v6 else family_v4;
    try writer.writeAll(&.{ family, network.prefix, @intFromBool(is_cidr), @intCast(bytes.len) });
    try writer.writeAll(bytes);
}

fn readNetwork(bytes: []const u8, is_cidr: bool) error{InvalidBinaryValue}!Network {
    if (bytes.len < 4) return error.InvalidBinaryValue;
    var network: Network = .{ .is_v6 = bytes[0] == family_v6, .prefix = bytes[1] };
    const address = bytes[4..];
    const is_known = bytes[0] == family_v4 or bytes[0] == family_v6;
    if (!is_known or address.len != network.bytes().len) return error.InvalidBinaryValue;
    if (network.prefix > network.width()) return error.InvalidBinaryValue;
    @memcpy(network.address[0..address.len], address);
    if (is_cidr and !network.eql(network.masked())) return error.InvalidBinaryValue;
    return network;
}

/// The first byte of a JSONB value.
const json_version = 1;

/// PostgreSQL counts from 2000-01-01, silica from 1970-01-01.
const days_to_2000 = 10_957;
const micros_to_2000 = days_to_2000 * micros_per_day;

const micros_per_day: i64 = 24 * 60 * 60 * 1_000_000;

/// The digits go in groups of four, from the decimal point to both sides.
fn writeNumeric(writer: *std.Io.Writer, numeric: Value.Numeric) std.Io.Writer.Error!void {
    if (!numeric.isFinite()) {
        const sign: NumericSign = switch (numeric.kind) {
            .infinity => .infinity,
            .minus_infinity => .minus_infinity,
            else => .nan,
        };
        try writer.writeInt(i32, 0, .big); // No groups, and no weight.
        try writer.writeInt(u16, @backingInt(sign), .big);
        // PostgreSQL sends a scale of 32 with an infinite number. It means nothing.
        return writer.writeInt(u16, if (sign == .nan) 0 else 0x20, .big);
    }
    var buffer: [21]u8 = undefined;
    const groups: numeric_mod.Groups = .of(numeric, &buffer);
    const sign: NumericSign = if (numeric.isNegative()) .negative else .positive;
    try writer.writeInt(u16, @intCast(groups.count()), .big);
    try writer.writeInt(i16, @intCast(groups.weight), .big);
    try writer.writeInt(u16, @backingInt(sign), .big);
    try writer.writeInt(u16, numeric.scale, .big);
    for (0..groups.count()) |i| try writer.writeInt(u16, groups.at(i), .big);
}

const NumericSign = enum(u16) {
    positive = 0,
    negative = 0x4000,
    nan = 0xc000,
    infinity = 0xd000,
    minus_infinity = 0xf000,
};

fn writeArray(
    arena: Allocator,
    writer: *std.Io.Writer,
    elements: []const Value,
    target: Target,
) WriteError!void {
    const dimensions = array_part.dimensionsOf(elements);
    try writer.writeInt(i32, @intCast(dimensions), .big);
    try writer.writeInt(i32, @intFromBool(hasNull(elements)), .big);
    try writer.writeInt(i32, oidOf(target.element()), .big);
    var inner = elements;
    for (0..dimensions) |i| {
        if (i > 0) inner = inner[0].array;
        try writer.writeInt(i32, @intCast(inner.len), .big);
        try writer.writeInt(i32, 1, .big); // The index of the first element
    }
    return writeElements(arena, writer, elements, target.element());
}

fn hasNull(elements: []const Value) bool {
    return for (elements) |value| {
        if (value == .null_value or (value == .array and hasNull(value.array))) break true;
    } else false;
}

/// The elements of all dimensions, one after the other.
fn writeElements(
    arena: Allocator,
    writer: *std.Io.Writer,
    elements: []const Value,
    element: Target,
) WriteError!void {
    for (elements) |value| {
        if (value == .null_value) {
            try writer.writeInt(i32, -1, .big);
            continue;
        }
        if (value == .array) {
            try writeElements(arena, writer, value.array, element);
            continue;
        }
        try writeField(arena, writer, value, element);
    }
}

/// The value with its length before it.
fn writeField(
    arena: Allocator,
    writer: *std.Io.Writer,
    value: Value,
    target: Target,
) WriteError!void {
    var bytes: std.Io.Writer.Allocating = .init(arena);
    try writeBinary(arena, &bytes.writer, value, target);
    try writer.writeInt(i32, @intCast(bytes.written().len), .big);
    try writer.writeAll(bytes.written());
}

fn writeRecord(
    arena: Allocator,
    writer: *std.Io.Writer,
    fields: []const Value,
) WriteError!void {
    try writer.writeInt(i32, @intCast(fields.len), .big);
    for (fields) |field| {
        const target: Target = .ofValue(field);
        try writer.writeInt(i32, oidOf(target), .big);
        if (field == .null_value) {
            try writer.writeInt(i32, -1, .big);
            continue;
        }
        try writeField(arena, writer, field, target);
    }
}

// ── From the client ──

/// The value of a parameter. `type_oid` is the type that the client gave it, or was told.
/// `arena` owns the result.
pub fn decode(arena: Allocator, bytes: []const u8, type_oid: i32, format: Format) Error!Value {
    const target = typeOf(type_oid);
    const value: Value = if (format == .binary)
        try readBinary(arena, bytes, type_oid)
    else switch (target.column_type) {
        .text, .untyped => .{ .text = try checkedText(bytes) },
        else => try cast.cast(arena, .{ .text = bytes }, target, .explicit),
    };
    return silica.hidden_column.placesAsTexts(arena, value, target);
}

fn readRangeOrMore(arena: Allocator, bytes: []const u8, target: Target) Error!Value {
    if (target.column_type == .multirange) return readRanges(arena, bytes, target);
    const range = try readRange(arena, bytes, target);
    return .{ .range = try range.dupe(arena) };
}

fn readBinary(arena: Allocator, bytes: []const u8, type_oid: i32) Error!Value {
    for (arrays) |pair| if (pair.array == type_oid) return readArray(arena, bytes, pair.element);
    if (rangeOf(type_oid)) |target| return readRangeOrMore(arena, bytes, target);
    if (extended.Kind.ofNumber(@bitCast(type_oid))) |kind| {
        return .{ .extended = try extended.readBinary(arena, bytes, kind, 0) };
    }
    return switch (type_oid) {
        oid.int2 => .{ .integer = try readInt(i16, bytes) },
        oid.int4 => .{ .integer = try readInt(i32, bytes) },
        oid.int8 => .{ .integer = try readInt(i64, bytes) },
        oid.object_id, oid.xid, oid.cid => .{ .integer = try readInt(u32, bytes) },
        // The block, and the place in it.
        oid.tid => .{ .integer = try readInt(u48, bytes) },
        oid.float4 => .{ .real = @as(f32, @bitCast(try readInt(u32, bytes))) },
        oid.float8 => .{ .real = @bitCast(try readInt(u64, bytes)) },
        oid.boolean => .{ .boolean = try readInt(u8, bytes) != 0 },
        0,
        oid.text,
        oid.varchar,
        oid.bpchar,
        oid.name,
        oid.refcursor,
        oid.unknown,
        oid.json,
        => .{ .text = try checkedText(bytes) },
        oid.code => {
            if (bytes.len != 1) return invalid;
            const buffer = try arena.create([single_byte.text_len_max]u8);
            return .{ .text = single_byte.textOf(bytes[0], buffer) };
        },
        oid.jsonb, oid.jsonpath => {
            if (bytes.len == 0 or bytes[0] != json_version) return error.InvalidBinaryValue;
            return .{ .text = try checkedText(bytes[1..]) };
        },
        oid.bytea => .{ .blob = bytes },
        oid.uuid => .{ .uuid = if (bytes.len == 16) bytes[0..16].* else return invalid },
        oid.inet => .{ .inet = try readNetwork(bytes, false) },
        oid.cidr => .{ .cidr = try readNetwork(bytes, true) },
        oid.tsvector => .{ .tsvector = try search_format.readVector(arena, bytes) },
        oid.tsquery => .{ .tsquery = try search_format.readQuery(arena, bytes) },
        oid.date => .{ .date = try readDate(bytes) },
        oid.time => {
            const micros = try readInt(i64, bytes);
            if (micros < 0 or micros > micros_per_day) return error.ValueOutOfRange;
            return .{ .time = micros };
        },
        oid.timestamp, oid.timestamptz => {
            const since_2000 = try readInt(i64, bytes);
            const micros = if (infinity.is(since_2000))
                since_2000
            else
                try cast.inRange(std.math.add(i64, since_2000, micros_to_2000) catch
                    return error.ValueOutOfRange);
            if (type_oid == oid.timestamp) return .{ .timestamp = micros };
            return .{ .timestamptz = micros };
        },
        oid.interval => {
            if (bytes.len != 16) return invalid;
            return .{ .interval = .{
                .micros = try readInt(i64, bytes[0..8]),
                .days = try readInt(i32, bytes[8..12]),
                .months = try readInt(i32, bytes[12..16]),
            } };
        },
        oid.numeric => .{ .numeric = try readNumeric(arena, bytes) },
        else => error.UnsupportedBinaryType,
    };
}

fn readDate(bytes: []const u8) Error!i32 {
    const since_2000 = try readInt(i32, bytes);
    if (infinity.is(since_2000)) return since_2000;
    const days = std.math.add(i32, since_2000, days_to_2000) catch return error.ValueOutOfRange;
    if (days < cast.day_first or days > cast.day_last) return error.ValueOutOfRange;
    return days;
}

fn readRange(arena: Allocator, bytes: []const u8, target: Target) Error!Range {
    const kind = target.rangeKind().?;
    if (bytes.len == 0) return invalid;
    const flags: RangeFlags = @bitCast(bytes[0]);
    if (flags.is_empty) return .empty;
    var range: Range = .{ .has_lower = flags.has_lower, .has_upper = flags.has_upper };
    var reader: std.Io.Reader = .fixed(bytes[1..]);
    const element_oid = oidOf(kind.element());
    if (!flags.is_open_below) range.lower = try readField(arena, &reader, element_oid);
    if (!flags.is_open_above) range.upper = try readField(arena, &reader, element_oid);
    if (reader.bufferedLen() > 0) return invalid;
    return .init(kind, range);
}

fn readRanges(arena: Allocator, bytes: []const u8, target: Target) Error!Value {
    var reader: std.Io.Reader = .fixed(bytes);
    const count = reader.takeInt(i32, .big) catch return invalid;
    // Each range has its length and its flags.
    if (count < 0 or count > bytes.len / 5) return invalid;
    const ranges = try arena.alloc(Range, @intCast(count));
    for (ranges) |*range| {
        const length = reader.takeInt(u32, .big) catch return invalid;
        const own_bytes = reader.take(length) catch return invalid;
        range.* = try readRange(arena, own_bytes, target);
    }
    if (reader.bufferedLen() > 0) return invalid;
    return .{ .multirange = try range_mod.joined(arena, ranges) };
}

/// A value with its length before it, which cannot be NULL.
fn readField(arena: Allocator, reader: *std.Io.Reader, type_oid: i32) Error!Value {
    const length = reader.takeInt(u32, .big) catch return invalid;
    const bytes = reader.take(length) catch return invalid;
    return readBinary(arena, bytes, type_oid);
}

fn checkedText(bytes: []const u8) error{InvalidEncoding}![]const u8 {
    const has_zero = std.mem.findScalar(u8, bytes, 0) != null;
    if (has_zero or !std.unicode.utf8ValidateSlice(bytes)) return error.InvalidEncoding;
    return bytes;
}

const invalid = error.InvalidBinaryValue;

fn readInt(comptime Int: type, bytes: []const u8) error{InvalidBinaryValue}!Int {
    const size = @divExact(@typeInfo(Int).int.bits, 8);
    if (bytes.len != size) return invalid;
    return std.mem.readInt(Int, bytes[0..size], .big);
}

fn readNumeric(arena: Allocator, bytes: []const u8) Error!Value.Numeric {
    const header_size = 8;
    if (bytes.len < header_size) return invalid;
    const group_count: usize = try readInt(u16, bytes[0..2]);
    const weight = try readInt(i16, bytes[2..4]);
    const sign = try readInt(u16, bytes[4..6]);
    const scale = try readInt(u16, bytes[6..8]);
    if (bytes.len != header_size + group_count * 2) return invalid;
    switch (std.enums.fromInt(NumericSign, sign) orelse return invalid) {
        .positive, .negative => {},
        .nan => return .nan,
        .infinity => return .infinity,
        .minus_infinity => return .minus_infinity,
    }
    if (scale > numeric_mod.scale_max) return invalid;

    // The digits of all groups, then zeros up to the last decimal, or without what is behind it.
    var digits: std.ArrayList(u8) = .empty;
    for (0..group_count) |i| {
        const group = try readInt(u16, bytes[header_size + i * 2 ..][0..2]);
        if (group > 9999) return invalid;
        try digits.print(arena, "{d:0>4}", .{group});
    }
    const last_place = (@as(i64, weight) - @as(i64, @intCast(group_count)) + 1) * 4;
    const missing = last_place + scale;
    if (missing >= 0) {
        if (missing > numeric_mod.stored_digits_max) return error.ValueOutOfRange;
        try digits.appendNTimes(arena, '0', @intCast(missing));
    } else digits.items.len -|= @intCast(-missing);
    return numeric_mod.ofDigits(arena, sign != 0, digits.items, scale);
}

fn readArray(arena: Allocator, bytes: []const u8, element_oid: i32) Error!Value {
    var reader: std.Io.Reader = .fixed(bytes);
    const dimensions = reader.takeInt(i32, .big) catch return invalid;
    _ = reader.takeInt(i32, .big) catch return invalid; // Whether there are NULLs
    const own_oid = reader.takeInt(i32, .big) catch return invalid;
    if (own_oid != element_oid) return invalid;
    if (dimensions == 0) return .{ .array = &.{} };
    if (dimensions < 0 or dimensions > array_part.dimensions_max) return invalid;

    var lengths: [array_part.dimensions_max]usize = undefined;
    var count: usize = 1;
    for (lengths[0..@intCast(dimensions)]) |*length| {
        const number = reader.takeInt(i32, .big) catch return invalid;
        _ = reader.takeInt(i32, .big) catch return invalid; // The index of the first element
        if (number < 0) return invalid;
        length.* = @intCast(number);
        count *|= length.*;
    }
    // Each element has at least its length.
    if (count > bytes.len / 4) return invalid;
    if (count == 0) return .{ .array = &.{} };
    const elements = try readElements(arena, &reader, lengths[0..@intCast(dimensions)], own_oid);
    if (reader.bufferedLen() > 0) return invalid;
    return .{ .array = elements };
}

fn readElements(
    arena: Allocator,
    reader: *std.Io.Reader,
    lengths: []const usize,
    element_oid: i32,
) Error![]const Value {
    const elements = try arena.alloc(Value, lengths[0]);
    for (elements) |*element| {
        if (lengths.len > 1) {
            element.* = .{ .array = try readElements(arena, reader, lengths[1..], element_oid) };
            continue;
        }
        const length = reader.takeInt(i32, .big) catch return invalid;
        if (length == -1) {
            element.* = .null_value;
            continue;
        }
        if (length < 0) return invalid;
        const own_bytes = reader.take(@intCast(length)) catch return invalid;
        element.* = try readBinary(arena, own_bytes, element_oid);
    }
    return elements;
}

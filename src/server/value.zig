//! Values in the form that they have in the messages of PostgreSQL: which number a type has there,
//! and its text and binary formats.
//!
//! Reference: https://www.postgresql.org/docs/current/protocol-overview.html#PROTOCOL-FORMAT-CODES
//! and the send and receive functions of each type in PostgreSQL's src/backend/utils/adt.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const silica = @import("silica");
const cast = silica.cast;
const Target = cast.Target;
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
    pub const name = 19;
    pub const int8 = 20;
    pub const int2 = 21;
    pub const int4 = 23;
    pub const text = 25;
    pub const object_id = 26;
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
    pub const uuid = 2950;
    pub const tsvector = 3614;
    pub const tsquery = 3615;
    pub const jsonb = 3802;
};

/// The arrays that a client can send or get, with the types of their elements.
const arrays = [_]struct { array: i32, element: i32 }{
    .{ .array = 1000, .element = oid.boolean },
    .{ .array = 1001, .element = oid.bytea },
    .{ .array = 1016, .element = oid.int8 },
    .{ .array = 1005, .element = oid.int2 },
    .{ .array = 1007, .element = oid.int4 },
    .{ .array = 1009, .element = oid.text },
    .{ .array = 199, .element = oid.json },
    .{ .array = 1021, .element = oid.float4 },
    .{ .array = 1022, .element = oid.float8 },
    .{ .array = 1015, .element = oid.varchar },
    .{ .array = 1182, .element = oid.date },
    .{ .array = 1183, .element = oid.time },
    .{ .array = 1115, .element = oid.timestamp },
    .{ .array = 1185, .element = oid.timestamptz },
    .{ .array = 1187, .element = oid.interval },
    .{ .array = 1231, .element = oid.numeric },
    .{ .array = 2951, .element = oid.uuid },
    .{ .array = 3807, .element = oid.jsonb },
};

/// What a client is told about a type of silica.
pub fn oidOf(target: Target) i32 {
    return switch (target.column_type) {
        .integer => oid.int8,
        .real => oid.float8,
        .text, .untyped => oid.text,
        .blob => oid.bytea,
        .boolean => oid.boolean,
        .date => oid.date,
        .time => oid.time,
        .timestamp => oid.timestamp,
        .interval => oid.interval,
        .numeric => oid.numeric,
        .uuid => oid.uuid,
        .json => oid.json,
        .jsonb => oid.jsonb,
        .tsvector => oid.tsvector,
        .tsquery => oid.tsquery,
        .array => {
            const element = oidOf(.{ .column_type = target.modifier.element });
            for (arrays) |pair| if (pair.element == element) return pair.array;
            return oid.text;
        },
    };
}

/// The type of silica for a type that a client names. `untyped` if it says nothing about the value.
pub fn typeOf(type_oid: i32) Target {
    for (arrays) |pair| if (pair.array == type_oid) return .{
        .column_type = .array,
        .modifier = .{ .element = typeOf(pair.element).column_type },
    };
    return .{ .column_type = switch (type_oid) {
        oid.boolean => .boolean,
        oid.bytea => .blob,
        oid.int2, oid.int4, oid.int8, oid.object_id => .integer,
        oid.float4, oid.float8 => .real,
        oid.text, oid.varchar, oid.bpchar, oid.name => .text,
        oid.date => .date,
        oid.time => .time,
        oid.timestamp, oid.timestamptz => .timestamp,
        oid.interval => .interval,
        oid.numeric => .numeric,
        oid.uuid => .uuid,
        oid.json => .json,
        oid.jsonb => .jsonb,
        oid.tsvector => .tsvector,
        oid.tsquery => .tsquery,
        else => .untyped,
    } };
}

/// How many bytes a value has in memory in PostgreSQL, or -1 if that differs.
pub fn sizeOf(type_oid: i32) i16 {
    return switch (type_oid) {
        oid.boolean => 1,
        oid.int2 => 2,
        oid.int4, oid.float4, oid.date, oid.object_id => 4,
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
    if (target.column_type == .untyped) {
        return if (value == .text) value else .{ .text = try textOf(arena, value) };
    }
    if (!cast.isOfType(value, target.column_type)) {
        return try cast.withoutLoss(arena, value, target) orelse error.TypeError;
    }
    if (value != .array) return value;
    const elements = try arena.alloc(Value, value.array.len);
    for (elements, value.array) |*to, element| {
        to.* = try fit(arena, element, .{ .column_type = target.modifier.element });
    }
    return .{ .array = elements };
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
        .integer => |integer| try writer.writeInt(i64, integer, .big),
        .real => |real| try writer.writeInt(u64, @bitCast(real), .big),
        .boolean => |is_true| try writer.writeByte(@intFromBool(is_true)),
        .text, .json => |text| try writer.writeAll(text),
        .jsonb => |text| {
            try writer.writeByte(jsonb_version);
            try writer.writeAll(text);
        },
        .blob => |bytes| try writer.writeAll(bytes),
        .date => |days| {
            const since_2000 = std.math.sub(i32, days, days_to_2000) catch
                return error.ValueOutOfRange;
            try writer.writeInt(i32, since_2000, .big);
        },
        .time => |micros| try writer.writeInt(i64, micros, .big),
        .timestamp => |micros| {
            const since_2000 = std.math.sub(i64, micros, micros_to_2000) catch
                return error.ValueOutOfRange;
            try writer.writeInt(i64, since_2000, .big);
        },
        .interval => |interval| {
            try writer.writeInt(i64, interval.micros, .big);
            try writer.writeInt(i32, interval.days, .big);
            try writer.writeInt(i32, interval.months, .big);
        },
        .numeric => |numeric| try writeNumeric(writer, numeric),
        .uuid => |bytes| try writer.writeAll(&bytes),
        .array => |elements| try writeArray(arena, writer, elements, target),
        .tsvector, .tsquery => return error.UnsupportedBinaryType,
    }
}

/// The first byte of a JSONB value.
const jsonb_version = 1;

/// PostgreSQL counts from 2000-01-01, silica from 1970-01-01.
const days_to_2000 = 10_957;
const micros_to_2000 = days_to_2000 * micros_per_day;

const micros_per_day: i64 = 24 * 60 * 60 * 1_000_000;

/// The digits go in groups of four, from the decimal point to both sides.
fn writeNumeric(writer: *std.Io.Writer, numeric: Value.Numeric) std.Io.Writer.Error!void {
    var groups: [group_count_max]i16 = undefined;
    var group_count: usize = 0;
    // Fill the last group behind the point with zeros. The product has at most 42 digits.
    const padding = (group_digits - numeric.scale % group_digits) % group_digits;
    var rest: u256 = @abs(numeric.value);
    rest *= std.math.pow(u256, 10, padding);
    while (rest > 0) : (group_count += 1) {
        groups[group_count] = @intCast(rest % group_base);
        rest /= group_base;
    }
    const groups_behind_point = (numeric.scale + padding) / group_digits;
    const zeros = for (groups[0..group_count], 0..) |group, i| {
        if (group != 0) break i;
    } else group_count;

    const weight = @as(i32, @intCast(group_count)) - @as(i32, groups_behind_point) - 1;
    try writer.writeInt(i16, @intCast(group_count - zeros), .big);
    try writer.writeInt(i16, if (group_count == 0) 0 else @intCast(weight), .big);
    try writer.writeInt(u16, if (numeric.value < 0) numeric_negative else 0, .big);
    try writer.writeInt(u16, numeric.scale, .big);
    while (group_count > zeros) {
        group_count -= 1;
        try writer.writeInt(i16, groups[group_count], .big);
    }
}

const group_digits = 4;
const group_base = 10_000;
/// An i128 has at most 39 digits, and up to 3 zeros can come behind them.
const group_count_max = 11;
const numeric_negative = 0x4000;

fn writeArray(
    arena: Allocator,
    writer: *std.Io.Writer,
    elements: []const Value,
    target: Target,
) WriteError!void {
    const element: Target = .{ .column_type = target.modifier.element };
    const has_null = for (elements) |value| {
        if (value == .null_value) break true;
    } else false;
    try writer.writeInt(i32, if (elements.len == 0) 0 else 1, .big); // Dimensions
    try writer.writeInt(i32, @intFromBool(has_null), .big);
    try writer.writeInt(i32, oidOf(element), .big);
    if (elements.len == 0) return;
    try writer.writeInt(i32, @intCast(elements.len), .big);
    try writer.writeInt(i32, 1, .big); // The index of the first element
    for (elements) |value| {
        if (value == .null_value) {
            try writer.writeInt(i32, -1, .big);
            continue;
        }
        if (value == .array) return error.UnsupportedBinaryType;
        var bytes: std.Io.Writer.Allocating = .init(arena);
        try writeBinary(arena, &bytes.writer, value, element);
        try writer.writeInt(i32, @intCast(bytes.written().len), .big);
        try writer.writeAll(bytes.written());
    }
}

// ── From the client ──

/// The value of a parameter. `type_oid` is the type that the client gave it, or was told.
/// `arena` owns the result.
pub fn decode(arena: Allocator, bytes: []const u8, type_oid: i32, format: Format) Error!Value {
    if (format == .binary) return readBinary(arena, bytes, type_oid);
    const target = typeOf(type_oid);
    return switch (target.column_type) {
        .text, .untyped => .{ .text = try checkedText(bytes) },
        .timestamp => if (type_oid == oid.timestamptz)
            .{ .timestamp = try readTimestampWithZone(bytes) }
        else
            cast.cast(arena, .{ .text = bytes }, target, .explicit),
        else => cast.cast(arena, .{ .text = bytes }, target, .explicit),
    };
}

/// `2024-01-02 03:04:05.6+07:30` as the time in UTC, which is the zone of all timestamps here.
fn readTimestampWithZone(text: []const u8) Error!i64 {
    const trimmed = std.mem.trim(u8, text, " ");
    // The signs in the date come before its end.
    const date_len = "2000-01-01".len;
    if (trimmed.len <= date_len) return cast.toTimestamp(.{ .text = trimmed });
    if (std.mem.endsWith(u8, trimmed, "Z")) {
        return cast.toTimestamp(.{ .text = trimmed[0 .. trimmed.len - 1] });
    }
    const sign_at = std.mem.findAnyPos(u8, trimmed, date_len, "+-") orelse
        return cast.toTimestamp(.{ .text = trimmed });
    const local = try cast.toTimestamp(.{ .text = trimmed[0..sign_at] });

    var offset_s: i64 = 0;
    var parts = std.mem.splitScalar(u8, trimmed[sign_at + 1 ..], ':');
    for ([_]i64{ 60 * 60, 60, 1 }) |unit_s| {
        const part = parts.next() orelse break;
        if (part.len != 2) return error.InvalidValue;
        const number = std.fmt.parseInt(u8, part, 10) catch return error.InvalidValue;
        if (number >= 60) return error.InvalidValue;
        offset_s += number * unit_s;
    }
    if (parts.next() != null) return error.InvalidValue;
    const offset = offset_s * 1_000_000;
    return if (trimmed[sign_at] == '+') local - offset else local + offset;
}

fn readBinary(arena: Allocator, bytes: []const u8, type_oid: i32) Error!Value {
    for (arrays) |pair| if (pair.array == type_oid) return readArray(arena, bytes, pair.element);
    return switch (type_oid) {
        oid.int2 => .{ .integer = try readInt(i16, bytes) },
        oid.int4 => .{ .integer = try readInt(i32, bytes) },
        oid.int8 => .{ .integer = try readInt(i64, bytes) },
        oid.object_id => .{ .integer = try readInt(u32, bytes) },
        oid.float4 => .{ .real = @as(f32, @bitCast(try readInt(u32, bytes))) },
        oid.float8 => .{ .real = @bitCast(try readInt(u64, bytes)) },
        oid.boolean => .{ .boolean = try readInt(u8, bytes) != 0 },
        0,
        oid.text,
        oid.varchar,
        oid.bpchar,
        oid.name,
        oid.unknown,
        oid.json,
        => .{ .text = try checkedText(bytes) },
        oid.jsonb => {
            if (bytes.len == 0 or bytes[0] != jsonb_version) return error.InvalidBinaryValue;
            return .{ .text = try checkedText(bytes[1..]) };
        },
        oid.bytea => .{ .blob = bytes },
        oid.uuid => .{ .uuid = if (bytes.len == 16) bytes[0..16].* else return invalid },
        oid.date => {
            const since_2000 = try readInt(i32, bytes);
            if (isInfinite(since_2000)) return error.ValueOutOfRange;
            const days = std.math.add(i32, since_2000, days_to_2000) catch
                return error.ValueOutOfRange;
            if (days < cast.day_first or days > cast.day_last) return error.ValueOutOfRange;
            return .{ .date = days };
        },
        oid.time => {
            const micros = try readInt(i64, bytes);
            if (micros < 0 or micros > micros_per_day) return error.ValueOutOfRange;
            return .{ .time = micros };
        },
        oid.timestamp, oid.timestamptz => {
            const since_2000 = try readInt(i64, bytes);
            if (isInfinite(since_2000)) return error.ValueOutOfRange;
            const micros = std.math.add(i64, since_2000, micros_to_2000) catch
                return error.ValueOutOfRange;
            if (micros < cast.day_first * micros_per_day) return error.ValueOutOfRange;
            return .{ .timestamp = micros };
        },
        oid.interval => {
            if (bytes.len != 16) return invalid;
            return .{ .interval = .{
                .micros = try readInt(i64, bytes[0..8]),
                .days = try readInt(i32, bytes[8..12]),
                .months = try readInt(i32, bytes[12..16]),
            } };
        },
        oid.numeric => .{ .numeric = try readNumeric(bytes) },
        else => error.UnsupportedBinaryType,
    };
}

fn checkedText(bytes: []const u8) error{InvalidEncoding}![]const u8 {
    const has_zero = std.mem.findScalar(u8, bytes, 0) != null;
    if (has_zero or !std.unicode.utf8ValidateSlice(bytes)) return error.InvalidEncoding;
    return bytes;
}

const invalid = error.InvalidBinaryValue;

/// PostgreSQL has a date and a time before and after all others. There are none here.
fn isInfinite(moment: anytype) bool {
    const Int = @TypeOf(moment);
    return moment == std.math.minInt(Int) or moment == std.math.maxInt(Int);
}

fn readInt(comptime Int: type, bytes: []const u8) error{InvalidBinaryValue}!Int {
    const size = @divExact(@typeInfo(Int).int.bits, 8);
    if (bytes.len != size) return invalid;
    return std.mem.readInt(Int, bytes[0..size], .big);
}

fn readNumeric(bytes: []const u8) Error!Value.Numeric {
    const header_size = 8;
    if (bytes.len < header_size) return invalid;
    const group_count: usize = try readInt(u16, bytes[0..2]);
    const weight = try readInt(i16, bytes[2..4]);
    const sign = try readInt(u16, bytes[4..6]);
    const scale = try readInt(u16, bytes[6..8]);
    if (bytes.len != header_size + group_count * 2) return invalid;
    if (sign != 0 and sign != numeric_negative) return error.ValueOutOfRange; // NaN, infinity
    if (scale > numeric_scale_max) return error.ValueOutOfRange;

    // The sum of the groups, each with its power of ten for a number without a point.
    var sum: u128 = 0;
    for (0..group_count) |i| {
        const group = try readInt(u16, bytes[header_size + i * 2 ..][0..2]);
        if (group >= group_base) return invalid;
        const exponent = (@as(i32, weight) - @as(i32, @intCast(i))) * group_digits + scale;
        const digits = std.math.mul(u128, group, powerOfTen(exponent) orelse {
            if (group == 0) continue;
            return error.ValueOutOfRange;
        }) catch return error.ValueOutOfRange;
        sum = std.math.add(u128, sum, if (exponent < 0) blk: {
            // Digits behind the scale are zeros that fill the last group.
            const divisor = powerOfTen(-exponent) orelse return invalid;
            if (group % divisor != 0) return invalid;
            break :blk group / divisor;
        } else digits) catch return error.ValueOutOfRange;
    }
    const magnitude = std.math.cast(i128, sum) orelse return error.ValueOutOfRange;
    return .{
        .value = if (sign == numeric_negative) -magnitude else magnitude,
        .scale = @intCast(scale),
    };
}

const numeric_scale_max = 38;

/// 1 for a negative exponent, and null for a power that no u128 can have.
fn powerOfTen(exponent: i32) ?u128 {
    if (exponent < 0) return 1;
    return std.math.powi(u128, 10, @intCast(exponent)) catch null;
}

fn readArray(arena: Allocator, bytes: []const u8, element_oid: i32) Error!Value {
    var reader: std.Io.Reader = .fixed(bytes);
    const dimensions = reader.takeInt(i32, .big) catch return invalid;
    _ = reader.takeInt(i32, .big) catch return invalid; // Whether there are NULLs
    const own_oid = reader.takeInt(i32, .big) catch return invalid;
    if (own_oid != element_oid) return invalid;
    if (dimensions == 0) return .{ .array = &.{} };
    if (dimensions != 1) return error.UnsupportedBinaryType;

    const count = reader.takeInt(i32, .big) catch return invalid;
    _ = reader.takeInt(i32, .big) catch return invalid; // The index of the first element
    // Each element has at least its length.
    if (count < 0 or @as(usize, @intCast(count)) > bytes.len / 4) return invalid;
    const elements = try arena.alloc(Value, @intCast(count));
    for (elements) |*element| {
        const length = reader.takeInt(i32, .big) catch return invalid;
        if (length == -1) {
            element.* = .null_value;
            continue;
        }
        if (length < 0) return invalid;
        const own_bytes = reader.take(@intCast(length)) catch return invalid;
        element.* = try readBinary(arena, own_bytes, element_oid);
    }
    if (reader.bufferedLen() > 0) return invalid;
    return .{ .array = elements };
}

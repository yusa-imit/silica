//! Bytes that stand for a value: two values have the same bytes if they are equal, and the bytes
//! are in the order of the values. 1.5 and 1.50 are equal, and so are '1 day' and '24:00:00'.
//!
//! The bytes of one value end by themselves, so that those of the next one can follow. That is how
//! an index has rows by several columns, and how a query tells rows apart.
//!
//! The bytes of many types tell the value again (`Kind`). Those of the others only have its place.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const extended = @import("extended.zig");
const executor = @import("executor.zig");
const json = @import("json.zig");
const letters = @import("../util/letters.zig");
const Enumeration = @import("enumeration.zig").Enumeration;
const Network = @import("network.zig").Network;
const numeric = @import("numeric.zig");
const Range = @import("range.zig").Range;
const Value = executor.Value;

/// Before each value. NULL comes after all others, as in ORDER BY.
const Mark = enum(u8) { end = 0, value = 1, null = 2 };

/// What the bytes of all values but NULL begin with.
pub const value_mark = @backingInt(Mark.value);

pub fn ofRow(gpa: Allocator, values: []const Value) Allocator.Error![]u8 {
    var key: std.ArrayList(u8) = .empty;
    errdefer key.deinit(gpa);
    for (values) |value| try append(gpa, &key, value);
    return key.toOwnedSlice(gpa);
}

pub fn append(gpa: Allocator, key: *std.ArrayList(u8), value: Value) Allocator.Error!void {
    if (value == .null_value) return key.append(gpa, @backingInt(Mark.null));
    try key.append(gpa, @backingInt(Mark.value));
    switch (value) {
        .null_value => unreachable,
        .integer => |integer| try appendNumber(gpa, key, numeric.ofInteger(integer)),
        .numeric => |numeric_value| try appendNumber(gpa, key, numeric_value),
        .real => |real| try appendInteger(gpa, key, orderedBits(real)),
        .boolean => |is_true| try key.append(gpa, @intFromBool(is_true)),
        .date => |days| try appendInteger(gpa, key, days),
        .time, .timestamp, .timestamptz => |micros| try appendInteger(gpa, key, micros),
        .interval => |duration| try appendInteger(gpa, key, executor.intervalMicros(duration)),
        .uuid => |uuid| try key.appendSlice(gpa, &uuid),
        .inet, .cidr => |network| {
            network.writeKey(try key.addManyAsArray(gpa, Network.key_length));
        },
        .text, .blob, .tsvector, .tsquery, .json, .jsonpath => |bytes| {
            try appendBytes(gpa, key, bytes);
        },
        .citext => |text| {
            var small: letters.Small = .{ .text = text };
            while (small.next()) |byte| {
                try key.append(gpa, byte);
                if (byte == 0) try key.append(gpa, 0xff);
            }
            try key.appendSlice(gpa, &.{ 0, 0 });
        },
        .extended => |bytes| try extended.appendKey(gpa, key, bytes),
        .@"enum" => |label| {
            std.mem.writeInt(u64, try key.addManyAsArray(gpa, 8), label.place, .big);
        },
        .jsonb => |text| try json.appendKey(gpa, key, text),
        .range => |range| try appendRange(gpa, key, range),
        .multirange => |ranges| {
            for (ranges) |*range| {
                try key.append(gpa, @backingInt(Mark.value));
                try appendRange(gpa, key, range);
            }
            try key.append(gpa, @backingInt(Mark.end));
        },
        .array, .record => {
            const elements = if (value == .array) value.array else value.record.values;
            for (elements) |element| try append(gpa, key, element);
            try key.append(gpa, @backingInt(Mark.end));
        },
    }
}

/// The empty range comes first, and the others by their lower and then by their upper ends. One
/// without a lower end begins before all others, and one without an upper end goes on behind them.
fn appendRange(gpa: Allocator, key: *std.ArrayList(u8), range: *const Range) Allocator.Error!void {
    try key.append(gpa, @intFromBool(!range.is_empty));
    if (range.is_empty) return;
    if (range.lower == .null_value) {
        try key.append(gpa, 0);
    } else {
        try append(gpa, key, range.lower);
        try key.append(gpa, @intFromBool(!range.has_lower));
    }
    try append(gpa, key, range.upper);
    if (range.upper != .null_value) try key.append(gpa, @intFromBool(range.has_upper));
}

/// Big-endian, with the negative numbers before the others.
fn appendInteger(gpa: Allocator, key: *std.ArrayList(u8), integer: anytype) Allocator.Error!void {
    const Number = @TypeOf(integer);
    const bits = @typeInfo(Number).int.bits;
    comptime assert(@typeInfo(Number).int.signedness == .signed);
    const Bits = @Int(.unsigned, bits);
    const flipped = @as(Bits, @bitCast(integer)) ^ (@as(Bits, 1) << (bits - 1));
    std.mem.writeInt(Bits, try key.addManyAsArray(gpa, bits / 8), flipped, .big);
}

/// A number whose order is that of the real numbers. NaN is the largest, and all are the same.
pub fn orderedBits(real: f64) i64 {
    if (std.math.isNan(real)) return std.math.maxInt(i64);
    if (real == 0) return 0; // Also -0.
    const bits: i64 = @bitCast(real);
    return if (bits < 0) bits ^ std.math.maxInt(i64) else bits;
}

/// The sign, the place of the first digit before the point, and the digits without the zeros at
/// the end. Two digits are a byte from 1 to 100, and a 0 ends them.
fn appendNumber(
    gpa: Allocator,
    key: *std.ArrayList(u8),
    numeric_value: Value.Numeric,
) Allocator.Error!void {
    if (numeric_value.isZero()) return key.append(gpa, 1);
    if (!numeric_value.isFinite()) return key.appendSlice(gpa, switch (numeric_value.kind) {
        .infinity => &.{3},
        .minus_infinity => &.{ 0, 0, 0, 0, 0, 0, 0xff }, // As a number with too many digits.
        else => &.{4},
    });
    const is_negative = numeric_value.isNegative();
    try key.append(gpa, if (is_negative) 0 else 2);
    const start = key.items.len;
    var buffer: [40]u8 = undefined;
    var long: ?[]u8 = null;
    defer if (long) |own| gpa.free(own);
    const all: []const u8 = if (numeric_value.short()) |value|
        // SAFETY: an i128 has 39 digits at most.
        std.fmt.bufPrint(&buffer, "{d}", .{@abs(value)}) catch unreachable
    else digits: {
        long = try numeric.digitsOf(gpa, numeric_value);
        break :digits long.?;
    };
    const place = @as(i32, @intCast(all.len)) - numeric_value.scale;
    try appendPlace(gpa, key, place);
    const digits = std.mem.trimEnd(u8, all, "0");
    var i: usize = 0;
    while (i < digits.len) : (i += 2) {
        const second = if (i + 1 < digits.len) digits[i + 1] - '0' else 0;
        try key.append(gpa, (digits[i] - '0') * 10 + second + 1);
    }
    try key.append(gpa, 0);
    // The larger the digits, the smaller is a negative number.
    if (is_negative) for (key.items[start..]) |*byte| {
        byte.* = ~byte.*;
    };
}

/// How many digits stand before the point is a byte. The bytes 0 and 255 say that the number is in
/// the four behind them, because it is very small or very large.
fn appendPlace(gpa: Allocator, key: *std.ArrayList(u8), place: i32) Allocator.Error!void {
    if (@abs(place) <= places_in_byte) return key.append(gpa, @intCast(place + 128));
    try key.append(gpa, if (place < 0) 0 else 0xff);
    const moved: u32 = @intCast(place + (1 << 30));
    std.mem.writeInt(u32, try key.addManyAsArray(gpa, 4), moved, .big);
}

const places_in_byte = 126;

/// Two zeros end the bytes. A zero in them has 255 behind it.
fn appendBytes(gpa: Allocator, key: *std.ArrayList(u8), bytes: []const u8) Allocator.Error!void {
    try key.ensureUnusedCapacity(gpa, bytes.len + 2);
    for (bytes) |byte| {
        try key.append(gpa, byte);
        if (byte == 0) try key.append(gpa, 255);
    }
    try key.appendSlice(gpa, &.{ 0, 0 });
}

// ── Reading ──

/// What the bytes of the values of a column are, for those who read them.
pub const Kind = union(enum) {
    integer,
    /// All values have as many digits behind the point as this.
    numeric: u16,
    boolean,
    date,
    time,
    timestamp,
    timestamptz,
    uuid,
    text,
    blob,
    @"enum": *const Enumeration,
    /// Values that are equal without being the same, such as 1.5 and 1.50, have the same bytes.
    unknown: Form,

    /// How to find the end of a value.
    pub const Form = union(enum) { length: u8, number, bytes };
};

pub const Part = struct {
    /// NULL also for a value of an unknown kind.
    value: Value,
    /// How many bytes it has.
    length: usize,
};

/// The value that `bytes` begin with. Null if they do not tell it: they end before it does, or it
/// is none of `kind`. The value has parts of `bytes`, and `arena` has what else it needs.
pub fn read(arena: Allocator, kind: Kind, bytes: []const u8) Allocator.Error!?Part {
    if (bytes.len == 0) return null;
    if (bytes[0] == @backingInt(Mark.null)) return .{ .value = .null_value, .length = 1 };
    if (bytes[0] != @backingInt(Mark.value)) return null;
    var part = try readValue(arena, kind, bytes[1..]) orelse return null;
    part.length += 1;
    return part;
}

fn readValue(arena: Allocator, kind: Kind, bytes: []const u8) Allocator.Error!?Part {
    switch (kind) {
        .integer => {
            const length = numberLength(bytes) orelse return null;
            const digits = digitsOf(bytes[0..length], 0) orelse return null;
            const integer = std.math.cast(i64, digits) orelse return null;
            return .{ .value = .{ .integer = integer }, .length = length };
        },
        .numeric => |scale| {
            const length = numberLength(bytes) orelse return null;
            const own = try numericOf(arena, bytes[0..length], scale) orelse return null;
            return .{ .value = .{ .numeric = own }, .length = length };
        },
        .boolean => {
            if (bytes.len == 0) return null;
            return .{ .value = .{ .boolean = bytes[0] != 0 }, .length = 1 };
        },
        .date => {
            const days = readInteger(i32, bytes) orelse return null;
            return .{ .value = .{ .date = days }, .length = 4 };
        },
        inline .time, .timestamp, .timestamptz => |_, tag| {
            const micros = readInteger(i64, bytes) orelse return null;
            return .{ .value = @unionInit(Value, @tagName(tag), micros), .length = 8 };
        },
        .uuid => {
            if (bytes.len < 16) return null;
            return .{ .value = .{ .uuid = bytes[0..16].* }, .length = 16 };
        },
        inline .text, .blob => |_, tag| {
            const length = bytesLength(bytes) orelse return null;
            const own = try unescaped(arena, bytes[0 .. length - 2]);
            return .{ .value = @unionInit(Value, @tagName(tag), own), .length = length };
        },
        .@"enum" => |enumeration| {
            if (bytes.len < 8) return null;
            const place = std.mem.readInt(u64, bytes[0..8], .big);
            const label = for (enumeration.labels) |label| {
                if (label.place == place) break label;
            } else return null;
            return .{ .value = .{ .@"enum" = label }, .length = 8 };
        },
        .unknown => |form| {
            const length: usize = switch (form) {
                .length => |length| length,
                .number => numberLength(bytes) orelse return null,
                .bytes => bytesLength(bytes) orelse return null,
            };
            return if (length > bytes.len) null else .{ .value = .null_value, .length = length };
        },
    }
}

fn readInteger(Number: type, bytes: []const u8) ?Number {
    const Bits = @Int(.unsigned, @typeInfo(Number).int.bits);
    const size = @sizeOf(Bits);
    if (bytes.len < size) return null;
    const flipped = std.mem.readInt(Bits, bytes[0..size], .big);
    return @bitCast(flipped ^ (@as(Bits, 1) << (@bitSizeOf(Bits) - 1)));
}

/// The length of what `appendNumber` has written.
fn numberLength(bytes: []const u8) ?usize {
    if (bytes.len == 0) return null;
    if (bytes[0] == 1 or bytes[0] > 2) return 1;
    if (bytes.len == 1) return null;
    const end: u8 = if (bytes[0] == 0) 0xff else 0;
    const place = std.mem.findScalarPos(u8, bytes, startOfDigits(bytes), end) orelse return null;
    return place + 1;
}

/// Behind the sign and the place.
fn startOfDigits(bytes: []const u8) usize {
    return if (bytes[1] == 0 or bytes[1] == 0xff) 6 else 2;
}

/// The number with so many digits behind the point. Null if it has more.
fn numericOf(arena: Allocator, bytes: []const u8, scale: u16) Allocator.Error!?numeric.Numeric {
    if (scale <= numeric.short_digits_max) {
        if (digitsOf(bytes, scale)) |digits| return .of(digits, scale);
    }
    switch (bytes[0]) {
        1 => return numeric.ofDigits(arena, false, "", scale) catch null,
        3 => return .infinity,
        4 => return .nan,
        else => {},
    }
    if (std.mem.eql(u8, bytes, &.{ 0, 0, 0, 0, 0, 0, 0xff })) return .minus_infinity;
    const is_negative = bytes[0] == 0;
    const mask: u8 = if (is_negative) 0xff else 0;
    const start = startOfDigits(bytes);
    const place = if (start == 2) @as(i64, bytes[1] ^ mask) - 128 else far: {
        const moved = std.mem.readInt(u32, bytes[2..6], .big);
        break :far @as(i64, if (is_negative) ~moved else moved) - (1 << 30);
    };
    const length = place + scale;
    if (length < 1 or length > numeric.stored_digits_max) return null;
    const digits = try arena.alloc(u8, @intCast(length));
    defer arena.free(digits);
    @memset(digits, '0');
    for (bytes[start .. bytes.len - 1], 0..) |byte, i| {
        const pair = (byte ^ mask) -% 1;
        if (pair > 99) return null;
        for ([_]u8{ pair / 10, pair % 10 }, 2 * i..) |digit, at| {
            if (at < digits.len) digits[at] = '0' + digit else if (digit != 0) return null;
        }
    }
    return numeric.ofDigits(arena, is_negative, digits, scale) catch |err| switch (err) {
        error.OutOfMemory => |other| other,
        error.ValueOutOfRange => null,
    };
}

/// The number times ten to the power of `scale`. Null if this is no whole number, or too large.
fn digitsOf(bytes: []const u8, scale: u16) ?i128 {
    if (bytes[0] == 1) return 0;
    if (bytes[0] > 2 or startOfDigits(bytes) != 2) return null;
    const is_negative = bytes[0] == 0;
    const mask: u8 = if (is_negative) 0xff else 0;
    var magnitude: u128 = 0;
    const pairs = bytes[2 .. bytes.len - 1];
    for (pairs) |byte| {
        const pair = (byte ^ mask) -% 1;
        if (pair > 99) return null;
        magnitude = std.math.mul(u128, magnitude, 100) catch return null;
        magnitude = std.math.add(u128, magnitude, pair) catch return null;
    }
    // How many zeros are missing behind the digits.
    var zeros = @as(i32, bytes[1] ^ mask) - 128 + scale - 2 * @as(i32, @intCast(pairs.len));
    while (zeros > 0) : (zeros -= 1) {
        magnitude = std.math.mul(u128, magnitude, 10) catch return null;
    }
    while (zeros < 0) : (zeros += 1) {
        if (magnitude % 10 != 0) return null;
        magnitude /= 10;
    }
    const digits = std.math.cast(i128, magnitude) orelse return null;
    return if (is_negative) -digits else digits;
}

/// The length of what `appendBytes` has written.
fn bytesLength(bytes: []const u8) ?usize {
    var start: usize = 0;
    while (std.mem.findScalarPos(u8, bytes, start, 0)) |zero| {
        if (zero + 1 == bytes.len) return null;
        start = zero + 2;
        if (bytes[zero + 1] == 0) return start;
    }
    return null;
}

fn unescaped(arena: Allocator, bytes: []const u8) Allocator.Error![]const u8 {
    if (std.mem.findScalar(u8, bytes, 0) == null) return bytes;
    var result: std.ArrayList(u8) = try .initCapacity(arena, bytes.len);
    var i: usize = 0;
    while (i < bytes.len) : (i += 1) {
        result.appendAssumeCapacity(bytes[i]);
        if (bytes[i] == 0) i += 1;
    }
    return result.items;
}

fn number(value: i128, scale: u16) Value {
    return .{ .numeric = .of(value, scale) };
}

fn interval(months: i32, days: i32, micros: i64) Value {
    return .{ .interval = .{ .months = months, .days = days, .micros = micros } };
}

test "keys have the order of the values" {
    const numbers = [_]Value{
        .{ .integer = std.math.minInt(i64) },
        .{ .integer = -101 },
        .{ .integer = -100 },
        number(-9995, 2),
        .{ .integer = -99 },
        .{ .integer = -1 },
        number(-1, 38),
        .{ .integer = 0 },
        number(0, 5),
        number(1, 38),
        number(150, 2),
        number(15, 1),
        .{ .integer = 2 },
        .{ .integer = 10 },
        number(100, 1),
        .{ .integer = 100 },
        .{ .integer = 1000 },
        .{ .integer = std.math.maxInt(i64) },
        number(std.math.pow(i128, 10, 38) - 1, 0),
    };
    const inf = std.math.inf(f64);
    const nan = std.math.nan(f64);
    var reals: [9]Value = undefined;
    for (&reals, [_]f64{ -inf, -1.5, -0.0, 0, 1e-300, 2, inf, nan, -nan }) |*value, real| {
        value.* = .{ .real = real };
    }
    var texts: [9]Value = undefined;
    const bytes = [_][]const u8{
        "", "\x00", "\x00\x01", "\x01", "a", "a\x00", "ab", "b", "\xff\xff",
    };
    for (&texts, bytes) |*value, text| value.* = .{ .text = text };
    const intervals = [_]Value{
        interval(-1, 0, 0), interval(0, 1, 0), interval(0, 0, std.time.us_per_day),
        interval(0, 30, 0), interval(1, 0, 0),
    };
    const whole = &Range{};
    const below = &Range{ .upper = .{ .integer = 3 } };
    const one: Value = .{ .integer = 1 };
    const small = &Range{ .lower = one, .has_lower = true, .upper = .{ .integer = 3 } };
    const above = &Range{ .lower = one, .has_lower = true };
    const behind = &Range{ .lower = one, .upper = .{ .integer = 3 }, .has_upper = true };
    const ranges = [_]Value{
        .{ .range = &.empty },
        .{ .range = below },
        .{ .range = whole },
        .{ .range = small },
        .{ .range = behind },
        .{ .range = above },
    };
    const multiranges = [_]Value{
        .{ .multirange = &.{} },
        .{ .multirange = below[0..1] },
        .{ .multirange = whole[0..1] },
        .{ .multirange = small[0..1] },
        .{ .multirange = &.{ small.*, .{ .lower = .{ .integer = 5 }, .has_lower = true } } },
        .{ .multirange = above[0..1] },
    };
    const lists = [_][]const Value{
        &ranges,
        &multiranges,
        &numbers,
        &reals,
        &texts,
        &intervals,
        &.{ .{ .boolean = false }, .{ .boolean = true } },
        &.{ .{ .date = -5 }, .{ .date = 0 }, .{ .date = 5 } },
        &.{
            .{ .array = &.{} },
            .{ .array = &.{number(15, 1)} },
            .{ .array = &.{number(150, 2)} },
            .{ .array = &.{ .{ .integer = 2 }, .{ .integer = 1 } } },
            .{ .array = &.{ .{ .integer = 2 }, .null_value } },
            .{ .array = &.{.null_value} },
        },
    };
    const gpa = std.testing.allocator;
    for (lists) |values| for (values) |a| for (values) |b| {
        const key_a = try ofRow(gpa, &.{ a, .{ .integer = 1 } });
        defer gpa.free(key_a);
        const key_b = try ofRow(gpa, &.{ b, .{ .integer = 1 } });
        defer gpa.free(key_b);
        try std.testing.expectEqual(a.compare(b), std.mem.order(u8, key_a, key_b));
    };
}

test "keys of one row do not mix with those of another" {
    const gpa = std.testing.allocator;
    const rows = [_][]const Value{
        &.{ .{ .text = "a" }, .{ .text = "b" } },
        &.{ .{ .text = "ab" }, .{ .text = "" } },
        &.{ .{ .text = "a" }, .null_value },
        &.{ .null_value, .{ .text = "a" } },
        &.{ .{ .array = &.{.{ .text = "a" }} }, .{ .text = "b" } },
        &.{ .{ .array = &.{ .{ .text = "a" }, .{ .text = "b" } } }, .{ .text = "" } },
    };
    for (rows, 0..) |a, i| for (rows, 0..) |b, j| {
        const key_a = try ofRow(gpa, a);
        defer gpa.free(key_a);
        const key_b = try ofRow(gpa, b);
        defer gpa.free(key_b);
        try std.testing.expectEqual(i == j, std.mem.eql(u8, key_a, key_b));
    };
}

test "a key tells the values of a row again" {
    const gpa = std.testing.allocator;
    const max = std.math.maxInt(i64);
    const min = std.math.minInt(i64);
    const moods: Enumeration = .{ .name = "mood", .labels = &.{
        .{ .text = "good", .place = 1 << 32 },
        .{ .text = "bad", .place = 2 << 32 },
    } };
    const nines = std.math.pow(i128, 10, 38) - 1;
    const cases = [_]struct { Kind, []const Value }{
        .{ .integer, &.{
            .{ .integer = 0 },   .{ .integer = 7 },     .{ .integer = -7 },
            .{ .integer = 10 },  .{ .integer = -100 },  .{ .integer = 1_000_001 },
            .{ .integer = max }, .{ .integer = min },   .{ .integer = -max },
            .{ .integer = 255 }, .{ .integer = 9_999 }, .null_value,
        } },
        .{ .{ .numeric = 2 }, &.{
            number(0, 2),   number(1, 2),      number(-1, 2),      number(100, 2),
            number(150, 2), number(-9_995, 2), number(1 << 80, 2), .null_value,
        } },
        .{ .{ .numeric = 0 }, &.{ number(nines, 0), number(-nines, 0), number(20, 0) } },
        .{ .{ .numeric = 38 }, &.{ number(nines, 38), number(1, 38), number(-1, 38) } },
        .{ .boolean, &.{ .{ .boolean = false }, .{ .boolean = true }, .null_value } },
        .{ .date, &.{ .{ .date = -5 }, .{ .date = 0 }, .{ .date = std.math.maxInt(i32) } } },
        .{ .time, &.{ .{ .time = 0 }, .{ .time = 86_399_999_999 } } },
        .{ .timestamp, &.{ .{ .timestamp = min }, .{ .timestamp = -1 }, .{ .timestamp = max } } },
        .{ .timestamptz, &.{ .{ .timestamptz = 1 }, .null_value } },
        .{ .uuid, &.{ .{ .uuid = @splat(0) }, .{ .uuid = @splat(0xff) } } },
        .{ .text, &.{
            .{ .text = "" },         .{ .text = "a text" }, .{ .text = "\x00" },
            .{ .text = "\x00\xff" }, .{ .text = "a\x00" },  .null_value,
        } },
        .{ .blob, &.{ .{ .blob = "\x00\x00\xff\x00" }, .{ .blob = "\xff" } } },
        .{ .{ .@"enum" = &moods }, &.{
            .{ .@"enum" = moods.labels[1] }, .{ .@"enum" = moods.labels[0] }, .null_value,
        } },
    };
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    for (cases) |case| for (case[1]) |value| {
        const key = try ofRow(gpa, &.{ value, .{ .integer = 1 } });
        defer gpa.free(key);
        const part = (try read(arena.allocator(), case[0], key)).?;
        try std.testing.expectEqualDeep(value, part.value);
        const next = (try read(arena.allocator(), .integer, key[part.length..])).?;
        try std.testing.expectEqual(1, next.value.integer);
        try std.testing.expectEqual(key.len, part.length + next.length);
        // None of its beginnings is a value.
        for (0..part.length) |length| {
            const cut = try read(arena.allocator(), case[0], key[0..length]);
            try std.testing.expectEqual(null, cut);
        }
    };
}

test "the end of a value can be found without the value" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { Value, Kind.Form }{
        .{ .{ .real = -1.5 }, .{ .length = 8 } },
        .{ number(15, 1), .number },
        .{ number(-15, 1), .number },
        .{ interval(1, 2, 3), .{ .length = 16 } },
        .{ .{ .citext = "A\x00b" }, .bytes },
        .{ .{ .inet = try .parseInet("10.0.0.1") }, .{ .length = Network.key_length } },
        .{ .null_value, .bytes },
    };
    for (cases) |case| {
        const key = try ofRow(gpa, &.{ case[0], .{ .integer = 1 } });
        defer gpa.free(key);
        const part = (try read(gpa, .{ .unknown = case[1] }, key)).?;
        try std.testing.expectEqual(.null_value, part.value);
        const next = (try read(gpa, .integer, key[part.length..])).?;
        try std.testing.expectEqual(1, next.value.integer);
    }
}

test "a number that a column cannot have is no value" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { Value, Kind }{
        .{ number(15, 1), .integer },
        .{ number(std.math.maxInt(i64) + 1, 0), .integer },
        .{ number(1_234, 3), .{ .numeric = 2 } },
    };
    for (cases) |case| {
        const key = try ofRow(gpa, &.{case[0]});
        defer gpa.free(key);
        try std.testing.expectEqual(null, try read(gpa, case[1], key));
    }
}

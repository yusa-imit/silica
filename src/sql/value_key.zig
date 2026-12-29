//! Bytes that stand for a value: two values have the same bytes if they are equal, and the bytes
//! are in the order of the values. 1.5 and 1.50 are equal, and so are '1 day' and '24:00:00'.
//!
//! The bytes of one value end by themselves, so that those of the next one can follow. That is how
//! an index has rows by several columns, and how a query tells rows apart.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const executor = @import("executor.zig");
const json = @import("json.zig");
const letters = @import("../util/letters.zig");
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
fn orderedBits(real: f64) i64 {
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
    if (numeric_value.value == 0) return key.append(gpa, 1);
    const is_negative = numeric_value.value < 0;
    try key.append(gpa, if (is_negative) 0 else 2);
    const start = key.items.len;
    var buffer: [40]u8 = undefined;
    const all = std.fmt.bufPrint(&buffer, "{d}", .{@abs(numeric_value.value)}) catch
        unreachable; // SAFETY: an i128 has 39 digits at most.
    const place = @as(i16, @intCast(all.len)) - numeric_value.scale;
    try key.append(gpa, @intCast(place + 128));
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

/// Two zeros end the bytes. A zero in them has 255 behind it.
fn appendBytes(gpa: Allocator, key: *std.ArrayList(u8), bytes: []const u8) Allocator.Error!void {
    try key.ensureUnusedCapacity(gpa, bytes.len + 2);
    for (bytes) |byte| {
        try key.append(gpa, byte);
        if (byte == 0) try key.append(gpa, 255);
    }
    try key.appendSlice(gpa, &.{ 0, 0 });
}

fn number(value: i128, scale: u8) Value {
    return .{ .numeric = .{ .value = value, .scale = scale } };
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

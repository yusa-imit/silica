//! NUMERIC values and their arithmetic. The results have the scales that PostgreSQL gives them.
//!
//! A number of up to 38 digits is in the value itself, which is fast. A longer one has its digits
//! in memory that belongs to the value, as a text has, and `std.math.big` computes with it. So a
//! function that gives a number may need memory for it, and its caller owns the result.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const Big = std.math.big.int.Managed;
const Order = std.math.Order;

const reason = @import("reason.zig");

pub const RangeError = error{ OutOfMemory, ValueOutOfRange };
pub const Error = RangeError || error{DivisionByZero};

/// The digits and the decimals of a number that is in its value.
pub const short_digits_max = 38;

/// What a NUMERIC of PostgreSQL has room for.
const digits_before_point_max = 131_072;
pub const scale_max = 16_383;
pub const stored_digits_max = digits_before_point_max + scale_max;

/// The digits that a type can name, and the decimals of a quotient.
pub const precision_max = 1000;

pub const Numeric = struct {
    /// The digits of a short number, which has the value `digits / 10 ^ scale`, or where a long one
    /// has its own.
    words: [2]u64 = .{ 0, 0 },
    scale: u16 = 0,
    kind: Kind,

    const Kind = enum(u8) { short, long, minus_long, nan, infinity, minus_infinity };

    pub const nan: Numeric = .{ .kind = .nan };
    pub const infinity: Numeric = .{ .kind = .infinity };
    pub const minus_infinity: Numeric = .{ .kind = .minus_infinity };

    pub fn of(digits: i128, scale: u16) Numeric {
        assert(scale <= short_digits_max);
        return .{ .words = @bitCast(digits), .scale = scale, .kind = .short };
    }

    pub fn ofInteger(value: i64) Numeric {
        return .of(value, 0);
    }

    /// The digits, if the number has them itself.
    pub fn short(self: Numeric) ?i128 {
        return if (self.kind == .short) @bitCast(self.words) else null;
    }

    fn ofPairs(is_negative: bool, pairs: Pairs, scale: u16) Numeric {
        const lengths: Lengths = .{ .count = @intCast(pairs.list.len), .weight = pairs.weight };
        return .{
            .words = .{ @intFromPtr(pairs.list.ptr), @bitCast(lengths) },
            .scale = scale,
            .kind = if (is_negative) .minus_long else .long,
        };
    }

    const Lengths = packed struct(u64) { count: u32, weight: i32 };

    fn long(self: Numeric) Pairs {
        assert(self.kind == .long or self.kind == .minus_long);
        const lengths: Lengths = @bitCast(self.words[1]);
        const start: [*]const u8 = @ptrFromInt(self.words[0]);
        return .{ .list = start[0..lengths.count], .weight = lengths.weight };
    }

    pub fn dupe(self: Numeric, gpa: Allocator) Allocator.Error!Numeric {
        if (self.kind != .long and self.kind != .minus_long) return self;
        const pairs = self.long();
        const list = try gpa.dupe(u8, pairs.list);
        return .ofPairs(self.isNegative(), .{ .list = list, .weight = pairs.weight }, self.scale);
    }

    pub fn free(self: Numeric, gpa: Allocator) void {
        if (self.kind == .long or self.kind == .minus_long) gpa.free(self.long().list);
    }

    /// Neither NaN nor infinite.
    pub fn isFinite(self: Numeric) bool {
        return switch (self.kind) {
            .short, .long, .minus_long => true,
            .nan, .infinity, .minus_infinity => false,
        };
    }

    pub fn isNegative(self: Numeric) bool {
        return switch (self.kind) {
            .short => self.short().? < 0,
            .minus_long, .minus_infinity => true,
            .long, .nan, .infinity => false,
        };
    }

    pub fn isZero(self: Numeric) bool {
        return switch (self.kind) {
            .short => self.short().? == 0,
            .long, .minus_long => self.long().list.len == 0,
            .nan, .infinity, .minus_infinity => false,
        };
    }

    /// -1, 0 or 1. Not for NaN.
    pub fn sign(self: Numeric) i2 {
        assert(self.kind != .nan);
        if (self.isZero()) return 0;
        return if (self.isNegative()) -1 else 1;
    }

    /// The number with the other sign, in the same memory.
    fn flipped(self: Numeric) Numeric {
        assert(self.kind != .short);
        var result = self;
        result.kind = switch (self.kind) {
            .short, .nan => self.kind,
            .long => if (self.isZero()) .long else .minus_long,
            .minus_long => .long,
            .infinity => .minus_infinity,
            .minus_infinity => .infinity,
        };
        return result;
    }

    /// The place among the others, with all finite numbers at one of them.
    fn rank(self: Numeric) u2 {
        return switch (self.kind) {
            .minus_infinity => 0,
            .short, .long, .minus_long => 1,
            .infinity => 2,
            .nan => 3,
        };
    }
};

pub const ofInteger = Numeric.ofInteger;

// ── Bytes ──

/// What stands in a file for a number that is not short: its kind, which is the number in `Kind`,
/// its scale, the weight and the pairs of digits.
const stored_head = 7;

pub fn storedLength(numeric: Numeric) usize {
    assert(numeric.kind != .short);
    return stored_head + if (numeric.isFinite()) numeric.long().list.len else 0;
}

/// Writes `storedLength` bytes.
pub fn store(numeric: Numeric, bytes: []u8) void {
    assert(bytes.len == storedLength(numeric));
    const pairs: Pairs = if (numeric.isFinite()) numeric.long() else .{ .list = &.{}, .weight = 0 };
    bytes[0] = @backingInt(numeric.kind);
    std.mem.writeInt(u16, bytes[1..3], numeric.scale, .little);
    std.mem.writeInt(i32, bytes[3..7], pairs.weight, .little);
    @memcpy(bytes[stored_head..], pairs.list);
}

/// The number that `store` wrote. Its digits are those in `bytes`. Null if it is none.
pub fn load(bytes: []const u8) ?Numeric {
    if (bytes.len < stored_head) return null;
    const kind = std.enums.fromInt(Numeric.Kind, bytes[0]) orelse return null;
    const scale = std.mem.readInt(u16, bytes[1..3], .little);
    const pairs: Pairs = .{
        .list = bytes[stored_head..],
        .weight = std.mem.readInt(i32, bytes[3..7], .little),
    };
    switch (kind) {
        .short => return null,
        .nan, .infinity, .minus_infinity => return .{ .kind = kind },
        .long, .minus_long => {},
    }
    if (scale > scale_max or pairs.weight > digits_before_point_max / 2) return null;
    const count = pairs.list.len;
    const behind_point = 2 * (@as(i64, @intCast(count)) - pairs.weight);
    if (count > 0) {
        if (behind_point > @as(i64, scale) + 1) return null;
        if (pairs.list[0] == 0 or pairs.list[count - 1] == 0) return null;
    }
    for (pairs.list) |pair| if (pair > 99) return null;
    return .ofPairs(kind == .minus_long, pairs, scale);
}

/// The digits of a long number, two in a byte from 0 to 99, so that the point is between two bytes.
/// The first byte and the last one are not 0. `weight` bytes stand before the point: it is less
/// than 0 if there are zeros behind the point, which are left out as well as those at the end.
const Pairs = struct {
    list: []const u8,
    weight: i32,

    /// `digits / 10 ^ scale`. The first digit is not 0. The bytes go into the buffer.
    fn ofDigits(buffer: []u8, digits: []const u8, scale: i64) Pairs {
        const before_point = @as(i64, @intCast(digits.len)) - scale;
        const lead: u1 = @intCast(@mod(before_point, 2));
        const count = lengthFor(digits.len + lead);
        for (buffer[0..count], 0..) |*pair, i| {
            const tens = if (2 * i < lead) '0' else digits[2 * i - lead];
            const at = 2 * i + 1 - lead;
            const ones = if (at < digits.len) digits[at] else '0';
            pair.* = (tens - '0') * 10 + (ones - '0');
        }
        const list = std.mem.trimEnd(u8, buffer[0..count], &.{0});
        return .{ .list = list, .weight = @intCast(@divExact(before_point + lead, 2)) };
    }

    /// The place behind the last pair, counted from the point: 3 pairs end at 0 for 123456, and at
    /// -2 for 12.3456.
    fn end(self: Pairs) i32 {
        return self.weight - @as(i32, @intCast(self.list.len));
    }

    /// The whole number `pairs * 10 ^ scale`. The type has room for it and one digit more.
    fn digitsAt(self: Pairs, comptime T: type, scale: u16) T {
        var value: T = 0;
        for (self.list) |pair| value = value * 100 + pair;
        const zeros = @as(i64, scale) + 2 * self.end();
        // The last pair can have a zero more than the scale.
        if (zeros < 0) return @divExact(value, 10);
        return value * std.math.pow(T, 10, @intCast(zeros));
    }

    fn lengthFor(digits_count: usize) usize {
        return (digits_count + 1) / 2;
    }

    fn order(a: Pairs, b: Pairs) Order {
        if (a.list.len == 0 or b.list.len == 0) return std.math.order(a.list.len, b.list.len);
        if (a.weight != b.weight) return std.math.order(a.weight, b.weight);
        return std.mem.order(u8, a.list, b.list);
    }
};

/// The pairs of a finite number. Those of a short one go into the buffer.
fn pairsOf(numeric: Numeric, buffer: *[21]u8) Pairs {
    const value = numeric.short() orelse return numeric.long();
    if (value == 0) return .{ .list = &.{}, .weight = 0 };
    var digits: [39]u8 = undefined;
    return .ofDigits(buffer, digitsOfShort(&digits, value), numeric.scale);
}

/// Without the sign. In two parts, because a division of 128 bits for each digit is slow.
fn digitsOfShort(buffer: *[39]u8, value: i128) []const u8 {
    const magnitude = @abs(value);
    const part = 10_000_000_000_000_000_000;
    const high: u64 = @intCast(magnitude / part);
    const low: u64 = @intCast(magnitude % part);
    // SAFETY: an i128 has at most 39 digits.
    if (high == 0) return std.fmt.bufPrint(buffer, "{d}", .{low}) catch unreachable;
    // SAFETY: the same.
    return std.fmt.bufPrint(buffer, "{d}{d:0>19}", .{ high, low }) catch unreachable;
}

/// `digits / 10 ^ scale` as a value of its own. There can be zeros in front.
pub fn ofDigits(
    gpa: Allocator,
    is_negative: bool,
    digits: []const u8,
    scale: i64,
) RangeError!Numeric {
    const kept = std.mem.trimStart(u8, digits, "0");
    const before_point = @as(i64, @intCast(kept.len)) - scale;
    if (scale > scale_max or (kept.len > 0 and before_point > digits_before_point_max)) {
        return refuseOverflow();
    }
    const own_scale: u16 = @intCast(@max(scale, 0));
    if (shortOf(is_negative, kept, scale)) |value| return .of(value, own_scale);
    if (kept.len == 0) return .ofPairs(false, .{ .list = &.{}, .weight = 0 }, own_scale);

    const buffer = try gpa.alloc(u8, Pairs.lengthFor(kept.len + 1));
    defer gpa.free(buffer);
    var pairs: Pairs = .ofDigits(buffer, kept, scale);
    pairs.list = try gpa.dupe(u8, pairs.list);
    return .ofPairs(is_negative, pairs, own_scale);
}

fn shortOf(is_negative: bool, digits: []const u8, scale: i64) ?i128 {
    if (scale > short_digits_max or digits.len > short_digits_max + 1) return null;
    if (digits.len == 0) return 0;
    if (@as(i64, @intCast(digits.len)) - scale > short_digits_max + 1) return null;
    // SAFETY: they are digits, and 39 of them are less than 10 ^ 39.
    const magnitude = std.fmt.parseInt(u256, digits, 10) catch unreachable;
    const whole = magnitude * std.math.pow(u256, 10, @intCast(@max(-scale, 0)));
    const value: i256 = @intCast(whole);
    return std.math.cast(i128, if (is_negative) -value else value);
}

/// The digits without the point and without zeros in front: 150 for 1.50, and 5 for 0.05. The
/// number is `digits / 10 ^ scale`.
pub fn digitsOf(gpa: Allocator, numeric: Numeric) Allocator.Error![]u8 {
    assert(numeric.isFinite());
    if (numeric.short()) |value| {
        var buffer: [39]u8 = undefined;
        return gpa.dupe(u8, digitsOfShort(&buffer, value));
    }
    const pairs = numeric.long();
    if (pairs.list.len == 0) return gpa.dupe(u8, "0");
    const behind_point = 2 * (@as(i64, @intCast(pairs.list.len)) - pairs.weight);
    const zeros = numeric.scale - behind_point; // -1 if the last digit is a zero too many.
    const lead = @intFromBool(pairs.list[0] < 10);

    const own_count: i64 = @intCast(2 * pairs.list.len);
    const digits = try gpa.alloc(u8, @intCast(own_count - lead + zeros));
    var at: usize = 0;
    for (pairs.list, 0..) |pair, i| {
        if (i > 0 or lead == 0) {
            digits[at] = '0' + pair / 10;
            at += 1;
        }
        if (at == digits.len) break;
        digits[at] = '0' + pair % 10;
        at += 1;
    }
    @memset(digits[at..], '0');
    return digits;
}

/// Such as `123.45`, with as many digits behind the point as the number has.
pub fn format(gpa: Allocator, numeric: Numeric) Allocator.Error![]u8 {
    switch (numeric.kind) {
        .nan => return gpa.dupe(u8, "NaN"),
        .infinity => return gpa.dupe(u8, "Infinity"),
        .minus_infinity => return gpa.dupe(u8, "-Infinity"),
        .short, .long, .minus_long => {},
    }
    const sign = if (numeric.isNegative()) "-" else "";
    var buffer: [39]u8 = undefined;
    const digits = if (numeric.short()) |value|
        digitsOfShort(&buffer, value)
    else
        try digitsOf(gpa, numeric);
    defer if (numeric.short() == null) gpa.free(digits);
    if (numeric.scale == 0) return std.mem.concat(gpa, u8, &.{ sign, digits });
    if (digits.len > numeric.scale) {
        const point = digits.len - numeric.scale;
        return std.mem.concat(gpa, u8, &.{ sign, digits[0..point], ".", digits[point..] });
    }
    return std.fmt.allocPrint(gpa, "{s}0.{[1]s:0>[2]}", .{ sign, digits, numeric.scale });
}

// ── Conversions ──

/// The nearest number to the decimal.
pub fn toReal(numeric: Numeric) f64 {
    switch (numeric.kind) {
        .nan => return std.math.nan(f64),
        .infinity => return std.math.inf(f64),
        .minus_infinity => return -std.math.inf(f64),
        .long, .minus_long => return toRealByText(numeric),
        .short => {},
    }
    const value = numeric.short().?;
    if (@abs(value) <= 1 << 53 and numeric.scale <= 22) {
        // Both numbers are exact, so only the division rounds.
        const divisor: f64 = @floatFromInt(std.math.pow(u128, 10, numeric.scale));
        return @as(f64, @floatFromInt(value)) / divisor;
    }
    var buffer: [80]u8 = undefined;
    // SAFETY: an i128 has at most 40 characters and the scale 2.
    const text = std.fmt.bufPrint(&buffer, "{d}e-{d}", .{ value, numeric.scale }) catch unreachable;
    // SAFETY: digits, "e-" and digits are the text of a number.
    return std.fmt.parseFloat(f64, text) catch unreachable;
}

/// Digits that no REAL can tell apart are left out, but for a last one that says whether there are
/// any.
fn toRealByText(numeric: Numeric) f64 {
    const pairs = numeric.long();
    const kept_max = 400; // Half of the 767 digits that can decide between two numbers, and more.
    var buffer: [2 * kept_max + 32]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    const kept = pairs.list[0..@min(pairs.list.len, kept_max)];
    const has_more = kept.len < pairs.list.len;
    const exponent = 2 * (@as(i64, pairs.weight) - @as(i64, @intCast(kept.len)));
    // SAFETY: the buffer has room for all digits, the sign, and an exponent of six digits.
    write(&writer, numeric.isNegative(), kept, has_more, exponent) catch unreachable;
    // SAFETY: digits, "e" and digits are the text of a number.
    return std.fmt.parseFloat(f64, writer.buffered()) catch unreachable;
}

fn write(
    writer: *std.Io.Writer,
    is_negative: bool,
    pairs: []const u8,
    has_more: bool,
    exponent: i64,
) std.Io.Writer.Error!void {
    if (is_negative) try writer.writeByte('-');
    if (pairs.len == 0) try writer.writeByte('0');
    for (pairs) |pair| try writer.writeAll(&.{ '0' + pair / 10, '0' + pair % 10 });
    if (has_more) try writer.writeByte('1');
    try writer.print("e{d}", .{exponent - @intFromBool(has_more)});
}

/// The whole number that is nearest, or the one without the decimals. Null if the type has no room
/// for it, or if the number is not finite.
pub fn toWhole(comptime T: type, numeric: Numeric, rounding: Rounding) ?T {
    if (!numeric.isFinite()) return null;
    if (numeric.short()) |value| {
        const whole = wholeOf(value, powerOfTen(numeric.scale), rounding);
        return std.math.cast(T, whole);
    }
    const pairs = numeric.long();
    if (pairs.weight > 36) return null;
    var whole: i256 = 0;
    const before_point: usize = @intCast(@max(pairs.weight, 0));
    for (0..before_point) |i| {
        const pair: i256 = if (i < pairs.list.len) pairs.list[i] else 0;
        whole = whole * 100 + pair;
    }
    // Rounding needs no more than the first digits behind the point, and whether others follow.
    const next: i256 = if (pairs.weight >= 0 and before_point < pairs.list.len)
        pairs.list[before_point]
    else
        0;
    const has_more = before_point + 1 < pairs.list.len or pairs.weight < 0;
    const thousandths = whole * 1000 + next * 10 + @intFromBool(has_more);
    const value = if (numeric.isNegative()) -thousandths else thousandths;
    return std.math.cast(T, wholeOf(value, 1000, rounding));
}

// ── Arithmetic ──

/// Two short numbers with the same scale. A sum of them fits into an i256.
const Aligned = struct {
    a: i256,
    b: i256,
    scale: u16,

    /// Null if one of them is not short.
    fn of(a: Numeric, b: Numeric) ?Aligned {
        const value_a = a.short() orelse return null;
        const value_b = b.short() orelse return null;
        const scale = @max(a.scale, b.scale);
        return .{
            .a = @as(i256, value_a) * powerOfTen(scale - a.scale),
            .b = @as(i256, value_b) * powerOfTen(scale - b.scale),
            .scale = scale,
        };
    }
};

/// Two numbers with the same scale that are so small that their sum has room. Most are.
const SmallAligned = struct {
    a: i128,
    b: i128,
    scale: u16,

    /// 10 ^ 18 has less than 60 bits, and an i64 has 63 beside the sign.
    const shift_max = 18;

    fn of(a: Numeric, b: Numeric) ?SmallAligned {
        const value_a = std.math.cast(i64, a.short() orelse return null) orelse return null;
        const value_b = std.math.cast(i64, b.short() orelse return null) orelse return null;
        const scale = @max(a.scale, b.scale);
        const shift_a, const shift_b = .{ scale - a.scale, scale - b.scale };
        if (@max(shift_a, shift_b) > shift_max) return null;
        return .{
            .a = @as(i128, value_a) * small_powers[shift_a],
            .b = @as(i128, value_b) * small_powers[shift_b],
            .scale = scale,
        };
    }

    const small_powers = powers: {
        var list: [shift_max + 1]i64 = undefined; // SAFETY: the loop sets each one.
        for (&list, powers_of_ten[0..list.len]) |*power, wide| power.* = @intCast(wide);
        break :powers list;
    };
};

/// Two finite numbers with the same scale, in the memory of an arena.
const BigAligned = struct {
    a: Big,
    b: Big,
    scale: u16,

    fn of(arena: Allocator, a: Numeric, b: Numeric) Allocator.Error!BigAligned {
        const scale = @max(a.scale, b.scale);
        return .{
            .a = try shifted(arena, a, scale - a.scale),
            .b = try shifted(arena, b, scale - b.scale),
            .scale = scale,
        };
    }
};

fn powerOfTen(exponent: u32) i256 {
    return powers_of_ten[exponent];
}

const powers_of_ten = powers: {
    var list: [2 * short_digits_max + 1]i256 = undefined; // SAFETY: the loop sets each one.
    list[0] = 1;
    for (list[1..], 0..) |*power, i| power.* = 10 * list[i];
    break :powers list;
};

/// The digits of the number as an integer, with its sign.
pub fn toBig(arena: Allocator, numeric: Numeric) Allocator.Error!Big {
    if (numeric.short()) |value| return .initSet(arena, value);
    var big: Big = try .init(arena);
    big.setString(10, try digitsOf(arena, numeric)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        // SAFETY: they are digits.
        error.InvalidCharacter, error.InvalidBase => unreachable,
    };
    if (numeric.isNegative()) big.negate();
    return big;
}

pub fn bigPowerOfTen(arena: Allocator, exponent: u32) Allocator.Error!Big {
    var ten: Big = try .initSet(arena, 10);
    var power: Big = try .init(arena);
    try power.pow(&ten, exponent);
    return power;
}

/// `digits * 10 ^ places`.
fn shifted(arena: Allocator, numeric: Numeric, places: u32) Allocator.Error!Big {
    var big = try toBig(arena, numeric);
    if (places > 0) try big.mul(&big, &try bigPowerOfTen(arena, places));
    return big;
}

/// `big / 10 ^ scale` as a value of its own.
pub fn ofBig(gpa: Allocator, big: *const Big, scale: u32) RangeError!Numeric {
    if (scale <= short_digits_max) {
        if (big.toInt(i128)) |value| return .of(value, @intCast(scale)) else |_| {}
    }
    const digits = try big.toConst().abs().toStringAlloc(gpa, 10, .lower);
    defer gpa.free(digits);
    return ofDigits(gpa, !big.isPositive(), digits, scale);
}

fn ofWide(gpa: Allocator, value: i256, scale: u32) RangeError!Numeric {
    if (scale <= short_digits_max) {
        if (std.math.cast(i128, value)) |narrow| return .of(narrow, @intCast(scale));
    }
    var buffer: [78]u8 = undefined;
    // SAFETY: an i256 has at most 77 digits.
    const digits = std.fmt.bufPrint(&buffer, "{d}", .{@abs(value)}) catch unreachable;
    return ofDigits(gpa, value < 0, digits, scale);
}

pub fn compare(a: Numeric, b: Numeric) Order {
    if (a.kind == .short and b.kind == .short) {
        if (a.scale == b.scale) return std.math.order(a.short().?, b.short().?);
        if (SmallAligned.of(a, b)) |pair| return std.math.order(pair.a, pair.b);
        const pair = Aligned.of(a, b).?;
        return std.math.order(pair.a, pair.b);
    }
    if (a.rank() != b.rank()) return std.math.order(a.rank(), b.rank());
    if (!a.isFinite()) return .eq;
    if (a.isNegative() != b.isNegative()) return if (a.isNegative()) .lt else .gt;
    var buffers: [2][21]u8 = undefined;
    const order = pairsOf(a, &buffers[0]).order(pairsOf(b, &buffers[1]));
    return if (a.isNegative()) order.invert() else order;
}

pub fn add(gpa: Allocator, a: Numeric, b: Numeric) RangeError!Numeric {
    if (SmallAligned.of(a, b)) |pair| return .of(pair.a + pair.b, pair.scale);
    if (Aligned.of(a, b)) |pair| return ofWide(gpa, pair.a + pair.b, pair.scale);
    if (!a.isFinite() or !b.isFinite()) {
        if (a.kind == .nan or b.kind == .nan) return .nan;
        if (a.isFinite()) return b;
        return if (b.isFinite() or a.kind == b.kind) a else .nan;
    }
    var buffers: [2][21]u8 = undefined;
    const one = pairsOf(a, &buffers[0]);
    const other = pairsOf(b, &buffers[1]);
    const scale = @max(a.scale, b.scale);
    if (a.isNegative() == b.isNegative()) {
        return combined(gpa, .plus, a.isNegative(), one, other, scale);
    }
    return if (one.order(other) != .lt)
        combined(gpa, .minus, a.isNegative(), one, other, scale)
    else
        combined(gpa, .minus, b.isNegative(), other, one, scale);
}

/// The sum, or the difference of a number and one that is not larger, pair by pair as on paper.
fn combined(
    gpa: Allocator,
    comptime operation: enum { plus, minus },
    is_negative: bool,
    a: Pairs,
    b: Pairs,
    scale: u16,
) RangeError!Numeric {
    const top = @max(a.weight, b.weight) + 1; // With a pair for what is carried.
    const end = @min(a.end(), b.end());
    var space: Space = undefined;
    const sum = try space.take(gpa, @intCast(top - end));
    defer space.give(gpa, sum);
    @memset(sum, 0);
    @memcpy(sum[@intCast(top - a.weight)..][0..a.list.len], a.list);
    var carry: u8 = 0;
    var at: usize = @intCast(top - b.end());
    var rest = b.list.len;
    while (rest > 0 or carry > 0) {
        at -= 1;
        const pair = carry + if (rest > 0) b.list[rest - 1] else 0;
        rest -|= 1;
        carry = switch (operation) {
            .plus => @intFromBool(sum[at] + pair >= 100),
            .minus => @intFromBool(sum[at] < pair),
        };
        sum[at] = switch (operation) {
            .plus => sum[at] + pair - 100 * carry,
            .minus => sum[at] + 100 * carry - pair,
        };
    }
    return ofLoosePairs(gpa, is_negative, sum, top, scale);
}

/// Room for the pairs of a result. Most fit on the stack.
const Space = struct {
    bytes: [512]u8,

    fn take(self: *Space, gpa: Allocator, count: usize) Allocator.Error![]u8 {
        return if (count <= self.bytes.len) self.bytes[0..count] else gpa.alloc(u8, count);
    }

    fn give(self: *Space, gpa: Allocator, pairs: []u8) void {
        if (pairs.len > self.bytes.len) gpa.free(pairs);
    }
};

/// A number of its own from pairs that can begin and end with 0.
fn ofLoosePairs(
    gpa: Allocator,
    is_negative: bool,
    loose: []const u8,
    weight: i64,
    scale: u16,
) RangeError!Numeric {
    const without_start = std.mem.trimStart(u8, loose, &.{0});
    const list = std.mem.trimEnd(u8, without_start, &.{0});
    if (list.len == 0) return ofDigits(gpa, false, "", scale);
    const skipped: i64 = @intCast(loose.len - without_start.len);
    const own_weight = weight - skipped;
    const lead = @intFromBool(list[0] < 10);
    const before_point = 2 * own_weight - lead;
    if (before_point > digits_before_point_max) return refuseOverflow();
    const pairs: Pairs = .{ .list = list, .weight = @intCast(own_weight) };
    // An i128 has no more than 39 digits, and those with 39 not all.
    if (scale <= short_digits_max and before_point + scale <= short_digits_max + 1) {
        // The last pair can have a digit more.
        const value: i256 = if (before_point + scale < short_digits_max)
            pairs.digitsAt(u128, scale)
        else
            pairs.digitsAt(i256, scale);
        const own = if (is_negative) -value else value;
        if (std.math.cast(i128, own)) |short| return .of(short, scale);
    }
    const own: Pairs = .{ .list = try gpa.dupe(u8, list), .weight = pairs.weight };
    return .ofPairs(is_negative, own, scale);
}

fn refuseOverflow() error{ValueOutOfRange} {
    return reason.give(error.ValueOutOfRange, "22003", "value overflows numeric format", .{});
}

pub fn subtract(gpa: Allocator, a: Numeric, b: Numeric) RangeError!Numeric {
    if (SmallAligned.of(a, b)) |pair| return .of(pair.a - pair.b, pair.scale);
    if (Aligned.of(a, b)) |pair| return ofWide(gpa, pair.a - pair.b, pair.scale);
    if (b.kind != .short) return add(gpa, a, b.flipped());
    // A long number less a short one, which stays short with the other sign but for one.
    const other = try negated(gpa, b);
    defer other.free(gpa);
    return add(gpa, a, other);
}

pub fn multiply(gpa: Allocator, a: Numeric, b: Numeric) RangeError!Numeric {
    const scale = @as(u32, a.scale) + b.scale;
    if (a.short()) |value_a| if (b.short()) |value_b| {
        if (scale <= short_digits_max) if (shortProduct(value_a, value_b)) |product| {
            return .of(product, @intCast(scale));
        };
    };
    if (!a.isFinite() or !b.isFinite()) {
        if (a.kind == .nan or b.kind == .nan or a.isZero() or b.isZero()) return .nan;
        return if (a.isNegative() == b.isNegative()) .infinity else .minus_infinity;
    }
    var buffers: [2][21]u8 = undefined;
    const pairs = .{ pairsOf(a, &buffers[0]), pairsOf(b, &buffers[1]) };
    if (@max(pairs[0].list.len, pairs[1].list.len) <= 4 * Limbs.count_max and scale <= scale_max) {
        const is_negative = a.isNegative() != b.isNegative();
        return productOf(gpa, is_negative, pairs[0], pairs[1], @intCast(scale));
    }
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const arena = scratch.allocator();
    var product: Big = try .init(arena);
    try product.mul(&try toBig(arena, a), &try toBig(arena, b));
    if (scale <= scale_max) return ofBig(gpa, &product, scale);
    const surplus = try bigPowerOfTen(arena, scale - scale_max);
    return ofBig(gpa, &try quotientOf(arena, &product, &surplus, .nearest), scale_max);
}

/// Null if the product needs more bits. Without the signs, because the backend that Zig 0.17.1 has
/// for Debug builds misses some of the overflows of an i128 and of an i256.
fn shortProduct(a: i128, b: i128) ?i128 {
    const magnitude, const is_over = @mulWithOverflow(@abs(a), @abs(b));
    if (is_over == 1) return null;
    const value = std.math.cast(i128, magnitude) orelse return null;
    return if ((a < 0) == (b < 0)) value else -value;
}

/// Four pairs each, the lowest first.
const Limbs = struct {
    list: [count_max]u32,
    count: usize,

    /// Enough for most numbers, and few enough that no sum of products has more than 64 bits.
    const count_max = 32;
    const base = 100_000_000;

    fn of(pairs: []const u8) Limbs {
        assert(pairs.len <= 4 * count_max);
        // SAFETY: only those that are counted are read.
        var limbs: Limbs = .{ .list = undefined, .count = 0 };
        var end = pairs.len;
        while (end > 0) : (limbs.count += 1) {
            const start = end -| 4;
            var limb: u32 = 0;
            for (pairs[start..end]) |pair| limb = limb * 100 + pair;
            limbs.list[limbs.count] = limb;
            end = start;
        }
        return limbs;
    }
};

fn productOf(
    gpa: Allocator,
    is_negative: bool,
    a: Pairs,
    b: Pairs,
    scale: u16,
) RangeError!Numeric {
    const one: Limbs = .of(a.list);
    const other: Limbs = .of(b.list);
    var sums: [2 * Limbs.count_max]u64 = @splat(0);
    for (one.list[0..one.count], 0..) |x, i| {
        for (other.list[0..other.count], sums[i..][0..other.count]) |y, *sum| {
            sum.* += @as(u64, x) * y;
        }
    }
    const count = one.count + other.count;
    // SAFETY: the loop writes all that are read.
    var space: [8 * Limbs.count_max]u8 = undefined;
    const pairs = space[0 .. 4 * count];
    var carry: u64 = 0;
    for (sums[0..count], 0..) |sum, i| {
        var limb = (sum + carry) % Limbs.base;
        carry = (sum + carry) / Limbs.base;
        for (0..4) |place| {
            pairs[pairs.len - 1 - 4 * i - place] = @intCast(limb % 100);
            limb /= 100;
        }
    }
    assert(carry == 0);
    const end = @as(i64, a.end()) + b.end();
    return ofLoosePairs(gpa, is_negative, pairs, end + @as(i64, @intCast(pairs.len)), scale);
}

pub fn divide(gpa: Allocator, a: Numeric, b: Numeric) Error!Numeric {
    if (try quotientOfInfinite(a, b)) |result| return result;
    if (b.isZero()) return error.DivisionByZero;
    const scale = quotientScale(a, b);
    const shift = @as(i32, scale) + b.scale - a.scale;
    if (shift >= 0 and shift <= short_digits_max) {
        if (a.short()) |value_a| if (b.short()) |value_b| {
            const dividend = @as(i256, value_a) * powerOfTen(@intCast(shift));
            return ofWide(gpa, wholeOf(dividend, value_b, .nearest), scale);
        };
    }
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const arena = scratch.allocator();
    const dividend = try shifted(arena, a, @intCast(@max(shift, 0)));
    const divisor = try shifted(arena, b, @intCast(@max(-shift, 0)));
    return ofBig(gpa, &try quotientOf(arena, &dividend, &divisor, .nearest), scale);
}

/// The quotient if one of the two is not finite, and null if both are.
fn quotientOfInfinite(a: Numeric, b: Numeric) Error!?Numeric {
    if (a.kind == .nan or b.kind == .nan) return .nan;
    if (a.isFinite()) return if (b.isFinite()) null else .of(0, 0);
    if (!b.isFinite()) return .nan;
    if (b.isZero()) return error.DivisionByZero;
    return if (a.isNegative() == b.isNegative()) .infinity else .minus_infinity;
}

/// What is left of `a`, with its sign.
pub fn remainder(gpa: Allocator, a: Numeric, b: Numeric) Error!Numeric {
    if (a.kind == .nan or b.kind == .nan) return .nan;
    if (b.isZero()) return error.DivisionByZero;
    if (Aligned.of(a, b)) |pair| return ofWide(gpa, @rem(pair.a, pair.b), pair.scale);
    if (!a.isFinite()) return .nan;
    if (!b.isFinite()) return a.dupe(gpa);
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const arena = scratch.allocator();
    const pair: BigAligned = try .of(arena, a, b);
    var quotient: Big = try .init(arena);
    var rest: Big = try .init(arena);
    try quotient.divTrunc(&rest, &pair.a, &pair.b);
    return ofBig(gpa, &rest, pair.scale);
}

/// The quotient without its decimals.
pub fn wholeQuotient(gpa: Allocator, a: Numeric, b: Numeric) Error!Numeric {
    if (try quotientOfInfinite(a, b)) |result| return result;
    if (b.isZero()) return error.DivisionByZero;
    if (Aligned.of(a, b)) |pair| return ofWide(gpa, @divTrunc(pair.a, pair.b), 0);
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const arena = scratch.allocator();
    const pair: BigAligned = try .of(arena, a, b);
    return ofBig(gpa, &try quotientOf(arena, &pair.a, &pair.b, .toward_zero), 0);
}

/// The largest number that goes into both without a rest.
pub fn commonDivisor(gpa: Allocator, a: Numeric, b: Numeric) RangeError!Numeric {
    if (!a.isFinite() or !b.isFinite()) return .nan;
    if (Aligned.of(a, b)) |pair| {
        const one, const other = .{ @abs(pair.a), @abs(pair.b) };
        const divisor = if (one == 0 or other == 0) one | other else std.math.gcd(one, other);
        return ofWide(gpa, @intCast(divisor), pair.scale);
    }
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const pair: BigAligned = try .of(scratch.allocator(), a, b);
    return ofBig(gpa, &try bigDivisor(scratch.allocator(), &pair), pair.scale);
}

fn bigDivisor(arena: Allocator, pair: *const BigAligned) RangeError!Big {
    var one = try pair.a.clone();
    one.abs();
    var other = try pair.b.clone();
    other.abs();
    if (one.eqlZero()) return other;
    if (other.eqlZero()) return one;
    var divisor: Big = try .init(arena);
    try divisor.gcd(&one, &other);
    return divisor;
}

/// The smallest number that both go into without a rest.
pub fn commonMultiple(gpa: Allocator, a: Numeric, b: Numeric) RangeError!Numeric {
    if (!a.isFinite() or !b.isFinite()) return .nan;
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const arena = scratch.allocator();
    const pair: BigAligned = try .of(arena, a, b);
    if (a.isZero() or b.isZero()) return ofBig(gpa, &try .initSet(arena, 0), pair.scale);
    const divisor = try bigDivisor(arena, &pair);
    var multiple = try quotientOf(arena, &pair.a, &divisor, .toward_zero);
    try multiple.mul(&multiple, &pair.b);
    multiple.abs();
    return ofBig(gpa, &multiple, pair.scale);
}

/// How many whole parts of `b / count` there are in `a`. The two have the same sign, and `a` is not
/// larger than `b`.
pub fn wholeParts(gpa: Allocator, a: Numeric, b: Numeric, count: i64) RangeError!i64 {
    if (Aligned.of(a, b)) |pair| {
        assert(@abs(pair.a) <= @abs(pair.b));
        return @intCast(@divFloor(@as(i320, pair.a) * count, pair.b));
    }
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const arena = scratch.allocator();
    var pair: BigAligned = try .of(arena, a, b);
    try pair.a.mul(&pair.a, &try .initSet(arena, count));
    const parts = try quotientOf(arena, &pair.a, &pair.b, .toward_zero);
    return parts.toInt(i64) catch error.ValueOutOfRange;
}

// ── Digits ──

/// PostgreSQL gives a quotient at least 16 digits, and all decimals that the operands have. It
/// counts the digits in groups of four from the point on.
fn quotientScale(a: Numeric, b: Numeric) u16 {
    var buffers: [2][21]u8 = undefined;
    const groups_a: Groups = .of(a, &buffers[0]);
    const groups_b: Groups = .of(b, &buffers[1]);
    const borrow: i32 = if (groups_a.first() <= groups_b.first()) 1 else 0;
    const scale = 16 - 4 * (groups_a.weight - groups_b.weight - borrow);
    return @intCast(@min(@max(scale, a.scale, b.scale), precision_max));
}

/// The digits of a finite number in groups of four, as PostgreSQL keeps and sends them. The first
/// one counts 10000 ^ weight. The point is between two groups, and neither the first nor the last
/// one is 0.
pub const Groups = struct {
    pairs: []const u8,
    /// 1 if the first group has no more than two digits.
    lead: u1,
    weight: i32,

    /// Those of a short number are in the buffer.
    pub fn of(numeric: Numeric, buffer: *[21]u8) Groups {
        const pairs = pairsOf(numeric, buffer);
        if (pairs.list.len == 0) return .{ .pairs = &.{}, .lead = 0, .weight = 0 };
        return .{
            .pairs = pairs.list,
            .lead = @intCast(@mod(pairs.weight, 2)),
            .weight = @divFloor(pairs.weight - 1, 2),
        };
    }

    pub fn count(self: *const Groups) usize {
        return (self.pairs.len + self.lead + 1) / 2;
    }

    pub fn at(self: *const Groups, index: usize) u16 {
        assert(index < self.count());
        const hundreds: u16 = if (2 * index < self.lead) 0 else self.pairs[2 * index - self.lead];
        const next = 2 * index + 1 - self.lead;
        return hundreds * 100 + if (next < self.pairs.len) self.pairs[next] else 0;
    }

    fn first(self: *const Groups) u16 {
        return if (self.pairs.len == 0) 0 else self.at(0);
    }
};

/// How many digits stand before the point. Negative for the zeros between the point and the first
/// other digit. 0 for the number 0.
fn digitsBeforePoint(numeric: Numeric) i32 {
    var buffer: [21]u8 = undefined;
    const pairs = pairsOf(numeric, &buffer);
    if (pairs.list.len == 0) return 0;
    return 2 * pairs.weight - @intFromBool(pairs.list[0] < 10);
}

/// How a function takes digits off.
pub const Rounding = enum { nearest, toward_zero, down, up };

/// `a / b` as a whole number. For the nearest, a half goes away from zero.
fn wholeOf(a: i256, b: i256, rounding: Rounding) i256 {
    return switch (rounding) {
        .toward_zero => @divTrunc(a, b),
        .down => @divFloor(a, b),
        .up => -@divFloor(-a, b),
        .nearest => {
            const quotient = @divTrunc(a, b);
            const rest = @abs(@rem(a, b));
            if (2 * rest < @abs(b)) return quotient;
            return if ((a < 0) == (b < 0)) quotient + 1 else quotient - 1;
        },
    };
}

/// The same for large numbers.
pub fn quotientOf(
    arena: Allocator,
    a: *const Big,
    b: *const Big,
    rounding: Rounding,
) Allocator.Error!Big {
    var quotient: Big = try .init(arena);
    var rest: Big = try .init(arena);
    try quotient.divTrunc(&rest, a, b);
    if (rounding == .toward_zero or rest.eqlZero()) return quotient;
    const is_negative = a.isPositive() != b.isPositive();
    const is_farther = switch (rounding) {
        .toward_zero => false,
        .down => is_negative,
        .up => !is_negative,
        .nearest => has_half: {
            try rest.shiftLeft(&rest, 1);
            break :has_half rest.toConst().orderAbs(b.toConst()) != .lt;
        },
    };
    if (!is_farther) return quotient;
    try quotient.addScalar(&quotient, @as(i2, if (is_negative) -1 else 1));
    return quotient;
}

/// The value with `places` decimals. A negative number of places stands for zeros before the point.
pub fn rounded(
    gpa: Allocator,
    numeric: Numeric,
    places: i64,
    rounding: Rounding,
) RangeError!Numeric {
    if (!numeric.isFinite()) return numeric;
    // Further to the left, there is no digit left.
    const kept: i32 = @intCast(std.math.clamp(places, -digits_before_point_max - 1, scale_max));
    if (kept == numeric.scale) return numeric.dupe(gpa);
    if (kept < 0 and -kept > digitsBeforePoint(numeric)) return .of(0, 0);
    const zeros: u32 = @intCast(@max(-kept, 0));
    const scale: u32 = @intCast(@max(kept, 0));
    const surplus = @as(i32, numeric.scale) - kept;
    if (numeric.short()) |value| if (@abs(kept) <= short_digits_max) {
        if (surplus < 0) return ofWide(gpa, value * powerOfTen(@intCast(-surplus)), scale);
        const whole = wholeOf(value, powerOfTen(@intCast(surplus)), rounding);
        // 10 ^ 38 times 10 ^ 38 is the most that this can be.
        return ofWide(gpa, whole * powerOfTen(zeros), scale);
    };
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const arena = scratch.allocator();
    if (surplus < 0) return ofBig(gpa, &try shifted(arena, numeric, @intCast(-surplus)), scale);
    const divisor = try bigPowerOfTen(arena, @intCast(surplus));
    var whole = try quotientOf(arena, &try toBig(arena, numeric), &divisor, rounding);
    if (zeros > 0) try whole.mul(&whole, &try bigPowerOfTen(arena, zeros));
    return ofBig(gpa, &whole, scale);
}

/// The value for a type with a precision: with its decimals, and an error if there is no room for
/// the digits before the point.
pub fn fitted(gpa: Allocator, numeric: Numeric, precision: u16, scale: i16) RangeError!Numeric {
    assert(precision > 0 and precision <= precision_max);
    if (numeric.kind == .nan) return .nan;
    if (!numeric.isFinite()) return error.ValueOutOfRange;
    const result = try rounded(gpa, numeric, scale, .nearest);
    if (result.isZero() or digitsBeforePoint(result) <= @as(i32, precision) - scale) return result;
    result.free(gpa);
    return error.ValueOutOfRange;
}

/// The same number without the zeros at its end that stand behind the point.
pub fn trimmed(gpa: Allocator, numeric: Numeric) RangeError!Numeric {
    if (numeric.short()) |value| {
        var digits = value;
        var scale = numeric.scale;
        while (scale > 0 and @rem(digits, 10) == 0) : (scale -= 1) digits = @divExact(digits, 10);
        return .of(digits, scale);
    }
    if (!numeric.isFinite()) return numeric;
    var shorter = numeric;
    shorter.scale = decimalsOf(numeric);
    const digits = try digitsOf(gpa, shorter);
    defer gpa.free(digits);
    return ofDigits(gpa, numeric.isNegative(), digits, shorter.scale);
}

/// How many decimals a finite number needs.
pub fn decimalsOf(numeric: Numeric) u16 {
    if (numeric.isZero()) return 0;
    var buffer: [21]u8 = undefined;
    const pairs = pairsOf(numeric, &buffer);
    const last_is_zero = pairs.list[pairs.list.len - 1] % 10 == 0;
    const behind_point = 2 * (@as(i64, @intCast(pairs.list.len)) - pairs.weight);
    return @intCast(@max(behind_point - @intFromBool(last_is_zero), 0));
}

pub fn negated(gpa: Allocator, numeric: Numeric) RangeError!Numeric {
    if (numeric.short()) |value| return ofWide(gpa, -@as(i256, value), numeric.scale);
    return numeric.flipped().dupe(gpa);
}

pub fn absolute(gpa: Allocator, numeric: Numeric) RangeError!Numeric {
    return if (numeric.isNegative()) negated(gpa, numeric) else numeric.dupe(gpa);
}

// ── Sums ──

/// The sum of many numbers. As long as it has 76 digits at most, it needs no memory.
pub const Total = struct {
    wide: i256 = 0,
    scale: u16 = 0,
    /// Of the numbers that are not short, and of what had no room.
    rest: Numeric = .of(0, 0),

    pub fn deinit(self: *Total, gpa: Allocator) void {
        self.rest.free(gpa);
    }

    pub fn include(self: *Total, gpa: Allocator, numeric: Numeric) RangeError!void {
        const value = numeric.short() orelse return self.addRest(gpa, numeric);
        if (numeric.scale > self.scale) {
            const factor = powerOfTen(numeric.scale - self.scale);
            if (@abs(self.wide) > @divTrunc(std.math.maxInt(i256), factor)) {
                try self.flush(gpa);
                self.wide = 0;
            }
            self.wide *= factor;
            self.scale = numeric.scale;
        }
        const shift = self.scale - numeric.scale;
        const part = if (shift == 0) @as(i256, value) else @as(i256, value) * powerOfTen(shift);
        self.wide = std.math.add(i256, self.wide, part) catch emptied: {
            try self.flush(gpa);
            break :emptied part;
        };
    }

    /// Puts what is in `wide` to the rest. The caller sets it anew.
    fn flush(self: *Total, gpa: Allocator) RangeError!void {
        const part = try ofWide(gpa, self.wide, self.scale);
        defer part.free(gpa);
        try self.addRest(gpa, part);
    }

    fn addRest(self: *Total, gpa: Allocator, numeric: Numeric) RangeError!void {
        const sum = try add(gpa, self.rest, numeric);
        self.rest.free(gpa);
        self.rest = sum;
    }

    /// The caller owns it.
    pub fn result(self: *const Total, gpa: Allocator) RangeError!Numeric {
        const part = try ofWide(gpa, self.wide, self.scale);
        defer part.free(gpa);
        return add(gpa, self.rest, part);
    }
};

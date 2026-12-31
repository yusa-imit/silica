//! The values of the types BIT and BIT VARYING: rows of the digits 0 and 1.
//!
//! A value is one byte for its type, see `extended.zig`, and one that says how many bits at the
//! end do not count. Behind them come the bits, the first one highest in its byte. Those that do
//! not count are 0, so that equal values have equal bytes.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const Writer = std.Io.Writer;
const assert = std.debug.assert;

const reason = @import("reason.zig");
const Kind = @import("extended.zig").Kind;

pub const Error = error{ OutOfMemory, InvalidValue };

const head_size = 2;

/// The largest number in the parentheses, as in PostgreSQL.
pub const length_max = 83_886_080;

pub const Bits = struct {
    bytes: []const u8,
    count: usize,

    pub fn of(value: []const u8) Bits {
        assert(isValid(value));
        const bytes = value[head_size..];
        return .{ .bytes = bytes, .count = 8 * bytes.len - value[1] };
    }

    /// The bit at a place, counted from 0 at the left.
    pub fn at(self: Bits, place: usize) u1 {
        assert(place < self.count);
        return @truncate(self.bytes[place / 8] >> shiftOf(place));
    }

    /// Up to eight bits from a place on, at the left of the byte. Behind the end are zeros.
    fn byteAt(self: Bits, place: usize) u8 {
        const first = place / 8;
        if (first >= self.bytes.len) return 0;
        const both = @as(u16, self.bytes[first]) << 8 |
            if (first + 1 < self.bytes.len) self.bytes[first + 1] else 0;
        return @truncate(both >> @intCast(8 - place % 8));
    }

    /// How many bits are 1.
    pub fn ones(self: Bits) usize {
        var count: usize = 0;
        for (self.bytes) |byte| count += @popCount(byte);
        return count;
    }
};

fn shiftOf(place: usize) u3 {
    return @intCast(7 - place % 8);
}

/// Whether bytes of a file, whose first one is that of a `Kind` of this file, are a value.
pub fn isValid(value: []const u8) bool {
    if (value.len < head_size or value[1] > 7) return false;
    if (value.len == head_size) return value[1] == 0;
    const rest = (@as(u8, 1) << @intCast(value[1])) - 1;
    return value[value.len - 1] & rest == 0;
}

/// A value whose bits are all 0. The caller owns it.
fn zeros(gpa: Allocator, kind: Kind, count: usize) Allocator.Error![]u8 {
    assert(kind.isBits());
    const size = std.math.divCeil(usize, count, 8) catch unreachable; // SAFETY: 8 is not 0.
    const value = try gpa.alloc(u8, head_size + size);
    @memset(value, 0);
    value[0] = @backingInt(kind);
    value[1] = @intCast(8 * size - count);
    return value;
}

/// Makes those bits 0 that do not count.
fn finish(value: []u8) void {
    if (value[1] > 0) value[value.len - 1] &= @as(u8, 0xff) << @intCast(value[1]);
    assert(isValid(value));
}

/// So many bits from a place on, with zeros where there are none.
fn copied(
    gpa: Allocator,
    kind: Kind,
    bits: Bits,
    start: usize,
    count: usize,
) Allocator.Error![]u8 {
    const value = try zeros(gpa, kind, count);
    for (value[head_size..], 0..) |*byte, i| byte.* = bits.byteAt(start + 8 * i);
    finish(value);
    return value;
}

// ── Texts ────────────────────────

/// `0101`, `b0101` or `x5`, with as many bits as it has. The caller owns the value.
pub fn read(gpa: Allocator, kind: Kind, text: []const u8) Error![]u8 {
    const is_hex = text.len > 0 and std.ascii.toLower(text[0]) == 'x';
    const has_letter = is_hex or (text.len > 0 and std.ascii.toLower(text[0]) == 'b');
    const digits = text[@intFromBool(has_letter)..];
    const width: usize = if (is_hex) 4 else 1;
    const value = try zeros(gpa, kind, digits.len * width);
    errdefer gpa.free(value);
    const bytes = value[head_size..];
    if (wrongDigit(digits, if (is_hex) 16 else 2)) |wrong| {
        const message = "\"{s}\" is not a valid {s} digit";
        const args = .{ wrong, if (is_hex) "hexadecimal" else "binary" };
        return reason.give(error.InvalidValue, "22P02", message, args);
    }
    for (digits, 0..) |digit, i| {
        const number = std.fmt.charToDigit(digit, 16) catch unreachable; // SAFETY: see above.
        const place = i * width;
        bytes[place / 8] |= number << @intCast(8 - width - place % 8);
    }
    assert(isValid(value));
    return value;
}

/// The first character that is no digit, or null if all are.
pub fn wrongDigit(digits: []const u8, base: u8) ?[]const u8 {
    for (digits, 0..) |digit, i| {
        _ = std.fmt.charToDigit(digit, base) catch {
            const length = std.unicode.utf8ByteSequenceLength(digit) catch 1;
            return digits[i..][0..@min(length, digits.len - i)];
        };
    }
    return null;
}

pub fn write(out: *Writer, value: []const u8) Writer.Error!void {
    const bits: Bits = .of(value);
    for (0..bits.count) |place| try out.writeByte('0' + @as(u8, bits.at(place)));
}

// ── Other types and lengths ──────────────

/// The value as one of the type with the length, or with any if that is 0. A CAST in a statement
/// cuts it or adds zeros at the end, and other values have to fit. The caller owns the result.
pub fn resized(
    gpa: Allocator,
    value: []const u8,
    kind: Kind,
    length: usize,
    is_explicit: bool,
) Error![]u8 {
    const bits: Bits = .of(value);
    const count = if (length == 0 or (kind == .varbit and bits.count <= length))
        bits.count
    else
        length;
    if (count != bits.count and !is_explicit) {
        if (kind == .varbit) {
            const text = "bit string too long for type bit varying({d})";
            return reason.give(error.InvalidValue, "22001", text, .{length});
        }
        const text = "bit string length {d} does not match type bit({d})";
        return reason.give(error.InvalidValue, "22026", text, .{ bits.count, length });
    }
    return copied(gpa, kind, bits, 0, count);
}

/// The lowest bits of a number. The caller owns the value.
pub fn ofInteger(gpa: Allocator, number: i64, length: usize) Allocator.Error![]u8 {
    const count = @max(length, 1);
    const value = try zeros(gpa, .bit, count);
    const bytes = value[head_size..];
    for (0..count) |from_end| {
        const place = count - 1 - from_end;
        const bit: u8 = @truncate(@as(u64, @bitCast(number >> @intCast(@min(from_end, 63)))) & 1);
        bytes[place / 8] |= bit << shiftOf(place);
    }
    return value;
}

pub const IntegerSize = enum(u8) { int4 = 32, int8 = 64 };

/// The number whose lowest bits these are, or null if there are more bits than it has.
pub fn toInteger(value: []const u8, size: IntegerSize) ?i64 {
    const bits: Bits = .of(value);
    if (bits.count > @backingInt(size)) return null;
    var number: u64 = 0;
    for (0..bits.count) |place| number = number << 1 | bits.at(place);
    return switch (size) {
        .int4 => @as(i32, @bitCast(@as(u32, @intCast(number)))),
        .int8 => @bitCast(number),
    };
}

// ── Comparison ────────────────────────

/// The bits count and not the type, so that a BIT can be equal to a BIT VARYING.
pub fn order(a: []const u8, b: []const u8) Order {
    const left, const right = .{ Bits.of(a), Bits.of(b) };
    const shorter = @min(left.bytes.len, right.bytes.len);
    const of_bytes = std.mem.order(u8, left.bytes[0..shorter], right.bytes[0..shorter]);
    return if (of_bytes != .eq) of_bytes else std.math.order(left.count, right.count);
}

pub fn hash(hasher: anytype, value: []const u8) void {
    hasher.update(value[1..]);
}

/// Bytes for an index whose order is that of the values, also if others stand behind them.
pub fn appendKey(gpa: Allocator, key: *std.ArrayList(u8), value: []const u8) Allocator.Error!void {
    for (value[head_size..]) |byte| {
        try key.append(gpa, byte);
        if (byte == 0) try key.append(gpa, 0xff); // The end is two zeros.
    }
    try key.appendSlice(gpa, &.{ 0, 0, 8 - value[1] });
}

// ── The protocol ────────────────────────

pub fn writeBinary(out: *Writer, value: []const u8) Writer.Error!void {
    const bits: Bits = .of(value);
    try out.writeInt(u32, @intCast(bits.count), .big);
    try out.writeAll(bits.bytes);
}

/// The caller owns the value.
pub fn readBinary(gpa: Allocator, kind: Kind, bytes: []const u8) Error![]u8 {
    const missing = "insufficient data left in message";
    if (bytes.len < 4) return reason.give(error.InvalidValue, "08P01", missing, .{});
    const count = std.mem.readInt(u32, bytes[0..4], .big);
    if (count > std.math.maxInt(i32) - 8) {
        const text = "invalid length in external bit string";
        return reason.give(error.InvalidValue, "22P03", text, .{});
    }
    const size: usize = (count + 7) / 8;
    if (bytes.len - 4 < size) return reason.give(error.InvalidValue, "08P01", missing, .{});
    if (bytes.len - 4 > size) return error.InvalidValue;
    const value = try zeros(gpa, kind, count);
    @memcpy(value[head_size..], bytes[4..]);
    finish(value);
    return value;
}

// ── Operators ────────────────────────

/// `a || b`.
pub fn joined(gpa: Allocator, a: []const u8, b: []const u8) Allocator.Error![]u8 {
    const left, const right = .{ Bits.of(a), Bits.of(b) };
    const value = try zeros(gpa, .varbit, left.count + right.count);
    const bytes = value[head_size..];
    @memcpy(bytes[0..left.bytes.len], left.bytes);
    putAt(bytes, left.count, right);
    assert(isValid(value));
    return value;
}

/// Puts bits where there are only zeros yet.
fn putAt(bytes: []u8, start: usize, bits: Bits) void {
    for (bits.bytes, 0..) |byte, i| {
        const place = start + 8 * i;
        const both = @as(u16, byte) << @intCast(8 - place % 8);
        bytes[place / 8] |= @truncate(both >> 8);
        // What does not count is 0, and there can be no byte for it.
        if (place / 8 + 1 < bytes.len) bytes[place / 8 + 1] |= @truncate(both);
    }
}

pub const Operation = enum { @"and", @"or", xor };

/// `a & b`, `a | b` and `a # b`. Both have to have the same length.
pub fn combined(
    gpa: Allocator,
    operation: Operation,
    a: []const u8,
    b: []const u8,
) Error![]u8 {
    if (Bits.of(a).count != Bits.of(b).count) {
        var buffer: [3]u8 = undefined;
        const name = std.ascii.upperString(&buffer, @tagName(operation));
        const text = "cannot {s} bit strings of different sizes";
        return reason.give(error.InvalidValue, "22026", text, .{name});
    }
    const value = try gpa.dupe(u8, a);
    value[0] = @backingInt(Kind.bit);
    for (value[head_size..], b[head_size..]) |*byte, other| byte.* = switch (operation) {
        .@"and" => byte.* & other,
        .@"or" => byte.* | other,
        .xor => byte.* ^ other,
    };
    return value;
}

/// `~a`.
pub fn inverted(gpa: Allocator, a: []const u8) Allocator.Error![]u8 {
    const value = try gpa.dupe(u8, a);
    value[0] = @backingInt(Kind.bit);
    for (value[head_size..]) |*byte| byte.* = ~byte.*;
    finish(value);
    return value;
}

/// `a << distance`, and to the right for one below 0. The length stays.
pub fn shifted(gpa: Allocator, a: []const u8, distance: i64) Allocator.Error![]u8 {
    const bits: Bits = .of(a);
    const steps: usize = @intCast(@min(@abs(distance), bits.count));
    if (distance >= 0) return copied(gpa, .bit, bits, steps, bits.count);
    const value = try zeros(gpa, .bit, bits.count);
    const bytes = value[head_size..];
    for (bytes, 0..) |*byte, i| {
        const start = 8 * i;
        // The bits before the first one are zeros too.
        byte.* = if (start >= steps)
            bits.byteAt(start - steps)
        else if (start + 8 > steps)
            bits.byteAt(0) >> @intCast(steps - start)
        else
            0;
    }
    finish(value);
    return value;
}

// ── Functions ────────────────────────

/// So many bits from `start` on, which counts from 1, or all behind it. The caller owns the value.
pub fn part(gpa: Allocator, a: []const u8, start: i64, length: ?i64) Error![]u8 {
    if (length) |wanted| if (wanted < 0) return refuseLength();
    const bits: Bits = .of(a);
    const end = bits.count + 1;
    const last: i64 = if (length) |wanted| start +| wanted else @intCast(end);
    const from: usize = @intCast(std.math.clamp(start, 1, @as(i64, @intCast(end))));
    const to: usize = @intCast(std.math.clamp(last, 1, @as(i64, @intCast(end))));
    return copied(gpa, .bit, bits, from - 1, to -| from);
}

fn refuseLength() Error {
    const text = "negative substring length not allowed";
    return reason.give(error.InvalidValue, "22011", text, .{});
}

/// `a` with `new` in the place of so many bits from `start` on. The caller owns the value.
pub fn replaced(
    gpa: Allocator,
    a: []const u8,
    new: []const u8,
    start: i64,
    length: ?i64,
) Error![]u8 {
    if (start <= 0) return refuseLength();
    const count = length orelse @as(i64, @intCast(Bits.of(new).count));
    const before = try part(gpa, a, 1, start - 1);
    defer gpa.free(before);
    const after = try part(gpa, a, start +| count, null);
    defer gpa.free(after);
    const first = try joined(gpa, before, new);
    defer gpa.free(first);
    const value = try joined(gpa, first, after);
    value[0] = @backingInt(Kind.bit);
    return value;
}

/// Where the bits stand in others, counted from 1, or 0.
pub fn positionOf(whole: []const u8, wanted: []const u8) usize {
    const bits, const others = .{ Bits.of(whole), Bits.of(wanted) };
    if (others.count > bits.count or bits.count == 0) return 0;
    for (0..bits.count - others.count + 1) |start| {
        const is_there = for (others.bytes, 0..) |byte, i| {
            const counted = @min(others.count - 8 * i, 8);
            const mask = @as(u8, 0xff) << @intCast(8 - counted);
            if ((bits.byteAt(start + 8 * i) ^ byte) & mask != 0) break false;
        } else true;
        if (is_there) return start + 1;
    }
    return 0;
}

/// Whether the place of a bit, counted from 0 at the left, is there.
pub fn checkPlace(bits: Bits, place: i64) Error!usize {
    if (place >= 0 and place < bits.count) return @intCast(place);
    const text = "bit index {d} out of valid range (0..{d})";
    const last = @as(i64, @intCast(bits.count)) - 1;
    return reason.give(error.InvalidValue, "2202E", text, .{ place, last });
}

/// `a` with another bit at a place. The caller owns the value.
pub fn withBit(gpa: Allocator, a: []const u8, place: i64, new: i64) Error![]u8 {
    const at = try checkPlace(.of(a), place);
    if (new != 0 and new != 1) {
        return reason.give(error.InvalidValue, "22023", "new bit must be 0 or 1", .{});
    }
    const value = try gpa.dupe(u8, a);
    value[0] = @backingInt(Kind.bit);
    const byte = &value[head_size + at / 8];
    const mask = @as(u8, 1) << shiftOf(at);
    byte.* = if (new == 1) byte.* | mask else byte.* & ~mask;
    return value;
}

// ── Tests ────────────────────────

const testing = std.testing;

fn expectText(expected: []const u8, value: []const u8) !void {
    var buffer: [200]u8 = undefined;
    var out: Writer = .fixed(&buffer);
    try testing.expect(isValid(value));
    try write(&out, value);
    try testing.expectEqualStrings(expected, out.buffered());
}

/// Bits and their text, so that each function can be compared with one for texts.
const Sample = struct {
    text: []const u8,
    value: []u8,

    fn random(arena: Allocator, numbers: std.Random, length: usize) !Sample {
        const text = try arena.alloc(u8, length);
        for (text) |*digit| digit.* = numbers.intRangeAtMost(u8, '0', '1');
        return .{ .text = text, .value = try read(arena, .bit, text) };
    }
};

test "all operators give what they give for the texts" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(testing.random_seed);
    const numbers = prng.random();
    for (0..400) |i| {
        const a: Sample = try .random(arena, numbers, i % 40);
        const b: Sample = try .random(arena, numbers, numbers.uintLessThan(usize, 20));
        try expectText(a.text, a.value);
        const both = try std.mem.concat(arena, u8, &.{ a.text, b.text });
        try expectText(both, try joined(arena, a.value, b.value));

        const steps = numbers.uintAtMost(usize, a.text.len + 3);
        const kept = a.text[@min(steps, a.text.len)..];
        const left = try arena.alloc(u8, a.text.len);
        @memset(left, '0');
        const right = try arena.dupe(u8, left);
        @memcpy(left[0..kept.len], kept);
        @memcpy(right[a.text.len - kept.len ..], a.text[0..kept.len]);
        try expectText(left, try shifted(arena, a.value, @intCast(steps)));
        try expectText(right, try shifted(arena, a.value, -@as(i64, @intCast(steps))));

        try expectText(kept, try part(arena, a.value, @intCast(steps + 1), null));
        const short = kept[0..@min(kept.len, 5)];
        try expectText(short, try part(arena, a.value, @intCast(steps + 1), 5));
        const place = if (b.text.len == 0 and a.text.len > 0)
            1
        else if (std.mem.find(u8, a.text, b.text)) |at|
            if (a.text.len > 0) at + 1 else 0
        else
            0;
        try testing.expectEqual(place, positionOf(a.value, b.value));
        try testing.expectEqual(std.mem.countScalar(u8, a.text, '1'), Bits.of(a.value).ones());
    }
}

test "the order is that of PostgreSQL, and that of the keys of an index" {
    // Behind equal bytes the length counts, so 00000001 is before 1.
    const texts = [_][]const u8{
        "",          "0",         "00",       "00000000", "000000000", "0000000000000001",
        "00000001",  "000000011", "00000010", "01",       "1",         "10",
        "100000000", "11",
    };
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for (texts, 0..) |a, i| for (texts, 0..) |b, j| {
        const left, const right = .{ try read(arena, .bit, a), try read(arena, .varbit, b) };
        try testing.expectEqual(std.math.order(i, j), order(left, right));
        var keys: [2]std.ArrayList(u8) = .{ .empty, .empty };
        try appendKey(arena, &keys[0], left);
        try appendKey(arena, &keys[1], right);
        for (&keys) |*key| try key.append(arena, 0xff);
        const of_keys = std.mem.order(u8, keys[0].items, keys[1].items);
        try testing.expectEqual(std.math.order(i, j), of_keys);
    };
}

test "numbers" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    try expectText("00000101", try ofInteger(arena, 5, 8));
    try expectText("01", try ofInteger(arena, 5, 2));
    try expectText("1", try ofInteger(arena, 5, 0));
    try expectText(&@as([70]u8, @splat('1')), try ofInteger(arena, -1, 70));
    for ([_]i64{ 0, 1, -1, 77, std.math.minInt(i64), std.math.maxInt(i64) }) |number| {
        const value = try ofInteger(arena, number, 64);
        try testing.expectEqual(number, toInteger(value, .int8));
        try testing.expectEqual(null, toInteger(value, .int4));
    }
    try testing.expectEqual(-1, toInteger(try ofInteger(arena, -1, 32), .int4));
    try testing.expectEqual(255, toInteger(try read(arena, .bit, "xFF"), .int4));
}

test "damaged bytes are no value" {
    const value = try read(testing.allocator, .bit, "10101");
    defer testing.allocator.free(value);
    try testing.expect(isValid(value));
    try testing.expect(!isValid(value[0..1]));
    try testing.expect(!isValid(value[0..2]));
    value[2] |= 1; // A bit that does not count.
    try testing.expect(!isValid(value));
    value[1] = 8;
    try testing.expect(!isValid(value));
}

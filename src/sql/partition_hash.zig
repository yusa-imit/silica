//! The number that says which partition of PARTITION BY HASH has a row. It is the one of
//! PostgreSQL, so that the rows of its partitions fit into the same ones here, and the other way
//! round. For the types that PostgreSQL has no such number for, or that have other bytes there, it
//! is made of the bytes that an index has: arrays, rows, ranges, JSONB and the labels of an ENUM.

const std = @import("std");
const Allocator = std.mem.Allocator;

const calendar = @import("calendar.zig");
const executor = @import("executor.zig");
const Value = executor.Value;
const letters = @import("../util/letters.zig");
const Network = @import("network.zig").Network;
const value_key = @import("value_key.zig");

const seed: u64 = 0x7A5B_2236_7996_DCFD;

/// For the values of a key.
pub fn ofRow(scratch: Allocator, values: []const Value) Allocator.Error!u64 {
    var all: u64 = 0;
    for (values) |value| {
        if (value == .null_value) continue;
        const own = try ofValue(scratch, value);
        all ^= own +% 0x49a0_f4dd_15e5_a8e3 +% (all << 54) +% (all >> 7);
    }
    return all;
}

fn ofValue(scratch: Allocator, value: Value) Allocator.Error!u64 {
    return switch (value) {
        .integer => |integer| ofInteger(integer),
        .boolean => |is_true| ofNumber(@intFromBool(is_true)),
        .date => |days| ofInteger(since2000(days, 10_957)),
        .time => |micros| ofInteger(micros),
        .timestamp, .timestamptz => |micros| {
            return ofInteger(since2000(micros, 10_957 * calendar.micros_per_day));
        },
        .interval => |interval| ofInteger(@truncate(executor.intervalMicros(interval))),
        .real => |real| if (real == 0) seed else ofBytes(std.mem.asBytes(&ofReal(real))),
        .numeric => |numeric| ofNumeric(numeric),
        .text => |text| ofBytes(text),
        .blob => |bytes| ofBytes(bytes),
        .citext => |text| ofBytes(try smallLetters(scratch, text)),
        .uuid => |uuid| ofBytes(&uuid),
        .inet, .cidr => |network| ofNetwork(&network),
        else => {
            var key: std.ArrayList(u8) = .empty;
            try value_key.append(scratch, &key, value);
            return ofBytes(key.items);
        },
    };
}

/// PostgreSQL counts days and microseconds from the year 2000, and has the infinite ones at the
/// ends of the integers.
fn since2000(value: anytype, start: @TypeOf(value)) i64 {
    const Number = @TypeOf(value);
    if (value == std.math.maxInt(Number) or value == std.math.minInt(Number)) return value;
    return @as(i64, value) - start;
}

fn ofReal(real: f64) u64 {
    return @bitCast(if (std.math.isNan(real)) std.math.nan(f64) else real);
}

fn smallLetters(scratch: Allocator, text: []const u8) Allocator.Error![]const u8 {
    var result: std.ArrayList(u8) = .empty;
    var small: letters.Small = .{ .text = text };
    while (small.next()) |byte| try result.append(scratch, byte);
    return result.items;
}

fn ofNetwork(network: *const Network) u64 {
    var bytes: [2 + Network.bytes_max]u8 = undefined; // SAFETY: only what is written is read.
    bytes[0] = if (network.is_v6) 3 else 2;
    bytes[1] = network.prefix;
    const address = network.bytes();
    @memcpy(bytes[2..][0..address.len], address);
    return ofBytes(bytes[0 .. 2 + address.len]);
}

/// PostgreSQL has four digits in each i16, the point between two of them, and leaves out zeros at
/// both ends.
fn ofNumeric(numeric: Value.Numeric) u64 {
    const base = 10_000;
    var rest: u128 = @abs(numeric.value);
    if (rest == 0) return seed -% 1;
    var groups: [12]i16 = undefined; // SAFETY: only what is written is read.
    var start = groups.len;
    // The digits behind the point fill whole groups. This can need more room than an u128 has.
    const lacking = (4 - numeric.scale % 4) % 4;
    const divisor = std.math.pow(u128, 10, 4 - lacking);
    const first: u128 = (rest % divisor) * std.math.pow(u128, 10, lacking);
    start -= 1;
    groups[start] = @intCast(first);
    rest /= divisor;
    while (rest > 0) : (rest /= base) {
        start -= 1;
        groups[start] = @intCast(rest % base);
    }
    var end = groups.len;
    while (groups[end - 1] == 0) end -= 1;
    while (groups[start] == 0) start += 1;
    const behind: i32 = (numeric.scale + lacking) / 4;
    const weight = @as(i32, @intCast(groups.len - start)) - behind - 1;
    return ofBytes(std.mem.sliceAsBytes(groups[start..end])) ^ @as(u64, @bitCast(@as(i64, weight)));
}

/// An integer has the same number whatever its size is.
fn ofInteger(integer: i64) u64 {
    const bits: u64 = @bitCast(integer);
    const low: u32 = @truncate(bits);
    const high: u32 = @truncate(bits >> 32);
    return ofNumber(low ^ if (integer >= 0) high else ~high);
}

// ── The hash function of PostgreSQL, which is one by Bob Jenkins ──

const State = struct {
    a: u32,
    b: u32,
    c: u32,

    fn init(length: usize) State {
        const start: u32 = 0x9e37_79b9 +% @as(u32, @truncate(length)) +% 3_923_095;
        var state: State = .{ .a = start, .b = start, .c = start };
        state.a +%= @truncate(seed >> 32);
        state.b +%= @truncate(seed);
        state.mix();
        return state;
    }

    fn mix(self: *State) void {
        inline for (.{ .{ "a", "c", "b", 4 }, .{ "b", "a", "c", 6 }, .{ "c", "b", "a", 8 } } ++
            .{ .{ "a", "c", "b", 16 }, .{ "b", "a", "c", 19 }, .{ "c", "b", "a", 4 } }) |step|
        {
            const own = &@field(self, step[0]);
            const other = &@field(self, step[1]);
            own.* -%= other.*;
            own.* ^= std.math.rotl(u32, other.*, step[3]);
            other.* +%= @field(self, step[2]);
        }
    }

    fn finish(self: *State) u64 {
        inline for (.{ .{ "c", "b", 14 }, .{ "a", "c", 11 }, .{ "b", "a", 25 } } ++
            .{ .{ "c", "b", 16 }, .{ "a", "c", 4 }, .{ "b", "a", 14 }, .{ "c", "b", 24 } }) |step|
        {
            const own = &@field(self, step[0]);
            const other = @field(self, step[1]);
            own.* ^= other;
            own.* -%= std.math.rotl(u32, other, step[2]);
        }
        return @as(u64, self.b) << 32 | self.c;
    }
};

fn ofNumber(number: u32) u64 {
    var state: State = .init(4);
    state.a +%= number;
    return state.finish();
}

fn ofBytes(bytes: []const u8) u64 {
    var state: State = .init(bytes.len);
    var rest = bytes;
    while (rest.len >= 12) : (rest = rest[12..]) {
        state.a +%= std.mem.readInt(u32, rest[0..4], .little);
        state.b +%= std.mem.readInt(u32, rest[4..8], .little);
        state.c +%= std.mem.readInt(u32, rest[8..12], .little);
        state.mix();
    }
    // The lowest byte of `c` is for the length.
    var last: [13]u8 = @splat(0);
    @memcpy(last[0..@min(rest.len, 8)], rest[0..@min(rest.len, 8)]);
    if (rest.len > 8) @memcpy(last[9..][0 .. rest.len - 8], rest[8..]);
    state.a +%= std.mem.readInt(u32, last[0..4], .little);
    state.b +%= std.mem.readInt(u32, last[4..8], .little);
    state.c +%= std.mem.readInt(u32, last[8..12], .little);
    return state.finish();
}

const testing = std.testing;

/// The number for one value, as `satisfies_hash_partition` of PostgreSQL 16 has it.
fn expectHash(expected: u64, value: Value) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    try testing.expectEqual(expected, try ofValue(arena.allocator(), value));
}

test "the numbers of PostgreSQL" {
    try expectHash(5968994663651403477, .{ .integer = 1 });
    try expectHash(5466844944386338076, .{ .integer = -5 });
    try expectHash(@bitCast(@as(i64, -7398081950059745880)), .{ .integer = 12345678901234 });
    try expectHash(@bitCast(@as(i64, -2635279551741001039)), .{ .text = "hello" });
    try expectHash(@bitCast(@as(i64, -5700645584453517373)), .{ .text = "" });
    try expectHash(@bitCast(@as(i64, -4872193609808380173)), .{ .text = "hello world, how are" });
    try expectHash(@bitCast(@as(i64, -7425094147693931516)), .{ .date = 19782 });
    try expectHash(5999286895118426738, .{ .timestamp = 1709168523000000 });
    try expectHash(5968994663651403477, .{ .boolean = true });
    try expectHash(@bitCast(@as(i64, -2826383321045882978)), .{ .real = 1.5 });
    try expectHash(@bitCast(@as(i64, -6475869854796787835)), .{ .real = std.math.nan(f64) });
    const month: Value.Interval = .{ .months = 1, .days = 2, .micros = 3 * std.time.us_per_hour };
    try expectHash(@bitCast(@as(i64, -8629986259507562974)), .{ .interval = month });
    const uuid = [_]u8{
        0xa0, 0xee, 0xbc, 0x99, 0x9c, 0x0b, 0x4e, 0xf8, //
        0xbb, 0x6d, 0x6b, 0xb9, 0xbd, 0x38, 0x0a, 0x11,
    };
    try expectHash(424513190990560493, .{ .uuid = uuid });
    const v4: Network = try .parseInet("10.0.0.1/8");
    try expectHash(@bitCast(@as(i64, -3798725246030467143)), .{ .inet = v4 });
    const v6: Network = try .parseCidr("2001:db8::/32");
    try expectHash(1293225884648610890, .{ .cidr = v6 });
}

test "the numbers of PostgreSQL for NUMERIC" {
    const cases = [_]struct { i128, u8, i64 }{
        .{ 15, 1, 1234047083305210387 },
        .{ 150, 2, 1234047083305210387 },
        .{ 12, 5, 3073084697884637736 },
        .{ -120000, 0, 932259317597961880 },
        .{ 0, 3, 8816678312871386364 },
        .{ 99999999999999999999999999999999999999, 0, -675504992904511960 },
        .{ 1234567891, 3, 1403375146356330424 },
    };
    for (cases) |case| {
        const numeric: Value.Numeric = .{ .value = case[0], .scale = case[1] };
        try expectHash(@bitCast(case[2]), .{ .numeric = numeric });
    }
}

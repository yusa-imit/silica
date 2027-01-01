//! A short form of a vector: one byte for each number, which is a part of the largest of them. The
//! graph of `nearest_graph.zig` compares these, because they take a quarter of the room and of the
//! time. Two vectors that are close to each other can have the wrong order then, so whoever
//! searches looks at the vectors themselves for the last choice.
//!
//! Layout: [scale f32][square f32][number i8 ...], all little-endian. A number of the vector is
//! about `scale` times its byte, and `square` is the sum of the squares of them.

const std = @import("std");
const assert = std.debug.assert;

/// How far two vectors are from each other. The numbers stand in files.
pub const Measure = enum(u8) {
    /// The square of the length of the straight line between them, which has the same order.
    l2 = 1,
    /// The inner product with the other sign: the nearest vector has the least.
    inner_product = 2,
    /// 1 without the cosine of the angle between them. Each vector gets the length 1.
    cosine = 3,
    /// The sum of the distances in each dimension.
    l1 = 4,
};

const head_length = 8;
/// The largest byte. -128 is not used, so that two products have room in 16 bits.
const byte_max = 127;

pub fn lengthOf(dimensions: usize) usize {
    return head_length + dimensions;
}

/// Writes the short form of the vector whose numbers `at(context, place)` gives. False if the
/// vector has no direction, and the measure needs one.
pub fn encode(
    measure: Measure,
    context: anytype,
    comptime at: fn (@TypeOf(context), usize) f32,
    code: []u8,
) bool {
    const bytes = code[head_length..];
    var largest: f32 = 0;
    for (0..bytes.len) |i| largest = @max(largest, @abs(at(context, i)));
    if (largest == 0) {
        @memset(code, 0);
        return measure != .cosine;
    }
    var sum: i64 = 0;
    for (bytes, 0..) |*byte, i| {
        const number: i8 = @intFromFloat(@round(at(context, i) / largest * byte_max));
        byte.* = @bitCast(number);
        sum += @as(i32, number) * number;
    }
    const length = @sqrt(@as(f64, @floatFromInt(sum)));
    const scale: f64 = if (measure == .cosine) 1 / length else @as(f64, largest) / byte_max;
    writeReal(code[0..4], @floatCast(scale));
    writeReal(code[4..8], @floatCast(scale * scale * length * length));
    return true;
}

fn writeReal(bytes: *[4]u8, real: f32) void {
    std.mem.writeInt(u32, bytes, @bitCast(real), .little);
}

fn readReal(bytes: *const [4]u8) f64 {
    return @as(f32, @bitCast(std.mem.readInt(u32, bytes, .little)));
}

/// The distance of two codes with the same number of dimensions.
pub fn distance(measure: Measure, a: []const u8, b: []const u8) f32 {
    assert(a.len == b.len);
    const scale_a = readReal(a[0..4]);
    const scale_b = readReal(b[0..4]);
    const numbers_a: []const i8 = @ptrCast(a[head_length..]);
    const numbers_b: []const i8 = @ptrCast(b[head_length..]);
    if (measure == .l1) return sumOfDifferences(numbers_a, numbers_b, scale_a, scale_b);
    const product = scale_a * scale_b * @as(f64, @floatFromInt(productOf(numbers_a, numbers_b)));
    return @floatCast(switch (measure) {
        .l2 => @max(0, readReal(a[4..8]) + readReal(b[4..8]) - 2 * product),
        .inner_product => -product,
        .cosine => 1 - product,
        .l1 => unreachable, // SAFETY: it returned above.
    });
}

const lanes = 16;

/// The sum has room for more than 100,000 dimensions.
fn productOf(a: []const i8, b: []const i8) i32 {
    const Words = @Vector(lanes, i16);
    const Sums = @Vector(lanes / 2, i32);
    var sums: Sums = @splat(0);
    var i: usize = 0;
    while (i + lanes <= a.len) : (i += lanes) {
        const left: Words = @as(@Vector(lanes, i8), a[i..][0..lanes].*);
        const right: Words = @as(@Vector(lanes, i8), b[i..][0..lanes].*);
        const products = left *% right;
        const evens = std.simd.extract(products, 0, lanes / 2);
        const odds = std.simd.extract(products, lanes / 2, lanes / 2);
        // Two products are less than 2^15.
        sums +%= @as(Sums, evens +% odds);
    }
    var sum: i32 = @reduce(.Add, sums);
    while (i < a.len) : (i += 1) sum += @as(i32, a[i]) * b[i];
    return sum;
}

fn sumOfDifferences(a: []const i8, b: []const i8, scale_a: f64, scale_b: f64) f32 {
    const Reals = @Vector(lanes, f32);
    const by_a: Reals = @splat(@floatCast(scale_a));
    const by_b: Reals = @splat(@floatCast(scale_b));
    var sums: Reals = @splat(0);
    var i: usize = 0;
    while (i + lanes <= a.len) : (i += lanes) {
        const left: Reals = @floatFromInt(@as(@Vector(lanes, i8), a[i..][0..lanes].*));
        const right: Reals = @floatFromInt(@as(@Vector(lanes, i8), b[i..][0..lanes].*));
        sums += @abs(left * by_a - right * by_b);
    }
    var sum: f64 = @reduce(.Add, sums);
    while (i < a.len) : (i += 1) {
        const left = @as(f64, @floatFromInt(a[i])) * scale_a;
        sum += @abs(left - @as(f64, @floatFromInt(b[i])) * scale_b);
    }
    return @floatCast(sum);
}

// ── Tests ──

const testing = std.testing;

fn encodeForTest(measure: Measure, numbers: []const f32, code: []u8) bool {
    const Numbers = struct {
        fn at(list: []const f32, place: usize) f32 {
            return list[place];
        }
    };
    return encode(measure, numbers, Numbers.at, code);
}

test "the distance of two codes is about that of their vectors" {
    const dimensions = 37; // Some are behind the last whole group.
    var random: std.Random.DefaultPrng = .init(1);
    for (0..50) |_| {
        var a: [dimensions]f32 = undefined; // SAFETY: the loop fills both.
        var b: [dimensions]f32 = undefined;
        for (&a, &b) |*x, *y| {
            x.* = random.random().floatNorm(f32);
            y.* = x.* + random.random().floatNorm(f32);
        }
        var l2: f32 = 0;
        var l1: f32 = 0;
        var product: f32 = 0;
        var square_a: f32 = 0;
        var square_b: f32 = 0;
        for (a, b) |x, y| {
            l2 += (x - y) * (x - y);
            l1 += @abs(x - y);
            product += x * y;
            square_a += x * x;
            square_b += y * y;
        }
        const wanted = [_]struct { Measure, f32 }{
            .{ .l2, l2 },
            .{ .l1, l1 },
            .{ .inner_product, -product },
            .{ .cosine, 1 - product / @sqrt(square_a * square_b) },
        };
        for (wanted) |pair| {
            const measure, const exact = pair;
            var codes: [2][lengthOf(dimensions)]u8 = undefined; // SAFETY: filled by `encode`.
            try testing.expect(encodeForTest(measure, &a, &codes[0]));
            try testing.expect(encodeForTest(measure, &b, &codes[1]));
            const found = distance(measure, &codes[0], &codes[1]);
            try testing.expectApproxEqAbs(exact, found, 0.02 * @max(1, @abs(exact)));
            if (measure == .inner_product) continue;
            try testing.expectApproxEqAbs(0, distance(measure, &codes[0], &codes[0]), 1e-5);
        }
    }
}

test "a vector of zeros has no direction" {
    const zeros: [20]f32 = @splat(0);
    var code: [lengthOf(20)]u8 = undefined; // SAFETY: filled by `encode`.
    try testing.expect(!encodeForTest(.cosine, &zeros, &code));
    try testing.expect(encodeForTest(.l2, &zeros, &code));
    try testing.expectEqual(0, distance(.l2, &code, &code));
}

//! NUMERIC values of any length: their arithmetic, their texts, and the bytes of files and keys.

const std = @import("std");
const testing = std.testing;
const Big = std.math.big.int.Managed;

const numeric = @import("numeric.zig");
const Numeric = numeric.Numeric;
const numeric_function = @import("numeric_function.zig");
const cast = @import("cast.zig");
const Session = @import("answer_test.zig").Session;

/// Many are short, and some have hundreds of digits. The caller owns it.
fn randomNumeric(random: std.Random) !Numeric {
    if (random.uintLessThan(u8, 4) > 0) {
        const value = random.int(i64) >> random.uintLessThan(u6, 63);
        const scale_max: u16 = if (random.boolean()) 9 else numeric.short_digits_max;
        return .of(value, random.uintAtMost(u16, scale_max));
    }
    var digits: [300]u8 = undefined;
    const count = random.uintAtMost(usize, digits.len);
    for (digits[0..count]) |*digit| digit.* = '0' + random.uintLessThan(u8, 10);
    // Zeros at both ends have a meaning of their own.
    if (random.boolean()) @memset(digits[count / 2 .. count], '0');
    if (random.boolean()) @memset(digits[0 .. count / 3], '0');
    const scale = random.uintAtMost(u16, 320);
    return numeric.ofDigits(testing.allocator, random.boolean(), digits[0..count], scale);
}

const Case = struct {
    arena: std.heap.ArenaAllocator,
    a: Numeric,
    b: Numeric,

    fn init(random: std.Random) !Case {
        const a = try randomNumeric(random);
        errdefer a.free(testing.allocator);
        const b = try randomNumeric(random);
        return .{ .arena = .init(testing.allocator), .a = a, .b = b };
    }

    fn deinit(self: *Case) void {
        self.a.free(testing.allocator);
        self.b.free(testing.allocator);
        self.arena.deinit();
    }

    /// The digits of a number that has no more decimals than the scale.
    fn at(self: *Case, number: Numeric, scale: u32) !Big {
        const arena = self.arena.allocator();
        var digits = try numeric.toBig(arena, number);
        try digits.mul(&digits, &try numeric.bigPowerOfTen(arena, scale - number.scale));
        return digits;
    }
};

test "sums, differences and products are exact, and a quotient is the nearest one" {
    var prng: std.Random.DefaultPrng = .init(testing.random_seed);
    for (0..4_000) |_| {
        var case: Case = try .init(prng.random());
        defer case.deinit();
        const arena = case.arena.allocator();
        const a, const b = .{ case.a, case.b };
        const scale = @max(a.scale, b.scale);
        var one = try case.at(a, scale);
        var other = try case.at(b, scale);
        try testing.expectEqual(one.order(other), numeric.compare(a, b));

        var expected: Big = try .init(arena);
        const sum = try numeric.add(arena, a, b);
        try expected.add(&one, &other);
        try testing.expect(expected.eql(try case.at(sum, scale)));
        const difference = try numeric.subtract(arena, a, b);
        try expected.sub(&one, &other);
        try testing.expect(expected.eql(try case.at(difference, scale)));
        try testing.expectEqual(scale, sum.scale);
        const product = try numeric.multiply(arena, a, b);
        try expected.mul(&one, &other);
        try testing.expect(expected.eql(try case.at(product, 2 * @as(u32, scale))));

        if (b.isZero()) {
            try testing.expectError(error.DivisionByZero, numeric.divide(arena, a, b));
            continue;
        }
        // The rest of a - quotient * b is at most the half of b in the last place of the quotient.
        const quotient = try numeric.divide(arena, a, b);
        const rest_scale = @as(u32, @max(scale, quotient.scale)) + scale;
        const back = try numeric.multiply(arena, quotient, b);
        var rest = try case.at(try numeric.subtract(arena, a, back), rest_scale);
        rest.abs();
        try rest.mul(&rest, &try .initSet(arena, 2));
        const last: Numeric = try numeric.ofDigits(arena, false, "1", quotient.scale);
        var limit = try case.at(try numeric.multiply(arena, last, b), rest_scale);
        limit.abs();
        try testing.expect(rest.order(limit) != .gt);
    }
}

test "a product that needs more than 128 bits is not cut" {
    const cases = [_][3][]const u8{
        .{
            "41954402877408123452",
            "8292335872746729720",
            "347899999999999999998638232495037393440",
        },
        .{
            "9223372036854775808",
            "18446744073709551616",
            "170141183460469231731687303715884105728",
        },
        .{
            "9223372036854775807",
            "18446744073709551616",
            "170141183460469231713240559642174554112",
        },
    };
    for (cases) |case| for ([_]bool{ false, true }) |is_negative| {
        const gpa = testing.allocator;
        const a = try numeric.ofDigits(gpa, is_negative, case[0], 0);
        const b = try numeric.ofDigits(gpa, false, case[1], 0);
        const product = try numeric.multiply(gpa, a, b);
        defer product.free(gpa);
        const digits = try numeric.digitsOf(gpa, product);
        defer gpa.free(digits);
        try testing.expectEqualStrings(case[2], digits);
        try testing.expectEqual(is_negative, product.isNegative());
    };
}

test "a number between the short and the long ones comes back from a sum" {
    var prng: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = prng.random();
    for (0..4_000) |_| {
        var digits: [40]u8 = @splat(if (random.boolean()) '9' else '0');
        digits[0] = '1' + random.uintLessThan(u8, 9);
        const count = random.intRangeAtMost(usize, 36, digits.len);
        const scale = random.uintLessThan(u16, 40);
        const gpa = testing.allocator;
        const number = try numeric.ofDigits(gpa, random.boolean(), digits[0..count], scale);
        defer number.free(gpa);
        const other = try randomNumeric(random);
        defer other.free(gpa);
        const sum = try numeric.add(gpa, number, other);
        defer sum.free(gpa);
        const back = try numeric.subtract(gpa, sum, other);
        defer back.free(gpa);
        try testing.expectEqual(.eq, numeric.compare(number, back));
        if (other.scale <= scale) try testing.expectEqual(number.short(), back.short());
    }
}

test "a number is the same after a text, a file and a key" {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(testing.random_seed);
    for (0..4_000) |_| {
        const number = try randomNumeric(prng.random());
        defer number.free(gpa);
        const text = try numeric.format(gpa, number);
        defer gpa.free(text);
        const again = try cast.parseNumeric(gpa, text);
        defer again.free(gpa);
        try testing.expectEqual(number.scale, again.scale);
        try testing.expectEqual(.eq, numeric.compare(number, again));
        try testing.expectEqual(number.kind, again.kind);

        const real = std.fmt.parseFloat(f64, text) catch unreachable;
        try testing.expectEqual(real, numeric.toReal(number));
        if (number.short() != null) continue;
        const bytes = try gpa.alloc(u8, numeric.storedLength(number));
        defer gpa.free(bytes);
        numeric.store(number, bytes);
        try testing.expectEqual(.eq, numeric.compare(number, numeric.load(bytes).?));
        try testing.expectEqual(number.scale, numeric.load(bytes).?.scale);
        // Bytes that are cut are no number, or another one, and nothing reads behind them.
        for (0..@min(bytes.len, 12)) |length| _ = numeric.load(bytes[0..length]);
    }
}

test "a limit of a type counts from the first digit that is no zero" {
    const cases = [_]struct { []const u8, u16, i16, ?[]const u8 }{
        .{ "123.456", 5, 2, "123.46" },
        .{ "999.995", 5, 2, null },
        .{ "0.00999", 3, 5, "0.00999" },
        .{ "0.01", 3, 5, null },
        .{ "12345", 3, -2, "12300" },
        .{ "99999", 3, -2, null },
        .{ "1.5", 65, 30, "1.500000000000000000000000000000" },
        .{ "123456789012345678901234567890123456", 65, 30, null },
        .{ "NaN", 5, 2, "NaN" },
        .{ "Infinity", 5, 2, null },
    };
    for (cases) |case| {
        const text, const precision, const scale, const expected = case;
        const number = try cast.parseNumeric(testing.allocator, text);
        defer number.free(testing.allocator);
        const fitted = numeric.fitted(testing.allocator, number, precision, scale) catch |err| {
            try testing.expectEqual(error.ValueOutOfRange, err);
            try testing.expectEqual(null, expected);
            continue;
        };
        defer fitted.free(testing.allocator);
        const shown = try numeric.format(testing.allocator, fitted);
        defer testing.allocator.free(shown);
        try testing.expectEqualStrings(expected.?, shown);
    }
}

test "a root, a logarithm and a power are the nearest numbers" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = prng.random();
    for (0..300) |_| {
        // Between 0.001 and 1000, with 20 decimals.
        const digits = random.intRangeAtMost(i128, 100_000 * 1_000_000_000_000, 1e23);
        const number: Numeric = .of(digits, 20);
        const root = try numeric_function.squareRoot(arena, number);
        const square = try numeric.multiply(arena, root, root);
        try expectNear(arena, number, square, 17);
        const ln = try numeric_function.naturalLogarithm(arena, number);
        try expectNear(arena, number, try numeric_function.exponential(arena, ln), 14);
        const third = try numeric_function.power(arena, number, .of(3333333333333333333333, 22));
        const three = try numeric_function.power(arena, third, .of(3, 0));
        try expectNear(arena, number, three, 14);
    }
}

fn expectNear(arena: std.mem.Allocator, expected: Numeric, actual: Numeric, places: u16) !void {
    const difference = try numeric.absolute(arena, try numeric.subtract(arena, expected, actual));
    try testing.expect(numeric.compare(difference, .of(1, places)) == .lt);
}

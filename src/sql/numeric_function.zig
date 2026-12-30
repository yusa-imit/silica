//! Square roots, logarithms and powers of NUMERIC values. The results have the decimals that
//! PostgreSQL gives them: at least 16 digits, and no fewer decimals than the arguments.
//!
//! The work is done with whole numbers that stand for `number * 2 ^ bits`, with more bits than the
//! result needs, and is rounded once at the end.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const Big = std.math.big.int.Managed;

const numeric_mod = @import("numeric.zig");
const Groups = numeric_mod.Groups;
const Numeric = numeric_mod.Numeric;
const reason = @import("reason.zig");

pub const Error = numeric_mod.Error || error{InvalidArgument};

/// The fewest digits of a result, and the most decimals.
const digits_min = 16;
const decimals_max = 1000;
/// The largest exponent of e, also with a minus.
const exponent_max = 6000;
/// How many digits can stand before the point.
const digits_before_point_max = 131_072;
/// Bits for what the steps of a calculation lose.
const guard_bits = 64;

const log10_of_e = 0.434294481903252;
const ln_of_10 = 2.302585092994046;

/// What has no number as its result, also for a REAL.
pub const Refusal = enum {
    root_of_negative,
    logarithm_of_zero,
    logarithm_of_negative,
    negative_power_of_zero,
    root_as_power_of_negative,
};

pub fn refuse(refusal: Refusal) error{InvalidArgument} {
    const sqlstate, const text = switch (refusal) {
        .root_of_negative => .{ "2201F", "cannot take square root of a negative number" },
        .logarithm_of_zero => .{ "2201E", "cannot take logarithm of zero" },
        .logarithm_of_negative => .{ "2201E", "cannot take logarithm of a negative number" },
        .negative_power_of_zero => .{ "2201F", "zero raised to a negative power is undefined" },
        .root_as_power_of_negative => .{
            "2201F",
            "a negative number raised to a non-integer power yields a complex result",
        },
    };
    return reason.give(error.InvalidArgument, sqlstate, "{s}", .{text});
}

/// A whole number of `digits` stands for `digits / 10 ^ scale`.
const Decimal = struct {
    digits: Big,
    scale: u32,

    fn of(arena: Allocator, number: Numeric) Allocator.Error!Decimal {
        return .{ .digits = try numeric_mod.toBig(arena, number), .scale = number.scale };
    }

    /// The product with so many decimals.
    fn times(self: *const Decimal, arena: Allocator, other: *const Decimal, scale: u32) !Decimal {
        var product: Big = try .init(arena);
        try product.mul(&self.digits, &other.digits);
        const surplus = self.scale + other.scale - scale;
        const divisor = try numeric_mod.bigPowerOfTen(arena, surplus);
        const digits = try numeric_mod.quotientOf(arena, &product, &divisor, .nearest);
        return .{ .digits = digits, .scale = scale };
    }

    /// About. It is infinite if a REAL has no room.
    fn toReal(self: *const Decimal, arena: Allocator) Allocator.Error!f64 {
        const text = try self.digits.toConst().toStringAlloc(arena, 10, .lower);
        const all = try std.fmt.allocPrint(arena, "{s}e-{d}", .{ text, self.scale });
        // SAFETY: digits, "e" and digits are the text of a number.
        return std.fmt.parseFloat(f64, all) catch unreachable;
    }
};

// ── Square roots ──

pub fn squareRoot(gpa: Allocator, number: Numeric) Error!Numeric {
    if (number.kind == .nan) return .nan;
    if (number.isNegative()) return refuse(.root_of_negative);
    if (number.kind == .infinity) return .infinity;
    var buffer: [21]u8 = undefined;
    const digits_before = 2 * Groups.of(number, &buffer).weight + 1;
    return rootOf(gpa, number, scaleFor(digits_before, &.{number}));
}

/// The root with so many decimals, which are at least half of those that the number has.
pub fn rootOf(gpa: Allocator, number: Numeric, scale: u16) numeric_mod.RangeError!Numeric {
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const arena = scratch.allocator();
    var square = try numeric_mod.toBig(arena, number);
    const shift = try numeric_mod.bigPowerOfTen(arena, 2 * @as(u32, scale) - number.scale);
    try square.mul(&square, &shift);
    var root: Big = try .init(arena);
    try takeRoot(&root, &square);
    // The root is `root` or the next number. The square of the half between them is
    // root² + root + ¼.
    var rest: Big = try .init(arena);
    try rest.mul(&root, &root);
    try rest.sub(&square, &rest);
    if (rest.order(root) == .gt) try root.addScalar(&root, 1);
    return numeric_mod.ofBig(gpa, &root, scale);
}

/// The whole part of the root.
fn takeRoot(root: *Big, square: *const Big) Allocator.Error!void {
    root.sqrt(square) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        // SAFETY: no caller has a number below 0.
        error.SqrtOfNegativeNumber => unreachable,
    };
}

/// The decimals of a result that has about so many digits before the point, or the negative
/// number of zeros behind it.
fn scaleFor(digits_before: i64, arguments: []const Numeric) u16 {
    var scale: i64 = digits_min - digits_before;
    for (arguments) |argument| scale = @max(scale, argument.scale);
    return @intCast(std.math.clamp(scale, 0, decimals_max));
}

// ── Logarithms ──

pub fn naturalLogarithm(gpa: Allocator, number: Numeric) Error!Numeric {
    if (number.kind == .nan) return .nan;
    try refuseLogarithm(number);
    if (number.kind == .infinity) return .infinity;
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const scale = scaleFor(try digitsOfLogarithm(gpa, number), &.{number});
    const result = try logarithmOf(scratch.allocator(), number, scale);
    return numeric_mod.ofBig(gpa, &result.digits, scale);
}

pub fn logarithm(gpa: Allocator, base: Numeric, number: Numeric) Error!Numeric {
    if (base.kind == .nan or number.kind == .nan) return .nan;
    // Of two that are wrong, a negative one comes first if one is infinite, as in PostgreSQL.
    if (!base.isFinite() or !number.isFinite()) {
        if (number.isNegative()) try refuseLogarithm(number);
    }
    try refuseLogarithm(base);
    try refuseLogarithm(number);
    if (base.kind == .infinity) return if (number.kind == .infinity) .nan else .of(0, 0);
    if (number.kind == .infinity) return .infinity;

    const base_digits = try digitsOfLogarithm(gpa, base);
    const number_digits = try digitsOfLogarithm(gpa, number);
    const digits = number_digits - base_digits;
    const scale = scaleFor(digits, &.{ base, number });
    const base_scale: u32 = @intCast(@max(scale + digits - base_digits + 8, 0));
    const number_scale: u32 = @intCast(@max(scale + digits - number_digits + 8, 0));
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const arena = scratch.allocator();
    var divisor = try logarithmOf(arena, base, base_scale);
    var dividend = try logarithmOf(arena, number, number_scale);
    if (divisor.digits.eqlZero()) return error.DivisionByZero;
    const above = try numeric_mod.bigPowerOfTen(arena, base_scale + scale);
    const below = try numeric_mod.bigPowerOfTen(arena, number_scale);
    try dividend.digits.mul(&dividend.digits, &above);
    try divisor.digits.mul(&divisor.digits, &below);
    const quotient = try numeric_mod.quotientOf(
        arena,
        &dividend.digits,
        &divisor.digits,
        .nearest,
    );
    return numeric_mod.ofBig(gpa, &quotient, scale);
}

fn refuseLogarithm(number: Numeric) Error!void {
    if (number.isNegative()) return refuse(.logarithm_of_negative);
    if (number.isZero()) return refuse(.logarithm_of_zero);
}

/// About how many digits the natural logarithm has before the point, less one, or the negative
/// number of zeros behind it. PostgreSQL guesses it this way, and the decimals depend on it.
fn digitsOfLogarithm(gpa: Allocator, number: Numeric) numeric_mod.RangeError!i64 {
    var buffer: [21]u8 = undefined;
    const is_near_1 = numeric_mod.compare(number, .of(9, 1)) != .lt and
        numeric_mod.compare(number, .of(11, 1)) != .gt;
    if (is_near_1) {
        // The logarithm of 1 + x is about x.
        const x = try numeric_mod.subtract(gpa, number, .of(1, 0));
        defer x.free(gpa);
        if (x.isZero()) return 0;
        const groups: Groups = .of(x, &buffer);
        return 4 * @as(i64, groups.weight) + std.math.log10_int(groups.at(0));
    }
    const groups: Groups = .of(number, &buffer);
    var digits: f64 = @floatFromInt(groups.at(0));
    var exponent = 4 * @as(f64, @floatFromInt(groups.weight));
    if (groups.count() > 1) {
        digits = digits * 10_000 + @as(f64, @floatFromInt(groups.at(1)));
        exponent -= 4;
    }
    const about = @log(digits) + exponent * ln_of_10;
    return @intFromFloat(@log10(@abs(about)));
}

/// The natural logarithm of a number above 0 with so many decimals.
fn logarithmOf(arena: Allocator, number: Numeric, scale: u32) Allocator.Error!Decimal {
    // As many bits as the decimals have, and more for what the steps lose. The largest number has
    // half a million bits, and its part of the result is multiplied by that.
    const halvings: u32 = scale / 100;
    const bits = bitsOfDigits(scale) + guard_bits + halvings;
    var above = try numeric_mod.toBig(arena, number);
    var below = try numeric_mod.bigPowerOfTen(arena, number.scale);

    // The number is `rest * 2 ^ twos`, and the rest is between 0.5 and 2.
    var twos = @as(i64, @intCast(above.bitCountAbs())) - @as(i64, @intCast(below.bitCountAbs()));
    const shift = @as(i64, bits) - twos;
    if (shift >= 0) try above.shiftLeft(&above, @intCast(shift));
    if (shift < 0) try below.shiftLeft(&below, @intCast(-shift));
    var rest = try numeric_mod.quotientOf(arena, &above, &below, .toward_zero);
    // Now between 0.7 and 1.4, so that the logarithm of a number near 1 has nothing to lose.
    var top: Big = try .init(arena);
    try top.shiftRight(&rest, bits - 62);
    // SAFETY: the rest is less than 2, so that this is less than 2 ^ 63.
    const about: f64 = @floatFromInt(top.toInt(u64) catch unreachable);
    const size = about / (1 << 62);
    if (size > std.math.sqrt2) {
        try rest.shiftRight(&rest, 1);
        twos += 1;
    } else if (size < std.math.sqrt1_2) {
        try rest.shiftLeft(&rest, 1);
        twos -= 1;
    }
    // The logarithm of a root is half of the logarithm, and the series ends sooner.
    for (0..halvings) |_| {
        try rest.shiftLeft(&rest, bits);
        try takeRoot(&rest, &rest);
    }
    var result = try logarithmNear1(arena, &rest, bits);
    try result.shiftLeft(&result, halvings);
    if (twos != 0) {
        var part = try logarithmOf2(arena, bits);
        try part.mul(&part, &try .initSet(arena, twos));
        try result.add(&result, &part);
    }
    return ofFixed(arena, &result, bits, scale);
}

fn bitsOfDigits(count: u32) u32 {
    return count * 10 / 3 + 1;
}

/// `2 * atanh((x - 1) / (x + 1))`, as a series: z + z³/3 + z⁵/5 and so on.
fn logarithmNear1(arena: Allocator, x: *const Big, bits: u32) Allocator.Error!Big {
    var one: Big = try .initSet(arena, 1);
    try one.shiftLeft(&one, bits);
    var above: Big = try .init(arena);
    try above.sub(x, &one);
    try above.shiftLeft(&above, bits);
    var below: Big = try .init(arena);
    try below.add(x, &one);
    var term = try numeric_mod.quotientOf(arena, &above, &below, .toward_zero);
    var square: Big = try .init(arena);
    try square.mul(&term, &term);
    try square.shiftRight(&square, bits);

    var sum = try term.clone();
    var part: Big = try .init(arena);
    var rest: Big = try .init(arena);
    var divisor: Big = try .initSet(arena, 1);
    while (!term.eqlZero()) {
        try term.mul(&term, &square);
        const is_negative = !term.isPositive();
        term.abs(); // A shift to the right would go down, and never reach 0.
        try term.shiftRight(&term, bits);
        if (is_negative) term.negate();
        try divisor.addScalar(&divisor, 2);
        try part.divTrunc(&rest, &term, &divisor);
        try sum.add(&sum, &part);
    }
    try sum.shiftLeft(&sum, 1);
    return sum;
}

/// The first 1024 bits of the logarithm of 2, the lowest first.
const first_bits_of_ln_2 = [_]u64{
    0xda2d97c50f3fd5c6, 0x655fa1872f20e3a2, 0xf5dfa6bd38303248, 0x72ce87b19d6548ca,
    0x256fa0ec7657f74b, 0xb9ea9bc3b136603b, 0x1acbda11317c387e, 0x3e96ca16224ae8c5,
    0x27573b291169b825, 0xed2eae35c1382144, 0x559552fb4afa1b10, 0xe7b876206debac98,
    0x8a0d175b8baafa2b, 0x40f343267298b62d, 0xc9e3b39803f2f6af, 0xb17217f7d1cf79ab,
};

fn logarithmOf2(arena: Allocator, bits: u32) Allocator.Error!Big {
    const known_bits = 64 * first_bits_of_ln_2.len;
    if (bits > known_bits) return logarithmOf2ByRow(arena, bits);
    const bytes = std.mem.sliceAsBytes(&first_bits_of_ln_2);
    const limbs = std.mem.bytesAsSlice(std.math.big.Limb, bytes);
    var known: Big = try .init(arena);
    try known.copy(.{ .limbs = limbs, .positive = true });
    try known.shiftRight(&known, known_bits - bits);
    return known;
}

/// 18 atanh(1/26) - 2 atanh(1/4801) + 8 atanh(1/8749).
fn logarithmOf2ByRow(arena: Allocator, bits: u32) Allocator.Error!Big {
    var sum: Big = try .initSet(arena, 0);
    for ([_]i64{ 18, -2, 8 }, [_]i64{ 26, 4801, 8749 }) |factor, x| {
        var part = try inverseHyperbolicTangent(arena, x, bits);
        try part.mul(&part, &try .initSet(arena, factor));
        try sum.add(&sum, &part);
    }
    return sum;
}

/// atanh(1/x) = 1/x + 1/(3x³) + 1/(5x⁵) and so on.
fn inverseHyperbolicTangent(arena: Allocator, x: i64, bits: u32) Allocator.Error!Big {
    const square: Big = try .initSet(arena, x * x);
    var term: Big = try .initSet(arena, x);
    try term.shiftLeft(&term, bits); // It is divided by the square once more.
    var sum: Big = try .initSet(arena, 0);
    var part: Big = try .init(arena);
    var rest: Big = try .init(arena);
    var next: Big = try .init(arena);
    var divisor: Big = try .initSet(arena, 1);
    while (!term.eqlZero()) {
        try next.divTrunc(&rest, &term, &square);
        term.swap(&next);
        try part.divTrunc(&rest, &term, &divisor);
        try sum.add(&sum, &part);
        try divisor.addScalar(&divisor, 2);
    }
    return sum;
}

/// A number with bits behind the point, rounded to decimals.
fn ofFixed(arena: Allocator, fixed: *const Big, bits: u32, scale: u32) Allocator.Error!Decimal {
    var above: Big = try .init(arena);
    try above.mul(fixed, &try numeric_mod.bigPowerOfTen(arena, scale));
    var below: Big = try .initSet(arena, 1);
    try below.shiftLeft(&below, bits);
    const digits = try numeric_mod.quotientOf(arena, &above, &below, .nearest);
    return .{ .digits = digits, .scale = scale };
}

// ── Powers ──

/// e ^ number.
pub fn exponential(gpa: Allocator, number: Numeric) Error!Numeric {
    if (number.kind == .minus_infinity) return .of(0, 0);
    if (!number.isFinite()) return number;
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const digits = numeric_mod.toReal(number) * log10_of_e;
    const scale = scaleFor(@intFromFloat(std.math.clamp(digits, -2000, 2000)), &.{number});
    const exponent: Decimal = try .of(scratch.allocator(), number);
    const result = try exponentialOf(scratch.allocator(), &exponent, scale);
    return numeric_mod.ofBig(gpa, &result, scale);
}

/// The digits of e ^ exponent with so many decimals.
fn exponentialOf(arena: Allocator, exponent: *const Decimal, scale: u32) Error!Big {
    const about = try exponent.toReal(arena);
    if (@abs(about) >= exponent_max) {
        return if (about > 0) refuseOverflow() else .initSet(arena, 0);
    }
    const digits_before: u32 = @intFromFloat(@max(about, 0) * log10_of_e + 1);
    const wanted = bitsOfDigits(digits_before + scale) + guard_bits;
    const halvings = 4 + wanted / 64;
    const bits = wanted + halvings;

    // The number is `ln(2) * twos + rest`, and the rest is halved until the series is short.
    var above = try exponent.digits.clone();
    try above.shiftLeft(&above, bits);
    const below = try numeric_mod.bigPowerOfTen(arena, exponent.scale);
    const fixed = try numeric_mod.quotientOf(arena, &above, &below, .down);
    const ln_of_2 = try logarithmOf2(arena, bits);
    var twos: Big = try .init(arena);
    var rest: Big = try .init(arena);
    try twos.divFloor(&rest, &fixed, &ln_of_2);
    try rest.shiftRight(&rest, halvings);

    // 1 + x + x²/2 + x³/6 and so on.
    var one: Big = try .initSet(arena, 1);
    try one.shiftLeft(&one, bits);
    var sum = try one.clone();
    var term = try one.clone();
    var divisor: Big = try .initSet(arena, 0);
    var next: Big = try .init(arena);
    var unused: Big = try .init(arena);
    while (!term.eqlZero()) {
        try term.mul(&term, &rest);
        try term.shiftRight(&term, bits);
        try divisor.addScalar(&divisor, 1);
        try next.divTrunc(&unused, &term, &divisor);
        term.swap(&next);
        try sum.add(&sum, &term);
    }
    for (0..halvings) |_| {
        try sum.mul(&sum, &sum);
        try sum.shiftRight(&sum, bits);
    }
    // SAFETY: the exponent is less than 6000, so that this is less than 10000.
    const shift = twos.toInt(i32) catch unreachable;
    if (shift >= 0) try sum.shiftLeft(&sum, @intCast(shift));
    const result = try ofFixed(arena, &sum, bits + @as(u32, @intCast(@max(-shift, 0))), scale);
    return result.digits;
}

fn refuseOverflow() Error {
    return reason.give(error.ValueOutOfRange, "22003", "value overflows numeric format", .{});
}

pub fn power(gpa: Allocator, base: Numeric, exponent: Numeric) Error!Numeric {
    const one: Numeric = .of(1, 0);
    const has_special = !base.isFinite() or !exponent.isFinite();
    if (has_special) {
        if (exponent.isZero() or numeric_mod.compare(base, one) == .eq) return one;
        if (base.kind == .nan or exponent.kind == .nan) return .nan;
    }
    if (base.isZero() and exponent.isNegative()) return refuse(.negative_power_of_zero);
    const is_whole = !exponent.isFinite() or numeric_mod.decimalsOf(exponent) == 0;
    if (base.isNegative() and !is_whole) return refuse(.root_as_power_of_negative);
    if (has_special) return infinitePower(base, exponent);

    if (is_whole) {
        if (numeric_mod.toWhole(i32, exponent, .nearest)) |whole| {
            return wholePower(gpa, base, whole, exponent.scale);
        }
    }
    if (base.isZero()) return .of(0, digits_min);
    const is_negative = base.isNegative() and !isEven(exponent);
    const positive = try numeric_mod.absolute(gpa, base);
    defer positive.free(gpa);
    const result = try powerOfPositive(gpa, positive, exponent);
    if (!is_negative) return result;
    defer result.free(gpa);
    return numeric_mod.negated(gpa, result);
}

/// Neither is NaN, and one of them is infinite.
fn infinitePower(base: Numeric, exponent: Numeric) Numeric {
    const zero: Numeric = .of(0, 0);
    if (base.isZero()) return zero;
    if (!exponent.isFinite()) {
        if (numeric_mod.compare(base, .of(-1, 0)) == .eq) return .of(1, 0);
        const is_above_1 = numeric_mod.compare(base, .of(1, 0)) == .gt or
            numeric_mod.compare(base, .of(-1, 0)) == .lt;
        return if (is_above_1 != exponent.isNegative()) .infinity else zero;
    }
    if (exponent.isNegative()) return zero;
    return if (base.isNegative() and !isEven(exponent)) .minus_infinity else .infinity;
}

/// Of a whole number.
fn isEven(number: Numeric) bool {
    var buffer: [21]u8 = undefined;
    const groups: Groups = .of(number, &buffer);
    const has_ones = groups.count() > 0 and groups.weight + 1 == groups.count();
    return !has_ones or groups.at(groups.count() - 1) % 2 == 0;
}

/// e ^ (exponent * ln(base)).
fn powerOfPositive(gpa: Allocator, base: Numeric, exponent: Numeric) Error!Numeric {
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const arena = scratch.allocator();
    const factor: Decimal = try .of(arena, exponent);
    const ln_digits = try digitsOfLogarithm(gpa, base);
    const first = try exponentOf(arena, base, &factor, 8 - ln_digits);
    const about = try first.toReal(arena);
    // The exact number decides near the limit.
    if (@abs(about) > exponent_max + 20) {
        return if (about > 0) refuseOverflow() else numeric_mod.ofDigits(gpa, false, "0", 1000);
    }
    const digits: i64 = @intFromFloat(about * log10_of_e);
    const scale = scaleFor(digits, &.{ base, exponent });
    const digits_of_result = @max(scale + digits, 0);
    const exact = try exponentOf(arena, base, &factor, digits_of_result - ln_digits + 8);
    const result = try exponentialOf(arena, &exact, scale);
    return numeric_mod.ofBig(gpa, &result, scale);
}

/// `factor * ln(base)`. The logarithm and the product have so many decimals.
fn exponentOf(arena: Allocator, base: Numeric, factor: *const Decimal, decimals: i64) !Decimal {
    const scale: u32 = @intCast(@max(decimals, 0));
    const ln = try logarithmOf(arena, base, scale);
    return ln.times(arena, factor, scale);
}

fn wholePower(gpa: Allocator, base: Numeric, exponent: i32, exponent_scale: u16) Error!Numeric {
    const factor: f64 = @floatFromInt(exponent);
    const about = if (base.isZero()) 0 else factor * tenthLogarithm(base);
    if (about > digits_before_point_max) return refuseOverflow();
    if (about + 1 < -decimals_max) return numeric_mod.ofDigits(gpa, false, "0", decimals_max);
    var scale = scaleFor(@intFromFloat(about), &.{base});
    scale = @max(scale, @min(exponent_scale, decimals_max));
    switch (exponent) {
        0 => return numeric_mod.rounded(gpa, .of(1, 0), scale, .nearest),
        1 => return numeric_mod.rounded(gpa, base, scale, .nearest),
        2 => {
            const product = try numeric_mod.multiply(gpa, base, base);
            defer product.free(gpa);
            return numeric_mod.rounded(gpa, product, scale, .nearest);
        },
        else => {},
    }
    if (base.isZero()) return numeric_mod.ofDigits(gpa, false, "0", scale);

    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const arena = scratch.allocator();
    const digits = @max(@as(i64, @intFromFloat(about)) + scale + 1, 0);
    const bits = bitsOfDigits(@intCast(digits)) + 2 * guard_bits;
    const count = @abs(exponent);
    const digits_of_base = try numeric_mod.toBig(arena, base);
    var above: Rough = try .powerOf(arena, &digits_of_base, count, bits);
    const ten: Big = try .initSet(arena, 10);
    var below: Rough = try .powerOf(arena, &ten, @as(u64, count) * base.scale, bits);
    if (exponent < 0) std.mem.swap(Rough, &above, &below);

    const twos = above.twos - below.twos;
    try above.digits.mul(&above.digits, &try numeric_mod.bigPowerOfTen(arena, scale));
    if (twos > 0) try above.digits.shiftLeft(&above.digits, @intCast(twos));
    if (twos < 0) try below.digits.shiftLeft(&below.digits, @intCast(-twos));
    const result = try numeric_mod.quotientOf(arena, &above.digits, &below.digits, .nearest);
    return numeric_mod.ofBig(gpa, &result, scale);
}

/// The logarithm to the base 10 of the first 16 digits.
fn tenthLogarithm(number: Numeric) f64 {
    var buffer: [21]u8 = undefined;
    const groups: Groups = .of(number, &buffer);
    const count = @min(groups.count(), 4);
    var digits: f64 = 0;
    for (0..count) |i| digits = digits * 10_000 + @as(f64, @floatFromInt(groups.at(i)));
    const exponent = 4 * (@as(i64, groups.weight) + 1 - @as(i64, @intCast(count)));
    return @log10(digits) + @as(f64, @floatFromInt(exponent));
}

/// `digits * 2 ^ twos`, with no more digits than are wanted.
const Rough = struct {
    digits: Big,
    twos: i64,

    fn powerOf(arena: Allocator, base: *const Big, exponent: u64, bits: u32) Allocator.Error!Rough {
        var result: Rough = .{ .digits = try .initSet(arena, 1), .twos = 0 };
        var square: Rough = .{ .digits = try base.clone(), .twos = 0 };
        var rest = exponent;
        while (rest > 0) {
            if (rest % 2 == 1) try result.multiplyBy(&square, bits);
            rest /= 2;
            if (rest > 0) try square.multiplyBy(&square, bits);
        }
        return result;
    }

    fn multiplyBy(self: *Rough, other: *const Rough, bits: u32) Allocator.Error!void {
        const twos = self.twos + other.twos;
        try self.digits.mul(&self.digits, &other.digits);
        const surplus = self.digits.bitCountAbs() -| bits;
        if (surplus > 0) try self.digits.shiftRight(&self.digits, surplus);
        self.twos = twos + @as(i64, @intCast(surplus));
    }
};

test "the bits of ln(2) are those that its row gives" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_]u32{ 64, 100, 511, 1024 }) |bits| {
        var exact = try logarithmOf2ByRow(arena.allocator(), bits + 64);
        try exact.shiftRight(&exact, 64);
        const known = try logarithmOf2(arena.allocator(), bits);
        try std.testing.expect(known.eql(exact));
    }
}

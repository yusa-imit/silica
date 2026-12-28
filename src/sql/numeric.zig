//! Arithmetic of NUMERIC values. The results have the scales that PostgreSQL gives them.
//!
//! A value has at most 38 digits, where PostgreSQL has room for thousands. A sum that needs more is
//! an error. A product or a quotient has as many decimals as fit, and the last one is rounded.

const std = @import("std");
const assert = std.debug.assert;

const Numeric = @import("executor.zig").Value.Numeric;

pub const Error = error{ DivisionByZero, ValueOutOfRange };

const digits_max = 38;

fn powerOfTen(exponent: u32) i256 {
    assert(exponent <= 2 * digits_max);
    return std.math.pow(i256, 10, exponent);
}

/// Two values with the same scale. A sum of them fits into an i256.
const Pair = struct {
    a: i256,
    b: i256,
    scale: u8,

    fn of(a: Numeric, b: Numeric) Pair {
        const scale = @max(a.scale, b.scale);
        assert(scale <= digits_max);
        return .{
            .a = @as(i256, a.value) * powerOfTen(scale - a.scale),
            .b = @as(i256, b.value) * powerOfTen(scale - b.scale),
            .scale = scale,
        };
    }
};

pub fn ofInteger(value: i64) Numeric {
    return .{ .value = value, .scale = 0 };
}

pub fn compare(a: Numeric, b: Numeric) std.math.Order {
    if (a.scale == b.scale) return std.math.order(a.value, b.value);
    const pair: Pair = .of(a, b);
    return std.math.order(pair.a, pair.b);
}

pub fn add(a: Numeric, b: Numeric) Error!Numeric {
    const pair: Pair = .of(a, b);
    return exact(pair.a + pair.b, pair.scale);
}

pub fn subtract(a: Numeric, b: Numeric) Error!Numeric {
    const pair: Pair = .of(a, b);
    return exact(pair.a - pair.b, pair.scale);
}

/// What is left of `a`, with its sign.
pub fn remainder(a: Numeric, b: Numeric) Error!Numeric {
    if (b.value == 0) return error.DivisionByZero;
    const pair: Pair = .of(a, b);
    return exact(@rem(pair.a, pair.b), pair.scale);
}

pub fn multiply(a: Numeric, b: Numeric) Error!Numeric {
    return shortened(@as(i256, a.value) * b.value, @as(u32, a.scale) + b.scale);
}

pub fn divide(a: Numeric, b: Numeric) Error!Numeric {
    if (b.value == 0) return error.DivisionByZero;
    const integer_digits_max = digitsBeforePoint(a) - digitsBeforePoint(b) + 1;
    const room = digits_max - @max(integer_digits_max, 0);
    if (room < 0) return error.ValueOutOfRange;
    const scale: u8 = @intCast(@min(quotientScale(a, b), room));

    const shift = @as(i32, scale) + b.scale - a.scale;
    if (shift < 0) {
        const divisor = @as(i256, b.value) * powerOfTen(@intCast(-shift));
        return exact(roundedQuotient(a.value, divisor), scale);
    }
    return exact(roundedQuotient(@as(i256, a.value) * powerOfTen(@intCast(shift)), b.value), scale);
}

/// The quotient without its decimals.
pub fn wholeQuotient(a: Numeric, b: Numeric) Error!Numeric {
    if (b.value == 0) return error.DivisionByZero;
    const pair: Pair = .of(a, b);
    return exact(@divTrunc(pair.a, pair.b), 0);
}

/// The largest number that goes into both without a rest.
pub fn commonDivisor(a: Numeric, b: Numeric) Error!Numeric {
    const pair: Pair = .of(a, b);
    const one, const other = .{ @abs(pair.a), @abs(pair.b) };
    const divisor = if (one == 0 or other == 0) one | other else std.math.gcd(one, other);
    return exact(@intCast(divisor), pair.scale);
}

/// The smallest number that both go into without a rest.
pub fn commonMultiple(a: Numeric, b: Numeric) Error!Numeric {
    const pair: Pair = .of(a, b);
    if (pair.a == 0 or pair.b == 0) return .{ .value = 0, .scale = pair.scale };
    const larger: i512 = @intCast(@abs(pair.a));
    const other: i512 = @intCast(@abs(pair.b));
    const divisor: i512 = @intCast(std.math.gcd(@abs(pair.a), @abs(pair.b)));
    const multiple = @divExact(larger, divisor) * other;
    return exact(std.math.cast(i256, multiple) orelse return error.ValueOutOfRange, pair.scale);
}

/// The same number without the zeros at its end that stand behind the point.
pub fn trimmed(numeric: Numeric) Numeric {
    var result = numeric;
    while (result.scale > 0 and @rem(result.value, 10) == 0) {
        result = .{ .value = @divExact(result.value, 10), .scale = result.scale - 1 };
    }
    return result;
}

/// How many whole parts of `b / count` there are in `a`. The two have the same sign, and `a` is not
/// larger than `b`.
pub fn wholeParts(a: Numeric, b: Numeric, count: i64) i64 {
    const pair: Pair = .of(a, b);
    assert(@abs(pair.a) <= @abs(pair.b));
    return @intCast(@divFloor(@as(i320, pair.a) * count, pair.b));
}

/// PostgreSQL gives a quotient at least 16 digits, and all decimals that the operands have. It
/// counts the digits in groups of four from the point on.
fn quotientScale(a: Numeric, b: Numeric) u32 {
    const group_a: Group = .first(a);
    const group_b: Group = .first(b);
    const borrow: i32 = if (group_a.digits <= group_b.digits) 1 else 0;
    const scale = 16 - 4 * (group_a.weight - group_b.weight - borrow);
    return @intCast(@max(scale, a.scale, b.scale));
}

/// The first four digits of a number that are not all 0. They count 10000 ^ weight.
const Group = struct {
    weight: i32,
    digits: u32,

    fn first(numeric: Numeric) Group {
        if (numeric.value == 0) return .{ .weight = 0, .digits = 0 };
        const weight = @divFloor(digitsBeforePoint(numeric) - 1, 4);
        const magnitude: i256 = @abs(numeric.value);
        const shift = 4 * weight + numeric.scale;
        const digits = if (shift >= 0)
            @divTrunc(magnitude, powerOfTen(@intCast(shift)))
        else
            magnitude * powerOfTen(@intCast(-shift));
        return .{ .weight = weight, .digits = @intCast(digits) };
    }
};

/// How many digits stand before the point. Negative for the zeros between the point and the first
/// other digit.
fn digitsBeforePoint(numeric: Numeric) i32 {
    return @as(i32, @intCast(digitCount(@abs(numeric.value)))) - numeric.scale;
}

fn digitCount(value: u256) u32 {
    if (value == 0) return 0;
    var count: u32 = 1;
    var limit: u256 = 10;
    while (value >= limit) : (limit *= 10) {
        count += 1;
        if (count > 2 * digits_max) break;
    }
    return count;
}

/// `a / b`, rounded to an integer. A half goes away from zero.
fn roundedQuotient(a: i256, b: i256) i256 {
    const quotient = @divTrunc(a, b);
    const rest = @abs(@rem(a, b));
    if (2 * rest < @abs(b)) return quotient;
    return if ((a < 0) == (b < 0)) quotient + 1 else quotient - 1;
}

fn exact(value: i256, scale: u8) Error!Numeric {
    const narrow = std.math.cast(i128, value) orelse return error.ValueOutOfRange;
    return .{ .value = narrow, .scale = scale };
}

/// `value / 10 ^ scale` with as many decimals as fit.
fn shortened(value: i256, scale: u32) Error!Numeric {
    if (scale <= digits_max) {
        if (std.math.cast(i128, value)) |narrow| {
            return .{ .value = narrow, .scale = @intCast(scale) };
        }
    }
    const digits_over = digitCount(@abs(value)) -| digits_max;
    const dropped = @max(digits_over, scale -| digits_max);
    if (dropped > scale) return error.ValueOutOfRange;
    return exact(roundedQuotient(value, powerOfTen(dropped)), @intCast(scale - dropped));
}

/// How a function takes digits off.
pub const Rounding = enum { nearest, toward_zero, down, up };

/// The value with `places` decimals. A negative number of places stands for zeros before the point.
pub fn rounded(numeric: Numeric, places: i64, rounding: Rounding) Error!Numeric {
    const scale: u8 = @intCast(std.math.clamp(places, 0, digits_max));
    if (scale >= numeric.scale and places >= 0) {
        return exact(@as(i256, numeric.value) * powerOfTen(scale - numeric.scale), scale);
    }
    const zeros: u8 = @intCast(-std.math.clamp(places, -digits_max, 0));
    const divisor = powerOfTen(@as(u32, numeric.scale) + zeros - scale);
    const kept = switch (rounding) {
        .nearest => roundedQuotient(numeric.value, divisor),
        .toward_zero => @divTrunc(numeric.value, divisor),
        .down => @divFloor(numeric.value, divisor),
        .up => -@divFloor(-@as(i256, numeric.value), divisor),
    };
    // Here one of the two is 0. A value has 39 digits at most, so nothing is kept beyond that.
    if (places < -digits_max) return ofInteger(0);
    return exact(kept * powerOfTen(zeros), scale);
}

pub fn negated(numeric: Numeric) Error!Numeric {
    return exact(-@as(i256, numeric.value), numeric.scale);
}

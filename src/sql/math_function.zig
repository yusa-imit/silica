//! The functions for numbers, as PostgreSQL has them.
//!
//! abs, ceil, floor, mod, round, sign and trunc give an exact NUMERIC for one, and sqrt, exp, ln,
//! log and power one with at least 16 digits, see `numeric_function.zig`. The others count with
//! REAL. An INTEGER counts as a REAL where PostgreSQL has no form for it: `floor(7) / 2` is 3.5.
//!
//! `round(r, 2)` and `trunc(r, 2)` for a REAL are not in PostgreSQL. They round the decimal that
//! the number is shown as.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const arithmetic = @import("arithmetic.zig");
const cast = @import("cast.zig");
const error_function = @import("error_function.zig");
const function_mod = @import("function.zig");
const mac_address = @import("mac_address.zig");
const numeric = @import("numeric.zig");
const Numeric = numeric.Numeric;
const numeric_function = @import("numeric_function.zig");
const reason = @import("reason.zig");
const Argument = function_mod.Argument;
const Entry = function_mod.Entry;
const Error = function_mod.Error;
const Function = function_mod.Function;
const Value = @import("executor.zig").Value;

pub const functions = [_]Entry{
    .{ "abs", decimal(&.{.number}, 1, abs) },
    .{ "acos", ofReal(acos) },
    .{ "acosd", ofReal(angle_in_degrees.acos) },
    .{ "acosh", ofReal(acosh) },
    .{ "asin", ofReal(asin) },
    .{ "asind", ofReal(angle_in_degrees.asin) },
    .{ "asinh", ofReal(asinh) },
    .{ "atan", ofReal(atan) },
    .{ "atan2", ofReals(atan2) },
    .{ "atan2d", ofReals(angle_in_degrees.atan2) },
    .{ "atand", ofReal(angle_in_degrees.atan) },
    .{ "atanh", ofReal(atanh) },
    .{ "cbrt", ofReal(cbrt) },
    .{ "ceil", decimal(&.{.number}, 1, ceil) },
    .{ "ceiling", decimal(&.{.number}, 1, ceil) },
    .{ "cos", ofReal(cos) },
    .{ "erf", ofReal(erf) },
    .{ "erfc", ofReal(erfc) },
    .{ "cosd", ofReal(angle_in_degrees.cos) },
    .{ "cosh", ofReal(cosh) },
    .{ "cot", ofReal(cot) },
    .{ "cotd", ofReal(angle_in_degrees.cot) },
    .{ "degrees", ofReal(degrees) },
    .{ "div", decimal(&.{ .decimal, .decimal }, 2, div) },
    .{ "exp", ofEither(exp, numeric_function.exponential) },
    .{ "factorial", decimal(&.{.integer}, 1, factorial) },
    .{ "floor", decimal(&.{.number}, 1, floor) },
    .{ "gcd", decimal(&.{ .decimal, .decimal }, 2, gcd) },
    .{ "int2shl", numeral(&.{ .integer, .integer }, 2, shiftedLeft(i16)) },
    .{ "int2shr", numeral(&.{ .integer, .integer }, 2, shiftedRight) },
    .{ "int4shl", numeral(&.{ .integer, .integer }, 2, shiftedLeft(i32)) },
    .{ "int4shr", numeral(&.{ .integer, .integer }, 2, shiftedRight) },
    .{ "lcm", decimal(&.{ .decimal, .decimal }, 2, lcm) },
    .{ "ln", ofEither(ln, numeric_function.naturalLogarithm) },
    .{ "log", decimal(&.{ .number, .number }, 1, log) },
    .{ "log10", ofEither(log10, tenthLogarithm) },
    .{ "min_scale", numeral(&.{.decimal}, 1, minScale) },
    .{ "mod", decimal(&.{ .decimal, .decimal }, 2, mod) },
    .{ "pi", numeral(&.{}, 0, pi) },
    .{ "pow", decimal(&.{ .number, .number }, 2, pow) },
    .{ "power", decimal(&.{ .number, .number }, 2, pow) },
    .{ "radians", ofReal(radians) },
    .{ "round", decimal(&.{ .number, .integer }, 1, round) },
    .{ "scale", numeral(&.{.decimal}, 1, scaleOf) },
    .{ "sign", numeral(&.{.number}, 1, sign) },
    .{ "sin", ofReal(sin) },
    .{ "sind", ofReal(angle_in_degrees.sin) },
    .{ "sinh", ofReal(sinh) },
    .{ "sqrt", ofEither(sqrt, numeric_function.squareRoot) },
    .{ "tan", ofReal(tan) },
    .{ "tand", ofReal(angle_in_degrees.tan) },
    .{ "tanh", ofReal(tanh) },
    .{ "trim_scale", decimal(&.{.decimal}, 1, trimScale) },
    .{ "trunc", function: {
        var function = decimal(&.{ .number, .integer }, 1, trunc);
        function.others = &.{mac_address.trunc};
        break :function function;
    } },
    .{ "width_bucket", function: {
        var function = decimal(&.{ .number, .number, .number, .integer }, 4, widthBucket);
        function.others = &.{decimal(&.{ .element, .array }, 2, bucketAmong)};
        break :function function;
    } },
};

/// A function that needs no memory. The arguments after `required` can be left out.
fn numeral(
    comptime arguments: []const Argument,
    comptime required: usize,
    comptime function: fn ([]const Value) Error!Value,
) Function {
    const Wrapper = struct {
        fn call(_: Allocator, values: []const Value) Error!Value {
            return function(values);
        }
    };
    return .{ .arguments = arguments, .required = required, .call = Wrapper.call };
}

/// A function whose NUMERIC can need memory.
fn decimal(
    comptime arguments: []const Argument,
    comptime required: usize,
    comptime function: fn (Allocator, []const Value) Error!Value,
) Function {
    return .{ .arguments = arguments, .required = required, .call = function };
}

/// A function from a REAL to a REAL.
fn ofReal(comptime function: fn (f64) Error!f64) Function {
    const Wrapper = struct {
        fn call(arguments: []const Value) Error!Value {
            return .{ .real = try function(try cast.toReal(arguments[0])) };
        }
    };
    return numeral(&.{.number}, 1, Wrapper.call);
}

/// A function with a form for a NUMERIC, and one for all other numbers.
fn ofEither(
    comptime real: fn (f64) Error!f64,
    comptime exact: fn (Allocator, Numeric) numeric_function.Error!Numeric,
) Function {
    const Wrapper = struct {
        fn call(gpa: Allocator, arguments: []const Value) Error!Value {
            return switch (arguments[0]) {
                .numeric => |number| .{ .numeric = try exact(gpa, number) },
                else => .{ .real = try real(try cast.toReal(arguments[0])) },
            };
        }
    };
    return decimal(&.{.number}, 1, Wrapper.call);
}

fn ofReals(comptime function: fn (f64, f64) Error!f64) Function {
    const Wrapper = struct {
        fn call(arguments: []const Value) Error!Value {
            const a = try cast.toReal(arguments[0]);
            return .{ .real = try function(a, try cast.toReal(arguments[1])) };
        }
    };
    return numeral(&.{ .number, .number }, 2, Wrapper.call);
}

// ── Bits ──

/// `a << b` for a number of the type. Its bits go out at the left, and the lowest five bits of `b`
/// say how far, as in PostgreSQL on most machines.
fn shiftedLeft(comptime Int: type) fn ([]const Value) Error!Value {
    return struct {
        fn call(arguments: []const Value) Error!Value {
            const distance: u5 = @truncate(@as(u64, @bitCast(arguments[1].integer)));
            return .{ .integer = @as(Int, @truncate(arguments[0].integer << distance)) };
        }
    }.call;
}

fn shiftedRight(arguments: []const Value) Error!Value {
    const distance: u5 = @truncate(@as(u64, @bitCast(arguments[1].integer)));
    return .{ .integer = arguments[0].integer >> distance };
}

// ── Rounding ──

fn abs(gpa: Allocator, arguments: []const Value) Error!Value {
    return switch (arguments[0]) {
        .integer => |v| if (v < 0) .{
            .integer = std.math.negate(v) catch return arithmetic.beyondBigint(),
        } else arguments[0],
        .real => |v| .{ .real = @abs(v) },
        .numeric => |v| .{ .numeric = try numeric.absolute(gpa, v) },
        else => error.TypeError,
    };
}

fn sign(arguments: []const Value) Error!Value {
    if (arguments[0] == .numeric) {
        const own = arguments[0].numeric;
        return if (own.kind == .nan) arguments[0] else .{ .numeric = .ofInteger(own.sign()) };
    }
    const number = try cast.toReal(arguments[0]);
    return .{ .real = if (std.math.isNan(number)) number else std.math.sign(number) };
}

fn ceil(gpa: Allocator, arguments: []const Value) Error!Value {
    if (arguments[0] == .numeric) {
        return .{ .numeric = try numeric.rounded(gpa, arguments[0].numeric, 0, .up) };
    }
    return .{ .real = @ceil(try cast.toReal(arguments[0])) };
}

fn floor(gpa: Allocator, arguments: []const Value) Error!Value {
    if (arguments[0] == .numeric) {
        return .{ .numeric = try numeric.rounded(gpa, arguments[0].numeric, 0, .down) };
    }
    return .{ .real = @floor(try cast.toReal(arguments[0])) };
}

fn round(gpa: Allocator, arguments: []const Value) Error!Value {
    if (arguments.len == 2) return withPlaces(gpa, arguments[0], arguments[1], .nearest);
    if (arguments[0] == .numeric) {
        return .{ .numeric = try numeric.rounded(gpa, arguments[0].numeric, 0, .nearest) };
    }
    return .{ .real = arithmetic.halfToEven(try cast.toReal(arguments[0])) };
}

fn trunc(gpa: Allocator, arguments: []const Value) Error!Value {
    if (arguments.len == 2) return withPlaces(gpa, arguments[0], arguments[1], .toward_zero);
    if (arguments[0] == .numeric) {
        return .{ .numeric = try numeric.rounded(gpa, arguments[0].numeric, 0, .toward_zero) };
    }
    return .{ .real = @trunc(try cast.toReal(arguments[0])) };
}

fn withPlaces(
    gpa: Allocator,
    number: Value,
    places: Value,
    rounding: numeric.Rounding,
) Error!Value {
    const count = places.integer;
    switch (number) {
        .integer => |v| {
            return .{ .numeric = try numeric.rounded(gpa, .ofInteger(v), count, rounding) };
        },
        .numeric => |v| return .{ .numeric = try numeric.rounded(gpa, v, count, rounding) },
        .real => |v| {
            if (!std.math.isFinite(v)) return number;
            const shown = try cast.numericOfReal(gpa, v);
            defer shown.free(gpa);
            if (count >= shown.scale) return number;
            const kept = try numeric.rounded(gpa, shown, count, rounding);
            defer kept.free(gpa);
            return .{ .real = numeric.toReal(kept) };
        },
        else => return error.TypeError,
    }
}

fn mod(gpa: Allocator, arguments: []const Value) Error!Value {
    return arithmetic.apply(gpa, .remainder, arguments[0], arguments[1]);
}

// ── Whole numbers ──

/// The whole part of a quotient.
fn div(gpa: Allocator, arguments: []const Value) Error!Value {
    const dividend = try asNumeric(arguments[0]);
    return .{ .numeric = try numeric.wholeQuotient(gpa, dividend, try asNumeric(arguments[1])) };
}

fn gcd(gpa: Allocator, arguments: []const Value) Error!Value {
    if (arguments[0] == .integer and arguments[1] == .integer) {
        const a, const b = .{ @abs(arguments[0].integer), @abs(arguments[1].integer) };
        const divisor = if (a == 0 or b == 0) a | b else std.math.gcd(a, b);
        return .{ .integer = std.math.cast(i64, divisor) orelse return arithmetic.beyondBigint() };
    }
    const other = try asNumeric(arguments[1]);
    return .{ .numeric = try numeric.commonDivisor(gpa, try asNumeric(arguments[0]), other) };
}

fn lcm(gpa: Allocator, arguments: []const Value) Error!Value {
    if (arguments[0] == .integer and arguments[1] == .integer) {
        const a: u128 = @abs(arguments[0].integer);
        const b: u128 = @abs(arguments[1].integer);
        if (a == 0 or b == 0) return .{ .integer = 0 };
        const multiple = a / std.math.gcd(a, b) * b;
        return .{ .integer = std.math.cast(i64, multiple) orelse return arithmetic.beyondBigint() };
    }
    const other = try asNumeric(arguments[1]);
    return .{ .numeric = try numeric.commonMultiple(gpa, try asNumeric(arguments[0]), other) };
}

/// A NUMERIC has room for the one of 32177.
fn factorial(gpa: Allocator, arguments: []const Value) Error!Value {
    const number = arguments[0].integer;
    if (number < 0) {
        const text = "factorial of a negative number is undefined";
        return reason.give(error.ValueOutOfRange, "22003", text, .{});
    }
    if (number > 32177) {
        return reason.give(error.ValueOutOfRange, "22003", "value overflows numeric format", .{});
    }
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const arena = scratch.allocator();
    var product: std.math.big.int.Managed = try .initSet(arena, 1);
    var factor: std.math.big.int.Managed = try .init(arena);
    for (1..@intCast(number + 1)) |next| {
        try factor.set(next);
        try product.mul(&product, &factor);
    }
    return .{ .numeric = try numeric.ofBig(gpa, &product, 0) };
}

/// NaN and an infinite number have none.
fn scaleOf(arguments: []const Value) Error!Value {
    const number = try asNumeric(arguments[0]);
    return if (number.isFinite()) .{ .integer = number.scale } else .null_value;
}

/// How many decimals it needs.
fn minScale(arguments: []const Value) Error!Value {
    const number = try asNumeric(arguments[0]);
    return if (number.isFinite()) .{ .integer = numeric.decimalsOf(number) } else .null_value;
}

fn trimScale(gpa: Allocator, arguments: []const Value) Error!Value {
    return .{ .numeric = try numeric.trimmed(gpa, try asNumeric(arguments[0])) };
}

// ── Powers and logarithms ──

fn pi(arguments: []const Value) Error!Value {
    assert(arguments.len == 0);
    return .{ .real = std.math.pi };
}

fn sqrt(number: f64) Error!f64 {
    return if (number < 0) numeric_function.refuse(.root_of_negative) else @sqrt(number);
}

fn erf(x: f64) Error!f64 {
    return error_function.erf(x);
}

fn erfc(x: f64) Error!f64 {
    return error_function.erfc(x);
}

fn cbrt(number: f64) Error!f64 {
    return std.math.cbrt(number);
}

fn log10(number: f64) Error!f64 {
    try refuseLogarithm(number);
    return @log10(number);
}

fn exp(number: f64) Error!f64 {
    const result = @exp(number);
    if (std.math.isFinite(number) and (result == 0 or std.math.isInf(result))) {
        return error.ValueOutOfRange;
    }
    return result;
}

fn ln(number: f64) Error!f64 {
    try refuseLogarithm(number);
    return @log(number);
}

fn refuseLogarithm(number: f64) Error!void {
    if (number == 0) return numeric_function.refuse(.logarithm_of_zero);
    if (number < 0) return numeric_function.refuse(.logarithm_of_negative);
}

/// `log(x)` has the base 10. `log(b, x)` has the base first, and is a NUMERIC without a REAL.
fn log(gpa: Allocator, arguments: []const Value) Error!Value {
    const number = arguments[arguments.len - 1];
    if (arguments.len == 1) return switch (number) {
        .numeric => |own| .{ .numeric = try tenthLogarithm(gpa, own) },
        else => .{ .real = try log10(try cast.toReal(number)) },
    };
    if (arguments[0] != .real and number != .real) {
        const base = try asNumeric(arguments[0]);
        return .{ .numeric = try numeric_function.logarithm(gpa, base, try asNumeric(number)) };
    }
    const real = try ln(try cast.toReal(number));
    const base = try ln(try cast.toReal(arguments[0]));
    if (base == 0) return error.DivisionByZero;
    return .{ .real = real / base };
}

fn tenthLogarithm(gpa: Allocator, number: Numeric) numeric_function.Error!Numeric {
    return numeric_function.logarithm(gpa, .of(10, 0), number);
}

/// A NUMERIC if one of the two is, and none is a REAL.
fn pow(gpa: Allocator, arguments: []const Value) Error!Value {
    const base, const exponent = arguments[0..2].*;
    const has_real = base == .real or exponent == .real;
    if (!has_real and (base == .numeric or exponent == .numeric)) {
        const result = numeric_function.power(gpa, try asNumeric(base), try asNumeric(exponent));
        return .{ .numeric = try result };
    }
    return .{ .real = try power(try cast.toReal(base), try cast.toReal(exponent)) };
}

fn power(base: f64, exponent: f64) Error!f64 {
    if (base == 0 and exponent < 0) return numeric_function.refuse(.negative_power_of_zero);
    const is_whole = @floor(exponent) == exponent;
    if (base < 0 and std.math.isFinite(exponent) and !is_whole) {
        return numeric_function.refuse(.root_as_power_of_negative);
    }
    const result = std.math.pow(f64, base, exponent);
    const is_finite = std.math.isFinite(base) and std.math.isFinite(exponent);
    if (is_finite and (std.math.isInf(result) or (result == 0 and base != 0))) {
        return error.ValueOutOfRange;
    }
    return result;
}

// ── Angles ──

const radians_per_degree: f64 = std.math.pi / 180.0;

fn degrees(angle: f64) Error!f64 {
    const result = angle / radians_per_degree;
    const is_lost = std.math.isInf(result) and std.math.isFinite(angle);
    return if (is_lost) error.ValueOutOfRange else result;
}

fn radians(angle: f64) Error!f64 {
    return angle * radians_per_degree;
}

fn finite(angle: f64) Error!f64 {
    return if (std.math.isInf(angle)) error.ValueOutOfRange else angle;
}

fn sin(angle: f64) Error!f64 {
    return @sin(try finite(angle));
}

fn cos(angle: f64) Error!f64 {
    return @cos(try finite(angle));
}

fn tan(angle: f64) Error!f64 {
    return @tan(try finite(angle));
}

fn cot(angle: f64) Error!f64 {
    return 1 / @tan(try finite(angle));
}

fn asin(number: f64) Error!f64 {
    return if (@abs(number) > 1) error.ValueOutOfRange else std.math.asin(number);
}

fn acos(number: f64) Error!f64 {
    return if (@abs(number) > 1) error.ValueOutOfRange else std.math.acos(number);
}

fn atan(number: f64) Error!f64 {
    return std.math.atan(number);
}

fn atan2(y: f64, x: f64) Error!f64 {
    return std.math.atan2(y, x);
}

fn sinh(number: f64) Error!f64 {
    return std.math.sinh(number);
}

fn cosh(number: f64) Error!f64 {
    return std.math.cosh(number);
}

fn tanh(number: f64) Error!f64 {
    return std.math.tanh(number);
}

fn asinh(number: f64) Error!f64 {
    return std.math.asinh(number);
}

fn acosh(number: f64) Error!f64 {
    return if (number < 1) error.ValueOutOfRange else std.math.acosh(number);
}

fn atanh(number: f64) Error!f64 {
    return if (@abs(number) > 1) error.ValueOutOfRange else std.math.atanh(number);
}

/// The functions of an angle in degrees. `sind(30)` is exactly 0.5, which `sin(radians(30))` is
/// not: like PostgreSQL, they divide by what the function gives for an angle that is known.
const angle_in_degrees = struct {
    fn sin(angle: f64) Error!f64 {
        const place: Place = .of(try turned(angle));
        return (if (angle < 0) -place.vertical else place.vertical) * sinOfQuarter(place.angle);
    }

    fn cos(angle: f64) Error!f64 {
        const place: Place = .of(try turned(angle));
        return place.horizontal * cosOfQuarter(place.angle);
    }

    fn tan(angle: f64) Error!f64 {
        const place: Place = .of(try turned(angle));
        const slope = sinOfQuarter(place.angle) / cosOfQuarter(place.angle);
        const direction = place.vertical * place.horizontal;
        const result = (if (angle < 0) -direction else direction) *
            (slope / (sinOfQuarter(45) / cosOfQuarter(45)));
        return if (result == 0) 0 else result; // Not -0.
    }

    fn cot(angle: f64) Error!f64 {
        const place: Place = .of(try turned(angle));
        const slope = cosOfQuarter(place.angle) / sinOfQuarter(place.angle);
        const direction = place.vertical * place.horizontal;
        const result = (if (angle < 0) -direction else direction) *
            (slope / (cosOfQuarter(45) / sinOfQuarter(45)));
        return if (result == 0) 0 else result;
    }

    fn asin(number: f64) Error!f64 {
        if (@abs(number) > 1) return error.ValueOutOfRange;
        return if (number < 0) -asinOfPositive(-number) else asinOfPositive(number);
    }

    fn acos(number: f64) Error!f64 {
        if (@abs(number) > 1) return error.ValueOutOfRange;
        if (number < 0) return 90 + asinOfPositive(-number);
        if (number <= 0.5) return 90 - (std.math.asin(number) / std.math.asin(@as(f64, 0.5))) * 30;
        return (std.math.acos(number) / std.math.acos(@as(f64, 0.5))) * 60;
    }

    fn atan(number: f64) Error!f64 {
        return (std.math.atan(number) / std.math.atan(@as(f64, 1))) * 45;
    }

    fn atan2(y: f64, x: f64) Error!f64 {
        return (std.math.atan2(y, x) / std.math.atan(@as(f64, 1))) * 45;
    }

    /// An angle in the first quarter of the circle, and on which side of the two axes it was.
    const Place = struct {
        angle: f64,
        vertical: f64 = 1,
        horizontal: f64 = 1,

        fn of(turn: f64) Place {
            var place: Place = .{ .angle = turn };
            if (place.angle > 180) {
                place.angle = 360 - place.angle;
                place.vertical = -1;
            }
            if (place.angle > 90) {
                place.angle = 180 - place.angle;
                place.horizontal = -1;
            }
            return place;
        }
    };

    /// How far it is on the circle, without the direction.
    fn turned(angle: f64) Error!f64 {
        return @rem(@abs(try finite(angle)), 360);
    }

    fn sinOfQuarter(angle: f64) f64 {
        return if (angle <= 30) sinUpTo30(angle) else cosUpTo60(90 - angle);
    }

    fn cosOfQuarter(angle: f64) f64 {
        return if (angle <= 60) cosUpTo60(angle) else sinUpTo30(90 - angle);
    }

    fn sinUpTo30(angle: f64) f64 {
        return @sin(angle * radians_per_degree) / @sin(known(30) * radians_per_degree) / 2;
    }

    fn cosUpTo60(angle: f64) f64 {
        const cosine_of_60 = @cos(known(60) * radians_per_degree);
        return 1 - (1 - @cos(angle * radians_per_degree)) / (1 - cosine_of_60) / 2;
    }

    /// Keeps the compiler from finding the sine itself. Its last digit could be another one.
    fn known(angle: f64) f64 {
        var place = angle;
        const same: *volatile f64 = &place;
        return same.*;
    }

    fn asinOfPositive(number: f64) f64 {
        if (number <= 0.5) return (std.math.asin(number) / std.math.asin(@as(f64, 0.5))) * 30;
        return 90 - (std.math.acos(number) / std.math.acos(@as(f64, 0.5))) * 60;
    }
};

// ── Buckets ──

/// `width_bucket(number, low, high, count)`: which one of `count` parts of the same width between
/// `low` and `high` a number is in. It is 0 before the first part, and `count + 1` after the last.
fn widthBucket(gpa: Allocator, arguments: []const Value) Error!Value {
    const count = arguments[3].integer;
    if (count <= 0 or count >= std.math.maxInt(i32)) return error.InvalidArgument;

    const number, const low, const high = .{ arguments[0], arguments[1], arguments[2] };
    if (std.math.isNan(try cast.toReal(number))) return error.InvalidArgument;
    for ([_]Value{ low, high }) |bound| {
        if (!std.math.isFinite(try cast.toReal(bound))) return error.InvalidArgument;
    }
    const direction = low.compare(high);
    if (direction == .eq) return error.InvalidArgument;
    if (number.compare(low) == direction) return .{ .integer = 0 };
    if (number.compare(high) != direction) return .{ .integer = count + 1 };
    return .{ .integer = 1 + @min(try partOf(gpa, number, low, high, count), count - 1) };
}

/// How many of the sorted values in an array the number is not below.
fn bucketAmong(_: Allocator, arguments: []const Value) Error!Value {
    const limits = arguments[1].array;
    for (limits) |limit| {
        if (limit == .array) {
            const text = "thresholds must be one-dimensional array";
            return reason.give(@as(Error, error.InvalidArgument), "2202E", text, .{});
        }
        if (limit == .null_value) {
            const text = "thresholds array must not contain NULLs";
            return reason.give(@as(Error, error.InvalidArgument), "22004", text, .{});
        }
        if (!cast.typeOf(limit).canShareWith(cast.typeOf(arguments[0]))) return error.TypeError;
    }
    var low: usize = 0;
    var high: usize = limits.len;
    while (low < high) {
        const middle = low + (high - low) / 2;
        if (arguments[0].compare(limits[middle]) == .lt) high = middle else low = middle + 1;
    }
    return .{ .integer = @intCast(low) };
}

/// How many whole parts there are between `low` and `number`, which is not beyond `high`.
fn partOf(gpa: Allocator, number: Value, low: Value, high: Value, count: i64) Error!i64 {
    const distance = try arithmetic.apply(gpa, .subtract, number, low);
    defer distance.free(gpa);
    const width = try arithmetic.apply(gpa, .subtract, high, low);
    defer width.free(gpa);
    if (distance == .real or width == .real) {
        const part = try cast.toReal(distance) / try cast.toReal(width);
        return @intFromFloat(@floor(part * @as(f64, @floatFromInt(count))));
    }
    return numeric.wholeParts(gpa, try asNumeric(distance), try asNumeric(width), count);
}

fn asNumeric(value: Value) Error!Value.Numeric {
    return switch (value) {
        .integer => |v| numeric.ofInteger(v),
        .numeric => |v| v,
        else => error.TypeError,
    };
}

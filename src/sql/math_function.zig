//! The functions for numbers, as PostgreSQL has them.
//!
//! abs, ceil, floor, mod, round, sign and trunc give an exact NUMERIC for one. The others count
//! with REAL, where PostgreSQL also has forms of sqrt, exp, ln, log and power for NUMERIC. An
//! INTEGER counts as a REAL where PostgreSQL has no form for it: `floor(7) / 2` is 3.5.
//!
//! `round(r, 2)` and `trunc(r, 2)` for a REAL are not in PostgreSQL. They round the decimal that
//! the number is shown as.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const arithmetic = @import("arithmetic.zig");
const cast = @import("cast.zig");
const function_mod = @import("function.zig");
const numeric = @import("numeric.zig");
const Argument = function_mod.Argument;
const Entry = function_mod.Entry;
const Error = function_mod.Error;
const Function = function_mod.Function;
const Value = @import("executor.zig").Value;

pub const functions = [_]Entry{
    .{ "abs", numeral(&.{.number}, 1, abs) },
    .{ "acos", ofReal(acos) },
    .{ "asin", ofReal(asin) },
    .{ "atan", ofReal(atan) },
    .{ "atan2", ofReals(atan2) },
    .{ "ceil", numeral(&.{.number}, 1, ceil) },
    .{ "ceiling", numeral(&.{.number}, 1, ceil) },
    .{ "cos", ofReal(cos) },
    .{ "cot", ofReal(cot) },
    .{ "degrees", ofReal(degrees) },
    .{ "exp", ofReal(exp) },
    .{ "floor", numeral(&.{.number}, 1, floor) },
    .{ "int2shl", numeral(&.{ .integer, .integer }, 2, shiftedLeft(i16)) },
    .{ "int2shr", numeral(&.{ .integer, .integer }, 2, shiftedRight) },
    .{ "int4shl", numeral(&.{ .integer, .integer }, 2, shiftedLeft(i32)) },
    .{ "int4shr", numeral(&.{ .integer, .integer }, 2, shiftedRight) },
    .{ "ln", ofReal(ln) },
    .{ "log", numeral(&.{ .number, .number }, 1, log) },
    .{ "mod", numeral(&.{ .decimal, .decimal }, 2, mod) },
    .{ "pi", numeral(&.{}, 0, pi) },
    .{ "pow", ofReals(power) },
    .{ "power", ofReals(power) },
    .{ "radians", ofReal(radians) },
    .{ "round", numeral(&.{ .number, .integer }, 1, round) },
    .{ "sign", numeral(&.{.number}, 1, sign) },
    .{ "sin", ofReal(sin) },
    .{ "sqrt", ofReal(sqrt) },
    .{ "tan", ofReal(tan) },
    .{ "trunc", numeral(&.{ .number, .integer }, 1, trunc) },
    .{ "width_bucket", numeral(&.{ .number, .number, .number, .integer }, 4, widthBucket) },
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

/// A function from a REAL to a REAL.
fn ofReal(comptime function: fn (f64) Error!f64) Function {
    const Wrapper = struct {
        fn call(arguments: []const Value) Error!Value {
            return .{ .real = try function(try cast.toReal(arguments[0])) };
        }
    };
    return numeral(&.{.number}, 1, Wrapper.call);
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

fn abs(arguments: []const Value) Error!Value {
    return switch (arguments[0]) {
        .integer => |v| if (v < 0) .{
            .integer = std.math.negate(v) catch return error.ValueOutOfRange,
        } else arguments[0],
        .real => |v| .{ .real = @abs(v) },
        .numeric => |v| if (v.value < 0) .{ .numeric = try numeric.negated(v) } else arguments[0],
        else => error.TypeError,
    };
}

fn sign(arguments: []const Value) Error!Value {
    if (arguments[0] == .numeric) {
        return .{ .numeric = numeric.ofInteger(std.math.sign(arguments[0].numeric.value)) };
    }
    const number = try cast.toReal(arguments[0]);
    return .{ .real = if (std.math.isNan(number)) number else std.math.sign(number) };
}

fn ceil(arguments: []const Value) Error!Value {
    if (arguments[0] == .numeric) {
        return .{ .numeric = try numeric.rounded(arguments[0].numeric, 0, .up) };
    }
    return .{ .real = @ceil(try cast.toReal(arguments[0])) };
}

fn floor(arguments: []const Value) Error!Value {
    if (arguments[0] == .numeric) {
        return .{ .numeric = try numeric.rounded(arguments[0].numeric, 0, .down) };
    }
    return .{ .real = @floor(try cast.toReal(arguments[0])) };
}

fn round(arguments: []const Value) Error!Value {
    if (arguments.len == 2) return withPlaces(arguments[0], arguments[1], .nearest);
    if (arguments[0] == .numeric) {
        return .{ .numeric = try numeric.rounded(arguments[0].numeric, 0, .nearest) };
    }
    return .{ .real = arithmetic.halfToEven(try cast.toReal(arguments[0])) };
}

fn trunc(arguments: []const Value) Error!Value {
    if (arguments.len == 2) return withPlaces(arguments[0], arguments[1], .toward_zero);
    if (arguments[0] == .numeric) {
        return .{ .numeric = try numeric.rounded(arguments[0].numeric, 0, .toward_zero) };
    }
    return .{ .real = @trunc(try cast.toReal(arguments[0])) };
}

fn withPlaces(number: Value, places: Value, rounding: numeric.Rounding) Error!Value {
    const count = places.integer;
    switch (number) {
        .integer => |v| {
            return .{ .numeric = try numeric.rounded(numeric.ofInteger(v), count, rounding) };
        },
        .numeric => |v| return .{ .numeric = try numeric.rounded(v, count, rounding) },
        .real => |v| {
            if (!std.math.isFinite(v)) return number;
            // Such a number has no digits that rounding could take away, or none that it keeps.
            const decimal = cast.numericOfReal(v) catch {
                return if (@abs(v) < 1) .{ .real = 0 } else number;
            };
            if (count >= decimal.scale) return number;
            return .{ .real = cast.realOfNumeric(try numeric.rounded(decimal, count, rounding)) };
        },
        else => return error.TypeError,
    }
}

fn mod(arguments: []const Value) Error!Value {
    return arithmetic.apply(.remainder, arguments[0], arguments[1]);
}

// ── Powers and logarithms ──

fn pi(arguments: []const Value) Error!Value {
    assert(arguments.len == 0);
    return .{ .real = std.math.pi };
}

fn sqrt(number: f64) Error!f64 {
    return if (number < 0) error.InvalidArgument else @sqrt(number);
}

fn exp(number: f64) Error!f64 {
    const result = @exp(number);
    if (std.math.isFinite(number) and (result == 0 or std.math.isInf(result))) {
        return error.ValueOutOfRange;
    }
    return result;
}

fn ln(number: f64) Error!f64 {
    return if (number <= 0) error.InvalidArgument else @log(number);
}

/// `log(x)` has the base 10. `log(b, x)` has the base first.
fn log(arguments: []const Value) Error!Value {
    const number = try cast.toReal(arguments[arguments.len - 1]);
    if (number <= 0) return error.InvalidArgument;
    if (arguments.len == 1) return .{ .real = @log10(number) };
    const base = try cast.toReal(arguments[0]);
    if (base <= 0) return error.InvalidArgument;
    if (base == 1) return error.DivisionByZero;
    if (base == 2) return .{ .real = @log2(number) };
    if (base == 10) return .{ .real = @log10(number) };
    return .{ .real = @log(number) / @log(base) };
}

fn power(base: f64, exponent: f64) Error!f64 {
    if (base == 0 and exponent < 0) return error.InvalidArgument;
    const is_whole = @floor(exponent) == exponent;
    if (base < 0 and std.math.isFinite(exponent) and !is_whole) return error.InvalidArgument;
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

// ── Buckets ──

/// `width_bucket(number, low, high, count)`: which one of `count` parts of the same width between
/// `low` and `high` a number is in. It is 0 before the first part, and `count + 1` after the last.
fn widthBucket(arguments: []const Value) Error!Value {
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
    return .{ .integer = 1 + @min(try partOf(number, low, high, count), count - 1) };
}

/// How many whole parts there are between `low` and `number`, which is not beyond `high`.
fn partOf(number: Value, low: Value, high: Value, count: i64) Error!i64 {
    const distance = try arithmetic.apply(.subtract, number, low);
    const width = try arithmetic.apply(.subtract, high, low);
    if (distance == .real or width == .real) {
        const part = try cast.toReal(distance) / try cast.toReal(width);
        return @intFromFloat(@floor(part * @as(f64, @floatFromInt(count))));
    }
    return numeric.wholeParts(try asNumeric(distance), try asNumeric(width), count);
}

fn asNumeric(value: Value) Error!Value.Numeric {
    return switch (value) {
        .integer => |v| numeric.ofInteger(v),
        .numeric => |v| v,
        else => error.TypeError,
    };
}

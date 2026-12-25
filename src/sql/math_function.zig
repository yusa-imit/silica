//! The functions for numbers, as PostgreSQL has them.
//!
//! abs, ceil, floor, mod, round, sign and trunc give an exact NUMERIC for one. The others count
//! with REAL, where PostgreSQL also has forms of sqrt, exp, ln, log and power for NUMERIC. An
//! INTEGER counts as a REAL where PostgreSQL has no form for it: `floor(7) / 2` is 3.5.
//!
//! `round(r, 2)` and `trunc(r, 2)` for a REAL are not in PostgreSQL. They round the decimal that
//! the number is shown as.

const std = @import("std");
const assert = std.debug.assert;

const arithmetic = @import("arithmetic.zig");
const cast = @import("cast.zig");
const numeric = @import("numeric.zig");
const Value = @import("executor.zig").Value;
const ColumnType = @FieldType(cast.Target, "column_type");

pub const Error = arithmetic.Error || error{
    /// The function has no value there, such as the logarithm of 0.
    InvalidArgument,
};

pub const Function = struct {
    count_min: u8 = 1,
    count_max: u8 = 1,
    /// What a text of the statement is as an argument: `round('2.5')`.
    text_type: ColumnType = .real,
    /// Takes as many values as the statement has arguments. None of them is NULL.
    call: *const fn ([]const Value) Error!Value,
};

pub fn find(name: []const u8) ?Function {
    var buffer: [16]u8 = undefined;
    if (name.len > buffer.len) return null;
    return functions.get(std.ascii.lowerString(&buffer, name));
}

const functions = std.StaticStringMap(Function).initComptime(.{
    .{ "abs", Function{ .call = abs } },
    .{ "acos", ofReal(acos) },
    .{ "asin", ofReal(asin) },
    .{ "atan", ofReal(atan) },
    .{ "atan2", ofReals(atan2) },
    .{ "ceil", Function{ .call = ceil } },
    .{ "ceiling", Function{ .call = ceil } },
    .{ "cos", ofReal(cos) },
    .{ "cot", ofReal(cot) },
    .{ "degrees", ofReal(degrees) },
    .{ "exp", ofReal(exp) },
    .{ "floor", Function{ .call = floor } },
    .{ "ln", ofReal(ln) },
    .{ "log", Function{ .count_max = 2, .call = log } },
    .{ "mod", Function{ .count_min = 2, .count_max = 2, .text_type = .numeric, .call = mod } },
    .{ "pi", Function{ .count_min = 0, .count_max = 0, .call = pi } },
    .{ "pow", ofReals(power) },
    .{ "power", ofReals(power) },
    .{ "radians", ofReal(radians) },
    .{ "round", Function{ .count_max = 2, .call = round } },
    .{ "sign", Function{ .call = sign } },
    .{ "sin", ofReal(sin) },
    .{ "sqrt", ofReal(sqrt) },
    .{ "tan", ofReal(tan) },
    .{ "trunc", Function{ .count_max = 2, .call = trunc } },
    .{ "width_bucket", Function{ .count_min = 4, .count_max = 4, .call = widthBucket } },
});

/// A function from a REAL to a REAL.
fn ofReal(comptime function: fn (f64) Error!f64) Function {
    const Wrapper = struct {
        fn call(arguments: []const Value) Error!Value {
            return .{ .real = try function(try realArgument(arguments[0])) };
        }
    };
    return .{ .call = Wrapper.call };
}

fn ofReals(comptime function: fn (f64, f64) Error!f64) Function {
    const Wrapper = struct {
        fn call(arguments: []const Value) Error!Value {
            const a = try realArgument(arguments[0]);
            return .{ .real = try function(a, try realArgument(arguments[1])) };
        }
    };
    return .{ .count_min = 2, .count_max = 2, .call = Wrapper.call };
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
    const number = try realArgument(arguments[0]);
    return .{ .real = if (std.math.isNan(number)) number else std.math.sign(number) };
}

fn ceil(arguments: []const Value) Error!Value {
    if (arguments[0] == .numeric) {
        return .{ .numeric = try numeric.rounded(arguments[0].numeric, 0, .up) };
    }
    return .{ .real = @ceil(try realArgument(arguments[0])) };
}

fn floor(arguments: []const Value) Error!Value {
    if (arguments[0] == .numeric) {
        return .{ .numeric = try numeric.rounded(arguments[0].numeric, 0, .down) };
    }
    return .{ .real = @floor(try realArgument(arguments[0])) };
}

fn round(arguments: []const Value) Error!Value {
    if (arguments.len == 2) return withPlaces(arguments[0], arguments[1], .nearest);
    if (arguments[0] == .numeric) {
        return .{ .numeric = try numeric.rounded(arguments[0].numeric, 0, .nearest) };
    }
    return .{ .real = arithmetic.halfToEven(try realArgument(arguments[0])) };
}

fn trunc(arguments: []const Value) Error!Value {
    if (arguments.len == 2) return withPlaces(arguments[0], arguments[1], .toward_zero);
    if (arguments[0] == .numeric) {
        return .{ .numeric = try numeric.rounded(arguments[0].numeric, 0, .toward_zero) };
    }
    return .{ .real = @trunc(try realArgument(arguments[0])) };
}

fn withPlaces(number: Value, places: Value, rounding: numeric.Rounding) Error!Value {
    if (places != .integer) return error.TypeError;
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

/// A BOOLEAN or a TEXT is no number, though it can be cast to one.
fn realArgument(value: Value) Error!f64 {
    return switch (value) {
        .integer, .real, .numeric => cast.toReal(value),
        else => error.TypeError,
    };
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
    const number = try realArgument(arguments[arguments.len - 1]);
    if (number <= 0) return error.InvalidArgument;
    if (arguments.len == 1) return .{ .real = @log10(number) };
    const base = try realArgument(arguments[0]);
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
    if (arguments[3] != .integer) return error.TypeError;
    const count = arguments[3].integer;
    if (count <= 0 or count >= std.math.maxInt(i32)) return error.InvalidArgument;

    const number, const low, const high = .{ arguments[0], arguments[1], arguments[2] };
    if (std.math.isNan(try realArgument(number))) return error.InvalidArgument;
    for ([_]Value{ low, high }) |bound| {
        if (!std.math.isFinite(try realArgument(bound))) return error.InvalidArgument;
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

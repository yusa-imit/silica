//! The operators + - * / and % for all types, as PostgreSQL has them.
//!
//! PostgreSQL finds the operator by the types of the operands, and silica by the values. Two types
//! without an operator are `TypeError`. A result beyond the ends of its type is an error too, and
//! never another number.
//!
//! An INTEGER can be added to a DATE, which PostgreSQL allows for its smaller integers only.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const cast_failure = @import("cast_failure.zig");
const infinity = @import("infinity.zig");
const reason = @import("reason.zig");
const numeric = @import("numeric.zig");
const time_zone = @import("time_zone.zig");
const Value = @import("executor.zig").Value;
const Interval = Value.Interval;
const ColumnType = @FieldType(cast.Target, "column_type");

pub const Error = cast.Error || numeric.Error;

pub const Operator = enum {
    add,
    subtract,
    multiply,
    divide,
    remainder,

    pub fn sign(operator: Operator) []const u8 {
        return switch (operator) {
            .add => "+",
            .subtract => "-",
            .multiply => "*",
            .divide => "/",
            .remainder => "%",
        };
    }
};

/// `left operator right`. None of the two is NULL.
pub fn apply(gpa: Allocator, operator: Operator, left: Value, right: Value) Error!Value {
    assert(left != .null_value and right != .null_value);
    return compute(gpa, operator, left, right) catch |err| switch (err) {
        error.ValueOutOfRange => tooLarge(err, left, right),
        error.TypeError => cast_failure.missingOperator(err, left, operator.sign(), right),
        else => |other| other,
    };
}

/// A whole number if it has room in so many bytes, and any other value.
pub fn sized(value: Value, size: ast.IntegerSize) Error!Value {
    if (size == .eight or value != .integer) return value;
    const name, const max: i64 = switch (size) {
        .eight => unreachable, // SAFETY: see above.
        .four => .{ "integer", std.math.maxInt(i32) },
        .two => .{ "smallint", std.math.maxInt(i16) },
    };
    if (value.integer <= max and value.integer >= -max - 1) return value;
    return reason.give(error.ValueOutOfRange, "22003", "{s} out of range", .{name});
}

pub fn beyondBigint() error{ValueOutOfRange} {
    return reason.give(error.ValueOutOfRange, "22003", "bigint out of range", .{});
}

fn tooLarge(err: Error, left: Value, right: Value) Error {
    if (left == .integer and right == .integer) return beyondBigint();
    if (isNumber(left) and isNumber(right)) {
        const is_real = left == .real or right == .real;
        const text: []const u8 = if (is_real)
            "value out of range: overflow"
        else
            "value overflows numeric format";
        return reason.give(err, "22003", "{s}", .{text});
    }
    if (infinity.isValue(left) or infinity.isValue(right)) {
        const name = if (left == .date and right == .date) "dates" else "timestamps";
        return reason.give(err, "22008", "cannot subtract infinite {s}", .{name});
    }
    const moment = if (left == .interval or isNumber(left)) right else left;
    const name = switch (moment) {
        .date => if (left == .integer or right == .integer) "date" else "timestamp",
        .timestamp, .timestamptz => "timestamp",
        else => "interval",
    };
    return reason.give(err, "22008", "{s} out of range", .{name});
}

fn compute(gpa: Allocator, operator: Operator, left: Value, right: Value) Error!Value {
    if (isNumber(left) and isNumber(right)) return ofNumbers(gpa, operator, left, right);
    return switch (operator) {
        .add => try sum(left, right) orelse try sum(right, left) orelse error.TypeError,
        .subtract => difference(left, right),
        .multiply => if (isNumber(left))
            scaled(right, try cast.toReal(left), .multiply)
        else if (isNumber(right))
            scaled(left, try cast.toReal(right), .multiply)
        else
            error.TypeError,
        .divide => if (isNumber(right))
            scaled(left, try cast.toReal(right), .divide)
        else
            error.TypeError,
        .remainder => error.TypeError,
    };
}

/// The type that a text of the statement has beside a value, or null if it cannot be told:
/// `ts + '1 day'` adds an interval, and `ts - '2024-01-01'` subtracts a timestamp.
pub fn typeBeside(operator: Operator, value: Value) ?ColumnType {
    return switch (value) {
        .integer, .real, .numeric => cast.typeOf(value),
        .date => if (operator == .subtract) .date else null,
        .time, .timestamp, .timestamptz, .interval => switch (operator) {
            .add => .interval,
            .subtract => cast.typeOf(value),
            .multiply, .divide => .real,
            .remainder => null,
        },
        else => null,
    };
}

// ── Numbers ──

pub fn isNumber(value: Value) bool {
    return switch (value) {
        .integer, .real, .numeric => true,
        else => false,
    };
}

fn ofNumbers(gpa: Allocator, operator: Operator, left: Value, right: Value) Error!Value {
    if (left == .real or right == .real) {
        return .{ .real = try ofReals(operator, try cast.toReal(left), try cast.toReal(right)) };
    }
    if (left == .integer and right == .integer) {
        return .{ .integer = try ofIntegers(operator, left.integer, right.integer) };
    }
    const a = if (left == .integer) numeric.ofInteger(left.integer) else left.numeric;
    const b = if (right == .integer) numeric.ofInteger(right.integer) else right.numeric;
    return .{ .numeric = try switch (operator) {
        .add => numeric.add(gpa, a, b),
        .subtract => numeric.subtract(gpa, a, b),
        .multiply => numeric.multiply(gpa, a, b),
        .divide => numeric.divide(gpa, a, b),
        .remainder => numeric.remainder(gpa, a, b),
    } };
}

fn ofIntegers(operator: Operator, a: i64, b: i64) Error!i64 {
    const is_division = operator == .divide or operator == .remainder;
    if (is_division and b == 0) return error.DivisionByZero;
    return switch (operator) {
        .add => std.math.add(i64, a, b) catch error.ValueOutOfRange,
        .subtract => std.math.sub(i64, a, b) catch error.ValueOutOfRange,
        .multiply => std.math.mul(i64, a, b) catch error.ValueOutOfRange,
        .divide => std.math.divTrunc(i64, a, b) catch error.ValueOutOfRange,
        // The smallest number modulo -1 overflows on some processors.
        .remainder => if (b == -1) 0 else @rem(a, b),
    };
}

fn ofReals(operator: Operator, a: f64, b: f64) Error!f64 {
    if (operator == .divide and b == 0 and !std.math.isNan(a)) return error.DivisionByZero;
    const result = switch (operator) {
        .add => a + b,
        .subtract => a - b,
        .multiply => a * b,
        .divide => a / b,
        .remainder => return error.TypeError,
    };
    const is_finite = std.math.isFinite(a) and std.math.isFinite(b);
    if (is_finite and std.math.isInf(result)) return error.ValueOutOfRange;
    const is_lost = switch (operator) {
        .multiply => result == 0 and a != 0 and b != 0,
        .divide => result == 0 and a != 0,
        else => false,
    };
    if (is_finite and is_lost) return error.ValueOutOfRange;
    return result;
}

// ── Dates and times ──

const micros_per_second = 1_000_000;
const seconds_per_day = 24 * 60 * 60;
const micros_per_day: i64 = seconds_per_day * micros_per_second;

/// `a + b` if there is such an operator, and null if there is none for this order of the two.
fn sum(a: Value, b: Value) Error!?Value {
    switch (a) {
        .date => |days| switch (b) {
            .integer => |count| return try dayAfter(days, count),
            .time, .interval => return .{
                .timestamp = try moved(try cast.midnight(days), asInterval(b).?),
            },
            else => return null,
        },
        .timestamp => |micros| return .{
            .timestamp = try moved(micros, asInterval(b) orelse return null),
        },
        .timestamptz => |instant| {
            const by = asInterval(b) orelse return null;
            return .{ .timestamptz = try movedIn(&time_zone.session, instant, by) };
        },
        .time => |micros| return if (b == .interval) timeOf(micros, b.interval.micros) else null,
        .interval => |interval| {
            if (b != .interval) return null;
            return .{ .interval = try addIntervals(interval, b.interval) };
        },
        else => return null,
    }
}

fn difference(a: Value, b: Value) Error!Value {
    if (a == .date) switch (b) {
        .date => |days| {
            if (infinity.is(a.date) or infinity.is(days)) return error.ValueOutOfRange;
            return .{ .integer = @as(i64, a.date) - days };
        },
        .integer => |count| return dayAfter(a.date, -@as(i128, count)),
        else => return difference(.{ .timestamp = try cast.midnight(a.date) }, b),
    };
    switch (b) {
        .date => |days| return difference(a, .{ .timestamp = try cast.midnight(days) }),
        .timestamp, .timestamptz => {
            if (a != .timestamp and a != .timestamptz) return error.TypeError;
            if (a == .timestamp and b == .timestamp) {
                return .{ .interval = try between(a.timestamp, b.timestamp) };
            }
            return .{ .interval = try between(try cast.toInstant(a), try cast.toInstant(b)) };
        },
        .time => |micros| if (a == .time) {
            return .{ .interval = .{ .months = 0, .days = 0, .micros = a.time - micros } };
        },
        .interval => {},
        else => return error.TypeError,
    }
    const back = try negated(asInterval(b).?);
    return try sum(a, .{ .interval = back }) orelse error.TypeError;
}

fn asInterval(value: Value) ?Interval {
    return switch (value) {
        .interval => |interval| interval,
        .time => |micros| .{ .months = 0, .days = 0, .micros = micros },
        else => null,
    };
}

fn dayAfter(day: i32, count: i128) Error!Value {
    if (infinity.is(day)) return .{ .date = day };
    const days = day + count;
    if (days < cast.day_first or days > cast.day_last) return error.ValueOutOfRange;
    return .{ .date = @intCast(days) };
}

/// The time of day does not leave the day. It has no months and days either.
fn timeOf(micros: i64, moved_by: i64) Value {
    return .{ .time = @intCast(@mod(@as(i128, micros) + moved_by, micros_per_day)) };
}

/// First the months, which keep the day where they can, then the days, then the time.
fn moved(micros: i64, by: Interval) Error!i64 {
    if (infinity.is(micros)) return micros;
    var days: i64 = cast.daysOf(micros);
    const time = @mod(micros, micros_per_day);
    if (by.months != 0) days = try addMonths(@intCast(days), by.months);
    days += by.days;
    if (days < cast.day_first or days > cast.day_last) return error.ValueOutOfRange;
    const result = @as(i128, days) * micros_per_day + time + by.micros;
    return cast.inRange(std.math.cast(i64, result) orelse return error.ValueOutOfRange);
}

/// The months and the days are those of clocks in the zone: a day that has 23 hours there still
/// ends at midnight.
pub fn movedIn(zone: *const time_zone.Zone, instant: i64, by: Interval) Error!i64 {
    var result = instant;
    const steps = [_]Interval{
        .{ .months = by.months, .days = 0, .micros = 0 },
        .{ .months = 0, .days = by.days, .micros = 0 },
    };
    for (steps) |step| {
        if (step.months == 0 and step.days == 0) continue;
        result = try zone.instantOf(try moved(try zone.localOf(result), step));
    }
    return moved(result, .{ .months = 0, .days = 0, .micros = by.micros });
}

/// The same day of another month, or the last day of a month that is shorter.
fn addMonths(days: i32, count: i32) Error!i32 {
    const date = cast.daysToDate(days);
    const months = @as(i64, date.year) * 12 + (date.month - 1) + count;
    const year = @divFloor(months, 12);
    if (year < -4713 or year > cast.year_last) return error.ValueOutOfRange;
    const month: u8 = @intCast(@mod(months, 12) + 1);
    const day = @min(date.day, cast.daysInMonth(month, @intCast(year)));
    return cast.dateToDays(@intCast(year), month, day);
}

fn between(a: i64, b: i64) Error!Interval {
    if (infinity.is(a) or infinity.is(b)) return error.ValueOutOfRange;
    const micros = @as(i128, a) - b;
    return .{
        .months = 0,
        .days = std.math.cast(i32, @divTrunc(micros, micros_per_day)) orelse
            return error.ValueOutOfRange,
        .micros = @intCast(@rem(micros, micros_per_day)),
    };
}

pub fn addIntervals(a: Interval, b: Interval) Error!Interval {
    return .{
        .months = std.math.add(i32, a.months, b.months) catch return error.ValueOutOfRange,
        .days = std.math.add(i32, a.days, b.days) catch return error.ValueOutOfRange,
        .micros = std.math.add(i64, a.micros, b.micros) catch return error.ValueOutOfRange,
    };
}

pub fn negated(interval: Interval) Error!Interval {
    return .{
        .months = std.math.negate(interval.months) catch return error.ValueOutOfRange,
        .days = std.math.negate(interval.days) catch return error.ValueOutOfRange,
        .micros = std.math.negate(interval.micros) catch return error.ValueOutOfRange,
    };
}

/// An interval times a number, or divided by it. A part of a month is so many of 30 days, and a
/// part of a day is a time. The steps are those of `interval_mul` in PostgreSQL, so that the last
/// digits are the same.
fn scaled(value: Value, number: f64, operator: enum { multiply, divide }) Error!Value {
    const interval = asInterval(value) orelse return error.TypeError;
    if (operator == .divide and number == 0) return error.DivisionByZero;
    var parts: [3]f64 = .{
        @floatFromInt(interval.months),
        @floatFromInt(interval.days),
        @floatFromInt(interval.micros),
    };
    for (&parts) |*part| {
        part.* = if (operator == .multiply) part.* * number else part.* / number;
    }
    const months = try integerOf(i32, @trunc(parts[0]));
    var days: i64 = try integerOf(i32, @trunc(parts[1]));

    const days_of_month = toMicros((parts[0] - @trunc(parts[0])) * 30);
    const part_of_day = parts[1] - @trunc(parts[1]) + days_of_month - @trunc(days_of_month);
    var seconds = toMicros(part_of_day * seconds_per_day);
    if (@abs(seconds) >= seconds_per_day) {
        const whole = @trunc(seconds / seconds_per_day);
        days += try integerOf(i32, whole);
        seconds -= whole * seconds_per_day;
    }
    days += try integerOf(i32, @trunc(days_of_month));
    return .{ .interval = .{
        .months = months,
        .days = std.math.cast(i32, days) orelse return error.ValueOutOfRange,
        .micros = try integerOf(i64, halfToEven(parts[2] + seconds * micros_per_second)),
    } };
}

/// The number with six decimals.
fn toMicros(number: f64) f64 {
    return halfToEven(number * micros_per_second) / micros_per_second;
}

/// The nearest integer, and the even one of two that are as near.
pub fn halfToEven(number: f64) f64 {
    const is_half = @abs(number - @trunc(number)) == 0.5;
    return if (is_half) 2 * @round(number / 2) else @round(number);
}

fn integerOf(comptime Int: type, number: f64) Error!Int {
    const limit: f64 = @floatFromInt(@as(i128, std.math.maxInt(Int)) + 1);
    if (!(number >= -limit and number < limit)) return error.ValueOutOfRange; // NaN too.
    return @intFromFloat(number);
}

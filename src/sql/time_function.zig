//! The functions for dates, times and intervals, as PostgreSQL has them.
//!
//! A text in the statement counts as a TIMESTAMP, where PostgreSQL wants a CAST:
//! `date_part('year', '2024-05-15')`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const calendar = @import("calendar.zig");
const cast = @import("cast.zig");
const function_mod = @import("function.zig");
const number_format = @import("number_format.zig");
const time_format = @import("time_format.zig");
const time_scan = @import("time_scan.zig");
const Argument = function_mod.Argument;
const Entry = function_mod.Entry;
const Error = function_mod.Error;
const Function = function_mod.Function;
const Parts = calendar.Parts;
const Value = @import("executor.zig").Value;
const Numeric = Value.Numeric;

const micros_per_day = calendar.micros_per_day;

pub const functions = [_]Entry{
    .{ "age", ofTimes(&.{ .moment, .moment }, age) },
    .{ "date_part", ofTimes(&.{ .text, .time }, datePart) },
    .{ "date_trunc", ofTimes(&.{ .text, .time }, dateTrunc) },
    .{ "extract", ofTimes(&.{ .text, .time }, extract) },
    .{ "make_date", ofTimes(&.{ .integer, .integer, .integer }, makeDate) },
    .{ "make_time", ofTimes(&.{ .integer, .integer, .number }, makeTime) },
    .{ "make_timestamp", ofTimes(&.{
        .integer, .integer, .integer, .integer, .integer, .number,
    }, makeTimestamp) },
    .{ "to_char", Function{ .arguments = &.{ .shown, .text }, .required = 2, .call = toChar } },
    .{ "to_date", ofTimes(&.{ .text, .text }, toDate) },
    .{ "to_number", ofTimes(&.{ .text, .text }, toNumber) },
    .{ "to_timestamp", Function{
        .arguments = &.{ .any, .text },
        .required = 1,
        .call = toTimestamp,
    } },
};

/// A function that needs no memory, and all of its arguments.
fn ofTimes(
    comptime arguments: []const Argument,
    comptime function: fn ([]const Value) Error!Value,
) Function {
    const Wrapper = struct {
        fn call(_: Allocator, values: []const Value) Error!Value {
            return function(values);
        }
    };
    return .{ .arguments = arguments, .required = arguments.len, .call = Wrapper.call };
}

/// The microseconds of a DATE, a TIMESTAMP or a TIMESTAMPTZ.
pub fn timestampOf(value: Value) Error!i64 {
    return switch (value) {
        .date => |days| try cast.midnight(days),
        .timestamp, .timestamptz => |micros| micros,
        else => unreachable,
    };
}

/// A TIME counts as an interval, as in PostgreSQL.
pub fn intervalOf(value: Value) ?Value.Interval {
    return switch (value) {
        .time => |micros| .{ .months = 0, .days = 0, .micros = micros },
        .interval => |interval| interval,
        else => null,
    };
}

// ── Fields ──────────────────────────

const Field = enum {
    microseconds,
    milliseconds,
    second,
    minute,
    hour,
    day,
    week,
    month,
    quarter,
    year,
    decade,
    century,
    millennium,
    /// The day of the week from 0, Sunday, or from 1, Monday.
    dow,
    isodow,
    doy,
    isoyear,
    julian,
    epoch,
    /// How far the time zone is ahead of UTC, in seconds, and the hours and minutes of that.
    timezone,
    timezone_hour,
    timezone_minute,

    const names = std.StaticStringMap(Field).initComptime(.{
        .{ "microsecond", .microseconds },        .{ "microseconds", .microseconds },
        .{ "us", .microseconds },                 .{ "usec", .microseconds },
        .{ "usecs", .microseconds },              .{ "millisecond", .milliseconds },
        .{ "milliseconds", .milliseconds },       .{ "ms", .milliseconds },
        .{ "msec", .milliseconds },               .{ "msecs", .milliseconds },
        .{ "s", .second },                        .{ "sec", .second },
        .{ "secs", .second },                     .{ "second", .second },
        .{ "seconds", .second },                  .{ "m", .minute },
        .{ "min", .minute },                      .{ "mins", .minute },
        .{ "minute", .minute },                   .{ "minutes", .minute },
        .{ "h", .hour },                          .{ "hr", .hour },
        .{ "hrs", .hour },                        .{ "hour", .hour },
        .{ "hours", .hour },                      .{ "d", .day },
        .{ "day", .day },                         .{ "days", .day },
        .{ "w", .week },                          .{ "week", .week },
        .{ "weeks", .week },                      .{ "mon", .month },
        .{ "mons", .month },                      .{ "month", .month },
        .{ "months", .month },                    .{ "qtr", .quarter },
        .{ "quarter", .quarter },                 .{ "y", .year },
        .{ "yr", .year },                         .{ "yrs", .year },
        .{ "year", .year },                       .{ "years", .year },
        .{ "decade", .decade },                   .{ "decades", .decade },
        .{ "century", .century },                 .{ "centuries", .century },
        .{ "millennium", .millennium },           .{ "millennia", .millennium },
        .{ "dow", .dow },                         .{ "isodow", .isodow },
        .{ "doy", .doy },                         .{ "isoyear", .isoyear },
        .{ "julian", .julian },                   .{ "epoch", .epoch },
        .{ "timezone", .timezone },               .{ "timezone_hour", .timezone_hour },
        .{ "timezone_minute", .timezone_minute },
    });

    fn of(value: Value) Error!Field {
        var buffer: [16]u8 = undefined;
        if (value.text.len > buffer.len) return error.InvalidArgument;
        const name = std.ascii.lowerString(&buffer, value.text);
        return names.get(name) orelse error.InvalidArgument;
    }
};

fn datePart(values: []const Value) Error!Value {
    const field: Field = try .of(values[0]);
    return .{ .real = cast.realOfNumeric(try partOf(values[1], field)) };
}

fn extract(values: []const Value) Error!Value {
    const field: Field = try .of(values[0]);
    if (values[1] == .date) switch (field) {
        // A date has no time, and PostgreSQL does not take it for midnight here.
        .microseconds, .milliseconds, .second, .minute, .hour => return error.InvalidArgument,
        .epoch => return .{ .numeric = whole(@as(i64, values[1].date) * 86_400) },
        .julian => return .{ .numeric = whole(calendar.julianDay(values[1].date)) },
        else => {},
    };
    return .{ .numeric = try partOf(values[1], field) };
}

fn partOf(value: Value, field: Field) Error!Numeric {
    return switch (value) {
        .timestamptz => |micros| switch (field) {
            .timezone, .timezone_hour, .timezone_minute => whole(0), // All sessions are in UTC.
            else => partOfTimestamp(micros, field),
        },
        .date, .timestamp => partOfTimestamp(try timestampOf(value), field),
        .time => |micros| switch (field) {
            .microseconds, .milliseconds, .second, .minute, .hour, .epoch => partOfInterval(
                .{ .months = 0, .days = 0, .micros = micros },
                field,
            ),
            else => error.InvalidArgument,
        },
        .interval => |interval| partOfInterval(interval, field),
        else => unreachable,
    };
}

fn whole(number: i64) Numeric {
    return .{ .value = number, .scale = 0 };
}

fn partOfTimestamp(timestamp: i64, field: Field) Error!Numeric {
    const parts: Parts = .ofTimestamp(timestamp);
    const days = cast.daysOf(timestamp);
    // There is no year 0. The one before 1 is -1.
    const year = if (parts.year > 0) parts.year else parts.year - 1;
    return switch (field) {
        .microseconds, .milliseconds, .second => secondOf(parts, field),
        .minute => whole(parts.minute),
        .hour => whole(parts.hour),
        .day => whole(parts.day),
        .week => whole(calendar.IsoWeek.of(days).week),
        .month => whole(parts.month),
        .quarter => whole(@divTrunc(parts.month - 1, 3) + 1),
        .year => whole(year),
        .decade => whole(@divFloor(parts.year, 10)),
        .century => whole(periodOf(parts.year, 100)),
        .millennium => whole(periodOf(parts.year, 1000)),
        .dow => whole(calendar.weekday(days)),
        .isodow => whole(calendar.isoWeekday(days)),
        .doy => whole(calendar.dayOfYear(days)),
        .isoyear => {
            const iso_year = calendar.IsoWeek.of(days).year;
            return whole(if (iso_year > 0) iso_year else iso_year - 1);
        },
        .julian => cast.numericOfReal(@as(f64, @floatFromInt(calendar.julianDay(days))) +
            @as(f64, @floatFromInt(parts.time())) / micros_per_day),
        .epoch => .{ .value = timestamp, .scale = 6 },
        .timezone, .timezone_hour, .timezone_minute => error.InvalidArgument,
    };
}

fn partOfInterval(interval: Value.Interval, field: Field) Error!Numeric {
    const parts: Parts = .ofInterval(interval);
    return switch (field) {
        .microseconds, .milliseconds, .second => secondOf(parts, field),
        .minute => whole(parts.minute),
        .hour => whole(parts.hour),
        .day => whole(parts.day),
        .month => whole(parts.month),
        .quarter => whole(@divTrunc(parts.month, 3) + 1),
        .year => whole(parts.year),
        .decade => whole(@divTrunc(parts.year, 10)),
        .century => whole(@divTrunc(parts.year, 100)),
        .millennium => whole(@divTrunc(parts.year, 1000)),
        .epoch => {
            // A year has 365.25 days here, and a month 30.
            const days = @as(i128, parts.month) * 30 + parts.day;
            const seconds = @as(i128, parts.year) * 31_557_600 + days * 86_400;
            const micros = seconds * calendar.micros_per_second + interval.micros;
            return .{ .value = micros, .scale = 6 };
        },
        .week, .dow, .isodow, .doy, .isoyear, .julian => error.InvalidArgument,
        .timezone, .timezone_hour, .timezone_minute => error.InvalidArgument,
    };
}

/// The seconds with their fraction, in one of three units.
fn secondOf(parts: Parts, field: Field) Numeric {
    const micros = parts.second * calendar.micros_per_second + parts.micro;
    return .{ .value = micros, .scale = switch (field) {
        .microseconds => 0,
        .milliseconds => 3,
        .second => 6,
        else => unreachable,
    } };
}

/// The number of a century or a millennium, which begins with the year 1 or 1001 and not with 0.
fn periodOf(year: i64, length: i64) i64 {
    const period = @divFloor(year - 1, length) + 1;
    return if (period > 0) period else period - 1;
}

fn dateTrunc(values: []const Value) Error!Value {
    const field: Field = try .of(values[0]);
    if (intervalOf(values[1])) |interval| {
        var parts: Parts = .ofInterval(interval);
        switch (field) {
            .decade => parts.year -= @rem(parts.year, 10),
            .century => parts.year -= @rem(parts.year, 100),
            .millennium => parts.year -= @rem(parts.year, 1000),
            .quarter => parts.month -= @rem(parts.month, 3),
            .week => return error.InvalidArgument,
            else => {},
        }
        try cutOff(&parts, field, 0);
        return .{ .interval = parts.toInterval() };
    }
    const start = try startOf(field, try timestampOf(values[1]));
    // A DATE becomes a TIMESTAMPTZ here, as in PostgreSQL.
    return if (values[1] == .timestamp) .{ .timestamp = start } else .{ .timestamptz = start };
}

/// The first moment of the hour, the week, or another period that has the timestamp.
fn startOf(field: Field, timestamp: i64) Error!i64 {
    if (field == .week) {
        const days = cast.daysOf(timestamp);
        const monday = days - calendar.isoWeekday(days) + 1;
        return monday * micros_per_day;
    }
    var parts: Parts = .ofTimestamp(timestamp);
    switch (field) {
        .decade => parts.year -= @mod(parts.year, 10),
        .century => parts.year -= @mod(parts.year - 1, 100),
        .millennium => parts.year -= @mod(parts.year - 1, 1000),
        .quarter => parts.month -= @mod(parts.month - 1, 3),
        else => {},
    }
    try cutOff(&parts, field, 1);
    return parts.toTimestamp();
}

/// Set all parts that are smaller than the field to the first one that there is.
fn cutOff(parts: *Parts, field: Field, first: i64) Error!void {
    switch (field) {
        .microseconds => return,
        .milliseconds => {
            parts.micro -= @rem(parts.micro, 1000);
            return;
        },
        .second, .minute, .hour, .day, .month, .quarter => {},
        .year, .decade, .century, .millennium => parts.month = first,
        .week => unreachable,
        .dow, .isodow, .doy, .isoyear, .julian, .epoch => return error.InvalidArgument,
        .timezone, .timezone_hour, .timezone_minute => return error.InvalidArgument,
    }
    parts.micro = 0;
    const order = @backingInt(field);
    if (order > @backingInt(Field.second)) parts.second = 0;
    if (order > @backingInt(Field.minute)) parts.minute = 0;
    if (order > @backingInt(Field.hour)) parts.hour = 0;
    if (order > @backingInt(Field.day)) parts.day = first;
}

// ── Times from their parts ────────────────────

fn makeDate(values: []const Value) Error!Value {
    return .{ .date = try dateOf(values[0..3]) };
}

fn makeTime(values: []const Value) Error!Value {
    return .{ .time = try timeOf(values[0..3]) };
}

fn makeTimestamp(values: []const Value) Error!Value {
    const midnight = try cast.midnight(try dateOf(values[0..3]));
    const time = try timeOf(values[3..6]);
    return .{ .timestamp = std.math.add(i64, midnight, time) catch return error.ValueOutOfRange };
}

/// The year -1 is 1 BC, and there is no year 0.
fn dateOf(values: *const [3]Value) Error!i32 {
    const year = values[0].integer;
    if (year == 0) return error.ValueOutOfRange;
    const parts: Parts = .{
        .year = if (year > 0) year else year +| 1,
        .month = values[1].integer,
        .day = values[2].integer,
    };
    return parts.date();
}

/// Microseconds since midnight. 24:00 is the end of the day.
fn timeOf(values: *const [3]Value) Error!i64 {
    const hours = values[0].integer;
    const minutes = values[1].integer;
    const seconds = try cast.toReal(values[2]);
    if (hours < 0 or hours > 24 or minutes < 0 or minutes > 59) return error.ValueOutOfRange;
    if (!(seconds >= 0 and seconds <= 60)) return error.ValueOutOfRange; // NaN too.
    const micros = hours * calendar.micros_per_hour + minutes * calendar.micros_per_minute +
        @as(i64, @intFromFloat(halfToEven(seconds * calendar.micros_per_second)));
    return if (micros > micros_per_day) error.ValueOutOfRange else micros;
}

const halfToEven = @import("arithmetic.zig").halfToEven;

// ── Templates ────────────────────────

fn toChar(gpa: Allocator, values: []const Value) Error!Value {
    const template = values[1].text;
    return switch (values[0]) {
        .integer, .numeric, .real => number_format.format(gpa, values[0], template),
        else => time_format.format(gpa, values[0], template),
    };
}

fn toDate(values: []const Value) Error!Value {
    return .{ .date = try time_scan.dateOf(values[0].text, values[1].text) };
}

fn toNumber(values: []const Value) Error!Value {
    const number = try number_format.parse(values[0].text, values[1].text) orelse
        return .null_value;
    return .{ .numeric = number };
}

/// The time that is so many seconds after 1970, or a text that is read with a template.
fn toTimestamp(_: Allocator, values: []const Value) Error!Value {
    if (values.len == 2) {
        if (values[0] != .text) return error.TypeError;
        return .{ .timestamptz = try time_scan.timestampOf(values[0].text, values[1].text) };
    }
    const seconds = switch (values[0]) {
        .integer, .numeric, .real => try cast.toReal(values[0]),
        else => return error.TypeError,
    };
    // From the year 1 to the year 200000.
    if (!(seconds >= -62_135_596_800 and seconds < 6_249_223_225_600)) return error.ValueOutOfRange;
    return .{ .timestamptz = @intFromFloat(halfToEven(seconds * calendar.micros_per_second)) };
}

// ── The time between two times ──────────────────

/// `age(later, earlier)` in years, months and days, as people count them.
pub fn age(values: []const Value) Error!Value {
    const a = try timestampOf(values[0]);
    const b = try timestampOf(values[1]);
    if (a >= b) return .{ .interval = between(a, b) };
    const interval = between(b, a);
    return .{ .interval = .{
        .months = -interval.months,
        .days = -interval.days,
        .micros = -interval.micros,
    } };
}

/// Where days are missing, they come from a month. It is as long as the one of the earlier time.
fn between(later: i64, earlier: i64) Value.Interval {
    assert(later >= earlier);
    const a: Parts = .ofTimestamp(later);
    const b: Parts = .ofTimestamp(earlier);
    var months = (a.year - b.year) * 12 + a.month - b.month;
    var days = a.day - b.day;
    var micros = a.time() - b.time();
    if (micros < 0) {
        micros += micros_per_day;
        days -= 1;
    }
    // February can be too short for the days that are missing, so there can be a second month.
    while (days < 0) {
        days += cast.daysInMonth(@intCast(b.month), @intCast(b.year));
        months -= 1;
    }
    assert(months >= 0);
    return .{ .months = @intCast(months), .days = @intCast(days), .micros = micros };
}

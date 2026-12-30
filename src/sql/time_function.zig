//! The functions for dates, times and intervals, as PostgreSQL has them.
//!
//! A text in the statement counts as a TIMESTAMP, where PostgreSQL wants a CAST:
//! `date_part('year', '2024-05-15')`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const abbreviations = @import("time_zone_abbreviations.zig");
const arithmetic = @import("arithmetic.zig");
const calendar = @import("calendar.zig");
const cast = @import("cast.zig");
const cast_failure = @import("cast_failure.zig");
const function_mod = @import("function.zig");
const infinity = @import("infinity.zig");
const number_format = @import("number_format.zig");
const reason = @import("reason.zig");
const time_format = @import("time_format.zig");
const time_scan = @import("time_scan.zig");
const time_text = @import("time_text.zig");
const time_zone = @import("time_zone.zig");
const Argument = function_mod.Argument;
const Entry = function_mod.Entry;
const Error = function_mod.Error;
const Function = function_mod.Function;
const Parts = calendar.Parts;
const Value = @import("executor.zig").Value;
const numeric = @import("numeric.zig");
const Numeric = numeric.Numeric;
const Zone = time_zone.Zone;

const micros_per_day = calendar.micros_per_day;

pub const functions = [_]Entry{
    .{ "age", ofTimes(&.{ .moment, .moment }, age) },
    .{ "date_add", withZone(&.{ .moment, .interval, .text }, dateAdd) },
    .{ "date_bin", ofTimes(&.{ .interval, .moment, .moment }, dateBin) },
    .{ "date_part", ofTimes(&.{ .text, .time }, datePart) },
    .{ "date_subtract", withZone(&.{ .moment, .interval, .text }, dateSubtract) },
    .{ "date_trunc", withZone(&.{ .text, .time, .text }, dateTrunc) },
    .{ "extract", ofTimes(&.{ .text, .time }, extract) },
    // All dates and times have an end here.
    .{ "isfinite", ofTimes(&.{.time}, isFinite) },
    .{ "justify_days", ofTimes(&.{.interval}, justifyDays) },
    .{ "justify_hours", ofTimes(&.{.interval}, justifyHours) },
    .{ "justify_interval", ofTimes(&.{.interval}, justifyInterval) },
    .{ "make_date", ofTimes(&.{ .integer, .integer, .integer }, makeDate) },
    .{ "make_interval", withDefaults(&.{
        .integer, .integer, .integer, .integer, .integer, .integer, .number,
    }, makeInterval) },
    .{ "make_time", ofTimes(&.{ .integer, .integer, .number }, makeTime) },
    .{ "make_timestamp", ofTimes(&.{
        .integer, .integer, .integer, .integer, .integer, .number,
    }, makeTimestamp) },
    .{ "make_timestamptz", makingTimestamptz },
    // `(a, b) OVERLAPS (c, d)`
    .{ "overlaps", Function{
        .arguments = &.{ .time, .time, .time, .time },
        .required = 4,
        .takes_null = true,
        .call = overlaps,
    } },
    // `value AT TIME ZONE zone`
    .{ "timezone", ofTimes(&.{ .zone, .moment_in_zone }, atTimeZone) },
    .{ "to_char", Function{ .arguments = &.{ .shown, .text }, .required = 2, .call = toChar } },
    .{ "to_date", ofTimes(&.{ .text, .text }, toDate) },
    .{ "to_number", .{ .arguments = &.{ .text, .text }, .required = 2, .call = toNumber } },
    .{ "to_timestamp", Function{
        .arguments = &.{ .any, .text },
        .required = 1,
        .call = toTimestamp,
    } },
};

/// A function whose last argument is a time zone. Without it, that of the session counts.
fn withZone(
    comptime arguments: []const Argument,
    comptime function: fn ([]const Value, *const Zone) Error!Value,
) Function {
    const Wrapper = struct {
        fn call(values: []const Value) Error!Value {
            if (values.len < arguments.len) return function(values, &time_zone.session);
            const local_s = 0; // Only an abbreviation of some places has several offsets.
            const zone = try zoneOf(values[values.len - 1], local_s, .local);
            return function(values, &zone);
        }
    };
    var result = ofTimes(arguments, Wrapper.call);
    result.required = arguments.len - 1;
    return result;
}

/// A function that needs no memory. All arguments can be left out.
fn withDefaults(
    comptime arguments: []const Argument,
    comptime function: fn ([]const Value) Error!Value,
) Function {
    var result = ofTimes(arguments, function);
    result.required = 0;
    return result;
}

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

/// What clocks show at a DATE, a TIMESTAMP or a TIMESTAMPTZ, in the zone of the session.
pub fn timestampOf(value: Value) Error!i64 {
    return timestampIn(&time_zone.session, value);
}

fn timestampIn(zone: *const Zone, value: Value) Error!i64 {
    return switch (value) {
        .date => |days| try cast.midnight(days),
        .timestamp => |micros| micros,
        .timestamptz => |instant| try zone.localOf(instant),
        else => unreachable,
    };
}

/// The clock of the session at a time, whether the time says in which zone it is or not.
pub fn clockOf(value: Value) Error!time_zone.Clock {
    if (value == .timestamptz) {
        return time_zone.session.clockAt(@divFloor(value.timestamptz, calendar.micros_per_second));
    }
    const local = try timestampOf(value);
    return time_zone.session.clockOfLocal(@divFloor(local, calendar.micros_per_second));
}

/// The zone that an argument names: a text, or hours and minutes to the east. The name of a clock,
/// such as EST, is one of this time.
pub fn zoneOf(value: Value, time_s: i64, sight: abbreviations.Sight) Error!Zone {
    if (value == .interval) {
        const interval = value.interval;
        if (interval.months != 0 or interval.days != 0) return error.InvalidArgument;
        const seconds = @divTrunc(interval.micros, calendar.micros_per_second);
        if (@abs(seconds) > time_zone.offset_s_max) return error.InvalidArgument;
        return .ofOffset(@intCast(seconds));
    }
    if (abbreviations.clockOf(value.text, time_s, sight)) |clock| {
        return .fixed(clock.offset_s, clock.abbreviation.text());
    }
    return Zone.find(value.text) orelse unknownZone(value.text);
}

fn unknownZone(name: []const u8) Error {
    const text = "time zone \"{s}\" not recognized";
    return reason.give(error.UnknownTimeZone, "22023", text, .{name});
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
        .{ "timezone_minute", .timezone_minute }, .{ "timezone_h", .timezone_hour },
        .{ "timezone_m", .timezone_minute },
    });

    /// The one that a function is asked for, of a value.
    fn of(unit: []const u8, value: Value) Error!Field {
        var buffer: [16]u8 = undefined;
        if (unit.len > buffer.len) return refuse(unit, value, .unknown);
        const name = std.ascii.lowerString(&buffer, unit);
        return names.get(name) orelse refuse(unit, value, .unknown);
    }

    const Why = enum { unknown, missing };

    /// Tells the session that there is no such field, or none in values of the type.
    fn refuse(unit: []const u8, value: Value, why: Why) Error {
        var buffer: [63]u8 = undefined;
        const name = std.ascii.lowerString(&buffer, unit[0..@min(unit.len, buffer.len)]);
        const type_name: cast_failure.TypeName = .{ .target = .ofValue(value) };
        return switch (why) {
            .unknown => reason.give(error.InvalidArgument, "22023", //
                "unit \"{s}\" not recognized for type {f}", .{ name, type_name }),
            .missing => reason.give(error.InvalidArgument, "0A000", //
                "unit \"{s}\" not supported for type {f}", .{ name, type_name }),
        };
    }
};

fn datePart(values: []const Value) Error!Value {
    const unit = values[0].text;
    // As in PostgreSQL, a DATE is midnight here.
    const value: Value = if (values[1] == .date)
        .{ .timestamp = try cast.midnight(values[1].date) }
    else
        values[1];
    const field: Field = try .of(unit, value);
    if (infinity.isValue(value)) return partOfInfinity(value, field);
    const part = partOf(value, field) catch |err| switch (err) {
        error.InvalidArgument => return Field.refuse(unit, value, .missing),
        else => return err,
    };
    return .{ .real = numeric.toReal(part) };
}

fn extract(values: []const Value) Error!Value {
    const unit = values[0].text;
    const value = values[1];
    const field: Field = try .of(unit, value);
    if (value == .date) switch (field) {
        // A date has no time, and PostgreSQL does not take it for midnight here.
        .microseconds, .milliseconds, .second, .minute, .hour => {
            return Field.refuse(unit, value, .missing);
        },
        else => {},
    };
    if (infinity.isValue(value)) {
        const part = partOfInfinity(value, field);
        if (part == .null_value) return part;
        return .{ .numeric = if (part.real > 0) .infinity else .minus_infinity };
    }
    if (value == .date) switch (field) {
        .epoch => return .{ .numeric = whole(@as(i64, value.date) * 86_400) },
        .julian => return .{ .numeric = whole(calendar.julianDay(value.date)) },
        else => {},
    };
    return .{ .numeric = partOf(value, field) catch |err| switch (err) {
        error.InvalidArgument => return Field.refuse(unit, value, .missing),
        else => return err,
    } };
}

/// The years never end. What comes again and again, such as the month, is not known.
fn partOfInfinity(value: Value, field: Field) Value {
    const is_after = value.compare(.{ .timestamptz = 0 }) == .gt;
    return switch (field) {
        .epoch, .julian, .year, .isoyear, .decade, .century, .millennium => .{
            .real = if (is_after) std.math.inf(f64) else -std.math.inf(f64),
        },
        else => .null_value,
    };
}

fn partOf(value: Value, field: Field) Error!Numeric {
    return switch (value) {
        .timestamptz => |micros| switch (field) {
            .timezone => whole((try clockOf(value)).offset_s),
            .timezone_hour => whole(@divTrunc((try clockOf(value)).offset_s, 60 * 60)),
            .timezone_minute => whole(@rem(@divTrunc((try clockOf(value)).offset_s, 60), 60)),
            .epoch => partOfTimestamp(micros, .epoch),
            else => partOfTimestamp(try timestampOf(value), field),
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
    return .ofInteger(number);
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
        .julian => julianOf(@as(f64, @floatFromInt(calendar.julianDay(days))) +
            @as(f64, @floatFromInt(parts.time())) / micros_per_day),
        .epoch => .of(timestamp, 6),
        .timezone, .timezone_hour, .timezone_minute => error.InvalidArgument,
    };
}

/// The digits that a REAL has are few enough to be in the value itself.
fn julianOf(day: f64) Error!Numeric {
    var buffer: [256]u8 = undefined;
    var fixed: std.heap.FixedBufferAllocator = .init(&buffer);
    const number = try cast.numericOfReal(fixed.allocator(), day);
    assert(number.short() != null);
    return number;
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
            return .of(micros, 6);
        },
        .week, .dow, .isodow, .doy, .isoyear, .julian => error.InvalidArgument,
        .timezone, .timezone_hour, .timezone_minute => error.InvalidArgument,
    };
}

/// The seconds with their fraction, in one of three units.
fn secondOf(parts: Parts, field: Field) Numeric {
    const micros = parts.second * calendar.micros_per_second + parts.micro;
    return .of(micros, switch (field) {
        .microseconds => 0,
        .milliseconds => 3,
        .second => 6,
        else => unreachable,
    });
}

/// The number of a century or a millennium, which begins with the year 1 or 1001 and not with 0.
fn periodOf(year: i64, length: i64) i64 {
    const period = @divFloor(year - 1, length) + 1;
    return if (period > 0) period else period - 1;
}

fn dateTrunc(values: []const Value, zone: *const Zone) Error!Value {
    if (infinity.isValue(values[1])) return switch (values[1]) {
        .timestamp => if (values.len == 2) values[1] else error.TypeError,
        else => .{ .timestamptz = try cast.toInstant(values[1]) },
    };
    const unit = values[0].text;
    // What the message about a wrong unit names.
    const shown: Value = switch (values[1]) {
        .date => .{ .timestamptz = 0 },
        .time => |micros| .{ .interval = .{ .months = 0, .days = 0, .micros = micros } },
        else => values[1],
    };
    const field: Field = try .of(unit, shown);
    return truncated(field, values, zone) catch |err| switch (err) {
        error.InvalidArgument => switch (field) {
            .week => {
                const refused = Field.refuse(unit, shown, .missing);
                reason.explain("Months usually have fractional weeks.", .{});
                return refused;
            },
            .timezone, .timezone_hour, .timezone_minute => Field.refuse(unit, shown, .missing),
            else => Field.refuse(unit, shown, .unknown),
        },
        else => err,
    };
}

fn truncated(field: Field, values: []const Value, zone: *const Zone) Error!Value {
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
    if (values[1] == .timestamp) {
        const start = try startOf(field, values[1].timestamp);
        return if (values.len == 2) .{ .timestamp = start } else error.TypeError;
    }
    // A DATE becomes a TIMESTAMPTZ here, as in PostgreSQL.
    const instant = try cast.toInstant(values[1]);
    const local = try zone.localOf(instant);
    const start = try startOf(field, local);
    // An hour stays the one that it is when the clocks go back and show it twice.
    const keeps_clock = @backingInt(field) < @backingInt(Field.day);
    return .{ .timestamptz = if (keeps_clock)
        try cast.inRange(instant - (local - start))
    else
        try zone.instantOf(start) };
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
    return .{ .timestamp = try timestampOfParts(values[0..6]) };
}

fn timestampOfParts(values: *const [6]Value) Error!i64 {
    const date = try dateOf(values[0..3]);
    const time = try timeOf(values[3..6]);
    const midnight = cast.midnight(date) catch return timestampTooFar();
    return cast.inRange(std.math.add(i64, midnight, time) catch return timestampTooFar()) catch
        return timestampTooFar();
}

fn timestampTooFar() Error {
    return reason.give(error.ValueOutOfRange, "22008", "timestamp out of range", .{});
}

const makingTimestamptz: Function = making: {
    var result = ofTimes(&.{
        .integer, .integer, .integer, .integer, .integer, .number, .text,
    }, makeTimestamptz);
    result.required = 6;
    break :making result;
};

fn makeTimestamptz(values: []const Value) Error!Value {
    const local = try timestampOfParts(values[0..6]);
    if (values.len < 7) return .{ .timestamptz = try time_zone.session.instantOf(local) };
    const zone = try zoneOfClock(values[6].text, local);
    return .{ .timestamptz = try zone.instantOf(local) };
}

/// The zone of a clock that shows a time. `+2` is to the east here, as in the text of a time, and
/// not to the west as in `SET TIME ZONE '+2'`.
fn zoneOfClock(name: []const u8, local: i64) Error!Zone {
    if (name.len > 0 and std.ascii.isDigit(name[0])) {
        const text = "invalid input syntax for type numeric time zone: \"{s}\"";
        const refused = reason.give(error.UnknownTimeZone, "22023", text, .{name});
        reason.suggest("Numeric time zones must have \"-\" or \"+\" as first character.", .{});
        return refused;
    }
    if (time_text.offsetOf(name)) |offset_s| return .ofOffset(offset_s) else |err| {
        const text = "numeric time zone \"{s}\" out of range";
        if (err == error.ValueOutOfRange) return reason.give(err, "22023", text, .{name});
    }
    return zoneOf(.{ .text = name }, @divFloor(local, calendar.micros_per_second), .local);
}

/// Of years, months, weeks, days, hours, minutes and seconds.
fn makeInterval(values: []const Value) Error!Value {
    var numbers: [6]i64 = @splat(0);
    for (numbers[0..@min(values.len, 6)], values[0..@min(values.len, 6)]) |*number, value| {
        number.* = value.integer;
    }
    const seconds = if (values.len == 7) try cast.toReal(values[6]) else 0;
    const part = halfToEven(seconds * calendar.micros_per_second);
    if (!(@abs(part) < 0x1p63)) return intervalTooFar(); // NaN too.
    const minutes = @as(i128, numbers[4]) * 60 + numbers[5];
    const micros = minutes * calendar.micros_per_minute + @as(i64, @intFromFloat(part));
    const months = @as(i128, numbers[0]) * 12 + numbers[1];
    const days = @as(i128, numbers[2]) * 7 + numbers[3];
    return .{ .interval = .{
        .months = std.math.cast(i32, months) orelse return intervalTooFar(),
        .days = std.math.cast(i32, days) orelse return intervalTooFar(),
        .micros = std.math.cast(i64, micros) orelse return intervalTooFar(),
    } };
}

/// The year -1 is 1 BC, and there is no year 0.
fn dateOf(values: *const [3]Value) Error!i32 {
    const year = values[0].integer;
    const month = values[1].integer;
    const day = values[2].integer;
    const parts: Parts = .{ .year = if (year > 0) year else year +| 1, .month = month, .day = day };
    if (year != 0) if (parts.date()) |date| return date else |_| {};
    // There are too many digits only behind a sign, as in `2013-11--1`.
    const text = "date field value out of range: {d}-{s}{d}-{s}{d}";
    const zeros = [_][]const u8{
        if (month >= 0 and month < 10) "0" else "", if (day >= 0 and day < 10) "0" else "",
    };
    const given = .{ year, zeros[0], month, zeros[1], day };
    return reason.give(error.ValueOutOfRange, "22008", text, given);
}

/// Microseconds since midnight. 24:00 is the end of the day.
fn timeOf(values: *const [3]Value) Error!i64 {
    const hours = values[0].integer;
    const minutes = values[1].integer;
    const seconds = try cast.toReal(values[2]);
    const is_time = hours >= 0 and hours <= 24 and minutes >= 0 and minutes <= 59 and
        seconds >= 0 and seconds <= 60; // NaN is no time.
    if (is_time) {
        const micros = hours * calendar.micros_per_hour + minutes * calendar.micros_per_minute +
            @as(i64, @intFromFloat(halfToEven(seconds * calendar.micros_per_second)));
        if (micros <= micros_per_day) return micros;
    }
    const text = "time field value out of range: {d}:{s}{d}:{s}{d}";
    const zeros = [_][]const u8{
        if (minutes >= 0 and minutes < 10) "0" else "",
        if (seconds >= 0 and seconds < 10 and seconds == @trunc(seconds)) "0" else "",
    };
    const given = .{ hours, zeros[0], minutes, zeros[1], seconds };
    return reason.give(error.ValueOutOfRange, "22008", text, given);
}

const halfToEven = arithmetic.halfToEven;

// ── Intervals ──

/// 30 days for a month.
fn justifyDays(values: []const Value) Error!Value {
    var interval = values[0].interval;
    try carryDays(&interval);
    if (interval.months > 0 and interval.days < 0) {
        interval.days += 30;
        interval.months -= 1;
    } else if (interval.months < 0 and interval.days > 0) {
        interval.days -= 30;
        interval.months += 1;
    }
    return .{ .interval = interval };
}

/// 24 hours for a day.
fn justifyHours(values: []const Value) Error!Value {
    var interval = values[0].interval;
    try carryHours(&interval);
    matchHours(&interval);
    return .{ .interval = interval };
}

/// Both, so that all parts have the same sign.
fn justifyInterval(values: []const Value) Error!Value {
    var interval = values[0].interval;
    // With the same sign, the sum of the days could be too large before.
    if ((interval.days > 0) == (interval.micros > 0)) try carryDays(&interval);
    try carryHours(&interval);
    try carryDays(&interval);
    const micros = interval.micros;
    const is_below = interval.days < 0 or (interval.days == 0 and micros < 0);
    const is_above = interval.days > 0 or (interval.days == 0 and micros > 0);
    if (interval.months > 0 and is_below) {
        interval.days += 30;
        interval.months -= 1;
    } else if (interval.months < 0 and is_above) {
        interval.days -= 30;
        interval.months += 1;
    }
    matchHours(&interval);
    return .{ .interval = interval };
}

fn carryDays(interval: *Value.Interval) Error!void {
    const months = @divTrunc(interval.days, 30);
    interval.days -= months * 30;
    interval.months = std.math.add(i32, interval.months, months) catch
        return intervalTooFar();
}

fn carryHours(interval: *Value.Interval) Error!void {
    const days = @divTrunc(interval.micros, micros_per_day);
    interval.micros -= days * micros_per_day;
    const sum = days + interval.days;
    interval.days = std.math.cast(i32, sum) orelse return intervalTooFar();
}

/// Gives the hours the sign of the days.
fn matchHours(interval: *Value.Interval) void {
    if (interval.days > 0 and interval.micros < 0) {
        interval.micros += micros_per_day;
        interval.days -= 1;
    } else if (interval.days < 0 and interval.micros > 0) {
        interval.micros -= micros_per_day;
        interval.days += 1;
    }
}

fn isFinite(values: []const Value) Error!Value {
    return .{ .boolean = !infinity.isValue(values[0]) };
}

/// Whether two spans of time have a moment in common. A span has two ends in any order, or one and
/// how far away the other is. Its last moment does not belong to it, unless it is the only one.
fn overlaps(gpa: Allocator, values: []const Value) Error!Value {
    var moments: [4]Value = values[0..4].*;
    for ([_]usize{ 0, 2 }) |place| {
        if (values[place] == .interval) return error.TypeError;
        if (values[place + 1] != .interval) continue;
        const has_start = values[place] != .null_value;
        moments[place + 1] = if (has_start)
            try arithmetic.apply(gpa, .add, values[place], values[place + 1])
        else
            .null_value;
    }
    const kind: MomentKind = .common(&moments);
    const a: Span = try .init(kind, moments[0], moments[1]);
    const b: Span = try .init(kind, moments[2], moments[3]);
    // Without a first moment, nothing is known of a span.
    if (a.start == null or b.start == null) return .null_value;
    if (a.start.? == b.start.?) {
        return if (a.end == null or b.end == null) .null_value else .{ .boolean = true };
    }
    const first, const second = if (a.start.? < b.start.?) .{ a, b } else .{ b, a };
    const end = first.end orelse return .null_value;
    if (second.start.? < end) return .{ .boolean = true };
    return if (second.end == null) .null_value else .{ .boolean = false };
}

const Span = struct {
    /// Null if both are.
    start: ?i64,
    end: ?i64,

    fn init(kind: MomentKind, one: Value, other: Value) Error!Span {
        const a = try kind.momentOf(one) orelse
            return .{ .start = try kind.momentOf(other), .end = null };
        const b = try kind.momentOf(other) orelse return .{ .start = a, .end = null };
        return .{ .start = @min(a, b), .end = @max(a, b) };
    }
};

/// What values have to become so that they can be compared.
const MomentKind = enum {
    time_of_day,
    instant,
    /// What clocks show.
    local,

    fn common(values: []const Value) MomentKind {
        for (values) |value| if (value == .timestamptz) return .instant;
        for (values) |value| if (value == .time) return .time_of_day;
        return .local;
    }

    fn momentOf(self: MomentKind, value: Value) Error!?i64 {
        if (value == .null_value) return null;
        return switch (self) {
            .time_of_day => if (value == .time) value.time else error.TypeError,
            .instant => if (value == .time) error.TypeError else try cast.toInstant(value),
            .local => try timestampOf(value),
        };
    }
};

fn dateAdd(values: []const Value, zone: *const Zone) Error!Value {
    return .{ .timestamptz = try arithmetic.movedIn(
        zone,
        try cast.toInstant(values[0]),
        values[1].interval,
    ) };
}

fn dateSubtract(values: []const Value, zone: *const Zone) Error!Value {
    return .{ .timestamptz = try arithmetic.movedIn(
        zone,
        try cast.toInstant(values[0]),
        try arithmetic.negated(values[1].interval),
    ) };
}

/// A TIMESTAMPTZ as clocks in a zone show it, or the moment when they show a TIMESTAMP.
fn atTimeZone(values: []const Value) Error!Value {
    const second = calendar.micros_per_second;
    if (values[1] == .timestamp) {
        const local = values[1].timestamp;
        const zone = try zoneOf(values[0], @divFloor(local, second), .local);
        return .{ .timestamptz = try zone.instantOf(local) };
    }
    const instant = try cast.toInstant(values[1]);
    const zone = try zoneOf(values[0], @divFloor(instant, second), .utc);
    return .{ .timestamp = try zone.localOf(instant) };
}

/// `date_bin(width, time, origin)`: the begin of the part of time that has the time, where all
/// parts have the same width and one begins at the origin.
fn dateBin(values: []const Value) Error!Value {
    const width = values[0].interval;
    if (width.months != 0) {
        const text = "timestamps cannot be binned into intervals containing months or years";
        return reason.give(error.InvalidArgument, "0A000", text, .{});
    }
    const total = @as(i128, width.days) * micros_per_day + width.micros;
    const step = std.math.cast(i64, total) orelse return intervalTooFar();
    if (step <= 0) {
        return reason.give(error.InvalidArgument, "22008", "stride must be greater than zero", .{});
    }
    const has_zone = values[1] != .timestamp or values[2] == .timestamptz;
    const origin: i128 =
        if (has_zone) try cast.toInstant(values[2]) else try timestampOf(values[2]);
    const time = if (has_zone) try cast.toInstant(values[1]) else values[1].timestamp;
    if (infinity.isValue(values[1])) return values[1];
    if (infinity.isValue(values[2])) {
        return reason.give(error.ValueOutOfRange, "22008", "origin out of range", .{});
    }
    const distance = std.math.cast(i64, time - origin) orelse return intervalTooFar();
    const first = origin + @divFloor(@as(i128, distance), step) * step;
    const start = cast.inRange(std.math.cast(i64, first) orelse return timestampTooFar()) catch
        return timestampTooFar();
    return if (has_zone) .{ .timestamptz = start } else .{ .timestamp = start };
}

fn intervalTooFar() Error {
    return reason.give(error.ValueOutOfRange, "22008", "interval out of range", .{});
}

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

fn toNumber(gpa: Allocator, values: []const Value) Error!Value {
    const number = try number_format.parse(gpa, values[0].text, values[1].text) orelse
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
    if (std.math.isInf(seconds)) {
        return .{ .timestamptz = if (seconds > 0) std.math.maxInt(i64) else std.math.minInt(i64) };
    }
    if (std.math.isNan(seconds)) {
        return reason.give(error.ValueOutOfRange, "22008", "timestamp cannot be NaN", .{});
    }
    const micros = halfToEven(seconds * calendar.micros_per_second);
    const past_end: f64 = -@as(f64, @floatFromInt(std.math.minInt(i64)));
    if (@abs(micros) < past_end) {
        const near: i64 = @intFromFloat(micros);
        if (cast.inRange(near)) |instant| return .{ .timestamptz = instant } else |_| {}
    }
    const text = "timestamp out of range: \"{d}\"";
    return reason.give(error.ValueOutOfRange, "22008", text, .{seconds});
}

// ── The time between two times ──────────────────

/// `age(later, earlier)` in years, months and days, as people count them.
pub fn age(values: []const Value) Error!Value {
    const a = try timestampOf(values[0]);
    const b = try timestampOf(values[1]);
    if (a == b) return .{ .interval = .{ .months = 0, .days = 0, .micros = 0 } };
    if (infinity.is(a) or infinity.is(b)) {
        return reason.give(error.ValueOutOfRange, "22008", "interval out of range", .{});
    }
    if (a > b) return .{ .interval = between(a, b) };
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

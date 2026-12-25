//! The parts of times and intervals, and the numbers that a calendar gives a day.

const std = @import("std");
const assert = std.debug.assert;

const cast = @import("cast.zig");
const Interval = @import("executor.zig").Value.Interval;

pub const micros_per_second = 1_000_000;
pub const micros_per_minute = 60 * micros_per_second;
pub const micros_per_hour = 60 * micros_per_minute;
pub const micros_per_day = 24 * micros_per_hour;

pub const Error = error{ValueOutOfRange};

/// The last year that a date can be read back from. Its microseconds fit into an i64.
const year_max = 200_000;

pub const Parts = struct {
    year: i64 = 0,
    /// From 1 for a date, and from 0 for an interval.
    month: i64 = 0,
    day: i64 = 0,
    hour: i64 = 0,
    minute: i64 = 0,
    second: i64 = 0,
    micro: i64 = 0,

    pub fn ofTimestamp(timestamp: i64) Parts {
        const day_parts = cast.daysToDate(cast.daysOf(timestamp));
        var parts: Parts = .ofTime(@mod(timestamp, micros_per_day));
        parts.year = day_parts.year;
        parts.month = day_parts.month;
        parts.day = day_parts.day;
        return parts;
    }

    /// Without years, months and days. All parts have the sign of the time.
    pub fn ofTime(micros: i64) Parts {
        return .{
            .hour = @divTrunc(micros, micros_per_hour),
            .minute = @rem(@divTrunc(micros, micros_per_minute), 60),
            .second = @rem(@divTrunc(micros, micros_per_second), 60),
            .micro = @rem(micros, micros_per_second),
        };
    }

    pub fn ofInterval(interval: Interval) Parts {
        var parts: Parts = .ofTime(interval.micros);
        parts.year = @divTrunc(interval.months, 12);
        parts.month = @rem(interval.months, 12);
        parts.day = interval.days;
        return parts;
    }

    pub fn time(self: Parts) i64 {
        return self.hour * micros_per_hour + self.minute * micros_per_minute +
            self.second * micros_per_second + self.micro;
    }

    pub fn toInterval(self: Parts) Interval {
        return .{
            .months = @intCast(self.year * 12 + self.month),
            .days = @intCast(self.day),
            .micros = self.time(),
        };
    }

    /// Days since 1970-01-01. The parts have to be those of a day after the year 0.
    pub fn date(self: Parts) Error!i32 {
        if (self.year < 1 or self.year > year_max) return error.ValueOutOfRange;
        if (self.month < 1 or self.month > 12) return error.ValueOutOfRange;
        const year: i32 = @intCast(self.year);
        const month: u8 = @intCast(self.month);
        if (self.day < 1 or self.day > cast.daysInMonth(month, year)) return error.ValueOutOfRange;
        return cast.dateToDays(year, month, @intCast(self.day));
    }

    pub fn toTimestamp(self: Parts) Error!i64 {
        const midnight = @as(i64, try self.date()) * micros_per_day;
        return midnight + self.time();
    }
};

/// 0 is Sunday.
pub fn weekday(days: i32) i64 {
    return @mod(@as(i64, days) + 4, 7);
}

/// 1 is Monday, and 7 is Sunday.
pub fn isoWeekday(days: i32) i64 {
    return @mod(@as(i64, days) + 3, 7) + 1;
}

/// The number of the day in its year, from 1.
pub fn dayOfYear(days: i32) i64 {
    return @as(i64, days) - cast.dateToDays(cast.daysToDate(days).year, 1, 1) + 1;
}

/// The days since the beginning of 4714 BC.
pub fn julianDay(days: i32) i64 {
    return @as(i64, days) + 2_440_588;
}

/// A week belongs to the year that has its Thursday.
pub const IsoWeek = struct {
    year: i64,
    week: i64,

    pub fn of(days: i32) IsoWeek {
        const thursday: i32 = @intCast(days - isoWeekday(days) + 4);
        return .{
            .year = cast.daysToDate(thursday).year,
            .week = @divFloor(dayOfYear(thursday) - 1, 7) + 1,
        };
    }

    /// The Monday of the first week of a year.
    pub fn firstDay(year: i32) i32 {
        const january_4 = cast.dateToDays(year, 1, 4);
        return @intCast(january_4 - isoWeekday(january_4) + 1);
    }
};

/// The day in the year of weeks, from 1.
pub fn isoDayOfYear(days: i32) i64 {
    return @as(i64, days) - IsoWeek.firstDay(@intCast(IsoWeek.of(days).year)) + 1;
}

test "weeks at the ends of years" {
    const cases = [_]struct { i32, u8, u8, i64, i64, i64 }{
        // Year, month, day; year, week and day of the week.
        .{ 2021, 1, 3, 2020, 53, 7 },
        .{ 2021, 1, 4, 2021, 1, 1 },
        .{ 2020, 12, 31, 2020, 53, 4 },
        .{ 2018, 12, 31, 2019, 1, 1 },
        .{ 2016, 1, 1, 2015, 53, 5 },
        .{ 1970, 1, 1, 1970, 1, 4 },
    };
    for (cases) |case| {
        const days = cast.dateToDays(case[0], case[1], case[2]);
        const week: IsoWeek = .of(days);
        try std.testing.expectEqual(case[3], week.year);
        try std.testing.expectEqual(case[4], week.week);
        try std.testing.expectEqual(case[5], isoWeekday(days));
        try std.testing.expect(IsoWeek.firstDay(@intCast(week.year)) <= days);
    }
}

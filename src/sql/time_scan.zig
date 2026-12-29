//! `to_date` and `to_timestamp`: read a time that is written as a template says.
//!
//! The rules are those of PostgreSQL. Two things are errors here that it takes: a template without
//! a year, where it finds a day of the year 1 BC, and years before the year 1.

const std = @import("std");

const calendar = @import("calendar.zig");
const cast = @import("cast.zig");
const reason = @import("reason.zig");
const time_format = @import("time_format.zig");
const time_template = @import("time_template.zig");
const time_zone = @import("time_zone.zig");
const Error = @import("function.zig").Error;
const Field = time_template.Field;
const Parts = calendar.Parts;
const Template = time_template.Template;
const Token = time_template.Token;

/// Microseconds since 1970-01-01 in UTC.
pub fn timestampOf(text: []const u8, template: []const u8) Error!i64 {
    const found = try scan(text, template, .what_is_there);
    const parts = try found.toParts();
    const local = try parts.toTimestamp();
    if (found.zone_sign == 0) return time_zone.instantOf(local);
    return cast.inRange(std.math.sub(i64, local, found.zoneMicros()) catch
        return error.ValueOutOfRange);
}

pub fn dateOf(text: []const u8, template: []const u8) Error!i32 {
    const found = try scan(text, template, .what_is_there);
    const parts = try found.toParts();
    return parts.date();
}

pub const Reading = struct {
    parts: Parts,
    has_date: bool = false,
    has_time: bool = false,
    /// Seconds ahead of UTC.
    offset_s: ?i32 = null,
};

/// Reads a text that has all that the template has and nothing more, as JSONPATH wants it.
pub fn readAll(text: []const u8, template_text: []const u8) Error!Reading {
    var reading: Reading = .{ .parts = .{} };
    var template: Template = .{ .text = template_text };
    while (try template.next()) |token| {
        if (token != .field) continue;
        switch (token.field.pattern) {
            .zone_hours, .zone_minutes => reading.offset_s = 0,
            .fx => {},
            .half_day, .half_day_points, .hh24, .hh12, .mi, .ss, .ssss, .ms, .us => {
                reading.has_time = true;
            },
            .ff1, .ff2, .ff3, .ff4, .ff5, .ff6 => reading.has_time = true,
            else => reading.has_date = true,
        }
    }
    var found = try scan(text, template_text, .all);
    if (!reading.has_date) found.year = 1;
    reading.parts = try found.toParts();
    if (reading.offset_s != null) {
        reading.offset_s = @intCast(@divTrunc(found.zoneMicros(), calendar.micros_per_second));
    }
    return reading;
}

/// What the text has for the patterns. 0 stands for a pattern that is not there, as in PostgreSQL.
const Found = struct {
    calendar_kind: enum { any, gregorian, iso_week } = .any,
    /// Whether the hour is one of 12.
    has_half_days: bool = false,
    is_afternoon: bool = false,
    hour: i64 = 0,
    minute: i64 = 0,
    second: i64 = 0,
    second_of_day: i64 = 0,
    millisecond: i64 = 0,
    microsecond: i64 = 0,
    century: i64 = 0,
    year: i64 = 0,
    /// How many digits the pattern for the year has.
    year_length: u8 = 0,
    month: i64 = 0,
    week: i64 = 0,
    week_of_month: i64 = 0,
    day: i64 = 0,
    day_of_year: i64 = 0,
    /// From 1. The first day is Sunday, or Monday with the weeks of ISO 8601. The date depends on
    /// it only with these.
    day_of_week: i64 = 0,
    julian_day: i64 = 0,
    zone_sign: i64 = 0,
    zone_hours: i64 = 0,
    zone_minutes: i64 = 0,

    fn zoneMicros(self: *const Found) i64 {
        const minutes = self.zone_hours * 60 + self.zone_minutes;
        return self.zone_sign * minutes * calendar.micros_per_minute;
    }

    fn toParts(self: *const Found) Error!Parts {
        var parts: Parts = try self.dateParts();
        const seconds = self.second_of_day;
        parts.hour = if (self.hour != 0) self.hour else @divTrunc(seconds, 3600);
        parts.minute = if (self.minute != 0) self.minute else @divTrunc(@rem(seconds, 3600), 60);
        parts.second = if (self.second != 0) self.second else @rem(seconds, 60);
        parts.micro = self.millisecond * 1000 + self.microsecond;
        if (self.has_half_days) {
            if (parts.hour < 1 or parts.hour > 12) return error.ValueOutOfRange;
            parts.hour = @rem(parts.hour, 12) + @as(i64, if (self.is_afternoon) 12 else 0);
        }
        const is_in_range = isWithin(parts.hour, 24) and isWithin(parts.minute, 60) and
            isWithin(parts.second, 60) and isWithin(parts.micro, calendar.micros_per_second) and
            isWithin(self.zone_hours, 16) and isWithin(self.zone_minutes, 60);
        return if (is_in_range) parts else error.ValueOutOfRange;
    }

    fn isWithin(number: i64, end: i64) bool {
        return number >= 0 and number < end;
    }

    fn dateParts(self: *const Found) Error!Parts {
        if (self.julian_day != 0) {
            const days = std.math.cast(i32, self.julian_day - calendar.julianDay(0)) orelse
                return error.ValueOutOfRange;
            return self.withMonthAndDay(partsOfDay(days));
        }
        var parts: Parts = .{ .year = self.fullYear(), .month = 1, .day = 1 };
        if (parts.year < 1 or parts.year > cast.year_last) return error.ValueOutOfRange;
        const year: i32 = @intCast(parts.year);
        if (self.calendar_kind == .iso_week) {
            if (self.week != 0) {
                const day = if (self.day_of_week != 0) self.day_of_week else 1;
                const first = calendar.IsoWeek.firstDay(year);
                return partsOfDay(@intCast(first + (self.week - 1) * 7 + day - 1));
            }
            if (self.day_of_year == 0) return parts;
            return partsOfDay(@intCast(calendar.IsoWeek.firstDay(year) + self.day_of_year - 1));
        }
        parts = self.withMonthAndDay(parts);
        const day_of_year = if (self.week != 0) (self.week - 1) * 7 + 1 else self.day_of_year;
        if (day_of_year == 0 or (parts.month > 1 and parts.day > 1)) return parts;
        if (day_of_year < 1 or day_of_year > 366) return error.ValueOutOfRange;
        const found = partsOfDay(@intCast(cast.dateToDays(year, 1, 1) + day_of_year - 1));
        if (found.year != parts.year) return error.ValueOutOfRange;
        if (parts.month <= 1) parts.month = found.month;
        if (parts.day <= 1) parts.day = found.day;
        return parts;
    }

    fn withMonthAndDay(self: *const Found, date: Parts) Parts {
        var parts = date;
        if (self.week_of_month != 0) parts.day = (self.week_of_month - 1) * 7 + 1;
        if (self.day != 0 and self.week_of_month == 0) parts.day = self.day;
        if (self.month != 0) parts.month = self.month;
        return parts;
    }

    fn fullYear(self: *const Found) i64 {
        const century = self.century;
        if (self.year == 0) return if (century > 0) (century - 1) * 100 + 1 else 0;
        if (century == 0 or self.year_length > 2) return self.year;
        // The century 20 ends with the year 2000.
        const year_of_century = @rem(self.year, 100);
        if (year_of_century == 0) return century * 100;
        return (century - 1) * 100 + year_of_century;
    }
};

/// Give a pattern its value. Two patterns can ask for the same, but the text has to agree.
fn set(slot: *i64, value: i64) Error!void {
    if (slot.* != 0 and slot.* != value) return error.InvalidValue;
    slot.* = value;
}

fn partsOfDay(days: i32) Parts {
    const date = cast.daysToDate(days);
    return .{ .year = date.year, .month = date.month, .day = date.day };
}

const Wanted = enum { what_is_there, all };

fn scan(text: []const u8, template_text: []const u8, wanted: Wanted) Error!Found {
    var found: Found = .{};
    var template: Template = .{ .text = template_text };
    var scanner: Scanner = .{ .text = text };
    var is_first = true;
    while (try template.next()) |token| {
        if (scanner.isAtEnd()) {
            if (wanted == .what_is_there) return found;
            const format = "input string is too short for datetime format";
            return reason.give(error.InvalidValue, "22007", format, .{});
        }
        const is_fx = token == .field and token.field.pattern == .fx;
        // Without FX, blanks before a field do not count.
        if (!scanner.is_exact and !is_fx and (token == .field or is_first)) {
            scanner.skipped += scanner.skipBlanks();
        }
        is_first = false;
        switch (token) {
            .space, .separator => |separator| {
                if (wanted == .all and token == .separator) try scanner.expect(separator);
                scanner.passSeparator();
            },
            .character => if (!scanner.is_exact and scanner.skipped > 0) {
                scanner.skipped -= 1;
            } else scanner.passCharacter(),
            .field => |field| {
                if (is_fx) scanner.is_exact = true;
                const is_alone = field.ordinal != null or !try startsWithDigit(template);
                scanner.takes_all = !field.has_fill or is_alone;
                if (!is_fx) try readField(&found, &scanner, field);
                if (scanner.is_exact) continue;
                scanner.skipped = scanner.skipBlanks();
            },
        }
    }
    _ = scanner.skipBlanks();
    if (wanted == .all and !scanner.isAtEnd()) {
        const format = "trailing characters remain in input string after datetime format";
        return reason.give(error.InvalidValue, "22007", format, .{});
    }
    return found;
}

/// Whether the text for the rest of the template begins with a digit.
fn startsWithDigit(rest: Template) Error!bool {
    var template = rest;
    const token = try template.next() orelse return false;
    return switch (token) {
        .field => |field| field.pattern.isNumber(),
        .space, .separator, .character => |text| std.ascii.isDigit(text[0]),
    };
}

const Scanner = struct {
    text: []const u8,
    at: usize = 0,
    /// `FX`: blanks and separators are as in the template.
    is_exact: bool = false,
    /// How many blanks there have been that the template does not have.
    skipped: i64 = 0,
    /// Whether a number has all digits that follow, and not just as many as its pattern.
    takes_all: bool = false,

    fn isAtEnd(self: *const Scanner) bool {
        return self.at == self.text.len;
    }

    fn skipBlanks(self: *Scanner) i64 {
        const start = self.at;
        while (!self.isAtEnd() and std.ascii.isWhitespace(self.text[self.at])) self.at += 1;
        return @intCast(self.at - start);
    }

    fn passCharacter(self: *Scanner) void {
        if (self.isAtEnd()) return;
        const length = std.unicode.utf8ByteSequenceLength(self.text[self.at]) catch 1;
        self.at = @min(self.at + length, self.text.len);
    }

    fn passSeparator(self: *Scanner) void {
        if (self.is_exact) return self.passCharacter();
        const character = self.text[self.at];
        const is_separator = std.ascii.isWhitespace(character) or
            (std.ascii.isPrint(character) and !std.ascii.isAlphanumeric(character));
        if (is_separator) self.at += 1 else self.skipped -= 1;
    }

    fn expect(self: *const Scanner, separator: []const u8) Error!void {
        if (std.mem.startsWith(u8, self.text[self.at..], separator)) return;
        const format = "unmatched format separator \"{s}\"";
        return reason.give(error.InvalidValue, "22007", format, .{separator});
    }

    const Number = struct {
        value: i64,
        /// How many characters it has.
        length: usize,
    };

    fn readNumber(self: *Scanner, length: usize) Error!Number {
        _ = self.skipBlanks();
        const rest = self.text[self.at..];
        if (!self.takes_all and rest.len < length) return error.InvalidValue;
        const characters = if (self.takes_all) rest else rest[0..length];
        const has_sign = characters.len > 0 and (characters[0] == '-' or characters[0] == '+');
        const start = @intFromBool(has_sign);
        var end: usize = start;
        while (end < characters.len and std.ascii.isDigit(characters[end])) end += 1;
        if (end == start or (!self.takes_all and end < length)) return error.InvalidValue;
        self.at += end;
        // PostgreSQL has these numbers in 32 bits.
        const value = std.fmt.parseInt(i32, characters[0..end], 10) catch
            return error.ValueOutOfRange;
        return .{ .value = value, .length = end };
    }

    /// The index of the name that is next. Capitals and small letters are the same.
    fn readName(self: *Scanner, names: []const []const u8, length_max: usize) Error!usize {
        const rest = self.text[self.at..];
        for (names, 0..) |full_name, i| {
            const name = full_name[0..@min(full_name.len, length_max)];
            if (!std.ascii.startsWithIgnoreCase(rest, name)) continue;
            self.at += name.len;
            return i;
        }
        return error.InvalidValue;
    }
};

fn readField(found: *Found, scanner: *Scanner, field: Field) Error!void {
    try setCalendar(found, field.pattern);
    switch (field.pattern) {
        .half_day, .half_day_points => {
            const names: []const []const u8 = if (field.pattern == .half_day)
                &.{ "AM", "PM" }
            else
                &.{ "A.M.", "P.M." };
            found.is_afternoon = try scanner.readName(names, 4) == 1;
            found.has_half_days = true;
        },
        .era => if (try scanner.readName(&.{ "AD", "BC" }, 2) == 1) return error.ValueOutOfRange,
        .era_points => {
            const era = try scanner.readName(&.{ "A.D.", "B.C." }, 4);
            if (era == 1) return error.ValueOutOfRange;
        },
        .month_name, .month_name_short => {
            const length_max: usize = if (field.pattern == .month_name) 9 else 3;
            const month = try scanner.readName(&time_format.month_names, length_max);
            try set(&found.month, @intCast(month + 1));
        },
        .day_name, .day_name_short => {
            const length_max: usize = if (field.pattern == .day_name) 9 else 3;
            const day = try scanner.readName(&time_format.day_names, length_max);
            try set(&found.day_of_week, @intCast(day + 1));
        },
        .roman_month => try set(&found.month, try readRomanMonth(scanner)),
        .zone_hours => try readZoneHours(found, scanner),
        .zone_minutes => {
            if (found.zone_sign == 0) found.zone_sign = 1;
            try set(&found.zone_minutes, (try scanner.readNumber(2)).value);
        },
        .zone_name, .zone_offset => return error.InvalidArgument,
        .fx => unreachable,
        .y_yyy => try readYearWithComma(found, scanner),
        else => try readNumberField(found, scanner, field),
    }
    if (field.pattern.isNumber() and field.ordinal != null) {
        scanner.passCharacter();
        scanner.passCharacter();
    }
}

/// A date has either the weeks of ISO 8601 or months.
fn setCalendar(found: *Found, pattern: time_template.Pattern) Error!void {
    const kind: @FieldType(Found, "calendar_kind") = switch (pattern) {
        .iddd, .id, .iw, .iyyy, .iyy, .iy, .i => .iso_week,
        .month_name, .month_name_short, .roman_month, .mm, .dd, .ddd, .ww, .w => .gregorian,
        .day_name, .day_name_short, .d => .gregorian,
        .y_yyy, .yyyy, .yyy, .yy, .y => .gregorian,
        else => return,
    };
    if (found.calendar_kind != .any and found.calendar_kind != kind) return error.InvalidArgument;
    found.calendar_kind = kind;
}

fn readNumberField(found: *Found, scanner: *Scanner, field: Field) Error!void {
    const length: usize = switch (field.pattern) {
        .hh12, .hh24 => 2,
        .ms => 3,
        .us => 6,
        .ff1, .ff2, .ff3, .ff4, .ff5, .ff6 => |pattern| fractionLength(pattern),
        .iddd => 3,
        .id => 1,
        else => field.length,
    };
    const number = try scanner.readNumber(length);
    const value = number.value;
    switch (field.pattern) {
        .hh12 => {
            try set(&found.hour, value);
            found.has_half_days = true;
        },
        .hh24 => try set(&found.hour, value),
        .mi => try set(&found.minute, value),
        .ss => try set(&found.second, value),
        .ssss => try set(&found.second_of_day, value),
        // 25 is 0.25 seconds, and 025 is 0.025.
        .ms => try set(&found.millisecond, scaledBy(value, 3 -| number.length)),
        .us, .ff1, .ff2, .ff3, .ff4, .ff5, .ff6 => {
            try set(&found.microsecond, scaledBy(value, 6 -| number.length));
        },
        .cc => try set(&found.century, value),
        .mm => try set(&found.month, value),
        .dd => try set(&found.day, value),
        .ddd, .iddd => try set(&found.day_of_year, value),
        .ww, .iw => try set(&found.week, value),
        .w => try set(&found.week_of_month, value),
        .j => try set(&found.julian_day, value),
        .id => {
            if (value < 1 or value > 7) return error.ValueOutOfRange;
            try set(&found.day_of_week, value);
        },
        .d => try set(&found.day_of_week, value),
        .q => {}, // It is not clear which day of the quarter it could be.
        .yyyy, .iyyy, .yyy, .iyy, .yy, .iy, .y, .i => {
            const is_short = field.length < 4 and number.length < 4;
            try set(&found.year, if (is_short) nearestTo2020(value) else value);
            found.year_length = @intCast(field.length);
        },
        else => unreachable,
    }
}

fn fractionLength(pattern: time_template.Pattern) usize {
    return @backingInt(pattern) - @backingInt(time_template.Pattern.ff1) + 1;
}

fn scaledBy(value: i64, zeros: usize) i64 {
    var scaled = value;
    for (0..zeros) |_| scaled *= 10;
    return scaled;
}

fn nearestTo2020(year: i64) i64 {
    if (year < 70) return year + 2000;
    if (year < 100) return year + 1900;
    if (year < 520) return year + 2000;
    return if (year < 1000) year + 1000 else year;
}

fn readYearWithComma(found: *Found, scanner: *Scanner) Error!void {
    scanner.takes_all = true;
    const thousands = (try scanner.readNumber(0)).value;
    if (scanner.isAtEnd() or scanner.text[scanner.at] != ',') return error.InvalidValue;
    scanner.at += 1;
    scanner.takes_all = scanner.text.len - scanner.at < 3;
    const rest = (try scanner.readNumber(3)).value;
    try set(&found.year, thousands * 1000 + rest);
    found.year_length = 4;
}

fn readRomanMonth(scanner: *Scanner) Error!i64 {
    // The longer ones first: XII begins with XI and X.
    const names = [_][]const u8{
        "XII", "XI", "X", "IX", "VIII", "VII", "VI", "V", "IV", "III", "II", "I",
    };
    return @intCast(12 - try scanner.readName(&names, 4));
}

/// The minus of a zone can have been taken for a separator of the template.
fn readZoneHours(found: *Found, scanner: *Scanner) Error!void {
    const character = scanner.text[scanner.at];
    const has_sign = character == '+' or character == '-' or character == ' ';
    const sign = if (has_sign)
        character
    else if (scanner.skipped > 0)
        scanner.text[scanner.at - 1]
    else
        '+';
    if (has_sign) scanner.at += 1;
    found.zone_sign = if (sign == '-') -1 else 1;
    try set(&found.zone_hours, (try scanner.readNumber(2)).value);
}

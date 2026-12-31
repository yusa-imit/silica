//! `to_date` and `to_timestamp`: read a time that is written as a template says.
//!
//! The rules are those of PostgreSQL, also where they are strange: a template without a year gives
//! a day of the year 1 BC, whose time somebody may want.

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
    const parts = try found.toParts(text);
    const local = parts.toTimestamp() catch return isOutOfRange();
    const instant = if (found.zone_sign == 0)
        time_zone.instantOf(local) catch return isOutOfRange()
    else
        cast.inRange(std.math.sub(i64, local, found.zoneMicros()) catch
            return isOutOfRange()) catch return isOutOfRange();
    const digits = found.precision orelse return instant;
    return cast.roundedMoment(instant, .{ .precision = 2, .scale = digits });
}

fn isOutOfRange() Error {
    return reason.give(error.ValueOutOfRange, "22008", "timestamp out of range", .{});
}

pub fn dateOf(text: []const u8, template: []const u8) Error!i32 {
    const found = try scan(text, template, .what_is_there);
    const parts = try found.toParts(text);
    return parts.date() catch |err|
        return reason.give(err, "22008", "date out of range: \"{s}\"", .{text});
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
    while (template.next()) |token| {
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
    reading.parts = try found.toParts(text);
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
    is_afternoon: i64 = 0,
    hour: i64 = 0,
    minute: i64 = 0,
    second: i64 = 0,
    second_of_day: i64 = 0,
    millisecond: i64 = 0,
    microsecond: i64 = 0,
    /// How many digits the seconds keep.
    precision: ?u3 = null,
    is_before_christ: i64 = 0,
    century: i64 = 0,
    year: i64 = 0,
    /// How many digits the pattern for the year has.
    year_length: u8 = 0,
    month: i64 = 0,
    week: i64 = 0,
    week_of_month: i64 = 0,
    day: i64 = 0,
    day_of_year: i64 = 0,
    /// From 1, which is Sunday. The date depends on it only with the weeks of ISO 8601.
    day_of_week: i64 = 0,
    julian_day: i64 = 0,
    zone_sign: i64 = 0,
    zone_hours: i64 = 0,
    zone_minutes: i64 = 0,

    fn zoneMicros(self: *const Found) i64 {
        const minutes = self.zone_hours * 60 + self.zone_minutes;
        return self.zone_sign * minutes * calendar.micros_per_minute;
    }

    fn toParts(self: *const Found, text: []const u8) Error!Parts {
        const seconds = self.second_of_day;
        var hour = if (self.hour != 0) self.hour else @divTrunc(seconds, 3600);
        if (self.has_half_days) {
            if (hour < 1 or hour > 12) {
                const format = "hour \"{d}\" is invalid for the 12-hour clock";
                const refused = reason.give(error.InvalidValue, "22007", format, .{hour});
                reason.suggest("Use the 24-hour clock, or give an hour between 1 and 12.", .{});
                return refused;
            }
            hour = @rem(hour, 12) + 12 * self.is_afternoon;
        }
        var parts = try self.dateParts(text);
        parts.hour = hour;
        parts.minute = if (self.minute != 0) self.minute else @divTrunc(@rem(seconds, 3600), 60);
        parts.second = if (self.second != 0) self.second else @rem(seconds, 60);
        parts.micro = self.millisecond * 1000 + self.microsecond;
        const is_time = isWithin(parts.hour, 24) and isWithin(parts.minute, 60) and
            isWithin(parts.second, 60) and isWithin(parts.micro, calendar.micros_per_second);
        if (!is_time) return overflow(text);
        if (isWithin(self.zone_hours, 16) and isWithin(self.zone_minutes, 60)) return parts;
        const format = "time zone displacement out of range: \"{s}\"";
        return reason.give(error.ValueOutOfRange, "22009", format, .{text});
    }

    fn isWithin(number: i64, end: i64) bool {
        return number >= 0 and number < end;
    }

    fn overflow(text: []const u8) Error {
        const format = "date/time field value out of range: \"{s}\"";
        return reason.give(error.ValueOutOfRange, "22008", format, .{text});
    }

    /// The day, whose parts are checked as far as the text has them.
    fn dateParts(self: *const Found, text: []const u8) Error!Parts {
        const given_year = self.fullYear();
        var parts: Parts = .{ .year = given_year orelse 0, .month = 1, .day = 1 };
        // The year of a DATE has seven digits. More would be too much for the calculations here.
        if (@abs(parts.year) > 9_999_999) return isTooFar(text);
        var day_of_year = self.day_of_year;
        if (self.julian_day != 0) {
            parts = try partsOfDay(self.julian_day - calendar.julianDay(0), text);
        }
        if (self.week != 0 and self.calendar_kind == .iso_week) {
            const days_before = if (self.day_of_week == 0) 0 else @mod(self.day_of_week + 5, 7);
            const first: i64 = calendar.IsoWeek.firstDay(@intCast(parts.year));
            parts = try partsOfDay(first + (self.week - 1) * 7 + days_before, text);
        } else if (self.week != 0) day_of_year = (self.week - 1) * 7 + 1;
        if (self.day != 0) parts.day = self.day;
        if (self.week_of_month != 0) parts.day = (self.week_of_month - 1) * 7 + 1;
        if (self.month != 0) parts.month = self.month;
        if (day_of_year != 0 and (parts.month <= 1 or parts.day <= 1)) {
            if (parts.year == 0 and self.is_before_christ == 0) {
                const format = "cannot calculate day of year without year information";
                return reason.give(error.InvalidValue, "22007", format, .{});
            }
            try self.setDayOfYear(&parts, day_of_year, text);
        }
        if (parts.month < 1 or parts.month > 12) return overflow(text);
        const count = cast.daysInMonth(@intCast(parts.month), @intCast(parts.year));
        if (parts.day >= 1 and parts.day <= count) return parts;
        if (parts.day < 1 or parts.day > 31 or given_year != null) return overflow(text);
        // Without a year, nobody knows how long February is. The days go on in March.
        const first = cast.dateToDays(@intCast(parts.year), @intCast(parts.month), 1);
        return partsOfDay(first + parts.day - 1, text);
    }

    fn setDayOfYear(self: *const Found, parts: *Parts, day: i64, text: []const u8) Error!void {
        const year: i32 = @intCast(parts.year);
        if (self.calendar_kind == .iso_week) {
            parts.* = try partsOfDay(calendar.IsoWeek.firstDay(year) + day - 1, text);
            return;
        }
        if (day < 1) return overflow(text);
        const found = try partsOfDay(cast.dateToDays(year, 1, 1) + day - 1, text);
        if (found.year != parts.year) return overflow(text);
        if (parts.month <= 1) parts.month = found.month;
        if (parts.day <= 1) parts.day = found.day;
    }

    /// 0 is the year 1 BC. Null if the text has no year.
    fn fullYear(self: *const Found) ?i64 {
        const century = if (self.is_before_christ != 0) -self.century else self.century;
        if (self.year == 0) {
            if (century == 0) return null;
            return if (century > 0) (century - 1) * 100 + 1 else century * 100 + 1;
        }
        if (century == 0 or self.year_length > 2) {
            const year = if (self.is_before_christ != 0) -self.year else self.year;
            return if (year < 0) year + 1 else year;
        }
        // The century 20 ends with the year 2000, and the 6th one before Christ begins with 600.
        const year_of_century = @rem(self.year, 100);
        if (century > 0) {
            const start = century * 100;
            return if (year_of_century == 0) start else start - 100 + year_of_century;
        }
        if (year_of_century == 0) return century * 100 + 1;
        return (century + 1) * 100 - year_of_century + 1;
    }
};

fn isTooFar(text: []const u8) Error {
    return reason.give(error.ValueOutOfRange, "22008", "date out of range: \"{s}\"", .{text});
}

/// The date of a number of days since 1970-01-01.
fn partsOfDay(days: i64, text: []const u8) Error!Parts {
    // More than the days of a DATE, and far less than an i32 has.
    if (@abs(days) > std.math.maxInt(i32) - 2_000_000) return isTooFar(text);
    const date = cast.daysToDate(@intCast(days));
    return .{ .year = date.year, .month = date.month, .day = date.day };
}

const Wanted = enum { what_is_there, all };

fn scan(text: []const u8, template_text: []const u8, wanted: Wanted) Error!Found {
    var found: Found = .{};
    var template: Template = .{ .text = template_text };
    var scanner: Scanner = .{ .text = text };
    var is_first = true;
    while (template.next()) |token| {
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
                const is_alone = field.ordinal != null or !startsWithDigit(template);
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
fn startsWithDigit(rest: Template) bool {
    var template = rest;
    const token = template.next() orelse return false;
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
        if (self.isAtEnd()) {
            self.skipped -= 1;
            return;
        }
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

    /// The number for a pattern with so many digits. As in PostgreSQL, there is one if blanks are
    /// all that is there.
    fn readNumber(self: *Scanner, field: Field, length: usize) Error!Number {
        const start = self.at;
        _ = self.skipBlanks();
        const rest = self.text[self.at..];
        const characters = rest[0..@min(length, rest.len)];
        const count = if (self.takes_all) lengthOfNumber(rest) else read: {
            if (rest.len < length) {
                const format = "source string too short for \"{s}\" formatting field";
                const given = .{ length, rest.len };
                return needsMore(reason.give(error.InvalidValue, "22007", format, .{field.name}), //
                    "Field requires {d} characters, but only {d} remain.", given);
            }
            const count = lengthOfNumber(characters);
            if (count == 0 or count == length) break :read count;
            return needsMore(refuseValue(characters, field), //
                "Field requires {d} characters, but only {d} could be parsed.", .{ length, count });
        };
        self.at = if (count == 0 and self.takes_all) start else self.at + count;
        if (self.at == start) {
            const refused = refuseValue(characters, field);
            reason.explain("Value must be an integer.", .{});
            return refused;
        }
        if (count == 0) return .{ .value = 0, .length = self.at - start };
        const value = std.fmt.parseInt(i32, rest[0..count], 10) catch {
            const format = "value for \"{s}\" in source string is out of range";
            const refused = reason.give(error.ValueOutOfRange, "22008", format, .{field.name});
            const range = .{ std.math.minInt(i32), std.math.maxInt(i32) };
            reason.explain("Value must be in the range {d} to {d}.", range);
            return refused;
        };
        return .{ .value = value, .length = self.at - start };
    }

    fn needsMore(refused: Error, comptime format: []const u8, args: anytype) Error {
        reason.explain(format, args);
        const hint =
            "If your source string is not fixed-width, try using the \"FM\" modifier.";
        reason.suggest(hint, .{});
        return refused;
    }

    /// The index of the name that is next. Capitals and small letters are the same.
    fn readName(self: *Scanner, field: Field, names: []const []const u8) Error!usize {
        const rest = self.text[self.at..];
        for (names, 0..) |name, i| {
            if (!std.ascii.startsWithIgnoreCase(rest, name)) continue;
            self.at += name.len;
            return i;
        }
        const end = std.mem.findAny(u8, rest, &std.ascii.whitespace) orelse rest.len;
        const refused = refuseValue(rest[0..end], field);
        const text = "The given value did not match any of the allowed values for this field.";
        reason.explain(text, .{});
        return refused;
    }

    /// The index of the day or the month that is next.
    fn readShortName(self: *Scanner, field: Field, comptime names: []const []const u8) Error!usize {
        const short = comptime short: {
            var short: [names.len][]const u8 = undefined; // SAFETY: the loop sets all of them.
            for (&short, names) |*own, name| own.* = name[0..3];
            break :short short;
        };
        return self.readName(field, &short);
    }
};

fn refuseValue(text: []const u8, field: Field) Error {
    const format = "invalid value \"{s}\" for \"{s}\"";
    return reason.give(error.InvalidValue, "22007", format, .{ text, field.name });
}

/// How many characters at the begin of a text are a number with or without a sign.
fn lengthOfNumber(text: []const u8) usize {
    const has_sign = text.len > 0 and (text[0] == '-' or text[0] == '+');
    const start = @intFromBool(has_sign);
    var end: usize = start;
    while (end < text.len and std.ascii.isDigit(text[end])) end += 1;
    return if (end == start) 0 else end;
}

/// Gives a pattern its value. Two patterns can ask for the same, but the text has to agree.
fn set(slot: *i64, value: i64, field: Field) Error!void {
    if (slot.* != 0 and slot.* != value) {
        const format = "conflicting values for \"{s}\" field in formatting string";
        const refused = reason.give(error.InvalidValue, "22007", format, .{field.name});
        reason.explain("This value contradicts a previous setting for the same field type.", .{});
        return refused;
    }
    slot.* = value;
}

fn readField(found: *Found, scanner: *Scanner, field: Field) Error!void {
    try setCalendar(found, field.pattern);
    switch (field.pattern) {
        .half_day, .half_day_points => {
            const names: []const []const u8 = if (field.pattern == .half_day)
                &.{ "AM", "PM" }
            else
                &.{ "A.M.", "P.M." };
            try set(&found.is_afternoon, @intCast(try scanner.readName(field, names)), field);
            found.has_half_days = true;
        },
        .era, .era_points => {
            const names: []const []const u8 = if (field.pattern == .era)
                &.{ "AD", "BC" }
            else
                &.{ "A.D.", "B.C." };
            try set(&found.is_before_christ, @intCast(try scanner.readName(field, names)), field);
        },
        .month_name, .month_name_short => {
            const names = &time_format.month_names;
            const month = if (field.pattern == .month_name)
                try scanner.readName(field, names)
            else
                try scanner.readShortName(field, names);
            try set(&found.month, @intCast(month + 1), field);
        },
        .day_name, .day_name_short => {
            const names = &time_format.day_names;
            const day = if (field.pattern == .day_name)
                try scanner.readName(field, names)
            else
                try scanner.readShortName(field, names);
            try set(&found.day_of_week, @intCast(day + 1), field);
        },
        .roman_month => try readRomanMonth(found, scanner, field),
        .zone_hours => try readZoneHours(found, scanner, field),
        .zone_minutes => {
            if (found.zone_sign == 0) found.zone_sign = 1;
            try set(&found.zone_minutes, (try scanner.readNumber(field, 2)).value, field);
        },
        .zone_name, .zone_offset => {
            const format = "formatting field \"{s}\" is only supported in to_char";
            return reason.give(error.InvalidArgument, "0A000", format, .{field.name});
        },
        .fx => unreachable, // SAFETY: scan() takes it.
        .y_yyy => try readYearWithComma(found, scanner, field),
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
        .month_name, .month_name_short, .roman_month, .mm, .dd, .ddd, .d, .ww, .w => .gregorian,
        .y_yyy, .yyyy, .yyy, .yy, .y => .gregorian,
        else => return,
    };
    if (found.calendar_kind != .any and found.calendar_kind != kind) {
        const format = "invalid combination of date conventions";
        const refused = reason.give(error.InvalidArgument, "22007", format, .{});
        reason.suggest("Do not mix Gregorian and ISO week date conventions " ++
            "in a formatting template.", .{});
        return refused;
    }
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
        else => field.name.len,
    };
    const number = try scanner.readNumber(field, length);
    const value = number.value;
    switch (field.pattern) {
        .hh12 => {
            try set(&found.hour, value, field);
            found.has_half_days = true;
        },
        .hh24 => try set(&found.hour, value, field),
        .mi => try set(&found.minute, value, field),
        .ss => try set(&found.second, value, field),
        .ssss => try set(&found.second_of_day, value, field),
        // 25 is 0.25 seconds, and 025 is 0.025.
        .ms => {
            try set(&found.millisecond, value, field);
            found.millisecond = scaledBy(value, 3 -| number.length);
        },
        .us, .ff1, .ff2, .ff3, .ff4, .ff5, .ff6 => {
            try set(&found.microsecond, value, field);
            found.microsecond = scaledBy(value, 6 -| number.length);
            if (field.pattern != .us) found.precision = fractionLength(field.pattern);
        },
        .cc => try set(&found.century, value, field),
        .mm => try set(&found.month, value, field),
        .dd => try set(&found.day, value, field),
        .ddd, .iddd => try set(&found.day_of_year, value, field),
        .ww, .iw => try set(&found.week, value, field),
        .w => try set(&found.week_of_month, value, field),
        .j => try set(&found.julian_day, value, field),
        // Monday is the first day here, and the second one of the others.
        .id => try set(&found.day_of_week, if (value >= 7) 1 else value + 1, field),
        .d => try set(&found.day_of_week, value, field),
        .q => {}, // It is not clear which day of the quarter it could be.
        .yyyy, .iyyy, .yyy, .iyy, .yy, .iy, .y, .i => {
            const is_short = field.name.len < 4 and number.length < 4;
            try set(&found.year, if (is_short) nearestTo2020(value) else value, field);
            found.year_length = @intCast(field.name.len);
        },
        else => unreachable, // SAFETY: readField() has the others.
    }
}

fn fractionLength(pattern: time_template.Pattern) u3 {
    return @intCast(@backingInt(pattern) - @backingInt(time_template.Pattern.ff1) + 1);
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

fn readYearWithComma(found: *Found, scanner: *Scanner, field: Field) Error!void {
    const rest = scanner.text[scanner.at..];
    const comma = lengthOfNumber(rest);
    const has_comma = comma > 0 and comma < rest.len and rest[comma] == ',';
    const digits = if (has_comma) rest[comma + 1 ..][0..@min(3, rest.len - comma - 1)] else "";
    const count = lengthOfNumber(digits);
    if (count == 0) {
        const format = "invalid input string for \"Y,YYY\"";
        return reason.give(error.InvalidValue, "22007", format, .{});
    }
    // Far too large in either case, but no overflow.
    const thousands = std.fmt.parseInt(i32, rest[0..comma], 10) catch std.math.maxInt(i32);
    const years = std.fmt.parseInt(i32, digits[0..count], 10) catch unreachable; // SAFETY: digits.
    try set(&found.year, @as(i64, thousands) * 1000 + years, field);
    found.year_length = 4;
    scanner.at += comma + 1 + count;
}

fn readRomanMonth(found: *Found, scanner: *Scanner, field: Field) Error!void {
    // The longer ones first: XII begins with XI and X.
    const names = [_][]const u8{
        "XII", "XI", "X", "IX", "VIII", "VII", "VI", "V", "IV", "III", "II", "I",
    };
    try set(&found.month, @intCast(12 - try scanner.readName(field, &names)), field);
}

/// The minus of a zone can have been taken for a separator of the template.
fn readZoneHours(found: *Found, scanner: *Scanner, field: Field) Error!void {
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
    try set(&found.zone_hours, (try scanner.readNumber(field, 2)).value, field);
}

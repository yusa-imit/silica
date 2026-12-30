//! Reads dates, times and time zones in all the ways in which PostgreSQL lets somebody write them.
//!
//! A text is first split into fields: a number, a word, a time such as `10:30`, a date such as
//! `1/8/1999`, or a time zone such as `+09`. What a field means depends on those before it: the 8
//! of `Jan 8 1999` is a day, and the first 8 of `1999 8 8` a month. Where nothing else says it, as
//! in `1/8/1999`, the setting DateStyle does.

const std = @import("std");
const assert = std.debug.assert;
const isDigit = std.ascii.isDigit;

const halfToEven = @import("arithmetic.zig").halfToEven;
const cast = @import("cast.zig");
pub const Error = cast.Error;
const infinity = @import("infinity.zig");
const interrupt = @import("interrupt.zig");
const reason = @import("reason.zig");
const text_style = @import("text_style.zig");
const time_format = @import("time_format.zig");
const time_zone = @import("time_zone.zig");

const micros_per_second: i64 = 1_000_000;
const micros_per_minute: i64 = 60 * micros_per_second;
const micros_per_hour: i64 = 60 * micros_per_minute;
const micros_per_day: i64 = 24 * micros_per_hour;

pub const DateTime = struct {
    days: i32,
    micros: i64,
    /// How far the zone is ahead of UTC, in seconds, if the text has one.
    offset_s: ?i32,

    pub fn timestamp(self: DateTime) Error!i64 {
        const start = try cast.midnight(self.days);
        if (infinity.is(start)) return start;
        return cast.inRange(std.math.add(i64, start, self.micros) catch
            return Error.ValueOutOfRange);
    }

    /// When the transaction has begun, as now() has it.
    fn now() Error!DateTime {
        const instant = interrupt.transactionTime() orelse return Error.InvalidValue;
        const clock = time_zone.session.clockAt(@divFloor(instant, micros_per_second));
        const local = instant + clock.offset();
        return .{
            .days = cast.daysOf(local),
            .micros = @mod(local, micros_per_day),
            .offset_s = clock.offset_s,
        };
    }
};

/// The day that a text names, with the time and the time zone if it has them.
pub fn readMoment(text: []const u8) Error!DateTime {
    var fields: Fields = .{ .text = text };
    try fields.split();
    var reading: Reading = .{ .purpose = .moment, .text = text };
    try reading.takeAll(fields.all());
    try reading.settle();
    return reading.moment();
}

/// The microseconds since midnight of a time. It can have a date and a time zone, which change
/// nothing.
pub fn readTime(text: []const u8) Error!i64 {
    var fields: Fields = .{ .text = text };
    try fields.split();
    var reading: Reading = .{ .purpose = .time, .text = text };
    try reading.takeAll(fields.all());
    try reading.settle();
    if (!reading.parts.contains(.time)) return Error.InvalidValue;
    const has_date = reading.parts.supersetOf(date_parts);
    // The offset of a place such as America/New_York is another one in summer.
    if (reading.zone == .place and !has_date) {
        // An abbreviation such as PST is no zone.
        if (time_zone.Zone.find(reading.zone.place)) |zone| {
            if (!zone.hasOneClock()) return Error.InvalidValue;
        }
    }
    return reading.hours * micros_per_hour + reading.micros;
}

/// Whether a text names a day of the calendar that is too far away for a DATE or a TIMESTAMP.
pub fn isTooFar(text: []const u8) bool {
    var fields: Fields = .{ .text = text };
    fields.split() catch return false;
    var reading: Reading = .{ .purpose = .moment, .text = text };
    reading.takeAll(fields.all()) catch return false;
    reading.settle() catch return false;
    const read = reading.moment() catch |err| return err == error.ValueOutOfRange;
    return if (read.timestamp()) |_| false else |_| true;
}

/// Whether a month or a day of a text is none that a year has. The text may have them in another
/// order.
pub fn hasWrongOrder(text: []const u8) bool {
    var fields: Fields = .{ .text = text };
    fields.split() catch return false;
    var reading: Reading = .{ .purpose = .moment, .text = text };
    reading.takeAll(fields.all()) catch return false;
    if (!reading.parts.supersetOf(date_parts) or reading.is_settled) return false;
    return reading.month < 1 or reading.month > 12 or reading.day < 1 or reading.day > 31;
}

/// Whether a text says `now`, or a day such as `tomorrow`. It is another one every day.
pub fn namesToday(text: []const u8) bool {
    var fields: Fields = .{ .text = text };
    fields.split() catch return false;
    return for (fields.all()) |field| {
        if (field.kind != .word) continue;
        const word = words.get(field.text) orelse continue;
        if (word == .now or word == .day_from_today) break true;
    } else false;
}

/// Whether a text is another moment with another DateStyle, or none.
pub fn dependsOnOrder(text: []const u8) bool {
    const fixed: text_style.Fixed = .begin();
    defer fixed.end();
    const first = readMoment(text) catch null;
    return for ([_]text_style.Order{ .day_first, .year_first }) |order| {
        text_style.session.order = order;
        const other = readMoment(text) catch null;
        if (!std.meta.eql(first, other)) break true;
    } else false;
}

// ── Fields ───────────────────────────

pub const Field = struct {
    kind: Kind,
    /// In lower case.
    text: []const u8,

    pub const Kind = enum { number, word, time, date, zone };
};

pub const Fields = struct {
    text: []const u8,
    at: usize = 0,
    // SAFETY: `used` says how much of it has been written.
    buffer: [128]u8 = undefined,
    used: usize = 0,
    // SAFETY: `count` says how many of them have been written.
    list: [25]Field = undefined,
    count: usize = 0,

    pub fn all(self: *const Fields) []const Field {
        return self.list[0..self.count];
    }

    pub fn split(self: *Fields) Error!void {
        while (self.peek()) |character| {
            const start = self.used;
            const kind: Field.Kind = switch (character) {
                ' ', '\t'...'\r' => {
                    self.at += 1;
                    continue;
                },
                '0'...'9' => try self.takeNumber(),
                '.' => number: {
                    try self.keep();
                    try self.keepAll(isDigit);
                    break :number .number;
                },
                'a'...'z', 'A'...'Z' => try self.takeWord(),
                '+', '-' => try self.takeSigned(),
                else => {
                    // What else there is between two fields says nothing.
                    if (!std.ascii.isGraphical(character)) return Error.InvalidValue;
                    self.at += 1;
                    continue;
                },
            };
            if (self.count == self.list.len) return Error.InvalidValue;
            self.list[self.count] = .{ .kind = kind, .text = self.buffer[start..self.used] };
            self.count += 1;
        }
    }

    fn peek(self: *const Fields) ?u8 {
        return if (self.at < self.text.len) self.text[self.at] else null;
    }

    fn keep(self: *Fields) Error!void {
        if (self.used == self.buffer.len) return Error.InvalidValue;
        self.buffer[self.used] = std.ascii.toLower(self.text[self.at]);
        self.used += 1;
        self.at += 1;
    }

    fn keepAll(self: *Fields, comptime belongs: fn (u8) bool) Error!void {
        while (self.peek()) |character| if (belongs(character)) try self.keep() else break;
    }

    /// A number, `10:30`, or a date that begins with a number, such as `1999-01-08`, `8-Jan-1999`
    /// and `1.8.1999`.
    fn takeNumber(self: *Fields) Error!Field.Kind {
        try self.keepAll(isDigit);
        const mark = self.peek() orelse return .number;
        if (mark == ':') {
            try self.keepAll(isOfTime);
            return .time;
        }
        if (mark != '-' and mark != '/' and mark != '.') return .number;
        try self.keep();
        const next = self.peek() orelse return .date;
        if (!isDigit(next)) {
            while (self.peek()) |character| {
                if (!std.ascii.isAlphanumeric(character) and character != mark) break;
                try self.keep();
            }
            return .date;
        }
        try self.keepAll(isDigit);
        if (self.peek() != mark) return if (mark == '.') .number else .date;
        while (self.peek()) |character| {
            if (!isDigit(character) and character != mark) break;
            try self.keep();
        }
        return .date;
    }

    /// A word, a date such as `Jan-08-1999`, or a time zone such as `America/New_York` or `UTC+9`.
    fn takeWord(self: *Fields) Error!Field.Kind {
        const start = self.used;
        try self.keepAll(std.ascii.isAlphabetic);
        const next = self.peek() orelse return .word;
        const goes_on = switch (next) {
            '-', '/', '.' => true,
            '+', '0'...'9' => words.get(self.buffer[start..self.used]) == null,
            else => false,
        };
        if (!goes_on) return .word;
        try self.keepAll(isOfName);
        return .date;
    }

    /// `+09`, `-08:30`, `-infinity`. There can be blanks behind the sign.
    fn takeSigned(self: *Fields) Error!Field.Kind {
        try self.keep();
        while (self.peek()) |character| {
            if (!std.ascii.isWhitespace(character)) break;
            self.at += 1;
        }
        const next = self.peek() orelse return Error.InvalidValue;
        if (isDigit(next)) {
            try self.keepAll(isOfZone);
            return .zone;
        }
        if (!std.ascii.isAlphabetic(next)) return Error.InvalidValue;
        try self.keepAll(std.ascii.isAlphabetic);
        return .word;
    }

    fn isOfTime(character: u8) bool {
        return isDigit(character) or character == ':' or character == '.';
    }

    fn isOfZone(character: u8) bool {
        return isOfTime(character) or character == '-';
    }

    fn isOfName(character: u8) bool {
        return std.ascii.isAlphanumeric(character) or
            std.mem.findScalar(u8, "+-/_.:", character) != null;
    }
};

const Word = union(enum) {
    /// `on` and `at` are for the eye.
    filler,
    month: u8,
    weekday,
    half: enum { am, pm },
    era: enum { ad, bc },
    now,
    day_from_today: i8,
    /// `allballs`, 00:00:00 in UTC.
    midnight,
    epoch,
    infinity,
    minus_infinity,
    /// The next number is a day of the Julian calendar.
    julian,
    /// The next field is a time.
    time,
    /// The clock before is one hour ahead of it, as in `MET DST`.
    summer,
};

const Words = std.StaticStringMapWithEql(Word, std.static_string_map.eqlAsciiIgnoreCase);

const words: Words = .initComptime(words: {
    const Entry = struct { []const u8, Word };
    const others: []const Entry = &.{
        .{ "on", .filler },           .{ "at", .filler },
        .{ "am", .{ .half = .am } },  .{ "pm", .{ .half = .pm } },
        .{ "ad", .{ .era = .ad } },   .{ "bc", .{ .era = .bc } },
        .{ "now", .now },             .{ "today", .{ .day_from_today = 0 } },
        .{ "epoch", .epoch },         .{ "tomorrow", .{ .day_from_today = 1 } },
        .{ "allballs", .midnight },   .{ "yesterday", .{ .day_from_today = -1 } },
        .{ "infinity", .infinity },   .{ "+infinity", .infinity },
        .{ "t", .time },              .{ "-infinity", .minus_infinity },
        .{ "j", .julian },            .{ "jd", .julian },
        .{ "dst", .summer },          .{ "julian", .julian },
        .{ "sept", .{ .month = 9 } }, .{ "tues", .weekday },
        .{ "weds", .weekday },        .{ "thur", .weekday },
        .{ "thurs", .weekday },
    };
    var list = others;
    for (time_format.month_names, 1..) |name, month| {
        const word: Word = .{ .month = month };
        list = list ++ &[_]Entry{ .{ name, word }, .{ name[0..3], word } };
    }
    for (time_format.day_names) |name| {
        list = list ++ &[_]Entry{ .{ name, .weekday }, .{ name[0..3], .weekday } };
    }
    break :words list;
});

// ── Moments ──────────────────────────

/// What a field can say. Each can be said only once.
const Part = enum { year, month, day, day_of_year, time, zone, summer, half, era, weekday };
const Parts = std.EnumSet(Part);
const date_parts: Parts = .initMany(&.{ .year, .month, .day });

/// What the fields before have said.
const Reading = struct {
    purpose: enum { moment, time },
    /// All of it, for an error.
    text: []const u8,
    parts: Parts = .empty,
    year: i64 = 0,
    month: i64 = 0,
    day: i64 = 0,
    day_of_year: i64 = 0,
    hours: i64 = 0,
    /// The rest of the time.
    micros: i64 = 0,
    zone: union(enum) { none, offset_s: i32, place: []const u8 } = .none,
    half: enum { none, am, pm } = .none,
    has_month_name: bool = false,
    /// The year has one or two digits: 99 is 1999.
    has_short_year: bool = false,
    is_before_christ: bool = false,
    /// The date is that of a calendar already, and nothing has to be done with its year.
    is_settled: bool = false,
    /// The word before says what the next field is.
    label: enum { none, julian, time } = .none,
    /// The text names one of these moments, and the rest does not count.
    named: ?DateTime = null,

    fn takeAll(self: *Reading, fields: []const Field) Error!void {
        for (fields, 0..) |field, i| {
            const taken: Parts = switch (field.kind) {
                .date => try self.takeDate(fields, i),
                .time => time: {
                    if (self.label == .julian) return Error.InvalidValue;
                    self.label = .none;
                    try self.takeClock(field.text);
                    break :time .initOne(.time);
                },
                .zone => zone: {
                    self.zone = .{ .offset_s = try self.readOffset(field.text) };
                    break :zone .initOne(.zone);
                },
                .number => if (self.label == .none)
                    try self.takeNumber(fields, i)
                else
                    try self.takeLabelled(field.text),
                .word => try self.takeWord(fields, i),
            };
            if (self.parts.intersectWith(taken).count() > 0) return Error.InvalidValue;
            self.parts.setUnion(taken);
        }
        if (self.label != .none) return Error.InvalidValue;
    }

    fn hasDate(self: *const Reading) bool {
        return self.purpose == .time or self.parts.supersetOf(date_parts);
    }

    fn hasAnyOfDate(self: *const Reading) bool {
        return self.purpose == .time or self.parts.intersectWith(date_parts).count() > 0;
    }

    /// A date, or something with a time zone at its end.
    fn takeDate(self: *Reading, fields: []const Field, i: usize) Error!Parts {
        const text = fields[i].text;
        if (self.label == .julian) {
            const end = std.mem.findNone(u8, text, digits) orelse return Error.InvalidValue;
            try self.setJulian(try readNumber(text[0..end]));
            self.label = .none;
            self.zone = .{ .offset_s = try self.readOffset(text[end..]) };
            return date_parts.unionWith(.initMany(&.{ .time, .zone }));
        }
        const is_date = self.label == .none and switch (self.purpose) {
            .moment => !self.parts.contains(.month) or !self.parts.contains(.day),
            .time => i == 0 and fields.len >= 2 and
                (fields[fields.len - 1].kind == .date or fields[1].kind == .time),
        };
        if (is_date) return self.takeCalendarDate(text);
        if (self.label == .none and !isDigit(text[0])) return self.takePlace(text);

        // `040506-08` is a time and a zone.
        self.label = .none;
        if (self.parts.contains(.time)) return Error.InvalidValue;
        const end = std.mem.findScalar(u8, text, '-') orelse return Error.InvalidValue;
        self.zone = .{ .offset_s = try self.readOffset(text[end..]) };
        const taken = try self.takeRun(text[0..end], self.hasDate());
        return taken.unionWith(.initOne(.zone));
    }

    /// The parts of a date with something between them. A name of a month counts first.
    fn takeCalendarDate(self: *Reading, text: []const u8) Error!Parts {
        // SAFETY: `count` says how many of them have been written.
        var numbers: [25][]const u8 = undefined;
        var count: usize = 0;
        var taken: Parts = .empty;
        var at: usize = 0;
        while (at < text.len) {
            if (!std.ascii.isAlphanumeric(text[at])) {
                at += 1;
                if (at == text.len) return Error.InvalidValue;
                continue;
            }
            const start = at;
            const is_number = isDigit(text[at]);
            while (at < text.len and std.ascii.isAlphanumeric(text[at])) : (at += 1) {
                if (isDigit(text[at]) != is_number) return Error.InvalidValue;
            }
            const part = text[start..at];
            at = @min(at + 1, text.len);
            if (is_number) {
                if (count == numbers.len) return Error.InvalidValue;
                numbers[count] = part;
                count += 1;
                continue;
            }
            const word = words.get(part) orelse return Error.InvalidValue;
            if (word == .filler) continue;
            if (word != .month or taken.contains(.month) or self.parts.contains(.month))
                return Error.InvalidValue;
            self.month = word.month;
            taken.insert(.month);
        }
        const has_name = taken.contains(.month);
        for (numbers[0..count]) |number| {
            const known = self.parts.unionWith(taken);
            const new = try self.takeDateNumber(number, known, has_name);
            if (known.intersectWith(new).count() > 0) return Error.InvalidValue;
            taken.setUnion(new);
        }
        var known = self.parts.unionWith(taken);
        known.remove(.day_of_year);
        known.remove(.zone);
        return if (known.eql(date_parts)) taken else Error.InvalidValue;
    }

    fn takeNumber(self: *Reading, fields: []const Field, i: usize) Error!Parts {
        const text = fields[i].text;
        const point = std.mem.findScalar(u8, text, '.');
        if (self.purpose == .time) {
            const at = point orelse return self.takeRun(text, true);
            const has_date = i == 0 and fields.len >= 2 and fields[fields.len - 1].kind == .date;
            if (has_date) return self.takeCalendarDate(text);
            return if (at > 2) self.takeRun(text, true) else Error.InvalidValue;
        }
        if (point) |at| {
            if (!self.hasAnyOfDate()) return self.takeCalendarDate(text);
            if (at > 2) return self.takeRun(text, self.hasDate());
        } else if (text.len >= 6 and (!self.hasAnyOfDate() or !self.parts.contains(.time))) {
            return self.takeRun(text, self.hasDate());
        }
        return self.takeDateNumber(text, self.parts, self.has_month_name);
    }

    /// One number of a date. `known` is what is there already.
    fn takeDateNumber(
        self: *Reading,
        text: []const u8,
        known: Parts,
        has_month_name: bool,
    ) Error!Parts {
        if (std.mem.findScalar(u8, text, '.')) |at| {
            return if (at > 2) self.takeRun(text, true) else Error.InvalidValue;
        }
        const number = try readNumber(text);
        const have = known.intersectWith(date_parts);
        if (text.len == 3 and have.eql(.initOne(.year)) and number >= 1 and number <= 366) {
            self.day_of_year = number;
            return .initMany(&.{ .day_of_year, .month, .day });
        }
        const is_long = text.len >= 3 or text_style.session.order == .year_first;
        const has_day = have.contains(.day);
        const has_month = have.contains(.month);
        const has_year = have.contains(.year);
        const part: Part = if (has_day and has_month and has_year)
            return self.takeRun(text, true)
        else if (has_day)
            if (has_month) .year else if (has_year) return Error.InvalidValue else .month
        else if (has_month and has_year) day: {
            // The 99 of `99-Jan-1999` can only have been the day.
            if (has_month_name and text.len >= 3 and self.has_short_year) {
                self.day = self.year;
                self.year = number;
                self.has_short_year = false;
                return .initOne(.day);
            }
            break :day .day;
        } else if (has_month)
            if (has_month_name and is_long) .year else .day
        else if (has_year)
            .month
        else if (is_long)
            .year
        else if (text_style.session.order == .day_first)
            .day
        else
            .month;
        switch (part) {
            .year => {
                self.year = number;
                self.has_short_year = text.len <= 2;
            },
            .month => self.month = number,
            .day => self.day = number,
            else => unreachable, // SAFETY: the parts of a date are these three.
        }
        return .initOne(part);
    }

    /// The digits of a date, `19990108`, or of a time, `040506` or `0405`.
    fn takeRun(self: *Reading, text: []const u8, has_date: bool) Error!Parts {
        var run = text;
        var fraction: i64 = 0;
        if (std.mem.findScalar(u8, text, '.')) |at| {
            fraction = try readFraction(text[at..]);
            run = text[0..at];
        } else if (!has_date and run.len >= 6) {
            const year = run[0 .. run.len - 4];
            self.year = try readNumber(year);
            self.month = try readNumber(run[year.len..][0..2]);
            self.day = try readNumber(run[year.len + 2 ..]);
            if (year.len == 2) self.has_short_year = true;
            return date_parts;
        }
        if (self.parts.contains(.time) or (run.len != 6 and run.len != 4)) {
            return Error.InvalidValue;
        }
        self.hours = try readNumber(run[0..2]);
        const minutes = try readNumber(run[2..4]);
        const seconds = if (run.len == 6) try readNumber(run[4..]) else 0;
        try self.setMinutes(minutes, seconds, fraction);
        return .initOne(.time);
    }

    /// `hours:minutes`, `hours:minutes:seconds`, or `minutes:seconds.part`.
    fn takeClock(self: *Reading, text: []const u8) Error!void {
        const clock = try readClock(text);
        self.hours = clock.hours;
        try self.setMinutes(clock.minutes, clock.seconds, clock.fraction);
    }

    /// 24:00 is the end of the day, and a minute can have a second more.
    fn setMinutes(self: *Reading, minutes: i64, seconds: i64, fraction: i64) Error!void {
        if (minutes > 59 or seconds > 60) return Error.ValueOutOfRange;
        self.micros = minutes * micros_per_minute + seconds * micros_per_second + fraction;
        if (self.hours * micros_per_hour + self.micros > micros_per_day)
            return Error.ValueOutOfRange;
    }

    /// The number behind `j` or `t`.
    fn takeLabelled(self: *Reading, text: []const u8) Error!Parts {
        const label = self.label;
        self.label = .none;
        if (label == .time) return self.takeRun(text, true);
        const end = std.mem.findScalar(u8, text, '.') orelse text.len;
        try self.setJulian(try readNumber(text[0..end]));
        if (end == text.len) return date_parts;
        const part = try readPart(text[end..]) * @as(f64, micros_per_day);
        const micros: i64 = @intFromFloat(halfToEven(part));
        self.hours = @divTrunc(micros, micros_per_hour);
        self.micros = @rem(micros, micros_per_hour);
        return date_parts.unionWith(.initOne(.time));
    }

    fn setJulian(self: *Reading, number: i64) Error!void {
        const days = number + cast.day_first;
        if (days > cast.day_last) return Error.ValueOutOfRange;
        self.setDays(@intCast(days));
        self.is_settled = true;
    }

    fn setDays(self: *Reading, days: i32) void {
        const date = cast.daysToDate(days);
        self.year = date.year;
        self.month = date.month;
        self.day = date.day;
    }

    fn takeWord(self: *Reading, fields: []const Field, i: usize) Error!Parts {
        const word = words.get(fields[i].text) orelse return self.takePlace(fields[i].text);
        if (self.purpose == .time) switch (word) {
            .now, .midnight => {},
            .weekday, .day_from_today, .epoch, .infinity, .minus_infinity => {
                return Error.InvalidValue;
            },
            else => {},
        };
        switch (word) {
            .filler => return .empty,
            .month => |month| return self.takeMonth(month),
            .weekday => return .initOne(.weekday),
            .half => |half| {
                self.half = if (half == .am) .am else .pm;
                return .initOne(.half);
            },
            .era => |era| {
                self.is_before_christ = era == .bc;
                return .initOne(.era);
            },
            .summer => {
                return .initOne(.summer);
            },
            .julian => {
                if (self.label != .none) return Error.InvalidValue;
                self.label = .julian;
                return .empty;
            },
            .time => {
                if (self.label != .none or !self.hasDate()) return Error.InvalidValue;
                self.label = .time;
                return .empty;
            },
            .now, .day_from_today, .midnight, .epoch, .infinity, .minus_infinity => {
                return self.takeNamed(word);
            },
        }
    }

    fn takeMonth(self: *Reading, month: u8) Parts {
        // The number before the name of the month was the day.
        const was_day = self.parts.contains(.month) and !self.has_month_name and
            !self.parts.contains(.day) and self.month >= 1 and self.month <= 31;
        defer self.month = month;
        self.has_month_name = true;
        if (!was_day) return .initOne(.month);
        self.day = self.month;
        return .initOne(.day);
    }

    fn takeNamed(self: *Reading, word: Word) Error!Parts {
        const all_parts = date_parts.unionWith(.initMany(&.{ .time, .zone }));
        switch (word) {
            .midnight => {
                self.hours = 0;
                self.micros = 0;
                self.zone = .{ .offset_s = 0 };
                return .initMany(&.{ .time, .zone });
            },
            .now => {
                const now: DateTime = try .now();
                self.setDays(now.days);
                self.is_settled = true;
                self.micros = now.micros;
                self.zone = .{ .offset_s = now.offset_s.? };
                return if (self.purpose == .time) .initOne(.time) else all_parts;
            },
            .day_from_today => |distance| {
                self.setDays((try DateTime.now()).days + distance);
                self.is_settled = true;
                return date_parts;
            },
            .epoch => self.named = .{ .days = 0, .micros = 0, .offset_s = 0 },
            .infinity, .minus_infinity => {
                const days = infinity.read(if (word == .infinity) "infinity" else "-infinity").?;
                self.named = .{ .days = days, .micros = 0, .offset_s = null };
            },
            else => unreachable, // SAFETY: only `takeWord` calls it, with one of these.
        }
        return all_parts;
    }

    /// The name of a time zone, or an abbreviation such as `PST`.
    fn takePlace(self: *Reading, name: []const u8) Error!Parts {
        if (time_zone.offsetOf(name, 0) == null) {
            const has_marks = std.mem.findNone(u8, name, "abcdefghijklmnopqrstuvwxyz") != null;
            if (!has_marks) return Error.InvalidValue;
            const text = "time zone \"{s}\" not recognized";
            return reason.give(Error.InvalidValue, "22023", text, .{name});
        }
        self.zone = .{ .place = name };
        return .initOne(.zone);
    }

    // ── What it comes to ──

    /// Looks at the parts together: 99 is 1999, 4 PM is 16:00, and April has 30 days.
    fn settle(self: *Reading) Error!void {
        if (self.named != null) return;
        if (self.parts.contains(.year) and !self.is_settled) {
            if (self.is_before_christ) {
                if (self.year <= 0) return Error.ValueOutOfRange;
                self.year = 1 - self.year;
            } else if (self.has_short_year) {
                if (self.year < 100) self.year += if (self.year < 70) 2000 else 1900;
            } else if (self.year <= 0) return Error.ValueOutOfRange;
        }
        if (self.parts.contains(.day_of_year)) {
            const first = cast.dayOf(self.year, 1, 1) catch return Error.ValueOutOfRange;
            const year = self.year;
            self.setDays(first + @as(i32, @intCast(self.day_of_year)) - 1);
            assert(self.year == year or self.day_of_year == 366);
        }
        const has_month = self.parts.contains(.month);
        const has_day = self.parts.contains(.day);
        if (has_month and (self.month < 1 or self.month > 12)) return Error.ValueOutOfRange;
        if (has_day and (self.day < 1 or self.day > 31)) return Error.ValueOutOfRange;
        if (self.parts.supersetOf(date_parts)) {
            const year = @mod(self.year, 400); // The leap years come again after so many.
            if (self.day > cast.daysInMonth(@intCast(self.month), @intCast(year)))
                return Error.ValueOutOfRange;
        }
        if (self.half != .none) {
            if (self.hours > 12) return Error.ValueOutOfRange;
            if (self.half == .am and self.hours == 12) self.hours = 0;
            if (self.half == .pm and self.hours != 12) self.hours += 12;
        }
        // Only a clock can be ahead in summer, and no place or offset.
        const has_clock = self.zone == .place and time_zone.isAbbreviation(self.zone.place);
        if (self.parts.contains(.summer) and !has_clock) return Error.InvalidValue;
        if (self.purpose == .moment and !self.parts.supersetOf(date_parts)) {
            return Error.InvalidValue;
        }
    }

    fn moment(self: *const Reading) Error!DateTime {
        if (self.named) |named| return named;
        const days = try cast.dayOf(self.year, self.month, self.day);
        const micros = self.hours * micros_per_hour + self.micros;
        const local_s = @as(i64, days) * (24 * 60 * 60) + @divFloor(micros, micros_per_second);
        return .{
            .days = days,
            .micros = micros,
            .offset_s = switch (self.zone) {
                .none => null,
                .offset_s => |offset_s| offset_s,
                .place => |name| offset: {
                    // SAFETY: `takePlace` has looked for it.
                    const offset_s = time_zone.offsetOf(name, local_s) orelse unreachable;
                    const is_ahead = self.parts.contains(.summer);
                    break :offset if (is_ahead) offset_s + 60 * 60 else offset_s;
                },
            },
        };
    }

    fn readOffset(self: *const Reading, offset: []const u8) Error!i32 {
        return offsetOf(offset) catch |err| {
            if (err != Error.ValueOutOfRange) return err;
            const text = "time zone displacement out of range: \"{s}\"";
            return reason.give(err, "22009", text, .{self.text});
        };
    }
};

/// How many seconds `+HH`, `+HHMM`, `+HH:MM` or `+HH:MM:SS` is ahead of UTC. Nothing behind a colon
/// is 0.
pub fn offsetOf(text: []const u8) Error!i32 {
    if (text.len < 2 or (text[0] != '+' and text[0] != '-')) return Error.InvalidValue;
    var parts = std.mem.splitScalar(u8, text[1..], ':');
    const first = parts.first();
    var hours = try readNumber(first);
    var minutes: i64 = 0;
    var seconds: i64 = 0;
    if (parts.next()) |second| {
        if (second.len > 0) minutes = try readNumber(second);
        if (parts.next()) |third| if (third.len > 0) {
            seconds = try readNumber(third);
        };
        if (parts.next() != null) return Error.InvalidValue;
    } else if (first.len > 2) {
        minutes = @rem(hours, 100);
        hours = @divTrunc(hours, 100);
    }
    if (hours > 15 or minutes > 59 or seconds > 59) return Error.ValueOutOfRange;
    const offset_s: i32 = @intCast((hours * 60 + minutes) * 60 + seconds);
    return if (text[0] == '-') -offset_s else offset_s;
}

// ── Numbers ──────────────────────────

const digits = "0123456789";

/// 0 for no digits. No number of a date or a time is larger than an INTEGER.
pub fn readNumber(text: []const u8) Error!i64 {
    var number: i64 = 0;
    for (text) |digit| {
        if (!isDigit(digit)) return Error.InvalidValue;
        number = number * 10 + (digit - '0');
        if (number > std.math.maxInt(i32)) return Error.ValueOutOfRange;
    }
    return number;
}

/// A part of 1, from `.5`. There can be a point alone.
pub fn readPart(text: []const u8) Error!f64 {
    assert(text[0] == '.');
    if (text.len == 1) return 0;
    if (std.mem.findNone(u8, text[1..], digits) != null) return Error.InvalidValue;
    return std.fmt.parseFloat(f64, text) catch Error.InvalidValue;
}

/// The microseconds of a part of a second.
fn readFraction(text: []const u8) Error!i64 {
    return @intFromFloat(halfToEven(try readPart(text) * 1_000_000));
}

pub const Clock = struct { hours: i64, minutes: i64, seconds: i64, fraction: i64 };

/// `hours:minutes`, `hours:minutes:seconds`, or `minutes:seconds.part`.
pub fn readClock(text: []const u8) Error!Clock {
    const first, const rest = std.mem.cutScalar(u8, text, ':') orelse return Error.InvalidValue;
    const hours = try readNumber(first);
    const end = std.mem.findAny(u8, rest, ":.") orelse
        return .{ .hours = hours, .minutes = try readNumber(rest), .seconds = 0, .fraction = 0 };
    const second = try readNumber(rest[0..end]);
    if (rest[end] == '.') {
        const fraction = try readFraction(rest[end..]);
        return .{ .hours = 0, .minutes = hours, .seconds = second, .fraction = fraction };
    }
    const last = rest[end + 1 ..];
    const point = std.mem.findScalar(u8, last, '.') orelse last.len;
    return .{
        .hours = hours,
        .minutes = second,
        .seconds = try readNumber(last[0..point]),
        .fraction = if (point < last.len) try readFraction(last[point..]) else 0,
    };
}

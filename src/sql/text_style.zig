//! How dates, times with a day, intervals and bytes are written: DateStyle, IntervalStyle and
//! bytea_output.
//!
//! A client can choose, and Rails sets `intervalstyle = iso_8601` on each connection. What silica
//! writes for itself has to be read again under any setting, so that has `Fixed` around it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const Writer = std.Io.Writer;

const cast = @import("cast.zig");
const time_format = @import("time_format.zig");
const Interval = @import("executor.zig").Value.Interval;

const micros_per_second: i64 = 1_000_000;
const micros_per_minute: i64 = 60 * micros_per_second;
const micros_per_hour: i64 = 60 * micros_per_minute;

/// The first word of DateStyle.
pub const DateForm = enum { iso, sql, postgres, german };

/// What comes first in a date such as `1/8/1999`: the second word of DateStyle.
pub const Order = enum { month_first, day_first, year_first };

pub const IntervalForm = enum { postgres, postgres_verbose, sql_standard, iso_8601 };

pub const BytesForm = enum { hex, escape };

pub const Style = struct {
    date: DateForm = .iso,
    order: Order = .month_first,
    interval: IntervalForm = .postgres,
    bytes: BytesForm = .hex,
};

/// The one of the session whose statement this thread runs, as `time_zone.session` is.
pub threadlocal var session: Style = .{};

/// A part of the work where the settings of the session do not count.
pub const Fixed = struct {
    before: Style,

    pub fn begin() Fixed {
        defer session = .{};
        return .{ .before = session };
    }

    pub fn end(self: Fixed) void {
        session = self.before;
    }
};

// ── DateStyle ────────────────────────

/// DateStyle: a form, an order, or both of them.
pub const DateStyle = struct {
    form: DateForm = .iso,
    order: Order = .month_first,

    /// Null if the text is no value of DateStyle. What it does not say stays as in `before`.
    pub fn parse(text: []const u8, before: DateStyle) ?DateStyle {
        var form: ?DateForm = null;
        var order: ?Order = null;
        var parts = std.mem.splitScalar(u8, text, ',');
        while (parts.next()) |part| {
            const word = trimmed(part);
            if (formNamed(word)) |own| {
                if (form != null and form.? != own) return null;
                form = own;
            } else if (orderNamed(word)) |own| {
                if (order != null and order.? != own) return null;
                order = own;
            } else if (std.ascii.eqlIgnoreCase(word, "default")) {
                form = form orelse .iso;
                order = order orelse .month_first;
            } else return null;
        }
        const usual: Order = if (form == .german) .day_first else before.order;
        return .{ .form = form orelse before.form, .order = order orelse usual };
    }

    /// The first word of a text that is none of DateStyle.
    pub fn unknownWord(text: []const u8) ?[]const u8 {
        var parts = std.mem.splitScalar(u8, text, ',');
        return while (parts.next()) |part| {
            const word = trimmed(part);
            const is_known = formNamed(word) != null or orderNamed(word) != null or
                std.ascii.eqlIgnoreCase(word, "default");
            if (!is_known) break word;
        } else null;
    }

    fn trimmed(part: []const u8) []const u8 {
        return std.mem.trim(u8, part, " \t\n\"");
    }

    fn formNamed(word: []const u8) ?DateForm {
        if (std.ascii.startsWithIgnoreCase(word, "postgres")) return .postgres;
        return for ([_]DateForm{ .iso, .sql, .german }) |form| {
            if (std.ascii.eqlIgnoreCase(word, @tagName(form))) break form;
        } else null;
    }

    fn orderNamed(word: []const u8) ?Order {
        const eql = std.ascii.eqlIgnoreCase;
        if (eql(word, "mdy") or eql(word, "us")) return .month_first;
        if (std.ascii.startsWithIgnoreCase(word, "noneuro")) return .month_first;
        if (eql(word, "dmy") or std.ascii.startsWithIgnoreCase(word, "euro")) return .day_first;
        return if (eql(word, "ymd")) .year_first else null;
    }

    /// As SHOW prints it.
    pub fn name(self: DateStyle) []const u8 {
        return switch (self.form) {
            inline else => |form| switch (self.order) {
                inline else => |order| comptime formName(form) ++ ", " ++ orderName(order),
            },
        };
    }

    fn formName(form: DateForm) []const u8 {
        return switch (form) {
            .iso => "ISO",
            .sql => "SQL",
            .postgres => "Postgres",
            .german => "German",
        };
    }

    fn orderName(order: Order) []const u8 {
        return switch (order) {
            .month_first => "MDY",
            .day_first => "DMY",
            .year_first => "YMD",
        };
    }
};

// ── Dates ────────────────────────────

/// A day, and what stands beside it for a time of the day. The zone has its blank with it if the
/// form has one there.
pub const Moment = struct {
    year: i32,
    month: u8,
    day: u8,
    /// Sunday is 0.
    weekday: u8,
    /// Empty for a DATE.
    time: []const u8 = "",
    zone: []const u8 = "",
};

pub fn writeMoment(out: *Writer, moment: *const Moment) Writer.Error!void {
    const is_ad = moment.year > 0;
    const year: u32 = @intCast(if (is_ad) moment.year else 1 - moment.year);
    const month = moment.month;
    const day = moment.day;
    const is_date = moment.time.len == 0;
    const is_day_first = session.order == .day_first;
    const first, const second = if (is_day_first) .{ day, month } else .{ month, day };
    switch (session.date) {
        .iso => try out.print("{d:0>4}-{d:0>2}-{d:0>2}", .{ year, month, day }),
        .sql => try out.print("{d:0>2}/{d:0>2}/{d:0>4}", .{ first, second, year }),
        .german => try out.print("{d:0>2}.{d:0>2}.{d:0>4}", .{ day, month, year }),
        .postgres => if (is_date) {
            try out.print("{d:0>2}-{d:0>2}-{d:0>4}", .{ first, second, year });
        } else {
            const month_name = time_format.month_names[month - 1][0..3];
            const weekday_name = time_format.day_names[moment.weekday][0..3];
            if (is_day_first) {
                try out.print("{s} {d:0>2} {s} ", .{ weekday_name, day, month_name });
            } else {
                try out.print("{s} {s} {d:0>2} ", .{ weekday_name, month_name, day });
            }
            try out.print("{s} {d:0>4}", .{ moment.time, year });
        },
    }
    if (!is_date and session.date != .postgres) try out.print(" {s}", .{moment.time});
    try out.writeAll(moment.zone);
    if (!is_ad) try out.writeAll(" BC");
}

// ── Intervals ────────────────────────

/// The parts of an interval, each with its own sign.
const Parts = struct {
    years: i64,
    months: i64,
    days: i64,
    hours: i64,
    minutes: i64,
    seconds: i64,
    micros: i64,

    fn of(interval: Interval) Parts {
        const time = interval.micros;
        return .{
            .years = @divTrunc(interval.months, 12),
            .months = @rem(interval.months, 12),
            .days = interval.days,
            .hours = @divTrunc(time, micros_per_hour),
            .minutes = @divTrunc(@rem(time, micros_per_hour), micros_per_minute),
            .seconds = @divTrunc(@rem(time, micros_per_minute), micros_per_second),
            .micros = @rem(time, micros_per_second),
        };
    }
};

pub fn writeInterval(out: *Writer, interval: Interval) Writer.Error!void {
    const parts: Parts = .of(interval);
    switch (session.interval) {
        .postgres => try writePostgres(out, interval, &parts),
        .postgres_verbose => try writeVerbose(out, interval, &parts),
        .sql_standard => try writeStandard(out, interval, &parts),
        .iso_8601 => try writeIso(out, interval, &parts),
    }
}

/// `1 year 2 mons 3 days 04:05:06`
fn writePostgres(out: *Writer, interval: Interval, parts: *const Parts) Writer.Error!void {
    var is_negative_before = false;
    var is_empty = true;
    const numbers = [_]i64{ parts.years, parts.months, parts.days };
    for (numbers, [_][]const u8{ "year", "mon", "day" }) |number, unit| {
        if (number == 0) continue;
        if (!is_empty) try out.writeByte(' ');
        // After a negative part, a positive one has its sign, so that it is not read as negative.
        if (is_negative_before and number > 0) try out.writeByte('+');
        try out.print("{d} {s}{s}", .{ number, unit, if (number == 1) "" else "s" });
        is_negative_before = number < 0;
        is_empty = false;
    }
    if (interval.micros == 0 and !is_empty) return;
    if (!is_empty) try out.writeByte(' ');
    if (interval.micros < 0) try out.writeByte('-');
    if (interval.micros > 0 and is_negative_before) try out.writeByte('+');
    try out.print("{d:0>2}:{d:0>2}:", .{ @abs(parts.hours), @abs(parts.minutes) });
    try writeSeconds(out, parts, .two_digits);
}

/// `@ 1 year 2 mons 3 days 4 hours 5 mins 6 secs`, with `ago` at the end if the first part is
/// negative.
fn writeVerbose(out: *Writer, interval: Interval, parts: *const Parts) Writer.Error!void {
    var is_empty = true;
    var is_ago = false;
    try out.writeByte('@');
    const numbers = [_]i64{ parts.years, parts.months, parts.days, parts.hours, parts.minutes };
    for (numbers, [_][]const u8{ "year", "mon", "day", "hour", "min" }) |number, unit| {
        if (number == 0) continue;
        if (is_empty) is_ago = number < 0;
        const shown = if (is_ago) -number else number;
        try out.print(" {d} {s}{s}", .{ shown, unit, if (shown == 1) "" else "s" });
        is_empty = false;
    }
    if (parts.seconds != 0 or parts.micros != 0) {
        const is_negative = interval.micros < 0;
        if (is_empty) is_ago = is_negative;
        try out.writeAll(if (is_negative != is_ago) " -" else " ");
        try writeSeconds(out, parts, .as_needed);
        const is_one = @abs(parts.seconds) == 1 and parts.micros == 0;
        try out.writeAll(if (is_one) " sec" else " secs");
        is_empty = false;
    }
    if (is_empty) try out.writeAll(" 0");
    if (is_ago) try out.writeAll(" ago");
}

/// `1-2`, `3 4:05:06`, or `+1-2 +3 +4:05:06` for what the standard has no form for.
fn writeStandard(out: *Writer, interval: Interval, parts: *const Parts) Writer.Error!void {
    const numbers = [_]i64{ interval.months, interval.days, interval.micros };
    const is_negative = std.mem.min(i64, &numbers) < 0;
    const is_positive = std.mem.max(i64, &numbers) > 0;
    if (!is_negative and !is_positive) return out.writeByte('0');
    const has_time = interval.days != 0 or interval.micros != 0;
    const has_form = !(is_negative and is_positive) and !(interval.months != 0 and has_time);
    if (!has_form) {
        for (numbers, 0..) |number, i| {
            if (i > 0) try out.writeByte(' ');
            try out.writeByte(if (number < 0) '-' else '+');
            switch (i) {
                0 => try out.print("{d}-{d}", .{ @abs(parts.years), @abs(parts.months) }),
                1 => try out.print("{d}", .{@abs(parts.days)}),
                else => try writeClock(out, parts),
            }
        }
        return;
    }
    if (is_negative) try out.writeByte('-');
    if (!has_time) return out.print("{d}-{d}", .{ @abs(parts.years), @abs(parts.months) });
    if (interval.days != 0) try out.print("{d} ", .{@abs(parts.days)});
    try writeClock(out, parts);
}

fn writeClock(out: *Writer, parts: *const Parts) Writer.Error!void {
    try out.print("{d}:{d:0>2}:", .{ @abs(parts.hours), @abs(parts.minutes) });
    try writeSeconds(out, parts, .two_digits);
}

/// `P1Y2M3DT4H5M6S`
fn writeIso(out: *Writer, interval: Interval, parts: *const Parts) Writer.Error!void {
    const is_empty = interval.months == 0 and interval.days == 0 and interval.micros == 0;
    if (is_empty) return out.writeAll("PT0S");
    try out.writeByte('P');
    for ([_]i64{ parts.years, parts.months, parts.days }, "YMD") |number, unit| {
        if (number != 0) try out.print("{d}{c}", .{ number, unit });
    }
    if (interval.micros == 0) return;
    try out.writeByte('T');
    for ([_]i64{ parts.hours, parts.minutes }, "HM") |number, unit| {
        if (number != 0) try out.print("{d}{c}", .{ number, unit });
    }
    if (parts.seconds == 0 and parts.micros == 0) return;
    if (interval.micros < 0) try out.writeByte('-');
    try writeSeconds(out, parts, .as_needed);
    try out.writeByte('S');
}

/// The seconds without their sign, and the fraction if there is one.
fn writeSeconds(
    out: *Writer,
    parts: *const Parts,
    width: enum { two_digits, as_needed },
) Writer.Error!void {
    const seconds = @abs(parts.seconds);
    switch (width) {
        .two_digits => try out.print("{d:0>2}", .{seconds}),
        .as_needed => try out.print("{d}", .{seconds}),
    }
    if (parts.micros == 0) return;
    var buffer: [6]u8 = undefined;
    const digits = std.fmt.bufPrint(&buffer, "{d:0>6}", .{@abs(parts.micros)}) catch
        unreachable; // SAFETY: there are less than a million of them.
    try out.print(".{s}", .{std.mem.trimEnd(u8, digits, "0")});
}

// ── Bytes ────────────────────────────

pub fn writeBytes(out: *Writer, bytes: []const u8) Writer.Error!void {
    switch (session.bytes) {
        .hex => try out.print("\\x{x}", .{bytes}),
        .escape => for (bytes) |byte| switch (byte) {
            '\\' => try out.writeAll("\\\\"),
            ' '...'\\' - 1, '\\' + 1...'~' => try out.writeByte(byte),
            else => try out.print("\\{o:0>3}", .{byte}),
        },
    }
}

const testing = std.testing;

fn expectInterval(interval: Interval, texts: [4][]const u8) !void {
    const before = session;
    defer session = before;
    for (std.enums.values(IntervalForm), texts) |form, text| {
        session.interval = form;
        var buffer: [100]u8 = undefined;
        var out: Writer = .fixed(&buffer);
        try writeInterval(&out, interval);
        try testing.expectEqualStrings(text, out.buffered());
    }
}

test "an interval in each style" {
    const clock = 4 * micros_per_hour + 5 * micros_per_minute + 6 * micros_per_second;
    try expectInterval(.{ .months = 14, .days = 3, .micros = clock }, .{
        "1 year 2 mons 3 days 04:05:06",
        "@ 1 year 2 mons 3 days 4 hours 5 mins 6 secs",
        "+1-2 +3 +4:05:06",
        "P1Y2M3DT4H5M6S",
    });
    try expectInterval(.{ .months = -14, .days = 3, .micros = -clock - 789_000 }, .{
        "-1 years -2 mons +3 days -04:05:06.789",
        "@ 1 year 2 mons -3 days 4 hours 5 mins 6.789 secs ago",
        "-1-2 +3 -4:05:06.789",
        "P-1Y-2M3DT-4H-5M-6.789S",
    });
    try expectInterval(.{ .months = 0, .days = 0, .micros = 0 }, .{
        "00:00:00", "@ 0", "0", "PT0S",
    });
    try expectInterval(.{ .months = 0, .days = 0, .micros = -500_000 }, .{
        "-00:00:00.5", "@ 0.5 secs ago", "-0:00:00.5", "PT-0.5S",
    });
}

test "DateStyle has a form and an order" {
    const usual: DateStyle = .{};
    const cases = [_]struct { []const u8, []const u8 }{
        .{ "ISO", "ISO, MDY" },           .{ "dmy", "ISO, DMY" },
        .{ "German", "German, DMY" },     .{ "ymd, german", "German, YMD" },
        .{ "SQL, European", "SQL, DMY" }, .{ "postgresql", "Postgres, MDY" },
        .{ "default", "ISO, MDY" },
    };
    for (cases) |case| {
        try testing.expectEqualStrings(case[1], DateStyle.parse(case[0], usual).?.name());
    }
    const day_first = DateStyle.parse("dmy", usual).?;
    try testing.expectEqualStrings("SQL, DMY", DateStyle.parse("sql", day_first).?.name());
    for ([_][]const u8{ "", "iso, sql", "mdy, dmy", "iso;", "julian" }) |text| {
        try testing.expectEqual(null, DateStyle.parse(text, usual));
    }
}

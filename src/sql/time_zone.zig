//! Time zones: how far the clocks of a place are ahead of UTC at a moment.
//!
//! `time_zones.bin` has the rules of all places, from the tz database. So the answers do not depend
//! on the files of the machine, and each server of a cluster has the same ones. A new release of
//! Silica has the rules of its time, as one of PostgreSQL does. `tools/time_zones.py` makes the
//! file. Besides these names, a zone can be `UTC+9` or `EST5EDT,M3.2.0,M11.1.0`, as POSIX has it.
//! Such a number counts to the west, where a number in a time counts to the east.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const abbreviations = @import("time_zone_abbreviations.zig");
const calendar = @import("calendar.zig");
const cast = @import("cast.zig");
const infinity = @import("infinity.zig");

const micros_per_second = calendar.micros_per_second;
const seconds_per_day = 24 * 60 * 60;

/// The zone of the session whose statement this thread runs. Whoever runs a statement or reads its
/// rows sets it first. PostgreSQL has a global variable for it too: every text of a TIMESTAMPTZ
/// depends on it, in functions, arrays and JSON, and so does every CAST and comparison between a
/// TIMESTAMPTZ and a time without a zone.
pub threadlocal var session: Zone = .utc;

/// A moment in the zone of the session, in microseconds. This is what clocks show there.
pub fn localOf(instant: i64) error{ValueOutOfRange}!i64 {
    return session.localOf(instant);
}

/// The moment when clocks in the zone of the session show a time.
pub fn instantOf(local: i64) error{ValueOutOfRange}!i64 {
    return session.instantOf(local);
}

/// How far the clocks that a text names are ahead of UTC when they show a time, in seconds. The
/// name is that of a zone, or one such as EST. Null if it is neither.
pub fn offsetOf(name: []const u8, local_s: i64) ?i32 {
    if (abbreviations.clockOf(name, local_s, .local)) |clock| return clock.offset_s;
    const zone = Zone.find(name) orelse return null;
    return zone.clockOfLocal(local_s).offset_s;
}

/// Whether a name is one such as EST, which says how far a clock is ahead of UTC, not where it is.
pub fn isAbbreviation(name: []const u8) bool {
    return abbreviations.clockOf(name, 0, .local) != null;
}

pub const Zone = struct {
    /// The changes of the clocks that are in the file.
    changes: Changes,
    /// For all times after these changes.
    rule: Rule,

    pub const utc: Zone = fixed(0, "UTC");

    /// A zone whose clocks never change.
    pub fn fixed(offset_s: i32, abbreviation: []const u8) Zone {
        assert(@abs(offset_s) <= offset_s_max);
        const clock: Clock = .{ .offset_s = offset_s, .abbreviation = .of(abbreviation) };
        return .{ .changes = .none, .rule = .{ .standard = clock, .summer = null } };
    }

    /// A zone with a number of hours to the east for its name, such as `+05:30`.
    pub fn ofOffset(offset_s: i32) Zone {
        var buffer: [offset_text_max]u8 = undefined;
        return .fixed(offset_s, writeOffset(&buffer, offset_s, .shortest));
    }

    /// The zone with the name, in any case. Null if there is none.
    pub fn find(name: []const u8) ?Zone {
        if (Names.find(name)) |index| return .ofBlock(Names.block(index));
        return .{ .changes = .none, .rule = Rule.parse(name) orelse return null };
    }

    /// The one of `Names.at(index)`.
    pub fn at(index: usize) Zone {
        return .ofBlock(Names.block(index));
    }

    fn ofBlock(block: []const u8) Zone {
        const changes, const footer = Changes.parse(block);
        // SAFETY: a test reads the zones of all names. All have a rule for the times to come.
        return .{ .changes = changes, .rule = Rule.parse(footer) orelse unreachable };
    }

    pub fn isUtc(zone: *const Zone) bool {
        return zone.hasOneClock() and zone.rule.standard.offset_s == 0;
    }

    pub fn hasOneClock(zone: *const Zone) bool {
        return zone.changes.count() == 0 and zone.rule.summer == null;
    }

    /// Whether the times that clocks in the zone show before and after a moment, in microseconds
    /// since 1970, are before and after that moment too. That is not so when the clocks have just
    /// gone forward: 02:30, which they never show, counts as 03:30, and so comes after 03:00.
    pub fn keepsOrderAt(zone: *const Zone, instant: i64) bool {
        const instant_s = @divFloor(instant, micros_per_second);
        const next = zone.changeAfter(instant_s -| 2 * seconds_per_day) orelse return true;
        return next.at_s > instant_s +| 2 * seconds_per_day;
    }

    pub fn clockAt(zone: *const Zone, instant_s: i64) Clock {
        const next = zone.changes.after(instant_s) orelse return zone.rule.clockAt(instant_s);
        return zone.changes.clockBefore(next);
    }

    /// A moment, in microseconds since 1970, as clocks in the zone show it.
    pub fn localOf(zone: *const Zone, instant: i64) error{ValueOutOfRange}!i64 {
        if (infinity.is(instant)) return instant;
        const clock = zone.clockAt(@divFloor(instant, micros_per_second));
        const local = std.math.add(i64, instant, clock.offset()) catch
            return error.ValueOutOfRange;
        return if (infinity.is(local)) error.ValueOutOfRange else local;
    }

    /// The moment when clocks in the zone show a time.
    pub fn instantOf(zone: *const Zone, local: i64) error{ValueOutOfRange}!i64 {
        if (infinity.is(local)) return local;
        const clock = zone.clockOfLocal(@divFloor(local, micros_per_second));
        return cast.inRange(std.math.sub(i64, local, clock.offset()) catch
            return error.ValueOutOfRange);
    }

    /// The clock that shows a time. When the clocks go forward, there is an hour that they never
    /// show: this counts as if they had not gone forward yet. When they go back, they show an hour
    /// twice, and the second one counts. That is how PostgreSQL has it.
    pub fn clockOfLocal(zone: *const Zone, local_s: i64) Clock {
        // No clock is a day away from UTC, and no zone changes its clocks twice in two days.
        const next = zone.changeAfter(local_s -| seconds_per_day) orelse
            return zone.clockAt(local_s);
        const by_old = local_s - next.before.offset_s;
        const by_new = local_s - next.after.offset_s;
        if (by_old < next.at_s and by_new < next.at_s) return next.before;
        if (by_old > next.at_s and by_new >= next.at_s) return next.after;
        return if (by_old > by_new) next.before else next.after;
    }

    /// The first time after a moment when the clocks change.
    fn changeAfter(zone: *const Zone, instant_s: i64) ?Change {
        const next = zone.changes.after(instant_s) orelse return zone.rule.changeAfter(instant_s);
        return .{
            .at_s = zone.changes.time(next),
            .before = zone.changes.clockBefore(next),
            .after = zone.changes.clockBefore(next + 1),
        };
    }

    /// The clock that an abbreviation names at a time, such as MSK, whose offset has changed. That
    /// is the last one with the name before the time, or else the first one after it.
    pub fn clockNamed(zone: *const Zone, abbreviation: []const u8, instant_s: i64) ?Clock {
        const changes = &zone.changes;
        const next = changes.after(instant_s) orelse changes.count();
        var before = next + 1;
        while (before > 0) {
            before -= 1;
            const clock = changes.clockBefore(before);
            if (std.ascii.eqlIgnoreCase(clock.abbreviation.text(), abbreviation)) return clock;
        }
        for (next + 1..changes.count() + 1) |later| {
            const clock = changes.clockBefore(later);
            if (std.ascii.eqlIgnoreCase(clock.abbreviation.text(), abbreviation)) return clock;
        }
        return null;
    }
};

/// What the clocks of a zone show for some time.
pub const Clock = struct {
    /// How far they are ahead of UTC.
    offset_s: i32,
    abbreviation: Abbreviation,
    is_summer: bool = false,

    pub fn offset(clock: *const Clock) i64 {
        return @as(i64, clock.offset_s) * micros_per_second;
    }
};

const Abbreviation = struct {
    len: u8,
    bytes: [bytes_max]u8,

    const bytes_max = 15;

    pub fn of(name: []const u8) Abbreviation {
        assert(name.len <= bytes_max);
        var result: Abbreviation = .{ .len = @intCast(name.len), .bytes = @splat(0) };
        @memcpy(result.bytes[0..name.len], name);
        return result;
    }

    pub fn text(abbreviation: *const Abbreviation) []const u8 {
        return abbreviation.bytes[0..abbreviation.len];
    }
};

const Change = struct { at_s: i64, before: Clock, after: Clock };

// ── The file ────────────────────────

const file = @embedFile("time_zones.bin");

fn readInt(comptime Int: type, bytes: []const u8, at: usize) Int {
    return std.mem.readInt(Int, bytes[at..][0..@sizeOf(Int)], .big);
}

fn textAt(at: usize) []const u8 {
    return file[at + 1 ..][0..file[at]];
}

/// The release of the tz database, such as `2026f`.
pub fn version() []const u8 {
    return textAt(0);
}

/// The names of the zones in the file, in the order of their texts in lower case.
pub const Names = struct {
    fn start() usize {
        return 1 + version().len + 2;
    }

    pub fn count() usize {
        return readInt(u16, file, 1 + version().len);
    }

    pub fn at(index: usize) []const u8 {
        assert(index < count());
        return textAt(readInt(u32, file, start() + index * 8));
    }

    fn block(index: usize) []const u8 {
        assert(index < count());
        return file[readInt(u32, file, start() + index * 8 + 4)..];
    }

    pub fn find(name: []const u8) ?usize {
        var low: usize = 0;
        var high = count();
        while (low < high) {
            const middle = low + (high - low) / 2;
            switch (std.ascii.orderIgnoreCase(at(middle), name)) {
                .lt => low = middle + 1,
                .gt => high = middle,
                .eq => return middle,
            }
        }
        return null;
    }
};

/// The part of a TZif file with the times when the clocks changed. RFC 9636 has the format.
const Changes = struct {
    /// Seconds since 1970, with 8 bytes for each.
    times: []const u8,
    /// The number of the clock after each of them.
    clocks: []const u8,
    /// Six bytes for each clock: the offset, whether it is summer, and where its name begins.
    kinds: []const u8,
    names: []const u8,

    const none: Changes = .{ .times = "", .clocks = "", .kinds = "", .names = "" };

    /// Also gives the footer, which has the rule for the times to come.
    fn parse(block: []const u8) struct { Changes, []const u8 } {
        const header = 44;
        assert(std.mem.startsWith(u8, block, "TZif"));
        const time_count = readInt(u32, block, 32);
        const kind_count = readInt(u32, block, 36);
        const byte_count = readInt(u32, block, 40);
        assert(readInt(u32, block, 28) == 0); // No leap seconds.
        const clocks_start = header + time_count * 8;
        const kinds_start = clocks_start + time_count;
        const names_start = kinds_start + kind_count * 6;
        // How the source has written the times says nothing here.
        const flag_count = readInt(u32, block, 20) + readInt(u32, block, 24);
        const footer = block[names_start + byte_count + flag_count ..];
        assert(footer[0] == '\n');
        const changes: Changes = .{
            .times = block[header..clocks_start],
            .clocks = block[clocks_start..kinds_start],
            .kinds = block[kinds_start..names_start],
            .names = block[names_start..][0..byte_count],
        };
        return .{ changes, footer[1..std.mem.findScalarPos(u8, footer, 1, '\n').?] };
    }

    fn count(changes: *const Changes) usize {
        return changes.clocks.len;
    }

    fn time(changes: *const Changes, index: usize) i64 {
        return readInt(i64, changes.times, index * 8);
    }

    /// The first change after a moment. Null behind the last one, where the rule counts.
    fn after(changes: *const Changes, instant_s: i64) ?usize {
        var low: usize = 0;
        var high = changes.count();
        while (low < high) {
            const middle = low + (high - low) / 2;
            if (changes.time(middle) > instant_s) high = middle else low = middle + 1;
        }
        return if (low == changes.count()) null else low;
    }

    /// The clock up to a change. Before the first one, that is the first in the file.
    fn clockBefore(changes: *const Changes, index: usize) Clock {
        const kind: usize = if (index == 0) 0 else changes.clocks[index - 1];
        const name_start = changes.kinds[kind * 6 + 5];
        const name = std.mem.sliceTo(changes.names[name_start..], 0);
        return .{
            .offset_s = readInt(i32, changes.kinds, kind * 6),
            .is_summer = changes.kinds[kind * 6 + 4] != 0,
            .abbreviation = .of(name),
        };
    }
};

// ── Rules ────────────────────────────

/// When the clocks change in each year to come, as the variable TZ of POSIX has it.
const Rule = struct {
    standard: Clock,
    summer: ?Summer,

    const Summer = struct { clock: Clock, start: Day, end: Day };

    /// The day of a change, and the time of it on the clocks before it.
    const Day = struct {
        kind: enum {
            /// `M3.2.0`: the second Sunday of March. The week 5 has the last one of the month.
            weekday,
            /// `J60`: March 1, in each year.
            without_leap_day,
            /// `59`: the days since January 1.
            with_leap_day,
        },
        month: u8 = 0,
        week: u8 = 0,
        day: u16,
        time_s: i32,

        /// The seconds from 1970 to the day in a year, by the clocks of the place.
        fn of(day: Day, year: i32) i64 {
            const days: i64 = switch (day.kind) {
                .weekday => weekday: {
                    const first = cast.dateToDays(year, day.month, 1);
                    const until = @mod(@as(i64, day.day) - calendar.weekday(first), 7);
                    const length = cast.daysInMonth(day.month, year);
                    const days = until + (@as(i64, day.week) - 1) * 7;
                    break :weekday first + if (days < length) days else days - 7;
                },
                .without_leap_day => days: {
                    const is_leap = cast.daysInMonth(2, year) == 29;
                    const january = cast.dateToDays(year, 1, 1);
                    break :days @as(i64, january) + day.day - 1 +
                        @intFromBool(is_leap and day.day >= 60);
                },
                .with_leap_day => @as(i64, cast.dateToDays(year, 1, 1)) + day.day,
            };
            return days * seconds_per_day + day.time_s;
        }
    };

    fn clockAt(rule: *const Rule, instant_s: i64) Clock {
        const next = rule.changeAfter(instant_s) orelse return rule.standard;
        return next.before;
    }

    fn changeAfter(rule: *const Rule, instant_s: i64) ?Change {
        const summer = rule.summer orelse return null;
        const day = std.math.clamp(@divFloor(instant_s, seconds_per_day), day_min, day_max);
        const year = cast.daysToDate(@intCast(day)).year;
        var result: ?Change = null;
        // By the clocks of the place, it can be the year before or after.
        for ([_]i32{ year - 1, year, year + 1 }) |near| {
            const start: Change = .{
                .at_s = summer.start.of(near) - rule.standard.offset_s,
                .before = rule.standard,
                .after = summer.clock,
            };
            const end: Change = .{
                .at_s = summer.end.of(near) - summer.clock.offset_s,
                .before = summer.clock,
                .after = rule.standard,
            };
            for ([_]Change{ start, end }) |change| {
                if (change.at_s <= instant_s) continue;
                if (result == null or change.at_s < result.?.at_s) result = change;
            }
        }
        return result;
    }

    /// The days of the times that a TIMESTAMP can have, with a year on each side.
    const day_min = -2_500_000;
    const day_max = 107_000_000;

    fn parse(text: []const u8) ?Rule {
        var reader: Reader = .{ .text = text };
        const standard = reader.takeClock() orelse return null;
        if (reader.isAtEnd()) return .{ .standard = standard, .summer = null };
        const summer = reader.takeSummer(&standard) orelse return null;
        // Without days, the rule of the United States counts, as in the C library.
        const days = if (reader.isAtEnd()) ",M3.2.0,M11.1.0" else reader.text[reader.at..];
        reader = .{ .text = days };
        if (!reader.take(',')) return null;
        const start = reader.takeDay() orelse return null;
        if (!reader.take(',')) return null;
        const end = reader.takeDay() orelse return null;
        if (!reader.isAtEnd()) return null;
        return .{
            .standard = standard,
            .summer = .{ .clock = summer, .start = start, .end = end },
        };
    }
};

/// The farthest that a clock can be from UTC. PostgreSQL has the same end.
pub const offset_s_max = 168 * 60 * 60 - 1;

const Reader = struct {
    text: []const u8,
    at: usize = 0,

    fn isAtEnd(reader: *const Reader) bool {
        return reader.at == reader.text.len;
    }

    fn peek(reader: *const Reader) u8 {
        return if (reader.isAtEnd()) 0 else reader.text[reader.at];
    }

    fn take(reader: *Reader, byte: u8) bool {
        if (reader.isAtEnd() or reader.peek() != byte) return false;
        reader.at += 1;
        return true;
    }

    fn startsNumber(reader: *const Reader) bool {
        return switch (reader.peek()) {
            '+', '-', '0'...'9' => true,
            else => false,
        };
    }

    /// The name of a clock, which can be empty, and its hours to the west.
    fn takeClock(reader: *Reader) ?Clock {
        const name: Abbreviation = if (reader.startsNumber()) .of("") else reader.takeName() orelse
            return null;
        const west_s = reader.takeSeconds() orelse return null;
        return .{ .offset_s = -west_s, .abbreviation = name };
    }

    /// Summer time is an hour ahead if the text does not say how far it is.
    fn takeSummer(reader: *Reader, standard: *const Clock) ?Clock {
        const name = reader.takeName() orelse return null;
        const offset_s = if (reader.isAtEnd() or reader.peek() == ',')
            standard.offset_s + 60 * 60
        else
            -(reader.takeSeconds() orelse return null);
        return .{ .offset_s = offset_s, .abbreviation = name, .is_summer = true };
    }

    /// Letters, or other characters in `<` and `>`.
    fn takeName(reader: *Reader) ?Abbreviation {
        const has_brackets = reader.take('<');
        const start = reader.at;
        while (!reader.isAtEnd()) : (reader.at += 1) {
            const byte = reader.peek();
            if (if (has_brackets) byte == '>' else !std.ascii.isAlphabetic(byte)) break;
        }
        const found = reader.text[start..reader.at];
        if (has_brackets and !reader.take('>')) return null;
        if (found.len == 0 or found.len > Abbreviation.bytes_max) return null;
        return .of(found);
    }

    /// `[+-]hh[:mm[:ss]]`
    fn takeSeconds(reader: *Reader) ?i32 {
        const is_negative = reader.take('-');
        if (!is_negative) _ = reader.take('+');
        var sum = (reader.takeNumber(167) orelse return null) * 60 * 60;
        if (reader.take(':')) {
            sum += (reader.takeNumber(59) orelse return null) * 60;
            if (reader.take(':')) sum += reader.takeNumber(59) orelse return null;
        }
        return if (is_negative) -sum else sum;
    }

    fn takeNumber(reader: *Reader, max: i32) ?i32 {
        const start = reader.at;
        while (std.ascii.isDigit(reader.peek())) reader.at += 1;
        const result = std.fmt.parseInt(i32, reader.text[start..reader.at], 10) catch return null;
        return if (result > max) null else result;
    }

    fn takeDay(reader: *Reader) ?Rule.Day {
        var result: Rule.Day = if (reader.take('M')) weekday: {
            const month = reader.takeNumber(12) orelse return null;
            if (!reader.take('.')) return null;
            const week = reader.takeNumber(5) orelse return null;
            if (!reader.take('.')) return null;
            const weekday = reader.takeNumber(6) orelse return null;
            if (month == 0 or week == 0) return null;
            break :weekday .{
                .kind = .weekday,
                .month = @intCast(month),
                .week = @intCast(week),
                .day = @intCast(weekday),
                .time_s = 0,
            };
        } else if (reader.take('J')) without: {
            const number = reader.takeNumber(365) orelse return null;
            if (number == 0) return null;
            break :without .{ .kind = .without_leap_day, .day = @intCast(number), .time_s = 0 };
        } else .{
            .kind = .with_leap_day,
            .day = @intCast(reader.takeNumber(365) orelse return null),
            .time_s = 0,
        };
        result.time_s = 2 * 60 * 60;
        if (reader.take('/')) result.time_s = reader.takeSeconds() orelse return null;
        return result;
    }
};

// ── Texts ──────────────────────────

pub const offset_text_max = "+167:59:59".len;

pub const OffsetForm = enum {
    /// `+09`, with minutes and seconds only where there are some, as a TIMESTAMPTZ has it.
    shortest,
    /// `+09:00`, as JSON has it.
    with_minutes,
};

/// How far a zone is ahead of UTC, as a time shows it.
pub fn writeOffset(buffer: *[offset_text_max]u8, offset_s: i32, form: OffsetForm) []const u8 {
    assert(@abs(offset_s) <= offset_s_max);
    var writer: std.Io.Writer = .fixed(buffer);
    const total = @abs(offset_s);
    const sign: u8 = if (offset_s < 0) '-' else '+';
    // SAFETY: the buffer has room for the longest one.
    writer.print("{c}{d:0>2}", .{ sign, total / 3600 }) catch unreachable;
    if (total % 3600 != 0 or form == .with_minutes) {
        writer.print(":{d:0>2}", .{total / 60 % 60}) catch unreachable; // SAFETY: the same.
    }
    if (total % 60 != 0) {
        writer.print(":{d:0>2}", .{total % 60}) catch unreachable; // SAFETY: the same.
    }
    return writer.buffered();
}

/// What SHOW prints for a zone that SET names, or null if there is no such zone. A number is one
/// of hours to the east, and gets a name in the form of POSIX, `<+09>-09`. Caller owns the result.
pub fn canonicalName(gpa: Allocator, text: []const u8) error{OutOfMemory}!?[]u8 {
    if (Names.find(text)) |index| return try gpa.dupe(u8, Names.at(index));
    if (std.fmt.parseFloat(f64, text)) |hours| {
        const offset_s = hours * 60 * 60;
        if (!(@abs(offset_s) <= offset_s_max)) return null; // NaN too.
        return try nameOfOffset(gpa, @trunc(offset_s));
    } else |_| {}
    const name = try gpa.dupe(u8, text);
    errdefer gpa.free(name);
    if (Zone.find(name) == null) {
        gpa.free(name);
        return null;
    }
    for (name) |*byte| byte.* = std.ascii.toUpper(byte.*);
    return name;
}

/// The name of a zone that is so far ahead of UTC. In its second part, the sign is the other one.
pub fn nameOfOffset(gpa: Allocator, offset_s: i32) error{OutOfMemory}![]u8 {
    var buffers: [2][offset_text_max]u8 = undefined;
    const east = writeOffset(&buffers[0], offset_s, .shortest);
    const west = writeOffset(&buffers[1], -offset_s, .shortest);
    // PostgreSQL writes -00 behind +00.
    const sign: u8 = if (offset_s < 0) '+' else '-';
    return std.fmt.allocPrint(gpa, "<{s}>{c}{s}", .{ east, sign, west[1..] });
}

// ── Tests ────────────────────────────

const testing = std.testing;

test "every zone of the file can be read, and has its name in any case" {
    try testing.expect(Names.count() > 500);
    var name: [64]u8 = undefined;
    for (0..Names.count()) |i| {
        const upper = std.ascii.upperString(&name, Names.at(i));
        try testing.expectEqual(i, Names.find(upper));
        const zone: Zone = .at(i);
        var year: i32 = 1850;
        while (year < 2150) : (year += 5) {
            const clock = zone.clockAt(cast.dateToDays(year, 7, 1) * @as(i64, seconds_per_day));
            try testing.expect(@abs(clock.offset_s) < 24 * 60 * 60);
        }
    }
}

test "the order of times without a zone is that of their moments, but for the days of a change" {
    const minute = 60 * micros_per_second;
    const day = 24 * 60 * minute;
    // The clocks of New York go forward and back, and Samoa left out December 30.
    for ([_]struct { []const u8, i64, bool }{
        .{ "America/New_York", cast.dateToDays(2024, 3, 10) * @as(i64, day), false },
        .{ "America/New_York", cast.dateToDays(2024, 11, 3) * @as(i64, day), false },
        .{ "Pacific/Apia", cast.dateToDays(2011, 12, 30) * @as(i64, day), false },
        .{ "America/New_York", cast.dateToDays(2024, 7, 1) * @as(i64, day), true },
        .{ "Asia/Seoul", cast.dateToDays(2024, 3, 10) * @as(i64, day), true },
    }) |case| {
        const name, const middle, const keeps_order = case;
        const zone = Zone.find(name).?;
        try testing.expectEqual(keeps_order, zone.keepsOrderAt(middle));
        var instant = middle - 4 * day;
        while (instant < middle + 4 * day) : (instant += 45 * minute) {
            if (!zone.keepsOrderAt(instant)) continue;
            const border = try zone.localOf(instant);
            var local = instant - 3 * day;
            while (local < instant + 3 * day) : (local += 30 * minute) {
                const is_before = try zone.instantOf(local) <= instant;
                try testing.expectEqual(is_before, local <= border);
            }
        }
    }
}

test "rules in the form of POSIX" {
    const summer = cast.dateToDays(2024, 7, 1) * @as(i64, seconds_per_day);
    const winter = cast.dateToDays(2024, 1, 1) * @as(i64, seconds_per_day);
    for ([_]struct { []const u8, i32, i32 }{
        .{ "KST-9", 9 * 3600, 9 * 3600 },
        .{ "<+0530>-5:30", 19800, 19800 },
        .{ "EST5EDT", -5 * 3600, -4 * 3600 },
        .{ "EST5EDT,M3.2.0,M11.1.0", -5 * 3600, -4 * 3600 },
        .{ "EST5EDT4,J60,J300", -5 * 3600, -4 * 3600 },
        .{ "EST5EDT4,59/1,299/3:30", -5 * 3600, -4 * 3600 },
        .{ "<-02>2<-01>,M3.5.0/-1,M10.5.0/0", -2 * 3600, -1 * 3600 },
        .{ "NZST-12NZDT,M9.5.0,M4.1.0/3", 13 * 3600, 12 * 3600 },
    }) |case| {
        const text, const in_winter, const in_summer = case;
        const rule = Rule.parse(text).?;
        try testing.expectEqual(in_winter, rule.clockAt(winter).offset_s);
        try testing.expectEqual(in_summer, rule.clockAt(summer).offset_s);
    }
    for ([_][]const u8{
        "",                  "KST",               "KST9+",         "KST-",
        "KST-9:",            "KST-9:60",          "KST-168",       "<KST-9",
        "<>-9",              "EST5EDT,",          "EST5EDT,M3.2",  "EST5EDT,M3.2.0",
        "EST5EDT,J0,J5",     "EST5EDT,M0.1.0,J5", "EST5EDT,366,1", "EST5EDT,M3.2.0,M11.1.0 ",
        "ABCDEFGHIJKLMNOP1", "EST5EDT4x,J1,J2",
    }) |text| try testing.expectEqual(null, Rule.parse(text));
}

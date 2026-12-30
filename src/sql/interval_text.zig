//! Reads the texts of intervals, in all the ways in which PostgreSQL lets somebody write them:
//! `1 day 02:03`, `@ 1 minute ago`, `1-2` for years and months, and `P1Y2M3DT4H5M6S` of ISO 8601.
//!
//! The words are read from the last one to the first, because the unit stands behind its number. A
//! number without one has the unit before that of the number behind it, as in `5 04:05`, and the
//! last number is seconds.

const std = @import("std");
const isDigit = std.ascii.isDigit;

const halfToEven = @import("arithmetic.zig").halfToEven;
const reason = @import("reason.zig");
const text_style = @import("text_style.zig");
const time_text = @import("time_text.zig");
pub const Error = time_text.Error;
const Field = time_text.Field;
const Fields = time_text.Fields;
const Interval = @import("executor.zig").Value.Interval;

const micros_per_second: i64 = 1_000_000;
const micros_per_minute: i64 = 60 * micros_per_second;
const micros_per_hour: i64 = 60 * micros_per_minute;
const micros_per_day: i64 = 24 * micros_per_hour;
const days_per_month = 30;

pub const Unit = enum {
    microsecond,
    millisecond,
    second,
    minute,
    hour,
    day,
    week,
    month,
    year,
    decade,
    century,
    millennium,

    /// Only the first ten characters of a unit count, as in PostgreSQL.
    const size_max = 10;

    fn named(word: []const u8) ?Unit {
        return names.get(word[0..@min(word.len, size_max)]);
    }

    const names: std.StaticStringMap(Unit) = .initComptime(words: {
        @setEvalBranchQuota(10_000);
        const lists: std.EnumArray(Unit, []const u8) = .init(.{
            .microsecond = "us usec usecs useconds microsecon",
            .millisecond = "ms msec msecs mseconds millisecon",
            .second = "s sec secs second seconds",
            .minute = "m min mins minute minutes",
            .hour = "h hr hrs hour hours",
            .day = "d day days",
            .week = "w week weeks",
            .month = "mon mons month months",
            .year = "y yr yrs year years",
            .decade = "dec decs decade decades",
            .century = "c cent century centuries",
            .millennium = "mil mils millennium millennia",
        });
        var words: []const struct { []const u8, Unit } = &.{};
        for (std.enums.values(Unit)) |unit| {
            var list = std.mem.splitScalar(u8, lists.get(unit), ' ');
            while (list.next()) |word| words = words ++ .{.{ word, unit }};
        }
        break :words words;
    });
};

const Units = std.EnumSet(Unit);
const clock_units: Units = .initMany(&.{ .hour, .minute, .second, .millisecond, .microsecond });

/// Which units an INTERVAL can have, as in `INTERVAL DAY TO MINUTE`. The bits are those of
/// `pg_attribute.atttypmod`.
pub const Range = packed struct(u16) {
    none: bool = false,
    month: bool = false,
    year: bool = false,
    day: bool = false,
    others: u6 = 0,
    hour: bool = false,
    minute: bool = false,
    second: bool = false,
    rest: u3 = 0,

    /// All units, for an INTERVAL that says nothing.
    pub const all = 0x7fff;

    /// From one unit to another one. The larger one comes first.
    pub fn of(first: Unit, last: Unit) ?Range {
        var range: Range = .{};
        var is_in = false;
        for ([_]Unit{ .year, .month, .day, .hour, .minute, .second }) |unit| {
            if (unit == first) is_in = true;
            if (is_in) range.add(unit);
            if (unit == last) break;
        }
        // A month has no number of days.
        const has_both = (range.year or range.month) and (range.day or range.hour);
        return if (!is_in or has_both) null else range;
    }

    fn add(range: *Range, unit: Unit) void {
        switch (unit) {
            .year => range.year = true,
            .month => range.month = true,
            .day => range.day = true,
            .hour => range.hour = true,
            .minute => range.minute = true,
            .second => range.second = true,
            else => unreachable, // SAFETY: a range has one of these at each end.
        }
    }

    /// The smallest unit of the range. It is also that of a number without one.
    pub fn smallest(range: Range) Unit {
        if (range.second) return .second;
        if (range.minute) return .minute;
        if (range.hour) return .hour;
        if (range.day) return .day;
        return if (range.month) .month else .year;
    }

    /// ` day to minute`, as `format_type` has it.
    pub fn write(range: Range, out: *std.Io.Writer) std.Io.Writer.Error!void {
        const units = [_]Unit{ .year, .month, .day, .hour, .minute, .second };
        const has = [_]bool{
            range.year, range.month, range.day, range.hour, range.minute, range.second,
        };
        const first = for (units, has) |unit, is_in| {
            if (is_in) break unit;
        } else return;
        try out.print(" {t}", .{first});
        if (first != range.smallest()) try out.print(" to {t}", .{range.smallest()});
    }

    /// The interval without the parts that are smaller than the range has.
    pub fn cut(range: Range, interval: Interval) Interval {
        var result = interval;
        const unit: i64 = switch (range.smallest()) {
            .year, .month => {
                if (range.smallest() == .year) result.months -= @rem(result.months, 12);
                return .{ .months = result.months, .days = 0, .micros = 0 };
            },
            .day => return .{ .months = result.months, .days = result.days, .micros = 0 },
            .hour => micros_per_hour,
            .minute => micros_per_minute,
            else => return result,
        };
        result.micros -= @rem(result.micros, unit);
        return result;
    }
};

/// `range` is that of the type, or null if it has all units.
pub fn read(text: []const u8, range: ?Range) Error!Interval {
    return readFields(text, range) catch |err| switch (err) {
        error.InvalidValue => readIso(text),
        else => err,
    };
}

fn readFields(text: []const u8, range: ?Range) Error!Interval {
    var fields: Fields = .{ .text = text };
    try fields.split();
    const all = fields.all();
    const is_standard = text_style.session.interval == .sql_standard;
    var sum: Sum = .{ .is_negative = is_standard and hasOneSign(all) };
    var given: Units = .empty;
    var unit: Unit = if (range) |own| own.smallest() else .second;
    // `10:30` is minutes and seconds in an INTERVAL MINUTE TO SECOND.
    const begins_with_minutes = if (range) |own| own.minute and own.second and !own.hour else false;
    var is_ago = false;
    var needs_number = false;
    var i = all.len;
    while (i > 0) {
        i -= 1;
        const field = all[i];
        if (field.kind == .word) {
            if (needs_number) return Error.InvalidValue;
            if (std.mem.eql(u8, field.text, "ago") and i == all.len - 1) {
                is_ago = true;
                continue;
            }
            unit = Unit.named(field.text) orelse return Error.InvalidValue;
            needs_number = true;
            continue;
        }
        const is_clock = std.mem.findScalar(u8, field.text, ':') != null;
        const taken: Units = if (is_clock) clock: {
            const has_sign = field.kind == .zone;
            const own = field.text[@intFromBool(has_sign)..];
            const read_clock = try time_text.readClock(own);
            var clock = read_clock;
            if (begins_with_minutes and std.mem.countScalar(u8, own, ':') == 1 and
                std.mem.findScalar(u8, own, '.') == null)
            {
                clock = .{
                    .hours = 0,
                    .minutes = read_clock.hours,
                    .seconds = read_clock.minutes,
                    .fraction = 0,
                };
            }
            const is_negative = sum.is_negative or has_sign and field.text[0] == '-';
            try sum.addClock(clock, if (is_negative) -1 else 1);
            unit = .day;
            break :clock clock_units;
        } else try sum.addNumber(field.text, unit);
        if (taken.contains(.month)) unit = .month; // That of `1-2`.
        if (taken.eql(.initOne(.hour))) unit = .day;
        needs_number = false;
        if (given.intersectWith(taken).count() > 0) return Error.InvalidValue;
        given.setUnion(taken);
    }
    if (given.count() == 0 or needs_number) return Error.InvalidValue;
    return sum.interval(if (is_ago) -1 else 1);
}

/// Whether only the first field has a sign, and it is a minus. In the SQL standard, that one is for
/// the whole interval: `-1 2:03:04` is less than minus one day.
fn hasOneSign(fields: []const time_text.Field) bool {
    if (fields.len == 0 or fields[0].text[0] != '-') return false;
    return for (fields[1..]) |field| {
        if (field.text[0] == '-' or field.text[0] == '+') break false;
    } else true;
}

/// The lowest number of a BIGINT has it.
const whole_max: i128 = 1 << 63;

/// The sum of the parts so far.
const Sum = struct {
    years: i128 = 0,
    months: i128 = 0,
    days: i128 = 0,
    micros: i128 = 0,
    /// Whether all parts are negative, whatever their signs are.
    is_negative: bool = false,

    fn interval(self: *const Sum, sign: i2) Error!Interval {
        for ([_]i128{ self.years, self.months }) |part| {
            if (std.math.cast(i32, sign * part) == null) return Error.ValueOutOfRange;
        }
        const months = sign * (self.years * 12 + self.months);
        return .{
            .months = std.math.cast(i32, months) orelse
                return reason.give(Error.ValueOutOfRange, "22008", "interval out of range", .{}),
            .days = std.math.cast(i32, sign * self.days) orelse return Error.ValueOutOfRange,
            .micros = std.math.cast(i64, sign * self.micros) orelse return Error.ValueOutOfRange,
        };
    }

    fn addClock(self: *Sum, clock: time_text.Clock, sign: i64) Error!void {
        if (clock.minutes > 59 or clock.seconds > 60) return Error.ValueOutOfRange;
        const seconds = (clock.hours * 60 + clock.minutes) * 60 + clock.seconds;
        self.micros += sign * (@as(i128, seconds) * micros_per_second + clock.fraction);
    }

    /// `3`, `-1.5`, or `1-2`, a year and two months. Returns which units it has given.
    fn addNumber(self: *Sum, text: []const u8, unit: Unit) Error!Units {
        const has_sign = text[0] == '-' or text[0] == '+';
        const is_negative = text[0] == '-' or self.is_negative;
        const number = text[@intFromBool(has_sign)..];
        const end = std.mem.findNone(u8, number, "0123456789") orelse number.len;
        const whole = std.fmt.parseInt(i128, if (end == 0) "0" else number[0..end], 10) catch
            return Error.ValueOutOfRange;
        const rest = number[end..];
        if (rest.len > 0 and rest[0] == '-') {
            const months = try time_text.readNumber(rest[1..]);
            if (months > 11) return Error.ValueOutOfRange;
            self.years += if (is_negative) -whole else whole;
            self.months += if (is_negative) -months else months;
            return .initOne(.month);
        }
        if (rest.len > 0 and rest[0] != '.') return Error.InvalidValue;
        if (whole > whole_max) return Error.ValueOutOfRange;
        const part = if (rest.len > 0) try time_text.readPart(rest) else 0;
        self.add(unit, if (is_negative) -whole else whole, if (is_negative) -part else part);
        if (unit == .second and part != 0) {
            return .initMany(&.{ .second, .millisecond, .microsecond });
        }
        return .initOne(unit);
    }

    /// Adds `whole + part` units. A part of a month is so many of 30 days, one of a day is a time,
    /// and one of a year has whole months.
    fn add(self: *Sum, unit: Unit, whole: i128, part: f64) void {
        switch (unit) {
            .microsecond => self.addMicros(whole, part, 1),
            .millisecond => self.addMicros(whole, part, 1000),
            .second => self.addMicros(whole, part, micros_per_second),
            .minute => self.addMicros(whole, part, micros_per_minute),
            .hour => self.addMicros(whole, part, micros_per_hour),
            .day => {
                self.days += whole;
                self.addMicros(0, part, micros_per_day);
            },
            .week => {
                self.days += whole * 7;
                self.addDays(part, 7);
            },
            .month => {
                self.months += whole;
                self.addDays(part, days_per_month);
            },
            .year => self.addYears(whole, part, 1),
            .decade => self.addYears(whole, part, 10),
            .century => self.addYears(whole, part, 100),
            .millennium => self.addYears(whole, part, 1000),
        }
    }

    fn addMicros(self: *Sum, whole: i128, part: f64, unit: i64) void {
        self.micros += whole * unit;
        const exact = part * @as(f64, @floatFromInt(unit));
        const micros = @trunc(exact);
        self.micros += @as(i64, @intFromFloat(micros));
        const rest = exact - micros;
        if (rest > 0.5) self.micros += 1;
        if (rest < -0.5) self.micros -= 1;
    }

    fn addDays(self: *Sum, part: f64, days_per_unit: f64) void {
        const exact = part * days_per_unit;
        const days = @trunc(exact);
        self.days += @as(i64, @intFromFloat(days));
        self.addMicros(0, exact - days, micros_per_day);
    }

    fn addYears(self: *Sum, whole: i128, part: f64, years_per_unit: i64) void {
        self.years += whole * years_per_unit;
        const months = part * @as(f64, @floatFromInt(years_per_unit * 12));
        self.months += @as(i64, @intFromFloat(halfToEven(months)));
    }
};

// ── ISO 8601 ─────────────────────────

/// `P1Y2M3W4DT5H6M7S`, or the form of a date and a time, `P0001-02-03T04:05:06`, also without what
/// stands between the numbers.
fn readIso(text: []const u8) Error!Interval {
    if (text.len < 2 or text[0] != 'P') return Error.InvalidValue;
    var sum: Sum = .{};
    var reader: IsoReader = .{ .text = text, .at = 1 };
    var is_time = false;
    var has_field = false;
    while (reader.peek()) |character| {
        if (character == 'T') {
            is_time = true;
            has_field = false;
            reader.at += 1;
            continue;
        }
        const number = try reader.number();
        const mark = reader.take();
        const unit: ?Unit = if (is_time) switch (mark orelse 0) {
            'H' => .hour,
            'M' => .minute,
            'S' => .second,
            else => null,
        } else switch (mark orelse 0) {
            'Y' => .year,
            'M' => .month,
            'W' => .week,
            'D' => .day,
            else => null,
        };
        if (unit) |own| {
            sum.add(own, number.whole, number.part);
            has_field = true;
            continue;
        }
        if (has_field) return Error.InvalidValue;
        // The form of a date or a time begins here, and has all of it.
        const units: [3]Unit =
            if (is_time) .{ .hour, .minute, .second } else .{ .year, .month, .day };
        if (mark == null or mark == 'T') {
            if (number.digit_count == @as(usize, if (is_time) 6 else 8)) {
                const parts = number.inTwos();
                for (units, parts) |own, whole| sum.add(own, whole, 0);
                sum.add(units[2], 0, number.part);
            } else sum.add(units[0], number.whole, number.part);
        } else {
            if (mark != @as(u8, if (is_time) ':' else '-')) return Error.InvalidValue;
            sum.add(units[0], number.whole, number.part);
            const second = try reader.number();
            sum.add(units[1], second.whole, second.part);
            if (reader.peek() == mark) {
                reader.at += 1;
                const third = try reader.number();
                sum.add(units[2], third.whole, third.part);
            }
            if (reader.peek()) |next| if (is_time or next != 'T') return Error.InvalidValue;
        }
        if (mark == 'T') is_time = true;
        has_field = false;
        if (reader.peek() == null) break;
        if (mark != 'T' and is_time) return Error.InvalidValue;
    }
    return sum.interval(1);
}

const IsoReader = struct {
    text: []const u8,
    at: usize,

    const Number = struct {
        whole: i128,
        part: f64,
        /// Before the point.
        digit_count: usize,

        /// The numbers of `20010203` or `040506`: all but the last four digits, and twice two.
        fn inTwos(self: Number) [3]i128 {
            const rest = @rem(self.whole, 10_000);
            return .{ @divTrunc(self.whole, 10_000), @divTrunc(rest, 100), @rem(rest, 100) };
        }
    };

    fn peek(self: *const IsoReader) ?u8 {
        return if (self.at < self.text.len) self.text[self.at] else null;
    }

    fn take(self: *IsoReader) ?u8 {
        const character = self.peek() orelse return null;
        self.at += 1;
        return character;
    }

    fn number(self: *IsoReader) Error!Number {
        const is_negative = self.peek() == '-';
        if (is_negative) self.at += 1;
        const start = self.at;
        self.skipDigits();
        const end = self.at;
        if (self.peek() == '.') {
            self.at += 1;
            self.skipDigits();
        }
        if (self.at <= start + @intFromBool(end == start)) return Error.InvalidValue;
        const digits = if (end == start) "0" else self.text[start..end];
        const value = if (self.skipExponent()) try self.withExponent(start) else Number{
            .whole = std.fmt.parseInt(i128, digits, 10) catch return Error.ValueOutOfRange,
            .part = if (self.at > end) try time_text.readPart(self.text[end..self.at]) else 0,
            .digit_count = end - start,
        };
        if (value.whole > whole_max) return Error.ValueOutOfRange;
        return if (!is_negative) value else .{
            .whole = -value.whole,
            .part = -value.part,
            .digit_count = value.digit_count,
        };
    }

    fn skipDigits(self: *IsoReader) void {
        while (self.peek()) |character| : (self.at += 1) if (!isDigit(character)) break;
    }

    /// The standard has none, and PostgreSQL takes `P1.5e3Y`.
    fn skipExponent(self: *IsoReader) bool {
        const start = self.at;
        if (self.peek() != 'e' and self.peek() != 'E') return false;
        self.at += 1;
        if (self.peek() == '-' or self.peek() == '+') self.at += 1;
        const digits = self.at;
        self.skipDigits();
        if (self.at > digits) return true;
        self.at = start;
        return false;
    }

    fn withExponent(self: *const IsoReader, start: usize) Error!Number {
        const real = std.fmt.parseFloat(f64, self.text[start..self.at]) catch
            return Error.InvalidValue;
        if (!(real < 0x1p63)) return Error.ValueOutOfRange;
        const whole = @trunc(real);
        return .{ .whole = @intFromFloat(whole), .part = real - whole, .digit_count = 0 };
    }
};

test "the forms of an interval" {
    const cases = [_]struct { []const u8, Interval }{
        .{ "1 day 02:03", .{ .months = 0, .days = 1, .micros = 123 * micros_per_minute } },
        .{ "@ 14 seconds ago", .{ .months = 0, .days = 0, .micros = -14 * micros_per_second } },
        .{ "1-2", .{ .months = 14, .days = 0, .micros = 0 } },
        .{ "-1 +02:03", .{ .months = 0, .days = -1, .micros = 123 * micros_per_minute } },
        .{ "1.5 months", .{ .months = 1, .days = 15, .micros = 0 } },
        .{ "P1Y2M3DT4H", .{ .months = 14, .days = 3, .micros = 4 * micros_per_hour } },
        .{ "P0001-02-03T04:00:00", .{ .months = 14, .days = 3, .micros = 4 * micros_per_hour } },
        .{ "PT", .{ .months = 0, .days = 0, .micros = 0 } },
        .{ "P00010203T040000", .{ .months = 14, .days = 3, .micros = 4 * micros_per_hour } },
    };
    for (cases) |case| try std.testing.expectEqual(case[1], try read(case[0], null));
    const wrong =
        [_][]const u8{ "", "day", "1 day 2 days", "@ 30 eons ago", "P", "P1Y1", "1 ago 2" };
    for (wrong) |text| {
        try std.testing.expectError(Error.InvalidValue, read(text, null));
    }
}

test "the range of an interval" {
    const range = Range.of(.day, .minute).?;
    try std.testing.expectEqual(1 << 3 | 1 << 10 | 1 << 11, @as(u16, @bitCast(range)));
    try std.testing.expectEqual(null, Range.of(.month, .day));
    try std.testing.expectEqual(null, Range.of(.hour, .day));
    const three_days: Interval = .{ .months = 0, .days = 3, .micros = 0 };
    try std.testing.expectEqual(three_days, try read("3", Range.of(.day, .day)));
    const short = range.cut(.{ .months = 1, .days = 2, .micros = 90 * micros_per_second });
    const wanted: Interval = .{ .months = 1, .days = 2, .micros = micros_per_minute };
    try std.testing.expectEqual(wanted, short);
}

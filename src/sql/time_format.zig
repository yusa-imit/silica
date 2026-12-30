//! `to_char` for times: a DATE, TIMESTAMP, TIME or INTERVAL in the form that a template asks for.

const std = @import("std");
const Allocator = std.mem.Allocator;

const calendar = @import("calendar.zig");
const cast = @import("cast.zig");
const infinity = @import("infinity.zig");
const reason = @import("reason.zig");
const time_function = @import("time_function.zig");
const time_template = @import("time_template.zig");
const time_zone = @import("time_zone.zig");
const Error = @import("function.zig").Error;
const Field = time_template.Field;
const Parts = calendar.Parts;
const Pattern = time_template.Pattern;
const Style = time_template.Style;
const Template = time_template.Template;
const Value = @import("executor.zig").Value;

pub const month_names = [_][]const u8{
    "January", "February", "March",     "April",   "May",      "June",
    "July",    "August",   "September", "October", "November", "December",
};

pub const day_names = [_][]const u8{
    "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
};

pub const roman_months = [_][]const u8{
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII",
};

/// `value` is one of the four types.
pub fn format(gpa: Allocator, value: Value, template_text: []const u8) Error!Value {
    // As in PostgreSQL.
    if (template_text.len == 0 or infinity.isValue(value)) return .null_value;
    const interval = time_function.intervalOf(value);
    const timestamp = if (interval == null) try time_function.timestampOf(value) else 0;
    var writer: Writer = .{
        .gpa = gpa,
        .parts = if (interval) |span| .ofInterval(span) else .ofTimestamp(timestamp),
        .days = if (interval == null) cast.daysOf(timestamp) else null,
        // As in PostgreSQL, a TIMESTAMP has no zone, and a DATE is a TIMESTAMPTZ here.
        .clock = switch (value) {
            .date, .timestamptz => try time_function.clockOf(value),
            else => null,
        },
    };
    errdefer writer.text.deinit(gpa);
    var template: Template = .{ .text = template_text };
    while (template.next()) |token| switch (token) {
        .field => |field| try writer.append(field),
        .space, .separator, .character => |text| try writer.text.appendSlice(gpa, text),
    };
    return .{ .text = try writer.text.toOwnedSlice(gpa) };
}

const Writer = struct {
    gpa: Allocator,
    parts: Parts,
    /// The day of a time. An interval has none, and patterns that ask for it are errors.
    days: ?i32,
    clock: ?time_zone.Clock,
    text: std.ArrayList(u8) = .empty,

    fn append(self: *Writer, field: Field) Error!void {
        if (self.days == null and field.pattern.needsDay()) {
            const format_ = "invalid format specification for an interval value";
            const refused = reason.give(error.InvalidArgument, "22007", format_, .{});
            reason.suggest("Intervals are not tied to specific calendar dates.", .{});
            return refused;
        }
        const parts = self.parts;
        const style = field.style;
        switch (field.pattern) {
            .fx => {},
            .era => try self.appendStyled(if (parts.year > 0) "AD" else "BC", style),
            .era_points => try self.appendStyled(if (parts.year > 0) "A.D." else "B.C.", style),
            .half_day => try self.appendStyled(if (self.isAfternoon()) "PM" else "AM", style),
            .half_day_points => {
                try self.appendStyled(if (self.isAfternoon()) "P.M." else "A.M.", style);
            },
            .month_name => try self.appendName(self.monthName(), 9, field),
            .month_name_short => try self.appendName(self.monthName()[0..3], 3, field),
            .day_name => try self.appendName(self.dayName(), 9, field),
            .day_name_short => try self.appendName(self.dayName()[0..3], 3, field),
            .roman_month => if (self.romanMonth()) |month| try self.appendName(month, 4, field),
            .zone_name => if (self.clock) |*clock| {
                try self.appendStyled(clock.abbreviation.text(), style);
            },
            .zone_offset => {
                try self.appendZoneHours(field.has_fill);
                if (self.zoneMinutes() != 0) {
                    try self.text.print(self.gpa, ":{d:0>2}", .{self.zoneMinutes()});
                }
            },
            .zone_hours => try self.appendZoneHours(true),
            .zone_minutes => try self.text.print(self.gpa, "{d:0>2}", .{self.zoneMinutes()}),
            else => try self.appendNumber(field),
        }
    }

    /// Null for an interval without months and years. One with whole years is at the end of the
    /// last one, and minus one month is a month before the end.
    fn romanMonth(self: *const Writer) ?[]const u8 {
        const month = self.parts.month;
        if (month > 0) return roman_months[@intCast(month - 1)];
        if (month < 0) return roman_months[@intCast(@as(i64, roman_months.len) + month)];
        if (self.parts.year == 0) return null;
        return roman_months[if (self.parts.year > 0) roman_months.len - 1 else 0];
    }

    fn appendZoneHours(self: *Writer, has_fill: bool) Error!void {
        const offset_s = if (self.clock) |clock| clock.offset_s else 0;
        const sign: u8 = if (offset_s < 0) '-' else '+';
        const width: usize = if (has_fill) 2 else 0;
        const hours = @abs(offset_s) / (60 * 60);
        try self.text.print(self.gpa, "{[0]c}{[1]d:0>[2]}", .{ sign, hours, width });
    }

    fn zoneMinutes(self: *const Writer) u32 {
        const clock = self.clock orelse return 0;
        return @abs(clock.offset_s) / 60 % 60;
    }

    fn isAfternoon(self: *const Writer) bool {
        return @rem(self.parts.hour, 24) >= 12;
    }

    fn monthName(self: *const Writer) []const u8 {
        return month_names[@intCast(self.parts.month - 1)];
    }

    fn dayName(self: *const Writer) []const u8 {
        return day_names[@intCast(calendar.weekday(self.days.?))];
    }

    fn appendStyled(self: *Writer, name: []const u8, style: Style) Error!void {
        try self.text.ensureUnusedCapacity(self.gpa, name.len);
        for (name, 0..) |character, i| self.text.appendAssumeCapacity(switch (style) {
            .upper => std.ascii.toUpper(character),
            .lower => std.ascii.toLower(character),
            .capitalized => if (i == 0) std.ascii.toUpper(character) else character,
        });
    }

    fn appendName(self: *Writer, name: []const u8, width: usize, field: Field) Error!void {
        try self.appendStyled(name, field.style);
        if (field.has_fill) try self.text.appendNTimes(self.gpa, ' ', width - name.len);
    }

    fn appendNumber(self: *Writer, field: Field) Error!void {
        const start = self.text.items.len;
        const number = self.numberOf(field.pattern) orelse return;
        const digits = @abs(number.value);
        const is_negative = number.value < 0;
        if (is_negative) try self.text.append(self.gpa, '-');
        if (field.pattern == .y_yyy) {
            if (is_negative) return error.InvalidArgument;
            try self.text.print(self.gpa, "{d},{d:0>3}", .{ digits / 1000, digits % 1000 });
        } else {
            const has_fill = field.has_fill or number.is_fixed;
            const sign_width = @intFromBool(number.counts_sign and is_negative);
            const width = if (has_fill) number.width - sign_width else 0;
            try self.text.print(self.gpa, "{[0]d:0>[1]}", .{ digits, width });
        }
        const style = field.ordinal orelse return;
        try self.appendStyled(ordinalEnd(self.text.items[start..]), style);
    }

    const Number = struct {
        value: i64,
        /// How many digits there are at least.
        width: u8 = 0,
        /// Whether `FM` does not change it.
        is_fixed: bool = false,
        /// Whether a minus counts as a digit.
        counts_sign: bool = false,
    };

    /// Null if nothing is shown.
    fn numberOf(self: *const Writer, pattern: Pattern) ?Number {
        const parts = self.parts;
        const hour = @rem(parts.hour, 12);
        return switch (pattern) {
            .hh12 => .{ .value = if (hour == 0) 12 else hour, .width = 2 },
            .hh24 => .{ .value = parts.hour, .width = 2 },
            .mi => .{ .value = parts.minute, .width = 2 },
            .ss => .{ .value = parts.second, .width = 2 },
            .ssss => .{ .value = parts.hour * 3600 + parts.minute * 60 + parts.second },
            .ff1, .ff2, .ff3, .ff4, .ff5, .ff6 => fractionOf(
                parts,
                @backingInt(pattern) - @backingInt(Pattern.ff1) + 1,
            ),
            .ms => fractionOf(parts, 3),
            .us => fractionOf(parts, 6),
            .mm => .{ .value = parts.month, .width = 2 },
            .dd => .{ .value = parts.day, .width = 2, .counts_sign = true },
            .ddd => .{ .value = self.dayOfYear(), .width = 3 },
            .iddd => .{ .value = calendar.isoDayOfYear(self.days.?), .width = 3 },
            .d => .{ .value = calendar.weekday(self.days.?) + 1 },
            .id => .{ .value = calendar.isoWeekday(self.days.?) },
            .ww => .{ .value = @divTrunc(self.dayOfYear() - 1, 7) + 1, .width = 2 },
            .iw => .{ .value = calendar.IsoWeek.of(self.days.?).week, .width = 2 },
            .w => .{ .value = @divTrunc(parts.day - 1, 7) + 1 },
            .q => if (parts.month == 0) null else .{ .value = @divTrunc(parts.month - 1, 3) + 1 },
            .j => .{ .value = calendar.julianDay(self.days.?) },
            else => self.yearNumber(pattern),
        };
    }

    fn fractionOf(parts: Parts, digits: u8) Number {
        var value = parts.micro;
        for (digits..6) |_| value = @divTrunc(value, 10);
        return .{ .value = value, .width = digits, .is_fixed = true, .counts_sign = true };
    }

    fn dayOfYear(self: *const Writer) i64 {
        const days = self.days orelse {
            return (self.parts.year * 12 + self.parts.month) * 30 + self.parts.day;
        };
        return calendar.dayOfYear(days);
    }

    fn yearNumber(self: *const Writer, pattern: Pattern) Number {
        const year = switch (pattern) {
            .iyyy, .iyy, .iy, .i => shownYear(calendar.IsoWeek.of(self.days.?).year),
            else => if (self.days == null) self.parts.year else shownYear(self.parts.year),
        };
        return switch (pattern) {
            .cc => {
                const century = if (self.days == null)
                    @divTrunc(self.parts.year, 100)
                else if (self.parts.year > 0)
                    @divTrunc(self.parts.year - 1, 100) + 1
                else
                    @divTrunc(self.parts.year, 100) - 1;
                return .{ .value = century, .width = 2 };
            },
            .y_yyy => .{ .value = year },
            .yyyy, .iyyy => .{ .value = year, .width = 4 },
            .yyy, .iyy => .{ .value = @rem(year, 1000), .width = 3 },
            .yy, .iy => .{ .value = @rem(year, 100), .width = 2 },
            .y, .i => .{ .value = @rem(year, 10), .width = 1 },
            else => unreachable,
        };
    }

    /// Years before the year 1 count from 1 BC.
    fn shownYear(year: i64) i64 {
        return if (year > 0) year else 1 - year;
    }
};

/// What makes a number an ordinal one: 1st, 2nd, 3rd, 4th and 11th.
pub fn ordinalEnd(number: []const u8) []const u8 {
    if (number.len > 1 and number[number.len - 2] == '1') return "th";
    return switch (number[number.len - 1]) {
        '1' => "st",
        '2' => "nd",
        '3' => "rd",
        else => "th",
    };
}

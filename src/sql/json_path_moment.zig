//! The moments that `.datetime()` of a JSONPATH makes of strings. Each keeps the offset from UTC
//! that its text has.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;

const calendar = @import("calendar.zig");
const cast = @import("cast.zig");
const Error = @import("function.zig").Error;
const Parts = calendar.Parts;
const interrupt = @import("interrupt.zig");
const reason = @import("reason.zig");
const text_style = @import("text_style.zig");
const time_scan = @import("time_scan.zig");
const time_zone = @import("time_zone.zig");

pub const Moment = struct {
    kind: Kind,
    /// Days for a date, and else microseconds, as the clocks at the offset show them.
    local: i64,
    /// Seconds ahead of UTC.
    offset_s: i32 = 0,

    pub const Kind = enum {
        date,
        time,
        time_tz,
        timestamp,
        timestamp_tz,

        pub fn name(self: Kind) []const u8 {
            return switch (self) {
                .date => "date",
                .time => "time without time zone",
                .time_tz => "time with time zone",
                .timestamp => "timestamp without time zone",
                .timestamp_tz => "timestamp with time zone",
            };
        }

        fn shortName(self: Kind) []const u8 {
            return switch (self) {
                .time_tz => "timetz",
                .timestamp_tz => "timestamptz",
                else => @tagName(self),
            };
        }

        fn isTime(self: Kind) bool {
            return self == .time or self == .time_tz;
        }

        fn hasZone(self: Kind) bool {
            return self == .time_tz or self == .timestamp_tz;
        }
    };

    fn of(parts: Parts, has_date: bool, has_time: bool, offset_s: ?i32) Error!Moment {
        if (!has_time) return .{ .kind = .date, .local = try parts.date() };
        const has_zone = offset_s != null;
        if (!has_date) return .{
            .kind = if (has_zone) .time_tz else .time,
            .local = parts.time(),
            .offset_s = offset_s orelse 0,
        };
        return .{
            .kind = if (has_zone) .timestamp_tz else .timestamp,
            .local = try parts.toTimestamp(),
            .offset_s = offset_s orelse 0,
        };
    }

    /// Microseconds since 1970 in UTC, or since midnight for a time.
    fn instant(self: Moment) Error!i64 {
        if (self.kind == .date) return cast.midnight(@intCast(self.local));
        if (!self.kind.hasZone()) return self.local;
        return self.local - @as(i64, self.offset_s) * calendar.micros_per_second;
    }

    /// The text without quotes. It is the one that JSON has for such a value.
    pub fn text(self: Moment, arena: Allocator) Error![]const u8 {
        const fixed: text_style.Fixed = .begin();
        defer fixed.end();
        const local: []u8 = switch (self.kind) {
            .date => return cast.formatDate(arena, @intCast(self.local)),
            .time, .time_tz => try cast.formatTime(arena, self.local),
            .timestamp, .timestamp_tz => text: {
                const shown = try cast.format(arena, .{ .timestamp = self.local });
                shown[std.mem.findScalar(u8, shown, ' ').?] = 'T';
                break :text shown;
            },
        };
        if (!self.kind.hasZone()) return local;
        var buffer: [time_zone.offset_text_max]u8 = undefined;
        const offset = time_zone.writeOffset(&buffer, self.offset_s, .with_minutes);
        return std.mem.concat(arena, u8, &.{ local, offset });
    }
};

/// Null if one is a time and the other one has a date. `uses_zone` allows to compare one with an
/// offset and one without, which counts as one in the zone of the session.
pub fn order(a: Moment, b: Moment, uses_zone: bool) Error!?Order {
    if (a.kind.isTime() != b.kind.isTime()) return null;
    if (a.kind.hasZone() == b.kind.hasZone()) {
        const instants = std.math.order(try a.instant(), try b.instant());
        if (instants != .eq or a.kind != .time_tz) return instants;
        return std.math.order(b.offset_s, a.offset_s);
    }
    if (!uses_zone) {
        const from, const to = if (a.kind.hasZone()) .{ b, a } else .{ a, b };
        const format = "cannot convert value from {s} to {s} without time zone usage";
        const names = .{ from.kind.shortName(), to.kind.shortName() };
        const err = reason.give(error.InvalidArgument, "0A000", format, names);
        reason.suggest("Use *_tz() function for time zone support.", .{});
        return err;
    }
    return order(try inSession(a), try inSession(b), uses_zone);
}

fn inSession(moment: Moment) Error!Moment {
    if (moment.kind.hasZone()) return moment;
    if (moment.kind == .time) {
        const db = interrupt.current();
        const now = if (db) |session| session.catalog.transaction_time orelse 0 else 0;
        const clock = time_zone.session.clockAt(@divFloor(now, calendar.micros_per_second));
        return .{ .kind = .time_tz, .local = moment.local, .offset_s = clock.offset_s };
    }
    const local = if (moment.kind == .date)
        try cast.midnight(@intCast(moment.local))
    else
        moment.local;
    const offset = local - try time_zone.instantOf(local);
    return .{
        .kind = .timestamp_tz,
        .local = local,
        .offset_s = @intCast(@divTrunc(offset, calendar.micros_per_second)),
    };
}

/// Reads a text as the template says. All of the text and the template have to be used.
pub fn parseWith(text: []const u8, template: []const u8) Error!Moment {
    const reading = try time_scan.readAll(text, template);
    return .of(reading.parts, reading.has_date, reading.has_time, reading.offset_s);
}

/// Reads a text in one of the forms of ISO 8601 that PostgreSQL knows. Null if it has none.
pub fn parse(text: []const u8) Error!?Moment {
    var scan: Scan = .{ .text = std.mem.trim(u8, text, &std.ascii.whitespace) };
    const first = scan.number(9) orelse return null;
    var parts: Parts = .{ .year = 1, .month = 1, .day = 1 };
    const has_date = scan.take('-');
    if (has_date) {
        parts.year = first;
        parts.month = scan.number(9) orelse return null;
        if (!scan.take('-')) return null;
        parts.day = scan.number(9) orelse return null;
        if (parts.year == 0) return null;
        _ = parts.date() catch return null;
        if (scan.isAtEnd()) return try .of(parts, true, false, null);
        if (!scan.take('T') and !scan.take(' ')) return null;
        parts.hour = scan.number(9) orelse return null;
    } else parts.hour = first;
    if (!scan.take(':')) return null;
    parts.minute = scan.number(9) orelse return null;
    if (!scan.take(':')) return null;
    parts.second = scan.number(9) orelse return null;
    if (scan.take('.')) parts.micro = scan.fraction() orelse return null;
    if (parts.hour > 23 or parts.minute > 59 or parts.second > 59) return null;
    if (scan.isAtEnd()) return try .of(parts, has_date, true, null);
    const offset_s = scan.offset() orelse return null;
    if (!scan.isAtEnd()) return null;
    return try .of(parts, has_date, true, offset_s);
}

const Scan = struct {
    text: []const u8,
    at: usize = 0,

    fn isAtEnd(self: *const Scan) bool {
        return self.at == self.text.len;
    }

    fn take(self: *Scan, byte: u8) bool {
        if (self.isAtEnd() or self.text[self.at] != byte) return false;
        self.at += 1;
        return true;
    }

    /// Blanks can be in front of a number.
    fn number(self: *Scan, digits_max: usize) ?i64 {
        while (self.take(' ')) {}
        const start = self.at;
        while (!self.isAtEnd() and std.ascii.isDigit(self.text[self.at])) self.at += 1;
        const digits = self.text[start..self.at];
        if (digits.len == 0 or digits.len > digits_max) return null;
        return std.fmt.parseInt(i64, digits, 10) catch null;
    }

    fn fraction(self: *Scan) ?i64 {
        const start = self.at;
        const digits = self.number(6) orelse return null;
        return digits * std.math.pow(i64, 10, @intCast(6 - (self.at - start)));
    }

    fn offset(self: *Scan) ?i32 {
        const has_blanks = self.take(' ');
        while (self.take(' ')) {}
        const is_west = self.take('-');
        if (is_west and has_blanks) return null; // As in PostgreSQL.
        if (!is_west and !self.take('+')) return null;
        const hours = self.number(9) orelse return null;
        const minutes = if (self.take(':')) self.number(9) orelse return null else 0;
        if (hours > 15 or minutes > 59) return null;
        const seconds: i32 = @intCast((hours * 60 + minutes) * 60);
        return if (is_west) -seconds else seconds;
    }
};

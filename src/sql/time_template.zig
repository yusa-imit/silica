//! The templates of to_char, to_date and to_timestamp: `YYYY-MM-DD HH24:MI`.
//!
//! They are read as PostgreSQL reads them. The names are always in English, also with `TM`.

const std = @import("std");

pub const Style = enum { upper, lower, capitalized };

pub const Pattern = enum {
    /// AD or BC, and with points: A.D.
    era,
    era_points,
    half_day,
    half_day_points,
    cc,
    day_name,
    day_name_short,
    ddd,
    dd,
    d,
    ff1,
    ff2,
    ff3,
    ff4,
    ff5,
    ff6,
    fx,
    hh24,
    hh12,
    iddd,
    id,
    iw,
    iyyy,
    iyy,
    iy,
    i,
    j,
    mi,
    mm,
    month_name,
    month_name_short,
    ms,
    zone_offset,
    q,
    roman_month,
    ssss,
    ss,
    zone_hours,
    zone_minutes,
    zone_name,
    us,
    ww,
    w,
    y_yyy,
    yyyy,
    yyy,
    yy,
    y,

    /// Whether to_date reads digits for it.
    pub fn isNumber(self: Pattern) bool {
        return switch (self) {
            .era, .era_points, .half_day, .half_day_points, .day_name, .day_name_short => false,
            .fx, .month_name, .month_name_short, .roman_month => false,
            .zone_offset, .zone_hours, .zone_minutes, .zone_name => false,
            else => true,
        };
    }

    /// Whether it is the name of a day or of a month.
    pub fn isName(self: Pattern) bool {
        return switch (self) {
            .day_name, .day_name_short, .month_name, .month_name_short => true,
            else => false,
        };
    }

    /// Whether only a day of the calendar has it, and an interval does not.
    pub fn needsDay(self: Pattern) bool {
        return switch (self) {
            .era, .era_points, .month_name, .month_name_short => true,
            .day_name, .day_name_short, .d, .id, .iddd, .iw, .j => true,
            .iyyy, .iyy, .iy, .i => true,
            .zone_offset, .zone_hours, .zone_minutes, .zone_name => true,
            else => false,
        };
    }
};

/// A longer name is before the ones that it begins with.
const names = [_]struct { []const u8, Pattern }{
    .{ "A.D.", .era_points },      .{ "A.M.", .half_day_points },
    .{ "AD", .era },               .{ "AM", .half_day },
    .{ "B.C.", .era_points },      .{ "BC", .era },
    .{ "CC", .cc },                .{ "DAY", .day_name },
    .{ "DDD", .ddd },              .{ "DD", .dd },
    .{ "DY", .day_name_short },    .{ "D", .d },
    .{ "FF1", .ff1 },              .{ "FF2", .ff2 },
    .{ "FF3", .ff3 },              .{ "FF4", .ff4 },
    .{ "FF5", .ff5 },              .{ "FF6", .ff6 },
    .{ "FX", .fx },                .{ "HH24", .hh24 },
    .{ "HH12", .hh12 },            .{ "HH", .hh12 },
    .{ "IDDD", .iddd },            .{ "ID", .id },
    .{ "IW", .iw },                .{ "IYYY", .iyyy },
    .{ "IYY", .iyy },              .{ "IY", .iy },
    .{ "I", .i },                  .{ "J", .j },
    .{ "MI", .mi },                .{ "MM", .mm },
    .{ "MONTH", .month_name },     .{ "MON", .month_name_short },
    .{ "MS", .ms },                .{ "OF", .zone_offset },
    .{ "P.M.", .half_day_points }, .{ "PM", .half_day },
    .{ "Q", .q },                  .{ "RM", .roman_month },
    .{ "SSSSS", .ssss },           .{ "SSSS", .ssss },
    .{ "SS", .ss },                .{ "TZH", .zone_hours },
    .{ "TZM", .zone_minutes },     .{ "TZ", .zone_name },
    .{ "US", .us },                .{ "WW", .ww },
    .{ "W", .w },                  .{ "Y,YYY", .y_yyy },
    .{ "YYYY", .yyyy },            .{ "YYY", .yyy },
    .{ "YY", .yy },                .{ "Y", .y },
};

pub const Field = struct {
    pattern: Pattern,
    /// As the template has it.
    name: []const u8,
    style: Style,
    /// `FM` before the name leaves out zeros and blanks that only fill up.
    has_fill: bool,
    /// `TH` or `th` behind the name.
    ordinal: ?Style = null,
};

pub const Token = union(enum) {
    field: Field,
    space: []const u8,
    /// Another character that is neither a letter nor a digit.
    separator: []const u8,
    /// A character that stands for itself.
    character: []const u8,
};

pub const Template = struct {
    text: []const u8,
    at: usize = 0,
    is_quoted: bool = false,

    pub fn next(self: *Template) ?Token {
        while (self.at < self.text.len) {
            if (self.is_quoted) {
                self.is_quoted = !self.take("\"");
                if (!self.is_quoted) continue;
                if (self.at + 1 < self.text.len) _ = self.take("\\");
                return .{ .character = self.character() };
            }
            const prefix: Prefix = if (self.take("FM") or self.take("fm"))
                .without_fill
            else if (self.take("TM") or self.take("tm"))
                .translated
            else
                .none;
            if (self.field(prefix)) |found| return .{ .field = found };
            if (self.at == self.text.len) break;
            if (self.take("\"")) {
                self.is_quoted = true;
                continue;
            }
            if (self.startsWith("\\\"")) self.at += 1;
            const text = self.character();
            if (std.ascii.isWhitespace(text[0])) return .{ .space = text };
            const is_separator = std.ascii.isPrint(text[0]) and !std.ascii.isAlphanumeric(text[0]);
            return if (is_separator) .{ .separator = text } else .{ .character = text };
        }
        return null;
    }

    fn startsWith(self: *const Template, text: []const u8) bool {
        return std.mem.startsWith(u8, self.text[self.at..], text);
    }

    fn take(self: *Template, text: []const u8) bool {
        if (!self.startsWith(text)) return false;
        self.at += text.len;
        return true;
    }

    fn character(self: *Template) []const u8 {
        const length = std.unicode.utf8ByteSequenceLength(self.text[self.at]) catch 1;
        const end = @min(self.at + length, self.text.len);
        defer self.at = end;
        return self.text[self.at..end];
    }

    const Prefix = enum { none, without_fill, translated };

    fn field(self: *Template, prefix: Prefix) ?Field {
        const rest = self.text[self.at..];
        for (names) |entry| {
            const name, const pattern = entry;
            if (rest.len < name.len) continue;
            const style = styleOf(rest[0..name.len], name, pattern) orelse continue;
            self.at += name.len;
            const ordinal: ?Style = if (self.take("TH"))
                .upper
            else if (self.take("th"))
                .lower
            else
                null;
            if (ordinal == null) _ = self.take("SP"); // It has no meaning in PostgreSQL either.
            return .{
                .pattern = pattern,
                .name = rest[0..name.len],
                .style = style,
                .has_fill = switch (prefix) {
                    .none => true,
                    .without_fill => false,
                    // A translation of a name has no blanks that fill up.
                    .translated => !pattern.isName(),
                },
                .ordinal = ordinal,
            };
        }
        return null;
    }

    /// Names are in capitals or in small letters. Those of days and months can also be `Month`.
    fn styleOf(text: []const u8, name: []const u8, pattern: Pattern) ?Style {
        if (std.mem.eql(u8, text, name)) return .upper;
        if (!std.ascii.eqlIgnoreCase(text, name)) return null;
        for (text[1..]) |character_| if (std.ascii.isUpper(character_)) return null;
        if (!std.ascii.isUpper(text[0])) return .lower;
        return if (pattern.isName()) .capitalized else null;
    }
};

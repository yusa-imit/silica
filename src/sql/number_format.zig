//! `to_char` and `to_number` for numbers: `9,999.00`.
//!
//! The rules are those of PostgreSQL with the locale "C": the point is `.`, and groups are divided
//! by `,`. The patterns for a currency, `L` and `C`, are errors.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const cast = @import("cast.zig");
const numeric = @import("numeric.zig");
const time_format = @import("time_format.zig");
const reason = @import("reason.zig");
const Error = @import("function.zig").Error;
const Value = @import("executor.zig").Value;
const Numeric = Value.Numeric;

/// More than a NUMERIC has digits.
const places_max = 128;

const Mark = enum {
    digit,
    zero,
    point,
    comma,
    /// `S`: a sign beside the number.
    sign,
    /// `MI`: a minus or a blank, `PL`: a plus or a blank, `SG`: one of the two signs.
    minus,
    plus,
    any_sign,
    /// `PR`: a negative number is in angle brackets.
    brackets,
    /// `FM`: without what only fills up.
    compact,
    /// `V`: the digits behind it multiply the number.
    shift,
    exponent,
    roman_upper,
    roman_lower,
    ordinal_upper,
    ordinal_lower,
    nothing,
    currency,
};

/// A longer name is before the ones that it begins with. Small letters are the same.
const names = [_]struct { []const u8, Mark }{
    .{ "9", .digit },          .{ "0", .zero },
    .{ ".", .point },          .{ "D", .point },
    .{ ",", .comma },          .{ "G", .comma },
    .{ "FM", .compact },       .{ "MI", .minus },
    .{ "PL", .plus },          .{ "PR", .brackets },
    .{ "SG", .any_sign },      .{ "SP", .nothing },
    .{ "S", .sign },           .{ "B", .nothing },
    .{ "V", .shift },          .{ "EEEE", .exponent },
    .{ "rn", .roman_lower },   .{ "RN", .roman_upper },
    .{ "th", .ordinal_lower }, .{ "TH", .ordinal_upper },
    .{ "L", .currency },       .{ "C", .currency },
};

const Token = union(enum) {
    mark: Mark,
    text: []const u8,
};

const Tokens = struct {
    text: []const u8,
    at: usize = 0,
    is_quoted: bool = false,

    fn next(self: *Tokens) ?Token {
        while (self.at < self.text.len) {
            const rest = self.text[self.at..];
            if (rest[0] == '"') {
                self.at += 1;
                self.is_quoted = !self.is_quoted;
                continue;
            }
            if (!self.is_quoted) if (markOf(rest)) |found| {
                self.at += found.length;
                return .{ .mark = found.mark };
            };
            const is_escape = rest[0] == '\\' and rest.len > 1 and
                (self.is_quoted or rest[1] == '"');
            const start = self.at + @intFromBool(is_escape);
            const length = std.unicode.utf8ByteSequenceLength(self.text[start]) catch 1;
            self.at = @min(start + length, self.text.len);
            return .{ .text = self.text[start..self.at] };
        }
        return null;
    }

    fn markOf(text: []const u8) ?struct { mark: Mark, length: usize } {
        for (names) |entry| {
            const name, const mark = entry;
            if (text.len < name.len) continue;
            var buffer: [4]u8 = undefined;
            const is_upper = std.mem.eql(u8, text[0..name.len], name);
            const is_lower = std.mem.eql(
                u8,
                text[0..name.len],
                std.ascii.lowerString(&buffer, name),
            );
            if (is_upper or is_lower) return .{ .mark = mark, .length = name.len };
        }
        return null;
    }
};

/// What a template says about the number as a whole.
const Picture = struct {
    /// The places for digits before the point, and behind it.
    before: usize = 0,
    behind: usize = 0,
    /// The place from which on zeros are shown, and the one after the last `0`.
    zero_start: ?usize = null,
    zero_end: usize = 0,
    /// By how many digits the number moves to the left.
    shift: usize = 0,
    has_shift: bool = false,
    has_point: bool = false,
    is_compact: bool = false,
    has_brackets: bool = false,
    has_minus: bool = false,
    has_plus: bool = false,
    is_roman: bool = false,
    has_exponent: bool = false,
    sign: enum { default, before, behind } = .default,
    /// The places before the first `S`.
    sign_place: usize = 0,

    fn of(template: []const u8) Error!Picture {
        var picture: Picture = .{};
        var tokens: Tokens = .{ .text = template };
        while (tokens.next()) |token| switch (token) {
            .mark => |mark| try picture.add(mark),
            .text => {},
        };
        if (picture.is_roman) {
            const others: Picture = .{ .is_roman = true, .is_compact = picture.is_compact };
            if (!std.meta.eql(picture, others)) return error.InvalidArgument;
        }
        picture.before += picture.shift;
        const places = picture.before + picture.behind;
        return if (places > places_max) error.ValueOutOfRange else picture;
    }

    fn add(self: *Picture, mark: Mark) Error!void {
        // Nothing comes behind the exponent.
        if (self.has_exponent) return error.InvalidArgument;
        const has_other_sign = self.has_minus or self.has_plus or self.has_brackets;
        switch (mark) {
            .digit, .zero => try self.addPlace(mark),
            .point => {
                if (self.has_point or self.has_shift) return error.InvalidArgument;
                self.has_point = true;
            },
            .sign => {
                if (self.sign != .default or has_other_sign) return error.InvalidArgument;
                self.sign = if (self.has_point) .behind else .before;
                self.sign_place = self.before;
            },
            .minus, .plus, .any_sign => {
                if (self.sign != .default) return error.InvalidArgument;
                if (mark != .plus) self.has_minus = true;
                if (mark != .minus) self.has_plus = true;
            },
            .brackets => {
                if (self.sign != .default or self.has_plus or self.has_minus) {
                    return error.InvalidArgument;
                }
                self.has_brackets = true;
            },
            .compact => self.is_compact = true,
            .shift => {
                if (self.has_point) return error.InvalidArgument;
                self.has_shift = true;
            },
            .exponent => {
                const is_alone = self.sign == .default and !has_other_sign and !self.is_compact and
                    !self.is_roman and !self.has_shift;
                if (!is_alone) return error.InvalidArgument;
                self.has_exponent = true;
            },
            .roman_upper, .roman_lower => self.is_roman = true,
            .comma, .ordinal_upper, .ordinal_lower, .nothing => {},
            .currency => return error.InvalidArgument,
        }
    }

    fn addPlace(self: *Picture, mark: Mark) Error!void {
        if (self.has_brackets) return error.InvalidArgument;
        if (self.has_shift) {
            if (mark == .zero) return error.InvalidArgument;
            self.shift += 1;
            return;
        }
        if (mark == .zero and self.zero_start == null and !self.has_point) {
            self.zero_start = self.before;
        }
        if (self.has_point) self.behind += 1 else self.before += 1;
        if (mark == .zero) self.zero_end = self.before + self.behind;
    }
};

// ── to_char ──────────────────────────

/// `value` is an INTEGER, a NUMERIC or a REAL.
pub fn format(gpa: Allocator, value: Value, template: []const u8) Error!Value {
    const picture: Picture = try .of(template);
    if (picture.has_exponent) return formatExponent(gpa, value, picture);
    const number = try rounded(gpa, value, picture);
    defer number.free(gpa);
    if (picture.is_roman) {
        return formatRoman(gpa, try romanNumber(value, number), template);
    }
    var digits: std.ArrayList(u8) = .empty;
    defer digits.deinit(gpa);
    const length_before = try appendDigits(gpa, &digits, number);
    if (length_before > picture.before) {
        digits.clearRetainingCapacity();
        try digits.appendNTimes(gpa, '#', picture.before);
        try digits.append(gpa, '.');
        try digits.appendNTimes(gpa, '#', picture.behind);
    } else if (number.isFinite()) {
        if (picture.behind > 0 and number.scale == 0) try digits.append(gpa, '.');
        try digits.appendNTimes(gpa, '0', picture.behind - number.scale);
    }
    const empty = picture.before -| length_before;
    // A REAL that is rounded to 0 keeps its minus.
    const is_negative = if (value == .real and number.kind != .nan)
        std.math.signbit(value.real)
    else
        number.isNegative();
    var writer: Writer = .init(gpa, picture, digits.items, empty, is_negative);
    errdefer writer.text.deinit(gpa);
    var tokens: Tokens = .{ .text = template };
    while (tokens.next()) |token| switch (token) {
        .mark => |mark| try writer.append(mark),
        .text => |text| try writer.text.appendSlice(gpa, text),
    };
    return .{ .text = try writer.text.toOwnedSlice(gpa) };
}

/// The digits without the sign, or a word for a number that is not finite. Returns how many
/// characters there are before the point.
fn appendDigits(gpa: Allocator, digits: *std.ArrayList(u8), number: Numeric) Error!usize {
    const text = try numeric.format(gpa, number);
    defer gpa.free(text);
    try digits.appendSlice(gpa, std.mem.trimStart(u8, text, "-"));
    return std.mem.findScalar(u8, digits.items, '.') orelse digits.items.len;
}

/// The number with no more decimals than the template has. The caller owns it.
fn rounded(gpa: Allocator, value: Value, picture: Picture) Error!Numeric {
    if (picture.shift > numeric.short_digits_max) return error.ValueOutOfRange;
    const factor = std.math.pow(i128, 10, @intCast(picture.shift));
    if (value == .real) {
        const real = value.real * @as(f64, @floatFromInt(factor));
        if (!std.math.isFinite(real)) return cast.numericOfReal(gpa, real);
        // A REAL has 15 digits that are sure. The others are shown as 0.
        const digits_before = std.fmt.count("{d}", .{@trunc(@abs(real))});
        return numericOfReal(gpa, real, @intCast(@min(picture.behind, 15 -| digits_before)));
    }
    const exact: Numeric = switch (value) {
        .integer => |integer| .ofInteger(integer),
        .numeric => |number| number,
        else => unreachable,
    };
    const moved = try numeric.multiply(gpa, exact, .of(factor, 0));
    if (moved.scale <= picture.behind) return moved;
    defer moved.free(gpa);
    return numeric.rounded(gpa, moved, @intCast(picture.behind), .nearest);
}

/// The value of the bits, rounded to so many decimals. Of two that are as near, it is the even one,
/// as in the `printf` of C.
fn numericOfReal(gpa: Allocator, real: f64, scale: u8) Error!Numeric {
    assert(scale <= 15);
    const parts = std.math.frexp(real); // The number is a part of 1 times a power of 2.
    const mantissa: i128 = @intFromFloat(parts.significand * (1 << 53));
    const exponent = parts.exponent - 53;
    // Less than 2^103. A wider type cannot be converted from a REAL on every machine.
    const scaled = mantissa * std.math.pow(i128, 10, scale);
    if (exponent >= 0) {
        assert(scale == 0); // The number has more than 15 digits before the point.
        if (exponent < 74) return .of(scaled << @intCast(exponent), 0);
        var big: std.math.big.int.Managed = try .initSet(gpa, scaled);
        defer big.deinit();
        try big.shiftLeft(&big, @intCast(exponent));
        return numeric.ofBig(gpa, &big, 0);
    }
    if (exponent < -110) return .of(0, scale);
    const divisor = @as(i128, 1) << @intCast(-exponent);
    const quotient = @divFloor(scaled, divisor);
    const twice = (scaled - quotient * divisor) * 2;
    const is_up = twice > divisor or (twice == divisor and @mod(quotient, 2) == 1);
    return .of(quotient + @intFromBool(is_up), scale);
}

/// `1.23e+04`
fn formatExponent(gpa: Allocator, value: Value, picture: Picture) Error!Value {
    const number: Numeric = switch (value) {
        .integer => |integer| .ofInteger(integer),
        .numeric => |own| try own.dupe(gpa),
        .real => |real| try cast.numericOfReal(gpa, real),
        else => unreachable,
    };
    defer number.free(gpa);
    const decimals = picture.behind;
    if (!number.isFinite()) {
        const text = try gpa.alloc(u8, picture.before + decimals + 6);
        @memset(text, '#');
        text[0] = ' ';
        text[picture.before + 1] = '.';
        return .{ .text = text };
    }
    const all = try numeric.digitsOf(gpa, number);
    defer gpa.free(all);
    var exponent = @as(i64, @intCast(all.len)) - 1 - number.scale;
    const digits = try gpa.alloc(u8, decimals + 1);
    defer gpa.free(digits);
    @memset(digits, '0');
    const count = @min(all.len, digits.len);
    @memcpy(digits[0..count], all[0..count]);
    if (all.len > digits.len and all[digits.len] >= '5') {
        const last = std.mem.findLastNone(u8, digits, "9");
        @memset(digits[if (last) |place| place + 1 else 0..], '0');
        // 9.99 becomes 10.
        if (last) |place| digits[place] += 1 else {
            digits[0] = '1';
            exponent += 1;
        }
    }
    if (number.isZero()) exponent = 0;
    return .{ .text = try std.fmt.allocPrint(gpa, "{c}{c}{s}{s}e{c}{d:0>2}", .{
        @as(u8, if (number.isNegative()) '-' else ' '), digits[0],
        if (decimals == 0) "" else ".",                 digits[1..],
        @as(u8, if (exponent < 0) '-' else '+'),        @abs(exponent),
    }) };
}

/// A NUMERIC has to be an INTEGER.
fn romanNumber(value: Value, number: Numeric) Error!i128 {
    if (value != .numeric) return numeric.toWhole(i128, number, .nearest) orelse 0;
    if (!number.isFinite()) {
        const word = if (number.kind == .nan) "NaN" else "infinity";
        const text = "cannot convert {s} to integer";
        return reason.give(error.ValueOutOfRange, "0A000", text, .{word});
    }
    return numeric.toWhole(i32, number, .nearest) orelse
        reason.give(error.ValueOutOfRange, "22003", "integer out of range", .{});
}

/// The numbers from 1 to 3999 have a Roman form.
fn formatRoman(gpa: Allocator, number: i128, template: []const u8) Error!Value {
    var roman: std.ArrayList(u8) = .empty;
    defer roman.deinit(gpa);
    if (number >= 1 and number <= 3999) {
        const steps = [_]struct { u16, []const u8 }{
            .{ 1000, "M" }, .{ 900, "CM" }, .{ 500, "D" }, .{ 400, "CD" }, .{ 100, "C" },
            .{ 90, "XC" },  .{ 50, "L" },   .{ 40, "XL" }, .{ 10, "X" },   .{ 9, "IX" },
            .{ 5, "V" },    .{ 4, "IV" },   .{ 1, "I" },
        };
        var rest: u16 = @intCast(number);
        for (steps) |step| while (rest >= step[0]) : (rest -= step[0]) {
            try roman.appendSlice(gpa, step[1]);
        };
    } else try roman.appendNTimes(gpa, '#', 15);

    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(gpa);
    var is_compact = false;
    var tokens: Tokens = .{ .text = template };
    while (tokens.next()) |token| switch (token) {
        .text => |character| try text.appendSlice(gpa, character),
        .mark => |mark| switch (mark) {
            .compact => is_compact = true,
            .roman_upper, .roman_lower => {
                if (!is_compact) try text.appendNTimes(gpa, ' ', 15 - roman.items.len);
                for (roman.items) |character| try text.append(gpa, switch (mark) {
                    .roman_lower => std.ascii.toLower(character),
                    else => character,
                });
            },
            else => {},
        },
    };
    return .{ .text = try text.toOwnedSlice(gpa) };
}

const Writer = struct {
    gpa: Allocator,
    text: std.ArrayList(u8) = .empty,
    picture: Picture,
    /// The digits and the point, or `#` in place of the digits if there are too few places.
    number: []const u8,
    at: usize = 0,
    is_negative: bool,
    /// How many places before the point the number leaves empty.
    empty: usize,
    place: usize = 0,
    has_sign: bool,
    has_room_for_sign: bool,
    /// Whether the last place had a digit.
    has_digit: bool = false,
    /// The last digit that is not one of the zeros at the end. For `FM` with a point.
    last: ?usize,

    fn init(
        gpa: Allocator,
        picture_: Picture,
        number: []const u8,
        empty: usize,
        is_negative: bool,
    ) Writer {
        var picture = picture_;
        const is_plain = !is_negative and picture.is_compact;
        // The places for `MI`, `PL` and `SG` show the sign themselves.
        const has_sign = if (picture.has_plus or picture.has_minus)
            picture.has_minus
        else
            is_plain and picture.sign == .default;
        if (is_plain) picture.has_brackets = false;
        const is_sign_last = picture.before == picture.sign_place;
        if (picture.sign == .before and is_sign_last) picture.sign = .behind;
        return .{
            .gpa = gpa,
            .picture = picture,
            .number = number,
            .is_negative = is_negative,
            .empty = empty,
            .has_sign = has_sign,
            .has_room_for_sign = !has_sign and empty == 0,
            .last = if (picture.is_compact and picture.has_point)
                lastDigit(number, picture.zero_end -| empty)
            else
                null,
        };
    }

    /// The last decimal that is not 0, or the point. A `0` of the template keeps the ones before
    /// it, up to `zero_end`.
    fn lastDigit(number: []const u8, zero_end: usize) ?usize {
        const point = std.mem.findScalar(u8, number, '.') orelse return null;
        var last = point;
        for (number[point..], point..) |character, i| {
            if (character != '0' and character != '.') last = i;
        }
        return if (zero_end == 0) last else @max(last, @min(number.len - 1, zero_end));
    }

    fn append(self: *Writer, mark: Mark) Error!void {
        const is_compact = self.picture.is_compact;
        const gpa = self.gpa;
        switch (mark) {
            .digit, .zero, .point => try self.appendPlace(mark),
            .comma => if (self.has_digit) {
                try self.text.append(gpa, ',');
            } else if (!is_compact) try self.text.append(gpa, ' '),
            .minus => if (self.is_negative) {
                try self.text.append(gpa, '-');
            } else if (!is_compact) try self.text.append(gpa, ' '),
            .plus => if (!self.is_negative) {
                try self.text.append(gpa, '+');
            } else if (!is_compact) try self.text.append(gpa, ' '),
            .any_sign => try self.text.append(gpa, self.signCharacter()),
            .ordinal_upper, .ordinal_lower => {
                if (self.number[0] == '#' or self.is_negative or self.picture.has_point) return;
                if (!std.ascii.isDigit(self.number[0])) return error.InvalidArgument;
                const end = time_format.ordinalEnd(self.number);
                for (end) |character| try self.text.append(
                    gpa,
                    if (mark == .ordinal_upper) std.ascii.toUpper(character) else character,
                );
            },
            .sign, .brackets, .compact, .shift, .nothing => {},
            .exponent, .roman_upper, .roman_lower, .currency => unreachable,
        }
    }

    fn signCharacter(self: *const Writer) u8 {
        return if (self.is_negative) '-' else '+';
    }

    fn appendPlace(self: *Writer, mark: Mark) Error!void {
        const picture = self.picture;
        const zero_start = picture.zero_start orelse std.math.maxInt(usize);
        self.has_digit = false;
        const is_at_number = self.place >= self.empty or zero_start == self.place;
        if (!self.has_sign and is_at_number and (!self.isBlankZero() or self.endsWithPoint())) {
            try self.appendSign();
        }
        if (self.place < self.empty) {
            if (zero_start <= self.place) {
                try self.text.append(self.gpa, '0');
                self.has_digit = true;
            } else if (!picture.is_compact) try self.text.append(self.gpa, ' ');
        } else try self.appendDigit(mark);

        const count = picture.before + picture.behind + @intFromBool(picture.has_point) +
            @intFromBool(self.has_room_for_sign) + @intFromBool(self.empty > 0) - 1;
        const end = if (self.last != null and self.last == self.at) self.place else count;
        if (self.place + 1 == end) try self.appendEnd();
        self.place += 1;
    }

    /// `9.9` shows a blank for the 0 of 0.5.
    fn isBlankZero(self: *const Writer) bool {
        return self.picture.zero_start == null and self.at == 0 and self.number[0] == '0' and
            self.picture.behind > 0;
    }

    fn endsWithPoint(self: *const Writer) bool {
        const last = self.last orelse return false;
        return self.number[last] == '.';
    }

    fn appendSign(self: *Writer) Error!void {
        const picture = self.picture;
        if (picture.sign == .behind) return;
        self.has_sign = true;
        const character: u8 = if (picture.sign == .before)
            self.signCharacter()
        else if (picture.has_brackets)
            if (self.is_negative) '<' else ' '
        else if (self.is_negative)
            '-'
        else if (picture.is_compact)
            return
        else
            ' ';
        try self.text.append(self.gpa, character);
    }

    fn appendDigit(self: *Writer, mark: Mark) Error!void {
        if (self.at == self.number.len) return;
        defer self.at += 1;
        const character = self.number[self.at];
        if (character == '.') {
            try self.text.append(self.gpa, '.');
        } else if (self.last != null and self.at > self.last.? and mark != .zero) {
            return;
        } else if (self.isBlankZero()) {
            if (!self.picture.is_compact) {
                try self.text.append(self.gpa, ' ');
            } else if (self.endsWithPoint()) try self.text.append(self.gpa, '0');
        } else {
            try self.text.append(self.gpa, character);
            self.has_digit = true;
        }
    }

    /// What comes behind the last digit.
    fn appendEnd(self: *Writer) Error!void {
        if (self.has_sign and self.picture.has_brackets) {
            try self.text.append(self.gpa, if (self.is_negative) '>' else ' ');
        } else if (self.picture.sign == .behind) {
            try self.text.append(self.gpa, self.signCharacter());
        }
    }
};

// ── to_number ────────────────────────

/// Reads a number that is written as the template says. Null if the template is empty.
pub fn parse(gpa: Allocator, text: []const u8, template: []const u8) Error!?Numeric {
    if (template.len == 0) return null;
    const picture: Picture = try .of(template);
    if (picture.is_roman or picture.has_exponent) return error.InvalidArgument;
    var reader: Reader = .{ .gpa = gpa, .text = text, .picture = picture };
    defer reader.digits.deinit(gpa);
    var tokens: Tokens = .{ .text = template };
    while (tokens.next()) |token| {
        if (reader.isAtEnd()) break;
        switch (token) {
            .mark => |mark| try reader.read(mark),
            .text => reader.passCharacter(),
        }
    }
    if (reader.digits_before + reader.digits_behind == 0) return error.InvalidValue;
    const digits = std.mem.trimStart(u8, reader.digits.items, "0");
    if (digits.len > picture.before + reader.digits_behind) return error.ValueOutOfRange;
    const scale: i64 = @intCast(reader.digits_behind + picture.shift);
    return try numeric.ofDigits(gpa, reader.is_negative, digits, scale);
}

const Reader = struct {
    gpa: Allocator,
    text: []const u8,
    at: usize = 0,
    picture: Picture,
    digits: std.ArrayList(u8) = .empty,
    digits_before: usize = 0,
    digits_behind: usize = 0,
    has_point: bool = false,
    has_sign: bool = false,
    is_negative: bool = false,

    fn isAtEnd(self: *const Reader) bool {
        return self.at >= self.text.len;
    }

    fn passCharacter(self: *Reader) void {
        const length = std.unicode.utf8ByteSequenceLength(self.text[self.at]) catch 1;
        self.at = @min(self.at + length, self.text.len);
    }

    /// Pass characters that do not belong to a number.
    fn passOthers(self: *Reader, count: usize) void {
        for (0..count) |_| {
            if (self.isAtEnd()) return;
            if (std.mem.findScalar(u8, "0123456789.,+-", self.text[self.at]) != null) return;
            self.passCharacter();
        }
    }

    /// Whether there is one of the two signs.
    fn takeSign(self: *Reader, minus: u8, plus: u8) bool {
        if (self.isAtEnd()) return false;
        const character = self.text[self.at];
        if (character != minus and character != plus) return false;
        self.has_sign = true;
        self.is_negative = character == minus;
        self.at += 1;
        return true;
    }

    fn read(self: *Reader, mark: Mark) Error!void {
        switch (mark) {
            .digit, .zero, .point => try self.readPlace(mark),
            .comma => if (!self.picture.is_compact and self.text[self.at] == ',') {
                self.at += 1;
            },
            .minus => if (self.text[self.at] != '-' or !self.takeSign('-', '-')) self.passOthers(1),
            .plus => if (self.text[self.at] != '+' or !self.takeSign(0, '+')) self.passOthers(1),
            .any_sign => if (!self.takeSign('-', '+')) self.passOthers(1),
            .ordinal_upper, .ordinal_lower => self.passOthers(2),
            .sign, .brackets, .compact, .shift, .nothing => {},
            .exponent, .roman_upper, .roman_lower, .currency => unreachable,
        }
    }

    fn readPlace(self: *Reader, mark: Mark) Error!void {
        const count = self.digits_before + self.digits_behind;
        if (self.text[self.at] == ' ') self.at += 1;
        if (!self.has_sign and mark != .point and count == 0) {
            const has_bracket = self.picture.has_brackets and !self.isAtEnd() and
                self.text[self.at] == '<';
            _ = self.takeSign(if (has_bracket) '<' else '-', '+');
        }
        if (self.isAtEnd()) return;
        const character = self.text[self.at];
        const is_digit = std.ascii.isDigit(character);
        if (is_digit) {
            if (self.has_point and self.digits_behind == self.picture.behind) return;
            try self.digits.append(self.gpa, character);
            if (self.has_point) self.digits_behind += 1 else self.digits_before += 1;
        } else if (self.picture.has_point and !self.has_point and character == '.') {
            self.has_point = true;
        } else if (!self.has_sign and count > 0) {
            // The sign can be behind the digits, before the places for them are used up.
            const has_mark = self.picture.has_minus or self.picture.has_plus;
            if (has_mark and self.takeSign('-', '+')) return;
        }
        self.at += 1;
        if (!is_digit and character != '.') return;
        // `S` is directly behind the last digit.
        if (!self.has_sign and self.picture.sign != .default) _ = self.takeSign('-', '+');
    }
};

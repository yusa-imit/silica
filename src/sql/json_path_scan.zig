//! The words and signs of a JSONPATH. The rules are those of the lexer of PostgreSQL.

const std = @import("std");
const Allocator = std.mem.Allocator;

const json = @import("json.zig");
const reason = @import("reason.zig");
const Comparison = @import("json_path.zig").Comparison;
const Error = json.Error;

const syntax_error = "42601";

pub const Scanner = struct {
    arena: Allocator,
    text: []const u8,
    at: usize = 0,
    /// Where the token begins.
    start: usize = 0,
    token: Token = .end,

    pub const Token = union(enum) {
        end,
        /// A keyword or the name of a member.
        word: []const u8,
        string: []const u8,
        variable: []const u8,
        /// Numbers are as JSONB has them. A whole one can count levels.
        number: []const u8,
        whole: []const u8,
        symbol: Symbol,
    };

    pub const Symbol = enum {
        none,
        both,
        either,
        not,
        equal,
        not_equal,
        less,
        less_or_equal,
        greater,
        greater_or_equal,
        @"**",
        @"$",
        @"@",
        @"?",
        @"%",
        @".",
        @",",
        @"*",
        @"+",
        @"-",
        @"/",
        @"(",
        @")",
        @"[",
        @"]",
        @"{",
        @"}",
    };

    /// The longer ones come first.
    const symbols = [_]struct { []const u8, Symbol }{
        .{ "&&", .both },
        .{ "||", .either },
        .{ "**", .@"**" },
        .{ "<=", .less_or_equal },
        .{ "==", .equal },
        .{ "<>", .not_equal },
        .{ "!=", .not_equal },
        .{ ">=", .greater_or_equal },
        .{ "!", .not },
        .{ "<", .less },
        .{ ">", .greater },
        .{ "$", .@"$" },
        .{ "@", .@"@" },
        .{ "?", .@"?" },
        .{ "%", .@"%" },
        .{ ".", .@"." },
        .{ ",", .@"," },
        .{ "*", .@"*" },
        .{ "+", .@"+" },
        .{ "-", .@"-" },
        .{ "/", .@"/" },
        .{ "(", .@"(" },
        .{ ")", .@")" },
        .{ "[", .@"[" },
        .{ "]", .@"]" },
        .{ "{", .@"{" },
        .{ "}", .@"}" },
    };

    pub fn isWord(self: *const Scanner, word: []const u8) bool {
        return self.token == .word and std.ascii.eqlIgnoreCase(self.token.word, word);
    }

    pub fn isSymbol(self: *const Scanner, symbol: Symbol) bool {
        return self.symbolOrNone() == symbol;
    }

    pub fn symbolOrNone(self: *const Scanner) Symbol {
        return if (self.token == .symbol) self.token.symbol else .none;
    }

    pub fn comparison(self: *const Scanner) ?Comparison {
        return switch (self.symbolOrNone()) {
            .equal => .equal,
            .not_equal => .not_equal,
            .less => .less,
            .less_or_equal => .less_or_equal,
            .greater => .greater,
            .greater_or_equal => .greater_or_equal,
            else => null,
        };
    }

    /// The token cannot stand here. After a word, PostgreSQL shows the blanks behind it, and says
    /// that it is the end if there are none. Of a quoted text it shows the last quote.
    pub fn refuse(self: *const Scanner) Error {
        if (self.token != .word) {
            const token = self.text[self.start..self.at];
            const is_quoted = std.mem.endsWith(u8, token, "\"");
            return refuseAt("syntax error", if (is_quoted) "\"" else token);
        }
        var end = self.at;
        while (end < self.text.len and isBlank(self.text[end])) end += 1;
        return refuseAt("syntax error", self.text[self.at..end]);
    }

    /// `near` is empty at the end of the path.
    fn refuseAt(comptime what: []const u8, near: []const u8) Error {
        if (near.len == 0) {
            const format = what ++ " at end of jsonpath input";
            return reason.give(error.InvalidValue, syntax_error, format, .{});
        }
        const format = what ++ " at or near \"{s}\" of jsonpath input";
        return reason.give(error.InvalidValue, syntax_error, format, .{near});
    }

    fn peek(self: *const Scanner, offset: usize) u8 {
        const place = self.at + offset;
        return if (place < self.text.len) self.text[place] else 0;
    }

    pub fn advance(self: *Scanner) Error!void {
        try self.skipBlanks();
        self.start = self.at;
        if (self.at == self.text.len) {
            self.token = .end;
            return;
        }
        const first = self.text[self.at];
        const second = self.peek(1);
        if (std.ascii.isDigit(first) or (first == '.' and std.ascii.isDigit(second))) {
            return self.readNumber();
        }
        if (first == '"') {
            self.token = .{ .string = try self.readQuoted() };
            return;
        }
        if (first == '$' and second == '"') {
            self.at += 1;
            self.token = .{ .variable = try self.readQuoted() };
            return;
        }
        if (first == '$' and self.at + 1 < self.text.len and isOfName(second)) {
            self.at += 1;
            const start = self.at;
            while (self.at < self.text.len and isOfName(self.text[self.at])) self.at += 1;
            self.token = .{ .variable = self.text[start..self.at] };
            return;
        }
        for (symbols) |entry| {
            if (!std.mem.startsWith(u8, self.text[self.at..], entry[0])) continue;
            self.at += entry[0].len;
            self.token = .{ .symbol = entry[1] };
            return;
        }
        if (isSpecial(first)) {
            self.at += 1;
            return refuseAt("syntax error", self.text[self.start..self.at]);
        }
        self.token = .{ .word = try self.readWord() };
    }

    fn skipBlanks(self: *Scanner) Error!void {
        while (self.at < self.text.len) {
            if (isBlank(self.text[self.at])) {
                self.at += 1;
            } else if (std.mem.startsWith(u8, self.text[self.at..], "/*")) {
                self.at = std.mem.findPos(u8, self.text, self.at + 2, "*/") orelse
                    return refuseAt("unexpected end of comment", "");
                self.at += 2;
            } else return;
        }
    }

    fn isBlank(byte: u8) bool {
        return std.mem.findScalar(u8, " \t\n\r\x0c", byte) != null;
    }

    fn isSpecial(byte: u8) bool {
        return std.mem.findScalar(u8, "?%$.[]{}()|&!=<>@#,*:-+/", byte) != null;
    }

    fn isOfName(byte: u8) bool {
        return !isBlank(byte) and !isSpecial(byte) and byte != '\\' and byte != '"';
    }

    fn readWord(self: *Scanner) Error![]const u8 {
        var bytes: std.ArrayList(u8) = .empty;
        while (self.at < self.text.len) {
            const byte = self.text[self.at];
            if (byte == '\\') {
                try self.readEscape(&bytes);
            } else if (isOfName(byte)) {
                try bytes.append(self.arena, byte);
                self.at += 1;
            } else break;
        }
        return bytes.items;
    }

    fn readQuoted(self: *Scanner) Error![]const u8 {
        self.at += 1;
        var bytes: std.ArrayList(u8) = .empty;
        while (self.at < self.text.len) {
            const byte = self.text[self.at];
            if (byte == '"') {
                self.at += 1;
                return bytes.items;
            }
            if (byte == '\\') {
                try self.readEscape(&bytes);
                continue;
            }
            try bytes.append(self.arena, byte);
            self.at += 1;
        }
        return refuseAt("unterminated quoted string", "");
    }

    fn readEscape(self: *Scanner, bytes: *std.ArrayList(u8)) Error!void {
        if (self.at + 1 == self.text.len) return refuseAt("unexpected end after backslash", "");
        const letter = self.text[self.at + 1];
        const byte: u8 = switch (letter) {
            'b' => 8,
            'f' => 12,
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'v' => 11,
            'u' => return self.readUnicode(bytes),
            'x' => {
                const digits = self.hexDigits(self.at + 2, 2) orelse
                    return refuseAt("invalid hexadecimal character sequence", "\\x");
                self.at += 4;
                return self.appendCharacter(bytes, digits);
            },
            else => letter,
        };
        try bytes.append(self.arena, byte);
        self.at += 2;
    }

    fn hexDigits(self: *const Scanner, start: usize, count: usize) ?u21 {
        if (start + count > self.text.len or count == 0) return null;
        const digits = self.text[start..][0..count];
        for (digits) |digit| if (!std.ascii.isHex(digit)) return null;
        return std.fmt.parseInt(u21, digits, 16) catch null;
    }

    fn appendCharacter(self: *Scanner, bytes: *std.ArrayList(u8), character: u21) Error!void {
        if (character == 0) {
            const format = "unsupported Unicode escape sequence";
            const err = reason.give(error.InvalidValue, "22P05", format, .{});
            reason.explain("\\u0000 cannot be converted to text.", .{});
            return err;
        }
        var buffer: [4]u8 = undefined;
        const length = std.unicode.utf8Encode(character, &buffer) catch
            return refuseAt("invalid Unicode escape sequence", "\\u");
        try bytes.appendSlice(self.arena, buffer[0..length]);
    }

    /// `\u00e9` or `\u{1f600}`.
    fn unicodeAt(self: *const Scanner, start: usize) ?struct { character: u21, end: usize } {
        if (!std.mem.startsWith(u8, self.text[start..], "\\u")) return null;
        const place = start + 2;
        if (place < self.text.len and self.text[place] == '{') {
            const end = std.mem.findScalarPos(u8, self.text, place, '}') orelse return null;
            if (end - place > 7) return null;
            const character = self.hexDigits(place + 1, end - place - 1) orelse return null;
            return .{ .character = character, .end = end + 1 };
        }
        const character = self.hexDigits(place, 4) orelse return null;
        return .{ .character = character, .end = place + 4 };
    }

    fn readUnicode(self: *Scanner, bytes: *std.ArrayList(u8)) Error!void {
        const first = self.unicodeAt(self.at) orelse
            return refuseAt("invalid Unicode escape sequence", "\\u");
        self.at = first.end;
        switch (first.character) {
            0xd800...0xdbff => {
                const second = self.unicodeAt(self.at) orelse return halfCharacter();
                if (second.character & ~@as(u21, 0x3ff) != 0xdc00) return halfCharacter();
                self.at = second.end;
                const high = (first.character & 0x3ff) << 10;
                return self.appendCharacter(bytes, 0x10000 + high + (second.character & 0x3ff));
            },
            0xdc00...0xdfff => return halfCharacter(),
            else => |character| return self.appendCharacter(bytes, character),
        }
    }

    fn halfCharacter() Error {
        const format = "invalid input syntax for type jsonpath";
        const err = reason.give(error.InvalidValue, "22P02", format, .{});
        reason.explain("Unicode low surrogate must follow a high surrogate.", .{});
        return err;
    }

    // ── Numbers ──

    fn readNumber(self: *Scanner) Error!void {
        const start = self.at;
        const base: u8 = if (self.text[start] != '0') 10 else switch (self.peek(1)) {
            'x', 'X' => 16,
            'o', 'O' => 8,
            'b', 'B' => 2,
            else => 10,
        };
        if (base != 10) return self.readOtherBase(base);
        var is_whole = true;
        if (self.text[start] == '0') self.at += 1 else self.passDigits(10);
        if (self.peek(0) == '.') {
            is_whole = false;
            self.at += 1;
            self.passDigits(10);
        }
        if (self.peek(0) | 0x20 == 'e') {
            const has_sign = self.peek(1) == '+' or self.peek(1) == '-';
            const digits = 1 + @as(usize, @intFromBool(has_sign));
            if (std.ascii.isDigit(self.peek(digits))) {
                is_whole = false;
                self.at += digits;
                self.passDigits(10);
            } else if (has_sign) {
                self.at += digits;
                return refuseAt("invalid numeric literal", self.text[start..self.at]);
            }
        }
        if (self.at < self.text.len and isOfName(self.text[self.at])) {
            return self.readName(self.at + 1 - start);
        }
        const text = try self.jsonNumber(self.text[start..self.at]);
        self.token = if (is_whole) .{ .whole = text } else .{ .number = text };
    }

    fn passDigits(self: *Scanner, base: u8) void {
        _ = std.fmt.charToDigit(self.peek(0), base) catch return;
        while (true) {
            self.at += 1;
            // `_` stands only between digits.
            const separator = @intFromBool(self.peek(0) == '_');
            _ = std.fmt.charToDigit(self.peek(separator), base) catch return;
            self.at += separator;
        }
    }

    /// What begins as a number and goes on with letters is a name, unless it is all of it with the
    /// first letter behind it.
    fn readName(self: *Scanner, junk_length: usize) Error!void {
        self.at = self.start;
        while (self.at < self.text.len and isOfName(self.text[self.at])) self.at += 1;
        if (self.at <= self.start + junk_length) {
            const near = self.text[self.start..][0..junk_length];
            return refuseAt("trailing junk after numeric literal", near);
        }
        self.at = self.start;
        self.token = .{ .word = try self.readWord() };
    }

    fn readOtherBase(self: *Scanner, base: u8) Error!void {
        const prefix_length = 2;
        _ = std.fmt.charToDigit(self.peek(2), base) catch return self.readName(prefix_length);
        self.at += prefix_length;
        const start = self.at;
        self.passDigits(base);
        if (self.at < self.text.len and isOfName(self.text[self.at])) {
            return self.readName(prefix_length);
        }
        const number = std.fmt.parseInt(u128, self.text[start..self.at], base) catch
            return error.ValueOutOfRange;
        self.token = .{ .whole = try std.fmt.allocPrint(self.arena, "{d}", .{number}) };
    }

    /// `.5`, `5.` and `1_000` are no numbers of JSON.
    fn jsonNumber(self: *Scanner, text: []const u8) Error![]const u8 {
        var bytes: std.ArrayList(u8) = .empty;
        if (text[0] == '.') try bytes.append(self.arena, '0');
        for (text, 0..) |byte, i| {
            const is_kept = switch (byte) {
                '_' => false,
                '.' => i + 1 < text.len and std.ascii.isDigit(text[i + 1]),
                else => true,
            };
            if (is_kept) try bytes.append(self.arena, byte);
        }
        return json.normalized(self.arena, bytes.items);
    }
};

//! Splits a text into the tokens that full-text search looks at: words, numbers, addresses, names
//! of files and tags. The rules are those of the parser `default` of PostgreSQL, so that both give
//! the words of a text the same places.
//!
//! Some tokens come again in parts: `foo-bar` is followed by `foo` and `bar`, and a URL by its host
//! and its path.

const std = @import("std");
const assert = std.debug.assert;

const characters = @import("characters.zig");
const letters = @import("../util/letters.zig");

/// With the names and numbers that PostgreSQL has for them.
pub const Kind = enum(u8) {
    asciiword = 1,
    word = 2,
    numword = 3,
    email = 4,
    url = 5,
    host = 6,
    sfloat = 7,
    version = 8,
    hword_numpart = 9,
    hword_part = 10,
    hword_asciipart = 11,
    blank = 12,
    tag = 13,
    protocol = 14,
    numhword = 15,
    asciihword = 16,
    hword = 17,
    url_path = 18,
    file = 19,
    float = 20,
    int = 21,
    uint = 22,
    entity = 23,

    /// Whether it consists of letters alone, and is a word of a language.
    pub fn isWord(kind: Kind) bool {
        return switch (kind) {
            .asciiword, .word, .hword_part, .hword_asciipart, .asciihword, .hword => true,
            else => false,
        };
    }

    /// Whether search leaves it out.
    pub fn isSkipped(kind: Kind) bool {
        return switch (kind) {
            .blank, .tag, .protocol, .entity => true,
            else => false,
        };
    }
};

pub const Token = struct { kind: Kind, text: []const u8 };

pub const Tokens = struct {
    text: []const u8,
    at: usize = 0,
    state: State = .any,
    /// Within `<script>` or `<style>`.
    is_in_script: bool = false,
    /// No host ends and no comment begins its end before these.
    no_host_before: usize = 0,
    no_file_before: usize = 0,
    has_comment_end: bool = true,

    /// What comes next: anything, the host and the path of a URL, or the parts of a compound.
    const State = enum { any, host, path, parts };

    pub fn next(self: *Tokens) ?Token {
        if (self.at >= self.text.len) return null;
        const start = self.at;
        const found = switch (self.state) {
            .any => self.anything(start),
            .host => host: {
                self.state = .path;
                break :host self.address(start, .host_only).?;
            },
            .path => path: {
                self.state = .any;
                break :path Found{ .kind = .url_path, .end = self.urlEnd(start) };
            },
            .parts => self.part(start) orelse any: {
                self.state = .any;
                break :any self.anything(start);
            },
        };
        assert(found.end > start);
        self.at = found.end;
        switch (found.kind) {
            .url => self.again(start, .host),
            .asciihword, .hword, .numhword => self.again(start, .parts),
            else => {},
        }
        return .{ .kind = found.kind, .text = self.text[start..found.end] };
    }

    /// The same bytes are read once more.
    fn again(self: *Tokens, start: usize, state: State) void {
        self.at = start;
        self.state = state;
    }

    const Found = struct { kind: Kind, end: usize };

    // ── Characters ──

    const Class = enum { end, letter, digit, wide_letter, mark, other };

    fn classAt(self: *const Tokens, at: usize) Class {
        if (at >= self.text.len) return .end;
        const byte = self.text[at];
        if (std.ascii.isAlphabetic(byte)) return .letter;
        if (std.ascii.isDigit(byte)) return .digit;
        if (byte < 0x80) return .other;
        const length = characters.lengthAt(self.text, at);
        if (length == 1) return .other;
        const code = std.unicode.utf8Decode(self.text[at..][0..length]) catch
            unreachable; // SAFETY: `lengthAt` has checked the bytes.
        if (letters.isLetterOrDigit(code)) return .wide_letter;
        return if (letters.isMark(code)) .mark else .other;
    }

    fn lengthAt(self: *const Tokens, at: usize) usize {
        return characters.lengthAt(self.text, at);
    }

    /// The byte there, or 0 at the end.
    fn byteAt(self: *const Tokens, at: usize) u8 {
        return if (at < self.text.len) self.text[at] else 0;
    }

    fn isAsciiWordAt(self: *const Tokens, at: usize) bool {
        return std.ascii.isAlphanumeric(self.byteAt(at));
    }

    fn digitsEnd(self: *const Tokens, start: usize) usize {
        var at = start;
        while (std.ascii.isDigit(self.byteAt(at))) at += 1;
        return at;
    }

    // ── Any token ──

    fn anything(self: *Tokens, start: usize) Found {
        if (self.is_in_script and self.text[start] != '<') return self.blank(start);
        const found: ?Found = switch (self.classAt(start)) {
            .end => unreachable, // `next` looks before.
            .digit => self.number(start),
            .letter, .wide_letter => self.word(start),
            .mark => null,
            .other => switch (self.text[start]) {
                '<' => self.tag(start),
                '-', '+' => self.signedNumber(start),
                '&' => self.entity(start),
                '~', '/', '.' => if (self.file(start, .start)) |end|
                    .{ .kind = .file, .end = end }
                else
                    null,
                else => null,
            },
        };
        return found orelse self.blank(start);
    }

    /// The first character is a part of it, whatever it is.
    fn blank(self: *const Tokens, start: usize) Found {
        var at = start + self.lengthAt(start);
        while (at < self.text.len) : (at += self.lengthAt(at)) {
            if (self.text[at] == '<') break;
            if (self.is_in_script) continue;
            if (std.mem.findScalar(u8, "-+&/", self.text[at]) != null) break;
            switch (self.classAt(at)) {
                .letter, .digit, .wide_letter => break,
                .end, .mark, .other => {},
            }
        }
        return .{ .kind = .blank, .end = at };
    }

    // ── Numbers ──

    fn number(self: *Tokens, start: usize) Found {
        const end = self.digitsEnd(start);
        if (self.exponentEnd(end)) |exponent_end| return .{ .kind = .sfloat, .end = exponent_end };
        if (self.address(start, .any)) |found| return found;
        switch (self.classAt(end)) {
            .letter, .wide_letter, .mark => return self.numberWord(end),
            .digit => unreachable, // `digitsEnd` has read all of them.
            .end, .other => {},
        }
        if (self.byteAt(end) == '/') {
            if (self.file(end, .behind_name)) |file_end| return .{ .kind = .file, .end = file_end };
        }
        if (self.fractionEnd(end)) |fraction_end| {
            if (self.fractionEnd(fraction_end)) |first_end| {
                var version_end = first_end;
                while (self.fractionEnd(version_end)) |further| version_end = further;
                return .{ .kind = .version, .end = version_end };
            }
            return self.decimal(fraction_end);
        }
        return .{ .kind = .uint, .end = end };
    }

    fn signedNumber(self: *const Tokens, start: usize) ?Found {
        const end = self.digitsEnd(start + 1);
        if (end == start + 1) return null;
        if (self.fractionEnd(end)) |fraction_end| return self.decimal(fraction_end);
        if (self.exponentEnd(end)) |exponent_end| return .{ .kind = .sfloat, .end = exponent_end };
        return .{ .kind = .int, .end = end };
    }

    fn decimal(self: *const Tokens, end: usize) Found {
        if (self.exponentEnd(end)) |exponent_end| return .{ .kind = .sfloat, .end = exponent_end };
        return .{ .kind = .float, .end = end };
    }

    /// The end of `.5`, if it stands there.
    fn fractionEnd(self: *const Tokens, start: usize) ?usize {
        if (self.byteAt(start) != '.') return null;
        const end = self.digitsEnd(start + 1);
        return if (end > start + 1) end else null;
    }

    /// The end of `e5` or `E-5`, if it stands there.
    fn exponentEnd(self: *const Tokens, start: usize) ?usize {
        if (std.ascii.toLower(self.byteAt(start)) != 'e') return null;
        const sign = self.byteAt(start + 1);
        const digits = start + 1 + @as(usize, @intFromBool(sign == '+' or sign == '-'));
        const end = self.digitsEnd(digits);
        return if (end > digits) end else null;
    }

    // ── Words ──

    const WordKind = enum(u8) { ascii, letters, with_digits };

    /// A word, or something that begins with one.
    fn word(self: *Tokens, start: usize) Found {
        var kind: WordKind = .ascii;
        var at = start;
        while (true) : (at += self.lengthAt(at)) switch (self.classAt(at)) {
            .letter => {},
            .wide_letter, .mark => kind = .letters,
            .digit => {
                // An address has ASCII only.
                const found = if (kind == .ascii) self.address(start, .any) else null;
                return found orelse self.numberWord(at);
            },
            .end, .other => break,
        };
        if (kind == .ascii) {
            if (self.address(start, .any)) |found| return found;
            if (std.mem.startsWith(u8, self.text[at..], "://")) {
                return .{ .kind = .protocol, .end = at + 3 };
            }
            if (self.file(at, .behind_name)) |end| return .{ .kind = .file, .end = end };
        }
        if (self.compound(at, kind)) |found| return found;
        return .{ .kind = if (kind == .ascii) .asciiword else .word, .end = at };
    }

    /// A word with digits, of which the bytes before `middle` are read.
    fn numberWord(self: *Tokens, middle: usize) Found {
        const at = self.wordEnd(middle);
        if (self.byteAt(at) == '@') {
            if (self.address(at + 1, .host_only)) |host| {
                return .{ .kind = .email, .end = host.end };
            }
        }
        if (self.file(at, .behind_name)) |end| return .{ .kind = .file, .end = end };
        return self.compound(at, .with_digits) orelse .{ .kind = .numword, .end = at };
    }

    /// The end of the letters, digits and marks there.
    fn wordEnd(self: *const Tokens, start: usize) usize {
        var at = start;
        while (true) : (at += self.lengthAt(at)) switch (self.classAt(at)) {
            .letter, .digit, .wide_letter, .mark => {},
            .end, .other => return at,
        };
    }

    /// Words with a hyphen between them, of which the first one ends at `first_end`. Each needs a
    /// letter.
    fn compound(self: *const Tokens, first_end: usize, first_kind: WordKind) ?Found {
        var kind = first_kind;
        var end = first_end;
        while (self.byteAt(end) == '-') {
            const digits_end = self.digitsEnd(end + 1);
            switch (self.classAt(digits_end)) {
                .letter, .wide_letter => {},
                .mark => if (digits_end == end + 1) break,
                .digit, .end, .other => break,
            }
            const start = end + 1;
            end = self.wordEnd(digits_end);
            kind = @fromBackingInt(@max(
                @backingInt(kind),
                @backingInt(kindOf(self.text[start..end])),
            ));
        }
        if (end == first_end) return null;
        return .{ .kind = switch (kind) {
            .ascii => .asciihword,
            .letters => .hword,
            .with_digits => .numhword,
        }, .end = end };
    }

    fn kindOf(text: []const u8) WordKind {
        var kind: WordKind = .ascii;
        for (text) |byte| {
            if (std.ascii.isDigit(byte)) return .with_digits;
            if (byte > 0x7f) kind = .letters;
        }
        return kind;
    }

    /// A part of a compound, or the hyphen before one. Null behind the compound.
    fn part(self: *const Tokens, start: usize) ?Found {
        if (self.text[start] == '-') {
            return switch (self.classAt(start + 1)) {
                .letter, .digit, .wide_letter, .mark => .{ .kind = .blank, .end = start + 1 },
                .end, .other => null,
            };
        }
        const digits_end = self.digitsEnd(start);
        switch (self.classAt(digits_end)) {
            .letter, .wide_letter => {},
            .mark => if (digits_end == start) return null,
            .digit, .end, .other => return null,
        }
        const end = self.wordEnd(digits_end);
        return .{ .kind = switch (kindOf(self.text[start..end])) {
            .ascii => .hword_asciipart,
            .letters => .hword_part,
            .with_digits => .hword_numpart,
        }, .end = end };
    }

    // ── Addresses ──

    const Wanted = enum { any, host_only };

    /// A host, which has a dot and ends with a domain of two letters or more, or an e-mail address
    /// or a URL that begins with one.
    fn address(self: *Tokens, start: usize, wanted: Wanted) ?Found {
        if (wanted == .any and start < self.no_host_before) return null;
        const digits_end = self.digitsEnd(start);
        if (digits_end > start and self.exponentEnd(digits_end) != null) return null;
        var state: enum { label, first, domain_first, domain_second, domain } = .first;
        // The last place where a host has ended.
        var host: ?Found = null;
        var at = start;
        while (true) : (at += 1) {
            const byte = self.byteAt(at);
            const is_letter = std.ascii.isAlphabetic(byte);
            if (state == .domain and !std.ascii.isAlphanumeric(byte)) {
                const end = self.portEnd(at);
                host = .{ .kind = .host, .end = end };
                if (wanted == .any and self.byteAt(end) == '/') {
                    if (self.pathEnd(end)) |path_end| return .{ .kind = .url, .end = path_end };
                }
                if (end > at) break;
            }
            if (is_letter) {
                state = switch (state) {
                    .domain_first => .domain_second,
                    .domain_second, .domain => .domain,
                    .label, .first => .label,
                };
            } else if (std.ascii.isDigit(byte)) {
                state = .label;
            } else if (state == .first or state == .domain_first) {
                break;
            } else switch (byte) {
                '.' => state = .domain_first,
                '-', '_' => state = .first,
                '@' => {
                    if (wanted == .host_only) break;
                    const found = self.address(at + 1, .host_only) orelse break;
                    return .{ .kind = .email, .end = found.end };
                },
                else => break,
            }
        }
        // No other host that begins on the way ends there. It would have been found.
        if (wanted == .any) self.no_host_before = at;
        return host;
    }

    /// The end of `:80`, if it stands there.
    fn portEnd(self: *const Tokens, start: usize) usize {
        if (self.byteAt(start) != ':') return start;
        const end = self.digitsEnd(start + 1);
        return if (end > start + 1) end else start;
    }

    /// The end of the path of a URL that begins there with a slash.
    fn pathEnd(self: *const Tokens, slash: usize) ?usize {
        const end = self.urlEnd(slash + 1);
        return if (end > slash + 1) end else null;
    }

    fn urlEnd(self: *const Tokens, start: usize) usize {
        for (self.text[start..], start..) |byte, at| {
            if (byte <= ' ' or byte >= 0x7f) return at;
            if (std.mem.findScalar(u8, "\"<>\\^`{|}", byte) != null) return at;
        }
        return self.text.len;
    }

    // ── Names of files ──

    const FileStart = enum { start, behind_name };

    /// The end of the name of a file: `/a/b`, `../a` and `~/a`, or `.txt` and `/b` behind a name.
    fn file(self: *Tokens, start: usize, from: FileStart) ?usize {
        if (start < self.no_file_before) return null;
        var state: enum { name, dot, slash, tilde, path_dot, dots, start_dot } =
            switch (self.byteAt(start)) {
                '/' => .slash,
                '.' => if (from == .start) .start_dot else .dot,
                '~' => if (from == .start) .tilde else return null,
                else => return null,
            };
        // The last place where a name has ended.
        var file_end: ?usize = null;
        var at = start + 1;
        while (true) : (at += 1) {
            const byte = self.byteAt(at);
            if (state == .name or state == .dots) {
                const is_end = state == .name or byte == '/' or at >= self.text.len;
                if (is_end or std.ascii.isWhitespace(byte)) file_end = at;
            }
            const is_named = std.ascii.isAlphanumeric(byte) or byte == '_';
            state = switch (state) {
                .name => if (is_named or byte == '-') .name else switch (byte) {
                    '.' => .dot,
                    '/' => .slash,
                    else => break,
                },
                .dot => if (is_named) .name else break,
                .slash => if (is_named) .name else switch (byte) {
                    '.' => .path_dot,
                    '~' => .tilde,
                    else => break,
                },
                .tilde => if (is_named) .name else if (byte == '/') .slash else break,
                .path_dot => if (is_named) .name else switch (byte) {
                    '.' => .dots,
                    '/' => .slash,
                    else => break,
                },
                .start_dot => switch (byte) {
                    '.' => .dots,
                    '/' => .slash,
                    else => break,
                },
                .dots => if (byte == '/') .slash else break,
            };
        }
        // No name of a file begins on the way: this one would have gone on to its end. But a dot
        // that begins a name can have more behind it than one inside of a name.
        self.no_file_before = if (state == .dot) at - 1 else at;
        return file_end;
    }

    // ── Markup ──

    /// A tag such as `<a href="x">` or `</a>`, or a comment.
    fn tag(self: *Tokens, start: usize) ?Found {
        const second = self.byteAt(start + 1);
        const end = switch (second) {
            '!' => switch (self.byteAt(start + 2)) {
                '-' => self.commentEnd(start),
                'D', 'd' => self.tagEnd(start + 3),
                else => null,
            },
            '?' => switch (self.byteAt(start + 2)) {
                'X', 'x' => self.tagEnd(start + 3),
                else => null,
            },
            else => self.namedTagEnd(start),
        } orelse return null;
        return .{ .kind = .tag, .end = end };
    }

    fn commentEnd(self: *Tokens, start: usize) ?usize {
        const begin = "<!--";
        if (!std.mem.startsWith(u8, self.text[start..], begin)) return null;
        if (!self.has_comment_end) return null;
        const end = std.mem.findPos(u8, self.text, start + begin.len, "-->") orelse {
            self.has_comment_end = false;
            return null;
        };
        return end + "-->".len;
    }

    fn namedTagEnd(self: *Tokens, start: usize) ?usize {
        const is_closing = self.byteAt(start + 1) == '/';
        const name = start + 1 + @as(usize, @intFromBool(is_closing));
        const first = self.byteAt(name);
        const is_name = std.ascii.isAlphabetic(first) or
            (!is_closing and (first == ':' or first == '_'));
        if (!is_name) return null;
        const at = self.nameEnd(name + 1);
        const byte = self.byteAt(at);
        if (byte == '/') return if (self.byteAt(at + 1) == '>') at + 2 else null;
        if (byte != '>' and !std.ascii.isWhitespace(byte)) return null;
        for ([_][]const u8{ "script", "style" }) |script| {
            if (std.ascii.eqlIgnoreCase(self.text[name..at], script)) {
                self.is_in_script = !is_closing;
            }
        }
        return self.tagEnd(at);
    }

    /// The end of the letters, digits and signs that the name of a tag or an entity can have.
    fn nameEnd(self: *const Tokens, start: usize) usize {
        var at = start;
        while (true) : (at += self.lengthAt(at)) switch (self.classAt(at)) {
            .letter, .digit, .wide_letter => {},
            .other => if (std.mem.findScalar(u8, ":_.-", self.text[at]) == null) return at,
            .end, .mark => return at,
        };
    }

    /// The end of a tag from a place behind its name.
    fn tagEnd(self: *const Tokens, start: usize) ?usize {
        var at = start;
        while (at < self.text.len) : (at += 1) switch (self.text[at]) {
            '>' => return at + 1,
            '\'', '"' => |quote| {
                at += 1;
                while (self.byteAt(at) != quote) : (at += 1) {
                    if (at >= self.text.len) return null;
                    if (self.text[at] == '\\') at += 1;
                }
            },
            '=', '-', '_', '#', '/', ':', '.', '&', '?', '%', '~' => {},
            else => |byte| {
                if (!std.ascii.isAlphanumeric(byte) and !std.ascii.isWhitespace(byte)) return null;
            },
        };
        return null;
    }

    /// `&amp;`, `&#38;` or `&#x26;`
    fn entity(self: *const Tokens, start: usize) ?Found {
        const first = self.byteAt(start + 1);
        const end = if (first == '#') end: {
            const is_hex = std.ascii.toLower(self.byteAt(start + 2)) == 'x';
            const digits = start + 2 + @as(usize, @intFromBool(is_hex));
            var at = digits;
            while (std.ascii.isDigit(self.byteAt(at)) or
                (is_hex and std.ascii.isHex(self.byteAt(at)))) at += 1;
            if (at == digits) return null;
            break :end at;
        } else end: {
            const is_name = std.ascii.isAlphabetic(first) or first == ':' or first == '_';
            if (!is_name) return null;
            break :end self.nameEnd(start + 2);
        };
        return if (self.byteAt(end) == ';') .{ .kind = .entity, .end = end + 1 } else null;
    }
};

// ── Tests ──

fn expectTokens(text: []const u8, expected: []const u8) !void {
    const gpa = std.testing.allocator;
    var found: std.ArrayList(u8) = .empty;
    defer found.deinit(gpa);
    var tokens: Tokens = .{ .text = text };
    while (tokens.next()) |token| {
        if (found.items.len > 0) try found.appendSlice(gpa, " ~ ");
        try found.print(gpa, "{d}:{s}", .{ @backingInt(token.kind), token.text });
    }
    errdefer std.log.err("{s}", .{text});
    try std.testing.expectEqualStrings(expected, found.items);
}

test "tokens, with the numbers that PostgreSQL gives their kinds" {
    try expectTokens("", "");
    try expectTokens(
        "The foo-bar cat",
        "1:The ~ 12:  ~ 16:foo-bar ~ 11:foo ~ 12:- ~ 11:bar ~ 12:  ~ 1:cat",
    );
    try expectTokens(
        "http://example.com/a?b=1 www.a-b.org",
        "14:http:// ~ 5:example.com/a?b=1 ~ 6:example.com ~ 18:/a?b=1 ~ 12:  ~ 6:www.a-b.org",
    );
    try expectTokens(
        "me+x@mail.example.com .5 -12 1.5e10 v1.2.3 7up",
        "1:me ~ 12:+ ~ 4:x@mail.example.com ~ 12: . ~ 22:5 ~ 12:  ~ 21:-12 ~ 12:  ~ 7:1.5e10 ~ " ++
            "12:  ~ 19:v1.2.3 ~ 12:  ~ 3:7up",
    );
    try expectTokens(
        "<b class=\"x\">bold</b> &amp; &#38; a<b",
        "13:<b class=\"x\"> ~ 1:bold ~ 13:</b> ~ 12:  ~ 23:&amp; ~ 12:  ~ 23:&#38; ~ 12:  ~ " ++
            "1:a ~ 12:< ~ 1:b",
    );
    try expectTokens("/usr/local/lib a_b", "19:/usr/local/lib ~ 12:  ~ 1:a ~ 12:_ ~ 1:b");
    try expectTokens(
        "한글 단어, 검색-엔진 été-x1",
        "2:한글 ~ 12:  ~ 2:단어 ~ 12:,  ~ 17:검색-엔진 ~ 10:검색 ~ 12:- ~ 10:엔진 ~ " ++
            "12:  ~ 15:été-x1 ~ 10:été ~ 12:- ~ 9:x1",
    );
    try expectTokens(
        "x-1-y e10 1e5 a.b.c",
        "1:x ~ 21:-1 ~ 12:- ~ 1:y ~ 12:  ~ 3:e10 ~ 12:  ~ 7:1e5 ~ 12:  ~ 19:a.b.c",
    );
}

test "the tokens of any bytes come to an end" {
    var random_state: std.Random.DefaultPrng = .init(std.testing.random_seed);
    const random = random_state.random();
    const parts = [_][]const u8{
        "a",    "b1", "-",    ".",        "/",       "@",   ":", "<", ">", "&", ";", "#",
        "=",    "\"", " ",    "1",        "e",
        "é",
        "+",    "_",  "~",    "?",        "!--",     "www",
        "한",
        "\xff", "0",  "\x00", "\xe2\x82", "http://",
    };
    for (0..5_000) |_| {
        // SAFETY: the loop below writes the part that is used.
        var buffer: [200]u8 = undefined;
        var length: usize = 0;
        for (0..random.uintLessThan(usize, 25)) |_| {
            const part = parts[random.uintLessThan(usize, parts.len)];
            @memcpy(buffer[length..][0..part.len], part);
            length += part.len;
        }
        var tokens: Tokens = .{ .text = buffer[0..length] };
        // A word with hyphens comes once whole and once in parts.
        var count: usize = 0;
        while (tokens.next()) |token| : (count += 1) {
            try std.testing.expect(token.text.len > 0);
            try std.testing.expect(count <= 4 * length);
        }
    }
}

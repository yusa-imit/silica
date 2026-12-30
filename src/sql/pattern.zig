//! `LIKE`, `ILIKE` and `SIMILAR TO`, as PostgreSQL has them: `_` is one character and not one
//! byte, and a backslash takes the meaning from the character behind it.

const std = @import("std");
const Allocator = std.mem.Allocator;

const characters_mod = @import("characters.zig");
const Characters = characters_mod.Characters;
const letters = @import("../util/letters.zig");
const reason = @import("reason.zig");
const regex = @import("../util/regex.zig");

const escape = '\\';

pub const LikeOptions = struct {
    ignore_case: bool = false,
};

pub fn isLike(
    text: []const u8,
    pattern: []const u8,
    options: LikeOptions,
) error{InvalidPattern}!bool {
    var text_at: usize = 0;
    var pattern_at: usize = 0;
    // Behind the last `%`, and the end of the text that it stands for so far.
    var rest_at: ?usize = null;
    var skipped_to: usize = 0;
    while (true) {
        if (pattern_at < pattern.len and pattern[pattern_at] == '%') {
            pattern_at += 1;
            rest_at = pattern_at;
            skipped_to = text_at;
            continue;
        }
        if (text_at == text.len) return pattern_at == pattern.len;
        const text_length = characters_mod.lengthAt(text, text_at);
        if (pattern_at < pattern.len) {
            const is_any = pattern[pattern_at] == '_';
            const at = pattern_at + @intFromBool(pattern[pattern_at] == escape);
            if (at == pattern.len) {
                const words = "LIKE pattern must not end with escape character";
                return reason.give(error.InvalidPattern, "22025", words, .{});
            }
            const length = characters_mod.lengthAt(pattern, at);
            const character = text[text_at..][0..text_length];
            if (is_any or isSame(character, pattern[at..][0..length], options)) {
                text_at += text_length;
                pattern_at = at + length;
                continue;
            }
        }
        pattern_at = rest_at orelse return false;
        skipped_to += characters_mod.lengthAt(text, skipped_to);
        if (pattern_at < pattern.len and !options.ignore_case) {
            if (isStart(pattern[pattern_at])) {
                skipped_to = std.mem.findScalarPos(u8, text, skipped_to, pattern[pattern_at]) orelse
                    return false;
            }
        }
        text_at = skipped_to;
    }
}

/// Whether a byte of a pattern stands for itself, and no other character has it inside.
fn isStart(byte: u8) bool {
    return switch (byte) {
        '%', '_', escape, 0x80...0xbf => false,
        else => true,
    };
}

fn isSame(a: []const u8, b: []const u8, options: LikeOptions) bool {
    if (std.mem.eql(u8, a, b)) return true;
    if (!options.ignore_case) return false;
    if (a.len == 1 and b.len == 1) return std.ascii.toLower(a[0]) == std.ascii.toLower(b[0]);
    // Bytes that are no character are only the same as themselves.
    const left = std.unicode.utf8Decode(a) catch return false;
    const right = std.unicode.utf8Decode(b) catch return false;
    return letters.small(left) == letters.small(right);
}

/// Whether the whole text fits.
pub fn isSimilar(
    gpa: Allocator,
    text: []const u8,
    pattern: []const u8,
    options: LikeOptions,
) (regex.Error || error{InvalidArgument})!bool {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const codes = (try Characters.init(arena, try expressionOf(arena, pattern, "\\"))).codes;
    const own_options: regex.Options = .{ .ignore_case = options.ignore_case };
    const expression = try compile(arena, codes, own_options, .not_needed);
    const text_codes = (try Characters.init(arena, text)).codes;
    var searcher = try expression.searcher(arena, text_codes);
    return searcher.isMatch();
}

/// A regular expression of a statement. The error says what is wrong with it.
pub fn compile(
    arena: Allocator,
    pattern: []const u21,
    options: regex.Options,
    groups: regex.Regex.Groups,
) regex.Error!regex.Regex {
    var fault: regex.Fault = .options;
    return regex.Regex.compile(arena, pattern, options, groups, &fault) catch |err| {
        if (err != error.InvalidPattern) return err;
        const text = "invalid regular expression: {s}";
        return reason.give(error.InvalidPattern, "2201B", text, .{fault.text()});
    };
}

/// The regular expression that means the same as a pattern of `SIMILAR TO`, as PostgreSQL writes
/// it. The character behind an escape character stands for itself, but a `"` divides the pattern in
/// three parts, and `substring` gives the text of the one in the middle. There is no escape
/// character if the text for it is empty.
pub fn expressionOf(
    gpa: Allocator,
    pattern: []const u8,
    own_escape: []const u8,
) error{ OutOfMemory, InvalidArgument }![]u8 {
    if (own_escape.len > 0 and characters_mod.lengthAt(own_escape, 0) != own_escape.len) {
        return wrongEscape();
    }
    var expression: std.ArrayList(u8) = .empty;
    errdefer expression.deinit(gpa);
    try expression.appendSlice(gpa, "^(?:");
    var brackets: Brackets = .{};
    var quote_count: usize = 0;
    var at: usize = 0;
    while (at < pattern.len) {
        const character = pattern[at..][0..characters_mod.lengthAt(pattern, at)];
        at += character.len;
        if (!std.mem.eql(u8, character, own_escape)) {
            const is_inside = brackets.depth > 0;
            brackets.take(character[0]);
            if (is_inside and character[0] == '\\') try expression.append(gpa, '\\');
            try expression.appendSlice(gpa, if (is_inside) character else plainPart(character));
            continue;
        }
        if (at == pattern.len) break;
        const next = pattern[at..][0..characters_mod.lengthAt(pattern, at)];
        at += next.len;
        if (next[0] == '"' and brackets.depth == 0) {
            quote_count += 1;
            try expression.appendSlice(gpa, try separator(quote_count));
        } else {
            brackets.take('x'); // It has no meaning, whatever it is.
            try expression.append(gpa, '\\');
            try expression.appendSlice(gpa, next);
        }
    }
    try expression.appendSlice(gpa, ")$");
    return expression.toOwnedSlice(gpa);
}

pub fn wrongEscape() error{InvalidArgument} {
    const err = reason.give(error.InvalidArgument, "22025", "invalid escape string", .{});
    reason.suggest("Escape string must be empty or one character.", .{});
    return err;
}

/// What a character means outside of brackets.
fn plainPart(character: []const u8) []const u8 {
    return switch (character[0]) {
        '%' => ".*",
        '_' => ".",
        '(' => "(?:",
        '\\' => "\\\\",
        '.' => "\\.",
        '^' => "\\^",
        '$' => "\\$",
        else => character,
    };
}

/// The end of a part of the pattern and the begin of the next one. The part in the middle is the
/// group. The first one takes as little as it can, and `{1,1}` says that.
fn separator(number: usize) error{InvalidArgument}![]const u8 {
    if (number == 1) return "){1,1}?(";
    if (number == 2) return "){1,1}(?:";
    const text = "SQL regular expression may not contain more than two " ++
        "escape-double-quote separators";
    return reason.give(error.InvalidArgument, "2200C", text, .{});
}

/// Where a pattern is in `[...]`, in which `%` and `_` stand for themselves. `[:alpha:]` inside has
/// its own brackets.
const Brackets = struct {
    depth: usize = 0,
    /// A `]` that comes first stands for itself, also behind a `^`.
    place: enum { start, behind_caret, inside } = .inside,

    fn take(self: *Brackets, sign: u8) void {
        if (self.depth == 0) {
            if (sign == '[') self.* = .{ .depth = 1, .place = .start };
            return;
        }
        const is_end = sign == ']' and self.place == .inside;
        if (is_end) self.depth -= 1;
        if (sign == '[') self.depth += 1;
        const is_caret = sign == '^' and self.place == .start;
        self.place = if (is_caret) .behind_caret else .inside;
    }
};

/// The same as `isLike` for texts and patterns without a backslash, with all ways to go on.
fn isLikeSlowly(text: []const u8, pattern: []const u8) bool {
    if (pattern.len == 0) return text.len == 0;
    if (pattern[0] == '%') {
        if (isLikeSlowly(text, pattern[1..])) return true;
        return text.len > 0 and isLikeSlowly(text[characters_mod.lengthAt(text, 0)..], pattern);
    }
    if (text.len == 0) return false;
    const character = text[0..characters_mod.lengthAt(text, 0)];
    const length = characters_mod.lengthAt(pattern, 0);
    if (pattern[0] != '_' and !std.mem.eql(u8, character, pattern[0..length])) return false;
    return isLikeSlowly(text[character.len..], pattern[length..]);
}

test "random patterns" {
    var prng: std.Random.DefaultPrng = .init(std.testing.random_seed);
    const random = prng.random();
    // The last two are parts of characters.
    const parts = [_][]const u8{ "%", "_", "a", "b", "가", "각", "é", "\xea", "\xb0" };
    var count: usize = 0;
    for (0..20_000) |_| {
        var text_buffer: [64]u8 = undefined;
        var text: std.ArrayList(u8) = .initBuffer(&text_buffer);
        for (0..random.uintLessThan(usize, 12)) |_| {
            text.appendSliceAssumeCapacity(parts[random.intRangeLessThan(usize, 2, parts.len)]);
        }
        var pattern_buffer: [64]u8 = undefined;
        var pattern: std.ArrayList(u8) = .initBuffer(&pattern_buffer);
        for (0..random.uintLessThan(usize, 8)) |_| {
            pattern.appendSliceAssumeCapacity(parts[random.uintLessThan(usize, parts.len)]);
        }
        errdefer std.debug.print("{x} {x}\n", .{ text.items, pattern.items });
        const expected = isLikeSlowly(text.items, pattern.items);
        try std.testing.expectEqual(expected, try isLike(text.items, pattern.items, .{}));
        count += @intFromBool(expected);
    }
    try std.testing.expect(count > 500);
}

//! `LIKE`, `ILIKE` and `SIMILAR TO`, as PostgreSQL has them: `_` is one character and not one
//! byte, and a backslash takes the meaning from the character behind it.

const std = @import("std");
const Allocator = std.mem.Allocator;

const characters_mod = @import("characters.zig");
const Characters = characters_mod.Characters;
const letters = @import("../util/letters.zig");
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
    if (endsInEscape(pattern)) return error.InvalidPattern;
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

fn endsInEscape(pattern: []const u8) bool {
    var count: usize = 0;
    while (count < pattern.len and pattern[pattern.len - 1 - count] == escape) count += 1;
    return count % 2 == 1;
}

/// Whether the whole text fits.
pub fn isSimilar(
    gpa: Allocator,
    text: []const u8,
    pattern: []const u8,
    options: LikeOptions,
) regex.Error!bool {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const codes = (try Characters.init(arena, pattern)).codes;
    const own_options: regex.Options = .{ .ignore_case = options.ignore_case };
    const expression: regex.Regex =
        try .compile(arena, try expressionOf(arena, codes), own_options, .not_needed);
    const text_codes = (try Characters.init(arena, text)).codes;
    var searcher = try expression.searcher(arena, text_codes);
    return searcher.isMatch();
}

/// The regular expression that means the same as a pattern of `SIMILAR TO`.
fn expressionOf(arena: Allocator, pattern: []const u21) regex.Error![]const u21 {
    var expression: std.ArrayList(u21) = .empty;
    try append(arena, &expression, "^(?:");
    var at: usize = 0;
    while (at < pattern.len) : (at += 1) {
        const character = pattern[at];
        switch (character) {
            '%' => try append(arena, &expression, ".*"),
            '_' => try append(arena, &expression, "."),
            '(' => try append(arena, &expression, "(?:"),
            '.', '^', '$' => try expression.appendSlice(arena, &.{ escape, character }),
            '[' => at = try appendBrackets(arena, &expression, pattern, at),
            escape => {
                at += 1;
                // `\"` divides a pattern for SUBSTRING.
                if (at == pattern.len or pattern[at] == '"') return error.InvalidPattern;
                try expression.appendSlice(arena, &.{ escape, pattern[at] });
            },
            else => try expression.append(arena, character),
        }
    }
    try append(arena, &expression, ")$");
    return expression.items;
}

fn append(arena: Allocator, expression: *std.ArrayList(u21), text: []const u8) !void {
    for (text) |byte| try expression.append(arena, byte);
}

/// Returns the place of the last one of the brackets. `%` and `_` mean themselves in them.
fn appendBrackets(
    arena: Allocator,
    expression: *std.ArrayList(u21),
    pattern: []const u21,
    start: usize,
) regex.Error!usize {
    var at = start + 1;
    if (at < pattern.len and pattern[at] == '^') at += 1;
    const first = at;
    while (at < pattern.len and (at == first or pattern[at] != ']')) : (at += 1) {
        if (pattern[at] == escape) at += 1;
        if (at + 1 >= pattern.len or pattern[at] != '[') continue;
        // The brackets of `[:alpha:]` in the brackets.
        const kind = pattern[at + 1];
        if (kind != ':' and kind != '.' and kind != '=') continue;
        at += 2;
        while (at + 1 < pattern.len and !(pattern[at] == kind and pattern[at + 1] == ']')) at += 1;
        at += 1;
    }
    if (at >= pattern.len) return error.InvalidPattern;
    try expression.appendSlice(arena, pattern[start .. at + 1]);
    return at;
}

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

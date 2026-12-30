//! The functions for regular expressions, as PostgreSQL has them. All places are counted in
//! characters, from 1.

const std = @import("std");
const Allocator = std.mem.Allocator;

const characters_mod = @import("characters.zig");
const Characters = characters_mod.Characters;
const function_mod = @import("function.zig");
const Argument = function_mod.Argument;
const Database = @import("engine.zig").Database;
const Entry = function_mod.Entry;
const Error = function_mod.Error;
const Function = function_mod.Function;
const Match = regex.Match;
const pattern_mod = @import("pattern.zig");
const regex = @import("../util/regex.zig");
const reason = @import("reason.zig");
const Regex = regex.Regex;
const set_function = @import("set_function.zig");
const Value = @import("executor.zig").Value;

/// A longer text is an error, as in PostgreSQL.
const bytes_max = 1 << 30;

pub const functions = [_]Entry{
    .{ "regexp_count", optional(&.{ .text, .text, .integer, .text }, 2, countMatches) },
    .{ "regexp_instr", optional(
        &.{ .text, .text, .integer, .integer, .integer, .text, .integer },
        2,
        placeOf,
    ) },
    .{ "regexp_like", optional(&.{ .text, .text, .text }, 2, isMatch) },
    .{ "regexp_match", optional(&.{ .text, .text, .text }, 2, firstMatch) },
    // The fourth one is the options or the place at which the search begins.
    .{ "regexp_replace", optional(&.{ .text, .text, .text, .any, .integer, .text }, 3, replace) },
    .{ "regexp_split_to_array", optional(&.{ .text, .text, .text }, 2, split) },
    .{ "regexp_substr", optional(
        &.{ .text, .text, .integer, .integer, .text, .integer },
        2,
        textOf,
    ) },
};

fn optional(
    comptime arguments: []const Argument,
    comptime required: usize,
    comptime call: fn (Allocator, []const Value) Error!Value,
) Function {
    return .{ .arguments = arguments, .required = required, .call = call };
}

/// The options of a call. Unlike the ones of an expression, they have `g` for all matches.
const Flags = struct {
    options: regex.Options = .{},
    is_global: bool = false,

    fn parse(text: []const u8) Error!Flags {
        var flags: Flags = .{};
        for (text, 0..) |letter, i| switch (letter) {
            'g' => flags.is_global = true,
            else => flags.options.set(letter) catch |err| switch (err) {
                error.InvalidPattern => {
                    const wrong = text[i..][0..characters_mod.lengthAt(text, i)];
                    const words = "invalid regular expression option: \"{s}\"";
                    return reason.give(error.InvalidArgument, "22023", words, .{wrong});
                },
                else => return err,
            },
        };
        return flags;
    }

    /// For a function that finds one match, or always all.
    fn parseWithoutGlobal(comptime function: []const u8, text: []const u8) Error!Flags {
        const flags: Flags = try .parse(text);
        if (!flags.is_global) return flags;
        const words = function ++ "() does not support the \"global\" option";
        const err = reason.give(error.InvalidArgument, "22023", words, .{});
        if (comptime std.mem.eql(u8, function, "regexp_match")) {
            reason.suggest("Use the regexp_matches function instead.", .{});
        }
        return err;
    }
};

fn wrongNumber(comptime parameter: []const u8, number: i64) error{InvalidArgument} {
    const words = "invalid value for parameter \"" ++ parameter ++ "\": {d}";
    return reason.give(error.InvalidArgument, "22023", words, .{number});
}

/// The matches of an expression in a text, one after the other.
const Matches = struct {
    characters: Characters,
    expression: *const Regex,
    searcher: regex.Searcher,
    /// Where the next search begins.
    from: usize,

    fn init(
        arena: Allocator,
        text: []const u8,
        pattern: []const u8,
        options: regex.Options,
        start: i64,
        groups: Regex.Groups,
    ) Error!Matches {
        if (start < 1) return wrongNumber("start", start);
        const pattern_codes = (try Characters.init(arena, pattern)).codes;
        const expression = try arena.create(Regex);
        expression.* = try pattern_mod.compile(arena, pattern_codes, options, groups);
        const characters: Characters = try .init(arena, text);
        return .{
            .characters = characters,
            .expression = expression,
            .searcher = try expression.searcher(arena, characters.codes),
            .from = std.math.cast(usize, start - 1) orelse std.math.maxInt(usize),
        };
    }

    fn next(self: *Matches) Error!?Match {
        const match = try self.searcher.find(self.from) orelse return null;
        // The same empty match would be found again and again.
        self.from = match.end + @intFromBool(match.start == match.end);
        return match;
    }

    /// The match with this number, from 1.
    fn at(self: *Matches, number: i64) Error!?Match {
        if (number < 1) return wrongNumber("n", number);
        for (1..@intCast(number)) |_| _ = try self.next() orelse return null;
        return self.next();
    }

    fn groupsOf(self: *Matches, arena: Allocator, match: Match) Error![]const ?Match {
        const groups = try arena.alloc(?Match, self.expression.groups_count);
        try self.searcher.divide(match, groups);
        return groups;
    }

    fn textOf(self: *const Matches, match: Match) []const u8 {
        return self.characters.slice(match.start, match.end);
    }
};

fn integerAt(arguments: []const Value, index: usize, default: i64) i64 {
    return if (index < arguments.len) arguments[index].integer else default;
}

fn textAt(arguments: []const Value, index: usize) []const u8 {
    return if (index < arguments.len) arguments[index].text else "";
}

fn isMatch(gpa: Allocator, arguments: []const Value) Error!Value {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const flags: Flags = try .parseWithoutGlobal("regexp_like", textAt(arguments, 2));
    var matches: Matches = try .init(
        arena.allocator(),
        arguments[0].text,
        arguments[1].text,
        flags.options,
        1,
        .not_needed,
    );
    return .{ .boolean = try matches.searcher.isMatch() };
}

/// Whether a part of the text matches.
pub fn fits(
    gpa: Allocator,
    text: []const u8,
    pattern: []const u8,
    ignores_case: bool,
) Error!bool {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const options: regex.Options = .{ .ignore_case = ignores_case };
    var matches: Matches = try .init(arena.allocator(), text, pattern, options, 1, .not_needed);
    return matches.searcher.isMatch();
}

fn countMatches(gpa: Allocator, arguments: []const Value) Error!Value {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const flags: Flags = try .parseWithoutGlobal("regexp_count", textAt(arguments, 3));
    var matches: Matches = try .init(
        arena.allocator(),
        arguments[0].text,
        arguments[1].text,
        flags.options,
        integerAt(arguments, 2, 1),
        .not_needed,
    );
    var count: i64 = 0;
    while (try matches.next() != null) count += 1;
    return .{ .integer = count };
}

/// The text of the first group in the first match, or of the match itself if there are no groups.
/// `substring(text, pattern)` gives it.
pub fn firstGroup(gpa: Allocator, text: []const u8, pattern: []const u8) Error!Value {
    const found = try firstMatch(gpa, &.{ .{ .text = text }, .{ .text = pattern } });
    defer found.free(gpa);
    return if (found == .array) found.array[0].dupe(gpa) else .null_value;
}

/// The texts of the groups in the first match, or the match itself if there are no groups.
fn firstMatch(gpa: Allocator, arguments: []const Value) Error!Value {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const flags: Flags = try .parseWithoutGlobal("regexp_match", textAt(arguments, 2));
    var matches: Matches =
        try .init(arena, arguments[0].text, arguments[1].text, flags.options, 1, .needed);
    const match = try matches.next() orelse return .null_value;
    return groupTexts(gpa, arena, &matches, match);
}

/// `regexp_matches`: what `regexp_match` gives, for each match with the option `g`.
pub const matches_function: set_function.Function = .{
    .args_min = 2,
    .args_max = 3,
    .types = &.{.{ .column_type = .array, .modifier = .{ .element = .text } }},
    .rows = allMatches,
};

fn allMatches(
    _: *Database,
    arena: Allocator,
    arguments: []const Value,
) Error![]const []const Value {
    for (arguments) |argument| switch (argument) {
        .null_value => return &.{},
        .text => {},
        else => return error.TypeError,
    };
    const flags: Flags = try .parse(textAt(arguments, 2));
    var matches: Matches =
        try .init(arena, arguments[0].text, arguments[1].text, flags.options, 1, .needed);
    var rows: std.ArrayList([]const Value) = .empty;
    while (try matches.next()) |match| {
        const row = try arena.alloc(Value, 1);
        row[0] = try groupTexts(arena, arena, &matches, match);
        try rows.append(arena, row);
        if (!flags.is_global) break;
    }
    return rows.items;
}

/// The texts of the groups in a match, or the match itself if there are no groups.
fn groupTexts(gpa: Allocator, arena: Allocator, matches: *Matches, match: Match) Error!Value {
    const groups = try matches.groupsOf(arena, match);
    const parts = if (groups.len > 0) groups else &[_]?Match{match};
    const values = try gpa.alloc(Value, parts.len);
    var count: usize = 0;
    errdefer {
        for (values[0..count]) |value| value.free(gpa);
        gpa.free(values);
    }
    for (parts, values) |maybe_part, *value| {
        value.* = if (maybe_part) |part|
            .{ .text = try gpa.dupe(u8, matches.textOf(part)) }
        else
            .null_value;
        count += 1;
    }
    return .{ .array = values };
}

/// The parts of a text between the matches. An empty match at an end of the text, or right behind
/// another match, divides nothing.
fn split(gpa: Allocator, arguments: []const Value) Error!Value {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const flags: Flags = try .parseWithoutGlobal("regexp_split_to_array", textAt(arguments, 2));
    var matches: Matches =
        try .init(arena, arguments[0].text, arguments[1].text, flags.options, 1, .not_needed);
    const text_end = matches.characters.codes.len;
    var parts: std.ArrayList(Match) = .empty;
    var part_start: usize = 0;
    var last_end: usize = 0;
    while (try matches.next()) |match| {
        defer last_end = match.end;
        if (match.start >= text_end or match.end <= last_end) continue;
        try parts.append(arena, .{ .start = part_start, .end = match.start });
        part_start = match.end;
    }
    try parts.append(arena, .{ .start = part_start, .end = text_end });

    const values = try gpa.alloc(Value, parts.items.len);
    var count: usize = 0;
    errdefer {
        for (values[0..count]) |value| value.free(gpa);
        gpa.free(values);
    }
    for (parts.items, values) |part, *value| {
        value.* = .{ .text = try gpa.dupe(u8, matches.textOf(part)) };
        count += 1;
    }
    return .{ .array = values };
}

/// The match with a number, or what one of its groups matched. Null if there is none.
fn find(
    arena: Allocator,
    matches: *Matches,
    number: i64,
    group: i64,
) Error!?Match {
    if (group < 0) return wrongNumber("subexpr", group);
    const match = try matches.at(number) orelse return null;
    // An expression without groups is its own first group.
    if (group == 0 or (group == 1 and matches.expression.groups_count == 0)) return match;
    if (group > matches.expression.groups_count) return null;
    return (try matches.groupsOf(arena, match))[@intCast(group - 1)];
}

/// Where the match begins, or 0 if there is none.
fn placeOf(gpa: Allocator, arguments: []const Value) Error!Value {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const is_end = switch (integerAt(arguments, 4, 0)) {
        0 => false,
        1 => true,
        else => |number| return wrongNumber("endoption", number),
    };
    const flags: Flags = try .parseWithoutGlobal("regexp_instr", textAt(arguments, 5));
    const start = integerAt(arguments, 2, 1);
    var matches: Matches =
        try .init(arena, arguments[0].text, arguments[1].text, flags.options, start, .needed);
    const number = integerAt(arguments, 3, 1);
    const match = try find(arena, &matches, number, integerAt(arguments, 6, 0)) orelse
        return .{ .integer = 0 };
    // The end is the place behind the last character.
    return .{ .integer = @intCast(1 + if (is_end) match.end else match.start) };
}

fn textOf(gpa: Allocator, arguments: []const Value) Error!Value {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const flags: Flags = try .parseWithoutGlobal("regexp_substr", textAt(arguments, 4));
    const start = integerAt(arguments, 2, 1);
    var matches: Matches =
        try .init(arena, arguments[0].text, arguments[1].text, flags.options, start, .needed);
    const number = integerAt(arguments, 3, 1);
    const match = try find(arena, &matches, number, integerAt(arguments, 5, 0)) orelse
        return .null_value;
    return .{ .text = try gpa.dupe(u8, matches.textOf(match)) };
}

/// `regexp_replace(text, pattern, new, options)` or `(text, pattern, new, start, number, options)`.
/// The number 0 is for all matches.
fn replace(gpa: Allocator, arguments: []const Value) Error!Value {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var flags: Flags = .{};
    var start: i64 = 1;
    if (arguments.len == 4 and arguments[3] == .text) {
        flags = try .parse(arguments[3].text);
    } else if (arguments.len >= 4) {
        if (arguments[3] != .integer) return error.TypeError;
        start = arguments[3].integer;
        flags = try .parse(textAt(arguments, 5));
    }
    const number = integerAt(arguments, 4, if (flags.is_global) 0 else 1);
    if (number < 0) return wrongNumber("n", number);
    const new: Replacement = try .parse(arena, arguments[2].text);
    const groups: Regex.Groups = if (new.has_groups) .needed else .not_needed;
    var matches: Matches =
        try .init(arena, arguments[0].text, arguments[1].text, flags.options, start, groups);
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(gpa);
    var copied_to: usize = 0;
    var count: i64 = 0;
    while (try matches.next()) |match| {
        count += 1;
        if (number > 0 and count < number) continue;
        try result.appendSlice(gpa, matches.characters.slice(copied_to, match.start));
        try new.appendTo(gpa, &result, arena, &matches, match);
        if (result.items.len > bytes_max) return error.ValueOutOfRange;
        copied_to = match.end;
        if (number > 0) break;
    }
    const end = matches.characters.codes.len;
    try result.appendSlice(gpa, matches.characters.slice(copied_to, end));
    return .{ .text = try result.toOwnedSlice(gpa) };
}

/// The new text for a match: `\1` is what the first group matched, `\&` the whole match.
const Replacement = struct {
    parts: []const Part,
    has_groups: bool,

    const Part = union(enum) { text: []const u8, group: usize, match };

    fn parse(arena: Allocator, text: []const u8) Allocator.Error!Replacement {
        var parts: std.ArrayList(Part) = .empty;
        var has_groups = false;
        var start: usize = 0;
        var at: usize = 0;
        while (std.mem.indexOfScalarPos(u8, text, at, '\\')) |escape_at| {
            at = escape_at + 1;
            if (at == text.len) break;
            const part: Part = switch (text[at]) {
                '1'...'9' => |digit| .{ .group = digit - '1' },
                '&' => .match,
                '\\' => .{ .text = "\\" },
                else => continue, // The backslash means itself.
            };
            has_groups = has_groups or part == .group;
            try parts.append(arena, .{ .text = text[start..escape_at] });
            try parts.append(arena, part);
            at += 1;
            start = at;
        }
        try parts.append(arena, .{ .text = text[start..] });
        return .{ .parts = parts.items, .has_groups = has_groups };
    }

    fn appendTo(
        self: Replacement,
        gpa: Allocator,
        result: *std.ArrayList(u8),
        arena: Allocator,
        matches: *Matches,
        match: Match,
    ) Error!void {
        const groups = if (self.has_groups) try matches.groupsOf(arena, match) else &.{};
        for (self.parts) |part| {
            const matched: ?Match = switch (part) {
                .text => |text| {
                    try result.appendSlice(gpa, text);
                    continue;
                },
                .match => match,
                .group => |index| if (index < groups.len) groups[index] else null,
            };
            if (matched) |found| try result.appendSlice(gpa, matches.textOf(found));
        }
    }
};

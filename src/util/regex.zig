//! Regular expressions with the syntax and the rules of PostgreSQL: the match that begins first is
//! taken, and of these the longest one, or the shortest if the first quantifier is like `*?`.
//!
//! The time for a search grows with the length of the text times the length of the expression. No
//! expression makes it grow faster. That is why `\1` in an expression is not supported.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const fixed = @import("regex/fixed.zig");
const parser = @import("regex/parser.zig");
const plan_mod = @import("regex/plan.zig");
const program_mod = @import("regex/program.zig");
const Compiler = program_mod.Compiler;
const Machine = program_mod.Machine;
const Program = program_mod.Program;

pub const Match = program_mod.Match;
pub const Fixed = fixed.Fixed;

pub const Error = error{
    /// Not a regular expression.
    InvalidPattern,
    /// It has something that is not supported here, or is too large.
    UnsupportedPattern,
    OutOfMemory,
};

/// What is wrong with an expression that is none.
pub const Fault = enum {
    options,
    embedded_option,
    parentheses,
    brackets,
    braces,
    repetition,
    /// There is nothing in front of a `*`, or nothing that can be repeated.
    operand,
    escape,
    group_number,
    range,
    class,

    /// In the words of PostgreSQL.
    pub fn text(self: Fault) []const u8 {
        return switch (self) {
            .options => "the options exclude each other",
            .embedded_option => "invalid embedded option",
            .parentheses => "parentheses () not balanced",
            .brackets => "brackets [] not balanced",
            .braces => "braces {} not balanced",
            .repetition => "invalid repetition count(s)",
            .operand => "quantifier operand invalid",
            .escape => "invalid escape \\ sequence",
            .group_number => "invalid backreference number",
            .range => "invalid character range",
            .class => "invalid character class",
        };
    }
};

pub const Options = struct {
    /// Only the letters A to Z have another case.
    ignore_case: bool = false,
    /// `.` and `[^a]` do not match a newline.
    newline_stops: bool = false,
    /// `^` and `$` match at the start and the end of each line.
    has_line_anchors: bool = false,
    /// All characters mean themselves.
    is_literal: bool = false,
    /// Blanks and comments with `#` do not count.
    is_expanded: bool = false,

    /// Sets the option that has this letter in PostgreSQL. A later one wins.
    pub fn set(self: *Options, letter: u8) Error!void {
        switch (letter) {
            'c' => self.ignore_case = false,
            'i' => self.ignore_case = true,
            'm', 'n' => self.setNewlines(true, true),
            'p' => self.setNewlines(true, false),
            'q' => self.is_literal = true,
            's' => self.setNewlines(false, false),
            't' => self.is_expanded = false,
            'w' => self.setNewlines(false, true),
            'x' => self.is_expanded = true,
            // The syntaxes of older programs.
            'b', 'e' => return error.UnsupportedPattern,
            else => return error.InvalidPattern,
        }
    }

    fn setNewlines(self: *Options, stops: bool, has_anchors: bool) void {
        self.newline_stops = stops;
        self.has_line_anchors = has_anchors;
    }
};

pub const Regex = struct {
    program: *const Program,
    plan: plan_mod.Plan,
    groups_count: u32,
    programs_count: u32,

    pub const Groups = enum { needed, not_needed };

    /// Lives as long as the arena. Sets `fault` with `error.InvalidPattern`.
    pub fn compile(
        arena: Allocator,
        pattern: []const u21,
        options: Options,
        groups: Groups,
        fault: *Fault,
    ) Error!Regex {
        var compiler: Compiler = .{ .arena = arena };
        errdefer fault.* = compiler.fault;
        const parsed = try parser.parse(&compiler, pattern, options, groups);
        const program = try compiler.compile(parsed.node, .forward);
        const plan = try plan_mod.make(&compiler, parsed.node);
        return .{
            .program = program,
            .plan = plan,
            .groups_count = parsed.groups_count,
            .programs_count = compiler.programs_count,
        };
    }

    /// What each text has that an expression matches, or null if they have nothing in common.
    pub fn fixedOf(arena: Allocator, pattern: []const u21, options: Options) Error!?Fixed {
        var compiler: Compiler = .{ .arena = arena };
        const parsed = try parser.parse(&compiler, pattern, options, .not_needed);
        return fixed.of(arena, parsed.node);
    }

    /// The text has to live as long as the searcher.
    pub fn searcher(self: *const Regex, arena: Allocator, text: []const u21) Error!Searcher {
        return .{ .regex = self, .machine = try .init(arena, self.programs_count, text) };
    }
};

/// Finds matches in one text.
pub const Searcher = struct {
    regex: *const Regex,
    machine: Machine,

    pub fn isMatch(self: *Searcher) Error!bool {
        var run = try self.machine.run(self.regex.program, .all, 0, self.machine.text.len);
        return try run.next() != null;
    }

    /// The first match that begins at `from` or later. What is before `from` counts for `^` and
    /// its like.
    pub fn find(self: *Searcher, from: usize) Error!?Match {
        const program = self.regex.program;
        const text_end = self.machine.text.len;
        if (from > text_end) return null;
        var start: ?usize = null;
        var search = try self.machine.run(program, .all, from, text_end);
        while (try search.next()) |match| {
            start = match.start;
            search.onlyBefore(match.start);
        }
        var match: Match = .{ .start = start orelse return null, .end = undefined };
        var ends = try self.machine.run(program, .{ .at = match.start }, match.start, text_end);
        while (try ends.next()) |found| {
            match.end = found.end;
            if (self.regex.plan.traits.preference == .shortest) break;
        }
        return match;
    }

    /// Sets what each group matched, or null for a group that took no part. The groups have to
    /// be `needed`.
    pub fn divide(self: *Searcher, match: Match, groups: []?Match) Error!void {
        assert(groups.len == self.regex.groups_count);
        @memset(groups, null);
        try plan_mod.divide(&self.machine, &self.regex.plan, match, groups);
    }
};

//! The language of JSONPATH: `$.items[*] ? (@.price < 10).name`.
//!
//! A path is a chain of steps. The first one says where it begins, and each other one what to do
//! with what the steps before it have led to. `json_path_run.zig` follows a path.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

const Characters = @import("characters.zig").Characters;
const json = @import("json.zig");
const reason = @import("reason.zig");
const regex = @import("../util/regex.zig");
const Scanner = @import("json_path_scan.zig").Scanner;
const Symbol = Scanner.Symbol;
const Token = Scanner.Token;

pub const Error = json.Error;

pub const Path = struct {
    /// Whether a step that does not fit what it gets is an error.
    is_strict: bool,
    first: *const Step,
};

pub const Step = struct {
    kind: Kind,
    next: ?*Step = null,
    /// How deep steps are in this one, itself included, and in those behind it.
    depth: u32,

    pub const Kind = union(enum) {
        // Where a chain begins.
        root,
        /// What the condition around it is about.
        current,
        /// The place of the last element of the array.
        last,
        null,
        boolean: bool,
        /// As JSONB has it.
        number: []const u8,
        /// With its quotes, as JSONB has it.
        string: []const u8,
        variable: []const u8,

        // Where it goes on.
        member: []const u8,
        any_member,
        any_element,
        elements: []const Range,
        any_below: Levels,
        filter: *Step,
        method: Method,
        /// A template can say how the text of the moment is written.
        datetime: ?[]const u8,

        // What is computed.
        plus: *Step,
        minus: *Step,
        arithmetic: struct { operator: Operator, sides: Sides },

        // Conditions.
        comparison: struct { operator: Comparison, sides: Sides },
        both: Sides,
        either: Sides,
        not: *Step,
        is_unknown: *Step,
        exists: *Step,
        starts_with: Sides,
        like_regex: Pattern,

        fn depth(self: Kind) u32 {
            return switch (self) {
                .filter, .plus, .minus, .not, .is_unknown, .exists => |inner| inner.depth,
                .arithmetic => |arithmetic| arithmetic.sides.depth(),
                .comparison => |comparison| comparison.sides.depth(),
                .both, .either, .starts_with => |sides| sides.depth(),
                .like_regex => |like| like.text.depth,
                .elements => |ranges| {
                    var most: u32 = 0;
                    for (ranges) |range| {
                        const last = if (range.last) |last| last.depth else 0;
                        most = @max(most, range.first.depth, last);
                    }
                    return most;
                },
                else => 0,
            };
        }
    };

    /// Whether it is true, false or unknown, and so stands only where a condition is wanted.
    pub fn isCondition(self: *const Step) bool {
        return self.next == null and switch (self.kind) {
            .comparison, .both, .either, .not, .is_unknown, .exists => true,
            .starts_with, .like_regex => true,
            else => false,
        };
    }

    /// The higher, the closer it holds its sides.
    fn priority(self: *const Step) u8 {
        return switch (self.kind) {
            .either => 0,
            .both => 1,
            .comparison, .starts_with => 2,
            .arithmetic => |arithmetic| if (arithmetic.operator.isSum()) 3 else 4,
            .plus, .minus => 5,
            else => 6,
        };
    }
};

pub const Sides = struct {
    left: *Step,
    right: *Step,

    fn depth(self: Sides) u32 {
        return @max(self.left.depth, self.right.depth);
    }
};

/// `[1 to last]`, or one element if there is no `last`.
pub const Range = struct { first: *Step, last: ?*Step };

/// How far below. `last` stands for the values that have nothing below.
pub const Levels = struct {
    first: u32,
    last: u32,

    pub const deepest = std.math.maxInt(u32);
};

pub const Method = enum { abs, ceiling, double, floor, keyvalue, size, type };

pub const Operator = enum {
    add,
    subtract,
    multiply,
    divide,
    remainder,

    pub fn symbol(self: Operator) []const u8 {
        return switch (self) {
            .add => "+",
            .subtract => "-",
            .multiply => "*",
            .divide => "/",
            .remainder => "%",
        };
    }

    fn isSum(self: Operator) bool {
        return self == .add or self == .subtract;
    }
};

pub const Comparison = enum {
    equal,
    not_equal,
    less,
    less_or_equal,
    greater,
    greater_or_equal,

    fn symbol(self: Comparison) []const u8 {
        return switch (self) {
            .equal => "==",
            .not_equal => "!=",
            .less => "<",
            .less_or_equal => "<=",
            .greater => ">",
            .greater_or_equal => ">=",
        };
    }
};

pub const Pattern = struct {
    text: *Step,
    pattern: []const u8,
    flags: Flags,

    pub const Flags = packed struct {
        ignores_case: bool = false,
        dot_matches_newline: bool = false,
        has_line_anchors: bool = false,
        /// Only together with `is_literal`, where it has no meaning.
        is_expanded: bool = false,
        is_literal: bool = false,

        pub fn options(self: Flags) regex.Options {
            // The others say how to read a sign that stands for something else.
            if (self.is_literal) return .{ .ignore_case = self.ignores_case, .is_literal = true };
            return .{
                .ignore_case = self.ignores_case,
                .newline_stops = !self.dot_matches_newline,
                .has_line_anchors = self.has_line_anchors,
            };
        }

        fn write(self: Flags, writer: *Writer) Writer.Error!void {
            if (self == Flags{}) return;
            try writer.writeAll(" flag \"");
            if (self.ignores_case) try writer.writeByte('i');
            if (self.dot_matches_newline) try writer.writeByte('s');
            if (self.has_line_anchors) try writer.writeByte('m');
            if (self.is_expanded) try writer.writeByte('x');
            if (self.is_literal) try writer.writeByte('q');
            try writer.writeByte('"');
        }
    };
};

// ── Reading ──

const syntax_error = "42601";
const stack_bytes_max = 1024 * 1024;
/// How deep steps can be in others. `1 + 1 + 1` is so without parentheses.
const depth_max = 2000;

fn tooDeep() Error {
    return reason.give(error.ValueOutOfRange, "54001", "stack depth limit exceeded", .{});
}

/// All of the path lives in the arena, or in `text`.
pub fn parse(arena: Allocator, text: []const u8) Error!Path {
    if (text.len == 0) {
        const format = "invalid input syntax for type jsonpath: \"\"";
        return reason.give(error.InvalidValue, "22P02", format, .{});
    }
    var scanner: Scanner = .{ .arena = arena, .text = text };
    try scanner.advance();
    var parser: Parser = .{ .arena = arena, .scanner = &scanner, .stack_start = @frameAddress() };
    const is_strict = scanner.isWord("strict");
    if (is_strict or scanner.isWord("lax")) try scanner.advance();
    const first = try parser.expression(0);
    if (scanner.token != .end) return scanner.refuse();
    if (parser.misplaced) |misplaced| {
        const format = "{s}";
        return reason.give(error.InvalidValue, syntax_error, format, .{switch (misplaced) {
            .current => "@ is not allowed in root expressions",
            .last => "LAST is allowed only in array subscripts",
        }});
    }
    return .{ .is_strict = is_strict, .first = first };
}

/// The text of a path as PostgreSQL writes it.
pub fn normalized(gpa: Allocator, text: []const u8) Error![]u8 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const path = try parse(arena.allocator(), text);
    var writer: Writer.Allocating = .init(gpa);
    defer writer.deinit();
    write(&writer.writer, path) catch return error.OutOfMemory;
    return writer.toOwnedSlice();
}

const Parser = struct {
    arena: Allocator,
    scanner: *Scanner,
    stack_start: usize,
    /// How many conditions are around, which `@` needs.
    filters_count: u32 = 0,
    /// How many `[...]` are around, which `last` needs.
    subscripts_count: u32 = 0,
    /// The first one that stands where it means nothing. An error in the syntax goes before it.
    misplaced: ?Misplaced = null,

    const Misplaced = enum { current, last };

    fn make(self: *Parser, kind: Step.Kind) Error!*Step {
        const depth = 1 + kind.depth();
        if (depth > depth_max) return tooDeep();
        const step = try self.arena.create(Step);
        step.* = .{ .kind = kind, .depth = depth };
        return step;
    }

    fn take(self: *Parser, symbol: Symbol) Error!bool {
        if (!self.scanner.isSymbol(symbol)) return false;
        try self.scanner.advance();
        return true;
    }

    fn expect(self: *Parser, symbol: Symbol) Error!void {
        if (!try self.take(symbol)) return self.scanner.refuse();
    }

    fn takeWord(self: *Parser, word: []const u8) Error!bool {
        if (!self.scanner.isWord(word)) return false;
        try self.scanner.advance();
        return true;
    }

    /// Operators that bind less than `least` end it. What is in parentheses is on a list and not on
    /// the stack, because the text of `1 + 1 + 1` is `((1 + 1) + 1)`.
    fn expression(self: *Parser, least: u8) Error!*Step {
        const taken = @max(self.stack_start, @frameAddress()) -
            @min(self.stack_start, @frameAddress());
        if (taken > stack_bytes_max) return tooDeep();
        var open: std.ArrayList(Open) = .empty;
        var step = try self.operand(&open, least);
        while (true) {
            const infix = self.infixOrNone();
            const priority = if (infix) |this| this.priority() else 0;
            step = try self.finish(&open, step, priority);
            const this = infix orelse {
                step = try self.close(open.pop() orelse return step, step);
                continue;
            };
            if (open.items.len == 0 and priority < least) return step;
            const left = if (this.joinsConditions())
                try self.condition(step)
            else
                try self.value(step);
            try self.scanner.advance();
            step = switch (this) {
                .starts_with => try self.startsWith(left),
                .like_regex => try self.likeRegex(left),
                else => step: {
                    try open.append(self.arena, .{ .infix = .{ .operator = this, .left = left } });
                    break :step try self.operand(&open, least);
                },
            };
        }
    }

    /// What has begun and needs a step to end with.
    const Open = union(enum) {
        group,
        /// `!(`
        negation,
        plus,
        minus,
        infix: struct { operator: Infix, left: *Step },
    };

    const Infix = union(enum) {
        either,
        both,
        comparison: Comparison,
        starts_with,
        like_regex,
        arithmetic: Operator,

        fn priority(self: Infix) u8 {
            return switch (self) {
                .either => 1,
                .both => 2,
                .comparison, .starts_with, .like_regex => 3,
                .arithmetic => |operator| if (operator.isSum()) priority_of_sum else 5,
            };
        }

        fn joinsConditions(self: Infix) bool {
            return self == .either or self == .both;
        }
    };

    const priority_of_sum = 4;

    fn infixOrNone(self: *const Parser) ?Infix {
        if (self.scanner.isWord("starts")) return .starts_with;
        if (self.scanner.isWord("like_regex")) return .like_regex;
        if (self.scanner.comparison()) |operator| return .{ .comparison = operator };
        return switch (self.scanner.symbolOrNone()) {
            .either => .either,
            .both => .both,
            .@"+" => .{ .arithmetic = .add },
            .@"-" => .{ .arithmetic = .subtract },
            .@"*" => .{ .arithmetic = .multiply },
            .@"/" => .{ .arithmetic = .divide },
            .@"%" => .{ .arithmetic = .remainder },
            else => null,
        };
    }

    /// The next chain, and the signs and parentheses before it.
    fn operand(self: *Parser, open: *std.ArrayList(Open), least: u8) Error!*Step {
        while (true) {
            const takes_condition = if (open.getLastOrNull()) |around| switch (around) {
                .group, .negation => true,
                .plus, .minus => false,
                .infix => |infix| infix.operator.joinsConditions(),
            } else least < priority_of_sum;
            const next: Open = switch (self.scanner.symbolOrNone()) {
                .@"(" => .group,
                .@"+" => .plus,
                .@"-" => .minus,
                .not => .negation,
                else => {
                    if (!self.scanner.isWord("exists")) return self.goOn(try self.primary());
                    return if (takes_condition) self.exists() else self.scanner.refuse();
                },
            };
            if (next == .negation) {
                if (!takes_condition) return self.scanner.refuse();
                try self.scanner.advance();
                if (self.scanner.isWord("exists")) return self.make(.{ .not = try self.exists() });
                if (!self.scanner.isSymbol(.@"(")) return self.scanner.refuse();
            }
            try self.scanner.advance();
            try open.append(self.arena, next);
        }
    }

    /// Ends the signs and operators that bind at least as much as the next one.
    fn finish(
        self: *Parser,
        open: *std.ArrayList(Open),
        last: *Step,
        priority: u8,
    ) Error!*Step {
        var step = last;
        while (open.getLastOrNull()) |around| : (_ = open.pop()) {
            step = switch (around) {
                .group, .negation => break,
                .plus => try self.signed(false, step),
                .minus => try self.signed(true, step),
                .infix => |infix| step: {
                    if (infix.operator.priority() < priority) break;
                    break :step try self.joined(infix.operator, infix.left, step);
                },
            };
        }
        return step;
    }

    fn joined(self: *Parser, operator: Infix, left: *Step, last: *Step) Error!*Step {
        const right = if (operator.joinsConditions())
            try self.condition(last)
        else
            try self.value(last);
        const sides: Sides = .{ .left = left, .right = right };
        return self.make(switch (operator) {
            .either => .{ .either = sides },
            .both => .{ .both = sides },
            .comparison => |sign| .{ .comparison = .{ .operator = sign, .sides = sides } },
            .arithmetic => |sign| .{ .arithmetic = .{ .operator = sign, .sides = sides } },
            .starts_with, .like_regex => unreachable, // SAFETY: they end with their own literal.
        });
    }

    fn signed(self: *Parser, is_minus: bool, last: *Step) Error!*Step {
        const step = try self.value(last);
        if (step.kind == .number and step.next == null) {
            if (!is_minus) return step;
            return self.make(.{ .number = try opposite(self.arena, step.kind.number) });
        }
        return self.make(if (is_minus) .{ .minus = step } else .{ .plus = step });
    }

    /// Ends what is in parentheses.
    fn close(self: *Parser, around: Open, inner: *Step) Error!*Step {
        if (around == .negation) _ = try self.condition(inner);
        try self.expect(.@")");
        if (around == .negation) return self.make(.{ .not = inner });
        if (!inner.isCondition() or !try self.takeWord("is")) return self.goOn(inner);
        if (!try self.takeWord("unknown")) return self.scanner.refuse();
        return self.make(.{ .is_unknown = inner });
    }

    /// An error at the next token if the step is not true or false.
    fn condition(self: *Parser, step: *Step) Error!*Step {
        return if (step.isCondition()) step else self.scanner.refuse();
    }

    fn value(self: *Parser, step: *Step) Error!*Step {
        return if (step.isCondition()) self.scanner.refuse() else step;
    }

    /// A step that is no condition.
    fn computed(self: *Parser) Error!*Step {
        return self.value(try self.expression(priority_of_sum));
    }

    fn startsWith(self: *Parser, text: *Step) Error!*Step {
        if (!try self.takeWord("with")) return self.scanner.refuse();
        const kind: Step.Kind = switch (self.scanner.token) {
            .string => |bytes| .{ .string = try self.quoted(bytes) },
            .variable => |name| .{ .variable = name },
            else => return self.scanner.refuse(),
        };
        try self.scanner.advance();
        const start = try self.make(kind);
        return self.make(.{ .starts_with = .{ .left = text, .right = start } });
    }

    fn exists(self: *Parser) Error!*Step {
        try self.scanner.advance();
        try self.expect(.@"(");
        const inner = try self.computed();
        try self.expect(.@")");
        return self.make(.{ .exists = inner });
    }

    fn likeRegex(self: *Parser, text: *Step) Error!*Step {
        const pattern = try self.string();
        var flags: Pattern.Flags = .{};
        if (try self.takeWord("flag")) flags = try readFlags(try self.string());
        // A mistake in the expression is one of the path, also if no text comes to it.
        const characters: Characters = try .init(self.arena, pattern);
        const options = flags.options();
        _ = regex.Regex.compile(self.arena, characters.codes, options, .not_needed) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return reason.give(error.InvalidValue, "2201B", "invalid regular expression", .{});
        };
        return self.make(.{ .like_regex = .{ .text = text, .pattern = pattern, .flags = flags } });
    }

    fn string(self: *Parser) Error![]const u8 {
        if (self.scanner.token != .string) return self.scanner.refuse();
        const bytes = self.scanner.token.string;
        try self.scanner.advance();
        return bytes;
    }

    /// Adds the steps that follow.
    fn goOn(self: *Parser, first: *Step) Error!*Step {
        var last = first;
        while (last.next) |next| last = next;
        while (try self.accessor()) |step| {
            last.next = step;
            first.depth = @max(first.depth, step.depth);
            last = step;
        }
        return first;
    }

    fn primary(self: *Parser) Error!*Step {
        const kind: Step.Kind = switch (self.scanner.token) {
            .number, .whole => |text| .{ .number = text },
            .string => |bytes| .{ .string = try self.quoted(bytes) },
            .variable => |name| .{ .variable = name },
            .word => |word| kind: {
                break :kind try self.primaryOfWord(word);
            },
            .symbol => |symbol| switch (symbol) {
                .@"$" => .root,
                .@"@" => .current,
                else => return self.scanner.refuse(),
            },
            .end => return self.scanner.refuse(),
        };
        if (kind == .current and self.filters_count == 0) self.misplace(.current);
        if (kind == .last and self.subscripts_count == 0) self.misplace(.last);
        try self.scanner.advance();
        return self.make(kind);
    }

    fn primaryOfWord(self: *Parser, word: []const u8) Error!Step.Kind {
        if (std.mem.eql(u8, word, "null")) return .null;
        if (std.mem.eql(u8, word, "true")) return .{ .boolean = true };
        if (std.mem.eql(u8, word, "false")) return .{ .boolean = false };
        return if (std.ascii.eqlIgnoreCase(word, "last")) .last else self.scanner.refuse();
    }

    fn misplace(self: *Parser, which: Misplaced) void {
        if (self.misplaced == null) self.misplaced = which;
    }

    fn quoted(self: *Parser, bytes: []const u8) Error![]const u8 {
        var writer: Writer.Allocating = .init(self.arena);
        json.writeString(&writer.writer, bytes) catch return error.OutOfMemory;
        return writer.toOwnedSlice();
    }

    fn accessor(self: *Parser) Error!?*Step {
        if (try self.take(.@"?")) {
            try self.expect(.@"(");
            self.filters_count += 1;
            const inner = try self.condition(try self.expression(0));
            self.filters_count -= 1;
            try self.expect(.@")");
            return try self.make(.{ .filter = inner });
        }
        if (try self.take(.@"[")) return try self.subscripts();
        if (!try self.take(.@".")) return null;
        const kind: Step.Kind = switch (self.scanner.token) {
            .word => |word| return try self.named(word),
            .string => |bytes| .{ .member = bytes },
            .symbol => |symbol| switch (symbol) {
                .@"*" => .any_member,
                .@"**" => return try self.anyBelow(),
                else => return self.scanner.refuse(),
            },
            else => return self.scanner.refuse(),
        };
        try self.scanner.advance();
        return try self.make(kind);
    }

    /// A member, or a method if parentheses follow.
    fn named(self: *Parser, word: []const u8) Error!*Step {
        try self.scanner.advance();
        const is_moment = std.ascii.eqlIgnoreCase(word, "datetime");
        const method = for (std.enums.values(Method)) |method| {
            if (std.ascii.eqlIgnoreCase(word, @tagName(method))) break method;
        } else null;
        const is_method = is_moment or method != null;
        if (!is_method or !try self.take(.@"(")) return self.make(.{ .member = word });
        const has_template = is_moment and self.scanner.token == .string;
        const template = if (has_template) try self.string() else null;
        try self.expect(.@")");
        return self.make(if (is_moment) .{ .datetime = template } else .{ .method = method.? });
    }

    fn subscripts(self: *Parser) Error!*Step {
        if (try self.take(.@"*")) {
            try self.expect(.@"]");
            return self.make(.any_element);
        }
        self.subscripts_count += 1;
        defer self.subscripts_count -= 1;
        var ranges: std.ArrayList(Range) = .empty;
        while (true) {
            const first = try self.computed();
            const has_end = try self.takeWord("to");
            const last = if (has_end) try self.computed() else null;
            try ranges.append(self.arena, .{ .first = first, .last = last });
            if (!try self.take(.@",")) break;
        }
        try self.expect(.@"]");
        return self.make(.{ .elements = ranges.items });
    }

    fn anyBelow(self: *Parser) Error!*Step {
        try self.scanner.advance();
        var levels: Levels = .{ .first = 0, .last = Levels.deepest };
        if (try self.take(.@"{")) {
            levels.first = try self.level();
            levels.last = if (try self.takeWord("to")) try self.level() else levels.first;
            try self.expect(.@"}");
        }
        return self.make(.{ .any_below = levels });
    }

    fn level(self: *Parser) Error!u32 {
        if (try self.takeWord("last")) return Levels.deepest;
        if (self.scanner.token != .whole) return self.scanner.refuse();
        const text = self.scanner.token.whole;
        const number = std.fmt.parseInt(i32, text, 10) catch {
            const format = "value \"{s}\" is out of range for type integer";
            return reason.give(error.ValueOutOfRange, "22003", format, .{text});
        };
        try self.scanner.advance();
        return @intCast(number);
    }
};

fn readFlags(text: []const u8) Error!Pattern.Flags {
    var flags: Pattern.Flags = .{};
    for (text, 0..) |letter, i| switch (letter) {
        'i' => flags.ignores_case = true,
        's' => flags.dot_matches_newline = true,
        'm' => flags.has_line_anchors = true,
        'q' => flags.is_literal = true,
        'x' => flags.is_expanded = true,
        else => {
            const length = std.unicode.utf8ByteSequenceLength(letter) catch 1;
            const shown = text[i..@min(i + length, text.len)];
            const format = "invalid input syntax for type jsonpath";
            const err = reason.give(error.InvalidValue, syntax_error, format, .{});
            const detail = "Unrecognized flag character \"{s}\" in LIKE_REGEX predicate.";
            reason.explain(detail, .{shown});
            return err;
        },
    };
    if (flags.is_expanded and !flags.is_literal) {
        const format = "XQuery \"x\" flag (expanded regular expressions) is not implemented";
        return reason.give(error.InvalidValue, "0A000", format, .{});
    }
    return flags;
}

/// A number of JSONB with the other sign.
pub fn opposite(arena: Allocator, number: []const u8) Error![]const u8 {
    if (number[0] == '-') return number[1..];
    return json.normalized(arena, try std.mem.concat(arena, u8, &.{ "-", number }));
}

// ── Writing ──

pub fn write(writer: *Writer, path: Path) Writer.Error!void {
    if (path.is_strict) try writer.writeAll("strict ");
    try writeChain(writer, path.first, true);
}

/// `has_parentheses` says whether there are some around an operator.
fn writeChain(writer: *Writer, first: *const Step, has_parentheses: bool) Writer.Error!void {
    // PostgreSQL leaves out some that it needs to read the text of `(!($ == 1)).type()` again.
    const is_single = switch (first.kind) {
        .not, .is_unknown, .exists => true,
        else => false,
    };
    const has_own = is_single and first.next != null;
    if (has_own) try writer.writeByte('(');
    try writeStep(writer, first, has_parentheses or first.next != null);
    if (has_own) try writer.writeByte(')');
    var step = first;
    while (step.next) |next| : (step = next) try writeStep(writer, next, true);
}

fn writeStep(writer: *Writer, step: *const Step, has_parentheses: bool) Writer.Error!void {
    switch (step.kind) {
        .root => try writer.writeByte('$'),
        .current => try writer.writeByte('@'),
        .last => try writer.writeAll("last"),
        .null => try writer.writeAll("null"),
        .boolean => |boolean| try writer.writeAll(if (boolean) "true" else "false"),
        .number => |number| if (step.next == null)
            try writer.writeAll(number)
        else
            try writer.print("({s})", .{number}),
        .string => |string| try writer.writeAll(string),
        .variable => |name| {
            try writer.writeByte('$');
            try json.writeString(writer, name);
        },
        .member => |name| {
            try writer.writeByte('.');
            try json.writeString(writer, name);
        },
        .any_member => try writer.writeAll(".*"),
        .any_element => try writer.writeAll("[*]"),
        .elements => |ranges| try writeRanges(writer, ranges),
        .any_below => |levels| try writeLevels(writer, levels),
        .filter => |inner| try writeAround(writer, "?(", inner, ")"),
        .method => |method| try writer.print(".{s}()", .{@tagName(method)}),
        .datetime => |template| {
            try writer.writeAll(".datetime(");
            if (template) |text| try json.writeString(writer, text);
            try writer.writeByte(')');
        },
        .not => |inner| try writeAround(writer, "!(", inner, ")"),
        .is_unknown => |inner| try writeAround(writer, "(", inner, ") is unknown"),
        .exists => |inner| try writeAround(writer, "exists (", inner, ")"),
        else => {
            if (has_parentheses) try writer.writeByte('(');
            try writeOperator(writer, step);
            if (has_parentheses) try writer.writeByte(')');
        },
    }
}

fn writeAround(
    writer: *Writer,
    before: []const u8,
    inner: *const Step,
    after: []const u8,
) Writer.Error!void {
    try writer.writeAll(before);
    try writeChain(writer, inner, false);
    try writer.writeAll(after);
}

fn writeOperator(writer: *Writer, step: *const Step) Writer.Error!void {
    switch (step.kind) {
        .plus, .minus => |operand| {
            try writer.writeByte(if (step.kind == .plus) '+' else '-');
            try writeSide(writer, step, operand);
        },
        .arithmetic => |arithmetic| {
            try writeSides(writer, step, arithmetic.sides, arithmetic.operator.symbol());
        },
        .comparison => |comparison| {
            try writeSides(writer, step, comparison.sides, comparison.operator.symbol());
        },
        .both => |sides| try writeSides(writer, step, sides, "&&"),
        .either => |sides| try writeSides(writer, step, sides, "||"),
        .starts_with => |sides| try writeSides(writer, step, sides, "starts with"),
        .like_regex => |like| {
            try writeSide(writer, step, like.text);
            try writer.writeAll(" like_regex ");
            try json.writeString(writer, like.pattern);
            try like.flags.write(writer);
        },
        else => unreachable, // SAFETY: `writeStep` writes the others itself.
    }
}

fn writeSides(
    writer: *Writer,
    step: *const Step,
    sides: Sides,
    symbol: []const u8,
) Writer.Error!void {
    try writeSide(writer, step, sides.left);
    try writer.print(" {s} ", .{symbol});
    try writeSide(writer, step, sides.right);
}

fn writeSide(writer: *Writer, around: *const Step, side: *const Step) Writer.Error!void {
    try writeChain(writer, side, side.priority() <= around.priority());
}

fn writeRanges(writer: *Writer, ranges: []const Range) Writer.Error!void {
    for (ranges, 0..) |range, i| {
        try writer.writeByte(if (i == 0) '[' else ',');
        try writeChain(writer, range.first, false);
        const last = range.last orelse continue;
        try writer.writeAll(" to ");
        try writeChain(writer, last, false);
    }
    try writer.writeByte(']');
}

fn writeLevels(writer: *Writer, levels: Levels) Writer.Error!void {
    try writer.writeAll(".**");
    if (levels.first == 0 and levels.last == Levels.deepest) return;
    try writer.writeByte('{');
    try writeLevel(writer, levels.first);
    if (levels.last != levels.first) {
        try writer.writeAll(" to ");
        try writeLevel(writer, levels.last);
    }
    try writer.writeByte('}');
}

fn writeLevel(writer: *Writer, level: u32) Writer.Error!void {
    if (level == Levels.deepest) return writer.writeAll("last");
    try writer.print("{d}", .{level});
}

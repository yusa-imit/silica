//! Reads a regular expression as PostgreSQL does. Its syntax has the name "advanced regular
//! expressions" there. What is not supported is an error, and so is an escape that nobody knows.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const class_mod = @import("class.zig");
const program_mod = @import("program.zig");
const regex = @import("../regex.zig");
const Assertion = program_mod.Assertion;
const Builder = class_mod.Builder;
const Compiler = program_mod.Compiler;
const Error = regex.Error;
const Node = program_mod.Node;
const Options = regex.Options;

/// Bounds the recursion.
const depth_max = 200;

/// The largest number in `a{2,3}`, as in PostgreSQL.
const repeat_max = 255;

pub const Parsed = struct {
    node: Node,
    groups_count: u32,
};

pub fn parse(
    compiler: *Compiler,
    pattern: []const u21,
    options: Options,
    groups: regex.Regex.Groups,
) Error!Parsed {
    var parser: Parser = .{
        .compiler = compiler,
        .pattern = pattern,
        .options = options,
        .groups = groups,
    };
    if (options.is_literal) {
        const is_plain = !options.is_expanded and !options.newline_stops and
            !options.has_line_anchors;
        if (!is_plain) return parser.fail(.options);
    } else {
        try parser.readPrefix();
    }
    if (parser.options.is_literal) return .{ .node = try parser.literal(), .groups_count = 0 };
    const node = try parser.alternation(0);
    if (!parser.isAtEnd()) return parser.fail(.parentheses);
    return .{ .node = node, .groups_count = parser.groups_count };
}

const Parser = struct {
    compiler: *Compiler,
    pattern: []const u21,
    options: Options,
    groups: regex.Regex.Groups,
    at: usize = 0,
    groups_count: u32 = 0,
    /// Inside of `(?=…)` and its like. No group is captured there.
    is_in_look: bool = false,

    fn arena(self: *const Parser) Allocator {
        return self.compiler.arena;
    }

    fn fail(self: *const Parser, fault: regex.Fault) error{InvalidPattern} {
        self.compiler.fault = fault;
        return error.InvalidPattern;
    }

    fn isAtEnd(self: *const Parser) bool {
        return self.at == self.pattern.len;
    }

    fn peek(self: *const Parser) ?u21 {
        return if (self.isAtEnd()) null else self.pattern[self.at];
    }

    fn eat(self: *Parser, character: u21) bool {
        if (self.peek() != character) return false;
        self.at += 1;
        return true;
    }

    fn eatAll(self: *Parser, comptime text: []const u8) bool {
        if (self.pattern.len - self.at < text.len) return false;
        for (text, self.pattern[self.at..][0..text.len]) |byte, character| {
            if (byte != character) return false;
        }
        self.at += text.len;
        return true;
    }

    // ── What is before the expression ──

    /// `***=`, `***:` and the options in `(?i)abc`.
    fn readPrefix(self: *Parser) Error!void {
        if (self.eatAll("***=")) {
            self.options.is_literal = true;
            return;
        }
        if (!self.eatAll("***:") and self.eatAll("***")) return self.fail(.operand);
        const start = self.at;
        if (!self.eatAll("(?") or !isLetter(self.peek())) {
            self.at = start;
            return;
        }
        while (isLetter(self.peek())) : (self.at += 1) {
            self.options.set(@intCast(self.pattern[self.at])) catch |err|
                return if (err == error.InvalidPattern) self.fail(.embedded_option) else err;
        }
        if (!self.eat(')')) return self.fail(.embedded_option);
    }

    fn isLetter(character: ?u21) bool {
        const code = character orelse return false;
        return code < 0x80 and std.ascii.isAlphabetic(@intCast(code));
    }

    /// Skips blanks and comments between the parts of an expanded expression.
    fn skipBlanks(self: *Parser) void {
        if (!self.options.is_expanded) return;
        while (self.peek()) |character| {
            if (character < 0x80 and std.ascii.isWhitespace(@intCast(character))) {
                self.at += 1;
            } else if (character == '#') {
                while (!self.isAtEnd() and self.peek() != '\n') self.at += 1;
            } else break;
        }
    }

    /// Skips `(?#…)` too, which can be in all expressions.
    fn skipComments(self: *Parser) void {
        self.skipBlanks();
        while (self.eatAll("(?#")) {
            while (!self.isAtEnd() and self.peek() != ')') self.at += 1;
            _ = self.eat(')');
            self.skipBlanks();
        }
    }

    // ── Expressions ──

    fn literal(self: *Parser) Error!Node {
        const rest = self.pattern[self.at..];
        const nodes = try self.arena().alloc(Node, rest.len);
        for (rest, nodes) |character, *node| node.* = try self.single(character);
        return .{ .sequence = nodes };
    }

    fn alternation(self: *Parser, depth: u32) Error!Node {
        if (depth == depth_max) return error.UnsupportedPattern;
        var branches: std.ArrayList(Node) = .empty;
        while (true) {
            try branches.append(self.arena(), try self.sequence(depth));
            if (!self.eat('|')) break;
        }
        if (branches.items.len == 1) return branches.items[0];
        return .{ .alternation = try branches.toOwnedSlice(self.arena()) };
    }

    /// All up to a `|` or a `)`.
    fn sequence(self: *Parser, depth: u32) Error!Node {
        var pieces: std.ArrayList(Node) = .empty;
        while (true) {
            self.skipComments();
            const character = self.peek() orelse break;
            if (character == '|' or character == ')') break;
            const atom = try self.atomOf(depth);
            // A quantifier after an assertion is the next atom, and an error there.
            const piece = if (atom == .assertion) atom else try self.quantified(atom);
            try pieces.append(self.arena(), piece);
        }
        return .{ .sequence = try pieces.toOwnedSlice(self.arena()) };
    }

    fn atomOf(self: *Parser, depth: u32) Error!Node {
        const character = self.pattern[self.at];
        const has_lines = self.options.has_line_anchors;
        self.at += 1;
        return switch (character) {
            '(' => self.group(depth),
            '[' => self.bracket(),
            '\\' => self.escape(),
            '.' => self.any(),
            '^' => .{ .assertion = if (has_lines) .line_start else .text_start },
            '$' => .{ .assertion = if (has_lines) .line_end else .text_end },
            '*', '+', '?' => self.fail(.operand),
            '{' => brace: {
                self.skipBlanks();
                if (isDigit(self.peek())) return self.fail(.operand);
                break :brace try self.single('{');
            },
            else => self.single(character),
        };
    }

    fn group(self: *Parser, depth: u32) Error!Node {
        var capture: ?u32 = null;
        if (self.eat('?')) {
            if (self.eat('=')) return self.look(depth, .forward, false);
            if (self.eat('!')) return self.look(depth, .forward, true);
            if (self.eatAll("<=")) return self.look(depth, .backward, false);
            if (self.eatAll("<!")) return self.look(depth, .backward, true);
            if (!self.eat(':')) return self.fail(.operand);
        } else if (!self.is_in_look) {
            self.groups_count += 1;
            if (self.groups == .needed) capture = self.groups_count;
        }
        const child = try self.arena().create(Node);
        child.* = try self.alternation(depth + 1);
        if (!self.eat(')')) return self.fail(.parentheses);
        return .{ .group = .{ .child = child, .capture = capture } };
    }

    fn look(
        self: *Parser,
        depth: u32,
        direction: program_mod.Direction,
        is_negative: bool,
    ) Error!Node {
        const was_in_look = self.is_in_look;
        self.is_in_look = true;
        defer self.is_in_look = was_in_look;
        const child = try self.alternation(depth + 1);
        if (!self.eat(')')) return self.fail(.parentheses);
        return .{ .assertion = .{ .look = .{
            .program = try self.compiler.compile(child, direction),
            .is_negative = is_negative,
        } } };
    }

    // ── Quantifiers ──

    fn quantified(self: *Parser, atom: Node) Error!Node {
        self.skipComments();
        const character = self.peek() orelse return atom;
        var min: u32 = 0;
        var max: ?u32 = null;
        // `a{2}` has no preference of its own. `a{2,2}` has one.
        var is_exact = false;
        switch (character) {
            '*' => self.at += 1,
            '+' => {
                self.at += 1;
                min = 1;
            },
            '?' => {
                self.at += 1;
                max = 1;
            },
            '{' => {
                const start = self.at;
                self.at += 1;
                self.skipBlanks();
                if (!isDigit(self.peek())) {
                    self.at = start;
                    return atom;
                }
                min = try self.count();
                max = min;
                is_exact = !self.eat(',');
                if (!is_exact) {
                    self.skipBlanks();
                    max = if (isDigit(self.peek())) try self.count() else null;
                }
                if (!self.eat('}')) return self.fail(if (self.isAtEnd()) .braces else .repetition);
                if (max) |limit| if (limit < min) return self.fail(.repetition);
            },
            else => return atom,
        }
        const is_shortest = self.eat('?');
        const child = try self.arena().create(Node);
        child.* = atom;
        return .{ .repeat = .{
            .child = child,
            .min = min,
            .max = max,
            .preference = if (is_exact) .none else if (is_shortest) .shortest else .longest,
        } };
    }

    fn isDigit(character: ?u21) bool {
        return if (character) |code| code >= '0' and code <= '9' else false;
    }

    fn count(self: *Parser) Error!u32 {
        var number: u32 = 0;
        while (self.peek()) |character| : (self.at += 1) {
            if (!isDigit(character)) break;
            number = number * 10 + (character - '0');
            if (number > repeat_max) return self.fail(.repetition);
        }
        self.skipBlanks();
        return number;
    }

    // ── Characters ──

    fn single(self: *Parser, character: u21) Error!Node {
        var builder: Builder = .{ .arena = self.arena() };
        try builder.add(character, character);
        return self.classOf(&builder);
    }

    fn any(self: *Parser) Error!Node {
        var builder: Builder = .{ .arena = self.arena() };
        if (self.options.newline_stops) try builder.add('\n', '\n');
        try builder.negate();
        return .{ .class = try builder.finish() };
    }

    fn classOf(self: *Parser, builder: *Builder) Error!Node {
        if (self.options.ignore_case) try builder.ignoreCase();
        return .{ .class = try builder.finish() };
    }

    const Escape = union(enum) {
        character: u21,
        class: class_mod.Name,
        others: class_mod.Name,
        assertion: Assertion,
    };

    fn escape(self: *Parser) Error!Node {
        var builder: Builder = .{ .arena = self.arena() };
        switch (try self.readEscape()) {
            .character => |character| return self.single(character),
            .class => |name| try builder.addNamed(name),
            .others => |name| try builder.addOthers(name),
            .assertion => |assertion| return .{ .assertion = assertion },
        }
        return .{ .class = try builder.finish() };
    }

    /// Reads what is after a backslash.
    fn readEscape(self: *Parser) Error!Escape {
        const character = self.peek() orelse return self.fail(.escape);
        self.at += 1;
        if (character > 0x7f or !std.ascii.isAlphanumeric(@intCast(character))) {
            return .{ .character = character };
        }
        return switch (character) {
            '0'...'9' => .{ .character = try self.numbered() },
            'a' => .{ .character = 0x07 },
            'b' => .{ .character = 0x08 },
            'B' => .{ .character = '\\' },
            'c' => control: {
                const letter = self.peek() orelse return self.fail(.escape);
                self.at += 1;
                break :control .{ .character = letter & 0x1f };
            },
            'e' => .{ .character = 0x1b },
            'f' => .{ .character = 0x0c },
            'n' => .{ .character = '\n' },
            'r' => .{ .character = '\r' },
            't' => .{ .character = '\t' },
            'v' => .{ .character = 0x0b },
            'u' => .{ .character = try self.hexadecimal(4, 4) },
            'U' => .{ .character = try self.hexadecimal(8, 8) },
            'x' => .{ .character = try self.hexadecimal(1, 255) },
            'd' => .{ .class = .digit },
            'D' => .{ .others = .digit },
            's' => .{ .class = .space },
            'S' => .{ .others = .space },
            'w' => .{ .class = .word },
            'W' => .{ .others = .word },
            'A' => .{ .assertion = .text_start },
            'm' => .{ .assertion = .word_start },
            'M' => .{ .assertion = .word_end },
            'y' => .{ .assertion = .word_edge },
            'Y' => .{ .assertion = .no_word_edge },
            'Z' => .{ .assertion = .text_end },
            else => self.fail(.escape),
        };
    }

    fn hexadecimal(self: *Parser, digits_min: usize, digits_max: usize) Error!u21 {
        var number: u32 = 0;
        const start = self.at;
        while (self.at - start < digits_max) : (self.at += 1) {
            const character = self.peek() orelse break;
            if (character > 0x7f) break;
            const digit = std.fmt.charToDigit(@intCast(character), 16) catch break;
            number = number * 16 + digit;
            if (number > class_mod.character_max) return self.fail(.escape);
        }
        if (self.at - start < digits_min) return self.fail(.escape);
        return @intCast(number);
    }

    /// `\0`, `\12` and `\101`. Only a number of two digits or more that is not the number of a
    /// group is a character: `\1` always means what the group matched.
    fn numbered(self: *Parser) Error!u21 {
        self.at -= 1;
        const start = self.at;
        if (self.pattern[start] != '0') {
            var group_index: usize = 0;
            while (isDigit(self.peek())) : (self.at += 1) {
                group_index = group_index *| 10 +| (self.pattern[self.at] - '0');
            }
            const is_known = group_index <= self.groups_count;
            if (is_known and !self.is_in_look) return error.UnsupportedPattern;
            if (is_known or self.at - start == 1) return self.fail(.group_number);
            self.at = start;
        }
        var number: u21 = 0;
        while (self.at - start < 3) : (self.at += 1) {
            const character = self.peek() orelse break;
            if (character < '0' or character > '7') break;
            const longer = number * 8 + (character - '0');
            if (longer > 0xff) break;
            number = longer;
        }
        if (self.at == start) return self.fail(.escape);
        return number;
    }

    // ── Brackets ──

    fn bracket(self: *Parser) Error!Node {
        if (self.eatAll("[:<:]]")) return .{ .assertion = .word_start };
        if (self.eatAll("[:>:]]")) return .{ .assertion = .word_end };
        const is_negative = self.eat('^');
        var builder: Builder = .{ .arena = self.arena() };
        const start = self.at;
        while (self.at == start or self.peek() != ']') try self.readItem(&builder, start);
        self.at += 1;
        if (self.options.ignore_case) try builder.ignoreCase();
        if (is_negative) {
            try builder.negate();
            if (self.options.newline_stops) try builder.remove('\n');
        }
        return .{ .class = try builder.finish() };
    }

    /// A character, a range or a class.
    fn readItem(self: *Parser, builder: *Builder, start: usize) Error!void {
        const is_first = self.at == start;
        const first = switch (try self.readElement(is_first)) {
            .character => |character| character,
            .class => |name| return builder.addNamed(name),
            .others => |name| return builder.addOthers(name),
            .range => return self.fail(.range),
        };
        if (self.peek() != '-' or self.isBeforeEnd()) return builder.add(first, first);
        self.at += 1;
        const last = switch (try self.readElement(false)) {
            .character => |character| character,
            .range => '-',
            .class, .others => return self.fail(.range),
        };
        if (last < first) return self.fail(.range);
        try builder.add(first, last);
    }

    /// The next character is the last one of the brackets.
    fn isBeforeEnd(self: *const Parser) bool {
        return self.at + 1 < self.pattern.len and self.pattern[self.at + 1] == ']';
    }

    const Element = union(enum) {
        character: u21,
        class: class_mod.Name,
        others: class_mod.Name,
        /// A `-` that is not the first or the last character of the brackets.
        range,
    };

    fn readElement(self: *Parser, is_first: bool) Error!Element {
        const character = self.peek() orelse return self.fail(.brackets);
        const is_last = self.isBeforeEnd();
        self.at += 1;
        switch (character) {
            '\\' => return switch (try self.readEscape()) {
                .character => |escaped| .{ .character = escaped },
                .class => |name| .{ .class = name },
                .others => |name| .{ .others = name },
                .assertion => self.fail(.escape),
            },
            '-' => return if (is_first or is_last) .{ .character = '-' } else .range,
            ']' => return if (is_first) .{ .character = ']' } else self.fail(.range),
            '[' => {
                const kind = self.peek() orelse return self.fail(.brackets);
                if (kind != ':' and kind != '.' and kind != '=') return .{ .character = '[' };
                self.at += 1;
                return self.readNamed(kind);
            },
            else => return .{ .character = character },
        }
    }

    /// `[:alpha:]`, and `[.a.]`, which is the same as `a`.
    fn readNamed(self: *Parser, kind: u21) Error!Element {
        const start = self.at;
        while (true) : (self.at += 1) {
            if (self.pattern.len - self.at < 2) return self.fail(.brackets);
            if (self.pattern[self.at] == kind and self.pattern[self.at + 1] == ']') break;
        }
        const name = self.pattern[start..self.at];
        self.at += 2;
        if (kind != ':') {
            if (kind == '=' or name.len != 1) return error.UnsupportedPattern;
            return .{ .character = name[0] };
        }
        var buffer: [8]u8 = undefined;
        if (name.len > buffer.len) return self.fail(.class);
        for (name, buffer[0..name.len]) |character, *byte| {
            byte.* = std.math.cast(u8, character) orelse return self.fail(.class);
        }
        const class = std.meta.stringToEnum(class_mod.Name, buffer[0..name.len]) orelse
            return self.fail(.class);
        if (self.options.ignore_case and (class == .lower or class == .upper)) {
            return .{ .class = .alpha };
        }
        return .{ .class = class };
    }
};

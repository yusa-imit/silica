//! What full-text search looks for, a `tsquery`: words with `&`, `|`, `!` and `<->`, which stands
//! between words that follow each other. A word can ask for places with certain weights, `fat:AB`,
//! or for all words that begin with it, `super:*`.
//!
//! Like a `tsvector`, a value of the type is stored as the text that a client sees.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const search_vector = @import("search_vector.zig");
const Error = search_vector.Error;
const Place = search_vector.Place;
const Reader = search_vector.Reader;
const Vector = search_vector.Vector;
const Weight = search_vector.Weight;

/// So many `!` and `(` can be around a word.
pub const depth_max = 200;

/// The largest distance between two words.
pub const distance_max = 16_384;

pub const Weights = std.EnumSet(Weight);

pub const Operand = struct {
    text: []const u8,
    /// The weights of the places that count. All if it is empty.
    weights: Weights = .empty,
    is_start: bool = false,
};

pub const Node = union(enum) {
    word: Operand,
    not: *const Node,
    all: []const Node,
    any: []const Node,
    phrase: Phrase,
    /// Stands where a word was that search leaves out. No query has one in the end.
    gone,

    pub const Phrase = struct { first: *const Node, others: []const Follower };

    /// A part of a phrase, and how far behind the last one it is.
    pub const Follower = struct { distance: u16 = 1, node: Node };

    fn priority(node: Node) u8 {
        return switch (node) {
            .any => 1,
            .all => 2,
            .phrase => 3,
            .not => 4,
            .word, .gone => 5,
        };
    }
};

/// How the words of an operand such as `foo-bar` belong together.
pub const Link = enum { all, phrase };

/// Makes the words of a query out of what stands there, for `to_tsquery` and the like.
pub const Words = struct {
    context: *const anyopaque,
    operand: *const fn (*const anyopaque, Allocator, Operand, Link) Error!Node,
};

pub const Query = struct {
    /// Null for a query without words. Nothing matches it.
    root: ?Node,

    /// Reads what a user wrote as a `tsquery`, or what is stored. Lives as long as the arena and
    /// the text.
    pub fn parse(arena: Allocator, text: []const u8) Error!Query {
        var parser: Parser = .{ .arena = arena, .reader = .{ .text = text, .form = .query } };
        return .{ .root = try parser.whole() };
    }

    /// Reads the words of a query as a configuration has them: `to_tsquery` and, with the form
    /// `web`, `websearch_to_tsquery`.
    pub fn ofWords(
        arena: Allocator,
        text: []const u8,
        form: Reader.Form,
        words: Words,
    ) Error!Query {
        var parser: Parser = .{
            .arena = arena,
            .reader = .{ .text = text, .form = form },
            .words = words,
        };
        const root = try parser.whole() orelse return .{ .root = null };
        return .{ .root = (try clean(arena, root)).node };
    }

    /// The text of the value. The caller owns it.
    pub fn toText(self: Query, gpa: Allocator) Allocator.Error![]u8 {
        var text: std.ArrayList(u8) = .empty;
        errdefer text.deinit(gpa);
        if (self.root) |root| try append(gpa, &text, root, 0, false);
        return text.toOwnedSlice(gpa);
    }

    /// Whether the document has what the query asks for.
    pub fn matches(self: Query, arena: Allocator, vector: Vector) Allocator.Error!bool {
        const root = self.root orelse return false;
        const search: Search = .{ .arena = arena, .vector = vector };
        return try search.find(root) == .yes;
    }

    /// Where the document has what the query asks for: one list for each part that has to be there.
    /// Null if the document does not match. A query such as `!a` has no lists.
    pub fn spotsIn(self: Query, arena: Allocator, vector: Vector) Allocator.Error!?[]const Spots {
        const root = self.root orelse return null;
        const search: Search = .{ .arena = arena, .vector = vector };
        var lists: std.ArrayList(Spots) = .empty;
        return if (try search.listSpots(root, &lists)) lists.items else null;
    }

    /// How many of its words stand for this one.
    pub fn countOf(self: Query, word: []const u8) usize {
        return if (self.root) |root| countIn(root, word) else 0;
    }

    fn countIn(node: Node, word: []const u8) usize {
        switch (node) {
            .gone => return 0,
            .word => |own| return @intFromBool(if (own.is_start)
                std.mem.startsWith(u8, word, own.text)
            else
                std.mem.eql(u8, word, own.text)),
            .not => |inner| return countIn(inner.*, word),
            .all, .any => |parts| {
                var total: usize = 0;
                for (parts) |part| total += countIn(part, word);
                return total;
            },
            .phrase => |phrase| {
                var total = countIn(phrase.first.*, word);
                for (phrase.others) |follower| total += countIn(follower.node, word);
                return total;
            },
        }
    }

    /// The same query, for places of any weight.
    pub fn withoutWeights(self: Query, arena: Allocator) Allocator.Error!Query {
        return .{ .root = if (self.root) |root| try weightless(arena, root) else null };
    }

    fn weightless(arena: Allocator, node: Node) Allocator.Error!Node {
        switch (node) {
            .gone => return node,
            .word => |word| return .{ .word = .{ .text = word.text, .is_start = word.is_start } },
            .not => |inner| {
                const copy = try arena.create(Node);
                copy.* = try weightless(arena, inner.*);
                return .{ .not = copy };
            },
            .all, .any => |parts| {
                const copies = try arena.alloc(Node, parts.len);
                for (copies, parts) |*copy, part| copy.* = try weightless(arena, part);
                return if (node == .all) .{ .all = copies } else .{ .any = copies };
            },
            .phrase => |phrase| {
                const first = try arena.create(Node);
                first.* = try weightless(arena, phrase.first.*);
                const others = try arena.dupe(Node.Follower, phrase.others);
                for (others) |*follower| follower.node = try weightless(arena, follower.node);
                return .{ .phrase = .{ .first = first, .others = others } };
            },
        }
    }

    /// How many words and operators it has.
    pub fn size(self: Query) usize {
        return if (self.root) |root| sizeOf(root) else 0;
    }

    fn sizeOf(node: Node) usize {
        switch (node) {
            .word, .gone => return 1,
            .not => |inner| return 1 + sizeOf(inner.*),
            .all, .any => |parts| {
                var count = parts.len - 1;
                for (parts) |part| count += sizeOf(part);
                return count;
            },
            .phrase => |phrase| {
                var count = phrase.others.len + sizeOf(phrase.first.*);
                for (phrase.others) |follower| count += sizeOf(follower.node);
                return count;
            },
        }
    }
};

/// Appends a node, in parentheses where the operators around it would take parts of it.
fn append(
    gpa: Allocator,
    text: *std.ArrayList(u8),
    node: Node,
    around: u8,
    is_follower: bool,
) Allocator.Error!void {
    const own = node.priority();
    const is_within = own < around or (is_follower and node == .phrase);
    if (is_within) try text.appendSlice(gpa, "( ");
    switch (node) {
        .gone => unreachable, // `clean` has taken them away.
        .word => |word| {
            try search_vector.appendQuoted(gpa, text, word.text);
            if (word.is_start or word.weights.count() > 0) try text.append(gpa, ':');
            if (word.is_start) try text.append(gpa, '*');
            for ([_]Weight{ .a, .b, .c, .d }) |weight| {
                if (word.weights.contains(weight)) try text.append(gpa, weight.name());
            }
        },
        .not => |inner| {
            try text.append(gpa, '!');
            try append(gpa, text, inner.*, own, false);
        },
        .all, .any => |parts| for (parts, 0..) |part, i| {
            if (i > 0) try text.appendSlice(gpa, if (node == .all) " & " else " | ");
            try append(gpa, text, part, own, false);
        },
        .phrase => |phrase| {
            try append(gpa, text, phrase.first.*, own, false);
            for (phrase.others) |follower| {
                if (follower.distance == 1) {
                    try text.appendSlice(gpa, " <-> ");
                } else try text.print(gpa, " <{d}> ", .{follower.distance});
                try append(gpa, text, follower.node, own, true);
            }
        },
    }
    if (is_within) try text.appendSlice(gpa, " )");
}

// ── Reading ──

const Parser = struct {
    arena: Allocator,
    reader: Reader,
    /// If not null, the words of the text are not those of the query.
    words: ?Words = null,
    depth: usize = 0,

    const Operator = union(enum) { all, any, follows: u16, close, end };

    fn whole(self: *Parser) Error!?Node {
        self.skipSpaces();
        if (self.reader.form == .web) self.skipOperators();
        if (self.isAtEnd()) return null;
        const root = try self.anyOf();
        return if (try self.operator() == .end) root else error.InvalidSearchText;
    }

    fn isAtEnd(self: *const Parser) bool {
        return self.reader.at == self.reader.text.len;
    }

    fn skipSpaces(self: *Parser) void {
        while (std.ascii.isWhitespace(self.reader.peek())) self.reader.at += 1;
    }

    /// `websearch_to_tsquery` takes no notice of spaces and these.
    fn skipOperators(self: *Parser) void {
        while (!self.isAtEnd()) : (self.reader.at += 1) {
            const byte = self.reader.peek();
            if (!std.ascii.isWhitespace(byte) and !search_vector.isOperator(byte)) return;
        }
    }

    fn anyOf(self: *Parser) Error!Node {
        var parts: std.ArrayList(Node) = .empty;
        while (true) {
            const part = try self.allOf();
            if (part == .any) try parts.appendSlice(self.arena, part.any) else {
                try parts.append(self.arena, part);
            }
            if (try self.operator() != .any) break;
            try self.take();
        }
        return if (parts.items.len == 1) parts.items[0] else .{ .any = parts.items };
    }

    fn allOf(self: *Parser) Error!Node {
        var parts: std.ArrayList(Node) = .empty;
        while (true) {
            const part = try self.phrase();
            if (part == .all) try parts.appendSlice(self.arena, part.all) else {
                try parts.append(self.arena, part);
            }
            if (try self.operator() != .all) break;
            try self.take();
        }
        return if (parts.items.len == 1) parts.items[0] else .{ .all = parts.items };
    }

    fn phrase(self: *Parser) Error!Node {
        const first = try self.arena.create(Node);
        first.* = try self.operand();
        var others: std.ArrayList(Node.Follower) = .empty;
        while (true) {
            const distance = switch (try self.operator()) {
                .follows => |distance| distance,
                else => break,
            };
            try self.take();
            try others.append(self.arena, .{
                .distance = distance,
                .node = try self.operand(),
            });
        }
        if (others.items.len == 0) return first.*;
        if (first.* != .phrase) return .{ .phrase = .{ .first = first, .others = others.items } };
        const all = try std.mem.concat(self.arena, Node.Follower, &.{
            first.phrase.others,
            others.items,
        });
        return .{ .phrase = .{ .first = first.phrase.first, .others = all } };
    }

    /// The operator that comes next. It stays there until `take`.
    fn operator(self: *Parser) Error!Operator {
        if (self.reader.form == .web) {
            self.skipOperators();
            return if (self.isAtEnd()) .end else if (self.isOr()) .any else .all;
        }
        self.skipSpaces();
        if (self.isAtEnd()) return .end;
        return switch (self.reader.peek()) {
            '&' => .all,
            '|' => .any,
            ')' => if (self.depth > 0) .close else error.InvalidSearchText,
            '<' => .{ .follows = (try self.readDistance()).@"0" },
            else => error.InvalidSearchText,
        };
    }

    fn take(self: *Parser) Error!void {
        if (self.reader.form == .web) {
            if (self.isOr()) self.reader.at += 2;
        } else if (self.reader.peek() == '<') {
            self.reader.at = (try self.readDistance()).@"1";
        } else self.reader.at += 1;
    }

    /// The distance of `<->` or `<2>`, and where the operator ends.
    fn readDistance(self: *const Parser) Error!struct { u16, usize } {
        const text = self.reader.text;
        const start = self.reader.at + 1;
        const end = std.mem.findScalarPos(u8, text, start, '>') orelse
            return error.InvalidSearchText;
        const inner = text[start..end];
        if (std.mem.eql(u8, inner, "-")) return .{ 1, end + 1 };
        for (inner) |byte| if (!std.ascii.isDigit(byte)) return error.InvalidSearchText;
        if (inner.len == 0) return error.InvalidSearchText;
        const number = std.fmt.parseInt(u16, inner, 10) catch return error.ValueOutOfRange;
        if (number > distance_max) return error.ValueOutOfRange;
        return .{ number, end + 1 };
    }

    /// Whether `or` stands there as an operator, with something behind it.
    fn isOr(self: *const Parser) bool {
        const rest = self.reader.text[self.reader.at..];
        if (rest.len < 3 or !std.ascii.eqlIgnoreCase(rest[0..2], "or")) return false;
        if (std.ascii.isAlphanumeric(rest[2]) or rest[2] > 0x7f) return false;
        if (rest[2] == '-' or rest[2] == '_') return false;
        for (rest[3..]) |byte| if (!std.ascii.isWhitespace(byte)) return true;
        return false;
    }

    fn operand(self: *Parser) Error!Node {
        self.skipSpaces();
        if (self.reader.form == .web) self.skipOperators();
        const not_sign: u8 = if (self.reader.form == .web) '-' else '!';
        if (!self.isAtEnd() and self.reader.peek() == not_sign) {
            self.reader.at += 1;
            try self.enter();
            defer self.depth -= 1;
            const inner = try self.arena.create(Node);
            inner.* = try self.operand();
            return .{ .not = inner };
        }
        if (self.reader.form == .web) return self.webOperand();
        if (self.isAtEnd()) return error.InvalidSearchText;
        if (self.reader.peek() == '(') {
            self.reader.at += 1;
            try self.enter();
            defer self.depth -= 1;
            const inner = try self.anyOf();
            if (try self.operator() != .close) return error.InvalidSearchText;
            self.reader.at += 1;
            return inner;
        }
        if (self.reader.peek() == ':') return error.InvalidSearchText;
        const word = (try self.reader.next(self.arena)).?; // It is not at the end.
        var found: Operand = .{ .text = word.text };
        if (self.reader.peek() == ':') {
            self.reader.at += 1;
            while (true) : (self.reader.at += 1) {
                const byte = self.reader.peek();
                if (byte == '*') found.is_start = true else {
                    found.weights.insert(Weight.of(byte) orelse break);
                }
            }
        }
        return self.wordsOf(found, .phrase);
    }

    fn webOperand(self: *Parser) Error!Node {
        if (self.isAtEnd()) return .gone;
        if (self.reader.peek() != '"') {
            const word = (try self.reader.next(self.arena)).?; // It is not at the end.
            return self.wordsOf(.{ .text = word.text }, .phrase);
        }
        const start = self.reader.at + 1;
        const end = std.mem.findScalarPos(u8, self.reader.text, start, '"') orelse
            self.reader.text.len;
        self.reader.at = @min(end + 1, self.reader.text.len);
        return self.wordsOf(.{ .text = self.reader.text[start..end] }, .phrase);
    }

    fn wordsOf(self: *Parser, found: Operand, link: Link) Error!Node {
        const words = self.words orelse return .{ .word = found };
        return words.operand(words.context, self.arena, found, link);
    }

    fn enter(self: *Parser) Error!void {
        self.depth += 1;
        if (self.depth > depth_max) return error.ValueOutOfRange;
    }
};

// ── Words that are left out ──

/// A part of a query without the words that are left out, or null if nothing is left of it. The
/// distances are how much longer a phrase becomes on each side of it: `cat <-> the <-> dog` asks
/// for a `dog` that is two words behind the `cat`.
const Cleaned = struct { node: ?Node, left: u16 = 0, right: u16 = 0 };

pub fn clean(arena: Allocator, node: Node) Allocator.Error!Cleaned {
    switch (node) {
        .word => return .{ .node = node },
        .gone => return .{ .node = null },
        .not => |inner| {
            var cleaned = try clean(arena, inner.*);
            const rest = cleaned.node orelse return cleaned;
            const kept = try arena.create(Node);
            kept.* = rest;
            cleaned.node = .{ .not = kept };
            return cleaned;
        },
        .all, .any => |parts| {
            var kept: std.ArrayList(Node) = .empty;
            var result: Cleaned = try clean(arena, parts[0]);
            if (result.node) |part| try kept.append(arena, part);
            for (parts[1..]) |part| {
                const next = try clean(arena, part);
                const has_before = kept.items.len > 0;
                if (next.node) |rest| {
                    try kept.append(arena, rest);
                    result = if (has_before) .{ .node = null } else next;
                } else if (!has_before) {
                    const widest = @max(result.left, next.left);
                    result = .{ .node = null, .left = widest, .right = widest };
                }
            }
            result.node = switch (kept.items.len) {
                0 => null,
                1 => kept.items[0],
                else => if (node == .all) .{ .all = kept.items } else .{ .any = kept.items },
            };
            return result;
        },
        .phrase => |phrase| return cleanPhrase(arena, phrase),
    }
}

fn cleanPhrase(arena: Allocator, phrase: Node.Phrase) Allocator.Error!Cleaned {
    var result = try clean(arena, phrase.first.*);
    var others: std.ArrayList(Node.Follower) = .empty;
    for (phrase.others) |follower| {
        const next = try clean(arena, follower.node);
        if (result.node != null and next.node != null) {
            try others.append(arena, .{
                .distance = follower.distance +| result.right +| next.left,
                .node = next.node.?,
            });
            result.right = next.right;
        } else if (result.node != null) {
            result.right = result.right +| follower.distance +| next.right;
        } else {
            const left = result.left +| follower.distance +| next.left;
            result = .{
                .node = next.node,
                .left = left,
                .right = if (next.node == null) left else next.right,
            };
        }
    }
    if (others.items.len == 0) return result;
    const first = try arena.create(Node);
    first.* = result.node.?;
    result.node = .{ .phrase = .{ .first = first, .others = others.items } };
    return result;
}

/// What the words of a document say about a query without a look at their places: all that an
/// index can answer. Null if that is nothing, as for `!cat`.
pub fn indexed(arena: Allocator, node: Node) Allocator.Error!?Node {
    switch (node) {
        .word => return node,
        .not, .gone => return null,
        .any => |parts| {
            const kept = try arena.alloc(Node, parts.len);
            for (kept, parts) |*to, part| to.* = try indexed(arena, part) orelse return null;
            return .{ .any = kept };
        },
        .all => |parts| {
            var kept: std.ArrayList(Node) = .empty;
            for (parts) |part| {
                if (try indexed(arena, part)) |rest| try kept.append(arena, rest);
            }
            return switch (kept.items.len) {
                0 => null,
                1 => kept.items[0],
                else => .{ .all = kept.items },
            };
        },
        .phrase => |phrase| {
            const first = try indexed(arena, phrase.first.*);
            var others: std.ArrayList(Node.Follower) = .empty;
            var start = first;
            for (phrase.others) |follower| {
                const rest = try indexed(arena, follower.node) orelse continue;
                if (start == null) {
                    start = rest;
                    continue;
                }
                const next: Node.Follower = .{ .distance = follower.distance, .node = rest };
                try others.append(arena, next);
            }
            const kept = try arena.create(Node);
            kept.* = start orelse return null;
            if (others.items.len == 0) return kept.*;
            return .{ .phrase = .{ .first = kept, .others = others.items } };
        },
    }
}

// ── Search ──

/// Where a part of a query ends in the document, or if `is_outside`, all other places. It is
/// `width` places longer than one word.
pub const Spots = struct {
    numbers: []const u32 = &.{},
    is_outside: bool = false,
    width: u32 = 0,
};

/// `maybe` is what is known of a phrase if the vector does not say where a word stands.
const Truth = enum { no, yes, maybe };

const Search = struct {
    arena: Allocator,
    vector: Vector,

    fn find(self: Search, node: Node) Allocator.Error!Truth {
        switch (node) {
            .gone => unreachable, // `clean` has taken them away.
            .word => |word| return self.hasWord(word),
            .not => |inner| return switch (try self.find(inner.*)) {
                .no => .yes,
                .yes => .no,
                .maybe => .maybe,
            },
            .all => |parts| {
                for (parts) |part| if (try self.find(part) != .yes) return .no;
                return .yes;
            },
            .any => |parts| {
                for (parts) |part| if (try self.find(part) == .yes) return .yes;
                return .no;
            },
            .phrase => {
                var spots: Spots = .{};
                return if (try self.locate(node, &spots) == .yes) .yes else .no;
            },
        }
    }

    fn hasWord(self: Search, operand: Operand) Truth {
        const words = self.wordsFor(operand);
        for (words) |word| {
            if (operand.weights.count() == 0 or word.places.len == 0) return .yes;
            for (word.places) |place| if (operand.weights.contains(place.weight)) return .yes;
        }
        return .no;
    }

    fn wordsFor(self: Search, operand: Operand) []const search_vector.Word {
        if (operand.is_start) return self.vector.withStart(operand.text);
        const word = self.vector.find(operand.text) orelse return &.{};
        return word[0..1];
    }

    /// More lists than that become one, which has the places of all of them.
    const list_count_max = 1000;

    /// Appends where the document has each part that a match needs. False if it has no match.
    fn listSpots(
        self: Search,
        node: Node,
        lists: *std.ArrayList(Spots),
    ) Allocator.Error!bool {
        switch (node) {
            .gone => unreachable, // `clean` has taken them away.
            .word, .phrase => {
                var spots: Spots = .{};
                if (try self.locate(node, &spots) != .yes) return false;
                if (!spots.is_outside) try lists.append(self.arena, spots);
                return true;
            },
            .not => |inner| {
                var others: std.ArrayList(Spots) = .empty;
                return !try self.listSpots(inner.*, &others);
            },
            .all => |parts| {
                for (parts) |part| if (!try self.listSpots(part, lists)) return false;
                return true;
            },
            .any => |parts| {
                var is_found = false;
                var all: []const Spots = &.{};
                for (parts) |part| {
                    var own: std.ArrayList(Spots) = .empty;
                    if (!try self.listSpots(part, &own)) continue;
                    is_found = true;
                    if (own.items.len == 0) continue;
                    all = if (all.len == 0) own.items else try self.pairs(all, own.items);
                }
                try lists.appendSlice(self.arena, all);
                return is_found;
            },
        }
    }

    /// `(a & b) | (c & d)` is `(a | c) & (a | d) & (b | c) & (b | d)`.
    fn pairs(self: Search, a: []const Spots, b: []const Spots) Allocator.Error![]const Spots {
        var result: std.ArrayList(Spots) = .empty;
        const is_long = a.len * b.len > list_count_max;
        for (a) |left| for (b) |right| {
            var both: Spots = .{};
            _ = try self.join(.any, left, 0, right, 0, &both);
            both.width = @max(left.width, right.width);
            if (is_long and result.items.len > 0) {
                const last = &result.items[0];
                const width = @max(last.width, both.width);
                _ = try self.join(.any, last.*, 0, both, 0, last);
                last.width = width;
            } else try result.append(self.arena, both);
        };
        return result.items;
    }

    fn locate(self: Search, node: Node, spots: *Spots) Allocator.Error!Truth {
        spots.* = .{};
        switch (node) {
            .gone => unreachable, // `clean` has taken them away.
            .word => |word| return self.locateWord(word, spots),
            .not => |inner| switch (try self.locate(inner.*, spots)) {
                .no => {
                    spots.* = .{ .is_outside = true };
                    return .yes;
                },
                .yes => {
                    spots.is_outside = !spots.is_outside;
                    if (spots.numbers.len > 0 or spots.is_outside) return .yes;
                    return .no;
                },
                .maybe => return .maybe,
            },
            .phrase => |phrase| {
                var found = try self.locate(phrase.first.*, spots);
                for (phrase.others) |follower| {
                    if (found == .no) return .no;
                    var next: Spots = .{};
                    const next_found = try self.locate(follower.node, &next);
                    if (next_found == .no) return .no;
                    if (found == .maybe or next_found == .maybe) {
                        found = .maybe;
                        continue;
                    }
                    const before = follower.distance + next.width;
                    const width = before + spots.width;
                    found = try self.join(.all, spots.*, before, next, 0, spots);
                    spots.width = width;
                }
                return found;
            },
            .all, .any => |parts| return self.locateParts(node, parts, spots),
        }
    }

    fn locateParts(
        self: Search,
        node: Node,
        parts: []const Node,
        spots: *Spots,
    ) Allocator.Error!Truth {
        var found = try self.locate(parts[0], spots);
        for (parts[1..]) |part| {
            if (node == .all and found == .no) return .no;
            var next: Spots = .{};
            const next_found = try self.locate(part, &next);
            if (node == .all and next_found == .no) return .no;
            if (found == .maybe or next_found == .maybe) {
                found = .maybe;
                continue;
            }
            if (found == .no) spots.* = .{};
            if (next_found == .no) next = .{};
            // The shorter one ends where the longer one does.
            const width = @max(spots.width, next.width);
            found = if (found == .no and next_found == .no) .no else try self.join(
                if (node == .all) .all else .any,
                spots.*,
                width - spots.width,
                next,
                width - next.width,
                spots,
            );
            spots.width = width;
        }
        return found;
    }

    fn locateWord(self: Search, operand: Operand, spots: *Spots) Allocator.Error!Truth {
        const words = self.wordsFor(operand);
        if (words.len == 0) return .no;
        var numbers: std.ArrayList(u32) = .empty;
        for (words) |word| {
            if (word.places.len == 0) return .maybe;
            for (word.places) |place| {
                if (operand.weights.count() > 0 and !operand.weights.contains(place.weight)) {
                    continue;
                }
                try numbers.append(self.arena, place.number);
            }
        }
        if (words.len > 1) {
            std.mem.sort(u32, numbers.items, {}, std.sort.asc(u32));
            var count: usize = 0;
            for (numbers.items) |number| {
                if (count > 0 and numbers.items[count - 1] == number) continue;
                numbers.items[count] = number;
                count += 1;
            }
            numbers.items.len = count;
        }
        spots.numbers = numbers.items;
        return if (numbers.items.len > 0) .yes else .no;
    }

    /// The places that both sides have, or that one of them has, once each side is moved.
    fn join(
        self: Search,
        operation: enum { all, any },
        left: Spots,
        left_shift: u32,
        right: Spots,
        right_shift: u32,
        result: *Spots,
    ) Allocator.Error!Truth {
        // With the places outside of both, it is the other operation: `!a & !b` is `!(a | b)`.
        const is_outside = switch (operation) {
            .all => left.is_outside and right.is_outside,
            .any => left.is_outside or right.is_outside,
        };
        // Which of the places in one list, or in both, belong to the result.
        const has_left = left.is_outside == is_outside;
        const has_right = right.is_outside == is_outside;
        const takes_one = (operation == .any) != is_outside;
        const only_left = if (left.is_outside == right.is_outside) takes_one else has_left;
        const only_right = if (left.is_outside == right.is_outside) takes_one else has_right;
        const both = left.is_outside == right.is_outside;

        var numbers: std.ArrayList(u32) = .empty;
        var i: usize = 0;
        var j: usize = 0;
        while (i < left.numbers.len or j < right.numbers.len) {
            const end = std.math.maxInt(u32);
            const a = if (i < left.numbers.len) left.numbers[i] + left_shift else end;
            const b = if (j < right.numbers.len) right.numbers[j] + right_shift else end;
            const is_wanted = if (a == b) both else if (a < b) only_left else only_right;
            if (is_wanted) try numbers.append(self.arena, @min(a, b));
            if (a <= b) i += 1;
            if (b <= a) j += 1;
        }
        result.numbers = numbers.items;
        result.is_outside = is_outside;
        return if (is_outside or numbers.items.len > 0) .yes else .no;
    }
};

// ── Tests ──

const testing = std.testing;

fn expectQuery(expected: []const u8, text: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const query: Query = try .parse(arena.allocator(), text);
    const shown = try query.toText(arena.allocator());
    try testing.expectEqualStrings(expected, shown);
    const again: Query = try .parse(arena.allocator(), shown);
    try testing.expectEqualStrings(expected, try again.toText(arena.allocator()));
}

test "the text of a query" {
    try expectQuery("", " ");
    try expectQuery("'a' & 'b' | 'c'", "a&b|c");
    try expectQuery("'a' & ( 'b' | !'c' )", "a & (b | !c)");
    try expectQuery("!( 'a' & 'b' ) <-> 'c'", "!(a & b) <1> c");
    try expectQuery("'a' <2> 'b' <-> 'c'", "(a <2> b) <-> c");
    try expectQuery("'a' <2> ( 'b' <-> 'c' )", "a <2> (b <-> c)");
    try expectQuery("'a b':*AB & 'it''s':D", "'a b':b*A & 'it''s':d");
    for ([_][]const u8{ "a b", "a &", "& a", "(a", "a)", "!", "a <-> ", "a:x" }) |text| {
        try testing.expectError(error.InvalidSearchText, expectQuery("", text));
    }
}

test "a query can be deep, but not without an end" {
    for ([_]struct { usize, bool }{ .{ depth_max - 1, true }, .{ 100_000, false } }) |case| {
        const depth, const is_taken = case;
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(testing.allocator);
        try text.appendNTimes(testing.allocator, '!', depth);
        try text.append(testing.allocator, 'a');
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        const query = Query.parse(arena.allocator(), text.items);
        if (is_taken) {
            try testing.expectEqual(depth + 1, (try query).size());
        } else try testing.expectError(error.ValueOutOfRange, query);
    }
}

fn expectMatch(expected: bool, document: []const u8, text: []const u8) !void {
    errdefer std.log.err("{s} @@ {s}", .{ document, text });
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const query: Query = try .parse(arena.allocator(), text);
    const vector: Vector = try .parse(arena.allocator(), document);
    try testing.expectEqual(expected, try query.matches(arena.allocator(), vector));
}

test "what a query matches" {
    const document = "cat:3 dog:4B fat:2,8A rat";
    for ([_][]const u8{
        "cat",                  "cat & dog",    "cow | dog",           "!cow",
        "ca:*",                 "fat <-> cat",  "fat <2> dog",         "dog:B",
        "fat:A",                "do:*AB",       "!(cow | pig)",        "cat <-> !fat",
        "!fat <-> dog",         "cat <0> !dog", "(cat | fat) <-> dog", "fat <-> (cat <-> dog)",
        "fat & !(fat <-> dog)",
    }) |query| try expectMatch(true, document, query);
    for ([_][]const u8{
        "",            "cow",          "cat & cow",   "!cat",       "co:*",
        "cat <-> fat", "dog:A",        "cat:A",       "!cat | cow", "cat <-> cow",
        "cat <0> dog", "!(cat | cow)", "rat <-> cat",
    }) |query| try expectMatch(false, document, query);
    try expectMatch(false, "", "a");
    try expectMatch(true, "", "!a");
}

fn expectIndexed(expected: ?[]const u8, text: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const query: Query = try .parse(arena.allocator(), text);
    const part = try indexed(arena.allocator(), query.root.?) orelse
        return testing.expectEqual(expected, null);
    const shown = try (Query{ .root = part }).toText(arena.allocator());
    try testing.expectEqualStrings(expected orelse return error.TestUnexpectedResult, shown);
}

test "the part of a query that an index can answer" {
    try expectIndexed("'a' & 'b'", "a & b & !c");
    try expectIndexed("'a'", "a & !(b | c)");
    try expectIndexed(null, "a | !b");
    try expectIndexed(null, "!a & !b");
    try expectIndexed("'b' <-> 'c'", "!a <-> b <-> c");
    try expectIndexed("'a' | 'b'", "(a | b) <-> !c");
}

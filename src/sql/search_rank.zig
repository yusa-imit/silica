//! How well a document fits a query: `ts_rank` counts how often the words of the query are in it,
//! and `ts_rank_cd` looks at how close they are to each other. The numbers are those of PostgreSQL,
//! which computes with 4 bytes in the first one.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const search_query = @import("search_query.zig");
const search_vector = @import("search_vector.zig");
const Node = search_query.Node;
const Operand = search_query.Operand;
const Place = search_vector.Place;
const Query = search_query.Query;
const Vector = search_vector.Vector;
const Word = search_vector.Word;

/// What a place counts with a weight of D, C, B and A.
pub const Values = [4]f32;

pub const values_default: Values = .{ 0.1, 0.2, 0.4, 1.0 };

/// What the rank is divided by, as the bits of the last argument of both functions.
pub const Norm = packed struct(u6) {
    log_length: bool = false,
    length: bool = false,
    /// The mean distance between the places where the document fits. Only for `ts_rank_cd`.
    distance: bool = false,
    word_count: bool = false,
    log_word_count: bool = false,
    /// Itself and 1, so that it is less than 1.
    itself: bool = false,
};

/// The words that an operand stands for.
fn wordsFor(vector: Vector, operand: Operand) []const Word {
    if (operand.is_start) return vector.withStart(operand.text);
    const word = vector.find(operand.text) orelse return &.{};
    return word[0..1];
}

/// Appends the operands of a query from left to right.
fn listOperands(
    arena: Allocator,
    node: Node,
    list: *std.ArrayList(Operand),
) Allocator.Error!void {
    switch (node) {
        .gone => {},
        .word => |word| try list.append(arena, word),
        .not => |inner| try listOperands(arena, inner.*, list),
        .all, .any => |parts| for (parts) |part| try listOperands(arena, part, list),
        .phrase => |phrase| {
            try listOperands(arena, phrase.first.*, list);
            for (phrase.others) |follower| try listOperands(arena, follower.node, list);
        },
    }
}

/// How many words the document has, as far as the vector says.
fn lengthOf(vector: Vector) f64 {
    var length: usize = 0;
    for (vector.words) |word| length += @max(1, word.places.len);
    return @floatFromInt(length);
}

// ── How often ──

pub fn rank(
    arena: Allocator,
    values: Values,
    vector: Vector,
    query: Query,
    norm: Norm,
) Allocator.Error!f32 {
    const root = query.root orelse return 0;
    if (vector.words.len == 0) return 0;
    var operands: std.ArrayList(Operand) = .empty;
    try listOperands(arena, root, &operands);
    // If a word is there twice, the last one counts, as in PostgreSQL. It can ask for more.
    std.mem.reverse(Operand, operands.items);
    std.mem.sort(Operand, operands.items, {}, isBefore);
    var count: usize = 0;
    for (operands.items) |operand| {
        if (count > 0 and std.mem.eql(u8, operands.items[count - 1].text, operand.text)) continue;
        operands.items[count] = operand;
        count += 1;
    }
    const list = operands.items[0..count];
    const is_together = (root == .all or root == .phrase) and count > 1;
    var result = if (is_together)
        rankAll(values, vector, list)
    else
        rankAny(values, vector, list);
    if (result < 0) result = 1e-20;

    const word_count: f64 = @floatFromInt(vector.words.len);
    if (norm.log_length) result = divided(result, @log2(lengthOf(vector) + 1));
    if (norm.length) result /= @floatCast(lengthOf(vector));
    if (norm.word_count) result /= @floatCast(word_count);
    if (norm.log_word_count) result = divided(result, @log2(word_count + 1));
    if (norm.itself) result /= result + 1;
    return result;
}

fn divided(number: f32, by: f64) f32 {
    return @floatCast(@as(f64, number) / by);
}

fn isBefore(_: void, a: Operand, b: Operand) bool {
    return std.mem.lessThan(u8, a.text, b.text);
}

/// Each word counts for itself. The second place of a word counts a quarter of the first one, the
/// third a ninth, and so on, so that all of them together count pi² / 6 of it at most.
fn rankAny(values: Values, vector: Vector, operands: []const Operand) f32 {
    const nowhere = [_]Place{.{ .number = 0 }};
    var result: f32 = 0;
    for (operands) |operand| for (wordsFor(vector, operand)) |word| {
        const places = if (word.places.len > 0) word.places else &nowhere;
        var sum: f32 = 0;
        var most: f32 = -1;
        var most_at: usize = 0;
        for (places, 0..) |place, i| {
            const value = values[@backingInt(place.weight)];
            sum += value / square(i + 1);
            if (value > most) {
                most = value;
                most_at = i;
            }
        }
        // The place with the highest weight counts as if it was the first one.
        const own: f64 = most + sum - most / square(most_at + 1);
        result = @floatCast(@as(f64, result) + own / 1.64493406685);
    };
    return result / @as(f32, @floatFromInt(operands.len));
}

fn square(number: usize) f32 {
    return @floatFromInt(number * number);
}

/// Each pair of places counts, and more so if they are close to each other.
fn rankAll(values: Values, vector: Vector, operands: []const Operand) f32 {
    const nowhere = [_]Place{.{ .number = search_vector.place_max }};
    var result: f32 = -1;
    for (operands, 0..) |operand, i| for (wordsFor(vector, operand)) |word| {
        const places = if (word.places.len > 0) word.places else &nowhere;
        for (operands[0..i]) |other| {
            // PostgreSQL has room for one word of each operand here, the last one.
            const words = wordsFor(vector, other);
            if (words.len == 0) continue;
            const other_word = words[words.len - 1];
            const other_places = if (other_word.places.len > 0) other_word.places else &nowhere;
            const is_unknown = word.places.len == 0 or other_word.places.len == 0;
            for (places) |a| for (other_places) |b| {
                const distance = @max(a.number, b.number) - @min(a.number, b.number);
                if (distance == 0 and !is_unknown) continue;
                const pair = values[@backingInt(a.weight)] * values[@backingInt(b.weight)] *
                    closeness(if (distance == 0) search_vector.place_max + 1 else distance);
                const own: f64 = @as(f32, @floatCast(@sqrt(@as(f64, pair))));
                const rest = 1.0 - @as(f64, result);
                result = @floatCast(if (result < 0) own else 1.0 - rest * (1.0 - own));
            };
        }
    };
    return result;
}

fn closeness(distance: u32) f32 {
    if (distance > 100) return 1e-30;
    const scaled: f64 = @as(f32, @floatFromInt(distance));
    return @floatCast(1.0 / (1.005 + 0.05 * @exp(scaled / 1.5 - 2)));
}

// ── How close ──

/// A place of the document where a word of the query stands.
const Spot = struct {
    place: Place,
    /// Its index among the words that the query has, and that of the place there.
    word: usize,
    index: usize,

    fn isBefore(_: void, a: Spot, b: Spot) bool {
        if (a.place.number != b.place.number) return a.place.number < b.place.number;
        const a_weight = @backingInt(a.place.weight);
        const b_weight = @backingInt(b.place.weight);
        return if (a_weight != b_weight) a_weight < b_weight else a.word < b.word;
    }
};

/// A part of the document that has all that the query asks for, as short as it can be.
const Cover = struct { first: usize, last: usize };

pub fn rankByCovers(
    arena: Allocator,
    values: Values,
    vector: Vector,
    query: Query,
    norm: Norm,
) Allocator.Error!f32 {
    const root = query.root orelse return 0;
    var covers: Covers = try .init(arena, vector, query, root);
    defer covers.scratch.deinit();
    const spots = covers.spots;

    var result: f64 = 0;
    var count: f64 = 0;
    var nearness: f64 = 0;
    var before: f64 = 0;
    while (try covers.next()) |cover| {
        var inverted: f64 = 0;
        for (spots[cover.first .. cover.last + 1]) |spot| {
            inverted += 1.0 / @as(f64, values[@backingInt(spot.place.weight)]);
        }
        const first: i64 = spots[cover.first].place.number;
        const last: i64 = spots[cover.last].place.number;
        const further: i64 = @intCast(cover.last - cover.first);
        // Behind the last number for a place, several words have the same one.
        const width = last - first;
        const others = if (width >= further) width - further else @divTrunc(further, 2);
        const own = @as(f64, @floatFromInt(further + 1)) / inverted;
        result += own / @as(f64, @floatFromInt(1 + others));
        const middle = @as(f64, @floatFromInt(first + last)) / 2;
        if (count > 0 and middle > before) nearness += 1 / (middle - before);
        before = middle;
        count += 1;
    }

    const word_count: f64 = @floatFromInt(vector.words.len);
    if (vector.words.len == 0) return 0;
    if (norm.log_length) result /= @log(lengthOf(vector) + 1);
    if (norm.length) result /= lengthOf(vector);
    if (norm.distance and count > 0 and nearness > 0) result /= count / nearness;
    if (norm.word_count) result /= word_count;
    if (norm.log_word_count) result /= @log2(word_count + 1);
    if (norm.itself) result /= result + 1;
    return @floatCast(result);
}

const Covers = struct {
    query: Query,
    spots: []const Spot,
    /// The words of the query that the document has, with the places that count.
    words: []const Word,
    /// Which places of each word are within the part that is looked at.
    seen: []Range,
    /// The words with such places.
    seen_words: []Word,
    start: usize = 0,
    scratch: std.heap.ArenaAllocator,

    const Range = struct { from: usize = 0, to: usize = 0 };

    fn init(arena: Allocator, vector: Vector, query: Query, root: Node) Allocator.Error!Covers {
        var operands: std.ArrayList(Operand) = .empty;
        try listOperands(arena, root, &operands);
        var words: std.ArrayList(Word) = .empty;
        for (vector.words) |word| {
            var places: std.ArrayList(Place) = .empty;
            for (word.places) |place| {
                const is_wanted = for (operands.items) |operand| {
                    const is_word = if (operand.is_start)
                        std.mem.startsWith(u8, word.text, operand.text)
                    else
                        std.mem.eql(u8, word.text, operand.text);
                    if (!is_word) continue;
                    if (operand.weights.count() == 0) break true;
                    if (operand.weights.contains(place.weight)) break true;
                } else false;
                if (is_wanted) try places.append(arena, place);
            }
            if (places.items.len == 0) continue;
            try words.append(arena, .{ .text = word.text, .places = places.items });
        }
        var spots: std.ArrayList(Spot) = .empty;
        for (words.items, 0..) |word, i| {
            for (word.places, 0..) |place, j| {
                try spots.append(arena, .{ .place = place, .word = i, .index = j });
            }
        }
        std.mem.sort(Spot, spots.items, {}, Spot.isBefore);
        return .{
            .query = query,
            .spots = spots.items,
            .words = words.items,
            .seen = try arena.alloc(Range, words.items.len),
            .seen_words = try arena.alloc(Word, words.items.len),
            .scratch = .init(arena),
        };
    }

    /// The covers from left to right. The next one begins behind the beginning of the last one.
    fn next(self: *Covers) Allocator.Error!?Cover {
        while (true) : (self.start += 1) {
            @memset(self.seen, .{});
            const last = for (self.spots[self.start..], self.start..) |spot, i| {
                if (try self.fitsWith(spot)) break i;
            } else return null;
            @memset(self.seen, .{});
            var first = last;
            while (true) : (first -= 1) {
                if (try self.fitsWith(self.spots[first])) {
                    self.start = first + 1;
                    return .{ .first = first, .last = last };
                }
                if (first == self.start) break;
            }
        }
    }

    /// Whether the part of the document fits the query once it has this spot, too.
    fn fitsWith(self: *Covers, spot: Spot) Allocator.Error!bool {
        const range = &self.seen[spot.word];
        const is_first = range.from == range.to;
        range.* = .{
            .from = if (is_first) spot.index else @min(range.from, spot.index),
            .to = if (is_first) spot.index + 1 else @max(range.to, spot.index + 1),
        };
        var count: usize = 0;
        for (self.words, self.seen) |word, own| {
            if (own.from == own.to) continue;
            const places = word.places[own.from..own.to];
            self.seen_words[count] = .{ .text = word.text, .places = places };
            count += 1;
        }
        _ = self.scratch.reset(.retain_capacity);
        const part: Vector = .{ .words = self.seen_words[0..count] };
        return self.query.matches(self.scratch.allocator(), part);
    }
};

// ── Tests ──

const testing = std.testing;

const Rank = fn (Allocator, Values, Vector, Query, Norm) Allocator.Error!f32;

fn expectRank(rankBy: Rank, expected: f32, document: []const u8, text: []const u8, norm: u6) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const vector: Vector = try .parse(arena.allocator(), document);
    const query: Query = try .parse(arena.allocator(), text);
    const found = try rankBy(arena.allocator(), values_default, vector, query, @bitCast(norm));
    try testing.expectEqual(expected, found);
}

test "ranks, as PostgreSQL has them" {
    const document = "a:1,5 b:3A c:9";
    try expectRank(rank, 0.5259499, document, "a & b", 0);
    try expectRank(rank, 0.0044545755, document, "a | b:* | !c", 31);
    try expectRank(rank, 1e-16, "a b", "a & b", 0);
    try expectRank(rank, 0, "", "a", 0);
    try expectRank(rank, 0, document, "", 0);
    try expectRank(rankByCovers, 0.18181819, document, "a & b", 0);
    try expectRank(rankByCovers, 0.015533374, document, "a & c", 5);
    try expectRank(rankByCovers, 0, "a b", "a & b", 0);
    try expectRank(rankByCovers, 0, document, "", 0);
}

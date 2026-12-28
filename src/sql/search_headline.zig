//! The part of a document that shows best why a query has found it, with the words of the query
//! between two marks: `ts_headline`. It chooses the part as PostgreSQL does.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const search_query = @import("search_query.zig");
const search_token = @import("search_token.zig");
const search_vector = @import("search_vector.zig");
const Config = @import("search_words.zig").Config;
const Node = search_query.Node;
const Query = search_query.Query;

pub const Options = struct {
    /// How many words a part has at most, and at least if the document has that many.
    words_max: u32 = 35,
    words_min: u32 = 15,
    /// Words of so many bytes or less do not stand at the ends.
    short_word: u32 = 3,
    /// If not 0, there can be so many parts instead of one, each around words of the query.
    fragments_max: u32 = 0,
    /// The whole document.
    has_all: bool = false,
    mark_start: []const u8 = "<b>",
    mark_end: []const u8 = "</b>",
    delimiter: []const u8 = " ... ",

    const Error = error{ OutOfMemory, InvalidArgument };

    /// Reads options such as `MaxWords=20, StartSel="<i>"`. Lives as long as the arena and the
    /// text.
    pub fn parse(arena: Allocator, text: []const u8) Error!Options {
        var options: Options = .{};
        var rest = text;
        while (true) {
            rest = std.mem.trimStart(u8, rest, " \t\r\n,");
            if (rest.len == 0) break;
            const name_end = for (rest, 0..) |byte, i| {
                if (!std.ascii.isAlphanumeric(byte) and byte != '_') break i;
            } else rest.len;
            const name = rest[0..name_end];
            rest = std.mem.trimStart(u8, rest[name_end..], " \t\r\n");
            if (rest.len == 0 or rest[0] != '=') return error.InvalidArgument;
            rest = std.mem.trimStart(u8, rest[1..], " \t\r\n");
            const value = try takeValue(arena, &rest);
            try options.set(name, value);
        }
        if (!options.has_all) {
            if (options.words_min >= options.words_max) return error.InvalidArgument;
            if (options.words_min == 0) return error.InvalidArgument;
        }
        return options;
    }

    fn takeValue(arena: Allocator, rest: *[]const u8) Error![]const u8 {
        const text = rest.*;
        if (text.len == 0) return error.InvalidArgument;
        const quote = text[0];
        if (quote != '"' and quote != '\'') {
            const end = std.mem.findAny(u8, text, " \t\r\n,") orelse text.len;
            rest.* = text[end..];
            return text[0..end];
        }
        var value: std.ArrayList(u8) = .empty;
        var i: usize = 1;
        while (i < text.len) : (i += 1) {
            if (text[i] == quote) {
                if (i + 1 == text.len or text[i + 1] != quote) {
                    rest.* = text[i + 1 ..];
                    return value.items;
                }
                i += 1;
            }
            try value.append(arena, text[i]);
        }
        return error.InvalidArgument;
    }

    fn set(self: *Options, name: []const u8, value: []const u8) error{InvalidArgument}!void {
        const is = std.ascii.eqlIgnoreCase;
        if (is(name, "MaxWords")) {
            self.words_max = try number(value);
        } else if (is(name, "MinWords")) {
            self.words_min = try number(value);
        } else if (is(name, "ShortWord")) {
            self.short_word = try number(value);
        } else if (is(name, "MaxFragments")) {
            self.fragments_max = try number(value);
        } else if (is(name, "HighlightAll")) {
            self.has_all = for ([_][]const u8{ "1", "on", "true", "t", "y", "yes" }) |yes| {
                if (is(value, yes)) break true;
            } else false;
        } else if (is(name, "StartSel")) {
            self.mark_start = value;
        } else if (is(name, "StopSel")) {
            self.mark_end = value;
        } else if (is(name, "FragmentDelimiter")) {
            self.delimiter = value;
        } else return error.InvalidArgument;
    }

    fn number(value: []const u8) error{InvalidArgument}!u32 {
        const parsed = std.fmt.parseInt(i32, value, 10) catch return error.InvalidArgument;
        return std.math.cast(u32, parsed) orelse error.InvalidArgument;
    }
};

/// A token of the document.
const Piece = struct {
    kind: search_token.Kind,
    text: []const u8,
    /// The number of the word, or 0 if search leaves the token out.
    number: u16 = 0,
    /// Its form, if the query has it.
    found: ?[]const u8 = null,
    /// It stands there once more for each further word of the query that stands for it. It counts
    /// again then, but nobody sees it.
    is_copy: bool = false,
    is_shown: bool = false,

    fn isFound(piece: Piece) bool {
        return piece.found != null and !piece.is_copy;
    }

    /// Whether it counts as a word. A compound does not, because its parts come behind it.
    fn isWord(piece: Piece) bool {
        return switch (piece.kind) {
            .blank, .tag => false,
            else => !piece.isRepeated(),
        };
    }

    /// Whether its parts come behind it.
    fn isRepeated(piece: Piece) bool {
        return switch (piece.kind) {
            .url, .numhword, .asciihword, .hword => true,
            else => false,
        };
    }
};

const Range = struct { first: usize, last: usize };

pub fn headline(
    arena: Allocator,
    config: Config,
    document: []const u8,
    query: Query,
    options: Options,
) Allocator.Error![]const u8 {
    var self: Headline = try .init(arena, config, document, query, options);
    if (options.has_all) {
        for (self.pieces) |*piece| piece.is_shown = true;
    } else if (options.fragments_max == 0) {
        if (try self.bestRange()) |range| self.show(range);
    } else try self.showFragments();
    return self.toText();
}

const Headline = struct {
    arena: Allocator,
    pieces: []Piece,
    /// The pieces that the query has, by their index.
    found: []const usize,
    query: Query,
    /// Where the document has what the query needs.
    spots: []const search_query.Spots,
    options: Options,
    /// The number from which the next cover is looked for.
    next_number: u32 = 0,

    fn init(
        arena: Allocator,
        config: Config,
        document: []const u8,
        weighted: Query,
        options: Options,
    ) Allocator.Error!Headline {
        const query = try weighted.withoutWeights(arena);
        var pieces: std.ArrayList(Piece) = .empty;
        var found: std.ArrayList(usize) = .empty;
        var tokens: search_token.Tokens = .{ .text = document };
        var count: usize = 0;
        while (tokens.next()) |token| {
            var piece: Piece = .{ .kind = token.kind, .text = token.text };
            const is_left_out = token.kind.isSkipped() or
                token.text.len > search_vector.word_length_max;
            if (!is_left_out) {
                count += 1;
                piece.number = search_vector.Place.of(count).number;
                const form = try config.form(arena, token) orelse "";
                for (0..query.countOf(form)) |_| {
                    piece.found = form;
                    try found.append(arena, pieces.items.len);
                    try pieces.append(arena, piece);
                    piece.is_copy = true;
                }
            }
            if (!piece.is_copy) try pieces.append(arena, piece);
        }
        var self: Headline = .{
            .arena = arena,
            .pieces = pieces.items,
            .found = found.items,
            .query = query,
            .spots = &.{},
            .options = options,
        };
        self.spots = try query.spotsIn(arena, try self.vectorOf(found.items)) orelse &.{};
        return self;
    }

    /// The words of the query that these pieces have.
    fn vectorOf(self: *const Headline, found: []const usize) Allocator.Error!search_vector.Vector {
        const words = try self.arena.alloc(search_vector.Word, found.len);
        for (words, found) |*word, i| {
            const places = try self.arena.alloc(search_vector.Place, 1);
            places[0] = .{ .number = self.pieces[i].number };
            word.* = .{ .text = self.pieces[i].found.?, .places = places };
        }
        return .of(self.arena, words);
    }

    /// The next shortest part of the document that has all that the query needs.
    fn nextCover(self: *Headline) Allocator.Error!?Range {
        if (self.spots.len == 0) return null;
        while (true) {
            var last: u32 = 0;
            for (self.spots) |spots| {
                const at = std.sort.lowerBound(u32, spots.numbers, self.next_number, orderNumbers);
                if (at == spots.numbers.len) return null;
                last = @max(last, spots.numbers[at]);
            }
            var first: u32 = std.math.maxInt(u32) - 1;
            for (self.spots) |spots| {
                var i = spots.numbers.len;
                const start = while (i > 0) {
                    i -= 1;
                    const start = spots.numbers[i] -| spots.width;
                    if (start <= last) break start;
                } else 0;
                first = @min(first, start);
            }
            first = @max(first, self.next_number);
            self.next_number = first + 1;
            if (first > last) continue;
            const from = std.sort.partitionPoint(usize, self.found, Bound{
                .pieces = self.pieces,
                .number = first,
            }, Bound.isBefore);
            const to = std.sort.partitionPoint(usize, self.found, Bound{
                .pieces = self.pieces,
                .number = last + 1,
            }, Bound.isBefore);
            if (from >= to) continue;
            const part = try self.vectorOf(self.found[from..to]);
            if (!try self.query.matches(self.arena, part)) continue;
            return .{ .first = self.found[from], .last = self.found[to - 1] };
        }
    }

    fn orderNumbers(number: u32, other: u32) std.math.Order {
        return std.math.order(number, other);
    }

    const Bound = struct {
        pieces: []const Piece,
        number: u32,

        fn isBefore(self: Bound, index: usize) bool {
            return self.pieces[index].number < self.number;
        }
    };

    /// Whether the part should not end there.
    fn isBadEnd(self: *const Headline, index: usize) bool {
        const piece = self.pieces[index];
        if (piece.isFound()) return false;
        if (!piece.isWord() or piece.text.len <= self.options.short_word) return true;
        return switch (piece.kind) {
            .sfloat, .version, .float, .int, .uint, .protocol, .entity => true,
            else => false,
        };
    }

    /// How many words and words of the query there are from one piece to another.
    const Count = struct {
        words: usize = 0,
        found: usize = 0,

        fn add(self: *Count, piece: Piece) void {
            self.words += @intFromBool(piece.isWord());
            self.found += @intFromBool(piece.isFound());
        }

        fn remove(self: *Count, piece: Piece) void {
            self.words -= @intFromBool(piece.isWord());
            self.found -= @intFromBool(piece.isFound());
        }
    };

    // ── One part ──

    fn bestRange(self: *Headline) Allocator.Error!?Range {
        var best: ?Range = null;
        var best_has_cover = false;
        var best_found: usize = 0;
        while (try self.nextCover()) |cover| {
            var count: Count = .{};
            const range = self.rangeAround(cover, &count);
            const has_cover = range.first <= cover.first and range.last >= cover.last;
            const is_better = if (best) |other|
                (if (has_cover != best_has_cover)
                    has_cover
                else if (count.found != best_found)
                    count.found > best_found
                else
                    !self.isBadEnd(range.last) and self.isBadEnd(other.last))
            else
                true;
            if (!is_better) continue;
            best = range;
            best_has_cover = has_cover;
            best_found = count.found;
        }
        return best orelse self.beginning();
    }

    /// So many words from the beginning as a part has at least.
    fn beginning(self: *const Headline) ?Range {
        if (self.pieces.len == 0) return null;
        var count: Count = .{};
        var last: usize = 0;
        for (self.pieces, 0..) |piece, i| {
            if (count.words >= self.options.words_min) break;
            count.add(piece);
            last = i;
        }
        return .{ .first = 0, .last = last };
    }

    /// The part with a cover in it: longer to the right and then to the left if there is room, or
    /// shorter if there is none.
    fn rangeAround(self: *const Headline, cover: Range, count: *Count) Range {
        const options = self.options;
        var range = cover;
        for (self.pieces[cover.first .. cover.last + 1], cover.first..) |piece, i| {
            if (count.words >= options.words_max) break;
            count.add(piece);
            range.last = i;
        }
        if (count.words >= options.words_max) {
            while (count.words > options.words_min and self.isBadEnd(range.last)) {
                count.remove(self.pieces[range.last]);
                range.last -= 1;
            }
            return range;
        }
        var i = range.last;
        while (i < self.pieces.len and count.words < options.words_max) : (i += 1) {
            if (i > cover.last) count.add(self.pieces[i]);
            range.last = i;
            if (!self.isBadEnd(i) and count.words >= options.words_min) break;
        }
        if (count.words >= options.words_min) return range;
        while (range.first > 0) {
            range.first -= 1;
            count.add(self.pieces[range.first]);
            if (count.words >= options.words_max) break;
            if (!self.isBadEnd(range.first) and count.words >= options.words_min) break;
        }
        return range;
    }

    // ── Several parts ──

    const Fragment = struct { range: Range, count: Count, is_done: bool = false };

    fn showFragments(self: *Headline) Allocator.Error!void {
        var fragments: std.ArrayList(Fragment) = .empty;
        while (try self.nextCover()) |cover| {
            var start = cover.first;
            while (start <= cover.last) {
                const fragment = self.fragmentOf(start, cover.last);
                try fragments.append(self.arena, fragment);
                start = fragment.range.last + 1;
            }
        }
        for (0..self.options.fragments_max) |i| {
            var best: ?*Fragment = null;
            for (fragments.items) |*fragment| {
                if (fragment.is_done or fragment.count.found == 0) continue;
                const other = best orelse {
                    best = fragment;
                    continue;
                };
                const is_better = if (fragment.count.found != other.count.found)
                    fragment.count.found > other.count.found
                else
                    fragment.count.words < other.count.words;
                if (is_better) best = fragment;
            }
            const chosen = best orelse {
                if (i == 0) if (self.beginning()) |range| self.show(range);
                return;
            };
            const range = self.stretched(chosen.*);
            self.show(range);
            chosen.is_done = true;
            for (fragments.items) |*fragment| {
                const is_apart = fragment.range.last < range.first or
                    fragment.range.first > range.last;
                if (!is_apart) fragment.is_done = true;
            }
        }
    }

    /// The next part of a cover that has not too many words, from one word of the query to another.
    fn fragmentOf(self: *const Headline, start: usize, end: usize) Fragment {
        var range: Range = .{ .first = start, .last = end };
        while (range.first < end and !self.pieces[range.first].isFound()) range.first += 1;
        var count: Count = .{};
        var i = range.first;
        while (i <= end and count.words < self.options.words_max) : (i += 1) {
            count.add(self.pieces[i]);
        }
        if (end > i) {
            range.last = i;
            while (range.last > range.first and !self.pieces[range.last].isFound()) {
                count.words -|= @intFromBool(self.pieces[range.last].isWord());
                range.last -= 1;
            }
        }
        return .{ .range = range, .count = count };
    }

    /// A fragment with words around it, as long as there is room for them.
    fn stretched(self: *const Headline, fragment: Fragment) Range {
        const words_max = self.options.words_max;
        var range = fragment.range;
        var words = fragment.count.words;
        if (words >= words_max) return range;
        const left_max = (words_max - words) / 2;
        var left: usize = 0;
        var i = range.first;
        while (i > 0 and left < left_max and !self.pieces[i - 1].is_shown) {
            i -= 1;
            left += @intFromBool(self.pieces[i].isWord());
        }
        words += left;
        while (i < range.first and self.isBadEnd(i)) : (i += 1) {
            words -= @intFromBool(self.pieces[i].isWord());
        }
        range.first = i;
        i = range.last;
        while (i + 1 < self.pieces.len and words < words_max and !self.pieces[i + 1].is_shown) {
            i += 1;
            words += @intFromBool(self.pieces[i].isWord());
        }
        while (i > range.last and self.isBadEnd(i)) i -= 1;
        range.last = i;
        return range;
    }

    // ── The text ──

    fn show(self: *Headline, range: Range) void {
        for (self.pieces[range.first .. range.last + 1]) |*piece| piece.is_shown = !piece.is_copy;
    }

    fn toText(self: *const Headline) Allocator.Error![]const u8 {
        var text: std.ArrayList(u8) = .empty;
        var part_count: usize = 0;
        var is_in_part = false;
        for (self.pieces) |piece| {
            if (piece.is_copy) continue;
            if (!piece.is_shown) {
                is_in_part = false;
                continue;
            }
            if (!is_in_part) {
                if (part_count > 0) try text.appendSlice(self.arena, self.options.delimiter);
                part_count += 1;
                is_in_part = true;
            }
            if (piece.isRepeated()) continue;
            if (piece.kind == .tag and !self.options.has_all) {
                try text.append(self.arena, ' ');
                continue;
            }
            if (piece.found != null) try text.appendSlice(self.arena, self.options.mark_start);
            try text.appendSlice(self.arena, piece.text);
            if (piece.found != null) try text.appendSlice(self.arena, self.options.mark_end);
        }
        return text.items;
    }
};

// ── Tests ──

const testing = std.testing;

fn expectHeadline(
    expected: []const u8,
    document: []const u8,
    query: []const u8,
    options: []const u8,
) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const own: Options = try .parse(arena.allocator(), options);
    const wanted: Query = try .parse(arena.allocator(), query);
    const found = try headline(arena.allocator(), .english, document, wanted, own);
    try testing.expectEqualStrings(expected, found);
}

test "headlines, as PostgreSQL has them" {
    const story = "In the beginning there was a cat, and the cat had a very long and winding " ++
        "story about dogs, mice and other animals that it met on its way to the old city of rats";
    try expectHeadline(
        "<b>cat</b> had a very long and winding story",
        story,
        "cat & rat",
        "MaxWords=8, MinWords=3",
    );
    try expectHeadline(
        "<b>cat</b> had a very long / city of <b>rats</b>",
        story,
        "cat & rat",
        "MaxFragments=2, MaxWords=6, MinWords=2, FragmentDelimiter=\" / \"",
    );
    const marked = "<i>One</i> cat &amp; two foo-cats";
    try expectHeadline(
        "<i>One</i> [cat] &amp; two foo-[cats]",
        marked,
        "cat",
        "HighlightAll=true, StartSel=[, StopSel=]",
    );
    try expectHeadline(" One  <b>cat</b> &amp; two foo-<b>cats</b>", marked, "cat", "");
    try expectHeadline("nothing here", "nothing here", "cat", "");
    try expectHeadline("", "", "cat", "");
}

test "options of headlines" {
    for ([_][]const u8{
        "Nope=1",     "MaxWords", "MaxWords=x",   "MaxWords=5, MinWords=5",
        "MinWords=0", "=3",       "ShortWord=-1",
    }) |options| {
        try testing.expectError(error.InvalidArgument, expectHeadline("", "a", "a", options));
    }
}

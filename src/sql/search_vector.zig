//! The words of a document for full-text search, a `tsvector`: each word once, in order, with the
//! places where the document has it. A place can have a weight from A to D.
//!
//! A value of the type is stored as the text that a client sees, `'cat':3 'fat':2,11A`. A word that
//! stands there without quotes, as in the files of Silica 2.0, is one without places.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const characters = @import("characters.zig");

pub const Error = error{
    OutOfMemory,
    /// The text is no `tsvector` or no `tsquery`.
    InvalidSearchText,
    /// A word is longer than 2,046 bytes, or two words are too far from each other.
    ValueOutOfRange,
};

/// The longest word, in bytes.
pub const word_length_max = 2046;

/// Behind this one, all words are at the same place.
pub const place_max = 16_383;

/// So many places of a word are kept.
pub const place_count_max = 255;

pub const Weight = enum(u2) {
    d,
    c,
    b,
    a,

    pub fn of(letter: u8) ?Weight {
        return switch (letter) {
            'a', 'A' => .a,
            'b', 'B' => .b,
            'c', 'C' => .c,
            'd', 'D' => .d,
            else => null,
        };
    }

    pub fn name(weight: Weight) u8 {
        return "DCBA"[@backingInt(weight)];
    }
};

pub const Place = struct {
    number: u16,
    weight: Weight = .d,

    pub fn of(number: usize) Place {
        return .{ .number = @intCast(@min(number, place_max)) };
    }

    fn isBefore(_: void, a: Place, b: Place) bool {
        if (a.number != b.number) return a.number < b.number;
        return @backingInt(a.weight) > @backingInt(b.weight);
    }
};

pub const Word = struct {
    text: []const u8,
    /// In order. None if the vector does not say where the word stands.
    places: []const Place = &.{},

    fn isBefore(_: void, a: Word, b: Word) bool {
        return std.mem.lessThan(u8, a.text, b.text);
    }
};

pub const Vector = struct {
    /// In the order of their bytes, and each one once.
    words: []const Word,

    /// Reads what a user wrote or what is stored. Lives as long as the arena and the text.
    pub fn parse(arena: Allocator, text: []const u8) Error!Vector {
        var words: std.ArrayList(Word) = .empty;
        var reader: Reader = .{ .text = text, .form = .vector };
        while (try reader.next(arena)) |word| try words.append(arena, word);
        return .of(arena, words.items);
    }

    /// Sorts the words, and makes one of those with the same text.
    pub fn of(arena: Allocator, words: []Word) Allocator.Error!Vector {
        const is_sorted = for (words, 0..) |word, i| {
            if (i > 0 and !Word.isBefore({}, words[i - 1], word)) break false;
        } else true;
        if (!is_sorted) std.mem.sort(Word, words, {}, Word.isBefore);
        var count: usize = 0;
        var i: usize = 0;
        while (i < words.len) : (count += 1) {
            const start = i;
            var place_count: usize = 0;
            while (i < words.len and std.mem.eql(u8, words[start].text, words[i].text)) : (i += 1) {
                place_count += words[i].places.len;
            }
            var places = words[start].places;
            if (place_count > places.len) {
                const all = try arena.alloc(Place, place_count);
                var filled: usize = 0;
                for (words[start..i]) |word| {
                    @memcpy(all[filled..][0..word.places.len], word.places);
                    filled += word.places.len;
                }
                places = all;
            }
            words[count] = .{ .text = words[start].text, .places = try inOrder(arena, places) };
        }
        return .{ .words = words[0..count] };
    }

    /// Each number once, with its highest weight.
    fn inOrder(arena: Allocator, places: []const Place) Allocator.Error![]const Place {
        const is_done = places.len <= place_count_max and for (places, 0..) |place, i| {
            if (i > 0 and places[i - 1].number >= place.number) break false;
        } else true;
        if (is_done) return places;
        const sorted = try arena.dupe(Place, places);
        std.mem.sort(Place, sorted, {}, Place.isBefore);
        var count: usize = 1;
        for (sorted[1..]) |place| {
            if (count == place_count_max) break;
            if (place.number == sorted[count - 1].number) continue;
            sorted[count] = place;
            count += 1;
        }
        return sorted[0..count];
    }

    /// The text of the value. The caller owns it.
    pub fn toText(self: Vector, gpa: Allocator) Allocator.Error![]u8 {
        var text: std.ArrayList(u8) = .empty;
        errdefer text.deinit(gpa);
        for (self.words, 0..) |word, i| {
            if (i > 0) try text.append(gpa, ' ');
            try appendQuoted(gpa, &text, word.text);
            for (word.places, 0..) |place, j| {
                try text.print(gpa, "{c}{d}", .{ @as(u8, if (j == 0) ':' else ','), place.number });
                if (place.weight != .d) try text.append(gpa, place.weight.name());
            }
        }
        return text.toOwnedSlice(gpa);
    }

    /// The words that begin with `start`, which stand side by side.
    pub fn withStart(self: Vector, start: []const u8) []const Word {
        const first = std.sort.lowerBound(Word, self.words, start, compareText);
        return for (self.words[first..], first..) |word, end| {
            if (!std.mem.startsWith(u8, word.text, start)) break self.words[first..end];
        } else self.words[first..];
    }

    pub fn find(self: Vector, text: []const u8) ?*const Word {
        const at = std.sort.lowerBound(Word, self.words, text, compareText);
        if (at == self.words.len or !std.mem.eql(u8, self.words[at].text, text)) return null;
        return &self.words[at];
    }

    fn compareText(text: []const u8, word: Word) std.math.Order {
        return std.mem.order(u8, text, word.text);
    }
};

/// Appends a word in quotes, as vectors and queries have it.
pub fn appendQuoted(gpa: Allocator, text: *std.ArrayList(u8), word: []const u8) !void {
    try text.append(gpa, '\'');
    for (word) |byte| {
        if (byte == '\'' or byte == '\\') try text.append(gpa, byte);
        try text.append(gpa, byte);
    }
    try text.append(gpa, '\'');
}

/// Reads the words of a vector or a query one after the other.
pub const Reader = struct {
    text: []const u8,
    at: usize = 0,
    form: Form,

    /// In a query, an operator ends a word, and no place follows it. `web` is the form of
    /// `websearch_to_tsquery`, where `'` and `\` are letters like others.
    pub const Form = enum { vector, query, web };

    /// Null at the end of the text.
    pub fn next(self: *Reader, arena: Allocator) Error!?Word {
        while (self.at < self.text.len and std.ascii.isWhitespace(self.text[self.at])) self.at += 1;
        if (self.at == self.text.len) return null;
        const word = if (self.text[self.at] == '\'' and self.form != .web)
            try self.quoted(arena)
        else
            try self.plain(arena);
        if (word.len > word_length_max) return error.ValueOutOfRange;
        if (self.form != .vector or self.peek() != ':') return .{ .text = word };
        self.at += 1;
        return .{ .text = word, .places = try self.places(arena) };
    }

    pub fn peek(self: *const Reader) u8 {
        return if (self.at < self.text.len) self.text[self.at] else 0;
    }

    /// The letters up to a space or another sign that ends a word.
    fn plain(self: *Reader, arena: Allocator) Error![]const u8 {
        const start = self.at;
        var copy: std.ArrayList(u8) = .empty;
        var is_copy = false;
        while (self.at < self.text.len) {
            const byte = self.text[self.at];
            if (byte == '\\' and self.form != .web) {
                if (!is_copy) try copy.appendSlice(arena, self.text[start..self.at]);
                is_copy = true;
                self.at += 1;
                if (self.at == self.text.len) return error.InvalidSearchText;
            } else if (std.ascii.isWhitespace(byte)) {
                break;
            } else if (self.form == .vector) {
                if (byte == ':' and self.at > start) break;
            } else if (isOperator(byte) or (byte == '"' and self.form == .web)) {
                break;
            } else if (byte == ':' and self.at > start) break;
            const length = characters.lengthAt(self.text, self.at);
            if (is_copy) try copy.appendSlice(arena, self.text[self.at..][0..length]);
            self.at += length;
        }
        if (self.at == start) return error.InvalidSearchText;
        return if (is_copy) copy.items else self.text[start..self.at];
    }

    /// `'it''s'`, or `'it\'s'`
    fn quoted(self: *Reader, arena: Allocator) Error![]const u8 {
        self.at += 1;
        const start = self.at;
        const end = std.mem.findAnyPos(u8, self.text, start, "'\\") orelse
            return error.InvalidSearchText;
        if (self.text[end] == '\'' and (end + 1 == self.text.len or self.text[end + 1] != '\'')) {
            self.at = end + 1;
            return if (end == start) error.InvalidSearchText else self.text[start..end];
        }
        var copy: std.ArrayList(u8) = .empty;
        while (self.at < self.text.len) : (self.at += 1) {
            const byte = self.text[self.at];
            if (byte == '\'') {
                self.at += 1;
                if (self.peek() != '\'') {
                    return if (copy.items.len == 0) error.InvalidSearchText else copy.items;
                }
            } else if (byte == '\\') {
                self.at += 1;
                if (self.at == self.text.len) break;
            }
            try copy.append(arena, self.text[self.at]);
        }
        return error.InvalidSearchText;
    }

    /// `1,3A,5`
    fn places(self: *Reader, arena: Allocator) Error![]const Place {
        var list: std.ArrayList(Place) = .empty;
        while (true) {
            const start = self.at;
            while (std.ascii.isDigit(self.peek())) self.at += 1;
            if (self.at == start) return error.InvalidSearchText;
            const number = std.fmt.parseInt(u32, self.text[start..self.at], 10) catch place_max;
            if (number == 0) return error.InvalidSearchText;
            var place: Place = .of(number);
            while (true) {
                const letter = self.peek();
                if (Weight.of(letter) orelse if (letter == '*') Weight.a else null) |weight| {
                    if (place.weight != .d) return error.InvalidSearchText;
                    place.weight = weight;
                } else if (!std.ascii.isDigit(letter)) break;
                self.at += 1;
            }
            try list.append(arena, place);
            if (self.peek() == ',') {
                self.at += 1;
            } else if (self.at == self.text.len or std.ascii.isWhitespace(self.peek())) {
                return list.items;
            } else return error.InvalidSearchText;
        }
    }
};

pub fn isOperator(byte: u8) bool {
    return switch (byte) {
        '!', '&', '|', '(', ')', '<' => true,
        else => false,
    };
}

// ── Tests ──

const testing = std.testing;

fn expectVector(expected: []const u8, text: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const vector: Vector = try .parse(arena.allocator(), text);
    const shown = try vector.toText(arena.allocator());
    try testing.expectEqualStrings(expected, shown);
    // What is stored is read again as the same value.
    const again: Vector = try .parse(arena.allocator(), shown);
    try testing.expectEqualStrings(expected, try again.toText(arena.allocator()));
}

test "the text of a vector" {
    try expectVector("", "  ");
    try expectVector("'a' 'b' 'cat'", "cat a  b a");
    try expectVector("'a':1A,2B,3 'b':7", "a:3,1A b:7D a:2b,1C");
    try expectVector("' x' 'it''s' 'y:z'", "' x' 'it''s' y\\:z");
    try expectVector("'a':16383", "a:99999");
    try expectVector("'a' 'b'", "'a'b");
    for ([_][]const u8{ "a:", "a:x", "a:0", "'a", "a:1,", "a:1E", "''" }) |text| {
        try testing.expectError(error.InvalidSearchText, expectVector("", text));
    }
    const long: []const u8 = &@as([word_length_max + 1]u8, @splat('x'));
    try testing.expectError(error.ValueOutOfRange, expectVector("", long));
}

test "a word has 255 places at most" {
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(testing.allocator);
    for (1..400) |i| try text.print(testing.allocator, "a:{d} ", .{i});
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const vector: Vector = try .parse(arena.allocator(), text.items);
    try testing.expectEqual(1, vector.words.len);
    try testing.expectEqual(place_count_max, vector.words[0].places.len);
}

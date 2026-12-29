//! The trigrams of texts, as the extension `pg_trgm` of PostgreSQL has them.
//!
//! A text is a list of words, and a word is letters and digits in a row. Each word is written in
//! small letters, with two blanks in front and one behind, and three characters of that in a row
//! are a trigram. Two texts are as similar as the part of their trigrams that both have.
//!
//! An index of trigrams finds the rows for `LIKE '%word%'`: they have all trigrams of the word.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const characters = @import("characters.zig");
const executor = @import("executor.zig");
const gin_index = @import("../storage/gin_index.zig");
const Wanted = gin_index.Wanted;
const letters = @import("../util/letters.zig");
const regex = @import("../util/regex.zig");

/// Its three characters if they are ASCII, and a part of their checksum if not.
pub const Trigram = [3]u8;

/// Three ones that are each as good as another, so an order that PostgreSQL has too: its bytes
/// have a sign.
fn isBefore(_: void, a: Trigram, b: Trigram) bool {
    for (a, b) |x, y| if (x != y) return @as(i8, @bitCast(x)) < @as(i8, @bitCast(y));
    return false;
}

/// What stands around the words, so that their beginnings and ends count.
const in_front = "  ";
const behind = " ";

/// The trigrams of a text in the order in which they stand there.
const Sequence = struct {
    list: std.ArrayList(Trigram) = .empty,
    /// Which of them begin or end a word.
    bounds: std.ArrayList(Bound) = .empty,

    const Bound = struct { is_first: bool = false, is_last: bool = false };

    fn of(arena: Allocator, text: []const u8) Allocator.Error!Sequence {
        var self: Sequence = .{};
        var words: Words = .{ .text = text };
        var padded: std.ArrayList(u8) = .empty;
        while (words.next()) |word| {
            padded.clearRetainingCapacity();
            try padded.appendSlice(arena, in_front);
            try letters.appendSmall(arena, &padded, word);
            try padded.appendSlice(arena, behind);
            const start = self.list.items.len;
            try self.add(arena, padded.items);
            // A word has at least one character, so there are at least two trigrams.
            try self.bounds.appendNTimes(arena, .{}, self.list.items.len - start);
            self.bounds.items[start].is_first = true;
            self.bounds.items[self.bounds.items.len - 1].is_last = true;
        }
        return self;
    }

    /// Adds each three characters in a row.
    fn add(self: *Sequence, arena: Allocator, text: []const u8) Allocator.Error!void {
        var starts: [3]usize = @splat(0);
        var count: usize = 0;
        var at: usize = 0;
        while (at < text.len) : (count += 1) {
            starts = .{ starts[1], starts[2], at };
            at += characters.lengthAt(text, at);
            if (count >= 2) try self.list.append(arena, short(text[starts[0]..at]));
        }
    }

    /// Each of them once, in the order of `isBefore`.
    fn distinct(self: *Sequence) []const Trigram {
        std.mem.sort(Trigram, self.list.items, {}, isBefore);
        var count: usize = 0;
        for (self.list.items) |trigram| {
            if (count > 0 and std.mem.eql(u8, &self.list.items[count - 1], &trigram)) continue;
            self.list.items[count] = trigram;
            count += 1;
        }
        return self.list.items[0..count];
    }
};

fn short(text: []const u8) Trigram {
    if (text.len == 3) return text[0..3].*;
    return std.mem.asBytes(&std.mem.nativeToLittle(u32, checksum(text)))[0..3].*;
}

/// The checksum of old versions of PostgreSQL. It has the table of CRC-32, but moves the bits the
/// other way.
fn checksum(text: []const u8) u32 {
    var crc: u32 = 0xffff_ffff;
    for (text) |byte| crc = checksum_table[(crc >> 24) ^ byte] ^ (crc << 8);
    return ~crc;
}

const checksum_table = table: {
    @setEvalBranchQuota(256 * 8 * 4);
    var table: [256]u32 = undefined;
    for (&table, 0..) |*entry, i| {
        var crc: u32 = i;
        for (0..8) |_| crc = if (crc & 1 == 1) (crc >> 1) ^ 0xedb8_8320 else crc >> 1;
        entry.* = crc;
    }
    break :table table;
};

/// The words of a text: letters and digits in a row.
const Words = struct {
    text: []const u8,
    at: usize = 0,

    fn next(self: *Words) ?[]const u8 {
        while (self.at < self.text.len and !isPartOfWord(self.character())) self.pass();
        const start = self.at;
        while (self.at < self.text.len and isPartOfWord(self.character())) self.pass();
        return if (self.at > start) self.text[start..self.at] else null;
    }

    fn character(self: *const Words) []const u8 {
        return self.text[self.at..][0..characters.lengthAt(self.text, self.at)];
    }

    fn pass(self: *Words) void {
        self.at += self.character().len;
    }
};

/// A byte that is no UTF-8 is not.
fn isPartOfWord(character: []const u8) bool {
    if (character.len == 1) return std.ascii.isAlphanumeric(character[0]);
    const code = std.unicode.utf8Decode(character) catch
        unreachable; // SAFETY: `lengthAt` has checked the bytes.
    return letters.isLetterOrDigit(code);
}

/// The trigrams of a text, each of them once.
pub fn setOf(arena: Allocator, text: []const u8) Allocator.Error![]const Trigram {
    var sequence: Sequence = try .of(arena, text);
    return sequence.distinct();
}

/// As `show_trgm` writes one: the characters, or a number if they are not all ASCII.
pub fn textOf(arena: Allocator, trigram: Trigram) Allocator.Error![]const u8 {
    for (trigram) |byte| {
        if (byte == ' ' or std.ascii.isAlphanumeric(byte)) continue;
        const number = std.mem.readInt(u24, &trigram, .big);
        return std.fmt.allocPrint(arena, "0x{x:0>6}", .{number});
    }
    return arena.dupe(u8, &trigram);
}

// ── Similarity ───────────────────────

fn ratio(shared: usize, a: usize, b: usize) f32 {
    const all: f32 = @floatFromInt(a + b - shared);
    return @as(f32, @floatFromInt(shared)) / all;
}

/// How similar two texts are, from 0 to 1.
pub fn similarity(arena: Allocator, a: []const u8, b: []const u8) Allocator.Error!f32 {
    const left = try setOf(arena, a);
    const right = try setOf(arena, b);
    if (left.len == 0 or right.len == 0) return 0;
    var shared: usize = 0;
    var i: usize = 0;
    var k: usize = 0;
    while (i < left.len and k < right.len) {
        if (isBefore({}, left[i], right[k])) {
            i += 1;
        } else if (isBefore({}, right[k], left[i])) {
            k += 1;
        } else {
            shared += 1;
            i += 1;
            k += 1;
        }
    }
    return ratio(shared, left.len, right.len);
}

/// Where a part of a text can begin and end that is compared with a word.
pub const Extent = enum {
    /// At any trigram.
    any,
    /// Only where words do.
    whole_words,
};

/// The similarity of `words` and the part of `text` that is the most similar to it.
pub fn wordSimilarity(
    arena: Allocator,
    words: []const u8,
    text: []const u8,
    extent: Extent,
) Allocator.Error!f32 {
    const wanted = try setOf(arena, words);
    const sequence: Sequence = try .of(arena, text);
    if (wanted.len == 0 or sequence.list.items.len == 0) return 0;

    const numbers = try arena.alloc(u32, sequence.list.items.len);
    var known: std.AutoHashMapUnmanaged(Trigram, u32) = .empty;
    for (numbers, sequence.list.items) |*number, trigram| {
        const found = try known.getOrPut(arena, trigram);
        if (!found.found_existing) found.value_ptr.* = known.count() - 1;
        number.* = found.value_ptr.*;
    }
    const is_wanted = try arena.alloc(bool, known.count());
    @memset(is_wanted, false);
    for (wanted) |trigram| if (known.get(trigram)) |number| {
        is_wanted[number] = true;
    };
    const last_places = try arena.alloc(?usize, known.count());
    @memset(last_places, null);
    var part: Part = .{
        .numbers = numbers,
        .bounds = sequence.bounds.items,
        .is_wanted = is_wanted,
        .wanted_count = wanted.len,
        .last_places = last_places,
        .extent = extent,
        .start = if (extent == .whole_words) 0 else null,
    };
    var best: f32 = 0;
    for (0..numbers.len) |place| best = @max(best, part.moveEndTo(place));
    return best;
}

/// The part of a text that moves over it, trigram by trigram.
const Part = struct {
    /// Which trigram stands at each place of the text.
    numbers: []const u32,
    bounds: []const Sequence.Bound,
    /// Whether the words have a trigram.
    is_wanted: []const bool,
    wanted_count: usize,
    /// Where each trigram stands last in the part.
    last_places: []?usize,
    extent: Extent,
    /// Null until there is a trigram to begin with.
    start: ?usize,
    counts: Counts = .{},

    /// How many trigrams the part has, each counted once, and how many of them the words have.
    const Counts = struct {
        all: usize = 0,
        shared: usize = 0,

        fn change(self: *Counts, by: enum { add, remove }, is_shared: bool) void {
            switch (by) {
                .add => {
                    self.all += 1;
                    self.shared += @intFromBool(is_shared);
                },
                .remove => {
                    self.all -= 1;
                    self.shared -= @intFromBool(is_shared);
                },
            }
        }
    };

    fn similarityFor(self: *const Part, counts: Counts) f32 {
        return ratio(counts.shared, self.wanted_count, counts.all);
    }

    /// The best similarity of a part that ends there, or 0 if none can end there.
    fn moveEndTo(self: *Part, end: usize) f32 {
        const number = self.numbers[end];
        const is_shared = self.is_wanted[number];
        if (self.start != null or is_shared) {
            if (self.last_places[number] == null) self.counts.change(.add, is_shared);
            self.last_places[number] = end;
        }
        const can_end = switch (self.extent) {
            .any => is_shared,
            .whole_words => self.bounds[end].is_last,
        };
        if (!can_end) return 0;
        const first = self.start orelse end;
        self.start = first;
        const best = self.moveStart(first, end);
        for (first..self.start.?) |place| {
            const passed = &self.last_places[self.numbers[place]];
            if (passed.* == place) passed.* = null;
        }
        return best;
    }

    /// Moves the start to where the part is the most similar.
    fn moveStart(self: *Part, first: usize, end: usize) f32 {
        var best = self.similarityFor(self.counts);
        var counts = self.counts;
        for (first..end + 1) |place| {
            if (self.extent == .any or self.bounds[place].is_first) {
                const own = self.similarityFor(counts);
                if (own > best) {
                    best = own;
                    self.start = place;
                    self.counts = counts;
                }
            }
            const number = self.numbers[place];
            if (self.last_places[number] == place) {
                counts.change(.remove, self.is_wanted[number]);
            }
        }
        return best;
    }
};

// ── Index ────────────────────────────

/// The entries that a GIN index has for a text.
pub const class: gin_index.OpClass = .{ .extractValue = entriesOf, .wantedBy = wantedByText };

fn entriesOf(gpa: Allocator, stored: []const u8) gin_index.OpClassError![][]const u8 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const trigrams = try setOf(arena.allocator(), try storedText(arena.allocator(), stored));
    const entries = try gpa.alloc([]const u8, trigrams.len);
    var count: usize = 0;
    errdefer {
        for (entries[0..count]) |entry| gpa.free(entry);
        gpa.free(entries);
    }
    for (entries, trigrams) |*entry, trigram| {
        entry.* = try gpa.dupe(u8, &trigram);
        count += 1;
    }
    return entries;
}

fn wantedByText(arena: Allocator, stored: []const u8) gin_index.OpClassError!?Wanted {
    return wantedFor(arena, .equal, try storedText(arena, stored));
}

fn storedText(arena: Allocator, stored: []const u8) gin_index.OpClassError![]const u8 {
    const value = executor.deserializeValueBytes(arena, stored) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidKey;
    return if (value == .text) value.text else error.InvalidKey;
}

/// What a condition wants of the texts of an index.
pub const Use = union(enum) {
    /// To be the text itself.
    equal,
    /// To fit a pattern of LIKE or ILIKE.
    like,
    /// To have at least this part of the trigrams of the text.
    similar: f32,
};

/// The trigrams that the texts have to have, or null if this says nothing about them.
pub fn wantedFor(arena: Allocator, use: Use, text: []const u8) Allocator.Error!?Wanted {
    switch (use) {
        .equal => return allOf(arena, try setOf(arena, text)),
        .like => return allOf(arena, try setOfPattern(arena, text) orelse return null),
        .similar => |limit| {
            if (limit <= 0) return null; // Then a text without any of them is similar too.
            const wanted = try allOf(arena, try setOf(arena, text)) orelse return null;
            const all: f32 = @floatFromInt(wanted.all.len);
            const needed = for (1..wanted.all.len) |count| {
                if (@as(f32, @floatFromInt(count)) / all >= limit) break count;
            } else wanted.all.len;
            return .{ .some = .{ .count = needed, .parts = wanted.all } };
        },
    }
}

/// The trigrams of all texts that fit a pattern. Null if it is none of LIKE, or no UTF-8.
fn setOfPattern(arena: Allocator, pattern: []const u8) Allocator.Error!?[]const Trigram {
    if (!std.unicode.utf8ValidateSlice(pattern)) return null;
    var pieces: Pieces = .{ .arena = arena };
    var at: usize = 0;
    while (at < pattern.len) {
        const is_escaped = pattern[at] == '\\';
        if (is_escaped) at += 1;
        if (at == pattern.len) return null;
        const character = pattern[at..][0..characters.lengthAt(pattern, at)];
        at += character.len;
        const is_wildcard = !is_escaped and (character[0] == '%' or character[0] == '_');
        if (is_wildcard) try pieces.addUnknown() else try pieces.add(character);
    }
    try pieces.end();
    return pieces.sequence.distinct();
}

/// The words of a text of which only some parts are known.
const Pieces = struct {
    arena: Allocator,
    sequence: Sequence = .{},
    word: std.ArrayList(u8) = .empty,
    /// Whether nobody knows what is in front of the next character, so that a word may go on.
    is_open: bool = false,

    fn add(self: *Pieces, character: []const u8) Allocator.Error!void {
        if (!isPartOfWord(character)) return self.end();
        if (self.word.items.len == 0 and !self.is_open) {
            try self.word.appendSlice(self.arena, in_front);
        }
        try letters.appendSmall(self.arena, &self.word, character);
    }

    fn addUnknown(self: *Pieces) Allocator.Error!void {
        try self.sequence.add(self.arena, self.word.items);
        self.word.clearRetainingCapacity();
        self.is_open = true;
    }

    /// The word ends, if there is one.
    fn end(self: *Pieces) Allocator.Error!void {
        if (self.word.items.len > 0) try self.word.appendSlice(self.arena, behind);
        try self.addUnknown();
        self.is_open = false;
    }
};

/// The trigrams of the texts that a regular expression matches. Null if this says nothing about
/// them, or if it is none.
pub fn wantedForRegex(
    arena: Allocator,
    pattern: []const u8,
    options: regex.Options,
) Allocator.Error!?Wanted {
    if (!std.unicode.utf8ValidateSlice(pattern)) return null;
    const codes = (try characters.Characters.init(arena, pattern)).codes;
    const fixed = regex.Regex.fixedOf(arena, codes, options) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
    return wantedForFixed(arena, fixed orelse return null);
}

fn wantedForFixed(arena: Allocator, fixed: regex.Fixed) Allocator.Error!?Wanted {
    switch (fixed) {
        .text => |text| {
            var pieces: Pieces = .{ .arena = arena };
            try pieces.addUnknown();
            for (text) |code| {
                var buffer: [4]u8 = undefined;
                const length = std.unicode.utf8Encode(code, &buffer) catch return null;
                try pieces.add(buffer[0..length]);
            }
            try pieces.addUnknown();
            return allOf(arena, pieces.sequence.distinct());
        },
        .all => |parts| {
            var wanted: std.ArrayList(Wanted) = .empty;
            for (parts) |part| {
                try wanted.append(arena, try wantedForFixed(arena, part) orelse continue);
            }
            return switch (wanted.items.len) {
                0 => null,
                1 => wanted.items[0],
                else => .{ .all = wanted.items },
            };
        },
        .any => |parts| {
            const wanted = try arena.alloc(Wanted, parts.len);
            for (wanted, parts) |*to, part| {
                to.* = try wantedForFixed(arena, part) orelse return null;
            }
            return .{ .any = wanted };
        },
    }
}

fn allOf(arena: Allocator, trigrams: []const Trigram) Allocator.Error!?Wanted {
    if (trigrams.len == 0) return null;
    const parts = try arena.alloc(Wanted, trigrams.len);
    for (parts, trigrams) |*part, *trigram| part.* = .{ .element = trigram };
    return .{ .all = parts };
}

// ── Tests ────────────────────────────

const testing = std.testing;

fn expectTrigrams(wanted: []const u8, trigrams: ?[]const Trigram) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const texts = try arena.allocator().alloc([]const u8, trigrams.?.len);
    for (texts, trigrams.?) |*text, trigram| text.* = try textOf(arena.allocator(), trigram);
    try testing.expectEqualStrings(wanted, try std.mem.join(arena.allocator(), ",", texts));
}

test "the trigrams that a pattern of LIKE needs" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    for ([_][2][]const u8{
        .{ "%foo%", "foo" },
        .{ "%fo%", "" },
        .{ "foo%", "  f, fo,foo" },
        .{ "%foo", "foo,oo " },
        .{ "%Foo Bar%", "  b, ba,bar,foo,oo " },
        .{ "%foo-%", "foo,oo " },
        .{ "a_cde", "  a,cde,de " },
        .{ "%a\\%bcd%", "  b, bc,bcd" },
        .{ "100\\_%", "  1, 10,00 ,100" },
        .{ "%\\foo%", "foo" },
        .{ "%", "" },
    }) |case| {
        errdefer std.log.err("{s}", .{case[0]});
        try expectTrigrams(case[1], try setOfPattern(arena.allocator(), case[0]));
    }
    try testing.expectEqual(null, try setOfPattern(arena.allocator(), "%foo\\"));
    try testing.expectEqual(null, try setOfPattern(arena.allocator(), "%foo\xea%"));
}

test "how many trigrams a text needs to be similar enough" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    for ([_]struct { f32, usize }{ .{ 0.25, 1 }, .{ 0.3, 2 }, .{ 0.5, 2 }, .{ 1, 4 } }) |case| {
        const wanted = try wantedFor(arena.allocator(), .{ .similar = case[0] }, "foo");
        try testing.expectEqual(4, wanted.?.some.parts.len);
        try testing.expectEqual(case[1], wanted.?.some.count);
    }
    try testing.expectEqual(null, try wantedFor(arena.allocator(), .equal, "--"));
    try testing.expectEqual(null, try wantedFor(arena.allocator(), .{ .similar = 0 }, "foo"));
}

fn write(writer: *std.Io.Writer, wanted: Wanted) !void {
    switch (wanted) {
        .element => |element| try writer.writeAll(element),
        inline .all, .any => |parts, tag| {
            try writer.writeAll(@tagName(tag) ++ "(");
            for (parts, 0..) |part, i| {
                if (i > 0) try writer.writeAll(",");
                try write(writer, part);
            }
            try writer.writeAll(")");
        },
        .start, .some => unreachable,
    }
}

test "the trigrams that a regular expression needs" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    for ([_][2][]const u8{
        .{ "foo", "all(foo)" },
        .{ "^Foo$", "all(foo)" },
        .{ "fo.o", "null" },
        .{ "food.*bard", "all(all(foo,ood),all(ard,bar))" },
        .{ "foo|bar", "any(all(foo),all(bar))" },
        .{ "foo|ba", "null" },
        .{ "wx(foo|bar)yz", "any(all(foo),all(bar))" },
        .{ "wxab+cde", "all(all(wxa,xab),all(bcd,cde))" },
        .{ "abc(def)+ghi", "all(all(abc),all(def),all(ghi))" },
        .{ "abc(def)?ghi", "all(all(abc),all(ghi))" },
        .{ "abc(def){1}", "all(abc,bcd,cde,def)" },
        .{ "ab\\Mcd", "all(abc,bcd)" },
        .{ "the end", "all(  e, en,end,he ,the)" },
        .{ "[Ff]oo", "all(foo)" },
        .{ "[fb]ooo", "all(ooo)" },
        .{ "((((abc+)+)+)+)+", "all(abc)" },
        .{ "(", "null" },
    }) |case| {
        errdefer std.log.err("{s}", .{case[0]});
        var text: std.Io.Writer.Allocating = .init(arena.allocator());
        const wanted = try wantedForRegex(arena.allocator(), case[0], .{});
        if (wanted) |own| try write(&text.writer, own) else try text.writer.writeAll("null");
        try testing.expectEqualStrings(case[1], text.written());
    }
}

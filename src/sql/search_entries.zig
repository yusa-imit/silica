//! The entries that a GIN index has for a `tsvector`: its words. They say which rows can match a
//! query, but not where the words stand.

const std = @import("std");
const Allocator = std.mem.Allocator;

const executor = @import("executor.zig");
const gin_index = @import("../storage/gin_index.zig");
const search_query = @import("search_query.zig");
const search_vector = @import("search_vector.zig");
const Node = search_query.Node;
const Query = search_query.Query;
const Vector = search_vector.Vector;
const Wanted = gin_index.Wanted;

pub const class: gin_index.OpClass = .{ .extractValue = ofVector, .wantedBy = wantedBy };

/// The words of a vector in the form of `executor.serializeValueBytes`.
fn ofVector(gpa: Allocator, stored: []const u8) gin_index.OpClassError![][]const u8 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const value = executor.deserializeValueBytes(arena.allocator(), stored) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidKey;
    if (value != .tsvector) return error.InvalidKey;
    const vector = Vector.parse(arena.allocator(), value.tsvector) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidKey;
    const entries = try gpa.alloc([]const u8, vector.words.len);
    var count: usize = 0;
    errdefer {
        for (entries[0..count]) |entry| gpa.free(entry);
        gpa.free(entries);
    }
    for (entries, vector.words) |*entry, word| {
        entry.* = try gpa.dupe(u8, word.text);
        count += 1;
    }
    return entries;
}

fn wantedBy(arena: Allocator, stored: []const u8) gin_index.OpClassError!?Wanted {
    const value = executor.deserializeValueBytes(arena, stored) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidKey;
    if (value != .tsquery) return error.InvalidKey;
    const query = Query.parse(arena, value.tsquery) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidKey;
    const root = query.root orelse return null;
    return try wantedByNode(arena, try search_query.indexed(arena, root) orelse return null);
}

fn wantedByNode(arena: Allocator, node: Node) Allocator.Error!Wanted {
    switch (node) {
        .not, .gone => unreachable, // `indexed` has taken them away.
        .word => |word| return if (word.is_start)
            .{ .start = word.text }
        else
            .{ .element = word.text },
        .all, .any => |parts| {
            const wanted = try arena.alloc(Wanted, parts.len);
            for (wanted, parts) |*to, part| to.* = try wantedByNode(arena, part);
            return if (node == .all) .{ .all = wanted } else .{ .any = wanted };
        },
        .phrase => |phrase| {
            const wanted = try arena.alloc(Wanted, 1 + phrase.others.len);
            wanted[0] = try wantedByNode(arena, phrase.first.*);
            for (wanted[1..], phrase.others) |*to, follower| {
                to.* = try wantedByNode(arena, follower.node);
            }
            return .{ .all = wanted };
        },
    }
}

// ── Tests ──

const testing = std.testing;

/// Whether a list of the words says that the row can be there.
fn isWanted(words: []const []const u8, wanted: Wanted) bool {
    switch (wanted) {
        .element => |element| return for (words) |word| {
            if (std.mem.eql(u8, word, element)) break true;
        } else false,
        .start => |start| return for (words) |word| {
            if (std.mem.startsWith(u8, word, start)) break true;
        } else false,
        .all => |parts| return for (parts) |part| {
            if (!isWanted(words, part)) break false;
        } else true,
        .any => |parts| return for (parts) |part| {
            if (isWanted(words, part)) break true;
        } else false,
        .some => unreachable, // SAFETY: only trigrams have it.
    }
}

/// A random query of a few words, as a text.
fn appendQuery(gpa: Allocator, text: *std.ArrayList(u8), random: std.Random, depth: usize) !void {
    if (depth > 3 or random.uintLessThan(u8, 3) == 0) {
        const words = [_][]const u8{ "a", "ab", "b", "a:*", "b:A", "c" };
        return text.appendSlice(gpa, words[random.uintLessThan(usize, words.len)]);
    }
    if (random.uintLessThan(u8, 4) == 0) {
        try text.appendSlice(gpa, "!(");
    } else {
        const operators = [_][]const u8{ " & ", " | ", " <-> ", " <2> " };
        try text.append(gpa, '(');
        try appendQuery(gpa, text, random, depth + 1);
        try text.appendSlice(gpa, operators[random.uintLessThan(usize, operators.len)]);
    }
    try appendQuery(gpa, text, random, depth + 1);
    try text.append(gpa, ')');
}

test "the entries of a vector say so if it can match a query" {
    var random_state: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = random_state.random();
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for (0..3_000) |_| {
        _ = arena_state.reset(.retain_capacity);
        var document: std.ArrayList(u8) = .empty;
        for (0..random.uintLessThan(usize, 5)) |_| {
            const words = [_][]const u8{ "a", "ab", "b", "c" };
            const word = words[random.uintLessThan(usize, words.len)];
            const place = random.intRangeAtMost(u8, 1, 5);
            try document.print(arena, "{s}:{d}A ", .{ word, place });
        }
        var text: std.ArrayList(u8) = .empty;
        try appendQuery(arena, &text, random, 0);
        const vector: Vector = try .parse(arena, document.items);
        const query: Query = try .parse(arena, text.items);
        const stored = try executor.serializeValueBytes(arena, .{ .tsvector = document.items });
        const asked = try executor.serializeValueBytes(arena, .{ .tsquery = text.items });
        const wanted = try wantedBy(arena, asked) orelse continue;
        if (!try query.matches(arena, vector)) continue;
        errdefer std.log.err("{s} @@ {s}", .{ document.items, text.items });
        try testing.expect(isWanted(try ofVector(arena, stored), wanted));
    }
}

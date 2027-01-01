//! The entries of an index. An index is a B+Tree in which every row of the table has an entry, also
//! one with NULL. The key of an entry stands for the value of the row (`value_key.zig`) and has the
//! key of the row behind it. So rows with equal values are neighbors, and none replaces another.
//!
//! The one exception is a GIN index of an array, a JSONB or a TSVECTOR column (`gin_index.zig`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const Sha256 = std.crypto.hash.sha2.Sha256;

const btree = @import("../storage/btree.zig");
const Pages = @import("../storage/pages.zig").Pages;
const value_key = @import("value_key.zig");
const interrupt = @import("interrupt.zig");
const Value = @import("executor.zig").Value;

/// Tables number their rows with a u64.
pub const row_key_length = 8;
pub const RowKey = [row_key_length]u8;

/// The part of a key that stands for the values of the first columns of an index with
/// `column_count` columns. Equal values have the same one, and no other key begins with it. A value
/// that is too long for its share is shortened to its beginning and a hash.
pub fn keyOf(
    gpa: Allocator,
    pages: *const Pages,
    values: []const Value,
    column_count: usize,
) ![]u8 {
    assert(values.len > 0 and values.len <= column_count);
    return keyWithin(gpa, wholeMax(pages, column_count), values);
}

/// As `keyOf`, with `whole_max` bytes for each value.
pub fn keyWithin(gpa: Allocator, whole_max: usize, values: []const Value) ![]u8 {
    var key: std.ArrayList(u8) = .empty;
    errdefer key.deinit(gpa);
    for (values) |value| {
        const start = key.items.len;
        try value_key.append(gpa, &key, value);
        const own = key.items[start..];
        if (own.len <= whole_max) continue;
        var hash: [Sha256.digest_length]u8 = undefined;
        Sha256.hash(own, &hash, .{});
        key.shrinkRetainingCapacity(start + whole_max);
        try key.appendSlice(gpa, &hash);
    }
    return key.toOwnedSlice(gpa);
}

/// The length that a value can have without being shortened. It is less than that of a shortened
/// one, so that no value can be the beginning of it.
pub fn wholeMax(pages: *const Pages, column_count: usize) usize {
    return keyMax(pages) / column_count - Sha256.digest_length;
}

fn keyMax(pages: *const Pages) usize {
    return btree.maxKeySize(pages.page_size) - row_key_length;
}

/// How many columns an index can have. Each needs room for a hash and for the beginning of a value.
/// PostgreSQL has the same limit for all but the smallest pages.
pub fn columnCountMax(pages: *const Pages) usize {
    return @min(32, keyMax(pages) / (Sha256.digest_length + 8));
}

pub fn insert(
    gpa: Allocator,
    pages: *Pages,
    root_page_id: u32,
    key: []const u8,
    row_key: []const u8,
    entry: []const u8,
) !void {
    const whole = try std.mem.concat(gpa, u8, &.{ key, row_key });
    defer gpa.free(whole);
    var tree = btree.BTree.init(pages, root_page_id);
    try tree.insert(whole, entry);
}

/// It is no error if the row has no entry.
pub fn delete(
    gpa: Allocator,
    pages: *Pages,
    root_page_id: u32,
    key: []const u8,
    row_key: []const u8,
) !void {
    const whole = try std.mem.concat(gpa, u8, &.{ key, row_key });
    defer gpa.free(whole);
    var tree = btree.BTree.init(pages, root_page_id);
    tree.delete(whole) catch |err| if (err != error.KeyNotFound) return err;
}

/// The keys of the rows whose first values are those of `key`, at most `count_max` of them. Each is
/// owned by the caller.
pub fn findRows(
    gpa: Allocator,
    pages: *Pages,
    root_page_id: u32,
    key: []const u8,
    count_max: usize,
) ![][]u8 {
    assert(count_max > 0);
    var row_keys: std.ArrayList([]u8) = .empty;
    errdefer {
        for (row_keys.items) |row_key| gpa.free(row_key);
        row_keys.deinit(gpa);
    }
    var tree = btree.BTree.init(pages, root_page_id);
    var cursor: btree.Cursor = .init(gpa, &tree);
    defer cursor.deinit();
    try cursor.seek(key);
    while (row_keys.items.len < count_max) {
        const entry = try cursor.next() orelse break;
        defer gpa.free(entry.key);
        defer gpa.free(entry.value);
        if (!std.mem.startsWith(u8, entry.key, key)) break;
        if (entry.key.len < key.len + row_key_length) return error.InvalidIndexEntry;
        const row_key = try gpa.dupe(u8, entry.key[entry.key.len - row_key_length ..]);
        errdefer gpa.free(row_key);
        try row_keys.append(gpa, row_key);
    }
    return row_keys.toOwnedSlice(gpa);
}

pub fn findRow(gpa: Allocator, pages: *Pages, root_page_id: u32, key: []const u8) !?[]u8 {
    const row_keys = try findRows(gpa, pages, root_page_id, key, 1);
    defer gpa.free(row_keys);
    return if (row_keys.len > 0) row_keys[0] else null;
}

// ── Entries that are neighbors ──

/// The entries with a key from `low` on and before `high`.
pub const Span = struct {
    low: []const u8,
    /// Null if they are all entries from `low` on.
    high: ?[]const u8,

    /// Those whose keys begin with `prefix`. `arena` owns the result.
    pub fn ofPrefix(arena: Allocator, prefix: []const u8) Allocator.Error!Span {
        return .{ .low = prefix, .high = try behind(arena, prefix) };
    }

    pub fn isEmpty(self: Span) bool {
        const high = self.high orelse return false;
        return std.mem.order(u8, self.low, high) != .lt;
    }

    pub fn has(self: Span, key: []const u8) bool {
        if (std.mem.order(u8, key, self.low) == .lt) return false;
        const high = self.high orelse return true;
        return std.mem.order(u8, key, high) == .lt;
    }

    pub fn isBefore(_: void, a: Span, b: Span) bool {
        return std.mem.order(u8, a.low, b.low) == .lt;
    }
};

/// One end of the values of a column.
pub const Bound = struct {
    value: Value,
    is_included: bool,
};

/// The entries behind `prefix` whose next value is between two bounds, without those that have a
/// NULL there. They can be more if a value of a bound is too long for a key. `arena` owns the
/// result.
pub fn spanBetween(
    arena: Allocator,
    whole_max: usize,
    prefix: []const u8,
    low: ?Bound,
    high: ?Bound,
) Allocator.Error!Span {
    const first: Edge = if (low) |bound|
        try .of(arena, prefix, bound, whole_max)
    else
        .{ .key = try valuesBehind(arena, prefix) };
    const last: Edge = if (high) |bound|
        try .of(arena, prefix, bound, whole_max)
    else
        .{ .key = try valuesBehind(arena, prefix), .is_included = true };
    const is_behind = low != null and !first.is_included and !first.is_shortened;
    return .{
        .low = if (is_behind) try behind(arena, first.key) orelse first.key else first.key,
        .high = if (last.is_included or last.is_shortened)
            try behind(arena, last.key)
        else
            last.key,
    };
}

const Edge = struct {
    key: []const u8,
    is_included: bool = false,
    is_shortened: bool = false,

    fn of(arena: Allocator, prefix: []const u8, bound: Bound, whole_max: usize) !Edge {
        assert(bound.value != .null_value);
        var key: std.ArrayList(u8) = .empty;
        try key.appendSlice(arena, prefix);
        try value_key.append(arena, &key, bound.value);
        const is_shortened = key.items.len - prefix.len > whole_max;
        if (is_shortened) key.shrinkRetainingCapacity(prefix.len + whole_max);
        return .{
            .key = key.items,
            .is_included = bound.is_included,
            .is_shortened = is_shortened,
        };
    }
};

/// The entries behind `prefix` whose next value is a text that begins with `beginning`. They can be
/// more if that is too long for a key. `arena` owns the result.
pub fn spanOfBeginning(
    arena: Allocator,
    whole_max: usize,
    prefix: []const u8,
    beginning: []const u8,
) Allocator.Error!Span {
    const values = try valuesBehind(arena, prefix);
    // The mark of the value takes one byte.
    const length_max = whole_max - 1;
    // Another byte stands for a zero in a key.
    const length = std.mem.findScalar(u8, beginning, 0) orelse beginning.len;
    const start = beginning[0..@min(length, length_max)];
    return .ofPrefix(arena, try std.mem.concat(arena, u8, &.{ values, start }));
}

/// What the keys behind `prefix` begin with that have a value next, and not a NULL.
fn valuesBehind(arena: Allocator, prefix: []const u8) Allocator.Error![]const u8 {
    return std.mem.concat(arena, u8, &.{ prefix, &.{value_key.value_mark} });
}

/// The first key behind all that begin with `prefix`. Null if there can be none.
fn behind(arena: Allocator, prefix: []const u8) Allocator.Error!?[]const u8 {
    const kept = std.mem.trimEnd(u8, prefix, "\xff");
    if (kept.len == 0) return null;
    const key = try arena.dupe(u8, kept);
    key[key.len - 1] += 1;
    return key;
}

/// Sorts spans and joins those that have common entries. Returns the ones that are left.
pub fn joinSpans(spans: []Span) []Span {
    std.mem.sort(Span, spans, {}, Span.isBefore);
    var count: usize = 0;
    for (spans) |span| {
        if (span.isEmpty()) continue;
        if (count > 0) {
            const last = &spans[count - 1];
            const last_high = last.high orelse break;
            if (std.mem.order(u8, span.low, last_high) != .gt) {
                const high = span.high orelse {
                    last.high = null;
                    break;
                };
                if (std.mem.order(u8, high, last_high) == .gt) last.high = high;
                continue;
            }
        }
        spans[count] = span;
        count += 1;
    }
    return spans[0..count];
}

pub fn dupeSpans(arena: Allocator, spans: []const Span) Allocator.Error![]const Span {
    const result = try arena.alloc(Span, spans.len);
    for (result, spans) |*to, from| to.* = .{
        .low = try arena.dupe(u8, from.low),
        .high = if (from.high) |high| try arena.dupe(u8, high) else null,
    };
    return result;
}

/// The spans in which an index has an entry. They have the order of their keys and nothing in
/// common. It takes a look at the index for each of them and for each gap between them.
pub fn withEntries(gpa: Allocator, pages: *Pages, root_page_id: u32, spans: []Span) ![]Span {
    var tree = btree.BTree.init(pages, root_page_id);
    var count: usize = 0;
    var i: usize = 0;
    while (i < spans.len) {
        const span = spans[i];
        var cursor: btree.Cursor = .init(gpa, &tree);
        defer cursor.deinit();
        try cursor.seek(span.low);
        const entry = try cursor.next() orelse break; // It is behind all entries.
        defer cursor.freeEntry(entry);
        if (span.has(entry.key)) {
            spans[count] = span;
            count += 1;
            i += 1;
        } else while (i < spans.len) : (i += 1) {
            const high = spans[i].high orelse break;
            if (std.mem.order(u8, high, entry.key) == .gt) break;
        }
    }
    return spans[0..count];
}

/// About how many entries an index has in some spans.
pub fn guessCount(pages: *Pages, root_page_id: u32, spans: []const Span) !f64 {
    const sample_count_max = 16;
    var tree = btree.BTree.init(pages, root_page_id);
    const sample_count = @min(spans.len, sample_count_max);
    var sum: f64 = 0;
    for (0..sample_count) |i| {
        const span = spans[i * spans.len / sample_count];
        const low = try tree.placeOf(span.low);
        const end = if (span.high) |high| (try tree.placeOf(high)).fraction else 1;
        sum += @max(0, end - low.fraction) * low.entry_count;
    }
    if (sample_count == 0) return 0;
    const share = @as(f64, @floatFromInt(spans.len)) / @as(f64, @floatFromInt(sample_count));
    return sum * share;
}

pub const Direction = enum { forward, backward };

/// Reads the entries of spans, which have the order of their keys and nothing in common.
pub const SpanReader = struct {
    gpa: Allocator,
    tree: btree.BTree,
    spans: []const Span,
    direction: Direction = .forward,
    /// How many of the spans have been read.
    span_index: usize = 0,
    /// Points to `tree`, so there is none until the reader has its place.
    cursor: ?btree.Cursor = null,
    /// The last entry, if the cursor does not own it.
    held: ?btree.Cursor.Entry = null,

    pub fn init(
        gpa: Allocator,
        pages: *Pages,
        root_page_id: u32,
        spans: []const Span,
    ) SpanReader {
        return .{ .gpa = gpa, .tree = .init(pages, root_page_id), .spans = spans };
    }

    pub fn deinit(self: *SpanReader) void {
        if (self.cursor) |*cursor| {
            if (self.held) |entry| cursor.freeEntry(entry);
            cursor.deinit();
        }
        self.held = null;
        self.cursor = null;
    }

    /// The key of the next row.
    pub fn next(self: *SpanReader) !?RowKey {
        const entry = try self.nextEntry() orelse return null;
        return rowKeyOf(entry.key);
    }

    /// The next entry. It is valid up to the next call.
    pub fn nextEntry(self: *SpanReader) !?btree.Cursor.LentEntry {
        while (try self.openSpan()) |span| {
            const entry_or_end = switch (self.direction) {
                .forward => try self.cursor.?.read(),
                .backward => try self.readBackward(),
            };
            if (entry_or_end) |entry| if (span.has(entry.key)) {
                if (entry.key.len < row_key_length) return error.InvalidIndexEntry;
                return entry;
            };
            self.deinit();
            self.span_index += 1;
        }
        return null;
    }

    /// Passes over the next entries, `count_max` at most, and returns how many they were. It stops
    /// before one with a key longer than `key_length_max`, and at the end of a span: only
    /// `nextEntry` tells whether there are more.
    pub fn pass(self: *SpanReader, count_max: u64, key_length_max: usize) !u64 {
        const span = try self.openSpan() orelse return 0;
        var count: u64 = 0;
        while (count < count_max) {
            try interrupt.goOn();
            const passable: btree.Cursor.Passable = .{
                .count_max = count_max - count,
                .low = span.low,
                .high = span.high,
                .key_length_max = key_length_max,
            };
            const passed = switch (self.direction) {
                .forward => try self.cursor.?.passForward(&passable),
                .backward => try self.cursor.?.passBackward(&passable),
            };
            if (passed == 0) break;
            count += passed;
        }
        return count;
    }

    /// The span that is read now, with a cursor in it. Null if all have been read.
    fn openSpan(self: *SpanReader) !?Span {
        if (self.span_index == self.spans.len) return null;
        const span = switch (self.direction) {
            .forward => self.spans[self.span_index],
            .backward => self.spans[self.spans.len - 1 - self.span_index],
        };
        if (self.cursor == null) {
            self.cursor = .init(self.gpa, &self.tree);
            try self.start(span);
        }
        return span;
    }

    fn readBackward(self: *SpanReader) !?btree.Cursor.LentEntry {
        if (self.held) |entry| self.cursor.?.freeEntry(entry);
        self.held = null;
        self.held = try self.cursor.?.prev();
        const entry = self.held orelse return null;
        return .{ .key = entry.key, .value = entry.value };
    }

    fn start(self: *SpanReader, span: Span) !void {
        const cursor = &self.cursor.?;
        switch (self.direction) {
            .forward => try cursor.seek(span.low),
            .backward => if (span.high) |high|
                try cursor.seekBefore(high)
            else
                try cursor.seekLast(),
        }
    }
};

/// The key of the row that an entry is for.
pub fn rowKeyOf(key: []const u8) RowKey {
    return key[key.len - row_key_length ..][0..row_key_length].*;
}

/// The keys of all rows that spans have. Each is owned by the caller.
pub fn readRowKeys(
    gpa: Allocator,
    pages: *Pages,
    root_page_id: u32,
    spans: []const Span,
) ![][]u8 {
    var row_keys: std.ArrayList([]u8) = .empty;
    errdefer {
        for (row_keys.items) |row_key| gpa.free(row_key);
        row_keys.deinit(gpa);
    }
    var entries: SpanReader = .init(gpa, pages, root_page_id, spans);
    defer entries.deinit();
    while (try entries.next()) |key| {
        try interrupt.goOn();
        const row_key = try gpa.dupe(u8, &key);
        errdefer gpa.free(row_key);
        try row_keys.append(gpa, row_key);
    }
    return row_keys.toOwnedSlice(gpa);
}

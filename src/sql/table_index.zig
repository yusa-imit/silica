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
const BufferPool = @import("../storage/buffer_pool.zig").BufferPool;
const value_key = @import("value_key.zig");
const Value = @import("executor.zig").Value;

/// Tables number their rows with a u64.
const row_key_length = 8;

/// The part of a key that stands for the values of the first columns of an index with
/// `column_count` columns. Equal values have the same one, and no other key begins with it. A value
/// that is too long for its share is shortened to its beginning and a hash.
pub fn keyOf(
    gpa: Allocator,
    pool: *const BufferPool,
    values: []const Value,
    column_count: usize,
) ![]u8 {
    assert(values.len > 0 and values.len <= column_count);
    const share = keyMax(pool) / column_count;
    // Shorter than a shortened one, so that it cannot be the beginning of it.
    const whole_max = share - Sha256.digest_length;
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

fn keyMax(pool: *const BufferPool) usize {
    return btree.maxKeySize(pool.pager.page_size) - row_key_length;
}

/// How many columns an index can have. Each needs room for a hash and for the beginning of a value.
/// PostgreSQL has the same limit for all but the smallest pages.
pub fn columnCountMax(pool: *const BufferPool) usize {
    return @min(32, keyMax(pool) / (Sha256.digest_length + 8));
}

pub fn insert(
    gpa: Allocator,
    pool: *BufferPool,
    root_page_id: u32,
    key: []const u8,
    row_key: []const u8,
    entry: []const u8,
) !void {
    const whole = try std.mem.concat(gpa, u8, &.{ key, row_key });
    defer gpa.free(whole);
    var tree = btree.BTree.init(pool, root_page_id);
    try tree.insert(whole, entry);
}

/// It is no error if the row has no entry.
pub fn delete(
    gpa: Allocator,
    pool: *BufferPool,
    root_page_id: u32,
    key: []const u8,
    row_key: []const u8,
) !void {
    const whole = try std.mem.concat(gpa, u8, &.{ key, row_key });
    defer gpa.free(whole);
    var tree = btree.BTree.init(pool, root_page_id);
    tree.delete(whole) catch |err| if (err != error.KeyNotFound) return err;
}

/// The keys of the rows whose first values are those of `key`, at most `count_max` of them. Each is
/// owned by the caller.
pub fn findRows(
    gpa: Allocator,
    pool: *BufferPool,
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
    var tree = btree.BTree.init(pool, root_page_id);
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

pub fn findRow(gpa: Allocator, pool: *BufferPool, root_page_id: u32, key: []const u8) !?[]u8 {
    const row_keys = try findRows(gpa, pool, root_page_id, key, 1);
    defer gpa.free(row_keys);
    return if (row_keys.len > 0) row_keys[0] else null;
}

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

/// The part of a key that stands for the values. Equal values have the same one, and no other key
/// begins with it. A value that is too long for a key is shortened to its beginning and a hash.
pub fn keyOf(gpa: Allocator, pool: *const BufferPool, values: []const Value) ![]u8 {
    const key = try value_key.ofRow(gpa, values);
    errdefer gpa.free(key);
    const key_max = btree.maxKeySize(pool.pager.page_size) - row_key_length;
    // Shorter than a shortened one, so that it cannot be the beginning of it.
    const whole_max = key_max - Sha256.digest_length;
    if (key.len <= whole_max) return key;

    const short = try gpa.alloc(u8, key_max);
    @memcpy(short[0..whole_max], key[0..whole_max]);
    Sha256.hash(key, short[whole_max..][0..Sha256.digest_length], .{});
    gpa.free(key);
    return short;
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

/// The keys of the rows that have the values of `key`, at most `count_max` of them. Each is owned
/// by the caller.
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
        const row_key = try gpa.dupe(u8, entry.key[key.len..]);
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

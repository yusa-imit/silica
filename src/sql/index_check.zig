//! For tests: whether the indexes of a table have what is in the table.

const std = @import("std");
const btree = @import("../storage/btree.zig");
const catalog = @import("catalog.zig");
const engine = @import("engine.zig");
const executor = @import("executor.zig");
const gin_index = @import("../storage/gin_index.zig");
const stored_row = @import("stored_row.zig");
const table_index = @import("table_index.zig");

const BTree = btree.BTree;
const Cursor = btree.Cursor;
const Database = engine.Database;
const allocator = std.testing.allocator;

/// Checks that every index of the table has an entry for each stored row and, where the format can
/// be scanned, no other entries. Returns the number of rows.
pub fn expectIndexesMatchTable(db: *Database, table_name: []const u8) !u32 {
    const table = try db.catalog.getTable(table_name);
    defer table.deinit(allocator);

    const row_count = try countEntries(db, table.data_root_page_id);
    for (table.indexes) |index| {
        if (index.hasRowEntries()) {
            try std.testing.expectEqual(row_count, try countEntries(db, index.root_page_id));
        }
        var tree: BTree = .init(db.pages, table.data_root_page_id);
        var cursor: Cursor = .init(allocator, &tree);
        defer cursor.deinit();
        try cursor.seekFirst();
        while (try cursor.next()) |entry| {
            defer allocator.free(entry.key);
            defer allocator.free(entry.value);
            const values = try executor.deserializeRow(
                allocator,
                stored_row.split(entry.value).values,
            );
            defer {
                for (values) |value| value.free(allocator);
                allocator.free(values);
            }
            try expectIndexPointsAt(db, index, values, entry.key);
        }
    }
    return row_count;
}

pub fn countEntries(db: *Database, root_page_id: u32) !u32 {
    var tree: BTree = .init(db.pages, root_page_id);
    var cursor: Cursor = .init(allocator, &tree);
    defer cursor.deinit();
    try cursor.seekFirst();
    var count: u32 = 0;
    while (try cursor.next()) |entry| : (count += 1) {
        allocator.free(entry.key);
        allocator.free(entry.value);
    }
    return count;
}

/// Looks `values` up in the index and checks that an entry leads to `row_key`.
pub fn expectIndexPointsAt(
    db: *Database,
    index: catalog.IndexInfo,
    values: []const executor.Value,
    row_key: []const u8,
) !void {
    if (index.gin_opclass != .none) {
        if (values[index.column_index] == .null_value) return; // It has no elements.
        const query = try executor.serializeValueBytes(allocator, values[index.column_index]);
        defer allocator.free(query);
        var gin = try gin_index.GIN.init(
            allocator,
            db.pages,
            index.root_page_id,
            engine.ginOpClassImpl(index.gin_opclass),
        );
        const found = try gin.search(query, 0);
        defer allocator.free(found);
        const wanted = std.mem.readInt(u64, row_key[0..8], .big);
        for (found) |row| if (row.toU64() == wanted) return;
        return error.TestIndexEntryMissing;
    }

    const key = try db.indexKey(index, values);
    defer allocator.free(key);
    const rows = try table_index.findRows(
        allocator,
        db.pages,
        index.root_page_id,
        key,
        std.math.maxInt(usize),
    );
    defer {
        for (rows) |row| allocator.free(row);
        allocator.free(rows);
    }
    for (rows) |row| if (std.mem.eql(u8, row, row_key)) return;
    return error.TestIndexEntryMissing;
}

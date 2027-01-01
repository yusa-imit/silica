//! For tests: whether the indexes of a table have what is in the table.

const std = @import("std");
const btree = @import("../storage/btree.zig");
const catalog = @import("catalog.zig");
const engine = @import("engine.zig");
const executor = @import("executor.zig");
const gin_index = @import("../storage/gin_index.zig");
const index_rule = @import("index_rule.zig");
const list_entries = @import("list_entries.zig");
const stored_row = @import("stored_row.zig");
const graph_entries = @import("graph_entries.zig");
const range_entries = @import("range_entries.zig");
const table_index = @import("table_index.zig");

const BTree = btree.BTree;
const Cursor = btree.Cursor;
const Database = engine.Database;
const allocator = std.testing.allocator;

/// Checks that every index of the table has an entry for each stored row and, where the format can
/// be scanned, no other entries. Returns the number of rows.
pub fn expectIndexesMatchTable(db: *Database, table_name: []const u8) !u32 {
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    const table = try db.catalog.getTable(table_name);
    defer table.deinit(allocator);

    const row_count = try countEntries(db, table.data_root_page_id);
    for (table.indexes) |*index| {
        var entry_count: u32 = 0;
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
            const gpa = arena.allocator();
            const indexed = try index_rule.valuesOf(db, gpa, &table, index, values) orelse continue;
            if (index.entries() == .ranges) {
                const keys = try range_entries.keysFor(db, gpa, &table, index, indexed);
                for (keys) |key| try expectEntry(db, index, key, entry.key);
                entry_count += @intCast(keys.len);
                continue;
            }
            if (index.entries() == .graph) {
                try std.testing.expect(
                    try graph_entries.hasRow(db, gpa, index, indexed, entry.key),
                );
                entry_count += @intFromBool(indexed[0] != .null_value);
                continue;
            }
            entry_count += 1;
            try expectIndexPointsAt(db, &table, index, indexed, entry.key);
        }
        if (index.entries() == .graph) {
            // The index does not have a vector of zeros if it looks at directions.
            try std.testing.expect(entry_count >= try graph_entries.countRows(db, index));
        } else if (index.entries() != .lists) {
            try std.testing.expectEqual(entry_count, try countEntries(db, index.root_page_id));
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

/// Looks the values of all columns of an index up in it and checks that an entry leads to
/// `row_key`.
pub fn expectIndexPointsAt(
    db: *Database,
    table: *const catalog.TableInfo,
    index: *const catalog.IndexInfo,
    values: []const executor.Value,
    row_key: []const u8,
) !void {
    if (index.entries() == .lists) {
        var arena: std.heap.ArenaAllocator = .init(allocator);
        defer arena.deinit();
        const elements =
            try list_entries.elementsOf(db, arena.allocator(), table, index, values);
        const wanted = try gin_index.Wanted.allOf(arena.allocator(), elements) orelse return;
        const search: gin_index.Search =
            .{ .index = .{ .root_page_id = index.root_page_id, .wanted = wanted } };
        const found = try gin_index.findRows(allocator, db.pages, search);
        defer allocator.free(found);
        for (found) |*row| if (std.mem.eql(u8, row, row_key)) return;
        return error.TestIndexEntryMissing;
    }

    const key = try db.indexKey(values);
    defer allocator.free(key);
    try expectEntry(db, index, key, row_key);
}

fn expectEntry(
    db: *Database,
    index: *const catalog.IndexInfo,
    key: []const u8,
    row_key: []const u8,
) !void {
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

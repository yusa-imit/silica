//! Fills a new index with the entries of all rows of its table. They go into it in the order of
//! their keys, see `EntryBatch`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const log = std.log.scoped(.engine);

const BTree = @import("../storage/btree.zig").BTree;
const catalog = @import("catalog.zig");
const IndexInfo = catalog.IndexInfo;
const TableInfo = catalog.TableInfo;
const Cursor = @import("../storage/btree.zig").Cursor;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const EntryBatch = @import("../storage/entry_batch.zig").EntryBatch;
const executor = @import("executor.zig");
const Value = executor.Value;
const gin_index = @import("../storage/gin_index.zig");
const graph_entries = @import("graph_entries.zig");
const index_rule = @import("index_rule.zig");
const interrupt = @import("interrupt.zig");
const StoredRow = engine.StoredRow;
const list_entries = @import("list_entries.zig");
const range_entries = @import("range_entries.zig");
const table_index = @import("table_index.zig");

/// What to do with rows that have the same value in a unique index. v1.0.x let some in: it took
/// 1.5 and 1.50 for different values, and its UPDATE did not look at all.
pub const Duplicates = enum { refuse_duplicates, keep_duplicates };

/// Add an entry to `index`, which has none, for every row of the table that belongs there.
pub fn fill(
    db: *Database,
    table: *const TableInfo,
    index: *const IndexInfo,
    duplicates: Duplicates,
) EngineError!void {
    // An entry says where its key is with 32 bits.
    const kilobytes_max: i64 = 2 << 20;
    const kilobytes = @min(db.config.kilobytes("maintenance_work_mem"), kilobytes_max);
    const size_max: usize = @as(usize, @intCast(kilobytes)) * 1024;
    var builder: Builder = .{
        .db = db,
        .table = table,
        .index = index,
        .duplicates = duplicates,
        .batch = .init(db.allocator, size_max),
    };
    defer builder.batch.deinit();
    if (index.entries() == .graph) {
        builder.graph = graph_entries.Filler.open(db, index, size_max) catch |err|
            return Database.rowWriteError(err);
    }
    defer if (builder.graph) |*graph| graph.close();
    var tree: BTree = .init(db.pages, table.data_root_page_id);
    var cursor: Cursor = .init(db.allocator, &tree);
    defer cursor.deinit();
    cursor.seekFirst() catch return EngineError.StorageError;

    const has_functions = index.expressions.len > 0 or index.condition.len > 0;
    const outer = if (has_functions) try db.enterOwner(table.name) else null;
    defer if (outer) |own| db.leaveCall(own);
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    while (cursor.next() catch return EngineError.StorageError) |entry| {
        defer {
            db.allocator.free(entry.key);
            db.allocator.free(entry.value);
        }
        defer _ = arena.reset(.retain_capacity);
        try interrupt.goOn();

        const gpa = arena.allocator();
        const row = Database.readRow(gpa, table, entry.value) catch return EngineError.StorageError;
        const values = try index_rule.valuesOf(db, gpa, table, index, row.values) orelse continue;
        builder.add(gpa, values, &row, entry.key) catch |err| return Database.rowWriteError(err);
        if (builder.batch.isFull()) try builder.write();
    }
    if (builder.graph) |*graph| graph.finish() catch |err| return Database.rowWriteError(err);
    try builder.write();
    if (builder.duplicate_count == 0) return;
    const text = "table {s}: {d} rows have the same values in the unique columns ({f}) as another";
    log.warn(text, .{ table.name, builder.duplicate_count, table.indexColumns(index) });
}

const Builder = struct {
    db: *Database,
    table: *const TableInfo,
    index: *const IndexInfo,
    duplicates: Duplicates,
    batch: EntryBatch,
    /// Of an HNSW index, which has nothing in `batch`.
    graph: ?graph_entries.Filler = null,
    /// Whether the index has the entries of a batch before.
    has_entries: bool = false,
    duplicate_count: usize = 0,

    /// `values` are those of the columns of the index, see `index_rule.valuesOf`.
    fn add(
        self: *Builder,
        gpa: Allocator,
        values: []const Value,
        row: *const StoredRow,
        row_key: []const u8,
    ) !void {
        const db = self.db;
        if (self.graph) |*graph| return graph.add(gpa, values, row_key);
        if (self.index.entries() == .ranges) {
            const keys = try range_entries.keysFor(db, gpa, self.table, self.index, values);
            for (keys) |key| try self.batch.add(.{ key, row_key }, "", false);
            return;
        }
        if (!self.index.hasRowEntries()) {
            const elements = try list_entries.elementsOf(db, gpa, self.table, self.index, values);
            return gin_index.collect(elements, row_key[0..8], &self.batch);
        }
        const key = try table_index.keyOf(gpa, db.pages, values, values.len);
        const covered = if (self.index.isCovering())
            try db.encodeCoveringEntry(self.table, self.index, row.values, row_key, row.header)
        else
            "";
        defer if (self.index.isCovering()) db.allocator.free(covered);
        try self.batch.add(.{ key, row_key }, covered, self.index.isFree(values));
    }

    /// Put the entries that are there so far into the index.
    fn write(self: *Builder) EngineError!void {
        const is_list = self.index.entries() == .lists;
        const allows_one = self.index.allowsOne();
        var tree: BTree = .init(self.db.pages, self.index.root_page_id);
        var previous: ?[]const u8 = null;
        for (self.batch.sorted()) |*entry| {
            try interrupt.goOn();
            const key = self.batch.keyOf(entry);
            defer previous = key;
            if (is_list) {
                // A row can have an element more than once.
                if (previous) |other| if (std.mem.eql(u8, key, other)) continue;
            } else if (allows_one and !entry.note) {
                const is_there = self.hasValues(previous, key) catch |err|
                    return Database.rowWriteError(err);
                if (is_there) try self.noteDuplicate(key);
            }
            tree.insert(key, self.batch.valueOf(entry)) catch |err|
                return Database.rowWriteError(err);
        }
        self.has_entries = true;
        self.batch.clear();
    }

    /// Whether another row has the values of a key.
    fn hasValues(self: *Builder, previous: ?[]const u8, key: []const u8) !bool {
        const values = valuesIn(key);
        if (previous) |other| if (std.mem.eql(u8, values, valuesIn(other))) return true;
        if (!self.has_entries) return false;
        const db = self.db;
        const root_page_id = self.index.root_page_id;
        const found = try table_index.findRow(db.allocator, db.pages, root_page_id, values) orelse
            return false;
        db.allocator.free(found);
        return true;
    }

    /// The key without that of the row.
    fn valuesIn(key: []const u8) []const u8 {
        return key[0 .. key.len - @sizeOf(table_index.RowKey)];
    }

    fn noteDuplicate(self: *Builder, key: []const u8) EngineError!void {
        self.duplicate_count += 1;
        if (self.duplicates == .keep_duplicates) return;
        // The key does not say what the values were.
        const db = self.db;
        var arena: std.heap.ArenaAllocator = .init(db.allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        var tree: BTree = .init(db.pages, self.table.data_root_page_id);
        const row_key = key[valuesIn(key).len..];
        const found = tree.get(gpa, row_key) catch |err| return Database.rowWriteError(err);
        const data = found orelse return EngineError.StorageError;
        const row = Database.readRow(gpa, self.table, data) catch return EngineError.StorageError;
        const values = try index_rule.valuesOf(db, gpa, self.table, self.index, row.values);
        return db.duplicateKey(self.table, self.index, values.?, .making_index);
    }
};

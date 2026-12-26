//! Files of Silica 1. They had pages and a log of another format, so `Database.open` builds a new
//! file of what is in them and puts it in the place of the old one. The old file stays beside it as
//! `<database>-v1`.
//!
//! The new file has its final name only when it is complete and on the disk. Until then, the old
//! one is where it was, and the next `open` begins again.

const std = @import("std");
const builtin = @import("builtin");
const ast = @import("ast.zig");
const btree = @import("../storage/btree.zig");
const buffer_pool = @import("../storage/buffer_pool.zig");
const cast = @import("cast.zig");
const catalog_mod = @import("catalog.zig");
const engine = @import("engine.zig");
const executor = @import("executor.zig");
const mvcc = @import("../tx/mvcc.zig");
const page_mod = @import("../storage/page.zig");
const pages_mod = @import("../storage/pages.zig");
const storage_mod = @import("../storage/storage.zig");
const stored_row = @import("stored_row.zig");
const table_index = @import("table_index.zig");
const wal_mod = @import("../tx/wal.zig");

const Allocator = std.mem.Allocator;
const BTree = btree.BTree;
const Catalog = catalog_mod.Catalog;
const Cursor = btree.Cursor;
const Database = engine.Database;
const Io = std.Io;
const Pages = pages_mod.Pages;
const TableInfo = catalog_mod.TableInfo;
const Value = executor.Value;
const assert = std.debug.assert;
const log = std.log.scoped(.upgrade);

/// A transaction writes so many rows at most, so that a big table fits into memory.
const rows_max = 10_000;

/// The transaction that the rows of the old file seem to be from. Real ones have higher IDs.
const old_header: stored_row.RowHeader = .{ .transaction = 1, .command = 0 };

/// Sees what every transaction of the old file has done.
const after_all: mvcc.Snapshot = .{
    .xmin = std.math.maxInt(u32),
    .xmax = std.math.maxInt(u32),
    .active_xids = &.{},
    .allocator = null,
};

/// Whether there is a file of Silica 1 at `path`.
pub fn isOldFile(io: Io, path: []const u8) !bool {
    if (std.mem.eql(u8, path, ":memory:")) return false;
    const file = Io.Dir.cwd().openFile(io, path, .{}) catch |err| {
        return if (err == error.FileNotFound) false else err;
    };
    defer file.close(io);
    var magic: [page_mod.MAGIC.len]u8 = undefined;
    const length = try file.readPositionalAll(io, &magic, 0);
    return length == magic.len and std.mem.eql(u8, &magic, &page_mod.MAGIC);
}

pub fn run(io: Io, gpa: Allocator, name: []const u8, options: engine.OpenOptions) !void {
    const path = try storage_mod.realPath(io, gpa, name);
    defer gpa.free(path);
    const new_path = try std.fmt.allocPrint(gpa, "{s}-upgrade", .{path});
    defer gpa.free(new_path);
    const kept_path = try std.fmt.allocPrint(gpa, "{s}-v1", .{path});
    defer gpa.free(kept_path);

    var old: OldFile = undefined;
    try old.open(io, gpa, path, options.cache_size);
    defer old.close();
    // Nobody else is at it, because the old file is locked.
    try deleteUnfinished(io, new_path);
    errdefer deleteUnfinished(io, new_path) catch {};
    {
        var db = try Database.openCurrent(io, gpa, new_path, .{
            .page_size = old.pager.page_size,
            .cache_size = options.cache_size,
        });
        defer db.close();
        try old.copyTo(&db);
    }
    try keepOldFile(io, path, kept_path, new_path);
    const cwd = Io.Dir.cwd();
    try cwd.rename(new_path, cwd, path, io);
    try wal_mod.syncDirectoryOf(io, path);
    log.info("{s} has the new file format now. The old file is {s}", .{ path, kept_path });
}

/// What a run before this one has left that did not get to its end.
fn deleteUnfinished(io: Io, new_path: []const u8) !void {
    const cwd = Io.Dir.cwd();
    var buffer: [Io.Dir.max_path_bytes]u8 = undefined;
    try cwd.deleteTree(io, try std.fmt.bufPrint(&buffer, "{s}-wal", .{new_path}));
    for ([_][]const u8{ "", "-copy" }) |suffix| {
        const path = try std.fmt.bufPrint(&buffer, "{s}{s}", .{ new_path, suffix });
        cwd.deleteFile(io, path) catch |err| if (err != error.FileNotFound) return err;
    }
}

/// Gives the old file a second name, so that it is still there when the new one takes the first.
fn keepOldFile(io: Io, path: []const u8, kept_path: []const u8, new_path: []const u8) !void {
    const cwd = Io.Dir.cwd();
    if (cwd.statFile(io, kept_path, .{})) |kept| {
        // From a run that was stopped just before its end, or a file that must not be lost.
        const old = try cwd.statFile(io, path, .{});
        if (old.inode == kept.inode or try haveSameContents(io, path, kept_path)) return;
        log.warn("{s} is in the way: the file before the upgrade gets this name", .{kept_path});
        return error.PathAlreadyExists;
    } else |err| if (err != error.FileNotFound) return err;

    cwd.hardLink(path, cwd, kept_path, io, .{}) catch |err| {
        // Not every file system has links. The copy gets its name when it is complete.
        log.debug("no link to {s}: {t}", .{ path, err });
        var buffer: [Io.Dir.max_path_bytes]u8 = undefined;
        const copy_path = try std.fmt.bufPrint(&buffer, "{s}-copy", .{new_path});
        errdefer cwd.deleteFile(io, copy_path) catch {};
        try copyFile(io, path, copy_path);
        try cwd.rename(copy_path, cwd, kept_path, io);
    };
}

fn copyFile(io: Io, from: []const u8, to: []const u8) !void {
    const cwd = Io.Dir.cwd();
    const source = try cwd.openFile(io, from, .{});
    defer source.close(io);
    const target = try cwd.createFile(io, to, .{});
    defer target.close(io);
    var buffer: [16 * 1024]u8 = undefined;
    var offset: u64 = 0;
    while (true) {
        const length = try source.readPositionalAll(io, &buffer, offset);
        if (length == 0) break;
        try target.writePositionalAll(io, buffer[0..length], offset);
        offset += length;
    }
    try target.sync(io);
}

fn haveSameContents(io: Io, path_a: []const u8, path_b: []const u8) !bool {
    const cwd = Io.Dir.cwd();
    const a = try cwd.openFile(io, path_a, .{});
    defer a.close(io);
    const b = try cwd.openFile(io, path_b, .{});
    defer b.close(io);
    var buffer_a: [16 * 1024]u8 = undefined;
    var buffer_b: [16 * 1024]u8 = undefined;
    var offset: u64 = 0;
    while (true) {
        const length = try a.readPositionalAll(io, &buffer_a, offset);
        const length_b = try b.readPositionalAll(io, &buffer_b, offset);
        if (!std.mem.eql(u8, buffer_a[0..length], buffer_b[0..length_b])) return false;
        if (length == 0) return true;
        offset += length;
    }
}

const OldFile = struct {
    io: Io,
    gpa: Allocator,
    pager: page_mod.Pager,
    pool: buffer_pool.BufferPool,
    pages: Pages,
    catalog: Catalog,

    /// In place, because its parts point to each other.
    fn open(
        self: *OldFile,
        io: Io,
        gpa: Allocator,
        path: []const u8,
        cache_pages: u32,
    ) !void {
        self.io = io;
        self.gpa = gpa;
        self.pager = try .init(io, gpa, path, .{ .is_exclusive = true });
        errdefer self.pager.deinit();
        {
            // A process that was killed left commits in the log.
            var wal: wal_mod.Wal = try .init(io, gpa, path, self.pager.page_size);
            defer wal.deinit();
            try wal.checkpoint(&self.pager);
            try wal.deleteFile();
        }
        self.pool = try .init(gpa, &self.pager, cache_pages);
        errdefer self.pool.deinit();
        self.pages = .ofOldFile(&self.pool);
        self.catalog = .open(gpa, &self.pages);
    }

    fn close(self: *OldFile) void {
        self.pages.deinit();
        self.pool.deinit();
        self.pager.deinit();
    }

    fn copyTo(self: *OldFile, db: *Database) !void {
        const failure_count = self.pages.failure_count;
        var arena: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena.deinit();
        try db.beginWriting();
        errdefer db.finishTransaction();
        try self.copySchema(db);

        const names = try db.catalog.listTables(arena.allocator());
        for (names) |name| try self.copyTable(db, name);
        const has_old_indexes = self.pager.format_version < page_mod.FORMAT_VERSION;
        for (names) |name| {
            const table = try db.catalog.getTable(name);
            defer table.deinit(db.allocator);
            for (table.indexes) |index| try db.replaceIndex(&table, index, .keep_duplicates);
            if (has_old_indexes) {
                try addMissingIndexes(db, &table);
                try refuseNullInPrimaryKey(db, name);
            }
            try commitAndBegin(db);
        }
        if (!self.pager.has_typed_values) for (names) |name| try convertValues(db, name);
        if (self.pages.failure_count != failure_count) return error.StorageError;
        try db.commitTransaction();
    }

    /// All entries of the schema, as they are. Tables still have the roots of the old file.
    ///
    /// In v1.0.x, a full schema page was split under a root on another page, but the next `open`
    /// took the first page for the root again and saw only the objects on it. The rest is still
    /// linked from it, as the next leaves, so a cursor from the first page finds everything.
    fn copySchema(self: *OldFile, db: *Database) !void {
        var cursor: Cursor = .init(self.gpa, &self.catalog.tree);
        defer cursor.deinit();
        try cursor.seekFirst();
        while (try cursor.next()) |entry| {
            defer self.gpa.free(entry.key);
            defer self.gpa.free(entry.value);
            db.catalog.tree.insert(entry.key, entry.value) catch |err| {
                // Created again after it was lost: the leaves begin with what was written last.
                if (err != error.DuplicateKey) return err;
            };
        }
    }

    /// The rows, with empty indexes.
    fn copyTable(self: *OldFile, db: *Database, name: []const u8) !void {
        const old_table = try db.catalog.getTable(name);
        defer old_table.deinit(db.allocator);
        const indexes = try self.gpa.dupe(catalog_mod.IndexInfo, old_table.indexes);
        defer self.gpa.free(indexes);
        for (indexes) |*index| index.* = try db.emptyIndex(index.*);
        var table = old_table;
        table.indexes = indexes;
        table.data_root_page_id = try BTree.create(db.pages);
        try db.catalog.storeTable(&table); // The trees of `old_table` are in the old file.

        var old_tree: BTree = .init(&self.pages, old_table.data_root_page_id);
        var tree: BTree = .init(db.pages, table.data_root_page_id);
        var cursor: Cursor = .init(self.gpa, &old_tree);
        defer cursor.deinit();
        try cursor.seekFirst();
        var row_count: usize = 0;
        while (try cursor.next()) |entry| {
            defer self.gpa.free(entry.key);
            defer self.gpa.free(entry.value);
            if (!isVisible(self.io, entry.value)) continue;
            const values = stored_row.split(entry.value).values;
            const data = try stored_row.join(self.gpa, old_header, values);
            defer self.gpa.free(data);
            try tree.insert(entry.key, data);
            row_count += 1;
            if (row_count % rows_max == 0) try commitAndBegin(db);
        }
        try commitAndBegin(db);
    }

    /// Whether a SELECT would have found the row. Whatever is in the file has ended, but a
    /// `ROLLBACK` that failed could leave a row that was deleted.
    fn isVisible(io: Io, data: []const u8) bool {
        if (!mvcc.isVersionedRow(data)) return true;
        const header: mvcc.TupleHeader = .deserialize(data[1..][0..mvcc.TUPLE_HEADER_SIZE]);
        return mvcc.isTupleVisibleWithTm(io, header, after_all, mvcc.INVALID_XID, 0, null);
    }
};

fn commitAndBegin(db: *Database) !void {
    try db.commitTransaction();
    try db.beginWriting();
}

/// v1.0.x made no index for UNIQUE after a column, and none for a key of several columns, so
/// that nothing kept these constraints.
fn addMissingIndexes(db: *Database, table: *const TableInfo) !void {
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const wanted = try catalog_mod.constraintIndexes(
        arena.allocator(),
        table.columns,
        table.table_constraints,
    );
    var indexes: std.ArrayList(catalog_mod.IndexInfo) = .empty;
    for (wanted) |index| {
        if (index.columnCount() > table_index.columnCountMax(db.pages)) {
            log.warn("table {s}: too many columns to keep ({f}) unique", .{
                table.name, table.indexColumns(&index),
            });
            continue;
        }
        const is_there = for (table.indexes) |old| {
            if (haveSameColumns(&old, &index) and Database.isUniqueIndex(table, old)) break true;
        } else false;
        if (is_there) continue;
        const missing = try db.emptyIndex(index);
        try db.fillIndex(table, missing, .keep_duplicates);
        try indexes.append(arena.allocator(), missing);
    }
    for (indexes.items) |index| {
        const stored = try db.catalog.getTable(table.name);
        defer stored.deinit(db.allocator);
        try db.addIndexToTable(&stored, index);
    }
}

/// v1.0.x let NULL into a PRIMARY KEY of several columns.
fn refuseNullInPrimaryKey(db: *Database, table_name: []const u8) !void {
    const table = try db.catalog.getTable(table_name);
    defer table.deinit(db.allocator);
    const columns = try db.allocator.dupe(catalog_mod.ColumnInfo, table.columns);
    defer db.allocator.free(columns);
    for (table.table_constraints) |constraint| {
        if (constraint != .primary_key) continue;
        for (constraint.primary_key) |name| {
            const place = table.columnIndex(name) orelse return error.InvalidSchemaData;
            columns[place].flags.not_null = true;
            db.checkNoNull(&table, place) catch |err| switch (err) {
                error.ConstraintViolation => log.warn(
                    "table {s}: rows have NULL in {s}, which is in the PRIMARY KEY",
                    .{ table.name, name },
                ),
                else => return err,
            };
        }
    }
    var altered = table;
    altered.columns = columns;
    try db.catalog.replaceTable(&altered);
}

fn haveSameColumns(a: *const catalog_mod.IndexInfo, b: *const catalog_mod.IndexInfo) bool {
    if (a.columnCount() != b.columnCount()) return false;
    for (0..a.columnCount()) |i| if (!b.hasColumn(a.columnAt(i))) return false;
    return true;
}

/// Give the values of a table the types of its columns.
///
/// v1.0.x stored what a statement gave: the text '2024-01-31' in a DATE column, 5 in a REAL column
/// and '12' in an INTEGER column. A comparison or an index lookup would not find them now. A
/// value stays as it is if it would lose something, such as 1.6 or 'abc' in an INTEGER column.
fn convertValues(db: *Database, name: []const u8) !void {
    const table = try db.catalog.getTable(name);
    defer table.deinit(db.allocator);
    for (table.columns) |column| {
        if (!column.flags.has_default or column.default_expr.len > 0) continue;
        log.warn("table {s}: the DEFAULT of column {s} is lost, new rows have NULL. " ++
            "ALTER TABLE ... ALTER COLUMN ... SET DEFAULT gives it a new one", .{
            name,
            column.name,
        });
    }

    var converted_count: usize = 0;
    var left_count: usize = 0;
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    var next_key: std.ArrayList(u8) = .empty;
    defer next_key.deinit(db.allocator);
    while (true) {
        _ = arena.reset(.retain_capacity);
        const gpa = arena.allocator();
        try db.advanceStatement();
        const updates = try collectConversions(db, gpa, &table, next_key.items);
        for (updates.items) |update| {
            const is_unique = try convertRow(db, &table, update);
            if (!is_unique) {
                // There is another row with the converted value. Convert the other columns.
                left_count += 1;
                const rest = try withoutUniqueColumns(gpa, &table, update);
                if (!try convertRow(db, &table, rest)) continue;
            }
            converted_count += 1;
        }
        left_count += updates.left;
        next_key.clearRetainingCapacity();
        if (updates.next_key) |key| try next_key.appendSlice(db.allocator, key);
        try commitAndBegin(db);
        if (updates.next_key == null) break;
    }
    if (converted_count > 0) {
        log.info("table {s}: {d} rows have the types of their columns now", .{
            name,
            converted_count,
        });
    }
    if (left_count > 0) {
        log.warn("table {s}: {d} values do not fit the type of their column. " ++
            "typeof(column) finds them", .{ name, left_count });
    }
}

/// False if a unique index has another row with a value of this one. Then nothing is changed.
fn convertRow(
    db: *Database,
    table: *const TableInfo,
    update: Database.RowUpdate,
) !bool {
    const number = try db.newSavepoint();
    try db.updateRow(table, update);
    db.indexUpdatedRow(table, update) catch |err| {
        if (err != error.UniqueConstraintViolation) return err;
        try db.takeBackTo(number);
        db.pages.releaseSavepoint(number);
        return false;
    };
    db.pages.releaseSavepoint(number);
    return true;
}

fn withoutUniqueColumns(
    gpa: Allocator,
    table: *const TableInfo,
    update: Database.RowUpdate,
) !Database.RowUpdate {
    const new_values = try gpa.dupe(Value, update.new_values);
    for (table.indexes) |index| {
        if (!Database.isUniqueIndex(table, index)) continue;
        for (0..index.columnCount()) |i| {
            new_values[index.columnAt(i)] = update.old_values[index.columnAt(i)];
        }
    }
    var rest = update;
    rest.new_values = new_values;
    rest.new_data = try stored_row.write(gpa, update.new_header, new_values);
    return rest;
}

const Conversions = struct {
    items: []const Database.RowUpdate,
    /// How many values cannot be converted.
    left: usize,
    /// Where the next transaction goes on. Null at the end of the table.
    next_key: ?[]const u8,
};

fn collectConversions(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    first_key: []const u8,
) !Conversions {
    var updates: std.ArrayList(Database.RowUpdate) = .empty;
    var left: usize = 0;
    var scan: Database.RowScan = undefined;
    try scan.init(db, table);
    defer scan.deinit();
    if (first_key.len > 0) try scan.cursor.seek(first_key);
    while (try scan.next()) |stored| {
        if (updates.items.len == rows_max) {
            const key = try gpa.dupe(u8, stored.key);
            return .{ .items = updates.items, .left = left, .next_key = key };
        }
        if (haveTypesOf(stored.values, table.columns)) continue;

        const old_values = try gpa.alloc(Value, stored.values.len);
        for (old_values, stored.values) |*to, from| to.* = try from.dupe(gpa);
        const new_values = try gpa.dupe(Value, old_values);
        const left_before = left;
        var converted_count: usize = 0;
        for (table.columns, new_values) |*column, *value| {
            if (cast.isOfType(value.*, column.column_type)) continue;
            if (try cast.withoutLoss(gpa, value.*, .ofColumn(column))) |converted| {
                value.* = converted;
                converted_count += 1;
            } else left += 1;
        }
        if (converted_count == 0) {
            assert(left > left_before);
            continue;
        }
        const header = try db.newRowHeader();
        try updates.append(gpa, .{
            .key = try gpa.dupe(u8, stored.key),
            .old_data = try gpa.dupe(u8, stored.data),
            .old_values = old_values,
            .new_data = try stored_row.write(gpa, header, new_values),
            .new_values = new_values,
            .new_header = header,
        });
    }
    return .{ .items = updates.items, .left = left, .next_key = null };
}

fn haveTypesOf(values: []const Value, columns: []const catalog_mod.ColumnInfo) bool {
    for (values, columns) |value, column| {
        if (!cast.isOfType(value, column.column_type)) return false;
    }
    return true;
}

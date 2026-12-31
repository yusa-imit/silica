//! Finds indexes that have all that a query reads of a table, so that it can do without the table.

const std = @import("std");
const Allocator = std.mem.Allocator;

const BTree = @import("../storage/btree.zig").BTree;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const index_row = @import("index_row.zig");
const IndexInfo = @import("catalog.zig").IndexInfo;
const planner = @import("planner.zig");
const Scan = planner.PlanNode.Scan;
const Source = index_row.Source;
const TableInfo = @import("catalog.zig").TableInfo;

/// As `Database.index_cost`, for an index with a `Source`. Its entries are shorter than the rows.
pub const cost = 0.5;

/// Where the entries of `index` have all columns that a query reads. Null if they do not, or if
/// something else than the columns matters. `arena` owns the result, which borrows from `table`.
pub fn sourceOf(
    db: *Database,
    arena: Allocator,
    scan: Scan,
    table: *const TableInfo,
    index: *const IndexInfo,
    ops: *const engine.OperatorChain,
) EngineError!?Source {
    const has_policies = try db.hasPolicies(scan); // They can read other columns too.
    const names = if (has_policies) null else ops.needed;
    const needed = if (names) |own| try own.ofTable(arena, table, scan.name()) else null;
    return sourceOfColumns(db, arena, scan, table, index, ops, needed);
}

/// As `sourceOf`. `needed` says for each column of the table whether the query can read it, and is
/// null if it can read all.
pub fn sourceOfColumns(
    db: *Database,
    arena: Allocator,
    scan: Scan,
    table: *const TableInfo,
    index: *const IndexInfo,
    ops: *const engine.OperatorChain,
    needed: ?[]const bool,
) EngineError!?Source {
    if (scan.command != null or scan.shows_hidden or ops.locking_clauses.len > 0) return null;
    const columns = needed orelse all: {
        const all = try arena.alloc(bool, table.columns.len);
        @memset(all, true);
        break :all all;
    };
    const source = try Source.of(arena, db.pages, table, index, columns) orelse return null;
    return if (source.isFor(db.rowReader())) source else null;
}

pub const Whole = struct { index: *const IndexInfo, source: Source };

/// The index to read in the place of all rows of a table: the smallest that has what the query
/// reads. Null if none is much smaller than the table. `arena` owns the result.
pub fn find(
    db: *Database,
    arena: Allocator,
    scan: Scan,
    table: *const TableInfo,
    ops: *const engine.OperatorChain,
) EngineError!?Whole {
    // The rows of an index come in another order, which is not worth it for a few pages.
    const page_count_min = 16;
    if (table.indexes.len == 0 or scan.tablesample != null) return null;
    const table_count = try pageCount(db, table.data_root_page_id);
    if (table_count < page_count_min) return null;
    var result: ?Whole = null;
    var result_count = table_count / 1.5;
    for (table.indexes) |*index| {
        if (!index.isPlain()) continue;
        const source = try sourceOf(db, arena, scan, table, index, ops) orelse continue;
        const count = try pageCount(db, index.root_page_id);
        if (count >= result_count) continue;
        result = .{ .index = index, .source = source };
        result_count = count;
    }
    return result;
}

fn pageCount(db: *Database, root_page_id: u32) EngineError!f64 {
    var tree: BTree = .init(db.pages, root_page_id);
    return tree.guessPageCount() catch return EngineError.StorageError;
}

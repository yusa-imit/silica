//! The rows of the views that say how a database is used: `pg_stat_database`,
//! `pg_stat_all_tables`, `pg_stat_all_indexes`, `pg_stat_archiver` and `pg_stat_bgwriter`. What
//! they say begins again when the database is opened.

const std = @import("std");
const Allocator = std.mem.Allocator;

const access = @import("access.zig");
const BTree = @import("../storage/btree.zig").BTree;
const usage = @import("../tx/usage.zig");
const Counts = usage.Counts;
const Database = @import("engine.zig").Database;
const EvalError = @import("executor.zig").EvalError;
const Relation = @import("system_catalog.zig").Relation;
const Rows = @import("system_rows.zig").Rows;
const system_catalog = @import("system_catalog.zig");
const system_function = @import("system_function.zig");
const TableInfo = @import("catalog.zig").TableInfo;
const Value = @import("executor.zig").Value;

pub fn addTables(rows: *Rows) !void {
    for (rows.snapshot.relations.values()) |*relation| switch (relation.kind) {
        .table => |table| try addTable(rows, relation, table),
        // Nothing counts how those of the system are read.
        .system => |table| if (!table.isView()) try rows.add(.pg_stat_all_tables, .{
            .relid = relation.number,
            .schemaname = rows.snapshot.schemas.get(relation.schema).?,
            .relname = relation.own,
            .n_dead_tup = 0,
        }),
        else => {},
    };
}

fn addTable(rows: *Rows, relation: *const Relation, table: *const TableInfo) !void {
    const db = rows.snapshot.db;
    const counts = countsOf(db, table.data_root_page_id);
    var of_indexes: Counts = .{};
    for (table.indexes) |*index| {
        const own = countsOf(db, index.root_page_id);
        of_indexes.searches += own.searches;
        of_indexes.fetched += own.fetched;
        const last = @max(own.searched_at orelse 0, of_indexes.searched_at orelse 0);
        if (last > 0) of_indexes.searched_at = last;
    }
    const has_indexes = table.indexes.len > 0;
    const facts = try rows.snapshot.catalog.getTableStats(table.name);
    var tree: BTree = .init(db.pages, table.data_root_page_id);
    const row_count = if (table.isPartitioned()) 0 else try tree.countEntries(rows.arena);
    try rows.add(.pg_stat_all_tables, .{
        .relid = relation.number,
        .schemaname = rows.snapshot.schemas.get(relation.schema).?,
        .relname = relation.own,
        .seq_scan = counts.scans,
        .last_seq_scan = momentOf(counts.scanned_at),
        .seq_tup_read = counts.scanned,
        .idx_scan = if (has_indexes) of_indexes.searches else null,
        .last_idx_scan = momentOf(of_indexes.searched_at),
        .idx_tup_fetch = if (has_indexes) of_indexes.fetched + counts.fetched else null,
        .n_tup_ins = counts.inserted,
        .n_tup_upd = counts.updated,
        .n_tup_del = counts.deleted,
        .n_tup_hot_upd = 0,
        .n_tup_newpage_upd = 0,
        .n_live_tup = @as(u64, @intFromFloat(@round(row_count))),
        // A change takes the place of the old row.
        .n_dead_tup = 0,
        .n_mod_since_analyze = counts.changed_since,
        .n_ins_since_vacuum = 0,
        .last_analyze = momentOf(if (facts) |known| known.last_analyze_time else null),
        .vacuum_count = 0,
        .autovacuum_count = 0,
        .analyze_count = counts.analyzed,
        .autoanalyze_count = 0,
    });
}

pub fn addIndexes(rows: *Rows) !void {
    for (rows.snapshot.relations.values()) |*relation| {
        if (relation.kind != .index) continue;
        const index = &relation.kind.index;
        const counts = countsOf(rows.snapshot.db, index.info.root_page_id);
        const table = rows.snapshot.relations.getPtr(index.table_number).?;
        try rows.add(.pg_stat_all_indexes, .{
            .relid = table.number,
            .indexrelid = relation.number,
            .schemaname = rows.snapshot.schemas.get(relation.schema).?,
            .relname = table.own,
            .indexrelname = relation.own,
            .idx_scan = counts.searches,
            .last_idx_scan = momentOf(counts.searched_at),
            .idx_tup_read = counts.found,
            .idx_tup_fetch = counts.fetched,
        });
    }
}

/// An index or a table that is partitioned has no pages.
fn countsOf(db: *Database, root_page_id: u32) Counts {
    if (root_page_id == 0) return .{};
    return db.storage.usage.countsOf(db.io, root_page_id);
}

pub fn addDatabase(rows: *Rows) !void {
    const db = rows.snapshot.db;
    const known = db.storage.usage.read(db.io);
    const totals = &known.totals;
    var sessions = known.sessions;
    var session_count: u32 = 0;
    for (try db.storage.advisory_locks.activities(db.io, rows.arena)) |*doing| {
        if (doing.facts.kind == .server) continue;
        session_count += 1;
        sessions.add(db.io, &doing.facts);
    }
    const pages = db.storage.store.watch(db.io);
    try rows.add(.pg_stat_database, .{
        .datid = system_catalog.database_number,
        .datname = system_catalog.own_name,
        .numbackends = session_count,
        .xact_commit = totals.commits,
        .xact_rollback = totals.rollbacks,
        .blks_read = pages.cache_misses -| known.cache_before.misses,
        .blks_hit = pages.cache_hits -| known.cache_before.hits,
        .tup_returned = totals.returned,
        .tup_fetched = totals.fetched,
        .tup_inserted = totals.inserted,
        .tup_updated = totals.updated,
        .tup_deleted = totals.deleted,
        .conflicts = 0,
        // Nothing is put into files that a statement needs only for itself.
        .temp_files = 0,
        .temp_bytes = 0,
        // Nobody who writes waits for another one who waits.
        .deadlocks = 0,
        .blk_read_time = 0,
        .blk_write_time = 0,
        .session_time = millisecondsOf(sessions.micros),
        .active_time = millisecondsOf(sessions.active_micros),
        .idle_in_transaction_time = millisecondsOf(sessions.idle_in_transaction_micros),
        .sessions = sessions.count,
        .sessions_abandoned = 0,
        .sessions_fatal = 0,
        .sessions_killed = 0,
        .stats_reset = momentOf(known.began_at),
    });
}

fn millisecondsOf(micros: i64) f64 {
    return @as(f64, @floatFromInt(micros)) / 1000;
}

/// Of the archive that `silica server --archive` writes. Without one, there is nothing to count.
pub fn addArchive(rows: *Rows) !void {
    const db = rows.snapshot.db;
    const archive = db.storage.usage.read(db.io).archive;
    try rows.add(.pg_stat_archiver, .{
        .archived_count = archive.count,
        .last_archived_wal = try placeText(rows, archive.lsn),
        .last_archived_time = momentOf(archive.reached_at),
        .failed_count = archive.failure_count,
        .last_failed_wal = try placeText(rows, archive.failed_lsn),
        .last_failed_time = momentOf(archive.failed_at),
        .stats_reset = momentOf(db.storage.usage.opened_at),
    });
}

/// A place in the log, as PostgreSQL writes one.
fn placeText(rows: *Rows, lsn: ?u64) !?[]const u8 {
    const place = lsn orelse return null;
    const high: u32 = @truncate(place >> 32);
    return try std.fmt.allocPrint(rows.arena, "{X}/{X}", .{ high, @as(u32, @truncate(place)) });
}

/// What PostgreSQL calls a checkpoint is the work of a commit here.
pub fn addWriter(rows: *Rows) !void {
    const db = rows.snapshot.db;
    const pages = db.storage.store.watch(db.io);
    try rows.add(.pg_stat_bgwriter, .{
        .checkpoints_timed = 0,
        .checkpoints_req = pages.write_backs,
        .buffers_checkpoint = pages.pages_written_back,
        .buffers_clean = 0,
        .maxwritten_clean = 0,
        .buffers_backend = 0,
        .buffers_backend_fsync = 0,
        .buffers_alloc = pages.cache_misses,
        .stats_reset = momentOf(db.storage.usage.opened_at),
    });
}

fn momentOf(micros: ?i64) Value {
    return if (micros) |moment| .{ .timestamptz = moment } else .null_value;
}

// ── Functions ──

/// `pg_postmaster_start_time()`, for which the server that has opened the database has begun.
pub fn startTime(db: *Database, _: Allocator, _: []const Value) EvalError!Value {
    return .{ .timestamptz = db.storage.usage.opened_at };
}

/// `pg_stat_get_db_numbackends(database)`. There is one database.
pub fn sessionCount(db: *Database, arena: Allocator, _: []const Value) EvalError!Value {
    var count: i64 = 0;
    for (try db.storage.advisory_locks.activities(db.io, arena)) |*doing| {
        count += @intFromBool(doing.facts.kind != .server);
    }
    return .{ .integer = count };
}

/// `pg_stat_reset()`
pub fn reset(db: *Database, _: Allocator, _: []const Value) EvalError!Value {
    const asker = access.Asker.ofRole(db, db.chosen_user) catch |err|
        return system_function.evalError(db, err);
    if (asker != null) {
        const text = "permission denied for function pg_stat_reset";
        return system_function.evalError(db, db.refuse("42501", "", text, .{}));
    }
    const pages = db.storage.store.watch(db.io);
    db.storage.usage.reset(db.io, .{ .hits = pages.cache_hits, .misses = pages.cache_misses });
    return .{ .text = "" };
}

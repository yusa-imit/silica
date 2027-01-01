//! What the views say of the use of tables, indexes and the database. PostgreSQL 16 counts the
//! same, if a statement takes the same way there.

const std = @import("std");

const Session = @import("answer_test.zig").Session;

const tables = "SELECT relname, seq_scan, seq_tup_read, idx_scan, idx_tup_fetch, n_tup_ins, " ++
    "n_tup_upd, n_tup_del, n_live_tup, n_mod_since_analyze FROM pg_stat_user_tables ORDER BY 1";
const indexes = "SELECT indexrelname, idx_scan, idx_tup_read, idx_tup_fetch " ++
    "FROM pg_stat_user_indexes ORDER BY 1";

fn begin() !Session {
    return .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x TEXT, g INTEGER, tags TEXT[])",
        "CREATE INDEX t_g ON t (g)",
        "CREATE INDEX t_tags ON t USING gin (tags)",
        "INSERT INTO t SELECT i, 'a' || i, i % 10, ARRAY['n' || i % 20] " ++
            "FROM generate_series(1, 100) i",
    });
}

test "how queries read a table and its indexes" {
    var a = try begin();
    defer a.deinit();
    try a.expect(tables, "t|0|0|0|0|100|0|0|100|100");
    try a.expect(indexes, "t_g|0|0|0;t_pkey|0|0|0;t_tags|0|0|0");

    try a.expect("SELECT count(*) FROM t WHERE x LIKE 'a1%'", "12");
    try a.expect(tables, "t|1|100|0|0|100|0|0|100|100");
    try a.expect("SELECT x FROM t WHERE id = 5", "a5");
    try a.expect("SELECT max(x) FROM t WHERE g = 3", "a93");
    try a.expect("SELECT max(x) FROM t WHERE tags @> '{n7}'", "a87");
    try a.expect(indexes, "t_g|1|10|10;t_pkey|1|1|1;t_tags|1|5|0");
    try a.expect(tables, "t|1|100|3|16|100|0|0|100|100");
    try a.expect(
        "SELECT last_seq_scan <= now(), last_idx_scan > last_seq_scan FROM pg_stat_user_tables",
        "t|t",
    );

    // EXPLAIN reads nothing.
    var plan = try a.db.execSQL("EXPLAIN SELECT x FROM t WHERE id = 5");
    plan.close(a.db.allocator);
    try a.expect(indexes, "t_g|1|10|10;t_pkey|1|1|1;t_tags|1|5|0");

    try a.run("UPDATE t SET x = 'b' WHERE id = 7");
    try a.run("DELETE FROM t WHERE id > 90");
    try a.run("UPDATE t SET x = 'c' WHERE x = 'b'");
    try a.expect(tables, "t|2|190|5|27|100|2|10|90|112");
    try a.run("ANALYZE t");
    try a.expect(
        "SELECT n_mod_since_analyze, analyze_count, last_analyze IS NULL FROM pg_stat_user_tables",
        "0|1|f",
    );
}

test "other sessions see the numbers when the transaction ends" {
    var a = try begin();
    defer a.deinit();
    var b: Session = .{ .db = try a.db.openSession(std.testing.allocator, .{}) };
    defer b.deinit();
    const inserted = "SELECT n_tup_ins, n_live_tup FROM pg_stat_user_tables";
    try a.run("BEGIN");
    try a.run("INSERT INTO t VALUES (101)");
    try b.expect(inserted, "100|100");
    try a.run("COMMIT");
    try b.expect(inserted, "101|101");
    // As in PostgreSQL, what was taken back was work too.
    try a.run("BEGIN");
    try a.run("INSERT INTO t VALUES (102)");
    try a.run("ROLLBACK");
    try b.expect(inserted, "102|101");
}

test "a table keeps its numbers when its rows are written again" {
    var a = try begin();
    defer a.deinit();
    const counts = "SELECT relname, n_tup_ins, n_live_tup, idx_scan FROM pg_stat_user_tables " ++
        "ORDER BY 1";
    try a.expect("SELECT x FROM t WHERE g = 3 AND id = 3", "a3");
    try a.expect(counts, "t|100|100|1");
    try a.run("ALTER TABLE t ALTER COLUMN x TYPE VARCHAR(20)");
    try a.run("ALTER TABLE t ALTER COLUMN g TYPE TEXT");
    try a.run("ALTER TABLE t RENAME TO u");
    try a.expect(counts, "u|100|100|1");
    try a.run("TRUNCATE u");
    try a.expect(counts, "u|100|0|1");
    try a.run("REINDEX TABLE u");
    try a.expect(counts, "u|100|0|1");

    // A new table can get the pages of an old one, but not what was counted for it.
    try a.run("DROP TABLE u");
    try a.run("CREATE TABLE v (id INTEGER PRIMARY KEY)");
    try a.run("CREATE TABLE w (id INTEGER PRIMARY KEY)");
    try a.expect(counts, "v|0|0|0;w|0|0|0");
}

test "what a savepoint takes back ends no numbers" {
    var a = try begin();
    defer a.deinit();
    const counts = "SELECT relname, n_tup_ins, n_live_tup FROM pg_stat_user_tables";
    try a.run("BEGIN");
    try a.run("SAVEPOINT a");
    try a.run("TRUNCATE t");
    try a.run("ROLLBACK TO a");
    try a.run("COMMIT");
    try a.expect(counts, "t|100|100");
    try a.run("DO $$ BEGIN DROP TABLE t; PERFORM 1/0; EXCEPTION WHEN others THEN NULL; END $$");
    try a.expect(counts, "t|100|100");
}

test "foreign keys use indexes too" {
    var a: Session = try .init(&.{
        "CREATE TABLE p (id INTEGER PRIMARY KEY)",
        "CREATE TABLE c (id INTEGER PRIMARY KEY, p INTEGER REFERENCES p ON DELETE CASCADE)",
        "CREATE INDEX c_p ON c (p)",
        "INSERT INTO p VALUES (1), (2)",
        "INSERT INTO c VALUES (1, 1), (2, 1), (3, 2)",
    });
    defer a.deinit();
    try a.expect(indexes, "c_p|0|0|0;c_pkey|0|0|0;p_pkey|3|3|3");
    try a.run("DELETE FROM p WHERE id = 1");
    try a.expect("SELECT idx_scan > 0 FROM pg_stat_user_indexes WHERE indexrelname = 'c_p'", "t");
    try a.expect("SELECT relname, n_tup_del FROM pg_stat_user_tables ORDER BY 1", "c|2;p|1");
}

test "what the whole database has done" {
    var a = try begin();
    defer a.deinit();
    const counts = "SELECT xact_commit, xact_rollback, tup_returned, tup_fetched, tup_inserted, " ++
        "tup_updated, tup_deleted FROM pg_stat_database WHERE datname = current_database()";
    const many = "SELECT blks_hit > 100 FROM pg_stat_database";
    for (0..50) |_| try a.expect("SELECT count(x) FROM t", "100");
    try a.expect(many, "t");
    try a.expect("SELECT pg_stat_reset()", "");
    try a.expect(many, "f");
    try a.expect("SELECT pg_stat_reset()", "");
    try a.expect(counts, "1|0|0|0|0|0|0");
    try a.expect("SELECT x FROM t WHERE id = 5", "a5");
    try a.expectError(error.DivisionByZero, "SELECT 1 / 0");
    try a.run("BEGIN");
    try a.run("UPDATE t SET x = 'b' WHERE id IN (7, 8)");
    try a.run("DELETE FROM t WHERE id = 9");
    try a.run("COMMIT");
    try a.run("BEGIN");
    try a.run("ROLLBACK");
    try a.expect(counts, "4|2|4|4|0|2|1");
    try a.expect(
        "SELECT numbackends, sessions, session_time >= active_time, active_time > 0, " ++
            "stats_reset > pg_postmaster_start_time(), blks_hit > 0 FROM pg_stat_database",
        "1|1|t|t|t|t",
    );
    var b: Session = .{ .db = try a.db.openSession(std.testing.allocator, .{}) };
    try a.expect("SELECT numbackends, sessions FROM pg_stat_database", "2|2");
    b.deinit();
    try a.expect("SELECT numbackends, sessions FROM pg_stat_database", "1|2");
}

test "only a superuser can begin the numbers again" {
    var a = try begin();
    defer a.deinit();
    try a.run("CREATE ROLE reader");
    try a.run("SET ROLE reader");
    try a.expectError(error.InvalidArgument, "SELECT pg_stat_reset()");
    try a.expectError(error.InvalidArgument, "SELECT pg_stat_reset_shared('bgwriter')");
    try a.expect("SELECT tup_inserted FROM pg_stat_database", "100");
}

test "what a transaction has done until now" {
    var a = try begin();
    defer a.deinit();
    for (0..20) |i| {
        var buffer: [60]u8 = undefined;
        try a.run(try std.fmt.bufPrint(&buffer, "CREATE TABLE u{d:0>2} (id INTEGER)", .{i}));
    }
    const own = "SELECT relname, seq_scan, seq_tup_read, idx_scan, idx_tup_fetch, n_tup_ins, " ++
        "n_tup_upd, n_tup_del FROM pg_stat_xact_user_tables WHERE relname IN ('t', 'u07') " ++
        "ORDER BY 1";
    try a.expect(own, "t|0|0|0|0|0|0|0;u07|0|0|NULL|NULL|0|0|0");
    try a.run("BEGIN");
    try a.expect("SELECT count(x) FROM t", "100");
    try a.run("UPDATE t SET x = 'b' WHERE id IN (7, 8)");
    // More tables than a session counts side by side.
    for (0..20) |i| {
        var buffer: [60]u8 = undefined;
        try a.run(try std.fmt.bufPrint(&buffer, "INSERT INTO u{d:0>2} VALUES (1), (2)", .{i}));
    }
    try a.run("DELETE FROM t WHERE id = 9");
    try a.expect(own, "t|1|100|2|3|0|2|1;u07|0|0|NULL|NULL|2|0|0");
    try a.expect(
        "SELECT n_tup_ins, n_tup_upd FROM pg_stat_user_tables WHERE relname = 't'",
        "100|0",
    );
    try a.run("COMMIT");
    try a.expect(own, "t|0|0|0|0|0|0|0;u07|0|0|NULL|NULL|0|0|0");
    const all = "SELECT relname, seq_scan, seq_tup_read, idx_scan, idx_tup_fetch, n_tup_ins, " ++
        "n_tup_upd, n_tup_del FROM pg_stat_user_tables WHERE relname IN ('t', 'u07') ORDER BY 1";
    try a.expect(all, "t|1|100|2|3|100|2|1;u07|0|0|NULL|NULL|2|0|0");
}

test "the numbers of what all databases share" {
    var a = try begin();
    defer a.deinit();
    const since = "SELECT b.stats_reset > d.stats_reset, a.stats_reset > d.stats_reset " ++
        "FROM pg_stat_bgwriter b, pg_stat_archiver a, pg_stat_database d";
    try a.expect(since, "f|f");
    try a.expect("SELECT pg_stat_reset_shared('bgwriter')", "");
    try a.expect(since, "t|f");
    try a.expect("SELECT buffers_checkpoint, checkpoints_req FROM pg_stat_bgwriter", "0|0");
    try a.expect("SELECT pg_stat_reset_shared('archiver'), pg_stat_reset_shared('io')", "|");
    try a.expect(since, "t|t");
    try a.expect("SELECT pg_stat_reset_shared(NULL) IS NULL", "t");
    try a.expectError(error.InvalidArgument, "SELECT pg_stat_reset_shared('x')");
}

test "where the rows are" {
    var a = try begin();
    defer a.deinit();
    try a.run("CREATE VIEW v AS SELECT 1 AS one");
    try a.expect(
        "SELECT pg_relation_filenode('t') = 't'::regclass, pg_relation_filenode('t_g') > 0, " ++
            "pg_relation_filenode('v'), pg_relation_filenode('pg_class'), " ++
            "pg_relation_filenode('pg_stat_user_tables'), pg_relation_filenode(1)",
        "t|t|NULL|1259|NULL|NULL",
    );
    try a.expect("SELECT pg_relation_filepath('v'), pg_relation_filepath(1)", "NULL|NULL");
    try a.expect(
        "SELECT pg_tablespace_size('pg_default') = pg_database_size(current_database()), " ++
            "pg_tablespace_size(oid) > 0, pg_tablespace_size(1) FROM pg_tablespace ORDER BY oid",
        "t|t|NULL;t|f|NULL",
    );
    try a.expectError(error.InvalidArgument, "SELECT pg_tablespace_size('x')");
    try a.expect("SELECT count(*) FROM pg_publication_tables", "0");
}

test "without an archive" {
    var a = try begin();
    defer a.deinit();
    try a.expect(
        "SELECT archived_count, last_archived_time, failed_count, last_failed_time " ++
            "FROM pg_stat_archiver",
        "0|NULL|0|NULL",
    );
}

// Written after what postgres_exporter, pgAdmin and check_postgres send.
test "what programs that watch a server ask" {
    var a = try begin();
    defer a.deinit();
    for ([_][]const u8{
        "SELECT datid, datname, numbackends, xact_commit, xact_rollback, blks_read, blks_hit, " ++
            "tup_returned, tup_fetched, tup_inserted, tup_updated, tup_deleted, conflicts, " ++
            "temp_files, temp_bytes, deadlocks, blk_read_time, blk_write_time, stats_reset, " ++
            "active_time FROM pg_stat_database",
        "SELECT checkpoints_timed, checkpoints_req, checkpoint_write_time, " ++
            "checkpoint_sync_time, buffers_checkpoint, buffers_clean, maxwritten_clean, " ++
            "buffers_backend, buffers_backend_fsync, buffers_alloc, stats_reset " ++
            "FROM pg_stat_bgwriter",
        "SELECT *, extract(epoch FROM now() - last_archived_time) AS age FROM pg_stat_archiver",
        "SELECT current_database() datname, schemaname, relname, seq_scan, last_vacuum, " ++
            "COALESCE(last_analyze, '1970-01-01Z'), pg_indexes_size(relid), " ++
            "pg_table_size(relid) FROM pg_stat_user_tables",
        "SELECT schemaname, relname, heap_blks_read, idx_blks_hit FROM pg_statio_user_tables",
        "SELECT schemaname, relname, indexrelname, idx_blks_read FROM pg_statio_user_indexes",
        "SELECT row_to_json(t) FROM (SELECT (SELECT sum(xact_commit) + sum(xact_rollback) " ++
            "FROM pg_catalog.pg_stat_database) AS \"Transactions\", (SELECT sum(blks_hit) " ++
            "FROM pg_catalog.pg_stat_database) AS \"Hits\") t",
        "SELECT pid, ssl, version, client_dn FROM pg_stat_ssl",
        "SELECT confl_lock + confl_snapshot FROM pg_stat_database_conflicts",
        "SELECT extract(epoch FROM now() - pg_postmaster_start_time()), pg_conf_load_time()",
    }) |sql| {
        var result = try a.db.execSQL(sql);
        defer result.close(a.db.allocator);
        var row = try result.rows.?.next() orelse return error.TestNoRow;
        row.deinit();
    }
    for ([_][]const u8{
        "SELECT pid, heap_blks_total, phase FROM pg_stat_progress_vacuum",
        "SELECT pid, relid::regclass, tuples_done FROM pg_stat_progress_create_index",
        "SELECT pid, bytes_processed FROM pg_stat_progress_copy",
        "SELECT funcname, calls, total_time FROM pg_stat_user_functions",
        "SELECT count(*), max(now() - prepared) FROM pg_prepared_xacts GROUP BY database",
    }) |sql| try a.expect(sql, "");
}

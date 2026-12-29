//! ANALYZE of tables that are larger than its sample, or damaged, and who sees what it finds out.
//! `testdata/statistics.sql` has the rest, with the answers of PostgreSQL.

const std = @import("std");
const testing = std.testing;

const ColumnStats = @import("stats.zig").ColumnStats;
const EngineError = @import("engine.zig").EngineError;
const Session = @import("answer_test.zig").Session;

fn statsOf(
    session: *Session,
    arena: std.mem.Allocator,
    table: []const u8,
    column: []const u8,
) !ColumnStats {
    return (try session.db.catalog.getColumnStats(arena, table, column)).?;
}

test "of a large table, ANALYZE reads some of the rows" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, few INTEGER, half INTEGER, word TEXT)",
        "INSERT INTO t SELECT i, i % 50, CASE WHEN i % 2 = 0 THEN 1 ELSE i END, " ++
            "CASE WHEN i % 4 <> 0 THEN 'word ' || i % 5000 END FROM generate_series(1, 60000) i",
        "ANALYZE t",
    });
    defer session.deinit();
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    try testing.expectEqual(60_000, (try session.db.catalog.getTableStats("t")).?.row_count);
    const id = try statsOf(&session, arena, "t", "id");
    try testing.expectEqual(-1, id.distinct);
    try testing.expectEqual(0, id.common_values.len);
    try testing.expectEqual(101, id.bounds.len);
    try testing.expectEqual(4, id.width);
    try testing.expectApproxEqAbs(1, id.correlation.?, 1e-6);
    // Each part has 600 rows, or about as many.
    for (id.bounds, 0..) |bound, i| {
        const wanted: f64 = @floatFromInt(i * 600);
        try testing.expectApproxEqAbs(wanted, @as(f64, @floatFromInt(bound.integer)), 900);
    }

    const few = try statsOf(&session, arena, "t", "few");
    try testing.expectEqual(50, few.distinct);
    try testing.expectEqual(50, few.common_values.len);
    try testing.expectEqual(0, few.bounds.len);
    for (few.common_fractions) |fraction| try testing.expectApproxEqAbs(0.02, fraction, 0.005);

    const half = try statsOf(&session, arena, "t", "half");
    try testing.expectEqual(1, half.common_values.len);
    try testing.expectEqual(1, half.common_values[0].integer);
    try testing.expectApproxEqAbs(0.5, half.common_fractions[0], 0.02);
    // A half of the sample is too little to see that no other value comes twice, also for
    // PostgreSQL.
    try testing.expectApproxEqAbs(-0.333, half.distinct, 0.01);

    const word = try statsOf(&session, arena, "t", "word");
    try testing.expectApproxEqAbs(0.25, word.null_fraction, 0.02);
    try testing.expectApproxEqAbs(3750, word.distinctIn(60_000), 40);

    // The same table gives the same answer.
    try session.run("ANALYZE");
    try testing.expectEqualDeep(id, try statsOf(&session, arena, "t", "id"));
}

test "rows that the transaction has changed itself count as they are now" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER)",
        "INSERT INTO t SELECT generate_series(1, 100)",
        "BEGIN",
        "DELETE FROM t WHERE id > 40",
        "UPDATE t SET id = 7",
        "ANALYZE t",
    });
    defer session.deinit();
    const query = "SELECT reltuples, most_common_vals, most_common_freqs " ++
        "FROM pg_class JOIN pg_stats ON relname = tablename WHERE relname = 't'";
    try session.expect(query, "40|{7}|{1}");
    try session.run("ROLLBACK");
    try session.expect(query, "");
}

test "a damaged table is an error of ANALYZE and REINDEX, not a table less" {
    var session: Session = try .init(&.{
        "CREATE TABLE a (id INTEGER PRIMARY KEY)",
        "CREATE TABLE b (id INTEGER PRIMARY KEY)",
        "CREATE TABLE c (id INTEGER PRIMARY KEY)",
        "INSERT INTO c VALUES (1)",
    });
    defer session.deinit();
    try session.db.beginWriting();
    try session.db.catalog.setEntry(.table, "b", "\x01");
    try session.run("COMMIT");
    for ([_][]const u8{
        "ANALYZE",
        "ANALYZE b",
        "REINDEX DATABASE",
        "REINDEX TABLE b",
        "REINDEX INDEX by_nothing", // It could be one of the table.
    }) |sql| try session.expectError(EngineError.StorageError, sql);
    try session.run("REINDEX TABLE c");
    try session.run("REINDEX INDEX c_pkey");
    try session.run("DROP TABLE b");
    try session.run("ANALYZE");
    try session.run("REINDEX DATABASE");
    try session.expectError(EngineError.IndexNotFound, "REINDEX INDEX by_nothing");
}

test "a user sees the values of columns that they may read, and of no table with policies" {
    var session: Session = try .init(&.{
        "CREATE ROLE app",
        "CREATE TABLE t (id INTEGER, secret TEXT)",
        "CREATE TABLE open (id INTEGER)",
        "INSERT INTO t VALUES (1, 'x'), (2, 'x')",
        "INSERT INTO open VALUES (1), (2)",
        "ANALYZE",
        "GRANT SELECT (id) ON t TO app",
        "GRANT SELECT ON open TO app",
    });
    defer session.deinit();
    const query = "SELECT tablename, attname FROM pg_stats ORDER BY 1, 2";
    try session.expect(query, "open|id;t|id;t|secret");
    try session.run("SET ROLE app");
    try session.expect(query, "open|id;t|id");
    try session.run("RESET ROLE");
    try session.expect(query, "open|id;t|id;t|secret");

    try session.run("ALTER TABLE open ENABLE ROW LEVEL SECURITY");
    try session.run("CREATE POLICY one ON open USING (id = 1)");
    try session.expect(query, "t|id;t|secret");
    try session.run("SET row_security = off");
    try session.expect(query, "open|id;t|id;t|secret");
    try session.run("SET ROLE app");
    try session.expect(query, "t|id");
}

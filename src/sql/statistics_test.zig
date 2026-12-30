//! The extension `pg_stat_statements`. PostgreSQL 16 gives the same answers where nothing else is
//! said.

const std = @import("std");
const testing = std.testing;

const Session = @import("answer_test.zig").Session;

const counted = "SELECT calls, rows, query FROM pg_stat_statements " ++
    "WHERE query NOT LIKE '%pg_stat_statements%' ORDER BY query COLLATE \"C\"";
const reset = "SELECT pg_stat_statements_reset()";

/// Runs a statement and reads its rows.
fn read(session: *Session, sql: []const u8) !void {
    if (try session.linesOf(sql)) |text| testing.allocator.free(text);
}

fn expectMessage(session: *Session, sql: []const u8, message: []const u8) !void {
    const failure = try session.failureOf(sql);
    try testing.expectEqualStrings(message, failure.message);
}

test "nothing is counted before CREATE EXTENSION" {
    var session: Session = try .init(&.{ "CREATE TABLE t (id INTEGER)", "SELECT * FROM t" });
    defer session.deinit();
    try expectMessage(&session, counted, "relation \"pg_stat_statements\" does not exist");
    try expectMessage(
        &session,
        "SELECT * FROM pg_stat_statements(true)",
        "function pg_stat_statements(boolean) does not exist",
    );
    try session.run("CREATE EXTENSION pg_stat_statements");
    const texts = "SELECT calls, query FROM pg_stat_statements";
    try session.expect(texts, "1|CREATE EXTENSION pg_stat_statements");
}

test "each kind of statement counts its rows" {
    var session: Session = try .init(&.{
        "CREATE EXTENSION pg_stat_statements",
        "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)",
    });
    defer session.deinit();
    try read(&session, reset);
    for ([_][]const u8{
        "INSERT INTO t VALUES (1, 'a'), (2, 'b')",
        "INSERT INTO t VALUES (3, 'a'), (4, 'b')",
        "SELECT * FROM t WHERE id = 1",
        "select * from T where id=2",
        "SELECT * FROM t WHERE id = 100",
        "UPDATE t SET name = 'z' WHERE id = 1 RETURNING id",
        "DELETE FROM t WHERE id > 3",
        "PREPARE p AS SELECT * FROM t WHERE id = $1 AND name <> 'q'",
        "EXECUTE p (1)",
        "EXECUTE p (200)",
        "DEALLOCATE p",
        "DECLARE c CURSOR WITH HOLD FOR SELECT * FROM t WHERE id > 1",
        "FETCH 2 FROM c",
        "CLOSE c",
        "CREATE TABLE u AS SELECT 5 AS x",
        "CREATE SEQUENCE s",
        "SELECT nextval('s')",
        "EXPLAIN SELECT * FROM t WHERE id = 1",
        "SHOW timezone",
        "SET statement_timeout = 1000",
        "BEGIN",
        "COMMIT",
    }) |sql| try read(&session, sql);
    try session.expectError(error.DivisionByZero, "SELECT 1 / 0");
    try session.expect(counted, "1|0|BEGIN;" ++
        "1|0|CLOSE c;" ++
        "1|0|COMMIT;" ++
        "1|0|CREATE SEQUENCE s;" ++
        "1|1|CREATE TABLE u AS SELECT $1 AS x;" ++
        "1|0|DECLARE c CURSOR WITH HOLD FOR SELECT * FROM t WHERE id > $1;" ++
        "1|1|DELETE FROM t WHERE id > $1;" ++
        "1|0|EXPLAIN SELECT * FROM t WHERE id = $1;" ++
        "1|2|FETCH 2 FROM c;" ++
        "2|4|INSERT INTO t VALUES ($1, $2), ($3, $4);" ++
        "2|1|PREPARE p AS SELECT * FROM t WHERE id = $1 AND name <> $2;" ++
        "3|2|SELECT * FROM t WHERE id = $1;" ++
        "1|1|SELECT nextval($1);" ++
        "1|0|SET statement_timeout = 1000;" ++
        "1|0|SHOW timezone;" ++
        "1|1|UPDATE t SET name = $1 WHERE id = $2 RETURNING id");
}

test "the times and the other columns" {
    var session: Session = try .init(&.{"CREATE EXTENSION pg_stat_statements"});
    defer session.deinit();
    for ([_][]const u8{ "SELECT 5 AS x", "SELECT 6 AS x" }) |sql| try read(&session, sql);
    try session.expect(
        "SELECT rolname = current_user, datname = current_database(), toplevel, queryid <> 0, " ++
            "plans, total_plan_time, calls, min_exec_time > 0, max_exec_time >= min_exec_time, " ++
            "mean_exec_time * 2 - total_exec_time < 0.001, stddev_exec_time >= 0, rows, " ++
            "shared_blks_hit, wal_bytes FROM pg_stat_statements " ++
            "JOIN pg_roles r ON r.oid = userid JOIN pg_database d ON d.oid = dbid " ++
            "WHERE query = 'SELECT $1 AS x'",
        "t|t|t|t|0|0|2|t|t|t|t|2|0|0",
    );
    try session.expect(
        "SELECT dealloc, stats_reset BETWEEN now() - INTERVAL '1 hour' AND now() " ++
            "FROM pg_stat_statements_info",
        "0|t",
    );
    try read(&session, "SELECT pg_stat_statements_reset(0, 0, queryid) FROM pg_stat_statements " ++
        "WHERE query = 'SELECT $1 AS x'");
    const count = "SELECT count(*) FROM pg_stat_statements WHERE query = 'SELECT $1 AS x'";
    try session.expect(count, "0");
    try read(&session, "SELECT 5 AS x");
    try read(&session, "SELECT pg_stat_statements_reset(dbid => 1)");
    try read(&session, "SELECT pg_stat_statements_reset(userid => 99999)");
    try session.expect(count, "1");
    try read(&session, "SELECT pg_stat_statements_reset(userid => 10)");
    try session.expect(count, "0");
}

test "all sessions count, also with a prepared statement" {
    var a: Session = try .init(&.{ "CREATE TABLE t (id INTEGER)", "INSERT INTO t VALUES (1)" });
    defer a.deinit();
    var b: Session = .{ .db = try a.db.openSession(testing.allocator, .{}) };
    defer b.deinit();
    try b.run("SELECT id FROM t");
    try a.run("CREATE EXTENSION pg_stat_statements");
    try read(&a, reset);
    const text = "SELECT id FROM t WHERE id = $1 AND id < 5";
    var statement = try b.db.prepare(testing.allocator, text);
    defer statement.close();
    for (1..4) |i| {
        try statement.bind(0, .{ .integer = @intCast(i) });
        var result = try statement.execute();
        defer result.close(testing.allocator);
        while (try result.rows.?.next()) |row| {
            var own = row;
            own.deinit();
        }
    }
    try a.expect(counted, "3|1|SELECT id FROM t WHERE id = $1 AND id < $2");
}

test "a role does not see what others have run" {
    var session: Session = try .init(&.{
        "CREATE EXTENSION pg_stat_statements", "CREATE ROLE app", "SELECT 1 AS secret",
    });
    defer session.deinit();
    try session.run("SET ROLE app");
    try session.run("SELECT 2 AS own");
    try session.expect("SELECT query FROM pg_stat_statements WHERE query LIKE '%AS own'", //
        "SELECT $1 AS own");
    try session.expect("SELECT count(*) FROM pg_stat_statements WHERE query LIKE '%secret%' " ++
        "AND query NOT LIKE '%LIKE%'", "0");
    try session.expect("SELECT count(*) > 0, bool_and(queryid IS NULL) FROM " ++
        "pg_stat_statements WHERE query = '<insufficient privilege>'", "t|t");
    try expectMessage(
        &session,
        reset,
        "permission denied for function pg_stat_statements_reset",
    );
}

test "the views come and go with the extension" {
    var session: Session = try .init(&.{
        "CREATE SCHEMA ext",
        "CREATE EXTENSION pg_stat_statements WITH SCHEMA ext",
        "CREATE VIEW slow AS SELECT query FROM ext.pg_stat_statements",
    });
    defer session.deinit();
    try session.expectError(error.AnalysisError, "SELECT * FROM pg_stat_statements");
    const members = "SELECT relname, relkind, relnamespace::regnamespace, deptype " ++
        "FROM pg_class c JOIN pg_depend d ON objid = c.oid " ++
        "WHERE refclassid = 'pg_extension'::regclass ORDER BY 1";
    try session.expect(
        members,
        "pg_stat_statements|v|ext|e;pg_stat_statements_info|v|ext|e",
    );
    try session.expect(
        "SELECT objoid::regclass FROM pg_init_privs WHERE privtype = 'e' ORDER BY 1",
        "ext.pg_stat_statements;ext.pg_stat_statements_info",
    );
    try expectMessage(
        &session,
        "DROP VIEW ext.pg_stat_statements",
        "cannot drop view ext.pg_stat_statements because extension pg_stat_statements " ++
            "requires it",
    );
    try expectMessage(
        &session,
        "DROP EXTENSION pg_stat_statements",
        "cannot drop extension pg_stat_statements because other objects depend on it",
    );
    try session.expectError(
        error.TableAlreadyExists,
        "CREATE TABLE ext.pg_stat_statements (a INTEGER)",
    );
    try session.run("DROP EXTENSION pg_stat_statements CASCADE");
    try session.expect(members, "");
    try session.expectError(error.AnalysisError, "SELECT * FROM slow");

    try session.run("CREATE EXTENSION pg_stat_statements");
    try session.run("ALTER EXTENSION pg_stat_statements SET SCHEMA ext");
    try session.expect("SELECT count(*) > 0 FROM ext.pg_stat_statements", "t");
    try session.run("DROP SCHEMA ext CASCADE");
    try session.expect(members, "");
}

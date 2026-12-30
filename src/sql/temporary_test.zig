//! What is temporary: whose it is, how long it stays, and what it leaves behind.

const std = @import("std");
const testing = std.testing;

const Database = @import("engine.zig").Database;
const Dump = @import("dump.zig").Dump;
const Session = @import("answer_test.zig").Session;

/// The numbers of the schemas and tables that are in the file, whoever has made them.
fn countLeft(session: *Session) ![2]usize {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const db = &session.db;
    const lease = try db.pages.newestLease();
    defer db.pages.releaseLease(lease);
    const outer = db.pages.source;
    defer db.pages.source = outer;
    db.pages.source = .{ .lease = lease };
    var counts: [2]usize = @splat(0);
    for (try db.catalog.listEntries(arena.allocator(), .schema)) |entry| {
        counts[0] += @intFromBool(std.mem.startsWith(u8, entry.name, "pg_temp_"));
    }
    for (try db.catalog.listEntries(arena.allocator(), .table)) |entry| {
        counts[1] += @intFromBool(std.mem.startsWith(u8, entry.name, "pg_temp_"));
    }
    return counts;
}

fn openSecond(session: *Session) !Session {
    return .{ .db = try session.db.openSession(testing.allocator, .{ .lock_timeout_ms = 20 }) };
}

test "each session has temporary tables of its own" {
    var a: Session = try .init(&.{
        "CREATE TABLE t (v TEXT)",
        "INSERT INTO t VALUES ('lasting')",
        "CREATE TEMP TABLE t (v TEXT)",
        "INSERT INTO t VALUES ('of a')",
    });
    defer a.deinit();
    var b = try openSecond(&a);
    var is_open = true;
    defer if (is_open) b.deinit();

    try b.expect("SELECT v FROM t", "lasting");
    try b.expectError(error.AnalysisError, "SELECT * FROM pg_temp.t");
    try b.run("CREATE TEMP TABLE t (v TEXT)");
    try b.run("INSERT INTO t VALUES ('of b')");
    try b.expect("SELECT v FROM t", "of b");
    try a.expect("SELECT v FROM t", "of a");
    try a.expect("SELECT v FROM public.t", "lasting");

    // Neither can use what the other one has.
    try testing.expectEqualStrings("pg_temp_1", a.db.catalog.temporary.name);
    const failure = try b.failureOf("SELECT * FROM pg_temp_1.t");
    try testing.expectEqualStrings("0A000", failure.sqlstate);
    try b.expect("SELECT count(*) FROM pg_class WHERE relname = 't'", "2");
    try testing.expectEqual([2]usize{ 2, 2 }, try countLeft(&a));

    b.deinit();
    is_open = false;
    try testing.expectEqual([2]usize{ 1, 1 }, try countLeft(&a));
    try a.expect("SELECT v FROM t", "of a");
}

test "a session does not find what another one could not drop" {
    var a: Session = try .init(&.{"CREATE TABLE t (v TEXT)"});
    defer a.deinit();
    {
        var b = try openSecond(&a);
        defer b.deinit();
        try b.run("CREATE TEMP TABLE t (v TEXT)");
        try b.run("CREATE TEMP TABLE child (v TEXT)");
        try b.run("INSERT INTO t VALUES ('left')");
        b.db.catalog.temporary.mark = null; // As if the process had ended.
    }
    try testing.expectEqual([2]usize{ 1, 2 }, try countLeft(&a));
    var c = try openSecond(&a);
    var is_open = true;
    defer if (is_open) c.deinit();
    try testing.expectEqualStrings("pg_temp_2", c.db.catalog.temporary.name);
    try c.expect("SELECT count(*) FROM t", "0");
    try c.expect("SELECT count(*) FROM pg_class WHERE relname IN ('t', 'child')", "1");
    try c.expectError(error.AnalysisError, "SELECT * FROM pg_temp.t");
    const uses = [_][]const u8{ "TABLE pg_temp_2.t", "INSERT INTO pg_temp_2.t VALUES (1)" };
    for (uses) |sql| {
        try testing.expectEqualStrings("0A000", (try c.failureOf(sql)).sqlstate);
    }
    try testing.expectEqualStrings("42P01", (try c.failureOf("TABLE pg_temp_3.t")).sqlstate);
    try testing.expectEqual([2]usize{ 1, 2 }, try countLeft(&a));

    // Whoever makes something temporary next cleans up, but not where a session could be.
    try a.run("CREATE TEMP TABLE own (id INTEGER)");
    try testing.expectEqual([2]usize{ 2, 3 }, try countLeft(&a));
    try c.run("CREATE TEMP TABLE t (id INTEGER)");
    try c.expect("SELECT count(*) FROM t", "0");
    try testing.expectEqual([2]usize{ 2, 2 }, try countLeft(&a));
    c.db.catalog.temporary.mark = null;
    c.deinit();
    is_open = false;
    try a.run("DISCARD TEMP");
    try testing.expectEqual([2]usize{ 1, 1 }, try countLeft(&a));
    try a.run("CREATE TEMP TABLE own (id INTEGER)");
    try testing.expectEqual([2]usize{ 1, 1 }, try countLeft(&a));
}

test "a ROLLBACK takes the first temporary table back, and the next one works" {
    var session: Session = try .init(&.{
        "BEGIN",
        "CREATE TEMP TABLE t (id INTEGER)",
        "ROLLBACK",
    });
    defer session.deinit();
    try testing.expectEqual([2]usize{ 0, 0 }, try countLeft(&session));
    try session.expectError(error.AnalysisError, "SELECT * FROM t");
    try session.run("CREATE TEMP TABLE t (id INTEGER) ON COMMIT DELETE ROWS");
    try session.run("BEGIN");
    try session.run("INSERT INTO t VALUES (1)");
    try session.run("SAVEPOINT s");
    try session.run("DROP TABLE t");
    try session.run("CREATE TEMP TABLE t (id INTEGER)");
    try session.run("INSERT INTO t VALUES (2), (3)");
    try session.run("ROLLBACK TO s");
    try session.expect("SELECT * FROM t", "1");
    try session.run("COMMIT");
    try session.expect("SELECT count(*) FROM t", "0");
    // The one with another name keeps its rule.
    try session.run("ALTER TABLE t RENAME TO other");
    try session.run("INSERT INTO other VALUES (4)");
    try session.expect("SELECT count(*) FROM other", "0");
    try session.run("DROP TABLE other");
    try session.run("CREATE TEMP TABLE other (id INTEGER)");
    try session.run("INSERT INTO other VALUES (5)");
    try session.expect("SELECT count(*) FROM other", "1");
}

test "what is temporary stays out of a dump and out of the next opening" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    const directory = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(directory);
    const path = try std.fs.path.join(testing.allocator, &.{ directory, "test.db" });
    defer testing.allocator.free(path);
    {
        var session: Session = .{ .db = try Database.open(io, testing.allocator, path, .{}) };
        defer session.deinit();
        try session.run("CREATE TABLE lasting (id INTEGER)");
        try session.run("CREATE TEMP TABLE passing (id SERIAL PRIMARY KEY)");
        try session.run("CREATE TEMP VIEW seen AS SELECT * FROM passing");
        try session.run("CREATE TEMP SEQUENCE passing_too");
        try session.run("CREATE FUNCTION pg_temp.passing() RETURNS int LANGUAGE sql AS 'SELECT 1'");
        try session.run("CREATE TYPE pg_temp.passing_type AS ENUM ('a')");
        try session.run("COMMENT ON TABLE passing IS 'passing'");
        try session.run("COMMENT ON FUNCTION pg_temp.passing() IS 'passing'");
        try session.run("COMMENT ON TYPE pg_temp.passing_type IS 'passing'");
        try session.run("CREATE POLICY passing ON passing USING (true)");
        try session.run("GRANT SELECT ON passing TO PUBLIC");
        try session.run(
            \\CREATE FUNCTION note() RETURNS trigger LANGUAGE plpgsql AS
            \\'BEGIN RETURN NEW; END'
        );
        try session.run("CREATE TRIGGER passing BEFORE INSERT ON passing FOR EACH ROW " ++
            "EXECUTE FUNCTION note()");
        var text: std.Io.Writer.Allocating = .init(testing.allocator);
        defer text.deinit();
        var dump: Dump = .init(&session.db, &text.writer);
        defer dump.deinit();
        try dump.writeDatabase();
        const written = text.written();
        try testing.expect(std.mem.find(u8, written, "lasting") != null);
        try testing.expect(std.mem.find(u8, written, "passing") == null);
        try testing.expect(std.mem.find(u8, written, "seen") == null);
        try testing.expect(std.mem.find(u8, written, "pg_temp") == null);
    }
    var session: Session = .{ .db = try Database.open(io, testing.allocator, path, .{}) };
    defer session.deinit();
    try testing.expectEqual([2]usize{ 0, 0 }, try countLeft(&session));
    try session.expect("SELECT tablename FROM pg_tables " ++
        "WHERE tablename ~ 'ing$' AND schemaname <> 'pg_catalog'", "lasting");
}

test "a session that ends in a transaction or was told to stop drops its tables" {
    var a: Session = try .init(&.{});
    defer a.deinit();
    for ([_]bool{ false, true }) |is_asked| {
        var b = try openSecond(&a);
        {
            defer b.deinit();
            try b.run("CREATE TEMP TABLE t (id INTEGER)");
            try b.run("BEGIN");
            try b.run("INSERT INTO t VALUES (1)");
            const locks = b.db.advisory_locks;
            if (is_asked) _ = locks.locks.ask(testing.io, locks.number, .leave);
        }
        try testing.expectEqual([2]usize{ 0, 0 }, try countLeft(&a));
    }
}

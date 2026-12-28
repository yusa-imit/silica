//! What a materialized view leaves in the file and in a dump. The answers to its statements are in
//! `testdata/materialized_view.sql`.

const std = @import("std");
const testing = std.testing;

const Database = @import("engine.zig").Database;
const Dump = @import("dump.zig").Dump;
const Session = @import("answer_test.zig").Session;

fn dumpOf(session: *Session, text: *std.Io.Writer.Allocating) ![]const u8 {
    var dump: Dump = .init(&session.db, &text.writer);
    defer dump.deinit();
    try dump.writeDatabase();
    return text.written();
}

/// Runs the statements of a dump. No text in it has a semicolon.
fn load(session: *Session, sql: []const u8) !void {
    var statements = std.mem.splitScalar(u8, sql, ';');
    while (statements.next()) |statement| {
        if (std.mem.trim(u8, statement, " \n").len > 0) try session.run(statement);
    }
}

test "a dump has views in the order in which they read each other" {
    var session: Session = try .init(&.{
        "CREATE SCHEMA app",
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER, s TEXT)",
        "INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'a')",
        "CREATE MATERIALIZED VIEW z AS SELECT s, sum(n) AS total FROM t GROUP BY s",
        "CREATE VIEW y AS SELECT s, total FROM z WHERE total > 25",
        "CREATE MATERIALIZED VIEW app.x AS SELECT y.s AS who, y.total * 2 AS \"Twice\" FROM y",
        "CREATE VIEW app.w AS SELECT * FROM app.x",
        "CREATE MATERIALIZED VIEW a AS SELECT count(*) FROM app.w -- the last one",
        "CREATE MATERIALIZED VIEW empty AS SELECT id FROM t WITH NO DATA",
        "CREATE UNIQUE INDEX z_s ON z (s)",
        "CREATE INDEX ON app.x (\"Twice\") WHERE \"Twice\" > 3",
        "ALTER MATERIALIZED VIEW a RENAME COLUMN count TO amount",
        "COMMENT ON MATERIALIZED VIEW z IS 'sums'",
        "COMMENT ON COLUMN z.total IS 'of n'",
        "COMMENT ON INDEX z_s IS 'one for each'",
        "CREATE FUNCTION rows_of_z() RETURNS SETOF z LANGUAGE sql AS 'SELECT * FROM z'",
        "GRANT SELECT ON z TO PUBLIC",
        "REFRESH MATERIALIZED VIEW z",
    });
    defer session.deinit();
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    const written = try dumpOf(&session, &text);

    var copy: Session = try .init(&.{});
    defer copy.deinit();
    try load(&copy, written);
    var again: std.Io.Writer.Allocating = .init(testing.allocator);
    defer again.deinit();
    try testing.expectEqualStrings(written, try dumpOf(&copy, &again));
    try copy.expect("SELECT who, \"Twice\" FROM app.x", "a|80");
    try copy.expect("SELECT amount FROM a", "1");
    try copy.expect("SELECT total FROM rows_of_z() ORDER BY 1", "20;40");
    try copy.expect("SELECT relname FROM pg_class WHERE NOT relispopulated", "empty");
}

test "views that read each other in a circle do not stop a dump" {
    var session: Session = try .init(&.{
        "CREATE VIEW a AS SELECT 1 AS x",
        "CREATE VIEW b AS SELECT x FROM a",
        "CREATE OR REPLACE VIEW a AS SELECT x FROM b",
    });
    defer session.deinit();
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    const written = try dumpOf(&session, &text);
    try testing.expect(std.mem.find(u8, written, "SELECT x FROM a") != null);
    try testing.expect(std.mem.find(u8, written, "SELECT x FROM b") != null);
}

test "a file keeps whether a materialized view has its rows" {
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
        try session.run("CREATE TABLE t (id INTEGER)");
        try session.run("INSERT INTO t VALUES (7)");
        try session.run("CREATE MATERIALIZED VIEW filled AS SELECT id FROM t");
        try session.run("CREATE MATERIALIZED VIEW empty AS SELECT id FROM t WITH NO DATA");
    }
    var session: Session = .{ .db = try Database.open(io, testing.allocator, path, .{}) };
    defer session.deinit();
    try session.expect("SELECT id FROM filled", "7");
    const failure = try session.failureOf("SELECT id FROM empty");
    try testing.expectEqualStrings("55000", failure.sqlstate);
    try session.run("REFRESH MATERIALIZED VIEW empty");
    try session.expect("SELECT id FROM empty", "7");
}

test "REFRESH gives back the pages of the old rows" {
    var session: Session = try .init(&.{
        "CREATE MATERIALIZED VIEW m AS SELECT i, repeat('x', 100) AS v " ++
            "FROM generate_series(1, 500) AS g (i)",
        "CREATE UNIQUE INDEX ON m (i)",
        "REFRESH MATERIALIZED VIEW m",
        "REFRESH MATERIALIZED VIEW m",
    });
    defer session.deinit();
    const io = testing.io;
    const page_count = (try session.db.storage.facts(io)).page_count;
    for (0..10) |_| try session.run("REFRESH MATERIALIZED VIEW CONCURRENTLY m");
    try testing.expectEqual(page_count, (try session.db.storage.facts(io)).page_count);
    try session.expect("SELECT count(*), min(v) = max(v) FROM m WHERE i > 0", "500|t");
}

test "a REFRESH that fails leaves the rows as they were" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, n INTEGER)",
        "INSERT INTO t VALUES (1, 10)",
        "CREATE MATERIALIZED VIEW named AS SELECT id, n FROM t",
        "CREATE MATERIALIZED VIEW whole AS SELECT * FROM t",
        "INSERT INTO t VALUES (2, 20)",
        "ALTER TABLE t ADD COLUMN z INTEGER",
    });
    defer session.deinit();
    try session.expectError(error.AnalysisError, "REFRESH MATERIALIZED VIEW whole");
    try session.expect("SELECT * FROM whole", "1|10");
    try session.run("ALTER TABLE t DROP COLUMN n");
    try session.expectError(error.AnalysisError, "REFRESH MATERIALIZED VIEW named");
    try session.run("ALTER TABLE t RENAME TO gone");
    try session.expectError(error.AnalysisError, "REFRESH MATERIALIZED VIEW named");
    try session.expect("SELECT * FROM named", "1|10");
}

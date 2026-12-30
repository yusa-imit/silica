//! What `pg_dump` asks of the server, beside the answers that `testdata` has from PostgreSQL. The
//! program itself runs in `zig build test-clients`.

const std = @import("std");
const testing = std.testing;

const Session = @import("answer_test.zig").Session;

test "the text of a view has the names that CREATE VIEW gives the columns" {
    var session: Session = try .init(&.{"CREATE TABLE t (a INTEGER, b TEXT)"});
    defer session.deinit();
    const cases = [_]struct { []const u8, []const u8 }{
        .{ "(x, y) AS SELECT a, b FROM t", "SELECT a AS x, b AS y FROM t;" },
        .{ "(x) AS SELECT a, b FROM t", "SELECT a AS x, b FROM t;" },
        .{ "(a, b) AS SELECT * FROM t", "SELECT a, b FROM t;" },
        .{
            "(x, \"Y y\") AS SELECT a AS q, a IS DISTINCT FROM 3 FROM t WHERE a > 1",
            "SELECT a AS x, a IS DISTINCT FROM 3 AS \"Y y\" FROM t WHERE a > 1;",
        },
        .{
            "(c, d) AS SELECT (ARRAY[1, 2])[1], extract(YEAR FROM DATE '2024-01-01') FROM t",
            "SELECT (ARRAY[1, 2])[1] AS c, extract(YEAR FROM DATE '2024-01-01') AS d FROM t;",
        },
        .{ "(n) AS SELECT 1 UNION ALL SELECT 2", "SELECT 1 AS n UNION ALL SELECT 2;" },
        // The names of the query mean something in these.
        .{
            "(b, a) AS SELECT a, b FROM t ORDER BY b",
            "SELECT b, a FROM (SELECT a, b FROM t ORDER BY b) AS q(b, a);",
        },
        .{
            "(n, m) AS SELECT count(*), max(a) AS m FROM t GROUP BY b",
            "SELECT n, m FROM (SELECT count(*), max(a) AS m FROM t GROUP BY b) AS q(n, m);",
        },
        // What follows the text would be in the comment.
        .{ "(c) AS SELECT a FROM t -- the end\n", "SELECT a AS c FROM t;" },
    };
    for (cases) |case| {
        inline for (.{ "", "MATERIALIZED " }) |kind| {
            const parts = .{ "CREATE " ++ kind ++ "VIEW v ", case[0] };
            const sql = try std.mem.concat(testing.allocator, u8, &parts);
            defer testing.allocator.free(sql);
            try session.run(sql);
            try session.expect("SELECT ltrim(pg_get_viewdef('v'::regclass))", case[1]);
            try session.run("DROP " ++ kind ++ "VIEW v");
        }
    }
}

test "the text of a CHECK does not end with a comment" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (a INTEGER CHECK (a > 0 -- a note\n), CONSTRAINT two CHECK ((a) < (9)))",
    });
    defer session.deinit();
    const texts = "SELECT pg_get_constraintdef(oid) FROM pg_constraint ORDER BY conname";
    try session.expect(texts, "CHECK ((a > 0));CHECK (((a) < (9)))");
}

test "a file is one database" {
    var session: Session = try .init(&.{"CREATE ROLE ann"});
    defer session.deinit();
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "CREATE DATABASE silica", "42P04", "database \"silica\" already exists" },
        .{ "CREATE DATABASE shop", "0A000", "a file has only one database" },
        .{ "DROP DATABASE silica", "55006", "cannot drop the currently open database" },
        .{ "DROP DATABASE shop", "3D000", "database \"shop\" does not exist" },
    };
    for (cases) |case| {
        const failure = try session.failureOf(case[0]);
        try testing.expectEqualStrings(case[1], failure.sqlstate);
        try testing.expectEqualStrings(case[2], failure.message);
    }
    const owner = "SELECT datdba::regrole FROM pg_database";
    try session.expect(owner, "silica");
    try session.run("ALTER DATABASE shop OWNER TO ann");
    try session.expect(owner, "ann");
}

test "the text of a trigger has the schemas of what its condition calls" {
    var session: Session = try .init(&.{
        "CREATE SCHEMA app",
        "CREATE FUNCTION app.good(n INTEGER) RETURNS BOOLEAN LANGUAGE sql AS 'SELECT n > 0'",
        "CREATE FUNCTION touch() RETURNS TRIGGER LANGUAGE plpgsql AS 'BEGIN RETURN NEW; END'",
        "CREATE TABLE t (a INTEGER)",
        "SET search_path TO app, public",
        "CREATE TRIGGER touched BEFORE UPDATE OF a ON t FOR EACH ROW " ++
            "WHEN (good(NEW.a)) EXECUTE FUNCTION touch('x')",
        "SET search_path TO ''",
    });
    defer session.deinit();
    try session.expect(
        "SELECT pg_get_triggerdef(oid) FROM pg_trigger",
        "CREATE TRIGGER touched BEFORE UPDATE OF a ON public.t FOR EACH ROW " ++
            "WHEN (app.good(NEW.a)) EXECUTE FUNCTION public.touch('x')",
    );
}

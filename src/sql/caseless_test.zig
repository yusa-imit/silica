//! CITEXT, the texts without case, where it is about more than answers. `testdata/citext.sql` and
//! the files beside it have those.

const std = @import("std");

const Session = @import("answer_test.zig").Session;

const Way = enum { index, table };

fn expectWay(session: *Session, way: Way, sql: []const u8, wanted: []const u8) !void {
    const before = session.db.index_scan_count;
    try session.expect(sql, wanted);
    const found: Way = if (session.db.index_scan_count > before) .index else .table;
    try std.testing.expectEqual(way, found);
}

test "an index of texts without case" {
    var session: Session = try .init(&.{
        "CREATE EXTENSION citext",
        "CREATE TABLE t (id INTEGER, mail CITEXT, name TEXT UNIQUE)",
        "INSERT INTO t SELECT n, 'User' || n || '@Example.com', 'Name' || n " ++
            "FROM generate_series(1, 500) n",
        "CREATE UNIQUE INDEX ON t (mail)",
    });
    defer session.deinit();
    const by_mail = "SELECT id FROM t WHERE mail ";
    try expectWay(&session, .index, by_mail ++ "= 'USER7@example.com'", "7");
    try expectWay(&session, .index, by_mail ++ "= 'user8@EXAMPLE.com'::citext", "8");
    const some = "IN ('USER9@example.com', 'user10@example.com') ORDER BY id";
    try expectWay(&session, .index, by_mail ++ some, "9;10");
    try expectWay(&session, .index, by_mail ++ "BETWEEN 'USER20@' AND 'user20@Z'", "20");
    // These compare two texts, in which case counts.
    try expectWay(&session, .table, by_mail ++ "= 'User7@Example.com'::text", "7");
    try expectWay(&session, .table, by_mail ++ "= 'user7@example.com'::text", "");
    const joined = "SELECT t.id FROM (VALUES ('USER3@EXAMPLE.COM'::citext)) v (a) " ++
        "JOIN t ON t.mail = v.a";
    try expectWay(&session, .index, joined, "3");
    // So does this, because the column is a TEXT.
    const by_name = "SELECT id FROM t WHERE name = 'name7'";
    try expectWay(&session, .index, by_name, "");
    try expectWay(&session, .index, by_name ++ "::citext", "");
    const taken = "INSERT INTO t VALUES (0, 'USER1@EXAMPLE.COM', 'x')";
    try session.expectError(error.UniqueConstraintViolation, taken);
    try session.run("UPDATE t SET mail = upper(mail) WHERE mail = 'user1@example.com'");
    const upper = "SELECT mail FROM t WHERE mail = 'user1@example.com'";
    try expectWay(&session, .index, upper, "USER1@EXAMPLE.COM");
    try session.run("ALTER TABLE t ALTER COLUMN mail TYPE TEXT");
    try expectWay(&session, .index, by_mail ++ "= 'user7@example.com'", "");
    try expectWay(&session, .index, by_mail ++ "= 'User7@Example.com'", "7");
}

test "the type goes with its extension" {
    var session: Session = try .init(&.{
        "CREATE EXTENSION citext",
        "CREATE TABLE t (id INTEGER, mail CITEXT, tags CITEXT[], " ++
            "low CITEXT GENERATED ALWAYS AS (lower(mail)) STORED, " ++
            "is_long BOOLEAN GENERATED ALWAYS AS (length(mail) > 9) STORED)",
        "INSERT INTO t VALUES (1, 'A', '{B}')",
        "CREATE INDEX ON t (mail)",
        "CREATE DOMAIN mail AS CITEXT CHECK (value ~ '@')",
        "CREATE TABLE other (id INTEGER, of_domain mail)",
        "INSERT INTO other VALUES (1, 'A@b')",
        "CREATE VIEW v AS SELECT id, mail FROM t",
    });
    defer session.deinit();
    const failure = try session.failureOf("DROP EXTENSION citext");
    try std.testing.expectEqualStrings("2BP01", failure.sqlstate);
    const text = "cannot drop extension citext because other objects depend on it";
    try std.testing.expectEqualStrings(text, failure.message);
    try session.expect("SELECT mail = 'a', low, is_long FROM t", "t|a|f");
    try session.run("DROP EXTENSION citext CASCADE");
    try session.expect("SELECT * FROM t", "1");
    try session.expect("SELECT * FROM other", "1");
    try session.expectError(error.AnalysisError, "SELECT * FROM v");
    const missing = try session.failureOf("SELECT 'a'::citext");
    try std.testing.expectEqualStrings("42704", missing.sqlstate);
    try session.run("CREATE EXTENSION citext");
    try session.expect("SELECT 'a'::citext = 'A'", "t");
}

test "a foreign key between a text with case and one without" {
    var session: Session = try .init(&.{
        "CREATE EXTENSION citext",
        "CREATE TABLE a (k CITEXT PRIMARY KEY)",
        "CREATE TABLE b (k TEXT PRIMARY KEY)",
    });
    defer session.deinit();
    for ([_][]const u8{
        "CREATE TABLE c (k TEXT REFERENCES a)",
        // PostgreSQL takes this one, and compares two texts for it.
        "CREATE TABLE c (k CITEXT REFERENCES b)",
    }) |sql| {
        const failure = try session.failureOf(sql);
        try std.testing.expectEqualStrings("42804", failure.sqlstate);
    }
}

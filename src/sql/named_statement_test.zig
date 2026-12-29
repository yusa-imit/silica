//! Statements that have a name, where the answers of PostgreSQL are not enough. See
//! `testdata/named_statement.sql` as well.

const std = @import("std");
const allocator = std.testing.allocator;

const Session = @import("answer_test.zig").Session;
const interrupt = @import("interrupt.zig");

test "the rows of EXECUTE stay when the statement loses its name" {
    var session: Session = try .init(&.{
        "PREPARE q (int) AS SELECT x AS n, 'row ' || x FROM generate_series(1, $1) x",
    });
    defer session.deinit();
    var result = try session.db.exec("EXECUTE q(3)");
    defer result.close(allocator);
    const rows = result.rows.?;
    var first = (try rows.next()).?;
    defer first.deinit();
    try std.testing.expectEqualStrings("n", first.columns[0]);
    try session.run("DEALLOCATE q");
    try session.run("PREPARE q AS SELECT 'something else that is longer than before'");
    for ([_][]const u8{ "row 2", "row 3" }) |text| {
        var row = (try rows.next()).?;
        defer row.deinit();
        try std.testing.expectEqualStrings(text, row.values[1].text);
    }
    try std.testing.expectEqual(null, try rows.next());
}

test "EXECUTE finds rows with an index" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)",
        "INSERT INTO t SELECT x, 'n' || x FROM generate_series(1, 2000) x",
        "CREATE INDEX t_name ON t (name)",
        "PREPARE by_id AS SELECT name FROM t WHERE id = $1",
        "PREPARE by_name AS SELECT id FROM t WHERE name = $1",
        "PREPARE by_list (int[]) AS SELECT count(*) FROM t WHERE id = ANY($1)",
    });
    defer session.deinit();
    interrupt.rows_until_stop = 200;
    defer interrupt.rows_until_stop = null;
    try session.expect("EXECUTE by_id(1500)", "n1500");
    try session.expect("EXECUTE by_name('n1700')", "1700");
    try session.expect("EXECUTE by_list('{5, 6, 1999, 3000}')", "3");
}

test "an argument of EXECUTE is computed once" {
    var session: Session = try .init(&.{
        "CREATE SEQUENCE s",
        "CREATE TABLE log (what TEXT)",
        "CREATE FUNCTION note(w TEXT) RETURNS INT LANGUAGE plpgsql AS " ++
            "$$ BEGIN INSERT INTO log VALUES (w); RETURN 7; END $$",
        "PREPARE q (int) AS SELECT $1, $1 + x FROM generate_series(1, 3) x",
    });
    defer session.deinit();
    try session.expect("EXECUTE q(nextval('s')::int)", "1|2;1|3;1|4");
    try session.expect("EXECUTE q(note('a'))", "7|8;7|9;7|10");
    try session.expect("SELECT currval('s'), (SELECT count(*) FROM log)", "1|1");
}

test "EXECUTE in a prepared statement of the library" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "PREPARE add AS INSERT INTO t SELECT coalesce(max(id), 0) + $1 FROM t RETURNING id",
    });
    defer session.deinit();
    var statement = try session.db.prepare(allocator, "EXECUTE add(5)");
    defer statement.close();
    for ([_]i64{ 5, 10, 15 }) |id| {
        var result = try statement.execute();
        defer result.close(allocator);
        var row = (try result.rows.?.next()).?;
        defer row.deinit();
        try std.testing.expectEqual(id, row.values[0].integer);
    }
    try std.testing.expectError(
        error.UnboundParameter,
        session.db.prepare(allocator, "EXECUTE add($1)"),
    );
}

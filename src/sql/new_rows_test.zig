//! Tests of tables and views that get more rows from a query than one batch has.

const std = @import("std");
const Session = @import("answer_test.zig").Session;

const setup = [_][]const u8{
    "CREATE TABLE a AS SELECT i AS id, 'n' || i AS name FROM generate_series(1, 2500) i",
};

test "a new table has all rows of its query" {
    var session = try Session.init(&setup);
    defer session.deinit();
    const all = "SELECT count(*), sum(id), min(name), max(name) FROM a";
    try session.expect(all, "2500|3126250|n1|n999");
    for ([_][]const u8{ "0", "1", "999", "1000", "1001", "2000", "2001" }) |count| {
        var buffer: [200]u8 = undefined;
        const make = "CREATE TABLE b AS SELECT * FROM a WHERE id <= {s}";
        try session.run(try std.fmt.bufPrint(&buffer, make, .{count}));
        try session.expect("SELECT count(*) FROM b", count);
        try session.expect("SELECT count(*) FROM a JOIN b USING (id, name)", count);
        try session.run("DROP TABLE b");
    }
}

test "a query that fails late leaves no table" {
    var session = try Session.init(&setup);
    defer session.deinit();
    const failing = "CREATE TABLE b AS SELECT 10 / (2400 - id) AS q FROM a";
    try session.expectError(error.DivisionByZero, failing);
    try session.expectError(error.AnalysisError, "SELECT count(*) FROM b");
    try session.run("BEGIN");
    try session.run("INSERT INTO a VALUES (2501, 'new')");
    try session.expectError(error.DivisionByZero, failing);
    try session.run("CREATE TABLE b AS SELECT id FROM a WHERE id > 1000");
    try session.run("COMMIT");
    try session.expect("SELECT count(*), max(id) FROM b", "1501|2501");
}

test "a materialized view has all rows of its query" {
    var session = try Session.init(&setup);
    defer session.deinit();
    try session.run("CREATE MATERIALIZED VIEW m AS SELECT * FROM a WHERE id > 7");
    try session.run("CREATE UNIQUE INDEX ON m (id)");
    try session.expect("SELECT count(*), min(id) FROM m", "2493|8");
    try session.run("DELETE FROM a WHERE id > 2200");
    try session.expect("SELECT count(*) FROM m", "2493");
    try session.run("REFRESH MATERIALIZED VIEW m");
    try session.expect("SELECT count(*), max(id) FROM m", "2193|2200");
    try session.expect("SELECT name FROM m WHERE id = 2100", "n2100");
    // One that fails leaves the rows as they were.
    try session.run("CREATE MATERIALIZED VIEW q AS SELECT 10 / (id - 2300) AS q FROM a");
    try session.run("INSERT INTO a VALUES (2300, 'zero')");
    try session.expectError(error.DivisionByZero, "REFRESH MATERIALIZED VIEW q");
    try session.expect("SELECT count(*) FROM q", "2200");
}

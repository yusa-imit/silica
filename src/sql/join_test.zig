//! The tables of FROM: commas, JOIN and parentheses. The answers are those of PostgreSQL 16.

const std = @import("std");
const allocator = std.testing.allocator;

const interrupt = @import("interrupt.zig");
const Session = @import("answer_test.zig").Session;

const tables = [_][]const u8{
    "CREATE TABLE a (x INTEGER)",
    "CREATE TABLE b (x INTEGER)",
    "CREATE TABLE c (x INTEGER)",
    "CREATE TABLE d (x INTEGER, list INTEGER[])",
    "INSERT INTO a VALUES (1), (2)",
    "INSERT INTO b VALUES (1)",
    "INSERT INTO c VALUES (1), (9)",
    "INSERT INTO d VALUES (1, '{1,2}'), (9, '{9}')",
};

test "a JOIN binds tighter than a comma" {
    var session = try Session.init(&tables);
    defer session.deinit();
    // The row of `c` without a partner in `b` comes with each row of `a`.
    try session.expect(
        "SELECT a.x, b.x, c.x FROM a, b RIGHT JOIN c ON b.x = c.x ORDER BY 1, 3",
        "1|1|1;1|NULL|9;2|1|1;2|NULL|9",
    );
    try session.expect(
        "SELECT a.x, b.x, c.x FROM a, b FULL JOIN c ON b.x = c.x ORDER BY 1, 3",
        "1|1|1;1|NULL|9;2|1|1;2|NULL|9",
    );
    try session.expect(
        "SELECT a.x, b.x, c.x FROM a, b LEFT JOIN c ON b.x = c.x ORDER BY 1, 3",
        "1|1|1;2|1|1",
    );
    try session.expect(
        "SELECT * FROM a JOIN b ON a.x = b.x, c RIGHT JOIN d ON c.x = d.x ORDER BY 3",
        "1|1|1|1|{1,2};1|1|9|9|{9}",
    );
    try session.expect("SELECT count(*) FROM a, d JOIN c ON d.x = c.x, b", "4");
    try session.expect("SELECT * FROM a, b, c WHERE a.x = b.x AND c.x = a.x", "1|1|1");
}

test "a condition of JOIN reads the tables that it joins" {
    var session = try Session.init(&tables);
    defer session.deinit();
    const err = error.AnalysisError;
    try session.expectError(err, "SELECT * FROM a, b JOIN c ON a.x = c.x");
    try session.expectError(err, "SELECT * FROM a, b RIGHT JOIN c ON a.x = c.x");
    try session.expectError(err, "SELECT * FROM a JOIN (b JOIN c ON a.x = c.x) ON true");
    try session.expect("SELECT * FROM a CROSS JOIN b JOIN c ON a.x = c.x", "1|1|1");
    // The names are those of one FROM all the same.
    try session.expectError(err, "SELECT * FROM a, (b JOIN a ON true)");
    try session.expectError(err, "SELECT x FROM a, (b CROSS JOIN c)");
}

test "tables in parentheses are joined first" {
    var session = try Session.init(&tables);
    defer session.deinit();
    try session.expect(
        "SELECT * FROM a LEFT JOIN (b JOIN c ON b.x = c.x) ON a.x = b.x ORDER BY 1",
        "1|1|1;2|NULL|NULL",
    );
    try session.expect(
        "SELECT * FROM a LEFT JOIN (b JOIN c ON b.x = c.x + 100) ON a.x = b.x ORDER BY 1",
        "1|NULL|NULL;2|NULL|NULL",
    );
    try session.expect(
        "SELECT * FROM a FULL JOIN (b FULL JOIN c ON b.x = c.x) ON a.x = c.x ORDER BY 1, 3",
        "1|1|1;2|NULL|NULL;NULL|NULL|9",
    );
    try session.expect(
        "SELECT * FROM (a LEFT JOIN b ON a.x = b.x) JOIN c ON coalesce(b.x, 9) = c.x ORDER BY 1",
        "1|1|1;2|NULL|9",
    );
    try session.expect(
        "SELECT * FROM ((a CROSS JOIN b) CROSS JOIN c) ORDER BY 1, 3",
        "1|1|1;1|1|9;2|1|1;2|1|9",
    );
    try session.expect("SELECT count(*) FROM a, (b CROSS JOIN c)", "4");
    try session.expectError(error.ParseError, "SELECT * FROM (a)");
    try session.expectError(error.ParseError, "SELECT * FROM ()");
    try session.expectError(error.ParseError, "SELECT * FROM (a JOIN b ON true");
}

test "a table that reads the row before it stays on the right of it" {
    var session = try Session.init(&tables);
    defer session.deinit();
    try session.expect(
        "SELECT d.x, u.u, c.x FROM d, LATERAL unnest(d.list) AS u JOIN c ON true " ++
            "ORDER BY 1, 2, 3",
        "1|1|1;1|1|9;1|2|1;1|2|9;9|9|1;9|9|9",
    );
}

test "a view with joins in parentheses, and a query that reads itself in one" {
    var session = try Session.init(&tables);
    defer session.deinit();
    try session.run(
        "CREATE VIEW v AS SELECT a.x AS p, c.x AS q FROM a, b RIGHT JOIN c ON b.x = c.x",
    );
    try session.expect("SELECT * FROM v ORDER BY 1, 2", "1|1;1|9;2|1;2|9");
    try session.expectError(error.ViewNotUpdatable, "DELETE FROM v");
    try session.expect(
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL " ++
            "SELECT r.n + 1 FROM (r CROSS JOIN b) WHERE r.n < 3) SELECT n FROM r ORDER BY n",
        "1;2;3",
    );
    try session.expectError(
        error.AnalysisError,
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL " ++
            "SELECT 2 FROM a LEFT JOIN (r CROSS JOIN b) ON a.x = r.n) SELECT n FROM r",
    );
}

test "ALL in an aggregate is what it does anyway" {
    var session = try Session.init(&tables);
    defer session.deinit();
    try session.run("INSERT INTO a VALUES (2), (NULL)");
    try session.expect("SELECT count(ALL x), count(DISTINCT x), sum(ALL (x)) FROM a", "3|2|5");
}

test "the columns of * have the order of FROM, whatever the order of the joins" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE TABLE b (id INTEGER PRIMARY KEY, y INTEGER)",
        "CREATE TABLE c (id INTEGER PRIMARY KEY, x INTEGER, y INTEGER)",
        "CREATE TABLE d (z INTEGER, id INTEGER)",
        "CREATE TABLE copy (a INTEGER, b INTEGER, c INTEGER, d INTEGER, e INTEGER, f " ++
            "INTEGER, g INTEGER)",
        "INSERT INTO a VALUES (1, 10), (2, 11)",
        "INSERT INTO b VALUES (3, 20), (4, 21)",
        "INSERT INTO c VALUES (5, 10, 20), (6, 11, 21)",
        "INSERT INTO d VALUES (7, 1), (8, 2)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT * FROM a, b, c WHERE a.x = c.x AND c.y = b.y ORDER BY a.id",
        "1|10|3|20|5|10|20;2|11|4|21|6|11|21",
    );
    try session.expect(
        "SELECT * FROM a, b, c WHERE a.x = c.x AND c.y = b.y ORDER BY 1 DESC",
        "2|11|4|21|6|11|21;1|10|3|20|5|10|20",
    );
    try session.expect(
        "SELECT *, b.y - a.x FROM a, b, c WHERE a.x = c.x AND c.y = b.y AND b.y > 20",
        "2|11|4|21|6|11|21|10",
    );
    try session.expect(
        "SELECT c.*, * FROM a, b, c WHERE a.x = c.x AND c.y = b.y AND a.id = 1",
        "5|10|20|1|10|3|20|5|10|20",
    );
    try session.expect(
        "SELECT * FROM a CROSS JOIN b JOIN c ON a.x = c.x AND c.y = b.y ORDER BY a.id",
        "1|10|3|20|5|10|20;2|11|4|21|6|11|21",
    );
    try session.expect(
        "SELECT * FROM a, b, c, d WHERE a.x = c.x AND c.y = b.y AND d.id = a.id ORDER BY a.id",
        "1|10|3|20|5|10|20|7|1;2|11|4|21|6|11|21|8|2",
    );
    try session.expect(
        "SELECT * FROM d, b, a, c WHERE a.x = c.x AND c.y = b.y AND d.id = a.id ORDER BY a.id",
        "7|1|3|20|1|10|5|10|20;8|2|4|21|2|11|6|11|21",
    );
    try session.run("INSERT INTO copy SELECT * FROM a, b, c WHERE a.x = c.x AND c.y = b.y");
    try session.expect("SELECT * FROM copy ORDER BY 1", "1|10|3|20|5|10|20;2|11|4|21|6|11|21");
    try session.run("CREATE TABLE made AS SELECT * FROM (SELECT * FROM a, b, c WHERE a.x " ++
        "= c.x AND c.y = b.y) q (i, j, k, l, m, n, o)");
    try session.expect(
        "SELECT i, j, k, l, m, n, o FROM made ORDER BY i",
        "1|10|3|20|5|10|20;2|11|4|21|6|11|21",
    );
    try session.expect(
        "SELECT q.* FROM (SELECT 0) z, LATERAL (SELECT * FROM a, b, c WHERE a.x = c.x " ++
            "AND c.y = b.y) q ORDER BY 1",
        "1|10|3|20|5|10|20;2|11|4|21|6|11|21",
    );
    try session.expect(
        "SELECT * FROM d LEFT JOIN (a CROSS JOIN b JOIN c ON a.x = c.x AND c.y = b.y) ON " ++
            "d.id = a.id AND a.id = 2 ORDER BY z",
        "7|1|NULL|NULL|NULL|NULL|NULL|NULL|NULL;8|2|2|11|4|21|6|11|21",
    );
    try session.expect(
        "SELECT * FROM a, (SELECT 1 AS n, 2 AS n) p, b, c WHERE a.x = c.x AND c.y = b.y " ++
            "ORDER BY a.id",
        "1|10|1|2|3|20|5|10|20;2|11|1|2|4|21|6|11|21",
    );
    try session.expect(
        "SELECT count(*), max(b.y) FROM a, b, c WHERE a.x = c.x AND c.y = b.y",
        "2|21",
    );
    try session.expect(
        "SELECT a.id, (SELECT a.x + b.y + c.id) FROM a, b, c WHERE a.x = c.x AND c.y = " ++
            "b.y ORDER BY 1",
        "1|35;2|38",
    );
    try session.expect("SELECT * FROM a, b, c WHERE a.x = c.x AND c.y = b.y AND false", "");
    try session.expect(
        "WITH q AS (SELECT * FROM a, b, c WHERE a.x = c.x AND c.y = b.y) SELECT * FROM q " ++
            "ORDER BY 1",
        "1|10|3|20|5|10|20;2|11|4|21|6|11|21",
    );
}

test "a join on a computed value does not compare all pairs" {
    var session: Session = try .init(&.{
        "CREATE TABLE a (id INTEGER, x TEXT)",
        "CREATE TABLE b (id INTEGER, y TEXT, n INTEGER)",
        "INSERT INTO a SELECT n, CASE WHEN n = 7 THEN 'x7' ELSE n::text END " ++
            "FROM generate_series(1, 500) n",
        "INSERT INTO b SELECT n, n::varchar, n + 1 FROM generate_series(1, 500) n",
        "CREATE FUNCTION same(n INTEGER) RETURNS INTEGER LANGUAGE sql IMMUTABLE AS 'SELECT n'",
        "CREATE FUNCTION other(n INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT n'",
    });
    defer session.deinit();
    const cases = [_]struct { []const u8, ?[]const u8 }{
        .{ "a JOIN b ON upper(a.x) = upper(b.y)", "499" },
        .{ "a, b WHERE upper(a.x) = upper(b.y)", "499" },
        .{ "a LEFT JOIN b ON a.id * 2 = b.n AND a.x <> b.y", "500" },
        .{ "a FULL JOIN b ON a.id = b.n - 1", "500" },
        .{ "a JOIN b ON same(a.id) = b.n", "499" },
        // Another call could have another result.
        .{ "a JOIN b ON other(a.id) = b.n", null },
        .{ "a JOIN b ON (SELECT a.id) = b.n", null },
        // Only the row with 'x7' is compared with all others.
        .{ "a LEFT JOIN b ON a.id <> 7 AND a.x::INTEGER = b.n", "500" },
        .{ "a LEFT JOIN b ON b.id <> 7 AND a.id = nullif(b.y, '7')::INTEGER", "500" },
    };
    for (cases) |case| {
        errdefer std.debug.print("{s}\n", .{case[0]});
        const sql = try std.mem.concat(allocator, u8, &.{ "SELECT count(*) FROM ", case[0] });
        defer allocator.free(sql);
        interrupt.rows_until_stop = 20_000;
        defer interrupt.rows_until_stop = null;
        const wanted = case[1] orelse {
            try session.expectError(error.Stopped, sql);
            continue;
        };
        try session.expect(sql, wanted);
    }
}

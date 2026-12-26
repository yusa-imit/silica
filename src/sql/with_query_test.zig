//! WITH queries, also those that read themselves. Checked against the answers of PostgreSQL 16.

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;

const setup = [_][]const u8{
    "CREATE TABLE e (a INTEGER, b INTEGER)",
    "INSERT INTO e VALUES (1, 2), (2, 3), (3, 1), (1, 4), (4, 5), (2, 5)",
    "CREATE TABLE p (id INTEGER, boss INTEGER, name TEXT, pay NUMERIC)",
    "INSERT INTO p VALUES (1, NULL, 'ann', 10), (2, 1, 'bob', 5.5), (3, 1, 'cy', 5), (4, " ++
        "2, 'di', 3), (5, 4, 'ed', 1), (6, 99, 'fay', 2)",
};

fn expectAnswers(cases: []const struct { []const u8, anyerror![]const u8 }) !void {
    var session: Session = try .init(&setup);
    defer session.deinit();
    for (cases) |case| {
        if (case[1]) |rows|
            try session.expect(case[0], rows)
        else |err|
            try session.expectError(err, case[0]);
    }
}

test "a query that reads itself goes on until it finds no more rows" {
    try expectAnswers(&.{
        .{
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT n FROM " ++
                "r LIMIT 5",
            "1;2;3;4;5",
        },
        .{
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < " ++
                "20000) SELECT count(*), sum(n) FROM r",
            "20000|200010000",
        },
        .{
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION SELECT (n % 3) + 1 FROM r) SELECT n " ++
                "FROM r ORDER BY n",
            "1;2;3",
        },
        .{
            "WITH RECURSIVE r(n) AS (SELECT a FROM e WHERE a = 1 UNION SELECT e.b FROM r " ++
                "JOIN e ON e.a = r.n) SELECT n FROM r ORDER BY n",
            "1;2;3;4;5",
        },
        .{
            "WITH RECURSIVE r(n) AS (SELECT a FROM e WHERE a = 1 UNION SELECT e.b FROM e, " ++
                "r WHERE e.a = r.n) SELECT n FROM r ORDER BY n",
            "1;2;3;4;5",
        },
        .{
            "WITH RECURSIVE r(n) AS (SELECT NULL UNION SELECT NULL FROM r) SELECT count(*) " ++
                "FROM r",
            "1",
        },
        .{ "WITH RECURSIVE r(n) AS (SELECT 1 UNION SELECT 1) SELECT n FROM r", "1" },
        .{ "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT 1) SELECT n FROM r", "1;1" },
        .{ "WITH RECURSIVE r AS (SELECT 5 AS n) SELECT n FROM r", "5" },
        .{
            "WITH RECURSIVE r(n) AS (SELECT a FROM e UNION ALL SELECT n + 10 FROM r WHERE " ++
                "n < 20) SELECT count(*), max(n) FROM r",
            "18|24",
        },
        .{
            "WITH RECURSIVE r(n) AS (SELECT a FROM e WHERE a > 100 UNION ALL SELECT n + 1 " ++
                "FROM r) SELECT count(*) FROM r",
            "0",
        },
        .{
            "WITH RECURSIVE a(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM a WHERE n < 3), " ++
                "b(m) AS (SELECT n FROM a UNION ALL SELECT m * 10 FROM b WHERE m < 100) SELECT " ++
                "m FROM b ORDER BY m",
            "1;2;3;10;20;30;100;200;300",
        },
        .{
            "WITH RECURSIVE a(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM a WHERE n < 3) " ++
                "SELECT x.n, y.n FROM a x JOIN a y ON y.n = x.n + 1 ORDER BY 1",
            "1|2;2|3",
        },
        .{
            "WITH RECURSIVE r(n) AS (SELECT 1.0 UNION ALL SELECT n + 1 FROM r WHERE n < 3) " ++
                "SELECT n FROM r",
            "1.0;2.0;3.0",
        },
        .{
            "WITH RECURSIVE r(s) AS (SELECT 'a' UNION ALL SELECT s || 'b' FROM r WHERE " ++
                "length(s) < 4) SELECT s FROM r",
            "a;ab;abb;abbb",
        },
        .{
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < " ++
                "(SELECT max(b) FROM e)) SELECT n FROM r",
            "1;2;3;4;5",
        },
        .{
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 5) " ++
                "SELECT n FROM r ORDER BY n DESC LIMIT 2 OFFSET 1",
            "4;3",
        },
        .{
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT n FROM " ++
                "r WHERE n % 5 = 0 LIMIT 3",
            "5;10;15",
        },
        .{
            "WITH RECURSIVE r(n, d) AS (SELECT a, 0 FROM e WHERE a = 1 UNION ALL SELECT " ++
                "e.b, d + 1 FROM r JOIN e ON e.a = r.n WHERE d < 4) SELECT n, d FROM r ORDER " ++
                "BY d, n",
            "1|0;1|0;2|1;2|1;4|1;4|1;3|2;3|2;5|2;5|2;5|2;5|2;1|3;1|3;2|4;2|4;4|4;4|4",
        },
        .{
            "WITH RECURSIVE t AS (SELECT id, name, 0 AS depth, name AS way FROM p WHERE " ++
                "boss IS NULL UNION ALL SELECT p.id, p.name, t.depth + 1, t.way || '/' || " ++
                "p.name FROM p JOIN t ON p.boss = t.id) SELECT * FROM t ORDER BY way",
            "1|ann|0|ann;2|bob|1|ann/bob;4|di|2|ann/bob/di;5|ed|3|ann/bob/di/ed;" ++
                "3|cy|1|ann/cy",
        },
        .{
            "WITH RECURSIVE t AS (SELECT id, pay FROM p WHERE id = 2 UNION ALL SELECT " ++
                "p.id, p.pay FROM p JOIN t ON p.boss = t.id) SELECT sum(pay), count(*) FROM t",
            "9.5|3",
        },
        .{
            "WITH RECURSIVE t AS (SELECT id, pay FROM p WHERE id = 2 UNION ALL SELECT " ++
                "p.id, t.pay + p.pay FROM p, t WHERE p.boss = t.id) SELECT * FROM t ORDER BY 1",
            "2|5.5;4|8.5;5|9.5",
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT q.id " ++
                "FROM (SELECT p.id FROM p JOIN t ON p.boss = t.id) q) SELECT id FROM t ORDER " ++
                "BY 1",
            "1;2;3;4;5",
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT p.id " ++
                "FROM t LEFT JOIN p ON p.boss = t.id WHERE p.id IS NOT NULL) SELECT id FROM t " ++
                "ORDER BY 1",
            "1;2;3;4;5",
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT p.id " ++
                "FROM p RIGHT JOIN t ON p.boss = t.id WHERE p.id IS NOT NULL) SELECT id FROM t " ++
                "ORDER BY 1",
            "1;2;3;4;5",
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT id " ++
                "FROM p WHERE id = 6 UNION ALL SELECT p.id FROM p JOIN t ON p.boss = t.id) " ++
                "SELECT id FROM t ORDER BY 1",
            "1;2;3;4;5;6",
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION SELECT id FROM p " ++
                "WHERE id = 1 UNION ALL SELECT p.id FROM p JOIN t ON p.boss = t.id) SELECT id " ++
                "FROM t ORDER BY 1",
            "1;2;3;4;5",
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT p.id " ++
                "FROM p JOIN t ON p.boss = t.id GROUP BY p.id) SELECT id FROM t ORDER BY 1",
            "1;2;3;4;5",
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT " ++
                "DISTINCT p.id FROM p JOIN t ON p.boss = t.id) SELECT id FROM t ORDER BY 1",
            "1;2;3;4;5",
        },
        .{
            "WITH RECURSIVE t(id, k) AS (SELECT id, boss FROM p WHERE id = 1 UNION ALL " ++
                "SELECT p.id, row_number() OVER (ORDER BY p.id DESC) FROM p JOIN t ON p.boss = " ++
                "t.id) SELECT * FROM t ORDER BY 1",
            "1|NULL;2|2;3|1;4|1;5|1",
        },
        .{
            "WITH RECURSIVE t(id, pay) AS (SELECT id, pay FROM p WHERE id = 1 UNION ALL " ++
                "SELECT p.id, p.id FROM p JOIN t ON p.boss = t.id) SELECT id, pay / 4 FROM t " ++
                "ORDER BY 1",
            "1|2.5000000000000000;2|0.50000000000000000000;3|0.75000000000000000000;" ++
                "4|1.00000000000000000000;5|1.2500000000000000",
        },
        .{
            "WITH RECURSIVE t(d) AS (SELECT CAST('2024-01-30' AS DATE) UNION ALL SELECT d " ++
                "+ 1 FROM t WHERE d < '2024-02-02') SELECT d FROM t",
            "2024-01-30;2024-01-31;2024-02-01;2024-02-02",
        },
        .{
            "WITH RECURSIVE t(d) AS (SELECT '2024-01-30' UNION ALL SELECT d || 'x' FROM t " ++
                "WHERE length(d) < 12) SELECT d FROM t",
            "2024-01-30;2024-01-30x;2024-01-30xx",
        },
        .{
            "WITH RECURSIVE f(a, b) AS (SELECT CAST(0 AS INTEGER), CAST(1 AS INTEGER) " ++
                "UNION ALL SELECT b, a + b FROM f WHERE b < 100) SELECT a FROM f",
            "0;1;1;2;3;5;8;13;21;34;55;89",
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT p.id " ++
                "FROM p JOIN t ON p.boss = t.id) SELECT p.name FROM p JOIN t ON t.id = p.id " ++
                "ORDER BY 1",
            "ann;bob;cy;di;ed",
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT p.id " ++
                "FROM p JOIN t ON p.boss = t.id) SELECT x.id, y.id FROM t x LEFT JOIN t y ON " ++
                "y.id = x.id + 3 ORDER BY 1",
            "1|4;2|5;3|NULL;4|NULL;5|NULL",
        },
    });
}

test "CYCLE ends the way of a row that comes again" {
    try expectAnswers(&.{
        .{
            "WITH RECURSIVE r(id) AS (SELECT DISTINCT a FROM e WHERE a = 1 UNION ALL " ++
                "SELECT e.b FROM r JOIN e ON e.a = r.id) CYCLE id SET is_cycle USING path " ++
                "SELECT id, is_cycle FROM r ORDER BY 1, 2",
            "1|f;1|t;2|f;3|f;4|f;5|f;5|f",
        },
        .{
            "WITH RECURSIVE r(id) AS (SELECT DISTINCT a FROM e WHERE a = 1 UNION ALL " ++
                "SELECT e.b FROM r JOIN e ON e.a = r.id) CYCLE id SET is_cycle TO 'Y' DEFAULT " ++
                "'N' USING path SELECT id, is_cycle, path FROM r ORDER BY 3",
            "1|N|{(1)};2|N|{(1),(2)};3|N|{(1),(2),(3)};1|Y|{(1),(2),(3),(1)};" ++
                "5|N|{(1),(2),(5)};4|N|{(1),(4)};5|N|{(1),(4),(5)}",
        },
        .{
            "WITH RECURSIVE r(id) AS (SELECT DISTINCT a FROM e WHERE a = 1 UNION SELECT " ++
                "e.b FROM r JOIN e ON e.a = r.id) CYCLE id SET is_cycle USING path SELECT id, " ++
                "is_cycle FROM r ORDER BY 1, 2",
            "1|f;1|t;2|f;3|f;4|f;5|f;5|f",
        },
        .{
            "WITH RECURSIVE r(id, x) AS (SELECT DISTINCT a, 'a, \"q\"' FROM e WHERE a = 1 " ++
                "UNION ALL SELECT e.b, x FROM r JOIN e ON e.a = r.id) CYCLE id, x SET is_cycle " ++
                "USING path SELECT path FROM r ORDER BY 1",
            "{\"(1,\\\"a, \\\"\\\"q\\\"\\\"\\\")\"};{\"(1,\\\"a, " ++
                "\\\"\\\"q\\\"\\\"\\\")\",\"(2,\\\"a, \\\"\\\"q\\\"\\\"\\\")\"};{\"(1,\\\"a, " ++
                "\\\"\\\"q\\\"\\\"\\\")\",\"(2,\\\"a, \\\"\\\"q\\\"\\\"\\\")\",\"(3,\\\"a, " ++
                "\\\"\\\"q\\\"\\\"\\\")\"};{\"(1,\\\"a, \\\"\\\"q\\\"\\\"\\\")\",\"(2,\\\"a, " ++
                "\\\"\\\"q\\\"\\\"\\\")\",\"(3,\\\"a, \\\"\\\"q\\\"\\\"\\\")\",\"(1,\\\"a, " ++
                "\\\"\\\"q\\\"\\\"\\\")\"};{\"(1,\\\"a, \\\"\\\"q\\\"\\\"\\\")\",\"(2,\\\"a, " ++
                "\\\"\\\"q\\\"\\\"\\\")\",\"(5,\\\"a, \\\"\\\"q\\\"\\\"\\\")\"};{\"(1,\\\"a, " ++
                "\\\"\\\"q\\\"\\\"\\\")\",\"(4,\\\"a, \\\"\\\"q\\\"\\\"\\\")\"};{\"(1,\\\"a, " ++
                "\\\"\\\"q\\\"\\\"\\\")\",\"(4,\\\"a, \\\"\\\"q\\\"\\\"\\\")\",\"(5,\\\"a, " ++
                "\\\"\\\"q\\\"\\\"\\\")\"}",
        },
        .{
            "WITH RECURSIVE r(id, x) AS (SELECT DISTINCT a, NULL FROM e WHERE a = 1 UNION " ++
                "ALL SELECT e.b, x FROM r JOIN e ON e.a = r.id) CYCLE id, x SET is_cycle USING " ++
                "path SELECT path FROM r ORDER BY 1",
            "{\"(1,)\"};{\"(1,)\",\"(2,)\"};{\"(1,)\",\"(2,)\",\"(3,)\"};" ++
                "{\"(1,)\",\"(2,)\",\"(3,)\",\"(1,)\"};{\"(1,)\",\"(2,)\",\"(5,)\"};" ++
                "{\"(1,)\",\"(4,)\"};{\"(1,)\",\"(4,)\",\"(5,)\"}",
        },
        .{
            "WITH RECURSIVE r(id) AS (SELECT a FROM e UNION ALL SELECT e.b FROM r JOIN e " ++
                "ON e.a = r.id) CYCLE id SET is_cycle USING path SELECT count(*), sum(id) FROM " ++
                "r WHERE NOT is_cycle",
            "32|109",
        },
        .{
            "WITH RECURSIVE r(id) AS (SELECT a FROM e UNION ALL SELECT e.b FROM r JOIN e " ++
                "ON e.a = r.id) CYCLE nope SET is_cycle USING path SELECT count(*) FROM r",
            error.AnalysisError,
        },
        .{
            "WITH RECURSIVE r(id) AS (SELECT a FROM e UNION ALL SELECT e.b FROM r JOIN e " ++
                "ON e.a = r.id) CYCLE id SET id USING path SELECT count(*) FROM r",
            error.AnalysisError,
        },
        .{
            "WITH RECURSIVE r(id) AS (SELECT a FROM e) CYCLE id SET is_cycle USING path " ++
                "SELECT count(*) FROM r",
            error.AnalysisError,
        },
    });
}

test "what a query that reads itself cannot have" {
    try expectAnswers(&.{
        .{
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1.5 FROM r WHERE n < 3) " ++
                "SELECT n FROM r",
            error.TypeMismatch,
        },
        .{
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT max(n) + 1 FROM r) SELECT n " ++
                "FROM r",
            error.AnalysisError,
        },
        .{
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT x.n + 1 FROM r x, r y WHERE " ++
                "x.n < 3) SELECT n FROM r",
            error.AnalysisError,
        },
        .{
            "WITH RECURSIVE r(n) AS (SELECT n + 1 FROM r UNION ALL SELECT 1) SELECT n FROM " ++
                "r",
            error.AnalysisError,
        },
        .{
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r LIMIT 5) " ++
                "SELECT n FROM r",
            error.AnalysisError,
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT q.m " ++
                "FROM (SELECT max(id) AS m FROM t) q WHERE q.m < 5) SELECT id FROM t ORDER BY 1",
            error.AnalysisError,
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT p.id " ++
                "FROM p LEFT JOIN t ON p.boss = t.id) SELECT id FROM t ORDER BY 1",
            error.AnalysisError,
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT p.id " ++
                "FROM t RIGHT JOIN p ON p.boss = t.id) SELECT id FROM t ORDER BY 1",
            error.AnalysisError,
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT p.id " ++
                "FROM p FULL JOIN t ON p.boss = t.id) SELECT id FROM t ORDER BY 1",
            error.AnalysisError,
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT id " ++
                "FROM p WHERE boss IN (SELECT id FROM t)) SELECT id FROM t ORDER BY 1",
            error.AnalysisError,
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT p.id " ++
                "FROM p JOIN t ON p.boss = t.id UNION ALL SELECT p.id FROM p JOIN t ON p.boss " ++
                "= t.id) SELECT id FROM t ORDER BY 1",
            error.AnalysisError,
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT p.id " ++
                "FROM p JOIN t ON p.boss = t.id EXCEPT SELECT 4) SELECT id FROM t ORDER BY 1",
            error.AnalysisError,
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p EXCEPT SELECT p.id FROM p JOIN t ON " ++
                "p.boss = t.id) SELECT id FROM t ORDER BY 1",
            error.AnalysisError,
        },
        .{ "WITH RECURSIVE t(id) AS (SELECT id FROM t) SELECT id FROM t", error.AnalysisError },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT p.id " ++
                "FROM p JOIN t ON p.boss = t.id ORDER BY 1) SELECT id FROM t",
            error.AnalysisError,
        },
        .{
            "WITH RECURSIVE t(id) AS (SELECT id FROM p WHERE id = 1 UNION ALL SELECT p.id " ++
                "FROM p JOIN t ON p.boss = t.id LIMIT 2) SELECT id FROM t",
            error.AnalysisError,
        },
        .{ "WITH c(x, y) AS (SELECT id FROM p) SELECT * FROM c", error.AnalysisError },
        .{ "WITH a AS (SELECT 1 AS x), a AS (SELECT 2 AS x) SELECT x FROM a", error.AnalysisError },
    });
}

test "the rows of a WITH query are the same wherever it is named" {
    try expectAnswers(&.{
        .{ "WITH c AS (SELECT a FROM e) SELECT count(*) FROM c x, c y", "36" },
        .{ "WITH c AS (SELECT 1 / 0 AS x) SELECT 5", "5" },
        .{
            "WITH c(x) AS (SELECT a FROM e), d AS (SELECT x FROM c WHERE x > 1) SELECT " ++
                "count(*) FROM d",
            "4",
        },
        .{ "WITH e AS (SELECT 7 AS a) SELECT a FROM e", "7" },
        .{
            "WITH big AS (SELECT a FROM e WHERE a > 1), small AS (SELECT a FROM big WHERE " ++
                "a < 4) SELECT x.a, count(*) FROM big x, small y GROUP BY x.a ORDER BY 1",
            "2|6;3|3;4|3",
        },
        .{
            "WITH one AS (SELECT 1 AS n UNION ALL SELECT 2), two AS (SELECT n FROM one " ++
                "UNION SELECT n + 1 FROM one) SELECT * FROM two ORDER BY 1",
            "1;2;3",
        },
        .{ "WITH p AS (SELECT id FROM p WHERE id < 3) SELECT count(*) FROM p", "2" },
        .{ "WITH c AS (SELECT id FROM p) SELECT 1 FROM c LIMIT 0", "" },
        .{ "WITH c AS (SELECT id FROM p ORDER BY id DESC LIMIT 2) SELECT * FROM c", "6;5" },
        .{ "WITH c(x) AS (SELECT id, name FROM p WHERE id = 1) SELECT * FROM c", "1|ann" },
    });
}

test "a recursion without an end is an error" {
    var session: Session = try .init(&setup);
    defer session.deinit();
    session.db.recursion_rows_max = 5000;
    const endless = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT ";
    try session.expectError(error.RecursionTooLong, endless ++ "count(*) FROM r");
    try session.expect(endless ++ "n FROM r LIMIT 3", "1;2;3");
    try session.expect(
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 5000) " ++
            "SELECT count(*), sum(n) FROM r",
        "5000|12502500",
    );
}

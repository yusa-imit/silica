//! `JOIN ... USING` and `NATURAL JOIN`. The answers are those of PostgreSQL 16.

const Session = @import("answer_test.zig").Session;

test "USING makes one column of two" {
    var session = try Session.init(&.{
        "CREATE TABLE a (x INTEGER, id INTEGER, k TEXT)",
        "CREATE TABLE b (k TEXT, id INTEGER, y INTEGER)",
        "CREATE TABLE c (id INTEGER, z INTEGER)",
        "INSERT INTO a VALUES (10, 1, 'p'), (20, 2, 'q'), (30, 3, 'r')",
        "INSERT INTO b VALUES ('p', 1, 100), ('z', 2, 200), ('s', 4, 400)",
        "INSERT INTO c VALUES (1, 7), (2, 8), (4, 9), (5, 5)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT * FROM a JOIN b USING (id) ORDER BY 1",
        "1|10|p|p|100;2|20|q|z|200",
    );
    try session.expect("SELECT * FROM a JOIN b USING (id, k)", "1|p|10|100");
    try session.expect("SELECT * FROM a JOIN b USING (k, id)", "p|1|10|100");
    try session.expect(
        "SELECT * FROM a LEFT JOIN b USING (id) ORDER BY id",
        "1|10|p|p|100;2|20|q|z|200;3|30|r|NULL|NULL",
    );
    try session.expect(
        "SELECT * FROM a RIGHT JOIN b USING (id) ORDER BY id",
        "1|10|p|p|100;2|20|q|z|200;4|NULL|NULL|s|400",
    );
    try session.expect(
        "SELECT * FROM a FULL JOIN b USING (id) ORDER BY id",
        "1|10|p|p|100;2|20|q|z|200;3|30|r|NULL|NULL;4|NULL|NULL|s|400",
    );
    try session.expect(
        "SELECT id, a.id, b.id, a.k, b.k FROM a FULL JOIN b USING (id) ORDER BY 1",
        "1|1|1|p|p;2|2|2|q|z;3|3|NULL|r|NULL;4|NULL|4|NULL|s",
    );
    try session.expect(
        "SELECT id, a.id, b.id FROM a RIGHT JOIN b USING (id) ORDER BY 1 DESC",
        "4|NULL|4;2|2|2;1|1|1",
    );
    try session.expect(
        "SELECT a.*, b.* FROM a FULL JOIN b USING (id) ORDER BY coalesce(a.id, b.id)",
        "10|1|p|p|1|100;20|2|q|z|2|200;30|3|r|NULL|NULL|NULL;NULL|NULL|NULL|s|4|400",
    );
    try session.expect(
        "SELECT b.*, * FROM a FULL JOIN b USING (id, k) ORDER BY 4, 5",
        "p|1|100|1|p|10|100;NULL|NULL|NULL|2|q|20|NULL;z|2|200|2|z|NULL|200;" ++
            "NULL|NULL|NULL|3|r|30|NULL;s|4|400|4|s|NULL|400",
    );
    try session.expect("SELECT count(*), sum(id), min(y) FROM a JOIN b USING (id)", "2|3|100");
    try session.expect(
        "SELECT id, count(*) FROM a FULL JOIN b USING (id) GROUP BY id HAVING id > 1 ORDER BY id",
        "2|1;3|1;4|1",
    );
    try session.expect(
        "SELECT id FROM a FULL JOIN b USING (id) WHERE id >= 3 ORDER BY id",
        "3;4",
    );
    try session.expect(
        "SELECT id + 1 AS next, x FROM a LEFT JOIN b USING (id) WHERE y IS NULL",
        "4|30",
    );
    try session.expect(
        "SELECT * FROM a JOIN b USING (id) JOIN c USING (id) ORDER BY id",
        "1|10|p|p|100|7;2|20|q|z|200|8",
    );
    try session.expect(
        "SELECT * FROM a FULL JOIN b USING (id) FULL JOIN c USING (id) ORDER BY id",
        "1|10|p|p|100|7;2|20|q|z|200|8;3|30|r|NULL|NULL|NULL;4|NULL|NULL|s|400|9;" ++
            "5|NULL|NULL|NULL|NULL|5",
    );
    try session.expect(
        "SELECT * FROM a RIGHT JOIN b USING (id) LEFT JOIN c USING (id) ORDER BY id",
        "1|10|p|p|100|7;2|20|q|z|200|8;4|NULL|NULL|s|400|9",
    );
    try session.expect(
        "SELECT * FROM a LEFT JOIN (b FULL JOIN c USING (id)) USING (id) ORDER BY id",
        "1|10|p|p|100|7;2|20|q|z|200|8;3|30|r|NULL|NULL|NULL",
    );
    try session.expect(
        "SELECT * FROM (a FULL JOIN b USING (id)) JOIN (SELECT id, z FROM c) q USING " ++
            "(id) ORDER BY id",
        "1|10|p|p|100|7;2|20|q|z|200|8;4|NULL|NULL|s|400|9",
    );
    try session.expect(
        "SELECT id, a.id, b.id, c.id FROM a FULL JOIN b USING (id) FULL JOIN c USING " ++
            "(id) ORDER BY 1",
        "1|1|1|1;2|2|2|2;3|3|NULL|NULL;4|NULL|4|4;5|NULL|NULL|5",
    );
    try session.expect(
        "SELECT * FROM c, a JOIN b USING (id) WHERE c.id = b.id ORDER BY c.id",
        "1|7|1|10|p|p|100;2|8|2|20|q|z|200",
    );
    try session.expect(
        "SELECT * FROM c, a FULL JOIN b USING (id) WHERE c.id = b.id ORDER BY c.id",
        "1|7|1|10|p|p|100;2|8|2|20|q|z|200;4|9|4|NULL|NULL|s|400",
    );
    try session.expect(
        "SELECT * FROM c CROSS JOIN (a FULL JOIN b USING (id)) WHERE z = 5 ORDER BY y " ++
            "NULLS FIRST, x",
        "5|5|3|30|r|NULL|NULL;5|5|1|10|p|p|100;5|5|2|20|q|z|200;5|5|4|NULL|NULL|s|400",
    );
    try session.expect(
        "SELECT * FROM a JOIN b USING (id), c WHERE c.id = a.id AND z > 7",
        "2|20|q|z|200|2|8",
    );
    try session.expect("SELECT * FROM a JOIN b USING (id) AS j WHERE j.id = 2", "2|20|q|z|200");
    try session.expect(
        "SELECT j.*, j.id, a.id, id FROM a RIGHT JOIN b USING (id) AS j ORDER BY 1",
        "1|1|1|1;2|2|2|2;4|4|NULL|4",
    );
    try session.expect(
        "SELECT (SELECT count(*) FROM c WHERE c.id <= j.id) FROM a RIGHT JOIN b USING " ++
            "(id) AS j ORDER BY 1",
        "1;2;3",
    );
    try session.expect(
        "SELECT id, (SELECT z FROM c WHERE c.id = b.id) FROM a RIGHT JOIN b USING (id) " ++
            "ORDER BY id",
        "1|7;2|8;4|9",
    );
    try session.expect(
        "SELECT x, (SELECT max(z) FROM c WHERE z < id + 5) FROM a FULL JOIN b USING (id) " ++
            "ORDER BY id",
        "10|5;20|5;30|5;NULL|5",
    );
    try session.expect(
        "SELECT * FROM a RIGHT JOIN b USING (id), LATERAL (SELECT id * 2 AS twice) q ORDER BY id",
        "1|10|p|p|100|2;2|20|q|z|200|4;4|NULL|NULL|s|400|8",
    );
    try session.expect(
        "SELECT DISTINCT id FROM a FULL JOIN b USING (id) ORDER BY id DESC",
        "4;3;2;1",
    );
    try session.expect(
        "SELECT id FROM a JOIN b USING (id) UNION SELECT id FROM c LEFT JOIN b USING " ++
            "(id) ORDER BY 1",
        "1;2;4;5",
    );
    try session.expect(
        "WITH q AS (SELECT * FROM a JOIN b USING (id)) SELECT * FROM q JOIN c USING (id) " ++
            "ORDER BY id",
        "1|10|p|p|100|7;2|20|q|z|200|8",
    );
    try session.expect(
        "SELECT id, row_number() OVER (ORDER BY id DESC) FROM a FULL JOIN b USING (id) " ++
            "ORDER BY 1",
        "1|4;2|3;3|2;4|1",
    );
    try session.expect(
        "SELECT * FROM generate_series(1, 2) AS id JOIN a USING (id) ORDER BY id",
        "1|10|p;2|20|q",
    );
    try session.expect(
        "SELECT * FROM (VALUES (1, 'one'), (4, 'four')) v (id, name) JOIN c USING (id) " ++
            "ORDER BY id",
        "1|one|7;4|four|9",
    );
    try session.expect(
        "SELECT * FROM a a1 JOIN a a2 USING (id) JOIN a a3 USING (id) WHERE id = 2",
        "2|20|q|20|q|20|q",
    );
    try session.expect(
        "SELECT * FROM (SELECT 1 AS id, 2 AS v) JOIN (SELECT 1 AS id, 3 AS w) USING (id)",
        "1|2|3",
    );
}

test "a shared column and the one that it comes from are the same for GROUP BY" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE TABLE b (id INTEGER PRIMARY KEY, y INTEGER)",
        "CREATE TABLE n (id NUMERIC, w INTEGER)",
        "INSERT INTO a VALUES (1, 10), (2, 20)",
        "INSERT INTO b VALUES (1, 100), (3, 300)",
        "INSERT INTO n VALUES (1.00, 7), (2.50, 8)",
    });
    defer session.deinit();
    try session.expect("SELECT a.id FROM a JOIN b USING (id) AS k GROUP BY k.id", "1");
    try session.expect("SELECT k.id FROM a JOIN b USING (id) AS k GROUP BY a.id", "1");
    try session.expect(
        "SELECT a.id, k.id, b.id FROM a LEFT JOIN b USING (id) AS k " ++
            "GROUP BY GROUPING SETS ((a.id), (k.id), (b.id)) ORDER BY 1, 2, 3",
        "1|1|NULL;1|1|NULL;2|2|NULL;2|2|NULL;NULL|NULL|1;NULL|NULL|NULL",
    );
    try session.expect(
        "SELECT b.id, id, a.id FROM a RIGHT JOIN b USING (id) " ++
            "GROUP BY GROUPING SETS ((id), (b.id), (a.id)) ORDER BY 1, 2, 3",
        "1|1|NULL;1|1|NULL;3|3|NULL;3|3|NULL;NULL|NULL|1;NULL|NULL|NULL",
    );
    // It is the primary key of its table.
    try session.expect(
        "SELECT id, y, count(x) FROM a RIGHT JOIN b USING (id) GROUP BY id ORDER BY id",
        "1|100|1;3|300|0",
    );
    try session.expect(
        "SELECT x, sum(y) FROM a LEFT JOIN b USING (id) AS k GROUP BY k.id ORDER BY x",
        "10|100;20|NULL",
    );
    try session.expect("SELECT DISTINCT a.id FROM a JOIN b USING (id) AS k ORDER BY k.id", "1");
    try session.expect(
        "SELECT a.id, grouping(k.id) FROM a JOIN b USING (id) AS k GROUP BY ROLLUP (a.id) " ++
            "ORDER BY 2",
        "1|0;NULL|1",
    );
    // An inner join takes the side that has the type of both.
    try session.expect(
        "SELECT n.id, id, count(*) FROM a JOIN n USING (id) JOIN b USING (id) GROUP BY id",
        "1.00|1.00|1",
    );
    for ([_][]const u8{
        "SELECT a.id FROM a FULL JOIN b USING (id) GROUP BY id",
        "SELECT a.id FROM a JOIN n USING (id) GROUP BY id",
        "SELECT y FROM a RIGHT JOIN b USING (id) GROUP BY a.id",
        "SELECT a.id FROM a JOIN b USING (id) JOIN n USING (id) AS k GROUP BY k.id",
    }) |sql| try session.expectError(error.PlanError, sql);
}

test "NATURAL JOIN shares all names that both sides have" {
    var session = try Session.init(&.{
        "CREATE TABLE a (x INTEGER, id INTEGER, k TEXT)",
        "CREATE TABLE b (k TEXT, y INTEGER, id INTEGER)",
        "CREATE TABLE c (id INTEGER, z INTEGER)",
        "CREATE TABLE d (w INTEGER)",
        "INSERT INTO a VALUES (10, 1, 'p'), (20, 2, 'q'), (30, 3, 'r')",
        "INSERT INTO b VALUES ('p', 100, 1), ('z', 200, 2), ('s', 400, 4)",
        "INSERT INTO c VALUES (1, 7), (2, 8), (4, 9)",
        "INSERT INTO d VALUES (0), (1)",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM a NATURAL JOIN b", "1|p|10|100");
    try session.expect("SELECT * FROM a NATURAL INNER JOIN c ORDER BY 1", "1|10|p|7;2|20|q|8");
    try session.expect(
        "SELECT * FROM a NATURAL LEFT JOIN b ORDER BY id",
        "1|p|10|100;2|q|20|NULL;3|r|30|NULL",
    );
    try session.expect(
        "SELECT * FROM a NATURAL RIGHT OUTER JOIN b ORDER BY id",
        "1|p|10|100;2|z|NULL|200;4|s|NULL|400",
    );
    try session.expect(
        "SELECT * FROM a NATURAL FULL JOIN b ORDER BY id, k",
        "1|p|10|100;2|q|20|NULL;2|z|NULL|200;3|r|30|NULL;4|s|NULL|400",
    );
    try session.expect("SELECT * FROM a NATURAL JOIN c NATURAL JOIN b", "1|p|10|7|100");
    try session.expect(
        "SELECT * FROM a NATURAL JOIN d ORDER BY id, w",
        "10|1|p|0;10|1|p|1;20|2|q|0;20|2|q|1;30|3|r|0;30|3|r|1",
    );
    try session.expect(
        "SELECT * FROM a NATURAL LEFT JOIN d WHERE id = 1 ORDER BY w",
        "10|1|p|0;10|1|p|1",
    );
    try session.expect(
        "SELECT * FROM a NATURAL FULL JOIN (SELECT w FROM d WHERE w > 5) q ORDER BY id",
        "10|1|p|NULL;20|2|q|NULL;30|3|r|NULL",
    );
    try session.expect(
        "SELECT * FROM d, a NATURAL JOIN c ORDER BY w, id",
        "0|1|10|p|7;0|2|20|q|8;1|1|10|p|7;1|2|20|q|8",
    );
    try session.expectError(error.ParseError, "SELECT * FROM a NATURAL CROSS JOIN c");
    try session.expectError(error.ParseError, "SELECT * FROM a NATURAL JOIN c ON a.id = c.id");
    try session.expectError(error.ParseError, "SELECT * FROM a CROSS JOIN c USING (id)");
}

test "the types of shared columns" {
    var session = try Session.init(&.{
        "CREATE TABLE i (k INTEGER, a INTEGER)",
        "CREATE TABLE n (k NUMERIC(6, 2), b INTEGER)",
        "CREATE TABLE r (k REAL, c INTEGER)",
        "CREATE TABLE d (k DATE, e INTEGER)",
        "CREATE TABLE s (k TIMESTAMP, f INTEGER)",
        "INSERT INTO i VALUES (1, 1), (2, 2)",
        "INSERT INTO n VALUES (1, 10), (3.5, 30)",
        "INSERT INTO r VALUES (1, 100), (0.5, 50)",
        "INSERT INTO d VALUES ('2024-01-02', 1), ('2024-05-05', 2)",
        "INSERT INTO s VALUES ('2024-01-02 00:00', 10), ('2024-01-02 10:00', 20)",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM i JOIN n USING (k)", "1|1|10");
    try session.expect("SELECT * FROM n JOIN i USING (k)", "1.00|10|1");
    try session.run("CREATE TABLE free (k NUMERIC, b INTEGER)");
    try session.run("INSERT INTO free VALUES (1.00, 10)");
    try session.expect("SELECT * FROM i JOIN free USING (k)", "1.00|1|10");
    try session.expect("SELECT * FROM i LEFT JOIN n USING (k) ORDER BY 1", "1|1|10;2|2|NULL");
    try session.expect(
        "SELECT * FROM i RIGHT JOIN n USING (k) ORDER BY 1",
        "1.00|1|10;3.50|NULL|30",
    );
    try session.expect("SELECT * FROM n RIGHT JOIN i USING (k) ORDER BY 1", "1|10|1;2|NULL|2");
    try session.expect(
        "SELECT * FROM i FULL JOIN n USING (k) ORDER BY 1",
        "1|1|10;2|2|NULL;3.50|NULL|30",
    );
    try session.expect(
        "SELECT * FROM n FULL JOIN r USING (k) ORDER BY 1",
        "0.5|NULL|50;1|10|100;3.5|30|NULL",
    );
    try session.expect("SELECT * FROM d JOIN s USING (k)", "2024-01-02 00:00:00|1|10");
    try session.expect("SELECT * FROM s JOIN d USING (k)", "2024-01-02 00:00:00|10|1");
    try session.expect(
        "SELECT * FROM d FULL JOIN s USING (k) ORDER BY 1, 2",
        "2024-01-02 00:00:00|1|10;2024-01-02 10:00:00|NULL|20;2024-05-05 00:00:00|2|NULL",
    );
    try session.expect(
        "SELECT k / 2 FROM i LEFT JOIN n USING (k) ORDER BY 1",
        "0.50000000000000000000;1.00000000000000000000",
    );
    try session.expect("SELECT k, i.k FROM i JOIN n USING (k) JOIN r USING (k)", "1|1");
}

test "what USING refuses" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER, x INTEGER)",
        "CREATE TABLE b (id INTEGER, y INTEGER)",
        "CREATE TABLE c (id INTEGER, x INTEGER)",
        "CREATE TABLE t (id TEXT, w INTEGER[])",
        "INSERT INTO a VALUES (1, 1)",
        "INSERT INTO b VALUES (1, 1)",
        "INSERT INTO c VALUES (1, 1)",
    });
    defer session.deinit();
    try session.expectError(error.AnalysisError, "SELECT * FROM a JOIN b USING (x)");
    try session.expectError(error.AnalysisError, "SELECT * FROM a JOIN b USING (y)");
    try session.expectError(error.AnalysisError, "SELECT * FROM a JOIN b USING (nope)");
    try session.expectError(error.AnalysisError, "SELECT * FROM a JOIN b USING (id, id)");
    try session.expectError(
        error.AnalysisError,
        "SELECT * FROM a JOIN b ON a.id = b.id JOIN c USING (id)",
    );
    try session.expectError(error.AnalysisError, "SELECT * FROM a CROSS JOIN b NATURAL JOIN c");
    try session.expectError(
        error.AnalysisError,
        "SELECT id FROM a JOIN b USING (id) CROSS JOIN c",
    );
    try session.expectError(error.AnalysisError, "SELECT x FROM a JOIN c USING (id)");
    try session.expect("SELECT a.x, c.x FROM a JOIN c USING (id)", "1|1");
    try session.expectError(error.AnalysisError, "SELECT * FROM a, b JOIN c USING (x)");
    try session.expectError(error.AnalysisError, "SELECT * FROM a JOIN b USING (id) AS a");
    try session.expectError(
        error.AnalysisError,
        "SELECT * FROM a JOIN b USING (id) AS j WHERE j.x = 1",
    );
    try session.expectError(error.AnalysisError, "SELECT * FROM a JOIN t USING (id)");
    try session.expectError(error.ParseError, "SELECT * FROM a JOIN b USING ()");
    try session.expectError(error.ParseError, "SELECT * FROM a JOIN b USING id");
    try session.expectError(error.ParseError, "SELECT * FROM a JOIN b");
}

test "statements that change tables read joins with USING" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "CREATE TABLE a (id INTEGER, k INTEGER, x INTEGER)",
        "CREATE TABLE b (k INTEGER, y INTEGER)",
        "CREATE VIEW v AS SELECT * FROM a JOIN b USING (k)",
        "CREATE VIEW w AS SELECT k, x, y FROM a NATURAL FULL JOIN b",
        "INSERT INTO t VALUES (1, 0), (2, 0), (3, 0)",
        "INSERT INTO a VALUES (1, 5, 50), (2, 6, 60), (3, 7, 70)",
        "INSERT INTO b VALUES (5, 500), (6, 600), (8, 800)",
    });
    defer session.deinit();
    try session.expect(
        "UPDATE t SET n = x + y FROM a JOIN b USING (k) WHERE a.id = t.id RETURNING *",
        "1|550|5|1|50|500;2|660|6|2|60|600",
    );
    try session.expect(
        "UPDATE t SET n = k FROM a LEFT JOIN b USING (k) WHERE a.id = t.id AND y IS NULL " ++
            "RETURNING t.*, k",
        "3|7|7",
    );
    try session.expect(
        "DELETE FROM t USING a NATURAL JOIN b WHERE a.id = t.id AND k = 5 RETURNING *",
        "1|550|5|1|50|500",
    );
    try session.expect(
        "INSERT INTO t SELECT id + 10, k FROM a JOIN b USING (k) RETURNING *",
        "11|5;12|6",
    );
    try session.expect("SELECT * FROM v ORDER BY k", "5|1|50|500;6|2|60|600");
    try session.expect("SELECT * FROM w ORDER BY k", "5|50|500;6|60|600;7|70|NULL;8|NULL|800");
    try session.expect("SELECT v.k, w.k FROM v JOIN w USING (k) ORDER BY 1", "5|5;6|6");
    try session.expect(
        "SELECT * FROM v JOIN b USING (k) ORDER BY 1",
        "5|1|50|500|500;6|2|60|600|600",
    );
    try session.expect("SELECT * FROM v NATURAL JOIN b ORDER BY 1", "5|500|1|50;6|600|2|60");
    try session.expect("SELECT * FROM t ORDER BY id", "2|660;3|7;11|5;12|6");
}

test "USING behind a comma shares nothing with the tables before it" {
    var session = try Session.init(&.{
        "CREATE TABLE i (k INTEGER, a INTEGER)",
        "CREATE TABLE n (k NUMERIC, b INTEGER)",
        "CREATE TABLE o (k INTEGER, c INTEGER)",
        "INSERT INTO i VALUES (1, 1), (2, 2)",
        "INSERT INTO n VALUES (1, 10), (3.5, 30)",
        "INSERT INTO o VALUES (1, 7), (9, 8)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT * FROM o, i LEFT JOIN n USING (k) ORDER BY c, a",
        "1|7|1|1|10;1|7|2|2|NULL;9|8|1|1|10;9|8|2|2|NULL",
    );
    try session.expect(
        "SELECT * FROM o, i LEFT JOIN n USING (k) JOIN i i2 USING (k) ORDER BY c, i.a",
        "1|7|1|1|10|1;1|7|2|2|NULL|2;9|8|1|1|10|1;9|8|2|2|NULL|2",
    );
    try session.expect(
        "SELECT * FROM o, i LEFT JOIN n USING (k) NATURAL JOIN o o2 ORDER BY o.c",
        "1|7|1|1|10|7;9|8|1|1|10|7",
    );
    try session.expect(
        "SELECT * FROM o, i JOIN LATERAL (SELECT o.k, o.c + i.a AS s) l USING (k) ORDER BY o.c",
        "1|7|1|1|8",
    );
    try session.expect(
        "SELECT * FROM o CROSS JOIN i LEFT JOIN n ON n.k = i.k ORDER BY c, a",
        "1|7|1|1|1|10;1|7|2|2|NULL|NULL;9|8|1|1|1|10;9|8|2|2|NULL|NULL",
    );
    try session.expect(
        "SELECT s.k, s.a, q.* FROM i s, LATERAL (SELECT k, b FROM o LEFT JOIN n USING " ++
            "(k) WHERE k = s.k) q",
        "1|1|1|10",
    );
}

//! WITH, VALUES, parentheses and set operations in all places where a query can stand, checked
//! against the answers of PostgreSQL 16.

const Session = @import("answer_test.zig").Session;

test "WITH queries are there in every query of the statement" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, g INTEGER, v INTEGER)",
        "INSERT INTO t VALUES (1, 1, 10), (2, 1, 20), (3, 2, 30), (4, NULL, 40)",
    });
    defer session.deinit();
    try session.expect(
        "WITH w AS (SELECT id FROM t WHERE v > 15) SELECT id FROM t WHERE id IN (SELECT " ++
            "id FROM w) ORDER BY id",
        "2;3;4",
    );
    try session.expect(
        "WITH w AS (SELECT id FROM t WHERE v > 15) SELECT id FROM t WHERE id NOT IN " ++
            "(SELECT id FROM w)",
        "1",
    );
    try session.expect(
        "WITH w AS (SELECT g, sum(v) AS s FROM t GROUP BY g) SELECT id, (SELECT s FROM w " ++
            "WHERE w.g = t.g) FROM t ORDER BY id",
        "1|30;2|30;3|30;4|NULL",
    );
    try session.expect(
        "WITH w AS (SELECT max(v) AS top FROM t) SELECT id FROM t WHERE v = (SELECT top FROM w)",
        "4",
    );
    try session.expect(
        "WITH w AS (SELECT 2 AS g) SELECT id FROM t WHERE EXISTS (SELECT 1 FROM w WHERE " ++
            "w.g = t.g)",
        "3",
    );
    try session.expect(
        "WITH w AS (SELECT id, v FROM t) SELECT ARRAY(SELECT id FROM w WHERE v >= t.v " ++
            "ORDER BY id) FROM t ORDER BY id",
        "{1,2,3,4};{2,3,4};{3,4};{4}",
    );
    try session.expect(
        "WITH w AS (SELECT id FROM t) SELECT id FROM t WHERE id >= ALL (SELECT id FROM w)",
        "4",
    );
    try session.expect(
        "WITH a AS (SELECT id FROM t WHERE g = 1), b AS (SELECT id FROM t WHERE id IN " ++
            "(SELECT id FROM a) AND v > 10) SELECT * FROM b",
        "2",
    );
    try session.expect(
        "WITH a AS (SELECT 1 AS x), b AS (SELECT (SELECT x FROM a) + 1 AS y) SELECT " ++
            "(SELECT y FROM b) * (SELECT x FROM a) + 5",
        "7",
    );
    try session.expect(
        "WITH w AS (SELECT id FROM t) SELECT count(*), (SELECT count(*) FROM w) FROM t " ++
            "GROUP BY g HAVING count(*) < (SELECT count(*) FROM w) ORDER BY 1",
        "1|4;1|4;2|4",
    );
    try session.expect(
        "WITH w AS (SELECT id FROM t) SELECT id FROM t ORDER BY (SELECT max(id) FROM w) " ++
            "- id LIMIT (SELECT count(*) - 2 FROM w)",
        "4;3",
    );
    try session.expect(
        "WITH w AS (SELECT id FROM t) SELECT x.n FROM (SELECT count(*) AS n FROM w) x",
        "4",
    );
    try session.expect(
        "WITH w AS (SELECT id FROM t) SELECT x.n FROM (SELECT (SELECT count(*) FROM w) AS n) x",
        "4",
    );
    try session.expect(
        "WITH w AS (SELECT id, v FROM t) SELECT t.id, x.n FROM t CROSS JOIN LATERAL " ++
            "(SELECT count(*) AS n FROM w WHERE w.v < t.v) x ORDER BY 1",
        "1|0;2|1;3|2;4|3",
    );
    try session.expect(
        "WITH w AS (SELECT id FROM t WHERE id < 3) SELECT a.id, b.id FROM t a JOIN t b " ++
            "ON a.id = b.id + 1 AND a.id IN (SELECT id FROM w)",
        "2|1",
    );
    try session.expect(
        "WITH w AS (SELECT id FROM t WHERE id < 3) SELECT a.id, b.id FROM t a LEFT JOIN " ++
            "t b ON a.id = b.id AND b.id IN (SELECT id FROM w) ORDER BY 1",
        "1|1;2|2;3|NULL;4|NULL",
    );
    try session.expect(
        "WITH w AS (SELECT id FROM t WHERE id < 3) SELECT 9 UNION ALL SELECT id FROM t " ++
            "WHERE id IN (SELECT id FROM w) ORDER BY 1",
        "1;2;9",
    );
    try session.expect(
        "WITH w AS (SELECT id FROM t) SELECT id, sum((SELECT count(*) FROM w)) OVER " ++
            "(ORDER BY id) FROM t ORDER BY id",
        "1|4;2|8;3|12;4|16",
    );
    try session.expect(
        "WITH w AS (SELECT id FROM t) SELECT CASE WHEN id IN (SELECT id FROM w WHERE id " ++
            "> 2) THEN 'late' ELSE 'early' END FROM t ORDER BY id",
        "early;early;late;late",
    );
    try session.expect(
        "WITH w AS (SELECT 1 AS id) SELECT (SELECT (SELECT (SELECT id + 1 FROM w) + id " ++
            "FROM w) + id FROM w)",
        "4",
    );
    try session.expect(
        "WITH w AS (SELECT id FROM t WHERE id = 1) SELECT x FROM generate_series(1, " ++
            "(SELECT id + 1 FROM w)) x ORDER BY x",
        "1;2",
    );
    try session.expectError(
        error.AnalysisError,
        "WITH a AS (SELECT * FROM b), b AS (SELECT 1) SELECT * FROM a",
    );
    try session.expectError(
        error.AnalysisError,
        "SELECT (WITH w AS (SELECT 1 AS x) SELECT x FROM w), (SELECT x FROM w)",
    );
}

test "a WITH query hides a table, and only where it can be read" {
    var session = try Session.init(&.{
        "CREATE TABLE a (x INTEGER)",
        "CREATE TABLE b (x INTEGER)",
        "INSERT INTO a VALUES (1)",
        "INSERT INTO b VALUES (2)",
        "CREATE VIEW of_a AS SELECT x, (SELECT max(x) FROM a) AS top FROM a",
    });
    defer session.deinit();
    try session.expect(
        "WITH a AS (SELECT 10 AS x) SELECT (SELECT x FROM a), (SELECT x FROM b)",
        "10|2",
    );
    try session.expect(
        "WITH a AS (SELECT x + 10 AS x FROM a) SELECT x, (SELECT x FROM a) FROM a",
        "11|11",
    );
    try session.expect(
        "WITH a AS (SELECT (SELECT max(x) FROM b) AS x), b AS (SELECT 20 AS x) SELECT " ++
            "a.x, b.x, (SELECT x FROM b) FROM a, b",
        "2|20|20",
    );
    try session.expect("WITH a AS (SELECT 10 AS x) SELECT * FROM of_a", "1|1");
    try session.expect(
        "WITH a AS (SELECT 10 AS x) SELECT (SELECT top FROM of_a), (SELECT x FROM a)",
        "1|10",
    );
    try session.expect(
        "WITH a AS (SELECT 10 AS x) SELECT * FROM (WITH a AS (SELECT 11 AS x) SELECT x, " ++
            "(SELECT x FROM a) FROM a) q, a",
        "11|11|10",
    );
    try session.expect(
        "WITH a AS (SELECT 10 AS x) SELECT (WITH a AS (SELECT x + 1 AS x FROM a) SELECT " ++
            "x FROM a), x FROM a",
        "11|10",
    );
    try session.expect(
        "WITH a AS (SELECT 10 AS x) SELECT (WITH b AS (SELECT x + 1 AS x FROM a) SELECT " ++
            "x FROM b), (SELECT x FROM b)",
        "11|2",
    );
    try session.expect("SELECT * FROM (WITH a AS (SELECT 10 AS x) SELECT x FROM a) q, a", "10|1");
}

test "WITH inside of a query" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, g INTEGER, v INTEGER)",
        "INSERT INTO t VALUES (1, 1, 10), (2, 1, 20), (3, 2, 30), (4, NULL, 40)",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM (WITH w AS (SELECT 1 AS a) SELECT * FROM w) s", "1");
    try session.expect("SELECT (WITH w AS (SELECT 1 AS a) SELECT a FROM w)", "1");
    try session.expect(
        "SELECT id, (WITH w AS (SELECT t.v * 2 AS d) SELECT d + 1 FROM w) FROM t ORDER BY id",
        "1|21;2|41;3|61;4|81",
    );
    try session.expect(
        "SELECT id FROM t WHERE id IN (WITH w AS (SELECT id FROM t WHERE g = 1) SELECT " ++
            "id FROM w) ORDER BY id",
        "1;2",
    );
    try session.expect(
        "SELECT id FROM t WHERE EXISTS (WITH w AS (SELECT 1 WHERE t.id > 2) SELECT * " ++
            "FROM w) ORDER BY id",
        "3;4",
    );
    try session.expect(
        "SELECT id FROM t WHERE id = ANY (WITH w AS (SELECT 2 AS x) SELECT x FROM w)",
        "2",
    );
    try session.expect(
        "SELECT ARRAY(WITH w AS (SELECT id FROM t) SELECT id FROM w ORDER BY id DESC)",
        "{4,3,2,1}",
    );
    try session.expect(
        "WITH a AS (WITH b AS (SELECT 5 AS x) SELECT x + 1 AS y FROM b) SELECT y FROM a",
        "6",
    );
    try session.expect(
        "WITH a AS (WITH b AS (SELECT 5 AS x), c AS (SELECT x * 2 AS z FROM b) SELECT z, " ++
            "(SELECT x FROM b) FROM c) SELECT * FROM a",
        "10|5",
    );
    try session.expect(
        "WITH a (y) AS (WITH b AS (SELECT id FROM t) SELECT count(*) FROM b) SELECT y FROM a",
        "4",
    );
    try session.expect(
        "SELECT t.id, w.n FROM t, LATERAL (WITH x AS (SELECT count(*) AS n FROM t o " ++
            "WHERE o.v > t.v) SELECT n FROM x) w ORDER BY 1",
        "1|3;2|2;3|1;4|0",
    );
    try session.expect(
        "WITH RECURSIVE r (n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 4) " ++
            "SELECT id FROM t WHERE id IN (SELECT n FROM r WHERE n > 2) ORDER BY id",
        "3;4",
    );
    try session.expect(
        "SELECT (WITH RECURSIVE r (n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n " ++
            "< t.id) SELECT sum(n) FROM r) FROM t ORDER BY id",
        "1;3;6;10",
    );
    try session.expect(
        "WITH RECURSIVE base AS (SELECT 2 AS step), r (n) AS (SELECT 1 UNION ALL SELECT " ++
            "n + (SELECT step FROM base) FROM r WHERE n < 7) SELECT n FROM r ORDER BY n",
        "1;3;5;7",
    );
    try session.expect(
        "WITH RECURSIVE r (n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < " ++
            "(SELECT count(*) FROM t)) SELECT array_agg(n ORDER BY n) FROM r",
        "{1,2,3,4}",
    );
    try session.expect(
        "WITH RECURSIVE r (n) AS (WITH s AS (SELECT 3 AS x) SELECT x FROM s UNION ALL " ++
            "SELECT n + 1 FROM r WHERE n < (SELECT x + 2 FROM s)) SELECT n FROM r ORDER BY n",
        "3;4;5",
    );
    try session.expect(
        "SELECT * FROM (WITH RECURSIVE r (n) AS (SELECT 1 UNION ALL SELECT n * 2 FROM r " ++
            "WHERE n < 10) SELECT n FROM r) q ORDER BY n",
        "1;2;4;8;16",
    );
    try session.expect(
        "WITH w AS MATERIALIZED (SELECT 1 AS a), x AS NOT MATERIALIZED (SELECT 2 AS b) " ++
            "SELECT a, b FROM w, x",
        "1|2",
    );
    try session.expect(
        "(WITH w AS (SELECT 1 AS a) SELECT a FROM w) UNION ALL (WITH w AS (SELECT 2 AS " ++
            "a) SELECT a FROM w) ORDER BY 1",
        "1;2",
    );
    try session.expectError(
        error.AnalysisError,
        "SELECT * FROM (WITH w AS (SELECT 1 AS a) SELECT * FROM w) s, w",
    );
}

test "VALUES is a query" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a TEXT)",
        "INSERT INTO t VALUES (1, 'x'), (2, 'y')",
    });
    defer session.deinit();
    try session.expect("VALUES (1, 'a'), (2, 'b')", "1|a;2|b");
    try session.expect("VALUES (3), (1), (2) ORDER BY 1", "1;2;3");
    try session.expect("VALUES (3), (1), (2) ORDER BY column1 DESC LIMIT 2", "3;2");
    try session.expect("VALUES (1), (2.5)", "1;2.5");
    try session.expect("SELECT (VALUES (7))", "7");
    try session.expect("SELECT id, (VALUES (id * 2)) FROM t ORDER BY id", "1|2;2|4");
    try session.expect("SELECT id FROM t WHERE id IN (VALUES (2), (3))", "2");
    try session.expect("SELECT id FROM t WHERE (id, a) IN (VALUES (2, 'y'), (1, 'y'))", "2");
    try session.expect("SELECT id FROM t WHERE id = ANY (VALUES (1), (3))", "1");
    try session.expect("SELECT ARRAY(VALUES (1), (2))", "{1,2}");
    try session.expect("SELECT EXISTS (VALUES (1))", "t");
    try session.expect(
        "VALUES (1) UNION ALL VALUES (2) UNION ALL SELECT id FROM t ORDER BY 1",
        "1;1;2;2",
    );
    try session.expect("SELECT id FROM t EXCEPT VALUES (1)", "2");
    try session.expect(
        "WITH w AS (VALUES (1, 'a'), (2, 'b')) SELECT column2 FROM w WHERE column1 = 2",
        "b",
    );
    try session.expect(
        "WITH w (n, s) AS (VALUES (1, 'a'), (2, 'b')) SELECT s FROM w WHERE n = 1",
        "a",
    );
    try session.expect(
        "SELECT * FROM (VALUES (3, 'c'), (1, 'a'), (2, 'b') ORDER BY 1 LIMIT 2) v (n, s)",
        "1|a;2|b",
    );
    try session.expect("SELECT v.n FROM (VALUES (1), (2)) AS v (n) ORDER BY n DESC", "2;1");
    try session.expect(
        "SELECT t.id, v.x FROM t CROSS JOIN LATERAL (VALUES (t.id), (t.id * 10)) v (x) " ++
            "ORDER BY 1, 2",
        "1|1;1|10;2|2;2|20",
    );
    try session.expect(
        "SELECT t.id, v.name, v.val FROM t, LATERAL (VALUES ('id', t.id::TEXT), ('a', " ++
            "t.a)) AS v (name, val) ORDER BY 1, 2",
        "1|a|x;1|id|1;2|a|y;2|id|2",
    );
    try session.expect("SELECT * FROM (VALUES (1, 2)) v", "1|2");
    try session.expect("TABLE t", "1|x;2|y");
    try session.expect("TABLE t ORDER BY id DESC LIMIT 1", "2|y");
    try session.expect("SELECT count(*) FROM (TABLE t) x", "2");
    try session.expectError(error.AnalysisError, "VALUES (1), (1, 2)");
    try session.expectError(error.AnalysisError, "VALUES (1) ORDER BY id");
    try session.expectError(error.AnalysisError, "SELECT * FROM t, (VALUES (t.id)) v");
}

test "queries in parentheses" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a TEXT)",
        "INSERT INTO t VALUES (1, 'x'), (2, 'y'), (3, 'z')",
    });
    defer session.deinit();
    try session.expect("(SELECT 1)", "1");
    try session.expect("((SELECT 1))", "1");
    try session.expect("(SELECT 1) UNION ALL (SELECT 2) ORDER BY 1", "1;2");
    try session.expect(
        "(SELECT id FROM t ORDER BY id LIMIT 1) UNION ALL (SELECT id FROM t ORDER BY id " ++
            "DESC LIMIT 1) ORDER BY id",
        "1;3",
    );
    try session.expect(
        "(SELECT id FROM t ORDER BY id LIMIT 2) INTERSECT (SELECT id FROM t ORDER BY id " ++
            "DESC LIMIT 2)",
        "2",
    );
    try session.expect("SELECT 1 UNION ALL (SELECT 1 UNION SELECT 1)", "1;1");
    try session.expect("(SELECT 1 UNION ALL SELECT 1) UNION SELECT 1", "1");
    try session.expect("(SELECT 1 UNION ALL SELECT 2) EXCEPT SELECT 2", "1");
    try session.expect("SELECT 1 EXCEPT (SELECT 1 EXCEPT SELECT 1)", "1");
    try session.expect("SELECT 1 EXCEPT SELECT 1 EXCEPT SELECT 1", "");
    try session.expect("(SELECT 1 UNION SELECT 2) INTERSECT (SELECT 2 UNION SELECT 3)", "2");
    try session.expect(
        "SELECT 1 UNION SELECT 2 INTERSECT SELECT 2 UNION SELECT 3 ORDER BY 1",
        "1;2;3",
    );
    try session.expect("(SELECT id FROM t) ORDER BY a DESC LIMIT 1", "3");
    try session.expect("(SELECT id FROM t ORDER BY id DESC) LIMIT 1", "3");
    try session.expect("(SELECT id FROM t LIMIT 1) ORDER BY id DESC", "3");
    try session.expect("(SELECT id FROM t UNION SELECT 9) ORDER BY id DESC OFFSET 1", "3;2;1");
    try session.expect("((SELECT 1) UNION ALL (SELECT 2)) ORDER BY 1 DESC", "2;1");
    try session.expect("SELECT ((SELECT 1) UNION (SELECT 1))", "1");
    try session.expect(
        "SELECT ((SELECT 1)), (((SELECT 2))) + 1, ((SELECT 1) + 2), ((SELECT 1), 2) = (1, 2)",
        "1|3|3|t",
    );
    try session.expect(
        "SELECT id FROM t WHERE id IN ((SELECT 1) UNION (SELECT 3)) ORDER BY id",
        "1;3",
    );
    try session.expect(
        "SELECT id FROM t WHERE id IN ((SELECT id FROM t WHERE id > 1)) ORDER BY id",
        "2;3",
    );
    try session.expect("SELECT id FROM t WHERE id IN ((SELECT 1), 3) ORDER BY id", "1;3");
    try session.expect(
        "SELECT * FROM ((SELECT 1 AS x) UNION ALL (SELECT 2)) q ORDER BY x",
        "1;2",
    );
    try session.expect("SELECT * FROM ((SELECT 1 AS x)) q", "1");
    try session.expect("SELECT EXISTS ((SELECT 1) EXCEPT (SELECT 1))", "f");
    try session.expect(
        "WITH w AS ((SELECT 1 AS x) UNION ALL (SELECT 2 LIMIT 1)) SELECT * FROM w ORDER BY x",
        "1;2",
    );
    try session.expect(
        "WITH w AS (SELECT 1 AS x) (SELECT x FROM w) UNION ALL (SELECT x + 1 FROM w) ORDER BY 1",
        "1;2",
    );
    try session.expectError(error.ParseError, "(SELECT 1 LIMIT 1) LIMIT 1");
    try session.expectError(error.ParseError, "(SELECT 1 AS x ORDER BY 1) ORDER BY 1");
    try session.expectError(
        error.AnalysisError,
        "(SELECT id FROM t LIMIT 1) UNION (SELECT 1, 2)",
    );
}

test "EXCEPT ALL and INTERSECT ALL count the rows" {
    var session = try Session.init(&.{
        "CREATE TABLE a (x INTEGER, y TEXT)",
        "CREATE TABLE b (x INTEGER, y TEXT)",
        "INSERT INTO a VALUES (1, 'a'), (1, 'a'), (1, 'a'), (2, 'b'), (NULL, 'n'), " ++
            "(NULL, 'n'), (3, 'c')",
        "INSERT INTO b VALUES (1, 'a'), (1, 'a'), (NULL, 'n'), (3, 'c'), (3, 'c'), (4, 'd')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT * FROM a EXCEPT ALL SELECT * FROM b ORDER BY 1, 2",
        "1|a;2|b;NULL|n",
    );
    try session.expect("SELECT * FROM b EXCEPT ALL SELECT * FROM a ORDER BY 1, 2", "3|c;4|d");
    try session.expect(
        "SELECT * FROM a INTERSECT ALL SELECT * FROM b ORDER BY 1, 2",
        "1|a;1|a;3|c;NULL|n",
    );
    try session.expect(
        "SELECT * FROM b INTERSECT ALL SELECT * FROM a ORDER BY 1, 2",
        "1|a;1|a;3|c;NULL|n",
    );
    try session.expect("SELECT * FROM a EXCEPT SELECT * FROM b ORDER BY 1, 2", "2|b");
    try session.expect(
        "SELECT * FROM a INTERSECT SELECT * FROM b ORDER BY 1, 2",
        "1|a;3|c;NULL|n",
    );
    try session.expect(
        "SELECT * FROM a UNION DISTINCT SELECT * FROM b ORDER BY 1, 2",
        "1|a;2|b;3|c;4|d;NULL|n",
    );
    try session.expect("SELECT * FROM a EXCEPT DISTINCT SELECT * FROM b ORDER BY 1, 2", "2|b");
    try session.expect(
        "SELECT x FROM a UNION ALL SELECT x FROM a INTERSECT ALL SELECT x FROM b ORDER BY 1",
        "1;1;1;1;1;2;3;3;NULL;NULL;NULL",
    );
    try session.expect(
        "SELECT x FROM a EXCEPT ALL SELECT x FROM b EXCEPT ALL SELECT 2 ORDER BY 1",
        "1;NULL",
    );
    try session.expect(
        "SELECT count(*) FROM (SELECT x FROM a INTERSECT ALL SELECT x::REAL FROM b) q",
        "4",
    );
}

test "names for the columns of a query in FROM" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a TEXT)",
        "INSERT INTO t VALUES (1, 'x'), (2, 'y')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT n, s FROM (SELECT id, a FROM t) AS q (n, s) ORDER BY n",
        "1|x;2|y",
    );
    try session.expect("SELECT q.n, q.a FROM (SELECT * FROM t) q (n) ORDER BY n DESC", "2|y;1|x");
    try session.expect("SELECT * FROM (SELECT id, id * 2 FROM t) q (x, y) WHERE y > 2", "2|4");
    try session.expect(
        "SELECT q.y FROM t JOIN (SELECT id, count(*) FROM t GROUP BY id) q (x, y) ON q.x " ++
            "= t.id AND t.a = 'x'",
        "1",
    );
    try session.expect("SELECT sum(n) FROM (SELECT id FROM t) q (n)", "3");
    try session.expect("SELECT q.n FROM t, LATERAL (SELECT t.id + 1) q (n) ORDER BY 1", "2;3");
    try session.expect("SELECT n FROM t AS q (n, m) WHERE m = 'y'", "2");
    try session.expect("SELECT q.* FROM t q (n) ORDER BY n", "1|x;2|y");
    try session.expect("SELECT id FROM (SELECT id FROM t) ORDER BY id", "1;2");
    try session.expect("SELECT count(*) FROM (SELECT 1) CROSS JOIN (SELECT 2)", "1");
    try session.expect("SELECT x, y FROM (SELECT 1 AS x), (SELECT 2 AS y)", "1|2");
    try session.expect("SELECT * FROM (VALUES (1, 2))", "1|2");
    try session.expect("WITH w AS (SELECT 1 AS a) SELECT b FROM w AS q (b)", "1");
    try session.expect("SELECT id \"Id\", a \"Name\" FROM t \"T\" WHERE \"T\".id = 1", "1|x");
    try session.expectError(error.AnalysisError, "SELECT id FROM (SELECT id FROM t) q (n)");
    try session.expectError(error.AnalysisError, "SELECT * FROM (SELECT id FROM t) q (n, m)");
    try session.expectError(error.AnalysisError, "SELECT t.id FROM t q (n)");
}

test "a query is a key of GROUP BY" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, g INTEGER)",
        "CREATE TABLE u (id INTEGER, n TEXT)",
        "INSERT INTO t VALUES (1, 1), (2, 1), (3, 2), (4, 3)",
        "INSERT INTO u VALUES (1, 'a'), (2, 'a'), (3, 'b')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT (SELECT n FROM u WHERE u.id = t.g) AS n, count(*) FROM t GROUP BY " ++
            "(SELECT n FROM u WHERE u.id = t.g) ORDER BY 1",
        "a|3;b|1",
    );
    try session.expect(
        "SELECT (SELECT n FROM u WHERE u.id = t.g) AS n, count(*) FROM t GROUP BY n ORDER BY n",
        "a|3;b|1",
    );
    try session.expect(
        "SELECT (SELECT n FROM u WHERE u.id = g) || '!', count(*) FROM t GROUP BY " ++
            "(SELECT n FROM u WHERE u.id = g) ORDER BY 2, 1",
        "b!|1;a!|3",
    );
    try session.expect(
        "SELECT (SELECT n FROM u WHERE u.id = t.g), sum(id) FROM t GROUP BY 1 HAVING " ++
            "(SELECT n FROM u WHERE u.id = t.g) = 'a'",
        "a|6",
    );
    try session.expect(
        "SELECT g, (SELECT count(*) FROM u WHERE u.id <= t.g) FROM t GROUP BY g ORDER BY g",
        "1|1;2|2;3|3",
    );
    try session.expect(
        "SELECT DISTINCT (SELECT n FROM u WHERE u.id = t.g) FROM t ORDER BY (SELECT n " ++
            "FROM u WHERE u.id = t.g) DESC",
        "b;a",
    );
    try session.expectError(
        error.ColumnNotFound,
        "SELECT (SELECT n FROM u WHERE u.id = t.id) FROM t GROUP BY (SELECT n FROM u " ++
            "WHERE u.id = t.g)",
    );
}

test "ANY and ALL compare with one column" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a INTEGER[])",
        "INSERT INTO t VALUES (1, '{1,2}')",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM t WHERE a = ANY (SELECT a FROM t)", "1");
    try session.expect("SELECT id FROM t WHERE '1' = ANY (SELECT id FROM t)", "1");
    try session.expect("SELECT id FROM t WHERE id >= ALL (SELECT 0.5)", "1");
    try session.expectError(
        error.AnalysisError,
        "SELECT id FROM t WHERE id = ANY (SELECT a FROM t)",
    );
    try session.expectError(
        error.AnalysisError,
        "SELECT id FROM t WHERE id > ANY (SELECT a FROM t)",
    );
    try session.expectError(
        error.AnalysisError,
        "SELECT id FROM t WHERE id <> ALL (SELECT a FROM t)",
    );
    try session.expectError(
        error.AnalysisError,
        "SELECT id FROM t WHERE a > ALL (SELECT id FROM t)",
    );
}

test "DISTINCT with ORDER BY" {
    var session = try Session.init(&.{
        "CREATE TABLE t (a INTEGER, b TEXT, n NUMERIC)",
        "INSERT INTO t VALUES (1, 'x', 1.0), (2, 'y', 1.00), (1, 'x', 2), (NULL, 'x', " ++
            "1), (NULL, 'x', 3), (2, 'z', 5)",
    });
    defer session.deinit();
    try session.expect("SELECT DISTINCT a FROM t ORDER BY a", "1;2;NULL");
    try session.expect("SELECT DISTINCT a FROM t ORDER BY 1 DESC", "NULL;2;1");
    try session.expect(
        "SELECT DISTINCT a, b FROM t ORDER BY b, a NULLS FIRST",
        "NULL|x;1|x;2|y;2|z",
    );
    try session.expect(
        "SELECT DISTINCT a + 1 AS c, b FROM t ORDER BY a + 1 DESC NULLS LAST, b",
        "3|y;3|z;2|x;NULL|x",
    );
    try session.expect(
        "SELECT DISTINCT a + 1, b FROM t ORDER BY b DESC, 1 LIMIT 2 OFFSET 1",
        "3|y;2|x",
    );
    try session.expect(
        "SELECT DISTINCT b, a + 1 AS a FROM t ORDER BY a, b FETCH FIRST 1 ROW WITH TIES",
        "x|2",
    );
    try session.expect(
        "SELECT DISTINCT a, a, b AS a2 FROM t ORDER BY 2, b",
        "1|1|x;2|2|y;2|2|z;NULL|NULL|x",
    );
    try session.expect(
        "SELECT DISTINCT * FROM t ORDER BY 3, 1, 2",
        "1|x|1.0;2|y|1.00;NULL|x|1;1|x|2;NULL|x|3;2|z|5",
    );
    try session.expect(
        "SELECT DISTINCT t.*, a * 2 FROM t WHERE n > 1 ORDER BY t.n, a * 2",
        "1|x|2|2;NULL|x|3|NULL;2|z|5|4",
    );
    try session.expect("SELECT DISTINCT n FROM t ORDER BY n", "1.0;2;3;5");
    try session.expect(
        "SELECT DISTINCT b, count(*) FROM t GROUP BY a, b ORDER BY count(*) DESC, b",
        "x|2;y|1;z|1",
    );
    try session.expect(
        "SELECT DISTINCT b, count(*) OVER (PARTITION BY b) FROM t ORDER BY 2, b",
        "y|1;z|1;x|4",
    );
    try session.expect(
        "SELECT DISTINCT ON (b) b, a FROM t ORDER BY b, a DESC NULLS LAST",
        "x|1;y|2;z|2",
    );
    try session.expectError(error.PlanError, "SELECT DISTINCT b FROM t ORDER BY upper(b)");
    try session.expect("SELECT DISTINCT upper(b) FROM t ORDER BY upper(b)", "X;Y;Z");
    try session.expect(
        "SELECT x FROM (SELECT DISTINCT b AS x FROM t ORDER BY b DESC LIMIT 2) q",
        "z;y",
    );
    try session.expect(
        "(SELECT DISTINCT a FROM t ORDER BY a LIMIT 1) UNION ALL (SELECT DISTINCT a FROM " ++
            "t ORDER BY a DESC LIMIT 1)",
        "1;NULL",
    );
    try session.expect(
        "SELECT array_agg(b) FROM (SELECT DISTINCT b FROM t ORDER BY b DESC) q",
        "{z,y,x}",
    );
    try session.expect(
        "SELECT DISTINCT (SELECT max(u.b) FROM t u WHERE u.a = t.a) AS m FROM t ORDER BY m",
        "x;z;NULL",
    );
}

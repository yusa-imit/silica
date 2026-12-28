//! INSERT, UPDATE, DELETE and MERGE after WITH and inside it, checked against the answers of
//! PostgreSQL 16.

const std = @import("std");
const Session = @import("answer_test.zig").Session;

test "parameters in the queries of WITH and in the statement behind them" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, d DATE)",
        "INSERT INTO t VALUES (1, '2024-01-02'), (2, '2024-03-04')",
    });
    defer session.deinit();
    try session.expectBound(
        "WITH gone AS (DELETE FROM t WHERE d = $1 RETURNING id) " ++
            "INSERT INTO t SELECT id + 10, $2 FROM gone RETURNING *",
        &.{ .{ .text = "2024-1-2" }, .{ .text = "2025-5-6" } },
        "11|2025-05-06",
    );
    try session.expectBound(
        "WITH q AS (SELECT id FROM t WHERE d < $1) UPDATE t SET d = $2 FROM q " ++
            "WHERE t.id = q.id RETURNING t.*",
        &.{ .{ .text = "2024-12-31" }, .{ .text = "2026-7-8" } },
        "2|2026-07-08",
    );
}
test "a statement that changes a table reads the queries of its WITH" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER, b TEXT)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'c')",
        "INSERT INTO u VALUES (1, 100), (2, 200)",
    });
    defer session.deinit();
    try session.expect(
        "WITH q AS (SELECT id, v FROM u WHERE v > 100) INSERT INTO t SELECT id + 10, v, " ++
            "'q' FROM q RETURNING *",
        "12|200|q",
    );
    try session.expect(
        "WITH q AS (SELECT 7 AS x) INSERT INTO t VALUES (20, (SELECT x FROM q), 'v') " ++
            "RETURNING id, n + (SELECT x FROM q)",
        "20|14",
    );
    try session.expect(
        "WITH q (a) AS (SELECT max(v) FROM u) UPDATE t SET n = (SELECT a FROM q) WHERE " ++
            "id = 1 RETURNING *",
        "1|200|a",
    );
    try session.expect(
        "WITH q AS (SELECT * FROM u) UPDATE t SET n = q.v FROM q WHERE q.id = t.id " ++
            "RETURNING t.id, t.n, q.*",
        "1|100|1|100;2|200|2|200",
    );
    try session.expect(
        "WITH q AS (SELECT id FROM u) DELETE FROM t WHERE id IN (SELECT id FROM q) AND n " ++
            "= 100 RETURNING *, (SELECT count(*) FROM q)",
        "1|100|a|2",
    );
    try session.expect(
        "WITH q AS (SELECT id FROM u) DELETE FROM t USING q WHERE q.id = t.id RETURNING t.*",
        "2|200|b",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "3|30|c;12|200|q;20|7|v");
    try session.expect(
        "WITH q AS (SELECT 12 AS k) INSERT INTO t VALUES (12, 1, 'x') ON CONFLICT (id) " ++
            "DO UPDATE SET n = excluded.n + (SELECT k FROM q) WHERE t.id = (SELECT k FROM q) " ++
            "RETURNING *, (SELECT k FROM q)",
        "12|13|q|12",
    );
    try session.expect(
        "WITH RECURSIVE r (i) AS (SELECT 100 UNION ALL SELECT i + 1 FROM r WHERE i < " ++
            "103) INSERT INTO t SELECT i, i, 'r' FROM r RETURNING id",
        "100;101;102;103",
    );
    try session.expect(
        "WITH a AS (SELECT 1 AS x), b AS (SELECT x + 1 AS x FROM a) UPDATE t SET n = b.x " ++
            "FROM b, a WHERE t.id = 100 + a.x RETURNING t.id, n",
        "101|2",
    );
    try session.run("WITH q AS (SELECT id, v FROM u) MERGE INTO t USING q ON q.id + 100 " ++
        "= t.id WHEN MATCHED THEN UPDATE SET n = (SELECT count(*) FROM q) " ++
        "WHEN NOT MATCHED THEN INSERT VALUES (q.id + 300, q.v, 'm')");
    try session.expect(
        "SELECT * FROM t ORDER BY id",
        "3|30|c;12|13|q;20|7|v;100|100|r;101|2|r;102|2|r;103|103|r",
    );
    try session.expect(
        "WITH t AS (SELECT 101 AS id) DELETE FROM t WHERE id IN (SELECT id FROM t) RETURNING id",
        "101",
    );
    try session.expect("WITH q AS (SELECT 1) SELECT count(*) FROM t", "6");
    try session.expectError(
        error.AnalysisError,
        "WITH q AS (SELECT 1 AS x) UPDATE t SET n = q.x",
    );
    try session.expectError(error.AnalysisError, "WITH q AS (SELECT nope FROM u) DELETE FROM t");
    try session.expectError(
        error.AnalysisError,
        "WITH q AS (SELECT 1 AS x), q AS (SELECT 2 AS x) DELETE FROM t",
    );
    try session.expect(
        "WITH a AS (SELECT 1 AS x) INSERT INTO t WITH b AS (SELECT x + 500 AS y FROM a) " ++
            "SELECT y, y, 'two' FROM b RETURNING *",
        "501|501|two",
    );
}

test "a change in WITH gives the rows of its RETURNING" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER, b TEXT)",
        "CREATE TABLE old (id INTEGER, n INTEGER, b TEXT)",
        "CREATE TABLE log (id SERIAL PRIMARY KEY, what TEXT)",
        "INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'c'), (4, 40, 'd')",
    });
    defer session.deinit();
    try session.run("WITH gone AS (DELETE FROM t WHERE id < 3 RETURNING *) INSERT INTO " ++
        "old SELECT * FROM gone");
    try session.expect("SELECT * FROM t ORDER BY id", "3|30|c;4|40|d");
    try session.expect("SELECT * FROM old ORDER BY id", "1|10|a;2|20|b");
    try session.expect(
        "WITH new AS (INSERT INTO t VALUES (5, 50, 'e'), (6, 60, 'f') RETURNING id, n * " ++
            "2 AS twice) SELECT * FROM new ORDER BY id DESC",
        "6|120;5|100",
    );
    try session.expect(
        "WITH up AS (UPDATE t SET n = n + 1 WHERE id > 4 RETURNING id, n) SELECT t.id, " ++
            "t.n, up.n FROM t LEFT JOIN up ON up.id = t.id ORDER BY 1",
        "3|30|NULL;4|40|NULL;5|50|51;6|60|61",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "3|30|c;4|40|d;5|51|e;6|61|f");
    try session.expect(
        "WITH up (x, y) AS (UPDATE t SET n = 0 WHERE id = 3 RETURNING id, b) SELECT y || " ++
            "x FROM up",
        "c3",
    );
    try session.expect(
        "WITH a AS (INSERT INTO t VALUES (7, 70, 'g') RETURNING id), b AS (INSERT INTO " ++
            "log (what) SELECT 'made ' || id FROM a RETURNING id, what) SELECT a.id, b.id, " ++
            "what FROM a, b",
        "7|1|made 7",
    );
    try session.expect(
        "WITH a AS (DELETE FROM t WHERE id = 7 RETURNING *), b AS (SELECT id, n FROM a), " ++
            "c AS (INSERT INTO old SELECT id, n, 'c' FROM b RETURNING *) SELECT (SELECT " ++
            "count(*) FROM a), (SELECT count(*) FROM b), c.* FROM c",
        "1|1|7|70|c",
    );
    try session.expect("SELECT count(*) FROM t", "4");
    try session.expect(
        "WITH d AS (DELETE FROM t WHERE id = 100 RETURNING *) SELECT count(*), sum(n), " ++
            "max(b) FROM d",
        "0|NULL|NULL",
    );
    try session.expect(
        "WITH d AS (DELETE FROM t WHERE id = 6 RETURNING t.*, id AS again) SELECT * FROM d",
        "6|61|f|6",
    );
    try session.expect(
        "WITH k AS (UPDATE t AS x SET n = y.id FROM old y WHERE x.id = y.id + 2 " ++
            "RETURNING x.*, y.b AS yb) SELECT * FROM k ORDER BY id",
        "3|1|c|a;4|2|d|b",
    );
    try session.expect(
        "WITH s AS (SELECT * FROM t), d AS (DELETE FROM t WHERE id = 5 RETURNING *) " ++
            "SELECT (SELECT count(*) FROM s), (SELECT count(*) FROM d), (SELECT count(*) " ++
            "FROM t)",
        "3|1|3",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "3|1|c;4|2|d");
    try session.expect("SELECT id, what FROM log ORDER BY id", "1|made 7");
    try session.expect(
        "WITH d AS (DELETE FROM old RETURNING id) SELECT id FROM d UNION ALL SELECT id " ++
            "FROM t ORDER BY 1",
        "1;2;3;4;7",
    );
    try session.expect(
        "WITH d AS (INSERT INTO old VALUES (1, 2, 'x'), (3, 4, 'y') RETURNING *) SELECT " ++
            "q.id, q.b FROM (SELECT * FROM d WHERE n > 2) q",
        "3|y",
    );
    try session.expect(
        "WITH d AS (UPDATE old SET n = n * 10 RETURNING *) SELECT d1.id, d2.n FROM d d1 " ++
            "JOIN d d2 ON d1.id = d2.id ORDER BY 1",
        "1|20;3|40",
    );
}

test "a change in WITH runs once and to its end, also if nothing reads it" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "CREATE TABLE log (what TEXT)",
        "INSERT INTO t VALUES (1, 1), (2, 2), (3, 3)",
    });
    defer session.deinit();
    try session.expect("WITH x AS (INSERT INTO log VALUES ('one')) SELECT 1", "1");
    try session.expect(
        "WITH x AS (INSERT INTO log VALUES ('two') RETURNING what) SELECT 2 WHERE false",
        "",
    );
    try session.expect(
        "WITH x AS (UPDATE t SET n = n * 10 RETURNING id) SELECT id FROM x ORDER BY id LIMIT 1",
        "1",
    );
    try session.expect(
        "WITH x AS (DELETE FROM t WHERE id = 3) INSERT INTO log VALUES ('three') RETURNING what",
        "three",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|10;2|20");
    try session.expect("SELECT * FROM log", "one;two;three");
    try session.run("WITH a AS (INSERT INTO log VALUES ('a')), b AS (INSERT INTO log " ++
        "VALUES ('b')), c AS (INSERT INTO log VALUES ('c')) INSERT INTO log " ++
        "VALUES ('main')");
    try session.expect("SELECT * FROM log", "one;two;three;main;c;b;a");
    try session.expect(
        "WITH a AS (INSERT INTO log VALUES ('a2') RETURNING what), b AS (INSERT INTO log " ++
            "SELECT 'b2 after ' || what FROM a) SELECT 5",
        "5",
    );
    try session.expect("SELECT count(*), max(what) FROM log", "9|two");
    try session.expect(
        "WITH a AS (UPDATE t SET n = 5 WHERE id = 1), b AS (UPDATE t SET n = 6 WHERE id " ++
            "= 1) UPDATE t SET n = 7 WHERE id = 1 RETURNING *",
        "1|7",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|7;2|20");
    try session.expect(
        "WITH a AS (UPDATE t SET n = 5 WHERE id = 1 RETURNING *), b AS (UPDATE t SET n = " ++
            "6 RETURNING *) SELECT a.id, a.n, b.id, b.n FROM a, b ORDER BY 1, 3",
        "1|5|2|6",
    );
    try session.expect(
        "WITH a AS (UPDATE t SET n = 8 WHERE id = 1), b AS (DELETE FROM t WHERE id = 1) " ++
            "SELECT count(*) FROM t",
        "2",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "2|6");
    try session.expect(
        "WITH a AS (DELETE FROM t WHERE id = 1) UPDATE t SET n = 9 RETURNING *",
        "2|9",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "2|9");
}

test "keys that one change frees and another takes" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER UNIQUE)",
        "INSERT INTO t VALUES (1, 10), (2, 20)",
    });
    defer session.deinit();
    try session.expect(
        "WITH d AS (DELETE FROM t WHERE id = 1 RETURNING *) INSERT INTO t SELECT id, n + " ++
            "1 FROM d RETURNING *",
        "1|11",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "WITH a AS (INSERT INTO t VALUES (3, 30)) INSERT INTO t VALUES (4, 30)",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|11;2|20");
    try session.expect(
        "WITH a AS (INSERT INTO t VALUES (3, 30) RETURNING id) INSERT INTO t SELECT id, " ++
            "31 FROM a ON CONFLICT DO NOTHING RETURNING *",
        "",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|11;2|20;3|30");
    try session.expect(
        "WITH a AS (INSERT INTO t VALUES (3, 99), (5, 50), (6, 20) ON CONFLICT DO " ++
            "NOTHING RETURNING *) SELECT * FROM a",
        "5|50",
    );
    try session.expect(
        "WITH a AS (INSERT INTO t VALUES (3, 99), (6, 60) ON CONFLICT (id) DO UPDATE SET " ++
            "n = excluded.n RETURNING *) SELECT a.*, (SELECT count(*) FROM t) FROM a ORDER " ++
            "BY 1",
        "3|99|4;6|60|4",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|11;2|20;3|99;5|50;6|60");
    try session.expect(
        "WITH new AS (INSERT INTO t VALUES (6, 0) ON CONFLICT (id) DO NOTHING RETURNING " ++
            "id) SELECT 'new', id FROM new UNION ALL SELECT 'old', id FROM t WHERE id = 6",
        "old|6",
    );
    try session.expect(
        "WITH new AS (INSERT INTO t VALUES (7, 0) ON CONFLICT (id) DO NOTHING RETURNING " ++
            "id) SELECT 'new', id FROM new UNION ALL SELECT 'old', id FROM t WHERE id = 7",
        "new|7",
    );
    try session.expectError(
        error.CardinalityViolation,
        "WITH a AS (UPDATE t SET n = 1000 WHERE id = 6 RETURNING id) INSERT INTO t " ++
            "SELECT id, 1 FROM a ON CONFLICT (id) DO UPDATE SET n = 2",
    );
    try session.expect("SELECT * FROM t WHERE id = 6", "6|60");
}

test "MERGE with changes in its WITH" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "CREATE TABLE s (id INTEGER, n INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20), (3, 30)",
        "INSERT INTO s VALUES (1, 1), (3, 3), (4, 4)",
    });
    defer session.deinit();
    try session.run("WITH moved AS (DELETE FROM s WHERE n > 1 RETURNING *) MERGE INTO t " ++
        "USING moved ON moved.id = t.id WHEN MATCHED THEN UPDATE SET n = " ++
        "moved.n WHEN NOT MATCHED THEN INSERT VALUES (moved.id, moved.n)");
    try session.expect("SELECT * FROM t ORDER BY id", "1|10;2|20;3|3;4|4");
    try session.expect("SELECT * FROM s", "1|1");
    try session.run("WITH x AS (UPDATE t SET n = 0 WHERE id = 1) MERGE INTO t USING s ON " ++
        "s.id = t.id WHEN MATCHED THEN DELETE");
    try session.expect("SELECT * FROM t ORDER BY id", "2|20;3|3;4|4");
}

test "what WITH refuses for changes" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "CREATE TABLE u (id INTEGER)",
        "INSERT INTO t VALUES (1, 1)",
    });
    defer session.deinit();
    try session.expectError(error.AnalysisError, "WITH x AS (DELETE FROM t) SELECT * FROM x");
    try session.expectError(
        error.ParseError,
        "SELECT * FROM (WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x) q",
    );
    try session.expectError(
        error.ParseError,
        "SELECT (WITH x AS (DELETE FROM t RETURNING *) SELECT count(*) FROM x)",
    );
    try session.expectError(
        error.ParseError,
        "INSERT INTO u WITH x AS (DELETE FROM t RETURNING *) SELECT id FROM x",
    );
    try session.expectError(
        error.ParseError,
        "WITH a AS (WITH b AS (DELETE FROM t RETURNING *) SELECT * FROM b) SELECT * FROM a",
    );
    try session.expectError(
        error.ParseError,
        "CREATE VIEW v AS WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x",
    );
    try session.expectError(
        error.ParseError,
        "WITH x AS (MERGE INTO t USING u ON t.id = u.id WHEN MATCHED THEN DELETE) SELECT 1",
    );
    try session.expectError(
        error.AnalysisError,
        "WITH RECURSIVE x AS (DELETE FROM t WHERE id IN (SELECT id FROM x) RETURNING id) " ++
            "SELECT * FROM x",
    );
    try session.expectError(
        error.AnalysisError,
        "WITH x AS (UPDATE t SET nope = 1 RETURNING *) SELECT * FROM x",
    );
    try session.expectError(
        error.AnalysisError,
        "WITH x AS (UPDATE t SET n = 1 RETURNING id) SELECT n FROM x",
    );
    try session.expectError(
        error.AnalysisError,
        "WITH x (a, b, c) AS (UPDATE t SET n = 1 RETURNING id, n) SELECT * FROM x",
    );
    try session.expect("SELECT * FROM t", "1|1");
}

test "an error in one part takes back all parts" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER CHECK (n < 100))",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1, 1), (2, 2)",
        "INSERT INTO u VALUES (1)",
    });
    defer session.deinit();
    try session.expectError(
        error.CheckConstraintViolation,
        "WITH a AS (INSERT INTO u VALUES (5) RETURNING id) UPDATE t SET n = 100 FROM a",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "WITH a AS (DELETE FROM t RETURNING id) INSERT INTO u SELECT id FROM a",
    );
    try session.expectError(
        error.DivisionByZero,
        "WITH a AS (DELETE FROM t RETURNING id) SELECT 1 / (id - 1) FROM a",
    );
    try session.expectError(
        error.DivisionByZero,
        "WITH a AS (DELETE FROM t RETURNING 1 / (id - 1) AS x) SELECT 1",
    );
    try session.expect("SELECT (SELECT count(*) FROM t), (SELECT count(*) FROM u)", "2|1");
    try session.run("BEGIN");
    try session.expect(
        "WITH a AS (DELETE FROM t WHERE id = 1 RETURNING id) SELECT id, (SELECT count(*) " ++
            "FROM t) FROM a",
        "1|2",
    );
    try session.expect("SELECT count(*) FROM t", "1");
    try session.run("ROLLBACK");
    try session.expect("SELECT count(*) FROM t", "2");
}

test "foreign keys look at what all parts have done" {
    var session = try Session.init(&.{
        "CREATE TABLE p (id INTEGER PRIMARY KEY)",
        "CREATE TABLE c (id INTEGER PRIMARY KEY, pid INTEGER REFERENCES p (id))",
        "CREATE TABLE d (id INTEGER PRIMARY KEY, pid INTEGER REFERENCES p (id) ON DELETE " ++
            "CASCADE)",
        "INSERT INTO p VALUES (1), (2)",
        "INSERT INTO c VALUES (1, 1)",
        "INSERT INTO d VALUES (1, 2), (2, 2)",
    });
    defer session.deinit();
    try session.expect(
        "WITH new AS (INSERT INTO p VALUES (3) RETURNING id) INSERT INTO c SELECT 3, id " ++
            "FROM new RETURNING *",
        "3|3",
    );
    try session.expect(
        "WITH x AS (DELETE FROM c WHERE pid = 1) DELETE FROM p WHERE id = 1 RETURNING *",
        "1",
    );
    try session.expect(
        "WITH x AS (INSERT INTO c VALUES (4, 4)) INSERT INTO p VALUES (4) RETURNING *",
        "4",
    );
    try session.expect(
        "WITH x AS (DELETE FROM p WHERE id = 2 RETURNING *) SELECT x.*, (SELECT count(*) " ++
            "FROM d) FROM x",
        "2|2",
    );
    try session.expect("SELECT count(*) FROM d", "0");
    try session.expect("SELECT * FROM p ORDER BY id", "3;4");
    try session.expect("SELECT * FROM c ORDER BY id", "3|3;4|4");
}

test "triggers of changes in WITH" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "CREATE TABLE log (id SERIAL PRIMARY KEY, what TEXT)",
        "INSERT INTO t VALUES (1, 1), (2, 2)",
        "CREATE TRIGGER a1 AFTER INSERT ON t FOR EACH ROW AS 'INSERT INTO log (what) " ++
            "VALUES (''new '' || NEW.id)'",
        "CREATE TRIGGER a2 AFTER DELETE ON t FOR EACH ROW AS 'INSERT INTO log (what) " ++
            "VALUES (''gone '' || OLD.id)'",
        "CREATE TRIGGER a3 BEFORE UPDATE ON t FOR EACH ROW AS 'INSERT INTO log (what) " ++
            "VALUES (''to '' || NEW.n)'",
        "CREATE TRIGGER a4 AFTER UPDATE ON t FOR EACH STATEMENT AS 'INSERT INTO log " ++
            "(what) VALUES (''updated'')'",
    });
    defer session.deinit();
    try session.expect(
        "WITH d AS (DELETE FROM t WHERE id = 1 RETURNING id) INSERT INTO t SELECT id + " ++
            "10, 0 FROM d RETURNING *",
        "11|0",
    );
    try session.expect("SELECT what FROM log ORDER BY id", "gone 1;new 11");
    try session.expect(
        "WITH u AS (UPDATE t SET n = 5 RETURNING id) SELECT id, (SELECT count(*) FROM " ++
            "log) >= 2 FROM u ORDER BY id",
        "2|t;11|t",
    );
    try session.expect("SELECT what FROM log ORDER BY id", "gone 1;new 11;to 5;to 5;updated");
}

test "the names in WITH do not hide tables from policies, defaults and checks" {
    var session = try Session.init(&.{
        "CREATE TABLE allowed (id INTEGER)",
        "CREATE TABLE t (id INTEGER, n INTEGER)",
        "CREATE TABLE src (id INTEGER)",
        "INSERT INTO allowed VALUES (1)",
        "INSERT INTO t VALUES (1, 1), (2, 2)",
        "INSERT INTO src VALUES (1), (2), (3)",
        "ALTER TABLE t ENABLE ROW LEVEL SECURITY",
        "CREATE POLICY p ON t USING (id IN (SELECT id FROM allowed))",
    });
    defer session.deinit();
    try session.expect("WITH allowed AS (SELECT 2 AS id) SELECT * FROM t", "1|1");
    try session.expect("WITH allowed AS (SELECT 2 AS id) UPDATE t SET n = 9 RETURNING *", "1|9");
    try session.expect(
        "WITH allowed AS (SELECT 2 AS id) UPDATE t SET n = 8 FROM src WHERE src.id = " ++
            "t.id RETURNING t.*",
        "1|8",
    );
    try session.expect(
        "WITH allowed AS (SELECT 2 AS id) DELETE FROM t WHERE id IN (SELECT id FROM " ++
            "allowed) RETURNING *",
        "",
    );
    try session.run("WITH allowed AS (SELECT 2 AS id) MERGE INTO t USING src ON src.id = " ++
        "t.id WHEN MATCHED THEN UPDATE SET n = 7");
    try session.expect(
        "WITH d AS (WITH allowed AS (SELECT 2 AS id) DELETE FROM t RETURNING *) SELECT * FROM d",
        "1|7",
    );
}

test "changes in WITH go through views and give defaults" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id SERIAL PRIMARY KEY, n INTEGER DEFAULT 7, twice INTEGER " ++
            "GENERATED ALWAYS AS (n * 2) STORED)",
        "CREATE TABLE log (id INTEGER, note TEXT DEFAULT 'none')",
        "CREATE VIEW v AS SELECT id, n FROM t WHERE n > 5",
        "INSERT INTO t (n) VALUES (1), (10)",
    });
    defer session.deinit();
    try session.expect(
        "WITH a AS (INSERT INTO v (n) VALUES (20), (3) RETURNING *) SELECT * FROM a ORDER BY id",
        "3|20;4|3",
    );
    try session.expect(
        "WITH a AS (INSERT INTO t DEFAULT VALUES RETURNING *) INSERT INTO log (id) " ++
            "SELECT twice FROM a RETURNING *",
        "14|none",
    );
    try session.expect(
        "WITH a AS (UPDATE v SET n = n + 1 RETURNING *) SELECT * FROM a ORDER BY id",
        "2|11;3|21;5|8",
    );
    try session.expect(
        "WITH a AS (UPDATE v SET n = 7 WHERE id = 2 RETURNING *), b AS (DELETE FROM v " ++
            "WHERE id = 3 RETURNING *) SELECT * FROM a UNION ALL SELECT * FROM b",
        "2|7;3|21",
    );
    try session.expect(
        "WITH a AS (SELECT 100 AS x) UPDATE v SET n = (SELECT x FROM a) WHERE v.id = 5 " ++
            "RETURNING *, (SELECT x FROM a)",
        "5|100|100",
    );
    try session.expect(
        "WITH a AS (INSERT INTO log VALUES (1, DEFAULT), (2, NULL) RETURNING *) SELECT * " ++
            "FROM a ORDER BY id",
        "1|none;2|NULL",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|1|2;2|7|14;4|3|6;5|100|200");
}

test "a change in WITH can move a key" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20), (3, 30)",
    });
    defer session.deinit();
    try session.expect(
        "WITH a AS (UPDATE t SET id = id + 10 WHERE id < 3 RETURNING *) SELECT a.id, " ++
            "t.id FROM a JOIN t ON t.id = a.id - 10 ORDER BY 1",
        "11|1;12|2",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "3|30;11|10;12|20");
    try session.expect(
        "WITH a AS (UPDATE t SET id = 50 WHERE id = 3 RETURNING *) INSERT INTO t SELECT " ++
            "51, n FROM a RETURNING *",
        "51|30",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "WITH a AS (UPDATE t SET id = 60 WHERE id = 50) INSERT INTO t VALUES (60, 0)",
    );
    try session.expect(
        "WITH a AS (INSERT INTO t VALUES (11, 0), (70, 70) ON CONFLICT (id) DO UPDATE " ++
            "SET n = t.n + 1 WHERE t.n < 5 RETURNING *), b AS (INSERT INTO t VALUES (12, 0) " ++
            "ON CONFLICT (id) DO UPDATE SET n = -t.n RETURNING *) SELECT * FROM a UNION ALL " ++
            "SELECT * FROM b",
        "70|70;12|-20",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "11|10;12|-20;50|30;51|30;70|70");
}

test "RETURNING reads the other queries of WITH" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20)",
        "INSERT INTO u VALUES (1, 100), (2, 200)",
    });
    defer session.deinit();
    try session.expect(
        "WITH a AS (UPDATE u SET n = n + 1 RETURNING *) UPDATE t SET n = 0 WHERE id = 1 " ++
            "RETURNING *, (SELECT n FROM a WHERE a.id = t.id), (SELECT n FROM u WHERE u.id = " ++
            "t.id)",
        "1|0|101|100",
    );
    try session.expect(
        "WITH a AS (DELETE FROM u WHERE id = 1 RETURNING *), b AS (INSERT INTO t VALUES " ++
            "(3, 30) RETURNING *, (SELECT n FROM a) AS old) SELECT *, (SELECT count(*) FROM " ++
            "t) FROM b",
        "3|30|101|2",
    );
    try session.expect(
        "WITH a AS (SELECT sum(n) AS s FROM t), b AS (UPDATE t SET n = (SELECT s FROM a) " ++
            "RETURNING *, (SELECT max(n) FROM t) AS m) SELECT * FROM b ORDER BY id",
        "1|50|30;2|50|30;3|50|30",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|50;2|50;3|50");
    try session.expect("SELECT * FROM u ORDER BY id", "2|201");
}

test "sorting, grouping and windows over the rows of a change" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, g TEXT, n INTEGER)",
        "INSERT INTO t SELECT i, CASE WHEN i % 3 = 0 THEN 'x' ELSE 'y' END, i * 2 FROM " ++
            "generate_series(1, 50) AS i",
    });
    defer session.deinit();
    try session.expect(
        "WITH a AS (UPDATE t SET n = n + 1 WHERE id <= 20 RETURNING *) SELECT g, " ++
            "count(*), sum(n) FROM a GROUP BY g ORDER BY g",
        "x|6|132;y|14|308",
    );
    try session.expect(
        "WITH a AS (DELETE FROM t WHERE id > 45 RETURNING *) SELECT id, sum(n) OVER " ++
            "(ORDER BY id) FROM a ORDER BY id",
        "46|92;47|186;48|282;49|380;50|480",
    );
    try session.expect(
        "WITH a AS (DELETE FROM t WHERE id > 40 RETURNING *) SELECT DISTINCT g FROM a ORDER BY g",
        "x;y",
    );
    try session.expect(
        "WITH a AS (DELETE FROM t WHERE id > 35 RETURNING *) SELECT id FROM a EXCEPT " ++
            "SELECT id FROM t WHERE id > 37 ORDER BY id",
        "36;37",
    );
    try session.expect(
        "WITH a AS (DELETE FROM t WHERE id > 30 RETURNING *) SELECT count(*) FROM a " ++
            "WHERE EXISTS (SELECT 1 FROM t WHERE t.id = a.id)",
        "5",
    );
    try session.expect("SELECT count(*), sum(n) FROM t", "30|950");
    try session.expect(
        "WITH a AS (DELETE FROM t RETURNING *) SELECT array_agg(id ORDER BY id) FROM a " ++
            "WHERE id < 5",
        "{1,2,3,4}",
    );
    try session.expect("SELECT count(*) FROM t", "0");
}

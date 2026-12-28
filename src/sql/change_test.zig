//! `UPDATE ... FROM`, `DELETE ... USING` and other names for the table that changes, checked against
//! the answers of PostgreSQL 16.

const std = @import("std");
const Session = @import("answer_test.zig").Session;

test "parameters take the types of the columns beside them" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, d DATE, n INTEGER)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, d DATE)",
        "INSERT INTO t VALUES (1, NULL, 1), (2, NULL, 2)",
        "INSERT INTO u VALUES (1, '2024-01-02'), (2, '2024-03-04')",
    });
    defer session.deinit();
    try session.expectBound(
        "UPDATE t SET d = $1, n = u.id + $2 FROM u WHERE u.id = t.id AND u.d > $3 RETURNING t.*",
        &.{ .{ .text = "2025-1-1" }, .{ .integer = 5 }, .{ .text = "2024-2-2" } },
        "2|2025-01-01|7",
    );
    try session.expectBound(
        "UPDATE t SET (d, n) = ($1, $2) WHERE id = 1 RETURNING d, n",
        &.{ .{ .text = "2025-2-3" }, .{ .integer = 6 } },
        "2025-02-03|6",
    );
    try session.expectBound(
        "DELETE FROM t USING u WHERE u.id = t.id AND t.d = $1 RETURNING t.id, u.d",
        &.{.{ .text = "2025-2-3" }},
        "1|2024-01-02",
    );
}

test "a view takes another name, but no tables beside it" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, kind TEXT)",
        "INSERT INTO t VALUES (1, 10, 'x'), (2, 20, 'y')",
        "CREATE VIEW v AS SELECT id AS k, a * 2 AS twice, a FROM t WHERE kind = 'x'",
    });
    defer session.deinit();
    try session.expect(
        "UPDATE v AS w SET a = w.twice + 1 WHERE w.k > 0 RETURNING w.*",
        "1|42|21",
    );
    for ([_][]const u8{
        "UPDATE v SET a = 1 FROM t WHERE t.id = v.k",
        "DELETE FROM v USING t WHERE t.id = v.k",
    }) |sql| try session.expectError(error.ViewNotUpdatable, sql);
    try session.expect("SELECT a FROM t ORDER BY id", "21;20");
    // A view can stand beside the table.
    try session.expect(
        "UPDATE t SET a = twice FROM v WHERE v.k = t.id RETURNING t.id, t.a",
        "1|42",
    );
}

test "a statement with other tables finds its rows with an index" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)",
        "INSERT INTO t SELECT g, g FROM generate_series(1, 300) g",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO u VALUES (1), (2)",
    });
    defer session.deinit();
    // A division by zero in a row that the index does not give is no error.
    try session.expect(
        "UPDATE t SET a = 1000 / (t.a - 7) FROM u WHERE t.id = 9 AND u.id = 2 RETURNING t.*",
        "9|500",
    );
    try session.expect("SELECT count(*) FROM t WHERE a <> id", "1");
}

test "UPDATE reads other tables in FROM" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b TEXT)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, tid INTEGER, v INTEGER)",
        "INSERT INTO t VALUES (1, 10, 'x'), (2, 20, 'y'), (3, 30, 'z')",
        "INSERT INTO u VALUES (1, 1, 100), (2, 2, 200), (3, 9, 300)",
    });
    defer session.deinit();
    try session.expect(
        "UPDATE t SET a = u.v FROM u WHERE u.tid = t.id AND t.id = 1 RETURNING *",
        "1|100|x|1|1|100",
    );
    try session.expect(
        "UPDATE t SET a = u.v + a, b = b || u.id FROM u WHERE tid = t.id AND v = 200 " ++
            "RETURNING t.*, u.v, a - 1 AS less",
        "2|220|y2|200|219",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|100|x;2|220|y2;3|30|z");
    try session.expect(
        "UPDATE t AS k SET a = k.a + 1 FROM u WHERE u.tid = k.id AND k.a = 100 RETURNING " ++
            "k.id, k.a, u.id",
        "1|101|1",
    );
    try session.expect(
        "UPDATE t k SET a = q.n FROM (SELECT tid, sum(v) AS n FROM u GROUP BY tid) q " ++
            "WHERE q.tid = k.id AND k.id = 2 RETURNING k.a, q.*",
        "200|2|200",
    );
    try session.run("UPDATE t SET b = v.b FROM (VALUES (1, 'one'), (3, 'three')) AS " ++
        "v(id, b) WHERE v.id = t.id");
    try session.expect("SELECT * FROM t ORDER BY id", "1|101|one;2|200|y2;3|30|three");
    try session.expect(
        "UPDATE t SET a = 0 FROM u WHERE u.tid = t.id AND u.v > 1000 RETURNING *",
        "",
    );
    try session.expect(
        "UPDATE t SET a = other.a FROM t other WHERE other.id = t.id - 1 AND t.id = 3 " ++
            "RETURNING t.id, t.a, other.id",
        "3|200|2",
    );
    try session.expect(
        "UPDATE t SET a = 5 FROM u JOIN t x ON x.id = u.tid WHERE t.id = x.id + 1 AND " ++
            "x.id = 1 RETURNING t.id, u.id, x.id",
        "2|1|1",
    );
    try session.expect(
        "UPDATE t SET a = 6 FROM u LEFT JOIN t x ON x.id = u.tid WHERE t.id = 3 AND x.id " ++
            "IS NULL RETURNING t.id, u.id, x.id",
        "3|3|NULL",
    );
    try session.expect(
        "UPDATE t SET a = 7 FROM u a RIGHT JOIN u b ON a.id = b.id + 1 WHERE t.id = 1 " ++
            "AND b.id = 3 RETURNING t.id, a.id, b.id",
        "1|NULL|3",
    );
    try session.expect(
        "UPDATE t SET a = 8 FROM u, LATERAL (SELECT u.v * 2 AS w) l WHERE t.id = u.tid " ++
            "AND l.w = 200 RETURNING t.id, w",
        "1|200",
    );
    try session.expect(
        "UPDATE t SET a = (SELECT max(x.v) FROM u x WHERE x.id > u.id) FROM u WHERE " ++
            "u.tid = t.id AND t.id = 1 RETURNING t.a, (SELECT count(*) FROM u x WHERE x.v <= " ++
            "t.a)",
        "300|3",
    );
    try session.expect(
        "UPDATE t SET a = 9 FROM generate_series(1, 3) g WHERE g = t.id AND g = 2 " ++
            "RETURNING t.id, g",
        "2|2",
    );
    try session.run("UPDATE t SET a = 1 FROM u");
    try session.expect("SELECT * FROM t ORDER BY id", "1|1|one;2|1|y2;3|1|three");
    try session.run("UPDATE t SET a = id");
    try session.expect(
        "UPDATE public.t SET a = public.t.a + 1 FROM public.u WHERE public.u.tid = " ++
            "public.t.id AND public.u.id = 1 RETURNING public.t.*",
        "1|2|one",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|2|one;2|2|y2;3|3|three");
}

test "a row that has several partners changes once" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "CREATE TABLE u (tid INTEGER, v INTEGER)",
        "INSERT INTO t VALUES (1, 0), (2, 0), (3, 0)",
        "INSERT INTO u VALUES (1, 5), (1, 5), (1, 5), (2, 7)",
    });
    defer session.deinit();
    try session.run("UPDATE t SET n = n + v FROM u WHERE tid = id");
    try session.expect("SELECT * FROM t ORDER BY id", "1|5;2|7;3|0");
    try session.expect(
        "DELETE FROM t USING u WHERE tid = id AND v = 5 RETURNING t.*, v",
        "1|5|5",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "2|7;3|0");
    try session.run("DELETE FROM t USING u");
    try session.expect("SELECT count(*) FROM t", "0");
}

test "FROM does not see the table that changes" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, tid INTEGER, v INTEGER)",
        "INSERT INTO t VALUES (1, 10)",
    });
    defer session.deinit();
    try session.expectError(
        error.AnalysisError,
        "UPDATE t x SET a = 1 FROM LATERAL (SELECT v FROM u WHERE u.tid = x.id) s",
    );
    try session.expectError(
        error.AnalysisError,
        "UPDATE t SET a = 1 FROM u JOIN u w ON w.tid = t.id",
    );
    try session.expectError(error.AnalysisError, "UPDATE t SET a = 1 FROM t WHERE true");
    try session.expectError(error.AnalysisError, "UPDATE t SET a = 1 FROM u t WHERE true");
    try session.expectError(error.AnalysisError, "DELETE FROM t USING t WHERE true");
    try session.expectError(error.AnalysisError, "UPDATE t SET a = 1 FROM u WHERE id = 1");
    try session.expectError(error.AnalysisError, "UPDATE t x SET a = t.a");
    try session.expectError(error.AnalysisError, "UPDATE t x SET a = 1 WHERE t.id = 1");
    try session.expectError(error.AnalysisError, "DELETE FROM t x WHERE t.id = 1");
    try session.expectError(error.AnalysisError, "UPDATE t x SET a = 1 RETURNING t.*");
    try session.expectError(error.AnalysisError, "UPDATE t SET a = 1 FROM nothing");
    try session.expectError(error.AnalysisError, "UPDATE t SET v = 1 FROM u");
    try session.expectError(
        error.AnalysisError,
        "UPDATE t SET a = 1 FROM u WHERE u.id = nothing.id",
    );
    try session.expectError(error.AnalysisError, "UPDATE t SET a = 1 FROM u WHERE u.id");
    try session.expect("SELECT * FROM t", "1|10");
}

test "DELETE reads other tables in USING" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b TEXT)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, tid INTEGER, v INTEGER)",
        "INSERT INTO t VALUES (1, 10, 'x'), (2, 20, 'y'), (3, 30, 'z'), (4, 40, 'w'), " ++
            "(5, 50, NULL)",
        "INSERT INTO u VALUES (1, 1, 100), (2, 2, 200), (3, 9, 300)",
    });
    defer session.deinit();
    try session.expect(
        "DELETE FROM t USING u WHERE u.tid = t.id AND u.v = 200 RETURNING *",
        "2|20|y|2|2|200",
    );
    try session.expect(
        "DELETE FROM t AS x USING u, t y WHERE x.id = u.id AND y.id = x.id + 1 RETURNING " ++
            "x.id, u.v, y.b",
        "3|300|w",
    );
    try session.expect(
        "DELETE FROM t x USING t y WHERE x.a = y.a + 10 AND y.id = 4 RETURNING x.id, y.id",
        "5|4",
    );
    try session.expect("DELETE FROM t x WHERE x.id = 1 RETURNING x.*", "1|10|x");
    try session.expect("SELECT * FROM t ORDER BY id", "4|40|w");
    try session.run("DELETE FROM t USING (SELECT 1 AS one) q WHERE false");
}

test "SET gives values to several columns at once" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER DEFAULT 7, b TEXT)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, tid INTEGER, v INTEGER)",
        "INSERT INTO t VALUES (1, 10, 'x'), (2, 20, 'y'), (3, 30, 'z')",
        "INSERT INTO u VALUES (1, 1, 100), (2, 1, 200), (3, 2, 300)",
    });
    defer session.deinit();
    try session.expect("UPDATE t SET (a, b) = (5, 'q') WHERE id = 1 RETURNING *", "1|5|q");
    try session.expect(
        "UPDATE t SET (a, b) = ROW(DEFAULT, b || a) WHERE id = 1 RETURNING *",
        "1|7|q5",
    );
    try session.expect("UPDATE t SET (a) = ROW(8), b = 'c' WHERE id = 1 RETURNING *", "1|8|c");
    try session.run("UPDATE t SET (b, a) = (SELECT 'v' || v, id FROM u WHERE tid = t.id " ++
        "ORDER BY v LIMIT 1)");
    try session.expect("SELECT * FROM t ORDER BY id", "1|1|v100;2|3|v300;3|NULL|NULL");
    try session.expect(
        "UPDATE t SET (a, b) = (SELECT * FROM (VALUES (1, 'k')) q) WHERE id = 1 RETURNING *",
        "1|1|k",
    );
    try session.expect(
        "UPDATE t SET (a, b) = (VALUES (2, 'l')) WHERE id = 1 RETURNING *",
        "1|2|l",
    );
    try session.expect(
        "UPDATE t x SET (a, b) = (SELECT x.a + u.v, max(w.b) FROM t w) FROM u WHERE u.id " ++
            "= 1 AND x.id = u.tid RETURNING x.*",
        "1|102|v300",
    );
    try session.expect(
        "UPDATE t SET (a, b) = ((SELECT 9), 'n') WHERE id = 1 RETURNING *",
        "1|9|n",
    );
    try session.expectError(error.ParseError, "UPDATE t SET (a) = (1)");
    try session.expectError(error.ParseError, "UPDATE t SET (a, b) = 3");
    try session.expectError(error.ParseError, "UPDATE t SET (a, b) = (1, 2, 3)");
    try session.expectError(error.ParseError, "UPDATE t SET (a, b) = ROW(1)");
    try session.expectError(error.AnalysisError, "UPDATE t SET (a, b) = (SELECT v FROM u)");
    try session.expectError(
        error.AnalysisError,
        "UPDATE t SET (a, b) = (SELECT v, id, id FROM u)",
    );
    try session.expectError(error.AnalysisError, "UPDATE t SET (a, a) = (1, 2)");
    try session.expectError(error.AnalysisError, "UPDATE t SET (a, c) = (1, 2)");
    try session.expectError(
        error.CardinalityViolation,
        "UPDATE t SET (a, b) = (SELECT v, 'x' FROM u)",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|9|n;2|3|v300;3|NULL|NULL");
}

test "the types of FROM reach the values" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, d DATE, n NUMERIC(6, 2), s TEXT)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, d DATE, r REAL)",
        "INSERT INTO t VALUES (1, '2024-01-02', 1.5, 'a'), (2, NULL, NULL, NULL)",
        "INSERT INTO u VALUES (1, '2024-03-04', 2.25), (2, '2024-05-06', 0.5)",
    });
    defer session.deinit();
    try session.expect(
        "UPDATE t SET d = u.d + 1, n = u.r, s = u.d FROM u WHERE u.id = t.id AND t.id = " ++
            "1 RETURNING t.*",
        "1|2024-03-05|2.25|2024-03-04",
    );
    try session.expect(
        "UPDATE t SET n = coalesce(t.n, 1) / 4, d = coalesce(t.d, '2020-2-2') FROM u " ++
            "WHERE t.id = u.id AND u.d > '2024-4-4' RETURNING t.*",
        "2|2020-02-02|0.25|NULL",
    );
    try session.expect(
        "UPDATE t SET (d, n) = (SELECT u.d, 3) FROM u WHERE u.id = 2 AND t.id = 2 " ++
            "RETURNING t.d, t.n",
        "2024-05-06|3.00",
    );
    try session.expectError(error.TypeMismatch, "UPDATE t SET d = u.r FROM u");
    try session.expectError(error.TypeMismatch, "UPDATE t SET (id, d) = (SELECT 1, 2)");
}

test "constraints and indexes hold after UPDATE FROM" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER UNIQUE, a INTEGER CHECK (a < " ++
            "100), g INTEGER GENERATED ALWAYS AS (a * 2) STORED)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, v INTEGER)",
        "CREATE INDEX t_a ON t (a)",
        "INSERT INTO t (id, k, a) VALUES (1, 1, 10), (2, 2, 20), (3, 3, 30)",
        "INSERT INTO u VALUES (1, 2), (2, 3), (3, 1), (4, 100)",
    });
    defer session.deinit();
    try session.run("UPDATE t SET k = u.v * 10 FROM u WHERE u.id = t.id");
    try session.expect("SELECT * FROM t ORDER BY k", "3|10|30|60;1|20|10|20;2|30|20|40");
    try session.expect("SELECT id FROM t WHERE k = 30", "2");
    try session.expect("SELECT id FROM t WHERE k = 3", "");
    try session.expectError(
        error.CheckConstraintViolation,
        "UPDATE t SET a = u.v FROM u WHERE u.id = 4",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "UPDATE t SET k = 1 FROM u WHERE u.id = t.id",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "UPDATE t SET id = t.id + 1 FROM u WHERE u.id = t.id AND t.id < 3",
    );
    try session.expect(
        "UPDATE t SET a = a + u.v FROM u WHERE u.id = t.id AND t.a = 10 RETURNING t.*",
        "1|20|12|24",
    );
    try session.expect("SELECT id FROM t WHERE a = 12", "1");
    try session.expect("SELECT id FROM t WHERE a = 10", "");
    try session.expect(
        "DELETE FROM t USING u WHERE u.v * 10 = t.k AND t.a = 20 RETURNING t.id, u.id",
        "2|2",
    );
    try session.expect("SELECT id, k FROM t ORDER BY id", "1|20;3|10");
    try session.expect("SELECT count(*) FROM t WHERE k = 30", "0");
}

test "policies hide rows from UPDATE FROM" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, owner TEXT)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t VALUES (1, 10, 'me'), (2, 0, 'you'), (3, 30, 'me'), (4, 40, 'us')",
        "INSERT INTO u VALUES (1, 1), (2, 2), (3, 3), (4, 4)",
        "CREATE POLICY reads ON t FOR SELECT USING (owner <> 'you')",
        "CREATE POLICY changes ON t FOR UPDATE USING (owner = 'me') WITH CHECK (a < 100)",
        "CREATE POLICY removes ON t FOR DELETE USING (owner = 'us')",
        "ALTER TABLE t ENABLE ROW LEVEL SECURITY",
    });
    defer session.deinit();
    try session.run("UPDATE t SET a = a + v FROM u WHERE u.id = t.id AND 100 / t.a > 0");
    try session.expect("SELECT * FROM t ORDER BY id", "1|11|me;3|33|me;4|40|us");
    try session.expect(
        "UPDATE t SET a = 1 FROM u WHERE u.id = t.id AND t.id = 4 RETURNING *",
        "",
    );
    try session.expectError(
        error.RlsPolicyViolation,
        "UPDATE t SET a = 500 FROM u WHERE u.id = t.id AND t.id = 1",
    );
    try session.run("DELETE FROM t USING u WHERE u.id = t.id");
    try session.expect("SELECT * FROM t ORDER BY id", "1|11|me;3|33|me");
}

test "ON CONFLICT names the table and takes a condition" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER DEFAULT 3, b TEXT)",
        "INSERT INTO t VALUES (1, 10, 'x')",
    });
    defer session.deinit();
    try session.expect(
        "INSERT INTO t AS k VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET a = k.a + " ++
            "excluded.a RETURNING k.*",
        "1|15|x",
    );
    try session.expect(
        "INSERT INTO t VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET a = t.a + 1 WHERE " ++
            "t.a > excluded.a RETURNING *",
        "1|16|x",
    );
    try session.expect(
        "INSERT INTO t VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET a = t.a + 1 WHERE " ++
            "t.a < excluded.a RETURNING *",
        "",
    );
    try session.expect(
        "INSERT INTO t VALUES (1, 5), (2, 6) ON CONFLICT (id) DO UPDATE SET a = 0 WHERE " ++
            "false RETURNING *",
        "2|6|NULL",
    );
    try session.expect(
        "INSERT INTO t VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET (a, b) = (SELECT " ++
            "excluded.a, t.b || 'z') RETURNING *",
        "1|5|xz",
    );
    try session.expect(
        "INSERT INTO t VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET a = DEFAULT, b = " ++
            "NULL RETURNING *",
        "1|3|NULL",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|3|NULL;2|6|NULL");
    try session.expectError(
        error.CardinalityViolation,
        "INSERT INTO t VALUES (7, 5), (7, 6) ON CONFLICT (id) DO UPDATE SET a = t.a + 1",
    );
    try session.expectError(
        error.CardinalityViolation,
        "INSERT INTO t VALUES (1, 5), (1, 6) ON CONFLICT (id) DO UPDATE SET a = t.a + excluded.a",
    );
    try session.expect(
        "INSERT INTO t VALUES (8, 5), (8, 6) ON CONFLICT (id) DO NOTHING RETURNING *",
        "8|5|NULL",
    );
    try session.expectError(
        error.AnalysisError,
        "INSERT INTO t AS k VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET a = t.a",
    );
    try session.expectError(
        error.AnalysisError,
        "INSERT INTO t AS k VALUES (1, 5) RETURNING t.a",
    );
    try session.expectError(
        error.AnalysisError,
        "INSERT INTO t VALUES (9, 5) ON CONFLICT (id) DO UPDATE SET c = 1",
    );
    try session.expectError(
        error.AnalysisError,
        "INSERT INTO t VALUES (9, 5) ON CONFLICT (id) DO UPDATE SET a = nothing.a",
    );
    try session.expectError(
        error.AnalysisError,
        "INSERT INTO t VALUES (9, 5) ON CONFLICT (id) DO UPDATE SET a = 1 WHERE excluded.c = 1",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|3|NULL;2|6|NULL;8|5|NULL");
}

test "another name for the table reaches subqueries" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, tid INTEGER, v INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20), (3, 30)",
        "INSERT INTO u VALUES (1, 1, 100), (2, 1, 200), (3, 2, 300)",
    });
    defer session.deinit();
    try session.run("UPDATE t AS k SET a = (SELECT sum(v) FROM u WHERE u.tid = k.id)");
    try session.expect("SELECT * FROM t ORDER BY id", "1|300;2|300;3|NULL");
    try session.expect(
        "UPDATE t k SET a = -1 WHERE NOT EXISTS (SELECT 1 FROM u WHERE tid = k.id) " ++
            "RETURNING (SELECT count(*) FROM u WHERE u.id <= k.id), k.id",
        "3|3",
    );
    try session.run("UPDATE t k SET a = (SELECT max(t.a) FROM t WHERE t.id <> k.id) " ++
        "WHERE k.id IN (1, 2)");
    try session.expect("SELECT * FROM t ORDER BY id", "1|300;2|300;3|-1");
    try session.expect(
        "DELETE FROM t AS k WHERE k.a = (SELECT min(a) FROM t) RETURNING k.id",
        "3",
    );
    try session.run("UPDATE t \"K\" SET a = \"K\".a * 2 WHERE \"K\".id = 1");
    try session.expect("SELECT * FROM t ORDER BY id", "1|600;2|300");
}

test "DELETE USING takes the rows that name the deleted ones" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, tid INTEGER REFERENCES t (id) ON DELETE " ++
            "CASCADE ON UPDATE CASCADE)",
        "CREATE TABLE gone (id INTEGER)",
        "CREATE TRIGGER note AFTER DELETE ON u FOR EACH ROW AS 'INSERT INTO gone VALUES " ++
            "(OLD.id)'",
        "CREATE TRIGGER sums AFTER INSERT ON gone FOR EACH ROW AS 'UPDATE t SET a = t.a " ++
            "+ u.id FROM u WHERE u.tid = t.id AND t.id = 2'",
        "INSERT INTO t VALUES (1, 10), (2, 20), (3, 30)",
        "INSERT INTO u VALUES (1, 1), (2, 2), (3, 3), (4, 1)",
    });
    defer session.deinit();
    try session.run("DELETE FROM t USING (VALUES (10), (30)) AS v(a) WHERE v.a = t.a");
    try session.expect("SELECT * FROM t ORDER BY id", "2|26");
    try session.expect("SELECT * FROM u ORDER BY id", "2|2");
    try session.expect("SELECT * FROM gone ORDER BY id", "1;3;4");
    try session.expect(
        "UPDATE t SET id = v.b FROM (VALUES (2, 5)) AS v(a, b) WHERE t.id = v.a RETURNING t.id",
        "5",
    );
    try session.expect("SELECT * FROM u ORDER BY id", "2|5");
}

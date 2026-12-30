//! Triggers: what they read, when they run, and what becomes of an error in them. The answers are
//! those of PostgreSQL 16, with the body as a function of PL/pgSQL.

const testing = @import("std").testing;

const Session = @import("answer_test.zig").Session;

test "a trigger reads the row that changes" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER, name TEXT)",
        "CREATE TABLE log (n SERIAL, what TEXT, id INTEGER, old_x INTEGER, new_x " ++
            "INTEGER, name TEXT)",
        "CREATE TRIGGER ins AFTER INSERT ON t FOR EACH ROW AS 'INSERT INTO log (what, " ++
            "id, new_x, name) VALUES (''ins'', NEW.id, NEW.x, NEW.name)'",
        "CREATE TRIGGER upd AFTER UPDATE ON t FOR EACH ROW AS 'INSERT INTO log (what, " ++
            "id, old_x, new_x) VALUES (''upd'', OLD.id, OLD.x, NEW.x)'",
        "CREATE TRIGGER del AFTER DELETE ON t FOR EACH ROW WHEN (OLD.x > 15) AS 'INSERT " ++
            "INTO log (what, id, old_x) VALUES (''del'', OLD.id, OLD.x)'",
    });
    defer session.deinit();
    try session.run("INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'it''s'), (3, NULL, NULL)");
    try session.run("UPDATE t SET x = x + 1");
    try session.run("DELETE FROM t WHERE id < 3");
    try session.run("INSERT INTO t VALUES (3, 5, 'b') ON CONFLICT (id) DO UPDATE SET x = " ++
        "excluded.x");
    try session.run("INSERT INTO t VALUES (3, 6, 'c') ON CONFLICT (id) DO NOTHING");
    try session.run("MERGE INTO t USING (VALUES (3, 300), (4, 400)) AS s (id, x) ON t.id " ++
        "= s.id WHEN MATCHED THEN DELETE WHEN NOT MATCHED THEN INSERT (id, " ++
        "x) VALUES (s.id, s.x)");
    try session.expect(
        "SELECT what, id, old_x, new_x, name FROM log ORDER BY n",
        "ins|1|NULL|10|a;ins|2|NULL|20|it's;ins|3|NULL|NULL|NULL;upd|1|10|11|NULL;" ++
            "upd|2|20|21|NULL;upd|3|NULL|NULL|NULL;del|2|21|NULL|NULL;upd|3|NULL|5|NULL;" ++
            "ins|4|NULL|400|NULL",
    );
    try session.expect("SELECT id FROM t", "4");
}

test "an error in a trigger takes the statement back" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE TABLE log (id INTEGER)",
        "CREATE TRIGGER note AFTER INSERT ON t FOR EACH ROW AS 'INSERT INTO log VALUES (NEW.id)'",
        "CREATE TRIGGER fails AFTER INSERT ON t FOR EACH ROW WHEN (NEW.id = 21) AS " ++
            "'INSERT INTO nowhere VALUES (NEW.id)'",
        "CREATE TRIGGER guard BEFORE UPDATE ON t FOR EACH ROW AS 'SELECT 1 / (NEW.x - 7)'",
        "CREATE TRIGGER odd BEFORE DELETE ON t FOR EACH ROW WHEN (1 / OLD.x > 0) AS 'SELECT 1'",
    });
    defer session.deinit();
    try session.run("INSERT INTO t VALUES (20, 1)");
    try session.expectError(error.AnalysisError, "INSERT INTO t VALUES (22, 1), (21, 2)");
    try session.expect("SELECT id FROM t", "20");
    try session.expect("SELECT id FROM log", "20");
    try session.run("UPDATE t SET x = 0");
    try session.expectError(error.DivisionByZero, "UPDATE t SET x = 7");
    try session.expectError(error.DivisionByZero, "DELETE FROM t");
    try session.expect("SELECT id, x FROM t", "20|0");
    try session.run("BEGIN");
    try session.run("INSERT INTO t VALUES (30, 1)");
    try session.expectError(error.AnalysisError, "INSERT INTO t VALUES (21, 1)");
}

test "triggers go by name, and those of the statement come first and last" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE TABLE log (n SERIAL, what TEXT, id INTEGER)",
        "CREATE TRIGGER c AFTER UPDATE ON t FOR EACH STATEMENT AS 'INSERT INTO log " ++
            "(what) VALUES (''after all'')'",
        "CREATE TRIGGER b AFTER UPDATE ON t FOR EACH ROW AS 'INSERT INTO log (what, id) " ++
            "VALUES (''second'', NEW.id); INSERT INTO log (what) VALUES (''twice'')'",
        "CREATE TRIGGER a AFTER UPDATE ON t FOR EACH ROW WHEN (NEW.x > 1) AS 'INSERT " ++
            "INTO log (what, id) VALUES (''first'', NEW.id)'",
        "CREATE TRIGGER e BEFORE UPDATE ON t FOR EACH ROW AS 'INSERT INTO log (what, id) " ++
            "VALUES (''before'', NEW.id)'",
        "CREATE TRIGGER f BEFORE UPDATE ON t FOR EACH STATEMENT AS 'INSERT INTO log " ++
            "(what, id) VALUES (''before all'', (SELECT sum(x) FROM t))'",
        "CREATE TRIGGER g AFTER TRUNCATE ON t FOR EACH STATEMENT AS 'INSERT INTO log " ++
            "(what, id) VALUES (''empty'', (SELECT count(*) FROM t))'",
        "INSERT INTO t VALUES (1, 0), (2, 1)",
    });
    defer session.deinit();
    try session.run("UPDATE t SET x = x + 1");
    try session.expect(
        "SELECT what, id FROM log ORDER BY n",
        "before all|1;before|1;before|2;second|1;twice|NULL;first|2;second|2;twice|NULL;" ++
            "after all|NULL",
    );
    try session.run("DELETE FROM log");
    try session.run("UPDATE t SET x = 0 WHERE id = 99");
    try session.expect("SELECT what, id FROM log ORDER BY n", "before all|3;after all|NULL");
    try session.run("DELETE FROM log");
    try session.run("TRUNCATE t");
    try session.expect("SELECT what, id FROM log ORDER BY n", "empty|0");
}

test "UPDATE OF fires for the columns in SET" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER, y INTEGER)",
        "CREATE TABLE log (x INTEGER)",
        "CREATE TRIGGER of_x AFTER UPDATE OF x ON t FOR EACH ROW AS 'INSERT INTO log " ++
            "VALUES (NEW.x)'",
        "INSERT INTO t VALUES (1, 1, 1)",
    });
    defer session.deinit();
    try session.run("UPDATE t SET y = 2");
    try session.run("UPDATE t SET x = 2, y = 3");
    try session.run("INSERT INTO t VALUES (1, 1, 1) ON CONFLICT (id) DO UPDATE SET y = 4");
    try session.run("INSERT INTO t VALUES (1, 1, 1) ON CONFLICT (id) DO UPDATE SET x = 4");
    try session.expect("SELECT * FROM log ORDER BY x", "2;4");
}

test "triggers can fire triggers" {
    var session = try Session.init(&.{
        "CREATE TABLE tree (id INTEGER PRIMARY KEY, parent INTEGER, x INTEGER)",
        "INSERT INTO tree VALUES (1, NULL, 0), (2, 1, 0), (3, 2, 0), (4, 3, 0), (5, 4, " ++
            "0), (6, 1, 0), (7, NULL, 0)",
        "CREATE TRIGGER fell AFTER DELETE ON tree FOR EACH ROW AS 'DELETE FROM tree " ++
            "WHERE parent = OLD.id'",
        "CREATE TRIGGER grow AFTER UPDATE ON tree FOR EACH ROW WHEN (NEW.x < 5) AS " ++
            "'UPDATE tree SET x = x + 1 WHERE id = NEW.id'",
    });
    defer session.deinit();
    try session.run("UPDATE tree SET x = 1 WHERE id = 7");
    try session.run("DELETE FROM tree WHERE id = 1");
    try session.expect("SELECT * FROM tree", "7|NULL|5");
    try session.run("DROP TRIGGER grow ON tree");
    try session.run("CREATE TRIGGER endless AFTER UPDATE ON tree FOR EACH ROW AS 'UPDATE " ++
        "tree SET x = x + 1 WHERE id = NEW.id'");
    try session.expectError(error.StackTooDeep, "UPDATE tree SET x = 1");
    try session.run("DROP TRIGGER endless ON tree");
    try session.run("CREATE TRIGGER own_row BEFORE UPDATE ON tree FOR EACH ROW WHEN " ++
        "(NEW.x <> 50) AS 'UPDATE tree SET x = 50 WHERE id = NEW.id'");
    try session.expectError(error.TriggeredDataChange, "UPDATE tree SET x = 77");
    try session.expect("SELECT * FROM tree", "7|NULL|5");
}

test "CREATE TRIGGER refuses what cannot run" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE VIEW v AS SELECT id FROM t",
    });
    defer session.deinit();
    try session.expectError(
        error.AnalysisError,
        "CREATE TRIGGER bad AFTER INSERT ON t FOR EACH ROW WHEN (OLD.x = 1) AS 'SELECT 1'",
    );
    try session.expectError(
        error.AnalysisError,
        "CREATE TRIGGER bad AFTER DELETE ON t FOR EACH ROW WHEN (NEW.x = 1) AS 'SELECT 1'",
    );
    try session.expectError(
        error.AnalysisError,
        "CREATE TRIGGER bad AFTER INSERT ON t FOR EACH ROW WHEN (x = 1) AS 'SELECT 1'",
    );
    try session.expectError(
        error.AnalysisError,
        "CREATE TRIGGER bad AFTER INSERT ON t FOR EACH ROW WHEN (NEW.typo = 1) AS 'SELECT 1'",
    );
    try session.expectError(
        error.AnalysisError,
        "CREATE TRIGGER bad AFTER INSERT ON t FOR EACH STATEMENT WHEN (NEW.x = 1) AS 'SELECT 1'",
    );
    try session.expectError(
        error.TableNotFound,
        "CREATE TRIGGER bad AFTER INSERT ON nothing FOR EACH ROW AS 'SELECT 1'",
    );
    try session.expectError(
        error.AnalysisError,
        "CREATE TRIGGER bad AFTER INSERT ON v FOR EACH ROW AS 'SELECT 1'",
    );
    try session.expectError(
        error.ColumnNotFound,
        "CREATE TRIGGER bad AFTER UPDATE OF typo ON t FOR EACH ROW AS 'SELECT 1'",
    );
    try session.expectError(
        error.AnalysisError,
        "CREATE TRIGGER bad AFTER TRUNCATE ON t FOR EACH ROW AS 'SELECT 1'",
    );
    try session.expectError(
        error.ParseError,
        "CREATE TRIGGER bad AFTER INSERT ON t FOR EACH ROW AS 'SELEC 1'",
    );
}

test "a trigger gives values of every type on" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, r REAL, name TEXT, d DATE, n NUMERIC, u UUID, b BLOB, " ++
            "ts TIMESTAMP, ok BOOLEAN)",
        "CREATE TABLE log (id INTEGER, r REAL, name TEXT, d DATE, n NUMERIC, u UUID, b BLOB, " ++
            "ts TIMESTAMP, ok BOOLEAN)",
        "CREATE TRIGGER copies AFTER INSERT ON t FOR EACH ROW AS 'INSERT INTO log VALUES " ++
            "(NEW.id, NEW.r, NEW.name, NEW.d, NEW.n, NEW.u, NEW.b, NEW.ts, NEW.ok)'",
        "INSERT INTO t VALUES (1, 0.1, 'it''s \"q\"', '2024-02-29', 12.50, " ++
            "'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', '\\xdeadbeef', " ++
            "'2024-02-29 13:14:15.123456', true)",
        "INSERT INTO t (id) VALUES (2)",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM t EXCEPT SELECT * FROM log", "");
    try session.expect("SELECT count(*) FROM t INTERSECT SELECT count(*) FROM log", "2");
}

test "a trigger runs statements that change rows, and nothing else" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
    });
    defer session.deinit();
    const create = "CREATE TRIGGER bad AFTER INSERT ON t FOR EACH ";
    inline for (.{
        "ROW AS 'CREATE TABLE u (id INTEGER)'",
        "ROW AS 'SELECT 1; COMMIT'",
        "ROW AS 'SELECT $1'",
        "ROW AS 'SELECT OLD.x'",
        "ROW AS 'SELECT NEW.typo'",
        "ROW AS 'SELECT 1 FROM t WHERE x IN (SELECT OLD.x)'",
        "STATEMENT AS 'SELECT NEW.x'",
    }) |rest| try session.expectError(error.AnalysisError, create ++ rest);
    try session.expectError(error.ParseError, create ++ "ROW AS ''");
    try session.expectError(
        error.AnalysisError,
        "CREATE TRIGGER bad INSTEAD OF INSERT ON t FOR EACH ROW AS 'SELECT 1'",
    );
}

test "an INSTEAD OF trigger with statements" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE VIEW v AS SELECT id, x * 10 AS big FROM t",
        "CREATE TRIGGER i INSTEAD OF INSERT ON v FOR EACH ROW " ++
            "AS 'INSERT INTO t VALUES (NEW.id, NEW.big / 10)'",
        "CREATE TRIGGER u INSTEAD OF UPDATE ON v FOR EACH ROW " ++
            "AS 'UPDATE t SET id = NEW.id, x = NEW.big / 10 WHERE id = OLD.id'",
        "CREATE TRIGGER d INSTEAD OF DELETE ON v FOR EACH ROW " ++
            "AS 'DELETE FROM t WHERE id = OLD.id'",
        "INSERT INTO v VALUES (1, 10), (2, 20), (3, 30)",
    });
    defer session.deinit();
    try session.expect("UPDATE v SET big = big * 2 WHERE id > 1 RETURNING *", "2|40;3|60");
    try session.expect("SELECT * FROM t ORDER BY id", "1|1;2|4;3|6");
    try session.run("DELETE FROM v WHERE big > 40");
    try session.expect("SELECT * FROM t ORDER BY id", "1|1;2|4");
    // Without one, the view changes its table.
    try session.run("ALTER TRIGGER d DISABLE");
    try session.run("DELETE FROM v WHERE id = 1");
    try session.expect("SELECT * FROM t", "2|4");
}

test "EXPLAIN of a statement that INSTEAD OF triggers do" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE VIEW v AS SELECT id, x FROM t",
        "CREATE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS 'BEGIN RETURN NEW; END'",
        "CREATE TRIGGER i INSTEAD OF UPDATE ON v FOR EACH ROW EXECUTE FUNCTION f()",
        "INSERT INTO t VALUES (1, 10)",
    });
    defer session.deinit();
    try session.expect(
        "EXPLAIN (COSTS OFF) UPDATE v SET x = 5 WHERE id = 1",
        "Update on v;  ->  Subquery Scan on v;" ++
            "        ->  Index Scan using t_pkey on t;              Index Cond: (id = 1)",
    );
    try session.expect("SELECT x FROM t", "10");
}

test "a column that the statements of a trigger name keeps its name" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a INTEGER, b INTEGER, c INTEGER, d INTEGER, e INTEGER)",
        "CREATE TRIGGER of_a AFTER UPDATE OF a ON t FOR EACH ROW WHEN (NEW.b > 1) " ++
            "AS 'SELECT OLD.c'",
        "CREATE POLICY see ON t USING (d > 0)",
    });
    defer session.deinit();
    inline for (.{ "a", "b", "c", "d" }) |column| {
        const alter = "ALTER TABLE t ";
        const rename = alter ++ "RENAME COLUMN " ++ column ++ " TO " ++ column;
        if (column[0] == 'c') {
            try session.expectError(error.AnalysisError, rename ++ "2");
        } else {
            try session.run(rename ++ "2");
            try session.run(alter ++ "RENAME COLUMN " ++ column ++ "2 TO " ++ column);
        }
        try session.expectError(error.DependentObjects, alter ++ "DROP COLUMN " ++ column);
    }
    try session.run("ALTER TABLE t RENAME COLUMN e TO z");
    try session.run("ALTER TABLE t DROP COLUMN z");
}

test "a trigger of a partitioned table gets another name only there" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER) PARTITION BY LIST (id)",
        "CREATE TABLE t1 PARTITION OF t FOR VALUES IN (1)",
        "CREATE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS 'BEGIN RETURN NEW; END'",
        "CREATE TRIGGER own AFTER INSERT ON t FOR EACH ROW EXECUTE FUNCTION f()",
    });
    defer session.deinit();
    const failure = try session.failureOf("ALTER TRIGGER own ON t1 RENAME TO other");
    try testing.expectEqualStrings("0A000", failure.sqlstate);
    const text = "cannot rename trigger \"own\" on table \"t1\"";
    try testing.expectEqualStrings(text, failure.message);
    try session.run("ALTER TRIGGER own ON t RENAME TO other");
}

test "a prepared statement fires triggers" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)",
        "CREATE TABLE log (id INTEGER, name TEXT)",
        "CREATE TRIGGER ins AFTER INSERT ON t FOR EACH ROW AS " ++
            "'INSERT INTO log VALUES (NEW.id, NEW.name)'",
    });
    defer session.deinit();
    const insert = "INSERT INTO t VALUES ($1, $2) RETURNING id";
    try session.expectBound(insert, &.{ .{ .integer = 7 }, .{ .text = "NEW.id" } }, "7");
    try session.expect("SELECT * FROM log", "7|NEW.id");
}

test "without FOR EACH, a trigger is for each statement" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER)",
        "CREATE TABLE log (what TEXT)",
        "CREATE TRIGGER one AFTER INSERT ON t AS 'INSERT INTO log VALUES (''one'')'",
        "CREATE TRIGGER empty AFTER TRUNCATE ON t AS 'INSERT INTO log VALUES (''empty'')'",
        "INSERT INTO t VALUES (1), (2)",
        "TRUNCATE t",
    });
    defer session.deinit();
    try session.expect("SELECT what FROM log", "one;empty");
    try session.expectError(
        error.AnalysisError,
        "CREATE TRIGGER bad AFTER INSERT ON t AS 'INSERT INTO log VALUES (NEW.id)'",
    );
}

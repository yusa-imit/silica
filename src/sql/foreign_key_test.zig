//! Foreign keys. Checked against the answers of PostgreSQL 16.

const std = @import("std");
const testing = std.testing;

const answer_test = @import("answer_test.zig");
const catalog = @import("catalog.zig");
const expectAnswers = answer_test.expectAnswers;
const Session = answer_test.Session;
const table_record = @import("table_record.zig");

test "a row cannot name one that is not there" {
    try expectAnswers(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY, name TEXT)", "" },
        .{ "CREATE TABLE c (id INTEGER PRIMARY KEY, p_id INTEGER REFERENCES p (id))", "" },
        .{ "INSERT INTO p VALUES (1, 'a'), (2, 'b'), (3, 'c')", "" },
        .{ "INSERT INTO c VALUES (10, 1), (11, 2), (12, NULL)", "" },
        .{ "INSERT INTO c VALUES (13, 9)", error.ForeignKeyViolation },
        .{ "INSERT INTO c VALUES (13, 1), (14, 9)", error.ForeignKeyViolation },
        .{ "SELECT * FROM c ORDER BY id", "10|1;11|2;12|NULL" },
        .{ "UPDATE c SET p_id = 9 WHERE id = 10", error.ForeignKeyViolation },
        .{ "UPDATE c SET p_id = 3 WHERE id = 10", "" },
        .{ "DELETE FROM p WHERE id = 3", error.ForeignKeyViolation },
        .{ "DELETE FROM p WHERE id = 1", "" },
        .{ "UPDATE p SET id = 30 WHERE id = 3", error.ForeignKeyViolation },
        .{ "UPDATE p SET name = 'z' WHERE id = 3", "" },
        .{ "UPDATE p SET id = 3 WHERE id = 3", "" },
        .{ "DELETE FROM p", error.ForeignKeyViolation },
        .{ "SELECT * FROM p ORDER BY id", "2|b;3|z" },
        .{ "DROP TABLE p", error.DependentObjects },
        .{ "TRUNCATE p", error.DependentObjects },
        .{ "TRUNCATE p, c", "" },
        .{ "DROP TABLE c", "" },
        .{ "DROP TABLE p", "" },
    });
}

test "a row can name one of its own table" {
    try expectAnswers(&.{
        .{ "CREATE TABLE s (id INTEGER PRIMARY KEY, up INTEGER REFERENCES s)", "" },
        .{ "INSERT INTO s VALUES (1, 1), (2, 3), (3, NULL)", "" },
        .{ "INSERT INTO s VALUES (4, 5)", error.ForeignKeyViolation },
        .{ "DELETE FROM s WHERE id = 3", error.ForeignKeyViolation },
        .{ "DELETE FROM s WHERE id = 1", "" },
        .{ "UPDATE s SET id = 30, up = 30 WHERE id = 2", "" },
        .{ "SELECT * FROM s ORDER BY id", "3|NULL;30|30" },
        .{ "DELETE FROM s", "" },
        .{ "TRUNCATE s", "" },
        .{ "DROP TABLE s", "" },
    });
}

test "a foreign key of several columns" {
    try expectAnswers(&.{
        .{ "CREATE TABLE p (a INTEGER, b TEXT, PRIMARY KEY (a, b))", "" },
        .{
            "CREATE TABLE c (id INTEGER, x TEXT, y INTEGER, FOREIGN KEY (y, x) REFERENCES p)",
            "",
        },
        .{ "INSERT INTO p VALUES (1, 'a'), (1, 'b'), (2, 'a')", "" },
        .{ "INSERT INTO c VALUES (1, 'a', 1), (2, NULL, 9), (3, 'zz', NULL)", "" },
        .{ "INSERT INTO c VALUES (4, 'b', 2)", error.ForeignKeyViolation },
        .{ "DELETE FROM p WHERE a = 1 AND b = 'a'", error.ForeignKeyViolation },
        .{ "DELETE FROM p WHERE a = 1 AND b = 'b'", "" },
        .{ "UPDATE p SET b = 'q' WHERE a = 1", error.ForeignKeyViolation },
        .{ "DROP TABLE c", "" },
        .{
            "CREATE TABLE c (x TEXT, y INTEGER, FOREIGN KEY (x, y) REFERENCES p (b, a) " ++
                "ON DELETE CASCADE ON UPDATE CASCADE)",
            "",
        },
        .{ "INSERT INTO c VALUES ('a', 1), ('a', 2), ('a', 1), (NULL, 1)", "" },
        .{ "UPDATE p SET b = 'q' WHERE a = 1", "" },
        .{ "SELECT * FROM c ORDER BY y, x", "q|1;q|1;NULL|1;a|2" },
        .{ "DELETE FROM p WHERE a = 1", "" },
        .{ "SELECT * FROM c ORDER BY y, x", "NULL|1;a|2" },
        .{ "DROP TABLE p", error.DependentObjects },
    });
}

test "a foreign key needs a PRIMARY KEY or UNIQUE of the same types" {
    try expectAnswers(&.{
        .{ "CREATE TABLE nokey (a INTEGER, b INTEGER)", "" },
        .{ "CREATE TABLE c1 (x INTEGER REFERENCES nokey)", error.InvalidForeignKey },
        .{ "CREATE TABLE c1 (x INTEGER REFERENCES nokey (a))", error.InvalidForeignKey },
        .{ "CREATE TABLE c1 (x INTEGER REFERENCES nothere (a))", error.TableNotFound },
        .{ "CREATE TABLE c1 (x INTEGER REFERENCES nokey (zz))", error.ColumnNotFound },
        .{ "CREATE UNIQUE INDEX nokey_a ON nokey (a)", "" },
        .{ "CREATE TABLE c1 (x INTEGER REFERENCES nokey (a))", "" },
        .{ "INSERT INTO c1 VALUES (1)", error.ForeignKeyViolation },
        .{ "INSERT INTO nokey VALUES (1, 1), (NULL, 2)", "" },
        .{ "INSERT INTO c1 VALUES (1)", "" },
        .{ "DROP INDEX nokey_a", error.DependentObjects },
        .{ "DROP TABLE c1", "" },
        .{ "DROP INDEX nokey_a", "" },
        .{ "CREATE VIEW v AS SELECT * FROM nokey", "" },
        .{ "CREATE TABLE c2 (x INTEGER REFERENCES v (a))", error.AnalysisError },
        .{ "CREATE TABLE u (a INTEGER UNIQUE, b INTEGER, c TEXT, UNIQUE (b, c))", "" },
        .{ "CREATE TABLE c3 (x INTEGER REFERENCES u)", error.InvalidForeignKey },
        .{
            "CREATE TABLE c3 (x INTEGER, y TEXT, FOREIGN KEY (x, y) REFERENCES u (b))",
            error.InvalidForeignKey,
        },
        .{
            "CREATE TABLE c3 (x INTEGER, y TEXT, FOREIGN KEY (x, y) REFERENCES u (c, b))",
            error.TypeMismatch,
        },
        .{ "CREATE TABLE c3 (x INTEGER, y TEXT, FOREIGN KEY (y, x) REFERENCES u (c, b))", "" },
        .{
            "CREATE TABLE c4 (x INTEGER, FOREIGN KEY (zz) REFERENCES u (a))",
            error.ColumnNotFound,
        },
        .{ "CREATE TABLE c5 (x TEXT REFERENCES u (a))", error.TypeMismatch },
        .{ "CREATE TABLE c6 (x NUMERIC REFERENCES u (a))", error.TypeMismatch },
    });
}

test "a foreign key can name a wider type" {
    try expectAnswers(&.{
        .{ "CREATE TABLE n (id NUMERIC PRIMARY KEY)", "" },
        .{ "CREATE TABLE c7 (x INTEGER REFERENCES n)", "" },
        .{ "INSERT INTO n VALUES (1.0), (2.5), (3)", "" },
        .{ "INSERT INTO c7 VALUES (1), (3)", "" },
        .{ "INSERT INTO c7 VALUES (2)", error.ForeignKeyViolation },
        .{ "DELETE FROM n WHERE id = 2.5", "" },
        .{ "DELETE FROM n WHERE id = 1", error.ForeignKeyViolation },
        .{ "UPDATE n SET id = 1.00 WHERE id = 1", "" },
        .{ "UPDATE n SET id = 7 WHERE id = 1", error.ForeignKeyViolation },
        .{ "SELECT * FROM c7", "1;3" },
        .{ "CREATE TABLE c8 (x VARCHAR(5) REFERENCES u (c))", error.TableNotFound },
        .{ "CREATE TABLE t (k TEXT PRIMARY KEY)", "" },
        .{ "CREATE TABLE c8 (x VARCHAR(5) REFERENCES t ON UPDATE CASCADE)", "" },
        .{ "INSERT INTO t VALUES ('abc'), ('def')", "" },
        .{ "INSERT INTO c8 VALUES ('abc')", "" },
        .{ "UPDATE t SET k = 'abcdefgh' WHERE k = 'abc'", error.ValueOutOfRange },
        .{ "UPDATE t SET k = 'xyz' WHERE k = 'abc'", "" },
        .{ "SELECT * FROM c8", "xyz" },
        .{
            "CREATE TABLE d (x INTEGER, x2 INTEGER, FOREIGN KEY (x, x) REFERENCES u (b, c))",
            error.TableNotFound,
        },
        .{
            "CREATE TABLE d (x INTEGER, y INTEGER, FOREIGN KEY (x, y) REFERENCES u (a, a))",
            error.TableNotFound,
        },
        .{ "CREATE TABLE r (id REAL PRIMARY KEY)", "" },
        .{ "CREATE TABLE cr (x INTEGER REFERENCES r)", "" },
        .{ "INSERT INTO r VALUES (1), (2.5)", "" },
        .{ "INSERT INTO cr VALUES (1)", "" },
        .{ "INSERT INTO cr VALUES (2)", error.ForeignKeyViolation },
        .{ "DELETE FROM r WHERE id = 1", error.ForeignKeyViolation },
        .{ "CREATE TABLE cd (x DATE REFERENCES u (a))", error.TableNotFound },
        .{
            "CREATE TABLE self2 (a INTEGER, b INTEGER REFERENCES self2 (a))",
            error.InvalidForeignKey,
        },
        .{ "CREATE TABLE self2 (a INTEGER UNIQUE, b INTEGER REFERENCES self2 (a))", "" },
    });
}

test "CASCADE, SET NULL and SET DEFAULT" {
    try expectAnswers(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY)", "" },
        .{
            "CREATE TABLE cas (id INTEGER, p INTEGER REFERENCES p ON DELETE CASCADE ON " ++
                "UPDATE CASCADE)",
            "",
        },
        .{
            "CREATE TABLE nul (id INTEGER, p INTEGER REFERENCES p ON DELETE SET NULL ON " ++
                "UPDATE SET NULL)",
            "",
        },
        .{
            "CREATE TABLE def (id INTEGER, p INTEGER DEFAULT 1 REFERENCES p ON DELETE " ++
                "SET DEFAULT ON UPDATE SET DEFAULT)",
            "",
        },
        .{ "INSERT INTO p VALUES (1), (2), (3), (4)", "" },
        .{ "INSERT INTO cas VALUES (1, 1), (2, 2), (3, 3), (4, 4), (5, NULL)", "" },
        .{ "INSERT INTO nul VALUES (1, 1), (2, 2), (3, 3), (4, 4), (5, NULL)", "" },
        .{ "INSERT INTO def VALUES (1, 1), (2, 2), (3, 3), (4, 4), (5, NULL)", "" },
        .{ "UPDATE p SET id = 20 WHERE id = 2", "" },
        .{ "SELECT * FROM cas ORDER BY id", "1|1;2|20;3|3;4|4;5|NULL" },
        .{ "SELECT * FROM nul ORDER BY id", "1|1;2|NULL;3|3;4|4;5|NULL" },
        .{ "SELECT * FROM def ORDER BY id", "1|1;2|1;3|3;4|4;5|NULL" },
        .{ "DELETE FROM p WHERE id = 3", "" },
        .{ "SELECT * FROM cas ORDER BY id", "1|1;2|20;4|4;5|NULL" },
        .{ "SELECT * FROM nul ORDER BY id", "1|1;2|NULL;3|NULL;4|4;5|NULL" },
        .{ "SELECT * FROM def ORDER BY id", "1|1;2|1;3|1;4|4;5|NULL" },
        .{ "DELETE FROM p WHERE id = 1", error.ForeignKeyViolation },
        .{ "UPDATE p SET id = id + 1", error.ForeignKeyViolation },
        .{ "SELECT * FROM p ORDER BY id", "1;4;20" },
        .{ "SELECT * FROM cas ORDER BY id", "1|1;2|20;4|4;5|NULL" },
        .{ "SELECT * FROM nul ORDER BY id", "1|1;2|NULL;3|NULL;4|4;5|NULL" },
        .{ "SELECT * FROM def ORDER BY id", "1|1;2|1;3|1;4|4;5|NULL" },
        .{ "DROP TABLE def", "" },
        .{ "UPDATE p SET id = id + 1", "" },
        .{ "SELECT * FROM cas ORDER BY id", "1|2;2|21;4|5;5|NULL" },
        .{ "DELETE FROM p", "" },
        .{ "SELECT * FROM cas ORDER BY id", "5|NULL" },
        .{ "SELECT * FROM nul ORDER BY id", "1|NULL;2|NULL;3|NULL;4|NULL;5|NULL" },
    });
}

test "NO ACTION lets another row take the key, and RESTRICT does not" {
    try expectAnswers(&.{
        .{ "CREATE TABLE na (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE nac (x INTEGER REFERENCES na)", "" },
        .{ "CREATE TABLE re (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE rec (x INTEGER REFERENCES re ON UPDATE RESTRICT)", "" },
        .{ "INSERT INTO na VALUES (2), (3)", "" },
        .{ "INSERT INTO re VALUES (2), (3)", "" },
        .{ "INSERT INTO nac VALUES (2)", "" },
        .{ "INSERT INTO rec VALUES (2)", "" },
        .{ "UPDATE na SET id = id - 1", "" },
        .{ "UPDATE re SET id = id - 1", error.ForeignKeyViolation },
        .{ "SELECT * FROM na ORDER BY id", "1;2" },
        .{ "SELECT * FROM re ORDER BY id", "2;3" },
        .{ "DELETE FROM na WHERE id = 1", "" },
        .{ "DELETE FROM na WHERE id = 2", error.ForeignKeyViolation },
        .{ "DELETE FROM re WHERE id = 2", error.ForeignKeyViolation },
        .{ "DELETE FROM re WHERE id = 3", "" },
    });
}

test "an action goes on to the rows that name the changed ones" {
    try expectAnswers(&.{
        .{
            "CREATE TABLE tree (id INTEGER PRIMARY KEY, up INTEGER REFERENCES tree ON " ++
                "DELETE CASCADE ON UPDATE CASCADE)",
            "",
        },
        .{
            "INSERT INTO tree VALUES (1, NULL), (2, 1), (3, 2), (4, 3), (5, 1), (6, " ++
                "NULL), (7, 7)",
            "",
        },
        .{ "UPDATE tree SET id = 20 WHERE id = 2", "" },
        .{ "SELECT * FROM tree ORDER BY id", "1|NULL;3|20;4|3;5|1;6|NULL;7|7;20|1" },
        .{ "UPDATE tree SET id = 70 WHERE id = 7", "" },
        .{ "SELECT * FROM tree ORDER BY id", "1|NULL;3|20;4|3;5|1;6|NULL;20|1;70|70" },
        .{ "DELETE FROM tree WHERE id = 1", "" },
        .{ "SELECT * FROM tree ORDER BY id", "6|NULL;70|70" },
        .{ "DELETE FROM tree WHERE id = 70", "" },
        .{ "SELECT * FROM tree ORDER BY id", "6|NULL" },
        .{ "CREATE TABLE a (id INTEGER PRIMARY KEY)", "" },
        .{
            "CREATE TABLE b (id INTEGER PRIMARY KEY, a INTEGER REFERENCES a ON DELETE CASCADE)",
            "",
        },
        .{
            "CREATE TABLE d (id INTEGER PRIMARY KEY, a INTEGER REFERENCES a ON DELETE " ++
                "CASCADE, b INTEGER REFERENCES b)",
            "",
        },
        .{ "INSERT INTO a VALUES (1), (2)", "" },
        .{ "INSERT INTO b VALUES (1, 1), (2, 2)", "" },
        .{ "INSERT INTO d VALUES (1, 1, 1), (2, 1, 1), (3, 2, 1)", "" },
        .{ "DELETE FROM a WHERE id = 1", error.ForeignKeyViolation },
        .{ "DELETE FROM a WHERE id = 2", "" },
        .{ "DELETE FROM a WHERE id = 1", "" },
        .{ "SELECT * FROM b", "" },
        .{ "SELECT * FROM d", "" },
    });
}

test "a row that an action changes follows the rules of its table" {
    try expectAnswers(&.{
        .{ "CREATE TABLE a (id INTEGER PRIMARY KEY)", "" },
        .{
            "CREATE TABLE nn (id INTEGER, a INTEGER NOT NULL REFERENCES a ON DELETE SET NULL)",
            "",
        },
        .{ "INSERT INTO a VALUES (8), (9)", "" },
        .{ "INSERT INTO nn VALUES (1, 8)", "" },
        .{ "DELETE FROM a WHERE id = 8", error.ConstraintViolation },
        .{
            "CREATE TABLE ck (id INTEGER, a INTEGER CHECK (a < 100) REFERENCES a ON " ++
                "UPDATE CASCADE)",
            "",
        },
        .{ "INSERT INTO ck VALUES (1, 9)", "" },
        .{ "UPDATE a SET id = 100 WHERE id = 9", error.CheckConstraintViolation },
        .{ "UPDATE a SET id = 99 WHERE id = 9", "" },
        .{ "SELECT * FROM ck", "1|99" },
        .{
            "CREATE TABLE two (x INTEGER REFERENCES a ON UPDATE CASCADE, y INTEGER " ++
                "REFERENCES a ON UPDATE CASCADE)",
            "",
        },
        .{ "INSERT INTO two VALUES (99, 99), (99, 8)", "" },
        .{ "UPDATE a SET id = 98 WHERE id = 99", "" },
        .{ "SELECT * FROM two ORDER BY y", "98|8;98|98" },
        .{
            "CREATE TABLE un (x INTEGER UNIQUE REFERENCES a ON DELETE SET DEFAULT DEFAULT 98)",
            "",
        },
        .{ "INSERT INTO un VALUES (98), (8)", "" },
        .{ "DROP TABLE nn", "" },
        .{ "DROP TABLE two", "" },
        .{ "DELETE FROM a WHERE id = 8", error.UniqueConstraintViolation },
        .{ "SELECT * FROM un ORDER BY x", "8;98" },
    });
}

test "an action fires triggers in the order of PostgreSQL" {
    try expectAnswers(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY, other INTEGER)", "" },
        .{
            "CREATE TABLE c (id INTEGER, p INTEGER REFERENCES p ON DELETE CASCADE ON " ++
                "UPDATE CASCADE)",
            "",
        },
        .{ "CREATE TABLE log (n SERIAL, what TEXT)", "" },
        .{
            "CREATE TRIGGER c1 BEFORE DELETE ON c FOR EACH ROW AS 'INSERT INTO log " ++
                "(what) VALUES (''before delete c '' || OLD.id)'",
            "",
        },
        .{
            "CREATE TRIGGER c2 AFTER DELETE ON c FOR EACH ROW AS 'INSERT INTO log (what) " ++
                "VALUES (''after delete c '' || OLD.id)'",
            "",
        },
        .{
            "CREATE TRIGGER c3 BEFORE UPDATE ON c FOR EACH ROW AS 'INSERT INTO log " ++
                "(what) VALUES (''before update c '' || OLD.id || '' '' || NEW.p)'",
            "",
        },
        .{
            "CREATE TRIGGER c4 AFTER UPDATE ON c FOR EACH ROW AS 'INSERT INTO log (what) " ++
                "VALUES (''after update c '' || OLD.id || '' '' || NEW.p)'",
            "",
        },
        .{
            "CREATE TRIGGER c5 BEFORE DELETE ON c FOR EACH STATEMENT AS 'INSERT INTO log " ++
                "(what) VALUES (''before statement c'')'",
            "",
        },
        .{
            "CREATE TRIGGER c6 AFTER DELETE ON c FOR EACH STATEMENT AS 'INSERT INTO log " ++
                "(what) VALUES (''after statement c'')'",
            "",
        },
        .{
            "CREATE TRIGGER p1 BEFORE DELETE ON p FOR EACH ROW AS 'INSERT INTO log " ++
                "(what) VALUES (''before delete p '' || OLD.id)'",
            "",
        },
        .{
            "CREATE TRIGGER p2 AFTER DELETE ON p FOR EACH ROW AS 'INSERT INTO log (what) " ++
                "VALUES (''after delete p '' || OLD.id || '' '' || (SELECT count(*) FROM c))'",
            "",
        },
        .{
            "CREATE TRIGGER p3 AFTER DELETE ON p FOR EACH STATEMENT AS 'INSERT INTO log " ++
                "(what) VALUES (''after statement p '' || (SELECT count(*) FROM c))'",
            "",
        },
        .{
            "CREATE TRIGGER p4 AFTER UPDATE OF id ON p FOR EACH ROW AS 'INSERT INTO log " ++
                "(what) VALUES (''after update p '' || OLD.id || '' '' || (SELECT max(p) " ++
                "FROM c))'",
            "",
        },
        .{
            "CREATE TRIGGER c7 AFTER UPDATE OF id ON c FOR EACH ROW AS 'INSERT INTO log " ++
                "(what) VALUES (''never'')'",
            "",
        },
        .{
            "CREATE TRIGGER c8 AFTER UPDATE OF p ON c FOR EACH ROW AS 'INSERT INTO log " ++
                "(what) VALUES (''of p'')'",
            "",
        },
        .{ "INSERT INTO p VALUES (1, 1), (2, 2), (3, 3), (4, 4)", "" },
        .{ "INSERT INTO c VALUES (10, 1), (11, 1), (20, 2), (21, 2), (30, 3)", "" },
        .{ "UPDATE p SET id = 50 WHERE id = 3", "" },
        .{
            "SELECT what FROM log ORDER BY n",
            "before update c 30 50;after update p 3 50;after update c 30 50;of p",
        },
        .{ "DELETE FROM log", "" },
        .{ "DELETE FROM p WHERE id < 5", "" },
        .{
            "SELECT what FROM log ORDER BY n",
            "before delete p 1;before delete p 2;before delete p 4;before statement c;" ++
                "before delete c 10;before delete c 11;after delete p 1 3;before delete c 20;" ++
                "before delete c 21;after delete p 2 1;after delete p 4 1;after statement p " ++
                "1;after delete c 10;after delete c 11;after delete c 20;after delete c 21;" ++
                "after statement c",
        },
        .{ "SELECT * FROM c", "30|50" },
        .{ "DELETE FROM log", "" },
        .{ "DELETE FROM p WHERE id = 4", "" },
        .{ "DELETE FROM p WHERE id = 50", "" },
        .{
            "SELECT what FROM log ORDER BY n",
            "after statement p 1;before delete p 50;before statement c;before delete c " ++
                "30;after delete p 50 0;after statement p 0;after delete c 30;after " ++
                "statement c",
        },
    });
}

test "a trigger for a statement runs once for all rows of an action" {
    try expectAnswers(&.{
        .{
            "CREATE TABLE tree (id INTEGER PRIMARY KEY, up INTEGER REFERENCES tree ON " ++
                "DELETE CASCADE ON UPDATE SET NULL)",
            "",
        },
        .{ "CREATE TABLE log (n SERIAL, what TEXT)", "" },
        .{
            "CREATE TRIGGER b1 BEFORE DELETE ON tree FOR EACH STATEMENT AS 'INSERT INTO " ++
                "log (what) VALUES (''before statement'')'",
            "",
        },
        .{
            "CREATE TRIGGER b2 AFTER DELETE ON tree FOR EACH STATEMENT AS 'INSERT INTO " ++
                "log (what) VALUES (''after statement '' || (SELECT count(*) FROM tree))'",
            "",
        },
        .{
            "CREATE TRIGGER b3 AFTER DELETE ON tree FOR EACH ROW AS 'INSERT INTO log " ++
                "(what) VALUES (''gone '' || OLD.id || '' '' || (SELECT count(*) FROM tree))'",
            "",
        },
        .{
            "CREATE TRIGGER b4 AFTER UPDATE ON tree FOR EACH ROW AS 'INSERT INTO log " ++
                "(what) VALUES (''changed '' || OLD.id || '' '' || NEW.id || '' '' || " ++
                "coalesce(NEW.up, 0))'",
            "",
        },
        .{
            "CREATE TRIGGER b5 AFTER UPDATE ON tree FOR EACH STATEMENT AS 'INSERT INTO " ++
                "log (what) VALUES (''after update'')'",
            "",
        },
        .{
            "CREATE TRIGGER b6 BEFORE UPDATE ON tree FOR EACH STATEMENT AS 'INSERT INTO " ++
                "log (what) VALUES (''before update'')'",
            "",
        },
        .{
            "CREATE TRIGGER b7 AFTER INSERT ON tree FOR EACH STATEMENT AS 'INSERT INTO " ++
                "log (what) VALUES (''after insert'')'",
            "",
        },
        .{
            "INSERT INTO tree VALUES (1, NULL), (2, 1), (3, 1), (4, 2), (5, 4), (6, " ++
                "NULL), (7, 6)",
            "",
        },
        .{ "UPDATE tree SET id = 60 WHERE id = 6", "" },
        .{ "SELECT * FROM tree ORDER BY id", "1|NULL;2|1;3|1;4|2;5|4;7|NULL;60|NULL" },
        .{
            "SELECT what FROM log ORDER BY n",
            "after insert;before update;changed 6 60 0;changed 7 7 0;after update",
        },
        .{ "DELETE FROM log", "" },
        .{ "DELETE FROM tree WHERE id IN (1, 60)", "" },
        .{ "SELECT * FROM tree ORDER BY id", "7|NULL" },
        .{
            "SELECT what FROM log ORDER BY n",
            "before statement;gone 1 3;gone 60 3;gone 2 2;gone 3 2;gone 4 1;gone 5 1;" ++
                "after statement 1",
        },
        .{ "DELETE FROM log", "" },
    });
}

test "a check sees what triggers have done" {
    try expectAnswers(&.{
        .{ "CREATE TABLE a (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE b (id INTEGER PRIMARY KEY, a INTEGER REFERENCES a)", "" },
        .{
            "CREATE TRIGGER a1 AFTER INSERT ON b FOR EACH ROW AS 'UPDATE b SET a = NULL " ++
                "WHERE id = 2'",
            "",
        },
        .{ "INSERT INTO b VALUES (1, NULL), (2, 9)", "" },
        .{ "SELECT * FROM b ORDER BY id", "1|NULL;2|NULL" },
        .{ "INSERT INTO b VALUES (5, 9), (2, NULL)", error.UniqueConstraintViolation },
        .{ "DROP TRIGGER a1 ON b", "" },
        .{
            "CREATE TRIGGER a2 AFTER INSERT ON b FOR EACH ROW AS 'DELETE FROM b WHERE id = 8'",
            "",
        },
        .{ "INSERT INTO b VALUES (7, NULL), (8, 9)", "" },
        .{ "SELECT * FROM b ORDER BY id", "1|NULL;2|NULL;7|NULL" },
        .{
            "CREATE TRIGGER a3 BEFORE INSERT ON b FOR EACH ROW AS 'MERGE INTO a USING " ++
                "(SELECT NEW.a AS k) AS s ON a.id = s.k WHEN NOT MATCHED AND s.k IS NOT NULL " ++
                "THEN INSERT VALUES (s.k)'",
            "",
        },
        .{ "INSERT INTO b VALUES (20, 20), (21, 21), (22, 20)", "" },
        .{ "SELECT * FROM a ORDER BY id", "20;21" },
        .{
            "CREATE TRIGGER a4 AFTER DELETE ON a FOR EACH ROW AS 'INSERT INTO a VALUES (OLD.id)'",
            "",
        },
        .{ "DELETE FROM a WHERE id = 20", error.ForeignKeyViolation },
        .{ "SELECT * FROM a ORDER BY id", "20;21" },
        .{
            "CREATE TRIGGER a5 BEFORE DELETE ON a FOR EACH ROW AS 'DELETE FROM b WHERE a " ++
                "= OLD.id'",
            "",
        },
        .{ "DELETE FROM a WHERE id = 20", "" },
        .{ "SELECT * FROM a ORDER BY id", "20;21" },
        .{ "SELECT * FROM b ORDER BY id", "1|NULL;2|NULL;7|NULL;21|21" },
    });
}

test "row security does not hold back an action" {
    try expectAnswers(&.{
        .{ "CREATE TABLE na (id INTEGER PRIMARY KEY)", "" },
        .{ "INSERT INTO na VALUES (1), (2)", "" },
        .{
            "CREATE TABLE sec (id INTEGER, x INTEGER REFERENCES na ON DELETE SET NULL ON " ++
                "UPDATE CASCADE)",
            "",
        },
        .{ "INSERT INTO sec VALUES (1, 1), (2, 2)", "" },
        .{ "ALTER TABLE sec ENABLE ROW LEVEL SECURITY", "" },
        .{ "CREATE POLICY p1 ON sec FOR ALL USING (id = 1) WITH CHECK (x < 100)", "" },
        .{ "SELECT * FROM sec", "1|1" },
        .{ "UPDATE na SET id = 500 WHERE id = 2", "" },
        .{ "DELETE FROM na WHERE id = 1", "" },
        .{ "ALTER TABLE sec DISABLE ROW LEVEL SECURITY", "" },
        .{ "SELECT * FROM sec ORDER BY id", "1|NULL;2|500" },
    });
}

test "ALTER TABLE keeps the foreign keys right" {
    try expectAnswers(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY, code TEXT UNIQUE, n INTEGER)", "" },
        .{ "CREATE TABLE c (id INTEGER PRIMARY KEY, a INTEGER, b TEXT)", "" },
        .{ "INSERT INTO p VALUES (1, 'one', 5), (2, 'two', 5)", "" },
        .{ "INSERT INTO c VALUES (1, 1, 'one'), (2, 2, 'zwei'), (3, NULL, NULL)", "" },
        .{ "ALTER TABLE c ADD FOREIGN KEY (a) REFERENCES p", "" },
        .{
            "ALTER TABLE c ADD CONSTRAINT c_b FOREIGN KEY (b) REFERENCES p (code) ON " ++
                "UPDATE CASCADE",
            error.ForeignKeyViolation,
        },
        .{ "UPDATE c SET b = 'two' WHERE id = 2", "" },
        .{
            "ALTER TABLE c ADD CONSTRAINT c_b FOREIGN KEY (b) REFERENCES p (code) ON " ++
                "UPDATE CASCADE",
            "",
        },
        .{ "ALTER TABLE c ADD FOREIGN KEY (a) REFERENCES p (n)", error.InvalidForeignKey },
        .{ "ALTER TABLE c ADD FOREIGN KEY (zz) REFERENCES p", error.ColumnNotFound },
        .{ "ALTER TABLE c ADD FOREIGN KEY (a) REFERENCES nothere", error.TableNotFound },
        .{ "ALTER TABLE nothere ADD FOREIGN KEY (a) REFERENCES p", error.TableNotFound },
        .{ "UPDATE p SET code = 'zwei' WHERE id = 2", "" },
        .{ "SELECT * FROM c ORDER BY id", "1|1|one;2|2|zwei;3|NULL|NULL" },
        .{ "INSERT INTO c VALUES (4, 7, 'one')", error.ForeignKeyViolation },
        .{ "INSERT INTO c VALUES (4, 1, 'four')", error.ForeignKeyViolation },
        .{ "ALTER TABLE p RENAME COLUMN code TO kode", "" },
        .{ "ALTER TABLE c RENAME COLUMN b TO bb", "" },
        .{ "UPDATE p SET kode = 'eins' WHERE id = 1", "" },
        .{ "SELECT * FROM c ORDER BY id", "1|1|eins;2|2|zwei;3|NULL|NULL" },
        .{ "INSERT INTO c VALUES (4, 1, 'four')", error.ForeignKeyViolation },
        .{ "ALTER TABLE p RENAME TO parent", "" },
        .{ "INSERT INTO c VALUES (4, 1, 'four')", error.ForeignKeyViolation },
        .{ "INSERT INTO c VALUES (4, 9, 'eins')", error.ForeignKeyViolation },
        .{ "UPDATE parent SET kode = 'uno' WHERE id = 1", "" },
        .{ "SELECT * FROM c ORDER BY id", "1|1|uno;2|2|zwei;3|NULL|NULL" },
        .{ "DELETE FROM parent WHERE id = 1", error.ForeignKeyViolation },
        .{ "ALTER TABLE c RENAME TO child", "" },
        .{ "DELETE FROM parent WHERE id = 1", error.ForeignKeyViolation },
        .{ "UPDATE parent SET kode = 'un' WHERE id = 1", "" },
        .{ "SELECT * FROM child ORDER BY id", "1|1|un;2|2|zwei;3|NULL|NULL" },
        .{ "ALTER TABLE parent DROP COLUMN kode", error.DependentObjects },
        .{ "ALTER TABLE parent DROP COLUMN n", "" },
        .{ "DROP TABLE parent", error.DependentObjects },
        .{ "ALTER TABLE child DROP COLUMN bb", "" },
        .{ "ALTER TABLE parent DROP COLUMN kode", "" },
        .{ "UPDATE child SET a = NULL WHERE id = 1", "" },
        .{ "DELETE FROM parent WHERE id = 1", "" },
        .{ "DELETE FROM parent WHERE id = 2", error.ForeignKeyViolation },
        .{ "ALTER TABLE child DROP COLUMN a", "" },
        .{ "DELETE FROM parent WHERE id = 2", "" },
        .{ "DROP TABLE parent", "" },
        .{ "SELECT * FROM child ORDER BY id", "1;2;3" },
    });
}

test "ALTER TABLE ADD COLUMN with a foreign key" {
    try expectAnswers(&.{
        .{ "CREATE TABLE q (id INTEGER PRIMARY KEY)", "" },
        .{ "INSERT INTO q VALUES (1), (2)", "" },
        .{ "ALTER TABLE child ADD COLUMN q INTEGER REFERENCES q", error.TableNotFound },
        .{
            "ALTER TABLE child ADD COLUMN q2 INTEGER DEFAULT 1 REFERENCES q ON DELETE CASCADE",
            error.TableNotFound,
        },
        .{
            "ALTER TABLE child ADD COLUMN q3 INTEGER DEFAULT 5 REFERENCES q ON DELETE CASCADE",
            error.TableNotFound,
        },
        .{ "SELECT * FROM child ORDER BY id", error.AnalysisError },
        .{ "UPDATE child SET q = 2 WHERE id = 3", error.AnalysisError },
        .{ "UPDATE child SET q = 3 WHERE id = 3", error.AnalysisError },
        .{ "DELETE FROM q WHERE id = 2", "" },
        .{ "UPDATE child SET q2 = 2 WHERE id = 1", error.AnalysisError },
        .{ "DELETE FROM q WHERE id = 1", "" },
        .{ "SELECT * FROM child ORDER BY id", error.AnalysisError },
        .{ "ALTER TABLE q ADD COLUMN child INTEGER REFERENCES child (id)", error.TableNotFound },
        .{ "UPDATE q SET child = 1", error.AnalysisError },
        .{ "UPDATE q SET child = 2", error.AnalysisError },
        .{ "DROP TABLE q", "" },
        .{ "DROP TABLE child", error.TableNotFound },
        .{ "TRUNCATE child", error.TableNotFound },
        .{ "TRUNCATE q, child", error.TableNotFound },
        .{ "SELECT count(*) FROM child", error.AnalysisError },
        .{ "CREATE TABLE own (id INTEGER)", "" },
        .{ "INSERT INTO own VALUES (1)", "" },
        .{ "ALTER TABLE own ADD COLUMN x INTEGER UNIQUE DEFAULT 1 REFERENCES own (x)", "" },
        .{ "INSERT INTO own VALUES (2, 3)", "" },
        .{ "UPDATE own SET x = 4 WHERE id = 1", "" },
        .{ "SELECT * FROM own ORDER BY id", "1|4;2|3" },
    });
}

test "a table that names itself can get other names" {
    try expectAnswers(&.{
        .{
            "CREATE TABLE s (id INTEGER PRIMARY KEY, up INTEGER REFERENCES s ON UPDATE " ++
                "CASCADE ON DELETE SET NULL)",
            "",
        },
        .{ "INSERT INTO s VALUES (1, NULL), (2, 1), (3, 2)", "" },
        .{ "ALTER TABLE s RENAME TO s2", "" },
        .{ "INSERT INTO s2 VALUES (4, 9)", error.ForeignKeyViolation },
        .{ "UPDATE s2 SET id = 10 WHERE id = 1", "" },
        .{ "SELECT * FROM s2 ORDER BY id", "2|10;3|2;10|NULL" },
        .{ "ALTER TABLE s2 RENAME COLUMN id TO nr", "" },
        .{ "ALTER TABLE s2 RENAME COLUMN up TO parent", "" },
        .{ "DELETE FROM s2 WHERE nr = 10", "" },
        .{ "SELECT * FROM s2 ORDER BY nr", "2|NULL;3|2" },
        .{ "INSERT INTO s2 VALUES (4, 9)", error.ForeignKeyViolation },
        .{ "ALTER TABLE s2 DROP COLUMN parent", "" },
    });
}

test "a generated column can name a row" {
    try expectAnswers(&.{
        .{ "CREATE TABLE g (id INTEGER PRIMARY KEY)", "" },
        .{
            "CREATE TABLE gc (a INTEGER, b INTEGER GENERATED ALWAYS AS (a * 2) STORED, " ++
                "FOREIGN KEY (b) REFERENCES g)",
            "",
        },
        .{
            "CREATE TABLE gd (a INTEGER, b INTEGER GENERATED ALWAYS AS (a * 2) STORED, " ++
                "FOREIGN KEY (b) REFERENCES g ON DELETE SET NULL)",
            error.AnalysisError,
        },
        .{
            "CREATE TABLE ge (a INTEGER, b INTEGER GENERATED ALWAYS AS (a * 2) STORED, " ++
                "FOREIGN KEY (b) REFERENCES g ON UPDATE CASCADE)",
            error.AnalysisError,
        },
        .{
            "CREATE TABLE gf (a INTEGER, b INTEGER GENERATED ALWAYS AS (a * 2) STORED, " ++
                "FOREIGN KEY (b) REFERENCES g ON DELETE CASCADE)",
            "",
        },
        .{ "INSERT INTO g VALUES (2), (4)", "" },
        .{ "INSERT INTO gc (a) VALUES (1)", "" },
        .{ "INSERT INTO gc (a) VALUES (3)", error.ForeignKeyViolation },
        .{ "INSERT INTO gf (a) VALUES (2)", "" },
        .{ "DELETE FROM g WHERE id = 4", "" },
        .{ "SELECT * FROM gf", "" },
        .{ "UPDATE gc SET a = 5", error.ForeignKeyViolation },
    });
}

test "the columns of a foreign key in another order" {
    try expectAnswers(&.{
        .{ "CREATE TABLE dup (x INTEGER, y INTEGER, PRIMARY KEY (x, y))", "" },
        .{
            "CREATE TABLE dupc (a INTEGER, b INTEGER, FOREIGN KEY (a, b) REFERENCES dup (x))",
            error.InvalidForeignKey,
        },
        .{
            "CREATE TABLE dupc (a INTEGER, b INTEGER, FOREIGN KEY (a) REFERENCES dup)",
            error.InvalidForeignKey,
        },
        .{
            "CREATE TABLE dupc (a INTEGER, b INTEGER, FOREIGN KEY (a, b) REFERENCES dup " ++
                "(y, x) ON DELETE SET NULL)",
            "",
        },
        .{ "INSERT INTO dup VALUES (1, 2), (3, 4)", "" },
        .{ "INSERT INTO dupc VALUES (1, 2)", error.ForeignKeyViolation },
        .{ "INSERT INTO dupc VALUES (2, 1), (4, 3), (NULL, 8)", "" },
        .{ "DELETE FROM dup WHERE x = 1", "" },
        .{ "SELECT * FROM dupc ORDER BY b", "4|3;NULL|8;NULL|NULL" },
    });
}

test "INSERT, MERGE and views follow foreign keys" {
    try expectAnswers(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY, v TEXT)", "" },
        .{
            "CREATE TABLE c (id INTEGER PRIMARY KEY, p INTEGER REFERENCES p ON DELETE " ++
                "CASCADE ON UPDATE CASCADE, v TEXT)",
            "",
        },
        .{ "INSERT INTO p VALUES (1, 'a'), (2, 'b'), (3, 'c'), (4, 'd')", "" },
        .{ "INSERT INTO c VALUES (1, 1, 'x'), (2, 2, 'y'), (3, 3, 'z')", "" },
        .{ "INSERT INTO c VALUES (1, 9, 'w') ON CONFLICT DO NOTHING", "" },
        .{ "INSERT INTO c VALUES (5, 9, 'w') ON CONFLICT DO NOTHING", error.ForeignKeyViolation },
        .{
            "INSERT INTO c VALUES (1, 4, 'w') ON CONFLICT (id) DO UPDATE SET p = 8",
            error.ForeignKeyViolation,
        },
        .{
            "INSERT INTO c VALUES (1, 4, 'w') ON CONFLICT (id) DO UPDATE SET p = " ++
                "excluded.p RETURNING *",
            "",
        },
        .{ "INSERT INTO p VALUES (2, 'q') ON CONFLICT (id) DO UPDATE SET id = 20", "" },
        .{ "SELECT * FROM c ORDER BY id", "1|4|x;2|20|y;3|3|z" },
        .{
            "MERGE INTO c USING p ON c.id = p.id + 10 WHEN NOT MATCHED THEN INSERT " ++
                "VALUES (p.id + 10, p.id, p.v)",
            "",
        },
        .{ "SELECT * FROM c ORDER BY id", "1|4|x;2|20|y;3|3|z;11|1|a;13|3|c;14|4|d;30|20|b" },
        .{
            "MERGE INTO c USING p ON c.id = p.id + 100 WHEN NOT MATCHED THEN INSERT " ++
                "VALUES (p.id + 100, p.id + 1, p.v)",
            error.ForeignKeyViolation,
        },
        .{
            "MERGE INTO p USING (SELECT 1 AS k UNION ALL SELECT 3 UNION ALL SELECT 50) " ++
                "AS s ON p.id = s.k WHEN MATCHED AND s.k = 1 THEN DELETE WHEN MATCHED THEN " ++
                "UPDATE SET id = 30 WHEN NOT MATCHED THEN INSERT VALUES (s.k, 'new')",
            "",
        },
        .{ "SELECT * FROM p ORDER BY id", "4|d;20|b;30|c;50|new" },
        .{ "SELECT * FROM c ORDER BY id", "1|4|x;2|20|y;3|30|z;13|30|c;14|4|d;30|20|b" },
        .{
            "MERGE INTO c USING (SELECT 77 AS k) AS s ON c.id = s.k WHEN NOT MATCHED " ++
                "THEN INSERT VALUES (s.k, 999, 'bad')",
            error.ForeignKeyViolation,
        },
        .{
            "MERGE INTO c USING (SELECT 77 AS k) AS s ON c.id = s.k WHEN NOT MATCHED " ++
                "THEN INSERT VALUES (s.k, 50, 'good')",
            "",
        },
        .{
            "MERGE INTO c USING (SELECT 77 AS k) AS s ON c.id = s.k WHEN MATCHED THEN " ++
                "UPDATE SET p = 51",
            error.ForeignKeyViolation,
        },
        .{
            "SELECT * FROM c ORDER BY id",
            "1|4|x;2|20|y;3|30|z;13|30|c;14|4|d;30|20|b;77|50|good",
        },
        .{ "DELETE FROM p WHERE id = 50 RETURNING *", "" },
        .{ "SELECT * FROM c ORDER BY id", "1|4|x;2|20|y;3|30|z;13|30|c;14|4|d;30|20|b" },
        .{ "CREATE VIEW vc AS SELECT id, p FROM c", "" },
        .{ "INSERT INTO vc VALUES (200, 999)", error.ForeignKeyViolation },
        .{ "INSERT INTO vc VALUES (200, 30)", "" },
        .{ "UPDATE vc SET p = 31 WHERE id = 200", error.ForeignKeyViolation },
        .{ "CREATE VIEW vp AS SELECT id FROM p", "" },
        .{ "DELETE FROM vp WHERE id = 30", "" },
        .{ "SELECT * FROM c ORDER BY id", "1|4|x;2|20|y;14|4|d;30|20|b" },
    });
}

test "a transaction takes back what an action has done" {
    try expectAnswers(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY, v TEXT)", "" },
        .{
            "CREATE TABLE c (id INTEGER PRIMARY KEY, p INTEGER REFERENCES p ON DELETE " ++
                "CASCADE ON UPDATE CASCADE, v TEXT)",
            "",
        },
        .{ "INSERT INTO p VALUES (1, 'a'), (2, 'b'), (3, 'c'), (4, 'd')", "" },
        .{
            "MERGE INTO c USING p ON c.id = p.id + 10 WHEN NOT MATCHED THEN INSERT " ++
                "VALUES (p.id + 10, p.id, p.v)",
            "",
        },
        .{ "BEGIN", "" },
        .{ "DELETE FROM p WHERE id = 2", "" },
        .{ "SELECT * FROM c ORDER BY id", "11|1|a;13|3|c;14|4|d" },
        .{ "ROLLBACK", "" },
        .{ "SELECT * FROM c ORDER BY id", "11|1|a;12|2|b;13|3|c;14|4|d" },
        .{ "SELECT * FROM p ORDER BY id", "1|a;2|b;3|c;4|d" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO p VALUES (60, 'n')", "" },
        .{ "INSERT INTO c VALUES (60, 60, 'n')", "" },
        .{ "SAVEPOINT a", "" },
        .{ "DELETE FROM p WHERE id = 60", "" },
        .{ "SELECT count(*) FROM c WHERE id = 60", "0" },
        .{ "ROLLBACK TO a", "" },
        .{ "SELECT count(*) FROM c WHERE id = 60", "1" },
        .{ "UPDATE p SET id = 61 WHERE id = 60", "" },
        .{ "SELECT * FROM c WHERE id = 60", "60|61|n" },
        .{ "COMMIT", "" },
        .{ "SELECT * FROM c ORDER BY id", "11|1|a;12|2|b;13|3|c;14|4|d;60|61|n" },
        .{ "UPDATE p SET id = id + 1000", "" },
        .{ "SELECT * FROM c ORDER BY id", "11|1001|a;12|1002|b;13|1003|c;14|1004|d;60|1061|n" },
        .{ "UPDATE c SET p = NULL WHERE id = 60", "" },
        .{ "UPDATE c SET p = p + 1 WHERE id = 2", "" },
        .{ "DELETE FROM c WHERE p IS NULL", "" },
        .{ "SELECT * FROM p ORDER BY id", "1001|a;1002|b;1003|c;1004|d;1061|n" },
        .{ "SELECT * FROM c ORDER BY id", "11|1001|a;12|1002|b;13|1003|c;14|1004|d" },
        .{ "CREATE INDEX c_p ON c (p)", "" },
        .{ "UPDATE p SET id = id - 1000", "" },
        .{ "SELECT * FROM c ORDER BY id", "11|1|a;12|2|b;13|3|c;14|4|d" },
        .{ "DELETE FROM p WHERE id = 2", "" },
        .{ "SELECT * FROM c ORDER BY id", "11|1|a;13|3|c;14|4|d" },
        .{ "SELECT * FROM c WHERE p = 61", "" },
    });
}

test "an action on its own table is a statement of its own" {
    try expectAnswers(&.{
        .{
            "CREATE TABLE tree (id INTEGER PRIMARY KEY, up INTEGER REFERENCES tree ON " ++
                "DELETE SET NULL ON UPDATE CASCADE)",
            "",
        },
        .{
            "CREATE TABLE leaf (id INTEGER PRIMARY KEY, tree INTEGER REFERENCES tree ON " ++
                "DELETE CASCADE)",
            "",
        },
        .{ "CREATE TABLE log (n SERIAL, what TEXT)", "" },
        .{
            "CREATE TRIGGER b1 BEFORE UPDATE ON tree FOR EACH STATEMENT AS 'INSERT INTO " ++
                "log (what) VALUES (''before update'')'",
            "",
        },
        .{
            "CREATE TRIGGER b2 AFTER UPDATE ON tree FOR EACH STATEMENT AS 'INSERT INTO " ++
                "log (what) VALUES (''after update'')'",
            "",
        },
        .{
            "CREATE TRIGGER b3 BEFORE DELETE ON tree FOR EACH STATEMENT AS 'INSERT INTO " ++
                "log (what) VALUES (''before delete'')'",
            "",
        },
        .{
            "CREATE TRIGGER b4 AFTER DELETE ON tree FOR EACH STATEMENT AS 'INSERT INTO " ++
                "log (what) VALUES (''after delete'')'",
            "",
        },
        .{
            "CREATE TRIGGER b5 AFTER UPDATE ON tree FOR EACH ROW AS 'INSERT INTO log " ++
                "(what) VALUES (''row '' || NEW.id || '' '' || coalesce(NEW.up, 0))'",
            "",
        },
        .{
            "CREATE TRIGGER b6 BEFORE DELETE ON leaf FOR EACH STATEMENT AS 'INSERT INTO " ++
                "log (what) VALUES (''before leaf'')'",
            "",
        },
        .{
            "CREATE TRIGGER b7 AFTER DELETE ON leaf FOR EACH STATEMENT AS 'INSERT INTO " ++
                "log (what) VALUES (''after leaf'')'",
            "",
        },
        .{ "INSERT INTO tree VALUES (1, NULL), (2, 1), (3, 1), (4, 2), (5, 4)", "" },
        .{ "INSERT INTO leaf VALUES (1, 1), (2, 2), (3, 5)", "" },
        .{ "DELETE FROM tree WHERE id IN (1, 2)", "" },
        .{ "SELECT * FROM tree ORDER BY id", "3|NULL;4|NULL;5|4" },
        .{
            "SELECT what FROM log ORDER BY n",
            "before delete;before update;before leaf;after delete;row 3 0;row 4 0;after " ++
                "update;after leaf",
        },
        .{ "DELETE FROM log", "" },
        .{ "UPDATE tree SET id = 40 WHERE id = 4", "" },
        .{ "SELECT what FROM log ORDER BY n", "before update;row 40 0;row 5 40;after update" },
        .{ "DELETE FROM log", "" },
        .{
            "MERGE INTO tree USING (SELECT 40 AS k UNION ALL SELECT 9) AS s ON tree.id = " ++
                "s.k WHEN MATCHED THEN UPDATE SET id = 41 WHEN NOT MATCHED THEN INSERT " ++
                "VALUES (s.k, 41)",
            "",
        },
        .{ "SELECT * FROM tree ORDER BY id", "3|NULL;5|41;9|41;41|NULL" },
        .{ "SELECT what FROM log ORDER BY n", "before update;row 41 0;row 5 41;after update" },
        .{ "DELETE FROM log", "" },
        .{ "DELETE FROM tree WHERE id = 1000", "" },
        .{ "DELETE FROM tree WHERE id = 3", "" },
        .{
            "SELECT what FROM log ORDER BY n",
            "before delete;after delete;before delete;before update;before leaf;after " ++
                "delete;after update;after leaf",
        },
    });
}

test "rows find each other in large tables, with an index and without" {
    for ([_][]const u8{ "SELECT 1", "CREATE INDEX by_parent ON child (parent, id)" }) |sql| {
        var session: Session = try .init(&.{
            "CREATE TABLE parent (id INTEGER PRIMARY KEY)",
            "CREATE TABLE child (id INTEGER, parent INTEGER REFERENCES parent ON DELETE CASCADE " ++
                "ON UPDATE CASCADE)",
            "MERGE INTO parent USING generate_series(1, 200) AS s (n) ON false " ++
                "WHEN NOT MATCHED THEN INSERT VALUES (s.n)",
            "MERGE INTO child USING generate_series(1, 600) AS s (n) ON false " ++
                "WHEN NOT MATCHED THEN INSERT VALUES (s.n, s.n % 200 + 1)",
            sql,
        });
        defer session.deinit();
        try session.run("DELETE FROM parent WHERE id > 50");
        try session.expect("SELECT count(*), min(parent), max(parent) FROM child", "150|1|50");
        try session.run("UPDATE parent SET id = id + 1000 WHERE id > 25");
        try session.expect(
            "SELECT count(*), sum(parent) FROM child WHERE parent > 25",
            "75|77850",
        );
        try session.expect("SELECT count(*) FROM child WHERE parent <= 25", "75");
    }
}

test "a chain of actions needs no deep stack" {
    var session: Session = try .init(&.{
        "CREATE TABLE chain (id INTEGER PRIMARY KEY, up INTEGER REFERENCES chain " ++
            "ON DELETE CASCADE)",
        "CREATE INDEX by_up ON chain (up)",
        "MERGE INTO chain USING generate_series(1, 2000) AS s (n) ON false " ++
            "WHEN NOT MATCHED THEN INSERT VALUES (s.n, nullif(s.n - 1, 0))",
        "DELETE FROM chain WHERE id = 10",
    });
    defer session.deinit();
    try session.expect("SELECT count(*), max(id) FROM chain", "9|9");
}

test "a table without its neighbors can be used and dropped" {
    var session: Session = try .init(&.{
        "CREATE TABLE parent (id INTEGER PRIMARY KEY)",
        "CREATE TABLE child (id INTEGER, parent INTEGER REFERENCES parent)",
        "INSERT INTO parent VALUES (1), (2)",
        "INSERT INTO child VALUES (1, 1)",
    });
    defer session.deinit();
    // What DROP TABLE does if it cannot read the table.
    try session.db.beginWriting();
    try session.db.catalog.dropTable("child", false);
    try session.db.commitTransaction();
    try session.run("DELETE FROM parent WHERE id = 1");
    try session.run("ALTER TABLE parent RENAME TO other");
    try session.run("CREATE TABLE child (id INTEGER, parent INTEGER REFERENCES other)");
    try session.db.beginWriting();
    try session.db.catalog.dropTable("other", false);
    try session.db.commitTransaction();
    try session.expectError(error.TableNotFound, "INSERT INTO child VALUES (1, 1)");
    try session.run("DROP TABLE child");
}

test "a record keeps the foreign keys of a table, and an older one has none" {
    const gpa = testing.allocator;
    const table: catalog.TableInfo = .{
        .name = "t",
        .columns = &.{.{ .name = "a", .column_type = .integer, .flags = .{} }},
        .constraints = &.{.{ .name = "a_is_a_p", .rule = .{ .foreign_key = .{
            .columns = &.{"a"},
            .parent = "p",
            .parent_columns = &.{"id"},
            .on_delete = .set_default,
            .on_update = .cascade,
        } } }},
        .data_root_page_id = 7,
        .children = &.{ "one", "two" },
    };
    const record = try table_record.write(gpa, &table);
    defer gpa.free(record);
    const copy = try table_record.read(gpa, "t", record);
    defer copy.deinit(gpa);
    try testing.expectEqualDeep(table, copy);

    for (0..record.len) |length| {
        const part = table_record.read(gpa, "t", record[0..length]) catch continue;
        defer part.deinit(gpa);
        // The first records ended behind the constraints.
        try testing.expectEqual(0, part.children.len);
    }

    var plain = table;
    plain.constraints = &.{};
    plain.children = &.{};
    const new = try table_record.write(gpa, &plain);
    defer gpa.free(new);
    // Before the end are the version and the numbers of the indexes, the children and the names of
    // the constraints.
    const old = new[0 .. new.len - 4];
    try testing.expectEqual(3, old[old.len - 3]);
    old[old.len - 3] = 1;
    const read = try table_record.read(gpa, "t", old);
    defer read.deinit(gpa);
    try testing.expectEqualDeep(plain, read);
}

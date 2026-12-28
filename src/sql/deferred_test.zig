//! Foreign keys that are DEFERRABLE, and constraints that are NOT VALID, checked against
//! PostgreSQL 16.

const expectOutcomes = @import("constraint_name_test.zig").expectOutcomes;

test "a deferred foreign key waits for the end of the transaction" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY, name TEXT)", "" },
        .{ "CREATE TABLE c (id INTEGER PRIMARY KEY, p_id INTEGER REFERENCES p " ++
            "DEFERRABLE INITIALLY DEFERRED)", "" },
        .{ "INSERT INTO c VALUES (1, 1)", "! 23503 c_p_id_fkey" },
        .{ "SELECT count(*) FROM c", "0" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c VALUES (1, 1), (2, 2), (3, NULL)", "" },
        .{ "INSERT INTO p VALUES (1, 'a'), (2, 'b')", "" },
        .{ "COMMIT", "" },
        .{ "SELECT * FROM c ORDER BY id", "1|1;2|2;3|NULL" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c VALUES (4, 4)", "" },
        .{ "COMMIT", "! 23503 c_p_id_fkey" },
        .{ "SELECT count(*) FROM c", "3" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c VALUES (4, 4)", "" },
        .{ "DELETE FROM c WHERE id = 4", "" },
        .{ "COMMIT", "" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c VALUES (4, 4)", "" },
        .{ "UPDATE c SET p_id = 1 WHERE id = 4", "" },
        .{ "COMMIT", "" },
        .{ "SELECT * FROM c ORDER BY id", "1|1;2|2;3|NULL;4|1" },
        .{ "BEGIN", "" },
        .{ "DELETE FROM p WHERE id = 1", "" },
        .{ "COMMIT", "! 23503 c_p_id_fkey" },
        .{ "SELECT * FROM p ORDER BY id", "1|a;2|b" },
        .{ "BEGIN", "" },
        .{ "DELETE FROM p WHERE id = 1", "" },
        .{ "INSERT INTO p VALUES (1, 'again')", "" },
        .{ "COMMIT", "" },
        .{ "SELECT * FROM p ORDER BY id", "1|again;2|b" },
        .{ "BEGIN", "" },
        .{ "DELETE FROM p WHERE id = 1", "" },
        .{ "UPDATE c SET p_id = 2 WHERE p_id = 1", "" },
        .{ "COMMIT", "" },
        .{ "SELECT * FROM c ORDER BY id", "1|2;2|2;3|NULL;4|2" },
        .{ "BEGIN", "" },
        .{ "UPDATE p SET id = 7 WHERE id = 2", "" },
        .{ "UPDATE c SET p_id = 7", "" },
        .{ "COMMIT", "" },
        .{ "SELECT * FROM c ORDER BY id", "1|7;2|7;3|7;4|7" },
        .{ "BEGIN", "" },
        .{ "UPDATE p SET id = 8 WHERE id = 7", "" },
        .{ "COMMIT", "! 23503 c_p_id_fkey" },
        .{ "DELETE FROM p", "! 23503 c_p_id_fkey" },
        .{ "SELECT * FROM p", "7|b" },
        .{ "BEGIN", "" },
        .{ "TRUNCATE p, c", "" },
        .{ "INSERT INTO c VALUES (1, 1)", "" },
        .{ "INSERT INTO p VALUES (1, 'x')", "" },
        .{ "COMMIT", "" },
        .{ "SELECT * FROM c", "1|1" },
    });
}

test "SET CONSTRAINTS" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE c (id INTEGER, a INTEGER CONSTRAINT one REFERENCES p " ++
            "DEFERRABLE, b INTEGER CONSTRAINT two REFERENCES p DEFERRABLE " ++
            "INITIALLY DEFERRED, c INTEGER CONSTRAINT three REFERENCES p)", "" },
        .{ "INSERT INTO p VALUES (1)", "" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c VALUES (1, 5, 1, 1)", "! 23503 one" },
        .{ "ROLLBACK", "" },
        .{ "BEGIN", "" },
        .{ "SET CONSTRAINTS ALL DEFERRED", "" },
        .{ "INSERT INTO c VALUES (1, 5, 5, 1)", "" },
        .{ "INSERT INTO p VALUES (5)", "" },
        .{ "COMMIT", "" },
        .{ "BEGIN", "" },
        .{ "SET CONSTRAINTS ALL DEFERRED", "" },
        .{ "INSERT INTO c VALUES (1, 1, 1, 6)", "! 23503 three" },
        .{ "ROLLBACK", "" },
        .{ "BEGIN", "" },
        .{ "SET CONSTRAINTS one DEFERRED", "" },
        .{ "INSERT INTO c VALUES (2, 6, 6, 1)", "" },
        .{ "INSERT INTO p VALUES (6)", "" },
        .{ "SET CONSTRAINTS ALL IMMEDIATE", "" },
        .{ "INSERT INTO c VALUES (3, 6, 7, 1)", "! 23503 two" },
        .{ "ROLLBACK", "" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c VALUES (3, 1, 7, 1)", "" },
        .{ "SET CONSTRAINTS one IMMEDIATE", "" },
        .{ "SET CONSTRAINTS one, two IMMEDIATE", "! 23503 two" },
        .{ "ROLLBACK", "" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c VALUES (3, 1, 7, 1)", "" },
        .{ "SET CONSTRAINTS two IMMEDIATE", "! 23503 two" },
        .{ "ROLLBACK", "" },
        .{ "SET CONSTRAINTS three DEFERRED", "! 42809" },
        .{ "SET CONSTRAINTS four DEFERRED", "! 42704" },
        .{ "SET CONSTRAINTS one, four DEFERRED", "! 42704" },
        .{ "BEGIN", "" },
        .{ "SET CONSTRAINTS two IMMEDIATE", "" },
        .{ "SET CONSTRAINTS ALL DEFERRED", "" },
        .{ "INSERT INTO c VALUES (3, 7, 7, 1)", "" },
        .{ "COMMIT", "! 23503 one" },
        .{ "BEGIN", "" },
        .{ "SET CONSTRAINTS ALL IMMEDIATE", "" },
        .{ "SET CONSTRAINTS two DEFERRED", "" },
        .{ "INSERT INTO c VALUES (3, 1, 7, 1)", "" },
        .{ "COMMIT", "! 23503 two" },
        .{ "SELECT * FROM c ORDER BY id", "1|5|5|1" },
    });
}

test "savepoints" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE c (id INTEGER, p_id INTEGER REFERENCES p DEFERRABLE " ++
            "INITIALLY DEFERRED)", "" },
        .{ "BEGIN", "" },
        .{ "SAVEPOINT s", "" },
        .{ "INSERT INTO c VALUES (1, 1)", "" },
        .{ "ROLLBACK TO s", "" },
        .{ "COMMIT", "" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c VALUES (1, 1)", "" },
        .{ "SAVEPOINT s", "" },
        .{ "INSERT INTO p VALUES (1)", "" },
        .{ "SET CONSTRAINTS ALL IMMEDIATE", "" },
        .{ "ROLLBACK TO s", "" },
        .{ "COMMIT", "! 23503 c_p_id_fkey" },
        .{ "BEGIN", "" },
        .{ "SAVEPOINT s", "" },
        .{ "SET CONSTRAINTS ALL IMMEDIATE", "" },
        .{ "ROLLBACK TO s", "" },
        .{ "INSERT INTO c VALUES (1, 1)", "" },
        .{ "INSERT INTO p VALUES (1)", "" },
        .{ "COMMIT", "" },
        .{ "BEGIN", "" },
        .{ "SAVEPOINT s", "" },
        .{ "SET CONSTRAINTS ALL IMMEDIATE", "" },
        .{ "RELEASE s", "" },
        .{ "INSERT INTO c VALUES (2, 2)", "! 23503 c_p_id_fkey" },
        .{ "ROLLBACK", "" },
        .{ "SELECT * FROM c", "1|1" },
    });
}

test "the actions of a deferrable foreign key do not wait" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE a (p_id INTEGER REFERENCES p ON DELETE CASCADE ON " ++
            "UPDATE CASCADE DEFERRABLE INITIALLY DEFERRED)", "" },
        .{ "CREATE TABLE b (p_id INTEGER REFERENCES p ON DELETE RESTRICT " ++
            "DEFERRABLE INITIALLY DEFERRED)", "" },
        .{ "CREATE TABLE d (p_id INTEGER DEFAULT 9 REFERENCES p ON DELETE SET " ++
            "DEFAULT DEFERRABLE INITIALLY DEFERRED)", "" },
        .{ "INSERT INTO p VALUES (1), (2), (3)", "" },
        .{ "INSERT INTO a VALUES (1)", "" },
        .{ "INSERT INTO b VALUES (2)", "" },
        .{ "INSERT INTO d VALUES (3)", "" },
        .{ "BEGIN", "" },
        .{ "UPDATE p SET id = 11 WHERE id = 1", "" },
        .{ "SELECT * FROM a", "11" },
        .{ "DELETE FROM p WHERE id = 11", "" },
        .{ "SELECT * FROM a", "" },
        .{ "COMMIT", "" },
        .{ "BEGIN", "" },
        .{ "DELETE FROM p WHERE id = 2", "! 23503 b_p_id_fkey" },
        .{ "ROLLBACK", "" },
        .{ "BEGIN", "" },
        .{ "DELETE FROM p WHERE id = 3", "" },
        .{ "INSERT INTO p VALUES (9)", "" },
        .{ "COMMIT", "" },
        .{ "SELECT * FROM d", "9" },
        .{ "BEGIN", "" },
        .{ "DELETE FROM p WHERE id = 9", "! 23503 d_p_id_fkey" },
        .{ "ROLLBACK", "" },
    });
}

test "keys of several columns, other types and a table that names itself" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE p (a INTEGER, b TEXT, x NUMERIC UNIQUE, PRIMARY KEY (b, a))", "" },
        .{ "CREATE TABLE c (b TEXT, a INTEGER, x INTEGER REFERENCES p (x) " ++
            "DEFERRABLE INITIALLY DEFERRED, FOREIGN KEY (a, b) REFERENCES p (a, " ++
            "b) DEFERRABLE INITIALLY DEFERRED)", "" },
        .{ "CREATE INDEX c_ab ON c (a, b)", "" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c VALUES ('x', 1, 5)", "" },
        .{ "INSERT INTO p VALUES (1, 'x', 5.0)", "" },
        .{ "COMMIT", "" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c VALUES ('x', 2, NULL)", "" },
        .{ "COMMIT", "! 23503 c_a_b_fkey" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c VALUES ('x', NULL, 6)", "" },
        .{ "COMMIT", "! 23503 c_x_fkey" },
        .{ "BEGIN", "" },
        .{ "UPDATE p SET a = 3", "" },
        .{ "COMMIT", "! 23503 c_a_b_fkey" },
        .{ "BEGIN", "" },
        .{ "UPDATE p SET a = 3, x = 7", "" },
        .{ "UPDATE c SET a = 3, x = 7", "" },
        .{ "COMMIT", "" },
        .{ "SELECT * FROM c", "x|3|7" },
        .{ "CREATE TABLE tree (id INTEGER PRIMARY KEY, up INTEGER NOT NULL " ++
            "REFERENCES tree DEFERRABLE INITIALLY DEFERRED)", "" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO tree VALUES (1, 2)", "" },
        .{ "INSERT INTO tree VALUES (2, 1)", "" },
        .{ "COMMIT", "" },
        .{ "BEGIN", "" },
        .{ "DELETE FROM tree WHERE id = 1", "" },
        .{ "DELETE FROM tree WHERE id = 2", "" },
        .{ "COMMIT", "" },
        .{ "SELECT count(*) FROM tree", "0" },
    });
}

test "how it is written" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE c (a INTEGER REFERENCES p NOT DEFERRABLE INITIALLY " ++
            "IMMEDIATE NOT NULL, b INTEGER REFERENCES p INITIALLY DEFERRED " ++
            "UNIQUE)", "" },
        .{ "CREATE TABLE d (a INTEGER REFERENCES p NOT DEFERRABLE INITIALLY " ++
            "DEFERRED)", "! 42601" },
        .{ "CREATE TABLE d (a INTEGER REFERENCES p DEFERRABLE NOT DEFERRABLE)", "! 42601" },
        .{ "CREATE TABLE d (a INTEGER REFERENCES p INITIALLY IMMEDIATE INITIALLY " ++
            "DEFERRED)", "! 42601" },
        .{ "CREATE TABLE d (a INTEGER, CHECK (a > 0) DEFERRABLE)", "! 0A000" },
        .{ "CREATE TABLE d (a INTEGER REFERENCES p INITIALLY IMMEDIATE " ++
            "DEFERRABLE, CHECK (a > 0) NOT DEFERRABLE)", "" },
        .{ "ALTER TABLE d ALTER CONSTRAINT d_a_fkey DEFERRABLE INITIALLY DEFERRED", "" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO d VALUES (4)", "" },
        .{ "INSERT INTO p VALUES (4)", "" },
        .{ "COMMIT", "" },
        .{ "ALTER TABLE d ALTER CONSTRAINT d_a_fkey NOT DEFERRABLE", "" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO d VALUES (5)", "! 23503 d_a_fkey" },
        .{ "ROLLBACK", "" },
        .{ "ALTER TABLE d ALTER CONSTRAINT d_a_check DEFERRABLE", "! 42809" },
        .{ "ALTER TABLE d ALTER CONSTRAINT nope DEFERRABLE", "! 42704" },
        .{ "ALTER TABLE d ADD CONSTRAINT again FOREIGN KEY (a) REFERENCES p (id) " ++
            "DEFERRABLE INITIALLY DEFERRED", "" },
        .{ "ALTER TABLE p ADD COLUMN x INTEGER REFERENCES d DEFERRABLE INITIALLY " ++
            "DEFERRED", "! 42704" },
    });
}

test "a table with a broken key cannot be altered" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE c (id INTEGER, p_id INTEGER REFERENCES p DEFERRABLE " ++
            "INITIALLY DEFERRED)", "" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c VALUES (1, 1)", "" },
        .{ "ALTER TABLE c ADD COLUMN x INTEGER", "! 55006" },
        .{ "ROLLBACK", "" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c VALUES (1, 1)", "" },
        .{ "ALTER TABLE p RENAME TO q", "" },
        .{ "ALTER TABLE q RENAME COLUMN id TO key", "" },
        .{ "INSERT INTO q VALUES (1)", "" },
        .{ "COMMIT", "" },
        .{ "ALTER TABLE q RENAME TO p", "" },
        .{ "BEGIN", "" },
        .{ "DELETE FROM p WHERE key = 1", "" },
        .{ "ALTER TABLE p ADD COLUMN x INTEGER", "! 55006" },
        .{ "ROLLBACK", "" },
        .{ "DELETE FROM c", "" },
        .{ "DELETE FROM p", "" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c VALUES (1, 1)", "" },
        .{ "INSERT INTO p VALUES (1)", "" },
        .{ "SET CONSTRAINTS ALL IMMEDIATE", "" },
        .{ "ALTER TABLE c ADD COLUMN x INTEGER", "" },
        .{ "SET CONSTRAINTS ALL DEFERRED", "" },
        .{ "INSERT INTO c VALUES (2, 2, 2)", "" },
        .{ "COMMIT", "! 23503 c_p_id_fkey" },
        .{ "SELECT count(*) FROM c", "0" },
    });
}

test "NOT VALID and VALIDATE CONSTRAINT" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE c (id INTEGER, p_id INTEGER)", "" },
        .{ "INSERT INTO p VALUES (1)", "" },
        .{ "INSERT INTO c VALUES (1, 1), (-2, 2)", "" },
        .{ "ALTER TABLE c ADD CONSTRAINT key FOREIGN KEY (p_id) REFERENCES p", "! 23503 key" },
        .{ "ALTER TABLE c ADD CONSTRAINT key FOREIGN KEY (p_id) REFERENCES p NOT " ++
            "VALID", "" },
        .{ "ALTER TABLE c ADD CONSTRAINT positive CHECK (id > 0) NOT VALID", "" },
        .{ "INSERT INTO c VALUES (3, 3)", "! 23503 key" },
        .{ "INSERT INTO c VALUES (-3, 1)", "! 23514 positive" },
        .{ "UPDATE c SET p_id = 3 WHERE id = -2", "! 23514 positive" },
        .{ "UPDATE c SET id = 2 WHERE id = -2", "" },
        .{ "UPDATE c SET id = -2 WHERE id = 2", "! 23514 positive" },
        .{ "DELETE FROM p WHERE id = 1", "! 23503 key" },
        .{ "ALTER TABLE c VALIDATE CONSTRAINT key", "! 23503 key" },
        .{ "ALTER TABLE c ALTER p_id TYPE NUMERIC", "! 42804" },
        .{ "ALTER TABLE c ALTER id TYPE NUMERIC", "" },
        .{ "INSERT INTO p VALUES (2)", "" },
        .{ "ALTER TABLE c VALIDATE CONSTRAINT key", "" },
        .{ "ALTER TABLE c VALIDATE CONSTRAINT key, VALIDATE CONSTRAINT positive", "" },
        .{ "ALTER TABLE c VALIDATE CONSTRAINT nope", "! 42704" },
        .{ "ALTER TABLE p VALIDATE CONSTRAINT p_pkey", "! 42809" },
        .{ "ALTER TABLE p ADD CONSTRAINT u UNIQUE (id) NOT VALID", "! 0A000" },
        .{ "SELECT * FROM c ORDER BY id", "1|1;2|2" },
        .{ "CREATE TABLE v (a INTEGER, CONSTRAINT positive CHECK (a > 0) NOT VALID)", "" },
        .{ "INSERT INTO v VALUES (0)", "! 23514 positive" },
    });
}

test "WITH and triggers" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE c (id INTEGER, p_id INTEGER REFERENCES p DEFERRABLE " ++
            "INITIALLY DEFERRED)", "" },
        .{ "WITH one AS (INSERT INTO c VALUES (1, 1)) INSERT INTO p VALUES (1)", "" },
        .{ "SELECT * FROM c", "1|1" },
        .{ "WITH one AS (DELETE FROM p) DELETE FROM c", "" },
        .{ "SELECT count(*) FROM p", "0" },
    });
}

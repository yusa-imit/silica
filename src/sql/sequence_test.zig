//! Sequences, and the columns that take their numbers from one, checked against PostgreSQL 16.

const Session = @import("answer_test.zig").Session;
const expectOutcomes = @import("constraint_name_test.zig").expectOutcomes;

test "a SERIAL column goes on behind the values that rows have" {
    var session: Session = try .init(&.{"CREATE TABLE t (id SERIAL PRIMARY KEY, a INTEGER)"});
    defer session.deinit();
    const next = "INSERT INTO t (a) VALUES (0) RETURNING id";
    try session.expect(next, "1");
    try session.run("INSERT INTO t VALUES (10, 0), (5, 0), (NULL, 0)");
    try session.expect(next, "12");
    try session.run("BEGIN");
    try session.expect(next, "13");
    try session.run("INSERT INTO t VALUES (20, 0)");
    try session.run("SAVEPOINT a");
    try session.run("INSERT INTO t VALUES (100, 0)");
    try session.expect(next, "101");
    // The row with the 100 goes, and the one with the 20 stays.
    try session.run("ROLLBACK TO a");
    try session.expect(next, "21");
    try session.run("ROLLBACK");
    try session.expect(next, "14");
    const failing = "INSERT INTO t VALUES (50, 0), (1, 0)";
    try session.expectError(error.UniqueConstraintViolation, failing);
    try session.expect(next, "15");
}
test "a sequence gives one number after the other" {
    try expectOutcomes(&.{
        .{ "CREATE SEQUENCE s", "" },
        .{ "SELECT nextval('s')", "1" },
        .{ "SELECT nextval('s')", "2" },
        .{ "SELECT currval('s'), lastval()", "2|2" },
        .{ "SELECT nextval('s') + 10, nextval('s') * 2", "13|8" },
        .{ "SELECT nextval('s') FROM generate_series(1, 3)", "5;6;7" },
        .{ "SELECT currval('s')", "7" },
        .{ "SELECT NEXTVAL('public.s'), nextval('\"s\"'), nextval('S')", "8|9|10" },
        .{ "SELECT nextval('nothing')", "! 42P01" },
        .{ "SELECT nextval('other.s')", "! 42P01" },
        .{ "CREATE SEQUENCE s", "! 42P07" },
        .{ "CREATE SEQUENCE IF NOT EXISTS s", "" },
        .{ "SELECT nextval('s')", "11" },
        .{ "CREATE TABLE t (a INTEGER)", "" },
        .{ "SELECT nextval('t')", "! 42809" },
        .{ "CREATE SEQUENCE t", "! 42P07" },
        .{ "CREATE TABLE s (a INTEGER)", "! 42P07" },
        .{ "CREATE VIEW s AS SELECT 1", "! 42P07" },
        .{ "CREATE INDEX s ON t (a)", "! 42P07" },
        .{ "CREATE SEQUENCE IF NOT EXISTS t", "" },
        .{ "DROP SEQUENCE t", "! 42809" },
        .{ "DROP TABLE s", "! 42809" },
        .{ "DROP SEQUENCE s", "" },
        .{ "SELECT nextval('s')", "! 42P01" },
        .{ "DROP SEQUENCE s", "! 42P01" },
        .{ "DROP SEQUENCE IF EXISTS s, u", "" },
        .{ "CREATE SEQUENCE a", "" },
        .{ "CREATE SEQUENCE b", "" },
        .{ "DROP SEQUENCE a, b, c", "! 42P01" },
        .{ "SELECT nextval('a')", "1" },
        .{ "DROP SEQUENCE a, b", "" },
        .{ "SELECT nextval('a')", "! 42P01" },
    });
}

test "a sequence has options" {
    try expectOutcomes(&.{
        .{ "CREATE SEQUENCE s INCREMENT BY 5 START WITH 100", "" },
        .{ "SELECT nextval('s') FROM generate_series(1, 3)", "100;105;110" },
        .{ "CREATE SEQUENCE down INCREMENT -1", "" },
        .{ "SELECT nextval('down') FROM generate_series(1, 3)", "-1;-2;-3" },
        .{ "CREATE SEQUENCE small MINVALUE 1 MAXVALUE 3", "" },
        .{ "SELECT nextval('small') FROM generate_series(1, 3)", "1;2;3" },
        .{ "SELECT nextval('small')", "! 2200H" },
        .{ "SELECT currval('small')", "3" },
        .{ "CREATE SEQUENCE circle MINVALUE 1 MAXVALUE 3 CYCLE", "" },
        .{ "SELECT nextval('circle') FROM generate_series(1, 7)", "1;2;3;1;2;3;1" },
        .{ "CREATE SEQUENCE back INCREMENT -2 MINVALUE -5 MAXVALUE 3 START 0 CYCLE", "" },
        .{ "SELECT nextval('back') FROM generate_series(1, 6)", "0;-2;-4;3;1;-1" },
        .{ "CREATE SEQUENCE floor INCREMENT -2 MINVALUE -3", "" },
        .{ "SELECT nextval('floor')", "-1" },
        .{ "SELECT nextval('floor')", "-3" },
        .{ "SELECT nextval('floor')", "! 2200H" },
        .{ "CREATE SEQUENCE bad INCREMENT 0", "! 22023" },
        .{ "CREATE SEQUENCE bad MINVALUE 5 MAXVALUE 4", "! 22023" },
        .{ "CREATE SEQUENCE bad MINVALUE 5 MAXVALUE 5", "! 22023" },
        .{ "CREATE SEQUENCE bad MINVALUE 5 START 4", "! 22023" },
        .{ "CREATE SEQUENCE bad MAXVALUE 5 START 6", "! 22023" },
        .{ "CREATE SEQUENCE bad START 1 START 2", "! 42601" },
        .{ "CREATE SEQUENCE bad CYCLE NO CYCLE", "! 42601" },
        .{ "CREATE SEQUENCE bad CACHE 0", "! 22023" },
        .{ "CREATE SEQUENCE two AS SMALLINT MAXVALUE 40000", "! 22023" },
        .{ "CREATE SEQUENCE two AS SMALLINT START 32767", "" },
        .{ "SELECT nextval('two')", "32767" },
        .{ "SELECT nextval('two')", "! 2200H" },
        .{ "CREATE SEQUENCE four AS INTEGER NO MINVALUE NO MAXVALUE CACHE 10 NO " ++
            "CYCLE START WITH 5 INCREMENT BY 2", "" },
        .{ "SELECT nextval('four')", "5" },
        .{ "CREATE SEQUENCE wrong AS TEXT", "! 22023" },
        .{ "CREATE SEQUENCE last START 9223372036854775807", "" },
        .{ "SELECT nextval('last')", "9223372036854775807" },
        .{ "SELECT nextval('last')", "! 2200H" },
        .{ "CREATE SEQUENCE first INCREMENT -1 START -9223372036854775808", "" },
        .{ "SELECT nextval('first')", "-9223372036854775808" },
        .{ "SELECT nextval('first')", "! 2200H" },
        .{ "CREATE SEQUENCE bad MAXVALUE 9223372036854775808", "! 22003" },
        .{ "CREATE SEQUENCE two_steps INCREMENT 9223372036854775807", "" },
        .{ "SELECT nextval('two_steps')", "1" },
        .{ "SELECT nextval('two_steps')", "! 2200H" },
        .{ "SELECT nextval('two_steps')", "! 2200H" },
    });
}

test "setval sets the last number" {
    try expectOutcomes(&.{
        .{ "CREATE SEQUENCE s", "" },
        .{ "SELECT setval('s', 10)", "10" },
        .{ "SELECT nextval('s')", "11" },
        .{ "SELECT setval('s', 20, false)", "20" },
        .{ "SELECT nextval('s')", "20" },
        .{ "SELECT setval('s', 30, true)", "30" },
        .{ "SELECT currval('s')", "30" },
        .{ "SELECT nextval('s')", "31" },
        .{ "SELECT setval('s', 0)", "! 22003" },
        .{ "SELECT setval('s', NULL)", "NULL" },
        .{ "SELECT nextval(NULL)", "NULL" },
        .{ "SELECT currval(NULL)", "NULL" },
        .{ "SELECT nextval('s')", "32" },
        .{ "CREATE TABLE t (id INTEGER)", "" },
        .{ "INSERT INTO t VALUES (50), (70)", "" },
        .{ "SELECT setval('s', (SELECT max(id) FROM t))", "70" },
        .{ "SELECT nextval('s')", "71" },
        .{ "SELECT setval('s', max(id)) FROM t", "70" },
        .{ "SELECT nextval('s')", "71" },
        .{ "SELECT setval('s', coalesce(max(id), 1), max(id) IS NOT NULL) FROM t " ++
            "WHERE id > 100", "1" },
        .{ "SELECT nextval('s')", "1" },
        .{ "SELECT setval('nothing', 3)", "! 42P01" },
        .{ "CREATE SEQUENCE few MINVALUE 3 MAXVALUE 6", "" },
        .{ "SELECT setval('few', 2)", "! 22003" },
        .{ "SELECT setval('few', 7)", "! 22003" },
        .{ "SELECT setval('few', 6)", "6" },
        .{ "SELECT nextval('few')", "! 2200H" },
        .{ "SELECT setval('s', 5, false), nextval('s'), nextval('s')", "5|5|6" },
    });
}

test "a number that this session has not asked for" {
    try expectOutcomes(&.{
        .{ "CREATE SEQUENCE s", "" },
        .{ "CREATE SEQUENCE u", "" },
        .{ "SELECT currval('s')", "! 55000" },
        .{ "SELECT setval('s', 5)", "5" },
        .{ "SELECT currval('s')", "5" },
        .{ "SELECT nextval('u')", "1" },
        .{ "SELECT lastval()", "1" },
        .{ "SELECT currval('nothing')", "! 42P01" },
        .{ "SELECT setval('s', 7, false)", "7" },
        .{ "SELECT currval('s')", "5" },
        .{ "DROP SEQUENCE u", "" },
        .{ "SELECT lastval()", "! 55000" },
        .{ "CREATE SEQUENCE u", "" },
        .{ "SELECT currval('u')", "! 55000" },
    });
}

test "a DEFAULT that takes a number" {
    try expectOutcomes(&.{
        .{ "CREATE SEQUENCE s", "" },
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY DEFAULT nextval('s'), a TEXT)", "" },
        .{ "INSERT INTO t (a) VALUES ('a'), ('b')", "" },
        .{ "INSERT INTO t VALUES (DEFAULT, 'c'), (10, 'd')", "" },
        .{ "INSERT INTO t (a) VALUES ('e') RETURNING id", "4" },
        .{ "INSERT INTO t (a) SELECT 'f' || n FROM generate_series(1, 2) AS n " ++
            "RETURNING *", "5|f1;6|f2" },
        .{ "SELECT * FROM t ORDER BY id", "1|a;2|b;3|c;4|e;5|f1;6|f2;10|d" },
        .{ "UPDATE t SET id = DEFAULT WHERE a = 'd' RETURNING id", "7" },
        .{ "UPDATE t SET id = nextval('s') + 100 WHERE id < 3", "" },
        .{ "SELECT * FROM t ORDER BY id", "3|c;4|e;5|f1;6|f2;7|d;108|a;109|b" },
        .{ "INSERT INTO t (id, a) VALUES (nextval('s'), 'g'), (currval('s') + " ++
            "1000, 'h')", "" },
        .{ "SELECT * FROM t WHERE a IN ('g', 'h') ORDER BY a", "10|g;1010|h" },
        .{ "CREATE TABLE u (id INTEGER DEFAULT nextval('nothing'))", "! 42P01" },
        .{ "ALTER TABLE t ADD COLUMN n INTEGER DEFAULT nextval('s')", "" },
        .{ "SELECT count(*), count(DISTINCT n) FROM t", "9|9" },
        .{ "DROP SEQUENCE s", "! 2BP01" },
        .{ "INSERT INTO t (a) VALUES ('i')", "" },
        .{ "SELECT count(*) FROM t", "10" },
    });
}

test "INSERT takes one number for each row" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id SERIAL PRIMARY KEY, a INTEGER UNIQUE)", "" },
        .{ "INSERT INTO t (a) VALUES (1), (2) RETURNING id", "1;2" },
        .{ "SELECT currval('t_id_seq'), lastval()", "2|2" },
        .{ "SELECT nextval('t_id_seq')", "3" },
        .{ "INSERT INTO t (a) VALUES (3) RETURNING id", "4" },
        .{ "SELECT pg_get_serial_sequence('t', 'id')", "public.t_id_seq" },
        .{ "SELECT pg_get_serial_sequence('t', 'a')", "NULL" },
        .{ "SELECT pg_get_serial_sequence('t', 'nothing')", "! 42703" },
        .{ "SELECT pg_get_serial_sequence('nothing', 'id')", "! 42P01" },
        .{ "SELECT pg_get_serial_sequence('public.t', 'id'), " ++
            "pg_get_serial_sequence('\"t\"', 'id')", "public.t_id_seq|public.t_id_seq" },
        .{ "SELECT setval(pg_get_serial_sequence('t', 'id'), 100)", "100" },
        .{ "INSERT INTO t (a) VALUES (4) RETURNING id", "101" },
        .{ "SELECT setval(pg_get_serial_sequence('t', 'id'), (SELECT max(id) " ++
            "FROM t))", "101" },
        .{ "INSERT INTO t (a) VALUES (5) ON CONFLICT (a) DO NOTHING RETURNING id", "102" },
        .{ "INSERT INTO t (a) VALUES (5) ON CONFLICT (a) DO NOTHING RETURNING id", "" },
        .{ "INSERT INTO t (a) VALUES (6) RETURNING id", "104" },
        .{ "INSERT INTO t (a) VALUES (6) ON CONFLICT (a) DO UPDATE SET a = 60 " ++
            "RETURNING id", "104" },
        .{ "INSERT INTO t (a) VALUES (7) RETURNING id", "106" },
        .{ "DROP SEQUENCE t_id_seq", "! 2BP01" },
        .{ "ALTER SEQUENCE t_id_seq RESTART WITH 500", "" },
        .{ "INSERT INTO t (a) VALUES (8) RETURNING id", "500" },
        .{ "ALTER SEQUENCE t_id_seq INCREMENT BY 10", "" },
        .{ "INSERT INTO t (a) VALUES (9), (10) RETURNING id", "510;520" },
        .{ "DROP TABLE t", "" },
        .{ "SELECT nextval('t_id_seq')", "! 42P01" },
        .{ "CREATE SEQUENCE t_id_seq", "" },
        .{ "CREATE TABLE t (id SERIAL, a INTEGER)", "" },
        .{ "SELECT pg_get_serial_sequence('t', 'id')", "public.t_id_seq1" },
        .{ "ALTER TABLE t RENAME COLUMN id TO nr", "" },
        .{ "ALTER TABLE t RENAME TO w", "" },
        .{ "SELECT pg_get_serial_sequence('w', 'nr')", "public.t_id_seq1" },
        .{ "INSERT INTO w (a) VALUES (1) RETURNING nr", "1" },
        .{ "ALTER TABLE w DROP COLUMN nr", "" },
        .{ "SELECT nextval('t_id_seq1')", "! 42P01" },
        .{ "CREATE TABLE \"Big Name\" (\"Id\" SERIAL)", "" },
        .{ "SELECT pg_get_serial_sequence('\"Big Name\"', 'Id')", "public.\"Big Name_Id_seq\"" },
        .{ "SELECT nextval('\"Big Name_Id_seq\"')", "1" },
        .{ "SELECT nextval('Big Name_Id_seq')", "! 42602" },
        .{ "CREATE TABLE a_table_with_a_name_of_about_40_letters_x " ++
            "(a_column_of_26_letters_or_s SERIAL)", "" },
        .{ "SELECT " ++
            "nextval('a_table_with_a_name_of_about_40_a_column_of_26_letters_or_s_seq')", "1" },
    });
}

test "a column that is GENERATED BY DEFAULT AS IDENTITY" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY " ++
            "KEY, a TEXT)", "" },
        .{ "INSERT INTO t (a) VALUES ('a'), ('b') RETURNING id", "1;2" },
        .{ "INSERT INTO t VALUES (DEFAULT, 'c') RETURNING *", "3|c" },
        .{ "INSERT INTO t VALUES (10, 'd') RETURNING *", "10|d" },
        .{ "INSERT INTO t (a) VALUES ('e') RETURNING *", "4|e" },
        .{ "INSERT INTO t VALUES (6, 'f') RETURNING *", "6|f" },
        .{ "INSERT INTO t (a) VALUES ('g') RETURNING *", "5|g" },
        .{ "INSERT INTO t (a) VALUES ('g') RETURNING *", "! 23505 t_pkey" },
        .{ "INSERT INTO t VALUES (NULL, 'h')", "! 23502 id" },
        .{ "INSERT INTO t (id, a) OVERRIDING USER VALUE VALUES (100, 'i') " ++
            "RETURNING *", "7|i" },
        .{ "INSERT INTO t (id, a) OVERRIDING SYSTEM VALUE VALUES (100, 'j') " ++
            "RETURNING *", "100|j" },
        .{ "INSERT INTO t DEFAULT VALUES RETURNING *", "8|NULL" },
        .{ "UPDATE t SET id = 200 WHERE a = 'j' RETURNING *", "200|j" },
        .{ "UPDATE t SET id = DEFAULT WHERE a = 'j' RETURNING *", "9|j" },
        .{ "SELECT pg_get_serial_sequence('t', 'id'), currval('t_id_seq')", "public.t_id_seq|9" },
        .{ "INSERT INTO t VALUES ('x')", "! 22P02" },
        .{ "SELECT count(*) FROM t", "10" },
        .{ "DROP SEQUENCE t_id_seq", "! 2BP01" },
        .{ "DROP SEQUENCE t_id_seq CASCADE", "! 2BP01" },
        .{ "CREATE TABLE u (id SERIAL, a INTEGER DEFAULT nextval('t_id_seq'))", "" },
        .{ "DROP SEQUENCE u_id_seq CASCADE", "" },
        .{ "INSERT INTO u VALUES (DEFAULT, DEFAULT) RETURNING *", "! 23502 id" },
        .{ "DROP TABLE t", "! 2BP01" },
        .{ "ALTER TABLE t DROP COLUMN id", "! 2BP01" },
    });
}

test "a column that is GENERATED ALWAYS AS IDENTITY" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER GENERATED ALWAYS AS IDENTITY, a TEXT)", "" },
        .{ "INSERT INTO t (a) VALUES ('a'), ('b') RETURNING id", "1;2" },
        .{ "INSERT INTO t VALUES (DEFAULT, 'c') RETURNING *", "3|c" },
        .{ "INSERT INTO t VALUES (10, 'd')", "! 428C9" },
        .{ "INSERT INTO t VALUES (NULL, 'd')", "! 428C9" },
        .{ "INSERT INTO t VALUES (DEFAULT, 'd'), (10, 'e')", "! 428C9" },
        .{ "INSERT INTO t (id) SELECT 5", "! 428C9" },
        .{ "INSERT INTO t (a) VALUES ('f') RETURNING *", "4|f" },
        .{ "INSERT INTO t (id, a) OVERRIDING SYSTEM VALUE VALUES (10, 'g'), " ++
            "(DEFAULT, 'h') RETURNING *", "10|g;5|h" },
        .{ "INSERT INTO t (id, a) OVERRIDING USER VALUE VALUES (10, 'i'), " ++
            "(DEFAULT, 'j') RETURNING *", "6|i;7|j" },
        .{ "INSERT INTO t (id, a) OVERRIDING USER VALUE SELECT 30, 'k' RETURNING *", "8|k" },
        .{ "INSERT INTO t OVERRIDING SYSTEM VALUE SELECT 30, 'l' RETURNING *", "30|l" },
        .{ "UPDATE t SET id = 5", "! 428C9" },
        .{ "UPDATE t SET id = id", "! 428C9" },
        .{ "UPDATE t SET id = DEFAULT WHERE a = 'l' RETURNING *", "9|l" },
        .{ "UPDATE t SET a = upper(a) WHERE id = 1 RETURNING *", "1|A" },
        .{ "INSERT INTO t (a) VALUES ('m') RETURNING *", "10|m" },
        .{ "CREATE TABLE u (id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY, " ++
            "a TEXT UNIQUE)", "" },
        .{ "INSERT INTO u (a) VALUES ('a')", "" },
        .{ "INSERT INTO u (a) VALUES ('a') ON CONFLICT (a) DO UPDATE SET id = 7", "! 428C9" },
        .{ "INSERT INTO u (a) VALUES ('a') ON CONFLICT (a) DO UPDATE SET id = " ++
            "DEFAULT RETURNING *", "3|a" },
        .{ "MERGE INTO u USING (SELECT 'a' AS a) AS s ON u.a = s.a WHEN MATCHED " ++
            "THEN UPDATE SET id = 9", "! 428C9" },
        .{ "MERGE INTO u USING (SELECT 'b' AS a) AS s ON u.a = s.a WHEN NOT " ++
            "MATCHED THEN INSERT VALUES (9, s.a)", "! 428C9" },
        .{ "MERGE INTO u USING (SELECT 'b' AS a) AS s ON u.a = s.a WHEN NOT " ++
            "MATCHED THEN INSERT (a) VALUES (s.a)", "" },
        .{ "MERGE INTO u USING (SELECT 'c' AS a) AS s ON u.a = s.a WHEN NOT " ++
            "MATCHED THEN INSERT OVERRIDING SYSTEM VALUE VALUES (99, s.a)", "" },
        .{ "MERGE INTO u USING (SELECT 'd' AS a) AS s ON u.a = s.a WHEN NOT " ++
            "MATCHED THEN INSERT (id, a) OVERRIDING USER VALUE VALUES (99, s.a)", "" },
        .{ "SELECT * FROM u ORDER BY id", "3|a;4|b;5|d;99|c" },
    });
}

test "an identity column has the options of its sequence" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER GENERATED BY DEFAULT AS IDENTITY (START " ++
            "WITH 10 INCREMENT BY 5), a TEXT)", "" },
        .{ "INSERT INTO t (a) VALUES ('a'), ('b') RETURNING id", "10;15" },
        .{ "CREATE TABLE u (id INTEGER GENERATED ALWAYS AS IDENTITY (MINVALUE 1 " ++
            "MAXVALUE 2 CYCLE))", "" },
        .{ "INSERT INTO u DEFAULT VALUES", "" },
        .{ "INSERT INTO u DEFAULT VALUES", "" },
        .{ "INSERT INTO u DEFAULT VALUES RETURNING id", "1" },
        .{ "CREATE TABLE v (id INTEGER GENERATED ALWAYS AS IDENTITY (SEQUENCE " ++
            "NAME numbers MINVALUE 0 START 1 MAXVALUE 1))", "" },
        .{ "INSERT INTO v DEFAULT VALUES RETURNING id", "1" },
        .{ "INSERT INTO v DEFAULT VALUES RETURNING id", "! 2200H" },
        .{ "SELECT pg_get_serial_sequence('v', 'id')", "public.numbers" },
        .{ "CREATE TABLE w (id TEXT GENERATED ALWAYS AS IDENTITY)", "! 22023" },
        .{ "CREATE TABLE w (id INTEGER DEFAULT 5 GENERATED ALWAYS AS IDENTITY)", "! 42601" },
        .{ "CREATE TABLE w (id INTEGER GENERATED ALWAYS AS IDENTITY DEFAULT 5)", "! 42601" },
        .{ "CREATE TABLE w (id SERIAL GENERATED ALWAYS AS IDENTITY)", "! 42601" },
        .{ "CREATE TABLE w (id INTEGER GENERATED ALWAYS AS IDENTITY GENERATED " ++
            "ALWAYS AS IDENTITY)", "! 42601" },
        .{ "CREATE TABLE w (id INTEGER GENERATED BY DEFAULT AS (1) STORED)", "! 42601" },
        .{ "CREATE TABLE w (id INTEGER GENERATED ALWAYS AS IDENTITY NOT NULL UNIQUE)", "" },
        .{ "CREATE TABLE x (id INTEGER GENERATED ALWAYS AS IDENTITY (INCREMENT 0))", "! 22023" },
        .{ "CREATE TABLE x (id INTEGER GENERATED ALWAYS AS IDENTITY (START 5 " ++
            "START 6))", "! 42601" },
        .{ "CREATE TABLE x (id INTEGER GENERATED ALWAYS AS IDENTITY, nr INTEGER " ++
            "GENERATED BY DEFAULT AS IDENTITY (START 100))", "" },
        .{ "INSERT INTO x DEFAULT VALUES RETURNING *", "1|100" },
        .{ "INSERT INTO x DEFAULT VALUES RETURNING *", "2|101" },
    });
}

test "ALTER TABLE makes and ends an identity" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER NOT NULL, a TEXT)", "" },
        .{ "INSERT INTO t VALUES (1, 'a')", "" },
        .{ "ALTER TABLE t ALTER COLUMN a ADD GENERATED ALWAYS AS IDENTITY", "! 22023" },
        .{ "ALTER TABLE t ALTER COLUMN nothing ADD GENERATED ALWAYS AS IDENTITY", "! 42703" },
        .{ "ALTER TABLE t ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY " ++
            "(START WITH 2)", "" },
        .{ "ALTER TABLE t ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY", "! 55000" },
        .{ "INSERT INTO t (a) VALUES ('b') RETURNING *", "2|b" },
        .{ "INSERT INTO t VALUES (3, 'c')", "! 428C9" },
        .{ "ALTER TABLE t ALTER COLUMN id SET GENERATED BY DEFAULT", "" },
        .{ "INSERT INTO t VALUES (3, 'c')", "" },
        .{ "ALTER TABLE t ALTER COLUMN id SET GENERATED ALWAYS SET INCREMENT BY " ++
            "10 RESTART WITH 50", "" },
        .{ "INSERT INTO t (a) VALUES ('d'), ('e') RETURNING *", "50|d;60|e" },
        .{ "ALTER TABLE t ALTER COLUMN id RESTART", "" },
        .{ "INSERT INTO t (a) VALUES ('f') RETURNING *", "2|f" },
        .{ "ALTER TABLE t ALTER COLUMN id SET DEFAULT 5", "! 42601" },
        .{ "ALTER TABLE t ALTER COLUMN id DROP DEFAULT", "! 42601" },
        .{ "ALTER TABLE t ALTER COLUMN id DROP NOT NULL", "! 42601" },
        .{ "ALTER TABLE t ALTER COLUMN a SET GENERATED ALWAYS", "! 55000" },
        .{ "ALTER TABLE t ALTER COLUMN a RESTART", "! 55000" },
        .{ "ALTER TABLE t ALTER COLUMN a DROP IDENTITY", "! 55000" },
        .{ "ALTER TABLE t ALTER COLUMN a DROP IDENTITY IF EXISTS", "" },
        .{ "ALTER TABLE t ALTER COLUMN id DROP IDENTITY", "" },
        .{ "SELECT pg_get_serial_sequence('t', 'id')", "NULL" },
        .{ "SELECT nextval('t_id_seq')", "! 42P01" },
        .{ "INSERT INTO t VALUES (3, 'g')", "" },
        .{ "INSERT INTO t (a) VALUES ('h')", "! 23502 id" },
        .{ "CREATE TABLE u (id INTEGER, a INTEGER DEFAULT 1)", "" },
        .{ "ALTER TABLE u ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY", "! 55000" },
        .{ "ALTER TABLE u ALTER COLUMN id SET NOT NULL", "" },
        .{ "ALTER TABLE u ALTER COLUMN a SET NOT NULL", "" },
        .{ "ALTER TABLE u ALTER COLUMN a ADD GENERATED ALWAYS AS IDENTITY", "! 55000" },
        .{ "INSERT INTO u VALUES (1, 1), (2, 2)", "" },
        .{ "ALTER TABLE u ADD COLUMN nr INTEGER GENERATED ALWAYS AS IDENTITY", "" },
        .{ "SELECT * FROM u ORDER BY nr", "1|1|1;2|2|2" },
        .{ "INSERT INTO u VALUES (3, 3) RETURNING *", "3|3|3" },
        .{ "ALTER TABLE u ADD COLUMN IF NOT EXISTS nr INTEGER GENERATED ALWAYS " ++
            "AS IDENTITY", "" },
        .{ "ALTER TABLE u ALTER COLUMN nr TYPE TEXT", "! 22023" },
        .{ "ALTER TABLE u DROP COLUMN nr", "" },
        .{ "SELECT nextval('u_nr_seq')", "! 42P01" },
    });
}

test "ALTER SEQUENCE changes a sequence" {
    try expectOutcomes(&.{
        .{ "CREATE SEQUENCE s", "" },
        .{ "SELECT nextval('s'), nextval('s')", "1|2" },
        .{ "ALTER SEQUENCE s INCREMENT BY 10", "" },
        .{ "SELECT nextval('s')", "12" },
        .{ "ALTER SEQUENCE s RESTART", "" },
        .{ "SELECT nextval('s'), nextval('s')", "1|11" },
        .{ "ALTER SEQUENCE s RESTART WITH 7", "" },
        .{ "SELECT nextval('s')", "7" },
        .{ "ALTER SEQUENCE s START WITH 3", "" },
        .{ "SELECT nextval('s')", "17" },
        .{ "ALTER SEQUENCE s RESTART", "" },
        .{ "SELECT nextval('s')", "3" },
        .{ "ALTER SEQUENCE s MAXVALUE 2", "! 22023" },
        .{ "ALTER SEQUENCE s MAXVALUE 20", "" },
        .{ "SELECT nextval('s')", "13" },
        .{ "SELECT nextval('s')", "! 2200H" },
        .{ "ALTER SEQUENCE s CYCLE MINVALUE 2", "" },
        .{ "SELECT nextval('s')", "2" },
        .{ "ALTER SEQUENCE s NO MAXVALUE NO CYCLE", "" },
        .{ "SELECT setval('s', 1000)", "1000" },
        .{ "SELECT nextval('s')", "1010" },
        .{ "ALTER SEQUENCE s AS SMALLINT", "" },
        .{ "SELECT setval('s', 40000)", "! 22003" },
        .{ "ALTER SEQUENCE s AS BIGINT", "" },
        .{ "SELECT setval('s', 40000)", "40000" },
        .{ "ALTER SEQUENCE s AS SMALLINT", "! 22023" },
        .{ "ALTER SEQUENCE s INCREMENT 0", "! 22023" },
        .{ "ALTER SEQUENCE s MINVALUE 50000", "! 22023" },
        .{ "ALTER SEQUENCE s RESTART 1", "! 22023" },
        .{ "ALTER SEQUENCE s RENAME TO u", "" },
        .{ "SELECT nextval('s')", "! 42P01" },
        .{ "SELECT nextval('u')", "40010" },
        .{ "SELECT currval('u')", "40010" },
        .{ "ALTER SEQUENCE s RENAME TO w", "! 42P01" },
        .{ "ALTER SEQUENCE IF EXISTS s RENAME TO w", "" },
        .{ "ALTER SEQUENCE IF EXISTS s RESTART", "" },
        .{ "ALTER SEQUENCE s RESTART", "! 42P01" },
        .{ "CREATE TABLE t (id INTEGER)", "" },
        .{ "ALTER SEQUENCE t RESTART", "! 42809" },
        .{ "ALTER SEQUENCE u RENAME TO t", "! 42P07" },
        .{ "ALTER SEQUENCE u", "! 42601" },
    });
}

test "a sequence belongs to a column" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT)", "" },
        .{ "CREATE SEQUENCE s OWNED BY t.id", "" },
        .{ "SELECT pg_get_serial_sequence('t', 'id')", "public.s" },
        .{ "ALTER TABLE t ALTER COLUMN id SET DEFAULT nextval('s')", "" },
        .{ "INSERT INTO t (a) VALUES ('a') RETURNING id", "1" },
        .{ "ALTER TABLE t RENAME TO w", "" },
        .{ "ALTER TABLE w RENAME COLUMN id TO nr", "" },
        .{ "SELECT pg_get_serial_sequence('w', 'nr')", "public.s" },
        .{ "INSERT INTO w (a) VALUES ('b') RETURNING nr", "2" },
        .{ "ALTER SEQUENCE s OWNED BY w.a", "" },
        .{ "ALTER TABLE w DROP COLUMN a", "! 2BP01" },
        .{ "SELECT nextval('s')", "3" },
        .{ "CREATE SEQUENCE s OWNED BY w.nothing", "! 42P07" },
        .{ "CREATE SEQUENCE s OWNED BY nothing.id", "! 42P07" },
        .{ "CREATE SEQUENCE z OWNED BY w", "! 42601" },
        .{ "CREATE SEQUENCE s OWNED BY w.nr", "! 42P07" },
        .{ "ALTER SEQUENCE s OWNED BY NONE", "" },
        .{ "DROP TABLE w", "" },
        .{ "SELECT nextval('s')", "4" },
        .{ "CREATE TABLE t (id INTEGER GENERATED ALWAYS AS IDENTITY)", "" },
        .{ "ALTER SEQUENCE t_id_seq OWNED BY NONE", "! 0A000" },
        .{ "ALTER SEQUENCE t_id_seq RENAME TO numbers", "" },
        .{ "SELECT pg_get_serial_sequence('t', 'id')", "public.numbers" },
        .{ "INSERT INTO t DEFAULT VALUES RETURNING id", "1" },
        .{ "SELECT nextval('numbers')", "2" },
    });
}

test "TRUNCATE begins the numbers again" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER GENERATED ALWAYS AS IDENTITY (START 5), a " ++
            "SERIAL, b INTEGER)", "" },
        .{ "INSERT INTO t (b) VALUES (1), (2) RETURNING *", "5|1|1;6|2|2" },
        .{ "TRUNCATE t", "" },
        .{ "INSERT INTO t (b) VALUES (3) RETURNING *", "7|3|3" },
        .{ "TRUNCATE t CONTINUE IDENTITY", "" },
        .{ "INSERT INTO t (b) VALUES (4) RETURNING *", "8|4|4" },
        .{ "TRUNCATE TABLE t RESTART IDENTITY", "" },
        .{ "INSERT INTO t (b) VALUES (5) RETURNING *", "5|1|5" },
        .{ "CREATE SEQUENCE s OWNED BY t.b", "" },
        .{ "SELECT nextval('s'), nextval('s')", "1|2" },
        .{ "CREATE SEQUENCE u", "" },
        .{ "SELECT nextval('u')", "1" },
        .{ "TRUNCATE t, t RESTART IDENTITY", "" },
        .{ "SELECT nextval('s'), nextval('u')", "1|2" },
    });
}

test "a query takes its numbers in the order of its rows" {
    try expectOutcomes(&.{
        .{ "CREATE SEQUENCE s", "" },
        .{ "CREATE TABLE t (a INTEGER)", "" },
        .{ "INSERT INTO t VALUES (3), (1), (2)", "" },
        .{ "SELECT a, nextval('s') FROM t ORDER BY a", "1|1;2|2;3|3" },
        .{ "SELECT a, nextval('s') FROM t ORDER BY a DESC LIMIT 2", "3|4;2|5" },
        .{ "SELECT nextval('s')", "6" },
        .{ "SELECT nextval('s') AS n FROM t WHERE a > 1 ORDER BY n", "7;8" },
        .{ "SELECT a FROM t WHERE nextval('s') > 11 ORDER BY a", "" },
        .{ "SELECT nextval('s')", "12" },
        .{ "WITH w AS (SELECT a, nextval('s') AS n FROM t WHERE a = 1) SELECT " ++
            "x.n = y.n FROM w x, w y", "t" },
        .{ "SELECT nextval('s')", "14" },
        .{ "SELECT CASE WHEN a > 100 THEN nextval('s') END FROM t", "NULL;NULL;NULL" },
        .{ "SELECT nextval('s')", "15" },
        .{ "SELECT n, n FROM (SELECT nextval('s') AS n) AS x", "16|16" },
        .{ "SELECT nextval('s')", "17" },
    });
}

test "a number stays taken when the rest is taken back" {
    try expectOutcomes(&.{
        .{ "CREATE SEQUENCE s", "" },
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY DEFAULT nextval('s'), a " ++
            "INTEGER CHECK (a > 0))", "" },
        .{ "INSERT INTO t (a) VALUES (0)", "! 23514 t_a_check" },
        .{ "INSERT INTO t (a) VALUES (1), (2), (0)", "! 23514 t_a_check" },
        .{ "INSERT INTO t (a) VALUES (1) RETURNING id", "5" },
        .{ "SELECT 1 / (nextval('s') * 0)", "! 22012" },
        .{ "SELECT nextval('s')", "7" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO t (a) VALUES (2) RETURNING id", "8" },
        .{ "SELECT nextval('s')", "9" },
        .{ "ROLLBACK", "" },
        .{ "SELECT nextval('s'), currval('s')", "10|10" },
        .{ "SELECT count(*) FROM t", "1" },
        .{ "BEGIN", "" },
        .{ "SELECT nextval('s')", "11" },
        .{ "SAVEPOINT a", "" },
        .{ "SELECT nextval('s')", "12" },
        .{ "INSERT INTO t (a) VALUES (3) RETURNING id", "13" },
        .{ "ROLLBACK TO a", "" },
        .{ "SELECT nextval('s')", "14" },
        .{ "COMMIT", "" },
        .{ "SELECT nextval('s')", "15" },
        .{ "BEGIN", "" },
        .{ "SELECT setval('s', 100)", "100" },
        .{ "ROLLBACK", "" },
        .{ "SELECT nextval('s')", "101" },
        .{ "BEGIN", "" },
        .{ "ALTER SEQUENCE s RESTART WITH 7", "" },
        .{ "SELECT nextval('s')", "7" },
        .{ "ROLLBACK", "" },
        .{ "SELECT nextval('s')", "102" },
        .{ "BEGIN", "" },
        .{ "CREATE SEQUENCE u", "" },
        .{ "SELECT nextval('u')", "1" },
        .{ "ROLLBACK", "" },
        .{ "SELECT nextval('u')", "! 42P01" },
        .{ "CREATE SEQUENCE u", "" },
        .{ "SELECT currval('u')", "! 55000" },
        .{ "SELECT nextval('u')", "1" },
        .{ "BEGIN", "" },
        .{ "DROP SEQUENCE u", "" },
        .{ "ROLLBACK", "" },
        .{ "SELECT nextval('u')", "2" },
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE c (id INTEGER GENERATED ALWAYS AS IDENTITY, p INTEGER " ++
            "REFERENCES p DEFERRABLE INITIALLY DEFERRED)", "" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO c (p) VALUES (1), (2)", "" },
        .{ "COMMIT", "! 23503 c_p_fkey" },
        .{ "INSERT INTO c (p) VALUES (NULL) RETURNING id", "3" },
        .{ "BEGIN", "" },
        .{ "TRUNCATE c RESTART IDENTITY", "" },
        .{ "INSERT INTO c (p) VALUES (NULL) RETURNING id", "1" },
        .{ "ROLLBACK", "" },
        .{ "INSERT INTO c (p) VALUES (NULL) RETURNING id", "4" },
    });
}

test "views and functions take numbers too" {
    try expectOutcomes(&.{
        .{ "CREATE SEQUENCE s", "" },
        .{ "CREATE VIEW v AS SELECT nextval('s') AS n", "" },
        .{ "SELECT n FROM v", "1" },
        .{ "SELECT n, n FROM v", "2|2" },
        .{ "SELECT nextval('s')", "3" },
        .{ "CREATE TABLE t (id INTEGER, a INTEGER)", "" },
        .{ "INSERT INTO t VALUES (1, 1), (2, 2)", "" },
        .{ "CREATE VIEW w AS SELECT id, nextval('s') AS n FROM t", "" },
        .{ "SELECT * FROM w ORDER BY id", "1|4;2|5" },
        .{ "SELECT count(*) FROM w", "2" },
        .{ "SELECT currval('s')", "7" },
        .{ "CREATE FUNCTION f() RETURNS BIGINT LANGUAGE sql AS 'SELECT " ++
            "nextval(''s'')'", "" },
        .{ "SELECT f()", "8" },
        .{ "SELECT f() FROM t", "9;10" },
        .{ "INSERT INTO t VALUES (f(), 9) RETURNING id", "11" },
        .{ "CREATE TABLE u (id INTEGER DEFAULT f(), a INTEGER)", "" },
        .{ "INSERT INTO u (a) VALUES (1), (2) RETURNING id", "12;13" },
        .{ "BEGIN", "" },
        .{ "SELECT n FROM v", "14" },
        .{ "COMMIT", "" },
        .{ "SELECT n FROM v", "15" },
        .{ "BEGIN READ ONLY", "" },
        .{ "SELECT 1", "1" },
        .{ "ROLLBACK", "" },
    });
}

test "a function that calls one that takes a number" {
    try expectOutcomes(&.{
        .{ "CREATE SEQUENCE s", "" },
        .{ "CREATE FUNCTION f() RETURNS BIGINT LANGUAGE sql AS 'SELECT " ++
            "nextval(''s'')'", "" },
        .{ "CREATE FUNCTION g() RETURNS BIGINT LANGUAGE sql AS 'SELECT 10 * f()'", "" },
        .{ "CREATE FUNCTION \"H\"(a BIGINT) RETURNS BIGINT LANGUAGE sql AS 'SELECT " ++
            "a + abs(g())'", "" },
        .{ "SELECT f(), g()", "1|20" },
        .{ "SELECT \"H\"(1)", "31" },
        .{ "CREATE VIEW v AS SELECT \"H\"(2) AS n", "" },
        .{ "SELECT * FROM v", "42" },
        .{ "SELECT currval('s')", "4" },
    });
}

test "the name of a sequence as regclass" {
    try expectOutcomes(&.{
        .{ "CREATE SEQUENCE s", "" },
        .{ "SELECT nextval('s'::regclass), nextval(CAST('public.s' AS " ++
            "regclass)), nextval('s'::pg_catalog.regclass)", "1|2|3" },
        .{ "SELECT pg_catalog.setval('public.s', 10, true), " ++
            "pg_catalog.currval('s'::regclass)", "10|10" },
        .{ "SELECT setval('public.s'::regclass, 20)", "20" },
        .{ "CREATE TABLE t (id INTEGER DEFAULT nextval('public.s'::regclass) NOT " ++
            "NULL, a INTEGER)", "" },
        .{ "INSERT INTO t (a) VALUES (1) RETURNING id", "21" },
        .{ "ALTER SEQUENCE s RENAME TO \"New\"", "" },
        .{ "INSERT INTO t (a) VALUES (1) RETURNING id", "22" },
        .{ "SELECT nextval('\"New\"'::regclass), nextval('\"New\"'::text)", "23|24" },
        .{ "DROP SEQUENCE \"New\"", "! 2BP01" },
        .{ "ALTER TABLE t ALTER COLUMN id DROP DEFAULT", "" },
        .{ "DROP SEQUENCE \"New\"", "" },
    });
}

test "a sequence that a transaction has altered" {
    try expectOutcomes(&.{
        .{ "CREATE SEQUENCE s", "" },
        .{ "BEGIN", "" },
        .{ "SELECT nextval('s'), nextval('s')", "1|2" },
        .{ "ALTER SEQUENCE s RESTART WITH 50", "" },
        .{ "SELECT nextval('s')", "50" },
        .{ "ROLLBACK", "" },
        .{ "SELECT nextval('s')", "3" },
        .{ "BEGIN", "" },
        .{ "SELECT nextval('s')", "4" },
        .{ "SAVEPOINT a", "" },
        .{ "ALTER SEQUENCE s RESTART WITH 50", "" },
        .{ "SELECT nextval('s')", "50" },
        .{ "SAVEPOINT b", "" },
        .{ "SELECT nextval('s')", "51" },
        .{ "ROLLBACK TO b", "" },
        .{ "SELECT nextval('s')", "52" },
        .{ "RELEASE b", "" },
        .{ "SAVEPOINT b", "" },
        .{ "SELECT nextval('s')", "53" },
        .{ "ROLLBACK TO b", "" },
        .{ "SELECT nextval('s')", "54" },
        .{ "ROLLBACK TO a", "" },
        .{ "SELECT nextval('s')", "5" },
        .{ "COMMIT", "" },
        .{ "SELECT nextval('s')", "6" },
        .{ "BEGIN", "" },
        .{ "SAVEPOINT a", "" },
        .{ "ALTER SEQUENCE s INCREMENT 10", "" },
        .{ "SELECT nextval('s')", "16" },
        .{ "RELEASE a", "" },
        .{ "SAVEPOINT a", "" },
        .{ "ROLLBACK TO a", "" },
        .{ "SELECT nextval('s')", "26" },
        .{ "ROLLBACK", "" },
        .{ "SELECT nextval('s')", "7" },
        .{ "CREATE TABLE t (id INTEGER GENERATED ALWAYS AS IDENTITY, a INTEGER " ++
            "UNIQUE)", "" },
        .{ "INSERT INTO t (a) VALUES (1), (2) ON CONFLICT DO NOTHING RETURNING id", "1;2" },
        .{ "INSERT INTO t (a) VALUES (1), (3), (2) ON CONFLICT DO NOTHING " ++
            "RETURNING id", "4" },
        .{ "INSERT INTO t (a) VALUES (1), (4) ON CONFLICT (a) DO UPDATE SET a = " ++
            "9 RETURNING id", "1;7" },
        .{ "BEGIN", "" },
        .{ "INSERT INTO t (a) VALUES (5) RETURNING id", "8" },
        .{ "TRUNCATE t RESTART IDENTITY", "" },
        .{ "INSERT INTO t (a) VALUES (5) RETURNING id", "1" },
        .{ "ROLLBACK", "" },
        .{ "INSERT INTO t (a) VALUES (6) RETURNING id", "9" },
    });
}

test "a text names another sequence when the path or the schema has changed" {
    var session: Session = try .init(&.{
        "CREATE SEQUENCE s START 100",
        "CREATE SCHEMA app",
        "SET search_path = app, public",
    });
    defer session.deinit();
    const next = "SELECT nextval('s'), nextval('s')";
    try session.expect(next, "100|101");
    try session.run("CREATE SEQUENCE app.s START 500");
    try session.expect(next, "500|501");
    try session.run("SET search_path = public");
    try session.expect(next, "102|103");
    try session.run("SET search_path = app, public");
    try session.expect(next, "502|503");
    try session.run("BEGIN");
    try session.run("DROP SEQUENCE app.s");
    try session.expect(next, "104|105");
    try session.run("ROLLBACK");
    try session.expect(next, "504|505");
    try session.run("ALTER SEQUENCE app.s RENAME TO r");
    try session.expect(next, "106|107");
    try session.run("CREATE TABLE app.s (a INTEGER)");
    try session.expectError(error.InvalidArgument, next);
}

test "a text names another sequence for another user" {
    var session: Session = try .init(&.{
        "CREATE SEQUENCE s START 100",
        "CREATE ROLE kim",
        "CREATE SCHEMA kim AUTHORIZATION kim",
        "CREATE SEQUENCE kim.s START 900",
        "ALTER SEQUENCE kim.s OWNER TO kim",
        "SET search_path = \"$user\", public",
    });
    defer session.deinit();
    try session.expect("SELECT nextval('s')", "100");
    try session.run("SET ROLE kim");
    try session.expect("SELECT nextval('s')", "900");
    try session.run("RESET ROLE");
    try session.expect("SELECT nextval('s')", "101");
}

test "the sequence of an identity column stays with it under new names" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER GENERATED ALWAYS AS IDENTITY, b INTEGER)", "" },
        .{ "CREATE SEQUENCE own OWNED BY t.b", "" },
        .{ "ALTER TABLE t RENAME COLUMN id TO nr", "" },
        .{ "ALTER TABLE t RENAME TO u", "" },
        .{ "ALTER SEQUENCE t_id_seq RENAME TO numbers", "" },
        .{ "ALTER SEQUENCE numbers OWNED BY NONE", "! 0A000" },
        .{ "ALTER SEQUENCE own OWNED BY u.nr", "" },
        .{ "ALTER SEQUENCE own OWNED BY NONE", "" },
    });
}

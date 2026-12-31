//! ALTER TABLE with several actions and with new types, checked against PostgreSQL 16.

const std = @import("std");

const expectOutcomes = @import("constraint_name_test.zig").expectOutcomes;
const Session = @import("answer_test.zig").Session;

test "FORCE and NO FORCE leave row level security as it is" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, owner TEXT)",
        "INSERT INTO t VALUES (1, 'me'), (2, 'you')",
        "CREATE POLICY mine ON t USING (owner = 'me')",
    });
    defer session.deinit();
    try session.run("ALTER TABLE t FORCE ROW LEVEL SECURITY");
    try session.expect("SELECT id FROM t ORDER BY id", "1;2");
    try session.run("ALTER TABLE t ENABLE ROW LEVEL SECURITY");
    try session.expect("SELECT id FROM t ORDER BY id", "1");
    try session.run("ALTER TABLE t NO FORCE ROW LEVEL SECURITY");
    try session.expect("SELECT id FROM t ORDER BY id", "1");
    try session.run("ALTER TABLE t DISABLE ROW LEVEL SECURITY");
    try session.expect("SELECT id FROM t ORDER BY id", "1;2");
}

test "a trigger or a policy keeps the type of a column that it needs" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (a INTEGER, b INTEGER, c INTEGER, d INTEGER)",
        "CREATE TABLE log (x TEXT)",
        "CREATE TRIGGER one AFTER UPDATE OF a ON t FOR EACH ROW WHEN (NEW.b > 0) " ++
            "AS 'INSERT INTO log VALUES (NEW.c)'",
        "CREATE POLICY mine ON t USING (d > 0)",
        "INSERT INTO t VALUES (1, 1, 1, 1)",
    });
    defer session.deinit();
    for ([_][]const u8{ "a", "b", "d" }) |column| {
        var buffer: [64]u8 = undefined;
        const format = "ALTER TABLE t ALTER {s} TYPE NUMERIC";
        const failure = try session.failureOf(try std.fmt.bufPrint(&buffer, format, .{column}));
        try std.testing.expectEqualStrings("0A000", failure.sqlstate);
    }
    try session.run("ALTER TABLE t ALTER c TYPE NUMERIC USING c + 0.5");
    try session.run("UPDATE t SET a = 2");
    try session.expect("SELECT x FROM log", "1.5");
}

test "a new type of a column that has statistics, and rows from before a column was there" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT)",
        "INSERT INTO t SELECT n, n::TEXT FROM generate_series(1, 200) AS n",
        "ANALYZE t",
        "ALTER TABLE t ADD COLUMN late INTEGER",
        "ALTER TABLE t ALTER a TYPE INTEGER USING a::INTEGER",
    });
    defer session.deinit();
    try session.expect("SELECT count(*) FROM t WHERE a > 100", "100");
    try session.expect("SELECT count(*), count(late) FROM t WHERE late IS NULL", "200|0");
    try session.run("ALTER TABLE t ALTER late TYPE TEXT, ALTER late SET DEFAULT 'x'");
    try session.expect("SELECT count(*), count(late) FROM t", "200|0");
    try session.run("ANALYZE t");
    try session.expect("SELECT count(*) FROM t WHERE a > 100 AND late IS NULL", "100");
}

test "a VIRTUAL column is computed as a STORED one" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (a INTEGER, b INTEGER GENERATED ALWAYS AS (a * 2) VIRTUAL, " ++
            "c INTEGER GENERATED ALWAYS AS (a + 1))",
        "INSERT INTO t VALUES (1), (2)",
        "ALTER TABLE t ADD d TEXT GENERATED ALWAYS AS (a::text || '!') VIRTUAL NOT NULL",
        "UPDATE t SET a = 5 WHERE b = 4",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM t ORDER BY a", "1|2|2|1!;5|10|6|5!");
}

test "what an error about a new type suggests" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (a TEXT, b INTEGER GENERATED ALWAYS AS (length(a)) STORED)",
    });
    defer session.deinit();
    const typed = try session.failureOf("ALTER TABLE t ALTER b TYPE DATE");
    try std.testing.expectEqualStrings("You might need to specify \"USING b::date\".", typed.hint);
    const read = try session.failureOf("ALTER TABLE t ALTER a TYPE VARCHAR(5)");
    try std.testing.expectEqualStrings(
        "Column \"a\" is used by generated column \"b\".",
        read.detail,
    );
    try std.testing.expectEqualStrings("", read.hint);
}

test "several actions in one statement" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (a INTEGER, b TEXT, c INTEGER)", "" },
        .{ "INSERT INTO t VALUES (1, 'x', 10), (2, 'y', 20)", "" },
        .{ "ALTER TABLE t ADD COLUMN d INTEGER DEFAULT 5, ADD e TEXT, DROP " ++
            "COLUMN c, ALTER COLUMN b SET NOT NULL, ALTER a SET DEFAULT 9", "" },
        .{ "INSERT INTO t (b) VALUES ('z')", "" },
        .{ "SELECT * FROM t ORDER BY a", "1|x|5|NULL;2|y|5|NULL;9|z|5|NULL" },
        .{ "INSERT INTO t (a) VALUES (3)", "! 23502 b" },
        .{ "ALTER TABLE t ADD CONSTRAINT d_is_set CHECK (f > 0), ADD COLUMN f " ++
            "INTEGER DEFAULT 1, ADD PRIMARY KEY (g), ADD COLUMN g INTEGER " ++
            "GENERATED ALWAYS AS (a * 2) STORED", "" },
        .{ "SELECT a, f, g FROM t ORDER BY a", "1|1|2;2|1|4;9|1|18" },
        .{ "INSERT INTO t (a, b) VALUES (2, 'q')", "! 23505 t_pkey" },
        .{ "UPDATE t SET f = 0", "! 23514 d_is_set" },
        .{ "ALTER TABLE t ADD COLUMN h INTEGER, ADD COLUMN h INTEGER", "! 42701" },
        .{ "SELECT h FROM t", "! 42703" },
        .{ "ALTER TABLE t ADD COLUMN h INTEGER, DROP COLUMN nope", "! 42703" },
        .{ "SELECT h FROM t", "! 42703" },
        .{ "ALTER TABLE t ADD COLUMN h INTEGER NOT NULL, DROP COLUMN d", "! 23502 h" },
        .{ "SELECT d FROM t ORDER BY a", "5;5;5" },
        .{ "ALTER TABLE t DROP COLUMN d, ADD COLUMN d TEXT DEFAULT 'new'", "" },
        .{ "SELECT a, d FROM t ORDER BY a", "1|new;2|new;9|new" },
        .{ "ALTER TABLE t DROP CONSTRAINT d_is_set, ADD CONSTRAINT d_is_set " ++
            "CHECK (f >= 0)", "" },
        .{ "UPDATE t SET f = 0 WHERE a = 1", "" },
        .{ "UPDATE t SET f = -1 WHERE a = 1", "! 23514 d_is_set" },
        .{ "ALTER TABLE t DROP COLUMN d, RENAME COLUMN a TO z", "! 42601" },
        .{ "ALTER TABLE t RENAME a TO z", "" },
        .{ "SELECT z FROM t ORDER BY z", "1;2;9" },
        .{ "ALTER TABLE t DROP COLUMN IF EXISTS nope, DROP CONSTRAINT IF EXISTS " ++
            "nope, ADD COLUMN IF NOT EXISTS z INTEGER, ADD COLUMN IF NOT EXISTS y " ++
            "INTEGER DEFAULT 3", "" },
        .{ "SELECT z, y FROM t ORDER BY z", "1|3;2|3;9|3" },
        .{ "ALTER TABLE IF EXISTS nope ADD COLUMN x INTEGER, DROP COLUMN y", "" },
        .{ "ALTER TABLE nope ADD COLUMN x INTEGER", "! 42P01" },
        .{ "ALTER TABLE ONLY t ADD COLUMN w INTEGER", "" },
        .{ "ALTER TABLE t ALTER COLUMN w SET DEFAULT 1, ALTER COLUMN w SET DEFAULT 2", "" },
        .{ "INSERT INTO t (z, b) VALUES (50, 'k') RETURNING w", "2" },
        .{ "ALTER TABLE t ALTER COLUMN w DROP DEFAULT, ALTER COLUMN w SET DEFAULT 4", "" },
        .{ "INSERT INTO t (z, b) VALUES (51, 'k') RETURNING w", "4" },
        .{ "ALTER TABLE t ALTER COLUMN w SET DEFAULT 5, ALTER COLUMN w DROP DEFAULT", "" },
        .{ "INSERT INTO t (z, b) VALUES (52, 'k') RETURNING w", "5" },
    });
}

test "the values of a column with a new type" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b TEXT, c " ++
            "NUMERIC(6, 2), d REAL, e TIMESTAMP, f BOOLEAN)", "" },
        .{ "INSERT INTO t VALUES (1, 10, '7', 1.25, 2.5, '2024-03-25 14:30:00', " ++
            "true), (2, NULL, '8', 2.75, 3.5, '2024-03-26 01:00:00', false), (3, " ++
            "30, NULL, NULL, NULL, NULL, NULL)", "" },
        .{ "ALTER TABLE t ALTER COLUMN a TYPE TEXT", "" },
        .{ "SELECT id, a, a || '!' FROM t ORDER BY id", "1|10|10!;2|NULL|NULL;3|30|30!" },
        .{ "ALTER TABLE t ALTER COLUMN a TYPE INTEGER", "! 42804" },
        .{ "ALTER TABLE t ALTER COLUMN a TYPE INTEGER USING a::INTEGER", "" },
        .{ "SELECT id, a + 1 FROM t ORDER BY id", "1|11;2|NULL;3|31" },
        .{ "ALTER TABLE t ALTER COLUMN a SET DATA TYPE NUMERIC(10, 3)", "" },
        .{ "SELECT a FROM t ORDER BY id", "10.000;NULL;30.000" },
        .{ "ALTER TABLE t ALTER c TYPE INTEGER, ALTER d TYPE INTEGER", "" },
        .{ "SELECT c, d FROM t ORDER BY id", "1|2;3|4;NULL|NULL" },
        .{ "ALTER TABLE t ALTER c TYPE NUMERIC(3, 1), ALTER d TYPE NUMERIC", "" },
        .{ "SELECT c, d FROM t ORDER BY id", "1.0|2;3.0|4;NULL|NULL" },
        .{ "ALTER TABLE t ALTER c TYPE REAL", "" },
        .{ "SELECT c / 2 FROM t ORDER BY id", "0.5;1.5;NULL" },
        .{ "ALTER TABLE t ALTER e TYPE DATE", "" },
        .{ "SELECT e FROM t ORDER BY id", "2024-03-25;2024-03-26;NULL" },
        .{ "ALTER TABLE t ALTER e TYPE TIMESTAMP", "" },
        .{ "SELECT e FROM t ORDER BY id", "2024-03-25 00:00:00;2024-03-26 00:00:00;NULL" },
        .{ "ALTER TABLE t ALTER e TYPE TIME", "" },
        .{ "SELECT e FROM t ORDER BY id", "00:00:00;00:00:00;NULL" },
        .{ "ALTER TABLE t ALTER e TYPE INTERVAL", "" },
        .{ "SELECT e FROM t ORDER BY id", "00:00:00;00:00:00;NULL" },
        .{ "ALTER TABLE t ALTER e TYPE INTEGER", "! 42804" },
        .{ "ALTER TABLE t ALTER f TYPE INTEGER", "! 42804" },
        .{ "ALTER TABLE t ALTER f TYPE INTEGER USING CASE WHEN f THEN 1 ELSE 0 END", "" },
        .{ "SELECT f FROM t ORDER BY id", "1;0;0" },
        .{ "ALTER TABLE t ALTER f TYPE BOOLEAN USING f = 1", "" },
        .{ "SELECT f FROM t ORDER BY id", "t;f;f" },
        .{ "ALTER TABLE t ALTER b TYPE INTEGER USING id * 100", "" },
        .{ "SELECT b FROM t ORDER BY id", "100;200;300" },
        .{ "ALTER TABLE t ALTER b TYPE VARCHAR(2)", "! 22001" },
        .{ "ALTER TABLE t ALTER b TYPE VARCHAR(3)", "" },
        .{ "SELECT b || '' FROM t ORDER BY id", "100;200;300" },
        .{ "ALTER TABLE t ALTER b TYPE VARCHAR(2) USING substr(b, 1, 2)", "" },
        .{ "SELECT b FROM t ORDER BY id", "10;20;30" },
        .{ "INSERT INTO t (id, b) VALUES (4, '123')", "! 22001" },
        .{ "ALTER TABLE t ALTER b TYPE TEXT", "" },
        .{ "INSERT INTO t (id, b) VALUES (4, '123')", "" },
        .{ "ALTER TABLE t ALTER b TYPE INTEGER USING 'x'", "! 22P02" },
        .{ "ALTER TABLE t ALTER b TYPE INTEGER USING '12'", "" },
        .{ "SELECT b FROM t ORDER BY id", "12;12;12;12" },
        .{ "ALTER TABLE t ALTER b TYPE INTEGER USING NULL", "" },
        .{ "SELECT b FROM t ORDER BY id", "NULL;NULL;NULL;NULL" },
        .{ "ALTER TABLE t ALTER a TYPE NUMERIC(3, 2)", "! 22003" },
        .{ "SELECT a FROM t ORDER BY id", "10.000;NULL;30.000;NULL" },
    });
}

test "USING reads the row as it was" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (a INTEGER, b TEXT, c INTEGER)", "" },
        .{ "INSERT INTO t VALUES (1, '2', 3), (4, '5', 6)", "" },
        .{ "ALTER TABLE t ALTER a TYPE TEXT USING b, ALTER b TYPE INTEGER USING a", "" },
        .{ "SELECT * FROM t ORDER BY b", "2|1|3;5|4|6" },
        .{ "ALTER TABLE t DROP COLUMN c, ALTER a TYPE INTEGER USING c", "" },
        .{ "ALTER TABLE t ALTER a TYPE INTEGER USING c + b, ALTER c TYPE TEXT, " ++
            "ADD COLUMN d INTEGER DEFAULT 7", "! 42703" },
        .{ "SELECT * FROM t ORDER BY b", "3|1;6|4" },
        .{ "ALTER TABLE t ALTER a TYPE TEXT, ALTER a TYPE REAL", "! 0A000" },
        .{ "ALTER TABLE t ALTER nope TYPE TEXT", "! 42703" },
        .{ "ALTER TABLE t ALTER a TYPE TEXT USING nope", "! 42703" },
        .{ "ALTER TABLE t ALTER a TYPE TEXT USING (SELECT 1)", "! 0A000" },
        .{ "ALTER TABLE t ALTER a TYPE TEXT USING max(a)", "! 42803" },
        .{ "ALTER TABLE t ALTER a TYPE TEXT USING t.a + t.b", "" },
        .{ "SELECT a || '' FROM t ORDER BY b", "4;10" },
        .{ "ALTER TABLE t ALTER a TYPE nope", "! 42704" },
        .{ "SELECT a || '' FROM t ORDER BY b", "4;10" },
        .{ "ALTER TABLE t ALTER a TYPE BOOLEAN USING b", "! 42804" },
        .{ "ALTER TABLE t ALTER a TYPE INTEGER USING 10 / (b - 1)", "! 22012" },
        .{ "SELECT a || '' FROM t ORDER BY b", "4;10" },
    });
}

test "a new type and the rules of the column" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER NOT NULL DEFAULT 3 " ++
            "CHECK (n > 0), u TEXT UNIQUE DEFAULT '7', CONSTRAINT small CHECK (n " ++
            "< 100 AND id > 0))", "" },
        .{ "INSERT INTO t (id, u) VALUES (1, '1'), (2, '01')", "" },
        .{ "ALTER TABLE t ALTER n TYPE NUMERIC(5, 1)", "" },
        .{ "INSERT INTO t (id) VALUES (3) RETURNING *", "3|3.0|7" },
        .{ "INSERT INTO t (id, n) VALUES (4, 0)", "! 23514 t_n_check" },
        .{ "INSERT INTO t (id, n) VALUES (4, 100)", "! 23514 small" },
        .{ "ALTER TABLE t ALTER n TYPE TEXT", "! 42883" },
        .{ "ALTER TABLE t ALTER u TYPE INTEGER USING u::INTEGER", "! 42804" },
        .{ "ALTER TABLE t ALTER u DROP DEFAULT, ALTER u TYPE INTEGER USING " ++
            "u::INTEGER", "! 23505 t_u_key" },
        .{ "DELETE FROM t WHERE id = 2", "" },
        .{ "ALTER TABLE t ALTER u DROP DEFAULT, ALTER u TYPE INTEGER USING " ++
            "u::INTEGER", "" },
        .{ "INSERT INTO t (id, u) VALUES (5, 1)", "! 23505 t_u_key" },
        .{ "INSERT INTO t (id, u) VALUES (5, 5)", "" },
        .{ "SELECT id FROM t WHERE u = 5", "5" },
        .{ "ALTER TABLE t ALTER n TYPE INTEGER USING NULL", "! 23502 n" },
        .{ "ALTER TABLE t ALTER n TYPE INTEGER USING -n", "! 23514 t_n_check" },
        .{ "ALTER TABLE t ALTER id TYPE NUMERIC", "" },
        .{ "INSERT INTO t (id) VALUES (1.0)", "! 23505 t_pkey" },
        .{ "INSERT INTO t (id) VALUES (1.5)", "" },
        .{ "SELECT id FROM t ORDER BY id", "1;1.5;3;5" },
        .{ "ALTER TABLE t ALTER id TYPE INTEGER", "" },
        .{ "ALTER TABLE t ALTER id TYPE INTEGER USING trunc(id * 2)", "" },
        .{ "SELECT id FROM t ORDER BY id", "2;4;6;10" },
    });
}

test "defaults that go with the new type" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER, a INTEGER DEFAULT 1, b TEXT DEFAULT 'x', " ++
            "c REAL DEFAULT 1.5, d TEXT DEFAULT upper('q'), e NUMERIC DEFAULT " ++
            "2.5, f TIMESTAMP DEFAULT '2024-01-02 03:04:05')", "" },
        .{ "ALTER TABLE t ALTER a TYPE TEXT, ALTER b TYPE VARCHAR(5), ALTER c " ++
            "TYPE INTEGER, ALTER d TYPE VARCHAR(3), ALTER e TYPE INTEGER, ALTER f " ++
            "TYPE DATE", "" },
        .{ "INSERT INTO t (id) VALUES (1) RETURNING *", "1|1|x|2|Q|3|2024-01-02" },
        .{ "ALTER TABLE t ALTER b TYPE INTEGER USING 1", "! 42804" },
        .{ "ALTER TABLE t ALTER b DROP DEFAULT, ALTER b TYPE INTEGER USING 1, " ++
            "ALTER b SET DEFAULT 4", "" },
        .{ "INSERT INTO t (id) VALUES (2) RETURNING *", "2|1|4|2|Q|3|2024-01-02" },
        .{ "ALTER TABLE t ALTER a SET DEFAULT 'ab', ALTER a TYPE VARCHAR(2) " ++
            "USING 'z'", "" },
        .{ "INSERT INTO t (id) VALUES (3) RETURNING a", "ab" },
    });
}

test "indexes on a column with a new type" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT, b INTEGER, c INTEGER)", "" },
        .{ "CREATE INDEX t_a ON t (a)", "" },
        .{ "CREATE UNIQUE INDEX t_b ON t (b, a)", "" },
        .{ "INSERT INTO t VALUES (1, '9', 1, 1), (2, '10', 1, 2), (3, '11', 2, 3)", "" },
        .{ "ALTER TABLE t ALTER a TYPE INTEGER USING a::INTEGER", "" },
        .{ "SELECT id FROM t WHERE a > 9 ORDER BY a", "2;3" },
        .{ "SELECT id FROM t WHERE a = 10", "2" },
        .{ "SELECT id FROM t WHERE b = 1 AND a = 9", "1" },
        .{ "INSERT INTO t VALUES (4, 9, 1, 4)", "! 23505 t_b" },
        .{ "ALTER TABLE t ALTER a TYPE INTEGER USING 5", "! 23505 t_b" },
        .{ "SELECT id FROM t WHERE a = 5", "" },
        .{ "ALTER TABLE t ALTER a TYPE INTEGER USING a + 1, ADD CONSTRAINT one " ++
            "UNIQUE (b, a)", "" },
        .{ "SELECT id FROM t WHERE a = 10", "1" },
        .{ "ALTER TABLE t ADD COLUMN v INTEGER UNIQUE DEFAULT 4", "! 23505 t_v_key" },
        .{ "SELECT v FROM t", "! 42703" },
    });
}

test "foreign keys on a column with a new type" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY, code TEXT UNIQUE)", "" },
        .{ "CREATE TABLE c (id INTEGER PRIMARY KEY, p_id INTEGER REFERENCES p, " ++
            "code TEXT REFERENCES p (code))", "" },
        .{ "INSERT INTO p VALUES (1, 'a'), (2, 'b')", "" },
        .{ "INSERT INTO c VALUES (1, 1, 'a'), (2, 2, 'b')", "" },
        .{ "ALTER TABLE p ALTER id TYPE TEXT", "! 42804" },
        .{ "ALTER TABLE c ALTER p_id TYPE TEXT", "! 42804" },
        .{ "ALTER TABLE c ALTER p_id TYPE INTEGER USING p_id + 1", "! 23503 c_p_id_fkey" },
        .{ "ALTER TABLE c ALTER p_id TYPE INTEGER USING 3 - p_id", "" },
        .{ "SELECT * FROM c ORDER BY id", "1|2|a;2|1|b" },
        .{ "ALTER TABLE p ALTER id TYPE INTEGER USING id + 1", "! 23503 c_p_id_fkey" },
        .{ "ALTER TABLE p ALTER id TYPE INTEGER USING 3 - id", "" },
        .{ "SELECT * FROM p ORDER BY id", "1|b;2|a" },
        .{ "UPDATE c SET code = 'b'", "" },
        .{ "DELETE FROM p WHERE code = 'a'", "! 23503 c_p_id_fkey" },
        .{ "ALTER TABLE p ALTER code TYPE VARCHAR(5)", "" },
        .{ "ALTER TABLE c ALTER code TYPE VARCHAR(1)", "" },
        .{ "INSERT INTO c VALUES (3, 1, 'c')", "! 23503 c_code_fkey" },
        .{ "INSERT INTO c VALUES (3, 1, 'a')", "" },
        .{ "ALTER TABLE p ALTER id TYPE NUMERIC", "" },
        .{ "ALTER TABLE c ALTER p_id TYPE NUMERIC", "" },
        .{ "UPDATE c SET code = 'b'", "" },
        .{ "DELETE FROM p WHERE code = 'a'", "! 23503 c_p_id_fkey" },
    });
}

test "generated columns and a new type" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (a INTEGER, b INTEGER GENERATED ALWAYS AS (a + 1) " ++
            "STORED, c INTEGER)", "" },
        .{ "INSERT INTO t (a) VALUES (1), (2)", "" },
        .{ "ALTER TABLE t ALTER a TYPE NUMERIC", "! 0A000" },
        .{ "ALTER TABLE t ALTER b TYPE TEXT", "" },
        .{ "INSERT INTO t (a) VALUES (9)", "" },
        .{ "SELECT b || '' FROM t ORDER BY a", "2;3;10" },
        .{ "ALTER TABLE t ALTER b TYPE TEXT USING 'x'", "! 42611" },
        .{ "ALTER TABLE t ALTER c TYPE TEXT", "" },
        .{ "SELECT * FROM t ORDER BY a", "1|2|NULL;2|3|NULL;9|10|NULL" },
    });
}

test "json, arrays and texts" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER, a TEXT, b JSON, c TEXT[], d TEXT)", "" },
        .{ "INSERT INTO t VALUES (1, '{\"k\":  1}', '{\"k\":  1, \"k\": 2}', " ++
            "ARRAY['1', '2'], '3,4')", "" },
        .{ "ALTER TABLE t ALTER a TYPE JSONB", "! 42804" },
        .{ "ALTER TABLE t ALTER a TYPE JSONB USING a::JSONB, ALTER b TYPE JSONB", "" },
        .{ "SELECT a, b, a->'k' FROM t", "{\"k\": 1}|{\"k\": 2}|1" },
        .{ "ALTER TABLE t ALTER a TYPE TEXT, ALTER b TYPE JSON", "" },
        .{ "SELECT a, b FROM t", "{\"k\": 1}|{\"k\": 2}" },
        .{ "ALTER TABLE t ALTER c TYPE INTEGER[] USING c::INTEGER[]", "" },
        .{ "SELECT c, c[1] + 1 FROM t", "{1,2}|2" },
        .{ "ALTER TABLE t ALTER c TYPE TEXT[]", "" },
        .{ "SELECT c[1] || 'x' FROM t", "1x" },
        .{ "ALTER TABLE t ALTER c TYPE INTEGER[]", "! 42804" },
        .{ "ALTER TABLE t ALTER d TYPE TEXT[] USING string_to_array(d, ',')", "" },
        .{ "SELECT d[2] FROM t", "4" },
        .{ "ALTER TABLE t ALTER d TYPE TEXT", "" },
        .{ "SELECT d FROM t", "{3,4}" },
    });
}

test "ONLY, IF EXISTS and mistakes" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (a INTEGER, c INTEGER)", "" },
        .{ "ALTER TABLE t ALTER COLUMN a TYPE", "! 42601" },
        .{ "ALTER TABLE t ALTER COLUMN a", "! 42601" },
        .{ "ALTER TABLE t ADD COLUMN b INTEGER,", "! 42601" },
        .{ "ALTER TABLE t", "! 42601" },
        .{ "ALTER TABLE t RENAME TO u, ADD COLUMN b INTEGER", "! 42601" },
        .{ "ALTER TABLE t ADD COLUMN b INTEGER, RENAME TO u", "! 42601" },
        .{ "ALTER TABLE t DROP COLUMN a CASCADE, ADD COLUMN b INTEGER", "" },
        .{ "SELECT * FROM t", "" },
        .{ "ALTER TABLE IF EXISTS t RENAME TO u", "" },
        .{ "ALTER TABLE IF EXISTS t RENAME TO u", "" },
        .{ "ALTER TABLE IF EXISTS t RENAME COLUMN c TO d", "" },
        .{ "SELECT b, d FROM u", "! 42703" },
    });
}

test "a column that goes, and one that takes its values" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (a INTEGER, b TEXT, c INTEGER GENERATED ALWAYS AS (a " ++
            "+ 1) STORED, d INTEGER)", "" },
        .{ "INSERT INTO t (a, b, d) VALUES (1, '2', 3)", "" },
        .{ "ALTER TABLE t DROP COLUMN c, ALTER a TYPE TEXT", "" },
        .{ "ALTER TABLE t DROP COLUMN b, ALTER d TYPE INTEGER USING b::INTEGER, " ++
            "ALTER a TYPE INTEGER USING d", "" },
        .{ "SELECT * FROM t", "3|2" },
        .{ "ALTER TABLE t DROP COLUMN d, ALTER d TYPE TEXT", "! 42703" },
        .{ "ALTER TABLE t ALTER a TYPE INTEGER USING row_number() OVER ()", "! 42P20" },
    });
}

test "row level security" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (a INTEGER, owner TEXT)", "" },
        .{ "INSERT INTO t VALUES (1, 'x')", "" },
        .{ "ALTER TABLE t ENABLE ROW LEVEL SECURITY, FORCE ROW LEVEL SECURITY, " ++
            "ADD COLUMN b INTEGER DEFAULT 2", "" },
        .{ "ALTER TABLE t NO FORCE ROW LEVEL SECURITY, DISABLE ROW LEVEL SECURITY", "" },
        .{ "SELECT * FROM t", "1|x|2" },
    });
}

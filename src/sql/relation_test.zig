//! DROP, TRUNCATE, ALTER INDEX, OWNER TO, COMMENT ON and LIKE, checked against PostgreSQL 16.

const std = @import("std");

const expectOutcomes = @import("constraint_name_test.zig").expectOutcomes;
const Session = @import("answer_test.zig").Session;

test "DROP TABLE takes several tables, and does not leave a foreign key behind" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE a (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE b (id INTEGER REFERENCES a)", "" },
        .{ "CREATE TABLE c (id INTEGER)", "" },
        .{ "DROP TABLE a", "! 2BP01" },
        .{ "DROP TABLE a, c", "! 2BP01" },
        .{ "SELECT count(*) FROM c", "0" },
        .{ "DROP TABLE a, nope", "! 42P01" },
        .{ "DROP TABLE IF EXISTS nope, c", "" },
        .{ "SELECT count(*) FROM c", "! 42P01" },
        .{ "DROP TABLE a, b", "" },
        .{ "SELECT count(*) FROM a", "! 42P01" },
        .{ "CREATE TABLE a (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE b (id INTEGER REFERENCES a)", "" },
        .{ "DROP TABLE b, b", "" },
        .{ "DROP TABLE b", "! 42P01" },
        .{ "CREATE TABLE b (id INTEGER REFERENCES a)", "" },
        .{ "INSERT INTO b VALUES (77)", "! 23503 b_id_fkey" },
        .{ "DROP TABLE a CASCADE", "" },
        .{ "INSERT INTO b VALUES (77)", "" },
        .{ "SELECT * FROM b", "77" },
        .{ "CREATE TABLE a (id INTEGER PRIMARY KEY)", "" },
        .{ "INSERT INTO b VALUES (78)", "" },
        .{ "DROP TABLE a RESTRICT", "" },
        .{ "DROP TABLE public.b", "" },
        .{ "DROP TABLE IF EXISTS b", "" },
        .{ "DROP TABLE b CASCADE", "! 42P01" },
    });
}

test "tables that name each other" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE a (id INTEGER PRIMARY KEY, b_id INTEGER, a_id INTEGER " ++
            "REFERENCES a)", "" },
        .{ "CREATE TABLE b (id INTEGER PRIMARY KEY, a_id INTEGER REFERENCES a)", "" },
        .{ "ALTER TABLE a ADD FOREIGN KEY (b_id) REFERENCES b", "" },
        .{ "CREATE TABLE c (id INTEGER PRIMARY KEY, b_id INTEGER REFERENCES b)", "" },
        .{ "DROP TABLE a, b", "! 2BP01" },
        .{ "DROP TABLE a, b CASCADE", "" },
        .{ "INSERT INTO c VALUES (1, 1)", "" },
        .{ "CREATE TABLE a (id INTEGER PRIMARY KEY, a_id INTEGER REFERENCES a)", "" },
        .{ "INSERT INTO a VALUES (1, 2)", "! 23503 a_a_id_fkey" },
        .{ "DROP TABLE a", "" },
    });
}

test "DROP VIEW and the views on a table" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER, a TEXT)", "" },
        .{ "CREATE VIEW v AS SELECT id FROM t", "" },
        .{ "CREATE VIEW w AS SELECT * FROM v WHERE id IN (SELECT id FROM t)", "" },
        .{ "DROP TABLE t", "! 2BP01" },
        .{ "DROP VIEW v", "! 2BP01" },
        .{ "DROP VIEW v, w", "" },
        .{ "DROP TABLE t", "" },
        .{ "CREATE TABLE t (id INTEGER, a TEXT)", "" },
        .{ "CREATE VIEW v AS SELECT id FROM t", "" },
        .{ "CREATE VIEW w AS SELECT * FROM v", "" },
        .{ "CREATE VIEW x AS WITH t AS (SELECT 1 AS n) SELECT * FROM t", "" },
        .{ "CREATE VIEW y AS WITH t AS (SELECT * FROM t) SELECT * FROM t", "" },
        .{ "CREATE VIEW z AS SELECT 1 AS n UNION SELECT count(*) FROM public.t", "" },
        .{ "DROP VIEW v CASCADE", "" },
        .{ "SELECT * FROM w", "! 42P01" },
        .{ "SELECT * FROM y", "" },
        .{ "DROP TABLE t CASCADE", "" },
        .{ "SELECT * FROM y", "! 42P01" },
        .{ "SELECT * FROM z", "! 42P01" },
        .{ "SELECT * FROM x", "1" },
        .{ "DROP VIEW IF EXISTS v, x CASCADE", "" },
        .{ "SELECT * FROM x", "! 42P01" },
        .{ "DROP VIEW nope", "! 42P01" },
        .{ "DROP VIEW IF EXISTS nope", "" },
    });
}

test "DROP needs the right kind" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE VIEW v AS SELECT 1 AS n", "" },
        .{ "CREATE INDEX i ON t (id)", "" },
        .{ "CREATE SEQUENCE s", "" },
        .{ "DROP TABLE v", "! 42809" },
        .{ "DROP TABLE IF EXISTS v", "! 42809" },
        .{ "DROP TABLE i", "! 42809" },
        .{ "DROP TABLE s", "! 42809" },
        .{ "DROP VIEW t", "! 42809" },
        .{ "DROP VIEW IF EXISTS t", "! 42809" },
        .{ "DROP VIEW i", "! 42809" },
        .{ "DROP VIEW s", "! 42809" },
        .{ "DROP INDEX t", "! 42809" },
        .{ "DROP INDEX v", "! 42809" },
        .{ "DROP INDEX s", "! 42809" },
        .{ "DROP SEQUENCE t", "! 42809" },
        .{ "DROP TABLE t, v", "! 42809" },
        .{ "SELECT count(*) FROM t", "0" },
    });
}

test "DROP INDEX" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b INTEGER)", "" },
        .{ "CREATE INDEX i ON t (a)", "" },
        .{ "CREATE INDEX j ON t (b)", "" },
        .{ "CREATE UNIQUE INDEX k ON t (a, b)", "" },
        .{ "CREATE TABLE u (a INTEGER, b INTEGER, FOREIGN KEY (a, b) REFERENCES " ++
            "t (a, b))", "" },
        .{ "DROP INDEX t_pkey", "! 2BP01" },
        .{ "DROP INDEX k", "! 2BP01" },
        .{ "DROP INDEX i, nope", "! 42704" },
        .{ "DROP INDEX i, j", "" },
        .{ "DROP INDEX i", "! 42704" },
        .{ "DROP INDEX IF EXISTS i", "" },
        .{ "DROP INDEX k CASCADE", "" },
        .{ "INSERT INTO u VALUES (9, 9)", "" },
        .{ "CREATE INDEX i ON t (a)", "" },
        .{ "DROP INDEX CONCURRENTLY i", "" },
        .{ "DROP INDEX CONCURRENTLY IF EXISTS i", "" },
    });
}

test "a column that foreign keys name" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER UNIQUE, up INTEGER " ++
            "REFERENCES a (n))", "" },
        .{ "CREATE TABLE b (n INTEGER REFERENCES a (n))", "" },
        .{ "ALTER TABLE a DROP COLUMN n", "! 2BP01" },
        .{ "ALTER TABLE a DROP COLUMN n CASCADE", "" },
        .{ "INSERT INTO b VALUES (5)", "" },
        .{ "INSERT INTO a VALUES (1, 5)", "" },
        .{ "SELECT * FROM a", "1|5" },
    });
}

test "TRUNCATE ... CASCADE" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE a (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE b (id INTEGER PRIMARY KEY, a_id INTEGER REFERENCES a)", "" },
        .{ "CREATE TABLE c (id INTEGER GENERATED BY DEFAULT AS IDENTITY, b_id " ++
            "INTEGER REFERENCES b)", "" },
        .{ "INSERT INTO a VALUES (1), (2)", "" },
        .{ "INSERT INTO b VALUES (1, 1)", "" },
        .{ "INSERT INTO c (b_id) VALUES (1), (1)", "" },
        .{ "TRUNCATE a", "! 0A000" },
        .{ "TRUNCATE a RESTRICT", "! 0A000" },
        .{ "TRUNCATE a, b", "! 0A000" },
        .{ "TRUNCATE a, b, c", "" },
        .{ "SELECT (SELECT count(*) FROM a), (SELECT count(*) FROM b), (SELECT " ++
            "count(*) FROM c)", "0|0|0" },
        .{ "INSERT INTO a VALUES (1), (2)", "" },
        .{ "INSERT INTO b VALUES (1, 1)", "" },
        .{ "INSERT INTO c (b_id) VALUES (1) RETURNING id", "3" },
        .{ "TRUNCATE TABLE a RESTART IDENTITY CASCADE", "" },
        .{ "SELECT (SELECT count(*) FROM a), (SELECT count(*) FROM b), (SELECT " ++
            "count(*) FROM c)", "0|0|0" },
        .{ "INSERT INTO c (b_id) VALUES (NULL) RETURNING id", "1" },
        .{ "TRUNCATE ONLY c", "" },
        .{ "TRUNCATE c, c", "" },
        .{ "SELECT count(*) FROM c", "0" },
    });
}

test "ALTER INDEX" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER UNIQUE, b INTEGER)", "" },
        .{ "CREATE INDEX i ON t (b)", "" },
        .{ "ALTER INDEX i RENAME TO j", "" },
        .{ "DROP INDEX i", "! 42704" },
        .{ "ALTER INDEX j RENAME TO t", "! 42P07" },
        .{ "ALTER INDEX j RENAME TO j", "! 42P07" },
        .{ "ALTER INDEX j RENAME TO t_pkey", "! 42P07" },
        .{ "ALTER INDEX public.j RENAME TO \"Big Name\"", "" },
        .{ "DROP INDEX \"Big Name\"", "" },
        .{ "ALTER INDEX nope RENAME TO n", "! 42P01" },
        .{ "ALTER INDEX IF EXISTS nope RENAME TO n", "" },
        .{ "ALTER INDEX t_a_key RENAME TO only_one", "" },
        .{ "INSERT INTO t VALUES (1, 1, 1), (2, 1, 1)", "! 23505 only_one" },
        .{ "ALTER TABLE t DROP CONSTRAINT only_one", "" },
        .{ "INSERT INTO t VALUES (1, 1, 1), (2, 1, 1)", "" },
        .{ "ALTER INDEX t_pkey RENAME TO key_of_t", "" },
        .{ "INSERT INTO t VALUES (1, 1, 1)", "! 23505 key_of_t" },
    });
}

test "OWNER TO changes nothing" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE VIEW v AS SELECT id FROM t", "" },
        .{ "CREATE SEQUENCE s", "" },
        .{ "CREATE TYPE mood AS ENUM ('sad', 'ok')", "" },
        .{ "CREATE DOMAIN positive AS INTEGER CHECK (VALUE > 0)", "" },
        .{ "ALTER TABLE t OWNER TO CURRENT_USER", "" },
        .{ "ALTER TABLE public.t OWNER TO CURRENT_USER", "" },
        .{ "ALTER TABLE ONLY t OWNER TO CURRENT_USER", "" },
        .{ "ALTER VIEW v OWNER TO CURRENT_USER", "" },
        .{ "ALTER TABLE v OWNER TO CURRENT_USER", "" },
        .{ "ALTER SEQUENCE s OWNER TO CURRENT_USER", "" },
        .{ "ALTER TABLE s OWNER TO CURRENT_USER", "" },
        .{ "ALTER TYPE mood OWNER TO CURRENT_USER", "" },
        .{ "ALTER TYPE public.mood OWNER TO SESSION_USER", "" },
        .{ "ALTER DOMAIN positive OWNER TO CURRENT_USER", "" },
        .{ "ALTER SCHEMA public OWNER TO CURRENT_USER", "" },
        .{ "ALTER TABLE nope OWNER TO CURRENT_USER", "! 42P01" },
        .{ "ALTER TABLE IF EXISTS nope OWNER TO CURRENT_USER", "" },
        .{ "ALTER VIEW nope OWNER TO CURRENT_USER", "! 42P01" },
        .{ "ALTER VIEW IF EXISTS nope OWNER TO CURRENT_USER", "" },
        .{ "ALTER VIEW t OWNER TO CURRENT_USER", "! 42809" },
        .{ "ALTER SEQUENCE nope OWNER TO CURRENT_USER", "! 42P01" },
        .{ "ALTER SEQUENCE t OWNER TO CURRENT_USER", "! 42809" },
        .{ "ALTER TYPE nope OWNER TO CURRENT_USER", "! 42704" },
        .{ "ALTER DOMAIN nope OWNER TO CURRENT_USER", "! 42704" },
        .{ "ALTER SCHEMA nope OWNER TO CURRENT_USER", "! 3F000" },
        .{ "ALTER TABLE t OWNER TO CURRENT_USER, ADD COLUMN a INTEGER", "" },
        .{ "SELECT * FROM t", "" },
    });
}

test "ONLY" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER, a INTEGER)", "" },
        .{ "INSERT INTO t VALUES (1, 1), (2, 2), (3, 3)", "" },
        .{ "UPDATE ONLY t SET a = 9 WHERE id = 1", "" },
        .{ "UPDATE ONLY public.t AS x SET a = 8 WHERE x.id = 2", "" },
        .{ "DELETE FROM ONLY t WHERE id = 3", "" },
        .{ "SELECT * FROM ONLY t ORDER BY id", "1|9;2|8" },
        .{ "SELECT x.a FROM ONLY t AS x JOIN ONLY t AS y ON x.id = y.id ORDER BY 1", "8;9" },
        .{ "SELECT count(*) FROM ONLY (t)", "2" },
        .{ "SELECT count(*) FROM (SELECT * FROM ONLY t) AS x", "2" },
        .{ "UPDATE ONLY (t) SET a = 7", "" },
        .{ "DELETE FROM ONLY (t)", "" },
        .{ "SELECT count(*) FROM t", "0" },
        .{ "CREATE INDEX i ON ONLY t (a)", "" },
    });
}

test "COMMENT ON" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY, \"Two words\" INTEGER)", "" },
        .{ "CREATE VIEW v AS SELECT id FROM t", "" },
        .{ "CREATE INDEX i ON t (id)", "" },
        .{ "CREATE SEQUENCE s", "" },
        .{ "COMMENT ON TABLE t IS 'It''s a table'", "" },
        .{ "COMMENT ON TABLE public.t IS 'again'", "" },
        .{ "COMMENT ON COLUMN t.id IS 'number'", "" },
        .{ "COMMENT ON COLUMN public.t.\"Two words\" IS 'words'", "" },
        .{ "COMMENT ON VIEW v IS 'a view'", "" },
        .{ "COMMENT ON INDEX i IS 'an index'", "" },
        .{ "COMMENT ON INDEX t_pkey IS 'the key'", "" },
        .{ "COMMENT ON SEQUENCE s IS 'numbers'", "" },
        .{ "COMMENT ON SCHEMA public IS 'standard public schema'", "" },
        .{ "COMMENT ON TABLE t IS NULL", "" },
        .{ "COMMENT ON TABLE nope IS 'x'", "! 42P01" },
        .{ "COMMENT ON COLUMN t.nope IS 'x'", "! 42703" },
        .{ "COMMENT ON COLUMN nope.id IS 'x'", "! 42P01" },
        .{ "COMMENT ON TABLE v IS 'x'", "! 42809" },
        .{ "COMMENT ON VIEW t IS 'x'", "! 42809" },
        .{ "COMMENT ON INDEX t IS 'x'", "! 42809" },
        .{ "COMMENT ON SEQUENCE t IS 'x'", "! 42809" },
        .{ "COMMENT ON TABLE t IS 5", "! 42601" },
        .{ "SELECT 1 AS comment", "1" },
        .{ "CREATE TABLE comment (comment INTEGER)", "" },
    });
}

test "CREATE INDEX without a name" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER, a INTEGER, b INTEGER)", "" },
        .{ "CREATE INDEX ON t (a)", "" },
        .{ "CREATE INDEX ON t (a)", "" },
        .{ "CREATE UNIQUE INDEX ON t (a, b)", "" },
        .{ "CREATE INDEX ON t (a) INCLUDE (b)", "" },
        .{ "DROP INDEX t_a_idx, t_a_idx1, t_a_b_idx, t_a_b_idx1", "" },
        .{ "CREATE INDEX IF NOT EXISTS ON t (a)", "! 42601" },
    });
}

test "LIKE" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE a (id SERIAL PRIMARY KEY, n INTEGER NOT NULL DEFAULT 5 " ++
            "CHECK (n > 0), m VARCHAR(3) UNIQUE, twice INTEGER GENERATED ALWAYS " ++
            "AS (n * 2) STORED, CONSTRAINT small CHECK (n < 100))", "" },
        .{ "CREATE INDEX ON a (n) INCLUDE (m)", "" },
        .{ "CREATE TABLE b (LIKE a)", "" },
        .{ "INSERT INTO b VALUES (NULL, 1, 'x', 1)", "! 23502 id" },
        .{ "INSERT INTO b VALUES (1, NULL, 'x', 1)", "! 23502 n" },
        .{ "INSERT INTO b VALUES (1, -1, 'x', 7), (1, 1000, 'x', NULL)", "" },
        .{ "INSERT INTO b (id, n, m) VALUES (1, 1, 'long')", "! 22001" },
        .{ "SELECT * FROM b ORDER BY n", "1|-1|x|7;1|1000|x|NULL" },
        .{ "INSERT INTO b (id) VALUES (1)", "! 23502 n" },
        .{ "CREATE TABLE c (LIKE a INCLUDING ALL)", "" },
        .{ "INSERT INTO c DEFAULT VALUES RETURNING *", "1|5|NULL|10" },
        .{ "INSERT INTO a DEFAULT VALUES RETURNING *", "2|5|NULL|10" },
        .{ "INSERT INTO c (m) VALUES ('x') RETURNING *", "3|5|x|10" },
        .{ "INSERT INTO c (m) VALUES ('x')", "! 23505 c_m_key" },
        .{ "INSERT INTO c (id) VALUES (1)", "! 23505 c_pkey" },
        .{ "INSERT INTO c (n) VALUES (0)", "! 23514 a_n_check" },
        .{ "INSERT INTO c (n) VALUES (100)", "! 23514 small" },
        .{ "ALTER TABLE c DROP CONSTRAINT a_n_check", "" },
        .{ "ALTER TABLE c DROP CONSTRAINT small", "" },
        .{ "ALTER TABLE c DROP CONSTRAINT c_pkey", "" },
        .{ "ALTER TABLE c DROP CONSTRAINT c_m_key", "" },
        .{ "DROP INDEX c_n_m_idx", "" },
        .{ "DROP TABLE a", "! 2BP01" },
        .{ "DROP TABLE a CASCADE", "" },
        .{ "INSERT INTO c (n) VALUES (7)", "! 23502 id" },
        .{ "INSERT INTO c VALUES (70, 7)", "" },
    });
}

test "LIKE among other columns" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER DEFAULT 5)", "" },
        .{ "CREATE TABLE b (first TEXT, LIKE a INCLUDING DEFAULTS, last TEXT " ++
            "DEFAULT 'z', PRIMARY KEY (id, n))", "" },
        .{ "INSERT INTO b (id) VALUES (1) RETURNING *", "NULL|1|5|z" },
        .{ "INSERT INTO b (id) VALUES (1)", "! 23505 b_pkey" },
        .{ "CREATE TABLE c (LIKE a, id INTEGER)", "! 42701" },
        .{ "CREATE TABLE c (LIKE a, LIKE a)", "! 42701" },
        .{ "CREATE TABLE c (LIKE nope)", "! 42P01" },
        .{ "CREATE TABLE c (LIKE a INCLUDING nope)", "! 42601" },
        .{ "CREATE TABLE c (LIKE a INCLUDING ALL EXCLUDING DEFAULTS)", "" },
        .{ "INSERT INTO c (id) VALUES (1) RETURNING *", "1|NULL" },
        .{ "INSERT INTO c (id) VALUES (1)", "! 23505 c_pkey" },
        .{ "CREATE TABLE IF NOT EXISTS c (LIKE nope)", "" },
        .{ "CREATE TABLE d (LIKE a INCLUDING ALL EXCLUDING INDEXES INCLUDING " ++
            "STORAGE EXCLUDING STATISTICS)", "" },
        .{ "INSERT INTO d (id) VALUES (1), (1) RETURNING *", "1|5;1|5" },
        .{ "CREATE VIEW v AS SELECT id AS x, n + 1.5 AS y, 'a' AS z FROM a", "" },
        .{ "CREATE TABLE e (LIKE v)", "" },
        .{ "INSERT INTO e VALUES (1, 2.5, 'text')", "" },
        .{ "SELECT * FROM e", "1|2.5|text" },
        .{ "CREATE SEQUENCE s", "" },
        .{ "CREATE TABLE f (LIKE s)", "! 42809" },
    });
}

test "LIKE with an identity column" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE a (id INTEGER GENERATED ALWAYS AS IDENTITY (START WITH " ++
            "10 INCREMENT BY 5), n INTEGER)", "" },
        .{ "INSERT INTO a (n) VALUES (1), (2)", "" },
        .{ "CREATE TABLE b (LIKE a)", "" },
        .{ "INSERT INTO b (n) VALUES (1)", "! 23502 id" },
        .{ "INSERT INTO b VALUES (1, 1)", "" },
        .{ "CREATE TABLE c (LIKE a INCLUDING IDENTITY)", "" },
        .{ "INSERT INTO c (n) VALUES (1), (2) RETURNING id", "10;15" },
        .{ "INSERT INTO c VALUES (1, 1)", "! 428C9" },
        .{ "SELECT pg_get_serial_sequence('c', 'id')", "public.c_id_seq" },
        .{ "DROP TABLE a", "" },
        .{ "INSERT INTO c (n) VALUES (3) RETURNING id", "20" },
    });
}

test "a table with the name of a word" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE \"only\" (id INTEGER, a INTEGER)", "" },
        .{ "CREATE INDEX i ON \"only\" (a)", "" },
        .{ "INSERT INTO \"only\" VALUES (1, 2)", "" },
        .{ "SELECT \"only\".a FROM \"only\"", "2" },
        .{ "SELECT o.a FROM ONLY \"only\" AS o", "2" },
        .{ "UPDATE \"only\" SET a = 3", "" },
        .{ "SELECT * FROM public.\"only\"", "1|3" },
        .{ "DROP TABLE \"only\"", "" },
    });
}

test "a comment goes with what it is about" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b INTEGER)",
        "CREATE INDEX i ON t (a)",
        "CREATE VIEW v AS SELECT id FROM t",
        "CREATE SEQUENCE s",
        "COMMENT ON TABLE t IS 'the table'",
        "COMMENT ON COLUMN t.a IS 'a column'",
        "COMMENT ON COLUMN t.b IS 'another column'",
        "COMMENT ON INDEX i IS 'an index'",
        "COMMENT ON INDEX t_pkey IS 'the key'",
        "COMMENT ON VIEW v IS 'a view'",
        "COMMENT ON SEQUENCE s IS 'numbers'",
    });
    defer session.deinit();
    try expectComment(&session, "t", "", "the table");
    for ([_][]const u8{
        "CREATE TABLE copy (LIKE t INCLUDING INDEXES INCLUDING COMMENTS)",
        "ALTER TABLE t RENAME COLUMN a TO renamed",
        "ALTER TABLE t RENAME TO u",
        "ALTER INDEX i RENAME TO j",
        "ALTER INDEX t_pkey RENAME TO u_pkey",
        "ALTER SEQUENCE s RENAME TO r",
        "CREATE OR REPLACE VIEW v AS SELECT 1 AS id",
    }) |statement| try session.run(statement);
    try expectComment(&session, "u", "", "the table");
    try expectComment(&session, "u", "renamed", "a column");
    try expectComment(&session, "u", "b", "another column");
    try expectComment(&session, "j", "", "an index");
    try expectComment(&session, "u_pkey", "", "the key");
    try expectComment(&session, "v", "", "a view");
    try expectComment(&session, "r", "", "numbers");
    try expectComment(&session, "copy", "", null);
    try expectComment(&session, "copy", "a", "a column");
    try expectComment(&session, "copy_a_idx", "", "an index");
    for ([_][]const u8{ "i", "t_pkey", "s" }) |name| try expectComment(&session, name, "", null);
    // An index is found in any letters.
    try session.run("CREATE INDEX \"Big\" ON u (renamed)");
    try session.run("COMMENT ON INDEX big IS 'big'");
    try expectComment(&session, "Big", "", "big");
    try session.run("ALTER INDEX big RENAME TO small");
    try expectComment(&session, "small", "", "big");
    try session.run("ALTER TABLE u DROP COLUMN b");
    try session.run("COMMENT ON TABLE u IS ''");
    try session.run("DROP INDEX j");
    try session.run("DROP VIEW v");
    try session.run("DROP SEQUENCE r");
    try session.run("DROP TABLE copy");
    try expectComment(&session, "u", "renamed", "a column");
    try session.run("DROP TABLE u");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const left = try session.db.catalog.listEntries(arena.allocator(), .comment);
    try std.testing.expectEqual(0, left.len);
}

fn expectComment(
    session: *Session,
    name: []const u8,
    column: []const u8,
    wanted: ?[]const u8,
) !void {
    const gpa = std.testing.allocator;
    const comment = try session.db.catalog.getComment(gpa, name, column);
    defer if (comment) |text| gpa.free(text);
    if (wanted) |text| {
        try std.testing.expectEqualStrings(text, comment orelse "no comment");
    } else {
        try std.testing.expectEqual(null, comment);
    }
}

test "a view takes its triggers with it" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER)",
        "CREATE VIEW v AS SELECT id FROM t",
    });
    defer session.deinit();
    // Only older versions made one for a view.
    try session.db.beginWriting();
    try session.db.catalog.createTrigger(&.{
        .name = "instead",
        .table_name = "v",
        .timing = .instead_of,
        .events = .initOne(.insert),
        .action = .{ .statements = "SELECT 1" },
    });
    try session.db.commitTransaction();
    try session.expectError(error.ViewNotUpdatable, "INSERT INTO v VALUES (1)");
    try session.run("DROP VIEW v");
    try session.run("CREATE VIEW v AS SELECT id FROM t");
    try session.run("INSERT INTO v VALUES (1)");
    try session.expect("SELECT id FROM t", "1");
}

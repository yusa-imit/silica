//! The names of constraints, and the statements that use them, checked against PostgreSQL 16.

const std = @import("std");

const Session = @import("answer_test.zig").Session;

/// A statement and what comes of it: its rows, or `!` and the SQLSTATE of its error, with the name
/// of the constraint or of the column that the error is about.
const Step = struct { []const u8, []const u8 };

pub fn expectOutcomes(steps: []const Step) !void {
    var session: Session = try .init(&.{});
    defer session.deinit();
    var failed: usize = 0;
    for (steps) |step| {
        const sql, const wanted = step;
        if (wanted.len == 0 or wanted[0] != '!') {
            const has_rows = std.mem.startsWith(u8, sql, "SELECT") or
                std.mem.find(u8, sql, " RETURNING ") != null;
            const done = if (has_rows) session.expect(sql, wanted) else session.run(sql);
            done catch |err| {
                std.debug.print("{s}\n  {t}\n", .{ sql, err });
                failed += 1;
            };
            continue;
        }
        const failure = session.failureOf(sql) catch |err| {
            std.debug.print("{s}\n  {t}, wanted {s}\n", .{ sql, err, wanted });
            failed += 1;
            continue;
        };
        const object = &failure.object;
        const name = if (object.constraint.len > 0) object.constraint else object.column;
        const separator = if (name.len > 0) " " else "";
        var buffer: [128]u8 = undefined;
        const args = .{ failure.sqlstate, separator, name };
        const found = try std.fmt.bufPrint(&buffer, "! {s}{s}{s}", args);
        if (std.mem.eql(u8, found, wanted)) continue;
        std.debug.print("{s}\n  {s}, wanted {s}\n", .{ sql, found, wanted });
        failed += 1;
    }
    try std.testing.expectEqual(0, failed);
}

test "what a constraint is called" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT UNIQUE, age " ++
            "INTEGER CHECK (age > 0), a INTEGER, b INTEGER, UNIQUE (a, b), CHECK " ++
            "(a < b))", "" },
        .{ "INSERT INTO users VALUES (1, 'a', 3, 1, 2)", "" },
        .{ "INSERT INTO users VALUES (1, 'b', 3, 1, 3)", "! 23505 users_pkey" },
        .{ "INSERT INTO users VALUES (2, 'a', 3, 1, 3)", "! 23505 users_email_key" },
        .{ "INSERT INTO users VALUES (2, 'b', 0, 1, 3)", "! 23514 users_age_check" },
        .{ "INSERT INTO users VALUES (2, 'b', 1, 1, 2)", "! 23505 users_a_b_key" },
        .{ "INSERT INTO users VALUES (2, 'b', 1, 3, 2)", "! 23514 users_check" },
        .{ "INSERT INTO users VALUES (NULL, 'b', 1, 1, 3)", "! 23502 id" },
        .{ "CREATE TABLE d (a INTEGER NULL, b INTEGER GENERATED ALWAYS AS (a + " ++
            "1) STORED UNIQUE, CHECK (a > 0), CHECK (a > 1), CHECK (a > b OR b > " ++
            "6), CHECK (false))", "" },
        .{ "INSERT INTO d VALUES (0)", "! 23514 d_a_check" },
        .{ "INSERT INTO d VALUES (1)", "! 23514 d_a_check1" },
        .{ "INSERT INTO d VALUES (4)", "! 23514 d_check" },
        .{ "INSERT INTO d VALUES (7)", "! 23514 d_check1" },
        .{ "CREATE TABLE d_a (b INTEGER CHECK (b > 0), CHECK (length('b') = 1))", "" },
        .{ "INSERT INTO d_a VALUES (0)", "! 23514 d_a_b_check" },
        .{ "CREATE TABLE a (b_c INTEGER UNIQUE)", "" },
        .{ "CREATE TABLE a_b (c INTEGER UNIQUE)", "" },
        .{ "INSERT INTO a_b VALUES (1), (1)", "! 23505 a_b_c_key1" },
        .{ "CREATE TABLE f (x INTEGER REFERENCES users, y INTEGER REFERENCES " ++
            "users, z INTEGER, FOREIGN KEY (x, y) REFERENCES users (a, b))", "" },
        .{ "INSERT INTO f VALUES (7, NULL)", "! 23503 f_x_fkey" },
        .{ "INSERT INTO f VALUES (NULL, 7)", "! 23503 f_y_fkey" },
        .{ "INSERT INTO f VALUES (1, 1)", "! 23503 f_x_y_fkey" },
    });
}

test "a name in the statement" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE c (a INTEGER CONSTRAINT c1 PRIMARY KEY, b INTEGER " ++
            "CONSTRAINT c2 CHECK (b > 0) CONSTRAINT c3 UNIQUE CONSTRAINT c6 NOT " ++
            "NULL, CONSTRAINT c4 CHECK (a <> b), CONSTRAINT c5 UNIQUE (b, a))", "" },
        .{ "INSERT INTO c VALUES (1, 0)", "! 23514 c2" },
        .{ "INSERT INTO c VALUES (1, 1)", "! 23514 c4" },
        .{ "INSERT INTO c VALUES (1, 2)", "" },
        .{ "INSERT INTO c VALUES (1, 3)", "! 23505 c1" },
        .{ "INSERT INTO c VALUES (2, 2)", "! 23514 c4" },
        .{ "INSERT INTO c VALUES (3, 2)", "! 23505 c3" },
        .{ "CREATE TABLE d (a INTEGER CONSTRAINT c1 PRIMARY KEY)", "! 42P07" },
        .{ "CREATE TABLE d (a INTEGER CONSTRAINT x CHECK (a > 0), CONSTRAINT x " ++
            "CHECK (a > 1))", "! 42710" },
        .{ "CREATE TABLE d (a INTEGER CONSTRAINT x PRIMARY KEY, CONSTRAINT x " ++
            "CHECK (a > 1))", "! 42710" },
        .{ "CREATE TABLE d (a INTEGER PRIMARY KEY, PRIMARY KEY (a))", "! 42P16" },
        .{ "CREATE TABLE d (a INTEGER CONSTRAINT c2 CHECK (a > 0))", "" },
        .{ "INSERT INTO d VALUES (0)", "! 23514 c2" },
        .{ "CREATE TABLE \"D\" (a INTEGER CONSTRAINT \"Of A\" CHECK (a > 0) " ++
            "CONSTRAINT \"of a\" CHECK (a > 1))", "" },
        .{ "INSERT INTO \"D\" VALUES (0)", "! 23514 Of A" },
        .{ "INSERT INTO \"D\" VALUES (1)", "! 23514 of a" },
        .{ "CREATE TABLE c1 (a INTEGER)", "! 42P07" },
        .{ "CREATE INDEX c1 ON c (b)", "! 42P07" },
        .{ "CREATE INDEX c ON c (b)", "! 42P07" },
        .{ "CREATE TABLE IF NOT EXISTS c (a INTEGER CONSTRAINT c1 PRIMARY KEY)", "" },
    });
}

test "two keys for the same columns are one" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE e (a INTEGER UNIQUE, CONSTRAINT named UNIQUE (a), " ++
            "PRIMARY KEY (a))", "" },
        .{ "INSERT INTO e VALUES (1), (1)", "! 23505 named" },
        .{ "INSERT INTO e VALUES (NULL)", "! 23502 a" },
        .{ "CREATE TABLE f (a INTEGER CONSTRAINT one UNIQUE, CONSTRAINT two " ++
            "PRIMARY KEY (a), UNIQUE (a))", "" },
        .{ "INSERT INTO f VALUES (1), (1)", "! 23505 two" },
        .{ "CREATE TABLE g (a INTEGER, b INTEGER, UNIQUE (a, b), UNIQUE (b, a))", "" },
        .{ "ALTER TABLE g DROP CONSTRAINT g_a_b_key", "" },
        .{ "INSERT INTO g VALUES (1, 2), (1, 2)", "! 23505 g_b_a_key" },
    });
}

test "ON CONFLICT ON CONSTRAINT" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY, code TEXT CONSTRAINT " ++
            "one_code UNIQUE, n INTEGER CHECK (n > 0), p INTEGER REFERENCES t)", "" },
        .{ "INSERT INTO t VALUES (1, 'a', 1), (2, 'b', 2)", "" },
        .{ "INSERT INTO t VALUES (1, 'c', 5) ON CONFLICT ON CONSTRAINT t_pkey DO " ++
            "UPDATE SET n = excluded.n RETURNING *", "1|a|5|NULL" },
        .{ "INSERT INTO t VALUES (3, 'b', 6) ON CONFLICT ON CONSTRAINT one_code " ++
            "DO UPDATE SET n = excluded.n + t.n WHERE t.id = 2 RETURNING *", "2|b|8|NULL" },
        .{ "INSERT INTO t VALUES (3, 'b', 7) ON CONFLICT ON CONSTRAINT one_code " ++
            "DO NOTHING RETURNING *", "" },
        .{ "INSERT INTO t VALUES (3, 'b', 7) ON CONFLICT ON CONSTRAINT t_pkey DO " ++
            "NOTHING", "! 23505 one_code" },
        .{ "INSERT INTO t VALUES (1, 'z', 7) ON CONFLICT ON CONSTRAINT one_code " ++
            "DO NOTHING", "! 23505 t_pkey" },
        .{ "INSERT INTO t VALUES (3, 'c', 7) ON CONFLICT ON CONSTRAINT one_code " ++
            "DO NOTHING RETURNING *", "3|c|7|NULL" },
        .{ "INSERT INTO t VALUES (3, 'c', 7) ON CONFLICT ON CONSTRAINT t_n_check " ++
            "DO NOTHING", "! 42809" },
        .{ "INSERT INTO t VALUES (3, 'c', 7) ON CONFLICT ON CONSTRAINT t_p_fkey " ++
            "DO NOTHING", "! 42809" },
        .{ "INSERT INTO t VALUES (3, 'c', 7) ON CONFLICT ON CONSTRAINT nothing " ++
            "DO NOTHING", "! 42704" },
        .{ "CREATE UNIQUE INDEX by_n ON t (n)", "" },
        .{ "INSERT INTO t VALUES (4, 'd', 7) ON CONFLICT ON CONSTRAINT by_n DO " ++
            "NOTHING", "! 42704" },
        .{ "SELECT id, code, n FROM t ORDER BY id", "1|a|5;2|b|8;3|c|7" },
    });
}

test "ADD CONSTRAINT looks at the rows that are there" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (a INTEGER, b INTEGER, c TEXT)", "" },
        .{ "INSERT INTO t VALUES (1, 1, 'x'), (1, 2, NULL), (NULL, 3, 'z')", "" },
        .{ "ALTER TABLE t ADD PRIMARY KEY (c)", "! 23502 c" },
        .{ "ALTER TABLE t ADD CONSTRAINT one_a UNIQUE (a)", "! 23505 one_a" },
        .{ "ALTER TABLE t ADD CHECK (b < 3)", "! 23514 t_b_check" },
        .{ "ALTER TABLE t ADD CHECK (length(c) = 1)", "" },
        .{ "ALTER TABLE t ADD PRIMARY KEY (b)", "" },
        .{ "ALTER TABLE t ADD PRIMARY KEY (c)", "! 42P16" },
        .{ "ALTER TABLE t ADD UNIQUE (a, b)", "" },
        .{ "ALTER TABLE t ADD UNIQUE (nothing)", "! 42703" },
        .{ "ALTER TABLE t ADD UNIQUE (a, a)", "! 42701" },
        .{ "ALTER TABLE t ADD CHECK (nothing > 1)", "! 42703" },
        .{ "ALTER TABLE t ADD FOREIGN KEY (a) REFERENCES t", "" },
        .{ "ALTER TABLE t ADD CONSTRAINT to_b FOREIGN KEY (a) REFERENCES t (b)", "" },
        .{ "INSERT INTO t VALUES (1, 1, 'yy')", "! 23514 t_c_check" },
        .{ "INSERT INTO t VALUES (1, 1, 'y')", "! 23505 t_pkey" },
        .{ "INSERT INTO t VALUES (1, NULL, 'y')", "! 23502 b" },
        .{ "INSERT INTO t VALUES (9, 8, 'y')", "! 23503 t_a_fkey" },
        .{ "ALTER TABLE t ADD CONSTRAINT to_b CHECK (a > 0)", "! 42710" },
        .{ "ALTER TABLE t ADD CONSTRAINT t_pkey UNIQUE (c)", "! 42P07" },
        .{ "ALTER TABLE t ADD CONSTRAINT t UNIQUE (c)", "! 42P07" },
        .{ "ALTER TABLE t ALTER COLUMN b DROP NOT NULL", "! 42P16" },
        .{ "SELECT * FROM t WHERE b = 2", "1|2|NULL" },
    });
}

test "DROP CONSTRAINT" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY, code INTEGER UNIQUE, n " ++
            "INTEGER CHECK (n > 0))", "" },
        .{ "CREATE TABLE q (p INTEGER REFERENCES p, code INTEGER REFERENCES p " ++
            "(code), self INTEGER UNIQUE REFERENCES q (self))", "" },
        .{ "INSERT INTO p VALUES (1, 10, 5)", "" },
        .{ "INSERT INTO q VALUES (1, 10, 1)", "" },
        .{ "ALTER TABLE p DROP CONSTRAINT nothing", "! 42704" },
        .{ "ALTER TABLE p DROP CONSTRAINT p_pkey", "! 2BP01" },
        .{ "ALTER TABLE p DROP CONSTRAINT p_pkey RESTRICT", "! 2BP01" },
        .{ "DROP INDEX p_pkey", "! 2BP01" },
        .{ "ALTER TABLE p DROP CONSTRAINT p_n_check", "" },
        .{ "INSERT INTO p VALUES (2, 20, 0)", "" },
        .{ "ALTER TABLE p DROP CONSTRAINT p_pkey CASCADE", "" },
        .{ "INSERT INTO p VALUES (2, 30, 0)", "" },
        .{ "INSERT INTO p VALUES (NULL, 40, 0)", "! 23502 id" },
        .{ "INSERT INTO q VALUES (99, 10, 2)", "" },
        .{ "INSERT INTO q VALUES (99, 11, 3)", "! 23503 q_code_fkey" },
        .{ "DELETE FROM p WHERE code = 10", "! 23503 q_code_fkey" },
        .{ "ALTER TABLE q DROP CONSTRAINT q_code_fkey", "" },
        .{ "DELETE FROM p WHERE code = 10", "" },
        .{ "ALTER TABLE q DROP CONSTRAINT q_self_key", "! 2BP01" },
        .{ "ALTER TABLE q DROP CONSTRAINT q_self_key CASCADE", "" },
        .{ "INSERT INTO q VALUES (99, 11, 77), (99, 11, 77)", "" },
        .{ "DROP TABLE p", "" },
        .{ "ALTER TABLE q DROP CONSTRAINT q_p_fkey", "! 42704" },
        .{ "ALTER TABLE q DROP CONSTRAINT IF EXISTS q_p_fkey", "" },
        .{ "SELECT * FROM q ORDER BY self", "1|10|1;99|10|2;99|11|77;99|11|77" },
    });
}

test "RENAME CONSTRAINT, and tables and columns with another name" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER UNIQUE CHECK (a > " ++
            "0), b INTEGER CONSTRAINT small CHECK (b < 9))", "" },
        .{ "INSERT INTO t VALUES (1, 1, 1)", "" },
        .{ "ALTER TABLE t RENAME CONSTRAINT t_a_key TO one_a", "" },
        .{ "INSERT INTO t VALUES (2, 1, 1)", "! 23505 one_a" },
        .{ "ALTER TABLE t RENAME CONSTRAINT small TO smaller", "" },
        .{ "INSERT INTO t VALUES (2, 2, 9)", "! 23514 smaller" },
        .{ "ALTER TABLE t RENAME CONSTRAINT small TO x", "! 42704" },
        .{ "ALTER TABLE t RENAME CONSTRAINT one_a TO t_pkey", "! 42P07" },
        .{ "ALTER TABLE t RENAME CONSTRAINT one_a TO t", "! 42P07" },
        .{ "ALTER TABLE t RENAME CONSTRAINT smaller TO one_a", "! 42710" },
        .{ "ALTER TABLE t RENAME a TO c", "" },
        .{ "INSERT INTO t VALUES (2, 0, 1)", "! 23514 t_a_check" },
        .{ "ALTER TABLE t RENAME TO u", "" },
        .{ "INSERT INTO u VALUES (1, 2, 1)", "! 23505 t_pkey" },
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY)", "" },
        .{ "INSERT INTO t VALUES (1), (1)", "! 23505 t_pkey1" },
        .{ "ALTER TABLE u DROP COLUMN c", "" },
        .{ "ALTER TABLE u DROP CONSTRAINT one_a", "! 42704" },
        .{ "INSERT INTO u VALUES (2, 1) ON CONFLICT ON CONSTRAINT t_pkey DO " ++
            "NOTHING RETURNING *", "2|1" },
    });
}

test "ADD COLUMN with constraints" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE p (id INTEGER PRIMARY KEY)", "" },
        .{ "CREATE TABLE t (a INTEGER)", "" },
        .{ "INSERT INTO t VALUES (1)", "" },
        .{ "ALTER TABLE t ADD COLUMN b INTEGER UNIQUE CHECK (b > 3) REFERENCES p", "" },
        .{ "UPDATE t SET b = 3", "! 23514 t_b_check" },
        .{ "UPDATE t SET b = 4", "! 23503 t_b_fkey" },
        .{ "ALTER TABLE t ADD COLUMN c INTEGER PRIMARY KEY", "! 23502 c" },
        .{ "ALTER TABLE t ADD COLUMN c INTEGER PRIMARY KEY DEFAULT 5", "" },
        .{ "ALTER TABLE t ADD COLUMN d INTEGER PRIMARY KEY DEFAULT 5", "! 42P16" },
        .{ "ALTER TABLE t ADD COLUMN d INTEGER DEFAULT 5 CONSTRAINT large CHECK " ++
            "(d > 5)", "! 23514 large" },
        .{ "ALTER TABLE t ADD COLUMN d INTEGER DEFAULT 6 CONSTRAINT large CHECK " ++
            "(d > 5)", "" },
        .{ "ALTER TABLE t ADD COLUMN e INTEGER CONSTRAINT large CHECK (e > 5)", "! 42710" },
        .{ "ALTER TABLE t ADD COLUMN e INTEGER CONSTRAINT p UNIQUE", "! 42P07" },
        .{ "ALTER TABLE t ADD COLUMN e INTEGER GENERATED ALWAYS AS (a + 100) " ++
            "STORED REFERENCES p", "! 23503 t_e_fkey" },
        .{ "INSERT INTO t (a, c, d) VALUES (1, 6, 5)", "! 23514 large" },
        .{ "INSERT INTO t (a, c) VALUES (1, 5)", "! 23505 t_pkey" },
        .{ "SELECT * FROM t", "1|NULL|5|6" },
    });
}

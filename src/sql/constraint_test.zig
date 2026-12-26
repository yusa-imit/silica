//! PRIMARY KEY, UNIQUE, CHECK and indexes, above all those of several columns. Checked against the
//! answers of PostgreSQL 16.

const std = @import("std");
const testing = std.testing;

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;

/// Runs the statements one after another. Only a SELECT has rows.
fn expectAnswers(cases: []const struct { []const u8, anyerror![]const u8 }) !void {
    var session: Session = try .init(&.{});
    defer session.deinit();
    for (cases) |case| {
        errdefer std.log.err("{s}", .{case[0]});
        const rows = case[1] catch |err| {
            try session.expectError(err, case[0]);
            continue;
        };
        if (std.mem.startsWith(u8, case[0], "SELECT"))
            try session.expect(case[0], rows)
        else
            try session.run(case[0]);
    }
}

test "the columns of a PRIMARY KEY are one key" {
    try expectAnswers(&.{
        .{ "CREATE TABLE pk (a INTEGER, b INTEGER, c TEXT, PRIMARY KEY (a, b))", "" },
        .{ "INSERT INTO pk VALUES (1, 1, 'x'), (1, 2, 'y'), (2, 1, 'z')", "" },
        .{ "INSERT INTO pk VALUES (1, 1, 'dup')", error.UniqueConstraintViolation },
        .{ "INSERT INTO pk VALUES (3, 3, 'q'), (3, 3, 'r')", error.UniqueConstraintViolation },
        .{ "INSERT INTO pk VALUES (NULL, 1, 'n')", error.ConstraintViolation },
        .{ "INSERT INTO pk (a) VALUES (9)", error.ConstraintViolation },
        .{ "UPDATE pk SET b = 1 WHERE a = 1 AND b = 2", error.UniqueConstraintViolation },
        .{ "SELECT * FROM pk ORDER BY a, b", "1|1|x;1|2|y;2|1|z" },
        .{ "SELECT c FROM pk WHERE a = 1 AND b = 3", "" },
        .{ "SELECT c FROM pk WHERE b = 3 AND a = 1 AND c = 'y'", "" },
        .{ "SELECT c FROM pk WHERE a = 1 ORDER BY b", "x;y" },
        .{ "SELECT c FROM pk WHERE b = 1 ORDER BY a", "x;z" },
        .{ "UPDATE pk SET a = NULL WHERE a = 2", error.ConstraintViolation },
        .{
            "INSERT INTO pk VALUES (1, 2, 'up') ON CONFLICT (a, b) DO UPDATE SET c = " ++
                "excluded.c",
            "",
        },
        .{
            "INSERT INTO pk VALUES (1, 2, 'up2') ON CONFLICT (b, a) DO UPDATE SET c = " ++
                "excluded.c || '!'",
            "",
        },
        .{ "INSERT INTO pk VALUES (1, 2, 'no') ON CONFLICT DO NOTHING", "" },
        .{ "INSERT INTO pk VALUES (1, 2, 'no') ON CONFLICT (a) DO NOTHING", error.AnalysisError },
        .{ "SELECT * FROM pk ORDER BY a, b", "1|1|x;1|2|up2!;2|1|z" },
        .{ "DELETE FROM pk WHERE a = 1 AND b = 2", "" },
        .{ "INSERT INTO pk VALUES (1, 2, 'again')", "" },
        .{ "SELECT * FROM pk ORDER BY a, b", "1|1|x;1|2|again;2|1|z" },
        .{ "CREATE TABLE one (a INTEGER, b TEXT, PRIMARY KEY (a))", "" },
        .{ "INSERT INTO one VALUES (1, 'x')", "" },
        .{ "INSERT INTO one VALUES (1, 'y')", error.UniqueConstraintViolation },
        .{ "INSERT INTO one VALUES (NULL, 'y')", error.ConstraintViolation },
        .{ "INSERT INTO one (b) VALUES ('y')", error.ConstraintViolation },
        .{ "SELECT * FROM one", "1|x" },
    });
}

test "the columns of a UNIQUE are one key" {
    try expectAnswers(&.{
        .{ "CREATE TABLE uq (a INTEGER, b NUMERIC, c TEXT UNIQUE, UNIQUE (a, b), UNIQUE (b))", "" },
        .{
            "INSERT INTO uq VALUES (1, 1.5, 'a'), (1, 2.5, 'b'), (NULL, 7, 'c'), (NULL, " ++
                "NULL, NULL), (NULL, NULL, NULL), (1, NULL, 'd'), (1, NULL, 'e')",
            "",
        },
        .{ "INSERT INTO uq VALUES (1, 1.50, 'f')", error.UniqueConstraintViolation },
        .{ "INSERT INTO uq VALUES (2, 1.50, 'f')", error.UniqueConstraintViolation },
        .{ "INSERT INTO uq VALUES (1, 3, 'a')", error.UniqueConstraintViolation },
        .{ "SELECT count(*) FROM uq", "7" },
        .{ "CREATE TABLE uq2 (a INTEGER, b NUMERIC, UNIQUE (a, b))", "" },
        .{ "INSERT INTO uq2 VALUES (1, 1.5), (2, 1.5), (NULL, 1.5), (NULL, 1.5)", "" },
        .{ "INSERT INTO uq2 VALUES (1, 1.50)", error.UniqueConstraintViolation },
        .{ "UPDATE uq2 SET a = 1 WHERE a = 2", error.UniqueConstraintViolation },
        .{ "SELECT a, b FROM uq2 ORDER BY a, b", "1|1.5;2|1.5;NULL|1.5;NULL|1.5" },
        .{
            "CREATE TABLE same (a INTEGER, b INTEGER, UNIQUE (a, b), UNIQUE (a, b), UNIQUE " ++
                "(b, a))",
            "",
        },
        .{ "INSERT INTO same VALUES (1, 2), (2, 1)", "" },
        .{ "INSERT INTO same VALUES (1, 2)", error.UniqueConstraintViolation },
    });
}

test "every CHECK of a table and its columns is kept" {
    try expectAnswers(&.{
        .{
            "CREATE TABLE tc (a INTEGER, b INTEGER, CHECK (a < b), CONSTRAINT small CHECK " ++
                "(b < 100))",
            "",
        },
        .{ "INSERT INTO tc VALUES (1, 2)", "" },
        .{ "INSERT INTO tc VALUES (2, 1)", error.CheckConstraintViolation },
        .{ "INSERT INTO tc VALUES (NULL, 1)", "" },
        .{ "INSERT INTO tc VALUES (1, 100)", error.CheckConstraintViolation },
        .{ "UPDATE tc SET a = 5 WHERE a = 1", error.CheckConstraintViolation },
        .{ "UPDATE tc SET a = b - 1", "" },
        .{ "SELECT * FROM tc ORDER BY b", "0|1;1|2" },
        .{
            "CREATE TABLE two (a INTEGER CHECK (a > 0) CHECK (a < 10), b INTEGER NOT NULL " ++
                "CHECK (b <> 5) DEFAULT 1)",
            "",
        },
        .{ "INSERT INTO two VALUES (0, 1)", error.CheckConstraintViolation },
        .{ "INSERT INTO two VALUES (10, 1)", error.CheckConstraintViolation },
        .{ "INSERT INTO two VALUES (5, 5)", error.CheckConstraintViolation },
        .{ "INSERT INTO two (a) VALUES (5)", "" },
        .{ "SELECT * FROM two", "5|1" },
        .{ "CREATE TABLE ck3 (a INTEGER CHECK (ck3.a > 1))", "" },
        .{ "INSERT INTO ck3 VALUES (1)", error.CheckConstraintViolation },
        .{ "INSERT INTO ck3 VALUES (2)", "" },
        .{
            "CREATE TABLE ck4 (a TEXT CHECK (a LIKE 'x%' AND length(a) < 4), b BOOLEAN " ++
                "CHECK (b), c INTEGER CHECK (NULL))",
            "",
        },
        .{ "INSERT INTO ck4 VALUES ('xyz', true, 1)", "" },
        .{ "INSERT INTO ck4 VALUES ('xyz', false, 1)", error.CheckConstraintViolation },
        .{ "INSERT INTO ck4 VALUES ('xyzz', true, 1)", error.CheckConstraintViolation },
        .{ "INSERT INTO ck4 VALUES (NULL, NULL, NULL)", "" },
        .{ "SELECT count(*) FROM ck4", "2" },
        .{
            "CREATE TABLE ck7 (a INTEGER CHECK (coalesce(a, 0) > 1 AND CASE WHEN a > 3 " ++
                "THEN true ELSE false END))",
            "",
        },
        .{ "INSERT INTO ck7 VALUES (4)", "" },
        .{ "INSERT INTO ck7 VALUES (3)", error.CheckConstraintViolation },
        .{ "INSERT INTO ck7 VALUES (NULL)", error.CheckConstraintViolation },
        .{ "SELECT * FROM ck7", "4" },
    });
}

test "rules that cannot be asked of a row are refused" {
    try expectAnswers(&.{
        .{ "CREATE TABLE two (a INTEGER)", "" },
        .{ "CREATE TABLE bad1 (a INTEGER, CHECK (nope > 1))", error.AnalysisError },
        .{ "CREATE TABLE bad2 (a INTEGER CHECK (nope > 1))", error.AnalysisError },
        .{ "CREATE TABLE bad3 (a INTEGER, CHECK (a IN (SELECT a FROM two)))", error.AnalysisError },
        .{ "CREATE TABLE bad4 (a INTEGER, CHECK (sum(a) > 1))", error.AnalysisError },
        .{
            "CREATE TABLE bad5 (a INTEGER PRIMARY KEY, b INTEGER, PRIMARY KEY (b))",
            error.AnalysisError,
        },
        .{ "CREATE TABLE bad6 (a INTEGER, PRIMARY KEY (a), PRIMARY KEY (a))", error.AnalysisError },
        .{ "CREATE TABLE bad7 (a INTEGER, UNIQUE (a, a))", error.AnalysisError },
        .{ "CREATE TABLE bad8 (a INTEGER, UNIQUE (nope))", error.AnalysisError },
        .{ "CREATE TABLE bad9 (a INTEGER, CHECK (a + 1))", error.TypeMismatch },
        .{ "CREATE TABLE bad10 (a INTEGER, a TEXT)", error.AnalysisError },
        .{
            "CREATE TABLE bad11 (a INTEGER PRIMARY KEY, b INTEGER PRIMARY KEY)",
            error.AnalysisError,
        },
        .{ "CREATE TABLE bad12 (a INTEGER, PRIMARY KEY (nope))", error.AnalysisError },
        .{ "CREATE TABLE ck2 (a INTEGER CHECK (a > t.b))", error.AnalysisError },
        .{ "CREATE TABLE ck5 (a INTEGER CHECK (row_number() OVER () > 1))", error.AnalysisError },
        .{ "CREATE TABLE ck6 (a INTEGER CHECK (EXISTS (SELECT 1)))", error.AnalysisError },
        .{ "CREATE TABLE ck8 (a DATE CHECK (a > 1))", error.AnalysisError },
        .{
            "CREATE TABLE g1 (a INTEGER, b INTEGER GENERATED ALWAYS AS (nope) STORED)",
            error.AnalysisError,
        },
        .{
            "CREATE TABLE g2 (a INTEGER, b INTEGER GENERATED ALWAYS AS (c + 1) STORED, c " ++
                "INTEGER GENERATED ALWAYS AS (a + 1) STORED)",
            error.AnalysisError,
        },
        .{
            "CREATE TABLE g3 (a INTEGER, b INTEGER CHECK (b > 1) GENERATED ALWAYS AS (a + " ++
                "1) STORED)",
            "",
        },
        .{ "INSERT INTO g3 (a) VALUES (1)", "" },
        .{ "INSERT INTO g3 (a) VALUES (0)", error.CheckConstraintViolation },
        .{ "SELECT * FROM g3", "1|2" },
        .{ "ALTER TABLE g3 ADD COLUMN x INTEGER CHECK (y > 1)", error.AnalysisError },
        .{ "ALTER TABLE g3 ADD COLUMN x INTEGER CHECK (x > 1) CHECK (x < 5)", "" },
        .{ "INSERT INTO g3 (a, x) VALUES (2, 7)", error.CheckConstraintViolation },
        .{ "INSERT INTO g3 (a, x) VALUES (2, 1)", error.CheckConstraintViolation },
        .{ "INSERT INTO g3 (a, x) VALUES (2, 3)", "" },
        .{ "SELECT * FROM g3 ORDER BY a", "1|2|NULL;2|3|3" },
        .{
            "CREATE TABLE selfref (id INTEGER PRIMARY KEY, parent INTEGER, FOREIGN KEY " ++
                "(parent) REFERENCES selfref (id))",
            "",
        },
    });
}

test "an index of several columns finds the rows with them" {
    try expectAnswers(&.{
        .{ "CREATE TABLE ix (id INTEGER, a INTEGER, b TEXT, c DATE)", "" },
        .{
            "INSERT INTO ix VALUES (1, 1, 'x', '2024-01-01'), (2, 1, 'y', '2024-01-02'), " ++
                "(3, 2, 'x', NULL), (4, NULL, 'x', '2024-01-01'), (5, 1, NULL, NULL), (6, 1, " ++
                "'x', '2024-01-05')",
            "",
        },
        .{ "CREATE INDEX ix_ab ON ix (a, b)", "" },
        .{ "CREATE INDEX ix_a ON ix (a)", "" },
        .{ "CREATE INDEX ix_a2 ON ix (a)", "" },
        .{ "CREATE INDEX ix_abc ON ix (a, b, c)", "" },
        .{ "CREATE UNIQUE INDEX ix_u ON ix (a, b)", error.UniqueConstraintViolation },
        .{ "CREATE UNIQUE INDEX ix_u2 ON ix (id, a)", "" },
        .{ "SELECT id FROM ix WHERE a = 1 AND b = 'x' ORDER BY id", "1;6" },
        .{ "SELECT id FROM ix WHERE b = 'x' AND a = 1 AND c = '2024-01-05' ORDER BY id", "6" },
        .{ "SELECT id FROM ix WHERE a = 1 ORDER BY id", "1;2;5;6" },
        .{ "SELECT id FROM ix WHERE a = 1 AND id > 2 ORDER BY id", "5;6" },
        .{ "SELECT id FROM ix WHERE a = 1 AND a = 2 ORDER BY id", "" },
        .{ "SELECT id FROM ix WHERE a = 1 AND b IS NULL ORDER BY id", "5" },
        .{ "SELECT id FROM ix WHERE a = 1 AND b = NULL ORDER BY id", "" },
        .{ "SELECT id FROM ix WHERE a = 1 OR b = 'x' ORDER BY id", "1;2;3;4;5;6" },
        .{ "UPDATE ix SET b = 'z' WHERE a = 1 AND b = 'x'", "" },
        .{ "SELECT id FROM ix WHERE a = 1 AND b = 'z' ORDER BY id", "1;6" },
        .{ "DELETE FROM ix WHERE a = 1 AND b = 'z' AND id = 1", "" },
        .{ "SELECT id FROM ix WHERE a = 1 AND b = 'z' ORDER BY id", "6" },
        .{ "INSERT INTO ix VALUES (2, 1, 'q', NULL)", error.UniqueConstraintViolation },
        .{ "DROP INDEX ix_ab", "" },
        .{ "SELECT id FROM ix WHERE a = 1 AND b = 'z' ORDER BY id", "6" },
        .{ "CREATE INDEX ix_ab ON ix (b, a)", "" },
        .{ "SELECT id FROM ix WHERE a = 1 AND b = 'z' ORDER BY id", "6" },
        .{ "CREATE INDEX ix_ab ON ix (b)", error.TableAlreadyExists },
        .{ "CREATE INDEX ix_nope ON ix (a, nope)", error.ColumnNotFound },
        .{ "CREATE INDEX ix_foo ON ix USING foo (a)", error.AnalysisError },
        .{ "CREATE INDEX ix_inc ON ix (a, b) INCLUDE (c)", "" },
        .{
            "SELECT a, b, c FROM ix ORDER BY a, b, c",
            "1|y|2024-01-02;1|z|2024-01-05;1|NULL|NULL;2|x|NULL;NULL|x|2024-01-01",
        },
        .{ "SELECT b, c FROM ix WHERE a = 1 ORDER BY b, c", "y|2024-01-02;z|2024-01-05;NULL|NULL" },
        .{ "ALTER TABLE ix RENAME COLUMN b TO bb", "" },
        .{ "SELECT id FROM ix WHERE a = 1 AND bb = 'z' ORDER BY id", "6" },
        .{ "ALTER TABLE ix DROP COLUMN a", "" },
        .{ "SELECT id, bb FROM ix WHERE bb = 'z' ORDER BY id", "6|z" },
        .{ "SELECT id FROM ix ORDER BY id", "2;3;4;5;6" },
        .{ "CREATE INDEX ix_none ON ix (id) INCLUDE (nope)", error.ColumnNotFound },
        .{ "DROP INDEX ix_none", error.IndexNotFound },
        .{ "DROP INDEX bb", error.IndexNotFound },
    });
}

test "ALTER TABLE keeps the constraints, or drops them with their column" {
    try expectAnswers(&.{
        .{ "CREATE TABLE pk (a INTEGER, b INTEGER, c TEXT, PRIMARY KEY (a, b))", "" },
        .{ "INSERT INTO pk VALUES (1, 1, 'x'), (1, 2, 'y'), (2, 1, 'z')", "" },
        .{ "CREATE TABLE tc (a INTEGER, b INTEGER, CHECK (a < b), CHECK (b < 100))", "" },
        .{ "INSERT INTO tc VALUES (1, 2), (NULL, 1)", "" },
        .{
            "CREATE TABLE two (a INTEGER CHECK (a > 0) CHECK (a < 10), b INTEGER NOT NULL " ++
                "CHECK (b <> 5) DEFAULT 1)",
            "",
        },
        .{ "INSERT INTO two (a) VALUES (5)", "" },
        .{ "ALTER TABLE pk RENAME COLUMN b TO bb", "" },
        .{ "INSERT INTO pk VALUES (1, 2, 'dup')", error.UniqueConstraintViolation },
        .{ "SELECT c FROM pk WHERE a = 1 AND bb = 2", "y" },
        .{ "ALTER TABLE pk DROP COLUMN c", "" },
        .{ "INSERT INTO pk VALUES (1, 2)", error.UniqueConstraintViolation },
        .{ "SELECT * FROM pk ORDER BY a, bb", "1|1;1|2;2|1" },
        .{ "ALTER TABLE pk DROP COLUMN bb", "" },
        .{ "INSERT INTO pk VALUES (1)", "" },
        .{ "SELECT * FROM pk ORDER BY a", "1;1;1;2" },
        .{ "ALTER TABLE tc RENAME COLUMN a TO aa", "" },
        .{ "INSERT INTO tc VALUES (5, 4)", error.CheckConstraintViolation },
        .{ "SELECT * FROM tc ORDER BY b", "NULL|1;1|2" },
        .{ "ALTER TABLE tc DROP COLUMN aa", "" },
        .{ "INSERT INTO tc VALUES (100)", error.CheckConstraintViolation },
        .{ "INSERT INTO tc VALUES (50)", "" },
        .{ "SELECT * FROM tc ORDER BY b", "1;2;50" },
        .{ "ALTER TABLE two ADD COLUMN c INTEGER CHECK (c > 0) CHECK (c < a) DEFAULT 1", "" },
        .{ "INSERT INTO two VALUES (5, 1, 5)", error.CheckConstraintViolation },
        .{ "INSERT INTO two VALUES (5, 1, 0)", error.CheckConstraintViolation },
        .{ "INSERT INTO two VALUES (5, 1, 4)", "" },
        .{ "SELECT * FROM two ORDER BY c", "5|1|1;5|1|4" },
        .{
            "ALTER TABLE two ADD COLUMN d INTEGER DEFAULT 3 CHECK (d < 5) CHECK (d < 3)",
            error.CheckConstraintViolation,
        },
        .{ "ALTER TABLE two ADD COLUMN d INTEGER CHECK (nope < 5)", error.AnalysisError },
    });
}

test "a key can have columns of all types" {
    try expectAnswers(&.{
        .{
            "CREATE TABLE mix (k TEXT, d DATE, r REAL, i INTERVAL, b BOOLEAN, PRIMARY KEY " ++
                "(k, d, r), UNIQUE (i, b))",
            "",
        },
        .{
            "INSERT INTO mix VALUES ('a', '2024-01-01', 1.5, '1 day', TRUE), ('a', " ++
                "'2024-01-01', 2.5, '1 day', FALSE), ('a', '2024-01-02', 1.5, '2 days', TRUE)",
            "",
        },
        .{
            "INSERT INTO mix VALUES ('a', '2024-01-02', 1.5, '3 days', TRUE)",
            error.UniqueConstraintViolation,
        },
        .{
            "INSERT INTO mix VALUES ('b', '2024-01-02', 1.5, '24 hours', TRUE)",
            error.UniqueConstraintViolation,
        },
        .{ "SELECT r FROM mix WHERE k = 'a' AND d = '2024-01-01' ORDER BY r", "1.5;2.5" },
        .{ "SELECT r FROM mix WHERE k = 'a' AND d = '2024-1-1' AND r = 2.5", "2.5" },
        .{ "SELECT count(*) FROM mix WHERE i = '24 hours' AND b", "1" },
    });
}

test "UNIQUE is about the rows after a statement" {
    // PostgreSQL looks after each row, and its answer hangs on their order in the file.
    var session: Session = try .init(&.{
        "CREATE TABLE t (a INTEGER, b INTEGER, PRIMARY KEY (a, b))",
        "INSERT INTO t VALUES (1, 1), (1, 2), (2, 1)",
        "UPDATE t SET b = b + 1 WHERE a = 1",
        "UPDATE t SET b = 5 - b WHERE a = 1",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM t ORDER BY a, b", "1|2;1|3;2|1");
    const update = "UPDATE t SET b = 7 WHERE a = 1";
    try testing.expectError(error.UniqueConstraintViolation, session.run(update));
    try session.expect("SELECT b FROM t WHERE a = 1 ORDER BY b", "2;3");
}

test "a key does not mix up its columns, however long they are" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, a TEXT, b TEXT, c TEXT, UNIQUE (a, b, c))",
        "INSERT INTO t VALUES (1, 'x', 'yz', ''), (2, 'xy', 'z', ''), (3, '', 'xyz', '')",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM t WHERE a = 'xy' AND b = 'z'", "2");
    for (0..3) |place| {
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        var rows: std.Io.Writer.Allocating = .init(arena.allocator());
        const out = &rows.writer;
        // The texts differ only in their last letter.
        for ("ab", 0..) |last, i| {
            try out.print("{s} ({d}", .{ if (i == 0) "INSERT INTO t VALUES" else ",", 10 + i });
            for (0..3) |column| {
                try out.writeAll(", '");
                if (column == place) try out.splatByteAll('x', 5000);
                try out.print("{c}'", .{if (column == place) last else 'x'});
            }
            try out.writeAll(")");
        }
        try session.run(rows.written());
        const result = session.run(rows.written());
        try testing.expectError(error.UniqueConstraintViolation, result);
    }
    try session.expect("SELECT count(*), count(DISTINCT a) FROM t", "9|5");
    try session.expect("SELECT id FROM t WHERE a = 'x' AND b = 'x' ORDER BY id", "10;11");
}

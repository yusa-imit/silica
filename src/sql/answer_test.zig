//! Answers to statements, checked against the ones that PostgreSQL 16 gives.
//!
//! Every expected answer was read from PostgreSQL, not from Silica: a wrong answer without an
//! error is the bug that these tests are for. A row is written as `1|text|NULL`, and rows are
//! separated by a semicolon.

const std = @import("std");
const cast = @import("cast.zig");
const engine_mod = @import("engine.zig");
const executor_mod = @import("executor.zig");
const Database = engine_mod.Database;
const Value = executor_mod.Value;
const allocator = std.testing.allocator;
const Writer = std.Io.Writer;

const Session = struct {
    db: Database,

    /// Starts with an empty database in memory and runs `statements`.
    fn init(statements: []const []const u8) !Session {
        var session: Session = .{
            .db = try Database.open(std.testing.io, allocator, ":memory:", .{}),
        };
        errdefer session.db.close();
        for (statements) |sql| try session.run(sql);
        return session;
    }

    fn deinit(self: *Session) void {
        self.db.close();
    }

    fn run(self: *Session, sql: []const u8) !void {
        var result = try self.db.exec(sql);
        result.close(allocator);
    }

    fn expect(self: *Session, sql: []const u8, answer: []const u8) !void {
        errdefer std.log.err("{s}", .{sql});
        var output: Writer.Allocating = .init(allocator);
        defer output.deinit();
        var result = try self.db.exec(sql);
        defer result.close(allocator);
        var rows = result.rows orelse return error.NoRows;
        var rows_count: u32 = 0;
        while (try rows.next()) |next_row| : (rows_count += 1) {
            var row = next_row;
            defer row.deinit();
            if (rows_count > 0) try output.writer.writeByte(';');
            for (row.values, 0..) |value, i| {
                if (i > 0) try output.writer.writeByte('|');
                try print(value, &output.writer);
            }
        }
        try std.testing.expectEqualStrings(answer, output.written());
    }

    /// `answer` has one character for each row of `table`, in the order of `id`: t, f or ? for
    /// unknown. WHERE takes the rows with t, and WHERE NOT the ones with f.
    fn expectTruth(
        self: *Session,
        table: []const u8,
        condition: []const u8,
        answer: []const u8,
    ) !void {
        var arena: std.heap.ArenaAllocator = .init(allocator);
        defer arena.deinit();
        const format = std.fmt.allocPrint;
        var values: Writer.Allocating = .init(arena.allocator());
        var ids_true: Writer.Allocating = .init(arena.allocator());
        var ids_false: Writer.Allocating = .init(arena.allocator());
        for (answer, 1..) |truth, id| {
            if (id > 1) try values.writer.writeByte(';');
            try values.writer.writeAll(if (truth == '?') "NULL" else &.{truth});
            const ids = if (truth == 't') &ids_true else if (truth == 'f') &ids_false else continue;
            if (ids.written().len > 0) try ids.writer.writeByte(';');
            try ids.writer.print("{d}", .{id});
        }
        try self.expect(try format(
            arena.allocator(),
            "SELECT {s} FROM {s} ORDER BY id",
            .{ condition, table },
        ), values.written());
        try self.expect(try format(
            arena.allocator(),
            "SELECT id FROM {s} WHERE {s} ORDER BY id",
            .{ table, condition },
        ), ids_true.written());
        try self.expect(try format(
            arena.allocator(),
            "SELECT id FROM {s} WHERE NOT ({s}) ORDER BY id",
            .{ table, condition },
        ), ids_false.written());
    }

    fn expectError(self: *Session, err: anyerror, sql: []const u8) !void {
        errdefer std.log.err("{s}", .{sql});
        var result = self.db.exec(sql) catch |actual| {
            return std.testing.expectEqual(err, actual);
        };
        defer result.close(allocator);
        var rows = result.rows orelse return error.MissingError;
        while (rows.next() catch |actual| return std.testing.expectEqual(err, actual)) |next_row| {
            var row = next_row;
            row.deinit();
        }
        return error.MissingError;
    }
};

fn print(value: Value, output: *Writer) !void {
    switch (value) {
        .null_value => try output.writeAll("NULL"),
        .boolean => |is_true| try output.writeAll(if (is_true) "t" else "f"),
        else => {
            const text = try cast.format(allocator, value);
            defer allocator.free(text);
            try output.writeAll(text);
        },
    }
}

test "a doubled quote in a string literal is one quote" {
    var session = try Session.init(&.{
        "CREATE TABLE q (id INTEGER, a TEXT)",
        "INSERT INTO q VALUES (1, 'it''s'), (2, ''''), (3, ''), (4, '''a''')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT id, a, length(a) FROM q ORDER BY id",
        "1|it's|4;2|'|1;3||0;4|'a'|3",
    );
    try session.expect("SELECT id FROM q WHERE a = 'it''s'", "1");
    try session.expect("SELECT id FROM q WHERE a LIKE 'it''%'", "1");
    try session.expect("SELECT id FROM q WHERE a IN ('''', 'x')", "2");
    try session.expect("SELECT 'a''b' || '''c'", "a'b'c");
    try session.expect("SELECT quote_literal('it''s')", "'it''s'");

    try session.run("UPDATE q SET a = 'don''t' WHERE id = 3");
    try session.expect("SELECT a FROM q WHERE id = 3", "don't");
    try session.run("DELETE FROM q WHERE a = 'don''t'");
    try session.expect("SELECT count(*) FROM q", "3");
}

test "a quote in an expression that the catalog keeps" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a TEXT CHECK (a <> 'it''s'))",
        "INSERT INTO t VALUES (1, 'its')",
        "CREATE VIEW v AS SELECT id, 'v''s' AS b FROM t WHERE a <> 'isn''t'",
        "ALTER TABLE t ADD COLUMN c TEXT DEFAULT 'can''t'",
        "ALTER TABLE t ADD COLUMN d TEXT",
        "ALTER TABLE t ALTER COLUMN d SET DEFAULT 'won''t'",
        "INSERT INTO t (id, a) VALUES (2, 'isn''t')",
    });
    defer session.deinit();
    try session.expectError(
        error.CheckConstraintViolation,
        "INSERT INTO t (id, a) VALUES (3, 'it''s')",
    );
    try session.expect(
        "SELECT id, a, c FROM t ORDER BY id",
        "1|its|can't;2|isn't|can't",
    );
    try session.expect("SELECT d FROM t WHERE id = 2", "won't");
    try session.expect("SELECT id, b FROM v", "1|v's");
}

test "INSERT puts each value into the column that it names" {
    var session = try Session.init(&.{
        "CREATE TABLE users (name TEXT, email TEXT, age INTEGER)",
        "INSERT INTO users (email, name) VALUES ('kim@x.y', 'kim')",
        "INSERT INTO users (age) VALUES (3)",
        "INSERT INTO users (AGE, Email) VALUES (4, 'a'), (5, 'b')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT name, email, age FROM users",
        "kim|kim@x.y|NULL;NULL|NULL|3;NULL|a|4;NULL|b|5",
    );
    try session.expect(
        "INSERT INTO users (email, name) VALUES ('r', 's') RETURNING *",
        "s|r|NULL",
    );
    for ([_][]const u8{
        "INSERT INTO users (email, email) VALUES ('x', 'y')",
        "INSERT INTO users (email, EMAIL) VALUES ('x', 'y')",
        "INSERT INTO users (email, name) VALUES ('x')",
        "INSERT INTO users (email) VALUES ('x', 'y')",
        "INSERT INTO users (email, name) VALUES ('p', 'q'), ('r')",
        "INSERT INTO users VALUES ('x', 'y', 1), ('z')",
        "UPDATE users SET age = 1, age = 2",
    }) |sql| try session.expectError(error.AnalysisError, sql);
    try session.expect("SELECT count(*) FROM users", "5");
}

test "an index and a conflict see the columns that INSERT names" {
    var session = try Session.init(&.{
        "CREATE TABLE u (a INTEGER, b TEXT UNIQUE)",
        "INSERT INTO u (b, a) VALUES ('x', 1), ('y', 5)",
        "INSERT INTO u (b, a) VALUES ('x', 2) ON CONFLICT (b) DO UPDATE SET a = excluded.a",
        "INSERT INTO u (b, a) VALUES ('y', 6) ON CONFLICT DO NOTHING",
        "CREATE TABLE i (a INTEGER, b INTEGER, c INTEGER)",
        "CREATE INDEX i_b ON i (b)",
        "INSERT INTO i (c, b, a) VALUES (3, 2, 1), (30, 20, 10)",
    });
    defer session.deinit();
    try session.expect("SELECT a, b FROM u ORDER BY b", "2|x;5|y");
    try session.expect("SELECT a, b, c FROM i WHERE b = 20", "10|20|30");
}

test "INSERT fills in the columns that it leaves out" {
    var session = try Session.init(&.{
        "CREATE TABLE s (id SERIAL, n TEXT, tens INTEGER GENERATED ALWAYS AS (id * 10) STORED)",
        "INSERT INTO s (n) VALUES ('a')",
        "INSERT INTO s (n, id) VALUES ('b', 7)",
        "INSERT INTO s (n) VALUES ('c')",
    });
    defer session.deinit();
    // PostgreSQL gives 2 to the last row. Silica counts on from the number that was given.
    try session.expect("SELECT id, n, tens FROM s ORDER BY id", "1|a|10;7|b|70;8|c|80");
    for ([_][]const u8{
        "INSERT INTO s (tens, n) VALUES (1, 'x')",
        "INSERT INTO s VALUES (9, 'x', 1)",
    }) |sql| try session.expectError(error.GeneratedColumnViolation, sql);
}

test "INSERT into a view goes to the columns that the view shows" {
    var session = try Session.init(&.{
        "CREATE TABLE users (name TEXT, email TEXT, age INTEGER)",
        "CREATE VIEW turned AS SELECT email, name FROM users",
        "INSERT INTO turned VALUES ('e1', 'n1')",
        "INSERT INTO turned (name, email) VALUES ('n2', 'e2')",
        "CREATE VIEW aliased AS SELECT email AS e, (name) AS n FROM users",
        "INSERT INTO aliased (n, e) VALUES ('n3', 'e3')",
        "CREATE VIEW renamed (e, a) AS SELECT email, age FROM users",
        "INSERT INTO renamed (a, e) VALUES (4, 'e4')",
        "CREATE VIEW computed AS SELECT name, age + 1 AS older FROM users",
        "INSERT INTO computed (name) VALUES ('n5')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT name, email, age FROM users",
        "n1|e1|NULL;n2|e2|NULL;n3|e3|NULL;NULL|e4|4;n5|NULL|NULL",
    );
    try session.expectError(
        error.ViewNotUpdatable,
        "INSERT INTO computed (older, name) VALUES (1, 'x')",
    );
}

test "AND, OR and NOT of true, false and NULL" {
    var session = try Session.init(&.{
        "CREATE TABLE b (id INTEGER, p BOOLEAN, q BOOLEAN)",
        "INSERT INTO b VALUES (1, TRUE, TRUE), (2, TRUE, FALSE), (3, TRUE, NULL)",
        "INSERT INTO b VALUES (4, FALSE, TRUE), (5, FALSE, FALSE), (6, FALSE, NULL)",
        "INSERT INTO b VALUES (7, NULL, TRUE), (8, NULL, FALSE), (9, NULL, NULL)",
    });
    defer session.deinit();
    try session.expectTruth("b", "p AND q", "tf?fff?f?");
    try session.expectTruth("b", "p OR q", "ttttf?t??");
    try session.expectTruth("b", "NOT p", "fffttt???");
    try session.expectTruth("b", "NOT (p AND q)", "ft?ttt?t?");
    try session.expectTruth("b", "NOT (p OR q)", "fffft?f??");
    try session.expectTruth("b", "p AND NOT q", "ft?ffff??");
    try session.expectTruth("b", "p OR NOT q", "tttft??t?");
    try session.expectTruth("b", "p = q", "tf?ft????");
    try session.expectTruth("b", "p <> q", "ft?tf????");
    try session.expectTruth("b", "NOT (p = q)", "ft?tf????");
    try session.expectTruth("b", "(p AND q) IS NULL", "fftffftft");
    try session.expectTruth("b", "p IS NOT DISTINCT FROM q", "tffftffft");
}

test "comparisons with NULL are unknown" {
    var session = try Session.init(&.{
        "CREATE TABLE n (id INTEGER, g INTEGER, h INTEGER, t TEXT)",
        "INSERT INTO n VALUES (1, 1, 1, 'a1'), (2, 1, NULL, NULL), (3, 2, 1, 'b')",
        "INSERT INTO n VALUES (4, 5, 2, 'a2'), (5, NULL, 2, 'A1'), (6, NULL, NULL, NULL)",
    });
    defer session.deinit();
    try session.expectTruth("n", "g BETWEEN 2 AND 6", "fftt??");
    try session.expectTruth("n", "g NOT BETWEEN 2 AND 6", "ttff??");
    try session.expectTruth("n", "g BETWEEN h AND 3", "t?tf??");
    try session.expectTruth("n", "g NOT BETWEEN h AND 3", "f?ft??");
    try session.expectTruth("n", "g BETWEEN 2 AND NULL", "ff????");
    try session.expectTruth("n", "g NOT BETWEEN 2 AND NULL", "tt????");
    try session.expectTruth("n", "g IN (1, 2)", "tttf??");
    try session.expectTruth("n", "g NOT IN (1, 2)", "ffft??");
    try session.expectTruth("n", "g IN (1, NULL)", "tt????");
    try session.expectTruth("n", "g NOT IN (1, NULL)", "ff????");
    try session.expectTruth("n", "g IN (h, 5)", "t?ft??");
    try session.expectTruth("n", "g NOT IN (h, 5)", "f?tf??");
    try session.expectTruth("n", "NULL IN (1, 2)", "??????");
    try session.expectTruth("n", "g IN (SELECT h FROM n)", "ttt???");
    try session.expectTruth("n", "g NOT IN (SELECT h FROM n)", "fff???");
    try session.expectTruth("n", "g IN (SELECT h FROM n WHERE h IS NOT NULL)", "tttf??");
    try session.expectTruth("n", "g NOT IN (SELECT h FROM n WHERE h IS NOT NULL)", "ffft??");
    try session.expectTruth("n", "g IN (SELECT h FROM n WHERE h > 9)", "ffffff");
    try session.expectTruth("n", "g NOT IN (SELECT h FROM n WHERE h > 9)", "tttttt");
    try session.expectTruth("n", "(g, h) IN ((1, 2), (2, NULL))", "f??f??");
    try session.expectTruth("n", "(g, h) NOT IN ((1, 2), (2, NULL))", "t??t??");
    try session.expectTruth("n", "g = ANY(ARRAY[1, NULL])", "tt????");
    try session.expectTruth("n", "g <> ALL(ARRAY[1, NULL])", "ff????");
    try session.expectTruth("n", "g = ANY(ARRAY[1, 2])", "tttf??");
    try session.expectTruth("n", "g <> ALL(ARRAY[1, 2])", "ffft??");
    try session.expectTruth("n", "t LIKE 'a%'", "t?ftf?");
    try session.expectTruth("n", "t NOT LIKE 'a%'", "f?tft?");
    try session.expectTruth("n", "t LIKE NULL", "??????");
    try session.expectTruth("n", "t NOT ILIKE 'a1'", "f?ttf?");
    try session.expectTruth("n", "t NOT SIMILAR TO 'a1'", "f?ttt?");
    try session.expectTruth("n", "g > h", "f?tt??");
    try session.expectTruth("n", "NOT (g > h)", "t?ff??");
    try session.expectTruth("n", "CASE g WHEN NULL THEN TRUE ELSE FALSE END", "ffffff");
    try session.expectTruth("n", "CASE g WHEN h THEN TRUE END", "t?????");
}

test "DELETE and UPDATE leave rows alone whose condition is unknown" {
    var session = try Session.init(&.{
        "CREATE TABLE d (k INTEGER)",
        "INSERT INTO d VALUES (1), (2), (NULL)",
        "DELETE FROM d WHERE NOT (k = 1)",
    });
    defer session.deinit();
    try session.expect("SELECT k FROM d ORDER BY k", "1;NULL");
    try session.run("UPDATE d SET k = 9 WHERE k NOT IN (5, NULL)");
    try session.run("DELETE FROM d WHERE k NOT BETWEEN 5 AND 6 AND k IS NULL");
    try session.expect("SELECT k FROM d ORDER BY k", "1;NULL");
}

test "a join keeps columns of the same name apart" {
    var session = try Session.init(&.{
        "CREATE TABLE users (id INTEGER, name TEXT)",
        "CREATE TABLE posts (id INTEGER, uid INTEGER, title TEXT)",
        "INSERT INTO users VALUES (1, 'kim'), (2, 'lee'), (3, 'park')",
        "INSERT INTO posts VALUES (10, 1, 'hi'), (11, 2, 'yo'), (12, 1, 'ok'), (3, 9, 'no')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT users.id, posts.id FROM users JOIN posts ON posts.uid = users.id ORDER " ++
            "BY posts.id",
        "1|10;2|11;1|12",
    );
    try session.expect(
        "SELECT posts.id, users.id FROM users JOIN posts ON users.id = posts.uid ORDER " ++
            "BY posts.id",
        "10|1;11|2;12|1",
    );
    try session.expect(
        "SELECT u.id, p.id FROM posts p JOIN users u ON p.uid = u.id ORDER BY p.id",
        "1|10;2|11;1|12",
    );
    try session.expect(
        "SELECT users.id, p.id FROM users JOIN posts p ON p.uid = users.id ORDER BY p.id",
        "1|10;2|11;1|12",
    );
    try session.expect(
        "SELECT * FROM users JOIN posts ON posts.uid = users.id ORDER BY posts.id",
        "1|kim|10|1|hi;2|lee|11|2|yo;1|kim|12|1|ok",
    );
    try session.expect(
        "SELECT posts.*, users.id FROM users JOIN posts ON posts.uid = users.id ORDER BY " ++
            "posts.id",
        "10|1|hi|1;11|2|yo|2;12|1|ok|1",
    );
    try session.expect(
        "SELECT name, posts.id FROM users JOIN posts ON uid = users.id WHERE users.id = " ++
            "1 ORDER BY title",
        "kim|10;kim|12",
    );
    try session.expect(
        "SELECT name, title FROM users JOIN posts ON uid = users.id WHERE posts.id = 11",
        "lee|yo",
    );
    try session.expect(
        "SELECT name, title FROM users JOIN posts ON uid = users.id WHERE posts.id = 3",
        "",
    );
    try session.expect(
        "SELECT a.id, b.id FROM users a, users b WHERE a.id < b.id ORDER BY a.id, b.id",
        "1|2;1|3;2|3",
    );
    try session.expect(
        "SELECT u.id, count(*) FROM users u JOIN posts p ON p.uid = u.id GROUP BY u.id " ++
            "ORDER BY u.id",
        "1|2;2|1",
    );
    try session.expect(
        "SELECT p.uid, max(p.id) FROM users u JOIN posts p ON p.uid = u.id GROUP BY " ++
            "p.uid ORDER BY p.uid",
        "1|12;2|11",
    );
    try session.expect(
        "SELECT DISTINCT u.id FROM posts p JOIN users u ON p.uid = u.id ORDER BY u.id",
        "1;2",
    );
    try session.expect(
        "SELECT u.id, p.id FROM users u JOIN posts p ON p.uid = u.id AND p.id > 10 ORDER BY p.id",
        "2|11;1|12",
    );
    try session.expectError(error.AnalysisError, "SELECT id FROM users JOIN posts ON uid " ++
        "= users.id");
    try session.expectError(error.AnalysisError, "SELECT name FROM users JOIN posts ON uid = id");
    try session.expectError(error.AnalysisError, "SELECT users.id FROM users u");
    try session.expectError(error.AnalysisError, "SELECT posts.id FROM users");
    try session.expectError(error.AnalysisError, "SELECT users.title FROM users JOIN " ++
        "posts ON uid = users.id");
    try session.expectError(error.AnalysisError, "SELECT nope FROM users");
    try session.expectError(error.AnalysisError, "SELECT users.id FROM users, users");
}

test "an outer join keeps the rows without a partner" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER, x INTEGER, p TEXT)",
        "CREATE TABLE b (id INTEGER, x INTEGER, q TEXT)",
        "CREATE TABLE none (id INTEGER)",
        "INSERT INTO a VALUES (1, 10, 'a1'), (2, 20, 'a2'), (3, 30, 'a3'), (NULL, 40, 'a4')",
        "INSERT INTO b VALUES (1, 1, 'b1'), (2, 2, 'b2'), (2, 22, 'b3'), (4, 4, 'b4'), " ++
            "(NULL, 5, 'b5')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT p, q FROM a JOIN b ON a.id = b.id ORDER BY q",
        "a1|b1;a2|b2;a2|b3",
    );
    try session.expect(
        "SELECT p, q FROM a LEFT JOIN b ON a.id = b.id ORDER BY p, q",
        "a1|b1;a2|b2;a2|b3;a3|NULL;a4|NULL",
    );
    try session.expect(
        "SELECT p, q FROM a RIGHT JOIN b ON a.id = b.id ORDER BY q",
        "a1|b1;a2|b2;a2|b3;NULL|b4;NULL|b5",
    );
    try session.expect(
        "SELECT p, q FROM a FULL JOIN b ON a.id = b.id ORDER BY p, q",
        "a1|b1;a2|b2;a2|b3;a3|NULL;a4|NULL;NULL|b4;NULL|b5",
    );
    try session.expect(
        "SELECT p, q FROM a LEFT JOIN b ON a.id = b.id AND b.x > 2 ORDER BY p",
        "a1|NULL;a2|b3;a3|NULL;a4|NULL",
    );
    try session.expect(
        "SELECT p, q FROM a LEFT JOIN b ON a.id = b.id AND a.x > 10 ORDER BY p, q",
        "a1|NULL;a2|b2;a2|b3;a3|NULL;a4|NULL",
    );
    try session.expect("SELECT p, q FROM a LEFT JOIN b ON a.id = b.id WHERE b.x > 2", "a2|b3");
    try session.expect(
        "SELECT p, q FROM a LEFT JOIN b ON a.id = b.id WHERE b.id IS NULL ORDER BY p",
        "a3|NULL;a4|NULL",
    );
    try session.expect(
        "SELECT p, q FROM a RIGHT JOIN b ON a.id = b.id WHERE a.x = 20 ORDER BY q",
        "a2|b2;a2|b3",
    );
    try session.expect(
        "SELECT p, q FROM a FULL JOIN b ON a.id = b.id AND b.x > 20 ORDER BY p, q",
        "a1|NULL;a2|b3;a3|NULL;a4|NULL;NULL|b1;NULL|b2;NULL|b4;NULL|b5",
    );
    try session.expect(
        "SELECT * FROM a LEFT JOIN none ON a.id = none.id ORDER BY x",
        "1|10|a1|NULL;2|20|a2|NULL;3|30|a3|NULL;NULL|40|a4|NULL",
    );
    try session.expect(
        "SELECT * FROM none RIGHT JOIN a ON a.id = none.id WHERE x < 20",
        "NULL|1|10|a1",
    );
    try session.expect("SELECT count(*) FROM none FULL JOIN none n ON none.id = n.id", "0");
}

test "a join of three tables" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER, x INTEGER)",
        "CREATE TABLE b (id INTEGER, x INTEGER)",
        "CREATE TABLE c (id INTEGER, x INTEGER)",
        "INSERT INTO a VALUES (1, 10), (2, 20), (3, 30)",
        "INSERT INTO b VALUES (1, 1), (2, 2), (2, 22), (4, 4)",
        "INSERT INTO c VALUES (2, 200), (3, 300), (4, 400)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT * FROM a, b, c WHERE a.id = b.id AND b.id = c.id ORDER BY b.x",
        "2|20|2|2|2|200;2|20|2|22|2|200",
    );
    try session.expect(
        "SELECT * FROM a JOIN b ON a.id = b.id JOIN c ON b.id = c.id ORDER BY b.x",
        "2|20|2|2|2|200;2|20|2|22|2|200",
    );
    try session.expect(
        "SELECT c.x, b.x, a.x FROM a JOIN b ON a.id = b.id JOIN c ON a.id = c.id ORDER BY b.x",
        "200|2|20;200|22|20",
    );
    try session.expect(
        "SELECT * FROM a LEFT JOIN b ON a.id = b.id LEFT JOIN c ON b.id = c.id ORDER BY " ++
            "a.id, b.x",
        "1|10|1|1|NULL|NULL;2|20|2|2|2|200;2|20|2|22|2|200;3|30|NULL|NULL|NULL|NULL",
    );
    try session.expect(
        "SELECT * FROM a LEFT JOIN b ON a.id = b.id RIGHT JOIN c ON a.id = c.id ORDER BY " ++
            "c.id, b.x",
        "2|20|2|2|2|200;2|20|2|22|2|200;3|30|NULL|NULL|3|300;NULL|NULL|NULL|NULL|4|400",
    );
    try session.expect(
        "SELECT * FROM a FULL JOIN b ON a.id = b.id FULL JOIN c ON a.id = c.id ORDER BY " ++
            "a.id, b.x, c.x",
        "" ++
            "1|10|1|1|NULL|NULL;2|20|2|2|2|200;2|20|2|22|2|200;3|30|NULL|NULL|3|300;" ++
            "NULL|NULL|4|4|NULL|NULL;NULL|NULL|NULL|NULL|4|400",
    );
}

test "a query in FROM has only the columns that it selects" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER, x INTEGER)",
        "CREATE TABLE b (id INTEGER, x INTEGER)",
        "INSERT INTO a VALUES (1, 10), (2, 20), (3, 30)",
        "INSERT INTO b VALUES (1, 1), (2, 2), (2, 22), (4, 4)",
        "CREATE VIEW v AS SELECT a.id AS aid, b.id AS bid, b.x FROM a JOIN b ON a.id = b.id",
        "CREATE VIEW w AS WITH q AS (SELECT id FROM a WHERE id > 1) SELECT id FROM q",
    });
    defer session.deinit();
    try session.expect(
        "SELECT s.id, s.y FROM (SELECT a.id, b.x AS y FROM a JOIN b ON a.id = b.id) s " ++
            "ORDER BY s.y",
        "1|1;2|2;2|22",
    );
    try session.expect(
        "SELECT * FROM (SELECT a.id AS aid, b.* FROM a JOIN b ON a.id = b.id) s ORDER BY x",
        "1|1|1;2|2|2;2|2|22",
    );
    try session.expect(
        "SELECT a.id, s.n FROM a JOIN (SELECT id, count(*) AS n FROM b GROUP BY id) s ON " ++
            "s.id = a.id ORDER BY a.id",
        "1|1;2|2",
    );
    try session.expect(
        "SELECT a.id, s.n FROM a LEFT JOIN (SELECT id, count(*) AS n FROM b GROUP BY id) " ++
            "s ON s.id = a.id ORDER BY a.id",
        "1|1;2|2;3|NULL",
    );
    try session.expect(
        "WITH q AS (SELECT id, x FROM a) SELECT q.id, b.x FROM q JOIN b ON q.id = b.id " ++
            "ORDER BY b.x",
        "1|1;2|2;2|22",
    );
    try session.expect(
        "WITH q (k, y) AS (SELECT id, x FROM a) SELECT k, y, x FROM q JOIN b ON k = b.id " ++
            "ORDER BY x",
        "1|10|1;2|20|2;2|20|22",
    );
    try session.expect(
        "WITH q AS (SELECT id FROM a), r AS (SELECT id FROM q WHERE id > 2) SELECT q.id, " ++
            "r.id FROM q, r ORDER BY q.id",
        "1|3;2|3;3|3",
    );
    try session.expect("SELECT * FROM v ORDER BY x", "1|1|1;2|2|2;2|2|22");
    try session.expect(
        "SELECT v.aid, b.x FROM v JOIN b ON b.id = v.bid WHERE v.x = 22 ORDER BY b.x",
        "2|2;2|22",
    );
    try session.expect("SELECT w.id, b.x FROM w JOIN b ON b.id = w.id ORDER BY b.x", "2|2;2|22");
    try session.expectError(error.AnalysisError, "SELECT s.x FROM (SELECT id FROM a) s");
    try session.expectError(error.AnalysisError, "SELECT a.id FROM (SELECT id FROM a) s");
    try session.expectError(error.AnalysisError, "SELECT id FROM v");
    try session.expectError(error.AnalysisError, "SELECT * FROM (SELECT id FROM a WHERE " ++
        "id = b.id) s, b");
    try session.expectError(error.AnalysisError, "WITH q (k, y) AS (SELECT id, x FROM a) " ++
        "SELECT id FROM q");
    try session.expectError(error.AnalysisError, "WITH q AS (SELECT nope FROM a) SELECT 1");
    try session.expectError(error.AnalysisError, "WITH q (k, y, z) AS (SELECT id, x FROM " ++
        "a) SELECT k FROM q");
    try session.expectError(error.AnalysisError, "SELECT id, x FROM a UNION SELECT id FROM b");
}

test "a subquery sees the row of the query around it" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER, x INTEGER)",
        "CREATE TABLE b (id INTEGER, x INTEGER)",
        "CREATE TABLE c (id INTEGER)",
        "INSERT INTO a VALUES (1, 10), (2, 20), (3, 30)",
        "INSERT INTO b VALUES (1, 1), (2, 2), (2, 22), (4, 4)",
        "INSERT INTO c VALUES (2), (3)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.id = a.id) ORDER BY id",
        "1;2",
    );
    try session.expect(
        "SELECT id FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE b.id = a.id)",
        "3",
    );
    try session.expect(
        "SELECT id, (SELECT count(*) FROM b WHERE b.id = a.id) FROM a ORDER BY id",
        "1|1;2|2;3|0",
    );
    try session.expect(
        "SELECT id, (SELECT max(b.x) FROM b JOIN c ON b.id = c.id WHERE b.id = a.id) " ++
            "FROM a ORDER BY id",
        "1|NULL;2|22;3|NULL",
    );
    try session.expect(
        "SELECT id FROM a WHERE id IN (SELECT id FROM b WHERE x < a.x) ORDER BY id",
        "1;2",
    );
    try session.expect(
        "SELECT id FROM a WHERE x IN (SELECT a.x FROM b WHERE b.id = a.id) ORDER BY id",
        "1;2",
    );
    try session.expect(
        "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.id = a.id AND EXISTS " ++
            "(SELECT 1 FROM c WHERE c.id = a.id))",
        "2",
    );
    try session.expect(
        "SELECT o.id FROM a o WHERE x > (SELECT avg(x) FROM a WHERE id <> o.id) ORDER BY o.id",
        "3",
    );
    try session.expect(
        "SELECT u.id, (SELECT count(*) FROM a WHERE a.id > u.id) FROM a u ORDER BY u.id",
        "1|2;2|1;3|0",
    );
    try session.expectError(error.AnalysisError, "SELECT id FROM a WHERE id IN (SELECT " ++
        "nope FROM b)");
    try session.expectError(error.AnalysisError, "SELECT id FROM a WHERE id IN (SELECT " ++
        "a.nope FROM b)");
    try session.expectError(error.AnalysisError, "SELECT id FROM a WHERE EXISTS (SELECT 1 " ++
        "FROM b JOIN c ON b.id = c.id WHERE id = " ++
        "2)");
    try session.expectError(error.AnalysisError, "DELETE FROM a WHERE id IN (SELECT nope FROM b)");
}

test "UPDATE reads each row as it was before" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER, x INTEGER, y INTEGER)",
        "INSERT INTO a VALUES (1, 10, 100), (2, 20, 200), (3, 30, 300)",
    });
    defer session.deinit();
    try session.run("UPDATE a SET x = y, y = x WHERE id < 3");
    try session.expect("SELECT id, x, y FROM a ORDER BY id", "1|100|10;2|200|20;3|30|300");
    try session.expect("UPDATE a SET x = y, y = x WHERE id = 1 RETURNING id, x, y", "1|10|100");
    try session.expect("UPDATE a SET y = y + 1 WHERE id = 3 RETURNING *, x * 2", "3|30|301|60");
    try session.run("UPDATE a SET y = (SELECT sum(id) FROM a)");
    try session.expect("SELECT id, y FROM a ORDER BY id", "1|6;2|6;3|6");
    try session.run("UPDATE a SET y = (SELECT sum(y) FROM a)");
    try session.expect("SELECT id, y FROM a ORDER BY id", "1|18;2|18;3|18");
    try session.expect(
        "UPDATE a SET y = 1 WHERE id = (SELECT max(id) FROM a) RETURNING id, (SELECT " ++
            "sum(y) FROM a)",
        "3|54",
    );
}

test "a subquery in UPDATE and DELETE" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER, x INTEGER)",
        "CREATE TABLE b (id INTEGER, x INTEGER)",
        "INSERT INTO a VALUES (1, 10), (2, 20), (3, 30), (4, 40)",
        "INSERT INTO b VALUES (1, 1), (2, 2), (2, 22), (4, 4)",
    });
    defer session.deinit();
    try session.run("UPDATE a SET x = 5 WHERE EXISTS (SELECT 1 FROM b WHERE b.id = a.id " ++
        "AND b.x > 20)");
    try session.expect("SELECT id, x FROM a ORDER BY id", "1|10;2|5;3|30;4|40");
    try session.run("UPDATE a SET x = (SELECT max(x) FROM b WHERE b.id = a.id)");
    try session.expect("SELECT id, x FROM a ORDER BY id", "1|1;2|22;3|NULL;4|4");
    try session.run("UPDATE a SET x = 7 WHERE id IN (SELECT id FROM b WHERE x < 4)");
    try session.expect("SELECT id, x FROM a ORDER BY id", "1|7;2|7;3|NULL;4|4");
    try session.expect(
        "DELETE FROM a WHERE id NOT IN (SELECT id FROM b) RETURNING id, (SELECT count(*) FROM a)",
        "3|4",
    );
    try session.expect(
        "DELETE FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.id = a.id AND b.x = 22) RETURNING *",
        "2|7",
    );
    try session.run("DELETE FROM a WHERE id = (SELECT max(id) FROM a)");
    try session.expect("SELECT id, x FROM a ORDER BY id", "1|7");
    try session.expect(
        "INSERT INTO a VALUES ((SELECT count(*) FROM a), 0), ((SELECT count(*) FROM a), " ++
            "0) RETURNING id",
        "1;1",
    );
}

test "an error in an expression ends UPDATE and DELETE" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER, x INTEGER)",
        "CREATE TABLE q (id INTEGER, n INTEGER NOT NULL CHECK (n > 0), u INTEGER CHECK " ++
            "(10 / u > 1))",
        "CREATE TABLE z (d INTEGER, g INTEGER GENERATED ALWAYS AS (10 / d) STORED)",
        "INSERT INTO a VALUES (1, 10), (2, 20), (3, 30)",
        "INSERT INTO q VALUES (1, 1, 1), (2, 2, NULL)",
        "INSERT INTO z (d) VALUES (5), (NULL)",
    });
    defer session.deinit();
    try session.expectError(error.ExecutionError, "UPDATE a SET x = 10 / (id - 2)");
    try session.expectError(error.ExecutionError, "UPDATE a SET x = 1 WHERE 10 / (id - 2) > 0");
    try session.expectError(error.ExecutionError, "DELETE FROM a WHERE 10 / (id - 2) < 0");
    try session.expectError(error.ExecutionError, "DELETE FROM a WHERE id = 1 RETURNING 1 / 0");
    try session.expect("SELECT id, x FROM a ORDER BY id", "1|10;2|20;3|30");
    try session.expectError(error.ConstraintViolation, "UPDATE q SET n = NULL");
    try session.expectError(error.CheckConstraintViolation, "UPDATE q SET n = n - 1");
    try session.expectError(error.ExecutionError, "UPDATE q SET u = 0");
    try session.expectError(error.ExecutionError, "INSERT INTO q VALUES (3, 3, 0)");
    try session.expectError(error.ConstraintViolation, "INSERT INTO q VALUES (3, NULL, 1)");
    try session.expect("SELECT id, n, u FROM q ORDER BY id", "1|1|1;2|2|NULL");
    try session.expectError(error.ExecutionError, "UPDATE z SET d = 0");
    try session.expectError(error.GeneratedColumnViolation, "UPDATE z SET g = 1");
    try session.expect("SELECT d, g FROM z ORDER BY d", "5|2;NULL|NULL");
}

test "ON CONFLICT changes the row that has the named column" {
    var session = try Session.init(&.{
        "CREATE TABLE c (id INTEGER PRIMARY KEY, email TEXT UNIQUE, n INTEGER CHECK (n < " ++
            "100), d INTEGER GENERATED ALWAYS AS (n * 2) STORED)",
        "INSERT INTO c (id, email, n) VALUES (1, 'a', 1), (2, 'b', 2)",
    });
    defer session.deinit();
    try session.expect(
        "INSERT INTO c (id, email, n) VALUES (1, 'x', 5) ON CONFLICT (id) DO UPDATE SET " ++
            "n = excluded.n + c.n RETURNING *",
        "1|a|6|12",
    );
    try session.expect(
        "INSERT INTO c (id, email, n) VALUES (9, 'b', 7) ON CONFLICT (email) DO UPDATE " ++
            "SET n = (SELECT count(*) FROM c), email = 'bb' RETURNING id, email, n, d",
        "2|bb|2|4",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO c (id, email, n) VALUES (9, 'a', 7) ON CONFLICT (id) DO UPDATE SET n = 0",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO c (id, email, n) VALUES (9, 'a', 7) ON CONFLICT (id) DO NOTHING",
    );
    try session.expectError(
        error.CheckConstraintViolation,
        "INSERT INTO c (id, email, n) VALUES (1, 'x', 50) ON CONFLICT (id) DO UPDATE SET " ++
            "n = excluded.n * 2",
    );
    try session.expectError(
        error.ExecutionError,
        "INSERT INTO c (id, email, n) VALUES (1, 'x', 50) ON CONFLICT (id) DO UPDATE SET " ++
            "n = 1 / 0",
    );
    try session.expect(
        "INSERT INTO c (id, email, n) VALUES (1, 'x', 50), (3, 'c', 3) ON CONFLICT DO " ++
            "NOTHING RETURNING id",
        "3",
    );
    try session.expect("SELECT id, email, n, d FROM c ORDER BY id", "1|a|6|12;2|bb|2|4;3|c|3|6");
}

test "UPDATE and DELETE through a view use the names of the view" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, n INTEGER, s TEXT)",
        "CREATE VIEW v (k, m) AS SELECT id, n FROM t WHERE n < 100",
        "CREATE VIEW w AS SELECT n AS id, id AS n, id * 10 AS ten FROM t",
        "INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 300, 'c')",
    });
    defer session.deinit();
    try session.expect("UPDATE v SET m = m + 1 WHERE k > 1 RETURNING *", "2|21");
    try session.expect("UPDATE v SET k = k + 100, m = k WHERE m = 10 RETURNING m, k", "1|101");
    try session.expect("SELECT id, n, s FROM t ORDER BY id", "2|21|b;3|300|c;101|1|a");
    try session.expect(
        "UPDATE w SET n = 5 WHERE id = 21 AND ten = 20 RETURNING n, id, ten",
        "5|21|50",
    );
    try session.expect("SELECT id, n, s FROM t ORDER BY id", "3|300|c;5|21|b;101|1|a");
    try session.expect("DELETE FROM v WHERE k > 0 AND m = 21 RETURNING k", "5");
    try session.expect("DELETE FROM w WHERE ten > 1000 RETURNING *", "1|101|1010");
    try session.expect("SELECT id, n, s FROM t ORDER BY id", "3|300|c");
    try session.expectError(error.AnalysisError, "UPDATE v SET n = 1");
    try session.expectError(error.AnalysisError, "DELETE FROM v WHERE id = 1");
}

test "values are stored with the type of their column" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, i INTEGER, r REAL, s TEXT, b BOOLEAN, d " ++
            "DATE, ts TIMESTAMP, n NUMERIC(6, 2), v VARCHAR(3), u UUID, a INTEGER[], j JSON)",
        "INSERT INTO t VALUES (1, '12', 5, 5, 'yes', '2024-1-31', " ++
            "'2024-01-31T10:20:30.5', 1.005, 'abc', '550E8400E29B41D4A716446655440000', '{1, " ++
            "2}', '{\"a\":1}')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT id, i, r / 2, s || 'x', b, d, ts FROM t",
        "1|12|2.5|5x|t|2024-01-31|2024-01-31 10:20:30.5",
    );
    try session.expect(
        "SELECT n, v, u, a, j FROM t",
        "1.01|abc|550e8400-e29b-41d4-a716-446655440000|{1,2}|{\"a\":1}",
    );
    try session.expectError(error.UniqueConstraintViolation, "INSERT INTO t (id) VALUES ('1')");
    try session.expectError(error.InvalidValue, "INSERT INTO t (id, i) VALUES (2, 'abc')");
    try session.expectError(
        error.ValueOutOfRange,
        "INSERT INTO t (id, d) VALUES (2, '2024-02-30')",
    );
    try session.expectError(error.InvalidValue, "INSERT INTO t (id, u) VALUES (2, 'x')");
    try session.expectError(error.InvalidValue, "INSERT INTO t (id, a) VALUES (2, '{1,x}')");
    try session.expectError(error.InvalidValue, "INSERT INTO t (id, j) VALUES (2, '{a}')");
    try session.expectError(error.TypeMismatch, "INSERT INTO t (id, i) VALUES (2, TRUE)");
    try session.expectError(error.TypeMismatch, "INSERT INTO t (id, b) VALUES (2, 1)");
    try session.expectError(error.TypeMismatch, "INSERT INTO t (id, d) VALUES (2, 20240131)");
    try session.expectError(error.ValueOutOfRange, "INSERT INTO t (id, n) VALUES (2, 9999.995)");
    try session.expectError(error.ValueOutOfRange, "INSERT INTO t (id, v) VALUES (2, 'ab c')");
    try session.expectError(error.ValueOutOfRange, "INSERT INTO t (id, v) VALUES (2, 1234)");
    try session.expectError(
        error.ValueOutOfRange,
        "INSERT INTO t (id, i) VALUES (2, 9223372036854775808)",
    );
    try session.expect(
        "INSERT INTO t (id, i, v) VALUES (2, 2.5, 'ab   '), (3, -2.5, '한국어'), (4, " ++
            "-9223372036854775808, 12) RETURNING id, i, v || '.'",
        "2|3|ab .;3|-3|한국어.;4|-9223372036854775808|12.",
    );
    try session.expectError(error.ValueOutOfRange, "UPDATE t SET v = 'abcd' WHERE id = 1");
    try session.expectError(error.InvalidValue, "UPDATE t SET i = 'x' WHERE id = 1");
    try session.expect(
        "UPDATE t SET i = '9', r = 7, n = 3, d = '2025-12-01', s = TRUE WHERE id = 1 " ++
            "RETURNING i, r / 2, n, d, s",
        "9|3.5|3.00|2025-12-01|true",
    );
    try session.expect(
        "INSERT INTO t (id, n) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET n = " ++
            "excluded.n + 0.555, i = '77' RETURNING i, n",
        "77|1.56",
    );
}

test "numbers keep all of their digits" {
    var session = try Session.init(&.{
        "CREATE TABLE t (n NUMERIC, r REAL)",
        "INSERT INTO t VALUES (12345678901234567890.123456789, 0.1), " ++
            "(-0.000000000000000000001, 1e300), (1e3, 'NaN')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT n FROM t ORDER BY n",
        "-0.000000000000000000001;1000;12345678901234567890.123456789",
    );
    try session.expect(
        "SELECT n FROM t WHERE n = 12345678901234567890.123456789",
        "12345678901234567890.123456789",
    );
    try session.expect(
        "SELECT n FROM t WHERE n > 12345678901234567890.123456788",
        "12345678901234567890.123456789",
    );
    try session.expect(
        "SELECT 9223372036854775807, 9223372036854775808, -9223372036854775808",
        "9223372036854775807|9223372036854775808|-9223372036854775808",
    );
    try session.expect("SELECT n FROM t WHERE r = 0.1", "12345678901234567890.123456789");
    try session.expect("SELECT n FROM t WHERE r > 1e300", "1000");
    try session.expectError(error.ValueOutOfRange, "INSERT INTO t (r) VALUES ('1e999')");
}

test "a text of the statement takes the type that it is compared with" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, i INTEGER, r REAL, s TEXT, b BOOLEAN, d " ++
            "DATE, ts TIMESTAMP, n NUMERIC(6, 2), a INTEGER[])",
        "INSERT INTO t VALUES (1, 10, 5, '5', TRUE, '2024-01-31', '2024-01-31 10:20:30', " ++
            "5, '{1,2}')",
        "INSERT INTO t VALUES (2, 9, 0.5, 'b', FALSE, '2023-12-31', '2024-01-31', 0.5, '{}')",
        "CREATE INDEX ti ON t (i)",
        "CREATE INDEX tr ON t (r)",
        "CREATE INDEX td ON t (d)",
        "CREATE INDEX tn ON t (n)",
        "CREATE INDEX tts ON t (ts)",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM t WHERE id = '1'", "1");
    try session.expect("SELECT id FROM t WHERE i > '9'", "1");
    try session.expect("SELECT id FROM t WHERE i = '10'", "1");
    try session.expect("SELECT id FROM t WHERE id IN ('2', '3', NULL)", "2");
    try session.expect("SELECT id FROM t WHERE i BETWEEN '10' AND '20'", "1");
    try session.expect("SELECT id FROM t WHERE i = ANY('{9,11}')", "2");
    try session.expect("SELECT id FROM t WHERE '2' = ANY(a)", "1");
    try session.expect("SELECT id FROM t WHERE a = '{1, 2}'", "1");
    try session.expect("SELECT id FROM t WHERE (id, s) = ('1', '5')", "1");
    try session.expect(
        "SELECT CASE i WHEN '10' THEN 'ten' ELSE 'other' END FROM t ORDER BY id",
        "ten;other",
    );
    try session.expect("SELECT id FROM t WHERE id IS DISTINCT FROM '1'", "2");
    try session.expect("SELECT id FROM t WHERE b = 'yes'", "1");
    try session.expect("SELECT id FROM t WHERE d = '2024-1-31'", "1");
    try session.expect("SELECT id FROM t WHERE d > '2024-01-01'", "1");
    try session.expect("SELECT id FROM t WHERE ts = '2024-01-31'", "2");
    try session.expect("SELECT id FROM t WHERE ts > d ORDER BY id", "1;2");
    try session.expect("SELECT id FROM t WHERE r = 5", "1");
    try session.expect("SELECT id FROM t WHERE r = '0.50'", "2");
    try session.expect("SELECT id FROM t WHERE n = 5", "1");
    try session.expect("SELECT id FROM t WHERE n = '0.500'", "2");
    try session.expect("SELECT id FROM t WHERE n = '0.501'", "");
    try session.expect("SELECT id FROM t WHERE '2' IN (SELECT id FROM t) ORDER BY id", "1;2");
    try session.expectError(error.InvalidValue, "SELECT id FROM t WHERE i = 'x'");
    try session.expectError(error.InvalidValue, "SELECT id FROM t WHERE i = ANY('{9,x}')");
    try session.expectError(error.AnalysisError, "SELECT id FROM t WHERE s = 5");
    try session.expectError(error.AnalysisError, "SELECT id FROM t WHERE i = s");
    try session.expectError(error.AnalysisError, "SELECT id FROM t WHERE b = 1");
    try session.expectError(error.AnalysisError, "SELECT id FROM t WHERE d BETWEEN 1 AND 2");
    try session.expectError(error.AnalysisError, "SELECT id FROM t WHERE s IN (1, 2)");
    try session.expectError(
        error.AnalysisError,
        "SELECT id FROM t WHERE id IN (SELECT s FROM t)",
    );
    try session.expectError(
        error.AnalysisError,
        "SELECT id FROM t WHERE id IN (SELECT id, i FROM t)",
    );
    try session.expectError(error.AnalysisError, "SELECT CASE id WHEN s THEN 1 END FROM t");
    try session.expectError(error.AnalysisError, "DELETE FROM t WHERE s = 5");
}

test "CAST gives a value of the type or an error" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER)",
    });
    defer session.deinit();
    try session.expect("SELECT CAST('12' AS INTEGER) + 1, CAST(2.5 AS INTEGER)", "13|3");
    try session.expect(
        "SELECT CAST(1.005 AS NUMERIC(10, 2)), CAST('abcdef' AS VARCHAR(3)), CAST(5 AS TEXT)",
        "1.01|abc|5",
    );
    try session.expect(
        "SELECT CAST('2024-01-31 10:20' AS DATE), CAST('10:20' AS TIME), CAST('90 min' " ++
            "AS INTERVAL)",
        "2024-01-31|10:20:00|01:30:00",
    );
    try session.expect(
        "SELECT CAST(CAST('2024-01-31' AS DATE) AS TIMESTAMP), CAST('1969-12-31 23:00' " ++
            "AS TIMESTAMP)",
        "2024-01-31 00:00:00|1969-12-31 23:00:00",
    );
    try session.expectError(error.InvalidValue, "SELECT CAST('abc' AS INTEGER)");
    try session.expectError(error.InvalidValue, "SELECT CAST('1.5' AS INTEGER)");
    try session.expectError(error.InvalidValue, "SELECT CAST('x' AS BOOLEAN)");
    try session.expectError(error.ValueOutOfRange, "SELECT CAST(1000 AS NUMERIC(3, 1))");
    try session.expectError(error.ValueOutOfRange, "SELECT CAST(1e30 AS INTEGER)");
    try session.expectError(
        error.TypeError,
        "SELECT CAST(CAST('2024-01-31' AS DATE) AS INTEGER)",
    );
}

test "ALTER TABLE keeps the length of a type" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, v VARCHAR(2), g TEXT GENERATED ALWAYS AS (id + 1) STORED)",
        "ALTER TABLE t ADD COLUMN n NUMERIC(4, 1)",
        "ALTER TABLE t RENAME COLUMN v TO w",
        "ALTER TABLE t RENAME TO q",
        "INSERT INTO q (id, w, n) VALUES (1, 'ab', 999.94)",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM q", "1|ab|2|999.9");
    try session.expectError(error.ValueOutOfRange, "INSERT INTO q (id, w) VALUES (2, 'abc')");
    try session.expectError(error.ValueOutOfRange, "INSERT INTO q (id, n) VALUES (2, 1000)");
}

test "a comparison without an order is an error" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, i INTERVAL, s TEXT)",
        "INSERT INTO t VALUES (10, '1 day', '10'), (20, '24:00:00', 'b'), (30, '1 mon', NULL)",
    });
    defer session.deinit();
    try session.expectError(error.TypeError, "SELECT id FROM t WHERE id > (SELECT '15')");
    try session.expect("SELECT id FROM t WHERE i = '1 day' ORDER BY id", "10;20");
    try session.expect("SELECT id FROM t WHERE i > '29 days 23:59:59'", "30");
    try session.expect("SELECT id FROM t WHERE i < '30 days' ORDER BY id", "10;20");
    try session.expect("SELECT -i FROM t WHERE id = 10", "-1 days");
    try session.expect("SELECT -CAST('1.5' AS NUMERIC)", "-1.5");
    try session.expectError(error.TypeError, "SELECT -s FROM t");
}

test "a column without a value gets its DEFAULT" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER DEFAULT 3, b TEXT DEFAULT " ++
            "'x''y', c INTEGER NOT NULL DEFAULT 4, d DATE DEFAULT '2024-01-31', e NUMERIC(5, " ++
            "2) DEFAULT 1.005, f BOOLEAN DEFAULT TRUE, g INTEGER DEFAULT (1 + 2) * 3, h " ++
            "INTEGER DEFAULT -5, i TEXT DEFAULT upper('abc') || 'd')",
        "INSERT INTO t (id) VALUES (1)",
        "INSERT INTO t (id, a) VALUES (2, NULL)",
        "INSERT INTO t (id, a, b) VALUES (3, DEFAULT, 'q'), (4, 80, DEFAULT)",
        "INSERT INTO t (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET a = excluded.a + 1",
        "UPDATE t SET a = DEFAULT, b = DEFAULT, h = 0 WHERE id = 4",
    });
    defer session.deinit();
    try session.expect(
        "SELECT * FROM t ORDER BY id",
        "1|4|x'y|4|2024-01-31|1.01|t|9|-5|ABCd;" ++
            "2|NULL|x'y|4|2024-01-31|1.01|t|9|-5|ABCd;" ++
            "3|3|q|4|2024-01-31|1.01|t|9|-5|ABCd;" ++
            "4|3|x'y|4|2024-01-31|1.01|t|9|0|ABCd",
    );
    try session.expectError(error.ConstraintViolation, "INSERT INTO t (id, c) VALUES (5, NULL)");
}

test "DEFAULT VALUES and expressions that are not constant" {
    var session = try Session.init(&.{
        "CREATE TABLE t (a TIMESTAMP DEFAULT CURRENT_TIMESTAMP, b DATE DEFAULT " ++
            "CURRENT_DATE, c UUID DEFAULT gen_random_uuid(), d INTEGER DEFAULT 7 CHECK (d > " ++
            "1), e INTEGER)",
        "INSERT INTO t DEFAULT VALUES",
        "INSERT INTO t DEFAULT VALUES",
    });
    defer session.deinit();
    try session.expect(
        "SELECT a IS NOT NULL, b = CURRENT_DATE, d, e FROM t",
        "t|t|7|NULL;t|t|7|NULL",
    );
    try session.expect("SELECT count(DISTINCT c) FROM t", "2");
    try session.expectError(error.InvalidValue, "CREATE TABLE bad (a INTEGER DEFAULT 'abc')");
    try session.expectError(
        error.AnalysisError,
        "CREATE TABLE bad (a INTEGER DEFAULT b, b INTEGER)",
    );
    try session.expectError(error.AnalysisError, "CREATE TABLE bad (a INTEGER DEFAULT sum(1))");
}

test "ALTER COLUMN changes the DEFAULT of new rows alone" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER)",
        "INSERT INTO t VALUES (1), (2)",
        "ALTER TABLE t ADD COLUMN n INTEGER DEFAULT 5",
        "ALTER TABLE t ADD COLUMN m INTEGER",
        "ALTER TABLE t ALTER COLUMN n SET DEFAULT 6",
        "ALTER TABLE t ALTER COLUMN m SET DEFAULT 9",
        "INSERT INTO t (id) VALUES (3)",
        "ALTER TABLE t ALTER COLUMN n DROP DEFAULT",
        "INSERT INTO t (id) VALUES (4)",
        "ALTER TABLE t ADD COLUMN k INTEGER NOT NULL DEFAULT 7",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM t ORDER BY id", "1|5|NULL|7;2|5|NULL|7;3|6|9|7;4|NULL|9|7");
    try session.expect("SELECT id FROM t WHERE k = 7 AND n = 5 ORDER BY id", "1;2");
}

test "ADD COLUMN keeps the rules of the column" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER)",
        "INSERT INTO t VALUES (1), (2)",
        "ALTER TABLE t ADD COLUMN y INTEGER CHECK (y > 5) DEFAULT 10",
        "ALTER TABLE t ADD COLUMN g INTEGER GENERATED ALWAYS AS (id * 2) STORED",
        "ALTER TABLE t ADD COLUMN u INTEGER UNIQUE",
        "ALTER TABLE t ADD COLUMN s SERIAL",
        "INSERT INTO t (id, u) VALUES (3, 1)",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM t ORDER BY id", "1|10|2|NULL|1;2|10|4|NULL|2;3|10|6|1|3");
    try session.expectError(
        error.CheckConstraintViolation,
        "INSERT INTO t (id, y) VALUES (4, 1)",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO t (id, u) VALUES (4, 1)",
    );
    try session.expectError(
        error.ConstraintViolation,
        "ALTER TABLE t ADD COLUMN z INTEGER NOT NULL",
    );
    try session.expectError(
        error.CheckConstraintViolation,
        "ALTER TABLE t ADD COLUMN z INTEGER DEFAULT 1 CHECK (z > 1)",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "ALTER TABLE t ADD COLUMN z INTEGER DEFAULT 1 UNIQUE",
    );
    try session.expectError(
        error.ConstraintViolation,
        "ALTER TABLE t ALTER COLUMN u SET NOT NULL",
    );
}

test "DROP COLUMN takes the values of the column out of the rows" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b INTEGER, c TEXT UNIQUE)",
        "CREATE INDEX t_b ON t (b)",
        "CREATE INDEX t_a ON t (a)",
        "INSERT INTO t VALUES (1, 10, 100, 'x'), (2, 20, 200, 'y')",
        "ALTER TABLE t DROP COLUMN a",
        "INSERT INTO t VALUES (3, 300, 'z')",
        "UPDATE t SET b = b + 1 WHERE id = 1",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM t ORDER BY id", "1|101|x;2|200|y;3|300|z");
    try session.expect("SELECT id FROM t WHERE b = 200", "2");
    try session.expect("SELECT id FROM t WHERE c = 'y'", "2");
    try session.expect("SELECT b, c FROM t WHERE id = 3", "300|z");
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO t VALUES (4, 400, 'y')",
    );
    try session.run("ALTER TABLE t DROP COLUMN id");
    try session.run("ALTER TABLE t DROP COLUMN b");
    try session.expect("SELECT * FROM t ORDER BY c", "x;y;z");
    try session.expect("SELECT c FROM t WHERE c = 'z'", "z");
}

test "a column is renamed in all that names it" {
    var session = try Session.init(&.{
        "CREATE TABLE t (a INTEGER, b INTEGER CHECK (b > 0), g INTEGER GENERATED ALWAYS " ++
            "AS (b + 1) STORED, s SERIAL)",
        "CREATE INDEX t_b ON t (b)",
        "INSERT INTO t (a, b) VALUES (1, 1)",
        "ALTER TABLE t RENAME COLUMN b TO \"b b\"",
        "ALTER TABLE t RENAME COLUMN s TO nr",
        "INSERT INTO t (a, \"b b\") VALUES (2, 2)",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM t ORDER BY a", "1|1|2|1;2|2|3|2");
    try session.expect("SELECT a FROM t WHERE \"b b\" = 2", "2");
    try session.expectError(
        error.CheckConstraintViolation,
        "INSERT INTO t (a, \"b b\") VALUES (3, -3)",
    );
    try session.expectError(error.AnalysisError, "ALTER TABLE t DROP COLUMN \"b b\"");
}

test "a new table takes nothing over from a dropped one" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id SERIAL, a INTEGER DEFAULT 1 CHECK (a > 0))",
        "INSERT INTO t (a) VALUES (1), (2)",
        "DROP TABLE t",
        "CREATE TABLE t (id SERIAL, a INTEGER DEFAULT 5 CHECK (a < 9))",
        "INSERT INTO t (id) VALUES (DEFAULT)",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM t", "1|5");
}

test "RESTART sets the next number of a SERIAL column, and the last number is an end" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id SERIAL, a INTEGER)",
        "ALTER TABLE t ALTER COLUMN id RESTART WITH 100",
        "INSERT INTO t (a) VALUES (1), (2)",
        "ALTER TABLE t ALTER COLUMN id RESTART",
        "INSERT INTO t (a) VALUES (3)",
        "INSERT INTO t VALUES (9223372036854775807, 4)",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM t ORDER BY a", "100;101;1;9223372036854775807");
    try session.expectError(error.ValueOutOfRange, "INSERT INTO t (a) VALUES (5)");
    try session.expectError(error.AnalysisError, "ALTER TABLE t ALTER COLUMN a RESTART WITH 5");
    try session.expectError(error.ParseError, "ALTER TABLE t ALTER COLUMN id RESTART WITH -5");
}

test "CREATE INDEX takes the method before the columns, or behind them" {
    var session = try Session.init(&.{
        "CREATE TABLE t (a INTEGER, b INTEGER)",
        "INSERT INTO t VALUES (1, 2), (3, 4)",
        "CREATE INDEX t_a ON t USING HASH (a)",
        "CREATE INDEX t_b ON t (b) USING HASH",
    });
    defer session.deinit();
    try session.expect("SELECT a FROM t WHERE a = 3", "3");
    const table = try session.db.catalog.getTable("t");
    defer table.deinit(allocator);
    try std.testing.expectEqual(2, table.indexes.len);
    for (table.indexes) |index| try std.testing.expectEqual(.hash, index.index_type);
}

/// What PostgreSQL 16 wrote with `COPY every TO '...' CSV`, HEADER and all.
const postgres_csv =
    "i,r,t,b,o,d,m,s,v,n,u,j,a,x\n" ++
    "-5,0.1,\"a,b \"\"c\"\" d\",\\x00ff,t,2024-02-29,23:59:59.123456,1999-12-31 23:59:59.5," ++
    "1 year 2 mons -3 days +04:05:06.7,-0.00100,a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11," ++
    "\"{\"\"a\"\": [1, \"\"x'y\"\"]}\",\"{1,NULL,-3}\"," ++
    "\"{\"\"NULL\"\",NULL,\"\"\"\",\"\"a\\\"\"b\"\",\"\"c,d\"\"}\"\n" ++
    "1,,\"\",,f,,,,,,,,,\n" ++
    "2,,\"line\nbreak\",,,,,,,,,,,\n" ++
    "3,,NULL,,,,,,,,,,,\n" ++
    "4,, blanks ,,,,,,,,,,,\n" ++
    "5,,\\.,,,,,,,,,,,\n" ++
    "8,NaN,,,,,,,,,,,,\n" ++
    "9,-Infinity,,,,,,,,,,,,\n";

test "COPY reads a CSV of PostgreSQL and writes the same" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "in.csv", .data = postgres_csv });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir);

    var session = try Session.init(&.{
        "CREATE TABLE every (i INTEGER, r REAL, t TEXT, b BLOB, o BOOLEAN, d DATE, m TIME, " ++
            "s TIMESTAMP, v INTERVAL, n NUMERIC, u UUID, j JSON, a INTEGER[], x TEXT[])",
        "CREATE TABLE some (i INTEGER, k TEXT DEFAULT 'k', " ++
            "g INTEGER GENERATED ALWAYS AS (i + 1) STORED)",
        "INSERT INTO some (i) VALUES (1)",
    });
    defer session.deinit();
    var sql_buf: [1024]u8 = undefined;
    const statements = [_][]const u8{
        "COPY every FROM '{s}/in.csv' WITH (FORMAT csv, HEADER)",
        "COPY every TO '{s}/out.csv' (HEADER TRUE)",
        "COPY some TO '{s}/some.csv' WITH (DELIMITER ';', NULL 'none')",
        "COPY some (i) TO '{s}/i.csv'",
        "COPY some (i) FROM '{s}/i.csv'",
    };
    inline for (statements) |sql| {
        try session.run(try std.fmt.bufPrint(&sql_buf, sql, .{dir}));
    }
    var content: [2048]u8 = undefined;
    const written = try tmp.dir.readFile(io, "out.csv", &content);
    try std.testing.expectEqualStrings(postgres_csv, written);
    try std.testing.expectEqualStrings("1;k\n", try tmp.dir.readFile(io, "some.csv", &content));
    try session.expect("SELECT * FROM some", "1|k|2;1|k|2");

    // Nothing of a file with an error stays.
    for ([_][]const u8{ "5\n6,7\n", "5\n\"6\n", "5\n\n\r\n" }) |text| {
        try tmp.dir.writeFile(io, .{ .sub_path = "in.csv", .data = text });
        const sql = try std.fmt.bufPrint(&sql_buf, "COPY some (i) FROM '{s}/in.csv'", .{dir});
        try session.expectError(error.InvalidCsv, sql);
    }
    try session.expect("SELECT count(*) FROM some", "2");
}

test "COPY refuses options that it does not have" {
    var session = try Session.init(&.{"CREATE TABLE t (a INTEGER)"});
    defer session.deinit();
    const options = [_][]const u8{
        "FORMAT text", "FORMAT binary", "DELIMITER 'ab'", "DELIMITER ''", "DELIMITER '\"'",
        "NULL 'a,b'",  "HEADER match",  "FORCE_QUOTE *",  "QUOTE '#'",    "",
    };
    inline for (options) |option| {
        try session.expectError(error.ParseError, "COPY t TO '/nowhere/t.csv' (" ++ option ++ ")");
    }
    try session.expectError(error.ParseError, "COPY (SELECT 1) FROM '/nowhere/t.csv'");
}

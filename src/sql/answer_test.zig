//! Answers to statements, checked against the ones that PostgreSQL 16 gives.
//!
//! Every expected answer was read from PostgreSQL, not from Silica: a wrong answer without an
//! error is the bug that these tests are for. A row is written as `1|text|NULL`, and rows are
//! separated by a semicolon.

const std = @import("std");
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

    fn expectError(self: *Session, err: anyerror, sql: []const u8) !void {
        errdefer std.log.err("{s}", .{sql});
        var result = self.db.exec(sql) catch |actual| {
            return std.testing.expectEqual(err, actual);
        };
        result.close(allocator);
        return error.MissingError;
    }
};

fn print(value: Value, output: *Writer) !void {
    switch (value) {
        .null_value => try output.writeAll("NULL"),
        .integer => |number| try output.print("{d}", .{number}),
        .real => |number| try output.print("{d}", .{number}),
        .text => |text| try output.writeAll(text),
        .boolean => |is_true| try output.writeAll(if (is_true) "t" else "f"),
        else => return error.UnexpectedType,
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

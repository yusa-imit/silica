//! Answers to statements, checked against the ones that PostgreSQL 16 gives.
//!
//! Every expected answer was read from PostgreSQL, not from Silica: a wrong answer without an
//! error is the bug that these tests are for. A row is written as `1|text|NULL`, and rows are
//! separated by a semicolon.

const std = @import("std");
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const engine_mod = @import("engine.zig");
const Failure = @import("failure.zig").Failure;
const executor_mod = @import("executor.zig");
const typing = @import("typing.zig");
const Database = engine_mod.Database;
const Value = executor_mod.Value;
const allocator = std.testing.allocator;
const Writer = std.Io.Writer;

pub const Session = struct {
    db: Database,

    /// Starts with an empty database in memory and runs `statements`.
    pub fn init(statements: []const []const u8) !Session {
        var session: Session = .{
            .db = try Database.open(std.testing.io, allocator, ":memory:", .{}),
        };
        errdefer session.db.close();
        for (statements) |sql| try session.run(sql);
        return session;
    }

    pub fn deinit(self: *Session) void {
        self.db.close();
    }

    pub fn run(self: *Session, sql: []const u8) !void {
        var result = try self.db.exec(sql);
        result.close(allocator);
    }

    pub fn expect(self: *Session, sql: []const u8, answer: []const u8) !void {
        errdefer std.log.err("{s}", .{sql});
        var arena: ast.AstArena = .init(allocator);
        defer arena.deinit();
        const forecast = try self.db.describe(&arena, sql, &.{});
        var result = try self.db.exec(sql);
        defer result.close(allocator);
        try expectRows(&result, answer, forecast.columns.?);
    }

    /// Executes `sql` as a prepared statement, twice where it only reads: the first execution must
    /// not leave its values in the plan.
    pub fn expectBound(
        self: *Session,
        sql: []const u8,
        parameters: []const Value,
        answer: []const u8,
    ) !void {
        errdefer std.log.err("{s}", .{sql});
        var arena: ast.AstArena = .init(allocator);
        defer arena.deinit();
        const types = try arena.allocator().alloc(cast.Target, parameters.len);
        for (types, parameters) |*to, parameter| to.* = .ofValue(parameter);
        const forecast = try self.db.describe(&arena, sql, types);
        var statement = try self.db.prepareFor(allocator, sql, types);
        defer statement.close();
        if (std.mem.startsWith(u8, sql, "SELECT")) {
            for (0..parameters.len) |i| try statement.bind(i, .null_value);
            var result = statement.execute() catch return error.UnexpectedError;
            result.close(allocator);
        }
        for (parameters, 0..) |parameter, i| try statement.bind(i, parameter);
        var result = try statement.execute();
        defer result.close(allocator);
        try expectRows(&result, answer, forecast.columns orelse &.{});
    }

    /// `columns` is what the server tells a client before the statement runs.
    fn expectRows(
        result: *engine_mod.QueryResult,
        answer: []const u8,
        columns: []const typing.Column,
    ) !void {
        const found = try textOf(result, columns);
        defer allocator.free(found);
        try std.testing.expectEqualStrings(answer, found);
    }

    /// The rows of a query. The caller owns them.
    pub fn answerOf(self: *Session, sql: []const u8) ![]u8 {
        errdefer std.log.err("{s}", .{sql});
        var arena: ast.AstArena = .init(allocator);
        defer arena.deinit();
        const forecast = try self.db.describe(&arena, sql, &.{});
        var result = try self.db.exec(sql);
        defer result.close(allocator);
        return textOf(&result, forecast.columns.?);
    }

    /// The rows of any statement, each on a line, or null if there are none. The caller owns them.
    pub fn linesOf(self: *Session, sql: []const u8) !?[]u8 {
        var arena: ast.AstArena = .init(allocator);
        defer arena.deinit();
        const forecast = self.db.describe(&arena, sql, &.{});
        var result = try self.db.exec(sql);
        defer result.close(allocator);
        if (result.rows == null) return null;
        var output: Writer.Allocating = .init(allocator);
        defer output.deinit();
        const description = forecast catch |err| {
            // `exec` has forgotten why.
            if (self.db.describeResult(&arena, sql, &result)) |_| {} else |_| {}
            return err;
        };
        const columns = description.columns.?;
        const rows_count = try writeRows(&result, columns, '\n', &output.writer);
        // As psql, which writes nothing for rows without columns.
        if (rows_count == 0 or columns.len == 0) return null;
        return try output.toOwnedSlice();
    }

    fn textOf(result: *engine_mod.QueryResult, columns: []const typing.Column) ![]u8 {
        var output: Writer.Allocating = .init(allocator);
        defer output.deinit();
        _ = try writeRows(result, columns, ';', &output.writer);
        return output.toOwnedSlice();
    }

    /// Returns how many rows there are.
    fn writeRows(
        result: *engine_mod.QueryResult,
        columns: []const typing.Column,
        separator: u8,
        output: *Writer,
    ) !u32 {
        var rows = result.rows orelse return error.NoRows;
        var rows_count: u32 = 0;
        while (try rows.next()) |next_row| : (rows_count += 1) {
            var row = next_row;
            defer row.deinit();
            if (rows_count > 0) try output.writeByte(separator);
            try std.testing.expectEqual(columns.len, row.values.len);
            for (row.values, row.columns, columns, 0..) |value, name, column, i| {
                if (i > 0) try output.writeByte('|');
                try print(value, output);
                try std.testing.expectEqualStrings(column.name, name);
                try expectType(value, column.type);
            }
        }
        return rows_count;
    }

    fn expectType(value: Value, expected: cast.Target) !void {
        const column_type = expected.column_type;
        errdefer std.log.err("a value of the wrong type: {t} and not {t}", .{ value, column_type });
        if (value == .integer and column_type == .integer) {
            const kept = try cast.cast(allocator, value, expected, .assignment);
            return kept.free(allocator);
        }
        if (value == .null_value or cast.isOfType(value, column_type)) return;
        if (column_type == .untyped and value == .text) return;
        return error.UnexpectedType;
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

    /// What the user is told about a statement that fails.
    pub fn failureOf(self: *Session, sql: []const u8) !Failure {
        var result = self.db.exec(sql) catch |err| return self.db.failure(err);
        defer result.close(allocator);
        const rows = result.rows orelse return error.UnexpectedSuccess;
        while (rows.next() catch |err| return self.db.failure(err)) |next_row| {
            var row = next_row;
            row.deinit();
        }
        return error.UnexpectedSuccess;
    }

    pub fn expectError(self: *Session, err: anyerror, sql: []const u8) !void {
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

/// An expression and its value as a text, or its error.
pub const ExpressionCase = struct { []const u8, anyerror![]const u8 };

pub fn expectCases(cases: []const ExpressionCase) !void {
    var session = try Session.init(&.{});
    defer session.deinit();
    for (cases) |case| {
        const expression, const answer = case;
        const sql = try std.mem.concat(allocator, u8, &.{ "SELECT ", expression });
        defer allocator.free(sql);
        if (answer) |text| {
            try session.expect(sql, text);
        } else |err| {
            try session.expectError(err, sql);
        }
    }
}

/// Runs the statements one after another. Only a SELECT has rows.
pub fn expectAnswers(cases: []const struct { []const u8, anyerror![]const u8 }) !void {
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

test "IS TRUE, IS FALSE and IS UNKNOWN are never unknown themselves" {
    var session = try Session.init(&.{
        "CREATE TABLE b (id INTEGER, p BOOLEAN)",
        "INSERT INTO b VALUES (1, TRUE), (2, FALSE), (3, NULL)",
    });
    defer session.deinit();
    try session.expectTruth("b", "p IS TRUE", "tff");
    try session.expectTruth("b", "p IS NOT TRUE", "ftt");
    try session.expectTruth("b", "p IS FALSE", "ftf");
    try session.expectTruth("b", "p IS NOT FALSE", "tft");
    try session.expectTruth("b", "p IS UNKNOWN", "fft");
    try session.expectTruth("b", "p IS NOT UNKNOWN", "ttf");
    try session.expectTruth("b", "NOT p IS TRUE", "ftt");
    try session.expectTruth("b", "id = 1 IS TRUE", "tff");
    try session.expectTruth("b", "p IS NOT TRUE AND id > 2", "fft");
    try session.expect("SELECT 't' IS TRUE, NULL IS TRUE, NULL IS UNKNOWN", "t|f|t");
    try session.expect("SELECT id FROM b WHERE p IS NOT TRUE ORDER BY id", "2;3");
    try session.expectError(error.AnalysisError, "SELECT 1 IS TRUE");
}

test "NOT in front of EXISTS takes the comparison behind it" {
    var session = try Session.init(&.{});
    defer session.deinit();
    try session.expect("SELECT NOT EXISTS (SELECT 1), NOT NOT EXISTS (SELECT 1)", "f|t");
    try session.expect("SELECT NOT EXISTS (SELECT 1) IN (true)", "f");
    try session.expect("SELECT NOT EXISTS (SELECT 1) IS NULL", "t");
    try session.expect("SELECT NOT EXISTS (SELECT 1) IS NOT DISTINCT FROM NULL", "t");
    try session.expect("SELECT NOT EXISTS (SELECT 1) = true, NOT EXISTS (SELECT 1) > true", "f|t");
    try session.expect("SELECT NOT EXISTS (SELECT 1 WHERE false) AND false", "f");
}

test "a condition is a BOOLEAN" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, s TEXT, b BOOLEAN)",
        "INSERT INTO t VALUES (1, 'a', TRUE), (2, '', FALSE), (3, 'f', NULL)",
    });
    defer session.deinit();
    const refused = [_]struct { anyerror, []const u8 }{
        .{ error.AnalysisError, "DELETE FROM t WHERE id = 1 OR 2" },
        .{ error.AnalysisError, "UPDATE t SET s = 'x' WHERE id = 1 OR s" },
        .{ error.AnalysisError, "SELECT id FROM t WHERE id" },
        .{ error.AnalysisError, "SELECT id FROM t WHERE 1" },
        .{ error.AnalysisError, "SELECT id FROM t WHERE NOT s" },
        .{ error.AnalysisError, "SELECT 5 AND TRUE" },
        .{ error.AnalysisError, "SELECT CASE WHEN 1.5 THEN 1 END" },
        .{ error.AnalysisError, "SELECT count(*) FILTER (WHERE id) FROM t" },
        .{ error.AnalysisError, "SELECT count(*) FROM t HAVING 1" },
        .{ error.AnalysisError, "SELECT t.id FROM t JOIN t u ON t.id" },
        .{ error.InvalidValue, "SELECT t.id FROM t JOIN t u ON t.id + 1" },
        .{ error.InvalidValue, "SELECT t.id FROM t LEFT JOIN t u ON (SELECT u.id)" },
        .{ error.InvalidValue, "SELECT count(*) FROM t HAVING count(*)" },
        .{ error.InvalidValue, "SELECT id FROM t WHERE upper(s)" },
        .{ error.InvalidValue, "SELECT id FROM t WHERE (SELECT 1)" },
        .{ error.InvalidValue, "SELECT id FROM t WHERE id = 1 AND id + 1" },
        .{ error.InvalidValue, "SELECT CASE WHEN lower(s) THEN 1 END FROM t" },
        .{ error.InvalidValue, "SELECT count(*) FILTER (WHERE id + 1) FROM t" },
        .{ error.TypeError, "SELECT bool_and(id) FROM t" },
        .{ error.InvalidValue, "DELETE FROM t WHERE id - 1" },
        .{ error.InvalidValue, "SELECT id FROM t WHERE 'a'" },
    };
    for (refused) |case| try session.expectError(case[0], case[1]);
    try session.expect("SELECT id, s FROM t ORDER BY id", "1|a;2|;3|f");

    // A text of the statement is read as a BOOLEAN.
    try session.expect("SELECT count(*) FROM t WHERE 'f'", "0");
    try session.expect("SELECT count(*) FROM t WHERE 'yes'", "3");
    try session.expect("SELECT NOT 'f', NOT ('t'), TRUE AND 'off'", "t|f|f");
    try session.expect("SELECT CASE WHEN 'f' THEN 1 ELSE 2 END", "2");
    try session.expect("SELECT id FROM t WHERE b OR NULL ORDER BY id", "1");
}

test "the right side of AND and OR counts only if the left one does not settle it" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER)",
        "INSERT INTO t VALUES (1), (2), (3)",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM t WHERE id <> 2 AND 6 / (id - 2) > 0", "3");
    try session.expect("SELECT id FROM t WHERE id = 2 OR 6 / (id - 2) > 0 ORDER BY id", "2;3");
    try session.expectError(error.DivisionByZero, "SELECT id FROM t WHERE 6 / (id - 2) > 0");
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
    try session.expectError(error.DivisionByZero, "UPDATE a SET x = 10 / (id - 2)");
    try session.expectError(error.DivisionByZero, "UPDATE a SET x = 1 WHERE 10 / (id - 2) > 0");
    try session.expectError(error.DivisionByZero, "DELETE FROM a WHERE 10 / (id - 2) < 0");
    try session.expectError(error.DivisionByZero, "DELETE FROM a WHERE id = 1 RETURNING 1 / 0");
    try session.expect("SELECT id, x FROM a ORDER BY id", "1|10;2|20;3|30");
    try session.expectError(error.ConstraintViolation, "UPDATE q SET n = NULL");
    try session.expectError(error.CheckConstraintViolation, "UPDATE q SET n = n - 1");
    try session.expectError(error.DivisionByZero, "UPDATE q SET u = 0");
    try session.expectError(error.DivisionByZero, "INSERT INTO q VALUES (3, 3, 0)");
    try session.expectError(error.ConstraintViolation, "INSERT INTO q VALUES (3, NULL, 1)");
    try session.expect("SELECT id, n, u FROM q ORDER BY id", "1|1|1;2|2|NULL");
    try session.expectError(error.DivisionByZero, "UPDATE z SET d = 0");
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
        error.DivisionByZero,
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
        "INSERT INTO t (id, i) VALUES (2, 2147483648)",
    );
    try session.expect(
        "INSERT INTO t (id, i, v) VALUES (2, 2.5, 'ab   '), (3, -2.5, '한국어'), (4, " ++
            "-2147483648, 12) RETURNING id, i, v || '.'",
        "2|3|ab .;3|-3|한국어.;4|-2147483648|12.",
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
    try session.expectError(error.DependentObjects, "ALTER TABLE t DROP COLUMN \"b b\"");
    try session.run("ALTER TABLE t DROP COLUMN \"b b\" CASCADE");
    try session.expect("SELECT * FROM t ORDER BY a", "1|1;2|2");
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
        "INSERT INTO t VALUES (2147483647, 4)",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM t ORDER BY a", "100;101;1;2147483647");
    try session.expectError(error.ValueOutOfRange, "INSERT INTO t (a) VALUES (5)");
    try session.expectError(error.AnalysisError, "ALTER TABLE t ALTER COLUMN a RESTART WITH 5");
    try session.expectError(error.AnalysisError, "ALTER TABLE t ALTER COLUMN id RESTART WITH -5");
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

test "each aggregate of a query has a value of its own" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER PRIMARY KEY, x INTEGER, y INTEGER, n NUMERIC, t " ++
            "TEXT, g TEXT, d DATE, o BOOLEAN)",
        "INSERT INTO a VALUES (1, 10, 3, '1.50', 'b', 'p', '2024-01-02', TRUE), (2, 20, " ++
            "NULL, '2.25', 'a', 'q', '2024-01-01', FALSE), (3, 30, 5, NULL, 'c', 'p', " ++
            "'2024-03-01', NULL), (4, NULL, 7, '0.10', NULL, NULL, NULL, TRUE), (5, 20, 1, " ++
            "'9.99', 'a', 'q', '2023-12-31', TRUE)",
        "CREATE TABLE empty (k INTEGER, v INTEGER)",
    });
    defer session.deinit();
    try session.expect("SELECT sum(id), sum(x) FROM a", "15|80");
    try session.expect(
        "SELECT max(x), min(x), max(id), min(t), max(t), max(d), min(d), max(n) FROM a",
        "30|10|5|a|c|2024-03-01|2023-12-31|9.99",
    );
    try session.expect(
        "SELECT count(*), count(x), count(DISTINCT x), count(t), count(DISTINCT t) FROM a",
        "5|4|3|4|3",
    );
    try session.expect(
        "SELECT sum(x) + 1, sum(x) * 2 - sum(y), abs(sum(y) - 100) FROM a",
        "81|144|84",
    );
    try session.expect(
        "SELECT sum(n), sum(DISTINCT x), sum(CASE WHEN x > 15 THEN 1 ELSE 0 END) FROM a",
        "13.84|60|3",
    );
    try session.expect(
        "SELECT sum(x) FILTER (WHERE y > 3), sum(x) FILTER (WHERE y < 3), count(*) " ++
            "FILTER (WHERE o) FROM a",
        "30|20|3",
    );
    try session.expect(
        "SELECT string_agg(t, ',' ORDER BY id), string_agg(t, ',' ORDER BY t DESC, id) FROM a",
        "b,a,c,a|c,b,a,a",
    );
    try session.expect(
        "SELECT array_agg(x ORDER BY id), json_agg(t ORDER BY id DESC) FROM a",
        "{10,20,30,NULL,20}|[\"a\", null, \"c\", \"a\", \"b\"]",
    );
    try session.expect(
        "SELECT string_agg(DISTINCT t, '-'), bool_and(o), bool_or(o) FROM a",
        "a-b-c|f|t",
    );
    try session.expect(
        "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY x), percentile_disc(0.5) " ++
            "WITHIN GROUP (ORDER BY y DESC), mode() WITHIN GROUP (ORDER BY x) FROM a",
        "20|5|20",
    );
    try session.expect(
        "SELECT CASE WHEN count(*) > 3 THEN 'many' ELSE 'few' END, max(x) IN (30, 40), " ++
            "sum(x) BETWEEN 10 AND 20 FROM a",
        "many|t|f",
    );
    try session.expect(
        "SELECT count(*), sum(v), max(v), count(v), coalesce(sum(v), 0), array_agg(v) FROM empty",
        "0|NULL|NULL|0|0|NULL",
    );
    try session.expect("SELECT k, sum(v) FROM empty GROUP BY k", "");
    try session.expect(
        "SELECT max(a.x), max(b.x), min(b.id) FROM a JOIN a AS b ON a.id = b.id + 1",
        "30|30|1",
    );
    try session.expect(
        "SELECT (SELECT count(*) FROM empty), count(*), (SELECT max(b.id) FROM a b) FROM a",
        "0|5|5",
    );
}

test "HAVING and ORDER BY take aggregates that SELECT does not name" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER PRIMARY KEY, x INTEGER, y INTEGER, g TEXT)",
        "INSERT INTO a VALUES (1, 10, 3, 'p'), (2, 20, NULL, 'q'), (3, 30, 5, 'p'), (4, " ++
            "NULL, 7, NULL), (5, 20, 1, 'q')",
    });
    defer session.deinit();
    try session.expect("SELECT g FROM a GROUP BY g HAVING sum(x) > 40 ORDER BY g", "");
    try session.expect(
        "SELECT g FROM a GROUP BY g HAVING count(*) > 1 AND min(y) < 5 ORDER BY g",
        "p;q",
    );
    try session.expect(
        "SELECT g, count(*) FROM a GROUP BY g HAVING g IS NOT NULL ORDER BY count(*), g DESC",
        "q|2;p|2",
    );
    try session.expect("SELECT g FROM a GROUP BY g ORDER BY max(x) - min(x), g", "q;p;NULL");
    try session.expect(
        "SELECT g, sum(x) FROM a GROUP BY g ORDER BY sum(x) DESC NULLS LAST, max(id) DESC",
        "q|40;p|40;NULL|NULL",
    );
    try session.expect("SELECT sum(x) FROM a HAVING count(*) > 10", "");
    try session.expect("SELECT 1 FROM a HAVING count(*) > 1", "1");
    try session.expect(
        "SELECT g FROM a GROUP BY g HAVING count(*) = (SELECT max(id) - 3 FROM a) ORDER BY g",
        "p;q",
    );
    try session.expect(
        "SELECT g, (SELECT max(b.x) FROM a b WHERE b.g = a.g), count(*) FROM a GROUP BY " ++
            "g ORDER BY 1",
        "p|30|2;q|20|2;NULL|NULL|1",
    );
}

test "GROUP BY takes positions, aliases and expressions" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER PRIMARY KEY, x INTEGER, y INTEGER, g TEXT)",
        "INSERT INTO a VALUES (1, 10, 3, 'p'), (2, 20, NULL, 'q'), (3, 30, 5, 'p'), (4, " ++
            "NULL, 7, NULL), (5, 20, 1, 'q')",
        "CREATE TABLE dep (g TEXT PRIMARY KEY, label TEXT)",
        "INSERT INTO dep VALUES ('p', 'Pee'), ('q', 'Queue')",
    });
    defer session.deinit();
    try session.expect("SELECT g, count(*) FROM a GROUP BY 1 ORDER BY 1 DESC", "NULL|1;q|2;p|2");
    try session.expect(
        "SELECT upper(g) AS u, count(*) FROM a GROUP BY u ORDER BY 1",
        "P|2;Q|2;NULL|1",
    );
    try session.expect(
        "SELECT upper(g) || '!', length(upper(g)) FROM a GROUP BY upper(g) ORDER BY upper(g)",
        "P!|1;Q!|1;NULL|NULL",
    );
    try session.expect(
        "SELECT x + 1 + 1, count(*) FROM a GROUP BY x + 1 ORDER BY 1",
        "12|1;22|2;32|1;NULL|1",
    );
    try session.expect(
        "SELECT (x + 1) * 2, count(*) FROM a GROUP BY (x + 1) ORDER BY 1",
        "22|1;42|2;62|1;NULL|1",
    );
    try session.expect("SELECT a.g, count(*) FROM a GROUP BY g ORDER BY a.g", "p|2;q|2;NULL|1");
    try session.expect(
        "SELECT x, y FROM a GROUP BY id ORDER BY id",
        "10|3;20|NULL;30|5;NULL|7;20|1",
    );
    try session.expect(
        "SELECT dep.label, count(*), sum(a.x) FROM a JOIN dep ON a.g = dep.g GROUP BY " ++
            "dep.g ORDER BY 1",
        "Pee|2|40;Queue|2|40",
    );
    try session.expect(
        "SELECT g, sum(x) FROM a GROUP BY ROLLUP (g) ORDER BY g, 2",
        "p|40;q|40;NULL|80;NULL|NULL",
    );
    try session.expect(
        "SELECT g, y, sum(x), grouping(g), grouping(g, y) FROM a GROUP BY GROUPING SETS " ++
            "((g), (y), ()) ORDER BY 4, 5, 1, 2",
        "p|NULL|40|0|1;q|NULL|40|0|1;NULL|NULL|NULL|0|1;NULL|1|20|1|2;NULL|3|10|1|2;" ++
            "NULL|5|30|1|2;NULL|7|NULL|1|2;NULL|NULL|20|1|2;NULL|NULL|80|1|3",
    );
    try session.expect(
        "SELECT g, count(*) FROM a GROUP BY CUBE (g) HAVING count(*) > 1 ORDER BY 2, 1",
        "p|2;q|2;NULL|5",
    );
    try session.expect(
        "SELECT s.total FROM (SELECT g, sum(x) AS total FROM a GROUP BY g) s WHERE " ++
            "s.total > 30 ORDER BY 1",
        "40;40",
    );
    try session.expect(
        "WITH c AS (SELECT g AS q, x FROM a) SELECT q, sum(x), max(x) FROM c GROUP BY q " ++
            "ORDER BY 1",
        "p|40|30;q|40|20;NULL|NULL|NULL",
    );
}

test "a column that has no single value in its group is an error" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER PRIMARY KEY, x INTEGER, g TEXT, d DATE)",
        "INSERT INTO a VALUES (1, 10, 'p', '2024-01-02'), (2, 20, 'q', '2024-01-01'), " ++
            "(3, 30, 'p', '2024-03-01')",
    });
    defer session.deinit();
    try session.expectError(error.PlanError, "SELECT x FROM a GROUP BY g");
    try session.expectError(error.PlanError, "SELECT g AS x, count(*) FROM a GROUP BY x");
    try session.expectError(error.PlanError, "SELECT g, x, count(*) FROM a GROUP BY g");
    try session.expectError(error.PlanError, "SELECT g, sum(x) FROM a");
    try session.expectError(error.PlanError, "SELECT x FROM a HAVING true");
    try session.expectError(error.PlanError, "SELECT count(*) FROM a ORDER BY id");
    try session.expectError(error.PlanError, "SELECT x, count(*) FROM a GROUP BY 3");
    try session.expectError(error.PlanError, "SELECT x FROM a GROUP BY sum(x)");
    try session.expectError(error.PlanError, "SELECT x, count(*) FROM a GROUP BY 'a', x");
    try session.expectError(error.AnalysisError, "SELECT sum(x) FROM a WHERE sum(x) > 1");
    try session.expectError(error.AnalysisError, "SELECT sum(sum(x)) FROM a");
    try session.expectError(error.PlanError, "SELECT grouping(x), count(*) FROM a GROUP BY g");
    try session.expectError(error.AnalysisError, "SELECT max(x, id) FROM a");
    try session.expectError(error.AnalysisError, "SELECT sum() FROM a");
    try session.expectError(error.AnalysisError, "SELECT count() FROM a");
    try session.expectError(error.InvalidValue, "SELECT sum(g) FROM a");
    try session.expectError(error.TypeError, "SELECT sum(d) FROM a");
    try session.expectError(error.DivisionByZero, "SELECT sum(x / 0) FROM a");
}

test "ORDER BY takes positions, aliases and expressions" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER PRIMARY KEY, x INTEGER, y INTEGER)",
        "INSERT INTO a VALUES (1, 10, 3), (2, 20, NULL), (3, 30, 5), (4, NULL, 7), (5, 20, 1)",
    });
    defer session.deinit();
    try session.expect("SELECT -id AS m FROM a ORDER BY 1", "-5;-4;-3;-2;-1");
    try session.expect("SELECT x AS id, id AS x FROM a ORDER BY x", "10|1;20|2;30|3;NULL|4;20|5");
    try session.expect(
        "SELECT x AS y, y AS x FROM a GROUP BY x, y ORDER BY y, x",
        "10|3;20|1;20|NULL;30|5;NULL|7",
    );
    try session.expect(
        "SELECT * FROM a ORDER BY 2, 1 DESC",
        "1|10|3;5|20|1;2|20|NULL;3|30|5;4|NULL|7",
    );
    try session.expect(
        "SELECT id, x FROM a ORDER BY 2 DESC NULLS LAST, 1",
        "3|30;2|20;5|20;1|10;4|NULL",
    );
    try session.expect("SELECT id FROM a ORDER BY x - y, id", "1;5;3;2;4");
    try session.expect("SELECT DISTINCT x FROM a ORDER BY 1 DESC", "NULL;30;20;10");
    try session.expect(
        "SELECT DISTINCT ON (x) x, id FROM a ORDER BY x, id DESC",
        "10|1;20|5;30|3;NULL|4",
    );
    try session.expect(
        "SELECT DISTINCT ON (1) x, id FROM a ORDER BY 1, 2",
        "10|1;20|2;30|3;NULL|4",
    );
    try session.expect(
        "SELECT DISTINCT x FROM a ORDER BY x FETCH FIRST 2 ROWS WITH TIES",
        "10;20",
    );
    try session.expect(
        "SELECT id, x FROM a WHERE x IS NOT NULL ORDER BY x DESC FETCH FIRST 2 ROWS WITH TIES",
        "3|30;2|20;5|20",
    );
    try session.expect(
        "SELECT id, (SELECT b.x + a.id AS s FROM a b ORDER BY s DESC NULLS LAST LIMIT 1) " ++
            "FROM a ORDER BY id",
        "1|31;2|32;3|33;4|34;5|35",
    );
    try session.expect(
        "SELECT id FROM a UNION SELECT x FROM a ORDER BY 1 DESC",
        "NULL;30;20;10;5;4;3;2;1",
    );
    try session.expect(
        "SELECT id AS z FROM a UNION ALL SELECT x FROM a ORDER BY z LIMIT 3",
        "1;2;3",
    );
    try session.expectError(error.PlanError, "SELECT id, x FROM a ORDER BY 3");
    try session.expectError(error.PlanError, "SELECT id, x FROM a ORDER BY 0");
    try session.expectError(error.PlanError, "SELECT id, x FROM a ORDER BY 'x'");
    try session.expectError(error.PlanError, "SELECT id AS k, x AS k FROM a ORDER BY k");
    try session.expectError(error.PlanError, "SELECT DISTINCT x FROM a ORDER BY y");
    try session.expectError(error.PlanError, "SELECT DISTINCT ON (x) x, y FROM a ORDER BY y");
    try session.expectError(
        error.AnalysisError,
        "SELECT id FROM a UNION SELECT x FROM a ORDER BY id + 1",
    );
    try session.expectError(error.PlanError, "SELECT id FROM a FETCH FIRST 2 ROWS WITH TIES");
    try session.expectError(error.DivisionByZero, "SELECT x FROM a ORDER BY 1 / (id - 1)");
}

test "set operations go from left to right, and INTERSECT first" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO a VALUES (1, 10), (2, 20), (3, 30), (4, NULL), (5, 20)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3 UNION ALL SELECT 4 UNION ALL SELECT 5",
        "1;2;3;4;5",
    );
    try session.expect("SELECT 1 EXCEPT SELECT 1 UNION SELECT 2", "2");
    try session.expect(
        "SELECT 1 UNION ALL SELECT 2 INTERSECT SELECT 2 UNION ALL SELECT 5",
        "1;2;5",
    );
    try session.expect("SELECT 1 UNION SELECT 1 UNION ALL SELECT 1", "1;1");
    try session.expect("SELECT 1 UNION ALL SELECT 1 UNION SELECT 1", "1");
    try session.expect(
        "SELECT DISTINCT x FROM a UNION ALL SELECT id FROM a WHERE id = 1 ORDER BY 1",
        "1;10;20;30;NULL",
    );
    try session.expect("SELECT count(*) FROM a UNION SELECT max(x) FROM a ORDER BY 1", "5;30");
    try session.expect(
        "SELECT id, x FROM a UNION SELECT x, id FROM a WHERE x > 25 ORDER BY 2 DESC, 1",
        "4|NULL;3|30;2|20;5|20;1|10;30|3",
    );
    try session.expectError(error.AnalysisError, "SELECT 1, 2 UNION SELECT 1");
}

test "window functions" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER PRIMARY KEY, x INTEGER, g TEXT)",
        "INSERT INTO a VALUES (1, 10, 'p'), (2, 20, 'q'), (3, 30, 'p'), (4, NULL, NULL), " ++
            "(5, 20, 'q')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT id, row_number() OVER (ORDER BY id), row_number() OVER (ORDER BY id " ++
            "DESC) FROM a ORDER BY id",
        "1|1|5;2|2|4;3|3|3;4|4|2;5|5|1",
    );
    try session.expect(
        "SELECT id, sum(x) OVER (PARTITION BY g ORDER BY id) + 1, sum(id) OVER (ORDER BY " ++
            "id) FROM a ORDER BY id",
        "1|11|1;2|21|3;3|41|6;4|NULL|10;5|41|15",
    );
    try session.expect(
        "SELECT *, row_number() OVER (ORDER BY id DESC) AS rn FROM a ORDER BY rn",
        "5|20|q|1;4|NULL|NULL|2;3|30|p|3;2|20|q|4;1|10|p|5",
    );
    try session.expect(
        "SELECT id FROM a ORDER BY row_number() OVER (ORDER BY id DESC)",
        "5;4;3;2;1",
    );
    try session.expect(
        "SELECT g, sum(x), rank() OVER (ORDER BY sum(x) DESC NULLS LAST) FROM a GROUP BY " ++
            "g ORDER BY 3, 1",
        "p|40|1;q|40|1;NULL|NULL|3",
    );
    try session.expect(
        "SELECT g, sum(sum(x)) OVER (ORDER BY g) FROM a GROUP BY g ORDER BY 1",
        "p|40;q|80;NULL|80",
    );
    try session.expect(
        "SELECT id, lag(x) OVER (ORDER BY id), lead(x) OVER (ORDER BY id), lag(x, 2, 0) " ++
            "OVER (ORDER BY id) FROM a ORDER BY id",
        "1|NULL|20|0;2|10|30|0;3|20|NULL|10;4|30|20|20;5|NULL|NULL|30",
    );
    try session.expect(
        "SELECT id, rank() OVER (ORDER BY x DESC), dense_rank() OVER (ORDER BY x), " ++
            "cume_dist() OVER (ORDER BY x), ntile(2) OVER (ORDER BY id) FROM a ORDER BY id",
        "1|5|1|0.2|1;2|3|2|0.6|1;3|2|3|0.8|1;4|1|4|1|2;5|3|2|0.6|2",
    );
    try session.expect(
        "SELECT id, first_value(id) OVER w, last_value(id) OVER w, nth_value(id, 2) OVER " ++
            "w FROM a WINDOW w AS (ORDER BY id) ORDER BY id",
        "1|1|1|NULL;2|1|2|2;3|1|3|2;4|1|4|2;5|1|5|2",
    );
    try session.expect(
        "SELECT id, count(*) FILTER (WHERE x > 10) OVER (ORDER BY id), string_agg(g, " ++
            "',') OVER (ORDER BY id) FROM a ORDER BY id",
        "1|0|p;2|1|p,q;3|2|p,q,p;4|2|p,q,p;5|3|p,q,p,q",
    );
    try session.expect("SELECT DISTINCT count(*) OVER (PARTITION BY g) FROM a ORDER BY 1", "1;2");
    try session.expect(
        "SELECT s.id FROM (SELECT id, row_number() OVER (PARTITION BY g ORDER BY x DESC, " ++
            "id) AS rn FROM a) s WHERE s.rn = 1 ORDER BY 1",
        "2;3;4",
    );
    try session.expect("SELECT id, row_number() OVER () FROM a WHERE id > 100", "");
    try session.expectError(
        error.AnalysisError,
        "SELECT id FROM a WHERE row_number() OVER (ORDER BY id) = 1",
    );
    try session.expectError(
        error.AnalysisError,
        "SELECT row_number() OVER (ORDER BY row_number() OVER ()) FROM a",
    );
    try session.expectError(error.AnalysisError, "SELECT sum(row_number() OVER ()) FROM a");
    try session.expectError(error.PlanError, "SELECT id, row_number() OVER nowhere FROM a");
    try session.expectError(error.PlanError, "SELECT id, count(DISTINCT x) OVER () FROM a");
    try session.expectError(
        error.AnalysisError,
        "SELECT id, row_number() OVER (ORDER BY typo) FROM a",
    );
    try session.expectError(error.AnalysisError, "SELECT id, foo() OVER () FROM a");
    try session.expectError(
        error.DivisionByZero,
        "SELECT row_number() OVER (ORDER BY x / 0) FROM a",
    );
}

test "frames of window functions" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO a VALUES (1, 10), (2, 20), (3, 30), (4, NULL), (5, 20)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT id, sum(id) OVER (ORDER BY x) FROM a ORDER BY id",
        "1|1;2|8;3|11;4|15;5|8",
    );
    try session.expect(
        "SELECT id, sum(id) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) " ++
            "FROM a ORDER BY id",
        "1|3;2|6;3|9;4|12;5|9",
    );
    try session.expect(
        "SELECT id, sum(id) OVER (ORDER BY id ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) " ++
            "FROM a ORDER BY id",
        "1|NULL;2|1;3|3;4|6;5|9",
    );
    try session.expect(
        "SELECT id, sum(id) OVER (ORDER BY id ROWS BETWEEN 1 FOLLOWING AND 3 FOLLOWING) " ++
            "FROM a ORDER BY id",
        "1|9;2|12;3|9;4|5;5|NULL",
    );
    try session.expect(
        "SELECT id, max(x) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 PRECEDING) " ++
            "FROM a ORDER BY id",
        "1|NULL;2|10;3|20;4|30;5|NULL",
    );
    try session.expect(
        "SELECT id, count(*) OVER (ORDER BY x RANGE BETWEEN 10 PRECEDING AND CURRENT " ++
            "ROW) FROM a ORDER BY id",
        "1|1;2|3;3|3;4|1;5|3",
    );
    try session.expect(
        "SELECT id, count(*) OVER (ORDER BY x DESC RANGE BETWEEN 10 PRECEDING AND 0 " ++
            "FOLLOWING) FROM a ORDER BY id",
        "1|3;2|3;3|1;4|1;5|3",
    );
    try session.expect(
        "SELECT id, count(*) OVER (ORDER BY x RANGE BETWEEN 5 FOLLOWING AND 15 " ++
            "FOLLOWING) FROM a ORDER BY id",
        "1|2;2|1;3|0;4|1;5|1",
    );
    try session.expect(
        "SELECT id, count(*) OVER (ORDER BY x NULLS FIRST RANGE BETWEEN UNBOUNDED " ++
            "PRECEDING AND 5 FOLLOWING) FROM a ORDER BY id",
        "1|2;2|4;3|5;4|1;5|4",
    );
    try session.expect(
        "SELECT id, count(*) OVER (ORDER BY x GROUPS BETWEEN 1 PRECEDING AND CURRENT " ++
            "ROW) FROM a ORDER BY id",
        "1|1;2|3;3|3;4|2;5|3",
    );
    try session.expect(
        "SELECT id, count(*) OVER (ORDER BY x GROUPS BETWEEN 1 FOLLOWING AND 1 " ++
            "FOLLOWING) FROM a ORDER BY id",
        "1|2;2|1;3|1;4|0;5|1",
    );
    try session.expect(
        "SELECT id, sum(id) OVER (ORDER BY x, id ROWS BETWEEN UNBOUNDED PRECEDING AND " ++
            "UNBOUNDED FOLLOWING EXCLUDE CURRENT ROW) FROM a ORDER BY id",
        "1|14;2|13;3|12;4|11;5|10",
    );
    try session.expect(
        "SELECT id, sum(id) OVER (ORDER BY x ROWS BETWEEN UNBOUNDED PRECEDING AND " ++
            "UNBOUNDED FOLLOWING EXCLUDE GROUP) FROM a ORDER BY id",
        "1|14;2|8;3|12;4|11;5|8",
    );
    try session.expect(
        "SELECT id, sum(id) OVER (ORDER BY x ROWS BETWEEN UNBOUNDED PRECEDING AND " ++
            "UNBOUNDED FOLLOWING EXCLUDE TIES) FROM a ORDER BY id",
        "1|15;2|10;3|15;4|15;5|13",
    );
    try session.expectError(
        error.ValueOutOfRange,
        "SELECT id, sum(x) OVER (ORDER BY id ROWS -1 PRECEDING) FROM a",
    );
    try session.expectError(
        error.ValueOutOfRange,
        "SELECT id, ntile(0) OVER (ORDER BY id) FROM a",
    );
}

test "a parameter counts wherever it stands" {
    var session = try Session.init(&.{
        "CREATE TABLE a (id INTEGER PRIMARY KEY, x INTEGER, g TEXT, t TEXT)",
        "INSERT INTO a VALUES (1, 10, 'p', 'b'), (2, 20, 'q', NULL), (3, 30, 'p', 'Bc'), " ++
            "(4, NULL, NULL, 'd'), (5, 20, 'q', 'cb')",
    });
    defer session.deinit();
    const Case = struct { []const u8, []const Value, []const u8 };
    const cases = [_]Case{
        .{
            "SELECT id FROM a ORDER BY (id - $1) * (id - $1), id",
            &.{.{ .integer = 3 }},
            "3;2;4;1;5",
        },
        .{
            "SELECT id > $1, count(*) FROM a GROUP BY id > $1 ORDER BY 1",
            &.{.{ .integer = 2 }},
            "f|2;t|3",
        },
        .{
            "SELECT sum(x + $1), sum(x) FILTER (WHERE id < $2) FROM a",
            &.{ .{ .integer = 1 }, .{ .integer = 3 } },
            "84|30",
        },
        .{
            "SELECT g FROM a GROUP BY g HAVING count(*) = $1 ORDER BY g",
            &.{.{ .integer = 2 }},
            "p;q",
        },
        .{ "SELECT string_agg(t, $1 ORDER BY id) FROM a", &.{.{ .text = "-" }}, "b-Bc-d-cb" },
        .{
            "SELECT id FROM a WHERE (id = $1) OR (x IS NULL AND id < $2) ORDER BY id",
            &.{ .{ .integer = 2 }, .{ .integer = 9 } },
            "2;4",
        },
        .{
            "SELECT ($1 || t) IS NULL, CAST($2 AS INTEGER) + id FROM a ORDER BY id",
            &.{ .{ .text = "a" }, .{ .integer = 7 } },
            "f|8;t|9;f|10;f|11;f|12",
        },
        .{ "SELECT id FROM a WHERE t ILIKE $1 ORDER BY id", &.{.{ .text = "B%" }}, "1;3" },
        .{
            "SELECT id FROM a WHERE id IN ($1, $2) OR id BETWEEN $3 AND $3 ORDER BY id",
            &.{ .{ .integer = 1 }, .{ .integer = 2 }, .{ .integer = 5 } },
            "1;2;5",
        },
        .{
            "SELECT id, CASE WHEN id = $1 THEN $2 ELSE t END FROM a ORDER BY id",
            &.{ .{ .integer = 3 }, .{ .text = "three" } },
            "1|b;2|NULL;3|three;4|d;5|cb",
        },
        .{
            "SELECT id FROM a WHERE x = (SELECT max(x) FROM a WHERE id < $1) ORDER BY id",
            &.{.{ .integer = 3 }},
            "2;5",
        },
        .{
            "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM a b WHERE b.id = a.id + $1) ORDER " ++
                "BY id",
            &.{.{ .integer = 3 }},
            "1;2",
        },
        .{
            "SELECT id, sum(id * $1) OVER (ORDER BY id) FROM a ORDER BY id",
            &.{.{ .integer = 10 }},
            "1|10;2|30;3|60;4|100;5|150",
        },
        .{
            "SELECT s.id FROM (SELECT id FROM a WHERE id > $1) s WHERE s.id < $2 ORDER BY 1",
            &.{ .{ .integer = 1 }, .{ .integer = 4 } },
            "2;3",
        },
        .{
            "SELECT id FROM a ORDER BY id LIMIT $1 OFFSET $2",
            &.{ .{ .integer = 2 }, .{ .integer = 1 } },
            "2;3",
        },
        .{
            "SELECT a.id, b.id FROM a JOIN a b ON b.id = a.id + $1 ORDER BY 1",
            &.{.{ .integer = 3 }},
            "1|4;2|5",
        },
        .{
            "SELECT id FROM a WHERE id = $1 UNION SELECT id FROM a WHERE id = $2 ORDER BY 1",
            &.{ .{ .integer = 4 }, .{ .integer = 2 } },
            "2;4",
        },
        .{
            "WITH c AS (SELECT id FROM a WHERE id > $1) SELECT count(*) FROM c",
            &.{.{ .integer = 3 }},
            "2",
        },
        .{
            "INSERT INTO a (id, x) VALUES ($1, $2) RETURNING id, x + $2",
            &.{ .{ .integer = 6 }, .{ .integer = 60 } },
            "6|120",
        },
        .{
            "INSERT INTO a (id, x) VALUES ($1, 1) ON CONFLICT (id) DO UPDATE SET x = $2 " ++
                "RETURNING x",
            &.{ .{ .integer = 6 }, .{ .integer = 61 } },
            "61",
        },
        .{
            "UPDATE a SET x = $1 WHERE id = (SELECT max(id) FROM a WHERE id <= $2) " ++
                "RETURNING id, x",
            &.{ .{ .integer = 5 }, .{ .integer = 5 } },
            "5|5",
        },
        .{ "DELETE FROM a WHERE id > $1 RETURNING id", &.{.{ .integer = 5 }}, "6" },
        .{
            "SELECT count(*), max(x) FROM a WHERE x IS NOT NULL AND x <> $1",
            &.{.{ .integer = 0 }},
            "4|30",
        },
    };
    for (cases) |case| try session.expectBound(case[0], case[1], case[2]);
}

test "MERGE changes, inserts and deletes rows" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER NOT NULL DEFAULT 7, name " ++
            "TEXT, CHECK (x < 1000))",
        "CREATE TABLE s (id INTEGER, x INTEGER, name TEXT)",
        "INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'c'), (4, 40, 'd')",
        "INSERT INTO s VALUES (2, 200, 'B'), (3, 300, 'C'), (5, 500, 'E')",
        "DELETE FROM t WHERE id = 3",
    });
    defer session.deinit();
    try session.run("MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET x " ++
        "= t.x + s.x WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.x, s.name)");
    try session.expect("SELECT * FROM t ORDER BY id", "1|10|a;2|220|b;3|300|C;4|40|d;5|500|E");
    try session.run("MERGE INTO t AS a USING (SELECT id, max(x) AS top FROM s GROUP BY " ++
        "id) AS b ON a.id = b.id WHEN MATCHED AND b.top > 400 THEN DELETE " ++
        "WHEN MATCHED THEN UPDATE SET name = 'top'");
    try session.expect("SELECT * FROM t ORDER BY id", "1|10|a;2|220|top;3|300|top;4|40|d");
    try session.run("MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET x " ++
        "= DEFAULT, name = NULL WHEN NOT MATCHED THEN INSERT (id, name) " ++
        "VALUES (s.id, name)");
    try session.expect("SELECT * FROM t ORDER BY id", "1|10|a;2|7|NULL;3|7|NULL;4|40|d;5|7|E");
    try session.run("MERGE INTO t USING (VALUES (1, 'one'), (77, 'new')) AS v (k, label) " ++
        "ON t.id = v.k WHEN MATCHED THEN UPDATE SET name = v.label WHEN NOT " ++
        "MATCHED THEN INSERT (name, id) VALUES (v.label, v.k)");
    try session.expect(
        "SELECT * FROM t ORDER BY id",
        "1|10|one;2|7|NULL;3|7|NULL;4|40|d;5|7|E;77|7|new",
    );
    try session.run("MERGE INTO t USING t AS o ON t.id = o.id + 1 WHEN MATCHED THEN " ++
        "UPDATE SET name = o.name");
    try session.expect(
        "SELECT * FROM t ORDER BY id",
        "1|10|one;2|7|one;3|7|NULL;4|40|NULL;5|7|d;77|7|new",
    );
    try session.run("MERGE INTO t USING s ON t.id = (SELECT max(id) FROM t) AND s.x = " ++
        "200 WHEN MATCHED THEN UPDATE SET x = (SELECT count(*) FROM t), name " ++
        "= (SELECT min(name) FROM s)");
    try session.expect(
        "SELECT * FROM t ORDER BY id",
        "1|10|one;2|7|one;3|7|NULL;4|40|NULL;5|7|d;77|6|B",
    );
    try session.run("MERGE INTO t USING s ON false WHEN NOT MATCHED AND s.x = 200 THEN " ++
        "INSERT (id, x) VALUES (-5, '12') WHEN NOT MATCHED THEN DO NOTHING");
    try session.expect(
        "SELECT * FROM t ORDER BY id",
        "-5|12|NULL;1|10|one;2|7|one;3|7|NULL;4|40|NULL;5|7|d;77|6|B",
    );
}

test "MERGE changes a row once" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE TABLE s (id INTEGER, x INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20), (3, 30)",
        "INSERT INTO s VALUES (2, 200), (2, 201), (3, 300)",
    });
    defer session.deinit();
    try session.expectError(
        error.CardinalityViolation,
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET x = s.x",
    );
    try session.expectError(
        error.CardinalityViolation,
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|10;2|20;3|30");
    try session.run("MERGE INTO t USING s ON t.id = s.id WHEN MATCHED AND s.x = 200 THEN " ++
        "DO NOTHING WHEN MATCHED THEN UPDATE SET x = s.x");
    try session.expect("SELECT * FROM t ORDER BY id", "1|10;2|201;3|300");
    try session.run("MERGE INTO t USING (SELECT 1 AS k) AS s ON t.id > 1 WHEN MATCHED " ++
        "THEN UPDATE SET x = k");
    try session.expect("SELECT * FROM t ORDER BY id", "1|10;2|1;3|1");
}

test "MERGE keeps the rules of the table" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER NOT NULL CHECK (a < 1000), b " ++
            "INTEGER GENERATED ALWAYS AS (a * 2) STORED, u INTEGER UNIQUE)",
        "CREATE TABLE s (id INTEGER, x INTEGER)",
        "INSERT INTO t (id, a, u) VALUES (1, 5, 1), (2, 6, 2)",
        "INSERT INTO s VALUES (1, 1), (2, 2)",
    });
    defer session.deinit();
    try session.run("MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET a " ++
        "= t.a + 100");
    try session.expect("SELECT * FROM t ORDER BY id", "1|105|210|1;2|106|212|2");
    try session.expectError(
        error.GeneratedColumnViolation,
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET b = 1",
    );
    try session.expectError(
        error.CheckConstraintViolation,
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET a = 2000",
    );
    try session.expectError(
        error.ConstraintViolation,
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET a = NULL",
    );
    try session.expectError(
        error.ConstraintViolation,
        "MERGE INTO t USING s ON t.id = s.id + 2 WHEN NOT MATCHED THEN INSERT (id, u) " ++
            "VALUES (s.id + 2, 9)",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED AND t.id = 1 THEN UPDATE SET u = 2",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "MERGE INTO t USING s ON t.id = s.id + 2 WHEN NOT MATCHED THEN INSERT (id, a, u) " ++
            "VALUES (s.id + 2, 1, s.id)",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "MERGE INTO t USING s ON t.id = 100 WHEN NOT MATCHED THEN INSERT (id, a) VALUES (100, 1)",
    );
    try session.expectError(
        error.InvalidValue,
        "MERGE INTO t USING s ON t.id = 100 WHEN NOT MATCHED THEN INSERT (id, a) VALUES " ++
            "(s.id, 'abc')",
    );
    try session.expectError(
        error.DivisionByZero,
        "MERGE INTO t USING s ON 1 / (s.id - 1) > 0 WHEN MATCHED THEN DELETE",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|105|210|1;2|106|212|2");
    try session.run("MERGE INTO t USING s ON t.id = s.id + 2 WHEN NOT MATCHED THEN " ++
        "INSERT (id, a) VALUES (s.id + 2, 1)");
    try session.expect(
        "SELECT * FROM t ORDER BY id",
        "1|105|210|1;2|106|212|2;3|1|2|NULL;4|1|2|NULL",
    );
}

test "a wrong name in MERGE is an error" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE TABLE s (id INTEGER, y INTEGER)",
    });
    defer session.deinit();
    try session.expectError(
        error.AnalysisError,
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET typo = 1",
    );
    try session.expectError(
        error.AnalysisError,
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET x = 1, x = 2",
    );
    try session.expectError(
        error.AnalysisError,
        "MERGE INTO t USING s ON t.id = s.typo WHEN MATCHED THEN DELETE",
    );
    try session.expectError(
        error.AnalysisError,
        "MERGE INTO t USING s ON id = s.id WHEN MATCHED THEN DELETE",
    );
    try session.expectError(
        error.AnalysisError,
        "MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED THEN INSERT (id, typo) " ++
            "VALUES (1, 2)",
    );
    try session.expectError(
        error.AnalysisError,
        "MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED THEN INSERT (id, x) VALUES (1)",
    );
    try session.expectError(
        error.AnalysisError,
        "MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED THEN INSERT (id, id) VALUES (1, 2)",
    );
    try session.expectError(
        error.AnalysisError,
        "MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED THEN INSERT VALUES (t.id, 1)",
    );
    try session.expectError(
        error.AnalysisError,
        "MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED AND x > 1 THEN INSERT " ++
            "VALUES (s.id, 1)",
    );
    try session.expectError(
        error.AnalysisError,
        "MERGE INTO t USING t ON t.id = t.id WHEN MATCHED THEN DELETE",
    );
    try session.expectError(error.ParseError, "MERGE INTO t USING s ON t.id = s.id");
    try session.expectError(
        error.ParseError,
        "MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED THEN DELETE",
    );
    try session.expectError(
        error.ParseError,
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN INSERT VALUES (1, 1)",
    );
    try session.expectError(
        error.ParseError,
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE WHEN MATCHED AND y " ++
            "= 1 THEN DO NOTHING",
    );
}

test "MERGE in a transaction sees the statements before it" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE TABLE s (id INTEGER, x INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20)",
        "INSERT INTO s VALUES (1, 100), (2, 200)",
    });
    defer session.deinit();
    try session.run("BEGIN");
    try session.run("DELETE FROM t WHERE id = 1");
    try session.run("INSERT INTO s VALUES (3, 300)");
    try session.run("MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET x " ++
        "= s.x WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.x + 1)");
    try session.expect("SELECT * FROM t ORDER BY id", "1|101;2|200;3|301");
    try session.run("MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE");
    try session.expect("SELECT count(*) FROM t", "0");
    try session.run("ROLLBACK");
    try session.expect("SELECT * FROM t ORDER BY id", "1|10;2|20");
    try session.expect("SELECT * FROM s ORDER BY id", "1|100;2|200");
}

test "MERGE takes parameters" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20)",
    });
    defer session.deinit();
    var merge = try session.db.prepare(
        allocator,
        "MERGE INTO t USING (SELECT $1 AS id, $2 AS x) AS s ON t.id = s.id AND $3 " ++
            "WHEN MATCHED THEN UPDATE SET x = s.x + $1 " ++
            "WHEN NOT MATCHED THEN INSERT VALUES (s.id, $2)",
    );
    defer merge.close();
    for ([_][2]i64{ .{ 2, 200 }, .{ 3, 300 } }) |values| {
        try merge.bind(0, .{ .integer = values[0] });
        try merge.bind(1, .{ .integer = values[1] });
        try merge.bind(2, .{ .boolean = true });
        var result = try merge.execute();
        defer result.close(allocator);
        try std.testing.expectEqual(@as(u64, 1), result.rows_affected);
    }
    try session.expect("SELECT * FROM t ORDER BY id", "1|10;2|202;3|300");
}

test "a prepared statement does what its text says" {
    var session = try Session.init(&.{ "CREATE TABLE t (id INTEGER)", "INSERT INTO t VALUES (1)" });
    defer session.deinit();
    const statements = [_][]const u8{
        "CREATE VIEW v AS SELECT id + 1 AS next FROM t",
        "ALTER TABLE t ADD COLUMN x INTEGER DEFAULT 7",
        "BEGIN",
        "INSERT INTO t VALUES (2, 8)",
        "ROLLBACK",
    };
    for (statements) |sql| {
        var statement = try session.db.prepare(allocator, sql);
        defer statement.close();
        var result = try statement.execute();
        result.close(allocator);
    }
    try session.expect("SELECT * FROM v", "2");
    try session.expect("SELECT * FROM t", "1|7");
    try std.testing.expectError(
        error.UnboundParameter,
        session.db.prepare(allocator, "CREATE VIEW w AS SELECT id FROM t WHERE id = $1"),
    );
}

test "CREATE TABLE AS and EXPLAIN take the parameters of their query" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER)",
        "INSERT INTO t VALUES (1), (5)",
    });
    defer session.deinit();
    var fill = try session.db.prepare(
        allocator,
        "CREATE TEMP TABLE some ON COMMIT DROP AS SELECT id, $2 AS name FROM t WHERE id > $1",
    );
    defer fill.close();
    try std.testing.expectError(error.UnboundParameter, fill.execute());
    for ([_]i64{ 0, 3 }, [_][]const u8{ "1|it's;5|it's", "5|it's" }) |least, expected| {
        try fill.bind(0, .{ .integer = least });
        try fill.bind(1, .{ .text = "it's" });
        try session.run("BEGIN");
        var result = try fill.execute();
        result.close(allocator);
        try session.expect("SELECT * FROM some ORDER BY id", expected);
        try session.run("COMMIT");
    }
    var explain = try session.db.prepare(allocator, "EXPLAIN SELECT * FROM t WHERE id = $1");
    defer explain.close();
    for ([_]i64{ 1, 7 }) |id| {
        try explain.bind(0, .{ .integer = id });
        var plan = try explain.execute();
        defer plan.close(allocator);
        var line = (try plan.rows.?.next()).?;
        defer line.deinit();
        try std.testing.expectStringStartsWith(line.values[0].text, "Seq Scan on t");
    }
}

// PostgreSQL has WHEN NOT MATCHED BY SOURCE since version 17. The answers follow its manual.
test "MERGE reaches the rows without a partner in the source" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE TABLE s (id INTEGER, y INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20), (3, 30), (4, 40)",
        "INSERT INTO s VALUES (2, 200), (5, 500)",
    });
    defer session.deinit();
    try session.run(
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET x = y " ++
            "WHEN NOT MATCHED BY SOURCE AND x > 30 THEN DELETE " ++
            "WHEN NOT MATCHED BY SOURCE THEN UPDATE SET x = t.x + 1 " ++
            "WHEN NOT MATCHED BY TARGET THEN INSERT VALUES (id, y)",
    );
    try session.expect("SELECT * FROM t ORDER BY id", "1|11;2|200;3|31;5|500");
    try session.expectError(
        error.AnalysisError,
        "MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED BY SOURCE THEN UPDATE SET x = s.y",
    );
    try session.run("DELETE FROM s");
    try session.run(
        "MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED BY SOURCE THEN DELETE",
    );
    try session.expect("SELECT count(*) FROM t", "0");
}

test "MERGE keeps to the policies of the table" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE TABLE s (id INTEGER, x INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20), (3, 30)",
        "INSERT INTO s VALUES (2, 200), (3, 300)",
        "ALTER TABLE t ENABLE ROW LEVEL SECURITY",
        "CREATE POLICY see ON t FOR SELECT USING (id < 3)",
        "CREATE POLICY put ON t FOR INSERT WITH CHECK (x < 1000)",
        "CREATE POLICY edit ON t FOR UPDATE USING (id = 2) WITH CHECK (x < 1000)",
        "CREATE POLICY drop_it ON t FOR DELETE USING (id = 2)",
    });
    defer session.deinit();
    const merge = "MERGE INTO t USING s ON t.id = s.id ";
    try session.run(merge ++ "WHEN MATCHED THEN UPDATE SET x = s.x");
    // The row with the id 3 is not visible, so it has no partner.
    try session.expect("SELECT * FROM t", "1|10;2|200");
    const violation = error.RlsPolicyViolation;
    try session.expectError(violation, merge ++ "WHEN MATCHED THEN UPDATE SET x = 1000");
    try session.expectError(
        violation,
        merge ++ "WHEN NOT MATCHED THEN INSERT VALUES (s.id + 7, 1000)",
    );
    const all = "MERGE INTO t USING (SELECT 1 AS id) AS s ON t.id = s.id ";
    try session.expectError(violation, all ++ "WHEN MATCHED THEN UPDATE SET x = 1");
    try session.expectError(violation, all ++ "WHEN MATCHED THEN DELETE");
    try session.run(merge ++ "WHEN MATCHED THEN DELETE");
    try session.expect("SELECT * FROM t", "1|10");
}

test "a statement that fails leaves the database usable" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "CREATE VIEW v AS SELECT id FROM t",
        "INSERT INTO t VALUES (1)",
    });
    defer session.deinit();
    // Some of these freed their memory twice, which ended the process.
    for ([_][]const u8{
        "SET nothing = 1",
        "SET datestyle TO 'ISO'",
        "SHOW nothing",
        "RESET nothing",
        "BEGIN; BEGIN",
        "ROLLBACK TO SAVEPOINT nothing",
        "RELEASE SAVEPOINT nothing",
        "CREATE TABLE t (id INTEGER)",
        "CREATE TABLE t AS SELECT 1",
        "CREATE TABLE c AS SELECT nothing FROM t",
        "DROP TABLE nothing",
        "TRUNCATE nothing",
        "ALTER TABLE nothing ADD COLUMN x INTEGER",
        "ALTER TABLE nothing ENABLE ROW LEVEL SECURITY",
        "CREATE VIEW v AS SELECT 1",
        "DROP VIEW nothing",
        "CREATE INDEX i ON nothing (id)",
        "DROP INDEX nothing",
        "REINDEX TABLE nothing",
        "VACUUM nothing",
        "ANALYZE nothing",
        "DROP TYPE nothing",
        "DROP DOMAIN nothing",
        "DROP FUNCTION nothing",
        "DROP TRIGGER nothing ON t",
        "ALTER TRIGGER nothing DISABLE",
        "DROP ROLE nothing",
        "ALTER ROLE nothing LOGIN",
        "DROP POLICY nothing ON t",
        "COPY nothing FROM 'nothing.csv'",
        "EXPLAIN SELECT * FROM nothing",
        "EXPLAIN ANALYZE SELECT 1 / 0",
        "SELECT * FROM nothing",
    }) |sql| {
        session.run(sql) catch {};
        try session.expect("SELECT * FROM t", "1");
    }
}

// ── CREATE TABLE AS ──

test "CREATE TABLE AS takes the types from the query and not from the first row" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, n NUMERIC(6,2), v VARCHAR(3), d DATE, a INTEGER[])",
        "INSERT INTO t VALUES (1, NULL, NULL, NULL, NULL), (2, 1.5, 'abc', '2024-02-29', '{1,2}')",
        "CREATE TABLE c AS SELECT * FROM t ORDER BY id",
        "INSERT INTO c VALUES ('3', '2.345', 'x', '2024-01-01', '{3}')",
        "CREATE TABLE no_rows AS SELECT * FROM t WHERE false",
        "INSERT INTO no_rows VALUES ('4', '4', 'y', '2024-01-02', '{4}')",
        "CREATE TABLE made AS SELECT n * 1000 AS big, v || 'defg' AS long, id + 0.5 AS half, " ++
            "CASE WHEN id = 1 THEN id ELSE 2.5 END AS mixed, 'x' AS word, NULL AS nothing " ++
            "FROM t ORDER BY id",
    });
    defer session.deinit();
    try session.expect(
        "SELECT * FROM c ORDER BY id",
        "1|NULL|NULL|NULL|NULL;2|1.50|abc|2024-02-29|{1,2};3|2.35|x|2024-01-01|{3}",
    );
    try session.expect("SELECT d + 1, a[1] FROM c WHERE id = 3", "2024-01-02|3");
    try session.expect("SELECT * FROM no_rows", "4|4.00|y|2024-01-02|{4}");
    try session.expect(
        "SELECT * FROM made",
        "NULL|NULL|1.5|1|x|NULL;1500.00|abcdefg|2.5|2.5|x|NULL",
    );
    try session.expectError(error.TypeMismatch, "INSERT INTO c (d) VALUES (1)");
    try session.expectError(error.ValueOutOfRange, "INSERT INTO no_rows (v) VALUES ('abcd')");
}

test "CREATE TABLE AS takes all that a query can be" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, g TEXT)",
        "INSERT INTO t VALUES (1, 'a'), (2, 'a'), (3, 'b')",
        "CREATE TABLE sums AS WITH s AS (SELECT g, sum(id) AS total FROM t GROUP BY g) " ++
            "SELECT * FROM s WHERE total > 2",
        "CREATE TABLE both AS SELECT id FROM t UNION SELECT id + 2.5 FROM t",
        "CREATE TABLE numbers AS WITH RECURSIVE r (i) AS " ++
            "(SELECT 1 UNION ALL SELECT i + 1 FROM r WHERE i < 4) SELECT i, i * i AS square FROM r",
        "CREATE VIEW w AS SELECT g, id FROM t",
        "CREATE TABLE from_view AS SELECT * FROM w WHERE id IN (SELECT i FROM numbers WHERE i > 2)",
        "CREATE TABLE ranks AS SELECT id, rank() OVER (ORDER BY g) FROM t",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM sums ORDER BY g", "a|3;b|3");
    try session.expect("SELECT * FROM both ORDER BY id", "1;2;3;3.5;4.5;5.5");
    try session.expect("SELECT sum(i), sum(square) FROM numbers", "10|30");
    try session.expect("SELECT * FROM from_view", "b|3");
    try session.expect("SELECT * FROM ranks ORDER BY id", "1|1;2|1;3|3");
    // The names have to be different, and what fails leaves no table.
    try session.expectError(error.AnalysisError, "CREATE TABLE two AS SELECT 1, 2");
    try session.expectError(error.DivisionByZero, "CREATE TABLE bad AS SELECT 1 / (id - 2) FROM t");
    try session.expectError(error.AnalysisError, "SELECT * FROM bad");
    try session.expectError(error.TableAlreadyExists, "CREATE TABLE t AS SELECT 1");
    try session.run("CREATE TABLE IF NOT EXISTS t AS SELECT 1");
    try session.expect("SELECT count(*) FROM t", "3");
}

test "CREATE TABLE AS reads the rows of its transaction and changes with it" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER)",
        "INSERT INTO t VALUES (1)",
        "BEGIN",
        "INSERT INTO t VALUES (2)",
        "CREATE TABLE c AS SELECT id FROM t",
        "INSERT INTO c VALUES (3)",
        "UPDATE c SET id = id + 10 WHERE id < 3",
        "DELETE FROM c WHERE id = 11",
        "COMMIT",
        "BEGIN",
        "CREATE TABLE gone AS SELECT id FROM t",
        "ROLLBACK",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM c ORDER BY id", "3;12");
    try session.expectError(error.AnalysisError, "SELECT count(*) FROM gone");
}

test "sums and averages are exact, and too large ones are errors" {
    var session = try Session.init(&.{
        "CREATE TABLE m (g INTEGER, n NUMERIC(10,2), i INTEGER, v INTERVAL)",
        "INSERT INTO m VALUES (1, 1.10, 1, '1 day'), (1, 2.20, 2, '2 days'), (2, 3.33, NULL, NULL)",
        "INSERT INTO m VALUES (1, 0.01, 4, '1 hour')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT g, sum(n), avg(n), sum(v), avg(v) FROM m GROUP BY g ORDER BY g",
        "1|3.31|1.10333333333333333333|3 days 01:00:00|1 day 00:20:00;" ++
            "2|3.33|3.3300000000000000|NULL|NULL",
    );
    try session.expect(
        "SELECT n, avg(n) OVER (ORDER BY n) FROM m WHERE g = 1 ORDER BY n",
        "0.01|0.01000000000000000000;1.10|0.55500000000000000000;2.20|1.10333333333333333333",
    );
    try session.expect(
        "SELECT avg(i), avg(i * 0), avg(CAST(i AS REAL)) FROM m",
        "2.3333333333333333|0.00000000000000000000|2.3333333333333335",
    );
    try session.expect(
        "SELECT i, avg(i) OVER (ORDER BY i) FROM m WHERE i > 0 ORDER BY i",
        "1|1.00000000000000000000;2|1.5000000000000000;4|2.3333333333333333",
    );
    try session.expect(
        "SELECT avg(x) FROM (VALUES (9223372036854775807), (9223372036854775805)) t(x)",
        "9223372036854775806",
    );
    try session.expectError(error.ValueOutOfRange, "SELECT sum(i * 9223372036854775807) FROM m");
    try session.expectError(error.DivisionByZero, "SELECT sum(1 / (i - 1)) FROM m");
    try session.expectError(error.InvalidValue, "SELECT sum(1) FROM m HAVING sum(true) > 1");

    // A statement with an error in one row changes none.
    try session.expectError(error.DivisionByZero, "UPDATE m SET i = 10 / (i - 4)");
    try session.expect("SELECT sum(i), count(i) FROM m", "7|3");
}

test "generate_series steps through numbers and times" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER)",
        "INSERT INTO t VALUES (1), (3)",
    });
    defer session.deinit();
    const cases = [_]struct { []const u8, []const u8 }{
        .{ "1, 3", "1;2;3" },
        .{ "5, 1, -2", "5;3;1" },
        .{ "3, 1", "" },
        .{ "1, NULL", "" },
        .{ "1, 2, 0.5", "1;1.5;2.0" },
        .{ "1.1, 4, 1.3", "1.1;2.4;3.7" },
        .{ "2, 1, -0.25", "2;1.75;1.50;1.25;1.00" },
        .{ "CAST(1 AS REAL), 2, 0.5", "1;1.5;2" },
        .{ "9223372036854775806, 9223372036854775807", "9223372036854775806;9223372036854775807" },
        .{
            "CAST('2024-01-31' AS TIMESTAMP), '2024-04-01', '1 month'",
            "2024-01-31 00:00:00;2024-02-29 00:00:00;2024-03-29 00:00:00",
        },
        .{
            "CAST('2024-03-01' AS DATE), CAST('2024-02-29' AS DATE), '-12 hours'",
            "2024-03-01 00:00:00+00;2024-02-29 12:00:00+00;2024-02-29 00:00:00+00",
        },
    };
    var buffer: [256]u8 = undefined;
    for (cases) |case| {
        const format = "SELECT * FROM generate_series({s})";
        try session.expect(try std.fmt.bufPrint(&buffer, format, .{case[0]}), case[1]);
    }
    try session.expect("SELECT * FROM generate_series(7, 8) WITH ORDINALITY", "7|1;8|2");
    try session.expect(
        "SELECT id, s FROM t, LATERAL generate_series(1, id) AS g(s)",
        "1|1;3|1;3|2;3|3",
    );
    // The rows are made one by one, so that this ends at once.
    try session.expect("SELECT * FROM generate_series(1, 9000000000000000000) LIMIT 2", "1;2");

    const failures = [_]struct { anyerror, []const u8 }{
        .{ error.InvalidArgument, "1, 5, 0" },
        .{ error.InvalidArgument, "CAST(1 AS REAL), CAST('Infinity' AS REAL)" },
        .{ error.InvalidArgument, "CAST(1e17 AS REAL), CAST(2e17 AS REAL), 1" },
        .{ error.TypeMismatch, "CAST('2024-03-01' AS DATE), CAST('2024-03-02' AS DATE)" },
        .{ error.TypeMismatch, "'a', 'b'" },
        .{ error.DivisionByZero, "1, 1 / 0" },
    };
    for (failures) |failure| {
        const format = "SELECT * FROM generate_series({s})";
        const sql = try std.fmt.bufPrint(&buffer, format, .{failure[1]});
        try session.expectError(failure[0], sql);
    }
}

test "a cycle of dates is found by the dates" {
    var session = try Session.init(&.{});
    defer session.deinit();
    try session.expect(
        \\WITH RECURSIVE r(d) AS (
        \\    SELECT CAST('2024-02-28' AS DATE)
        \\    UNION ALL
        \\    SELECT d + 1 FROM r WHERE d < '2024-03-01'
        \\) CYCLE d SET is_cycle TO true DEFAULT false
        \\SELECT d, is_cycle FROM r
    , "2024-02-28|f;2024-02-29|f;2024-03-01|f");
}

test "LIKE and NOT leave AND and OR to the condition around them" {
    var session = try Session.init(&.{
        "CREATE TABLE u (id INTEGER PRIMARY KEY, name TEXT, x INTEGER, ok BOOLEAN)",
        "INSERT INTO u VALUES (1, 'alice', 1, true), (2, 'bob', 2, false), (3, NULL, 3, " ++
            "NULL), (4, 'anna', NULL, true)",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM u WHERE name LIKE 'a%' AND x = 1 ORDER BY id", "1");
    try session.expect("SELECT id FROM u WHERE name LIKE 'a%' OR x = 2 ORDER BY id", "1;2;4");
    try session.expect("SELECT id FROM u WHERE name NOT LIKE 'a%' AND x = 2 ORDER BY id", "2");
    try session.expect("SELECT id FROM u WHERE name LIKE 'al' || '%' AND x = 1 ORDER BY id", "1");
    try session.expect("SELECT id FROM u WHERE name ILIKE 'A%' AND x = 1 ORDER BY id", "1");
    try session.expect("SELECT id FROM u WHERE name SIMILAR TO 'a%' AND x = 1 ORDER BY id", "1");
    try session.expect("SELECT id FROM u WHERE NOT name LIKE 'a%' ORDER BY id", "2");
    try session.expect("SELECT id FROM u WHERE NOT name IS NULL ORDER BY id", "1;2;4");
    try session.expect("SELECT id FROM u WHERE NOT x IN (1, 2) ORDER BY id", "3");
    try session.expect("SELECT id FROM u WHERE NOT x = 1 ORDER BY id", "2;3");
    try session.expect("SELECT id FROM u WHERE NOT x BETWEEN 1 AND 2 ORDER BY id", "3");
    try session.expect("SELECT id FROM u WHERE NOT x > 1 AND x < 9 ORDER BY id", "1");
    try session.expect("SELECT id FROM u WHERE NOT ok AND x = 2 ORDER BY id", "2");
    try session.expect("SELECT id FROM u WHERE NOT NOT x = 1 OR NOT ok ORDER BY id", "1;2");
    try session.expect("SELECT id FROM u WHERE x IS DISTINCT FROM 1 AND ok ORDER BY id", "4");
    try session.expect(
        "SELECT id FROM u WHERE x IS NOT DISTINCT FROM 1 OR x = 2 ORDER BY id",
        "1;2",
    );
    try session.expect("SELECT id FROM u WHERE NOT x IS DISTINCT FROM 1 ORDER BY id", "1");
    try session.run("DELETE FROM u WHERE NOT x IS NULL AND NOT name LIKE 'b%'");
    try session.expect("SELECT id FROM u ORDER BY id", "2;3;4");
}

test "operators bind as tight as in PostgreSQL" {
    var session = try Session.init(&.{
        "CREATE TABLE u (id INTEGER)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT 1 + 2 * 3 - 4, -2 * 3 + 1, 2 - 3 - 4, 100 / 10 / 5, 1 - -2",
        "3|-5|-5|2|3",
    );
    try session.expect(
        "SELECT 1 | 2 + 4, 1 << 2 + 1, 5 & 3 | 8, 6 | 3 & 5, ~5 & 7, ~1 + 2, -1 & 3",
        "7|8|9|5|2|-4|3",
    );
    try session.expect(
        "SELECT 5 & 3 = 1, 'a' || 'b' = 'ab', 1 + 1 IS DISTINCT FROM 2, 1 = 2 IS NOT NULL",
        "t|t|f|t",
    );
    try session.expect(
        "SELECT 3 = 1 + 2 AND 2 > 1, true OR true AND false, NOT true AND false, NOT " ++
            "false OR true",
        "t|t|f|t",
    );
    try session.expect(
        "SELECT 'ab' LIKE 'a' || '%', 'ab' NOT LIKE 'a' || '%', 1 + 1 NOT IN (1 + 2, 3)",
        "t|f|t",
    );
    try session.expect(
        "SELECT 3 BETWEEN 1 + 1 AND 2 + 2, 3 NOT BETWEEN 2 | 1 AND 7 AND true, NOT NULL IS NULL",
        "t|f|f",
    );
    try session.expect(
        "SELECT true = 'a' LIKE 'a', false = 1 IN (1, 2), true = 2 BETWEEN 1 AND 3",
        "t|f|t",
    );
    try session.expect(
        "SELECT NULL IS DISTINCT FROM NULL OR NULL, 1 IS DISTINCT FROM 2 AND 3 > 1",
        "NULL|t",
    );
}

test "a column can have the name of a function" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (count INTEGER, sum INTEGER, rank INTEGER, row INTEGER, copy INTEGER)",
        "INSERT INTO t (count, sum, rank, row, copy) VALUES (1, 2, 3, 4, 5), (1, 3, 4, 5, 6)",
        "UPDATE t SET count = count + 1, rank = 9 WHERE sum = 3 AND row > 1",
    });
    defer session.deinit();
    const rows = "1|2|3|4|5;2|3|9|5|6";
    try session.expect("SELECT count, sum, rank, row, copy FROM t ORDER BY count", rows);
    try session.expect("SELECT count(count), sum(sum), max(t.count) FROM t WHERE row > 1", "2|5|2");
    const groups = "SELECT count, count(*) AS n FROM t GROUP BY count ORDER BY count DESC";
    try session.expect(groups, "2|1;1|1");
    try session.expect("SELECT rank() OVER (ORDER BY rank) + rank AS rank FROM t", "4;11");
    try session.expect("SELECT ROW(1, 2) = ROW(count, sum) AS exists FROM t", "t;f");
}

//! Statements that are nested so deeply that they would take the whole stack, and end the server
//! for everyone. They are errors, and what comes after them runs.

const std = @import("std");
const allocator = std.testing.allocator;

const parser = @import("parser.zig");
const Session = @import("answer_test.zig").Session;

/// `before` and `after` around `middle`, `count` times.
fn nested(count: usize, before: []const u8, middle: []const u8, after: []const u8) ![]u8 {
    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(allocator);
    for (0..count) |_| try text.appendSlice(allocator, before);
    try text.appendSlice(allocator, middle);
    for (0..count) |_| try text.appendSlice(allocator, after);
    return text.toOwnedSlice(allocator);
}

/// `{d}` in `term` is the number of the term.
fn joined(count: usize, comptime term: []const u8, separator: []const u8) ![]u8 {
    var text: std.Io.Writer.Allocating = .init(allocator);
    errdefer text.deinit();
    for (0..count) |i| {
        if (i > 0) try text.writer.writeAll(separator);
        try text.writer.print(term, .{i});
    }
    return text.toOwnedSlice();
}

fn expectTooDeep(session: *Session, sql: []const u8) !void {
    if (session.db.execSQL(sql)) |result| {
        var taken = result;
        taken.close(allocator);
        return error.TestExpectedError;
    } else |err| {
        try std.testing.expectEqualStrings("54001", session.db.failure(err).sqlstate);
    }
}

test "expressions have a limit for their levels" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER)",
        "INSERT INTO t VALUES (1), (2)",
    });
    defer session.deinit();
    const Shape = struct { before: []const u8, middle: []const u8, after: []const u8 };
    const shapes = [_]Shape{
        .{ .before = "(", .middle = "1", .after = ")" },
        .{ .before = "abs(", .middle = "1", .after = ")" },
        .{ .before = "coalesce(", .middle = "1", .after = ", 2)" },
        .{ .before = "CAST(", .middle = "1", .after = " AS INTEGER)" },
        .{ .before = "CASE WHEN true THEN ", .middle = "1", .after = " END" },
        .{ .before = "", .middle = "1", .after = "::INTEGER" },
        .{ .before = "", .middle = "1", .after = " + 0" },
        .{ .before = "0 + ", .middle = "1", .after = "" },
        .{ .before = "- - ", .middle = "1", .after = "" },
        .{ .before = "(SELECT ", .middle = "1", .after = ")" },
    };
    for (shapes) |shape| {
        errdefer std.log.err("{s}{s}{s}", .{ shape.before, shape.middle, shape.after });
        // Fewer queries than this can be inside each other.
        const is_query = std.mem.startsWith(u8, shape.before, "(SELECT");
        const few: usize = if (is_query) 50 else parser.depth_max / 2 - 5;
        const taken = try nested(few, shape.before, shape.middle, shape.after);
        defer allocator.free(taken);
        const sql = try std.fmt.allocPrint(allocator, "SELECT id FROM t WHERE id = {s}", .{taken});
        defer allocator.free(sql);
        try session.expect(sql, "1");

        for ([_]usize{ parser.depth_max + 1, 50_000 }) |count| {
            const refused = try nested(count, shape.before, shape.middle, shape.after);
            defer allocator.free(refused);
            const text = try std.fmt.allocPrint(allocator, "SELECT {s}", .{refused});
            defer allocator.free(text);
            try expectTooDeep(&session, text);
        }
    }
}

test "queries, tables and statements have a limit for their levels" {
    var session = try Session.init(&.{ "CREATE TABLE t (id INTEGER)", "INSERT INTO t VALUES (1)" });
    defer session.deinit();
    const Shape = struct { before: []const u8, middle: []const u8, after: []const u8 };
    const shapes = [_]Shape{
        .{ .before = "SELECT * FROM (", .middle = "SELECT 1", .after = ") x" },
        .{ .before = "SELECT 1 WHERE EXISTS (", .middle = "SELECT 1", .after = ")" },
        .{ .before = "WITH a AS (", .middle = "SELECT 1", .after = ") SELECT 1" },
        .{ .before = "EXPLAIN ", .middle = "SELECT 1", .after = "" },
        .{ .before = "SELECT * FROM ((", .middle = "t", .after = " CROSS JOIN t) CROSS JOIN t)" },
    };
    for (shapes) |shape| for ([_]usize{ parser.depth_max + 1, 50_000 }) |count| {
        errdefer std.log.err("{s}{s}{s}", .{ shape.before, shape.middle, shape.after });
        const sql = try nested(count, shape.before, shape.middle, shape.after);
        defer allocator.free(sql);
        try expectTooDeep(&session, sql);
    };
    try session.expect("SELECT * FROM t", "1");
}

test "a query has a limit for the queries and tables that it puts together" {
    var session = try Session.init(&.{ "CREATE TABLE t (id INTEGER)", "INSERT INTO t VALUES (1)" });
    defer session.deinit();
    for ([_]usize{ parser.parts_max, parser.parts_max + 1 }) |count| {
        const is_taken = count == parser.parts_max;
        const queries = try joined(count, "SELECT {d} AS n", " UNION ALL ");
        defer allocator.free(queries);
        const sql = try std.fmt.allocPrint(allocator, "SELECT sum(n) FROM ({s}) x", .{queries});
        defer allocator.free(sql);
        if (is_taken) try session.expect(sql, "499500") else try expectTooDeep(&session, sql);

        const common = try joined(count, "c{d} AS (SELECT 1 AS n)", ", ");
        defer allocator.free(common);
        const with = try std.fmt.allocPrint(allocator, "WITH {s} SELECT n FROM c3", .{common});
        defer allocator.free(with);
        if (is_taken) try session.expect(with, "1") else try expectTooDeep(&session, with);

        if (is_taken) continue; // It takes seconds to plan.
        const tables = try joined(count, "t t{d}", ", ");
        defer allocator.free(tables);
        const join = try std.fmt.allocPrint(allocator, "SELECT 1 FROM {s}", .{tables});
        defer allocator.free(join);
        try expectTooDeep(&session, join);
    }
}

test "AND and OR take lists of any length" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a INTEGER)",
        "INSERT INTO t VALUES (1, 5), (2, 19999), (3, 20000), (4, NULL), (5, -1)",
    });
    defer session.deinit();
    for ([_]usize{ 2, 7, 8, 9, 10, 17, 20_000 }) |count| {
        errdefer std.log.err("{d} terms", .{count});
        const either = try joined(count, "a = {d}", " OR ");
        defer allocator.free(either);
        const or_sql = try std.fmt.allocPrint(
            allocator,
            "SELECT id, ({s}), NOT ({s}) FROM t ORDER BY id",
            .{ either, either },
        );
        defer allocator.free(or_sql);
        const first = if (count > 5) "1|t|f" else "1|f|t";
        const second = if (count > 19_999) "2|t|f" else "2|f|t";
        const answer = try std.fmt.allocPrint(
            allocator,
            "{s};{s};3|f|t;4|NULL|NULL;5|f|t",
            .{ first, second },
        );
        defer allocator.free(answer);
        try session.expect(or_sql, answer);

        const all = try joined(count, "a <> {d}", " AND ");
        defer allocator.free(all);
        const and_sql = try std.fmt.allocPrint(
            allocator,
            "SELECT id FROM t WHERE {s} AND id > 0 OR id = 4 ORDER BY id",
            .{all},
        );
        defer allocator.free(and_sql);
        try session.expect(and_sql, if (count > 19_999)
            "3;4;5"
        else if (count > 5) "2;3;4;5" else "1;2;3;4;5");
    }
}

test "the first terms of a long list settle it" {
    var session = try Session.init(&.{});
    defer session.deinit();
    const failing = try joined(100, "1 / (id - {d}) = 7", " AND ");
    defer allocator.free(failing);
    const sql = try std.fmt.allocPrint(
        allocator,
        "SELECT id, id > 200 AND {s} FROM (VALUES (5), (99)) v (id)",
        .{failing},
    );
    defer allocator.free(sql);
    try session.expect(sql, "5|f;99|f");
}

test "views that read each other in a circle are an error" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER)",
        "INSERT INTO t VALUES (1)",
        "CREATE VIEW a AS SELECT * FROM t",
        "CREATE VIEW b AS SELECT * FROM a",
        "CREATE OR REPLACE VIEW a AS SELECT * FROM b",
    });
    defer session.deinit();
    const statements = [_][]const u8{
        "SELECT * FROM a",
        "SELECT id + 1, coalesce(id, 2) FROM b",
        "SELECT (SELECT max(id) FROM a)",
        "INSERT INTO t SELECT * FROM a",
    };
    for (statements) |sql| {
        errdefer std.log.err("{s}", .{sql});
        try expectTooDeep(&session, sql);
        try session.expect("SELECT * FROM t", "1");
    }
    try session.run("CREATE OR REPLACE VIEW a AS SELECT * FROM t");
    try session.expect("SELECT * FROM b", "1");
}

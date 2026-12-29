//! Conditions with a JSONPATH and GIN indexes: `data @? '$.tags[*] ? (@ == "new")'`.

const std = @import("std");
const allocator = std.testing.allocator;

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;
const json_path = @import("json_path.zig");

/// Whether a GIN index has found the rows of a query.
fn usesIndex(session: *Session, sql: []const u8) !bool {
    var result = try session.db.execSQL(sql);
    defer result.close(allocator);
    return result._ops.?.gin_index_scan != null;
}

test "an index finds the documents that a path can fit" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, data JSONB)",
        "INSERT INTO t VALUES (1, '{\"tags\": [\"new\", \"red\"], \"price\": 5}'), " ++
            "(2, '{\"tags\": \"new\", \"price\": 7.50}'), (3, '{\"by\": {\"name\": \"Kim\"}}'), " ++
            "(4, '[1, [2, {\"price\": [7.5]}]]'), (5, '\"new\"'), (6, NULL), (7, '{\"on\": true}')",
        "CREATE INDEX t_data ON t USING gin (data)",
    });
    defer session.deinit();
    const cases = [_]struct { []const u8, []const u8, bool }{
        .{ "data @? '$.tags[*] ? (@ == \"new\")'", "1;2", true },
        .{ "data @? '$.tags ? (@ == \"new\")'", "1;2", true },
        .{ "data @? 'strict $.tags ? (@ == \"new\")'", "2", true },
        .{ "data @@ '$.tags[*] == \"new\"'", "1;2", true },
        .{ "data @@ '\"new\" == $.tags[*]'", "1;2", true },
        .{ "data @@ '$.price == 7.5'", "2", true },
        .{ "data @@ '$.**.price == 7.5'", "2;4", true },
        .{ "data @? '$.price ? (@ > 6)'", "2", true },
        .{ "data @@ '$ == \"new\"'", "5", true },
        .{ "data @@ '$[*] == 1'", "4", true },
        .{ "data @@ '$.on'", "7", true },
        .{ "data @? '$.by.name'", "3", true },
        .{ "data @? '$.by ? (@.name starts with \"K\")'", "3", true },
        .{ "data @? '$ ? (@.price == 5 || @.by.name == \"Kim\")'", "1;3", true },
        .{ "data @? '$ ? (exists (@.tags) && @.price < 6)'", "1", true },
        .{ "data @@ '$.price * 2 == 15'", "2", true },
        .{ "data @? '$.tags.size() ? (@ == 2)'", "1", true },
        .{ "data @? '$.keyvalue() ? (@.key == \"on\")'", "7", false },
        .{ "data @? '$.* ? (@ == 5)'", "1", false },
        .{ "data @@ '!($.price == 5)'", "2;3;4;5;7", false },
        .{ "data @? '$ ? (@.price == 5 || !exists (@.on))'", "1;2;3;4;5", false },
        .{ "data @? '$ ? ((@.price == 5) is unknown)'", "", false },
        // It says whether the price is 5, and finds that for each document.
        .{ "data @? '$.price == 5'", "1;2;3;4;5;7", false },
        .{ "data @? '1'", "1;2;3;4;5;7", false },
    };
    for (cases) |case| {
        errdefer std.debug.print("{s}\n", .{case[0]});
        const parts = .{ "SELECT id FROM t WHERE ", case[0], " ORDER BY id" };
        const sql = try std.mem.concat(allocator, u8, &parts);
        defer allocator.free(sql);
        try std.testing.expectEqual(case[2], try usesIndex(&session, sql));
        try session.expect(sql, case[1]);
    }
}

/// The text of a path is stored, and read again.
fn expectReadable(path: []const u8) !void {
    const text = try json_path.normalized(allocator, path);
    defer allocator.free(text);
    errdefer std.debug.print("{s} is {s}\n", .{ path, text });
    const again = try json_path.normalized(allocator, text);
    defer allocator.free(again);
    try std.testing.expectEqualStrings(text, again);
}

test "the text of a path can be read again" {
    // PostgreSQL cannot do so with its texts of these.
    try expectReadable("(!($ == 1)).type()");
    try expectReadable("(exists ($)).type()");
    try expectReadable("(($ == 1) is unknown).type()");
    try expectReadable("exists (($ == 1).type())");
    try expectReadable("($ + 1).abs() + (-$).abs()");
}

test "a path can have many conditions, but no endless depth" {
    var path: std.Io.Writer.Allocating = .init(allocator);
    defer path.deinit();
    try path.writer.writeAll("$ == 0");
    for (0..1500) |number| try path.writer.print(" || $ == {d}", .{number});
    try expectReadable(path.written());
    for (0..1500) |number| try path.writer.print(" || $ == {d}", .{number});
    try std.testing.expectError(error.ValueOutOfRange, expectReadable(path.written()));

    path.clearRetainingCapacity();
    try path.writer.splatByteAll('(', 100_000);
    try path.writer.writeByte('$');
    try path.writer.splatByteAll(')', 100_000);
    try expectReadable(path.written());

    for ([_][]const u8{ "$ ? (exists (", "$[" }) |start| {
        path.clearRetainingCapacity();
        try path.writer.splatBytesAll(start, 100_000);
        try std.testing.expectError(error.ValueOutOfRange, expectReadable(path.written()));
    }
    path.clearRetainingCapacity();
    try path.writer.splatByteAll('-', 100_000);
    try path.writer.writeByte('$');
    try std.testing.expectError(error.ValueOutOfRange, expectReadable(path.written()));
}

const keys = [_][]const u8{ "a", "b", "c" };
const scalars = [_][]const u8{ "null", "true", "false", "0", "1", "1.50", "\"x\"", "\"xy\"" };

fn oneOf(random: std.Random, texts: []const []const u8) []const u8 {
    return texts[random.uintLessThan(usize, texts.len)];
}

fn writeDocument(random: std.Random, writer: *std.Io.Writer, depth: u8) std.Io.Writer.Error!void {
    const kind = if (depth == 0) 0 else random.uintLessThan(u8, 5);
    if (kind == 0) return writer.writeAll(oneOf(random, &scalars));
    const is_object = kind > 2;
    try writer.writeByte(if (is_object) '{' else '[');
    for (0..random.uintLessThan(usize, 4)) |i| {
        if (i > 0) try writer.writeByte(',');
        if (is_object) try writer.print("\"{s}\":", .{oneOf(random, &keys)});
        try writeDocument(random, writer, depth - 1);
    }
    try writer.writeByte(if (is_object) '}' else ']');
}

fn writePath(random: std.Random, writer: *std.Io.Writer, start: []const u8, depth: u8) !void {
    try writer.writeAll(start);
    for (0..random.uintLessThan(usize, 4)) |_| switch (random.uintLessThan(u8, 12)) {
        0...4 => try writer.print(".{s}", .{oneOf(random, &keys)}),
        5 => try writer.writeAll("[*]"),
        6 => try writer.writeAll("[0, last]"),
        7 => try writer.writeAll(".*"),
        8 => try writer.writeAll(oneOf(random, &.{ ".**", ".**{1}", ".**{last}" })),
        9 => try writer.writeAll(oneOf(random, &.{ ".size()", ".type()", ".keyvalue()" })),
        else => if (depth > 0) {
            try writer.writeAll(" ? (");
            try writeCondition(random, writer, "@", depth - 1);
            try writer.writeAll(")");
        },
    };
}

fn writeCondition(
    random: std.Random,
    writer: *std.Io.Writer,
    start: []const u8,
    depth: u8,
) (std.Io.Writer.Error)!void {
    const own = if (random.uintLessThan(u8, 6) == 0) "$" else start;
    switch (random.uintLessThan(u8, if (depth == 0) 7 else 12)) {
        0, 1, 2 => {
            try writePath(random, writer, own, 0);
            const sign = oneOf(random, &.{ "==", "==", "==", "!=", "<", ">=" });
            try writer.print(" {s} {s}", .{ sign, oneOf(random, &scalars) });
        },
        3 => {
            try writer.print("{s} == ", .{oneOf(random, &scalars)});
            try writePath(random, writer, own, 0);
        },
        4 => {
            try writePath(random, writer, own, 0);
            try writer.writeAll(" == ");
            try writePath(random, writer, start, 0);
        },
        5 => {
            try writePath(random, writer, own, 0);
            try writer.writeAll(" starts with \"x\"");
        },
        6 => {
            try writer.writeAll("exists (");
            try writePath(random, writer, own, depth);
            try writer.writeAll(")");
        },
        else => |kind| {
            try writer.writeAll(if (kind == 7) "!(" else "(");
            try writeCondition(random, writer, start, depth - 1);
            if (kind == 8) return writer.writeAll(") is unknown");
            if (kind == 7) return writer.writeAll(")");
            try writer.writeAll(if (kind < 11) ") && (" else ") || (");
            try writeCondition(random, writer, start, depth - 1);
            try writer.writeAll(")");
        },
    }
}

test "a path finds the same documents with an index and without one" {
    var prng: std.Random.DefaultPrng = .init(std.testing.random_seed);
    const random = prng.random();
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, data JSONB)",
        "CREATE TABLE u (id INTEGER, data JSONB)",
    });
    defer session.deinit();
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    var sql: std.Io.Writer.Allocating = .init(allocator);
    defer sql.deinit();
    try sql.writer.writeAll("INSERT INTO t VALUES ");
    for (0..150) |id| {
        try sql.writer.print("{s}({d}, '", .{ if (id > 0) ", " else "", id });
        try writeDocument(random, &sql.writer, 3);
        try sql.writer.writeAll("')");
    }
    try session.run(sql.written());
    try session.run("INSERT INTO u SELECT * FROM t");
    try session.run("CREATE INDEX t_data ON t USING gin (data)");
    for (0..200) |_| {
        sql.clearRetainingCapacity();
        const mode = if (random.uintLessThan(u8, 4) == 0) "strict " else "";
        const is_match = random.boolean();
        try sql.writer.print("data {s} '{s}", .{ if (is_match) "@@" else "@?", mode });
        const start = sql.written().len;
        if (is_match) {
            try writeCondition(random, &sql.writer, "$", 2);
        } else try writePath(random, &sql.writer, "$", 2);
        try expectReadable(sql.written()[start..]);
        try sql.writer.writeAll("'");
        errdefer std.debug.print("{s}\n", .{sql.written()});
        var texts: [2][]const u8 = undefined;
        for (&texts, [_][]const u8{ "t", "u" }) |*text, table| {
            text.* = try std.fmt.allocPrint(
                arena.allocator(),
                "SELECT string_agg(id::text, ',' ORDER BY id) FROM {s} WHERE {s}",
                .{ table, sql.written() },
            );
        }
        const answer = try session.answerOf(texts[1]);
        defer allocator.free(answer);
        try session.expect(texts[0], answer);
    }
}

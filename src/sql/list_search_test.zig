//! Indexes that list what is in the values of more than one column.

const std = @import("std");
const allocator = std.testing.allocator;

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;
const index_check = @import("index_check.zig");

/// Whether the query finds its rows in a list.
fn usesList(session: *Session, sql: []const u8) !bool {
    var result = try session.db.exec(sql);
    defer result.close(allocator);
    const operators = result._ops orelse return false;
    return operators.gin_index_scan != null;
}

/// A condition for a column of `t (id, tenant, name, tags, doc, pairs)`.
fn writePart(random: std.Random, writer: *std.Io.Writer) !void {
    const number = random.uintLessThan(u8, 6);
    switch (random.uintLessThan(u8, 16)) {
        0 => try writer.print("tenant = {d}", .{number}),
        1 => try writer.print("tenant IN ({d}, {d}, NULL)", .{ number, number + 2 }),
        2 => try writer.print("name LIKE '%me {d}%'", .{number}),
        3 => try writer.print("name = 'name {d}{d}'", .{ number, number }),
        4 => try writer.print("tags @> '{{t{d}}}'", .{number}),
        5 => try writer.print("tags @> '{{t{d},t{d}}}'", .{ number, number + 1 }),
        6 => try writer.print("doc @> '{{\"a\": {d}}}'", .{number}),
        7 => try writer.print("lower(name) = 'name {d}'", .{number}),
        8 => try writer.print("'t{d}' = ANY (tags)", .{number}),
        9 => try writer.print("doc ? 'k{d}'", .{number}),
        10 => try writer.print("doc ?| ARRAY['k{d}', NULL, 'k{d}']", .{ number, number / 2 }),
        11 => try writer.print("doc ?& ARRAY['k{d}', 'a']", .{number}),
        12 => try writer.print("pairs ? 'k{d}'", .{number}),
        13 => try writer.print("pairs ?| ARRAY['k{d}', NULL, 'k{d}']", .{ number, number / 2 }),
        14 => try writer.print("pairs ?& ARRAY['k{d}', 'k{d}']", .{ number, number / 2 }),
        15 => try writer.print("pairs @> 'k{d}=>{d}'", .{ number, number % 2 }),
        else => unreachable,
    }
}

fn writeCondition(random: std.Random, writer: *std.Io.Writer) !void {
    for (0..random.uintLessThan(u8, 3)) |_| {
        try writePart(random, writer);
        try writer.writeAll(if (random.boolean()) " AND " else " OR ");
    }
    try writePart(random, writer);
}

test "an index with lists of several columns finds the rows of the condition" {
    var session: Session = try .init(&.{
        "CREATE EXTENSION pg_trgm",
        "CREATE EXTENSION hstore",
        "CREATE TABLE t (id INTEGER, tenant INTEGER, name TEXT, tags TEXT[], doc JSONB, " ++
            "pairs HSTORE)",
        "INSERT INTO t SELECT i, i % 7, 'name ' || i % 50, " ++
            "ARRAY['t' || i % 6, 't' || i % 5], " ++
            "jsonb_build_object('a', i % 9, 'k' || i % 11, 1), " ++
            "hstore('k' || i % 8, (i % 2)::text) || hstore('k' || i % 3, NULL) " ++
            "FROM generate_series(1, 400) AS i",
        "INSERT INTO t VALUES (401, 3, NULL, NULL, '[\"k1\", [\"k2\"], {\"k3\": 1}]', ''), " ++
            "(402, NULL, 'name 3', '{}', '{}', NULL), (403, NULL, NULL, NULL, NULL, NULL), " ++
            "(404, NULL, NULL, '{t3}', '\"k4\"', 'k4=>0')",
        "CREATE INDEX several ON t USING gin " ++
            "(tenant, name gin_trgm_ops, tags, doc, lower(name), pairs)",
        "CREATE TABLE plain AS SELECT * FROM t",
    });
    defer session.deinit();
    var random_state: std.Random.DefaultPrng = .init(std.testing.random_seed);
    const random = random_state.random();

    var used_count: u32 = 0;
    for (0..250) |i| {
        if (i % 25 == 24) for ([_][]const u8{ "t", "plain" }) |table| {
            var buffer: [200]u8 = undefined;
            const change = "UPDATE {s} SET tenant = tenant + 1, tags = tags[2:2], " ++
                "pairs = pairs - 'k1'::text || 'k5=>1', name = 'Name 7' WHERE id % 40 = {d}";
            try session.run(try std.fmt.bufPrint(&buffer, change, .{ table, i % 40 }));
            const removal = "DELETE FROM {s} WHERE id % 45 = {d}";
            try session.run(try std.fmt.bufPrint(&buffer, removal, .{ table, i % 45 }));
        };
        var buffer: [600]u8 = undefined;
        var condition: std.Io.Writer = .fixed(&buffer);
        try writeCondition(random, &condition);
        errdefer std.log.err("{s}", .{condition.buffered()});
        var sql_buffer: [700]u8 = undefined;
        const query = "SELECT id FROM {s} WHERE {s} ORDER BY id";
        const plain = try std.fmt.bufPrint(&sql_buffer, query, .{ "plain", condition.buffered() });
        const wanted = try session.answerOf(plain);
        defer allocator.free(wanted);
        const with = try std.fmt.bufPrint(&sql_buffer, query, .{ "t", condition.buffered() });
        try session.expect(with, wanted);
        used_count += @intFromBool(try usesList(&session, with));
    }
    try std.testing.expect(used_count > 30);
    _ = try index_check.expectIndexesMatchTable(&session.db, "t");
}

test "the columns of an index of lists work together" {
    var session: Session = try .init(&.{
        "CREATE EXTENSION pg_trgm",
        "CREATE EXTENSION btree_gin",
        "CREATE TABLE t (id INTEGER, tenant INTEGER, price NUMERIC(8, 2), a TEXT, b TEXT, " ++
            "tags TEXT[])",
        "INSERT INTO t SELECT i, i % 100, i / 4.0, 'x' || i, 'y' || i, ARRAY['t' || i % 90] " ++
            "FROM generate_series(1, 5000) AS i",
        "CREATE INDEX names ON t USING gin (a gin_trgm_ops, b gin_trgm_ops)",
        "CREATE INDEX tenants ON t USING gin (tenant int4_ops, tags, price) WHERE id > 10",
    });
    defer session.deinit();
    for ([_]struct { []const u8, []const u8, bool }{
        .{ "a LIKE '%1234%'", "1234", true },
        .{ "b LIKE '%1234%'", "1234", true },
        .{ "a LIKE '%23%' AND b LIKE '%y1239%'", "1239", true },
        .{ "a LIKE '%4321%' OR b LIKE '%1234%'", "1234;4321", true },
        .{ "a = 'x17' AND b = 'y17'", "17", true },
        .{ "tenant = 7 AND tags @> '{t7}' AND id > 10", "907;1807;2707;3607;4507", true },
        .{ "tenant = 7 AND tags @> '{t7}' AND id > 4000", "4507", true },
        .{ "tenant = 7 AND tags @> '{t7}'", "7;907;1807;2707;3607;4507", false },
        .{ "price = 25 AND id > 10", "100", true },
        .{ "price IN (25.5, 26, 7000) AND id > 10", "102;104", true },
        .{ "price = '25.00' AND tenant = 0 AND id > 10", "100", true },
        .{ "tenant = 7.5 AND id > 10", "", false },
        .{ "price < 3 AND id > 10", "11", false }, // It has no order.
    }) |case| {
        errdefer std.log.err("{s}", .{case[0]});
        var buffer: [200]u8 = undefined;
        const query = "SELECT id FROM t WHERE {s} ORDER BY id";
        const sql = try std.fmt.bufPrint(&buffer, query, .{case[0]});
        try session.expect(sql, case[1]);
        try std.testing.expectEqual(case[2], try usesList(&session, sql));
    }

    // Another type of a column makes the index anew. One of texts stays one.
    try session.run("ALTER TABLE t ALTER COLUMN tenant TYPE TEXT");
    const changed = "SELECT id FROM t WHERE tenant = '7' AND tags @> '{t7}' AND id > 4000";
    try session.expect(changed, "4507");
    try session.expectError(
        error.AnalysisError,
        "ALTER TABLE t ALTER COLUMN b TYPE INTEGER USING substr(b, 2)::integer",
    );
    _ = try index_check.expectIndexesMatchTable(&session.db, "t");
}

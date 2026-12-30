//! Indexes of trigrams: `CREATE INDEX ... USING gin (name gin_trgm_ops)`.

const std = @import("std");
const allocator = std.testing.allocator;

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;

/// Whether the index of trigrams has found the rows of a query.
fn usesIndex(session: *Session, sql: []const u8) !bool {
    var result = try session.db.execSQL(sql);
    defer result.close(allocator);
    return result._ops.?.gin_index_scan != null;
}

/// Words of few letters, so that patterns fit some of them.
fn writeText(random: std.Random, writer: *std.Io.Writer, length_max: usize) !void {
    const parts = [_][]const u8{
        "a", "b", "A", "c", " ", "-",
        "가",
        "나",
        "É",
        "é",
        "1", "%", "_",
    };
    for (0..random.uintLessThan(usize, length_max + 1)) |_| {
        try writer.writeAll(parts[random.uintLessThan(usize, parts.len)]);
    }
}

fn writeCondition(random: std.Random, writer: *std.Io.Writer, column: []const u8) !void {
    switch (random.uintLessThan(u8, 9)) {
        0, 1, 2 => {
            const name = if (random.boolean()) "LIKE" else "ILIKE";
            try writer.print("{s} {s} '", .{ column, name });
            for (0..1 + random.uintLessThan(usize, 3)) |i| {
                if (i > 0 or random.uintLessThan(u8, 4) > 0) try writer.writeAll("%");
                try writeText(random, writer, 5);
            }
            try writer.writeAll(if (random.uintLessThan(u8, 4) > 0) "%'" else "'");
        },
        3 => {
            try writer.print("{s} % '", .{column});
            try writeText(random, writer, 8);
            try writer.writeAll("'");
        },
        4 => {
            const sign = ([_][]const u8{ "%>", "%>>" })[random.uintLessThan(usize, 2)];
            try writer.print("{s} {s} '", .{ column, sign });
            try writeText(random, writer, 6);
            try writer.writeAll("'");
        },
        5 => {
            try writer.print("{s} = '", .{column});
            try writeText(random, writer, 4);
            try writer.writeAll("'");
        },
        6 => {
            const signs = [_][]const u8{ "LIKE", "~~*", "~", "NOT LIKE", "ILIKE" };
            const words = [_][]const u8{ "ANY", "ALL", "SOME" };
            const sign = signs[random.uintLessThan(usize, signs.len)];
            const word = words[random.uintLessThan(usize, words.len)];
            try writer.print("{s} {s} {s} (ARRAY[", .{ column, sign, word });
            for (0..1 + random.uintLessThan(usize, 3)) |i| {
                if (i > 0) try writer.writeAll(", ");
                if (random.uintLessThan(u8, 6) == 0) {
                    try writer.writeAll("NULL");
                    continue;
                }
                const around = if (sign[0] == '~' and sign.len == 1) "" else "%";
                try writer.print("'{s}", .{around});
                try writeText(random, writer, 4);
                try writer.print("{s}'", .{around});
            }
            try writer.writeAll("]::TEXT[])");
        },
        else => {
            const sign = if (random.boolean()) "~" else "~*";
            try writer.print("{s} {s} '", .{ column, sign });
            for (0..1 + random.uintLessThan(usize, 3)) |i| {
                const between = [_][]const u8{
                    "|", ".*", ".", "+", "?", "[ab]", "\\M", "^", "(b|c)a",
                };
                if (i > 0) try writer.writeAll(between[random.uintLessThan(usize, between.len)]);
                try writeText(random, writer, 4);
            }
            try writer.writeAll("'");
        },
    }
}

test "an index of trigrams finds the rows that the condition is true for" {
    const seed = std.testing.random_seed;
    errdefer std.log.err("seed {d}", .{seed});
    var random_state: std.Random.DefaultPrng = .init(seed);
    const random = random_state.random();
    var session: Session = try .init(&.{
        "CREATE EXTENSION pg_trgm",
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT, b VARCHAR(80))",
        "CREATE TABLE plain (id INTEGER, a TEXT, b TEXT)",
    });
    defer session.deinit();

    var text: std.Io.Writer.Allocating = .init(allocator);
    defer text.deinit();
    try text.writer.writeAll("INSERT INTO t VALUES (0, NULL, '')");
    for (1..300) |id| {
        try text.writer.print(", ({d}, '", .{id});
        try writeText(random, &text.writer, 14);
        try text.writer.writeAll("', '");
        try writeText(random, &text.writer, 9);
        try text.writer.writeAll("')");
    }
    try session.run(text.written());
    try session.run("INSERT INTO plain SELECT * FROM t");
    try session.run("CREATE INDEX ON t USING gin (a gin_trgm_ops)");
    try session.run("CREATE INDEX ON t USING gist (b gist_trgm_ops)");

    var used_count: usize = 0;
    for (0..400) |_| {
        text.clearRetainingCapacity();
        const word = if (random.boolean()) " AND " else " OR ";
        const count = 1 + random.uintLessThan(usize, 2);
        for (0..count) |i| {
            if (i > 0) try text.writer.writeAll(word);
            try writeCondition(random, &text.writer, if (random.boolean()) "a" else "b");
        }
        const both =
            \\SELECT string_agg(id::TEXT, ' ' ORDER BY id) FROM {s} WHERE {s}
        ;
        const with = try std.fmt.allocPrint(allocator, both, .{ "t", text.written() });
        defer allocator.free(with);
        const without = try std.fmt.allocPrint(allocator, both, .{ "plain", text.written() });
        defer allocator.free(without);
        errdefer std.log.err("{s}", .{text.written()});
        // Not all of them are regular expressions, or patterns. With the index, nobody may see it.
        const wanted = session.linesOf(without) catch continue;
        defer allocator.free(wanted.?);
        try session.expect(with, wanted.?);
        used_count += @intFromBool(try usesIndex(&session, with));
    }
    try std.testing.expect(used_count > 50);
}

test "the trigrams of words that are not ASCII" {
    var session: Session = try .init(&.{
        "CREATE EXTENSION pg_trgm",
        "CREATE TABLE t (id INTEGER, a TEXT)",
        "INSERT INTO t VALUES (1, '한국어 검색'), (2, 'Éa ñ 日本')",
        "INSERT INTO t VALUES (3, '서울특별시')",
        "CREATE INDEX ON t USING gin (a gin_trgm_ops)",
    });
    defer session.deinit();
    for ([_][2][]const u8{
        .{ "SELECT show_trgm('Éa ñ')", "{0xb00338,0xcf8a8e,0xe69b54,0xee5d93,0x363b6e}" },
        .{ "SELECT similarity('서울특별시', '서울시')", "0.25" },
        .{ "SELECT id FROM t WHERE a LIKE '%국어%'", "1" },
        .{ "SELECT id FROM t WHERE a LIKE '%한국어%'", "1" },
        .{ "SELECT id FROM t WHERE a LIKE '%특별시'", "3" },
        .{ "SELECT id FROM t WHERE a ~ '日.$'", "2" },
        .{ "SELECT id FROM t WHERE a % '서울특별'", "3" },
    }) |case| try session.expect(case[0], case[1]);
    const query = "SELECT id FROM t WHERE a ";
    try std.testing.expect(try usesIndex(&session, query ++ "LIKE '%한국어%'"));
    try std.testing.expect(!try usesIndex(&session, query ++ "LIKE '%국%'"));
    try std.testing.expect(!try usesIndex(&session, query ++ "NOT LIKE '%한국어%'"));
}

test "an extension that is in another schema" {
    var session: Session = try .init(&.{
        "CREATE SCHEMA ext",
        "CREATE EXTENSION pg_trgm SCHEMA ext",
        "CREATE TABLE t (id INTEGER, a TEXT CHECK (a % 'word'))",
        "CREATE INDEX ON t USING gin (a ext.gin_trgm_ops)",
        "INSERT INTO t VALUES (1, 'words')",
    });
    defer session.deinit();
    const query = "SELECT id, ext.similarity(a, 'word') FROM t WHERE a % 'word'";
    try session.expect(query, "1|0.5714286");
    try session.expectError(error.AnalysisError, "SELECT similarity('a', 'b')");
    const failure = try session.failureOf("DROP EXTENSION pg_trgm");
    try std.testing.expectEqualStrings("2BP01", failure.sqlstate);
    try session.run("DROP SCHEMA ext CASCADE");
    try session.run("INSERT INTO t VALUES (2, 'other')");
}

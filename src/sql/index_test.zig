//! An index changes how fast an answer comes, and not the answer. Every expected answer was read
//! from PostgreSQL 16.

const std = @import("std");
const Session = @import("answer_test.zig").Session;
const allocator = std.testing.allocator;
const expectError = std.testing.expectError;

/// Two texts of each type that stand for the same value, and one for another value.
const samples = [_][4][]const u8{
    .{ "INTEGER", "10", "10", "11" },
    .{ "REAL", "'-0'", "'0'", "1.5" },
    .{ "NUMERIC", "1.5", "1.500", "1.51" },
    .{ "NUMERIC(10,3)", "-100", "-100.0", "-100.001" },
    .{ "TEXT", "'가나'", "'가나'", "'가'" },
    .{ "BOOLEAN", "TRUE", "TRUE", "FALSE" },
    .{ "DATE", "'2024-01-31'", "'2024-01-31'", "'2024-02-01'" },
    .{ "TIME", "'10:00'", "'10:00:00.0'", "'10:00:01'" },
    .{ "TIMESTAMP", "'2024-01-31'", "'2024-01-31 00:00:00'", "'2024-01-31 00:00:01'" },
    .{ "INTERVAL", "'1 day'", "'24:00:00'", "'1 day 00:00:01'" },
    .{
        "UUID",
        "'A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11'",
        "'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11'",
        "'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a12'",
    },
    .{ "NUMERIC[]", "ARRAY[1.5,2]", "ARRAY[1.50,2.0]", "ARRAY[1.5]" },
};

test "an index finds the values that are equal" {
    const methods = [_][]const u8{ "(v)", "(v) INCLUDE (id)", "USING HASH (v)", "USING GIST (v)" };
    for (samples) |sample| for (methods) |method| {
        errdefer std.log.err("{s} {s}", .{ sample[0], method });
        var arena: std.heap.ArenaAllocator = .init(allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        const format = std.fmt.allocPrint;

        var session: Session = try .init(&.{});
        defer session.deinit();
        try session.run(try format(gpa, "CREATE TABLE t (id INTEGER, v {s})", .{sample[0]}));
        try session.run(try format(gpa, "CREATE INDEX i ON t {s}", .{method}));
        try session.run(try format(
            gpa,
            "INSERT INTO t VALUES (1, {s}), (2, {s}), (3, {s}), (4, NULL)",
            .{ sample[1], sample[2], sample[3] },
        ));
        for (sample[1..3]) |text| try session.expect(
            try format(gpa, "SELECT id FROM t WHERE v = CAST({s} AS {s}) ORDER BY id", .{
                text, sample[0],
            }),
            "1;2",
        );
        try session.expect("SELECT id FROM t WHERE v IS NULL", "4");
        try session.expect("SELECT count(*), count(v), count(DISTINCT v) FROM t", "4|3|2");
        try session.expect(
            "SELECT a.id, b.id FROM t a JOIN t b ON a.v = b.v AND a.id < b.id",
            "1|2",
        );

        try session.run(try format(gpa, "UPDATE t SET v = {s} WHERE id = 1", .{sample[3]}));
        try session.run("DELETE FROM t WHERE id = 3");
        try session.expect(
            try format(gpa, "SELECT id FROM t WHERE v = CAST({s} AS {s})", .{
                sample[3], sample[0],
            }),
            "1",
        );
        try session.expect(
            try format(gpa, "SELECT id FROM t WHERE v = CAST({s} AS {s})", .{
                sample[1], sample[0],
            }),
            "2",
        );
    };
}

test "a unique column has no two values that are equal" {
    for (samples) |sample| for ([_][]const u8{ "PRIMARY KEY", "UNIQUE" }) |constraint| {
        errdefer std.log.err("{s} {s}", .{ sample[0], constraint });
        var arena: std.heap.ArenaAllocator = .init(allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        const format = std.fmt.allocPrint;

        var session: Session = try .init(&.{});
        defer session.deinit();
        try session.run(try format(gpa, "CREATE TABLE t (v {s} {s}, n INTEGER)", .{
            sample[0], constraint,
        }));
        try session.run(try format(gpa, "INSERT INTO t VALUES ({s}, 1), ({s}, 2)", .{
            sample[1], sample[3],
        }));
        const insert = try format(gpa, "INSERT INTO t VALUES ({s}, 3)", .{sample[2]});
        try expectError(error.UniqueConstraintViolation, session.run(insert));
        const update = try format(gpa, "UPDATE t SET v = {s} WHERE n = 2", .{sample[2]});
        try expectError(error.UniqueConstraintViolation, session.run(update));
        try session.run(try format(
            gpa,
            "{s} ON CONFLICT (v) DO UPDATE SET n = excluded.n",
            .{insert},
        ));
        try session.expect("SELECT n FROM t ORDER BY n", "2;3");
        // The same value in another form.
        try session.run(try format(gpa, "UPDATE t SET v = {s} WHERE n = 3", .{sample[2]}));
        if (std.mem.eql(u8, constraint, "PRIMARY KEY")) continue;
        try session.run("INSERT INTO t VALUES (NULL, 4), (NULL, 5)");
        try session.expect("SELECT count(*) FROM t", "4");
    };
}

test "queries that compare rows find the ones that are equal" {
    for (samples) |sample| {
        errdefer std.log.err("{s}", .{sample[0]});
        var arena: std.heap.ArenaAllocator = .init(allocator);
        defer arena.deinit();
        const gpa = arena.allocator();

        var session: Session = try .init(&.{});
        defer session.deinit();
        inline for (.{ "a", "b" }) |table| try session.run(
            try std.fmt.allocPrint(gpa, "CREATE TABLE {s} (v {s})", .{ table, sample[0] }),
        );
        try session.run(try std.fmt.allocPrint(
            gpa,
            "INSERT INTO a VALUES ({s}), ({s}), ({s}), (NULL), (NULL)",
            .{ sample[1], sample[2], sample[3] },
        ));
        try session.run(try std.fmt.allocPrint(gpa, "INSERT INTO b VALUES ({s})", .{sample[2]}));
        for ([_][2][]const u8{
            .{ "SELECT DISTINCT v FROM a", "3" },
            .{ "SELECT DISTINCT ON (v) v FROM a", "3" },
            .{ "SELECT v FROM a GROUP BY v", "3" },
            .{ "SELECT v FROM a UNION SELECT v FROM b", "3" },
            .{ "SELECT v FROM a UNION ALL SELECT v FROM b", "6" },
            .{ "SELECT v FROM a INTERSECT SELECT v FROM b", "1" },
            .{ "SELECT v FROM a EXCEPT SELECT v FROM b", "2" },
            .{ "SELECT v FROM a WHERE v IN (SELECT v FROM b)", "2" },
            .{ "SELECT a.v FROM a JOIN b ON a.v = b.v", "2" },
        }) |case| try session.expect(
            try std.fmt.allocPrint(gpa, "SELECT count(*) FROM ({s}) q", .{case[0]}),
            case[1],
        );
    }
}

test "an index with included columns gives the values of the table" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, n NUMERIC, d DATE, s TEXT, a INTEGER[], unused TEXT)",
        "CREATE INDEX t_n ON t (n) INCLUDE (d, s)",
        "CREATE INDEX t_s ON t (s) INCLUDE (a)",
        "INSERT INTO t VALUES (1, 1.50, '2024-01-31', '', ARRAY[1,NULL], 'x')",
        "INSERT INTO t VALUES (2, NULL, NULL, NULL, NULL, 'y')",
        "INSERT INTO t VALUES (3, -2, '2024-01-01', 'b', '{}', 'z')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT n, d, s FROM t ORDER BY n",
        "-2|2024-01-01|b;1.50|2024-01-31|;NULL|NULL|NULL",
    );
    try session.expect("SELECT s, a FROM t ORDER BY s", "|{1,NULL};b|{};NULL|NULL");
    try session.expect("SELECT n * 2 FROM t WHERE d = '2024-01-31'", "3.00");
    try session.expect("SELECT q.s FROM t q WHERE q.n IS NULL", "NULL");
    try session.expect("SELECT sum(n), max(s) FROM t", "-0.50|b");

    try session.run("UPDATE t SET d = '2025-01-01' WHERE id = 1");
    try session.run("DELETE FROM t WHERE id = 3");
    try session.run("ALTER TABLE t ADD COLUMN later INTEGER DEFAULT 7");
    try session.expect("SELECT n, d, s FROM t ORDER BY n", "1.50|2025-01-01|;NULL|NULL|NULL");
    try session.run("BEGIN");
    try session.run("UPDATE t SET n = 9, s = 'changed'");
    try session.expect("SELECT n, s FROM t", "9|changed;9|changed");
    try session.run("ROLLBACK");
    try session.expect("SELECT n, s FROM t ORDER BY n", "1.50|;NULL|NULL");
}

test "a scan with several indexes gives the default of a column that is newer than the row" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, a INTEGER, b INTEGER)",
        "CREATE INDEX t_a ON t (a)",
        "CREATE INDEX t_b ON t (b)",
        "INSERT INTO t VALUES (1, 1, 1), (2, 1, 2), (3, 2, 2)",
        "ALTER TABLE t ADD COLUMN c INTEGER DEFAULT 7",
    });
    defer session.deinit();
    try session.expect("SELECT id, c FROM t WHERE a = 1 AND b = 2", "2|7");
    try session.expect("SELECT id, c FROM t WHERE a = 2 OR b = 1 ORDER BY id", "1|7;3|7");
}

test "a text can be longer than a key" {
    const words: [1000][12]u8 = comptime @splat("가나다라".*);
    const long = comptime std.mem.asBytes(&words);
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, s TEXT UNIQUE)",
        "INSERT INTO t VALUES (1, '" ++ long ++ "a')",
        "INSERT INTO t VALUES (2, '" ++ long ++ "b'), (3, '" ++ long ++ "')",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM t WHERE s = '" ++ long ++ "b'", "2");
    try session.expect("SELECT id FROM t WHERE s = '" ++ long ++ "'", "3");
    try session.expect("SELECT id FROM t WHERE s = '" ++ long ++ "c'", "");
    try expectError(
        error.UniqueConstraintViolation,
        session.run("INSERT INTO t VALUES (4, '" ++ long ++ "b')"),
    );
    try session.run("DELETE FROM t WHERE id = 2");
    try session.run("INSERT INTO t VALUES (4, '" ++ long ++ "b')");
    try session.expect("SELECT id FROM t WHERE s = '" ++ long ++ "b'", "4");
}

//! An index changes how fast an answer comes, and not the answer. Every expected answer was read
//! from PostgreSQL 16.

const std = @import("std");
const ast = @import("ast.zig");
const Database = @import("engine.zig").Database;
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

/// Runs `sql`, with the name of a table in place of each `@`, for a table with indexes and for one
/// without. Both must do the same.
fn runForBoth(session: *Session, sql: []const u8) !void {
    errdefer std.log.err("{s}", .{sql});
    const indexed = try std.mem.replaceOwned(u8, allocator, sql, "@", "indexed");
    defer allocator.free(indexed);
    const plain = try std.mem.replaceOwned(u8, allocator, sql, "@", "plain");
    defer allocator.free(plain);
    const expected = session.run(plain);
    try std.testing.expectEqual(expected, session.run(indexed));
    try session.expect("SELECT * FROM indexed EXCEPT SELECT * FROM plain", "");
    try session.expect("SELECT * FROM plain EXCEPT SELECT * FROM indexed", "");
}

const changes = [_][]const u8{
    "UPDATE @ SET v = 1000 WHERE id = 5",
    "UPDATE @ SET v = v + 1 WHERE 6 = id",
    "UPDATE @ SET v = 1001 WHERE id = '7'",
    "UPDATE @ SET v = 1002 WHERE id = 7.5",
    "UPDATE @ SET v = 1003 WHERE id = NULL",
    "UPDATE @ SET v = 1004 WHERE id = 8 AND id = 9",
    "UPDATE @ SET v = 1005 WHERE id = 8 OR id = 9",
    "UPDATE @ SET v = 1006 WHERE a = 3 AND v > 10",
    "UPDATE @ SET v = 1007 WHERE a = 3 AND b = 'n1'",
    "UPDATE @ SET v = 1008 WHERE b = 'n2'",
    "UPDATE @ SET v = 1009 WHERE NOT id = 11",
    "UPDATE @ SET v = 1010 WHERE id = 100",
    // The new key is one that the condition finds, too.
    "UPDATE @ SET a = a + 1 WHERE a = 2",
    "UPDATE @ SET a = a + 1 WHERE a = 3",
    "UPDATE @ SET id = id + 1000 WHERE id = 12",
    "UPDATE @ SET v = -1 WHERE id = 12",
    "UPDATE @ SET v = -2 WHERE id = 1012",
    "UPDATE @ SET v = (SELECT max(v) FROM @) WHERE id = 13",
    "DELETE FROM @ WHERE id = 16",
    "DELETE FROM @ WHERE id = 16",
    "DELETE FROM @ WHERE a = 1 AND b = 'n3'",
    "DELETE FROM @ WHERE a = 4 AND id = 19",
    "INSERT INTO @ VALUES (16, 16, 4, 'n3', NULL)",
    "UPDATE @ SET v = 16 WHERE id = 16",
    "DELETE FROM @ WHERE a = 0",
};

fn indexedAndPlain() !Session {
    var session: Session = try .init(&.{
        "CREATE TABLE indexed (row INTEGER, id INTEGER PRIMARY KEY, a INTEGER, b TEXT, v INTEGER)",
        "CREATE TABLE plain (row INTEGER, id INTEGER, a INTEGER, b TEXT, v INTEGER)",
        "CREATE INDEX i_ab ON indexed (a, b)",
        "CREATE INDEX i_b ON indexed (b)",
    });
    errdefer session.deinit();
    var buffer: [128]u8 = undefined;
    for (1..61) |i| {
        try runForBoth(&session, try std.fmt.bufPrint(
            &buffer,
            "INSERT INTO @ VALUES ({d}, {d}, {d}, 'n{d}', {d})",
            .{ i, i, i % 5, i % 7, i * 3 },
        ));
    }
    return session;
}

test "UPDATE and DELETE change the same rows with an index as without one" {
    var session = try indexedAndPlain();
    defer session.deinit();
    for (changes) |sql| try runForBoth(&session, sql);
}

test "UPDATE and DELETE change the same rows with an index inside a transaction" {
    for ([_][]const u8{ "READ COMMITTED", "REPEATABLE READ", "SERIALIZABLE" }) |level| {
        errdefer std.log.err("{s}", .{level});
        var session = try indexedAndPlain();
        defer session.deinit();
        var buffer: [128]u8 = undefined;
        try session.run(try std.fmt.bufPrint(&buffer, "BEGIN ISOLATION LEVEL {s}", .{level}));
        for (changes, 0..) |sql, i| {
            if (i % 5 == 0) try session.run("SAVEPOINT s");
            try runForBoth(&session, sql);
            if (i % 5 == 3) try session.run("ROLLBACK TO SAVEPOINT s");
            if (i % 5 == 4) try session.run("RELEASE SAVEPOINT s");
        }
        try session.run("COMMIT");
        try runForBoth(&session, "UPDATE @ SET v = 0 WHERE id = 20");
        try runForBoth(&session, "DELETE FROM @ WHERE b = 'n4'");
    }
}

test "UPDATE and DELETE by key read no other row" {
    var session = try indexedAndPlain();
    defer session.deinit();
    const db = &session.db;
    var table = try db.catalog.getTable("indexed");
    defer table.deinit(allocator);
    const id: ast.Expr = .{ .column_ref = .{ .name = "id" } };
    const five: ast.Expr = .{ .integer_literal = 5 };
    const condition: ast.Expr = .{ .binary_op = .{ .op = .equal, .left = &id, .right = &five } };
    var scan: Database.RowScan = undefined;
    try scan.initFor(db, &table, &.{ .name = "t", .condition = &condition });
    defer scan.deinit();
    const stored = (try scan.next()).?;
    try std.testing.expectEqual(5, stored.values[0].integer);
    try std.testing.expectEqual(null, try scan.next());
}

test "a condition finds the index of its column, however it names the table" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, day DATE UNIQUE, a INTEGER, b INTEGER)",
        "CREATE INDEX i ON t (a, b)",
        "INSERT INTO t VALUES (1, '2024-01-01', 1, 1), (2, '2024-01-02', 1, 2)",
    });
    defer session.deinit();
    const Case = struct { []const u8, bool };
    for ([_]Case{
        .{ "SELECT * FROM t WHERE id = 2", true },
        .{ "SELECT * FROM t WHERE t.id = 2", true },
        .{ "SELECT * FROM t WHERE 2 = t.id", true },
        .{ "SELECT * FROM t AS u WHERE u.id = 2", true },
        .{ "SELECT * FROM public.t WHERE public.t.id = 2", true },
        .{ "SELECT * FROM t WHERE t.a = 1 AND t.b = 2", true },
        .{ "SELECT * FROM t WHERE t.a + 0 = 1 AND t.b = 2", false },
        .{ "SELECT * FROM t WHERE id = 2 AND b > 1", true },
        .{ "SELECT * FROM t WHERE b IS NOT NULL AND a + b = 3 AND id = 2", true },
        .{ "SELECT * FROM t WHERE a = 1 AND b > 1", true },
        .{ "SELECT * FROM t WHERE id = 2 AND day = '2024-01-02'", true },
        .{ "SELECT * FROM t WHERE id = 2 OR b > 1", false },
        .{ "SELECT * FROM t WHERE NOT (id = 1 AND b = 1)", false },
        .{ "SELECT * FROM t WHERE day = '2024-01-02'", true },
        .{ "SELECT * FROM t WHERE day = '2024-01-02'::date", true },
        .{ "SELECT * FROM t WHERE day = DATE '2024-01-02'", true },
        .{ "SELECT * FROM t WHERE day = '2024-01-02'::timestamp", true },
        .{ "SELECT * FROM t WHERE id = '2'::integer", true },
        .{ "SELECT * FROM t WHERE id = 2.0::numeric", true },
        .{ "SELECT * FROM t WHERE id = 1 + 1", true },
        .{ "SELECT * FROM t WHERE id = length('ab') AND b = 2", true },
        .{ "SELECT * FROM t WHERE id = b AND a < id", false },
        .{ "SELECT * FROM t TABLESAMPLE BERNOULLI (100) WHERE id = 2", false },
    }) |case| {
        const sql, const is_used = case;
        errdefer std.log.err("{s}", .{sql});
        try session.expect(sql, "2|2024-01-02|1|2");
        var result = try session.db.execSQL(sql);
        defer result.close(allocator);
        try std.testing.expectEqual(is_used, result._ops.?.index_scan != null);
    }
    try session.expect("SELECT * FROM t TABLESAMPLE BERNOULLI (0) WHERE id = 2", "");
    try session.expect("SELECT * FROM t WHERE day = '2024-01-02 10:00'::timestamp", "");
    const twice = "SELECT id FROM t WHERE day = '2024-01-02 10:00'::date::timestamp";
    try session.expect(twice, "2");
}

test "a condition about another table does not ask the index" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20), (3, 30)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, t INTEGER)",
        "INSERT INTO u VALUES (1, 3), (2, 2)",
    });
    defer session.deinit();
    for ([_][2][]const u8{
        .{ "SELECT u.id, (SELECT count(*) FROM t WHERE u.id = 1) FROM u ORDER BY 1", "1|3;2|0" },
        .{ "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM t AS b WHERE t.id = 2)", "2" },
        .{ "SELECT a.id FROM t AS a WHERE EXISTS (SELECT 1 FROM t WHERE a.id = 2)", "2" },
        .{ "SELECT a.id FROM t AS a WHERE EXISTS (SELECT 1 FROM t WHERE t.id = 2)", "1;2;3" },
        .{ "SELECT t.a FROM u JOIN t ON t.id = u.t WHERE u.id = 1", "30" },
        .{ "SELECT t.a FROM u LEFT JOIN t ON t.id = u.t AND u.id = 1 ORDER BY 1", "30;NULL" },
        .{ "SELECT a.id, b.id FROM t a, t b WHERE a.id = 1 AND b.id = 2", "1|2" },
    }) |case| {
        errdefer std.log.err("{s}", .{case[0]});
        try session.expect(case[0], case[1]);
    }
    try session.run("UPDATE t AS x SET a = 21 WHERE x.id = 2");
    try session.run("UPDATE t SET a = 11 WHERE t.id = 1");
    try session.run("DELETE FROM t WHERE EXISTS (SELECT 1 FROM u WHERE t.id = 3)");
    try session.expect("SELECT id, a FROM t ORDER BY id", "1|11;2|21");
}

test "UPDATE of a view whose column has the name of another column" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)",
        "INSERT INTO t VALUES (1, 2), (2, 1), (3, 3)",
        "CREATE VIEW w AS SELECT a AS id, id AS a FROM t",
        "UPDATE w SET a = 20 WHERE id = 1",
        "DELETE FROM w WHERE id = 3",
    });
    defer session.deinit();
    try session.expect("SELECT id, a FROM t ORDER BY id", "1|2;20|1");
}

test "a GIN index has elements of all types" {
    var session: Session = try .init(&.{
        "CREATE TABLE j (id INTEGER, a JSONB[])",
        "CREATE INDEX j_a ON j USING GIN (a)",
        "INSERT INTO j VALUES (1, '{1,\"{\\\"b\\\": 2}\"}'), (2, '{\"{\\\"b\\\":2}\"}'), (3, '{}')",
        "CREATE TABLE z (id INTEGER, a TIMESTAMPTZ[])",
        "CREATE INDEX z_a ON z USING GIN (a)",
        "INSERT INTO z VALUES (1, '{2024-01-01 09:00+09,2024-01-02}'), (2, '{2024-01-02}')",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM j WHERE a @> '{\"{\\\"b\\\": 2}\"}' ORDER BY id", "1;2");
    try session.expect("SELECT id FROM j WHERE a @> '{1}'", "1");
    try session.expect("SELECT id FROM z WHERE a @> '{2024-01-01 00:00}'", "1");
    try session.expect("SELECT id FROM z WHERE a @> '{2024-01-02 01:00+01}' ORDER BY id", "1;2");
}

//! Queries that an index answers without its table have the same rows as others.

const std = @import("std");
const testing = std.testing;

const Session = @import("answer_test.zig").Session;

fn planOf(session: *Session, sql: []const u8) ![]u8 {
    const gpa = testing.allocator;
    const statement = try std.mem.concat(gpa, u8, &.{ "EXPLAIN (COSTS off) ", sql });
    defer gpa.free(statement);
    return (try session.linesOf(statement)).?;
}

fn expectOnlyIndex(session: *Session, is_only: bool, sql: []const u8) !void {
    const plan = try planOf(session, sql);
    defer testing.allocator.free(plan);
    errdefer std.debug.print("{s}\n{s}\n", .{ sql, plan });
    try testing.expectEqual(is_only, std.mem.find(u8, plan, "Index Only Scan") != null);
}

/// Both queries give the same, and only the first of them does without the table.
fn expectSame(session: *Session, is_only: bool, sql: []const u8, with_table: []const u8) !void {
    const gpa = testing.allocator;
    try expectOnlyIndex(session, is_only, sql);
    try expectOnlyIndex(session, false, with_table);
    const expected = (try session.linesOf(with_table)).?;
    defer gpa.free(expected);
    const found = (try session.linesOf(sql)).?;
    defer gpa.free(found);
    errdefer std.debug.print("{s}\n", .{sql});
    try testing.expectEqualStrings(expected, found);
}

test "an index has the values of these types" {
    const Case = struct {
        type: []const u8,
        /// The elements of an array.
        values: []const u8,
        is_only: bool = true,
        has_end: bool = true,
    };
    const cases = [_]Case{
        .{ .type = "INTEGER", .values = "0, 1, -1, 10, 1000000, 2147483647, -2147483648, NULL" },
        .{
            .type = "BIGINT",
            .values = "9223372036854775807, -9223372036854775807 - 1, 100, 0, 99, NULL",
        },
        .{ .type = "NUMERIC(12, 3)", .values = "0, 1.5, 1.50, -0.001, 123456789.999, NULL" },
        .{ .type = "NUMERIC(5)", .values = "0, 12345, -100, NULL" },
        .{ .type = "NUMERIC", .values = "1.5, 1.50, 0.0, NULL", .is_only = false },
        .{ .type = "BOOLEAN", .values = "TRUE, FALSE, NULL" },
        .{ .type = "DATE", .values = "DATE '2026-01-01', DATE '1066-10-14', 'infinity', NULL" },
        .{ .type = "TIME", .values = "TIME '00:00', TIME '23:59:59.999999', NULL" },
        .{ .type = "TIMESTAMP", .values = "TIMESTAMP '2026-01-01 1:02:03.4', '-infinity', NULL" },
        .{ .type = "TIMESTAMPTZ", .values = "TIMESTAMPTZ '2026-01-01 00:00+09', NULL" },
        .{ .type = "UUID", .values = "'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11'::uuid, NULL" },
        .{ .type = "TEXT", .values = "'', 'a', 'a text', repeat('é', 299), NULL" },
        .{ .type = "TEXT", .values = "'a', repeat('é', 299), repeat('é', 1400), NULL" },
        .{ .type = "VARCHAR(5)", .values = "'', 'abc', 'abc  ', NULL" },
        .{ .type = "CHAR(5)", .values = "'', 'abc', 'abc  ', NULL" },
        .{ .type = "BYTEA", .values = "'\\x'::bytea, '\\x0000ff00', '\\x00', NULL" },
        .{ .type = "mood", .values = "'sad'::mood, 'happy', NULL" },
        .{ .type = "positive", .values = "1::positive, 7, NULL" },
        .{ .type = "REGCLASS", .values = "'t'::regclass, 'pg_class', NULL" },
        .{ .type = "REAL", .values = "1.5, 0, '-0', 'NaN'::real, NULL", .is_only = false },
        .{ .type = "DOUBLE PRECISION", .values = "1.5::float8, 0, 'NaN'", .is_only = false },
        .{ .type = "INTERVAL", .values = "'1 day'::interval, '24:00', NULL", .is_only = false },
        .{ .type = "CITEXT", .values = "'Name'::citext, 'name', NULL", .is_only = false },
        .{ .type = "INET", .values = "'10.0.0.1'::inet, '10.0.0.0/8', NULL", .is_only = false },
        .{
            .type = "INT4RANGE",
            .values = "int4range(1, 5), 'empty', NULL",
            .is_only = false,
            .has_end = false,
        },
        .{
            .type = "JSONB",
            .values = "'{\"a\": 1}'::jsonb, '[]', NULL",
            .is_only = false,
            .has_end = false,
        },
    };
    const gpa = testing.allocator;
    for (cases) |case| {
        errdefer std.debug.print("{s}\n", .{case.type});
        var session: Session = try .init(&.{
            "CREATE EXTENSION citext",
            "CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy')",
            "CREATE DOMAIN positive AS INTEGER CHECK (VALUE > 0)",
        });
        defer session.deinit();
        const create = try std.fmt.allocPrint(
            gpa,
            "CREATE TABLE t (id SERIAL PRIMARY KEY, v {s}, n INTEGER, filler TEXT)",
            .{case.type},
        );
        defer gpa.free(create);
        try session.run(create);
        const insert = try std.fmt.allocPrint(
            gpa,
            "INSERT INTO t (v, n, filler) SELECT (ARRAY[{s}])[1 + i * 7 % 9], i % 3, " ++
                "repeat('x', 1000) FROM generate_series(1, 200) i",
            .{case.values},
        );
        defer gpa.free(insert);
        try session.run(insert);
        try session.run("CREATE INDEX t_v ON t (v, n, id)");
        const is_only = case.is_only;
        try expectSame(
            &session,
            is_only,
            "SELECT id, v, n FROM t ORDER BY id",
            "SELECT id, v, n FROM t ORDER BY id, filler",
        );
        try expectSame(
            &session,
            is_only,
            "SELECT v, id FROM t WHERE v = (SELECT v FROM t WHERE id = 9) ORDER BY id",
            "SELECT v, id FROM t WHERE v = (SELECT v FROM t WHERE id = 9) AND filler > '' " ++
                "ORDER BY id",
        );
        // If the end of `v` can be found, `n` and `id` are there.
        try expectSame(
            &session,
            case.has_end,
            "SELECT sum(id), sum(n) FROM t",
            "SELECT sum(id), sum(n) FROM t WHERE filler > ''",
        );
    }
}

const orders = [_][]const u8{
    "CREATE TABLE orders (id SERIAL PRIMARY KEY, person INTEGER, total NUMERIC(8, 2), note TEXT)",
    "INSERT INTO orders (person, total, note) SELECT i % 7, i / 3.0, repeat('note ', 100) " ++
        "FROM generate_series(1, 200) i",
    "CREATE INDEX by_person ON orders (person, total)",
};

test "a transaction sees its own changes" {
    var session: Session = try .init(&(orders ++ .{
        "CREATE INDEX by_total ON orders (total) INCLUDE (person)",
    }));
    defer session.deinit();
    const by_person = "SELECT count(*), sum(total) FROM orders WHERE person = 3";
    const by_total = "SELECT sum(person) FROM orders WHERE total < 2";
    try expectOnlyIndex(&session, true, by_person);
    try expectOnlyIndex(&session, true, by_total);
    try session.expect(by_person, "29|976.33");
    try session.expect(by_total, "15");

    try session.run("BEGIN");
    // It has changed nothing yet.
    try expectOnlyIndex(&session, true, by_person);
    try session.run("DELETE FROM orders WHERE id = 3");
    try session.run("INSERT INTO orders (person, total) VALUES (3, 1.00)");
    // The key of an entry does not say who has written the row, but this index has the header.
    try expectOnlyIndex(&session, false, by_person);
    try expectOnlyIndex(&session, true, by_total);
    try session.expect(by_person, "29|976.33");
    try session.expect(by_total, "15");
    // A statement does not find the rows that it writes.
    try session.run("INSERT INTO orders (person, total) SELECT person, total FROM orders " ++
        "WHERE person = 3 AND total < 2");
    try session.expect(by_person, "30|977.33");
    try session.run("ROLLBACK");
    try session.run("INSERT INTO orders (person, total) SELECT person, total FROM orders " ++
        "WHERE person = 3");
    try expectOnlyIndex(&session, true, by_person);
    try session.expect(by_person, "58|1952.66");
}

test "a transaction reads the entries of its snapshot" {
    var session: Session = try .init(&orders);
    defer session.deinit();
    var other: Session = .{ .db = try session.db.openSession(testing.allocator, .{}) };
    defer other.deinit();
    const sql = "SELECT count(*), max(total) FROM orders WHERE person = 3";
    try session.run("BEGIN ISOLATION LEVEL REPEATABLE READ");
    try session.expect(sql, "29|66.33");
    try other.run("UPDATE orders SET person = 4 WHERE person = 3 AND total > 50");
    try other.expect(sql, "22|50.00");
    try expectOnlyIndex(&session, true, sql);
    try session.expect(sql, "29|66.33");
    try session.run("COMMIT");
    try session.expect(sql, "22|50.00");
}

test "a policy can need other columns than the query" {
    var session: Session = try .init(&(orders ++ .{
        "CREATE POLICY short ON orders USING (note IS NULL OR id < 100)",
        "ALTER TABLE orders ENABLE ROW LEVEL SECURITY",
        "ALTER TABLE orders FORCE ROW LEVEL SECURITY",
        "CREATE ROLE app",
        "GRANT SELECT ON orders TO app",
        "SET ROLE app",
    }));
    defer session.deinit();
    const sql = "SELECT count(*), max(total) FROM orders WHERE person = 3";
    try expectOnlyIndex(&session, false, sql);
    try session.expect(sql, "14|31.33");
}

test "an index gives its rows in both directions" {
    var session: Session = try .init(&orders);
    defer session.deinit();
    const cases = [_][2][]const u8{
        .{ "SELECT total FROM orders WHERE person = 3 ORDER BY total DESC LIMIT 2", "66.33;64.00" },
        .{ "SELECT person, total FROM orders ORDER BY person, total LIMIT 2", "0|2.33;0|4.67" },
        .{ "SELECT person FROM orders ORDER BY person DESC, total DESC LIMIT 1", "6" },
        .{ "SELECT DISTINCT person FROM orders ORDER BY person", "0;1;2;3;4;5;6" },
    };
    for (cases) |case| {
        errdefer std.debug.print("{s}\n", .{case[0]});
        try expectOnlyIndex(&session, true, case[0]);
        try session.expect(case[0], case[1]);
    }
}

test "EXPLAIN ANALYZE counts the rows that an index needs the table for" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (v TEXT, filler TEXT)",
        "INSERT INTO t SELECT repeat(chr(96 + i % 5), 600 * (i % 5)), repeat('x', 2000) " ++
            "FROM generate_series(1, 100) i",
        "CREATE INDEX t_v ON t (v)",
    });
    defer session.deinit();
    try session.expect(
        "EXPLAIN (ANALYZE, COSTS off, TIMING off, SUMMARY off) SELECT v FROM t",
        "Index Only Scan using t_v on t (actual rows=100 loops=1);  Heap Fetches: 20",
    );
    try session.expect("SELECT length(v), count(*) FROM t GROUP BY 1 ORDER BY 1", "0|20;600|20;" ++
        "1200|20;1800|20;2400|20");
}

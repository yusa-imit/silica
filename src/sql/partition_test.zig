//! What the answer files (`testdata/partition*.sql`) cannot say about partitions: which of them a
//! statement reads, and statements that are prepared before their partitions change.

const std = @import("std");
const allocator = std.testing.allocator;

const Session = @import("answer_test.zig").Session;

/// Which partitions EXPLAIN shows for a statement: `m1 m3`.
fn expectReads(session: *Session, sql: []const u8, wanted: []const u8) !void {
    errdefer std.debug.print("{s}\n", .{sql});
    const explain = try std.mem.concat(allocator, u8, &.{ "EXPLAIN (COSTS off) ", sql });
    defer allocator.free(explain);
    const plan = (try session.linesOf(explain)).?;
    defer allocator.free(plan);
    var found: std.ArrayList(u8) = .empty;
    defer found.deinit(allocator);
    var lines = std.mem.splitScalar(u8, plan, '\n');
    while (lines.next()) |line| {
        const place = std.mem.find(u8, line, " on m") orelse continue;
        const rest = line[place + 4 ..];
        const name = rest[0 .. std.mem.findScalar(u8, rest, ' ') orelse rest.len];
        const is_part = name.len > 1 and std.mem.find(u8, line, "Update") == null and
            std.mem.find(u8, line, "Delete") == null;
        if (!is_part) continue;
        if (found.items.len > 0) try found.append(allocator, ' ');
        try found.appendSlice(allocator, name);
    }
    try std.testing.expectEqualStrings(wanted, found.items);
}

const Case = struct { []const u8, []const u8 };

fn expectCases(session: *Session, cases: []const Case) !void {
    for (cases) |case| try expectReads(session, case[0], case[1]);
}

const by_day = [_][]const u8{
    "CREATE TABLE m (id INTEGER, at DATE, note TEXT) PARTITION BY RANGE (at)",
    "CREATE TABLE m1 PARTITION OF m FOR VALUES FROM (MINVALUE) TO ('2025-01-01')",
    "CREATE TABLE m2 PARTITION OF m FOR VALUES FROM ('2025-01-01') TO ('2026-01-01')",
    "CREATE TABLE m3 PARTITION OF m FOR VALUES FROM ('2026-01-01') TO ('2027-01-01')",
    "CREATE TABLE m4 PARTITION OF m DEFAULT",
    "INSERT INTO m SELECT i, DATE '2024-06-01' + i * 100, 'n' || i FROM generate_series(1, 9) i",
};

test "a statement reads the partitions of the days that it asks for" {
    var session: Session = try .init(&by_day);
    defer session.deinit();
    try expectCases(&session, &.{
        .{ "SELECT * FROM m", "m1 m2 m3 m4" },
        .{ "SELECT * FROM m WHERE id = 3", "m1 m2 m3 m4" },
        .{ "SELECT * FROM m WHERE at = '2025-05-01'", "m2" },
        .{ "SELECT * FROM m WHERE at = '2025-01-01'", "m2" },
        .{ "SELECT * FROM m WHERE at < '2025-01-01'", "m1" },
        .{ "SELECT * FROM m WHERE at <= '2025-01-01'", "m1 m2" },
        .{ "SELECT * FROM m WHERE at BETWEEN '2025-05-01' AND '2026-05-01'", "m2 m3" },
        .{ "SELECT * FROM m WHERE at >= '2026-05-01'", "m3 m4" },
        .{ "SELECT * FROM m WHERE at IN ('2024-05-01', '2026-05-01')", "m1 m3" },
        .{ "SELECT * FROM m WHERE at = '2024-05-01' OR at = '2026-05-01'", "m1 m3" },
        .{ "SELECT * FROM m WHERE at IS NULL", "m4" },
        .{ "SELECT * FROM m WHERE at = '2030-05-01'", "m4" },
        .{ "SELECT * FROM m WHERE at = DATE '2025-05-01' + 365", "m3" },
        .{ "SELECT * FROM m WHERE id = 1 AND at > '2027-05-01'", "m4" },
        .{ "SELECT * FROM (SELECT * FROM m) q WHERE at = '2025-05-01'", "m2" },
        .{ "SELECT * FROM ONLY m", "" },
        .{ "UPDATE m SET note = 'x' WHERE at = '2025-05-01'", "m2" },
        .{ "DELETE FROM m WHERE at < '2025-05-01'", "m1 m2" },
    });
}

test "a statement reads the partitions of the values that it asks for" {
    var session: Session = try .init(&.{
        "CREATE TABLE m (id INTEGER, kind TEXT) PARTITION BY LIST (lower(kind))",
        "CREATE TABLE m1 PARTITION OF m FOR VALUES IN ('a', 'b')",
        "CREATE TABLE m2 PARTITION OF m FOR VALUES IN ('c', NULL)",
        "CREATE TABLE m3 PARTITION OF m DEFAULT PARTITION BY RANGE (id)",
        "CREATE TABLE m31 PARTITION OF m3 FOR VALUES FROM (0) TO (10)",
        "CREATE TABLE m32 PARTITION OF m3 FOR VALUES FROM (10) TO (20)",
        "INSERT INTO m VALUES (1, 'A'), (2, 'c'), (3, NULL), (4, 'z'), (14, 'z')",
    });
    defer session.deinit();
    try expectCases(&session, &.{
        .{ "SELECT * FROM m WHERE lower(kind) = 'b'", "m1" },
        .{ "SELECT * FROM m WHERE lower(kind) IN ('b', 'c')", "m1 m2" },
        .{ "SELECT * FROM m WHERE lower(kind) IS NULL", "m2" },
        .{ "SELECT * FROM m WHERE lower(kind) = 'z'", "m31 m32" },
        .{ "SELECT * FROM m WHERE lower(kind) = 'z' AND id = 14", "m32" },
        .{ "SELECT * FROM m WHERE id = 14", "m1 m2 m32" },
        .{ "SELECT * FROM m WHERE kind = 'b'", "m1 m2 m31 m32" },
    });
    try session.expect("SELECT id FROM m WHERE lower(kind) = 'a'", "1");
    try session.expect("SELECT id FROM m WHERE id > 3 ORDER BY id", "4;14");
}

test "a statement with all values of a hash reads one partition" {
    var session: Session = try .init(&.{
        "CREATE TABLE m (a INTEGER, b TEXT) PARTITION BY HASH (a, b)",
        "CREATE TABLE m1 PARTITION OF m FOR VALUES WITH (MODULUS 2, REMAINDER 0)",
        "CREATE TABLE m2 PARTITION OF m FOR VALUES WITH (MODULUS 2, REMAINDER 1)",
        "INSERT INTO m SELECT i, 'b' || i FROM generate_series(1, 20) i",
    });
    defer session.deinit();
    try expectReads(&session, "SELECT * FROM m WHERE a = 5", "m1 m2");
    for (1..21) |i| {
        const sql = try std.fmt.allocPrint(
            allocator,
            "SELECT tableoid::regclass FROM m WHERE a = {d} AND b = 'b{d}'",
            .{ i, i },
        );
        defer allocator.free(sql);
        const table = (try session.linesOf(sql)).?;
        defer allocator.free(table);
        try expectReads(&session, sql, std.mem.trim(u8, table, "\n"));
    }
}

test "a partition finds rows with its indexes" {
    var session: Session = try .init(&by_day);
    defer session.deinit();
    try session.run("CREATE INDEX ON m (id)");
    try session.run("ANALYZE m");
    const before = session.db.index_scan_count;
    try session.expect("SELECT note FROM m WHERE id = 7", "n7");
    try std.testing.expectEqual(4, session.db.index_scan_count - before);
}

test "a prepared statement follows the partitions" {
    var session: Session = try .init(&by_day);
    defer session.deinit();
    try session.run("PREPARE q (date) AS SELECT id FROM m WHERE at >= $1 ORDER BY id");
    try session.run("PREPARE i (integer, date) AS INSERT INTO m VALUES ($1, $2)");
    try session.run("EXECUTE i(10, '2026-12-01')");
    try session.expect("EXECUTE q('2026-07-01')", "8;9;10");
    try session.run("ALTER TABLE m DETACH PARTITION m3");
    try session.expect("EXECUTE q('2026-07-01')", "");
    try session.run("EXECUTE i(11, '2026-12-02')");
    try session.expect("EXECUTE q('2026-07-01')", "11");
    try session.expect("SELECT id FROM m4", "11");
}

test "a query around a query has the first rows of its partitions" {
    var session: Session = try .init(&.{
        "CREATE TABLE m (n INTEGER PRIMARY KEY, s TEXT) PARTITION BY RANGE (n)",
        "CREATE TABLE m1 PARTITION OF m FOR VALUES FROM (0) TO (10)",
        "CREATE TABLE m2 PARTITION OF m FOR VALUES FROM (10) TO (20)",
        "CREATE VIEW v AS SELECT s, n + 0 AS other, n FROM m WHERE s <> 'x'",
        "INSERT INTO m SELECT i, 's' || i FROM generate_series(1, 15) i",
    });
    defer session.deinit();
    try session.expect("SELECT min(q.n), max(q.n) FROM (SELECT * FROM m) q", "1|15");
    try session.expect("SELECT n, s FROM v ORDER BY n DESC LIMIT 2", "15|s15;14|s14");
    try session.expect(
        "SELECT t.n, (WITH w AS (SELECT * FROM m WHERE t.n > 1) SELECT min(w.n) FROM w) " ++
            "FROM m t WHERE t.n < 3 ORDER BY 1",
        "1|NULL;2|1",
    );
}

test "the first rows of a join can have an order by both tables" {
    var session: Session = try .init(&.{
        "CREATE TABLE m (n INTEGER PRIMARY KEY, k INTEGER) PARTITION BY RANGE (n)",
        "CREATE TABLE m1 PARTITION OF m FOR VALUES FROM (0) TO (10)",
        "CREATE TABLE m2 PARTITION OF m FOR VALUES FROM (10) TO (20)",
        "CREATE TABLE o (k INTEGER, s TEXT)",
        "INSERT INTO m SELECT i, i % 3 FROM generate_series(1, 15) i",
        "INSERT INTO o VALUES (0, 'b'), (0, 'a'), (1, 'c')",
    });
    defer session.deinit();
    const from = "FROM m LEFT JOIN o ON m.k = o.k ORDER BY ";
    try session.expect("SELECT n, s " ++ from ++ "n, o.s LIMIT 4", "1|c;2|NULL;3|a;3|b");
    try session.expect("SELECT n, s " ++ from ++ "n DESC, s DESC LIMIT 3", "15|b;15|a;14|NULL");
    try session.expect("SELECT n, s " ++ from ++ "s, n LIMIT 3", "3|a;6|a;9|a");
    try session.expect(
        "SELECT s, (SELECT n FROM m ORDER BY n > o.k, n LIMIT 1) FROM o ORDER BY 1",
        "a|1;b|1;c|1",
    );
}

test "a join gets as many rows of the partitions as it needs" {
    var session: Session = try .init(&.{
        "CREATE TABLE days (id INTEGER, a INTEGER) PARTITION BY RANGE (id)",
        "CREATE TABLE days_1 PARTITION OF days FOR VALUES FROM (1) TO (240)",
        "CREATE TABLE days_2 PARTITION OF days FOR VALUES FROM (240) TO (1000)",
        "CREATE TABLE tens (id INTEGER PRIMARY KEY)",
        "INSERT INTO days SELECT i, i FROM generate_series(1, 480) i",
        "INSERT INTO tens SELECT i * 10 FROM generate_series(1, 100) i",
        "CREATE INDEX ON days (id)",
        "ANALYZE",
    });
    defer session.deinit();
    const queries = [_][]const u8{
        "SELECT d.id FROM days d JOIN tens t ON t.id = d.a ORDER BY d.id LIMIT",
        "SELECT d.id FROM days d LEFT JOIN tens t ON t.id = d.a WHERE t.id > 0 ORDER BY d.id LIMIT",
        // Two values for ten rows.
        "SELECT DISTINCT 10 * ((id + 9) / 10) FROM days ORDER BY 1 LIMIT",
        "SELECT max(id) FROM days GROUP BY id HAVING id % 10 = 0 ORDER BY id LIMIT",
    };
    // For some of these, an index does not pay off any more, so that a partition is sorted.
    for (1..48) |count| for (queries) |query| {
        errdefer std.debug.print("{s} {d}\n", .{ query, count });
        var buffer: [200]u8 = undefined;
        const text = "SELECT count(*), max(id) FROM ({s} {d}) AS q (id)";
        const sql = try std.fmt.bufPrint(&buffer, text, .{ query, count });
        var answer: [20]u8 = undefined;
        try session.expect(sql, try std.fmt.bufPrint(&answer, "{d}|{d}", .{ count, 10 * count }));
    };
}

test "labels of an enum keep their partitions" {
    var session: Session = try .init(&.{
        "CREATE TYPE size AS ENUM ('a', 'z')",
        "CREATE TABLE m (s size, n INTEGER) PARTITION BY RANGE (s)",
        "CREATE TABLE m1 PARTITION OF m FOR VALUES FROM (MINVALUE) TO ('z')",
        "CREATE TABLE m2 PARTITION OF m FOR VALUES FROM ('z') TO (MAXVALUE)",
        "CREATE TABLE h (s size) PARTITION BY HASH (s)",
        "INSERT INTO m VALUES ('a', 0), ('z', 1000)",
    });
    defer session.deinit();
    // There is only so much room between two labels: after some, all get other numbers.
    var is_refused = false;
    for (1..100) |i| {
        const sql = try std.fmt.allocPrint(
            allocator,
            "ALTER TYPE size ADD VALUE 'l{d}' BEFORE 'z'; INSERT INTO m VALUES ('l{d}', {d})",
            .{ i, i, i },
        );
        defer allocator.free(sql);
        var statements = std.mem.splitSequence(u8, sql, "; ");
        const add = statements.next().?;
        session.run(add) catch {
            is_refused = true;
            try session.run("DROP TABLE h");
            try session.run(add);
        };
        try session.run(statements.next().?);
    }
    try std.testing.expect(is_refused);
    try session.expect("SELECT count(*), min(n), max(n) FROM m1", "100|0|99");
    try session.expect("SELECT n FROM m WHERE s = 'l57'", "57");
    try session.expect("SELECT n FROM m WHERE s = 'z'", "1000");
    try session.expect("SELECT count(*) FROM m WHERE s > 'l90'", "10");
}

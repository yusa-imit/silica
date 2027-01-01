//! Queries that want only the first groups, or that pass over rows, checked against the same
//! queries without an index.

const std = @import("std");

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;

const gpa = std.testing.allocator;

const Way = enum {
    /// The rows are grouped in the order of an index.
    ordered,
    hashed,
};

const Case = struct { []const u8, Way };

/// Queries of `T (id, a, b, name)`. An `x` in the name makes it longer than the key of an index.
const groups = [_]Case{
    .{ "SELECT a, count(*) FROM T GROUP BY a ORDER BY a LIMIT 3", .ordered },
    .{ "SELECT a, count(*) FROM T GROUP BY a ORDER BY a DESC LIMIT 3 OFFSET 2", .ordered },
    .{ "SELECT a, count(*) FROM T GROUP BY a ORDER BY a NULLS FIRST LIMIT 3", .hashed },
    .{ "SELECT a, max(name) FROM T GROUP BY a ORDER BY a LIMIT 300", .hashed },
    .{ "SELECT a, count(*) FROM T GROUP BY a ORDER BY 2, a LIMIT 3", .hashed },
    .{ "SELECT a, sum(b) FROM T GROUP BY a ORDER BY a + 1 LIMIT 3", .hashed },
    .{ "SELECT a, sum(b), max(name) FROM T GROUP BY a HAVING sum(b) > 9 ORDER BY 1 " ++
        "LIMIT 3", .ordered },
    .{ "SELECT a, b, count(*) FROM T GROUP BY a, b ORDER BY a, b LIMIT 7", .ordered },
    .{ "SELECT a, b, count(*) FROM T GROUP BY b, a ORDER BY a DESC, b LIMIT 7", .ordered },
    .{ "SELECT a, count(*) FROM T GROUP BY a, b ORDER BY a, 2 DESC, b LIMIT 7", .ordered },
    .{ "SELECT a, count(DISTINCT b), string_agg(id::text, ',' ORDER BY id) FROM T GROUP BY a " ++
        "ORDER BY T.a LIMIT 4", .ordered },
    .{ "SELECT lower(name), count(*) FROM T GROUP BY lower(name) ORDER BY 1 LIMIT 3", .ordered },
    .{ "SELECT lower(name) FROM T WHERE b = 2 GROUP BY 1 ORDER BY lower(name) DESC " ++
        "LIMIT 3", .ordered },
    .{ "SELECT right(name, 9), count(*) FROM T GROUP BY name ORDER BY name DESC " ++
        "LIMIT 7", .ordered },
    .{ "SELECT a, count(*) FROM T WHERE a > 50 GROUP BY a ORDER BY a LIMIT 3", .ordered },
    .{ "SELECT a, count(*) FROM T GROUP BY ROLLUP (a) ORDER BY a LIMIT 3", .hashed },
    .{ "SELECT a, grouping(a), count(*) FROM T GROUP BY a ORDER BY a LIMIT 3", .ordered },
    .{ "SELECT q.c, sum(q.b) FROM (SELECT a AS c, b FROM T WHERE b <> 1) q GROUP BY q.c " ++
        "ORDER BY c LIMIT 3", .ordered },
    .{ "SELECT x.id, count(y.id) FROM T x LEFT JOIN T y ON y.a = x.id AND y.b = 1 GROUP BY x.id " ++
        "ORDER BY x.id LIMIT 5 OFFSET 30", .ordered },
    .{ "SELECT x.a, count(*), sum(y.b) FROM T x JOIN T y ON y.id = x.id + 1 GROUP BY x.a " ++
        "ORDER BY x.a LIMIT 5", .ordered },
    .{ "SELECT x.b, count(*) FROM T x JOIN T y ON y.id = x.id + 1 GROUP BY x.b " ++
        "ORDER BY x.b LIMIT 5", .hashed },
};

const distinct = [_]Case{
    .{ "SELECT DISTINCT a FROM T ORDER BY a LIMIT 3", .ordered },
    .{ "SELECT DISTINCT a AS b, b AS a FROM T ORDER BY b DESC, a LIMIT 9 OFFSET 3", .ordered },
    .{ "SELECT DISTINCT b, a % 2 FROM T ORDER BY b, 2 LIMIT 3", .hashed },
    .{ "SELECT DISTINCT a + 1, b FROM T ORDER BY a + 1, b LIMIT 3", .hashed },
    .{ "SELECT DISTINCT a, b FROM T WHERE b > 0 ORDER BY a, b DESC LIMIT 9", .ordered },
    .{ "SELECT DISTINCT right(name, 9), name FROM T ORDER BY name DESC LIMIT 7", .ordered },
    .{ "SELECT DISTINCT name, b FROM T ORDER BY name DESC LIMIT 7", .ordered },
    .{ "SELECT DISTINCT x.a FROM T x JOIN T y ON y.id = x.id + 1 ORDER BY 1 LIMIT 3", .ordered },
};

/// The rest of a query of `T` whose first rows are only counted.
const skipped = [_][]const u8{
    "ORDER BY id OFFSET 2990 LIMIT 4",
    "ORDER BY id DESC OFFSET 2990 LIMIT 4",
    "ORDER BY id DESC OFFSET 1 LIMIT 4",
    "ORDER BY id OFFSET 5000",
    "ORDER BY id OFFSET 2999 LIMIT 0",
    "ORDER BY a, b OFFSET 2900 LIMIT 0",
    "WHERE id > 100 ORDER BY id OFFSET 2800 LIMIT 4",
    "WHERE id BETWEEN 7 AND 2000 ORDER BY id DESC OFFSET 1980 LIMIT 100",
    "WHERE b = 2 ORDER BY id OFFSET 900 LIMIT 4",
    // The entries of long texts are not in the order of the texts.
    "ORDER BY name, id OFFSET 2000 LIMIT 5",
    "ORDER BY name DESC, id DESC OFFSET 15 LIMIT 5",
    "ORDER BY name DESC, id DESC OFFSET 33 LIMIT 90",
    "ORDER BY name DESC, id OFFSET 33 LIMIT 9",
};

fn openSession() !Session {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, a INTEGER, b INTEGER, name TEXT)",
        "INSERT INTO t SELECT g, CASE WHEN g % 97 > 0 THEN g * 7 % 500 END, g * 11 % 3, " ++
            "CASE WHEN g % 60 = 0 THEN repeat('x', 3000) ELSE 'N' END || 9999 - g % 1500 " ++
            "FROM generate_series(1, 3000) AS g",
        "CREATE TABLE plain AS SELECT * FROM t",
        "CREATE UNIQUE INDEX ON t (id)",
        "CREATE INDEX ON t (a, b)",
        "CREATE INDEX ON t (name, id)",
        "CREATE INDEX ON t (lower(name))",
        "ANALYZE",
    });
    errdefer session.deinit();
    return session;
}

/// The query of another table in the place of `T`.
fn queryOf(query: []const u8, table: []const u8) ![]u8 {
    const own = try std.mem.concat(gpa, u8, &.{ " ", table, " " });
    defer gpa.free(own);
    const from = try std.mem.replaceOwned(u8, gpa, query, " T ", own);
    defer gpa.free(from);
    return std.mem.replaceOwned(u8, gpa, from, " T.", " ");
}

fn expectSame(session: *Session, query: []const u8) !void {
    errdefer std.log.err("{s}", .{query});
    const plain = try queryOf(query, "plain");
    defer gpa.free(plain);
    const indexed = try queryOf(query, "t");
    defer gpa.free(indexed);
    const wanted = try session.answerOf(plain);
    defer gpa.free(wanted);
    try session.expect(indexed, wanted);
}

test "the first groups come from the first rows of an index" {
    var session = try openSession();
    defer session.deinit();
    for (groups) |case| {
        const query, const way = case;
        try expectSame(&session, query);
        const indexed = try queryOf(query, "t");
        defer gpa.free(indexed);
        var result = try session.db.exec(indexed);
        const is_ordered = result._ops.?.aggregate.?.sorted_places.len > 0;
        result.close(gpa);
        errdefer std.log.err("{s}", .{query});
        try std.testing.expectEqual(way == .ordered, is_ordered);
    }
}

test "the first rows of DISTINCT come from the first rows of an index" {
    var session = try openSession();
    defer session.deinit();
    for (distinct) |case| {
        const query, const way = case;
        try expectSame(&session, query);
        const indexed = try queryOf(query, "t");
        defer gpa.free(indexed);
        var result = try session.db.exec(indexed);
        const is_ordered = result._ops.?.sort.?.sorted_by != null;
        result.close(gpa);
        errdefer std.log.err("{s}", .{query});
        try std.testing.expectEqual(way == .ordered, is_ordered);
    }
}

test "OFFSET passes over the entries of an index" {
    var session = try openSession();
    defer session.deinit();
    const changes = [_][]const u8{
        "SELECT 1",
        "BEGIN",
        // The others do not see this.
        "DELETE FROM T WHERE id % 50 = 3",
        "INSERT INTO T SELECT g, 1, 2, 'new ' || g FROM generate_series(3001, 3050) AS g",
        "COMMIT",
        "DELETE FROM T WHERE id < 2000",
    };
    for (changes) |change| {
        for ([_][]const u8{ "t", "plain" }) |table| {
            if (std.mem.eql(u8, change, "BEGIN") and table[0] == 'p') continue;
            if (std.mem.eql(u8, change, "COMMIT") and table[0] == 'p') continue;
            const own = try queryOf(change, table);
            defer gpa.free(own);
            try session.run(own);
        }
        for (skipped) |rest| {
            const query = try std.mem.concat(gpa, u8, &.{ "SELECT id, a FROM T ", rest });
            defer gpa.free(query);
            try expectSame(&session, query);
        }
        try expectSame(&session, "SELECT count(*), 7 FROM T ");
        try expectSame(&session, "SELECT count(*) FROM (SELECT * FROM T OFFSET 1234) AS q");
    }
}

test "OFFSET does not pass over an error" {
    var session = try openSession();
    defer session.deinit();
    const query = "SELECT 1 / (id - 5) FROM t ORDER BY id OFFSET 2900 LIMIT 1";
    try session.expectError(error.DivisionByZero, query);
}

test "a row of a lateral join can come from the first rows of an index" {
    var session = try openSession();
    defer session.deinit();
    const query = "SELECT x.id, y.id FROM T x CROSS JOIN LATERAL (SELECT id FROM T y " ++
        "WHERE y.a = x.id ORDER BY id DESC LIMIT 1) y ORDER BY x.id LIMIT 5";
    try expectSame(&session, query);
    const indexed = try queryOf(query, "t");
    defer gpa.free(indexed);
    var result = try session.db.exec(indexed);
    defer result.close(gpa);
    try std.testing.expect(result._ops.?.sort.?.sorted_by != null);
}

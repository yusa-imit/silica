//! What an index finds, checked against the same query without an index.

const std = @import("std");

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;

const gpa = std.testing.allocator;

/// Conditions on `t (id, n, name, at)`, and whether an index can find the rows for them.
const conditions = [_]struct { []const u8, enum { index, table } }{
    .{ "id IN (5, 7, 9999, 7, NULL)", .index },
    .{ "id = ANY (ARRAY[5, 7, NULL])", .index },
    .{ "id = ANY ('{5,7}')", .index },
    .{ "id = 5 OR id = 7 OR id IN (9, 11)", .index },
    .{ "id < 5", .index },
    .{ "id <= 5", .index },
    .{ "5 > id", .index },
    .{ "id > 1990", .index },
    .{ "id >= 1990 AND id < 1995", .index },
    .{ "id > 1990 AND id > 1993 AND id >= 1993", .index },
    .{ "id BETWEEN 5 AND 9", .index },
    .{ "id BETWEEN 9 AND 5", .index },
    .{ "id > '1990'", .index },
    .{ "n IS NULL", .index },
    .{ "n IS NULL OR n = 3", .index },
    .{ "n = 3 AND name > 'name 12'", .index },
    .{ "n = 3 AND name >= 'name 1203' AND name < 'name 14'", .index },
    .{ "n IN (3, 4) AND name IN ('name 3', 'name 4', 'name 1204')", .index },
    .{ "n = 3 AND name LIKE 'name 1%'", .index },
    .{ "n > 98 AND name = 'name 99'", .index },
    .{ "n IS NULL AND name > 'name 5'", .index },
    .{ "name LIKE 'name 12%'", .index },
    .{ "name LIKE 'name\\_%'", .index },
    .{ "name LIKE 'name 1_9_'", .table },
    .{ "name LIKE '%7'", .table },
    .{ "name LIKE ''", .table },
    .{ "name LIKE 'nam!e 12%' ESCAPE '!'", .index },
    .{ "name NOT LIKE 'n%'", .table },
    .{ "name ILIKE 'NAME 12%'", .table },
    .{ "name BETWEEN 'name 5' AND 'name 50'", .index },
    .{ "at > TIMESTAMP '2024-01-02 08:00'", .index },
    .{ "at >= '2024-01-02 08:00' AND at < '2024-01-02 08:10'", .index },
    .{ "at < DATE '2024-01-01' + 1 AND at > TIMESTAMP '2024-01-01 23:50'", .index },
    .{ "(n, name) > (98, 'name 5')", .index },
    .{ "(at, id) < (TIMESTAMP '2024-01-01 00:10', 5)", .index },
    .{ "(id, n) IN ((5, 5), (7, 8))", .table },
    .{ "id NOT IN (1, 2)", .table },
    .{ "NOT id > 5", .table },
    .{ "id > 5", .table }, // Nearly all rows.
    .{ "id > NULL", .table },
    .{ "id = ANY (NULL)", .index }, // It finds nothing.
    .{ "lower(name) = 'name 5'", .index },
    .{ "lower(name) IN ('name 5', 'name 6')", .index },
    .{ "lower(name) > 'name 995'", .index },
    .{ "lower(name) LIKE 'name 99%'", .index },
    .{ "id % 10 = 3 AND n > 98", .index },
    .{ "id > (SELECT 1990)", .index },
    .{ "id > (SELECT 10)", .table },
};

test "a condition gives the same rows with and without an index" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, n INTEGER, name TEXT, at TIMESTAMP)",
        "INSERT INTO t SELECT g, CASE WHEN g % 100 <> 50 THEN g % 100 END, 'name ' || g, " ++
            "TIMESTAMP '2024-01-01' + g * INTERVAL '1 minute' FROM generate_series(1, 2000) AS g",
        "INSERT INTO t VALUES (NULL, NULL, NULL, NULL), (NULL, 3, 'name', NULL), " ++
            "(0, 0, 'name_', '1969-01-01'), (-5, 0, '', NULL)",
        "CREATE TABLE plain AS SELECT * FROM t",
        "CREATE INDEX ON t (id)",
        "CREATE INDEX ON t (n, name)",
        "CREATE INDEX ON t (at)",
        "CREATE INDEX ON t (name)",
        "CREATE INDEX ON t (lower(name))",
    });
    defer session.deinit();
    for (conditions) |case| {
        const condition, const way = case;
        errdefer std.log.err("{s}", .{condition});
        const query = "SELECT id, n, name FROM {s} AS t WHERE {s} ORDER BY id, n, name";
        const plain = try std.fmt.allocPrint(gpa, query, .{ "plain", condition });
        defer gpa.free(plain);
        const indexed = try std.fmt.allocPrint(gpa, query, .{ "t", condition });
        defer gpa.free(indexed);
        const wanted = try session.answerOf(plain);
        defer gpa.free(wanted);
        const before = session.db.index_scan_count;
        try session.expect(indexed, wanted);
        try std.testing.expectEqual(way == .index, session.db.index_scan_count > before);
    }
}

test "a subquery finds rows with the values of the row around it" {
    var session: Session = try .init(&.{
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, since INTEGER)",
        "CREATE TABLE posts (id INTEGER PRIMARY KEY, user_id INTEGER, title TEXT)",
        "INSERT INTO users SELECT g, 'user ' || g, g * 10 FROM generate_series(1, 50) AS g",
        "INSERT INTO posts SELECT g, g % 50 + 1, 'post ' || g FROM generate_series(1, 1000) g",
        "INSERT INTO posts VALUES (1001, NULL, 'user 7')",
        "CREATE INDEX ON posts (user_id, id)",
    });
    defer session.deinit();
    for ([_][2][]const u8{
        .{
            "SELECT name, (SELECT count(*) FROM posts p WHERE p.user_id = u.id) FROM users u " ++
                "WHERE u.id < 3 ORDER BY u.id",
            "user 1|20;user 2|20",
        },
        // `id` is the one of posts, and `since` the one of users.
        .{
            "SELECT (SELECT max(id) FROM posts WHERE user_id = u.id AND id < since) " ++
                "FROM users u WHERE id IN (5, 6) ORDER BY id",
            "4;55",
        },
        .{
            "SELECT count(*) FROM users u WHERE EXISTS " ++
                "(SELECT 1 FROM posts p WHERE p.user_id = u.id AND p.id > 990)",
            "10",
        },
        .{
            "SELECT u.id, p.id FROM users u CROSS JOIN LATERAL " ++
                "(SELECT id FROM posts WHERE user_id = u.id ORDER BY id DESC LIMIT 2) p " ++
                "WHERE u.id < 3 ORDER BY 1, 2",
            "1|950;1|1000;2|901;2|951",
        },
        // Two rows around it.
        .{
            "SELECT (SELECT (SELECT count(*) FROM posts p WHERE p.user_id = u.id AND " ++
                "p.id > v.id) FROM users v WHERE v.id = u.id) FROM users u WHERE u.id = 7",
            "19",
        },
        .{ "SELECT (SELECT count(*) FROM posts p WHERE p.user_id = n) FROM " ++
            "(SELECT NULL::INTEGER AS n) q", "0" },
    }) |case| {
        const query, const answer = case;
        const before = session.db.index_scan_count;
        try session.expect(query, answer);
        try std.testing.expect(session.db.index_scan_count > before);
    }
}

test "UPDATE and DELETE find their rows in an index" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO t SELECT g, g FROM generate_series(1, 500) AS g",
        "CREATE INDEX ON t (n)",
    });
    defer session.deinit();
    // The rows get other places in the index while it is read.
    try session.run("UPDATE t SET n = n + 5 WHERE n BETWEEN 100 AND 109");
    try session.expect("SELECT count(*), sum(n) FROM t WHERE n BETWEEN 100 AND 114", "15|1655");
    try session.run("UPDATE t SET id = id + 1000 WHERE id > 497");
    try session.expect("SELECT id, n FROM t WHERE id > 496", "497|497;1498|498;1499|499;1500|500");
    try session.run("DELETE FROM t WHERE id IN (1498, 1500, 3)");
    try session.expect("SELECT id FROM t WHERE id > 496 OR id < 5", "1;2;4;497;1499");
    try session.expect("SELECT count(*) FROM t", "497");
}

test "texts that are too long for a key" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, name TEXT)",
        "INSERT INTO t SELECT g, repeat('x', 3000) || g FROM generate_series(1, 20) AS g",
        "INSERT INTO t SELECT g, repeat('y', 3000) || g FROM generate_series(21, 300) AS g",
        "INSERT INTO t VALUES (301, repeat('x', 100)), (302, repeat('x', 5000))",
        "CREATE INDEX ON t (name)",
    });
    defer session.deinit();
    const before = session.db.index_scan_count;
    for ([_][2][]const u8{
        .{ "name = repeat('x', 3000) || 7", "7" },
        .{ "name > repeat('x', 3000) || 7 AND name < 'y'", "8;9;302" },
        .{ "name >= repeat('x', 3000) || 7 AND name < 'y'", "7;8;9;302" },
        .{ "name < repeat('x', 3000) || 2", "1;10;11;12;13;14;15;16;17;18;19;301" },
        .{ "name <= repeat('x', 3000) || 2", "1;2;10;11;12;13;14;15;16;17;18;19;301" },
        .{ "name < repeat('x', 200)", "301" },
        .{ "name LIKE repeat('x', 3000) || '2%'", "2;20" },
        .{ "name IN (repeat('x', 100), repeat('x', 3000) || 9)", "9;301" },
    }) |case| {
        const condition, const ids = case;
        const format = "SELECT id FROM t WHERE {s} ORDER BY id";
        const query = try std.fmt.allocPrint(gpa, format, .{condition});
        defer gpa.free(query);
        try session.expect(query, ids);
    }
    try std.testing.expectEqual(before + 8, session.db.index_scan_count);
}

test "an index does not show rows that a policy hides" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, owner TEXT, n INTEGER)",
        "INSERT INTO t SELECT g, CASE WHEN g % 2 = 0 THEN 'a' ELSE 'b' END, g % 5 " ++
            "FROM generate_series(1, 200) AS g",
        "ALTER TABLE t ENABLE ROW LEVEL SECURITY",
        "ALTER TABLE t FORCE ROW LEVEL SECURITY",
        "CREATE POLICY own ON t USING (owner = 'a')",
    });
    defer session.deinit();
    const before = session.db.index_scan_count;
    try session.expect("SELECT id FROM t WHERE id IN (3, 4, 5, 6)", "4;6");
    // 5 / 0 would tell that there is a row.
    try session.expect("SELECT id FROM t WHERE id BETWEEN 5 AND 6 AND 6 / (id - 5) > 0", "6");
    try session.expect("SELECT id FROM t WHERE id = 5", "");
    try std.testing.expectEqual(before + 3, session.db.index_scan_count);
}

/// The rest of a query of `t (id, n, name, at)` behind the condition.
const orders = [_]struct { []const u8, enum { index, sort } }{
    .{ "ORDER BY id LIMIT 5", .index },
    .{ "ORDER BY id DESC LIMIT 5 OFFSET 2", .index }, // Two are NULL.
    .{ "ORDER BY id DESC NULLS LAST LIMIT 5", .sort },
    .{ "ORDER BY id NULLS FIRST LIMIT 5", .sort },
    .{ "ORDER BY id LIMIT 5 OFFSET 40", .index },
    .{ "ORDER BY at DESC, id DESC, name LIMIT 7", .index },
    // Rows with the same time have an order of their own.
    .{ "ORDER BY at DESC, name LIMIT 7", .index },
    .{ "ORDER BY at, id DESC LIMIT 7", .index },
    .{ "ORDER BY n, name, id LIMIT 7", .index },
    .{ "ORDER BY n DESC, name DESC, id LIMIT 7", .index },
    .{ "ORDER BY n DESC, name, id LIMIT 7", .index },
    .{ "ORDER BY name || 'x' LIMIT 7", .sort },
    .{ "ORDER BY lower(name) DESC, id LIMIT 7", .index },
    .{ "WHERE n = 3 ORDER BY name LIMIT 5", .index },
    .{ "WHERE n = 3 ORDER BY n DESC, name DESC LIMIT 5", .index },
    .{ "WHERE n = 3 AND name < 'name 5' ORDER BY name DESC LIMIT 5", .index },
    .{ "WHERE n IS NULL ORDER BY name LIMIT 5", .index },
    .{ "WHERE at < TIMESTAMP '2024-01-01 20:00' ORDER BY at DESC, id DESC LIMIT 5", .index },
    .{ "WHERE (at, id) < ('2024-01-01 20:00', 1000) ORDER BY at DESC, id DESC LIMIT 5", .index },
    .{ "WHERE at IS NOT NULL ORDER BY at DESC NULLS LAST, id LIMIT 5", .index },
    .{ "WHERE id % 2 = 0 ORDER BY id LIMIT 5", .index },
    .{ "WHERE id % 1000 = 7 ORDER BY at DESC, id LIMIT 5", .index }, // It reads all rows.
    .{ "WHERE id IN (5, 7, 9) ORDER BY id DESC LIMIT 2", .index },
    .{ "WHERE id IN (5, 7, 9) ORDER BY at DESC LIMIT 2", .sort },
    .{ "ORDER BY id FETCH FIRST 5 ROWS ONLY", .index },
    .{ "ORDER BY id % 5 LIMIT 300", .sort },
};

test "LIMIT reads the first rows of an index" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, n INTEGER, name TEXT, at TIMESTAMP)",
        "INSERT INTO t SELECT g, CASE WHEN g % 100 <> 50 THEN g % 100 END, 'name ' || g, " ++
            "TIMESTAMP '2024-01-01' + g / 3 * INTERVAL '1 minute' FROM generate_series(1, 5000) g",
        "INSERT INTO t VALUES (NULL, NULL, NULL, NULL), (NULL, 3, 'name', NULL), " ++
            "(0, 0, 'name_', '1969-01-01'), (-5, 0, '', NULL)",
        "CREATE TABLE plain AS SELECT * FROM t",
        "CREATE INDEX ON t (id)",
        "CREATE INDEX ON t (n, name)",
        "CREATE INDEX ON t (at)",
        "CREATE INDEX ON t (lower(name))",
    });
    defer session.deinit();
    for (orders) |case| {
        const rest, const way = case;
        errdefer std.log.err("{s}", .{rest});
        const query = "SELECT id, n, name FROM {s} AS t {s}";
        const plain = try std.fmt.allocPrint(gpa, query, .{ "plain", rest });
        defer gpa.free(plain);
        const indexed = try std.fmt.allocPrint(gpa, query, .{ "t", rest });
        defer gpa.free(indexed);
        const wanted = try session.answerOf(plain);
        defer gpa.free(wanted);
        var result = try session.db.exec(indexed);
        const sort = result._ops.?.sort.?;
        const is_ordered = sort.sorted_by != null;
        result.close(gpa);
        try std.testing.expectEqual(way == .index, is_ordered);
        try session.expect(indexed, wanted);
    }
}

test "the order of texts that are too long for a key" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, name TEXT)",
        "INSERT INTO t SELECT g, repeat('x', 3000) || (1000 - g) FROM generate_series(1, 400) AS g",
        "INSERT INTO t SELECT g, 'y' || g FROM generate_series(401, 1000) AS g",
        "INSERT INTO t VALUES (0, repeat('x', 100))",
        "CREATE INDEX ON t (name)",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM t ORDER BY name LIMIT 4", "0;400;399;398");
    try session.expect("SELECT id FROM t ORDER BY name DESC LIMIT 3 OFFSET 598", "401;1000;1");
    const query = "SELECT id FROM t WHERE name < 'y' ORDER BY name DESC LIMIT 3";
    try session.expect(query, "1;2;3");
    // The index has the texts that begin in the same way in an order of their own, and the columns
    // behind them change nothing about that.
    try session.run("CREATE INDEX ON t (name, id)");
    try session.expect("SELECT id FROM t ORDER BY name DESC, id DESC OFFSET 600 LIMIT 3", "1;2;3");
    try session.expect("SELECT id FROM t ORDER BY name, id LIMIT 4", "0;400;399;398");
}

test "min and max read one row of an index" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, n INTEGER, name TEXT)",
        "INSERT INTO t SELECT g, CASE WHEN g > 100 THEN g % 100 END, 'name ' || g " ++
            "FROM generate_series(1, 2000) AS g",
        "INSERT INTO t VALUES (NULL, NULL, NULL), (NULL, 3, repeat('x', 3000) || 1), " ++
            "(0, 3, repeat('x', 3000) || 2)",
        "CREATE INDEX ON t (id)",
        "CREATE INDEX ON t (n, id)",
        "CREATE INDEX ON t (name)",
        "CREATE TABLE empty (id INTEGER PRIMARY KEY)",
    });
    defer session.deinit();
    for ([_][2][]const u8{
        .{ "SELECT min(id) FROM t", "0" },
        .{ "SELECT max(id), min(id) + 1 FROM t", "2000|1" },
        .{ "SELECT max(id) FROM t WHERE n = 3", "1903" },
        .{ "SELECT max(id) FROM t WHERE n IS NULL", "100" },
        .{ "SELECT max(id) FROM t WHERE id < 1000", "999" },
        .{ "SELECT max(id) FROM t WHERE id > 5000", "NULL" },
        .{ "SELECT max(id) FROM t WHERE false", "NULL" },
        .{ "SELECT max(id) FROM t WHERE id % 7 = 0", "1995" },
        .{ "SELECT max(name) = repeat('x', 3000) || 2 FROM t", "t" },
    }) |case| {
        const query, const answer = case;
        errdefer std.log.err("{s}", .{query});
        const before = session.db.index_scan_count;
        try session.expect(query, answer);
        try std.testing.expect(session.db.index_scan_count > before);
    }
    try session.expect("SELECT max(id), min(id) FROM empty", "NULL|NULL");
    const before = session.db.index_scan_count;
    try session.expect("SELECT max(id), count(*) FROM t", "2000|2003");
    try session.expect("SELECT max(id + n) FROM t", "2098");
    try session.expect("SELECT max(id) FILTER (WHERE id < 9) FROM t", "8");
    try std.testing.expectEqual(before, session.db.index_scan_count);
}

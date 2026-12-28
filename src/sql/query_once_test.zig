//! Queries inside expressions that run once, and those that must not.

const std = @import("std");

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;

test "a query that does not read the row runs once" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, n INTEGER, name TEXT)",
        "INSERT INTO t SELECT g, g % 10, 'name ' || g FROM generate_series(1, 100) AS g",
        "INSERT INTO t VALUES (NULL, NULL, NULL)",
        "CREATE TABLE u (id INTEGER, t_id INTEGER)",
        "INSERT INTO u VALUES (1, 5), (2, 7), (3, 7), (4, NULL)",
        "CREATE SEQUENCE s",
    });
    defer session.deinit();
    // The sequence tells how often the query has run.
    for ([_]struct { []const u8, []const u8, []const u8 }{
        .{ "count((SELECT nextval('s')))", "101", "1" },
        .{ "count(DISTINCT (SELECT nextval('s')))", "1", "1" },
        .{ "count(*) FILTER (WHERE EXISTS (SELECT nextval('s') FROM u))", "101", "0" },
        .{ "count(*) FILTER (WHERE EXISTS (SELECT 1 FROM u WHERE nextval('s') > 0))", "101", "1" },
        .{ "count(*) FILTER (WHERE id IN (SELECT t_id FROM u WHERE nextval('s') > 0))", "2", "4" },
        .{ "count(*) FILTER (WHERE id = ANY (SELECT t_id FROM u WHERE nextval('s') > " ++
            "0))", "2", "4" },
        .{ "count(*) FILTER (WHERE id < ANY (SELECT t_id FROM u WHERE nextval('s') > " ++
            "0))", "6", "4" },
        .{ "count(ARRAY(SELECT nextval('s') FROM u))", "101", "4" },
        // These read the row.
        .{ "count((SELECT nextval('s') + t.id))", "100", "101" },
        .{ "count((SELECT nextval('s') FROM u WHERE t_id = t.id AND u.id < 3))", "2", "2" },
        .{ "count(*) FILTER (WHERE EXISTS (SELECT 1 FROM u WHERE t.id > 0 AND nextval('s') " ++
            "> 0))", "100", "104" },
    }) |case| {
        const expr, const answer, const count = case;
        errdefer std.log.err("{s}", .{expr});
        try session.run("ALTER SEQUENCE s RESTART");
        const query = try std.fmt.allocPrint(std.testing.allocator, "SELECT {s} FROM t", .{expr});
        defer std.testing.allocator.free(query);
        try session.expect(query, answer);
        try session.expect("SELECT nextval('s') - 1", count);
    }
}

test "queries that read a row have an answer for each" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, n INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20), (3, NULL)",
        "CREATE TABLE u (id INTEGER, t_id INTEGER)",
        "INSERT INTO u VALUES (1, 1), (2, 2), (3, 2), (4, NULL)",
    });
    defer session.deinit();
    for ([_][2][]const u8{
        // The first row does not get to the part that reads it.
        .{
            "SELECT id, (SELECT CASE WHEN 1 < (SELECT t.id) THEN t.n ELSE 0 END) FROM t ORDER BY 1",
            "1|0;2|20;3|NULL",
        },
        .{ "SELECT id, id IN (SELECT t_id FROM u WHERE u.id > t.id) FROM t ORDER BY " ++
            "1", "1|NULL;2|t;3|NULL" },
        // The inner query is the same for all rows of u, and another one for each of t.
        .{
            "SELECT id, (SELECT count(*) FROM u WHERE u.t_id = (SELECT max(id) FROM t v " ++
                "WHERE v.id <= t.id AND v.n > 0)) FROM t ORDER BY 1",
            "1|1;2|2;3|2",
        },
        .{
            "SELECT id, (SELECT string_agg(u.id::TEXT, ',') FROM u WHERE u.t_id IN " ++
                "(SELECT v.id FROM t v WHERE v.id = t.id)) FROM t ORDER BY 1",
            "1|1;2|2,3;3|NULL",
        },
        .{
            "SELECT t.id, q.* FROM t, LATERAL (WITH w AS (SELECT t.id * 2 AS x) " ++
                "SELECT u.id, (SELECT x FROM w) FROM u WHERE u.id < 3) q ORDER BY 1, 2",
            "1|1|2;1|2|2;2|1|4;2|2|4;3|1|6;3|2|6",
        },
        .{
            "SELECT t.id, q.* FROM t, LATERAL (SELECT u.id, (SELECT max(v.id) FROM u v " ++
                "WHERE v.t_id = t.id) FROM u WHERE u.id < 3) q ORDER BY 1, 2",
            "1|1|1;1|2|1;2|1|3;2|2|3;3|1|NULL;3|2|NULL",
        },
        .{
            "WITH RECURSIVE r (n) AS (SELECT 1 UNION ALL SELECT n + (SELECT min(id) FROM t) " ++
                "FROM r WHERE n < (SELECT max(id) FROM u)) SELECT string_agg(n::TEXT, ',') FROM r",
            "1,2,3,4",
        },
        .{
            "WITH w AS (SELECT id FROM t WHERE id > 1) SELECT id FROM u " ++
                "WHERE t_id IN (SELECT id FROM w) ORDER BY 1",
            "2;3",
        },
        .{ "SELECT id FROM t WHERE (id, 10) IN (SELECT t_id, id * 10 FROM u) ORDER BY 1", "1" },
        .{ "SELECT id FROM t WHERE (id, n) NOT IN (SELECT 1, 10) ORDER BY 1", "2;3" },
        .{ "SELECT id FROM t WHERE id NOT IN (SELECT t_id FROM u) ORDER BY 1", "" },
        .{ "SELECT id FROM t WHERE id <> ALL (SELECT t_id FROM u WHERE id < 4) ORDER BY 1", "3" },
        .{ "SELECT id FROM t WHERE id NOT IN (SELECT t_id FROM u WHERE false) ORDER BY " ++
            "1", "1;2;3" },
        .{ "SELECT id FROM t WHERE n IN (SELECT id * 10.0 FROM t v) ORDER BY 1", "1;2" },
    }) |case| {
        const query, const answer = case;
        errdefer std.log.err("{s}", .{query});
        try session.expect(query, answer);
    }
}

test "a statement that changes a table reads it as it was" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, n INTEGER)",
        "INSERT INTO t SELECT g, g FROM generate_series(1, 5) AS g",
        "CREATE SEQUENCE s",
    });
    defer session.deinit();
    try session.run("UPDATE t SET n = (SELECT max(n) FROM t WHERE nextval('s') > 0)");
    try session.expect("SELECT count(*), min(n), nextval('s') FROM t", "5|5|6");
    try session.run("INSERT INTO t VALUES ((SELECT max(id) + 1 FROM t), 1), ((SELECT " ++
        "max(id) FROM t), 2)");
    try session.expect("SELECT id FROM t WHERE id > 4 ORDER BY 1", "5;5;6");
    try session.run("DELETE FROM t WHERE id IN (SELECT max(id) FROM t)");
    try session.expect("SELECT count(*), max(id) FROM t", "6|5");
}

test "an index finds the rows that a query lists" {
    var session: Session = try .init(&.{
        "CREATE TABLE posts (id INTEGER PRIMARY KEY, user_id INTEGER, title TEXT)",
        "INSERT INTO posts SELECT g, g % 500, 'post ' || g FROM generate_series(1, 5000) AS g",
        "INSERT INTO posts VALUES (5001, NULL, NULL)",
        "CREATE INDEX ON posts (user_id, id)",
        "CREATE TABLE follows (who INTEGER, whom INTEGER, since INTEGER)",
        "INSERT INTO follows VALUES (1, 7, 4000), (1, 8, 100), (2, 9, 0), (3, NULL, 0)",
    });
    defer session.deinit();
    for ([_]struct { []const u8, []const u8, u32 }{
        .{
            "SELECT count(*) FROM posts WHERE user_id IN (SELECT whom FROM follows WHERE who = 1)",
            "20",
            1,
        },
        .{
            "SELECT count(*) FROM posts WHERE user_id = ANY (SELECT whom FROM follows)", "30", 1,
        },
        .{
            "SELECT id FROM posts p WHERE p.user_id IN (SELECT whom FROM follows WHERE who = 1) " ++
                "ORDER BY id DESC LIMIT 3",
            "4508;4507;4008",
            1,
        },
        .{ "SELECT count(*) FROM posts WHERE user_id IN (SELECT whom FROM follows WHERE " ++
            "false)", "0", 1 },
        .{ "SELECT id FROM posts WHERE id = (SELECT max(since) FROM follows)", "4000", 1 },
        .{ "SELECT count(*) FROM posts WHERE id > (SELECT max(since) + 990 FROM " ++
            "follows)", "11", 1 },
        .{ "SELECT count(*) FROM posts WHERE id = (SELECT whom FROM follows WHERE who = " ++
            "3)", "0", 1 },
        .{ "SELECT count(*) FROM posts WHERE user_id NOT IN (SELECT whom FROM follows WHERE " ++
            "who < 3)", "4970", 0 },
        // These read the row.
        .{
            "SELECT id FROM posts WHERE user_id IN (SELECT whom FROM follows WHERE since = id)",
            "",
            0,
        },
        .{
            "SELECT id FROM posts p WHERE id = (SELECT max(since) FROM follows WHERE whom " ++
                ">= p.user_id)",
            "4000",
            0,
        },
        // One that fails is an error only if a row needs it.
        .{
            "SELECT count(*) FROM posts WHERE id < 0 AND user_id IN (SELECT 1 / (who - who) " ++
                "FROM follows)",
            "0",
            1,
        },
    }) |case| {
        const query, const answer, const scan_count = case;
        errdefer std.log.err("{s}", .{query});
        const before = session.db.index_scan_count;
        try session.expect(query, answer);
        try std.testing.expectEqual(scan_count, session.db.index_scan_count - before);
    }
    try session.run("UPDATE posts SET title = 'x' WHERE user_id IN (SELECT whom FROM " ++
        "follows WHERE who = 2)");
    try session.run("DELETE FROM posts WHERE user_id IN (SELECT whom FROM follows WHERE " ++
        "since = 4000)");
    try session.expect("SELECT count(*), count(*) FILTER (WHERE title = 'x') FROM " ++
        "posts", "4991|10");
}

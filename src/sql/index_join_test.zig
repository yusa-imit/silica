//! Joins that find the rows of one side in an index, checked against the same joins without one.

const std = @import("std");

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;

const gpa = std.testing.allocator;

const tables = [_][]const u8{
    "CREATE TABLE users (id INTEGER, name TEXT, city_id INTEGER, score REAL)",
    "INSERT INTO users SELECT g, 'user ' || g, CASE WHEN g % 10 > 0 THEN g % 40 END, g " ++
        "FROM generate_series(1, 2000) AS g",
    "CREATE TABLE posts (id INTEGER, user_id INTEGER, title TEXT, at TIMESTAMP)",
    // Users have five posts each, but for the last ones. Some posts have no user.
    "INSERT INTO posts SELECT g, CASE WHEN g % 100 > 0 THEN g % 1900 + 1 END, 'post ' || g, " ++
        "TIMESTAMP '2024-01-01' + g * INTERVAL '1 minute' FROM generate_series(1, 9500) AS g",
    "INSERT INTO posts VALUES (9501, 5000, 'nobody', NULL), (NULL, 7, NULL, NULL)",
    "CREATE TABLE cities (id INTEGER, name TEXT)",
    "INSERT INTO cities SELECT g, 'city ' || g FROM generate_series(1, 300) AS g",
    "CREATE TABLE few (n INTEGER, name TEXT)",
    "INSERT INTO few VALUES (7, 'user 7'), (7, 'user 8'), (NULL, NULL), (9999, 'user 9')",
};

const indexes = [_][]const u8{
    "CREATE INDEX ON users (id)",
    "CREATE INDEX ON users (name)",
    "CREATE INDEX ON users (city_id, id) WHERE city_id IS NOT NULL",
    "CREATE INDEX ON users (score)",
    "CREATE INDEX ON posts (id)",
    "CREATE INDEX ON posts (user_id, at)",
    "CREATE INDEX ON posts (at)",
    "CREATE INDEX ON cities (id)",
};

/// Queries, and how often they find rows in an index.
const queries = [_]struct { []const u8, u32 }{
    // The left side has few rows.
    .{ "SELECT f.name, u.* FROM few f JOIN users u ON u.id = f.n ORDER BY 1, 2", 1 },
    .{ "SELECT f.name, u.* FROM few f LEFT JOIN users u ON u.id = f.n ORDER BY 1, 2", 1 },
    .{ "SELECT f.n, u.id FROM few f LEFT JOIN users u ON (f.name = u.name) ORDER BY 1, 2", 1 },
    .{ "SELECT f.n, u.id FROM few f JOIN users u ON f.name = u.name AND f.n = u.id ORDER BY 1", 1 },
    .{ "SELECT f.n, u.id FROM few f JOIN users u ON f.n = u.score ORDER BY 1, 2", 1 },
    .{ "SELECT f.n, u.id FROM few f JOIN users u ON f.n = u.id AND u.name > f.name ORDER BY 1", 1 },
    .{ "SELECT f.n, p.id FROM few f, posts p WHERE f.n = p.user_id AND p.id > 50 " ++
        "ORDER BY 1, 2", 1 },
    // The right side has.
    .{ "SELECT f.name, u.* FROM users u JOIN few f ON u.id = f.n ORDER BY 1, 2", 1 },
    .{ "SELECT f.name, u.* FROM users u RIGHT JOIN few f ON u.id = f.n ORDER BY 1, 2", 1 },
    .{ "SELECT p.id, u.name FROM posts p JOIN users u ON u.id = p.user_id WHERE u.id = 7 " ++
        "ORDER BY 1", 2 },
    .{ "SELECT p.id, u.name FROM posts p JOIN users u ON u.id = p.user_id " ++
        "WHERE u.name IN ('user 7', 'user 8') ORDER BY 1", 2 },
    // Something beside the table has names of its own for its columns.
    .{ "SELECT f.name, u.id, o.x FROM users u JOIN unnest(ARRAY[1, 2]) AS o(x) ON true " ++
        "RIGHT JOIN few f ON u.id = f.n ORDER BY 1, 2, 3", 1 },
    .{ "SELECT f.name, u.id, c.label FROM users u LEFT JOIN cities c (number, label) " ++
        "ON c.number = u.city_id RIGHT JOIN few f ON u.id = f.n ORDER BY 1, 2, 3", 2 },
    .{ "SELECT f.name, u.id, q.half FROM (SELECT id / 2 AS half FROM cities) AS q JOIN users u " ++
        "ON q.half = u.id JOIN few f ON u.id = f.n ORDER BY 1, 2, 3", 3 },
    // All rows of a side are in the result, so that all have to be read.
    .{ "SELECT f.name, count(u.id) FROM few f FULL JOIN users u ON u.id = f.n GROUP BY 1 " ++
        "ORDER BY 1", 0 },
    .{ "SELECT count(*), count(f.n) FROM users u LEFT JOIN few f ON u.id = f.n", 0 },
    // Both have many. The first rows of the left side are looked for in vain.
    .{ "SELECT count(*), sum(p.id) FROM posts p JOIN users u ON u.id = p.user_id", 0 },
    .{ "SELECT count(*), sum(p.id) FROM posts p LEFT JOIN users u ON u.id = p.user_id", 4 },
    // An index has all that is read of the posts, in the order of the users.
    .{ "SELECT count(*), sum(u.id) FROM posts p LEFT JOIN users u ON u.id = p.user_id", 7 },
    // More than two.
    .{ "SELECT f.n, p.id, c.name FROM few f JOIN users u ON u.id = f.n JOIN posts p " ++
        "ON p.user_id = u.id JOIN cities c ON c.id = u.city_id ORDER BY 1, 2, 3", 3 },
    .{ "SELECT f.n, p.id, c.name FROM cities c JOIN users u ON u.city_id = c.id JOIN posts p " ++
        "ON p.user_id = u.id JOIN few f ON f.n = u.id ORDER BY 1, 2, 3", 3 },
    .{ "SELECT c.name, u.id, p.id FROM users u LEFT JOIN cities c ON c.id = u.city_id " ++
        "LEFT JOIN posts p ON p.user_id = u.id WHERE u.id IN (5, 10, 1950) ORDER BY 2, 3", 3 },
    .{ "SELECT f.n, c.name FROM few f JOIN (cities c JOIN users u ON u.city_id = c.id) " ++
        "ON u.id = f.n ORDER BY 1, 2", 2 },
    // A subquery and WITH.
    .{ "SELECT q.n, u.name FROM (SELECT DISTINCT n FROM few) q JOIN users u ON u.id = q.n", 1 },
    .{ "WITH q AS (SELECT n FROM few) SELECT u.name FROM users u JOIN q ON u.id = q.n", 1 },
    .{ "SELECT v.x, u.name FROM (VALUES (3), (4)) v (x) JOIN users u ON u.id = v.x " ++
        "ORDER BY 1", 1 },
    .{ "SELECT f.n, (SELECT count(*) FROM posts p JOIN users u ON u.id = p.user_id " ++
        "WHERE p.user_id = f.n) FROM few f ORDER BY 1, 2", 6 },
    // The rows of the left side come in the order of an index.
    .{ "SELECT p.id, u.name FROM posts p JOIN users u ON u.id = p.user_id " ++
        "WHERE p.at IS NOT NULL ORDER BY p.at DESC LIMIT 3", 2 },
    .{ "SELECT p.id, u.name FROM posts p LEFT JOIN users u ON u.id = p.user_id " ++
        "ORDER BY p.at LIMIT 3 OFFSET 98", 4 },
    .{ "SELECT p.id, u.name FROM posts p LEFT JOIN users u ON u.id = p.user_id " ++
        "WHERE p.user_id = 7 ORDER BY p.at LIMIT 2", 2 },
    .{ "SELECT p.id, u.name, c.name FROM posts p JOIN users u ON u.id = p.user_id " ++
        "LEFT JOIN cities c ON c.id = u.city_id ORDER BY p.id, u.name LIMIT 3", 3 },
    .{ "SELECT p.id FROM posts p LEFT JOIN users u ON u.id = p.user_id " ++
        "WHERE u.id IS NULL ORDER BY p.id LIMIT 3", 5 },
    .{ "SELECT * FROM posts p, users u, cities c WHERE u.id = p.user_id AND c.id = u.city_id " ++
        "ORDER BY p.id LIMIT 2", 3 },
    .{ "SELECT max(p.id) FROM posts p JOIN users u ON u.id = p.user_id", 2 },
};

test "a join has the same rows with and without indexes" {
    var session: Session = try .init(&tables);
    defer session.deinit();
    var answers: [queries.len][]u8 = undefined;
    var count: usize = 0;
    defer for (answers[0..count]) |answer| gpa.free(answer);
    for (queries, &answers) |case, *answer| {
        answer.* = try session.answerOf(case[0]);
        count += 1;
    }
    for (indexes) |sql| try session.run(sql);
    // Each case is about the order of its FROM.
    try session.run("SET join_collapse_limit = 1");
    for (queries, answers) |case, answer| {
        const query, const scan_count = case;
        errdefer std.log.err("{s}", .{query});
        const before = session.db.index_scan_count;
        try session.expect(query, answer);
        try std.testing.expectEqual(scan_count, session.db.index_scan_count - before);
    }
}

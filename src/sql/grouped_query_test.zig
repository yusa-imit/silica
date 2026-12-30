//! How often a query inside an expression runs. `testdata/grouped_queries.sql` has the answers.

const std = @import("std");
const testing = std.testing;

const Session = @import("answer_test.zig").Session;

const tables = [_][]const u8{
    "CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT)",
    "CREATE TABLE posts (id INTEGER PRIMARY KEY, person INTEGER, title TEXT)",
    "INSERT INTO people SELECT i, 'p' || i FROM generate_series(1, 2000) i",
    "INSERT INTO posts SELECT i, i * 7 % 2500, 't' || i FROM generate_series(1, 5000) i",
    "CREATE INDEX posts_person ON posts (person)",
};

/// Runs a query, and gives how many times the one inside it has run.
fn countRuns(session: *Session, sql: []const u8, expected: []const u8) !u64 {
    const before = session.db.subquery_count;
    try session.expect(sql, expected);
    return session.db.subquery_count - before;
}

test "a query runs for all rows at once after some of them" {
    var session: Session = try .init(&tables);
    defer session.deinit();
    const cases = [_][2][]const u8{
        .{
            "SELECT count(*) FROM people WHERE EXISTS " ++
                "(SELECT 1 FROM posts WHERE person = people.id)",
            "2000",
        },
        .{
            "SELECT sum((SELECT count(*) FROM posts WHERE person = people.id)) FROM people",
            "4000",
        },
        .{
            "SELECT count((SELECT title FROM posts WHERE person = people.id " ++
                "ORDER BY posts.id DESC LIMIT 1)) FROM people",
            "2000",
        },
    };
    for (cases) |case| {
        errdefer std.debug.print("{s}\n", .{case[0]});
        // 5000 rows cost as much as to look up 100 of them.
        const count = try countRuns(&session, case[0], case[1]);
        try testing.expect(count >= 100 and count < 110);
    }
}

test "a query for a few rows runs for each of them" {
    var session: Session = try .init(&tables);
    defer session.deinit();
    const count = try countRuns(
        &session,
        "SELECT sum((SELECT count(*) FROM posts WHERE person = people.id)) FROM " ++
            "(SELECT * FROM people LIMIT 50) people",
        "100",
    );
    try testing.expectEqual(50, count);
}

test "a query without an index runs twice" {
    var session: Session = try .init(&(tables ++ .{"DROP INDEX posts_person"}));
    defer session.deinit();
    // For one row, then for all. Each of them has posts.
    const sql = "SELECT sum((SELECT count(*) FROM posts WHERE person = people.id)) FROM people";
    try testing.expectEqual(2, try countRuns(&session, sql, "4000"));
}

//! How often a query inside an expression runs. `testdata/grouped_queries.sql` and
//! `testdata/probed_query.sql` have the answers.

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
            "SELECT count(*) FILTER (WHERE EXISTS " ++
                "(SELECT 1 FROM posts WHERE person = people.id)) FROM people",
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

test "IN looks for the values of a few rows alone" {
    var session: Session = try .init(&tables);
    defer session.deinit();
    const found = "SELECT count(*) FROM people WHERE id < 30 AND id IN (SELECT person FROM posts)";
    try testing.expectEqual(29, try countRuns(&session, found, "29"));
    // One more says whether there is a NULL in the list.
    const missed = "SELECT count(*) FROM people WHERE id < 30 AND " ++
        "id + 2500 NOT IN (SELECT person FROM posts)";
    try testing.expectEqual(30, try countRuns(&session, missed, "29"));
    // Nobody knows how many rows are left for the first ones in an order.
    const first = "SELECT id FROM people WHERE id IN (SELECT person FROM posts) " ++
        "ORDER BY id LIMIT 2";
    try testing.expectEqual(2, try countRuns(&session, first, "1;2"));
}

test "IN reads its list once enough rows have asked" {
    var session: Session = try .init(&tables);
    defer session.deinit();
    const slow = "SELECT count(*) FROM people WHERE id + 0 IN (SELECT person FROM posts)";
    const count = try countRuns(&session, slow, "2000");
    try testing.expect(count > 70 and count < 100);
    // An index of the table can use the list.
    const listed = "SELECT count(*) FROM people WHERE id IN (SELECT person FROM posts)";
    try testing.expectEqual(1, try countRuns(&session, listed, "2000"));
    // A list with few rows to read comes at once.
    const short = "SELECT count(*) FROM people WHERE id < 30 AND " ++
        "id IN (SELECT person FROM posts WHERE id < 40)";
    try testing.expectEqual(1, try countRuns(&session, short, "4"));
}

test "an index looks for the values that EXISTS wants" {
    var session: Session = try .init(&tables);
    defer session.deinit();
    const sql = "SELECT count(*) FROM posts WHERE EXISTS " ++
        "(SELECT 1 FROM people WHERE people.id = posts.person AND name = 'p7')";
    const search_count = session.db.index_scan_count;
    try testing.expectEqual(1, try countRuns(&session, sql, "2"));
    try testing.expectEqual(1, session.db.index_scan_count - search_count);
}

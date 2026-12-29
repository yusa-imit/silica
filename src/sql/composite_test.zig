//! Composite types beside what `testdata/composite*.sql` has: files, indexes and long values.

const std = @import("std");
const testing = std.testing;

const Session = @import("answer_test.zig").Session;

const people = [_][]const u8{
    "CREATE TYPE address AS (street TEXT, city TEXT, number INTEGER)",
    "CREATE TABLE people (id INTEGER PRIMARY KEY, home address)",
    "INSERT INTO people SELECT i, ROW('street ' || i, 'city ' || i % 50, i) " ++
        "FROM generate_series(1, 2000) AS i",
};

test "an index on a field finds rows, and follows ALTER TYPE" {
    var session: Session = try .init(&people);
    defer session.deinit();
    try session.run("CREATE INDEX by_city ON people (((home).city))");
    try session.run("CREATE UNIQUE INDEX by_home ON people (home)");
    const by_city = "SELECT count(*) FROM people WHERE (home).city = 'city 7'";
    try session.expect(by_city, "40");
    const plan = try session.answerOf("EXPLAIN (COSTS OFF) " ++ by_city);
    defer testing.allocator.free(plan);
    try testing.expect(std.mem.find(u8, plan, "by_city") != null);

    const by_home = "SELECT id FROM people WHERE home = ROW('street 7', 'city 7', 7)::address";
    try session.expect(by_home, "7");
    try session.run("ALTER TYPE address ADD ATTRIBUTE note TEXT");
    try session.expect(
        "SELECT id FROM people WHERE home = ROW('street 7', 'city 7', 7, NULL)::address",
        "7",
    );
    try session.expect("SELECT count(*) FROM people WHERE (home).city = 'city 7'", "40");
    try session.run("ALTER TYPE address DROP ATTRIBUTE note");
    try session.run("ALTER TYPE address RENAME ATTRIBUTE city TO town");
    try session.expect(by_home, "7");
    try session.expect("SELECT count(*) FROM people WHERE (home).town = 'city 7'", "40");
    try session.run("UPDATE people SET home.town = 'x' WHERE id <= 100");
    try session.expect("SELECT count(*) FROM people WHERE (home).town = 'city 7'", "38");
    try session.expect("SELECT count(*) FROM people WHERE (home).town = 'x'", "100");
}

test "a field can be longer than a page" {
    var session: Session = try .init(&people);
    defer session.deinit();
    try session.run("UPDATE people SET home.city = repeat('long ', 10000) WHERE id = 5");
    try session.expect(
        "SELECT length((home).city), (home).number, length(home::text) FROM people WHERE id = 5",
        "50000|5|50017",
    );
}

test "many changes of parts of one value" {
    var session: Session = try .init(&people);
    defer session.deinit();
    var sql: std.Io.Writer.Allocating = .init(testing.allocator);
    defer sql.deinit();
    try sql.writer.writeAll("UPDATE people SET home.number = 0");
    for (0..200) |i| try sql.writer.print(", home.number = (home).number + {d}", .{i});
    try sql.writer.writeAll(" WHERE id = 5");
    try session.run(sql.written());
    try session.expect("SELECT home FROM people WHERE id = 5", "(\"street 5\",\"city 5\",204)");
}

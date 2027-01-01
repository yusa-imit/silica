//! What a cast of a user leaves in the file and in a dump, and where Silica says something else
//! than PostgreSQL. The other statements are in `testdata/own_cast.sql` and `own_cast_use.sql`.

const std = @import("std");
const testing = std.testing;

const Database = @import("engine.zig").Database;
const Dump = @import("dump.zig").Dump;
const Session = @import("answer_test.zig").Session;

/// The caller frees it.
fn dumpOf(db: *Database) ![]u8 {
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    var dump: Dump = .init(db, &text.writer);
    defer dump.deinit();
    try dump.writeDatabase();
    return text.toOwnedSlice();
}

const objects = [_][]const u8{
    "CREATE SCHEMA app",
    "CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy')",
    "CREATE TYPE app.pair AS (a INTEGER, b INTEGER)",
    "CREATE TABLE p (id INTEGER PRIMARY KEY, m mood, d app.pair)",
    "INSERT INTO p VALUES (1, 'sad', '(1,2)'), (2, 'ok', '(3,4)')",
    "CREATE FUNCTION app.num(mood) RETURNS INTEGER LANGUAGE sql AS 'SELECT length($1::text)'",
    "CREATE FUNCTION app.num(app.pair) RETURNS INTEGER LANGUAGE sql AS 'SELECT ($1).a + ($1).b'",
    "CREATE FUNCTION moodOf(p) RETURNS TEXT LANGUAGE sql AS 'SELECT ($1).m::text'",
    "CREATE CAST (mood AS INTEGER) WITH FUNCTION app.num(mood) AS ASSIGNMENT",
    "CREATE CAST (app.pair AS INTEGER) WITH FUNCTION app.num(app.pair) AS IMPLICIT",
    "CREATE CAST (VARCHAR AS mood) WITH INOUT AS IMPLICIT",
    "CREATE CAST (JSON AS TEXT) WITHOUT FUNCTION",
    "CREATE CAST (p AS VARCHAR) WITH FUNCTION moodOf(p)",
    "COMMENT ON CAST (mood AS INTEGER) IS 'its letters'",
    "CREATE VIEW v AS SELECT id, m::INTEGER AS n, d::INTEGER AS e FROM p",
};

const Question = struct { []const u8, []const u8 };
const questions = [_]Question{
    .{ "SELECT * FROM v ORDER BY id", "1|3|3;2|2|7" },
    .{ "SELECT p::VARCHAR FROM p ORDER BY id", "sad;ok" },
    .{ "SELECT count(*) FROM pg_cast WHERE oid > 16384", "5" },
    .{ "SELECT obj_description(oid) FROM pg_cast WHERE castcontext = 'a'", "its letters" },
};

test "a dump has the casts of a user, each behind what it needs" {
    var session: Session = try .init(&objects);
    defer session.deinit();
    const written = try dumpOf(&session.db);
    defer testing.allocator.free(written);

    var copy: Session = try .init(&.{});
    defer copy.deinit();
    var statements = std.mem.splitScalar(u8, written, ';'); // No text in it has a semicolon.
    while (statements.next()) |statement| {
        if (std.mem.trim(u8, statement, " \n").len > 0) try copy.run(statement);
    }
    for (&questions) |question| try copy.expect(question[0], question[1]);
    const again = try dumpOf(&copy.db);
    defer testing.allocator.free(again);
    try testing.expectEqualStrings(written, again);
}

test "a file keeps the casts of a user" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(
        testing.allocator,
        ".zig-cache/tmp/{s}/cast.db",
        .{&tmp.sub_path},
    );
    defer testing.allocator.free(path);
    {
        var db = try Database.open(testing.io, testing.allocator, path, .{});
        defer db.close();
        for (&objects) |sql| {
            var result = try db.execSQL(sql);
            result.close(testing.allocator);
        }
    }
    var session: Session = .{ .db = try .open(testing.io, testing.allocator, path, .{}) };
    defer session.deinit();
    for (&questions) |question| try session.expect(question[0], question[1]);
}

test "a prepared statement uses the casts that are there when it runs" {
    var session: Session = try .init(&objects);
    defer session.deinit();
    try session.run("PREPARE q AS SELECT m::INTEGER FROM p WHERE id = 1");
    try session.expect("EXECUTE q", "3");
    try session.run("DROP VIEW v");
    try session.run("DROP CAST (mood AS INTEGER)");
    try session.expectError(error.InvalidValue, "EXECUTE q");
    try session.run("CREATE FUNCTION seven(mood) RETURNS INTEGER LANGUAGE sql AS 'SELECT 7'");
    try session.run("CREATE CAST (mood AS INTEGER) WITH FUNCTION seven(mood)");
    try session.expect("EXECUTE q", "7");
}

// The text of a view has the cast, and PostgreSQL keeps the function instead.
test "a cast that a view needs stays, or goes with the view" {
    var session: Session = try .init(&objects);
    defer session.deinit();
    try session.expectError(error.DependentObjects, "DROP CAST (mood AS INTEGER)");
    try session.run("DROP CAST (VARCHAR AS mood)");
    try session.run("DROP CAST (mood AS INTEGER) CASCADE");
    try session.expect("SELECT count(*) FROM pg_class WHERE relname = 'v'", "0");
}

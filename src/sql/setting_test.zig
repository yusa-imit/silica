//! Tests of settings that an application makes up, with a dot in their names.

const std = @import("std");

const Session = @import("answer_test.zig").Session;

test "a setting with a dot in its name" {
    var session = try Session.init(&.{});
    defer session.deinit();
    try session.run("SET app.user_id = 5");
    try session.expect("SHOW app.user_id", "5");
    try session.expect("SELECT current_setting('APP.USER_ID')::INTEGER + 1", "6");
    try session.run("SET \"app\".\"name\" TO 'it''s me, you'");
    try session.expect("SHOW App.Name", "it's me, you");
    try session.run("SET a.b.c = -1.5");
    try session.expect("SHOW a.b.c", "-1.5");
    // The list has those that silica knows.
    try session.expect("SELECT count(*) FROM pg_settings WHERE name IN ('app.name', 'a.b.c')", "0");

    try session.expect("SELECT set_config('app.x', '1', false), current_setting('app.x')", "1|1");
    try session.expect("SELECT set_config('app.x', NULL, false) = ''", "t");
    try session.run("RESET app.user_id");
    try session.expect("SELECT current_setting('app.user_id') = ''", "t");
    try session.run("SET app.x = 'x'");
    try session.run("RESET ALL");
    try session.expect("SELECT current_setting('app.x') = ''", "t");
}

test "what is wrong with the name of a setting" {
    var session = try Session.init(&.{});
    defer session.deinit();
    try session.expect("SELECT current_setting('app.y', true)", "NULL");
    const unknown = "unrecognized configuration parameter ";
    const invalid = "invalid configuration parameter name ";
    for ([_][3][]const u8{
        .{ "SELECT current_setting('app.y')", "42704", unknown ++ "\"app.y\"" },
        .{ "SHOW app.y", "42704", unknown ++ "\"app.y\"" },
        .{ "SHOW nothing", "42704", unknown ++ "\"nothing\"" },
        .{ "SET nothing = 1", "42704", unknown ++ "\"nothing\"" },
        .{ "RESET nothing", "42704", unknown ++ "\"nothing\"" },
        .{ "SELECT set_config('nothing', '1', false)", "42704", unknown ++ "\"nothing\"" },
        .{ "SET \"app.x y\" = 1", "42602", invalid ++ "\"app.x y\"" },
        .{ "SELECT set_config('app.', '1', false)", "42602", invalid ++ "\"app.\"" },
        .{ "SET app.x = 1, 2", "22023", "SET app.x takes only one argument" },
    }) |case| {
        const sql, const sqlstate, const message = case;
        errdefer std.log.err("{s}", .{sql});
        const failure = try session.failureOf(sql);
        try std.testing.expectEqualStrings(sqlstate, failure.sqlstate);
        try std.testing.expectEqualStrings(message, failure.message);
    }
}

test "how long a setting lasts" {
    var session = try Session.init(&.{});
    defer session.deinit();
    const show = "SELECT current_setting('app.x', true)";
    try session.run("BEGIN");
    try session.run("SET LOCAL app.x = 'one'");
    try session.expect(show, "one");
    try session.run("SAVEPOINT s");
    try session.expect("SELECT set_config('app.x', 'two', true)", "two");
    try session.expect(show, "two");
    try session.run("ROLLBACK TO s");
    try session.expect(show, "one");
    try session.run("COMMIT");
    try session.expect(show ++ " = ''", "t");

    // Outside of a transaction, it is the statement. One that fails changes nothing.
    try session.expect("SELECT set_config('app.x', '1', true), current_setting('app.x')", "1|1");
    try session.expect(show ++ " = ''", "t");
    try session.run("SET app.x = 'kept'");
    try session.expectError(
        error.DivisionByZero,
        "SELECT set_config('app.x', 'lost', false), 1 / (SELECT 0)",
    );
    try session.expect(show, "kept");
}

test "a policy reads the setting of the session" {
    var session = try Session.init(&.{
        "CREATE TABLE notes (id INTEGER PRIMARY KEY, owner INTEGER, body TEXT)",
        "INSERT INTO notes VALUES (1, 1, 'a'), (2, 2, 'b'), (3, 1, 'c')",
        "ALTER TABLE notes ENABLE ROW LEVEL SECURITY",
        "ALTER TABLE notes FORCE ROW LEVEL SECURITY",
        \\CREATE POLICY own ON notes
        \\USING (owner = nullif(current_setting('app.user_id', true), '')::INTEGER)
    });
    defer session.deinit();
    const list = "SELECT id FROM notes ORDER BY id";
    try session.expect(list, "");
    try session.run("BEGIN");
    try session.expect("SELECT set_config('app.user_id', '1', true)", "1");
    try session.expect(list, "1;3");
    try session.expectError(error.RlsPolicyViolation, "INSERT INTO notes VALUES (4, 2, 'd')");
    try session.run("ROLLBACK");
    try session.expect(list, "");
    try session.run("SET app.user_id = 2");
    try session.expect(list, "2");
    try session.run("INSERT INTO notes VALUES (4, 2, 'd')");
    try session.expect(list, "2;4");
}

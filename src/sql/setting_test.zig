//! Tests of settings that an application makes up, with a dot in their names.

const std = @import("std");

const Database = @import("engine.zig").Database;
const OpenOptions = @import("engine.zig").OpenOptions;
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
    const fixed = "parameter \"";
    const of_start = "shared_buffers\" cannot be changed without restarting the server";
    for ([_][3][]const u8{
        .{ "SELECT current_setting('app.y')", "42704", unknown ++ "\"app.y\"" },
        .{ "SHOW app.y", "42704", unknown ++ "\"app.y\"" },
        .{ "SHOW nothing", "42704", unknown ++ "\"nothing\"" },
        .{ "SET nothing = 1", "42704", unknown ++ "\"nothing\"" },
        .{ "RESET nothing", "42704", unknown ++ "\"nothing\"" },
        .{ "SELECT set_config('nothing', '1', false)", "42704", unknown ++ "\"nothing\"" },
        .{ "SET \"app.x y\" = 1", "42602", invalid ++ "\"app.x y\"" },
        .{ "SELECT set_config('app.', '1', false)", "42602", invalid ++ "\"app.\"" },
        .{ "SET Server_Version = 1", "55P02", fixed ++ "server_version\" cannot be changed" },
        .{ "SET shared_buffers = 1", "55P02", fixed ++ of_start },
        .{ "SET shared_buffers TO DEFAULT", "55P02", fixed ++ of_start },
        .{ "SELECT set_config('shared_buffers', '1', true)", "55P02", fixed ++ of_start },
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

test "shared_buffers says how large the cache is" {
    const gpa = std.testing.allocator;
    var session = try Session.init(&.{});
    defer session.deinit();
    try session.expect("SHOW shared_buffers", "8000kB");
    const show = "SELECT setting, unit FROM pg_settings WHERE name = 'shared_buffers'";
    try session.expect(show, "1000|8kB");

    const options: OpenOptions = .{ .cache_size = 32_768 };
    var other: Session = .{ .db = try Database.open(std.testing.io, gpa, ":memory:", options) };
    defer other.deinit();
    try other.expect("SHOW shared_buffers", "128MB");
    try other.expect(show, "16384|8kB");
    var third: Session = .{ .db = try other.db.openSession(gpa, .{}) };
    defer third.deinit();
    try third.expect("SHOW shared_buffers", "128MB");
}

test "wal_sync_method says whether a commit waits for the cache of the drive" {
    var session = try Session.init(&.{});
    defer session.deinit();
    try session.expect("SHOW wal_sync_method", "fsync");

    const options: OpenOptions = .{ .full_fsync = true };
    const gpa = std.testing.allocator;
    var other: Session = .{ .db = try Database.open(std.testing.io, gpa, ":memory:", options) };
    defer other.deinit();
    try other.expect("SHOW wal_sync_method", "fsync_writethrough");
    var third: Session = .{ .db = try other.db.openSession(gpa, .{}) };
    defer third.deinit();
    try third.expect("SHOW wal_sync_method", "fsync_writethrough");
}

test "a session begins with what ALTER ROLE and ALTER DATABASE have stored" {
    var first = try Session.init(&.{
        "CREATE ROLE writer",
        "ALTER ROLE ALL SET timezone = 'Asia/Seoul'",
        "ALTER ROLE ALL SET statement_timeout = '5s'",
        "ALTER ROLE ALL SET lock_timeout = '3s'",
        "ALTER DATABASE shop SET statement_timeout = '6s'",
        "ALTER DATABASE shop SET app.name = 'shop'",
        "ALTER ROLE silica SET statement_timeout = '7s'",
        "ALTER ROLE silica SET search_path = app, public",
        "ALTER ROLE silica IN DATABASE shop SET statement_timeout = '8s'",
        "ALTER ROLE writer SET work_mem = '9MB'",
    });
    defer first.deinit();
    // The settings are for the sessions that come.
    try first.expect("SHOW statement_timeout", "0");
    const gpa = std.testing.allocator;
    var second: Session = .{ .db = try first.db.openSession(gpa, .{ .lock_timeout_ms = 4000 }) };
    defer second.deinit();
    const timeout = "SHOW statement_timeout";
    try second.expect(timeout, "8s");
    try second.expect("SHOW timezone", "Asia/Seoul");
    try second.expect("SHOW app.name", "shop");
    try second.expect("SHOW search_path", "app, public");
    try second.expect("SHOW lock_timeout", "4s");
    try second.expect("SHOW work_mem", "4MB");
    try second.run("SET statement_timeout = '1min'");
    try second.run("RESET statement_timeout");
    try second.expect(timeout, "8s");
    try second.run("ALTER ROLE silica SET role = 'writer'");

    var third: Session = .{ .db = try first.db.openSession(gpa, .{}) };
    defer third.deinit();
    try third.expect("SELECT current_user, session_user", "writer|silica");
    try third.expect("SHOW lock_timeout", "3s");
    try third.run("SET ROLE none");
    try third.expect("SELECT current_user", "silica");
    try third.run("ALTER ROLE silica RESET ALL");
    try third.run("DROP ROLE writer");

    const without: OpenOptions = .{ .has_stored_settings = false };
    var fourth: Session = .{ .db = try first.db.openSession(gpa, without) };
    defer fourth.deinit();
    try fourth.expect(timeout, "0");
}

test "pg_settings has numbers and what they count" {
    var session = try Session.init(&.{});
    defer session.deinit();
    const show = "SELECT setting, unit, vartype, source, boot_val, reset_val FROM pg_settings ";
    try session.run("SET statement_timeout = '2min'");
    const timeout = show ++ "WHERE name = 'statement_timeout'";
    try session.expect(timeout, "120000|ms|integer|session|0|0");
    try session.expect(show ++ "WHERE name = 'work_mem'", "4096|kB|integer|default|4096|4096");
    const level = "default|read committed|read committed";
    for ([_][]const u8{ "default_transaction_isolation", "transaction_isolation" }) |name| {
        var buffer: [200]u8 = undefined;
        const sql = try std.fmt.bufPrint(&buffer, "{s}WHERE name = '{s}'", .{ show, name });
        try session.expect(sql, "read committed|NULL|enum|" ++ level);
    }
    try session.expect("SELECT enumvals[1] FROM pg_settings WHERE name = 'bytea_output'", "escape");
    const wrong = "SELECT count(*) FROM pg_settings WHERE vartype = 'integer' AND ";
    const outside = "NOT setting::BIGINT BETWEEN min_val::BIGINT AND max_val::BIGINT";
    try session.expect(wrong ++ outside, "0");
}

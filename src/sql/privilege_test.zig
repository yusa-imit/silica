//! Tests of roles and of GRANT that are not about the answers of PostgreSQL: what Silica refuses,
//! what a dump has, and what an earlier version has left in the file. The answers are in
//! `testdata/grant.sql`, `role.sql` and the other files of `answer_file_test.zig`.

const std = @import("std");
const testing = std.testing;

const Session = @import("answer_test.zig").Session;
const Dump = @import("dump.zig").Dump;
const privilege = @import("privilege.zig");
const Secret = @import("scram.zig").Secret;

fn expectRefused(session: *Session, message: []const u8, sql: []const u8) !void {
    errdefer std.log.err("{s}", .{sql});
    const failure = try session.failureOf(sql);
    try testing.expectEqualStrings("0A000", failure.sqlstate);
    try testing.expectEqualStrings(message, failure.message);
}

test "every session has the same user" {
    var session: Session = try .init(&.{ "CREATE ROLE reader", "CREATE TABLE t (id INTEGER)" });
    defer session.deinit();
    const unenforced = "cannot become role \"reader\", because privileges are not enforced";
    try expectRefused(&session, unenforced, "SET ROLE reader");
    try expectRefused(&session, unenforced, "SET LOCAL ROLE 'reader'");
    try expectRefused(&session, unenforced, "SET SESSION AUTHORIZATION reader");
    try expectRefused(&session, unenforced, "SET role = 'reader'");
    try session.run("SET ROLE silica");
    try session.expect("SHOW role", "silica");
    try session.run("RESET ROLE");
    try session.expect("SHOW SESSION AUTHORIZATION", "silica");

    const settings = "a role cannot have settings, because every session has the same user";
    try expectRefused(&session, settings, "ALTER ROLE reader SET search_path = app");
    try expectRefused(&session, settings, "ALTER ROLE reader IN DATABASE x RESET ALL");
    try expectRefused(
        &session,
        "a policy for a role is not supported, because every session has the same user",
        "CREATE POLICY mine ON t FOR SELECT TO reader USING (id = 1)",
    );
    try session.run("CREATE POLICY mine ON t FOR SELECT TO reader, PUBLIC USING (id = 1)");
    try session.run("CREATE POLICY own ON t TO CURRENT_USER USING (id = 2)");
}

test "GRANT ON DATABASE takes any name" {
    // A client can give any when it connects.
    var session: Session = try .init(&.{"CREATE ROLE reader"});
    defer session.deinit();
    try session.run("REVOKE ALL ON DATABASE x FROM PUBLIC");
    try session.run("GRANT CONNECT ON DATABASE my_app TO reader");
    try session.expect(
        "SELECT datacl FROM pg_database",
        "{silica=CTc/silica,reader=c/silica}",
    );
    try session.expect("SELECT has_database_privilege('reader', 'my_app', 'CONNECT')", "t");
}

fn dumpOf(session: *Session) ![]u8 {
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    var dump: Dump = .init(&session.db, &text.writer);
    defer dump.deinit();
    try dump.writeDatabase();
    return text.toOwnedSlice();
}

test "the lists of an earlier version" {
    var session: Session = try .init(&.{
        "CREATE ROLE reader",
        "CREATE ROLE \"a b\"",
        "CREATE TABLE t (id INTEGER)",
    });
    defer session.deinit();
    // It had an entry for each role, and did not look whether the role and the table are there.
    const catalog = &session.db.catalog;
    try session.db.beginWriting();
    try catalog.setEntry(.permission, "t:t:reader", &.{ 0b00011, 0 });
    try catalog.setEntry(.permission, "t:t:a b", &.{ 0b10000, 1 });
    try catalog.setEntry(.permission, "t:t:gone", &.{ 0b00001, 0 });
    try catalog.setEntry(.permission, "t:nix:reader", &.{ 0b00001, 0 });
    try session.run("COMMIT");
    const others = "{silica=arwdDxt/silica,\"\\\"a b\\\"=a*r*w*d*D*x*t*/silica\",gone=r/silica,";
    const list = "SELECT relacl FROM pg_class WHERE relname = 't'";
    try session.expect(list, others ++ "reader=ar/silica}");
    {
        const text = try dumpOf(&session);
        defer testing.allocator.free(text);
        const wanted =
            \\-- There was a GRANT for a table that is not there: nix
            \\GRANT ALL ON TABLE t TO "a b" WITH GRANT OPTION;
            \\-- There was a GRANT for a role that is not there: gone
            \\GRANT INSERT, SELECT ON TABLE t TO reader;
            \\
        ;
        errdefer std.log.err("{s}", .{text});
        try testing.expect(std.mem.find(u8, text, wanted) != null);
    }
    // The next change makes one list of them.
    try session.run("REVOKE INSERT ON t FROM reader");
    try testing.expect(!try catalog.hasEntry(.permission, "t:t:reader"));
    try session.expect(list, others ++ "reader=r/silica}");
}

test "a VALID UNTIL of an earlier version" {
    var session: Session = try .init(&.{});
    defer session.deinit();
    const catalog = &session.db.catalog;
    try session.db.beginWriting();
    try catalog.createRole(.{ .name = "one", .options = .{ .valid_until = "'2030-01-01'" } });
    try catalog.createRole(.{ .name = "two", .options = .{ .valid_until = "'some day'" } });
    try session.run("COMMIT");
    try session.expect(
        "SELECT rolname, rolvaliduntil FROM pg_roles WHERE rolname <> 'silica' ORDER BY 1",
        "one|2030-01-01 00:00:00+00;two|NULL",
    );
    const text = try dumpOf(&session);
    defer testing.allocator.free(text);
    try testing.expect(std.mem.find(u8, text, "VALID UNTIL '2030-01-01 00:00:00+00';") != null);
    const wanted = "-- The next role had a VALID UNTIL that is no time.\nCREATE ROLE two ";
    try testing.expect(std.mem.find(u8, text, wanted) != null);
}

/// Whether a server that asks for passwords would let a role in with one.
fn canLogIn(session: *Session, name: []const u8, password: []const u8) !bool {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const login = try session.db.loginOf(arena.allocator(), name) orelse return false;
    const secret = login.secret orelse return false;
    const wanted: Secret = .of(password, secret.salt, secret.iterations);
    return login.is_allowed and std.meta.eql(wanted.stored_key, secret.stored_key) and
        std.meta.eql(wanted.server_key, secret.server_key);
}

test "the passwords of roles" {
    var session: Session = try .init(&.{
        "CREATE USER app PASSWORD 'secret'",
        "CREATE USER other PASSWORD 'secret' CONNECTION LIMIT 2",
        "CREATE ROLE closed PASSWORD 'secret'",
        "CREATE USER old PASSWORD 'secret' VALID UNTIL '2020-01-01'",
        "CREATE USER fresh PASSWORD 'secret' VALID UNTIL 'infinity'",
        "CREATE USER blank",
    });
    defer session.deinit();
    for ([_][]const u8{ "app", "other", "fresh" }) |name| {
        try testing.expect(try canLogIn(&session, name, "secret"));
        try testing.expect(!try canLogIn(&session, name, "Secret"));
    }
    for ([_][]const u8{ "closed", "old", "blank", "silica", "nobody" }) |name| {
        try testing.expect(!try canLogIn(&session, name, "secret"));
    }

    // The file does not say which roles have the same password, and has none in it.
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const catalog = &session.db.catalog;
    const app = (try catalog.getEntry(arena.allocator(), .role, "app")).?;
    const other = (try catalog.getEntry(arena.allocator(), .role, "other")).?;
    for ([_][]const u8{ app, other }) |record| {
        try testing.expect(std.mem.find(u8, record, "secret") == null);
        try testing.expect(std.mem.find(u8, record, "SCRAM-SHA-256$4096:") != null);
    }
    try testing.expect(!std.mem.eql(u8, app[0..100], other[0..100]));

    try session.run("ALTER ROLE app PASSWORD 'new'");
    try testing.expect(try canLogIn(&session, "app", "new"));
    try testing.expect(!try canLogIn(&session, "app", "secret"));
    try session.run("ALTER ROLE app NOLOGIN");
    try testing.expect(!try canLogIn(&session, "app", "new"));
    try session.run("ALTER ROLE app LOGIN");
    try testing.expect(try canLogIn(&session, "app", "new"));
    try session.run("ALTER ROLE app PASSWORD ''");
    try testing.expect(!try canLogIn(&session, "app", ""));
    // What `pg_authid` has in PostgreSQL, here of the password `pencil`.
    try session.run("ALTER ROLE app PASSWORD 'SCRAM-SHA-256$4096:W22ZaJ0SNY7soEsUEjb6gQ==$" ++
        "WG5d8oPm3OtcPnkdi4Uo7BkeZkBFzpcXkuLmtbsT4qY=:" ++
        "wfPLwcE6nTWhTAmQ7tl2KeoiWGPlZqQxSrmfPwDl2dU='");
    try testing.expect(try canLogIn(&session, "app", "pencil"));
    try session.run("ALTER ROLE app PASSWORD 'md50123456789abcdef0123456789abcdef'");
    try testing.expect(!try canLogIn(&session, "app", "md50123456789abcdef0123456789abcdef"));

    const text = "a password cannot have the character U+00B2";
    try expectRefused(&session, text, "CREATE USER x PASSWORD 'm²'");
}

test "the password of the user that every session has" {
    var session: Session = try .init(&.{"CREATE USER app"});
    defer session.deinit();
    try testing.expect(!try session.db.hasLogin());
    try session.run("ALTER ROLE current_user PASSWORD 'secret'");
    try testing.expect(try session.db.hasLogin());
    try testing.expect(try canLogIn(&session, "silica", "secret"));
    // The user is still there once, and the same.
    try session.expect(
        "SELECT rolname, rolsuper, rolcanlogin, rolbypassrls FROM pg_roles ORDER BY 1",
        "app|f|t|f;silica|t|t|t",
    );
    const only = "of the user that every session has, only the password can change";
    try expectRefused(&session, only, "ALTER ROLE silica NOLOGIN");
    try expectRefused(&session, only, "ALTER ROLE silica PASSWORD 'x' CONNECTION LIMIT 1");
    try testing.expect(try canLogIn(&session, "silica", "secret"));
    const dump = try dumpOf(&session);
    defer testing.allocator.free(dump);
    try testing.expect(std.mem.find(u8, dump, "ROLE silica") == null);
    const note = "-- The password of silica is not in this dump.\n";
    try testing.expect(std.mem.find(u8, dump, note) != null);
    try session.run("ALTER ROLE silica PASSWORD NULL");
    try testing.expect(!try session.db.hasLogin());
}

test "the texts of a list" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for ([_][]const u8{ "=r/me", "a=r*w/me", "\"a =\"\"b\"=X/\"m e\"", "a=/me" }) |text| {
        var list: privilege.List = .{ .owner = "" };
        try list.readText(arena, text);
        try testing.expectEqualStrings(text, (try list.texts(arena))[0]);
    }
    for ([_][]const u8{ "", "a", "a=", "a=r", "a=q/me", "a=r/me/", "\"a=r/me" }) |text| {
        var list: privilege.List = .{ .owner = "" };
        try testing.expectError(error.InvalidText, list.readText(arena, text));
    }
}

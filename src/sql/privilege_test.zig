//! Tests of roles and of GRANT that are not about the answers of PostgreSQL: what Silica refuses,
//! what a dump has, and what an earlier version has left in the file. The answers are in
//! `testdata/grant.sql`, `role.sql` and the other files of `answer_file_test.zig`.

const std = @import("std");
const testing = std.testing;

const Session = @import("answer_test.zig").Session;
const Dump = @import("dump.zig").Dump;
const privilege = @import("privilege.zig");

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

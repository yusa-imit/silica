//! Tests of roles and of GRANT that are not about the answers of PostgreSQL: what Silica refuses,
//! what a dump has, and what an earlier version has left in the file. The answers are in
//! `testdata/grant.sql`, `role.sql` and the other files of `answer_file_test.zig`.

const std = @import("std");
const testing = std.testing;

const Session = @import("answer_test.zig").Session;
const Dump = @import("dump.zig").Dump;
const privilege = @import("privilege.zig");
const Secret = @import("scram.zig").Secret;

fn expectDenied(
    session: *Session,
    message: []const u8,
    detail: []const u8,
    sql: []const u8,
) !void {
    errdefer std.log.err("{s}", .{sql});
    const failure = try session.failureOf(sql);
    try testing.expectEqualStrings(message, failure.message);
    try testing.expectEqualStrings("42501", failure.sqlstate);
    try testing.expectEqualStrings(detail, failure.detail);
}

fn expectRefused(session: *Session, message: []const u8, sql: []const u8) !void {
    errdefer std.log.err("{s}", .{sql});
    const failure = try session.failureOf(sql);
    try testing.expectEqualStrings("0A000", failure.sqlstate);
    try testing.expectEqualStrings(message, failure.message);
}

test "SET ROLE" {
    var session: Session = try .init(&.{ "CREATE ROLE reader", "CREATE TABLE t (id INTEGER)" });
    defer session.deinit();
    try session.expect("SHOW is_superuser", "on");
    for ([_][]const u8{ "SET ROLE reader", "SET role = 'reader'" }) |sql| {
        try session.run(sql);
        try session.expect("SELECT current_user, session_user", "reader|silica");
        try session.expect("SHOW is_superuser", "off");
        try expectDenied(&session, "permission denied for table t", "", "SELECT * FROM t");
        try session.run("RESET ROLE");
    }
    try session.run("SET SESSION AUTHORIZATION reader");
    try session.expect("SELECT current_user, session_user", "reader|reader");
    try expectDenied(&session, "permission denied for table t", "", "DELETE FROM t");
    const back = "permission denied to set role \"silica\"";
    try expectDenied(&session, back, "", "SET ROLE silica");
    try session.run("RESET SESSION AUTHORIZATION");
    try session.run("SET ROLE silica");
    try session.expect("SHOW role", "silica");
    try session.expect("SHOW SESSION AUTHORIZATION", "silica");
    try session.expect("SELECT * FROM t", "");
    // What a transaction has set goes with it.
    try session.run("BEGIN");
    try session.run("SET LOCAL ROLE reader");
    try session.expect("SELECT current_user", "reader");
    try session.run("COMMIT");
    try session.expect("SELECT current_user", "silica");

    const settings = "a role cannot have settings of its own";
    try expectRefused(&session, settings, "ALTER ROLE reader SET search_path = app");
    try expectRefused(&session, settings, "ALTER ROLE reader IN DATABASE x RESET ALL");
    try expectRefused(
        &session,
        "a policy for some roles is not supported",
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

test "the owner that a dump of PostgreSQL names" {
    var session: Session = try .init(&.{ "CREATE TABLE t (id INTEGER)", "CREATE SCHEMA app" });
    defer session.deinit();
    // It does not have to be a role here.
    try session.run("ALTER TABLE t OWNER TO postgres");
    try session.run("ALTER SCHEMA app OWNER TO postgres");
    try session.expect("SELECT tableowner FROM pg_tables WHERE tablename = 't'", "silica");
}

test "what a role makes belongs to it" {
    var first: Session = try .init(&.{
        "CREATE ROLE app",
        "CREATE ROLE reader",
        "CREATE TABLE old (id INTEGER)",
        "ALTER DEFAULT PRIVILEGES FOR ROLE app GRANT SELECT ON TABLES TO reader",
        "GRANT CREATE ON SCHEMA public TO app",
        "GRANT CREATE ON DATABASE silica TO app",
    });
    defer first.deinit();
    var session: Session = .{ .db = try first.db.openSession(testing.allocator, .{}) };
    defer session.deinit();
    // As a server does when somebody has logged in.
    try session.db.config.setUser("app");
    try session.expect("SELECT current_user, session_user, current_role", "app|app|app");
    try session.run("CREATE TABLE t (id SERIAL PRIMARY KEY)");
    try session.run("CREATE VIEW v AS SELECT * FROM t");
    try session.run("CREATE TABLE copy AS SELECT * FROM t");
    try session.run("CREATE TYPE mood AS ENUM ('a')");
    try session.run("CREATE SCHEMA own");
    try session.run("CREATE FUNCTION f() RETURNS INTEGER LANGUAGE sql AS 'SELECT 1'");
    // One that is there keeps its owner.
    try first.run("CREATE OR REPLACE VIEW v AS SELECT * FROM t");
    try first.run("CREATE OR REPLACE FUNCTION f() RETURNS INTEGER LANGUAGE sql AS 'SELECT 2'");
    for ([_]*Session{ &first, &session }) |each| {
        try each.expect(
            "SELECT relname, relowner::regrole, relacl FROM pg_class " ++
                "WHERE relnamespace = 'public'::regnamespace ORDER BY relname",
            "copy|app|{app=arwdDxt/app,reader=r/app};old|silica|NULL;" ++
                "t|app|{app=arwdDxt/app,reader=r/app};t_id_seq|app|NULL;t_pkey|app|NULL;" ++
                "v|app|{app=arwdDxt/app,reader=r/app}",
        );
        try each.expect(
            "SELECT (SELECT typowner::regrole FROM pg_type WHERE typname = 'mood'), " ++
                "(SELECT proowner::regrole FROM pg_proc WHERE proname = 'f'), " ++
                "(SELECT nspowner::regrole FROM pg_namespace WHERE nspname = 'own')",
            "app|app|app",
        );
    }
    const other = "ALTER TABLE old OWNER TO CURRENT_USER";
    try expectDenied(&session, "must be owner of table old", "", other);
    try first.run("ALTER TABLE old OWNER TO app");
    try session.expect("SELECT tableowner FROM pg_tables WHERE tablename = 'old'", "app");
    try first.run("ALTER TABLE t ADD COLUMN k SERIAL");
    const counter = "SELECT sequenceowner FROM pg_sequences WHERE sequencename = 't_k_seq'";
    try first.expect(counter, "app");
    // An option of a client or a line of a file cannot say who somebody is.
    const config = &session.db.config;
    for ([_][]const u8{ "role", "session_authorization" }) |name| {
        try testing.expectError(error.FixedParameter, config.setInitial(name, "silica"));
    }
    const to = "permission denied to set ";
    try expectDenied(&session, to ++ "role \"silica\"", "", "SET ROLE silica");
    const user = "SET SESSION AUTHORIZATION silica";
    try expectDenied(&session, to ++ "session authorization \"silica\"", "", user);
}

/// A session of a role with the session of `first` in the background.
fn sessionOf(first: *Session, name: []const u8) !Session {
    var session: Session = .{ .db = try first.db.openSession(testing.allocator, .{}) };
    errdefer session.deinit();
    try session.db.config.setUser(name);
    return session;
}

test "an error has no values that the user could not read" {
    var first: Session = try .init(&.{
        "CREATE ROLE app",
        "CREATE TABLE p (id INTEGER PRIMARY KEY)",
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, p INTEGER REFERENCES p)",
        "CREATE UNIQUE INDEX t_x ON t ((a + 1))",
        "CREATE TABLE e (r INT4RANGE, EXCLUDE USING gist (r WITH &&))",
        "INSERT INTO p VALUES (1)",
        "INSERT INTO t VALUES (1, 1, 1)",
        "INSERT INTO e VALUES ('[1,5)')",
        "GRANT INSERT, DELETE ON p, t, e TO app",
    });
    defer first.deinit();
    var session = try sessionOf(&first, "app");
    defer session.deinit();

    const details = [_]struct { sql: []const u8, hidden: []const u8, shown: []const u8 }{
        .{
            .sql = "INSERT INTO t VALUES (1, 5, 1)",
            .hidden = "",
            .shown = "Key (id)=(1) already exists.",
        },
        .{
            .sql = "INSERT INTO t VALUES (2, 5, 7)",
            .hidden = "Key is not present in table \"p\".",
            .shown = "Key (p)=(7) is not present in table \"p\".",
        },
        .{
            .sql = "DELETE FROM p",
            .hidden = "Key is still referenced from table \"t\".",
            .shown = "Key (id)=(1) is still referenced from table \"t\".",
        },
        .{
            .sql = "INSERT INTO e VALUES ('[2,3)')",
            .hidden = "Key conflicts with existing key.",
            .shown = "Key (r)=([2,3)) conflicts with existing key (r)=([1,5)).",
        },
    };
    for (&details) |*each| {
        try testing.expectEqualStrings(each.hidden, (try session.failureOf(each.sql)).detail);
    }
    // The columns of the key are enough, but not for an expression.
    try first.run("GRANT SELECT (id) ON p TO app");
    try first.run("GRANT SELECT (id, p) ON t TO app");
    try first.run("GRANT SELECT (r) ON e TO app");
    for (&details) |*each| {
        try testing.expectEqualStrings(each.shown, (try session.failureOf(each.sql)).detail);
    }
    const computed = "INSERT INTO t VALUES (2, 1, 1)";
    try testing.expectEqualStrings("", (try session.failureOf(computed)).detail);
    try first.run("GRANT SELECT ON t TO app");
    const all = "Key ((a + 1))=(2) already exists.";
    try testing.expectEqualStrings(all, (try session.failureOf(computed)).detail);
    // A policy could hide the row.
    try first.run("ALTER TABLE t ENABLE ROW LEVEL SECURITY");
    try first.run("CREATE POLICY every ON t USING (true)");
    try testing.expectEqualStrings("", (try session.failureOf(details[0].sql)).detail);
    const as_superuser = (try first.failureOf(details[0].sql)).detail;
    try testing.expectEqualStrings(details[0].shown, as_superuser);
}

test "a key that the maker of an index cannot read" {
    var first: Session = try .init(&.{
        "CREATE ROLE app",
        "CREATE TABLE d (a INTEGER, r INT4RANGE)",
        "INSERT INTO d VALUES (1, '[1,5)'), (1, '[2,3)')",
        "ALTER TABLE d OWNER TO app",
        "GRANT CREATE ON SCHEMA public TO app",
        "REVOKE SELECT ON d FROM app",
    });
    defer first.deinit();
    var session = try sessionOf(&first, "app");
    defer session.deinit();
    const unique = try session.failureOf("CREATE UNIQUE INDEX d_a ON d (a)");
    try testing.expectEqualStrings("Duplicate keys exist.", unique.detail);
    const excluded = try session.failureOf("ALTER TABLE d ADD EXCLUDE USING gist (r WITH &&)");
    try testing.expectEqualStrings("Key conflicts exist.", excluded.detail);
}

test "the sessions of others" {
    var first: Session = try .init(&.{ "CREATE ROLE app", "CREATE ROLE other" });
    defer first.deinit();
    var session = try sessionOf(&first, "app");
    defer session.deinit();
    const number = try first.answerOf("SELECT pg_backend_pid()");
    defer testing.allocator.free(number);
    var buffer: [80]u8 = undefined;
    const cancel = "Only roles with the SUPERUSER attribute may cancel queries of roles with " ++
        "the SUPERUSER attribute.";
    try expectDenied(
        &session,
        "permission denied to cancel query",
        cancel,
        try std.fmt.bufPrint(&buffer, "SELECT pg_cancel_backend({s})", .{number}),
    );
    const end = "Only roles with the SUPERUSER attribute may terminate processes of roles with " ++
        "the SUPERUSER attribute.";
    try expectDenied(
        &session,
        "permission denied to terminate process",
        end,
        try std.fmt.bufPrint(&buffer, "SELECT pg_terminate_backend({s})", .{number}),
    );
    try testing.expectError(error.PermissionDenied, session.db.checkSuperuser("change the group"));
    const failure = session.db.failure(error.PermissionDenied);
    try testing.expectEqualStrings("permission denied to change the group", failure.message);
    try first.db.checkSuperuser("change the group");
}

test "a function with SECURITY DEFINER stays the one of its owner" {
    var session: Session = try .init(&.{
        "CREATE ROLE owner",
        "CREATE ROLE app",
        "CREATE FUNCTION own(q TEXT) RETURNS TEXT LANGUAGE plpgsql SECURITY DEFINER AS " ++
            "'BEGIN EXECUTE q; RETURN current_user || '' '' || session_user; END'",
        "ALTER FUNCTION own OWNER TO owner",
        "CREATE FUNCTION become() RETURNS INTEGER LANGUAGE plpgsql AS " ++
            "'BEGIN SET ROLE app; RETURN 1; END'",
        "CREATE MATERIALIZED VIEW other AS SELECT become() AS n WITH NO DATA",
        "SET ROLE app",
    });
    defer session.deinit();
    try session.expect("SELECT own('SELECT 1'), current_user", "owner silica|app");
    const within = "cannot set parameter \"role\" within security-";
    const taken = within ++ "definer function";
    try expectDenied(&session, taken, "", "SELECT own('SET ROLE app')");
    try expectDenied(&session, taken, "", "SELECT own('RESET ROLE')");
    try expectDenied(&session, taken, "", "SELECT own('SET LOCAL ROLE none')");
    const user = "cannot set parameter \"session_authorization\" within security-definer function";
    try expectDenied(&session, user, "", "SELECT own('RESET SESSION AUTHORIZATION')");
    try session.expect("SELECT current_user", "app");
    try session.run("RESET ROLE");
    const refresh = "REFRESH MATERIALIZED VIEW other";
    try expectDenied(&session, within ++ "restricted operation", "", refresh);
    try session.expect("SELECT current_user", "silica");
}

test "what differs from PostgreSQL when privileges are checked" {
    var session: Session = try .init(&.{
        "CREATE ROLE app CREATEROLE",
        "CREATE ROLE reader",
        "CREATE SCHEMA hidden",
        "CREATE TABLE t (id INTEGER)",
        "CREATE TABLE hidden.h (id INTEGER)",
        "INSERT INTO t VALUES (1)",
        "GRANT SELECT ON t TO app WITH GRANT OPTION",
        "GRANT SELECT ON t TO reader",
        "SET ROLE app",
    });
    defer session.deinit();
    // The file does not say who has given a privilege.
    try expectRefused(
        &session,
        "only its owner can revoke a privilege for table t",
        "REVOKE SELECT ON t FROM reader",
    );
    // PostgreSQL leaves a query alone that nobody reads.
    const unused = "WITH q AS (SELECT * FROM hidden.h) SELECT 1";
    try expectDenied(&session, "permission denied for schema hidden", "", unused);
    // The maker of a role has all of its privileges, not only the right to hand them on.
    try session.run("CREATE ROLE made");
    try session.run("SET ROLE made");
    try session.expect("SELECT current_user", "made");
    try session.run("RESET ROLE");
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

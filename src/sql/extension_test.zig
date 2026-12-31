//! CREATE EXTENSION and the functions that come with it, checked against the answers of
//! PostgreSQL 16.

const std = @import("std");
const testing = std.testing;

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;

test "the functions of an extension are there as long as the extension" {
    var session: Session = try .init(&.{});
    defer session.deinit();
    const nil = "SELECT uuid_nil()";
    const nothing = "00000000-0000-0000-0000-000000000000";
    const installed = "SELECT extname, extversion, extnamespace::REGNAMESPACE FROM pg_extension";
    try session.expect(installed, "plpgsql|1.0|pg_catalog");
    try expectFailure(&session, nil, "42883", "function uuid_nil() does not exist");

    try session.run("CREATE EXTENSION IF NOT EXISTS \"uuid-ossp\" WITH SCHEMA public");
    try session.run("CREATE EXTENSION IF NOT EXISTS \"uuid-ossp\"");
    try session.expect(nil, nothing);
    try session.expect("SELECT public.uuid_nil(), UUID_NIL()", nothing ++ "|" ++ nothing);
    try session.expect(
        "SELECT name, installed_version FROM pg_available_extensions ORDER BY 1",
        "btree_gin|NULL;btree_gist|NULL;citext|NULL;hstore|NULL;moddatetime|NULL;" ++
            "pg_stat_statements|NULL;pg_trgm|NULL;pgcrypto|NULL;" ++
            "plpgsql|1.0;unaccent|NULL;uuid-ossp|1.1;vector|NULL",
    );
    try session.expect(
        "SELECT obj_description(oid, 'pg_extension') FROM pg_extension WHERE extname LIKE 'uuid%'",
        "generate universally unique identifiers (UUIDs)",
    );

    try session.run("BEGIN");
    try session.run("DROP EXTENSION \"uuid-ossp\"");
    try session.expectError(error.AnalysisError, nil);
    try session.run("ROLLBACK");
    try session.expect(nil, nothing);
    try session.run("DROP EXTENSION \"uuid-ossp\"");
    try session.expectError(error.AnalysisError, nil);
    try session.expect(installed, "plpgsql|1.0|pg_catalog");
}

test "what CREATE, ALTER and DROP EXTENSION refuse" {
    var session: Session = try .init(&.{"CREATE EXTENSION pgcrypto"});
    defer session.deinit();
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "CREATE EXTENSION postgis", "0A000", "extension \"postgis\" is not available" },
        .{ "CREATE EXTENSION pgcrypto", "42710", "extension \"pgcrypto\" already exists" },
        .{
            "CREATE EXTENSION \"uuid-ossp\" SCHEMA app",
            "3F000",
            "schema \"app\" does not exist",
        },
        .{
            "CREATE EXTENSION \"uuid-ossp\" VERSION '9'",
            "22023",
            "extension \"uuid-ossp\" has no installation script nor update path for version \"9\"",
        },
        .{ "DROP EXTENSION \"uuid-ossp\"", "42704", "extension \"uuid-ossp\" does not exist" },
        .{ "ALTER EXTENSION x UPDATE", "42704", "extension \"x\" does not exist" },
        .{
            "ALTER EXTENSION pgcrypto UPDATE TO '9'",
            "22023",
            "extension \"pgcrypto\" has no update path from version \"1.3\" to version \"9\"",
        },
        .{ "COMMENT ON EXTENSION x IS ''", "42704", "extension \"x\" does not exist" },
    };
    for (cases) |case| try expectFailure(&session, case[0], case[1], case[2]);
    try session.run("DROP EXTENSION IF EXISTS \"uuid-ossp\"");
    try session.run("ALTER EXTENSION pgcrypto UPDATE");
    try session.run("ALTER EXTENSION pgcrypto SET SCHEMA public");
}

test "a function of the user and one of an extension with the same name" {
    var session: Session = try .init(&.{
        "CREATE FUNCTION uuid_nil() RETURNS TEXT LANGUAGE sql AS 'SELECT ''mine'''",
    });
    defer session.deinit();
    const taken = "function \"uuid_nil\" already exists with same argument types";
    try session.expect("SELECT uuid_nil()", "mine");
    try expectFailure(&session, "CREATE EXTENSION \"uuid-ossp\"", "42723", taken);
    try session.run("DROP FUNCTION uuid_nil()");
    try session.run("CREATE EXTENSION \"uuid-ossp\"");
    const own = "CREATE FUNCTION uuid_nil() RETURNS TEXT LANGUAGE sql AS 'SELECT 1'";
    try expectFailure(&session, own, "42723", taken);
}

test "what needs an extension stands in the way of DROP" {
    var session: Session = try .init(&.{
        "CREATE EXTENSION pgcrypto",
        "CREATE EXTENSION \"uuid-ossp\"",
        "CREATE TABLE t (id UUID PRIMARY KEY DEFAULT uuid_generate_v4(), mail TEXT)",
        "CREATE UNIQUE INDEX by_mail ON t (digest(mail, 'sha256'))",
        "CREATE VIEW v AS SELECT hmac(mail, 'k', 'md5') FROM t",
        "INSERT INTO t (mail) VALUES ('a'), ('b')",
    });
    defer session.deinit();
    try session.expect("SELECT count(DISTINCT id) FROM t", "2");
    try session.expectError(error.UniqueConstraintViolation, "INSERT INTO t (mail) VALUES ('a')");
    const why = "cannot drop extension pgcrypto because other objects depend on it";
    try expectFailure(&session, "DROP EXTENSION pgcrypto", "2BP01", why);
    try session.run("DROP EXTENSION pgcrypto CASCADE");
    try session.run("INSERT INTO t (mail) VALUES ('a')");
    try session.expectError(error.AnalysisError, "SELECT * FROM v");
    try session.run("DROP EXTENSION \"uuid-ossp\" CASCADE");
    try session.expectError(error.ConstraintViolation, "INSERT INTO t (mail) VALUES ('c')");
}

test "DROP FUNCTION looks for all that calls it" {
    var session: Session = try .init(&.{
        "CREATE FUNCTION f(n INTEGER) RETURNS INTEGER LANGUAGE sql IMMUTABLE AS 'SELECT n + 1'",
        "CREATE TABLE t (n INTEGER DEFAULT f(1), m INTEGER CHECK (f(m) > 0))",
        "CREATE INDEX ti ON t (f(n))",
        "CREATE VIEW v AS SELECT f(n) FROM t",
        "CREATE VIEW w AS SELECT * FROM generate_series(1, f(2)) s",
        "CREATE DOMAIN d AS INTEGER CHECK (f(value) > 0)",
        "CREATE FUNCTION g() RETURNS INTEGER LANGUAGE sql AS 'SELECT f(1)'",
        "INSERT INTO t VALUES (DEFAULT, 5)",
    });
    defer session.deinit();
    const why = "cannot drop function f(integer) because other objects depend on it";
    try expectFailure(&session, "DROP FUNCTION f", "2BP01", why);
    try session.expect("SELECT * FROM v", "3");
    try session.run("DROP FUNCTION f(INTEGER) CASCADE");
    try session.run("INSERT INTO t (m) VALUES (-5)");
    try session.expect("SELECT * FROM t ORDER BY m", "NULL|-5;2|5");
    try session.expect("SELECT count(*) FROM pg_views WHERE viewname IN ('v', 'w')", "0");
    try session.expect("SELECT count(*) FROM pg_indexes WHERE indexname = 'ti'", "0");
    // As in PostgreSQL, what the body of a function calls counts only when it runs.
    try expectFailure(&session, "SELECT g()", "42883", "function f does not exist");
}

test "digests, passwords and AES" {
    var session: Session = try .init(&.{"CREATE EXTENSION pgcrypto"});
    defer session.deinit();
    const cases = [_]struct { []const u8, []const u8 }{
        .{ "encode(digest('a', 'MD5'), 'hex')", "0cc175b9c0f1b6a831c399e269772661" },
        .{
            "encode(digest('\\x61'::BYTEA, 'sha1'), 'hex')",
            "86f7e437faa5a7fce15d1ddcb9eaeaea377667b8",
        },
        .{
            "encode(digest('a', 'sha3-256'), 'hex')",
            "80084bf2fba02475726feb2cab2d8215eab14bc6bdd8bfb2c8151257032ecd8b",
        },
        .{
            "encode(hmac('a', 'k', 'sha256'), 'hex')",
            "78da91511e675587f5b9df78bedebaf5560da2abb88162ee875dcdf744951d9e",
        },
        .{ "digest(NULL, 'md5')", "NULL" },
        .{ "length(gen_random_bytes(1024))", "1024" },
        .{ "crypt('pw', '$1$saltsaltsalt$xx')", "$1$saltsalt$6SNdNaZLKst2LlSm7oPPL1" },
        .{
            "crypt('a longer password of more than sixteen bytes', '$1$abcdefgh$')",
            "$1$abcdefgh$qBGDq8j2sJbykz5uvoJJ/1",
        },
        .{ "crypt('', '$1$abcdefgh$')", "$1$abcdefgh$M55TzYaaccxVGbptZWaxX/" },
        .{ "crypt('비밀번호', '$1$abcdefgh$')", "$1$abcdefgh$3LJBd.PhLQsRWYfRHQjKK/" },
        .{
            "crypt('pw', '$2a$04$abcdefghijklmnopqrstuu')",
            "$2a$04$abcdefghijklmnopqrstuuyvPXIbu7xe6/CED2DzX8z6Si09MlzlW",
        },
        // Two bits of the last letter are too many.
        .{
            "crypt('비밀번호', '$2a$05$abcdefghijklmnopqrstuv')",
            "$2a$05$abcdefghijklmnopqrstuubSauUiiSYdJlbXjg6HsLwTe3mmM3Vny",
        },
        // Only 72 bytes count.
        .{
            "crypt(repeat('0123456789', 8), '$2a$04$abcdefghijklmnopqrstuu')",
            "$2a$04$abcdefghijklmnopqrstuum2G75IXDN/xsgbNa/hCiPSKyIHQd70S",
        },
        .{
            "crypt('', '$2a$04$abcdefghijklmnopqrstuu')",
            "$2a$04$abcdefghijklmnopqrstuubyCG3zY1GIXMyxfivm.ClDiInHzxjiq",
        },
        .{ "crypt('pw', crypt('pw', gen_salt('bf', 4))) = crypt('pw', gen_salt('bf', 4))", "f" },
        .{
            "length(gen_salt('bf')), left(gen_salt('BF', 12), 7), length(gen_salt('md5'))",
            "29|$2a$12$|11",
        },
        .{ "encode(encrypt('data', 'key', 'aes'), 'hex')", "61790ee184bae20fdffdaf86aed19873" },
        .{
            "encode(encrypt('data', '0123456789abcdef0', 'aes'), 'hex')",
            "6b45e1f245e8ae46b4abe802ce5dd5ae",
        },
        .{
            "encode(encrypt('data', '0123456789abcdef0123456789abcdef', 'aes'), 'hex')",
            "2b4746cf0908ed95e318811a52bf8fb9",
        },
        .{
            "encode(encrypt('0123456789abcdef', 'key', 'aes-ecb/pad:none'), 'hex')",
            "408c56dcc43a8ec2ee11b36b2a6da83e",
        },
        .{
            "encode(encrypt_iv('data', 'key', 'iv', 'aes'), 'hex')",
            "9f832836398bc7fabcaf056ed5a53f0c",
        },
        .{
            "convert_from(decrypt_iv(encrypt_iv(convert_to(repeat('가나', 20), 'UTF8'), 'k', " ++
                "'iv', 'aes'), 'k', 'iv', 'aes'), 'UTF8') = repeat('가나', 20)",
            "t",
        },
    };
    for (cases) |case| {
        const sql = try std.mem.concat(testing.allocator, u8, &.{ "SELECT ", case[0] });
        defer testing.allocator.free(sql);
        try session.expect(sql, case[1]);
    }
    const kept = "WITH p AS (SELECT crypt('pw', gen_salt('bf', 4)) AS hash) " ++
        "SELECT hash = crypt('pw', hash), hash = crypt('px', hash) FROM p";
    try session.expect(kept, "t|f");
}

test "what the functions of pgcrypto refuse" {
    var session: Session = try .init(&.{"CREATE EXTENSION pgcrypto"});
    defer session.deinit();
    const no_des = "passwords with DES are not supported, only those with bf and md5";
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "digest('a', 'foo')", "22023", "Cannot use \"foo\": No such hash algorithm" },
        .{ "crypt('pw', '')", "22023", "invalid salt" },
        .{ "crypt('pw', '$2a$06$short')", "22023", "invalid salt" },
        .{ "crypt('pw', '$2a$03$abcdefghijklmnopqrstuu')", "22023", "invalid salt" },
        .{ "crypt('pw', '$2a$06$abcdefghijklmnopqrst!u')", "22023", "invalid salt" },
        .{ "crypt('pw', 'ab')", "0A000", no_des },
        .{ "gen_salt('des')", "0A000", no_des },
        .{ "gen_salt('foo')", "22023", "gen_salt: Unknown salt algorithm" },
        .{ "gen_salt('bf', 32)", "22023", "gen_salt: Incorrect number of rounds" },
        .{ "gen_random_bytes(0)", "39000", "Length not in range" },
        .{ "encrypt('a', 'k', 'aes/x')", "22023", "Cannot use \"aes/x\": Badly formatted type" },
        .{ "encrypt('a', 'k', 'bf')", "22023", "Cannot use \"bf\": No such cipher algorithm" },
        .{ "encrypt('a', 'k', 'aes/pad:none')", "39000", "encrypt error: Encryption failed" },
        .{ "decrypt('abc', 'k', 'aes')", "39000", "decrypt error: Decryption failed" },
        .{
            "decrypt(encrypt('data', 'key', 'aes'), 'keyx', 'aes')",
            "39000",
            "decrypt error: Decryption failed",
        },
    };
    for (cases) |case| {
        const sql = try std.mem.concat(testing.allocator, u8, &.{ "SELECT ", case[0] });
        defer testing.allocator.free(sql);
        try expectFailure(&session, sql, case[1], case[2]);
    }
    try expectFailure(
        &session,
        "CREATE INDEX ON pg_class (gen_salt(relname))",
        "42501",
        "permission denied: \"pg_class\" is a system catalog",
    );
}

test "the versions of UUIDs" {
    var session: Session = try .init(&.{"CREATE EXTENSION \"uuid-ossp\""});
    defer session.deinit();
    try session.expect(
        "SELECT uuid_generate_v3(uuid_ns_url(), 'http://www.postgresql.org'), " ++
            "uuid_generate_v5(uuid_ns_url(), 'http://www.postgresql.org')",
        "cf16fe52-3365-3a1f-8572-288d8d2aaa46|e1ee1ad4-cd4e-5889-962a-4f605a68d94e",
    );
    try session.expect(
        "SELECT uuid_generate_v5(uuid_ns_dns(), '가'), uuid_ns_oid(), uuid_ns_x500()",
        "59f0c660-9368-5af7-88eb-60817c08276d|6ba7b812-9dad-11d1-80b4-00c04fd430c8|" ++
            "6ba7b814-9dad-11d1-80b4-00c04fd430c8",
    );
    // The third part begins with the version, the fourth one with 8, 9, a or b.
    try session.expect(
        "SELECT bool_and(uuid_generate_v1()::TEXT ~ '^.{14}1.{3}-[89ab]'), " ++
            "bool_and(uuid_generate_v4()::TEXT ~ '^.{14}4.{3}-[89ab]'), " ++
            "count(DISTINCT uuid_generate_v1()), count(DISTINCT uuid_generate_v1mc()) " ++
            "FROM generate_series(1, 1000)",
        "t|t|1000|1000",
    );
    try session.expect(
        "SELECT right(uuid_generate_v1()::TEXT, 17) = right(uuid_generate_v1()::TEXT, 17)",
        "t",
    );
}

test "texts in other encodings" {
    var session: Session = try .init(&.{});
    defer session.deinit();
    try session.expect(
        "SELECT encode(convert_to('가a', 'UTF8'), 'hex'), " ++
            "encode(convert_to('é', 'latin1'), 'hex')",
        "eab08061|e9",
    );
    try session.expect(
        "SELECT convert_from('\\xeab08061', 'utf-8'), convert_from('\\xe9', 'ISO_8859_1'), " ++
            "encode(convert('\\xe9', 'latin1', 'utf8'), 'hex')",
        "가a|é|c3a9",
    );
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{
            "SELECT convert_from('\\xff61', 'UTF8')",
            "22021",
            "invalid byte sequence for encoding \"UTF8\": 0xff",
        },
        .{
            "SELECT convert_from('\\xeab0', 'UTF8')",
            "22021",
            "invalid byte sequence for encoding \"UTF8\": 0xea 0xb0",
        },
        .{
            "SELECT convert_from('\\x0061', 'UTF8')",
            "22021",
            "invalid byte sequence for encoding \"UTF8\": 0x00",
        },
        .{
            "SELECT convert_to('가', 'latin1')",
            "22P05",
            "character with byte sequence 0xea 0xb0 0x80 in encoding \"UTF8\" has no equivalent " ++
                "in encoding \"LATIN1\"",
        },
        .{
            "SELECT convert_to('a', 'foo')",
            "22023",
            "invalid destination encoding name \"foo\"",
        },
    };
    for (cases) |case| try expectFailure(&session, case[0], case[1], case[2]);
}

fn expectFailure(
    session: *Session,
    sql: []const u8,
    sqlstate: []const u8,
    message: []const u8,
) !void {
    const failure = try session.failureOf(sql);
    errdefer std.debug.print("{s}\n", .{sql});
    try testing.expectEqualStrings(message, failure.message);
    try testing.expectEqualStrings(sqlstate, failure.sqlstate);
}

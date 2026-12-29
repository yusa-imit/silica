//! Schemas, checked against the answers of PostgreSQL 16.

const std = @import("std");
const testing = std.testing;

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;

/// Two tables with the same name, one in `public` and one in `app`.
const two_tables = [_][]const u8{
    "CREATE SCHEMA app",
    "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)",
    "CREATE TABLE app.t (id INTEGER PRIMARY KEY, v TEXT)",
    "INSERT INTO t VALUES (1, 'public')",
    "INSERT INTO app.t VALUES (1, 'app'), (2, 'more')",
};

test "a table is in the schema that its name says" {
    var session: Session = try .init(&two_tables);
    defer session.deinit();
    const cases = [_][2][]const u8{
        .{ "SELECT v FROM t", "public" },
        .{ "SELECT v FROM public.t", "public" },
        .{ "SELECT v FROM app.t ORDER BY id", "app;more" },
        .{ "SELECT t.v, app.t.id FROM app.t WHERE app.t.id = 2", "more|2" },
        .{ "SELECT t.* FROM app.t WHERE t.id = 1", "1|app" },
        .{ "SELECT a.v, b.v FROM t a JOIN app.t b USING (id)", "public|app" },
        .{ "TABLE app.t ORDER BY id DESC", "2|more;1|app" },
        .{ "SELECT x.v FROM app.t AS x WHERE EXISTS (SELECT 1 FROM t WHERE t.id = x.id)", "app" },
        .{ "UPDATE app.t SET v = 'new' WHERE t.id = 2 RETURNING t.v", "new" },
        .{ "UPDATE app.t SET v = 'newer' FROM t p WHERE p.id = t.id RETURNING t.v", "newer" },
        .{ "INSERT INTO app.t VALUES (3, 'c') RETURNING t.id, v", "3|c" },
        .{ "DELETE FROM app.t WHERE app.t.id = 3 RETURNING v", "c" },
        .{ "SELECT v FROM t", "public" },
    };
    for (cases) |case| try session.expect(case[0], case[1]);
    try session.run(
        \\MERGE INTO app.t USING (VALUES (1, 'm'), (9, 'n')) AS s (id, v) ON t.id = s.id
        \\WHEN MATCHED THEN UPDATE SET v = s.v WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v)
    );
    try session.expect("SELECT * FROM app.t ORDER BY id", "1|m;2|new;9|n");
}

test "search_path says where a name without a schema is" {
    var session: Session = try .init(&two_tables);
    defer session.deinit();
    try session.expect("SELECT current_schema(), current_schemas(false)", "public|{public}");
    try session.run("SET search_path TO missing, app, public");
    try session.expect("SHOW search_path", "missing, app, public");
    try session.expect(
        "SELECT current_schema(), current_schemas(true)",
        "app|{pg_catalog,app,public}",
    );
    try session.expect("SELECT v FROM t WHERE id = 1", "app");
    try session.expect("SELECT v FROM public.t", "public");
    // New things go into the first schema that is there.
    try session.run("CREATE TABLE n (id SERIAL PRIMARY KEY, u INTEGER UNIQUE, CHECK (u > 0))");
    try session.expect(
        \\SELECT relname, relnamespace::regnamespace FROM pg_class
        \\WHERE relname LIKE 'n\_%' AND relnamespace > 16000 ORDER BY 1
    , "n_id_seq|app;n_pkey|app;n_u_key|app");
    try session.run("SET search_path = public");
    try expectFailure(&session, "SELECT * FROM n", "42P01", "relation \"n\" does not exist");
    try session.expect("INSERT INTO app.n (u) VALUES (7) RETURNING id", "1");

    try session.run("BEGIN");
    try session.run("SET LOCAL search_path = app");
    try session.expect("SELECT v FROM t WHERE id = 1", "app");
    try session.run("COMMIT");
    try session.expect("SELECT v FROM t WHERE id = 1", "public");

    try session.run("SET SCHEMA 'app'");
    try session.expect("SELECT v FROM t WHERE id = 1", "app");
    try session.run("SET search_path TO ''");
    try session.expect("SELECT current_schema()", "NULL");
    try expectFailure(&session, "SELECT * FROM t", "42P01", "relation \"t\" does not exist");
    const none = "no schema has been selected to create in";
    try expectFailure(&session, "CREATE TABLE q (a INTEGER)", "3F000", none);
    try session.run("RESET search_path");
    try session.expect("SELECT v FROM t", "public");
}

test "a definition keeps what it has found when it was made" {
    var session: Session = try .init(&(two_tables ++ [_][]const u8{
        "SET search_path = app",
        "CREATE TYPE mood AS ENUM ('sad', 'ok')",
        "CREATE DOMAIN small AS INTEGER CHECK (VALUE < 100)",
        "CREATE SEQUENCE s START 50",
        "CREATE FUNCTION low(x TEXT) RETURNS TEXT IMMUTABLE LANGUAGE sql AS 'SELECT lower(x)'",
        "CREATE VIEW all_t AS SELECT v, low(v) AS l, 'ok'::mood AS m FROM t",
        "CREATE VIEW own_t AS WITH t AS (SELECT 5 AS id) SELECT id FROM t",
        \\CREATE TABLE d (
        \\  a INTEGER DEFAULT nextval('s'), m mood DEFAULT 'sad'::mood, n small,
        \\  v TEXT, g TEXT GENERATED ALWAYS AS (low(v)) STORED, CHECK (low(v) <> 'no'))
        ,
        "CREATE INDEX by_low ON d (low(v)) WHERE m = 'ok'::mood",
        \\CREATE FUNCTION counted() RETURNS BIGINT LANGUAGE sql
        \\BEGIN ATOMIC SELECT count(*) FROM t; END
        ,
        "SET search_path = public",
        "CREATE SEQUENCE s",
    }));
    defer session.deinit();
    try session.expect("SELECT * FROM app.all_t ORDER BY v", "app|app|ok;more|more|ok");
    try session.expect("SELECT * FROM app.own_t", "5");
    try session.expect(
        "INSERT INTO app.d (v, n) VALUES ('Yes', 3) RETURNING *",
        "50|sad|3|Yes|yes",
    );
    const broken = "new row for relation \"d\" violates check constraint \"d_v_check\"";
    try expectFailure(&session, "INSERT INTO app.d (v) VALUES ('NO')", "23514", broken);
    try session.expect("SELECT app.counted()", "2");
    try session.expect("SELECT v FROM app.d WHERE app.low(v) = 'yes' AND m = 'sad'", "Yes");
    // The one in `public` has given nothing.
    try session.expect("SELECT nextval('s')", "1");

    // Also those of `public`, for a session with another path.
    try session.run("CREATE TABLE p (a INTEGER DEFAULT nextval('s'))");
    try session.run("SET search_path = app");
    try session.expect("INSERT INTO public.p DEFAULT VALUES RETURNING a", "2");
    try session.run(
        \\CREATE TABLE e (a INTEGER DEFAULT nextval('public.s'), b INTEGER DEFAULT nextval('s'))
    );
    try session.expect("INSERT INTO e DEFAULT VALUES RETURNING *", "3|52");
}

test "the body of a function finds what the path of its call says" {
    var session: Session = try .init(&(two_tables ++ [_][]const u8{
        "CREATE FUNCTION a() RETURNS BIGINT LANGUAGE sql AS 'SELECT count(*) FROM t'",
        \\CREATE FUNCTION b() RETURNS BIGINT LANGUAGE plpgsql AS
        \\  'BEGIN RETURN (SELECT count(*) FROM t); END'
        ,
        \\CREATE FUNCTION c() RETURNS BIGINT LANGUAGE sql SET search_path = app AS
        \\  'SELECT count(*) FROM t'
        ,
        \\CREATE FUNCTION d() RETURNS BIGINT LANGUAGE plpgsql SET search_path = app AS
        \\  'BEGIN RETURN (SELECT count(*) FROM t) + b(); END'
        ,
        \\CREATE FUNCTION app.b() RETURNS BIGINT LANGUAGE sql AS 'SELECT 100::BIGINT'
        ,
    }));
    defer session.deinit();
    const calls = "SELECT public.a(), public.b(), public.c(), public.d()";
    try session.expect(calls, "1|1|2|102");
    try session.run("SET search_path = app");
    try session.expect(calls, "2|2|2|102");
    try session.run("SET search_path = public");
    try session.expect(calls, "1|1|2|102");
    try session.expect("SELECT app.b()", "100");
    try expectFailure(&session, "SELECT app.a()", "42883", "function app.a() does not exist");
}

test "a trigger, a policy and a foreign key in another schema" {
    var session: Session = try .init(&.{
        "CREATE SCHEMA app",
        "SET search_path = app",
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT UNIQUE)",
        "CREATE TABLE log (what TEXT)",
        // It has the name of a function of the system.
        \\CREATE FUNCTION log() RETURNS trigger LANGUAGE plpgsql AS $$
        \\BEGIN
        \\  INSERT INTO app.log VALUES (tg_table_schema || '.' || tg_table_name || ' ' || new.name);
        \\  RETURN new;
        \\END $$
        ,
        "CREATE TRIGGER keep AFTER INSERT ON users FOR EACH ROW EXECUTE FUNCTION log()",
        "CREATE TABLE public.posts (id INTEGER, author INTEGER REFERENCES users ON DELETE CASCADE)",
        "SET search_path = public",
        "INSERT INTO app.users VALUES (1, 'kim'), (2, 'lee')",
        "INSERT INTO posts VALUES (10, 1)",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM app.log", "app.users kim;app.users lee");
    const missing = "insert or update on table \"posts\" violates foreign key constraint " ++
        "\"posts_author_fkey\"";
    try expectFailure(&session, "INSERT INTO posts VALUES (11, 9)", "23503", missing);
    try expectFailure(
        &session,
        "INSERT INTO app.users VALUES (3, 'kim')",
        "23505",
        "duplicate key value violates unique constraint \"users_name_key\"",
    );
    try session.run(
        \\INSERT INTO app.users VALUES (1, 'x')
        \\ON CONFLICT ON CONSTRAINT users_pkey DO UPDATE SET name = users.name || excluded.name
    );
    try session.expect("SELECT name FROM app.users WHERE id = 1", "kimx");
    try session.run("DELETE FROM app.users WHERE id = 1");
    try session.expect("SELECT count(*) FROM posts", "0");
}

test "the names of what the system tables show" {
    var session: Session = try .init(&.{
        "CREATE SCHEMA app",
        "CREATE TYPE app.mood AS ENUM ('ok')",
        "CREATE TABLE app.users (id SERIAL PRIMARY KEY, m app.mood DEFAULT 'ok')",
        "CREATE TABLE posts (id INTEGER REFERENCES app.users)",
        "CREATE INDEX by_mood ON app.users (m)",
        "CREATE FUNCTION app.f(m app.mood) RETURNS app.mood LANGUAGE sql AS 'SELECT m'",
        "CREATE TABLE users (id INTEGER)",
    });
    defer session.deinit();
    const names =
        \\SELECT 'app.users'::regclass, 'app.mood[]'::regtype, 'app.f'::regproc,
        \\  pg_get_serial_sequence('app.users', 'id'), format_type('app.mood'::regtype, NULL),
        \\  pg_table_is_visible('app.users'::regclass)
    ;
    const definitions =
        \\SELECT pg_get_constraintdef(c.oid), pg_get_indexdef('app.by_mood'::regclass),
        \\  pg_get_expr(d.adbin, d.adrelid)
        \\FROM pg_constraint c, pg_attrdef d
        \\WHERE conname = 'posts_id_fkey' AND adrelid = 'app.users'::regclass AND adnum = 2
    ;
    try session.expect(names, "app.users|app.mood[]|app.f|app.users_id_seq|app.mood|f");
    try session.expect(definitions, "FOREIGN KEY (id) REFERENCES app.users(id)|" ++
        "CREATE INDEX by_mood ON app.users USING btree (m)|'ok'::app.mood");
    try session.run("SET search_path = app, public");
    try session.expect(names, "users|mood[]|f|app.users_id_seq|mood|t");
    try session.expect(definitions, "FOREIGN KEY (id) REFERENCES users(id)|" ++
        "CREATE INDEX by_mood ON app.users USING btree (m)|'ok'::mood");
    // The one of `app` hides it.
    try session.expect("SELECT 'public.users'::regclass", "public.users");
    try session.expect(
        \\SELECT table_schema, table_name FROM information_schema.tables
        \\WHERE table_schema IN ('app', 'public') ORDER BY 1, 2
    , "app|users;public|posts;public|users");
    try session.expect(
        "SELECT udt_schema, udt_name, column_default FROM information_schema.columns " ++
            "WHERE table_schema = 'app' AND column_name = 'm'",
        "app|mood|'ok'::mood",
    );
    try session.expect(
        "SELECT to_regclass('nix.users'), to_regclass('app.nix'), to_regtype('nix.mood')",
        "NULL|NULL|NULL",
    );
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "SELECT 'app.nix'::regclass", "42P01", "relation \"app.nix\" does not exist" },
        .{ "SELECT 'nix.mood'::regtype", "3F000", "schema \"nix\" does not exist" },
        .{ "SELECT 'x'::nix.mood", "3F000", "schema \"nix\" does not exist" },
        .{ "SELECT 'x'::app.nix", "42704", "type \"app.nix\" does not exist" },
    };
    for (cases) |case| try expectFailure(&session, case[0], case[1], case[2]);
}

test "CREATE, ALTER and DROP SCHEMA" {
    var session: Session = try .init(&.{
        "CREATE SCHEMA app",
        "CREATE SCHEMA IF NOT EXISTS app",
        "CREATE ROLE kim",
        "CREATE SCHEMA AUTHORIZATION kim",
        "CREATE SCHEMA empty",
        "COMMENT ON SCHEMA empty IS 'nothing'",
        "ALTER SCHEMA empty RENAME TO void",
    });
    defer session.deinit();
    const schemas = "SELECT nspname, obj_description(oid, 'pg_namespace') FROM pg_namespace " ++
        "WHERE nspname NOT LIKE 'pg_%' AND nspname <> 'information_schema' ORDER BY 1";
    const comments = "app|NULL;kim|NULL;public|standard public schema;void|nothing";
    try session.expect(schemas, comments);
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "CREATE SCHEMA app", "42P06", "schema \"app\" already exists" },
        .{ "CREATE SCHEMA pg_own", "42939", "unacceptable schema name \"pg_own\"" },
        .{ "CREATE SCHEMA \"a.b\"", "0A000", "the name of a schema cannot have a point" },
        .{ "CREATE TABLE nix.t (a INTEGER)", "3F000", "schema \"nix\" does not exist" },
        .{ "SELECT * FROM nix.t", "42P01", "relation \"nix.t\" does not exist" },
        .{ "DROP TABLE nix.t", "3F000", "schema \"nix\" does not exist" },
        .{ "DROP TABLE app.t", "42P01", "table \"t\" does not exist" },
        .{ "DROP SCHEMA nix", "3F000", "schema \"nix\" does not exist" },
        .{ "ALTER SCHEMA nix RENAME TO x", "3F000", "schema \"nix\" does not exist" },
        .{ "ALTER SCHEMA kim RENAME TO app", "42P06", "schema \"app\" already exists" },
        .{
            "DROP SCHEMA pg_catalog",
            "42501",
            "permission denied: \"pg_catalog\" is a schema of the system",
        },
        .{
            "CREATE TABLE pg_catalog.t (a INTEGER)",
            "42501",
            "permission denied: \"pg_catalog\" is a schema of the system",
        },
    };
    for (cases) |case| try expectFailure(&session, case[0], case[1], case[2]);
    try session.run("DROP SCHEMA void, kim");
    try session.run("DROP SCHEMA IF EXISTS void");
    try session.expect(schemas, "app|NULL;public|standard public schema");
}

test "DROP SCHEMA refuses to take something with it, and CASCADE takes all" {
    var session: Session = try .init(&.{
        "CREATE SCHEMA app",
        "CREATE EXTENSION pgcrypto SCHEMA app",
        "CREATE TYPE app.mood AS ENUM ('ok')",
        "CREATE DOMAIN app.small AS INTEGER",
        "CREATE SEQUENCE app.s",
        "CREATE TABLE app.t (id SERIAL PRIMARY KEY, n app.small)",
        "CREATE VIEW app.v AS SELECT id FROM app.t",
        "CREATE FUNCTION app.f() RETURNS SETOF app.t LANGUAGE sql AS 'SELECT * FROM app.t'",
        "CREATE TABLE other (id INTEGER REFERENCES app.t, m app.mood)",
        "CREATE VIEW reader AS SELECT * FROM app.v",
    });
    defer session.deinit();
    const why = "cannot drop schema app because other objects depend on it";
    try expectFailure(&session, "DROP SCHEMA app", "2BP01", why);
    try session.expect("SELECT count(*) FROM app.t", "0");
    try session.run("BEGIN");
    try session.run("DROP SCHEMA app CASCADE");
    try session.run("ROLLBACK");
    try session.expect("SELECT count(*) FROM app.t", "0");
    try session.run("DROP SCHEMA app CASCADE");
    try session.expect(
        "SELECT count(*) FROM pg_class WHERE relnamespace > 16000 OR relname = 'reader'",
        "0",
    );
    try session.expect(
        "SELECT count(*) FROM pg_type t JOIN pg_namespace n ON n.oid = typnamespace " ++
            "WHERE nspname = 'app'",
        "0",
    );
    try session.run("INSERT INTO other VALUES (5)");
    try session.expect("SELECT * FROM other", "5");

    // As programs do that begin with an empty database.
    try session.run("DROP SCHEMA public CASCADE");
    const gone = "relation \"other\" does not exist";
    try expectFailure(&session, "SELECT * FROM other", "42P01", gone);
    const none = "no schema has been selected to create in";
    try expectFailure(&session, "CREATE TABLE t (a INTEGER)", "3F000", none);
    try session.run("CREATE SCHEMA public");
    try session.run("CREATE TABLE t (a INTEGER)");
    try session.expect("SELECT * FROM public.t", "");
}

test "SET SCHEMA takes a table with its indexes and sequences, and a type" {
    var session: Session = try .init(&.{
        "CREATE SCHEMA app",
        "CREATE TYPE mood AS ENUM ('ok', 'sad')",
        "CREATE SEQUENCE s START 5",
        "CREATE TABLE t (id SERIAL PRIMARY KEY, m mood DEFAULT 'ok'::mood, n INTEGER " ++
            "DEFAULT nextval('s'), CHECK (m <> 'sad'::mood))",
        "CREATE INDEX by_n ON t (n)",
        "COMMENT ON INDEX by_n IS 'fast'",
        "CREATE TABLE child (t INTEGER REFERENCES t)",
        "INSERT INTO t DEFAULT VALUES",
        "INSERT INTO child VALUES (1)",
        "ALTER TABLE t SET SCHEMA public",
        "ALTER TABLE t SET SCHEMA app",
        "ALTER TYPE mood SET SCHEMA app",
        "ALTER SEQUENCE s SET SCHEMA app",
    });
    defer session.deinit();
    try session.expect("INSERT INTO app.t DEFAULT VALUES RETURNING *", "2|ok|6");
    try session.expect(
        \\SELECT relname, relkind, obj_description(oid, 'pg_class') FROM pg_class
        \\WHERE relnamespace = 'app'::regnamespace ORDER BY 1
    , "by_n|i|fast;s|S|NULL;t|r|NULL;t_id_seq|S|NULL;t_pkey|i|NULL");
    try session.expectError(error.CheckConstraintViolation, "INSERT INTO app.t (m) VALUES ('sad')");
    try session.expectError(error.ForeignKeyViolation, "DELETE FROM app.t WHERE id = 1");
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "ALTER TABLE app.t SET SCHEMA nix", "3F000", "schema \"nix\" does not exist" },
        .{
            "ALTER SEQUENCE app.t_id_seq SET SCHEMA public",
            "0A000",
            "cannot move an owned sequence into another schema",
        },
    };
    for (cases) |case| try expectFailure(&session, case[0], case[1], case[2]);
    try session.run("CREATE TABLE t (a INTEGER)");
    const taken = "relation \"t\" already exists in schema \"public\"";
    try expectFailure(&session, "ALTER TABLE app.t SET SCHEMA public", "42P07", taken);
}

test "a new name stays in the schema" {
    var session: Session = try .init(&.{
        "CREATE SCHEMA app",
        "CREATE TYPE app.mood AS ENUM ('ok')",
        "CREATE TABLE app.t (id SERIAL PRIMARY KEY, m app.mood DEFAULT 'ok'::app.mood)",
        "CREATE INDEX by_m ON app.t (m)",
        "ALTER TABLE app.t RENAME TO u",
        "ALTER INDEX app.by_m RENAME TO by_mood",
        "ALTER TABLE app.u RENAME CONSTRAINT t_pkey TO u_pkey",
        "ALTER SEQUENCE app.t_id_seq RENAME TO ids",
        "ALTER TYPE app.mood RENAME TO state",
    });
    defer session.deinit();
    try session.expect("INSERT INTO app.u DEFAULT VALUES RETURNING *", "1|ok");
    try session.expect(
        \\SELECT string_agg(relname, ' ' ORDER BY relname) FROM pg_class
        \\WHERE relnamespace = 'app'::regnamespace
    , "by_mood ids u u_pkey");
    try session.expect("SELECT 'ok'::app.state, currval('app.ids')", "ok|1");
    try session.run("DROP INDEX app.by_mood");
    try session.run("REINDEX INDEX app.u_pkey");
    try session.run("ALTER TABLE app.u DROP CONSTRAINT u_pkey");
    try session.expect("SELECT count(*) FROM pg_indexes WHERE schemaname = 'app'", "0");
}

test "the functions of an extension in a schema" {
    var session: Session = try .init(&.{
        "CREATE SCHEMA extensions",
        "CREATE EXTENSION \"uuid-ossp\" WITH SCHEMA extensions",
    });
    defer session.deinit();
    const nothing = "00000000-0000-0000-0000-000000000000";
    try session.expect("SELECT extensions.uuid_nil()", nothing);
    try expectFailure(&session, "SELECT uuid_nil()", "42883", "function uuid_nil() does not exist");
    try session.run("SET search_path = public, extensions");
    try session.expect("SELECT uuid_nil()", nothing);
    try session.run("CREATE TABLE t (id UUID DEFAULT uuid_nil())");
    try session.run("SET search_path = public");
    try session.expect("INSERT INTO t DEFAULT VALUES RETURNING id", nothing);
    try session.expect(
        "SELECT extnamespace::regnamespace FROM pg_extension WHERE extname = 'uuid-ossp'",
        "extensions",
    );
    try session.expectError(error.AnalysisError, "ALTER EXTENSION \"uuid-ossp\" SET SCHEMA public");
    try session.run("ALTER TABLE t ALTER id DROP DEFAULT");
    try session.run("ALTER EXTENSION \"uuid-ossp\" SET SCHEMA public");
    try session.expect("SELECT uuid_nil()", nothing);
}

test "a table of an earlier version whose name has a point" {
    var session: Session = try .init(&.{
        "CREATE TABLE old (id INTEGER PRIMARY KEY)",
        "INSERT INTO old VALUES (1)",
    });
    defer session.deinit();
    const db = &session.db;
    try db.beginWriting();
    try db.catalog.renameTable("old", "a.b");
    try db.commitTransaction();
    try session.expect("SELECT * FROM \"a.b\"", "1");
    try session.expect("SELECT id FROM public.\"a.b\"", "1");
    try session.expect(
        "SELECT relname, relnamespace::regnamespace FROM pg_class WHERE relname = 'a.b'",
        "a.b|public",
    );
    try session.run("CREATE TABLE \"c.d\" (id INTEGER)");
    try session.expect("SELECT * FROM \"c.d\"", "");
    const why = "\"public\" has something with a name that begins with \"a.\"";
    try expectFailure(&session, "CREATE SCHEMA a", "0A000", why);
    try session.run("CREATE SCHEMA c");
    try session.expect("SELECT count(*) FROM pg_class WHERE relnamespace = 'c'::regnamespace", "0");
}

fn expectFailure(
    session: *Session,
    sql: []const u8,
    sqlstate: []const u8,
    message: []const u8,
) !void {
    const failure = try session.failureOf(sql);
    errdefer std.debug.print("{s}: {s} {s}\n", .{ sql, failure.sqlstate, failure.message });
    try testing.expectEqualStrings(message, failure.message);
    try testing.expectEqualStrings(sqlstate, failure.sqlstate);
}

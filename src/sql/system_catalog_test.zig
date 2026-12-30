//! The system tables, as psql, drivers and ORMs read them, checked against the answers of
//! PostgreSQL 16.

const std = @import("std");
const allocator = std.testing.allocator;

const Session = @import("answer_test.zig").Session;

const tool_queries = @embedFile("tool_queries.sql");

test "what tools ask" {
    var parts = std.mem.splitSequence(u8, tool_queries, "\n--- ");
    var session = try Session.init(&.{});
    defer session.deinit();
    var setup = std.mem.splitSequence(u8, parts.first(), ";\n");
    while (setup.next()) |sql| if (sql.len > 0) try session.run(sql);

    var failures_count: u32 = 0;
    while (parts.next()) |part| {
        const name, const rest = std.mem.cutScalar(u8, part, '\n').?;
        expectAnswer(&session, rest) catch |err| {
            std.log.err("{s}: {t}", .{ name, err });
            failures_count += 1;
        };
    }
    try std.testing.expectEqual(0, failures_count);
}

/// `text` has a statement, and a line that begins with `-->` for each row of its answer.
fn expectAnswer(session: *Session, text: []const u8) !void {
    const row_start = "\n--> ";
    var rows = std.mem.splitSequence(u8, std.mem.trimEnd(u8, text, "\n"), row_start);
    const sql = rows.first();
    const answer = try std.mem.replaceOwned(u8, allocator, rows.rest(), row_start, ";");
    defer allocator.free(answer);
    try session.expect(sql, answer);
}

test "the numbers and names of objects" {
    var session = try Session.init(&.{
        "CREATE TYPE mood AS ENUM ('sad', 'ok')",
        "CREATE TABLE users (id INTEGER PRIMARY KEY, \"Name\" VARCHAR(20), m mood, tags " ++
            "TEXT[], price NUMERIC(8, 2))",
        "CREATE TABLE \"Odd table\" (id SMALLINT, at TIMESTAMP(3), \"select\" INTEGER[])",
        "CREATE INDEX by_name ON users (\"Name\" , price)",
        "CREATE SEQUENCE lone",
        "CREATE FUNCTION addone(x INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT x + 1'",
        "COMMENT ON TABLE users IS 'people'",
        "COMMENT ON COLUMN users.price IS 'in cents'",
    });
    defer session.deinit();
    try session.expect("SELECT 'users'::regclass", "users");
    try session.expect(
        "SELECT 'users'::regclass::text || '!', 'public.users'::regclass, '\"Odd " ++
            "table\"'::regclass, 'USERS'::regclass",
        "users!|users|\"Odd table\"|users",
    );
    try session.expect(
        "SELECT 'pg_class'::regclass, 'pg_catalog.pg_class'::regclass, 'pg_class'::regclass::oid",
        "pg_class|pg_class|1259",
    );
    try session.expect("SELECT 'by_name'::regclass, 'lone'::regclass", "by_name|lone");
    try session.expect("SELECT relname FROM pg_class WHERE oid = 'users'::regclass", "users");
    try session.expect(
        "SELECT relname FROM pg_class WHERE oid = 'users'::regclass::oid",
        "users",
    );
    try session.expect(
        "SELECT count(*) FROM pg_attribute WHERE attrelid = 'users'::regclass AND attnum > 0",
        "5",
    );
    try session.expect(
        "SELECT attrelid::regclass, attname FROM pg_attribute WHERE attname IN ('Name', " ++
            "'select') ORDER BY attname",
        "users|Name;by_name|Name;\"Odd table\"|select",
    );
    try session.expect(
        "SELECT conrelid::regclass, conname FROM pg_constraint WHERE contype = 'p' AND " ++
            "conrelid = 'users'::regclass",
        "users|users_pkey",
    );
    try session.expect(
        "SELECT 'integer'::regtype, 'int4'::regtype, 'varchar'::regtype, " ++
            "'mood'::regtype, 'mood[]'::regtype, 'text[]'::regtype",
        "integer|integer|character varying|mood|mood[]|text[]",
    );
    try session.expect(
        "SELECT 'timestamptz'::regtype, 'timestamp'::regtype, 'float8'::regtype, " ++
            "'numeric(8, 2)'::regtype, 'char(3)'::regtype",
        "timestamp with time zone|timestamp without time zone|double precision|numeric|character",
    );
    try session.expect(
        "SELECT 23::regtype, 1007::regtype, 25::oid::regtype, 1043::regtype::text",
        "integer|integer[]|text|character varying",
    );
    try session.expect(
        "SELECT 'int4'::regtype::oid, 'int4'::regtype = 23, 'int4'::regtype IN ('int4', 'text')",
        "23|t|t",
    );
    try session.expect(
        "SELECT 'addone'::regproc, 'addone(integer)'::regprocedure, 'public'::regnamespace",
        "addone|addone(integer)|public",
    );
    try session.expect(
        "SELECT to_regclass('users'), to_regclass('nothere'), to_regclass('\"USERS\"'), " ++
            "to_regclass('public.users')",
        "users|NULL|NULL|users",
    );
    try session.expect(
        "SELECT to_regtype('int4'), to_regtype('nothere'), to_regproc('addone'), " ++
            "to_regnamespace('nothere')",
        "integer|NULL|addone|NULL",
    );
    try session.expect(
        "SELECT to_regclass('nothere') IS NULL, to_regclass('users') = 'users'::regclass",
        "t|t",
    );
    try session.expect("SELECT 99999999::regclass, 0::regclass, 0::regtype", "99999999|-|-");
    try session.expect(
        "SELECT format_type(23, NULL), format_type(1043, 24), format_type(1043, -1), " ++
            "format_type(1700, 524294), format_type(1007, NULL)",
        "integer|character varying(20)|character varying|numeric(8,2)|integer[]",
    );
    try session.expect(
        "SELECT format_type(1114, 3), format_type(1042, 7), format_type(1042, NULL), " ++
            "format_type(0, NULL), format_type(NULL, NULL), format_type(987654321, NULL)",
        "timestamp(3) without time zone|character(3)|character|-|NULL|???",
    );
    try session.expect(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = " ++
            "'users'::regclass AND attnum > 0 ORDER BY attnum",
        "integer;character varying(20);mood;text[];numeric(8,2)",
    );
    try session.expect(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = " ++
            "'\"Odd table\"'::regclass AND attnum > 0 ORDER BY attnum",
        "smallint;timestamp(3) without time zone;integer[]",
    );
    try session.expect(
        "SELECT pg_typeof(1), pg_typeof(1.5), pg_typeof('x'), pg_typeof('x'::text), " ++
            "pg_typeof(NULL), pg_typeof(now()), pg_typeof(ARRAY[1])",
        "integer|numeric|unknown|text|unknown|timestamp with time zone|integer[]",
    );
    try session.expect(
        "SELECT pg_typeof(id), pg_typeof(\"Name\"), pg_typeof(m), pg_typeof(tags) FROM " ++
            "(SELECT 1) AS one LEFT JOIN users ON true",
        "integer|character varying|mood|text[]",
    );
    try session.expect(
        "SELECT pg_typeof(id + 1), pg_typeof(id + 5000000000), pg_typeof(count(*)) FROM " ++
            "(VALUES (1)) AS v (id) GROUP BY id",
        "integer|bigint|bigint",
    );
    try session.expect(
        "SELECT pg_typeof(1) = 'integer'::regtype, pg_typeof(1)::text",
        "t|integer",
    );
    try session.expect(
        "SELECT obj_description('users'::regclass, 'pg_class'), " ++
            "col_description('users'::regclass, 5), col_description('users'::regclass, 1)",
        "people|in cents|NULL",
    );
    try session.expect(
        "SELECT pg_get_indexdef('by_name'::regclass), " ++
            "pg_get_indexdef('by_name'::regclass, 1, true), pg_get_indexdef(0)",
        "CREATE INDEX by_name ON public.users USING btree (\"Name\", price)|\"Name\"|NULL",
    );
    try session.expect(
        "SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = " ++
            "'users'::regclass AND contype = 'p'",
        "PRIMARY KEY (id)",
    );
    try session.expect(
        "SELECT pg_get_function_arguments('addone'::regproc), " ++
            "pg_get_function_result('addone'::regproc)",
        "x integer|integer",
    );
    try session.expect(
        "SELECT current_schemas(false), (current_schemas(true))[1], 'public' = ANY " ++
            "(current_schemas(false))",
        "{public}|pg_catalog|t",
    );
    try session.expect(
        "SELECT pg_table_is_visible('users'::regclass), " ++
            "pg_type_is_visible('mood'::regtype), pg_table_is_visible(0)",
        "t|t|NULL",
    );
    try session.expect(
        "SELECT has_table_privilege('users', 'SELECT'), has_schema_privilege('public', 'USAGE')",
        "t|t",
    );
    try session.expect(
        "SELECT pg_encoding_to_char(6), pg_client_encoding(), getdatabaseencoding()",
        "UTF8|UTF8|UTF8",
    );
    try session.expect(
        "SELECT pg_size_pretty(100::bigint), pg_size_pretty(20000::bigint), " ++
            "pg_size_pretty(50000000::bigint)",
        "100 bytes|20 kB|48 MB",
    );
    try session.expect(
        "SELECT indkey, indkey[0], indkey[1], indkey[2], array_length(indkey, 1), " ++
            "indnkeyatts FROM pg_index WHERE indexrelid = 'by_name'::regclass",
        "2 5|2|5|NULL|2|2",
    );
    try session.expect(
        "SELECT array_lower(indkey, 1), array_upper(indkey, 1), array_position(indkey, " ++
            "5::int2) FROM pg_index WHERE indexrelid = 'by_name'::regclass",
        "0|1|1",
    );
    try session.expect(
        "SELECT k, indkey[k] FROM pg_index, generate_subscripts(indkey, 1) AS k WHERE " ++
            "indexrelid = 'by_name'::regclass",
        "0|2;1|5",
    );
    try session.expect(
        "SELECT opcname, opcdefault FROM pg_index AS i JOIN pg_opclass AS c ON c.oid = " ++
            "ANY (i.indclass) WHERE i.indexrelid = 'by_name'::regclass ORDER BY 1",
        "numeric_ops|t;text_ops|t",
    );
    try session.expect(
        "SELECT typname, typstorage, typlen, typbyval FROM pg_type WHERE typname IN " ++
            "('int4', 'numeric', 'text', 'mood', '_mood', 'oidvector') ORDER BY 1",
        "_mood|x|-1|f;int4|p|4|t;mood|p|4|t;numeric|m|-1|f;oidvector|p|-1|f;text|x|-1|f",
    );
    try session.expect(
        "SELECT a.attname FROM pg_attribute AS a WHERE a.attrelid = " ++
            "'pg_catalog.pg_namespace'::regclass AND a.attnum > 0 ORDER BY a.attnum",
        "oid;nspname;nspowner;nspacl",
    );
    try session.expect(
        "SELECT \"relname\" FROM \"pg_catalog\".\"pg_class\" WHERE \"relname\" = 'Odd table'",
        "Odd table",
    );
    try session.expect(
        "SELECT pg_class.relname, pg_catalog.pg_class.relkind FROM pg_catalog.pg_class " ++
            "WHERE relname = 'lone'",
        "lone|S",
    );
    try session.expect(
        "SELECT count(*) FROM pg_class AS c WHERE c.relname OPERATOR(pg_catalog.~) " ++
            "'^(users)$' COLLATE pg_catalog.default",
        "1",
    );
    try session.expect(
        "SELECT tablename, hasindexes FROM pg_tables WHERE schemaname = 'public' ORDER BY 1",
        "Odd table|f;users|t",
    );
    try session.expect(
        "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'users' ORDER BY 1",
        "by_name|CREATE INDEX by_name ON public.users USING btree (\"Name\", price);" ++
            "users_pkey|CREATE UNIQUE INDEX users_pkey ON public.users USING btree (id)",
    );
    try session.expect(
        "SELECT sequencename, data_type, start_value, max_value, last_value FROM pg_sequences",
        "lone|bigint|1|9223372036854775807|NULL",
    );
    try session.expectError(error.InvalidArgument, "SELECT 'nothere'::regclass");
    try session.expectError(error.InvalidArgument, "SELECT 'nothere'::regtype");
    try session.expectError(error.InvalidArgument, "SELECT 'nothere'::regproc");
    try session.expectError(error.ParseError, "SELECT * FROM pg_catalog.nothere");
    try session.expectError(error.ParseError, "SELECT * FROM pg_catalog.users");
    try session.expectError(error.AnalysisError, "SELECT nothere FROM pg_class");
}

test "names without a word before them" {
    var session = try Session.init(&.{
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)",
        "CREATE INDEX by_name ON users (name)",
        "INSERT INTO users VALUES (1, 'x')",
    });
    defer session.deinit();
    try session.expect("SELECT has_table_privilege('users', 'INSERT')", "t");
    try session.expect(
        "SELECT pg_relation_size('users') > 0, pg_table_size('users') > 0, " ++
            "pg_total_relation_size('users') > pg_relation_size('users')",
        "t|t|t",
    );
    try session.expect(
        "SELECT pg_indexes_size('users') > 0, pg_relation_size('by_name') > 0",
        "t|t",
    );
    try session.expect(
        "SELECT col_description('users'::regclass, 1), obj_description('users'::regclass)",
        "NULL|NULL",
    );
    try session.expect(
        "SELECT to_regclass(name) FROM (VALUES ('users'), ('nothere'), ('by_name')) AS v (name)",
        "users;NULL;by_name",
    );
    try session.expect(
        "SELECT name::regclass FROM (VALUES ('users'), ('by_name')) AS v (name)",
        "users;by_name",
    );
    try session.expect("SELECT coalesce(to_regclass('nothere'), 'users')", "users");
    try session.expect(
        "SELECT CASE WHEN true THEN 'users'::regclass ELSE 'by_name' END",
        "users",
    );
    try session.expect(
        "SELECT ARRAY['users'::regclass, 'by_name'], ARRAY['int4'::regtype, " ++
            "'text'::regtype]::oid[]",
        "{users,by_name}|{23,25}",
    );
    try session.expect("SELECT 'users'::regclass UNION SELECT 'users'::regclass", "users");
    try session.expect(
        "SELECT max(relname) FROM pg_class WHERE oid IN ('users'::regclass, 'by_name'::regclass)",
        "users",
    );
    try session.expect("SELECT t::text FROM (SELECT 'users'::regclass AS t) AS q", "users");
    try session.expect("SELECT t FROM (SELECT 'users'::regclass AS t) AS q", "users");
    try session.expect(
        "SELECT DISTINCT indrelid::regclass FROM pg_index WHERE indrelid = 'users'::regclass",
        "users",
    );
    try session.expect(
        "SELECT indrelid::regclass, count(*) FROM pg_index WHERE indrelid = " ++
            "'users'::regclass GROUP BY indrelid",
        "users|2",
    );
    try session.expect(
        "SELECT indrelid::regclass AS t, count(*) FROM pg_index WHERE indrelid = " ++
            "'users'::regclass GROUP BY 1",
        "users|2",
    );
    try session.expect(
        "SELECT string_agg(indexrelid::regclass::text, ',' ORDER BY " ++
            "indexrelid::regclass::text) FROM pg_index WHERE indrelid = 'users'::regclass",
        "by_name,users_pkey",
    );
    try session.expect(
        "SELECT format('%s/%s', 'users'::regclass, 'int4'::regtype), " ++
            "concat('users'::regclass, '!')",
        "users/integer|users!",
    );
    try session.expect(
        "SELECT to_json('users'::regclass), json_build_object('t', 'int4'::regtype), " ++
            "jsonb_agg('users'::regclass)",
        "\"users\"|{\"t\" : \"integer\"}|[\"users\"]",
    );
    try session.expect(
        "SELECT array_to_string(ARRAY['int4'::regtype, 'text'], '+'), " ++
            "quote_literal('users'::regclass)",
        "integer+text|'users'",
    );
    try session.expect(
        "SELECT array_agg(a.atttypid::regtype ORDER BY a.attnum) FROM pg_attribute AS a " ++
            "WHERE a.attrelid = 'users'::regclass AND a.attnum > 0",
        "{integer,text}",
    );
}

test "the system tables cannot change" {
    var session = try Session.init(&.{
        "CREATE TABLE users (id INTEGER PRIMARY KEY)",
    });
    defer session.deinit();
    try session.expectError(error.AnalysisError, "INSERT INTO pg_namespace (oid) VALUES (1)");
    try session.expectError(
        error.AnalysisError,
        "UPDATE pg_class SET relname = 'x' WHERE relname = 'users'",
    );
    try session.expectError(error.AnalysisError, "DELETE FROM pg_class");
    try session.expectError(error.AnalysisError, "DROP TABLE pg_class");
    try session.expectError(error.AnalysisError, "ALTER TABLE pg_class ADD COLUMN a INTEGER");
    try session.expectError(error.AnalysisError, "CREATE INDEX a ON pg_class (relname)");
    try session.expectError(
        error.AnalysisError,
        "CREATE TABLE more (id INTEGER REFERENCES pg_class (oid))",
    );
    try session.expectError(error.AnalysisError, "TRUNCATE pg_class");
    try session.expect("SELECT relname FROM pg_class WHERE relname = 'users'", "users");
}

test "the system tables see the changes of their own transaction" {
    var session = try Session.init(&.{
        "CREATE TABLE users (id INTEGER PRIMARY KEY)",
    });
    defer session.deinit();
    try session.run("BEGIN");
    try session.run("CREATE TABLE posts (id INTEGER)");
    try session.run("ALTER TABLE users ADD COLUMN age INTEGER NOT NULL DEFAULT 3");
    try session.expect(
        "SELECT relname FROM pg_class WHERE relname IN ('users', 'posts') ORDER BY 1",
        "posts;users",
    );
    try session.expect(
        "SELECT attname, attnotnull FROM pg_attribute WHERE attrelid = 'users'::regclass " ++
            "AND attnum > 0 ORDER BY attnum",
        "id|t;age|t",
    );
    try session.run("ROLLBACK");
    try session.expect(
        "SELECT relname FROM pg_class WHERE relname IN ('users', 'posts') ORDER BY 1",
        "users",
    );
    try session.expect(
        "SELECT attname, attnotnull FROM pg_attribute WHERE attrelid = 'users'::regclass " ++
            "AND attnum > 0 ORDER BY attnum",
        "id|t",
    );
    try session.run("ALTER TABLE users RENAME TO people");
    try session.expect("SELECT to_regclass('users'), to_regclass('people')", "NULL|people");
    try session.run("DROP TABLE people");
    try session.expect(
        "SELECT count(*) FROM pg_attribute AS a JOIN pg_class AS c ON c.oid = a.attrelid " ++
            "WHERE c.relname = 'people'",
        "0",
    );
    try session.expect("SELECT count(*) FROM pg_constraint WHERE conname = 'users_pkey'", "0");
}

test "the types of rows, and the names of types in quotes" {
    var session = try Session.init(&.{
        "CREATE TYPE mood AS ENUM ('sad', 'ok')",
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)",
        "CREATE VIEW names AS SELECT name FROM users",
    });
    defer session.deinit();
    try session.expect(
        "SELECT '_text'::regtype, '\"pg_catalog\".\"_int4\"'::regtype, '_mood'::regtype, " ++
            "'pg_catalog.text'::regtype, 'public.mood'::regtype",
        "text[]|integer[]|mood[]|text|mood",
    );
    try session.expect(
        "SELECT 'users'::regtype, '_users'::regtype, 'public.names'::regtype, " ++
            "to_regtype('nothere'), to_regtype('_nothere')",
        "users|users[]|names|NULL|NULL",
    );
    try session.expect(
        "SELECT to_regtype('public.text'), to_regtype('pg_catalog.mood'), " ++
            "to_regtype('pg_catalog.users'), to_regtype('information_schema.users')",
        "NULL|NULL|NULL|NULL",
    );
    try session.expect(
        "SELECT typname, typtype, typcategory, typrelid::regclass, typelem::regtype, " ++
            "typarray::regtype FROM pg_type WHERE typname IN ('users', '_users', 'names', " ++
            "'mood') ORDER BY typname",
        "_users|b|A|-|users|-;mood|e|E|-|-|mood[];names|c|C|names|-|names[];" ++
            "users|c|C|users|-|users[]",
    );
    try session.expect(
        "SELECT relname, reltype::regtype FROM pg_class WHERE relname IN ('users', " ++
            "'names', 'users_pkey') ORDER BY relname",
        "names|names;users|users;users_pkey|-",
    );
    try session.expect(
        "SELECT format_type(reltype, NULL) FROM pg_class WHERE relname = 'users'",
        "users",
    );
    try session.expect(
        "SELECT '7'::\"int4\", 1::\"text\", '3'::\"varchar\"(5), 'true'::\"bool\", " ++
            "'1.5'::\"numeric\"(4, 2), 'users'::\"regclass\", 23::\"regtype\"",
        "7|1|3|t|1.50|users|integer",
    );
    try session.expect(
        "SELECT pg_typeof('2024-01-02'::\"timestamptz\"), " ++
            "pg_typeof('2024-01-02'::\"timestamp\"), pg_typeof('1'::\"float8\"), " ++
            "pg_typeof('{1}'::\"int8\"[])",
        "timestamp with time zone|timestamp without time zone|double precision|bigint[]",
    );
    try session.expectError(error.ParseError, "SELECT 1::\"integer\"");
    try session.expectError(error.ParseError, "SELECT 1::\"INT4\"");
    try session.expectError(error.ParseError, "SELECT 'x'::\"character varying\"");
}

test "the views of information_schema" {
    var session = try Session.init(&.{
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, twice INTEGER GENERATED " ++
            "ALWAYS AS (id * 2) STORED)",
        "CREATE VIEW plain AS SELECT id, name AS title, twice FROM users WHERE id > 0",
        "CREATE VIEW computed AS SELECT id + 1 AS more, upper(name) AS name FROM users",
        "CREATE VIEW counted AS SELECT count(*) AS n FROM users",
        "CREATE VIEW numbered AS SELECT id, row_number() OVER (ORDER BY id) AS n FROM users",
        "CREATE VIEW joined AS SELECT a.id FROM users a JOIN users b ON a.id = b.id",
        "CREATE VIEW checked AS SELECT id FROM users WHERE id > 5 WITH CHECK OPTION",
        "CREATE TRIGGER noted AFTER INSERT ON users FOR EACH ROW AS 'SELECT 1'",
        "CREATE TRIGGER changed BEFORE UPDATE ON users FOR EACH ROW AS 'SELECT 1'",
    });
    defer session.deinit();
    try session.expect(
        "SELECT table_name, is_updatable, is_insertable_into, check_option FROM " ++
            "information_schema.views WHERE table_schema = 'public' ORDER BY table_name",
        "checked|YES|YES|CASCADED;computed|NO|NO|NONE;counted|NO|NO|NONE;" ++
            "joined|NO|NO|NONE;numbered|NO|NO|NONE;plain|YES|YES|NONE",
    );
    try session.expect(
        "SELECT table_name, is_insertable_into FROM information_schema.tables WHERE " ++
            "table_schema = 'public' ORDER BY table_name",
        "checked|YES;computed|NO;counted|NO;joined|NO;numbered|NO;plain|YES;users|YES",
    );
    try session.expect(
        "SELECT table_name, column_name, is_updatable FROM information_schema.columns " ++
            "WHERE table_schema = 'public' AND table_name IN ('plain', 'computed', " ++
            "'numbered') ORDER BY table_name, ordinal_position",
        "computed|more|NO;computed|name|NO;numbered|id|NO;numbered|n|NO;plain|id|YES;" ++
            "plain|title|YES;plain|twice|YES",
    );
    try session.expect(
        "SELECT relname, pg_relation_is_updatable(oid, false) FROM pg_class WHERE " ++
            "relkind IN ('r', 'v', 'i') AND relnamespace = 'public'::regnamespace ORDER BY " ++
            "relname",
        "checked|28;computed|16;counted|0;joined|0;numbered|0;plain|28;users|28;users_pkey|0",
    );
    try session.expect(
        "SELECT pg_column_is_updatable('plain'::regclass, (1)::smallint, false), " ++
            "pg_column_is_updatable('plain'::regclass, (9)::smallint, false), " ++
            "pg_column_is_updatable('users'::regclass, (1)::smallint, false), " ++
            "pg_column_is_updatable('users'::regclass, (-1)::smallint, false)",
        "t|f|t|f",
    );
    try session.expect(
        "SELECT trigger_name, event_manipulation, event_object_table, action_order, " ++
            "action_orientation, action_timing FROM information_schema.triggers ORDER BY " ++
            "trigger_name",
        "changed|UPDATE|users|1|ROW|BEFORE;noted|INSERT|users|1|ROW|AFTER",
    );
    try session.expect(
        "SELECT t.table_name, count(*) FROM information_schema.tables t JOIN " ++
            "information_schema.columns c USING (table_schema, table_name) WHERE " ++
            "table_schema = 'public' GROUP BY t.table_name ORDER BY t.table_name",
        "checked|1;computed|2;counted|1;joined|1;numbered|2;plain|3;users|3",
    );
    try session.expect(
        "SELECT count(*) > 100 FROM information_schema.columns WHERE table_schema = 'pg_catalog'",
        "t",
    );
    try session.expect(
        "SELECT table_schema, table_name, table_type FROM information_schema.tables " ++
            "WHERE table_name = 'tables'",
        "information_schema|tables|VIEW",
    );
    try session.expect(
        "SELECT relname, relkind FROM pg_class WHERE oid = " ++
            "'information_schema.columns'::regclass",
        "columns|v",
    );
    try session.expect(
        "SELECT pg_table_is_visible('information_schema.columns'::regclass), " ++
            "pg_table_is_visible('users'::regclass)",
        "f|t",
    );
    try session.expectError(error.ParseError, "SELECT * FROM information_schema.nothere");
    try session.expectError(error.AnalysisError, "SELECT * FROM tables");
    try session.expectError(error.ParseError, "DROP VIEW information_schema.tables");
    try session.expectError(
        error.ParseError,
        "INSERT INTO information_schema.tables (table_name) VALUES ('a')",
    );
    try session.expectError(error.ViewNotUpdatable, "DELETE FROM counted");
    try session.expectError(error.ViewNotUpdatable, "DELETE FROM numbered");
}

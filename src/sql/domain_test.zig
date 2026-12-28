//! Domains in statements, checked against the answers of PostgreSQL 16.

const std = @import("std");

const Session = @import("answer_test.zig").Session;
const Value = @import("executor.zig").Value;

const domains = [_][]const u8{
    "CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy')",
    "CREATE DOMAIN posint AS INTEGER CHECK (VALUE > 0)",
    "CREATE DOMAIN small AS posint DEFAULT 7 CONSTRAINT below CHECK (VALUE < 100)",
    "CREATE DOMAIN email AS TEXT NOT NULL CHECK (VALUE LIKE '%@%') CHECK (length(value) < 9)",
    "CREATE DOMAIN good AS mood CHECK (VALUE > 'sad')",
    "CREATE DOMAIN price NUMERIC(8, 2) DEFAULT 1.5",
    "CREATE DOMAIN tags AS VARCHAR(3)[] CHECK (cardinality(VALUE) < 3)",
};

test "a CAST to a domain checks the value" {
    var session = try Session.init(&domains);
    defer session.deinit();
    try session.expect(
        "SELECT 5::posint, '7'::small + 1, 'a@b'::email, CAST(NULL AS posint), 'ok'::good, " ++
            "12.345::price, '{a,b}'::tags, 5.4::posint, 'happy'::mood::good",
        "5|8|a@b|NULL|ok|12.35|{a,b}|5|happy",
    );
    try session.expect(
        "SELECT pg_typeof(5::small), pg_typeof(5::small + 1), pg_typeof(coalesce(5::small, 6)), " ++
            "pg_typeof(coalesce(5::small, 6::small)), pg_typeof('ok'::good), pg_typeof('{}'::tags)",
        "small|integer|integer|small|good|tags",
    );
    for ([_]struct { []const u8, []const u8 }{
        .{ "SELECT 0::posint", "value for domain posint violates check constraint " ++
            "\"posint_check\"" },
        .{ "SELECT 100::small", "value for domain small violates check constraint \"below\"" },
        .{ "SELECT (-1)::small", "value for domain small violates check constraint " ++
            "\"posint_check\"" },
        .{ "SELECT 'ab'::email", "value for domain email violates check constraint " ++
            "\"email_check\"" },
        .{ "SELECT 'a@bcdefghi'::email", "value for domain email violates check constraint " ++
            "\"email_check1\"" },
        .{ "SELECT 'sad'::good", "value for domain good violates check constraint " ++
            "\"good_check\"" },
    }) |case| {
        const sql, const message = case;
        const failure = try session.failureOf(sql);
        try std.testing.expectEqualStrings(message, failure.message);
        try std.testing.expectEqualStrings("23514", failure.sqlstate);
    }
    for ([_][]const u8{
        "SELECT (SELECT (1 - n)::posint) FROM generate_series(1, 2) n",
        "SELECT ARRAY(SELECT (1 - n)::posint) FROM generate_series(1, 2) n",
        "SELECT * FROM generate_series(1, 2) n, unnest(ARRAY[(1 - n)::posint]) m",
    }) |sql| try session.expectError(error.CheckConstraintViolation, sql);
    const failure = try session.failureOf("SELECT NULL::email");
    try std.testing.expectEqualStrings("domain email does not allow null values", failure.message);
    try std.testing.expectEqualStrings("23502", failure.sqlstate);
    try session.expectError(error.InvalidValue, "SELECT 'x'::posint");
    try session.expectBound("SELECT $1::small", &.{.{ .integer = 5 }}, "5");
}

test "a column of a domain takes only its values" {
    var session = try Session.init(&(domains ++ [_][]const u8{
        "CREATE TABLE t (id posint PRIMARY KEY, s small, e email, m good, p price, g tags)",
        "INSERT INTO t VALUES (1, 5, 'a@b', 'ok', 3.456, '{x}')",
        "INSERT INTO t (id, e) VALUES (2, 'c@d')",
    }));
    defer session.deinit();
    const all = "1|5|a@b|ok|3.46|{x};2|7|c@d|NULL|1.50|NULL";
    try session.expect("SELECT * FROM t ORDER BY id", all);
    for ([_][]const u8{
        "INSERT INTO t VALUES (0, 5, 'a@b')",
        "INSERT INTO t VALUES (3, 100, 'a@b')",
        "INSERT INTO t VALUES (3, 5, 'ab')",
        "INSERT INTO t VALUES (3, 5, 'a@b', 'sad')",
        "INSERT INTO t VALUES (3, 5, 'a@b', 'ok', 1, '{a,b,c}')",
        "INSERT INTO t SELECT id - 1, s, e FROM t",
        "UPDATE t SET s = s * 20",
        "INSERT INTO t (id, e) VALUES (1, 'z@z') ON CONFLICT (id) DO UPDATE SET s = 1000",
        "MERGE INTO t USING (SELECT 1 AS k) x ON t.id = x.k WHEN MATCHED THEN UPDATE SET s = -1",
    }) |sql| try session.expectError(error.CheckConstraintViolation, sql);
    try session.expectError(error.ConstraintViolation, "INSERT INTO t (id) VALUES (3)");
    try session.expectError(error.ConstraintViolation, "UPDATE t SET e = NULL");
    try session.expect("SELECT * FROM t ORDER BY id", all);

    try session.run("UPDATE t SET s = DEFAULT, p = DEFAULT WHERE id = 1");
    try session.expect("SELECT s, p FROM t WHERE id = 1 AND s = 7 AND e = 'a@b'", "7|1.50");
    try session.expect("SELECT max(s), sum(id), count(m) FROM t WHERE m > 'sad'", "7|1|1");
    const place = "INSERT INTO t (id, e) VALUES ($1, $2) RETURNING id, e";
    try session.expectBound(place, &.{ .{ .integer = 9 }, .{ .text = "x@y" } }, "9|x@y");
    try session.expect(
        "INSERT INTO t (id, e) VALUES (10, '@') RETURNING id, pg_typeof(id), e",
        "10|posint|@",
    );
}

test "tables change with columns of a domain" {
    var session = try Session.init(&(domains ++ [_][]const u8{
        "CREATE TABLE t (id INTEGER, n INTEGER DEFAULT 5)",
        "INSERT INTO t VALUES (1), (2)",
        "ALTER TABLE t ADD COLUMN s small",
    }));
    defer session.deinit();
    try session.expect("SELECT * FROM t ORDER BY id", "1|5|7;2|5|7");
    try session.expectError(
        error.ConstraintViolation,
        "ALTER TABLE t ADD COLUMN e email",
    );
    try session.expectError(
        error.CheckConstraintViolation,
        "ALTER TABLE t ADD COLUMN x posint DEFAULT -1",
    );
    try session.run("ALTER TABLE t ALTER COLUMN n TYPE posint");
    try session.expectError(error.CheckConstraintViolation, "UPDATE t SET n = -5");
    try session.run("ALTER TABLE t ALTER COLUMN n TYPE INTEGER");
    try session.run("UPDATE t SET n = -5 WHERE id = 1");
    try session.expectError(
        error.CheckConstraintViolation,
        "ALTER TABLE t ALTER COLUMN n TYPE posint",
    );

    try session.run("CREATE TABLE made AS SELECT s, s + 1 AS more FROM t");
    try session.expect("SELECT DISTINCT pg_typeof(s), pg_typeof(more) FROM made", "small|integer");
    try session.expectError(error.CheckConstraintViolation, "INSERT INTO made VALUES (-1, 1)");
    try session.run("CREATE TABLE same (LIKE made)");
    try session.expectError(error.CheckConstraintViolation, "INSERT INTO same VALUES (-1, 1)");
    try session.run("CREATE VIEW v AS SELECT s, 5::posint AS five FROM t");
    try session.expect("SELECT DISTINCT s, pg_typeof(s), pg_typeof(five) FROM v", "7|small|posint");
}

test "ALTER DOMAIN looks at the columns" {
    var session = try Session.init(&(domains ++ [_][]const u8{
        "CREATE TABLE t (id posint, s small)",
        "INSERT INTO t VALUES (1, NULL), (5, 6)",
    }));
    defer session.deinit();
    const failure = try session.failureOf("ALTER DOMAIN posint ADD CHECK (VALUE < 5)");
    try std.testing.expectEqualStrings(
        "column \"id\" of table \"t\" contains values that violate the new constraint",
        failure.message,
    );
    try session.run("ALTER DOMAIN posint ADD CHECK (VALUE < 6) NOT VALID");
    try session.expectError(error.CheckConstraintViolation, "SELECT 6::small");
    try session.expectError(
        error.CheckConstraintViolation,
        "ALTER DOMAIN posint VALIDATE CONSTRAINT posint_check1",
    );
    try session.run("UPDATE t SET s = 5 WHERE id = 5");
    try session.run("ALTER DOMAIN posint VALIDATE CONSTRAINT posint_check1");
    try session.run("ALTER DOMAIN posint RENAME CONSTRAINT posint_check1 TO \"below six\"");
    try session.run("ALTER DOMAIN posint DROP CONSTRAINT \"below six\"");
    try session.expect("SELECT 6::small", "6");

    try session.expectError(error.ConstraintViolation, "ALTER DOMAIN small SET NOT NULL");
    try session.run("UPDATE t SET s = 1 WHERE s IS NULL");
    try session.run("ALTER DOMAIN small SET NOT NULL");
    try session.expectError(error.ConstraintViolation, "UPDATE t SET s = NULL");
    try session.run("ALTER DOMAIN small DROP NOT NULL");
    try session.run("ALTER DOMAIN small DROP DEFAULT");
    try session.run("INSERT INTO t (id) VALUES (8)");
    try session.run("ALTER DOMAIN small SET DEFAULT 3");
    try session.run("INSERT INTO t (id) VALUES (9)");
    try session.expect("SELECT id, s FROM t WHERE id > 5 ORDER BY id", "8|NULL;9|3");
    try session.expectError(
        error.AnalysisError,
        "ALTER DOMAIN small ADD CONSTRAINT below CHECK (VALUE < 5)",
    );
    try session.expectError(error.AnalysisError, "ALTER DOMAIN small DROP CONSTRAINT nothing");
    try session.run("ALTER DOMAIN small DROP CONSTRAINT IF EXISTS nothing");
    try session.expectError(error.AnalysisError, "ALTER DOMAIN mood SET NOT NULL");
}

test "domains and types get other names and go" {
    var session = try Session.init(&(domains ++ [_][]const u8{
        "CREATE TABLE t (id posint, s small DEFAULT 5::small, m good DEFAULT 'ok', n INTEGER)",
        "INSERT INTO t VALUES (1)",
        "CREATE VIEW v AS SELECT '5'::small AS five",
    }));
    defer session.deinit();
    try session.run("ALTER DOMAIN posint RENAME TO \"Positive\"");
    try session.run("ALTER DOMAIN small RENAME TO tiny");
    try session.run("ALTER TYPE mood RENAME TO feeling");
    try session.run("ALTER TYPE feeling RENAME VALUE 'sad' TO 'blue'");
    try session.run("INSERT INTO t (id) VALUES (2)");
    try session.expect(
        "SELECT t.*, pg_typeof(id), pg_typeof(s), pg_typeof(m), five FROM t, v WHERE id = 2",
        "2|5|ok|NULL|\"Positive\"|tiny|good|5",
    );
    try session.expectError(error.CheckConstraintViolation, "SELECT 'blue'::good");
    try session.expectError(error.CheckConstraintViolation, "SELECT (-1)::tiny");
    try session.expect(
        "SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'good_check'",
        "CHECK ((VALUE > 'blue'))",
    );

    try session.expectError(error.AnalysisError, "DROP DOMAIN feeling");
    try session.expectError(error.DependentObjects, "DROP TYPE feeling");
    const failure = try session.failureOf("DROP DOMAIN \"Positive\"");
    try std.testing.expectEqualStrings(
        "type tiny depends on type Positive\ncolumn s of table t depends on type tiny\n" ++
            "default value for column s of table t depends on type tiny\n" ++
            "view v depends on type tiny\ncolumn id of table t depends on type Positive",
        failure.detail,
    );
    try session.run("DROP DOMAIN \"Positive\" CASCADE");
    try session.expect("SELECT * FROM t", "ok|NULL;ok|NULL");
    const missing = try session.failureOf("SELECT * FROM v");
    try std.testing.expectEqualStrings("42P01", missing.sqlstate);
    try session.run("DROP TYPE feeling, price CASCADE");
    try session.expect("SELECT typname FROM pg_type WHERE typtype = 'd' ORDER BY 1", "email;tags");
    try session.run("DROP DOMAIN IF EXISTS price, email");
}

test "what is no domain" {
    var session = try Session.init(&domains);
    defer session.deinit();
    for ([_]struct { []const u8, []const u8 }{
        .{ "42710", "CREATE DOMAIN posint AS TEXT" },
        .{ "42710", "CREATE DOMAIN mood AS TEXT" },
        .{ "42704", "CREATE DOMAIN d AS nosuch" },
        .{ "42704", "CREATE DOMAIN d AS SERIAL" },
        .{ "42601", "CREATE DOMAIN d AS INTEGER UNIQUE" },
        .{ "42601", "CREATE DOMAIN d AS INTEGER NULL NOT NULL" },
        .{ "42601", "CREATE DOMAIN d AS INTEGER DEFAULT 1 DEFAULT 2" },
        .{ "42703", "CREATE DOMAIN d AS INTEGER CHECK (other > 0)" },
        .{ "42804", "CREATE DOMAIN d AS INTEGER CHECK (VALUE + 1)" },
        .{ "0A000", "CREATE DOMAIN d AS INTEGER CHECK ((SELECT 1) = VALUE)" },
        .{ "22P02", "CREATE DOMAIN d AS INTEGER DEFAULT 'abc'" },
        .{ "42710", "CREATE DOMAIN d AS INTEGER CHECK (VALUE > 0) CONSTRAINT d_check " ++
            "CHECK (VALUE < 5)" },
        .{ "0A000", "CREATE DOMAIN d AS posint[]" },
        .{ "22023", "CREATE TABLE t (id posint GENERATED ALWAYS AS IDENTITY)" },
        .{ "42704", "ALTER DOMAIN nothing DROP DEFAULT" },
        .{ "42704", "DROP DOMAIN nothing" },
    }) |case| {
        const sqlstate, const sql = case;
        errdefer std.log.err("{s}", .{sql});
        const failure = try session.failureOf(sql);
        try std.testing.expectEqualStrings(sqlstate, failure.sqlstate);
    }
}

test "conditions that need another domain" {
    var session = try Session.init(&.{
        "CREATE DOMAIN a AS INTEGER CHECK (VALUE > 0)",
        "CREATE DOMAIN b AS INTEGER CHECK (VALUE::a < 5)",
    });
    defer session.deinit();
    try session.expect("SELECT 3::b", "3");
    const failure = try session.failureOf("SELECT (-3)::b");
    try std.testing.expectEqualStrings(
        "value for domain a violates check constraint \"a_check\"",
        failure.message,
    );
    // Without an end.
    try session.run("ALTER DOMAIN a ADD CHECK (VALUE::b < 9)");
    const endless = try session.failureOf("SELECT 3::a");
    try std.testing.expectEqualStrings("54001", endless.sqlstate);
}

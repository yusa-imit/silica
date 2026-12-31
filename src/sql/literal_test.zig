//! `value::type`, `DATE '2024-01-01'`, and the ways to write texts, numbers and names, checked
//! against the answers of PostgreSQL 16.

const std = @import("std");
const allocator = std.testing.allocator;
const ast = @import("ast.zig");

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;

test "a CAST can be written with two colons" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a TEXT, n NUMERIC, tags TEXT[])",
        "INSERT INTO t VALUES (1, '7', 2.50, '{x,y}'), (2, NULL, -1.5, NULL)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT id::text || '!', a::int + 1, n::numeric(5, 1), n::int FROM t ORDER BY id",
        "1!|8|2.5|3;2!|NULL|-1.5|-2",
    );
    try session.expect(
        "SELECT '1'::int + '2'::integer, 3::text || 'x', '2024-01-31'::date + 1, " ++
            "1.25::numeric(5,1)",
        "3|3x|2024-02-01|1.3",
    );
    try session.expect("SELECT id FROM t WHERE a::int = 7", "1");
    try session.expect("SELECT id FROM t WHERE id::text::int = 2", "2");
    try session.expect(
        "SELECT - 3::numeric(5,2), -'3'::int, 2 * '4'::int + 1, 10 - '4'::int::numeric",
        "-3.00|-3|9|6",
    );
    try session.expect("SELECT NOT 'f'::bool, 'yes'::boolean AND true", "t|t");
    try session.expect(
        "SELECT ('{\"a\": {\"b\": 5}}'::jsonb -> 'a' ->> 'b')::int + 1, '{\"a\": " ++
            "1}'::json ->> 'a'::text",
        "6|1",
    );
    try session.expect(
        "SELECT ('{3,4}'::int[])[2], '{a,b}'::text[] || 'c'::text, 3 = ANY('{1,3}'::int[])",
        "4|{a,b,c}|t",
    );
    try session.expect(
        "SELECT (1 + 2)::text, (SELECT max(id) FROM t)::text, count(*)::text FROM t",
        "3|2|2",
    );
    try session.expect(
        "SELECT 'abc'::varchar(2), 'x'::character varying, 1.5::double precision, '14:30'::time",
        "ab|x|1.5|14:30:00",
    );
    try session.expect(
        "SELECT '2024-03-15 14:30:45.678'::timestamp(1), '2024-03-15 " ++
            "14:30+09'::timestamp with time zone",
        "2024-03-15 14:30:45.7|2024-03-15 05:30:00+00",
    );
    try session.expect(
        "SELECT CASE WHEN id = 1 THEN 'one'::text ELSE id::text END FROM t ORDER BY 1",
        "2;one",
    );
    try session.expect(
        "SELECT tags::text, tags[1]::text FROM t ORDER BY id",
        "{x,y}|x;NULL|NULL",
    );
    try session.expect("SELECT NULL::int IS NULL, coalesce(NULL::text, 'z')", "t|z");
    try session.expect("SELECT id FROM t ORDER BY a::int NULLS FIRST", "2;1");
    try session.expect("SELECT a::int, count(*) FROM t GROUP BY a::int ORDER BY 1", "7|1;NULL|1");
    try session.expect("SELECT 'a'::text LIKE 'a', 5::int BETWEEN '1'::int AND 9", "t|t");
    try session.expect("SELECT ' 7 '::int, 'NaN'::float8, 't' :: bool", "7|NaN|t");
    try session.expectError(error.InvalidValue, "SELECT 'x'::int");
    try session.expectError(error.ParseError, "SELECT '1'::");
    try session.expectError(error.ParseError, "SELECT '1'::nope");
    try session.expectError(error.ParseError, "SELECT 1:2");
    try session.expectError(error.TypeError, "SELECT -'x'::text");
}

test "a type before a text is a CAST of it" {
    var session = try Session.init(&.{
        "CREATE TABLE date_log (date DATE, time TIME, interval INTERVAL, text TEXT)",
        "INSERT INTO date_log VALUES (DATE '2024-01-31', TIME '10:30', INTERVAL '1 month', 'x')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT DATE '2024-01-31' + INTERVAL '1 month', DATE '2024-03-01' - DATE '2024-02-01'",
        "2024-02-29 00:00:00|29",
    );
    try session.expect(
        "SELECT date + interval, date, text FROM date_log WHERE date = DATE '2024-01-31' " ++
            "AND time > TIME '10:00'",
        "2024-02-29 00:00:00|2024-01-31|x",
    );
    try session.expect(
        "SELECT TIMESTAMP '2024-01-01 00:00' + INTERVAL '36 hours', TIMESTAMP(1) " ++
            "'2024-01-01 00:00:00.26'",
        "2024-01-02 12:00:00|2024-01-01 00:00:00.3",
    );
    try session.expect(
        "SELECT TIMESTAMPTZ '2024-01-01 09:00+09', TIMESTAMP WITH TIME ZONE '2024-01-01 " ++
            "09:00+09'",
        "2024-01-01 00:00:00+00|2024-01-01 00:00:00+00",
    );
    try session.expect(
        "SELECT TIMESTAMP WITHOUT TIME ZONE '2024-01-01 09:00', TIMESTAMP (0) WITH TIME " ++
            "ZONE '2024-01-01 09:00:00.7Z'",
        "2024-01-01 09:00:00|2024-01-01 09:00:01+00",
    );
    try session.expect(
        "SELECT INTERVAL '1' YEAR, INTERVAL '-2' MONTH, INTERVAL '3' DAY, INTERVAL '36' HOUR",
        "1 year|-2 mons|3 days|36:00:00",
    );
    try session.expect(
        "SELECT INTERVAL '90' MINUTE, INTERVAL '1.5' SECOND, INTERVAL ' +1 ' day",
        "01:30:00|00:00:01.5|1 day",
    );
    try session.expect(
        "SELECT INTERVAL '1 day' * 2, INTERVAL '1 day' = INTERVAL '24 hours'",
        "2 days|t",
    );
    try session.expect(
        "SELECT extract(epoch FROM INTERVAL '1 hour'), extract(month FROM DATE '2024-05-01')",
        "3600.000000|5",
    );
    try session.expect(
        "SELECT date_trunc('month', TIMESTAMP '2024-05-17 10:00')",
        "2024-05-01 00:00:00",
    );
    try session.expect(
        "SELECT NUMERIC '1.50' + 1, NUMERIC(5,1) '1.25', INT '5' + 1, FLOAT8 '1.5', " ++
            "DOUBLE PRECISION '2.5'",
        "2.50|1.3|6|1.5|2.5",
    );
    try session.expect(
        "SELECT BOOLEAN 'yes', TEXT 'a' || 'b', JSONB '{\"b\":1, \"a\":2}', VARCHAR(2) 'abc'",
        "t|ab|{\"a\": 2, \"b\": 1}|ab",
    );
    try session.expect(
        "SELECT UUID 'A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11'",
        "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11",
    );
    try session.expect("SELECT now() - INTERVAL '1 day' < now()", "t");
    try session.expect(
        "SELECT date('2024-01-31 10:00'), DATE '2024-01-31'::text, text(1) || int4('2')",
        "2024-01-31|2024-01-31|12",
    );
    try session.expect(
        "SELECT date(at::timestamp), count(*) FROM (VALUES ('2024-01-01 10:00'), " ++
            "('2024-01-01 11:00')) v (at) GROUP BY date(at::timestamp)",
        "2024-01-01|2",
    );
    try session.expect(
        "SELECT DATE '2024-01-31' AS date, INTERVAL '1' DAY AS day",
        "2024-01-31|1 day",
    );
    try session.expectError(error.ValueOutOfRange, "SELECT DATE '2024-02-30'");
    try session.expectError(error.ParseError, "SELECT DATE 5");
    try session.expectError(error.ParseError, "SELECT ARRAY '{1}'");
}

test "the texts with escapes and dollars" {
    var session = try Session.init(&.{});
    defer session.deinit();
    try session.expect(
        "SELECT replace(E'a\\nb', chr(10), '/'), E'tab\\there', E'it\\'s', E'it''s', " ++
            "E'back\\\\slash', e'\\q'",
        "a/b|tab\x09here|it's|it's|back\\slash|q",
    );
    try session.expect(
        "SELECT length(E'\\b\\f\\r'), E'\\101\\x42\\u0043\\U00000044', " ++
            "E'\\uD83D\\uDE00', E'\\xEA\\xB0\\x80'",
        "3|ABCD|😀|가",
    );
    try session.expect("SELECT E'\\x4', E'\\1z', E'', 'a\\nb'", "\x04|\x01z||a\\nb");
    try session.expect(
        "SELECT $$it's$$, $a$one $$ two$a$, $$$$, $_1$x$_1$",
        "it's|one $$ two||x",
    );
    try session.expect("SELECT $q$a,b$q$ || 'c'", "a,bc");
    try session.expectError(error.ParseError, "SELECT E'\\u12'");
    try session.expectError(error.ParseError, "SELECT E'\\uD83D'");
    try session.expectError(error.ParseError, "SELECT E'\\xFF'");
    try session.expectError(error.ParseError, "SELECT E'\\0'");
}

test "the numbers with gaps, and what is no number" {
    var session = try Session.init(&.{});
    defer session.deinit();
    try session.expect(
        "SELECT 1_000, 1_0.2_5, 1e1_0, 0xFF_FF, 1_000::int + 1",
        "1000|10.25|10000000000|65535|1001",
    );
    try session.expect("SELECT 1.e2, .5, 5., 1.5e-2", "100|0.5|5|0.015");
    try session.expectError(error.ParseError, "SELECT 1a");
    try session.expectError(error.ParseError, "SELECT 1_");
    try session.expectError(error.ParseError, "SELECT 1__0");
    try session.expectError(error.ParseError, "SELECT 1_000abc");
    try session.expectError(error.ParseError, "SELECT 0x");
    try session.expectError(error.ParseError, "SELECT 1.5x");
    try session.expectError(error.ParseError, "SELECT 12select");
    try session.expectError(error.ParseError, "SELECT 1._5");
}

test "names that are not ASCII" {
    var session = try Session.init(&.{
        "CREATE TABLE 사용자 (번호 INTEGER PRIMARY KEY, 이름 TEXT, prix_été REAL, " ++
            "a$b INTEGER)",
        "INSERT INTO 사용자 (번호, 이름, prix_été, a$b) VALUES (1, '유사', 1.5, 7)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT 이름, u.prix_été, a$b FROM 사용자 u WHERE 번호 = 1",
        "유사|1.5|7",
    );
    try session.expect("SELECT \"이름\" AS 별명 FROM \"사용자\"", "유사");
    try session.run("ALTER TABLE 사용자 RENAME COLUMN 이름 TO 성명");
    try session.expect("SELECT 성명 FROM 사용자", "유사");
}

test "the ways to write a cast are one expression" {
    var session = try Session.init(&.{
        "CREATE TABLE t (at TIMESTAMP)",
        "INSERT INTO t VALUES ('2024-01-01 10:00'), ('2024-01-01 11:00'), ('2024-01-02 09:00')",
    });
    defer session.deinit();
    const days = "2024-01-01|2;2024-01-02|1";
    for ([_][]const u8{ "DATE(at)", "at::date", "(at)::DATE", "CAST(at AS date)" }) |written| {
        var buffer: [128]u8 = undefined;
        const format = "SELECT date(at), count(*) FROM t GROUP BY {s} ORDER BY at::date";
        try session.expect(try std.fmt.bufPrint(&buffer, format, .{written}), days);
    }
}

test "a text without an end is a mistake" {
    var session = try Session.init(&.{});
    defer session.deinit();
    for ([_][2][]const u8{
        .{ "SELECT E'abc\\'", "unterminated quoted string at or near \"E'abc\\'\"" },
        .{ "SELECT $$abc", "unterminated dollar-quoted string at or near \"$$abc\"" },
        .{ "SELECT $a$abc$b$", "unterminated dollar-quoted string at or near \"$a$abc$b$\"" },
    }) |case| {
        const sql, const message = case;
        const failure = try session.failureOf(sql);
        try std.testing.expectEqualStrings(message, failure.message);
    }
}

test "the names of results without an alias" {
    var session = try Session.init(&.{"CREATE TABLE t (id INTEGER, a TEXT, tags TEXT[])"});
    defer session.deinit();
    const cases = [_][2][]const u8{
        .{ "id::text, count(*)::integer, count(*) + 1, '1'::integer", "id count ?column? int4" },
        .{ "'x'::varchar(3), (a), (a)::numeric, tags[1]::date", "varchar a a tags" },
        .{ "CASE WHEN true THEN 1 END, CASE WHEN true THEN 1 ELSE id END", "case id" },
        .{ "(CASE WHEN true THEN 1 END)::text, ARRAY[1]::text[], '{1}'::int[]", "text array int4" },
        .{ "ROW(1, 2), EXISTS (SELECT 1), NOT EXISTS (SELECT 1)", "row exists ?column?" },
        .{ "(SELECT 1), (SELECT 1 AS one)::text, (SELECT max(id) FROM t)", "?column? one max" },
        .{ "(SELECT 1::bool), coalesce(a, 'x'), DATE '2024-01-01'", "bool coalesce date" },
        .{ "INTERVAL '1 day', 1.5::real, 1.5::decimal", "interval float4 numeric" },
        .{ "-id, true, now()::date, (sum(id) OVER ())::text", "?column? ?column? now sum" },
        .{ "percentile_cont(0.5) WITHIN GROUP (ORDER BY id)", "percentile_cont" },
    };
    for (cases) |case| {
        const expressions, const names = case;
        errdefer std.log.err("{s}", .{expressions});
        var arena: ast.AstArena = .init(allocator);
        defer arena.deinit();
        const is_grouped = std.mem.find(u8, expressions, "count") != null;
        const sql = try std.fmt.allocPrint(arena.allocator(), "SELECT {s} FROM t{s}", .{
            expressions,
            if (is_grouped) " GROUP BY id" else "",
        });
        const description = try session.db.describe(&arena, sql, &.{});
        var found: std.Io.Writer.Allocating = .init(arena.allocator());
        for (description.columns.?, 0..) |column, i| {
            if (i > 0) try found.writer.writeByte(' ');
            try found.writer.writeAll(column.name);
        }
        try std.testing.expectEqualStrings(names, found.written());
    }
}

test "ORDER BY takes the name of a result before the one of a column" {
    var session = try Session.init(&.{
        "CREATE TABLE t (price NUMERIC)",
        "INSERT INTO t VALUES (19.99), (5), (100)",
    });
    defer session.deinit();
    try session.expect("SELECT price::text FROM t ORDER BY price", "100;19.99;5");
    try session.expect("SELECT price::text FROM t ORDER BY t.price", "5;19.99;100");
    try session.expect("SELECT price::text AS p FROM t ORDER BY price", "5;19.99;100");
}

test "a CAST in a rule of a table stays when a column gets another name" {
    var session = try Session.init(&.{
        "CREATE TABLE t (text TEXT, date TEXT DEFAULT '2024'::text, day DATE, " ++
            "CHECK (text::date >= DATE '2024-01-01'), CHECK (CAST(text AS date) > day))",
        "ALTER TABLE t RENAME COLUMN date TO written",
        "ALTER TABLE t RENAME COLUMN text TO content",
        "INSERT INTO t VALUES ('2024-05-01', 'x', '2024-04-30')",
    });
    defer session.deinit();
    try session.expect("SELECT content, written FROM t", "2024-05-01|x");
    try session.expectError(
        error.CheckConstraintViolation,
        "INSERT INTO t VALUES ('2023-05-01', 'x', '2022-04-30')",
    );
}

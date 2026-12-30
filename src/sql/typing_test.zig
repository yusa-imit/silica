//! The types that a statement has before it runs, see `typing.zig`. The tests of answers check them
//! too, for all of their statements.

const std = @import("std");
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Session = @import("answer_test.zig").Session;
const allocator = std.testing.allocator;
const ColumnType = @FieldType(cast.Target, "column_type");

/// A type, the type of its elements if it is an array, and expressions that have it. A literal in
/// quotes has no type of its own.
const expressions = [_]struct { ColumnType, ColumnType, []const []const u8 }{
    .{ .integer, .untyped, &.{
        "abs(-1)",
        "array_length(a, 1)",
        "array_lower(a, 1)",
        "array_ndims(a)",
        "array_position(a, 2)",
        "array_upper(a, 1)",
        "ascii('a')",
        "cardinality(a)",
        "char_length('abc')",
        "coalesce(NULL, 1)",
        "greatest(1, 2)",
        "json_array_length('[1]')",
        "least(1, 2)",
        "length('abc')",
        "length(b)",
        "mod(5, 3)",
        "nullif(1, 2)",
        "num_nonnulls(1, NULL)",
        "num_nulls(1, NULL)",
        "octet_length('abc')",
        "pg_database_size('main')",
        "regexp_count('aa', 'a')",
        "regexp_instr('aa', 'a')",
        "strpos('ab', 'b')",
        "txid_current()",
        "width_bucket(5, 0, 10, 5)",
        "1 + 1",
        "1 / 2",
        "5 % 3",
        "d - d",
        "-1",
        "~5",
        "5 & 3",
        "1 << 2",
        "a[1]",
        "CAST('1' AS INTEGER)",
        "(SELECT max(id) FROM t)",
        "t.id",
        "sum(id)",
        "count(*)",
        "count(id)",
        "count(DISTINCT id)",
        "bit_and(id)",
        "bit_or(id)",
        "bit_xor(id)",
        "any_value(id)",
        "id # 1",
        "@ id",
        "regr_count(r, r)",
        "percentile_disc(0.5) WITHIN GROUP (ORDER BY id)",
        "row_number() OVER (ORDER BY id)",
        "rank() OVER (ORDER BY id)",
        "dense_rank() OVER (ORDER BY id)",
        "ntile(2) OVER (ORDER BY id)",
        "nth_value(id, 1) OVER (ORDER BY id)",
        "sum(id) OVER (ORDER BY id)",
        "count(*) OVER ()",
    } },
    .{ .array, .integer, &.{
        "a || 4",
        "4 || a",
        "a || a",
        "array_append(a, 4)",
        "array_cat(a, a)",
        "array_fill(7, ARRAY[3])",
        "array_positions(a, 2)",
        "array_prepend(0, a)",
        "array_remove(a, 2)",
        "array_replace(a, 2, 5)",
        "ARRAY[1, 2]",
        "array_agg(id)",
    } },
    .{ .real, .untyped, &.{
        "abs(r)",
        "acos(0.5)",
        "asin(0.5)",
        "atan(0.5)",
        "atan2(1, 2)",
        "ceil(r)",
        "ceil(3)",
        "cos(1)",
        "cot(1)",
        "date_part('year', ts)",
        "date_part('month', d)",
        "degrees(1)",
        "exp(1)",
        "floor(r)",
        "greatest(1, r)",
        "ln(1)",
        "log(10)",
        "pi()",
        "pow(2, 3)",
        "power(2, 3)",
        "radians(1)",
        "random()",
        "round(r)",
        "round(3)",
        "sign(-2)",
        "sign(r)",
        "sin(1)",
        "sqrt(4)",
        "tan(1)",
        "trunc(r)",
        "trunc(3)",
        "ts_rank(to_tsvector('a'), to_tsquery('a'))",
        "1 + r",
        "r / 1.5",
        "r + n",
        "-r",
        "CASE WHEN true THEN 1 ELSE r END",
        "sum(r)",
        "avg(r)",
        "sqrt(r)",
        "log(2, r)",
        "power(n, r)",
        "stddev(r)",
        "variance(r)",
        "var_pop(r)",
        "corr(r, r)",
        "covar_pop(r, r)",
        "percentile_cont(0.5) WITHIN GROUP (ORDER BY id)",
        "percent_rank() OVER (ORDER BY id)",
        "cume_dist() OVER (ORDER BY id)",
        "avg(r) OVER (ORDER BY id)",
    } },
    .{ .numeric, .untyped, &.{
        "to_number('12', '99')",
        "log(2, 8)",
        "1e300",
        "sqrt(n)",
        "exp(n)",
        "ln(n)",
        "log(n)",
        "power(n, 2)",
        "2 ^ n",
        "stddev(id)",
        "variance(n)",
        "extract(YEAR FROM ts)",
        "abs(n)",
        "ceil(n)",
        "floor(n)",
        "greatest(1, 2.5)",
        "mod(n, 2)",
        "mod(5, 2.5)",
        "round(5, 2)",
        "trunc(2.55, 1)",
        "1 + 1.5",
        "n + 1",
        "n / 3",
        "1.5",
        "avg(n)",
        "avg(id)",
        "avg(id) OVER (ORDER BY id)",
        "CASE WHEN true THEN 1 ELSE 2.5 END",
        "round(n)",
        "round(n, 1)",
        "sign(n)",
        "n + 1",
        "n * 2",
        "n / 3",
        "-n",
        "12345678901234567890",
        "sum(n)",
        "first_value(n) OVER (ORDER BY id)",
    } },
    .{ .text, .untyped, &.{
        "name || 1",
        "1 || 'a'",
        "name || b",
        "array_dims(a)",
        "array_to_string(a, ',')",
        "chr(65)",
        "concat('a', 1)",
        "concat_ws(',', 'a', 'b')",
        "current_database()",
        "current_schema()",
        "current_user",
        "encode(b, 'hex')",
        "format('%s', 'a')",
        "initcap('ab')",
        "json_extract_path_text('{\"a\":1}', 'a')",
        "json_pretty('{\"a\":1}')",
        "json_typeof('1')",
        "json_value('{\"a\":1}', '$.a')",
        "jsonb_typeof('1')",
        "left('abc', 1)",
        "lower('A')",
        "lpad('a', 3)",
        "ltrim(' a')",
        "md5('a')",
        "overlay('abc', 'x', 2)",
        "quote_ident('a')",
        "quote_literal('a')",
        "regexp_replace('ab', 'a', 'x')",
        "regexp_substr('ab', 'a')",
        "repeat('a', 2)",
        "replace('ab', 'a', 'x')",
        "reverse('ab')",
        "right('ab', 1)",
        "rpad('a', 2)",
        "rtrim('a ')",
        "split_part('a,b', ',', 1)",
        "substr('abc', 1, 2)",
        "substring('abc', 1, 2)",
        "to_char(ts, 'YYYY')",
        "to_hex(255)",
        "translate('ab', 'a', 'x')",
        "trim(' a ')",
        "ts_headline('a b', to_tsquery('a'))",
        "typeof(1)",
        "upper('a')",
        "version()",
        "'a' || 'b'",
        "j ->> 'a'",
        "CAST(1 AS TEXT)",
        "max(name)",
        "string_agg(name, ',')",
        "mode() WITHIN GROUP (ORDER BY name)",
        "lead(name) OVER (ORDER BY id)",
    } },
    .{ .array, .text, &.{
        "regexp_match('ab', 'a')",
        "string_to_array('a,b', ',')",
        "array_agg(name)",
    } },
    .{ .boolean, .untyped, &.{
        "regexp_like('a', 'a')",
        "1 = 1",
        "NOT true",
        "j @> '{\"a\":1}'",
        "EXISTS (SELECT 1)",
        "1 IN (1, 2)",
        "1 = ANY (a)",
        "name LIKE 'a%'",
        "id BETWEEN 1 AND 2",
        "j IS JSON",
        "ok",
        "bool_and(ok)",
        "bool_or(ok)",
        "every(ok)",
    } },
    .{ .date, .untyped, &.{
        "current_date",
        "make_date(2024, 1, 2)",
        "to_date('2024-01-02', 'YYYY-MM-DD')",
        "d + 1",
        "d - 1",
        "CASE 1 WHEN 1 THEN d END",
        "min(d)",
        "percentile_disc(0.5) WITHIN GROUP (ORDER BY d)",
        "lag(d) OVER (ORDER BY id)",
    } },
    .{ .time, .untyped, &.{
        "current_time",
        "make_time(1, 2, 3)",
        "tm",
        "tm + iv",
        "tm - iv",
        "tm + '1 hour'",
    } },
    .{ .timestamptz, .untyped, &.{
        "current_timestamp",
        "current_timestamp(3)",
        "date_trunc('hour', tz)",
        "date_trunc('month', d)",
        "now()",
        "to_timestamp(0)",
        "coalesce(ts, tz)",
        "greatest(tz, d)",
        "max(tz)",
        "tz + iv",
        "iv + tz",
        "tz - tm",
        "CAST(ts AS TIMESTAMP WITH TIME ZONE)",
        "tz",
    } },
    .{ .timestamp, .untyped, &.{
        "date_trunc('hour', ts)",
        "localtimestamp",
        "make_timestamp(2024, 1, 2, 3, 4, 5)",
        "d + iv",
        "ts + iv",
        "ts - iv",
        "iv + ts",
        "d + tm",
        "d - iv",
        "ts + '1 day'",
        "(ts)",
        "last_value(ts) OVER (ORDER BY id)",
    } },
    .{ .interval, .untyped, &.{
        "date_trunc('hour', iv)",
        "age(ts, ts)",
        "iv + iv",
        "iv - iv",
        "ts - ts",
        "ts - d",
        "d - ts",
        "tz - tz",
        "tz - ts",
        "ts - tz",
        "d - tz",
        "ts - '2024-01-01'",
        "tm - tm",
        "iv * 2",
        "1.5 * iv",
        "iv / 2",
        "tm * 2",
        "avg(iv)",
        "iv",
        "sum(iv)",
    } },
    .{ .uuid, .untyped, &.{
        "gen_random_uuid()",
        "u",
    } },
    .{ .blob, .untyped, &.{
        "x'6162'",
        "b || b",
        "b || 'a'",
        "b",
    } },
    .{ .json, .untyped, &.{
        "json_build_array(1, 2)",
        "json_build_object('a', 1)",
        "json_extract_path('{\"a\":1}', 'a')",
        "json_object('{a,1}')",
        "json_strip_nulls('{\"a\":null}')",
        "to_json(1)",
        "j -> 'a'",
        "j",
        "json_agg(id)",
        "json_object_agg(name, id)",
    } },
    .{ .jsonb, .untyped, &.{
        "jsonb_set('{\"a\":1}', '{a}', '2')",
        "json_set('{\"a\":1}', '{a}', '2')",
        "jsonb_agg(id)",
        "jsonb_object_agg(name, id)",
        "to_jsonb('a')",
    } },
    .{ .tsvector, .untyped, &.{
        "to_tsvector('a b')",
    } },
    .{ .tsquery, .untyped, &.{
        "to_tsquery('a')",
    } },
    .{ .untyped, .untyped, &.{
        "coalesce(NULL, 'x')",
        "NULL",
        "'a'",
    } },
    .{ .array, .untyped, &.{
        "ARRAY['a']",
    } },
    .{ .array, .numeric, &.{
        "a || 1.5",
    } },
};

test "an expression has the type that its values have" {
    var session = try Session.init(&.{
        \\CREATE TABLE t (
        \\    id INTEGER, r REAL, name TEXT, d DATE, tm TIME, ts TIMESTAMP, tz TIMESTAMPTZ,
        \\    iv INTERVAL,
        \\    n NUMERIC(10,2), u UUID, b BLOB, ok BOOLEAN, a INTEGER[], j JSON
        \\)
        ,
        \\INSERT INTO t VALUES (
        \\    1, 0.1, 'x', '2024-02-29', '13:14:15.5', '2024-02-29 13:14:15.123456',
        \\    '2024-02-29 13:14:15.123456+09', '1 mon 2 days 03:04:05', 12.5,
        \\    'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', x'6162', true, '{1,2,3}', '{"a":1}'
        \\)
    });
    defer session.deinit();
    for (expressions) |entry| {
        for (entry[2]) |expression| {
            errdefer std.log.err("{s}", .{expression});
            try expectType(&session, entry[0], entry[1], expression);
        }
    }
}

fn expectType(
    session: *Session,
    column_type: ColumnType,
    element: ColumnType,
    expression: []const u8,
) !void {
    var arena: ast.AstArena = .init(allocator);
    defer arena.deinit();
    const sql =
        try std.fmt.allocPrint(arena.allocator(), "SELECT {s} FROM t", .{expression});
    const description = try session.db.describe(&arena, sql, &.{});
    const columns = description.columns.?;
    try std.testing.expectEqual(1, columns.len);
    try std.testing.expectEqual(column_type, columns[0].type.column_type);
    try std.testing.expectEqual(element, columns[0].type.modifier.element);

    var result = try session.db.exec(sql);
    defer result.close(allocator);
    var row = (try result.rows.?.next()).?;
    defer row.deinit();
    // The value may need a cast, as the integer in CASE WHEN true THEN 1 ELSE 2.5 END does.
    const value = try cast.cast(allocator, row.values[0], columns[0].type, .assignment);
    defer value.free(allocator);
    if (value == .null_value or column_type == .untyped) return;
    try std.testing.expect(cast.isOfType(value, column_type));
}

test "a parameter has the type of what it is used with" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, d DATE, n NUMERIC(10,2), a INTEGER[])",
    });
    defer session.deinit();
    const Case = struct { []const ColumnType, []const u8 };
    for ([_]Case{
        .{ &.{ .text, .integer }, "SELECT id FROM t WHERE name = $1 AND id > $2" },
        .{ &.{ .integer, .integer }, "SELECT id FROM t LIMIT $1 OFFSET $2" },
        .{ &.{ .date, .date }, "SELECT id FROM t WHERE d BETWEEN $1 AND $2" },
        .{ &.{ .integer, .integer }, "SELECT id FROM t WHERE id IN ($1, 2, $2)" },
        .{ &.{.text}, "SELECT id FROM t WHERE name LIKE $1" },
        .{ &.{.integer}, "SELECT id FROM t WHERE id = ANY (ARRAY[1, $1])" },
        .{ &.{ .array, .array }, "SELECT id FROM t WHERE a @> $1 AND $2 <@ a" },
        .{ &.{ .jsonb, .text, .array }, "SELECT j @> $1, j ? $2, j ?| $3 FROM (SELECT " ++
            "to_jsonb(id) AS j FROM t) s" },
        .{ &.{.boolean}, "SELECT id FROM t WHERE $1" },
        .{ &.{.integer}, "SELECT CAST($1 AS INTEGER)" },
        .{ &.{.untyped}, "SELECT $1" },
        .{ &.{ .integer, .date }, "INSERT INTO t (id, d) VALUES ($1, $2)" },
        .{ &.{ .integer, .numeric }, "INSERT INTO t (id, n) VALUES (1, 2), ($1, $2)" },
        .{ &.{ .numeric, .text }, "UPDATE t SET n = $1 WHERE name <> $2" },
        .{ &.{.integer}, "DELETE FROM t WHERE id IN (SELECT id FROM t AS s WHERE s.id = $1)" },
        .{ &.{ .text, .integer }, "SELECT id FROM t WHERE id = $2 AND name = $1 OR id < $2" },
        .{ &.{ .integer, .date }, "SELECT $1::int, $2::date" },
        .{ &.{ .interval, .interval }, "SELECT now() + $1, $2 + now()" },
        .{ &.{ .timestamptz, .timestamptz }, "SELECT now() - $1, $2 - now()" },
        .{ &.{ .date, .date }, "SELECT d - $1, $2 - d FROM t" },
        .{ &.{ .interval, .time }, "SELECT TIME '10:00' + $1, TIME '10:00' - $2" },
        .{ &.{ .interval, .real, .real }, "SELECT i - $1, i * $2, i / $3 FROM (SELECT " ++
            "INTERVAL '1 day' AS i) s" },
    }) |case| {
        errdefer std.log.err("{s}", .{case[1]});
        var arena: ast.AstArena = .init(allocator);
        defer arena.deinit();
        const description = try session.db.describe(&arena, case[1], &.{});
        try std.testing.expectEqual(case[0].len, description.parameters.len);
        for (case[0], description.parameters) |expected, parameter| {
            try std.testing.expectEqual(expected, parameter.column_type);
        }
    }
}

test "a long chain of operators gets its type in one pass" {
    // Twice the time for each operator would be more than a day for these.
    const Chain = struct { before: []const u8 = "", middle: []const u8, after: []const u8 };
    const count = 60;
    for ([_]Chain{
        .{ .middle = "1", .after = " << 1" },
        .{ .middle = "1", .after = " >> 1" },
        .{ .middle = "NULL", .after = " << 1" },
        .{ .middle = "1", .after = " % 7" },
        .{ .middle = "1", .after = " + 7" },
        .{ .before = "~ ", .middle = "1", .after = "" },
        .{ .middle = "'a'::tsquery", .after = " <-> 'b'::tsquery" },
        .{ .middle = "'a'::tsquery", .after = " && 'b'::tsquery" },
        .{ .middle = "'10.0.0.1'::inet", .after = " + 1" },
        .{ .before = "(ROW(1, ", .middle = "1", .after = ")).f2" },
    }) |chain| {
        errdefer std.log.err("the chain {s}{s}{s}", .{ chain.before, chain.middle, chain.after });
        var sql: std.ArrayList(u8) = .empty;
        defer sql.deinit(allocator);
        try sql.appendSlice(allocator, "SELECT ARRAY[1], ");
        for (0..count) |_| try sql.appendSlice(allocator, chain.before);
        try sql.appendSlice(allocator, chain.middle);
        for (0..count) |_| try sql.appendSlice(allocator, chain.after);
        var session = try Session.init(&.{});
        defer session.deinit();
        try session.run(sql.items);
    }
}

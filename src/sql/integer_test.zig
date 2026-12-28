//! SMALLINT, INTEGER and BIGINT, checked against PostgreSQL 16.

const std = @import("std");
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const dump = @import("dump.zig");
const table_record = @import("table_record.zig");
const TypeModifier = @import("catalog.zig").TypeModifier;

const expectOutcomes = @import("constraint_name_test.zig").expectOutcomes;
const Session = @import("answer_test.zig").Session;
const Writer = std.Io.Writer;

/// `answer` is what `pg_typeof` says.
pub fn expectTypes(session: *Session, answer: []const u8, expressions: []const []const u8) !void {
    var failed: usize = 0;
    for (expressions) |expression| {
        var arena: ast.AstArena = .init(std.testing.allocator);
        defer arena.deinit();
        const found = typeOf(session, &arena, expression) catch |err| @errorName(err);
        if (std.mem.eql(u8, answer, found)) continue;
        std.debug.print("{s}\n  {s}, wanted {s}\n", .{ expression, found, answer });
        failed += 1;
    }
    try std.testing.expectEqual(0, failed);
}

/// What the server tells a client of an expression, whose value has to fit that.
fn typeOf(session: *Session, arena: *ast.AstArena, expression: []const u8) ![]const u8 {
    const sql = try std.fmt.allocPrint(arena.allocator(), "SELECT {s} FROM n", .{expression});
    const description = try session.db.describe(arena, sql, &.{});
    const target = description.columns.?[0].type;
    var result = try session.db.exec(sql);
    defer result.close(std.testing.allocator);
    while (try result.rows.?.next()) |next_row| {
        var row = next_row;
        defer row.deinit();
        const kept = try cast.cast(arena.allocator(), row.values[0], target, .assignment);
        if (!kept.eql(row.values[0]) and kept != .null_value) return error.ValueOfOtherType;
    }
    var name: Writer.Allocating = .init(arena.allocator());
    try writeType(&name.writer, target);
    return name.written();
}

fn writeType(out: *Writer, target: cast.Target) !void {
    switch (target.column_type) {
        .array => {
            try writeType(out, target.element());
            try out.writeAll("[]");
        },
        .integer => for (dump.integerName(target.modifier.precision)) |letter| {
            try out.writeByte(std.ascii.toLower(letter));
        },
        .text => try out.writeAll(switch (target.modifier.precision) {
            TypeModifier.varchar => "character varying",
            TypeModifier.character => "character",
            else => "text",
        }),
        .real => {
            const is_real = target.modifier.precision == TypeModifier.real;
            try out.writeAll(if (is_real) "real" else "double precision");
        },
        else => |other| try out.writeAll(@tagName(other)),
    }
}

test "the types of expressions" {
    var session: Session = try .init(&.{
        "CREATE TABLE n (s SMALLINT, i INTEGER, b BIGINT, m NUMERIC, r REAL, t TEXT, " ++
            "ia INTEGER[], ba BIGINT[])",
        "INSERT INTO n VALUES (1, 1, 1, 1, 1, '1', '{1}', '{1}')",
    });
    defer session.deinit();
    try expectTypes(&session, "smallint", &.{
        "s + s",
        "- s",
        "+ s",
        "abs(s)",
        "~ s",
        "s & s",
        "s << 1",
        "mod(s, s)",
        "1::SMALLINT",
        "min(s)",
        "bit_and(s)",
        "percentile_disc(0.5) WITHIN GROUP (ORDER BY s)",
        "lag(s) OVER (ORDER BY i)",
        "max(s) OVER ()",
        "CASE WHEN true THEN s END",
        "coalesce(s, s)",
        "nullif(s, i)",
        "greatest(s, s)",
        "(SELECT s LIMIT 1)",
        "(SELECT max(x.s) FROM n x)",
        "b::SMALLINT",
    });
    try expectTypes(&session, "integer", &.{
        "s + i",
        "i + i",
        "s + 1",
        "i + 1",
        "i / 2",
        "- i",
        "abs(i)",
        "~ i",
        "s | i",
        "i << 1",
        "mod(i, i)",
        "1",
        "32767",
        "2147483647",
        "-2147483648",
        "max(i)",
        "bit_or(i)",
        "mode() WITHIN GROUP (ORDER BY i)",
        "ntile(3) OVER (ORDER BY i)",
        "lag(i, 1, 0) OVER (ORDER BY i)",
        "CASE WHEN true THEN s ELSE i END",
        "coalesce(s, i)",
        "coalesce(NULL, i)",
        "greatest(s, i)",
        "length(t)",
        "octet_length(t)",
        "ascii(t)",
        "strpos(t, 'a')",
        "position('a' IN t)",
        "cardinality(ia)",
        "array_length(ia, 1)",
        "array_position(ia, 1)",
        "array_ndims(ia)",
        "array_upper(ia, 1)",
        "array_lower(ia, 1)",
        "jsonb_array_length('[1]')",
        "regexp_count(t, 'a')",
        "ia[1]",
        "DATE '2024-01-02' - DATE '2024-01-01'",
        "width_bucket(5, 1, 10, 3)",
        "(SELECT i)",
        "(SELECT 1::SMALLINT UNION SELECT 1 LIMIT 1)",
        "s::INTEGER",
        "t::INTEGER",
    });
    try expectTypes(&session, "bigint", &.{
        "s + b",
        "i + b",
        "b + b",
        "s + 5000000000",
        "b % 7",
        "- b",
        "abs(b)",
        "i & b",
        "b << 1",
        "b >> i",
        "mod(i, b)",
        "mod(b, 3)",
        "2147483648",
        "-2147483649",
        "9223372036854775807",
        "'1'::BIGINT",
        "sum(s)",
        "sum(i)",
        "max(b)",
        "count(*)",
        "count(DISTINCT i)",
        "sum(i) FILTER (WHERE i > 0)",
        "sum(DISTINCT s)",
        "sum(s + i)",
        "sum(i * 2)",
        "sum(length(t))",
        "sum(i) + sum(s)",
        "sum(i) / 2",
        "row_number() OVER ()",
        "rank() OVER (ORDER BY i)",
        "dense_rank() OVER (ORDER BY i)",
        "first_value(b) OVER (ORDER BY i)",
        "sum(i) OVER ()",
        "sum(s) OVER ()",
        "count(*) OVER ()",
        "CASE WHEN true THEN i ELSE b END",
        "coalesce(i, b)",
        "coalesce(i, 5000000000)",
        "nullif(b, 1)",
        "least(i, b)",
        "ba[1]",
        "(SELECT sum(x.i) FROM n x)",
        "(SELECT 1 UNION SELECT 5000000000 LIMIT 1)",
        "m::BIGINT",
    });
    try expectTypes(&session, "numeric", &.{
        "i * 1.5",
        "9223372036854775808",
        "1.0",
        "sum(b)",
        "sum(m)",
        "avg(s)",
        "avg(i)",
        "avg(b)",
        "sum(b + 1)",
        "sum(b) + 1",
        "sum(count(*)) OVER ()",
        "sum(b) OVER ()",
        "CASE WHEN true THEN i ELSE m END",
        "coalesce(i, 1.5)",
        "extract(year FROM DATE '2024-01-02')",
        "round(m)",
        "sign(m)",
    });
    try expectTypes(&session, "double precision", &.{
        "i + r",
        "avg(r)",
        "percentile_cont(0.5) WITHIN GROUP (ORDER BY i)",
        "cume_dist() OVER (ORDER BY i)",
        "date_part('year', DATE '2024-01-02')",
        "power(i, 2)",
        "sqrt(i)",
        "round(i)",
        "ceil(i)",
        "floor(b)",
        "sign(i)",
        "trunc(i)",
    });
    try expectTypes(&session, "smallint[]", &.{
        "array_agg(s)",
        "ARRAY[s, s]",
    });
    try expectTypes(&session, "bigint[]", &.{
        "array_agg(b)",
        "ba",
        "ARRAY[i, b]",
        "ARRAY[1, 5000000000]",
        "ba || 1",
        "array_remove(ba, 1)",
    });
    try expectTypes(&session, "integer[]", &.{
        "ia",
        "ARRAY[s, i]",
        "ARRAY[1, 2]",
        "ia || 1",
        "ia || ia",
        "1 || ia",
        "array_append(ia, 1)",
        "array_cat(ia, ia)",
        "array_positions(ia, 1)",
    });
    try expectTypes(&session, "date", &.{
        "DATE '2024-01-02' - 1",
        "DATE '2024-01-02' + i",
    });
    try expectTypes(&session, "text", &.{
        "i::TEXT",
    });
    try expectTypes(&session, "boolean", &.{
        "(s, i) = (i, b)",
        "s = b",
        "s BETWEEN i AND b",
    });
}

test "the range of a column" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (s SMALLINT, i INTEGER, b BIGINT)", "" },
        .{ "INSERT INTO t VALUES (32767, 2147483647, 9223372036854775807), " ++
            "(-32768, -2147483648, -9223372036854775808)", "" },
        .{
            "SELECT * FROM t ORDER BY s",
            "-32768|-2147483648|-9223372036854775808;32767|2147483647|9223372036854775807",
        },
        .{ "INSERT INTO t (s) VALUES (32768)", "! 22003" },
        .{ "INSERT INTO t (s) VALUES (-32769)", "! 22003" },
        .{ "INSERT INTO t (i) VALUES (2147483648)", "! 22003" },
        .{ "INSERT INTO t (i) VALUES (-2147483649)", "! 22003" },
        .{ "INSERT INTO t (b) VALUES (9223372036854775808)", "! 22003" },
        .{ "INSERT INTO t (s) VALUES ('32768')", "! 22003" },
        .{ "INSERT INTO t (i) VALUES ('2147483648')", "! 22003" },
        .{ "INSERT INTO t (i) VALUES ('-2147483648')", "" },
        .{ "INSERT INTO t (i) VALUES (2147483647.4)", "" },
        .{ "INSERT INTO t (i) VALUES (2147483647.5)", "! 22003" },
        .{ "INSERT INTO t (s) VALUES (1e5)", "! 22003" },
        .{ "INSERT INTO t (s) VALUES (1e4)", "" },
        .{ "UPDATE t SET s = s + 1 WHERE s = 32767", "! 22003" },
        .{ "UPDATE t SET i = i + 1 WHERE i = 2147483647", "! 22003" },
        .{ "UPDATE t SET s = i", "! 22003" },
        .{ "UPDATE t SET s = 5, i = 6 WHERE b > 0", "" },
        .{ "SELECT * FROM t WHERE b > 0", "5|6|9223372036854775807" },
        .{ "INSERT INTO t (s) SELECT b FROM t WHERE b > 0", "! 22003" },
        .{ "SELECT count(*) FROM t", "5" },
        .{ "CREATE TABLE names (a INT, b INT2, c INT4, d INT8, e SMALLSERIAL, f " ++
            "SERIAL2, g SERIAL4, h SERIAL8)", "" },
        .{ "INSERT INTO names (a, b, c, d) VALUES (1, 2, 3, 4)", "" },
        .{ "SELECT * FROM names", "1|2|3|4|1|1|1|1" },
        .{ "INSERT INTO names (b) VALUES (32768)", "! 22003" },
        .{ "INSERT INTO names (d) VALUES (2147483648)", "" },
        .{ "INSERT INTO names (e) VALUES (32768)", "! 22003" },
        .{ "INSERT INTO names (f) VALUES (32768)", "! 22003" },
        .{ "INSERT INTO names (g) VALUES (2147483648)", "! 22003" },
        .{ "INSERT INTO names (h) VALUES (2147483648)", "" },
    });
}

test "keys and conditions with numbers that are too large" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id SMALLINT PRIMARY KEY, n INTEGER UNIQUE)", "" },
        .{ "INSERT INTO t VALUES (1, 10), (2, 20), (32767, 30)", "" },
        .{ "SELECT n FROM t WHERE id = 32767", "30" },
        .{ "SELECT n FROM t WHERE id = 100000", "" },
        .{ "SELECT n FROM t WHERE id = 5000000000", "" },
        .{ "SELECT n FROM t WHERE id = 1.0", "10" },
        .{ "SELECT n FROM t WHERE id = 1.5", "" },
        .{ "SELECT n FROM t WHERE id < 100000 ORDER BY id", "10;20;30" },
        .{ "SELECT n FROM t WHERE id > -5000000000 ORDER BY id", "10;20;30" },
        .{ "SELECT id FROM t WHERE n = 20", "2" },
        .{ "SELECT id FROM t WHERE n = 20::BIGINT", "2" },
        .{ "SELECT id FROM t WHERE n = 99999999999999999999", "" },
        .{ "SELECT id FROM t WHERE id IN (1, 70000) ORDER BY id", "1" },
        .{ "SELECT id FROM t WHERE id = ANY (ARRAY[2, 5000000000])", "2" },
        .{ "SELECT id FROM t WHERE id BETWEEN 2 AND 5000000000 ORDER BY id", "2;32767" },
        .{ "UPDATE t SET n = 21 WHERE id = 5000000000", "" },
        .{ "DELETE FROM t WHERE id = 100000", "" },
        .{ "CREATE TABLE u (id BIGINT REFERENCES t (id), n SMALLINT REFERENCES t " ++
            "(n))", "" },
        .{ "INSERT INTO u VALUES (1, 10)", "" },
        .{ "INSERT INTO u VALUES (5000000000, 10)", "! 23503 u_id_fkey" },
        .{ "INSERT INTO u VALUES (2, 11)", "! 23503 u_n_fkey" },
        .{ "SELECT t.id, u.id FROM t JOIN u ON t.id = u.id", "1|1" },
        .{ "SELECT t.id, u.n FROM t JOIN u USING (n)", "1|10" },
    });
}

test "casts" {
    try expectOutcomes(&.{
        .{
            "SELECT 32767::SMALLINT, 2147483647::INTEGER, 2147483648::BIGINT",
            "32767|2147483647|2147483648",
        },
        .{ "SELECT 32768::SMALLINT", "! 22003" },
        .{ "SELECT (-32768)::SMALLINT", "-32768" },
        .{ "SELECT -32768::SMALLINT", "! 22003" },
        .{ "SELECT 2147483648::INTEGER", "! 22003" },
        .{ "SELECT '2147483648'::INTEGER", "! 22003" },
        .{ "SELECT '32768'::INT2", "! 22003" },
        .{ "SELECT CAST('70000' AS SMALLINT)", "! 22003" },
        .{ "SELECT 32767.5::SMALLINT", "! 22003" },
        .{ "SELECT 32767.4::SMALLINT", "32767" },
        .{ "SELECT 1e10::INTEGER", "! 22003" },
        .{ "SELECT 1e10::BIGINT", "10000000000" },
        .{ "SELECT 1e10::DOUBLE PRECISION::INTEGER", "! 22003" },
        .{ "SELECT 1e4::DOUBLE PRECISION::SMALLINT", "10000" },
        .{ "SELECT true::INTEGER, false::INTEGER", "1|0" },
        .{ "SELECT '5000000000'::jsonb::BIGINT", "5000000000" },
        .{ "SELECT '5000000000'::jsonb::INTEGER", "! 22003" },
        .{ "SELECT '{1,2}'::SMALLINT[], '{1,2147483647}'::INTEGER[], " ++
            "'{2147483648}'::BIGINT[]", "{1,2}|{1,2147483647}|{2147483648}" },
        .{ "SELECT '{1,32768}'::SMALLINT[]", "! 22003" },
        .{ "SELECT '{2147483648}'::INTEGER[]", "! 22003" },
        .{ "SELECT ARRAY[1, 32768]::SMALLINT[]", "! 22003" },
        .{ "SELECT ARRAY[1, 2]::SMALLINT[]", "{1,2}" },
        .{ "SELECT ARRAY[2147483648]::INTEGER[]", "! 22003" },
        .{ "SELECT INTEGER '5', SMALLINT '6', BIGINT '7'", "5|6|7" },
        .{ "SELECT SMALLINT '60000'", "! 22003" },
    });
}

test "arrays in columns" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (s SMALLINT[], i INTEGER[], b BIGINT[])", "" },
        .{ "INSERT INTO t VALUES ('{1,2}', ARRAY[1, 2], ARRAY[1, 2])", "" },
        .{ "INSERT INTO t VALUES ('{32768}', NULL, NULL)", "! 22003" },
        .{ "INSERT INTO t (i) VALUES (ARRAY[2147483648])", "! 22003" },
        .{ "INSERT INTO t (b) VALUES (ARRAY[2147483648])", "" },
        .{ "UPDATE t SET s = array_append(s, 3::SMALLINT) WHERE s IS NOT NULL", "" },
        .{ "UPDATE t SET i = i || 2147483647 WHERE i IS NOT NULL", "" },
        .{
            "SELECT * FROM t ORDER BY b",
            "{1,2,3}|{1,2,2147483647}|{1,2};NULL|NULL|{2147483648}",
        },
        .{ "SELECT 2147483647 = ANY (i) FROM t WHERE i IS NOT NULL", "t" },
        .{ "SELECT 2147483648 = ANY (i) FROM t WHERE i IS NOT NULL", "f" },
        .{ "SELECT * FROM unnest(ARRAY[1, 2147483648])", "1;2147483648" },
    });
}

test "sums do not overflow" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (s SMALLINT, i INTEGER, b BIGINT)", "" },
        .{ "INSERT INTO t VALUES (32767, 2147483647, 9223372036854775807), " ++
            "(32767, 2147483647, 9223372036854775807)", "" },
        .{ "SELECT sum(s), sum(i), sum(b) FROM t", "65534|4294967294|18446744073709551614" },
        .{ "SELECT avg(s), avg(i) FROM t", "32767.000000000000|2147483647.00000000" },
        .{
            "SELECT sum(b) OVER (ORDER BY i) FROM t",
            "18446744073709551614;18446744073709551614",
        },
        .{ "SELECT sum(i) OVER () + 1 FROM t", "4294967295;4294967295" },
        .{ "SELECT sum(DISTINCT b) FROM t", "9223372036854775807" },
        .{ "SELECT max(s), min(i), max(b) FROM t", "32767|2147483647|9223372036854775807" },
        .{ "SELECT sum(b) FILTER (WHERE i > 0) FROM t", "18446744073709551614" },
        .{ "SELECT sum(b) / 2 FROM t", "9223372036854775807" },
        .{ "SELECT sum(i) / 4 FROM t", "1073741823" },
        .{ "SELECT bit_and(s), bit_or(i) FROM t", "32767|2147483647" },
        .{ "SELECT count(*) + 2147483647 FROM t", "2147483649" },
        .{ "CREATE TABLE totals AS SELECT sum(s) AS s, sum(i) AS i, sum(b) AS b, " ++
            "count(*) AS n FROM t", "" },
        .{ "SELECT * FROM totals", "65534|4294967294|18446744073709551614|2" },
        .{ "INSERT INTO totals VALUES (5000000000, 5000000000, 1.5, 5000000000)", "" },
    });
}

test "shifts have the width of the left side" {
    try expectOutcomes(&.{
        .{ "SELECT 1 << 31", "-2147483648" },
        .{ "SELECT 1 << 32", "1" },
        .{ "SELECT 1 << 33", "2" },
        .{ "SELECT 1::BIGINT << 33", "8589934592" },
        .{ "SELECT 1::BIGINT << 64", "1" },
        .{ "SELECT 1::SMALLINT << 14", "16384" },
        .{ "SELECT 1::SMALLINT << 16", "0" },
        .{ "SELECT -1 >> 1, -8 >> 2, 8 >> 33", "-1|-2|4" },
        .{ "SELECT (-8)::BIGINT >> 2, 8::BIGINT >> 33", "-2|0" },
        .{ "SELECT 6 & 3, 6 | 1, ~5", "2|7|-6" },
    });
}

test "ALTER TABLE" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id SERIAL PRIMARY KEY, n BIGINT, s INTEGER DEFAULT 7)", "" },
        .{ "INSERT INTO t (n) VALUES (1), (2147483647)", "" },
        .{ "ALTER TABLE t ALTER COLUMN n TYPE INTEGER", "" },
        .{ "INSERT INTO t (n) VALUES (2147483648)", "! 22003" },
        .{ "ALTER TABLE t ALTER COLUMN n TYPE SMALLINT", "! 22003" },
        .{ "ALTER TABLE t ALTER COLUMN n TYPE BIGINT", "" },
        .{ "INSERT INTO t (n) VALUES (2147483648)", "" },
        .{ "ALTER TABLE t ALTER COLUMN n TYPE INTEGER", "! 22003" },
        .{ "ALTER TABLE t ALTER COLUMN id TYPE BIGINT", "" },
        .{ "INSERT INTO t (n) VALUES (4) RETURNING n", "4" },
        .{ "ALTER TABLE t ALTER COLUMN s TYPE SMALLINT", "" },
        .{ "INSERT INTO t (n) VALUES (5) RETURNING s", "7" },
        .{ "ALTER TABLE t ALTER COLUMN s SET DEFAULT 40000", "! 22003" },
        .{ "ALTER TABLE t ADD COLUMN x SMALLINT DEFAULT 40000", "! 22003" },
        .{ "ALTER TABLE t ADD COLUMN x SMALLINT DEFAULT 4", "" },
        .{
            "SELECT n, s, x FROM t ORDER BY id",
            "1|7|4;2147483647|7|4;2147483648|7|4;4|7|4;5|7|4",
        },
        .{ "CREATE TABLE copy (LIKE t)", "" },
        .{ "INSERT INTO copy (id, x) VALUES (1, 32768)", "! 22003" },
        .{ "INSERT INTO copy (id, x) VALUES (5000000000, 32767)", "" },
    });
}

test "numbers of columns" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (a SMALLINT GENERATED BY DEFAULT AS IDENTITY (START " ++
            "WITH 32767), b INTEGER)", "" },
        .{ "INSERT INTO t (b) VALUES (1) RETURNING a", "32767" },
        .{ "INSERT INTO t (b) VALUES (2) RETURNING a", "! 2200H" },
        .{ "CREATE TABLE u (a INTEGER GENERATED BY DEFAULT AS IDENTITY (START " ++
            "WITH 2147483647), b INTEGER)", "" },
        .{ "INSERT INTO u (b) VALUES (1) RETURNING a", "2147483647" },
        .{ "INSERT INTO u (b) VALUES (2) RETURNING a", "! 2200H" },
        .{ "CREATE TABLE w (a SMALLINT GENERATED ALWAYS AS IDENTITY (MAXVALUE " ++
            "40000))", "! 22023" },
        .{ "CREATE TABLE w (a SMALLSERIAL)", "" },
        .{ "SELECT setval('w_a_seq', 32767)", "32767" },
        .{ "INSERT INTO w VALUES (DEFAULT)", "! 2200H" },
        .{ "SELECT setval('w_a_seq', 32768)", "! 22003" },
    });
}

test "functions" {
    try expectOutcomes(&.{
        .{ "CREATE FUNCTION twice(n INTEGER) RETURNS INTEGER LANGUAGE sql AS " ++
            "'SELECT n * 2'", "" },
        .{ "SELECT twice(4), twice('5')", "8|10" },
        .{ "SELECT twice(2147483648)", "! 22003" },
        .{ "CREATE FUNCTION wide(n BIGINT) RETURNS BIGINT LANGUAGE sql AS " ++
            "'SELECT n * 2'", "" },
        .{ "SELECT wide(2147483648), wide(3), wide(3::SMALLINT)", "4294967296|6|6" },
        .{ "CREATE FUNCTION small(n BIGINT) RETURNS SMALLINT LANGUAGE sql AS " ++
            "'SELECT n::SMALLINT'", "" },
        .{ "SELECT small(5)", "5" },
        .{ "SELECT small(70000)", "! 22003" },
        .{
            "SELECT abs((-5)::SMALLINT), abs(-2147483647), mod(7, 4::SMALLINT)",
            "5|2147483647|3",
        },
        .{ "SELECT power(2, 3), sqrt(16), round(5), ceil(5)", "8|4|5|5" },
        .{ "SELECT * FROM generate_series(1, 3)", "1;2;3" },
        .{
            "SELECT * FROM generate_series(2147483648, 2147483650)",
            "2147483648;2147483649;2147483650",
        },
        .{
            "SELECT date '2024-01-01' + 5, date '2024-03-01' - date '2024-02-01'",
            "2024-01-06|29",
        },
        .{ "SELECT substring('hello' FROM 2 FOR 3), left('hello', 2), " ++
            "repeat('a', 3), lpad('7', 3, '0')", "ell|he|aaa|007" },
    });
}

test "queries with several parts" {
    try expectOutcomes(&.{
        .{ "SELECT 1 UNION ALL SELECT 5000000000 ORDER BY 1", "1;5000000000" },
        .{ "SELECT 1::SMALLINT UNION ALL SELECT 70000 ORDER BY 1", "1;70000" },
        .{ "SELECT * FROM (VALUES (1), (5000000000)) v (n) ORDER BY n", "1;5000000000" },
        .{ "SELECT CASE WHEN true THEN 1 ELSE 5000000000 END", "1" },
        .{ "SELECT coalesce(NULL, 1::SMALLINT, 70000), greatest(1, 5000000000), " ++
            "nullif(5000000000, 1)", "1|5000000000|5000000000" },
        .{ "WITH RECURSIVE r (n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r " ++
            "WHERE n < 3) SELECT * FROM r", "1;2;3" },
        .{ "WITH RECURSIVE r (n) AS (SELECT 1 UNION ALL SELECT n + 5000000000 " ++
            "FROM r WHERE n < 3) SELECT * FROM r", "1;5000000001" },
        .{ "SELECT 1 = 1::SMALLINT, 1::BIGINT = 1, 1::SMALLINT IN (1, 5000000000)", "t|t|t" },
        .{ "SELECT 1::SMALLINT IS DISTINCT FROM 1::BIGINT", "f" },
    });
}

test "a column that Silica 2.0 has made keeps its 8 bytes" {
    const gpa = std.testing.allocator;
    // There, the types were one, and its number was the one of BIGINT now.
    for ([_]struct { u8, u8 }{ .{ 0, 1 }, .{ 4, 0x13 }, .{ 2, 0x14 } }) |case| {
        const precision, const number = case;
        const bytes = try table_record.write(gpa, &.{
            .name = "t",
            .columns = &.{.{
                .name = "id",
                .column_type = .integer,
                .flags = .{},
                .modifier = .{ .precision = precision },
            }},
            .constraints = &.{},
            .indexes = &.{},
            .data_root_page_id = 2,
        });
        defer gpa.free(bytes);
        const name_at = std.mem.find(u8, bytes, "id").?;
        try std.testing.expectEqual(number, bytes[name_at + 2]);
        const table = try table_record.read(gpa, "t", bytes);
        defer table.deinit(gpa);
        try std.testing.expectEqual(precision, table.columns[0].modifier.precision);
    }
}

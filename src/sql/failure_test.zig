//! What the user is told about a statement that fails: which name is wrong, and where.

const std = @import("std");
const failure = @import("failure.zig");
const Session = @import("answer_test.zig").Session;
const allocator = std.testing.allocator;

const tables = [_][]const u8{
    "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT NOT NULL, price INTEGER CHECK (price > 0))",
    "CREATE TABLE u (id INTEGER, t_id INTEGER REFERENCES t (id), at DATE)",
    "CREATE UNIQUE INDEX t_name ON t (name)",
    "INSERT INTO t VALUES (1, 'Ann', 10), (2, 'Bob', 20)",
    "INSERT INTO u VALUES (1, 1, '2026-01-02')",
    "CREATE TABLE g (a INTEGER, b INTEGER GENERATED ALWAYS AS (a + 1) STORED)",
    "CREATE VIEW v AS SELECT id, price FROM t WHERE price < 100 WITH CHECK OPTION",
    "CREATE VIEW j AS SELECT t.id, u.at FROM t JOIN u ON u.t_id = t.id",
    "CREATE FUNCTION f(x INTEGER) RETURNS INTEGER AS 'SELECT x'",
    "CREATE TRIGGER g AFTER INSERT ON u FOR EACH ROW AS 'SELECT 1'",
    "CREATE ROLE r",
    "CREATE TYPE e AS ENUM ('a', 'b')",
    "CREATE DOMAIN d AS TEXT",
    "CREATE POLICY p ON t USING (id > 0)",
};

const no_table = "\"v\" is a view, and not a table";
const missing_table = "relation \"tt\" does not exist";

/// A statement, the SQLSTATE of PostgreSQL for it, the message, and the rest of the statement from
/// the place of the mistake on. Null if the message has none.
const Case = struct { []const u8, []const u8, []const u8, ?[]const u8 };

fn expectFailures(cases: []const Case) !void {
    var session: Session = try .init(&tables);
    defer session.deinit();

    var failed: usize = 0;
    for (cases) |case| {
        const sql, const sqlstate, const message, const rest = case;
        const found = session.failureOf(sql) catch |err| {
            std.debug.print("{s}\n  {t}\n", .{ sql, err });
            failed += 1;
            continue;
        };
        const found_rest = if (found.position) |at| sql[at..] else null;
        const is_place_right = if (rest) |wanted|
            found_rest != null and std.mem.eql(u8, wanted, found_rest.?)
        else
            found_rest == null;
        if (std.mem.eql(u8, sqlstate, found.sqlstate) and
            std.mem.eql(u8, message, found.message) and is_place_right) continue;
        failed += 1;
        std.debug.print("{s}\n  {s} {s}\n  at: {?s}\n", .{
            sql, found.sqlstate, found.message, found_rest,
        });
    }
    try std.testing.expectEqual(0, failed);
}

test "a syntax error has its place" {
    try expectFailures(&.{
        .{
            "DELETE FROM t WEHRE id = 1",
            "42601",
            // The word before it is another name for the table.
            "syntax error at or near \"id\": expected ';' or the end of the statement",
            "id = 1",
        },
        .{ "SELECT * FROM", "42601", "syntax error at end of input: expected identifier", "" },
        .{
            "SELECT id,\n  name FORM t",
            "42601",
            "syntax error at or near \"t\": expected ';' or the end of the statement",
            "t",
        },
        .{ "SELECT 'abc", "42601", "unterminated quoted string at or near \"'abc\"", "'abc" },
        .{
            "SELECT \"abc",
            "42601",
            "unterminated quoted identifier at or near \"\"abc\"",
            "\"abc",
        },
        .{ "SELECT 1 /* abc", "42601", "unterminated /* comment at or near \"/* abc\"", "/* abc" },
        .{ "", "42601", "there is no statement", null },
        .{
            "CREATE TEMP TYPE x AS ENUM ('a')",
            "42601",
            "syntax error at or near \"TYPE\": expected TABLE, VIEW or SEQUENCE after TEMPORARY",
            "TYPE x AS ENUM ('a')",
        },
    });
}

test "a type that is not there is named" {
    try expectFailures(&.{
        .{
            "CREATE TABLE n (id INTERGER)",
            "42704",
            "type \"interger\" does not exist",
            "INTERGER)",
        },
        .{
            "ALTER TABLE t ADD COLUMN c \"in teger\" NOT NULL",
            "42704",
            "type \"in teger\" does not exist",
            "\"in teger\" NOT NULL",
        },
        .{ "SELECT CAST(1 AS strng)", "42704", "type \"strng\" does not exist", "strng)" },
        .{ "SELECT CAST(1 AS money)", "0A000", "type money is not supported", "money)" },
        .{ "CREATE TABLE n (c BIT(3))", "0A000", "type bit is not supported", "BIT(3))" },
        .{
            "CREATE TABLE n (at TIMETZ)",
            "0A000",
            "type timetz is not supported",
            "TIMETZ)",
        },
        .{
            "CREATE TABLE n (at TIME WITH TIME ZONE)",
            "0A000",
            "TIME WITH TIME ZONE is not supported",
            "TIME WITH TIME ZONE)",
        },
        .{
            "SELECT CAST('{a}' AS d[])",
            "0A000",
            "arrays of the domain \"d\" are not supported yet",
            "d[])",
        },
        .{
            "CREATE TABLE n (kind e(3))",
            "42601",
            "type modifier is not allowed for type \"e\"",
            "e(3))",
        },
        .{
            "CREATE TABLE n (id INTEGER, )",
            "42601",
            "syntax error at or near \")\": expected something after ','",
            ")",
        },
    });
}

test "a view is told from a table that does not exist" {
    try expectFailures(&.{
        .{ "TRUNCATE v", "42809", no_table, "v" },
        .{ "DROP TABLE v", "42809", "\"v\" is not a table", "v" },
        .{
            "ALTER TABLE v ADD COLUMN c INTEGER",
            "42809",
            "ALTER action ADD COLUMN cannot be performed on relation \"v\"",
            "v ADD COLUMN c INTEGER",
        },
        .{ "CREATE INDEX i ON v (id)", "42809", no_table, "v (id)" },
        .{
            "CREATE TRIGGER x AFTER INSERT ON v FOR EACH ROW AS 'SELECT 1'",
            "42809",
            "\"v\" is a view",
            "v FOR EACH ROW AS 'SELECT 1'",
        },
        .{
            "DELETE FROM j",
            "55000",
            "cannot delete from view \"j\"",
            "j",
        },
    });
}

test "a name that does not exist has its place" {
    try expectFailures(&.{
        .{ "SELECT nme FROM t", "42703", "column \"nme\" does not exist", "nme FROM t" },
        .{ "SELECT t.nme FROM t", "42703", "column t.nme does not exist", "t.nme FROM t" },
        .{
            "SELECT x.id FROM t",
            "42P01",
            "missing FROM-clause entry for table \"x\"",
            "x.id FROM t",
        },
        .{ "SELECT * FROM tt", "42P01", missing_table, "tt" },
        .{
            "SELECT id FROM t JOIN u ON t.id = u.t_id",
            "42702",
            "column reference \"id\" is ambiguous",
            "id FROM t JOIN u ON t.id = u.t_id",
        },
        .{
            "DELETE FROM t WHERE idd = 1",
            "42703",
            "column \"idd\" does not exist",
            "idd = 1",
        },
        .{
            "UPDATE t SET nme = 'x'",
            "42703",
            "column \"nme\" of relation \"t\" does not exist",
            "nme = 'x'",
        },
        .{
            "INSERT INTO t (id, nme) VALUES (3, 'x')",
            "42703",
            "column \"nme\" of relation \"t\" does not exist",
            "nme) VALUES (3, 'x')",
        },
        .{
            "INSERT INTO t (id, id) VALUES (3, 4)",
            "42701",
            "column \"id\" specified more than once",
            "id) VALUES (3, 4)",
        },
        .{ "INSERT INTO tt VALUES (1)", "42P01", missing_table, "tt VALUES (1)" },
        .{ "UPDATE tt SET a = 1", "42P01", missing_table, "tt SET a = 1" },
        .{ "DELETE FROM tt", "42P01", missing_table, "tt" },
        .{ "DROP TABLE tt", "42P01", "table \"tt\" does not exist", "tt" },
        .{ "ALTER TABLE tt DROP COLUMN a", "42P01", missing_table, "tt DROP COLUMN a" },
        .{
            "ALTER TABLE t DROP COLUMN nme",
            "42703",
            "column \"nme\" of relation \"t\" does not exist",
            "nme",
        },
        .{ "CREATE INDEX i ON tt (a)", "42P01", missing_table, "tt (a)" },
        .{
            "CREATE INDEX i ON t (nme)",
            "42703",
            "column \"nme\" of relation \"t\" does not exist",
            "nme)",
        },
        .{ "DROP INDEX i", "42704", "index \"i\" does not exist", "i" },
        .{ "DROP VIEW w", "42P01", "view \"w\" does not exist", "w" },
        .{ "DROP FUNCTION h", "42883", "could not find a function named \"h\"", "h" },
        .{ "TRUNCATE tt", "42P01", missing_table, "tt" },
        .{ "EXPLAIN SELECT nme FROM t", "42703", "column \"nme\" does not exist", "nme FROM t" },
        .{
            "SELECT (SELECT nme FROM u) FROM t",
            "42703",
            "column \"nme\" does not exist",
            "nme FROM u) FROM t",
        },
        // The first name is right, and only the second one is wrong.
        .{
            "SELECT name FROM t WHERE nme = name",
            "42703",
            "column \"nme\" does not exist",
            "nme = name",
        },
    });
}

test "each kind of object has its own words" {
    try expectFailures(&.{
        .{ "DROP TYPE x", "42704", "type \"x\" does not exist", "x" },
        .{ "DROP DOMAIN x", "42704", "type \"x\" does not exist", "x" },
        .{ "DROP TRIGGER x", "42704", "trigger \"x\" does not exist", "x" },
        .{ "ALTER TRIGGER x DISABLE", "42704", "trigger \"x\" does not exist", "x DISABLE" },
        .{ "DROP ROLE x", "42704", "role \"x\" does not exist", "x" },
        .{ "ALTER ROLE x WITH LOGIN", "42704", "role \"x\" does not exist", "x WITH LOGIN" },
        .{
            "DROP POLICY x ON t",
            "42704",
            "policy \"x\" for table \"t\" does not exist",
            "x ON t",
        },
        .{
            "CREATE FUNCTION f(x INTEGER) RETURNS INTEGER AS 'SELECT x'",
            "42723",
            "function \"f\" already exists with same argument types",
            "f(x INTEGER) RETURNS INTEGER AS 'SELECT x'",
        },
        .{
            "CREATE TRIGGER g AFTER INSERT ON u FOR EACH ROW AS 'SELECT 1'",
            "42710",
            "trigger \"g\" for relation \"u\" already exists",
            "g AFTER INSERT ON u FOR EACH ROW AS 'SELECT 1'",
        },
        .{ "CREATE ROLE r", "42710", "role \"r\" already exists", "r" },
        .{ "CREATE TYPE e AS ENUM ('a')", "42710", "type \"e\" already exists", "e AS ENUM ('a')" },
        .{ "CREATE DOMAIN d AS TEXT", "42710", "type \"d\" already exists", "d AS TEXT" },
        .{ "CREATE VIEW t AS SELECT 1", "42P07", "relation \"t\" already exists", "t AS SELECT 1" },
        .{ "CREATE VIEW v AS SELECT 1", "42P07", "relation \"v\" already exists", "v AS SELECT 1" },
        .{
            "CREATE POLICY p ON t USING (id = 1)",
            "42710",
            "policy \"p\" for table \"t\" already exists",
            "p ON t USING (id = 1)",
        },
    });
}

test "a function that does not exist is refused without a row" {
    try expectFailures(&.{
        .{
            "SELECT foo(id) FROM t WHERE id > 5",
            "42883",
            "function foo(integer) does not exist",
            "foo(id) FROM t WHERE id > 5",
        },
        .{
            "SELECT upper(name, 1) FROM t",
            "42883",
            "function upper(text, integer) does not exist",
            "upper(name, 1) FROM t",
        },
        .{
            "SELECT sum(id, 1) FROM t",
            "42883",
            "function sum(integer, integer) does not exist",
            "sum(id, 1) FROM t",
        },
        .{
            "SELECT row_number() FROM t",
            "42809",
            "window function row_number requires an OVER clause",
            "row_number() FROM t",
        },
        .{
            "SELECT upper(name) OVER () FROM t",
            "42809",
            "OVER specified, but upper is not a window function nor an aggregate function",
            "upper(name) OVER () FROM t",
        },
        .{
            "SELECT sum(id) OVER w FROM t",
            "42704",
            "window \"w\" does not exist",
            "w FROM t",
        },
    });
}

test "a rule of groups is told with the column that breaks it" {
    try expectFailures(&.{
        .{
            "SELECT name, count(*) FROM u JOIN t ON t.id = t_id GROUP BY at",
            "42803",
            "column \"t.name\" must appear in the GROUP BY clause or be used in an aggregate " ++
                "function",
            "name, count(*) FROM u JOIN t ON t.id = t_id GROUP BY at",
        },
        .{
            "SELECT 1 FROM t WHERE count(*) > 1",
            "42803",
            "aggregate functions are not allowed in WHERE",
            "count(*) > 1",
        },
        .{
            "INSERT INTO t (id) VALUES (count(*))",
            "42803",
            "aggregate functions are not allowed in VALUES",
            "count(*))",
        },
        .{
            "SELECT 1 FROM generate_series(1, max(3))",
            "42803",
            "aggregate functions are not allowed in functions in FROM",
            "max(3))",
        },
        .{
            "SELECT max(count(*)) FROM t",
            "42803",
            "aggregate function calls cannot be nested",
            "count(*)) FROM t",
        },
        .{
            "SELECT 1 FROM t GROUP BY id HAVING row_number() OVER () > 1",
            "42P20",
            "window functions are not allowed in HAVING",
            "row_number() OVER () > 1",
        },
        .{
            "SELECT id FROM t ORDER BY 5",
            "42P10",
            "ORDER BY position 5 is not in select list",
            null,
        },
        .{
            "SELECT DISTINCT id FROM t ORDER BY name",
            "42P10",
            "for SELECT DISTINCT, ORDER BY expressions must appear in select list",
            "name",
        },
        .{
            "SELECT sum(*) FROM t",
            "42883",
            "function sum() does not exist",
            "sum(*) FROM t",
        },
    });
}

test "a name that is there already has its place" {
    try expectFailures(&.{
        .{
            "CREATE TABLE t (a INTEGER)",
            "42P07",
            "relation \"t\" already exists",
            "t (a INTEGER)",
        },
        .{
            "CREATE TABLE t AS SELECT 1",
            "42P07",
            "relation \"t\" already exists",
            "t AS SELECT 1",
        },
        .{
            "CREATE TABLE x (a INTEGER, a TEXT)",
            "42701",
            "column \"a\" specified more than once",
            "a TEXT)",
        },
        .{
            "CREATE INDEX t_name ON t (id)",
            "42P07",
            "relation \"t_name\" already exists",
            "t_name ON t (id)",
        },
        .{
            "ALTER TABLE t ADD COLUMN name TEXT",
            "42701",
            "column \"name\" of relation \"t\" already exists",
            "name TEXT",
        },
        .{
            "SELECT 1 FROM t, t",
            "42712",
            "table name \"t\" specified more than once",
            "t",
        },
    });
}

test "a message has the types that do not fit" {
    try expectFailures(&.{
        .{
            "SELECT 1 FROM u WHERE at = 5",
            "42883",
            "operator does not exist: date = integer",
            "at = 5",
        },
        .{
            "SELECT 1 FROM t WHERE id",
            "42804",
            "argument of WHERE must be type boolean, not type integer",
            "id",
        },
        .{
            "INSERT INTO t VALUES (3, 'c', 3, 4)",
            "42601",
            "INSERT has more expressions than target columns",
            null,
        },
        .{
            "INSERT INTO t VALUES (3, 'c', 3), (4, 'd')",
            "42601",
            "the rows of VALUES differ in length",
            null,
        },
        .{
            "INSERT INTO t (id, name) VALUES (3)",
            "42601",
            "INSERT has more target columns than expressions",
            null,
        },
        .{
            "INSERT INTO t VALUES ('abc', 'x', 1)",
            "22P02",
            "invalid input syntax for type integer: \"abc\"",
            "'abc', 'x', 1)",
        },
        .{
            "INSERT INTO t VALUES (true, 'x', 1)",
            "42804",
            "column \"id\" is of type integer but expression is of type boolean",
            null,
        },
        .{
            "SELECT name * 2 FROM t",
            "42883",
            "operator does not exist: text * integer",
            "name * 2 FROM t",
        },
        .{
            "SELECT CASE WHEN t.id = 1 THEN name ELSE at END FROM t, u",
            "42804",
            "values that need one type have different ones, as in CASE, COALESCE, VALUES or UNION",
            null,
        },
        .{ "SELECT 1 LIMIT -1", "2201W", "LIMIT must not be negative", null },
        .{
            "SELECT 1 UNION SELECT 1, 2",
            "42601",
            "each UNION query must have the same number of columns",
            null,
        },
    });
}

test "a row that breaks a rule is named" {
    try expectFailures(&.{
        .{
            "INSERT INTO t VALUES (3, NULL, 5)",
            "23502",
            "null value in column \"name\" of relation \"t\" violates not-null constraint",
            null,
        },
        .{
            "INSERT INTO t VALUES (2, 'x', 5)",
            "23505",
            "duplicate key value violates unique constraint \"t_pkey\"",
            null,
        },
        .{
            "UPDATE t SET name = 'Ann' WHERE id = 2",
            "23505",
            "duplicate key value violates unique constraint \"t_name\"",
            null,
        },
        .{
            "INSERT INTO t VALUES (3, 'x', -5)",
            "23514",
            "new row for relation \"t\" violates check constraint \"t_price_check\"",
            null,
        },
        .{
            "INSERT INTO u VALUES (2, 7, NULL)",
            "23503",
            "insert or update on table \"u\" violates foreign key constraint \"u_t_id_fkey\"",
            null,
        },
        .{
            "DELETE FROM t WHERE id = 1",
            "23503",
            "update or delete on table \"t\" violates foreign key constraint \"u_t_id_fkey\" " ++
                "on table \"u\"",
            null,
        },
        .{
            "DROP TABLE t",
            "2BP01",
            "cannot drop table t because other objects depend on it",
            "t",
        },
        .{
            "INSERT INTO g (a, b) VALUES (1, 2)",
            "428C9",
            "cannot insert a non-DEFAULT value into column \"b\"",
            null,
        },
        .{
            "UPDATE v SET price = 100",
            "44000",
            "new row violates check option for view \"v\"",
            null,
        },
    });
}

test "the detail of an error says which values are in the way" {
    var session: Session = try .init(&tables);
    defer session.deinit();
    for ([_]struct { []const u8, []const u8 }{
        .{ "INSERT INTO t VALUES (2, 'x', 5)", "Key (id)=(2) already exists." },
        .{ "UPDATE t SET name = 'Ann' WHERE id = 2", "Key (name)=(Ann) already exists." },
        .{ "INSERT INTO u VALUES (2, 7, NULL)", "Key (t_id)=(7) is not present in table \"t\"." },
        .{ "DELETE FROM t WHERE id = 1", "Key (id)=(1) is still referenced from table \"u\"." },
        .{
            "DROP TABLE t",
            "constraint u_t_id_fkey on table u depends on table t\n" ++
                "view j depends on table t\nview v depends on table t",
        },
        .{ "INSERT INTO t VALUES (3, 'x', -5)", "Failing row contains (3, x, -5)." },
        .{ "UPDATE t SET name = NULL WHERE id = 1", "Failing row contains (1, null, 10)." },
        .{ "UPDATE v SET price = 100 WHERE id = 1", "Failing row contains (1, Ann, 100)." },
        .{ "SELECT nme FROM t", "" },
    }) |case| {
        const sql, const wanted = case;
        const found = try session.failureOf(sql);
        std.testing.expectEqualStrings(wanted, found.detail) catch |err| {
            std.debug.print("{s}\n", .{sql});
            return err;
        };
    }
}

test "the detail of a row that breaks a rule shows the start of long values" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER NOT NULL, ok BOOLEAN, at DATE, raw BYTEA, name TEXT)",
        "CREATE TABLE wide (a INTEGER NOT NULL, " ++ wide_columns ++ ")",
        "CREATE ROLE writer",
        "GRANT INSERT ON t TO writer",
    });
    defer session.deinit();
    const row = "(NULL, true, '2026-01-02', '\\x0102', repeat('한글', 40))";
    const shown = "Failing row contains (null, t, 2026-01-02, \\x0102, " ++
        "한글한글한글한글한글한글한글한글한글한글한...).";
    const found = try session.failureOf("INSERT INTO t VALUES " ++ row);
    try std.testing.expectEqualStrings(shown, found.detail);

    // A row of many long values is cut too, so that the names beside it have room.
    const wide = try session.failureOf("INSERT INTO wide (a) VALUES (NULL)");
    try std.testing.expect(std.mem.startsWith(u8, wide.detail, "Failing row contains (null, xxx"));
    try std.testing.expect(std.mem.endsWith(u8, wide.detail, ", ...)."));
    try std.testing.expectEqualStrings("wide", wide.object.table);
    try std.testing.expectEqualStrings("a", wide.object.column);

    // Who may not read the table is not shown what a default or a trigger has put into it.
    try session.run("SET ROLE writer");
    const hidden = try session.failureOf("INSERT INTO t (name) VALUES ('x')");
    try std.testing.expectEqualStrings("", hidden.detail);
}

const wide_columns = columns: {
    var text: []const u8 = "b0 TEXT DEFAULT repeat('x', 90)";
    for (1..30) |i| {
        text = text ++ std.fmt.comptimePrint(", b{d} TEXT DEFAULT repeat('x', 90)", .{i});
    }
    break :columns text;
};

test "LIMIT with two numbers is refused with what to write in its place" {
    var session: Session = try .init(&tables);
    defer session.deinit();
    const found = try session.failureOf("SELECT id FROM t ORDER BY id LIMIT 10, 5");
    try std.testing.expectEqualStrings("42601", found.sqlstate);
    try std.testing.expectEqualStrings("LIMIT #,# syntax is not supported", found.message);
    try std.testing.expectEqualStrings("Use separate LIMIT and OFFSET clauses.", found.hint);
}

test "a place in a text that the user has not written is left out" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER)",
        "CREATE TRIGGER r AFTER INSERT ON t FOR EACH ROW AS 'INSERT INTO gone VALUES (1)'",
    });
    defer session.deinit();
    const found = try session.failureOf("INSERT INTO t VALUES (1)");
    try std.testing.expectEqualStrings("relation \"gone\" does not exist", found.message);
    try std.testing.expectEqual(null, found.position);
}

test "a message is not the one of a statement before" {
    var session: Session = try .init(&.{});
    defer session.deinit();
    _ = try session.failureOf("SELECT a");
    const code = error.AnalysisError;
    const message = "column \"a\" does not exist";
    try std.testing.expectEqualStrings(message, session.db.failure(code).message);
    try session.run("SELECT 1");
    const general = failure.describe(code).message;
    try std.testing.expectEqualStrings(general, session.db.failure(code).message);
}

test "a long name fits into the message" {
    var session: Session = try .init(&.{});
    defer session.deinit();
    var sql: std.ArrayList(u8) = .empty;
    defer sql.deinit(allocator);
    try sql.appendSlice(allocator, "SELECT \"");
    for (0..900) |_| try sql.appendSlice(allocator, "한");
    try sql.appendSlice(allocator, "\"");
    const found = try session.failureOf(sql.items);
    try std.testing.expect(std.unicode.utf8ValidateSlice(found.message));
    try std.testing.expect(std.mem.startsWith(u8, found.message, "column \"한한"));
    try std.testing.expectEqual(8, found.position);
}

fn expectPlace(expected: []const u8, statement: []const u8, position: usize) !void {
    var buffer: [512]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try failure.writePlace(&writer, statement, position);
    try std.testing.expectEqualStrings(expected, writer.buffered());
}

test "the place is shown below its line" {
    try expectPlace(
        \\LINE 1: SELECT nme FROM t
        \\               ^
        \\
    , "SELECT nme FROM t", 7);
    try expectPlace(
        \\LINE 2:   nme
        \\          ^
        \\
    , "SELECT\n  nme\nFROM t", 9);
    // A character of Korean is two columns wide.
    try expectPlace(
        \\LINE 1: SELECT '한글', nme
        \\                       ^
        \\
    , "SELECT '한글', nme", 17);
    // The end of the text.
    try expectPlace(
        \\LINE 1: SELECT
        \\              ^
        \\
    , "SELECT", 6);
    const digits: [100]u8 = @splat('1');
    try expectPlace(
        "LINE 1: ..." ++ digits[0..50] ++ "x" ++ digits[0..29] ++ "...\n" ++
            @as([61]u8, @splat(' ')) ++ "^\n",
        digits ++ "x" ++ digits,
        100,
    );
}

test "statements that ended the process and have another message in PostgreSQL" {
    var session: Session = try .init(&tables);
    defer session.deinit();
    for ([_][]const u8{
        "SELECT id FROM t WHERE name IN ()",
        "SELECT name NOT IN () FROM t",
        "DELETE FROM t WHERE id IN ()",
    }) |sql| try session.expectError(error.ParseError, sql);
    try session.expect("SELECT count(*) FROM t", "2");

    try session.run("CREATE EXTENSION hstore");
    const sum = try session.failureOf("SELECT sum('a=>1'::hstore)");
    try std.testing.expectEqualStrings("function sum(hstore) does not exist", sum.message);
    try session.run("CREATE TYPE pair AS (a INTEGER, b TEXT)");
    const vector = try session.failureOf("SELECT * FROM oidvectorout(ARRAY[ROW(1, 'a')::pair])");
    try std.testing.expectEqualStrings("42883", vector.sqlstate);
}

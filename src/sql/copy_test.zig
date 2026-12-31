//! COPY with STDIN and STDOUT, checked against the answers of PostgreSQL 16. The one with files is
//! in `answer_test.zig`, and that of a client of the server in `protocol_test.zig`.

const std = @import("std");
const testing = std.testing;
const allocator = testing.allocator;

const copy = @import("copy.zig");
const Session = @import("answer_test.zig").Session;

fn copyIn(session: *Session, sql: []const u8, data: []const u8) !u64 {
    var reader: std.Io.Reader = .fixed(data);
    return session.db.copyFrom(sql, &reader);
}

fn expectOut(session: *Session, sql: []const u8, expected: []const u8) !void {
    errdefer std.log.err("{s}", .{sql});
    var output: std.Io.Writer.Allocating = .init(allocator);
    defer output.deinit();
    _ = try session.db.copyTo(sql, &output.writer);
    try testing.expectEqualStrings(expected, output.written());
}

const Failure = struct { sqlstate: []const u8, message: []const u8, context: []const u8 = "" };

fn expectFailure(session: *Session, sql: []const u8, data: []const u8, expected: Failure) !void {
    errdefer std.log.err("{s}", .{sql});
    const count = copyIn(session, sql, data);
    const failure = session.db.failure(if (count) |_| return error.DidNotFail else |err| err);
    try testing.expectEqualStrings(expected.message, failure.message);
    try testing.expectEqualStrings(expected.sqlstate, failure.sqlstate);
    try testing.expectEqualStrings(expected.context, failure.context);
}

const people = "CREATE TABLE people (id INTEGER GENERATED ALWAYS AS IDENTITY, name TEXT, " ++
    "born DATE, tags TEXT[], score NUMERIC(5, 2) DEFAULT 1.5, " ++
    "twice NUMERIC GENERATED ALWAYS AS (score * 2) STORED)";

test "COPY ... FROM STDIN takes the format of pg_dump" {
    var session = try Session.init(&.{people});
    defer session.deinit();
    const rows = "1\tone\t2024-01-02\t{a,\"b c\"}\t2.5\n" ++
        "2\ttab\\there\\\\\\n\t\\N\t\\N\t\\N\n" ++
        "3\t\t\\N\t{\"\\\\\"\"}\t0\n" ++
        "\\.\n" ++
        "nothing behind the end counts\n";
    try testing.expectEqual(3, try copyIn(&session, "COPY people FROM STDIN;", rows));
    try session.expect(
        "SELECT * FROM people",
        "1|one|2024-01-02|{a,\"b c\"}|2.50|5.00;" ++
            "2|tab\there\\\n|NULL|NULL|NULL|NULL;3||NULL|{\"\\\"\"}|0.00|0.00",
    );
    const some = "COPY people (name, id) FROM STDIN";
    try testing.expectEqual(1, try copyIn(&session, some, "four\t4"));
    try session.expect("SELECT * FROM people WHERE id = 4", "4|four|NULL|NULL|1.50|3.00");
    try testing.expectEqual(0, try copyIn(&session, some, ""));

    try expectOut(
        &session,
        "COPY people TO STDOUT",
        "1\tone\t2024-01-02\t{a,\"b c\"}\t2.50\n" ++
            "2\ttab\\there\\\\\\n\t\\N\t\\N\t\\N\n" ++
            "3\t\t\\N\t{\"\\\\\"\"}\t0.00\n" ++
            "4\tfour\t\\N\t\\N\t1.50\n",
    );
    try expectOut(
        &session,
        "COPY (SELECT id, name FROM people WHERE id IN (1, 4)) TO STDOUT (HEADER, DELIMITER '|')",
        "id|name\n1|one\n4|four\n",
    );
}

test "COPY FROM reads the names of tables and types into their numbers" {
    var session: Session = try .init(&.{"CREATE TABLE t (a REGCLASS, b REGTYPE)"});
    defer session.deinit();
    const count = try copyIn(&session, "COPY t FROM STDIN", "t\tinteger\npublic.t\t\\N\n");
    try testing.expectEqual(2, count);
    try session.expect("SELECT a, b, a::oid = 't'::regclass FROM t", "t|integer|t;t|NULL|t");
    try expectOut(&session, "COPY t TO STDOUT", "t\tinteger\nt\t\\N\n");
    try expectFailure(&session, "COPY t FROM STDIN", "nothing\tinteger\n", .{
        .sqlstate = "42P01",
        .message = "relation \"nothing\" does not exist",
        .context = "COPY t, line 1, column a: \"nothing\"",
    });
}

test "COPY reads back the names inside of arrays and rows" {
    var session: Session = try .init(&.{
        "CREATE TYPE pair AS (r REGCLASS, n INTEGER)",
        "CREATE TABLE t (a REGCLASS[], b pair, c pair[], d REGTYPE[])",
    });
    defer session.deinit();
    const rows = "{t,pg_class}\t(t,1)\t{\"(t,2)\",NULL}\t{integer}\n" ++
        "{}\t(,)\t\\N\t{{text},{date}}\n";
    try testing.expectEqual(2, try copyIn(&session, "COPY t FROM STDIN", rows));
    try expectOut(&session, "COPY t TO STDOUT", rows);
    const sql = "SELECT a[1] = 't'::regclass, (b).r::oid = 't'::regclass FROM t";
    try session.expect(sql, "t|t;NULL|NULL");
    try expectFailure(&session, "COPY t (a) FROM STDIN", "{nothing}\n", .{
        .sqlstate = "42P01",
        .message = "relation \"nothing\" does not exist",
        .context = "COPY t, line 1, column a: \"{nothing}\"",
    });
}

test "the options of a CSV" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, name TEXT, note TEXT)",
        "CREATE VIEW v AS SELECT id, name FROM t",
    });
    defer session.deinit();
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "(FORMAT csv)", "1,\"a \"\"b\"\"\",\n2,,\"\"\r\n", "" },
        .{ "(FORMAT csv)", "1,\"a \"\"b\"\"\",\n2,,\"\"\n", "1|a \"b\"|NULL;2|NULL|" },
        .{ "(FORMAT csv, HEADER)", "x,y\n1,a\nb,c\n", "" },
        .{ "WITH CSV HEADER", "x,y\n1,a,b\n", "1|a|b" },
        .{ "(FORMAT csv, HEADER match)", "id,name,note\n1,a,b\n", "1|a|b" },
        .{ "(FORMAT csv, DELIMITER ';', NULL 'none')", "1;none;\"none\"\n", "1|NULL|none" },
        .{ "(FORMAT csv, QUOTE '''', ESCAPE '|')", "1,'a|'b||c','d|e'", "1|a'b|c|d|e" },
        .{ "(FORMAT csv, FORCE_NOT_NULL (name), FORCE_NULL (note))", "1,,\"\"", "1||NULL" },
        .{ "CSV FORCE NOT NULL name, note", "1,,", "1||" },
        .{ "WITH DELIMITER AS ',' CSV NULL AS '-'", "-,a,-", "NULL|a|NULL" },
        // Up to version 17, psql sends the line that ends its input.
        .{ "(FORMAT csv)", "1,a,b\n\\.\n", "1|a|b" },
        .{ "(FORMAT csv)", "\\.\n", "" },
    };
    inline for (cases) |case| {
        const options, const data, const answer = case;
        errdefer std.log.err("{s}", .{options});
        try session.run("TRUNCATE t");
        const count = copyIn(&session, "COPY t FROM STDIN " ++ options, data);
        if (answer.len == 0) {
            if (count) |found| try testing.expectEqual(0, found) else |_| {}
        } else {
            _ = try count;
        }
        try session.expect("SELECT * FROM t", answer);
    }

    try session.run("TRUNCATE t");
    try session.run("INSERT INTO t VALUES (1, 'a,b', ''), (NULL, NULL, 'say \"x\"')");
    for ([_]struct { []const u8, []const u8 }{
        .{ "COPY t TO STDOUT (FORMAT csv)", "1,\"a,b\",\"\"\n,,\"say \"\"x\"\"\"\n" },
        .{ "COPY t TO STDOUT CSV HEADER", "id,name,note\n1,\"a,b\",\"\"\n,,\"say \"\"x\"\"\"\n" },
        .{ "COPY t (id) TO STDOUT (FORMAT csv, FORCE_QUOTE *)", "\"1\"\n\n" },
        .{ "COPY t TO STDOUT CSV FORCE QUOTE id", "\"1\",\"a,b\",\"\"\n,,\"say \"\"x\"\"\"\n" },
        .{ "COPY v TO STDOUT (FORMAT csv, DELIMITER '|', NULL '?')", "1|a,b\n?|?\n" },
        .{ "COPY (VALUES (1, 'x''y')) TO STDOUT (FORMAT csv, QUOTE '''')", "1,'x''y'\n" },
    }) |case| try expectOut(&session, case[0], case[1]);
}

test "the WHERE of COPY takes some of the rows" {
    var session = try Session.init(&.{people});
    defer session.deinit();
    const sql = "COPY people (id, name) FROM STDIN WHERE id > 1 AND name LIKE 'a%' OR twice > 5";
    try testing.expectEqual(1, try copyIn(&session, sql, "1\ta\n2\tb\n3\tab\n\\N\ta\n"));
    try session.expect("SELECT id, name FROM people", "3|ab");
    for ([_]struct { []const u8, []const u8, []const u8 }{
        .{ "nope = 1", "42703", "column \"nope\" does not exist" },
        .{ "id", "42804", "argument of WHERE must be type boolean, not type integer" },
        .{ "name = 1", "42883", "operator does not exist: text = integer" },
    }) |case| {
        const condition, const sqlstate, const message = case;
        var buffer: [100]u8 = undefined;
        const text = "COPY people (id) FROM STDIN WHERE {s}";
        const failing = try std.fmt.bufPrint(&buffer, text, .{condition});
        try expectFailure(&session, failing, "7", .{ .sqlstate = sqlstate, .message = message });
    }
    try session.expect("SELECT count(*) FROM people", "1");
}

test "an error tells the place in the data, and nothing stays" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, name VARCHAR(3) NOT NULL DEFAULT 'x', " ++
            "n INTEGER CHECK (n > 0))",
    });
    defer session.deinit();
    const text = "COPY t FROM STDIN";
    const table = "COPY t FROM STDIN (FORMAT csv)";
    const match = "COPY t FROM STDIN (FORMAT csv, HEADER match)";
    for ([_]struct { []const u8, []const u8, Failure }{
        .{ text, "1\ta\t1\nx\tb\t2\n", .{
            .sqlstate = "22P02",
            .message = "invalid input syntax for type integer: \"x\"",
            .context = "COPY t, line 2, column id: \"x\"",
        } },
        .{ text, "1\ta\n", .{
            .sqlstate = "22P04",
            .message = "missing data for column \"n\"",
            .context = "COPY t, line 1: \"1\ta\"",
        } },
        .{ text, "1\ta\\\nb\t1\n2\ta\t1\t1\n", .{
            .sqlstate = "22P04",
            .message = "extra data after last expected column",
            .context = "COPY t, line 3: \"2\ta\t1\t1\"",
        } },
        .{ text, "1\t\\N\t1\n", .{
            .sqlstate = "23502",
            .message = "null value in column \"name\" of relation \"t\" violates not-null " ++
                "constraint",
            .context = "COPY t, line 1: \"1\t\\N\t1\"",
        } },
        .{ text, "1\ta\t0\n", .{
            .sqlstate = "23514",
            .message = "new row for relation \"t\" violates check constraint \"t_n_check\"",
            .context = "COPY t, line 1: \"1\ta\t0\"",
        } },
        .{ text, "1\t\xff\t0\n", .{
            .sqlstate = "22021",
            .message = "invalid byte sequence for encoding \"UTF8\"",
            .context = "COPY t, line 1, column name",
        } },
        .{ text, "1\ta\\000\t0\n", .{
            .sqlstate = "22021",
            .message = "invalid byte sequence for encoding \"UTF8\"",
            .context = "COPY t, line 1, column name",
        } },
        .{ table, "1,a,1\n1,b,1\n", .{
            .sqlstate = "23505",
            .message = "duplicate key value violates unique constraint \"t_pkey\"",
            .context = "COPY t, line 2: \"1,b,1\"",
        } },
        .{ table, "1,a,1\n2,\"b\n,1\n", .{
            .sqlstate = "22P04",
            .message = "unterminated CSV quoted field",
            .context = "COPY t, line 2: \"2,\"b\"",
        } },
        .{ table, "1,a,1\n2,b,1\r\n", .{
            .sqlstate = "22P04",
            .message = "unquoted carriage return found in data",
            .context = "COPY t, line 2: \"2,b,1\"",
        } },
        .{ table, "1,a,1\r\n2,b,1\n", .{
            .sqlstate = "22P04",
            .message = "unquoted newline found in data",
            .context = "COPY t, line 2: \"2,b,1\"",
        } },
        .{ match, "id,n,name\n", .{
            .sqlstate = "22P04",
            .message = "column name mismatch in header line field 2: got \"n\", expected \"name\"",
            .context = "COPY t, line 1: \"id,n,name\"",
        } },
        .{ match, "id,name\n", .{
            .sqlstate = "22P04",
            .message = "wrong number of fields in header line: got 2, expected 3",
            .context = "COPY t, line 1: \"id,name\"",
        } },
    }) |case| {
        const sql, const data, const failure = case;
        try expectFailure(&session, sql, data, failure);
    }
    try session.expect("SELECT count(*) FROM t", "0");
}

test "what COPY refuses before it has data" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, name TEXT, twice INTEGER GENERATED ALWAYS AS (id * 2) STORED)",
    });
    defer session.deinit();
    for ([_]struct { []const u8, []const u8, []const u8 }{
        .{ "t FROM STDIN (FORMAT csv, FORMAT text)", "42601", "conflicting or redundant options" },
        .{ "t FROM STDIN (FORMAT xml)", "22023", "COPY format \"xml\" not recognized" },
        .{
            "t FROM STDIN (DELIMITER 'ab')",
            "0A000",
            "COPY delimiter must be a single one-byte character",
        },
        .{
            "t FROM STDIN (FORMAT csv, DELIMITER '\"')",
            "22023",
            "COPY delimiter and quote must be different",
        },
        .{
            "t FROM STDIN (FORMAT csv, NULL 'a,b')",
            "22023",
            "COPY delimiter character must not appear in the NULL specification",
        },
        .{ "t FROM STDIN (QUOTE '#')", "0A000", "COPY QUOTE requires CSV mode" },
        .{
            "t FROM STDIN (HEADER maybe)",
            "42601",
            "header requires a Boolean value or \"match\"",
        },
        .{ "t FROM STDIN (NOPE 1)", "42601", "option \"nope\" not recognized" },
        .{
            "t (id) FROM STDIN (FORMAT csv, FORCE_NULL (name))",
            "42P10",
            "FORCE_NULL column \"name\" not referenced by COPY",
        },
        .{ "nope FROM STDIN", "42P01", "relation \"nope\" does not exist" },
        .{ "t (nope) FROM STDIN", "42703", "column \"nope\" of relation \"t\" does not exist" },
        .{
            "t FROM STDIN (FORMAT binary)",
            "0A000",
            "only clients of the server have COPY in binary",
        },
    }) |case| {
        const rest, const sqlstate, const message = case;
        var buffer: [100]u8 = undefined;
        const sql = try std.fmt.bufPrint(&buffer, "COPY {s}", .{rest});
        try expectFailure(&session, sql, "", .{ .sqlstate = sqlstate, .message = message });
    }
    const failure = try session.failureOf("COPY t FROM '/nowhere/t.csv'");
    try testing.expectEqualStrings("58P01", failure.sqlstate);
    try testing.expectEqualStrings(
        "could not open file \"/nowhere/t.csv\" for reading: No such file or directory",
        failure.message,
    );
    // The database has no data for it.
    try session.expectError(error.AnalysisError, "COPY t FROM STDIN");
    try session.expectError(error.AnalysisError, "COPY t TO STDOUT");
}

test "COPY is one statement for foreign keys and triggers" {
    var session = try Session.init(&.{
        "CREATE TABLE tree (id INTEGER PRIMARY KEY, parent INTEGER REFERENCES tree)",
        "CREATE TABLE log (what TEXT)",
        "CREATE TRIGGER each_row AFTER INSERT ON tree FOR EACH ROW AS " ++
            "'INSERT INTO log SELECT ''row '' || count(*) FROM tree'",
        "CREATE TRIGGER once AFTER INSERT ON tree FOR EACH STATEMENT AS " ++
            "'INSERT INTO log VALUES (''done'')'",
    });
    defer session.deinit();
    // A row can come before the one that it needs.
    try testing.expectEqual(2, try copyIn(&session, "COPY tree FROM STDIN", "1\t2\n2\t\\N\n"));
    try session.expect("SELECT * FROM log", "row 2;row 2;done");
    try expectFailure(&session, "COPY tree FROM STDIN", "3\t1\n4\t5\n", .{
        .sqlstate = "23503",
        .message = "insert or update on table \"tree\" violates foreign key constraint " ++
            "\"tree_parent_fkey\"",
    });
    try session.expect("SELECT count(*) FROM tree", "2");
    try testing.expectEqual(0, try copyIn(&session, "COPY tree FROM STDIN", ""));
    try session.expect("SELECT count(*) FROM log WHERE what = 'done'", "2");

    // They still find the texts when all rows have been read.
    try session.run("CREATE TABLE people (name TEXT PRIMARY KEY, boss TEXT REFERENCES people)");
    const csv = "COPY people FROM STDIN (FORMAT csv)";
    const names = "\"Kim, A.\",\"Lee \"\"B\"\"\"\n\"Park, C.\",\"Kim, A.\"\n" ++
        "\"Lee \"\"B\"\"\",\"Park, C.\"\n";
    try testing.expectEqual(3, try copyIn(&session, csv, names));
    try session.run("TRUNCATE people");
    const text = "COPY people FROM STDIN";
    try testing.expectEqual(2, try copyIn(&session, text, "a\\tb\tc\\\\d\nc\\\\d\ta\\tb\n"));
}

test "data that is longer than a piece" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, n INTEGER REFERENCES t)",
        "INSERT INTO t VALUES (1000, 'x', NULL)",
    });
    defer session.deinit();
    for ([_]struct { sql: []const u8, delimiter: u8, null_text: []const u8 }{
        .{ .sql = "COPY t FROM STDIN", .delimiter = '\t', .null_text = "\\N" },
        .{ .sql = "COPY t FROM STDIN (FORMAT csv, HEADER)", .delimiter = ',', .null_text = "" },
    }, 0..) |case, round| {
        var data: std.Io.Writer.Allocating = .init(allocator);
        defer data.deinit();
        if (round == 1) try data.writer.writeAll("id,name,n\n");
        for (0..300) |i| {
            // Some rows are longer than a piece, and some point to one of a later piece.
            const id = round * 300 + i;
            try data.writer.print("{d}{c}", .{ id, case.delimiter });
            try data.writer.splatByteAll('y', if (i % 100 == 50) 500 else i % 7);
            const next = if (i % 2 == 0) id + 1 else null;
            try data.writer.writeByte(case.delimiter);
            if (next) |known| try data.writer.print("{d}\n", .{known});
            if (next == null) try data.writer.print("{s}\n", .{case.null_text});
        }
        errdefer std.log.err("{s}", .{case.sql});
        var upload: copy.Upload = undefined;
        try upload.open(&session.db, case.sql);
        defer upload.close();
        upload.load.piece_size = 100;
        var rest = data.written();
        while (rest.len > 0) {
            const count = @min(rest.len, 33);
            try upload.give(rest[0..count]);
            rest = rest[count..];
        }
        try testing.expect(upload.has_transaction);
        try testing.expectEqual(300, try upload.finish(&.{}));
        try testing.expect(session.db.current_txn == null);
    }
    try session.expect(
        "SELECT count(*), count(n), sum(length(name)), sum(n - id) FROM t",
        "601|300|4777|300",
    );

    // A failure in a later piece takes back those before it.
    var upload: copy.Upload = undefined;
    try upload.open(&session.db, "COPY t (id) FROM STDIN");
    upload.load.piece_size = 16;
    try upload.give("2000\n2001\n2002\n2003\n2004\n2005\n");
    try testing.expect(upload.has_transaction);
    const failure: ?anyerror = for (0..20) |_| {
        upload.give("nope\n") catch |err| break err;
    } else null;
    try testing.expectEqual(error.InvalidValue, failure.?);
    upload.close();
    try testing.expectEqualStrings(
        "COPY t, line 7, column id: \"nope\"",
        session.db.failure(failure.?).context,
    );
    try testing.expect(session.db.current_txn == null);
    try session.expect("SELECT count(*) FROM t", "601");
}

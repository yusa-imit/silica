//! Indexes with the values of expressions, and those that have only the rows that meet a condition.
//! Checked against the answers of PostgreSQL 16.

const std = @import("std");
const allocator = std.testing.allocator;

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;
const btree = @import("../storage/btree.zig");
const index_check = @import("index_check.zig");
const page_header_size = @import("../storage/page.zig").PAGE_HEADER_SIZE;

test "a unique index has only the rows that meet its condition" {
    var session = try Session.init(&.{
        "CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT, deleted_at DATE)",
        "CREATE UNIQUE INDEX users_email ON users (lower(email)) WHERE deleted_at IS NULL",
        "INSERT INTO users VALUES (1, 'Ann@x'), (2, 'bob@x'), (3, NULL), (4, NULL)",
    });
    defer session.deinit();
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO users VALUES (5, 'ANN@X')",
    );
    try session.run("INSERT INTO users VALUES (5, 'ANN@X', '2024-01-01'), (6, 'ann@x', " ++
        "'2024-01-02')");
    try session.expectError(
        error.UniqueConstraintViolation,
        "UPDATE users SET deleted_at = NULL WHERE id = 5",
    );
    try session.run("UPDATE users SET deleted_at = '2024-01-03' WHERE id = 1");
    try session.run("UPDATE users SET deleted_at = NULL WHERE id = 5");
    try session.expectError(
        error.UniqueConstraintViolation,
        "UPDATE users SET deleted_at = NULL",
    );
    try session.expect(
        "SELECT id FROM users WHERE lower(email) = 'ann@x' AND deleted_at IS NULL",
        "5",
    );
    try session.expect("SELECT id FROM users WHERE lower(email) = 'ann@x' ORDER BY id", "1;5;6");
    try session.run("DELETE FROM users WHERE lower(email) = 'ann@x' AND deleted_at IS NULL");
    try session.run("INSERT INTO users VALUES (7, 'aNN@x')");
    try session.expect(
        "SELECT id FROM users WHERE deleted_at IS NULL AND lower(email) = lower('ANN@x')",
        "7",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "CREATE UNIQUE INDEX all_of_them ON users (lower(email))",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "CREATE UNIQUE INDEX gone ON users ((deleted_at IS NULL)) WHERE id < 5",
    );
    try session.run("CREATE UNIQUE INDEX gone ON users (lower(email), (id % 2)) WHERE " ++
        "deleted_at IS NOT NULL");
    try session.expect(
        "SELECT id, email, deleted_at FROM users ORDER BY id",
        "1|Ann@x|2024-01-03;2|bob@x|NULL;3|NULL|NULL;4|NULL|NULL;6|ann@x|2024-01-02;7|aNN@x|NULL",
    );
}

test "ON CONFLICT names the expressions and the condition of an index" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT, b INTEGER, is_on BOOLEAN DEFAULT true)",
        "CREATE UNIQUE INDEX i ON t (lower(a), b) WHERE is_on",
        "CREATE UNIQUE INDEX j ON t ((b + 1)) WHERE b > 100",
        "INSERT INTO t VALUES (1, 'x', 1, true), (2, 'y', 1, true), (3, 'x', 1, false), " ++
            "(4, 'z', 200, true)",
    });
    defer session.deinit();
    try session.expect(
        "INSERT INTO t VALUES (5, 'X', 1) ON CONFLICT (b, lower(a)) WHERE is_on DO " ++
            "UPDATE SET a = 'n' || t.id RETURNING id, a",
        "1|n1",
    );
    try session.expect(
        "INSERT INTO t VALUES (5, 'Y', 1) ON CONFLICT (lower(a), b) WHERE is_on = true " ++
            "AND b > 0 DO NOTHING RETURNING id",
        "",
    );
    try session.expect(
        "INSERT INTO t VALUES (6, 'w', 200) ON CONFLICT ((b + 1)) WHERE b > 100 DO " ++
            "UPDATE SET a = excluded.a RETURNING id, a",
        "4|w",
    );
    try session.expect(
        "INSERT INTO t VALUES (6, 'Y', 1) ON CONFLICT DO NOTHING RETURNING id",
        "",
    );
    try session.expect(
        "INSERT INTO t VALUES (6, 'Y', 1, false) ON CONFLICT (lower(a), b) WHERE is_on " ++
            "DO NOTHING RETURNING id",
        "6",
    );
    try session.expectError(
        error.AnalysisError,
        "INSERT INTO t VALUES (7, 'Y', 1) ON CONFLICT (lower(a), b) DO NOTHING",
    );
    try session.expectError(
        error.AnalysisError,
        "INSERT INTO t VALUES (7, 'Y', 1) ON CONFLICT (a, b) WHERE is_on DO NOTHING",
    );
    try session.expectError(
        error.AnalysisError,
        "INSERT INTO t VALUES (7, 'Y', 1) ON CONFLICT (lower(a)) WHERE is_on DO NOTHING",
    );
    try session.expectError(
        error.AnalysisError,
        "INSERT INTO t VALUES (7, 'Y', 1) ON CONFLICT (upper(a), b) WHERE is_on DO NOTHING",
    );
    try session.expectError(
        error.AnalysisError,
        "INSERT INTO t VALUES (7, 'Y', 1) ON CONFLICT (lower(a), b) WHERE NOT is_on DO NOTHING",
    );
    try session.expect(
        "SELECT id, a, b, is_on FROM t ORDER BY id",
        "1|n1|1|t;2|y|1|t;3|x|1|f;4|w|200|t;6|Y|1|f",
    );
}

test "what CREATE INDEX refuses" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT, b INTEGER, c BOOLEAN)",
        "INSERT INTO t VALUES (1, 'x', 5, true)",
        "CREATE FUNCTION f(n INTEGER) RETURNS INTEGER LANGUAGE sql VOLATILE AS 'SELECT n " ++
            "+ count(*)::integer FROM t'",
    });
    defer session.deinit();
    try session.expectError(
        error.AnalysisError,
        "CREATE INDEX i ON t ((now() - '1 day'::interval))",
    );
    try session.expectError(error.AnalysisError, "CREATE INDEX i ON t (b) WHERE random() > 0.5");
    try session.expectError(error.AnalysisError, "CREATE INDEX i ON t (f(b))");
    try session.expectError(error.AnalysisError, "CREATE INDEX i ON t (sum(b))");
    try session.expectError(
        error.AnalysisError,
        "CREATE INDEX i ON t ((rank() OVER (ORDER BY b)))",
    );
    try session.expectError(error.AnalysisError, "CREATE INDEX i ON t (generate_series(1, b))");
    try session.expectError(error.TypeMismatch, "CREATE INDEX i ON t (b) WHERE b");
    try session.expectError(error.TypeMismatch, "CREATE INDEX i ON t (b) WHERE a || 'x'");
    try session.expectError(error.AnalysisError, "CREATE INDEX i ON t (lower(nope))");
    try session.expectError(error.AnalysisError, "CREATE INDEX i ON t (b) WHERE nope");
    try session.expectError(error.AnalysisError, "CREATE INDEX i ON t (b no_ops)");
    try session.expectError(error.AnalysisError, "CREATE INDEX i ON t (b text_ops)");
    try session.expectError(error.ParseError, "CREATE INDEX i ON t (b) WITH (nope = 1)");
    try session.expectError(error.ParseError, "CREATE INDEX i ON t (b + 1)");
    try session.expectError(error.ParseError, "CREATE INDEX i ON t (b::text)");
    try session.expectError(error.ParseError, "CREATE INDEX i ON t ('x')");
    try session.expectError(error.ParseError, "CREATE INDEX i ON t (b) WHERE");
    try session.expectError(error.DivisionByZero, "CREATE INDEX i ON t ((10 / (b - 5)))");
    try session.run("CREATE INDEX i ON t ((10 / b)) WHERE b <> 0");
    try session.run("INSERT INTO t (id, b) VALUES (2, 0), (3, NULL)");
    try session.run("CREATE INDEX j ON t ((1 / (b - 7)))");
    try session.expectError(error.DivisionByZero, "INSERT INTO t (id, b) VALUES (4, 7)");
    try session.expectError(error.DivisionByZero, "UPDATE t SET b = 7 WHERE id = 1");
    try session.expect("SELECT id, b FROM t ORDER BY id", "1|5;2|0;3|NULL");
}

test "an index with expressions stays right when its table changes" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT, b INTEGER, c BOOLEAN)",
        "INSERT INTO t VALUES (1, 'x', 1, true), (2, 'Y', 2, false), (3, NULL, NULL, NULL)",
        "CREATE UNIQUE INDEX i ON t (lower(t.a), b) WHERE public.t.c",
        "CREATE UNIQUE INDEX j ON t ((b * 2 - id))",
    });
    defer session.deinit();
    try session.run("ALTER TABLE t RENAME COLUMN a TO \"A a\"");
    try session.run("ALTER TABLE t RENAME TO u");
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO u VALUES (4, 'X', 1, true)",
    );
    try session.run("ALTER TABLE u ADD COLUMN d INTEGER DEFAULT 7");
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO u VALUES (4, 'X', 1, true)",
    );
    try session.run("ALTER TABLE u ALTER COLUMN b TYPE BIGINT");
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO u VALUES (4, 'X', 1, true)",
    );
    try session.run("INSERT INTO u VALUES (4, 'X', 1, false)");
    try session.expectError(error.UniqueConstraintViolation, "UPDATE u SET c = true");
    try session.expect("SELECT id FROM u WHERE b * 2 - id = 2", "2");
    try session.run("ALTER TABLE u DROP COLUMN d");
    try session.expect("SELECT id FROM u WHERE b * 2 - id = 2", "2");
    try session.run("CREATE TABLE v (LIKE u INCLUDING ALL)");
    try session.run("INSERT INTO v SELECT * FROM u");
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO v VALUES (5, 'X', 1, true)",
    );
    try session.run("ALTER TABLE u DROP COLUMN c");
    try session.run("INSERT INTO u VALUES (5, 'x', 1)");
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO u VALUES (6, 'z', 1), (7, 'z', NULL), (4 + 4, 'z', 5), (10, 'z', 6)",
    );
    try session.run("TRUNCATE u");
    try session.run("INSERT INTO u VALUES (1, 'x', 1)");
    try session.run("REINDEX TABLE v");
    try session.expect("SELECT id FROM v WHERE lower(\"A a\") = 'x' AND b = 1 AND c", "1");
}

test "an index with a label of an enum keeps up with the type" {
    var session = try Session.init(&.{
        "CREATE TYPE state AS ENUM ('new', 'done')",
        "CREATE TABLE t (id INTEGER, s state, n INTEGER)",
        "CREATE UNIQUE INDEX i ON t (n) WHERE s = 'new'",
        "CREATE INDEX j ON t ((s > 'new'::state))",
        "INSERT INTO t VALUES (1, 'new', 1), (2, 'done', 1)",
    });
    defer session.deinit();
    try session.run("ALTER TYPE state RENAME VALUE 'new' TO 'open'");
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO t VALUES (3, 'open', 1)",
    );
    try session.run("ALTER TYPE state RENAME TO phase");
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO t VALUES (3, 'open', 1)",
    );
    try session.run("INSERT INTO t VALUES (3, 'done', 1)");
    try session.expect("SELECT id FROM t WHERE n = 1 AND s = 'open'", "1");
    try session.expect("SELECT id FROM t WHERE (s > 'open') = true ORDER BY id", "2;3");
    try session.run("DROP TYPE phase CASCADE");
    try session.run("INSERT INTO t VALUES (4, 1)");
}

/// The index that a query reads, as the root page of its scan says.
fn usedIndex(session: *Session, sql: []const u8) !?[]const u8 {
    var result = try session.db.execSQL(sql);
    defer result.close(allocator);
    const operators = result._ops.?;
    const root = if (operators.index_scan) |scan|
        scan.entries.tree.root_page_id
    else if (operators.gin_index_scan) |scan|
        scan.index_root_page_id
    else
        return null;
    const table = try session.db.catalog.getTable("t");
    defer table.deinit(allocator);
    for (table.indexes) |*index| {
        if (index.root_page_id == root) return try allocator.dupe(u8, index.index_name);
    }
    return error.TestUnexpectedResult;
}

test "a condition finds the index of its expression, and the one whose rows are enough" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, a TEXT, n INTEGER, b BOOLEAN, d DATE, m NUMERIC)",
        "CREATE INDEX lower_a ON t (lower(a))",
        "CREATE INDEX next_n ON t ((n + 1), d)",
        "CREATE INDEX some_id ON t (id) WHERE b",
        "CREATE INDEX some_d ON t (d) WHERE n IN (1, 2) AND a IS NOT NULL",
        "CREATE INDEX some_m ON t (m) WHERE m > 1.0",
        "CREATE INDEX not_b ON t (n) WHERE NOT b OR d IS NULL",
        "INSERT INTO t SELECT i, 'A' || i % 3, i % 4, i % 2 = 0, NULL, i " ++
            "FROM generate_series(1, 9) i",
    });
    defer session.deinit();
    const Case = struct { []const u8, ?[]const u8 };
    for ([_]Case{
        .{ "SELECT id FROM t WHERE lower(a) = 'a1'", "lower_a" },
        .{ "SELECT id FROM t x WHERE 'a1' = lower(x.a) AND id > 1", "lower_a" },
        .{ "SELECT id FROM t WHERE LOWER((a)) = lower('A1')", "lower_a" },
        .{ "SELECT id FROM t WHERE upper(a) = 'A1'", null },
        .{ "SELECT id FROM t WHERE a = 'A1'", null },
        .{ "SELECT id FROM t WHERE lower(a) = a", null },
        .{ "SELECT id FROM t WHERE n + 1 = 3", "next_n" },
        .{ "SELECT id FROM t WHERE 1 + n = 3", null },
        .{ "SELECT id FROM t WHERE n + 1 = 3 AND d = current_date", "next_n" },
        .{ "SELECT id FROM t WHERE id = 4", null },
        .{ "SELECT id FROM t WHERE id = 4 AND b", "some_id" },
        .{ "SELECT id FROM t WHERE id = 4 AND b = true", "some_id" },
        .{ "SELECT id FROM t WHERE id = 4 AND NOT b", null },
        .{ "SELECT id FROM t WHERE id = 4 AND b IS NOT NULL", null },
        .{ "SELECT id FROM t WHERE d = '2024-01-01' AND n = 1 AND a = 'A1'", "some_d" },
        .{ "SELECT id FROM t WHERE d = '2024-01-01' AND n = 1 AND a > 'A1'", "some_d" },
        .{ "SELECT id FROM t WHERE d = '2024-01-01' AND n IN (1, 2) AND a LIKE 'A%'", "some_d" },
        .{ "SELECT id FROM t WHERE d = '2024-01-01' AND n = 3 AND a = 'A1'", null },
        .{ "SELECT id FROM t WHERE d = '2024-01-01' AND n = 1", null },
        .{ "SELECT id FROM t WHERE d = '2024-01-01' AND n = 1 AND coalesce(a, 'x') = 'x'", null },
        .{ "SELECT id FROM t WHERE m = 2 AND m > 1.0", "some_m" },
        .{ "SELECT id FROM t WHERE m = 2", "some_m" },
        .{ "SELECT id FROM t WHERE m = 1", null },
        .{ "SELECT id FROM t WHERE n = 3 AND b = false", "not_b" },
        .{ "SELECT id FROM t WHERE n = 3 AND d IS NULL", "not_b" },
        .{ "SELECT id FROM t WHERE n = 3 AND b", null },
    }) |case| {
        const sql, const expected = case;
        errdefer std.log.err("{s}", .{sql});
        const used = try usedIndex(&session, sql);
        defer if (used) |name| allocator.free(name);
        try std.testing.expectEqualDeep(expected, used);
    }
}

test "a condition with other limits than the index" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, n INTEGER, state TEXT, w NUMERIC(6, 2))",
        "INSERT INTO t SELECT i, nullif(i % 50, 0), 's' || i % 4, i / 4.0 " ++
            "FROM generate_series(1, 2000) AS i",
        "CREATE INDEX above ON t (id) WHERE n > 10",
        "CREATE INDEX other ON t (id) WHERE state <> 's2'",
        "CREATE INDEX within ON t (id) WHERE w BETWEEN 10 AND 100",
        "CREATE INDEX listed ON t (id) WHERE n IN (3, 5, 7)",
    });
    defer session.deinit();
    for ([_]struct { []const u8, ?[]const u8 }{
        .{ "n > 10", "above" },
        .{ "n > 11", "above" },
        .{ "11 <= n", "above" },
        .{ "n >= 10", null },
        .{ "n > 9", null },
        .{ "n < 11", null },
        .{ "n = 12", "above" },
        .{ "n IN (12, 13)", "above" },
        .{ "n IN (10, 13)", null },
        .{ "n = ANY ('{12,13}')", "above" },
        .{ "n BETWEEN 11 AND 12", "above" },
        .{ "n > 10.5", null }, // It is not looked at as 11.
        .{ "n IS NOT NULL", null },
        .{ "n IS NULL", null },
        .{ "n > (SELECT 20)", "above" },
        .{ "state = 's1'", "other" },
        .{ "state IN ('s1', 's3')", "other" },
        .{ "state IN ('s1', 's2')", null },
        .{ "state > 's2'", "other" },
        .{ "state >= 's2'", null },
        .{ "state < 's2'", "other" },
        .{ "state LIKE 's1%'", null },
        .{ "(state = 's1' OR state IS NULL)", null },
        .{ "w = 50.25", "within" },
        .{ "w > 10 AND w < 11", "within" },
        .{ "w >= 10 AND w <= 100", "within" },
        .{ "w >= 10", null },
        .{ "w BETWEEN 9 AND 20", null },
        .{ "n = 5", "listed" },
        .{ "n IN (7, 3)", "listed" },
        .{ "n IN (3, 4)", null },
        .{ "n > 3 AND n < 5", null },
    }) |case| {
        errdefer std.log.err("{s}", .{case[0]});
        var buffer: [200]u8 = undefined;
        const query = "SELECT id FROM t WHERE {s} BETWEEN 201 AND 215 AND {s} ORDER BY id";
        const sql = try std.fmt.bufPrint(&buffer, query, .{ "id", case[0] });
        const used = try usedIndex(&session, sql);
        defer if (used) |name| allocator.free(name);
        try std.testing.expectEqualDeep(case[1], used);

        const found = try session.answerOf(sql);
        defer allocator.free(found);
        const plain = try std.fmt.bufPrint(&buffer, query, .{ "id + 0", case[0] });
        try session.expect(plain, found);
    }
}

test "a GIN index of an expression, for some rows, and in an AND" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER, body TEXT, j JSONB, b BOOLEAN)",
        "CREATE INDEX words ON t USING gin (to_tsvector('english', body))",
        "CREATE INDEX keys ON t USING gin (j jsonb_path_ops) WHERE b",
        "INSERT INTO t VALUES (1, 'big cats', '{\"a\": 1}', true)",
        "INSERT INTO t VALUES (2, 'a cat', '{\"a\": 1}', false)",
        "INSERT INTO t VALUES (3, 'dogs', '{\"a\": 2}', true), (4, NULL, NULL, NULL)",
    });
    defer session.deinit();
    for ([_]struct { []const u8, []const u8, ?[]const u8 }{
        .{ "to_tsvector('english', body) @@ to_tsquery('english', 'cat')", "1;2", "words" },
        .{ "id > 1 AND to_tsvector('english', body) @@ to_tsquery('cat')", "2", "words" },
        .{ "to_tsvector('english', upper(body)) @@ to_tsquery('english', 'cat')", "1;2", null },
        .{ "j @> '{\"a\": 1}'", "1;2", null },
        .{ "j @> '{\"a\": 1}' AND b", "1", "keys" },
        .{ "b AND j @> '{}'", "1;3", null },
    }) |case| {
        errdefer std.log.err("{s}", .{case[0]});
        var buffer: [200]u8 = undefined;
        const query = "SELECT id FROM t WHERE {s} ORDER BY id";
        const sql = try std.fmt.bufPrint(&buffer, query, .{case[0]});
        try session.expect(sql, case[1]);
        const used = try usedIndex(&session, sql);
        defer if (used) |name| allocator.free(name);
        try std.testing.expectEqualDeep(case[2], used);
    }
    try session.run("UPDATE t SET b = NOT b, body = body || ' and dogs'");
    try session.expect("SELECT id FROM t WHERE j @> '{\"a\": 1}' AND b", "2");
    try session.expect(
        "SELECT id FROM t WHERE to_tsvector('english', body) @@ to_tsquery('english', 'dog')",
        "1;2;3",
    );
}

test "the indexes have what their rules say after many changes" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT, n INTEGER, b BOOLEAN)",
        "CREATE INDEX t1 ON t (lower(a), n) WHERE b",
        "CREATE UNIQUE INDEX t2 ON t ((id + n)) WHERE n > 3",
        "CREATE INDEX t3 ON t (n) INCLUDE (a) WHERE a IS NOT NULL",
        "CREATE INDEX t4 ON t USING gin (string_to_array(a, 'x')) WHERE NOT b",
    });
    defer session.deinit();
    var random_state: std.Random.DefaultPrng = .init(std.testing.random_seed);
    const random = random_state.random();
    for (0..400) |_| {
        const id = random.uintLessThan(u8, 40);
        const n = random.uintLessThan(u8, 8);
        const texts = [_][]const u8{ "NULL", "'Ax1'", "'ax2'", "'Bxxb'" };
        const text = texts[random.uintLessThan(usize, texts.len)];
        const truth = ([_][]const u8{ "NULL", "true", "false" })[random.uintLessThan(usize, 3)];
        var buffer: [200]u8 = undefined;
        const sql = try switch (random.uintLessThan(u8, 8)) {
            0, 1, 2 => std.fmt.bufPrint(
                &buffer,
                "INSERT INTO t VALUES ({d}, {s}, {d}, {s}) ON CONFLICT DO NOTHING",
                .{ id, text, n, truth },
            ),
            3 => std.fmt.bufPrint(
                &buffer,
                "INSERT INTO t VALUES ({d}, {s}, {d}, {s}) ON CONFLICT ((id + n)) WHERE n > 3 " ++
                    "DO UPDATE SET n = t.n - 1",
                .{ id, text, n, truth },
            ),
            4 => std.fmt.bufPrint(&buffer, "UPDATE t SET n = n + 1 WHERE n = {d}", .{n}),
            5 => std.fmt.bufPrint(&buffer, "UPDATE t SET b = {s} WHERE id = {d}", .{ truth, id }),
            6 => std.fmt.bufPrint(&buffer, "UPDATE t SET a = {s} WHERE n = {d}", .{ text, n }),
            else => std.fmt.bufPrint(&buffer, "DELETE FROM t WHERE id = {d}", .{id}),
        };
        var result = session.db.execSQL(sql) catch |err| {
            try std.testing.expectEqual(error.UniqueConstraintViolation, err);
            continue;
        };
        result.close(allocator);
        _ = try index_check.expectIndexesMatchTable(&session.db, "t");
    }
}

test "pg_catalog says what the indexes have" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT, \"B b\" INTEGER, d DATE, j JSONB)",
        "CREATE UNIQUE INDEX one ON t (lower(a), (\"B b\" + 1) DESC, d NULLS FIRST) " ++
            "INCLUDE (id) WHERE a IS NOT NULL",
        "CREATE INDEX ON t (a text_pattern_ops, d DESC NULLS LAST)",
        "CREATE INDEX ON t USING gin (j jsonb_path_ops) WHERE \"B b\" = 1",
        "CREATE INDEX ON t (lower(a), upper(a), (id + 1)) WITH (fillfactor = 70)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT c.relname, x.indkey::text, x.indnatts, x.indnkeyatts, x.indoption::text, " ++
            "x.indexprs IS NULL, x.indpred IS NULL, x.indisunique " ++
            "FROM pg_index x JOIN pg_class c ON c.oid = x.indexrelid " ++
            "WHERE x.indrelid = 't'::regclass ORDER BY 1",
        "one|0 0 4 1|4|3|0 3 2|f|f|t;" ++
            "t_a_d_idx|2 4|2|2|0 1|t|t|f;" ++
            "t_j_idx|5|1|1|0|t|f|f;" ++
            "t_lower_upper_expr_idx|0 0 0|3|3|0 0 0|f|t|f;" ++
            "t_pkey|1|1|1|0|t|t|t",
    );
    try session.expect(
        "SELECT indexdef FROM pg_indexes WHERE indexname IN ('one', 't_a_d_idx') " ++
            "ORDER BY indexname",
        "CREATE UNIQUE INDEX one ON public.t USING btree " ++
            "(lower(a), ((\"B b\" + 1)) DESC, d NULLS FIRST) INCLUDE (id) WHERE (a IS NOT NULL);" ++
            "CREATE INDEX t_a_d_idx ON public.t USING btree " ++
            "(a text_pattern_ops, d DESC NULLS LAST)",
    );
    try session.expect(
        "SELECT pg_get_indexdef('one'::regclass, 1, true), " ++
            "pg_get_indexdef('one'::regclass, 3, true), " ++
            "pg_get_indexdef('one'::regclass, 4, true)",
        "lower(a)|d|id",
    );
    try session.expect(
        "SELECT attname, attnum FROM pg_attribute " ++
            "WHERE attrelid = 't_lower_upper_expr_idx'::regclass ORDER BY attnum",
        "lower|1;upper|2;expr|3",
    );
}

test "the rules of a table that names itself in them follow its new name" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (a INTEGER CHECK (t.a > 0), b INTEGER, CHECK (public.t.b > t.a), " ++
            "c INTEGER GENERATED ALWAYS AS (t.b * 2) STORED)",
        "ALTER TABLE t RENAME TO u",
        "ALTER TABLE u ALTER COLUMN a TYPE BIGINT",
        "CREATE TABLE v (LIKE u INCLUDING ALL)",
        "INSERT INTO u VALUES (1, 2)",
        "INSERT INTO v VALUES (3, 4)",
    });
    defer session.deinit();
    try session.expect("SELECT c FROM u UNION ALL SELECT c FROM v", "4;8");
    try session.expectError(error.CheckConstraintViolation, "INSERT INTO u VALUES (0, 2)");
    try session.expectError(error.CheckConstraintViolation, "INSERT INTO v VALUES (3, 2)");
}

test "a GIN index finds elements that are equal but look different" {
    var session: Session = try .init(&.{
        "CREATE TYPE mood AS ENUM ('sad', 'ok')",
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n NUMERIC[], d DOUBLE PRECISION[], m mood[], " ++
            "i INTERVAL[])",
        "CREATE INDEX by_n ON t USING gin (n)",
        "CREATE INDEX by_d ON t USING gin (d)",
        "CREATE INDEX by_m ON t USING gin (m)",
        "CREATE INDEX by_i ON t USING gin (i)",
        "INSERT INTO t VALUES (1, '{1.0,2.50}', '{0}', '{ok,NULL}', '{24:00:00}'), " ++
            "(2, '{1,2.5}', '{-0}', '{ok,sad}', '{1 day}')",
    });
    defer session.deinit();
    for ([_][3][]const u8{
        .{ "n @> '{1.00}'", "2", "by_n" },
        .{ "d @> '{0}'", "2", "by_d" },
        .{ "m @> '{ok}'", "2", "by_m" },
        .{ "m @> '{ok,sad}'", "1", "by_m" },
        .{ "m @> '{NULL}'", "0", "by_m" },
        .{ "i @> '{1 day}'", "2", "by_i" },
    }) |case| {
        errdefer std.log.err("{s}", .{case[0]});
        var buffer: [100]u8 = undefined;
        const count = "SELECT count(*) FROM t WHERE {s}";
        try session.expect(try std.fmt.bufPrint(&buffer, count, .{case[0]}), case[1]);
        const rows = "SELECT id FROM t WHERE {s}";
        const used = try usedIndex(&session, try std.fmt.bufPrint(&buffer, rows, .{case[0]}));
        defer allocator.free(used.?);
        try std.testing.expectEqualStrings(case[2], used.?);
    }
    _ = try index_check.expectIndexesMatchTable(&session.db, "t");
}

test "a GIN index has room for all elements" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER[], j JSONB, w TEXT)",
        "CREATE INDEX by_a ON t USING gin (a)",
        "CREATE INDEX by_j ON t USING gin (j)",
        "CREATE INDEX by_w ON t USING gin (to_tsvector('english', w))",
        "INSERT INTO t SELECT i, ARRAY[i, i % 7, i % 100], " ++
            "jsonb_build_object('id', i, 'k' || i % 50, i % 3), 'word' || i || ' and' || i % 9 " ++
            "FROM generate_series(1, 2000) i",
    });
    defer session.deinit();
    for ([_][3][]const u8{
        .{ "a @> ARRAY[1500]", "1", "by_a" },
        .{ "a @> ARRAY[99, 5]", "3", "by_a" },
        .{ "j @> '{\"k7\": 1}'", "14", "by_j" },
        .{ "j @> '{\"id\": 77}' AND id > 5", "1", "by_j" },
        .{ "to_tsvector('english', w) @@ to_tsquery('english', 'word77')", "1", "by_w" },
        .{ "to_tsvector('english', w) @@ to_tsquery('english', 'and3 & word30')", "1", "by_w" },
    }) |case| {
        errdefer std.log.err("{s}", .{case[0]});
        var buffer: [200]u8 = undefined;
        const query = "SELECT count(*) FROM t WHERE {s}";
        try session.expect(try std.fmt.bufPrint(&buffer, query, .{case[0]}), case[1]);
        const rows = "SELECT id FROM t WHERE {s}";
        const used = try usedIndex(&session, try std.fmt.bufPrint(&buffer, rows, .{case[0]}));
        defer allocator.free(used.?);
        try std.testing.expectEqualStrings(case[2], used.?);
    }
    try session.run("UPDATE t SET a = a || 5000 WHERE id % 2 = 0");
    try session.run("DELETE FROM t WHERE id % 3 = 0");
    try session.expect("SELECT count(*) FROM t WHERE a @> ARRAY[5000]", "667");
    _ = try index_check.expectIndexesMatchTable(&session.db, "t");
}

test "a GIN index of Silica 2.0 is built again with the first change of its table" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER[])",
        "CREATE INDEX i ON t USING gin (a)",
        "INSERT INTO t VALUES (1, '{1,2}'), (2, '{2,3}'), (3, NULL)",
    });
    defer session.deinit();
    const root = root: {
        const table = try session.db.catalog.getTable("t");
        defer table.deinit(allocator);
        break :root table.findIndex("a").?.root_page_id;
    };
    for ([_]struct { []const u8, []const u8 }{
        .{ "INSERT INTO t VALUES (4, '{3}')", "2;4" },
        .{ "UPDATE t SET a = '{1,3}' WHERE id = 1", "1;2;4" },
        .{ "DELETE FROM t WHERE id = 2", "1;4" },
        .{ "REINDEX INDEX i", "1;4" },
    }) |change| {
        try makeOld(&session, root);
        const query = "SELECT * FROM t WHERE a @> ARRAY[3]";
        try std.testing.expectEqual(null, try usedIndex(&session, query));
        try session.run(change[0]);
        try session.expect("SELECT id FROM t WHERE a @> ARRAY[3] ORDER BY id", change[1]);
        allocator.free((try usedIndex(&session, query)).?);
        _ = try index_check.expectIndexesMatchTable(&session.db, "t");
    }
}

/// Give an index the form of Silica 2.0, with one element.
fn makeOld(session: *Session, root_page_id: u32) !void {
    const pages = session.db.pages;
    try session.db.beginWriting();
    {
        const root = try pages.edit(root_page_id);
        defer pages.releaseEdit(root);
        btree.initLeafPage(root.data, pages.page_size, root_page_id);
        const list = root.data[page_header_size..];
        std.mem.writeInt(u16, list[0..2], 1, .little);
        std.mem.writeInt(u32, list[6..10], 1, .little);
    }
    try session.db.commitTransaction();
}

test "a function of the user that an index calls can fail" {
    var session = try Session.init(&.{
        "CREATE TABLE t (n INTEGER)",
        "CREATE FUNCTION small (n INTEGER) RETURNS INTEGER IMMUTABLE LANGUAGE plpgsql AS $$ " ++
            "BEGIN IF n > 9 THEN RAISE EXCEPTION '% is large', n USING ERRCODE = '22003'; " ++
            "END IF; RETURN n; END $$",
        "CREATE INDEX ON t (small(n))",
        "INSERT INTO t VALUES (1), (2)",
    });
    defer session.deinit();
    for ([_][]const u8{
        "INSERT INTO t VALUES (3), (10)",
        "UPDATE t SET n = n * 10",
    }) |sql| {
        const why = try session.failureOf(sql);
        try std.testing.expectEqualStrings("22003", why.sqlstate);
        try std.testing.expectEqualStrings("10 is large", why.message);
    }
    try session.expect("SELECT n FROM t WHERE small(n) = 2", "2");
}

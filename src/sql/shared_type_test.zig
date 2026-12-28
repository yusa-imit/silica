//! Values that share a place, such as the arguments of COALESCE or both sides of a UNION, have one
//! type. Checked against the answers of PostgreSQL 16.

const answer_test = @import("answer_test.zig");
const Value = @import("executor.zig").Value;
const Session = answer_test.Session;

const setup = [_][]const u8{
    "CREATE TABLE t (id INTEGER, n INTEGER, m NUMERIC, r REAL, d DATE, ts TIMESTAMP, s TEXT, " ++
        "b BOOLEAN, i INTERVAL, a INTEGER[])",
    "INSERT INTO t VALUES " ++
        "(1, 5, 1.5, 0.5, '2024-05-01', '2024-05-01 10:00', 'x', TRUE, '1 day', '{1,2}'), " ++
        "(2, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL), " ++
        "(3, 10, 10, 2, '2023-01-01', '2023-01-01', '9', FALSE, '2 days', '{}')",
};

fn expectAnswers(cases: []const struct { []const u8, anyerror![]const u8 }) !void {
    var session: Session = try .init(&setup);
    defer session.deinit();
    for (cases) |case| {
        if (case[1]) |rows|
            try session.expect(case[0], rows)
        else |err|
            try session.expectError(err, case[0]);
    }
}

test "a text of the statement gets the type of the values beside it" {
    try expectAnswers(&.{
        .{
            "SELECT greatest(d, '2024-01-01') FROM t ORDER BY id",
            "2024-05-01;2024-01-01;2024-01-01",
        },
        .{ "SELECT least(d, '2024-01-01') FROM t ORDER BY id", "2024-01-01;2024-01-01;2023-01-01" },
        .{
            "SELECT coalesce(d, '2024-01-01') FROM t ORDER BY 1",
            "2023-01-01;2024-01-01;2024-05-01",
        },
        .{ "SELECT max(coalesce(d, '2024-01-01')) FROM t", "2024-05-01" },
        .{ "SELECT id FROM t WHERE coalesce(d, '2024-01-01') > '2023-06-01' ORDER BY id", "1;2" },
        .{ "SELECT count(*) FROM t WHERE greatest(d, '2024-01-01') = d", "1" },
        .{
            "SELECT coalesce(d, '2025-01-01') AS k, count(*) FROM t GROUP BY k ORDER BY k",
            "2023-01-01|1;2024-05-01|1;2025-01-01|1",
        },
        .{ "SELECT id FROM t ORDER BY coalesce(d, '2025-01-01') DESC", "2;1;3" },
        .{
            "SELECT id, row_number() OVER (ORDER BY coalesce(d, '2000-01-01')) FROM t ORDER BY " ++
                "id",
            "1|3;2|1;3|2",
        },
        .{
            "SELECT greatest(ts, '2024-05-01 9:00') FROM t ORDER BY id",
            "2024-05-01 10:00:00;2024-05-01 09:00:00;2024-05-01 09:00:00",
        },
        .{ "SELECT least(i, '30 hours') FROM t ORDER BY id", "1 day;30:00:00;30:00:00" },
        .{ "SELECT coalesce(n, '7') + 1 FROM t ORDER BY id", "6;8;11" },
        .{ "SELECT greatest(n, '7') FROM t ORDER BY id", "7;7;10" },
        .{ "SELECT id FROM t WHERE coalesce(b, 'yes') ORDER BY id", "1;2" },
        .{ "SELECT coalesce(a, '{7}') FROM t ORDER BY id", "{1,2};{7};{}" },
        .{
            "SELECT ARRAY[d, '2024-1-1'] FROM t ORDER BY id",
            "{2024-05-01,2024-01-01};{NULL,2024-01-01};{2023-01-01,2024-01-01}",
        },
        .{ "SELECT ARRAY[n, '7'] FROM t ORDER BY id", "{5,7};{NULL,7};{10,7}" },
        .{
            "SELECT CASE WHEN n IS NULL THEN '2024-01-01' ELSE d END FROM t ORDER BY 1",
            "2023-01-01;2024-01-01;2024-05-01",
        },
        .{ "SELECT coalesce((SELECT d FROM t WHERE id = 2), '2024-7-1')", "2024-07-01" },
        .{
            "SELECT id, lag(d, 1, '1999-1-1') OVER (ORDER BY id) FROM t ORDER BY id",
            "1|1999-01-01;2|2024-05-01;3|NULL",
        },
        .{
            "SELECT id, lead(s, 1, 'end') OVER (ORDER BY id) FROM t ORDER BY id",
            "1|NULL;2|9;3|end",
        },
        .{
            "SELECT max(x) FROM (SELECT d AS x FROM t UNION ALL SELECT '2025-01-01') q",
            "2025-01-01",
        },
        .{ "SELECT x + 1 FROM (SELECT '1' AS x UNION ALL SELECT 2) q ORDER BY 1", "2;3" },
        .{ "SELECT x FROM (VALUES (1), ('3')) q(x) WHERE x = 3", "3" },
        .{
            "SELECT x FROM (VALUES ('2024-1-1'), (CAST('2024-05-01' AS DATE))) q(x) ORDER BY x",
            "2024-01-01;2024-05-01",
        },
        .{ "SELECT d FROM t EXCEPT SELECT '2023-1-1' ORDER BY 1", "2024-05-01;NULL" },
        .{ "SELECT greatest('10', '9')", "9" },
        .{ "SELECT coalesce(n, 'abc') FROM t WHERE id = 2", error.InvalidValue },
    });
}

test "numbers beside each other get the widest type" {
    try expectAnswers(&.{
        .{
            "SELECT coalesce(m, 1) / 2 FROM t ORDER BY id",
            "0.75000000000000000000;0.50000000000000000000;5.0000000000000000",
        },
        .{
            "SELECT coalesce(n, m) / 2 FROM t ORDER BY id",
            "2.5000000000000000;NULL;5.0000000000000000",
        },
        .{
            "SELECT greatest(n, m) / 4 FROM t ORDER BY id",
            "1.2500000000000000;NULL;2.5000000000000000",
        },
        .{ "SELECT coalesce(r, 1) / 2 FROM t ORDER BY id", "0.25;0.5;1" },
        .{ "SELECT coalesce(n, 0.5) FROM t ORDER BY id", "5;0.5;10" },
        .{ "SELECT greatest(1, 2.5, CAST(2 AS REAL)) / 2", "1.25" },
        .{
            "SELECT CASE WHEN n > 7 THEN 1 ELSE 2.5 END / 2 FROM t ORDER BY id",
            "1.25000000000000000000;1.25000000000000000000;0.50000000000000000000",
        },
        .{ "SELECT CASE WHEN n > 7 THEN n ELSE r END / 4 FROM t ORDER BY id", "0.125;NULL;2.5" },
        .{
            "SELECT CASE WHEN id = 1 THEN CASE WHEN n = 5 THEN 1 END ELSE 2.5 END / 2 FROM t " ++
                "ORDER BY id",
            "0.50000000000000000000;1.25000000000000000000;1.25000000000000000000",
        },
        .{
            "SELECT max(coalesce(m, 1)) / 4, min(coalesce(n, 0.5)) FROM t",
            "2.5000000000000000|0.5",
        },
        .{ "SELECT sum(CASE WHEN id = 1 THEN 1 ELSE 0.5 END) FROM t", "2.0" },
        .{ "SELECT coalesce((SELECT max(m) FROM t WHERE id = 9), 3) / 2", "1.5000000000000000" },
        .{ "SELECT ARRAY[n, m] FROM t ORDER BY id", "{5,1.5};{NULL,NULL};{10,10}" },
        .{ "SELECT (ARRAY[1, 2.5])[1] / 2", "0.50000000000000000000" },
        .{
            "SELECT id, lag(m, 1, 7) OVER (ORDER BY id) / 2 FROM t ORDER BY id",
            "1|3.5000000000000000;2|0.75000000000000000000;3|NULL",
        },
        .{ "SELECT id, lag(n, 1, 0.5) OVER (ORDER BY id) FROM t ORDER BY id", "1|0.5;2|5;3|NULL" },
        .{
            "SELECT x / 2 FROM (VALUES (1), (2.5)) q(x)",
            "0.50000000000000000000;1.25000000000000000000",
        },
        .{
            "SELECT x / 2 FROM (SELECT 1 AS x UNION ALL SELECT 2.5) q",
            "0.50000000000000000000;1.25000000000000000000",
        },
        .{
            "SELECT x / 2 FROM (SELECT 1 AS x UNION ALL SELECT 3 UNION ALL SELECT 2.5) q ORDER " ++
                "BY 1",
            "0.50000000000000000000;1.25000000000000000000;1.5000000000000000",
        },
        .{
            "WITH q AS (SELECT 1 AS x UNION ALL SELECT 2.5) SELECT x / 2 FROM q ORDER BY 1",
            "0.50000000000000000000;1.25000000000000000000",
        },
        .{ "SELECT 3 EXCEPT SELECT CAST(3 AS REAL)", "" },
        .{ "SELECT DISTINCT coalesce(n, 5.0) FROM t ORDER BY 1", "5;10" },
        .{
            "SELECT coalesce(n, 0.5) FROM t GROUP BY GROUPING SETS ((coalesce(n, 0.5)), ()) " ++
                "ORDER BY 1",
            "0.5;5;10;NULL",
        },
        .{
            "SELECT count(*), a || n FROM t GROUP BY ROLLUP (a || n) ORDER BY 2",
            "1|{1,2,5};1|{10};1|{NULL};3|NULL",
        },
        .{
            "SELECT id, rank() OVER w FROM t WINDOW w AS (ORDER BY greatest(d, '2023-6-1')) " ++
                "ORDER BY id",
            "1|3;2|1;3|1",
        },
    });
}

test "dates and times beside each other are times" {
    try expectAnswers(&.{
        .{
            "SELECT coalesce(d, ts) FROM t ORDER BY id",
            "2024-05-01 00:00:00;NULL;2023-01-01 00:00:00",
        },
        .{
            "SELECT greatest(d, ts) FROM t ORDER BY id",
            "2024-05-01 10:00:00;NULL;2023-01-01 00:00:00",
        },
        .{
            "SELECT CASE id WHEN 1 THEN d ELSE ts END FROM t ORDER BY id",
            "2024-05-01 00:00:00;NULL;2023-01-01 00:00:00",
        },
        .{
            "SELECT ARRAY[ts, d] FROM t WHERE id = 1",
            "{\"2024-05-01 10:00:00\",\"2024-05-01 00:00:00\"}",
        },
        .{
            "SELECT d FROM t UNION SELECT ts FROM t ORDER BY 1",
            "2023-01-01 00:00:00;2024-05-01 00:00:00;2024-05-01 10:00:00;NULL",
        },
    });
}

test "values that have nothing in common are an error" {
    try expectAnswers(&.{
        .{ "SELECT coalesce(s, n) FROM t", error.TypeMismatch },
        .{ "SELECT coalesce(d, 5) FROM t", error.TypeMismatch },
        .{ "SELECT coalesce(b, 1) FROM t", error.TypeMismatch },
        .{ "SELECT greatest(d, i) FROM t", error.TypeMismatch },
        .{ "SELECT ARRAY[n, d] FROM t", error.TypeMismatch },
        .{ "SELECT CASE WHEN id = 1 THEN s ELSE n END FROM t", error.TypeMismatch },
        .{ "SELECT n FROM t UNION SELECT d FROM t", error.TypeMismatch },
        .{ "SELECT x FROM (VALUES (1), (TRUE)) q(x)", error.TypeMismatch },
        .{ "SELECT id, lag(d, 1, 5) OVER (ORDER BY id) FROM t", error.TypeMismatch },
    });
}

test "NULLIF compares as the operator does" {
    try expectAnswers(&.{
        .{ "SELECT nullif(n, '5') FROM t ORDER BY id", "NULL;NULL;10" },
        .{ "SELECT nullif(m, 10.0) FROM t ORDER BY id", "1.5;NULL;NULL" },
        .{ "SELECT nullif(d, '2023-1-1') FROM t ORDER BY id", "2024-05-01;NULL;NULL" },
        .{ "SELECT nullif(i, '24 hours') FROM t ORDER BY id", "NULL;NULL;2 days" },
        .{ "SELECT nullif(NULL, 1), nullif(1, NULL), nullif(1, 2) / 2", "NULL|1|0" },
        .{ "SELECT nullif(3, 2.5) / 2", "1.5000000000000000" },
        .{ "SELECT nullif(3, CAST(NULL AS NUMERIC)) / 2", "1.5000000000000000" },
        .{ "SELECT nullif(3, CAST(2.5 AS REAL)) / 2", "1.5" },
        .{ "SELECT nullif(1.5, 3), nullif(3.0, 3)", "1.5|NULL" },
        .{ "SELECT nullif('5', 4) + 1, nullif('5', 5), nullif('5', '05')", "6|NULL|5" },
        .{ "SELECT nullif(d, TIMESTAMP '2024-05-01 10:00') FROM t WHERE id = 1", "2024-05-01" },
        .{ "SELECT nullif('x', 4)", error.InvalidValue },
    });
}

test "views, constraints, functions and triggers share types too" {
    var session: Session = try .init(&setup);
    defer session.deinit();
    try session.run("CREATE VIEW v AS SELECT id, coalesce(d, '2024-01-01') AS k FROM t " ++
        "UNION SELECT 9, '2022-2-2'");
    try session.expect(
        "SELECT * FROM v ORDER BY k",
        "9|2022-02-02;3|2023-01-01;2|2024-01-01;1|2024-05-01",
    );
    try session.run("CREATE TABLE c (d DATE CHECK (coalesce(d, '2024-01-01') >= '2023-01-01'), " ++
        "g DATE GENERATED ALWAYS AS (greatest(d, '2024-01-01')) STORED, " ++
        "w NUMERIC DEFAULT CASE WHEN TRUE THEN 1 ELSE 2.5 END / 2)");
    try session.expectError(
        error.CheckConstraintViolation,
        "INSERT INTO c (d) VALUES ('2022-01-01')",
    );
    try session.run("INSERT INTO c (d) VALUES ('2023-05-01'), ('2025-05-01'), (NULL)");
    try session.expect(
        "SELECT d, g, w FROM c ORDER BY g, d",
        "2023-05-01|2024-01-01|0.50000000000000000000;NULL|2024-01-01|0.50000000000000000000;" ++
            "2025-05-01|2025-05-01|0.50000000000000000000",
    );
    try session.run("CREATE FUNCTION later(x DATE) RETURNS DATE LANGUAGE sql AS " ++
        "'SELECT greatest(x, ''2024-1-1'')'");
    try session.expect("SELECT later(d) FROM t ORDER BY id", "2024-05-01;2024-01-01;2024-01-01");
    try session.run("CREATE TABLE seen (k DATE)");
    try session.run("CREATE TRIGGER note AFTER UPDATE ON t FOR EACH ROW AS " ++
        "'INSERT INTO seen VALUES (greatest(NEW.d, ''2024-1-1''))'");
    try session.run("UPDATE t SET n = coalesce(n, '3'), d = greatest(d, '2023-6-1')");
    try session.expect(
        "SELECT id, n, d FROM t ORDER BY id",
        "1|5|2024-05-01;2|3|2023-06-01;3|10|2023-06-01",
    );
    try session.expect("SELECT k FROM seen ORDER BY k", "2024-01-01;2024-01-01;2024-05-01");
}

test "a parameter gets the type of the values beside it" {
    var session: Session = try .init(&setup);
    defer session.deinit();
    const day: Value = .{ .text = "2023-06-01" };
    try session.expectBound(
        "SELECT greatest(d, $1) FROM t ORDER BY id",
        &.{day},
        "2024-05-01;2023-06-01;2023-06-01",
    );
    try session.expectBound(
        "SELECT d FROM t UNION SELECT $1 ORDER BY 1",
        &.{day},
        "2023-01-01;2023-06-01;2024-05-01;NULL",
    );
    try session.expectBound(
        "SELECT nullif(d, $1) FROM t WHERE id = 3",
        &.{.{ .text = "2023-1-1" }},
        "NULL",
    );
    // It is a number as the program sent it.
    try session.expectBound(
        "SELECT coalesce(n, $1) FROM t WHERE id = 2",
        &.{.{ .real = 0.5 }},
        "0.5",
    );
}

test "a query in the FROM of a subquery knows the types of the columns around it" {
    var session: Session = try .init(&setup);
    defer session.deinit();
    try session.expect(
        "SELECT (SELECT q FROM (SELECT o.n || 3 AS q) x) " ++
            "FROM (VALUES (1, NULL::integer[]), (2, ARRAY[1])) o (id, n) ORDER BY id",
        "{3};{1,3}",
    );
}

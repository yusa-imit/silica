//! TIMESTAMP WITH TIME ZONE and the digits of the seconds, checked against the answers of
//! PostgreSQL 16 in the time zone UTC.

const std = @import("std");

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;
const expectCases = answer_test.expectCases;

test "a TIMESTAMPTZ is the time in UTC" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, at TIMESTAMPTZ, plain TIMESTAMP)",
        "INSERT INTO t VALUES (1, '2024-03-15 14:30:45+09', '2024-03-15 14:30:45+09'), " ++
            "(2, '2024-03-15 14:30:45', '2024-03-15 14:30:45')",
        "INSERT INTO t VALUES (3, '2024-03-15T14:30:45.123456-05:30', '2024-03-15'), (4, " ++
            "'2024-03-15 UTC', NULL)",
        "INSERT INTO t VALUES (5, '0044-03-15 00:30:00+01 BC', '0044-03-15 BC'), (6, NULL, NULL)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT id, at, plain FROM t ORDER BY id",
        "1|2024-03-15 05:30:45+00|2024-03-15 14:30:45;2|2024-03-15 " ++
            "14:30:45+00|2024-03-15 14:30:45;3|2024-03-15 20:00:45.123456+00|2024-03-15 " ++
            "00:00:00;4|2024-03-15 00:00:00+00|NULL;5|0044-03-14 23:30:00+00 BC|0044-03-15 " ++
            "00:00:00 BC;6|NULL|NULL",
    );
    try session.expect("SELECT id FROM t ORDER BY at, id", "5;4;1;2;3;6");
    try session.expect("SELECT id FROM t WHERE at = '2024-03-15 05:30:45'", "1");
    try session.expect("SELECT id FROM t WHERE at = '2024-03-15 06:30:45+01'", "1");
    try session.expect("SELECT id FROM t WHERE at > '2024-03-15 06:30:45+01' ORDER BY id", "2;3");
    try session.expect("SELECT id FROM t WHERE at = plain", "2");
    try session.expect("SELECT id FROM t WHERE at < plain ORDER BY id", "1;5");
    try session.expect(
        "SELECT id FROM t WHERE at BETWEEN '2024-03-15 14:30:45+09' AND '2024-03-15 " ++
            "23:30:45+09' ORDER BY id",
        "1;2",
    );
    try session.expect(
        "SELECT id FROM t WHERE at >= CAST('2024-03-15' AS DATE) ORDER BY id",
        "1;2;3;4",
    );
    try session.expect(
        "SELECT min(at), max(at), count(DISTINCT at) FROM t",
        "0044-03-14 23:30:00+00 BC|2024-03-15 20:00:45.123456+00|5",
    );
    try session.expect(
        "SELECT a.id, b.id FROM t a JOIN t b ON a.at = b.plain ORDER BY a.id",
        "2|1;2|2;4|3",
    );
    try session.run("UPDATE t SET plain = at, at = plain WHERE id = 1");
    try session.expect(
        "SELECT at, plain FROM t WHERE id = 1",
        "2024-03-15 14:30:45+00|2024-03-15 05:30:45",
    );
    try session.expect(
        "SELECT array_agg(at ORDER BY id) FROM t WHERE id < 3",
        "{\"2024-03-15 14:30:45+00\",\"2024-03-15 14:30:45+00\"}",
    );
    try session.expectError(error.TypeError, "SELECT sum(at) FROM t");
    try session.expectError(
        error.InvalidValue,
        "INSERT INTO t VALUES (7, 'yesterday-ish', NULL)",
    );
    try session.expectError(error.TypeMismatch, "INSERT INTO t VALUES (7, 5, NULL)");
}

test "an index finds a TIMESTAMPTZ" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, at TIMESTAMPTZ UNIQUE)",
        "INSERT INTO t VALUES (1, '2024-03-15 14:30:45+09'), (2, '1969-12-31 " ++
            "23:00:00Z'), (3, '2024-03-15 05:30:46')",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM t WHERE at = '2024-03-15 05:30:45+00'", "1");
    try session.expect(
        "SELECT id FROM t WHERE at = CAST('2024-03-15 05:30:46' AS TIMESTAMP)",
        "3",
    );
    try session.expect("SELECT id FROM t WHERE at < '1970-01-01 09:00:00+09'", "2");
    try session.expect(
        "SELECT id FROM t WHERE at >= '2024-03-15 14:30:45+09' ORDER BY at DESC",
        "3;1",
    );
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO t VALUES (4, '2024-03-15 00:30:45-05')",
    );
}

test "the texts of time zones" {
    try expectCases(&.{
        .{ "CAST('2024-03-15 14:30:45+9' AS TIMESTAMPTZ)", "2024-03-15 05:30:45+00" },
        .{ "CAST('2024-03-15 14:30:45+0930' AS TIMESTAMPTZ)", "2024-03-15 05:00:45+00" },
        .{ "CAST('2024-03-15 14:30:45+930' AS TIMESTAMPTZ)", "2024-03-15 05:00:45+00" },
        .{ "CAST('2024-03-15 14:30:45 -09:30' AS TIMESTAMPTZ)", "2024-03-16 00:00:45+00" },
        .{ "CAST('2024-03-15 14:30:45+05:30:15' AS TIMESTAMPTZ)", "2024-03-15 09:00:30+00" },
        .{ "CAST('2024-03-15 14:30:45z' AS TIMESTAMPTZ)", "2024-03-15 14:30:45+00" },
        .{ "CAST('2024-03-15 14:30:45 gmt' AS TIMESTAMPTZ)", "2024-03-15 14:30:45+00" },
        .{ "CAST('2024-03-15 14:30:45 UTC' AS TIMESTAMP)", "2024-03-15 14:30:45" },
        .{ "CAST('2024-03-15+09' AS TIMESTAMPTZ)", "2024-03-14 15:00:00+00" },
        .{ "CAST('2024-03-15 -05' AS TIMESTAMPTZ)", "2024-03-15 05:00:00+00" },
        .{ "CAST('2024-03-15 UTC BC' AS TIMESTAMPTZ)", "2024-03-15 00:00:00+00 BC" },
        .{ "CAST('2024-03-15 +09' AS DATE)", "2024-03-15" },
        .{ "CAST('2024-03-15-05' AS TIMESTAMPTZ)", error.InvalidValue },
        .{ "CAST('2024-03-15T' AS TIMESTAMPTZ)", error.InvalidValue },
        .{ "CAST('2024-03-15 14:30:45+15:59' AS TIMESTAMPTZ)", "2024-03-14 22:31:45+00" },
        .{ "CAST('4714-11-24 00:00:00+00 BC' AS TIMESTAMPTZ)", "4714-11-24 00:00:00+00 BC" },
        .{ "CAST('2024-03-15 14:30:45+16' AS TIMESTAMPTZ)", error.ValueOutOfRange },
        .{ "CAST('2024-03-15 14:30:45+09:60' AS TIMESTAMPTZ)", error.ValueOutOfRange },
        .{ "CAST('2024-03-15 14:30:45+' AS TIMESTAMPTZ)", error.InvalidValue },
        .{ "CAST('2024-03-15 14:30:45+x' AS TIMESTAMPTZ)", error.InvalidValue },
        .{ "CAST('2024-03-15 14:30:45 MARS' AS TIMESTAMPTZ)", error.InvalidValue },
        .{ "CAST('4714-11-24 00:00:00+01 BC' AS TIMESTAMPTZ)", error.ValueOutOfRange },
    });
}

test "a TIMESTAMPTZ and the other types of times" {
    try expectCases(&.{
        .{
            "CAST(CAST('2024-03-15 23:30:45+01' AS TIMESTAMPTZ) AS TIMESTAMP)",
            "2024-03-15 22:30:45",
        },
        .{ "CAST(CAST('2024-03-15 01:30:45+02' AS TIMESTAMPTZ) AS DATE)", "2024-03-14" },
        .{ "CAST(CAST('2024-03-15 01:30:45+02' AS TIMESTAMPTZ) AS TIME)", "23:30:45" },
        .{
            "CAST(CAST('2024-03-15 01:30:45+02' AS TIMESTAMPTZ) AS TEXT) || '!'",
            "2024-03-14 23:30:45+00!",
        },
        .{
            "CAST(CAST('2024-03-15 01:30:45' AS TIMESTAMP) AS TIMESTAMPTZ)",
            "2024-03-15 01:30:45+00",
        },
        .{
            "CAST(CAST('2024-03-15' AS DATE) AS TIMESTAMP WITH TIME ZONE)",
            "2024-03-15 00:00:00+00",
        },
        .{ "CAST(CAST('10:00' AS TIME) AS TIMESTAMPTZ)", error.TypeError },
        .{ "CAST(5 AS TIMESTAMPTZ)", error.TypeError },
        .{
            "CAST('2024-01-31 10:00+09' AS TIMESTAMPTZ) + CAST('1 month' AS INTERVAL)",
            "2024-02-29 01:00:00+00",
        },
        .{
            "CAST('2024-01-31 10:00+09' AS TIMESTAMPTZ) - CAST('1 day 2 hours' AS INTERVAL)",
            "2024-01-29 23:00:00+00",
        },
        .{
            "CAST('2 hours' AS INTERVAL) + CAST('2024-01-31 10:00+09' AS TIMESTAMPTZ)",
            "2024-01-31 03:00:00+00",
        },
        .{
            "CAST('2024-01-31 10:00+09' AS TIMESTAMPTZ) - CAST('2024-01-30 10:00' AS TIMESTAMP)",
            "15:00:00",
        },
        .{ "CAST('2024-01-31' AS DATE) - CAST('2024-01-30 10:00+09' AS TIMESTAMPTZ)", "23:00:00" },
        .{ "CAST('2024-01-31 10:00+09' AS TIMESTAMPTZ) - '2024-01-31 09:00+09'", "01:00:00" },
        .{
            "CAST('2024-01-31 10:00+09' AS TIMESTAMPTZ) + CAST('2024-01-30 10:00' AS TIMESTAMP)",
            error.TypeError,
        },
        .{
            "coalesce(CAST('2024-01-31 10:00' AS TIMESTAMP), CAST('2024-01-30 10:00' AS " ++
                "TIMESTAMPTZ))",
            "2024-01-31 10:00:00+00",
        },
        .{
            "greatest(CAST('2024-01-31' AS DATE), CAST('2024-01-31 08:00+09' AS TIMESTAMPTZ))",
            "2024-01-31 00:00:00+00",
        },
        .{
            "CAST('2024-01-31 10:00' AS TIMESTAMP) UNION SELECT CAST('2024-01-31 19:00+09' " ++
                "AS TIMESTAMPTZ)",
            "2024-01-31 10:00:00+00",
        },
    });
}

test "the functions of times take and give a TIMESTAMPTZ" {
    var session = try Session.init(&.{
        "CREATE TABLE t (at TIMESTAMPTZ, d DATE)",
        "INSERT INTO t VALUES ('2024-03-15 08:30:45.5+09', '2024-03-15')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT date_trunc('day', at), date_trunc('week', at), date_trunc('month', d) FROM t",
        "2024-03-14 00:00:00+00|2024-03-11 00:00:00+00|2024-03-01 00:00:00+00",
    );
    try session.expect(
        "SELECT date_trunc('month', CAST(at AS TIMESTAMP)) FROM t",
        "2024-03-01 00:00:00",
    );
    try session.expect(
        "SELECT extract(hour FROM at), extract(epoch FROM at), extract(timezone FROM " ++
            "at), extract(timezone_hour FROM at) FROM t",
        "23|1710459045.500000|0|0",
    );
    try session.expectError(
        error.InvalidArgument,
        "SELECT extract(timezone FROM CAST(at AS TIMESTAMP)) FROM t",
    );
    try session.expect(
        "SELECT to_char(at, 'YYYY-MM-DD HH24:MI TZ tz OF TZH:TZM') FROM t",
        "2024-03-14 23:30 UTC utc +00 +00:00",
    );
    try session.expect(
        "SELECT to_char(CAST(at AS TIMESTAMP), 'HH24:MI [TZ]') FROM t",
        "23:30 []",
    );
    try session.expect(
        "SELECT age(at, '2024-01-01 00:00:00+00') FROM t",
        "2 mons 13 days 23:30:45.5",
    );
    try session.expect(
        "SELECT to_timestamp(0), to_timestamp('2024-03-15 10', 'YYYY-MM-DD HH24')",
        "1970-01-01 00:00:00+00|2024-03-15 10:00:00+00",
    );
    try session.expect(
        "SELECT to_json(at), json_build_object('at', at) FROM t",
        "\"2024-03-14T23:30:45.5+00:00\"|{\"at\" : \"2024-03-14T23:30:45.5+00:00\"}",
    );
    try session.expect(
        "SELECT to_json(CAST('0044-03-15 00:30:00.5+01 BC' AS TIMESTAMPTZ))",
        "\"0044-03-14T23:30:00.5+00:00 BC\"",
    );
    try session.expect(
        "SELECT * FROM generate_series(CAST('2024-03-15' AS DATE), CAST('2024-03-16' AS " ++
            "DATE), '1 day')",
        "2024-03-15 00:00:00+00;2024-03-16 00:00:00+00",
    );
    try session.expect(
        "SELECT * FROM generate_series(CAST('2024-03-15' AS TIMESTAMP), " ++
            "CAST('2024-03-16' AS TIMESTAMP), '1 day')",
        "2024-03-15 00:00:00;2024-03-16 00:00:00",
    );
    try session.expect(
        "SELECT * FROM generate_series(CAST('2024-03-15' AS TIMESTAMP), " ++
            "CAST('2024-03-16' AS TIMESTAMPTZ), '1 day')",
        "2024-03-15 00:00:00+00;2024-03-16 00:00:00+00",
    );
    try session.expect(
        "SELECT count(*) FROM t WHERE at < now() AND CAST(at AS TIMESTAMP) < localtimestamp",
        "1",
    );
    try session.expect(
        "SELECT current_timestamp(0) = CAST(now() AS TIMESTAMPTZ(0)), localtimestamp(3) " ++
            "= CAST(localtimestamp AS TIMESTAMP(3)), localtime(0) = CAST(now() AS TIME(0))",
        "t|t|t",
    );
    try session.expect(
        "SELECT now() = localtimestamp, CAST(now() AS DATE) = current_date",
        "t|t",
    );
}

test "a type can say how many digits the seconds have" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a TIMESTAMP(3), b TIMESTAMPTZ(0), c TIME(1), d " ++
            "INTERVAL(2), e TIMESTAMP(3) WITH TIME ZONE, f TIMESTAMP(0) WITHOUT TIME ZONE)",
        "INSERT INTO t VALUES (1, '2024-03-15 14:30:45.123456', '2024-03-15 " ++
            "14:30:45.5+09', '23:59:59.96', '1 day 00:00:01.005', '2024-03-15 " ++
            "14:30:45.9996', '2024-03-15 14:30:45.4')",
        "INSERT INTO t VALUES (2, '1999-12-31 23:59:58.0005', '1999-12-31 23:59:58.5', " ++
            "'10:00', '-00:00:01.005', '1999-12-31 23:59:58.0015', '1999-12-31 23:59:58.6')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT * FROM t WHERE id = 1",
        "1|2024-03-15 14:30:45.123|2024-03-15 05:30:46+00|24:00:00|1 day " ++
            "00:00:01.01|2024-03-15 14:30:46+00|2024-03-15 14:30:45",
    );
    try session.expect(
        "SELECT * FROM t WHERE id = 2",
        "2|1999-12-31 23:59:58|1999-12-31 23:59:58+00|10:00:00|-00:00:01.01|1999-12-31 " ++
            "23:59:58.001+00|1999-12-31 23:59:59",
    );
    try session.expect("SELECT id FROM t WHERE a = '2024-03-15 14:30:45.123'", "1");
    try session.expect("SELECT id FROM t WHERE a = '2024-03-15 14:30:45.123456'", "");
    try session.expect(
        "SELECT CAST('2024-03-15 14:30:45.123456' AS TIMESTAMP(6))",
        "2024-03-15 14:30:45.123456",
    );
    try session.expectError(
        error.ParseError,
        "SELECT CAST('2024-03-15 14:30:45.123456' AS TIMESTAMP(3, 2))",
    );
    try session.expect(
        "SELECT CAST(ARRAY['2024-03-15 14:30:45.123456'] AS TIMESTAMP(1)[])",
        "{\"2024-03-15 14:30:45.1\"}",
    );
}

test "columns of TIMESTAMPTZ and what gives them their values" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, made TIMESTAMPTZ DEFAULT now(), changed " ++
            "TIMESTAMP(3) DEFAULT CURRENT_TIMESTAMP(3), day DATE DEFAULT now())",
        "INSERT INTO t (id) VALUES (1)",
        "CREATE TABLE copy AS SELECT made, CAST(made AS TIMESTAMP) AS plain FROM t",
        "CREATE TABLE keys (at TIMESTAMP PRIMARY KEY)",
        "CREATE TABLE child (at TIMESTAMPTZ REFERENCES keys (at))",
        "INSERT INTO keys VALUES ('2024-01-01')",
        "INSERT INTO child VALUES ('2024-01-01 09:00:00+09')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT made = changed OR abs(extract(epoch FROM made - changed)) < 0.001, day = " ++
            "CAST(made AS DATE) FROM t",
        "t|t",
    );
    try session.expect("SELECT made = plain FROM copy", "t");
    try session.run("ALTER TABLE t ADD COLUMN seen TIMESTAMPTZ DEFAULT '2024-01-01 09:00:00+09'");
    try session.expect("SELECT seen FROM t", "2024-01-01 00:00:00+00");
    try session.expectError(
        error.ForeignKeyViolation,
        "INSERT INTO child VALUES ('2024-01-01 09:00:00')",
    );
    try session.expectError(error.ForeignKeyViolation, "DELETE FROM keys");
}

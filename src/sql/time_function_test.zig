//! The functions for times, and to_char and to_number, checked against the answers of
//! PostgreSQL 16.

const std = @import("std");

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;
const expectCases = answer_test.expectCases;

test "a transaction has one time" {
    var session: Session = try .init(&.{});
    defer session.deinit();

    try session.run("CREATE TABLE t AS SELECT generate_series AS id, now() AS at " ++
        "FROM generate_series(1, 200)");
    try session.expect("SELECT count(DISTINCT at) FROM t", "1");
    try session.run("BEGIN");
    try session.run("UPDATE t SET at = now() WHERE id = 1");
    try std.testing.io.sleep(.fromMicroseconds(50), .awake);
    try session.run("UPDATE t SET at = current_timestamp WHERE id = 2");
    try session.expect("SELECT count(DISTINCT at) FROM t WHERE id <= 2", "1");
    try session.expect("SELECT count(*) FROM t WHERE clock_timestamp() > now()", "200");
    try session.run("COMMIT");
    try session.expect("SELECT count(DISTINCT at) FROM t", "2");
    try session.expect("SELECT max(at) < now() FROM t", "t");
}

test "age of one time is from today" {
    try expectCases(&.{
        .{ "age(make_date(1990, 1, 20)) = age(current_date, make_date(1990, 1, 20))", "t" },
        .{ "age(current_date)", "00:00:00" },
        .{ "age(NULL)", "NULL" },
    });
}

test "date_part and EXTRACT give a field of a time" {
    try expectCases(&.{
        .{ "date_part('year', CAST('2024-05-15 10:20:30.123456' AS TIMESTAMP))", "2024" },
        .{ "date_part('second', CAST('2024-05-15 10:20:30.123456' AS TIMESTAMP))", "30.123456" },
        .{
            "date_part('milliseconds', CAST('2024-05-15 10:20:30.123456' AS TIMESTAMP))",
            "30123.456",
        },
        .{
            "date_part('microseconds', CAST('2024-05-15 10:20:30.123456' AS TIMESTAMP))",
            "30123456",
        },
        .{
            "date_part('epoch', CAST('2024-05-15 10:20:30.123456' AS TIMESTAMP))",
            "1715768430.123456",
        },
        .{ "date_part('epoch', CAST('1969-12-31 23:59:59.5' AS TIMESTAMP))", "-0.5" },
        .{ "date_part('julian', CAST('2024-05-15 12:00:00' AS TIMESTAMP))", "2460446.5" },
        .{ "date_part('week', CAST('2021-01-03' AS DATE))", "53" },
        .{ "date_part('isoyear', CAST('2021-01-03' AS DATE))", "2020" },
        .{ "date_part('dow', CAST('2021-01-03' AS DATE))", "0" },
        .{ "date_part('isodow', CAST('2021-01-03' AS DATE))", "7" },
        .{ "date_part('doy', CAST('2020-12-31' AS DATE))", "366" },
        .{ "date_part('quarter', CAST('2020-12-31' AS DATE))", "4" },
        .{ "date_part('decade', CAST('1999-12-31' AS DATE))", "199" },
        .{ "date_part('century', CAST('2000-12-31' AS DATE))", "20" },
        .{ "date_part('century', CAST('2001-01-01' AS DATE))", "21" },
        .{ "date_part('millennium', CAST('2000-12-31' AS DATE))", "2" },
        .{ "date_part('hour', CAST('2020-12-31' AS DATE))", "0" },
        .{ "date_part('hour', CAST('10:20:30.5' AS TIME))", "10" },
        .{ "date_part('epoch', CAST('10:20:30.5' AS TIME))", "37230.5" },
        .{ "date_part('day', CAST('10:20:30.5' AS TIME))", error.InvalidArgument },
        .{ "date_part('hour', CAST('1 year 14 months 40 days 30:20:10.5' AS INTERVAL))", "30" },
        .{ "date_part('year', CAST('1 year 14 months 40 days 30:20:10.5' AS INTERVAL))", "2" },
        .{ "date_part('month', CAST('1 year 14 months 40 days 30:20:10.5' AS INTERVAL))", "2" },
        .{ "date_part('day', CAST('1 year 14 months 40 days 30:20:10.5' AS INTERVAL))", "40" },
        .{
            "date_part('epoch', CAST('1 year 14 months 40 days 30:20:10.5' AS INTERVAL))",
            "71864410.5",
        },
        .{ "date_part('second', CAST('-04:05:06.789' AS INTERVAL))", "-6.789" },
        .{ "date_part('week', CAST('40 days' AS INTERVAL))", error.InvalidArgument },
        .{ "date_part('nonsense', CAST('2024-05-15' AS DATE))", error.InvalidArgument },
        .{ "date_part('YEAR', CAST('2024-05-15' AS DATE))", "2024" },
        .{ "date_part(NULL, CAST('2024-05-15' AS DATE))", "NULL" },
        .{ "date_part('year', 5)", error.TypeError },
        .{ "EXTRACT(YEAR FROM CAST('2024-05-15' AS DATE))", "2024" },
        .{ "EXTRACT('second' FROM CAST('2024-05-15 10:20:30.5' AS TIMESTAMP))", "30.500000" },
        .{ "EXTRACT(EPOCH FROM CAST('2024-05-15' AS DATE))", "1715731200" },
        .{ "EXTRACT(HOUR FROM CAST('2024-05-15' AS DATE))", error.InvalidArgument },
        .{ "EXTRACT(DAY FROM CAST('40 days' AS INTERVAL)) + 1", "41" },
    });
}

test "date_trunc cuts off what is smaller than a field" {
    try expectCases(&.{
        .{
            "date_trunc('microseconds', CAST('2024-05-15 10:20:30.123456' AS TIMESTAMP))",
            "2024-05-15 10:20:30.123456",
        },
        .{
            "date_trunc('milliseconds', CAST('2024-05-15 10:20:30.123456' AS TIMESTAMP))",
            "2024-05-15 10:20:30.123",
        },
        .{
            "date_trunc('second', CAST('2024-05-15 10:20:30.123456' AS TIMESTAMP))",
            "2024-05-15 10:20:30",
        },
        .{
            "date_trunc('minute', CAST('2024-05-15 10:20:30.123456' AS TIMESTAMP))",
            "2024-05-15 10:20:00",
        },
        .{
            "date_trunc('hour', CAST('2024-05-15 10:20:30.123456' AS TIMESTAMP))",
            "2024-05-15 10:00:00",
        },
        .{
            "date_trunc('day', CAST('2024-05-15 10:20:30.123456' AS TIMESTAMP))",
            "2024-05-15 00:00:00",
        },
        .{
            "date_trunc('week', CAST('2024-05-15 10:20:30.123456' AS TIMESTAMP))",
            "2024-05-13 00:00:00",
        },
        .{ "date_trunc('week', CAST('2021-01-03 10:20:30' AS TIMESTAMP))", "2020-12-28 00:00:00" },
        .{
            "date_trunc('month', CAST('2024-05-15 10:20:30.123456' AS TIMESTAMP))",
            "2024-05-01 00:00:00",
        },
        .{
            "date_trunc('quarter', CAST('2024-06-15 10:20:30.123456' AS TIMESTAMP))",
            "2024-04-01 00:00:00",
        },
        .{
            "date_trunc('year', CAST('2024-05-15 10:20:30.123456' AS TIMESTAMP))",
            "2024-01-01 00:00:00",
        },
        .{
            "date_trunc('decade', CAST('1999-05-15 10:20:30.123456' AS TIMESTAMP))",
            "1990-01-01 00:00:00",
        },
        .{
            "date_trunc('century', CAST('2000-05-15 10:20:30.123456' AS TIMESTAMP))",
            "1901-01-01 00:00:00",
        },
        .{
            "date_trunc('millennium', CAST('2001-05-15 10:20:30.123456' AS TIMESTAMP))",
            "2001-01-01 00:00:00",
        },
        .{
            "date_trunc('hour', CAST('1 year 14 months 40 days 30:20:10.5' AS INTERVAL))",
            "2 years 2 mons 40 days 30:00:00",
        },
        .{
            "date_trunc('quarter', CAST('1 year 14 months 40 days 30:20:10.5' AS INTERVAL))",
            "2 years",
        },
        .{ "date_trunc('decade', CAST('25 years 3 months' AS INTERVAL))", "20 years" },
        .{ "date_trunc('week', CAST('40 days' AS INTERVAL))", error.InvalidArgument },
        .{ "date_trunc('minute', CAST('10:20:30' AS TIME))", "10:20:00" },
        .{ "date_trunc('dow', CAST('2024-05-15 10:20:30' AS TIMESTAMP))", error.InvalidArgument },
        .{
            "date_trunc('nonsense', CAST('2024-05-15 10:20:30' AS TIMESTAMP))",
            error.InvalidArgument,
        },
    });
}

test "make_date, make_time and make_timestamp refuse what is not on the calendar" {
    try expectCases(&.{
        .{ "make_date(2024, 2, 29)", "2024-02-29" },
        .{ "make_date(2023, 2, 29)", error.ValueOutOfRange },
        .{ "make_date(2024, 13, 1)", error.ValueOutOfRange },
        .{ "make_date(0, 1, 1)", error.ValueOutOfRange },
        .{ "make_date(2024, '2', 3)", "2024-02-03" },
        .{ "make_date(2024, 2, NULL)", "NULL" },
        .{ "make_date(2024.5, 2, 3)", error.TypeError },
        .{ "make_time(8, 15, 23.5)", "08:15:23.5" },
        .{ "make_time(24, 0, 0)", "24:00:00" },
        .{ "make_time(24, 0, 0.1)", error.ValueOutOfRange },
        .{ "make_time(23, 59, 60)", "24:00:00" },
        .{ "make_time(25, 0, 0)", error.ValueOutOfRange },
        .{ "make_time(1, 60, 0)", error.ValueOutOfRange },
        .{ "make_timestamp(2024, 2, 29, 8, 15, 23.123456)", "2024-02-29 08:15:23.123456" },
        .{ "make_timestamp(2024, 2, 30, 8, 15, 23)", error.ValueOutOfRange },
    });
}

test "age counts years, months and days" {
    try expectCases(&.{
        .{
            "age(CAST('2024-03-31' AS TIMESTAMP), CAST('2024-02-29' AS TIMESTAMP))",
            "1 mon 2 days",
        },
        .{
            "age(CAST('2024-02-29' AS TIMESTAMP), CAST('2024-03-31' AS TIMESTAMP))",
            "-1 mons -2 days",
        },
        .{
            "age(CAST('2024-05-15' AS TIMESTAMP), CAST('1990-01-20' AS TIMESTAMP))",
            "34 years 3 mons 26 days",
        },
        .{
            "age(CAST('2024-01-01 05:00:00' AS TIMESTAMP), CAST('2023-12-31 06:30:00' " ++
                "AS TIMESTAMP))",
            "22:30:00",
        },
        .{ "age(CAST('2023-03-01' AS TIMESTAMP), CAST('2023-01-31' AS TIMESTAMP))", "1 mon 1 day" },
        .{ "age(CAST('2024-05-15' AS DATE), CAST('2024-05-15' AS DATE))", "00:00:00" },
        .{ "age(5, 3)", error.TypeError },
    });
}

test "to_char shows times" {
    try expectCases(&.{
        .{
            "to_char(CAST('2024-02-29 08:05:03.012345' AS TIMESTAMP), 'YYYY-MM-DD HH24:MI:SS.US')",
            "2024-02-29 08:05:03.012345",
        },
        .{
            "to_char(CAST('2024-02-29 08:05:03.012345' AS TIMESTAMP), 'FMMM/FMDD/YY " ++
                "HH12:MI AM p.m.')",
            "2/29/24 08:05 AM a.m.",
        },
        .{
            "to_char(CAST('2024-02-29 08:05:03.012345' AS TIMESTAMP), 'MS FF1 FF3 FF6 SSSS')",
            "012 0 012 012345 29103",
        },
        .{
            "to_char(CAST('2024-02-29 08:05:03.012345' AS TIMESTAMP), 'Day, DDth Month YYYY')",
            "Thursday , 29th February  2024",
        },
        .{
            "to_char(CAST('2024-02-29 08:05:03.012345' AS TIMESTAMP), 'FMDay, DDth FMMonth YYYY')",
            "Thursday, 29th February 2024",
        },
        .{
            "to_char(CAST('2024-02-29 08:05:03.012345' AS TIMESTAMP), 'DAY day DY Dy dy " ++
                "MON Mon mon')",
            "THURSDAY  thursday  THU Thu thu FEB Feb feb",
        },
        .{
            "to_char(CAST('2020-12-31' AS TIMESTAMP), 'IYYY-IW-ID IDDD, WW D DDD W Q CC J')",
            "2020-53-4 368, 53 5 366 5 4 21 2459215",
        },
        .{
            "to_char(CAST('2021-01-03' AS TIMESTAMP), 'IYYY-\"W\"IW-ID, YYYY-WW, Y,YYY YYY YY Y')",
            "2020-W53-7, 2021-01, 2,021 021 21 1",
        },
        .{ "to_char(CAST('2024-02-29' AS DATE), 'RM rm AD a.d.')", "II   ii   AD a.d." },
        .{
            "to_char(CAST('2024-02-29' AS DATE), 'YYYY\"년\" MM월 \"DD\" \\\"DD\\\"')",
            "2024년 02월 DD \"29\"",
        },
        .{ "to_char(CAST('10:20:30' AS TIME), 'HH24:MI')", "10:20" },
        .{
            "to_char(CAST('1 year 2 months 3 days 30:20:10' AS INTERVAL), 'YYYY MM DD " ++
                "HH24 HH12 MI SS')",
            "0001 02 03 30 06 20 10",
        },
        .{ "to_char(CAST('-04:05:06.7' AS INTERVAL), 'HH24:MI:SS.MS')", "-04:-05:-06.-700" },
        .{ "to_char(CAST('3 days' AS INTERVAL), 'Day')", error.InvalidArgument },
        .{ "to_char(CAST('2024-02-29' AS DATE), '')", "NULL" },
        .{ "to_char(NULL, 'YYYY')", "NULL" },
        .{ "to_char(true, 'YYYY')", error.TypeError },
    });
}

test "to_char shows numbers" {
    try expectCases(&.{
        .{ "to_char(125, '999')", " 125" },
        .{ "to_char(-125, '999')", "-125" },
        .{ "to_char(1250, '999')", " ###" },
        .{ "to_char(125.8, '999.9')", " 125.8" },
        .{ "to_char(125.8, '999')", " 126" },
        .{ "to_char(-125.8, '999.99')", "-125.80" },
        .{ "to_char(0.5, '9.99')", "  .50" },
        .{ "to_char(-0.5, '9.99')", " -.50" },
        .{ "to_char(0.5, '0.99')", " 0.50" },
        .{ "to_char(1234567.891, '9,999,999.99')", " 1,234,567.89" },
        .{ "to_char(12, '9,999')", "    12" },
        .{ "to_char(12, '0000')", " 0012" },
        .{ "to_char(12, '0999.90')", " 0012.00" },
        .{ "to_char(12.5, 'FM999.999')", "12.5" },
        .{ "to_char(12, 'FM999.999')", "12." },
        .{ "to_char(12, 'FM999.990')", "12.000" },
        .{ "to_char(0, 'FM9.9')", "0." },
        .{ "to_char(0, 'FM0.0')", "0.0" },
        .{ "to_char(-12, 'S999')", " -12" },
        .{ "to_char(12, '999S')", " 12+" },
        .{ "to_char(-12, 'MI999')", "- 12" },
        .{ "to_char(-12, '999MI')", " 12-" },
        .{ "to_char(12, 'SG999')", "+ 12" },
        .{ "to_char(12, 'PL999')", "+  12" },
        .{ "to_char(-12, '999PR')", " <12>" },
        .{ "to_char(12, '999PR')", "  12 " },
        .{ "to_char(12, '999th')", "  12th" },
        .{ "to_char(21, 'FM999TH')", "21ST" },
        .{ "to_char(12.45, '99V9')", " 125" },
        .{ "to_char(485, 'RN')", "        CDLXXXV" },
        .{ "to_char(485, 'FMrn')", "cdlxxxv" },
        .{ "to_char(4000, 'RN')", "###############" },
        .{ "to_char(12345.678, '9.99EEEE')", " 1.23e+04" },
        .{ "to_char(0.00012, '9.9EEEE')", " 1.2e-04" },
        .{ "to_char(12, '\"no. \"FM99\"!\"')", "no. 12!" },
        .{
            "to_char(12345678901234567890123.45, '999999999999999999999999.99')",
            "  12345678901234567890123.45",
        },
        .{ "to_char(CAST(0.125 AS REAL), '0.99')", " 0.12" },
        .{ "to_char(CAST(1.005 AS REAL), '0.99')", " 1.00" },
        .{ "to_char(CAST('NaN' AS REAL), '99.9')", " ##.#" },
        .{ "to_char(12, '9.9.9')", error.InvalidArgument },
        .{ "to_char(12, 'S9PR')", error.InvalidArgument },
    });
}

test "to_number reads numbers" {
    try expectCases(&.{
        .{ "to_number('1,234.56', '9,999.99')", "1234.56" },
        .{ "to_number('-12', '999')", "-12" },
        .{ "to_number('12-', '999MI')", "-12" },
        .{ "to_number('12.5-', '99.9S')", "-12.5" },
        .{ "to_number('<12.5>', '99.9PR')", "-12.5" },
        .{ "to_number('$12', 'x99')", "12" },
        .{ "to_number('1234', '99')", "12" },
        .{ "to_number('1a2', '999')", "12" },
        .{ "to_number('abc', '999')", error.InvalidValue },
        .{ "to_number('12', '9.9')", error.ValueOutOfRange },
        .{ "to_number('', '999')", error.InvalidValue },
        .{ "to_number('007', '000')", "7" },
        .{ "to_number(NULL, '999')", "NULL" },
        .{ "to_number(12, '999')", error.TypeError },
    });
}

test "to_date reads dates" {
    try expectCases(&.{
        .{ "to_date('2024-02-29', 'YYYY-MM-DD')", "2024-02-29" },
        .{ "to_date('20240229', 'YYYYMMDD')", "2024-02-29" },
        .{ "to_date('2024-2-9', 'YYYY-MM-DD')", "2024-02-09" },
        .{ "to_date('  2024/2/9 later', 'YYYY-MM-DD')", "2024-02-09" },
        .{ "to_date('2023-02-29', 'YYYY-MM-DD')", error.ValueOutOfRange },
        .{ "to_date('2024-13-01', 'YYYY-MM-DD')", error.ValueOutOfRange },
        .{ "to_date('2024-xx-01', 'YYYY-MM-DD')", error.InvalidValue },
        .{ "to_date('nonsense', 'YYYY-MM-DD')", error.InvalidValue },
        .{ "to_date('29 Feb 2024', 'DD Mon YYYY')", "2024-02-29" },
        .{ "to_date('february 29, 2024', 'Month DD, YYYY')", "2024-02-29" },
        .{ "to_date('29 Fxb 2024', 'DD Mon YYYY')", error.InvalidValue },
        .{ "to_date('Thursday 29 II 2024', 'Day DD RM YYYY')", "2024-02-29" },
        .{ "to_date('5/6/69', 'MM/DD/YY')", "2069-05-06" },
        .{ "to_date('5/6/70', 'MM/DD/YY')", "1970-05-06" },
        .{ "to_date('2,024-05-15', 'Y,YYY-MM-DD')", "2024-05-15" },
        .{ "to_date('19 99', 'CC YY')", "1899-01-01" },
        .{ "to_date('20 00', 'CC YY')", "2000-01-01" },
        .{ "to_date('21', 'CC')", "2001-01-01" },
        .{ "to_date('2024 060', 'YYYY DDD')", "2024-02-29" },
        .{ "to_date('2023 366', 'YYYY DDD')", error.ValueOutOfRange },
        .{ "to_date('2024-20', 'YYYY-WW')", "2024-05-13" },
        .{ "to_date('2024-W09-4', 'IYYY-\"W\"IW-ID')", "2024-02-29" },
        .{ "to_date('2020-W53', 'IYYY-\"W\"IW')", "2020-12-28" },
        .{ "to_date('2024 100', 'IYYY IDDD')", "2024-04-09" },
        .{ "to_date('2024-20-3', 'YYYY-IW-ID')", error.InvalidArgument },
        .{ "to_date('2460370', 'J')", "2024-02-29" },
        .{ "to_date('2024 2025', 'YYYY YYYY')", error.InvalidValue },
        .{ "to_date('2024년 2월 29일', 'YYYY년 MM월 DD일')", "2024-02-29" },
        .{ "to_date('15th 02 2024', 'DDth MM YYYY')", "2024-02-15" },
        .{ "to_date('2024 02 29', 'FXYYYY-MM-DD')", "2024-02-29" },
        .{ "to_date('2024-2-29', 'FXYYYY-MM-DD')", "2024-02-29" },
        .{ "to_date('2024-02-29', '')", error.ValueOutOfRange },
        .{ "to_date(NULL, 'YYYY')", "NULL" },
    });
}

test "to_timestamp reads times" {
    try expectCases(&.{
        .{
            "to_timestamp('2024-05-15T10:20:30.5', 'YYYY-MM-DD\"T\"HH24:MI:SS.MS')",
            "2024-05-15 10:20:30.5+00",
        },
        .{
            "to_timestamp('2024-05-15 10:20:30.05', 'YYYY-MM-DD HH24:MI:SS.MS')",
            "2024-05-15 10:20:30.05+00",
        },
        .{
            "to_timestamp('2024-05-15 10:20:30.123456', 'YYYY-MM-DD HH24:MI:SS.US')",
            "2024-05-15 10:20:30.123456+00",
        },
        .{
            "to_timestamp('2024-05-15 10:20:30.12', 'YYYY-MM-DD HH24:MI:SS.FF3')",
            "2024-05-15 10:20:30.12+00",
        },
        .{
            "to_timestamp('2024-05-15 01:20 PM', 'YYYY-MM-DD HH12:MI AM')",
            "2024-05-15 13:20:00+00",
        },
        .{
            "to_timestamp('2024-05-15 12:20 a.m.', 'YYYY-MM-DD HH:MI P.M.')",
            "2024-05-15 00:20:00+00",
        },
        .{ "to_timestamp('2024-05-15 13:20 PM', 'YYYY-MM-DD HH12:MI AM')", error.ValueOutOfRange },
        .{ "to_timestamp('2024-05-15 24:20', 'YYYY-MM-DD HH24:MI')", error.ValueOutOfRange },
        .{ "to_timestamp('2024-05-15 10:60', 'YYYY-MM-DD HH24:MI')", error.ValueOutOfRange },
        .{ "to_timestamp('2024-05-15 40000', 'YYYY-MM-DD SSSS')", "2024-05-15 11:06:40+00" },
        .{
            "to_timestamp('2024-05-15 10:20 +09:30', 'YYYY-MM-DD HH24:MI TZH:TZM')",
            "2024-05-15 00:50:00+00",
        },
        .{
            "to_timestamp('2024-05-15 10:20-05', 'YYYY-MM-DD HH24:MITZH')",
            "2024-05-15 15:20:00+00",
        },
        .{ "to_timestamp('2024-05-15 UTC', 'YYYY-MM-DD TZ')", error.InvalidArgument },
        .{ "to_timestamp(1700000000.123456)", "2023-11-14 22:13:20.123456+00" },
        .{ "to_timestamp(-1.5)", "1969-12-31 23:59:58.5+00" },
        .{ "to_timestamp(NULL)", "NULL" },
    });
}

test "a year before the year 1 has BC behind the date" {
    try expectCases(&.{
        .{ "CAST('0001-01-01' AS DATE) - 1", "0001-12-31 BC" },
        .{ "CAST('0001-01-01' AS DATE) - 400", "0002-11-28 BC" },
        .{
            "CAST('0001-01-01' AS TIMESTAMP) - CAST('1 second' AS INTERVAL)",
            "0001-12-31 23:59:59 BC",
        },
        .{ "CAST('0044-03-15 BC' AS DATE)", "0044-03-15 BC" },
        .{ "CAST('0044-03-15 bc' AS DATE)", "0044-03-15 BC" },
        .{ "CAST('0044-03-15BC' AS DATE)", "0044-03-15 BC" },
        .{ "CAST('0044-03-15 AD' AS DATE)", "0044-03-15" },
        .{ "CAST('0001-02-29 BC' AS DATE)", "0001-02-29 BC" },
        .{ "CAST('0044-02-29 BC' AS DATE)", error.ValueOutOfRange },
        .{ "CAST('0045-02-29 BC' AS DATE)", "0045-02-29 BC" },
        .{ "CAST('0000-01-01' AS DATE)", error.ValueOutOfRange },
        .{ "CAST('0000-01-01 BC' AS DATE)", error.ValueOutOfRange },
        .{ "CAST('0044-03-15 BC BC' AS DATE)", error.InvalidValue },
        .{ "CAST('0044-03-15 AD BC' AS DATE)", error.InvalidValue },
        .{ "CAST('2024-01-01 BCE' AS DATE)", error.InvalidValue },
        .{ "CAST('0044-03-15 10:00:00.5 BC' AS TIMESTAMP)", "0044-03-15 10:00:00.5 BC" },
        .{ "CAST('0044-03-15 BC 10:00' AS TIMESTAMP)", "0044-03-15 10:00:00 BC" },
        .{ "CAST('0044-03-15 10:00+09 BC' AS TIMESTAMP)", "0044-03-15 10:00:00 BC" },
        .{ "CAST('0044-03-15 BC' AS TIMESTAMP)", "0044-03-15 00:00:00 BC" },
        .{ "CAST(CAST('0044-03-15 BC' AS DATE) AS TEXT)", "0044-03-15 BC" },
        .{ "CAST('0044-03-15 BC' AS DATE) < CAST('0044-03-15' AS DATE)", "t" },
        .{ "CAST('0044-03-15 BC' AS DATE) = '0044-03-15 BC'", "t" },
        .{ "CAST('0044-03-16 BC' AS DATE) - CAST('0044-03-15 BC' AS DATE)", "1" },
        .{
            "CAST('0044-03-15 BC' AS DATE) + CAST('100 years' AS INTERVAL)",
            "0057-03-15 00:00:00",
        },
        .{ "ARRAY[CAST('0044-03-15 BC' AS DATE)]", "{\"0044-03-15 BC\"}" },
        .{ "to_jsonb(CAST('0044-03-15 BC' AS DATE))", "\"0044-03-15 BC\"" },
        .{ "to_jsonb(CAST('0044-03-15 10:00 BC' AS TIMESTAMP))", "\"0044-03-15T10:00:00 BC\"" },
        .{ "make_date(-44, 3, 15)", "0044-03-15 BC" },
        .{ "make_timestamp(-44, 3, 15, 10, 0, 0)", "0044-03-15 10:00:00 BC" },
        .{ "extract(year FROM CAST('0044-03-15 BC' AS DATE))", "-44" },
        .{
            "to_char(CAST('0044-03-15 BC' AS DATE), 'YYYY-MM-DD BC')",
            "0044-03-15 BC",
        },
        .{
            "date_trunc('year', CAST('0044-03-15 BC' AS TIMESTAMP))",
            "0044-01-01 00:00:00 BC",
        },
        .{
            "date_trunc('century', CAST('0101-12-01 BC' AS TIMESTAMP))",
            "0200-01-01 00:00:00 BC",
        },
        .{
            "date_trunc('decade', CAST('0005-12-01' AS TIMESTAMP))",
            "0001-01-01 00:00:00 BC",
        },
        .{
            "date_trunc('week', CAST('4714-11-26 BC' AS TIMESTAMP))",
            "4714-11-24 00:00:00 BC",
        },
    });
}

test "each date can be read back, and one that is too late is no TIMESTAMP" {
    try expectCases(&.{
        .{ "CAST('4714-11-24 BC' AS DATE)", "4714-11-24 BC" },
        .{ "CAST('4714-11-23 BC' AS DATE)", error.ValueOutOfRange },
        .{ "CAST('4714-11-24 BC' AS DATE) - 1", error.ValueOutOfRange },
        .{ "make_date(-4714, 11, 24)", "4714-11-24 BC" },
        .{ "make_date(-4714, 11, 23)", error.ValueOutOfRange },
        .{ "CAST('4714-11-24 BC' AS TIMESTAMP)", "4714-11-24 00:00:00 BC" },
        .{
            "date_trunc('year', CAST('4714-12-01 BC' AS TIMESTAMP))",
            error.ValueOutOfRange,
        },
        .{ "CAST('5874897-12-31' AS DATE)", "5874897-12-31" },
        .{ "CAST('5874898-01-01' AS DATE)", error.ValueOutOfRange },
        .{ "make_date(5874897, 12, 31)", "5874897-12-31" },
        .{ "make_date(5874898, 1, 1)", error.ValueOutOfRange },
        .{ "to_date('5874897', 'YYYY')", "5874897-01-01" },
        .{ "CAST('5874897-12-31' AS DATE) - 1", "5874897-12-30" },
        .{ "CAST('5874897-12-31' AS TIMESTAMP)", error.ValueOutOfRange },
        .{ "CAST(CAST('5874897-12-31' AS DATE) AS TIMESTAMP)", error.ValueOutOfRange },
        .{
            "CAST('5874897-12-31' AS DATE) + CAST('1 day' AS INTERVAL)",
            error.ValueOutOfRange,
        },
        .{
            "CAST('5874897-12-31' AS DATE) - CAST('2024-01-01' AS TIMESTAMP)",
            error.ValueOutOfRange,
        },
        .{
            "date_trunc('month', CAST('5874897-12-31' AS DATE))",
            error.ValueOutOfRange,
        },
        .{ "to_char(CAST('5874897-12-31' AS DATE), 'YYYY')", error.ValueOutOfRange },
        .{ "to_timestamp('5874897', 'YYYY')", error.ValueOutOfRange },
    });
}

test "intervals with days and hours that fit" {
    try expectCases(&.{
        .{ "justify_days('35 days')", "1 mon 5 days" },
        .{ "justify_days('-35 days 1 mon')", "-5 days" },
        .{ "justify_hours('27 hours')", "1 day 03:00:00" },
        .{ "justify_hours('1 day -25 hours')", "-01:00:00" },
        .{ "justify_interval('1 mon -1 hour')", "29 days 23:00:00" },
        .{ "justify_interval('-1 mon 40 days -30 hours')", "8 days 18:00:00" },
        .{ "justify_interval('1 day -1 hour')", "23:00:00" },
        .{ "justify_interval('-1 mon 1 hour')", "-29 days -23:00:00" },
        .{ "justify_interval('61 days 48:00:01')", "2 mons 3 days 00:00:01" },
        .{ "justify_interval('1 mon -30 days')", "00:00:00" },
        .{ "justify_days(TIME '10:00')", "10:00:00" },
    });
}

test "make_interval takes its parts by place or by name" {
    try expectCases(&.{
        .{ "make_interval()", "00:00:00" },
        .{ "make_interval(1)", "1 year" },
        .{ "make_interval(1, 2, 3, 4, 5, 6, 7.891234)", "1 year 2 mons 25 days 05:06:07.891234" },
        .{ "make_interval(days => 3)", "3 days" },
        .{ "make_interval(secs => 90.5, hours => 1)", "01:01:30.5" },
        .{ "make_interval(1, days => 2)", "1 year 2 days" },
        .{ "make_interval(mins => -5)", "-00:05:00" },
        .{ "make_interval(days => NULL)", "NULL" },
        .{ "make_interval(days => 3, days => 4)", error.ParseError },
        .{ "make_interval(foo => 3)", error.ParseError },
        .{ "TIMESTAMP '2024-01-31' + make_interval(months => 1)", "2024-02-29 00:00:00" },
    });
}

test "date_bin gives the begin of a part of time" {
    try expectCases(&.{
        .{
            "date_bin('15 minutes', TIMESTAMP '2024-02-11 15:44:17', TIMESTAMP '2001-01-01')",
            "2024-02-11 15:30:00",
        },
        .{
            "date_bin('15 minutes', TIMESTAMP '2024-02-11 15:44:17', " ++
                "TIMESTAMP '2001-01-01 00:02:30')",
            "2024-02-11 15:32:30",
        },
        .{
            "date_bin('1 day', TIMESTAMP '2000-02-11 15:44:17', TIMESTAMP '2024-01-01 12:00')",
            "2000-02-11 12:00:00",
        },
        .{
            "date_bin('1 day', TIMESTAMP '2000-02-11', TIMESTAMP '2024-01-01')",
            "2000-02-11 00:00:00",
        },
        .{ "pg_typeof(date_bin('1 hour', now(), now()))", "timestamp with time zone" },
        .{ "date_add('2024-01-31 00:00:00+00'::TIMESTAMPTZ, '1 month')", "2024-02-29 00:00:00+00" },
        .{
            "date_subtract('2024-03-31 00:00:00+00'::TIMESTAMPTZ, '1 month')",
            "2024-02-29 00:00:00+00",
        },
        .{ "make_timestamptz(2024, 1, 2, 3, 4, 5.5)", "2024-01-02 03:04:05.5+00" },
        .{ "isfinite(DATE '2024-01-01')", "t" },
        .{ "isfinite(NULL::DATE)", "NULL" },
    });
}

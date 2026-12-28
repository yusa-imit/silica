//! The operators and the mathematical functions, checked against the answers of PostgreSQL 16.

const std = @import("std");
const cast = @import("cast.zig");
const joining = @import("joining.zig");
const numeric = @import("numeric.zig");
const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;
const expectCases = answer_test.expectCases;
const Value = @import("executor.zig").Value;
const allocator = std.testing.allocator;

// ── Types ──

/// One value of each type. The order is the one of the rows and columns of `operators`.
const operands = [_][]const u8{
    "7",
    "1.5",
    "CAST(2.5 AS REAL)",
    "CAST('2024-02-29' AS DATE)",
    "CAST('01:00' AS TIME)",
    "CAST('2024-02-29 13:14:15' AS TIMESTAMP)",
    "CAST('1 hour' AS INTERVAL)",
    "CAST('5' AS TEXT)",
    "true",
    "x'61'",
    "CAST('a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11' AS UUID)",
    "ARRAY[7]",
};

/// The type of the result for each two types, and a hyphen where there is no operator: INTEGER,
/// NUMERIC, REAL, DATE, TIME, timeStamp, interVal, teXt, Bytes and Array. The types of the left
/// side are the lines. Those that are missing have no operator at all.
const operators = [_]struct { []const u8, []const []const u8 }{
    .{
        "+",
        &.{
            "inrd--------", // PostgreSQL adds only its smaller integers to a DATE.
            "nnr---------",
            "rrr---------",
            "d---s-s-----",
            "---s-st-----",
            "----s-s-----",
            "---stsv-----",
        },
    },
    .{ "-", &.{
        "inr---------",
        "nnr---------",
        "rrr---------",
        "d--isvs-----",
        "----v-t-----",
        "---vsvs-----",
        "----v-v-----",
    } },
    .{ "*", &.{
        "inr-v-v-----",
        "nnr-v-v-----",
        "rrr-v-v-----",
        "------------",
        "vvv---------",
        "------------",
        "vvv---------",
    } },
    .{ "/", &.{
        "inr---------",
        "nnr---------",
        "rrr---------",
        "------------",
        "vvv---------",
        "------------",
        "vvv---------",
    } },
    .{ "%", &.{
        "in----------",
        "nn----------",
    } },
    .{ "||", &.{
        "-------x---a",
        "-------x---a",
        "-------x---a",
        "-------x----",
        "-------x----",
        "-------x----",
        "-------x----",
        "xxxxxxxxxxx-",
        "-------x----",
        "-------x-b--",
        "-------x----",
        "aaa--------a",
    } },
};

fn letterOf(value: Value) u8 {
    return switch (value) {
        .integer => 'i',
        .numeric => 'n',
        .real => 'r',
        .date => 'd',
        .time => 't',
        .timestamp => 's',
        .interval => 'v',
        .text => 'x',
        .blob => 'b',
        .array => 'a',
        else => '?',
    };
}

test "operators take the types that they take in PostgreSQL" {
    var session = try Session.init(&.{});
    defer session.deinit();
    var buffer: [256]u8 = undefined;
    for (operators) |entry| {
        const operator, const lines = entry;
        for (operands, 0..) |left, i| {
            var line: [operands.len]u8 = undefined;
            for (operands, &line) |right, *letter| {
                const format = "SELECT {s} {s} {s}";
                const sql = try std.fmt.bufPrint(&buffer, format, .{ left, operator, right });
                letter.* = try resultLetter(&session, sql);
            }
            errdefer std.log.err("{s} {s}", .{ left, operator });
            const none: [operands.len]u8 = @splat('-');
            const expected = if (i < lines.len) lines[i] else &none;
            try std.testing.expectEqualStrings(expected, &line);
        }
    }
}

/// The letter for the value of a SELECT, and a hyphen if its operator does not take the types.
fn resultLetter(session: *Session, sql: []const u8) !u8 {
    var result = session.db.exec(sql) catch |err| return missingOperator(err);
    defer result.close(allocator);
    var row = (result.rows.?.next() catch |err| return missingOperator(err)).?;
    defer row.deinit();
    return letterOf(row.values[0]);
}

fn missingOperator(err: anyerror) !u8 {
    return switch (err) {
        error.TypeError, error.TypeMismatch, error.AnalysisError => '-',
        else => err,
    };
}

// ── Values ──

test "integers that become too large are errors" {
    try expectCases(&.{
        .{ "9223372036854775807 + 1", error.ValueOutOfRange },
        .{ "-9223372036854775807 - 2", error.ValueOutOfRange },
        .{ "9223372036854775807 * 2", error.ValueOutOfRange },
        .{ "-(-9223372036854775807 - 1)", error.ValueOutOfRange },
        .{ "(-9223372036854775807 - 1) / -1", error.ValueOutOfRange },
        .{ "(-9223372036854775807 - 1) % -1", "0" },
        .{ "abs(-9223372036854775807 - 1)", error.ValueOutOfRange },
        .{ "-7 / 2", "-3" },
        .{ "-7 % 3", "-1" },
        .{ "7 % -3", "1" },
        .{ "7 / 0", error.DivisionByZero },
        .{ "7 % 0", error.DivisionByZero },
        .{ "0 / 7", "0" },
        .{ "9223372036854775808", "9223372036854775808" },
        .{ "9223372036854775808 - 1", "9223372036854775807" },
    });
}

test "decimals are exact" {
    try expectCases(&.{
        .{ "0.1 + 0.2", "0.3" },
        .{ "1.50 + 1", "2.50" },
        .{ "1.5 - 1.50", "0.00" },
        .{ "1.10 * 1.10", "1.2100" },
        .{ "-1.5 * 2", "-3.0" },
        .{ "1 / 3.0", "0.33333333333333333333" },
        .{ "2 / 3.0", "0.66666666666666666667" },
        .{ "1.0 / 8", "0.12500000000000000000" },
        .{ "100000.0 / 3", "33333.333333333333" },
        .{ "0.00001 / 3", "0.000003333333333333333333" },
        .{ "CAST(1 AS NUMERIC) / 3", "0.33333333333333333333" },
        .{
            "CAST('12345678901234567890.123456789' AS NUMERIC) + 1",
            "12345678901234567891.123456789",
        },
        .{ "12345678901234567890 * 1234567890", "15241578751714678875019052100" },
        // PostgreSQL has more digits.
        .{
            "CAST('99999999999999999999999999999999999999' AS NUMERIC) * 10",
            error.ValueOutOfRange,
        },
        // PostgreSQL has more digits.
        .{
            "CAST('99999999999999999999999999999999999999' AS NUMERIC) + " ++
                "CAST('99999999999999999999999999999999999999' AS NUMERIC)",
            error.ValueOutOfRange,
        },
        .{
            "0.12345678901234567890 * 0.12345678901234567890",
            "0.01524157875323883675019051998750190521",
        },
        .{ "5.5 % 2", "1.5" },
        .{ "-5.5 % 2", "-1.5" },
        .{ "5.5 % -0.4", "0.3" },
        .{ "1.5 / 0", error.DivisionByZero },
        .{ "1.5 % 0.0", error.DivisionByZero },
    });
}

test "reals that become too large or too small are errors" {
    try expectCases(&.{
        .{ "CAST(0.1 AS REAL) + CAST(0.2 AS REAL)", "0.30000000000000004" },
        .{ "CAST(0.1 AS REAL) + 1.5", "1.6" },
        .{ "CAST('1e308' AS REAL) * 10", error.ValueOutOfRange },
        .{ "CAST('1e308' AS REAL) + CAST('1e308' AS REAL)", error.ValueOutOfRange },
        .{ "CAST('1e-308' AS REAL) * CAST('1e-308' AS REAL)", error.ValueOutOfRange },
        .{ "CAST(1.5 AS REAL) / 0", error.DivisionByZero },
        .{ "CAST('NaN' AS REAL) + 1", "NaN" },
        .{ "CAST('Infinity' AS REAL) - 1", "Infinity" },
        .{ "CAST(7 AS REAL) / 2", "3.5" },
    });
}

test "the text of a real has an exponent where the number is very large or small" {
    try expectCases(&.{
        .{ "CAST(1e15::FLOAT8 AS TEXT)", "1e+15" },
        .{ "CAST(999999999999999::FLOAT8 AS TEXT)", "999999999999999" },
        .{ "CAST(-1234567890123456::FLOAT8 AS TEXT)", "-1.234567890123456e+15" },
        .{ "CAST(0.0001::FLOAT8 AS TEXT)", "0.0001" },
        .{ "CAST(0.000099::FLOAT8 AS TEXT)", "9.9e-05" },
        .{ "CAST(ARRAY[1.5e300, 1e-7, 0]::FLOAT8[] AS TEXT)", "{1.5e+300,1e-07,0}" },
        .{ "to_json(1e20::FLOAT8)::TEXT", "1e+20" },
        .{ "to_jsonb(1e20::FLOAT8)::TEXT", "100000000000000000000" },
        .{ "'1e+20'::FLOAT8 = 1e20", "t" },
    });
}

test "the second end of BETWEEN is not computed if the first one decides" {
    try expectCases(&.{
        .{ "1 BETWEEN 2 AND 1/0", "f" },
        .{ "1 NOT BETWEEN 2 AND 1/0", "t" },
        .{ "1 BETWEEN NULL AND 1/0", error.DivisionByZero },
    });
}

test "a text of the statement takes the type that its operator needs" {
    try expectCases(&.{
        .{ "'5' + 1", "6" },
        .{ "1 + '5'", "6" },
        .{ "'1.5' * 2.0", "3.00" },
        .{ "'1.5' + 1", error.InvalidValue },
        .{ "'a' + 1", error.InvalidValue },
        .{ "'5' + '5'", error.TypeError },
        .{ "'5' * CAST('1 day' AS INTERVAL)", "5 days" },
        .{ "CAST('2024-02-29' AS DATE) - '2024-02-01'", "28" },
        .{ "CAST('2024-02-29 10:00' AS TIMESTAMP) - '2024-02-29'", "10:00:00" },
        .{ "CAST('2024-02-29' AS TIMESTAMP) + '1 day'", "2024-03-01 00:00:00" },
        .{ "CAST('10:00' AS TIME) + '30 minutes'", "10:30:00" },
        .{ "CAST('5' AS TEXT) + 1", error.AnalysisError },
        .{ "true + 1", error.AnalysisError },
    });
}

test "dates, times and intervals" {
    try expectCases(&.{
        .{ "CAST('2024-02-29' AS DATE) - CAST('2023-02-28' AS DATE)", "366" },
        .{ "CAST('2024-01-31' AS DATE) + CAST('1 month' AS INTERVAL)", "2024-02-29 00:00:00" },
        .{ "CAST('2023-01-31' AS DATE) + CAST('1 month' AS INTERVAL)", "2023-02-28 00:00:00" },
        .{
            "CAST('2024-03-31' AS TIMESTAMP) - CAST('1 month 1 day' AS INTERVAL)",
            "2024-02-28 00:00:00",
        },
        .{ "CAST('2024-02-29' AS DATE) + CAST('1 year' AS INTERVAL)", "2025-02-28 00:00:00" },
        .{ "CAST('2024-02-29' AS DATE) + CAST('10:30' AS TIME)", "2024-02-29 10:30:00" },
        .{
            "CAST('2024-03-01 01:00' AS TIMESTAMP) - CAST('2024-02-28 02:30' AS TIMESTAMP)",
            "1 day 22:30:00",
        },
        .{
            "CAST('2024-02-28 02:30' AS TIMESTAMP) - CAST('2024-03-01 01:00' AS TIMESTAMP)",
            "-1 days -22:30:00",
        },
        .{ "CAST('23:30' AS TIME) + CAST('1 hour' AS INTERVAL)", "00:30:00" },
        .{ "CAST('00:30' AS TIME) - CAST('1 hour' AS INTERVAL)", "23:30:00" },
        .{ "CAST('10:30' AS TIME) - CAST('11:45' AS TIME)", "-01:15:00" },
        .{ "CAST('1 day' AS INTERVAL) + CAST('-1 hour' AS INTERVAL)", "1 day -01:00:00" },
        .{ "CAST('1 month' AS INTERVAL) / 2", "15 days" },
        .{ "CAST('1 month 15 days' AS INTERVAL) * 1.5", "1 mon 37 days 12:00:00" },
        .{ "CAST('1 day' AS INTERVAL) / 3", "08:00:00" },
        .{ "CAST('1 day' AS INTERVAL) / 0", error.DivisionByZero },
        .{ "-CAST('1 day -2 hours' AS INTERVAL)", "-1 days +02:00:00" },
        .{ "3 * CAST('08:00' AS TIME)", "24:00:00" },
        .{ "CAST('2147483647 days' AS INTERVAL) + CAST('1 day' AS INTERVAL)", error.InvalidValue },
        .{ "CAST('294276-12-31' AS TIMESTAMP) + CAST('1 day' AS INTERVAL)", error.ValueOutOfRange },
    });
}

test "joining texts, bytes and arrays" {
    try expectCases(&.{
        .{ "'a' || 1", "a1" },
        .{ "1 || 'a'", "1a" },
        .{ "CAST('a' AS TEXT) || 1.50", "a1.50" },
        .{ "'a' || true", "atrue" },
        .{ "'a' || CAST('2024-02-29' AS DATE)", "a2024-02-29" },
        .{ "CAST('1 day' AS INTERVAL) || CAST(' ago' AS TEXT)", "1 day ago" },
        .{ "'a' || NULL", "NULL" },
        .{ "1 || 2", error.TypeError },
        .{ "true || false", error.TypeError },
        .{ "x'01' || x'02'", "\\x0102" },
        .{ "x'01' || 'a'", "\\x0161" },
        .{ "x'01' || CAST('a' AS TEXT)", "\\x01a" },
        .{ "ARRAY[1,2] || 3", "{1,2,3}" },
        .{ "3 || ARRAY[1,2]", "{3,1,2}" },
        .{ "ARRAY[1,2] || ARRAY[3]", "{1,2,3}" },
        .{ "ARRAY[1,2] || '{3,4}'", "{1,2,3,4}" },
        .{ "ARRAY[1,2] || 2.5", "{1,2,2.5}" },
        .{ "ARRAY[1,2] || ARRAY[CAST(0.5 AS REAL)]", "{1,2,0.5}" },
        .{ "ARRAY[1,2] || NULL", "{1,2}" },
        .{ "ARRAY[1,2] || 'a'", error.InvalidValue },
        .{ "ARRAY[1,2] || CAST('3' AS TEXT)", error.TypeMismatch },
        .{ "ARRAY['a'] || CAST('b' AS TEXT)", "{a,b}" },
        .{ "CAST('{}' AS INTEGER[]) || 1", "{1}" },
    });
}

test "mathematical functions" {
    try expectCases(&.{
        .{ "abs(-1.50)", "1.50" },
        .{ "abs(CAST(-2.5 AS REAL))", "2.5" },
        .{ "round(2.5)", "3" },
        .{ "round(-2.5)", "-3" },
        .{ "round(CAST(2.5 AS REAL))", "2" },
        .{ "round(CAST(3.5 AS REAL))", "4" },
        .{ "round(2.345, 2)", "2.35" },
        .{ "round(1250, -2)", "1300" },
        .{ "round(1250.0, -2)", "1300" },
        .{ "round(1.5, 3)", "1.500" },
        .{ "trunc(-2.7)", "-2" },
        .{ "trunc(2.789, 1)", "2.7" },
        .{ "trunc(1299, -2)", "1200" },
        .{ "floor(-2.5)", "-3" },
        .{ "ceil(-2.5)", "-2" },
        .{ "ceiling(2.1)", "3" },
        .{ "floor(7)", "7" },
        .{ "sign(-2.5)", "-1" },
        .{ "sign(0)", "0" },
        .{ "mod(-7, 3)", "-1" },
        .{ "mod(5.5, 2)", "1.5" },
        .{ "mod(5, 0)", error.DivisionByZero },
        .{ "mod(5.5, 0)", error.DivisionByZero },
        .{ "sqrt(-1)", error.InvalidArgument },
        .{ "sqrt(CAST(2 AS REAL))", "1.4142135623730951" },
        .{ "ln(0)", error.InvalidArgument },
        .{ "ln(-1)", error.InvalidArgument },
        .{ "log(0)", error.InvalidArgument },
        .{ "log(100)", "2" },
        .{ "log(2, 8)", "3" },
        .{ "log(1, 8)", error.DivisionByZero },
        .{ "log(0, 8)", error.InvalidArgument },
        .{ "log(2, 0)", error.InvalidArgument },
        .{ "asin(2)", error.ValueOutOfRange },
        .{ "cot(0)", "Infinity" },
        .{ "exp(CAST(1000 AS REAL))", error.ValueOutOfRange },
        .{ "exp(0)", "1" },
        .{ "power(0, -1)", error.InvalidArgument },
        .{ "power(-8, 0.5)", error.InvalidArgument },
        .{ "power(2, 10)", "1024" },
        .{ "power(CAST(2 AS REAL), 0.5)", "1.4142135623730951" },
        .{ "acos(2)", error.ValueOutOfRange },
        .{ "degrees(pi())", "180" },
        .{ "width_bucket(5.35, 0.024, 10.06, 5)", "3" },
        .{ "width_bucket(5, 10, 0, 5)", "3" },
        .{ "width_bucket(-1, 0, 10, 5)", "0" },
        .{ "width_bucket(11, 0, 10, 5)", "6" },
        .{ "width_bucket(5, 0, 10, 0)", error.InvalidArgument },
        .{ "abs(true)", error.TypeError },
        .{ "round('2.5')", "2" },
        .{ "floor(NULL)", "NULL" },
    });
}

test "a number with a point or an exponent is a decimal" {
    try expectCases(&.{
        .{ "1.50", "1.50" },
        .{ "1e3", "1000" },
        .{ "1.5e-3", "0.0015" },
        .{ ".5", "0.5" },
        .{ "1e300 > 1", "t" },
        // PostgreSQL has more digits.
        .{ "1234567890123456789012345678901234567890123", error.ValueOutOfRange },
        .{ "CAST(1.005 AS NUMERIC(10,2))", "1.01" },
        .{ "CAST(2.5 AS INTEGER)", "3" },
        .{ "CAST(-2.5 AS INTEGER)", "-3" },
        .{ "1.0 = 1", "t" },
        .{ "CAST(0.1 AS REAL) = 0.1", "t" },
        .{ "coalesce(NULL, 2.50)", "2.50" },
        .{ "CASE WHEN false THEN 1 ELSE 2.50 END", "2.50" },
    });
}

test "a number in an interval has a unit, or a place that tells it" {
    try expectCases(&.{
        .{ "CAST('5 04:05:06' AS INTERVAL)", "5 days 04:05:06" },
        .{ "CAST('1 mon 5 04:05' AS INTERVAL)", "1 mon 5 days 04:05:00" },
        .{ "CAST('5' AS INTERVAL)", "00:00:05" },
        .{ "CAST('5.5 04:05' AS INTERVAL)", "5 days 16:05:00" },
        .{ "CAST('1-2' AS INTERVAL)", "1 year 2 mons" },
        .{ "CAST('-1-2 3 4:05:06' AS INTERVAL)", "-1 years -2 mons +3 days 04:05:06" },
        .{ "CAST('1 day -04:05' AS INTERVAL)", "1 day -04:05:00" },
        .{ "CAST('1 hour 2 days ago' AS INTERVAL)", "-2 days -01:00:00" },
        .{ "CAST('5 6' AS INTERVAL)", error.InvalidValue },
        .{ "CAST('5 1 day' AS INTERVAL)", error.InvalidValue },
        .{ "CAST('1 day 5 04:05' AS INTERVAL)", error.InvalidValue },
        .{ "CAST('2024-03-01' AS INTERVAL)", error.InvalidValue },
        .{ "CAST('1-13' AS INTERVAL)", error.ValueOutOfRange },
        .{ "CAST('1 day 2 days' AS INTERVAL)", error.InvalidValue },
        .{ "CAST('1 hour 04:05' AS INTERVAL)", error.InvalidValue },
        .{ "CAST('1day2hours' AS INTERVAL)", error.InvalidValue },
        .{ "CAST('day' AS INTERVAL)", error.InvalidValue },
    });
}

test "functions that make a text take values of all types" {
    try expectCases(&.{
        .{ "concat('x', 1, 1.50, true, NULL, CAST('2024-02-29' AS DATE))", "x11.50t2024-02-29" },
        .{ "concat_ws(',', 1, 1.50, true, NULL, CAST('10:30' AS TIME))", "1,1.50,t,10:30:00" },
        .{ "array_to_string(ARRAY[1.5, 2.50, NULL], ',', '*')", "1.5,2.50,*" },
        .{ "array_to_string(ARRAY[true, false], ',')", "t,f" },
        .{ "array_to_string(ARRAY[CAST('2024-02-29' AS DATE)], ',')", "2024-02-29" },
        // PostgreSQL has a blank after each comma.
        .{
            "json_build_array(1.50, CAST('2024-02-29' AS DATE), CAST('2024-02-29 10:30' " ++
                "AS TIMESTAMP), true, NULL)",
            "[1.50, \"2024-02-29\", \"2024-02-29T10:30:00\", true, null]",
        },
        .{ "to_json(CAST('1 day' AS INTERVAL))", "\"1 day\"" },
        .{ "to_json(1.50)", "1.50" },
        .{ "make_time(1, 2, 3.123456)", "01:02:03.123456" },
    });
}

test "lists of lists are joined" {
    const row = [_]Value{ .{ .integer = 1 }, .{ .integer = 2 } };
    const rows = [_]Value{ .{ .array = &row }, .{ .array = &row } };
    const cases = [_]struct { Value, Value, []const u8 }{
        .{ .{ .array = &rows }, .{ .array = &row }, "{{1,2},{1,2},{1,2}}" },
        .{ .{ .array = &row }, .{ .array = &rows }, "{{1,2},{1,2},{1,2}}" },
        .{ .{ .array = &rows }, .{ .array = &rows }, "{{1,2},{1,2},{1,2},{1,2}}" },
        .{ .{ .array = &.{} }, .{ .array = &rows }, "{{1,2},{1,2}}" },
    };
    for (cases) |case| {
        const left, const right, const expected = case;
        const joined = try joining.join(allocator, left, right);
        defer joined.free(allocator);
        const text = try cast.format(allocator, joined);
        defer allocator.free(text);
        try std.testing.expectEqualStrings(expected, text);
    }
    const one: Value = .{ .array = row[0..1] };
    try std.testing.expectError(
        error.TypeError,
        joining.join(allocator, .{ .array = &rows }, one),
    );
    try std.testing.expectError(
        error.TypeError,
        joining.join(allocator, .{ .array = &rows }, row[0]),
    );
}

test "a product is exact, and a quotient the nearest one" {
    var prng: std.Random.DefaultPrng = .init(std.testing.random_seed);
    const random = prng.random();
    for (0..20_000) |_| {
        const a = randomNumeric(random);
        const b = randomNumeric(random);
        const product = try numeric.multiply(a, b);
        try std.testing.expectEqual(a.scale + b.scale, product.scale);
        try std.testing.expectEqual(@as(i256, a.value) * b.value, product.value);
        if (b.value == 0) {
            try std.testing.expectError(error.DivisionByZero, numeric.divide(a, b));
            continue;
        }
        // The rest of a - quotient * b is at most the half of b in the last place of the quotient.
        const quotient = try numeric.divide(a, b);
        const scale = @as(u32, quotient.scale) + b.scale;
        const exact = a.value * std.math.pow(i256, 10, scale - a.scale);
        const rest = exact - @as(i256, quotient.value) * b.value;
        try std.testing.expect(2 * @abs(rest) <= @abs(b.value));
    }
}

fn randomNumeric(random: std.Random) Value.Numeric {
    const bits_count = random.uintAtMost(u6, 40);
    const value = random.int(i64) >> @intCast(63 - @as(u6, @min(bits_count, 63)));
    return .{ .value = value, .scale = random.uintAtMost(u8, 9) };
}

test "gcd, lcm, div and factorial" {
    try expectCases(&.{
        .{ "gcd(12, 18)", "6" },
        .{ "gcd(0, 0)", "0" },
        .{ "gcd(-4, 6)", "2" },
        .{ "gcd(NULL, 3)", "NULL" },
        .{ "gcd(1.5, 0.6)", "0.3" },
        .{ "gcd(3, 1.5)", "1.5" },
        .{ "pg_typeof(gcd(1, 2::BIGINT))", "bigint" },
        .{ "gcd((-9223372036854775808)::BIGINT, 6)", "2" },
        .{ "gcd((-9223372036854775808)::BIGINT, 0)", error.ValueOutOfRange },
        .{ "lcm(4, 6)", "12" },
        .{ "lcm(0, 5)", "0" },
        .{ "lcm(-4, 6)", "12" },
        .{ "lcm(1.5, 0.6)", "3.0" },
        .{ "lcm(9223372036854775807, 2)", error.ValueOutOfRange },
        .{ "div(9, 4)", "2" },
        .{ "div(-9, 4)", "-2" },
        .{ "div(9.5, 2)", "4" },
        .{ "div(1.234, 0.1)", "12" },
        .{ "div(1, 0)", error.DivisionByZero },
        .{ "factorial(0)", "1" },
        .{ "factorial(20)", "2432902008176640000" },
        .{ "factorial(33)", "8683317618811886495518194401280000000" },
        .{ "factorial(-1)", error.ValueOutOfRange },
    });
}

test "the decimals that a number needs" {
    try expectCases(&.{
        .{ "scale(1.500)", "3" },
        .{ "scale(5)", "0" },
        .{ "min_scale(1.500)", "1" },
        .{ "min_scale(0.00)", "0" },
        .{ "trim_scale(1.500)", "1.5" },
        .{ "trim_scale(100.00)", "100" },
    });
}

test "# is the exclusive or of two whole numbers" {
    try expectCases(&.{
        .{ "5 # 3", "6" },
        .{ "-1 # 0", "-1" },
        .{ "NULL # 3", "NULL" },
        .{ "'5' # 3", "6" },
        .{ "'5' | 3", "7" },
        .{ "7#3", "4" },
        .{ "1 | 2 # 3 & 4", "0" },
        .{ "2 + 1 # 7", "4" },
        .{ "5 # 3 = 6", "t" },
        .{ "pg_typeof(5::SMALLINT # 3::SMALLINT)", "smallint" },
        .{ "'{\"a\":1}'::JSONB #> '{a}'", "1" },
    });
}

test "roots and the absolute value have operators" {
    try expectCases(&.{
        .{ "|/ 25", "5" },
        .{ "||/ 1000.0", "10" },
        .{ "@ -5.5", "5.5" },
        .{ "|/ 25 + 11", "6" },
        .{ "@ -5 + 3", "2" },
        .{ "@ -5 * 2", "10" },
        .{ "1 + @ -5", "6" },
        .{ "- @ -5", "-5" },
        .{ "'a' || @ -5", "a5" },
        .{ "|/ -1.0", error.InvalidArgument },
        .{ "1|/*c*/2", "3" },
    });
}

test "functions of an angle in degrees are exact" {
    try expectCases(&.{
        .{ "sind(30)", "0.5" },
        .{ "cosd(60)", "0.5" },
        .{ "tand(45)", "1" },
        .{ "cotd(45)", "1" },
        .{ "sind(-750)", "-0.5" },
        .{ "cosd(210)", "-0.8660254037844387" },
        .{ "tand(135)", "-1" },
        .{ "tand(90)", "Infinity" },
        .{ "cotd(180)", "-Infinity" },
        .{ "asind(0.5)", "30" },
        .{ "acosd(-0.5)", "120" },
        .{ "atand(1)", "45" },
        .{ "atan2d(1, -1)", "135" },
        .{ "asind(1.5)", error.ValueOutOfRange },
        .{ "sind('Infinity')", error.ValueOutOfRange },
        .{ "sind('NaN')", "NaN" },
    });
}

test "hyperbolic functions" {
    try expectCases(&.{
        .{ "sinh(0)", "0" },
        .{ "cosh(0)", "1" },
        .{ "tanh(0)", "0" },
        .{ "asinh(0)", "0" },
        .{ "acosh(1)", "0" },
        .{ "atanh(0)", "0" },
        .{ "atanh(-1)", "-Infinity" },
        .{ "cosh('-Infinity')", "Infinity" },
        .{ "acosh(0.5)", error.ValueOutOfRange },
        .{ "atanh(1.5)", error.ValueOutOfRange },
        .{ "round(sinh(1)::NUMERIC, 10)", "1.1752011936" },
        .{ "round(asinh(1)::NUMERIC, 10)", "0.8813735870" },
        .{ "log10(1000)", "3" },
        .{ "log10(0)", error.InvalidArgument },
        .{ "cbrt(-8)", "-2" },
    });
}

test "bit_xor and any_value of many rows" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (n INTEGER, s SMALLINT, name TEXT)",
        "INSERT INTO t VALUES (NULL, 6, NULL), (5, 3, 'b'), (3, NULL, 'b')",
    });
    defer session.deinit();
    try session.expect("SELECT bit_xor(n), bit_xor(s) FROM t", "6|5");
    try session.expect("SELECT pg_typeof(bit_xor(s)) FROM t", "smallint");
    try session.expect("SELECT any_value(name), pg_typeof(any_value(n)) FROM t", "b|integer");
    try session.expect("SELECT bit_xor(n), any_value(name) FROM t WHERE n > 9", "NULL|NULL");
    try session.expect("SELECT any_value(n) FROM t WHERE name IS NULL", "NULL");
    try session.expect("SELECT name, bit_xor(n) FROM t GROUP BY 1 ORDER BY 1", "b|6;NULL|NULL");
}

//! Queries inside other statements: subqueries, LIMIT, and functions whose body is SQL. The answers
//! are those of PostgreSQL 16.

const Session = @import("answer_test.zig").Session;

test "a subquery that stands for a value has at most one row" {
    var session = try Session.init(&.{
        "CREATE TABLE n (id INTEGER PRIMARY KEY, x INTEGER, t TEXT)",
        "INSERT INTO n VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'c'), (4, NULL, NULL)",
    });
    defer session.deinit();
    try session.expectError(error.CardinalityViolation, "SELECT (SELECT id FROM n)");
    try session.expect("SELECT (SELECT id FROM n WHERE id = 2)", "2");
    try session.expect("SELECT (SELECT id FROM n WHERE id > 100)", "NULL");
    try session.expect("SELECT (SELECT id FROM n ORDER BY id LIMIT 1)", "1");
    try session.expectError(
        error.CardinalityViolation,
        "SELECT id, (SELECT b.id FROM n b WHERE b.x > n.x) FROM n ORDER BY n.id",
    );
    try session.expectError(
        error.CardinalityViolation,
        "SELECT id FROM n WHERE x = (SELECT x FROM n WHERE id < 3)",
    );
    try session.expectError(
        error.CardinalityViolation,
        "SELECT (SELECT count(*) FROM n GROUP BY x)",
    );
    try session.expectError(error.CardinalityViolation, "SELECT sum((SELECT id FROM n)) FROM n");
    try session.expectError(error.AnalysisError, "SELECT (SELECT id, x FROM n WHERE id = 1)");
    try session.expect(
        "SELECT id FROM n WHERE CASE WHEN id = 100 THEN (SELECT id FROM n) ELSE 1 END = " ++
            "1 ORDER BY id",
        "1;2;3;4",
    );
    try session.expectError(error.CardinalityViolation, "UPDATE n SET x = (SELECT id FROM n)");
    try session.expectError(
        error.CardinalityViolation,
        "UPDATE n SET x = 1 WHERE id = (SELECT id FROM n)",
    );
    try session.expectError(
        error.CardinalityViolation,
        "DELETE FROM n WHERE id = (SELECT id FROM n)",
    );
    try session.expectError(
        error.CardinalityViolation,
        "INSERT INTO n (id, x) VALUES (50, (SELECT id FROM n))",
    );
    try session.expect("SELECT id, x FROM n ORDER BY id", "1|10;2|20;3|30;4|NULL");
}

test "an error in a subquery is an error of the statement" {
    var session = try Session.init(&.{
        "CREATE TABLE n (id INTEGER PRIMARY KEY, x INTEGER, t TEXT)",
        "INSERT INTO n VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'c'), (4, NULL, NULL)",
    });
    defer session.deinit();
    try session.expectError(error.DivisionByZero, "SELECT (SELECT 1 / 0)");
    try session.expectError(error.DivisionByZero, "SELECT id FROM n ORDER BY (SELECT 1 / 0)");
    try session.expectError(
        error.DivisionByZero,
        "SELECT id FROM n WHERE x IN (SELECT 1 / (id - 1) FROM n)",
    );
    try session.expectError(
        error.DivisionByZero,
        "SELECT id FROM n WHERE EXISTS (SELECT 1 FROM n WHERE 1 / (id - 1) > 0)",
    );
    try session.expectError(
        error.InvalidValue,
        "SELECT (SELECT CAST(t AS INTEGER) FROM n WHERE id = 1)",
    );
    try session.expect(
        "SELECT id FROM n WHERE EXISTS (SELECT 1 / (id - 1) FROM n) ORDER BY id",
        "1;2;3;4",
    );
    try session.expect("SELECT EXISTS (SELECT count(*) FROM n WHERE false)", "t");
    try session.expect("SELECT EXISTS (SELECT 1 FROM n WHERE false)", "f");
    try session.expect(
        "SELECT EXISTS (SELECT count(*) FROM n GROUP BY x HAVING count(*) > 5)",
        "f",
    );
    try session.expect("SELECT EXISTS (SELECT id FROM n GROUP BY id)", "t");
    try session.expect("SELECT EXISTS (SELECT x FROM n WHERE false GROUP BY ROLLUP (x))", "t");
    try session.expect("SELECT EXISTS (SELECT DISTINCT id FROM n ORDER BY id)", "t");
    try session.expect("SELECT EXISTS (SELECT id FROM n LIMIT 0)", "f");
    try session.expect("SELECT EXISTS (SELECT id FROM n OFFSET 100)", "f");
    try session.expect("SELECT EXISTS (SELECT id FROM n WHERE false UNION SELECT 1)", "t");
    try session.expectError(error.AnalysisError, "SELECT EXISTS (SELECT typo FROM n)");
}

test "LIMIT and OFFSET take any number, and no other value" {
    var session = try Session.init(&.{
        "CREATE TABLE n (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO n VALUES (1, 10), (2, 20), (3, 30), (4, NULL)",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM n ORDER BY id LIMIT 0", "");
    try session.expect("SELECT id FROM n ORDER BY id LIMIT NULL OFFSET NULL", "1;2;3;4");
    try session.expect("SELECT id FROM n ORDER BY id LIMIT '2'", "1;2");
    try session.expect("SELECT id FROM n ORDER BY id LIMIT 1 + 1 OFFSET 1", "2;3");
    try session.expect("SELECT id FROM n ORDER BY id LIMIT (SELECT 2)", "1;2");
    try session.expect("SELECT id FROM n UNION SELECT 77 ORDER BY id LIMIT 1 OFFSET 4", "77");
    try session.expect(
        "SELECT id, (SELECT b.x FROM n b ORDER BY b.id LIMIT 1 OFFSET a.id - 1) FROM n a " ++
            "ORDER BY a.id",
        "1|10;2|20;3|30;4|NULL",
    );
    try session.expectError(error.ValueOutOfRange, "SELECT id FROM n ORDER BY id LIMIT -1");
    try session.expectError(error.ValueOutOfRange, "SELECT id FROM n ORDER BY id OFFSET -1");
    try session.expectError(
        error.ValueOutOfRange,
        "SELECT id FROM n UNION SELECT 77 ORDER BY id LIMIT -5",
    );
    try session.expectError(
        error.ValueOutOfRange,
        "SELECT id FROM n ORDER BY id FETCH FIRST -1 ROWS ONLY",
    );
    try session.expectError(error.DivisionByZero, "SELECT id FROM n ORDER BY id LIMIT 1 / 0");
    try session.expectError(error.InvalidValue, "SELECT id FROM n ORDER BY id LIMIT 'abc'");
    try session.expectError(error.AnalysisError, "SELECT id FROM n ORDER BY id LIMIT x");
    try session.expectError(
        error.CardinalityViolation,
        "SELECT id FROM n ORDER BY id LIMIT (SELECT id FROM n)",
    );
}

test "a statement with a parameter needs a value for it" {
    var session = try Session.init(&.{
        "CREATE TABLE n (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO n VALUES (1, 10)",
    });
    defer session.deinit();
    try session.expectError(error.UnboundParameter, "SELECT $1");
    try session.expectError(error.UnboundParameter, "SELECT id FROM n WHERE id = $1");
    try session.expectError(error.UnboundParameter, "INSERT INTO n (id) VALUES ($1)");
    try session.expectError(error.UnboundParameter, "UPDATE n SET x = $1");
    try session.expectError(error.UnboundParameter, "DELETE FROM n WHERE id = $1");
    try session.expectError(
        error.UnboundParameter,
        "CREATE VIEW v AS SELECT id FROM n WHERE id = $1",
    );
    try session.expect("SELECT * FROM n", "1|10");
}

test "a function runs its query with the arguments" {
    var session = try Session.init(&.{
        "CREATE TABLE n (id INTEGER PRIMARY KEY, x INTEGER, t TEXT)",
        "INSERT INTO n VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'c'), (4, NULL, NULL)",
        "CREATE FUNCTION plus_one(k INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT k + 1'",
        "CREATE FUNCTION second(a INTEGER, b INTEGER) RETURNS INTEGER LANGUAGE sql AS " ++
            "'SELECT $2 * 10 + $1'",
        "CREATE FUNCTION name_of(k INTEGER) RETURNS TEXT LANGUAGE sql AS 'SELECT t FROM " ++
            "n WHERE id = $1'",
        "CREATE FUNCTION rows_above(low INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT " ++
            "count(*) FROM n WHERE x > rows_above.low'",
        "CREATE FUNCTION top() RETURNS INTEGER LANGUAGE sql AS 'SELECT id FROM n WHERE x " ++
            "> 0 ORDER BY x DESC'",
        "CREATE FUNCTION at(k INTEGER) RETURNS TEXT LANGUAGE sql AS 'WITH w AS (SELECT * " ++
            "FROM n) SELECT t FROM w ORDER BY id LIMIT 1 OFFSET k'",
        "CREATE FUNCTION n(id INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT x FROM n " ++
            "WHERE n.id = $1'",
        "CREATE FUNCTION own_column(id INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT " ++
            "count(*) FROM n WHERE n.id = id'",
        "CREATE FUNCTION summed(k INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT " ++
            "sum(id * $1 + k) FROM n'",
        "CREATE FUNCTION fact(k INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT CASE " ++
            "WHEN k <= 1 THEN 1 ELSE k * fact(k - 1) END'",
    });
    defer session.deinit();
    try session.expect("SELECT plus_one(id) FROM n ORDER BY id", "2;3;4;5");
    try session.expect("SELECT plus_one(NULL), plus_one('5'), plus_one(plus_one(5))", "NULL|6|7");
    try session.expect("SELECT second(1, 2)", "21");
    try session.expect("SELECT name_of(2), name_of(3), name_of(99)", "b|c|NULL");
    try session.expect("SELECT rows_above(15), rows_above(100)", "2|0");
    try session.expect("SELECT top()", "3");
    // A function does not see the WITH queries of the statement.
    try session.expect("WITH n AS (SELECT 9 AS id, 5 AS x) SELECT top(), id FROM n", "3|9");
    try session.expect("SELECT at(0), at(2), at(9)", "a|c|NULL");
    try session.expect("SELECT n(2), n(6)", "20|NULL");
    try session.expect("SELECT own_column(2)", "4");
    try session.expect("SELECT summed(3)", "42");
    try session.expect("SELECT fact(5), fact(20)", "120|2432902008176640000");
    try session.expect("SELECT id FROM n WHERE plus_one(id) = 3", "2");
    try session.run("UPDATE n SET x = rows_above(15) WHERE id = plus_one(0)");
    try session.run("INSERT INTO n (id, x) VALUES (fact(3), rows_above(0))");
    try session.expect("SELECT id, x FROM n ORDER BY id", "1|2;2|20;3|30;4|NULL;6|3");
}

test "an error in a function is an error of the statement" {
    var session = try Session.init(&.{
        "CREATE TABLE n (id INTEGER PRIMARY KEY, x INTEGER, t TEXT)",
        "INSERT INTO n VALUES (1, 10, 'a'), (2, 20, 'b')",
        "CREATE FUNCTION part(k INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT 1 / k'",
        "CREATE FUNCTION number(s TEXT) RETURNS INTEGER LANGUAGE sql AS 'SELECT CAST(s " ++
            "AS INTEGER)'",
        "CREATE FUNCTION endless(k INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT 1'",
        "CREATE OR REPLACE FUNCTION endless(k INTEGER) RETURNS INTEGER LANGUAGE sql AS " ++
            "'SELECT endless(k)'",
        "CREATE FUNCTION at(k INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT id FROM n " ++
            "ORDER BY id OFFSET k'",
    });
    defer session.deinit();
    try session.expect("SELECT part(1), number('12'), at(1)", "1|12|2");
    try session.expectError(error.DivisionByZero, "SELECT part(0)");
    try session.expectError(error.InvalidValue, "SELECT number('zz')");
    try session.expectError(error.UnsupportedExpression, "SELECT endless(1)");
    try session.expectError(error.ValueOutOfRange, "SELECT at(-1)");
    try session.expectError(error.InvalidValue, "SELECT part('abc')");
    try session.expectError(error.TypeError, "SELECT part(t) FROM n");
    try session.expectError(error.TypeError, "SELECT number(x) FROM n");
    try session.expectError(error.TypeError, "SELECT part(1, 2)");
    try session.expectError(error.DivisionByZero, "SELECT id FROM n WHERE part(id - 1) = 1");
    try session.expectError(error.DivisionByZero, "UPDATE n SET x = part(0)");
    try session.expectError(
        error.ParseError,
        "CREATE FUNCTION f(k INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELEC 1'",
    );
    try session.expectError(
        error.UnboundParameter,
        "CREATE FUNCTION f(k INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT $2'",
    );
    try session.expectError(
        error.AnalysisError,
        "CREATE FUNCTION f(k INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT 1, 2'",
    );
}

test "a function takes and gives values of its types" {
    var session = try Session.init(&.{
        "CREATE TABLE n (id INTEGER PRIMARY KEY, r REAL, d DATE)",
        "INSERT INTO n VALUES (1, 1.5, '2024-01-01'), (2, 2.5, '2024-02-01'), (3, NULL, NULL)",
        "CREATE FUNCTION half(v REAL) RETURNS REAL LANGUAGE sql AS 'SELECT v / 2'",
        "CREATE FUNCTION as_text(k INTEGER) RETURNS TEXT LANGUAGE sql AS 'SELECT k'",
        "CREATE FUNCTION is_late(d DATE) RETURNS BOOLEAN LANGUAGE sql AS 'SELECT d > " ++
            "''2024-01-15'''",
        "CREATE FUNCTION rounded(v REAL) RETURNS INTEGER LANGUAGE sql AS 'SELECT v + 1'",
    });
    defer session.deinit();
    try session.expect(
        "SELECT half(3), half('7'), half(r) FROM n ORDER BY id",
        "1.5|3.5|0.75;1.5|3.5|1.25;1.5|3.5|NULL",
    );
    try session.expect("SELECT as_text(5) || '!'", "5!");
    try session.expect("SELECT id, is_late(d) FROM n ORDER BY id", "1|f;2|t;3|NULL");
    try session.expect("SELECT is_late('2024-05-05')", "t");
    try session.expectError(error.InvalidValue, "SELECT is_late('garbage')");
    try session.expectError(error.TypeError, "SELECT as_text(r) FROM n");
    try session.expect("SELECT rounded(1.75)", "3");
}

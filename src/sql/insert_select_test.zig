//! INSERT with a SELECT in the place of VALUES, and the type names of PostgreSQL. The answers are
//! those of PostgreSQL 16.

const Session = @import("answer_test.zig").Session;

const tables = [_][]const u8{
    "CREATE TABLE source (id INTEGER PRIMARY KEY, name TEXT, price NUMERIC)",
    "INSERT INTO source VALUES (1, 'a', 1.5), (2, 'b', 2.5), (3, NULL, 3)",
    "CREATE TABLE t (id SERIAL PRIMARY KEY, x INTEGER DEFAULT 7, name TEXT, " ++
        "double INTEGER GENERATED ALWAYS AS (x * 2) STORED)",
};

test "INSERT takes its rows from a SELECT" {
    var session = try Session.init(&tables);
    defer session.deinit();
    try session.run("INSERT INTO t (name) SELECT name FROM source ORDER BY id");
    try session.run("INSERT INTO t (x, name) SELECT id, 'u' FROM source WHERE id > 1 " ++
        "UNION ALL SELECT 40, 'v' ORDER BY 1");
    try session.run("INSERT INTO t (name, x) (SELECT 'max', max(x) FROM t)");
    try session.run("INSERT INTO t (x) WITH q AS (SELECT count(*) AS n FROM t) SELECT n FROM q");
    try session.run("INSERT INTO t (x) SELECT 1 WHERE false");
    try session.expect("SELECT * FROM t ORDER BY id", "1|7|a|14;2|7|b|14;3|7|NULL|14;" ++
        "4|2|u|4;5|3|u|6;6|40|v|80;7|40|max|80;8|7|NULL|14");
    try session.expect(
        "INSERT INTO t (x) SELECT id FROM source WHERE id < 3 RETURNING id, double",
        "9|2;10|4",
    );
}

test "the SELECT of an INSERT does not see the new rows" {
    var session = try Session.init(&.{
        "CREATE TABLE n (x INTEGER UNIQUE)",
        "INSERT INTO n VALUES (1), (2)",
        "INSERT INTO n SELECT x + 2 FROM n",
        "INSERT INTO n SELECT x + 4 FROM n",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM n ORDER BY x", "1;2;3;4;5;6;7;8");
    // One row that is there already, and none of the others stays.
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO n SELECT x + 7 FROM n ORDER BY x DESC",
    );
    try session.expect("SELECT count(*), max(x) FROM n", "8|8");
}

test "a new row can leave out the last columns" {
    var session = try Session.init(&.{
        "CREATE TABLE f (id INTEGER PRIMARY KEY, name TEXT DEFAULT 'none', n INTEGER)",
        "CREATE VIEW names AS SELECT id, name FROM f",
        "INSERT INTO f VALUES (1)",
        "INSERT INTO f VALUES (2, 'b'), (3, NULL)",
        "INSERT INTO f SELECT 4",
        "INSERT INTO names VALUES (5)",
        "MERGE INTO f USING (SELECT 6 AS i) AS s ON f.id = s.i " ++
            "WHEN NOT MATCHED THEN INSERT VALUES (s.i)",
        "CREATE TABLE s (id SERIAL, a INTEGER, b INTEGER)",
        "INSERT INTO s VALUES (1, 2)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT * FROM f ORDER BY id",
        "1|none|NULL;2|b|NULL;3|NULL|NULL;4|none|NULL;5|none|NULL;6|none|NULL",
    );
    try session.expectError(error.AnalysisError, "INSERT INTO f SELECT 7, 'g', 7, 7");
    try session.expectError(error.AnalysisError, "INSERT INTO f VALUES (7), (8, 'h')");
    // The column that fills itself can be left out here, so one value could mean two columns
    try session.expect("SELECT * FROM s", "1|1|2");
    try session.expectError(error.AnalysisError, "INSERT INTO s VALUES (1)");
    // Behind the values, there is no question.
    try session.run("CREATE TABLE g (a INTEGER, b INTEGER DEFAULT 5, id SERIAL, c INTEGER, " ++
        "twice INTEGER GENERATED ALWAYS AS (a * 2) STORED)");
    try session.run("INSERT INTO g VALUES (1)");
    try session.run("INSERT INTO g SELECT 2, 6");
    try session.run("INSERT INTO g VALUES (3, 7, 9)");
    try session.expectError(error.AnalysisError, "INSERT INTO g VALUES (3, 7, 9, 9, 9, 9)");
    const rows = "1|5|1|NULL|2;2|6|2|NULL|4;3|7|3|9|6";
    try session.expect("SELECT * FROM g ORDER BY a", rows);
}

test "the rows of a SELECT become values of the columns" {
    var session = try Session.init(&.{
        "CREATE TABLE d (day DATE, at TIMESTAMP, n INTEGER, s VARCHAR(3))",
        "INSERT INTO d SELECT '2024-01-01', '2024-01-01 10:00:00', 2.5, 'abc'",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM d", "2024-01-01|2024-01-01 10:00:00|3|abc");
    try session.expectError(error.ValueOutOfRange, "INSERT INTO d (s) SELECT 'abcd'");
    try session.expectError(error.InvalidValue, "INSERT INTO d (n) SELECT 'abcd'");
    try session.expect("SELECT count(*) FROM d", "1");
}

test "an INSERT with a SELECT keeps the rules of the table" {
    var session = try Session.init(&.{
        "CREATE TABLE p (id INTEGER PRIMARY KEY, x INTEGER CHECK (x > 0))",
        "CREATE TABLE q (id INTEGER, p INTEGER REFERENCES p (id))",
        "INSERT INTO p VALUES (1, 10), (2, 20)",
    });
    defer session.deinit();
    try session.expectError(
        error.CheckConstraintViolation,
        "INSERT INTO p SELECT id + 5, x - 10 FROM p",
    );
    try session.expectError(error.ConstraintViolation, "INSERT INTO p SELECT NULL, 1");
    try session.expectError(error.ForeignKeyViolation, "INSERT INTO q SELECT 1, id + 1 FROM p");
    try session.expect("SELECT count(*) FROM q", "0");
    try session.run("INSERT INTO p SELECT id, x + 1 FROM p ON CONFLICT DO NOTHING");
    try session.run("INSERT INTO p SELECT id + 1, 5 FROM p " ++
        "ON CONFLICT (id) DO UPDATE SET x = p.x + excluded.x");
    try session.expect("SELECT * FROM p ORDER BY id", "1|10;2|25;3|5");
}

test "an INSERT with a SELECT that cannot fit is refused" {
    var session = try Session.init(&tables);
    defer session.deinit();
    const err = error.AnalysisError;
    try session.expectError(err, "INSERT INTO t (x, name) SELECT 1");
    try session.expectError(err, "INSERT INTO t (x) SELECT id, name FROM source");
    try session.expectError(err, "INSERT INTO t (x) SELECT * FROM source");
    try session.expectError(err, "INSERT INTO t (x) SELECT nothing FROM source");
    try session.expectError(err, "INSERT INTO t (x) SELECT 1 FROM nothing");
    // The query does not see the table, and RETURNING does not see the query.
    try session.expectError(err, "INSERT INTO t (x) SELECT t.x");
    try session.expectError(err, "INSERT INTO t (x) SELECT id FROM source RETURNING source.id");
    try session.expectError(error.ParseError, "INSERT INTO t (x) (SELECT 1");
    try session.expect("SELECT count(*) FROM t", "0");
}

test "parameters in the SELECT of an INSERT have the type of the column" {
    var session = try Session.init(&.{
        "CREATE TABLE d (day DATE, n INTEGER)",
        "CREATE TABLE one (n INTEGER)",
        "INSERT INTO one VALUES (1)",
    });
    defer session.deinit();
    try session.expectBound(
        "INSERT INTO d SELECT $1, n + $2 FROM one RETURNING day, n",
        &.{ .{ .text = "2024-02-29" }, .{ .integer = 4 } },
        "2024-02-29|5",
    );
}

test "PostgreSQL's names of the types" {
    var session = try Session.init(&.{
        "CREATE TABLE n (a BIGINT, b Double Precision, c CHARACTER VARYING(3), d BOOL, " ++
            "e INT8[], f float8, g FLOAT, h INT4, i BYTEA)",
        "INSERT INTO n VALUES (1, 1.5, 'abc', true, '{1,2}', 0.5, 2.5, 3, NULL)",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM n", "1|1.5|abc|t|{1,2}|0.5|2.5|3|NULL");
    try session.expectError(error.ValueOutOfRange, "INSERT INTO n (c) VALUES ('abcd')");
    try session.expect("SELECT CAST('12' AS BIGINT) + 1", "13");
    try session.expect("SELECT CAST(1 AS DOUBLE PRECISION) / 2", "0.5");
    try session.run("CREATE TABLE o (a SMALLINT, b TIMESTAMP WITHOUT TIME ZONE, c INT2)");
    try session.run("INSERT INTO o VALUES (3, '2024-01-01 10:00', 4)");
    try session.expect("SELECT * FROM o", "3|2024-01-01 10:00:00|4");
    try session.expectError(error.ParseError, "CREATE TABLE m (a TIME WITH TIME ZONE)");
    try session.expectError(error.ParseError, "CREATE TABLE m (a DOUBLE)");
    try session.expectError(error.ParseError, "CREATE TABLE m (a CHARACTER VARIED)");
    // They are no keywords.
    try session.run("CREATE TABLE names (bool INTEGER, float TEXT, bigint BIGINT)");
    try session.expect("SELECT count(bool), max(float), min(bigint) FROM names", "0|NULL|NULL");
}

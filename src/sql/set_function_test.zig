//! Functions that give a set of rows in the place of a value, checked against the answers of
//! PostgreSQL 16.

const Session = @import("answer_test.zig").Session;

test "functions that give sets of rows in a SELECT list" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, tags TEXT[], n INTEGER)",
        "INSERT INTO t VALUES (1, '{a,b}', 2), (2, '{}', 1), (3, NULL, 0), (4, '{c}', 3)",
    });
    defer session.deinit();
    try session.expect("SELECT id, unnest(tags) FROM t", "1|a;1|b;4|c");
    try session.expect(
        "SELECT id, UNNEST(tags) AS tag, generate_series(1, n) FROM t",
        "1|a|1;1|b|2;2|NULL|1;4|c|1;4|NULL|2;4|NULL|3",
    );
    try session.expect("SELECT generate_series(1, 2) + generate_series(1, 3) AS s", "2;4;NULL");
    try session.expect(
        "SELECT unnest(tags) || unnest(tags), upper(unnest(tags)) FROM t",
        "aa|A;bb|B;cc|C",
    );
    try session.expect(
        "SELECT generate_series(1, 2) AS nr, t.* FROM t WHERE id > 2",
        "1|3|NULL|0;2|3|NULL|0;1|4|{c}|3;2|4|{c}|3",
    );
    try session.expect("SELECT unnest(tags) FROM t WHERE id = 2", "");
    try session.expect("SELECT unnest(NULL::INTEGER[])", "");
    try session.expect("SELECT unnest('{1,2}'::INTEGER[]) + 1", "2;3");
    try session.expect(
        "SELECT jsonb_array_elements('[1, \"x\"]'), json_array_elements_text('[\"y\"]')",
        "1|y;\"x\"|NULL",
    );
    try session.expect(
        "SELECT jsonb_object_keys('{\"a\": 1, \"b\": {\"c\": 2}}'), " ++
            "generate_subscripts(tags, 1) FROM t WHERE id = 1",
        "a|1;b|2",
    );
    try session.expect("SELECT id, tags[generate_subscripts(tags, 1)] FROM t", "1|a;1|b;4|c");
    try session.expect(
        "SELECT string_to_table('a,b,,c', ',', ''), regexp_split_to_table('d1e22f', '\\d+')",
        "a|d;b|e;NULL|f;c|NULL",
    );
    try session.expect(
        "SELECT generate_series('2024-02-28'::TIMESTAMP, '2024-03-01', '1 day')",
        "2024-02-28 00:00:00;2024-02-29 00:00:00;2024-03-01 00:00:00",
    );
    try session.expect("SELECT greatest(generate_series(1, 3), 2)", "2;2;3");
    try session.expect("SELECT generate_series(1, 2) WHERE false", "");
}

test "sets and the clauses of a query" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, tags TEXT[], n INTEGER)",
        "INSERT INTO t VALUES (1, '{a,b}', 2), (2, '{}', 1), (3, NULL, 0), (4, '{c,a}', 3)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT unnest(tags) AS tag, count(*), min(id) FROM t GROUP BY tag ORDER BY tag",
        "a|2|1;b|1|1;c|1|4",
    );
    try session.expect(
        "SELECT upper(unnest(tags)), sum(n) FROM t GROUP BY upper(unnest(tags)) ORDER BY 1",
        "A|5;B|2;C|3",
    );
    try session.expect("SELECT DISTINCT unnest(tags) FROM t ORDER BY 1 DESC", "c;b;a");
    try session.expect("SELECT DISTINCT unnest(tags) AS tag FROM t ORDER BY tag LIMIT 2", "a;b");
    try session.expect(
        "SELECT id, generate_series(1, n) AS g FROM t ORDER BY g DESC, id",
        "4|3;1|2;4|2;1|1;2|1;4|1",
    );
    try session.expect(
        "SELECT id, generate_series(1, n) FROM t ORDER BY id DESC LIMIT 2 OFFSET 1",
        "4|2;4|3",
    );
    try session.expect("SELECT id FROM t ORDER BY generate_series(1, 2), id", "1;2;3;4;1;2;3;4");
    try session.expect(
        "SELECT id, generate_series(1, n) FROM t ORDER BY id FETCH FIRST 1 ROW WITH TIES",
        "1|1;1|2",
    );
    try session.expect(
        "SELECT DISTINCT ON (id) id, generate_series(1, n) AS g FROM t ORDER BY id",
        "1|1;1|2;2|1;4|1;4|2;4|3",
    );
    try session.expect(
        "SELECT DISTINCT ON (id) id, generate_series(1, n) AS g FROM t ORDER BY id, g DESC",
        "1|2;2|1;4|3",
    );
    try session.expect(
        "SELECT DISTINCT ON (id) id, generate_series(1, n) AS g FROM t",
        "1|1;2|1;4|1",
    );
    try session.expect("SELECT count(*), generate_series(1, 2) FROM t", "4|1;4|2");
    try session.expect(
        "SELECT n % 2, count(*), generate_series(1, 2) FROM t GROUP BY n % 2 ORDER BY 1",
        "0|2|1;0|2|2;1|2|1;1|2|2",
    );
    try session.expect(
        "SELECT id, row_number() OVER (ORDER BY id), generate_series(1, n) FROM t",
        "1|1|1;1|1|2;2|2|1;4|4|1;4|4|2;4|4|3",
    );
    try session.expect(
        "SELECT id FROM t GROUP BY id, generate_series(1, 2) ORDER BY id LIMIT 3",
        "1;1;2",
    );
    try session.expect("SELECT generate_series(1, 2) UNION ALL SELECT unnest(ARRAY[9])", "1;2;9");
    try session.expect(
        "SELECT sum(x) FROM (SELECT generate_series(1, n) AS x FROM t) AS q WHERE x > 1",
        "7",
    );
    try session.expect(
        "WITH w AS (SELECT unnest(tags) AS tag FROM t) SELECT count(*) FROM w WHERE tag = 'a'",
        "2",
    );
}

test "sets that read sets, and sets in subqueries" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, tags TEXT[], n INTEGER)",
        "INSERT INTO t VALUES (1, '{a,b}', 2), (2, '{}', 1), (3, NULL, 0), (4, '{c}', 3)",
        "CREATE TABLE copies (id INTEGER, tag TEXT)",
    });
    defer session.deinit();
    try session.expect("SELECT generate_series(1, generate_series(1, 3))", "1;1;2;1;2;3");
    try session.expect(
        "SELECT generate_series(5, 7), generate_series(1, generate_series(1, 2))",
        "5|1;6|1;6|2",
    );
    try session.expect(
        "SELECT id, generate_series(id, generate_series(1, n)) FROM t",
        "1|1;1|1;1|2",
    );
    try session.expect(
        "SELECT id, EXISTS (SELECT unnest(tags) FROM t AS o WHERE o.id = t.id) FROM t",
        "1|t;2|f;3|f;4|t",
    );
    try session.expect(
        "SELECT id, ARRAY(SELECT unnest(tags) ORDER BY 1 DESC) FROM t",
        "1|{b,a};2|{};3|{};4|{c}",
    );
    try session.expect(
        "SELECT id, (SELECT unnest(tags) FROM t AS o WHERE o.id = 4) FROM t",
        "1|c;2|c;3|c;4|c",
    );
    try session.expect("SELECT id FROM t WHERE 'b' IN (SELECT unnest(tags))", "1");
    try session.expect(
        "SELECT id, x FROM t, LATERAL (SELECT unnest(tags) AS x) AS q",
        "1|a;1|b;4|c",
    );
    try session.expectError(error.CardinalityViolation, "SELECT (SELECT generate_series(1, 2))");
    try session.run("INSERT INTO copies SELECT unnest(ARRAY[1, 2, 3]), unnest(ARRAY['x', 'y'])");
    try session.expect("SELECT id, tag FROM copies", "1|x;2|y;3|NULL");
}

test "where a set of rows cannot be" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, tags TEXT[])",
        "CREATE TABLE u (id INTEGER)",
    });
    defer session.deinit();
    try session.expectError(
        error.AnalysisError,
        "SELECT id FROM t WHERE generate_series(1, 2) = 1",
    );
    try session.expectError(
        error.AnalysisError,
        "SELECT id FROM t GROUP BY id HAVING generate_series(1, 2) = 1",
    );
    try session.expectError(error.AnalysisError, "SELECT max(generate_series(1, 2)) FROM t");
    try session.expectError(
        error.AnalysisError,
        "SELECT max(id) FILTER (WHERE generate_series(1, 2) = 1) FROM t",
    );
    try session.expectError(
        error.AnalysisError,
        "SELECT CASE WHEN id = 1 THEN unnest(tags) END FROM t",
    );
    try session.expectError(error.AnalysisError, "SELECT coalesce(unnest(tags), 'x') FROM t");
    try session.expectError(error.AnalysisError, "SELECT 1 LIMIT generate_series(1, 2)");
    try session.expectError(
        error.AnalysisError,
        "SELECT 1 FROM t JOIN u ON generate_series(1, 2) = 1",
    );
    try session.expectError(error.AnalysisError, "VALUES (generate_series(1, 2))");
    try session.expectError(error.AnalysisError, "UPDATE t SET id = generate_series(1, 2)");
    try session.expectError(error.AnalysisError, "SELECT unnest(ARRAY[1], ARRAY[2])");
    try session.expectError(error.AnalysisError, "SELECT generate_series(1)");
    try session.expectError(error.AnalysisError, "SELECT * FROM generate_series(1)");
}

test "a function that gives one value is a table with one row" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, s TEXT)",
        "INSERT INTO t VALUES (1, 'Ab'), (2, NULL), (3, 'cD')",
        "CREATE FUNCTION add_one(n INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT n + 1'",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM lower('ABC')", "abc");
    try session.expect("SELECT lower FROM lower('ABC')", "abc");
    try session.expect("SELECT d FROM lower('ABC') AS d", "abc");
    try session.expect("SELECT x.y FROM lower('ABC') AS x (y)", "abc");
    try session.expect("SELECT * FROM lower('ABC') WITH ORDINALITY", "abc|1");
    try session.expect(
        "SELECT y, ordinality FROM lower('ABC') WITH ORDINALITY AS x (y)",
        "abc|1",
    );
    try session.expect("SELECT z, y FROM lower('ABC') WITH ORDINALITY AS x (y, z)", "1|abc");
    try session.expect("SELECT t.id, u FROM t, upper(t.s) AS u ORDER BY 1", "1|AB;2|NULL;3|CD");
    try session.expect(
        "SELECT t.id, u FROM t LEFT JOIN LATERAL upper(t.s) AS u ON u LIKE 'A%' ORDER BY 1",
        "1|AB;2|NULL;3|NULL",
    );
    try session.expect(
        "SELECT a.x, b.y FROM lower('A') AS a (x) JOIN lower('a') AS b (y) ON a.x = b.y",
        "a|a",
    );
    try session.expect("SELECT t.id, n FROM t, add_one(t.id) AS n ORDER BY 1", "1|2;2|3;3|4");
    try session.expect("SELECT count(*) FROM coalesce(NULL, 3)", "1");
    try session.expect("SELECT count(*) FROM current_schema() WHERE current_schema IS NULL", "0");
    try session.expectError(error.AnalysisError, "SELECT * FROM nosuch(1)");
    try session.expectError(error.AnalysisError, "SELECT * FROM lower()");
    try session.expectError(error.AnalysisError, "SELECT * FROM sum(1)");
    try session.expectError(error.AnalysisError, "SELECT * FROM row_number()");
    try session.expectError(error.AnalysisError, "SELECT * FROM lower(unnest(ARRAY['a']))");
    try session.expectError(error.AnalysisError, "SELECT * FROM generate_series(1, count(*))");
}

test "the functions that are another way to write one" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, tags TEXT[])",
        "INSERT INTO t VALUES (1, ARRAY['a', 'b']), (2, NULL), (3, ARRAY['c'])",
        "CREATE VIEW parts AS SELECT id, generate_subscripts(tags, 1), " ++
            "string_to_table('x,y', ',') AS w FROM t",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM generate_subscripts(ARRAY[5, 6, 7], 1)", "1;2;3");
    try session.expect(
        "SELECT generate_subscripts FROM generate_subscripts(ARRAY[5, 6, 7], 1)",
        "1;2;3",
    );
    try session.expect(
        "SELECT generate_subscripts.generate_subscripts FROM generate_subscripts(ARRAY[5, 6], 1)",
        "1;2",
    );
    try session.expect(
        "SELECT k, n FROM generate_subscripts(ARRAY[5, 6], 1) WITH ORDINALITY AS s (k, n)",
        "1|1;2|2",
    );
    try session.expect(
        "SELECT id, k, tags[k] FROM t, generate_subscripts(tags, 1) AS k ORDER BY id, k",
        "1|1|a;1|2|b;3|1|c",
    );
    try session.expect(
        "SELECT string_to_table.string_to_table FROM string_to_table('a,b', ',')",
        "a;b",
    );
    try session.expect(
        "SELECT v FROM string_to_table('a,b,c', ',') AS w (v) WHERE v > 'a'",
        "b;c",
    );
    try session.expect(
        "SELECT count(*), max(regexp_split_to_table) FROM regexp_split_to_table('a1b2c', " ++
            "'[0-9]')",
        "3|c",
    );
    try session.expect(
        "SELECT generate_subscripts FROM (SELECT generate_subscripts(tags, 1) FROM t) AS " ++
            "q ORDER BY 1",
        "1;1;2",
    );
    try session.expect(
        "SELECT id, generate_subscripts, w FROM parts ORDER BY 1, 3",
        "1|1|x;1|2|y;2|NULL|x;2|NULL|y;3|1|x;3|NULL|y",
    );
    try session.expectError(error.AnalysisError, "SELECT generate_subscripts(tags) FROM t");
    try session.expectError(error.AnalysisError, "SELECT * FROM string_to_table('a')");
    try session.expectError(
        error.AnalysisError,
        "SELECT id FROM t WHERE string_to_table('a', ',') = 'a'",
    );
}

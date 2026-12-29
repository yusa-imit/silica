//! The functions, operators and clauses that the SQL standard and PostgreSQL write with words,
//! checked against the answers of PostgreSQL 16.

const Session = @import("answer_test.zig").Session;

test "the argument words of the SQL standard" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a TEXT)",
        "INSERT INTO t VALUES (1, 'hello'), (2, '  가나다  '), (3, NULL)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT substring(a FROM 2 FOR 3), substring(a FROM 4), substring(a FOR 2) FROM " ++
            "t ORDER BY id",
        "ell|lo|he; 가나|나다  |  ;NULL|NULL|NULL",
    );
    try session.expect(
        "SELECT substring(a, 2, 3), substring(a, 4) FROM t WHERE id = 1",
        "ell|lo",
    );
    try session.expect(
        "SELECT substring('hello world' FROM 'o w'), substring('foobar' FROM 'o(.)b'), " ++
            "substring('abc' FROM 'x')",
        "o w|o|NULL",
    );
    try session.expect(
        "SELECT substring('foobar', 'o+'), substring('a1b22' FROM '[0-9]+$')",
        "oo|22",
    );
    try session.expect(
        "SELECT position('l' IN a), position('다' IN a), position('' IN 'x'), " ++
            "position('z' IN 'x') FROM t ORDER BY id",
        "3|0|1|0;0|5|1|0;NULL|NULL|1|0",
    );
    try session.expect("SELECT position('b' IN 'ab') + 1, position('a' || 'b' IN 'xab')", "3|2");
    try session.expect(
        "SELECT trim(a) || '|', trim(BOTH FROM a) || '|', trim(LEADING ' ' FROM a) || " ++
            "'|' FROM t ORDER BY id",
        "hello||hello||hello|;가나다||가나다||가나다  |;NULL|NULL|NULL",
    );
    try session.expect(
        "SELECT trim(TRAILING FROM a) || '|', trim(BOTH 'ho' FROM a) || '|' FROM t ORDER BY id",
        "hello||ell|;  가나다||  가나다  |;NULL|NULL",
    );
    try session.expect(
        "SELECT trim(BOTH 'x' FROM 'xxhixx'), trim('x' FROM 'xhix'), trim(FROM ' a '), " ++
            "trim('xhix', 'x')",
        "hi|hi|a|hi",
    );
    try session.expect(
        "SELECT trim(LEADING 'x' FROM 'xhix'), trim(TRAILING 'x' FROM 'xhix'), trim(both " ++
            "' a ') || '|'",
        "hix|xhi|a|",
    );
    try session.expect(
        "SELECT overlay(a PLACING 'XX' FROM 2 FOR 3), overlay(a PLACING 'XX' FROM 2) " ++
            "FROM t ORDER BY id",
        "hXXo|hXXlo; XX다  | XX나다  ;NULL|NULL",
    );
    try session.expect(
        "SELECT overlay('abcdef' PLACING '' FROM 3 FOR 2), overlay('abc', 'x', 1, 1)",
        "abef|xbc",
    );
    try session.expectError(error.ParseError, "SELECT position('a', 'b')");
    try session.expectError(error.ParseError, "SELECT substring('abc' FROM 1 FROM 2)");
    try session.expectError(error.ParseError, "SELECT overlay('abc' FROM 1)");
    try session.expectError(error.InvalidArgument, "SELECT substring('abc' FROM 1 FOR -1)");
    try session.expectError(error.InvalidPattern, "SELECT substring('abc' FROM '(')");
}

test "LIKE with an escape character" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a TEXT)",
        "INSERT INTO t VALUES (1, 'a_c'), (2, 'abc'), (3, '50%'), (4, 'a\\b'), (5, " ++
            "NULL), (6, 'a!b')",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM t WHERE a LIKE 'a!_c' ESCAPE '!' ORDER BY id", "1");
    try session.expect("SELECT id FROM t WHERE a LIKE '%!%' ESCAPE '!' ORDER BY id", "3");
    try session.expect("SELECT id FROM t WHERE a LIKE 'a\\_c' ORDER BY id", "1");
    try session.expect("SELECT id FROM t WHERE a LIKE 'a\\_c' ESCAPE '\\' ORDER BY id", "1");
    try session.expect("SELECT id FROM t WHERE a LIKE 'a\\b' ESCAPE '' ORDER BY id", "4");
    try session.expect("SELECT id FROM t WHERE a LIKE 'a\\b' ESCAPE '!' ORDER BY id", "4");
    try session.expect("SELECT id FROM t WHERE a LIKE 'a!!b' ESCAPE '!' ORDER BY id", "6");
    try session.expect(
        "SELECT id FROM t WHERE a NOT LIKE 'a!_c' ESCAPE '!' ORDER BY id",
        "2;3;4;6",
    );
    try session.expect("SELECT id FROM t WHERE a ILIKE 'A가_C' ESCAPE '가' ORDER BY id", "1");
    try session.expect(
        "SELECT id FROM t WHERE a SIMILAR TO '(a!_c|50!%)' ESCAPE '!' ORDER BY id",
        "1;3",
    );
    try session.expect(
        "SELECT id FROM t WHERE a LIKE 'a!_c' ESCAPE '!' AND id = 1 OR id = 5 ORDER BY id",
        "1;5",
    );
    try session.expect("SELECT 'a' LIKE NULL ESCAPE '!', 'a' LIKE 'a' ESCAPE NULL", "NULL|NULL");
    try session.expectError(error.InvalidArgument, "SELECT 'a' LIKE 'a' ESCAPE 'xy'");
}

test "a query as an array" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a TEXT, n NUMERIC)",
        "INSERT INTO t VALUES (1, 'x', 1.5), (2, 'y', NULL), (3, NULL, 2.5)",
        "CREATE TABLE u (id INTEGER, t_id INTEGER, note TEXT)",
        "INSERT INTO u VALUES (1, 1, 'one'), (2, 1, 'two'), (3, 2, 'three')",
    });
    defer session.deinit();
    try session.expect(
        "SELECT ARRAY(SELECT id FROM t ORDER BY id DESC), ARRAY(SELECT a FROM t ORDER BY id)",
        "{3,2,1}|{x,y,NULL}",
    );
    try session.expect(
        "SELECT ARRAY(SELECT id FROM t WHERE false), ARRAY(SELECT n FROM t ORDER BY id)::text",
        "{}|{1.5,NULL,2.5}",
    );
    try session.expect(
        "SELECT t.id, ARRAY(SELECT note FROM u WHERE t_id = t.id ORDER BY u.id) FROM t " ++
            "ORDER BY t.id",
        "1|{one,two};2|{three};3|{}",
    );
    try session.expect(
        "SELECT array_length(ARRAY(SELECT id FROM t), 1), 2 = ANY(ARRAY(SELECT id FROM " ++
            "t)), (ARRAY(SELECT id FROM t ORDER BY id))[2]",
        "3|t|2",
    );
    try session.expect("SELECT id FROM t WHERE id = ANY (SELECT t_id FROM u) ORDER BY id", "1;2");
    try session.expect("SELECT id FROM t WHERE id <> ALL (SELECT t_id FROM u) ORDER BY id", "3");
    try session.expect("SELECT id FROM t WHERE id > ANY (SELECT t_id FROM u) ORDER BY id", "2;3");
    try session.expect(
        "SELECT id FROM t WHERE id >= ALL (SELECT t_id FROM u) ORDER BY id",
        "2;3",
    );
    try session.expect(
        "SELECT id FROM t WHERE id <> ANY (SELECT t_id FROM u) ORDER BY id",
        "1;2;3",
    );
    try session.expect(
        "SELECT 1 = ALL (SELECT 1 WHERE false), 1 > ANY (SELECT 1 WHERE false), 1 = ALL " ++
            "(SELECT 1), 1 < ALL (SELECT NULL::int)",
        "t|f|t|NULL",
    );
    try session.expect("SELECT id FROM t WHERE n > ALL (SELECT 1) ORDER BY id", "1;3");
    try session.expect(
        "SELECT id FROM t WHERE (id, a) IN (SELECT 1, 'x') OR (id, a) IN (SELECT id, 'y' " ++
            "FROM u) ORDER BY id",
        "1;2",
    );
    try session.expect(
        "SELECT id FROM t WHERE (id, a) NOT IN (SELECT 1, 'x') ORDER BY id",
        "2;3",
    );
    try session.expect(
        "SELECT (1, NULL) IN (SELECT 1, 2), (1, NULL) IN (SELECT 2, 2), (1, 2) IN (SELECT 1, 2)",
        "NULL|f|t",
    );
    try session.expect("SELECT 5 = ANY ('{1,5}'), 1 = ANY ((SELECT 1))", "t|t");
    try session.expectError(error.AnalysisError, "SELECT 2 = ANY ((SELECT ARRAY[1, 2]))");
    try session.expectError(error.AnalysisError, "SELECT ARRAY(SELECT 1, 2)");
    try session.expectError(error.AnalysisError, "SELECT (1, 2) IN (SELECT 1)");
    try session.expectError(error.AnalysisError, "SELECT 1 < ANY (SELECT 1, 2)");
    try session.expectError(error.AnalysisError, "SELECT 1 = ANY (SELECT 'x'::text)");
}

test "the operators for a power and for arrays that overlap" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, tags TEXT[], n INTEGER[])",
        "INSERT INTO t VALUES (1, '{a,b}', '{1,2}'), (2, '{c}', '{}'), (3, NULL, " ++
            "'{3,NULL}'), (4, '{}', NULL)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT 2 ^ 3, 2 ^ 3 ^ 2, -2 ^ 2, 2 * 3 ^ 2, 2.5::real ^ 2, 2 ^ 0.5::real, NULL ^ 1",
        "8|64|4|18|6.25|1.4142135623730951|NULL",
    );
    try session.expect(
        "SELECT id, tags && ARRAY['a', 'x'], n && '{2,3}' FROM t ORDER BY id",
        "1|t|t;2|f|f;3|NULL|t;4|f|NULL",
    );
    try session.expect(
        "SELECT id FROM t WHERE tags && '{b,c}'::text[] AND NOT n && '{5}' ORDER BY id",
        "1;2",
    );
    try session.expect(
        "SELECT ARRAY[NULL]::int[] && ARRAY[NULL]::int[], 1 + 1 = 2 AND ARRAY[1] && ARRAY[1]",
        "f|t",
    );
    try session.expectError(error.TypeError, "SELECT ARRAY[1] && ARRAY['a']");
    try session.expectError(error.TypeError, "SELECT 1 && 2");
}

test "FILTER behind WITHIN GROUP" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a TEXT, n INTEGER)",
        "INSERT INTO t VALUES (1, 'x', 10), (2, 'x', 20), (3, 'y', 30), (4, 'y', NULL), " ++
            "(5, 'x', 60)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY n) FILTER (WHERE n > 10) FROM t",
        "30",
    );
    try session.expect(
        "SELECT a, percentile_disc(0.5) WITHIN GROUP (ORDER BY n) FILTER (WHERE id < 5), " ++
            "mode() WITHIN GROUP (ORDER BY a) FILTER (WHERE false) FROM t GROUP BY a ORDER " ++
            "BY a",
        "x|10|NULL;y|30|NULL",
    );
    try session.expect(
        "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY n), percentile_cont(0.5) " ++
            "WITHIN GROUP (ORDER BY n) FILTER (WHERE a = 'x') FROM t",
        "25|20",
    );
}

test "other words of PostgreSQL" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a TEXT)",
        "INSERT INTO t VALUES (1, 'b'), (2, 'A'), (3, 'a')",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM t ORDER BY id LIMIT ALL", "1;2;3");
    try session.expect("SELECT id FROM t ORDER BY id LIMIT ALL OFFSET 1", "2;3");
    try session.expect(
        "SELECT 5 BETWEEN SYMMETRIC 9 AND 1, 5 NOT BETWEEN SYMMETRIC 9 AND 1, 5 BETWEEN " ++
            "SYMMETRIC 1 AND 2",
        "t|f|f",
    );
    try session.expect(
        "SELECT 5 BETWEEN SYMMETRIC NULL AND 1, 5 BETWEEN SYMMETRIC 9 AND 1 AND false",
        "NULL|f",
    );
    try session.expect(
        "SELECT id FROM t WHERE a COLLATE \"C\" > 'A' ORDER BY a COLLATE \"C\"",
        "3;1",
    );
    try session.expect(
        "SELECT a COLLATE \"C\" || 'x', ('a' COLLATE \"POSIX\") < 'b' FROM t WHERE id = 1",
        "bx|t",
    );
}

test "a table function with a name for its column" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, tags TEXT[])",
        "INSERT INTO t VALUES (1, '{a,b}'), (2, '{c}')",
    });
    defer session.deinit();
    try session.expect("SELECT g FROM generate_series(1, 3) g", "1;2;3");
    try session.expect(
        "SELECT g.g, g + 1 FROM generate_series(1, 3) AS g ORDER BY 1 DESC",
        "3|4;2|3;1|2",
    );
    try session.expect("SELECT x FROM unnest(ARRAY[3, 1, 2]) x ORDER BY x", "1;2;3");
    try session.expect(
        "SELECT * FROM t, unnest(t.tags) tag ORDER BY id, tag",
        "1|{a,b}|a;1|{a,b}|b;2|{c}|c",
    );
    try session.expect(
        "SELECT id, tag FROM t CROSS JOIN LATERAL unnest(tags) AS tag WHERE tag <> 'b' " ++
            "ORDER BY id",
        "1|a;2|c",
    );
    try session.expect(
        "SELECT d::date FROM generate_series('2024-01-01'::date, '2024-01-03'::date, '1 " ++
            "day'::interval) d",
        "2024-01-01;2024-01-02;2024-01-03",
    );
    try session.expect(
        "SELECT e, ordinality FROM unnest(ARRAY['x', 'y']) WITH ORDINALITY e ORDER BY ordinality",
        "x|1;y|2",
    );
    try session.expect("SELECT value FROM json_array_elements('[1, 2]') e", "1;2");
    try session.expect("SELECT e.n FROM generate_series(1, 2) AS e (n)", "1;2");
    try session.expect("SELECT generate_series FROM generate_series(1, 2)", "1;2");
    try session.expect("SELECT count(*) FROM t JOIN generate_series(1, 5) n ON n = t.id", "2");
    try session.expectError(
        error.AnalysisError,
        "SELECT generate_series FROM generate_series(1, 2) g",
    );
}

test "LATERAL" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, tags TEXT[], n INTEGER)",
        "INSERT INTO t VALUES (1, '{b,a}', 2), (2, '{c}', NULL), (3, '{}', 1), (4, NULL, 0)",
        "CREATE TABLE u (id INTEGER, t_id INTEGER, at INTEGER)",
        "INSERT INTO u VALUES (1, 1, 10), (2, 1, 30), (3, 2, 20), (4, 1, 20)",
        "CREATE TABLE none (id INTEGER, tags TEXT[])",
    });
    defer session.deinit();
    try session.expect(
        "SELECT t.id, last.at FROM t, LATERAL (SELECT at FROM u WHERE t_id = t.id ORDER " ++
            "BY at DESC LIMIT 2) last ORDER BY t.id, last.at",
        "1|20;1|30;2|20",
    );
    try session.expect(
        "SELECT t.id, x.at, x.id FROM t LEFT JOIN LATERAL (SELECT u.id, u.at FROM u " ++
            "WHERE u.t_id = t.id ORDER BY at LIMIT 1) x ON true ORDER BY t.id",
        "1|10|1;2|20|3;3|NULL|NULL;4|NULL|NULL",
    );
    try session.expect(
        "SELECT t.id, s.total FROM t CROSS JOIN LATERAL (SELECT sum(at) AS total FROM u " ++
            "WHERE t_id = t.id) s ORDER BY t.id",
        "1|60;2|20;3|NULL;4|NULL",
    );
    try session.expect(
        "SELECT t.id, s.total FROM t JOIN LATERAL (SELECT sum(at) AS total FROM u WHERE " ++
            "t_id = t.id) s ON s.total > 20 ORDER BY t.id",
        "1|60",
    );
    try session.expect(
        "SELECT * FROM t, LATERAL unnest(t.tags) AS x (tag) ORDER BY id, tag",
        "1|{b,a}|2|a;1|{b,a}|2|b;2|{c}|NULL|c",
    );
    try session.expect(
        "SELECT t.id, tag FROM t LEFT JOIN unnest(tags) tag ON tag <> 'a' ORDER BY id, tag",
        "1|b;2|c;3|NULL;4|NULL",
    );
    try session.expect(
        "SELECT t.id, g FROM t, generate_series(1, n) g ORDER BY 1, 2",
        "1|1;1|2;3|1",
    );
    try session.expect(
        "SELECT t.id, g, h FROM t, generate_series(1, n) g, generate_series(g, 2) h " ++
            "ORDER BY 1, 2, 3",
        "1|1|1;1|1|2;1|2|2;3|1|1;3|1|2",
    );
    try session.expect(
        "SELECT id, (SELECT count(*) FROM unnest(tags) x WHERE x <> 'a') FROM t ORDER BY id",
        "1|1;2|1;3|0;4|0",
    );
    try session.expect(
        "SELECT id, ARRAY(SELECT upper(x) FROM unnest(tags) x ORDER BY x) FROM t ORDER BY id",
        "1|{A,B};2|{C};3|{};4|{}",
    );
    try session.expect(
        "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM unnest(t.tags) x WHERE x = 'c')",
        "2",
    );
    try session.expect(
        "SELECT t.id, x FROM t JOIN LATERAL (SELECT tag AS x FROM unnest(t.tags) tag " ++
            "WHERE tag > 'a') s ON true ORDER BY 1, 2",
        "1|b;2|c",
    );
    try session.expect("SELECT * FROM none, unnest(tags) tag", "");
    try session.expect(
        "SELECT * FROM none LEFT JOIN LATERAL (SELECT at, none.id + 1 AS next FROM u) x ON true",
        "",
    );
    try session.expect(
        "SELECT t.id, e.key, e.value FROM t, LATERAL json_each(json_build_object('id', " ++
            "t.id, 'n', n)) e WHERE t.id < 3 ORDER BY 1, 2",
        "1|id|1;1|n|2;2|id|2;2|n|null",
    );
    try session.expect(
        "SELECT t.id, a.at, b.n FROM t, LATERAL (SELECT max(at) AS at FROM u WHERE t_id " ++
            "= t.id) a, LATERAL (SELECT a.at + t.n AS n) b ORDER BY t.id",
        "1|30|32;2|20|NULL;3|NULL|NULL;4|NULL|NULL",
    );
    try session.expect(
        "SELECT o.id, (SELECT string_agg(x || '-' || o.id, ',' ORDER BY x) FROM t, " ++
            "unnest(t.tags) x WHERE t.id <= o.id) FROM t o ORDER BY o.id",
        "1|a-1,b-1;2|a-2,b-2,c-2;3|a-3,b-3,c-3;4|a-4,b-4,c-4",
    );
    try session.expect(
        "SELECT t.id, count(tag) FROM t LEFT JOIN LATERAL unnest(tags) tag ON true GROUP " ++
            "BY t.id ORDER BY t.id",
        "1|2;2|1;3|0;4|0",
    );
    try session.expect(
        "WITH w AS (SELECT id, at FROM u WHERE at > 10) SELECT t.id, x.at FROM t, " ++
            "LATERAL (SELECT at FROM w WHERE w.id = t.id) x ORDER BY t.id",
        "2|30;3|20;4|20",
    );
    try session.expect(
        "SELECT t.id FROM t FULL JOIN generate_series(1, 5) g ON g = t.id ORDER BY g",
        "1;2;3;4;NULL",
    );
    try session.expectError(
        error.AnalysisError,
        "SELECT * FROM t, (SELECT at FROM u WHERE t_id = t.id) x",
    );
    try session.expectError(error.AnalysisError, "SELECT * FROM unnest(t.tags) x, t");
}

test "unnest with several arrays" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER, a TEXT)",
    });
    defer session.deinit();
    try session.expect(
        "SELECT * FROM unnest(ARRAY[1, 2, 3], ARRAY['a', 'b']) AS x (id, name)",
        "1|a;2|b;3|NULL",
    );
    try session.expect(
        "SELECT * FROM unnest(ARRAY[1, 2], '{x,NULL,z}'::text[]) WITH ORDINALITY AS x " ++
            "(id, name, nr)",
        "1|x|1;2|NULL|2;NULL|z|3",
    );
    try session.expect(
        "SELECT x.a, x.b + 1 FROM unnest(ARRAY['p', 'q'], ARRAY[1, 2]) x (a, b) ORDER BY b DESC",
        "q|3;p|2",
    );
    try session.expect("SELECT \"X\".n FROM (VALUES (1), (2)) \"X\" (n) ORDER BY n DESC", "2;1");
    try session.expect("SELECT x FROM unnest(ARRAY[ARRAY[1, 2], ARRAY[3, 4]]) x", "1;2;3;4");
    try session.expect("SELECT * FROM unnest(NULL::int[]) x", "");
    try session.expect("SELECT * FROM unnest('{}'::int[], NULL::text[]) x (a, b)", "");
    try session.run("INSERT INTO t SELECT * FROM unnest(ARRAY[1, 2], ARRAY['one', 'two'])");
    try session.expect("SELECT * FROM t ORDER BY id", "1|one;2|two");
}

//! CHAR, VARCHAR and the names of the types with a fraction, checked against PostgreSQL 16.

const std = @import("std");

const expectOutcomes = @import("constraint_name_test.zig").expectOutcomes;
const expectTypes = @import("integer_test.zig").expectTypes;
const Session = @import("answer_test.zig").Session;

test "the types of expressions" {
    var session: Session = try .init(&.{
        "CREATE TABLE n (v VARCHAR(5), c CHAR(5), b BPCHAR, x TEXT, r REAL, " ++
            "d DOUBLE PRECISION, va VARCHAR(3)[], ca CHAR(3)[])",
        "INSERT INTO n VALUES ('a', 'a', 'a', 'a', 1, 1, '{a}', '{a}')",
    });
    defer session.deinit();
    try expectTypes(&session, "character varying", &.{
        "v",
        "mode() WITHIN GROUP (ORDER BY v)",
        "first_value(v) OVER ()",
        "lag(v, 1, 'a') OVER (ORDER BY v)",
        "coalesce(v, 'a')",
        "coalesce('a', v)",
        "coalesce(v, c)",
        "coalesce(v, x)",
        "greatest(v, v)",
        "CASE WHEN true THEN v END",
        "CASE WHEN true THEN 'a' ELSE v END",
        "va[1]",
        "(SELECT v)",
        "(SELECT v UNION SELECT x LIMIT 1)",
        "'a'::VARCHAR",
        "'a'::VARCHAR(3)",
        "c::VARCHAR",
        "1::VARCHAR",
        "'a'::CHARACTER VARYING(3)",
    });
    try expectTypes(&session, "character", &.{
        "c",
        "b",
        "min(c)",
        "lag(c) OVER (ORDER BY v)",
        "coalesce(c, v)",
        "coalesce(c, x)",
        "coalesce(NULL, c)",
        "least(c, 'a')",
        "nullif(c, 'a')",
        "CASE WHEN true THEN v ELSE c END",
        "CASE WHEN true THEN x ELSE c END",
        "ca[1]",
        "(SELECT c)",
        "'a'::CHAR",
        "'a'::CHAR(3)",
        "'a'::BPCHAR",
        "CHAR 'a'",
        "'a'::NCHAR(3)",
    });
    try expectTypes(&session, "text", &.{
        "x",
        "v || v",
        "c || c",
        "c || 'a'",
        "max(v)",
        "max(x)",
        "coalesce(x, c)",
        "coalesce(x, v)",
        "nullif(v, 'a')",
        "nullif(x, 'a')",
        "CASE WHEN true THEN c ELSE x END",
        "(SELECT x UNION SELECT c LIMIT 1)",
        "(SELECT max(y.v) FROM n y)",
        "'a'::TEXT",
        "v::TEXT",
        "upper(v)",
        "lower(c)",
        "substring(v, 1)",
        "trim(c)",
        "repeat(v, 2)",
        "replace(c, 'a', 'b')",
        "left(v, 1)",
        "concat(v, c)",
        "md5(v)",
    });
    try expectTypes(&session, "real", &.{
        "r",
        "sum(r)",
        "1::REAL",
        "1::FLOAT(3)",
        "1::FLOAT4",
    });
    try expectTypes(&session, "double precision", &.{
        "d",
        "d + d",
        "r + d",
        "d + r",
        "r + 1.5",
        "r * 1.5::NUMERIC",
        "abs(d)",
        "sum(d)",
        "avg(r)",
        "avg(d)",
        "max(d)",
        "coalesce(d, 1)",
        "coalesce(d, 1.5)",
        "sqrt(d)",
        "1::DOUBLE PRECISION",
        "1::FLOAT",
        "1::FLOAT(30)",
        "1::FLOAT8",
        "coalesce(r, d)",
        "coalesce(d, r)",
        "CASE WHEN true THEN r ELSE d END",
    });
    try expectTypes(&session, "character varying[]", &.{
        "va",
        "array_agg(v)",
        "ARRAY[v]",
        "ARRAY[v, x]",
        "va || va",
        "va || 'a'::VARCHAR",
        "'{a}'::VARCHAR[]",
    });
    try expectTypes(&session, "character[]", &.{
        "ca",
        "array_agg(c)",
        "ARRAY[c]",
        "ARRAY[c, 'a']",
        "array_append(ca, c)",
        "'{a}'::CHAR(3)[]",
    });
    try expectTypes(&session, "integer", &.{
        "CASE v WHEN 'a' THEN 1 END",
        "length(c)",
        "octet_length(v)",
    });
}

test "a CHAR has no spaces at the end" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY, c CHAR(5), v VARCHAR(5), one " ++
            "CHAR, b BPCHAR, x TEXT)", "" },
        .{ "INSERT INTO t VALUES (1, 'ab', 'ab', 'x', 'ab  ', 'ab'), (2, 'ab   " ++
            "', 'ab   ', ' ', 'ab', 'ab   ')", "" },
        .{ "INSERT INTO t VALUES (3, 'abcdef', NULL, NULL, NULL, NULL)", "! 22001" },
        .{ "INSERT INTO t VALUES (3, NULL, 'abcdef', NULL, NULL, NULL)", "! 22001" },
        .{ "INSERT INTO t VALUES (3, NULL, NULL, 'xy', NULL, NULL)", "! 22001" },
        .{ "INSERT INTO t VALUES (3, 'abcde     ', 'abcde     ', 'x   ', '', '')", "" },
        .{ "INSERT INTO t VALUES (4, '한글', '한글과컴퓨', '한', '한 ', NULL)", "" },
        .{ "INSERT INTO t VALUES (5, '한글과컴퓨터', NULL, NULL, NULL, NULL)", "! 22001" },
        .{
            "SELECT id, c || '|', v || '|', one || '|', b || '|', x || '|' FROM t " ++
                "ORDER BY id",
            "1|ab||ab||x||ab||ab|;2|ab||ab   ||||ab||ab   |;" ++
                "3|abcde||abcde||x|||||;4|한글||한글과컴퓨||한||한||NULL",
        },
        .{ "SELECT id, length(c), length(v), length(one), length(b), length(x) " ++
            "FROM t ORDER BY id", "1|2|2|1|2|2;2|2|5|0|2|5;3|5|5|1|0|0;4|2|5|1|1|NULL" },
        .{ "SELECT id FROM t WHERE c = 'ab' ORDER BY id", "1;2" },
        .{ "SELECT id FROM t WHERE c = 'ab   ' ORDER BY id", "1;2" },
        .{ "SELECT id FROM t WHERE c = 'ab         ' ORDER BY id", "1;2" },
        .{ "SELECT id FROM t WHERE 'ab   ' = c ORDER BY id", "1;2" },
        .{ "SELECT id FROM t WHERE c = 'ab   '::TEXT ORDER BY id", "" },
        .{ "SELECT id FROM t WHERE c = 'ab'::TEXT ORDER BY id", "1;2" },
        .{ "SELECT id FROM t WHERE c = x ORDER BY id", "1" },
        .{ "SELECT id FROM t WHERE c = b ORDER BY id", "1;2" },
        .{ "SELECT id FROM t WHERE v = 'ab   ' ORDER BY id", "2" },
        .{ "SELECT id FROM t WHERE x = 'ab   ' ORDER BY id", "2" },
        .{ "SELECT id FROM t WHERE one = '' ORDER BY id", "2" },
        .{ "SELECT id FROM t WHERE b = 'ab ' ORDER BY id", "1;2" },
        .{ "SELECT id FROM t WHERE c IN ('ab ', 'abcde ') ORDER BY id", "1;2;3" },
        .{ "SELECT id FROM t WHERE c NOT IN ('ab ', 'x') ORDER BY id", "3;4" },
        .{ "SELECT id FROM t WHERE c BETWEEN 'ab ' AND 'ab  ' ORDER BY id", "1;2" },
        .{ "SELECT id FROM t WHERE c = ANY('{\"ab \", x}') ORDER BY id", "1;2" },
        .{ "SELECT id FROM t WHERE c IS NOT DISTINCT FROM 'ab  ' ORDER BY id", "1;2" },
        .{ "SELECT id FROM t WHERE c <> 'ab ' ORDER BY id", "3;4" },
        .{ "SELECT id FROM t WHERE c > 'ab ' ORDER BY id", "3;4" },
        .{
            "SELECT id, CASE c WHEN 'ab ' THEN 1 ELSE 2 END FROM t ORDER BY id",
            "1|1;2|1;3|2;4|2",
        },
        .{ "SELECT id, NULLIF(c, 'ab ') IS NULL FROM t ORDER BY id", "1|t;2|t;3|f;4|f" },
        .{ "SELECT id FROM (SELECT id, c FROM t) s WHERE c = 'ab ' ORDER BY id", "1;2" },
        .{ "WITH s AS (SELECT id, c FROM t) SELECT id FROM s WHERE c = 'ab ' " ++
            "ORDER BY id", "1;2" },
        .{ "SELECT count(*) FROM t WHERE coalesce(c, 'zz ') = 'ab '", "2" },
        .{ "SELECT id FROM t WHERE (id, c) = (1, 'ab ')", "1" },
        .{ "SELECT id FROM t WHERE c = (SELECT 'ab ') ORDER BY id", "" },
        .{ "SELECT id FROM t a WHERE EXISTS (SELECT 1 FROM t WHERE c = 'ab ' AND " ++
            "id = a.id) ORDER BY id", "1;2" },
        .{ "UPDATE t SET x = 'z' WHERE c = 'ab ' AND id = 2", "" },
        .{ "DELETE FROM t WHERE c = 'ab ' AND id = 2", "" },
        .{ "SELECT id FROM t ORDER BY id", "1;3;4" },
        .{ "CREATE VIEW w AS SELECT id, c FROM t WHERE c <> 'ab  '", "" },
        .{ "SELECT id FROM w ORDER BY id", "3;4" },
        .{ "SELECT id FROM w WHERE c = 'abcde ' ORDER BY id", "3" },
        .{ "SELECT id FROM t GROUP BY id HAVING max(c) = 'ab '", "1" },
    });
}

test "a CHAR as a key" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE codes (code CHAR(4) PRIMARY KEY, name TEXT)", "" },
        .{ "INSERT INTO codes VALUES ('kr', 'Korea'), ('jp  ', 'Japan')", "" },
        .{ "INSERT INTO codes VALUES ('kr ', 'again')", "! 23505 codes_pkey" },
        .{ "INSERT INTO codes VALUES ('kr   ', 'again')", "! 23505 codes_pkey" },
        .{ "SELECT name FROM codes WHERE code = 'kr'", "Korea" },
        .{ "SELECT name FROM codes WHERE code = 'kr  '", "Korea" },
        .{ "SELECT name FROM codes WHERE code = 'kr' || '  '", "" },
        .{ "CREATE TABLE cities (name TEXT, country CHAR(4) REFERENCES codes)", "" },
        .{ "INSERT INTO cities VALUES ('Seoul', 'kr  '), ('Tokyo', 'jp')", "" },
        .{ "INSERT INTO cities VALUES ('Paris', 'fr')", "! 23503 cities_country_fkey" },
        .{ "SELECT c.name, k.name FROM cities c JOIN codes k ON k.code = " ++
            "c.country ORDER BY 1", "Seoul|Korea;Tokyo|Japan" },
        .{ "CREATE TABLE notes (country VARCHAR(4), note TEXT)", "" },
        .{ "INSERT INTO notes VALUES ('kr', 'a'), ('kr  ', 'b'), ('jp', 'c')", "" },
        .{ "SELECT note FROM notes n JOIN codes k ON k.code = n.country::TEXT " ++
            "ORDER BY note", "a;c" },
        .{ "INSERT INTO codes VALUES ('kr ', 'Corea') ON CONFLICT (code) DO " ++
            "UPDATE SET name = excluded.name", "" },
        .{ "SELECT name FROM codes WHERE code IN ('kr ')", "Corea" },
    });
}

test "casts" {
    try expectOutcomes(&.{
        .{ "SELECT 'abc'::CHAR(2) || '|', 'abc'::CHAR || '|', 'abc'::BPCHAR || " ++
            "'|', 'abc'::VARCHAR || '|', 'abc'::VARCHAR(2) || '|'", "ab||a||abc||abc||ab|" },
        .{ "SELECT 'a '::CHAR(2) || '|', 'a '::BPCHAR || '|', 'a '::VARCHAR || " ++
            "'|', 'a  '::VARCHAR(2) || '|', 'a '::TEXT || '|'", "a||a||a ||a ||a |" },
        .{ "SELECT 'a '::CHAR(2) = 'a', 'a '::CHAR(2) = 'a    ', 'a '::CHAR(2) = " ++
            "'a '::CHAR(4), 'a '::CHAR(2) = 'a '::TEXT", "t|t|t|f" },
        .{ "SELECT 'a '::VARCHAR = 'a', 'a '::TEXT = 'a '", "f|t" },
        .{ "SELECT length('a  '::CHAR(3)), length('a  '::VARCHAR(3)), upper('a " ++
            "'::CHAR(3)) || '|'", "1|3|A|" },
        .{ "SELECT 12::CHAR(3) || '|', 1234::CHAR(3) || '|', true::VARCHAR(2), " ++
            "DATE '2024-01-02'::VARCHAR(4)", "12||123||tr|2024" },
        .{ "SELECT 'abc'::CHARACTER(2), 'abc'::CHARACTER VARYING(2), 'abc'::CHAR " ++
            "VARYING(2), 'abc'::NATIONAL CHARACTER(2)", "ab|ab|ab|ab" },
        .{ "SELECT 'abc'::NATIONAL CHAR VARYING(2), 'abc'::NCHAR(2), " ++
            "'abc'::NCHAR VARYING(2), 'abc'::NATIONAL CHARACTER VARYING(1)", "ab|ab|ab|a" },
        .{ "SELECT char 'abc', character varying 'abc', bpchar 'abc'", "abc|abc|abc" },
        .{ "SELECT '{\"a \",b}'::CHAR(2)[] = '{a,\"b \"}', ARRAY['a ', " ++
            "'b']::CHAR(1)[] = ARRAY['a', 'b ']::CHAR(1)[]", "t|t" },
        .{ "SELECT 'a'::CHAR(0)", "! 22023" },
        .{ "SELECT 'a'::VARCHAR(0)", "! 22023" },
        .{ "SELECT 'a'::CHAR(10485761)", "! 22023" },
        .{ "SELECT 'a'::CHAR(2, 3)", "! 42601" },
        .{ "SELECT '1.5'::FLOAT, '1.5'::FLOAT(1), '1.5'::FLOAT(24), " ++
            "'1.5'::FLOAT(25), '1.5'::FLOAT(53), '1.5'::REAL, '1.5'::DOUBLE " ++
            "PRECISION", "1.5|1.5|1.5|1.5|1.5|1.5|1.5" },
        .{ "SELECT 1::FLOAT(0)", "! 22023" },
        .{ "SELECT 1::FLOAT(54)", "! 22023" },
        .{ "SELECT 1::REAL(3)", "! 42601" },
    });
}

test "rows that change their type" {
    try expectOutcomes(&.{
        .{ "CREATE TABLE t (a TEXT, b CHAR(4), c VARCHAR, d VARCHAR(3))", "" },
        .{ "INSERT INTO t VALUES ('ab  ', 'ab', 'abc  ', 'abc')", "" },
        .{ "ALTER TABLE t ALTER a TYPE CHAR(3), ALTER b TYPE TEXT", "" },
        .{ "SELECT a || '|', b || '|' FROM t WHERE a = 'ab  '", "ab||ab|" },
        .{ "ALTER TABLE t ALTER c TYPE CHAR(2)", "! 22001" },
        .{ "ALTER TABLE t ALTER c TYPE CHAR(3)", "" },
        .{ "ALTER TABLE t ALTER d TYPE CHAR(5)", "" },
        .{ "ALTER TABLE t ALTER d TYPE VARCHAR(4)", "" },
        .{ "SELECT c || '|', d || '|', length(d) FROM t", "abc||abc||3" },
        .{ "ALTER TABLE t ADD COLUMN e CHAR(3) DEFAULT 'x '", "" },
        .{ "SELECT e || '|' FROM t WHERE e = 'x  '", "x|" },
        .{ "ALTER TABLE t ADD CHECK (e <> 'y ')", "" },
        .{ "INSERT INTO t (e) VALUES ('y')", "! 23514 t_e_check" },
        .{ "INSERT INTO t (e) VALUES ('z')", "" },
        .{ "CREATE TABLE u AS SELECT a, b, d FROM t", "" },
        .{ "INSERT INTO u VALUES ('abcd', NULL, NULL)", "! 22001" },
        .{ "SELECT count(*) FROM u WHERE a = 'ab '", "1" },
    });
}

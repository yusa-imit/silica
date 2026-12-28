//! The types of CREATE TYPE ... AS ENUM, checked against PostgreSQL 16.

const std = @import("std");

const expectOutcomes = @import("constraint_name_test.zig").expectOutcomes;
const Session = @import("answer_test.zig").Session;

test "CREATE TYPE makes a type for columns" {
    try expectOutcomes(&.{
        .{ "CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy')", "" },
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY, m mood)", "" },
        .{ "INSERT INTO t VALUES (1, 'happy'), (2, 'sad'), (3, NULL), (4, 'ok')", "" },
        .{ "SELECT * FROM t ORDER BY id", "1|happy;2|sad;3|NULL;4|ok" },
        .{ "SELECT m FROM t ORDER BY m", "sad;ok;happy;NULL" },
        .{ "SELECT m FROM t ORDER BY m DESC", "NULL;happy;ok;sad" },
        .{ "INSERT INTO t VALUES (5, 'angry')", "! 22P02" },
        .{ "INSERT INTO t VALUES (5, 'Happy')", "! 22P02" },
        .{ "INSERT INTO t VALUES (5, ' ok')", "! 22P02" },
        .{ "INSERT INTO t VALUES (5, '')", "! 22P02" },
        .{ "INSERT INTO t VALUES (5, 1)", "! 42804" },
        .{ "INSERT INTO t VALUES (5, 'ok'::mood)", "" },
        .{ "UPDATE t SET m = 'sad' WHERE id = 5", "" },
        .{ "UPDATE t SET m = 'nope' WHERE id = 5", "! 22P02" },
        .{ "UPDATE t SET m = 'nope' WHERE id = 50", "! 22P02" },
        .{ "SELECT id FROM t WHERE m = 'sad' ORDER BY id", "2;5" },
        .{ "SELECT id FROM t WHERE m <> 'sad' ORDER BY id", "1;4" },
        .{ "SELECT id FROM t WHERE m > 'sad' ORDER BY id", "1;4" },
        .{ "SELECT id FROM t WHERE 'ok' <= m ORDER BY id", "1;4" },
        .{ "SELECT id FROM t WHERE m = 'nope'", "! 22P02" },
        .{ "SELECT id FROM t WHERE m IN ('ok', 'happy') ORDER BY id", "1;4" },
        .{ "SELECT id FROM t WHERE m NOT IN ('ok', 'happy') ORDER BY id", "2;5" },
        .{ "SELECT id FROM t WHERE m IN ('ok', 'nope')", "! 22P02" },
        .{ "SELECT id FROM t WHERE m BETWEEN 'ok' AND 'happy' ORDER BY id", "1;4" },
        .{ "SELECT id FROM t WHERE m IS DISTINCT FROM 'ok' ORDER BY id", "1;2;3;5" },
        .{ "SELECT id FROM t WHERE m IS NULL", "3" },
        .{ "SELECT id FROM t WHERE (id, m) = (1, 'happy')", "1" },
        .{ "SELECT id FROM t WHERE (id, m) IN ((1, 'happy'), (4, 'sad'), (2, " ++
            "'sad')) ORDER BY id", "1;2" },
        .{ "SELECT id FROM t WHERE m = ANY ('{ok,happy}') ORDER BY id", "1;4" },
        .{ "SELECT id FROM t WHERE m = ANY ('{ok,nope}')", "! 22P02" },
        .{ "SELECT id FROM t WHERE m = ANY (ARRAY['ok', 'happy']::mood[]) ORDER " ++
            "BY id", "1;4" },
        .{ "SELECT id FROM t WHERE m = ANY (ARRAY['ok', 'happy'])", "! 42883" },
        .{ "SELECT id FROM t WHERE m = 'ok'::text", "! 42883" },
        .{ "SELECT id FROM t WHERE m::text = 'ok'", "4" },
        .{ "SELECT id FROM t WHERE m = 1", "! 42883" },
        .{ "DELETE FROM t WHERE m = 'nope'", "! 22P02" },
        .{ "DELETE FROM t WHERE m = 'ok'", "" },
        .{ "SELECT count(*) FROM t", "4" },
    });
}

test "the name of a type" {
    try expectOutcomes(&.{
        .{ "CREATE TYPE mood AS ENUM ('a')", "" },
        .{ "CREATE TYPE mood AS ENUM ('b')", "! 42710" },
        .{ "CREATE TYPE MOOD AS ENUM ('b')", "! 42710" },
        .{ "CREATE TYPE \"Mood\" AS ENUM ('A', 'b c', 'd''e', '')", "" },
        .{ "CREATE TABLE t (a mood, b \"Mood\", c public.mood, d public.\"Mood\")", "" },
        .{ "INSERT INTO t VALUES ('a', 'A', 'a', 'b c'), ('a', 'd''e', 'a', '')", "" },
        .{ "SELECT * FROM t", "a|A|a|b c;a|d'e|a|" },
        .{ "SELECT 'b c'::\"Mood\"", "b c" },
        .{ "SELECT 'b c'::Mood", "! 22P02" },
        .{ "SELECT CAST('a' AS mood), CAST('a' AS public.mood)", "a|a" },
        .{ "CREATE TABLE u (a nope)", "! 42704" },
        .{ "CREATE TABLE u (a \"nope\")", "! 42704" },
        .{ "CREATE TABLE u (a mood(3))", "! 42601" },
        .{ "SELECT 'a'::nope", "! 42704" },
        .{ "SELECT nope 'a'", "! 42704" },
        .{ "SELECT mood 'a', mood 'a' = 'a', \"Mood\" 'b c', 'x' || mood 'a'", "a|t|b c|xa" },
        .{ "SELECT mood 'x'", "! 22P02" },
        .{ "SELECT 'a'::nope[]", "! 42704" },
        .{ "CREATE TABLE mood (id INTEGER)", "! 42710" },
        .{ "CREATE TABLE u (id INTEGER)", "" },
        .{ "CREATE TYPE u AS ENUM ('a')", "! 42710" },
        .{ "CREATE VIEW w AS SELECT 1 AS n", "" },
        .{ "CREATE TYPE w AS ENUM ('a')", "! 42710" },
        .{ "CREATE TYPE x AS ENUM ('a', 'a')", "! 42710" },
        .{ "CREATE TYPE x AS ENUM ()", "" },
        .{ "CREATE TABLE y (a x)", "" },
        .{ "INSERT INTO y VALUES ('')", "! 22P02" },
        .{ "INSERT INTO y VALUES (NULL)", "" },
        .{ "SELECT * FROM y", "NULL" },
        .{
            "CREATE TYPE z AS ENUM " ++
                "('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')",
            "! 42602",
        },
        .{ "CREATE TYPE z AS ENUM " ++
            "('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')", "" },
        .{ "CREATE SEQUENCE s", "" },
        .{ "CREATE TYPE s AS ENUM ('a')", "" },
    });
}

test "casts" {
    try expectOutcomes(&.{
        .{ "CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy')", "" },
        .{ "CREATE TYPE color AS ENUM ('red', 'ok')", "" },
        .{ "CREATE TABLE t (id INTEGER, m mood, c color, x TEXT, v VARCHAR(20))", "" },
        .{ "INSERT INTO t VALUES (1, 'ok', 'ok', 'happy', 'sad')", "" },
        .{ "SELECT m::text, x::mood, v::mood FROM t", "ok|happy|sad" },
        .{ "SELECT m = x::mood, m < x::mood, m::text < x FROM t", "f|t|f" },
        .{ "SELECT m = x FROM t", "! 42883" },
        .{ "SELECT m = c FROM t", "! 42883" },
        .{ "SELECT m::text = c::text FROM t", "t" },
        .{ "SELECT m::color FROM t", "! 42804" },
        .{ "SELECT m::text::color FROM t", "ok" },
        .{ "SELECT x::color FROM t", "! 22P02" },
        .{ "SELECT 1::mood", "! 42804" },
        .{ "SELECT m::integer FROM t", "! 42804" },
        .{ "SELECT NULL::mood", "NULL" },
        .{ "SELECT 'ok'::mood::text || '!'", "ok!" },
        .{ "SELECT m || '!' FROM t", "ok!" },
        .{ "SELECT 'a' || m FROM t", "aok" },
        .{ "SELECT concat(m, '-', c) FROM t", "ok-ok" },
        .{ "SELECT upper(m) FROM t", "! 42804" },
        .{ "SELECT upper(m::text) FROM t", "OK" },
        .{ "SELECT length(m) FROM t", "! 42804" },
        .{ "SELECT m LIKE 'o%' FROM t", "! 42804" },
        .{ "SELECT m::text LIKE 'o%' FROM t", "t" },
        .{ "SELECT m + 1 FROM t", "! 42804" },
        .{ "UPDATE t SET x = m, v = c", "" },
        .{ "SELECT x, v FROM t", "ok|ok" },
        .{ "UPDATE t SET m = x::mood", "" },
        .{ "UPDATE t SET m = c", "! 42804" },
        .{ "INSERT INTO t (m) SELECT x::mood FROM t", "" },
        .{ "INSERT INTO t (m) SELECT 'sad'", "" },
        .{ "INSERT INTO t (m) VALUES ('ok'), ('sad'), (NULL)", "" },
        .{ "SELECT m, count(*) FROM t GROUP BY m ORDER BY m", "sad|2;ok|3;NULL|1" },
        .{ "SELECT to_json(m), to_jsonb(m) FROM t WHERE id = 1", "\"ok\"|\"ok\"" },
        .{ "SELECT json_build_object('m', m) FROM t WHERE id = 1", "{\"m\" : \"ok\"}" },
        .{ "SELECT format('%s', m) FROM t WHERE id = 1", "ok" },
    });
}

test "places that values share" {
    try expectOutcomes(&.{
        .{ "CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy')", "" },
        .{ "CREATE TYPE color AS ENUM ('red', 'ok')", "" },
        .{ "CREATE TABLE t (id INTEGER, m mood, c color)", "" },
        .{ "INSERT INTO t VALUES (1, 'ok', 'red'), (2, NULL, 'ok'), (3, 'happy', " ++
            "NULL)", "" },
        .{ "SELECT coalesce(m, 'sad') FROM t ORDER BY id", "ok;sad;happy" },
        .{ "SELECT coalesce(m, 'nope') FROM t ORDER BY id", "! 22P02" },
        .{ "SELECT coalesce(m, c) FROM t", "! 42804" },
        .{ "SELECT coalesce(m::text, c::text) FROM t ORDER BY id", "ok;ok;happy" },
        .{ "SELECT CASE WHEN id = 1 THEN m ELSE 'sad' END FROM t ORDER BY 1", "sad;sad;ok" },
        .{ "SELECT CASE WHEN id = 1 THEN m ELSE c END FROM t ORDER BY 1", "! 42804" },
        .{ "SELECT CASE m WHEN 'ok' THEN 1 WHEN 'happy' THEN 2 ELSE 3 END FROM t " ++
            "ORDER BY id", "1;3;2" },
        .{ "SELECT CASE m WHEN 'nope' THEN 1 END FROM t", "! 22P02" },
        .{ "SELECT nullif(m, 'ok') FROM t ORDER BY id", "NULL;NULL;happy" },
        .{
            "SELECT greatest(m, 'ok'), least(m, 'ok') FROM t ORDER BY id",
            "ok|ok;ok|ok;happy|ok",
        },
        .{ "SELECT m FROM t UNION SELECT 'sad' ORDER BY 1", "sad;ok;happy;NULL" },
        .{ "SELECT m FROM t UNION ALL SELECT c FROM t", "! 42804" },
        .{ "SELECT m FROM t EXCEPT SELECT 'ok'::mood ORDER BY 1", "happy;NULL" },
        .{ "SELECT * FROM (VALUES ('ok'::mood), ('sad'), ('happy')) AS v (m) " ++
            "ORDER BY m", "sad;ok;happy" },
        .{ "SELECT min(m), max(m), count(m), count(DISTINCT m) FROM t", "ok|happy|2|2" },
        .{ "SELECT array_agg(m ORDER BY m) FROM t", "{ok,happy,NULL}" },
        .{ "SELECT array_agg(m ORDER BY id DESC) FROM t WHERE m IS NOT NULL", "{happy,ok}" },
        .{ "SELECT string_agg(m::text, ',' ORDER BY m) FROM t", "ok,happy" },
        .{ "SELECT DISTINCT m FROM t ORDER BY m", "ok;happy;NULL" },
        .{
            "SELECT id, lag(m) OVER (ORDER BY id), first_value(m) OVER (ORDER BY " ++
                "id), rank() OVER (ORDER BY m) FROM t ORDER BY id",
            "1|NULL|ok|1;2|ok|ok|3;3|NULL|ok|2",
        },
        .{
            "SELECT id, lag(m, 1, 'happy') OVER (ORDER BY id) FROM t ORDER BY id",
            "1|happy;2|ok;3|NULL",
        },
        .{ "SELECT mode() WITHIN GROUP (ORDER BY m) FROM t WHERE id = 3", "happy" },
        .{ "SELECT a.id, b.id FROM t a JOIN t b ON a.m = b.m ORDER BY 1", "1|1;3|3" },
        .{ "SELECT a.id, b.id FROM t a JOIN t b ON a.m = b.c", "! 42883" },
        .{ "SELECT id FROM t WHERE m = (SELECT max(m) FROM t)", "3" },
        .{ "SELECT id FROM t WHERE m > ALL (SELECT 'ok'::mood)", "3" },
        .{ "SELECT id FROM t WHERE m IN (SELECT m FROM t WHERE id < 3)", "1" },
        .{ "SELECT id FROM t WHERE m IN (SELECT c FROM t)", "! 42883" },
        .{ "SELECT id FROM t JOIN (SELECT m FROM t WHERE id = 1) AS u USING (m)", "1" },
        .{ "SELECT m, id FROM t GROUP BY GROUPING SETS ((m, id), (m), ()) ORDER " ++
            "BY m, id", "ok|1;ok|NULL;happy|3;happy|NULL;NULL|2;NULL|NULL;NULL|NULL" },
        .{ "SELECT m FROM t GROUP BY m HAVING max(m) >= 'ok' ORDER BY m", "ok;happy" },
        .{ "WITH q AS (SELECT m FROM t) SELECT * FROM q WHERE m = 'ok'", "ok" },
        .{ "WITH q (m) AS (SELECT 'ok'::mood UNION ALL SELECT 'sad') SELECT * " ++
            "FROM q WHERE m < 'ok'", "sad" },
        .{ "SELECT (SELECT m FROM t WHERE id = 1) = 'ok'", "t" },
        .{ "SELECT 'ok'::mood = 'ok', 'ok'::mood < 'happy', 'ok'::mood > 'happy'", "t|t|f" },
        .{ "SELECT bool_and(m >= 'ok') FROM t", "t" },
        .{ "SELECT count(*) FILTER (WHERE m = 'ok') FROM t", "1" },
    });
}

test "keys, indexes and constraints" {
    try expectOutcomes(&.{
        .{ "CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy')", "" },
        .{ "CREATE TABLE p (m mood PRIMARY KEY, n INTEGER)", "" },
        .{ "INSERT INTO p VALUES ('happy', 3), ('sad', 1), ('ok', 2)", "" },
        .{ "INSERT INTO p VALUES ('ok', 4)", "! 23505 p_pkey" },
        .{ "INSERT INTO p VALUES (NULL, 4)", "! 23502 m" },
        .{ "SELECT * FROM p WHERE m = 'ok'", "ok|2" },
        .{ "SELECT * FROM p WHERE m >= 'ok' ORDER BY m", "ok|2;happy|3" },
        .{ "SELECT * FROM p WHERE m = 'nope'", "! 22P02" },
        .{ "SELECT * FROM p ORDER BY m", "sad|1;ok|2;happy|3" },
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY, m mood NOT NULL DEFAULT 'ok' " ++
            "REFERENCES p, CHECK (m <> 'sad'))", "" },
        .{ "INSERT INTO t (id) VALUES (1)", "" },
        .{ "INSERT INTO t VALUES (2, 'happy')", "" },
        .{ "INSERT INTO t VALUES (3, 'sad')", "! 23514 t_m_check" },
        .{ "INSERT INTO t VALUES (3, NULL)", "! 23502 m" },
        .{ "DELETE FROM p WHERE m = 'happy'", "! 23503 t_m_fkey" },
        .{ "SELECT * FROM t ORDER BY id", "1|ok;2|happy" },
        .{ "CREATE INDEX t_m ON t (m)", "" },
        .{ "SELECT id FROM t WHERE m = 'happy'", "2" },
        .{ "SELECT id FROM t WHERE m > 'ok'", "2" },
        .{ "SELECT id FROM t WHERE m IN ('happy', 'ok') ORDER BY m DESC", "2;1" },
        .{ "CREATE UNIQUE INDEX t_u ON t (m, id)", "" },
        .{ "CREATE UNIQUE INDEX t_v ON t (m)", "" },
        .{ "INSERT INTO t VALUES (4, 'ok')", "! 23505 t_v" },
        .{ "INSERT INTO p VALUES ('ok', 9) ON CONFLICT (m) DO UPDATE SET n = " ++
            "excluded.n RETURNING *", "ok|9" },
        .{ "INSERT INTO p VALUES ('ok', 9) ON CONFLICT (m) DO UPDATE SET n = 10 " ++
            "WHERE p.m = 'ok' RETURNING *", "ok|10" },
        .{ "ALTER TABLE t ADD COLUMN w mood DEFAULT 'sad'", "" },
        .{ "SELECT * FROM t ORDER BY id", "1|ok|sad;2|happy|sad" },
        .{ "ALTER TABLE t ADD COLUMN y mood DEFAULT 'nope'", "! 22P02" },
        .{ "ALTER TABLE t ALTER COLUMN w SET DEFAULT 'nope'", "! 22P02" },
        .{ "ALTER TABLE t ALTER COLUMN w SET DEFAULT 'happy'", "" },
        .{ "INSERT INTO t (id, m) SELECT 5, 'happy' WHERE false", "" },
        .{ "ALTER TABLE t ADD CHECK (w > 'ok')", "! 23514 t_w_check" },
        .{ "ALTER TABLE t ADD CHECK (w = 'nope')", "! 22P02" },
        .{ "CREATE TABLE g (m mood, b BOOLEAN GENERATED ALWAYS AS (m = 'ok') " ++
            "STORED, c mood GENERATED ALWAYS AS (CASE WHEN m = 'ok' THEN " ++
            "'happy'::mood ELSE 'sad' END) STORED)", "" },
        .{ "INSERT INTO g VALUES ('ok'), ('sad')", "" },
        .{ "SELECT * FROM g", "ok|t|happy;sad|f|sad" },
        .{ "CREATE TABLE f (x TEXT REFERENCES p)", "! 42804" },
        .{ "CREATE TABLE d (m mood DEFAULT 'nope')", "! 22P02" },
        .{ "CREATE TABLE d (m mood DEFAULT 1)", "! 42804" },
        .{ "CREATE TABLE d (m mood CHECK (m IN ('ok', 'nope')))", "! 22P02" },
        .{ "CREATE TABLE d (m mood CHECK (m IN ('ok', 'happy')), n mood DEFAULT " ++
            "'sad'::mood, o mood DEFAULT 'ok'::public.mood)", "" },
        .{ "INSERT INTO d VALUES ('ok')", "" },
        .{ "INSERT INTO d VALUES ('sad')", "! 23514 d_m_check" },
        .{ "SELECT * FROM d", "ok|sad|ok" },
        .{ "MERGE INTO p USING d ON p.m = d.m WHEN MATCHED AND p.m = 'ok' THEN " ++
            "UPDATE SET n = 0", "" },
        .{ "SELECT * FROM p ORDER BY m", "sad|1;ok|0;happy|3" },
        .{ "UPDATE p SET n = -1 FROM d WHERE p.m = d.n", "" },
        .{ "SELECT * FROM p ORDER BY m", "sad|-1;ok|0;happy|3" },
    });
}

test "arrays" {
    try expectOutcomes(&.{
        .{ "CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy')", "" },
        .{ "CREATE TABLE t (id INTEGER, a mood[], b mood ARRAY)", "" },
        .{ "INSERT INTO t VALUES (1, '{ok,happy}', NULL), (2, ARRAY['sad', " ++
            "'ok']::mood[], '{}'), (3, '{NULL,sad}', '{ok}')", "" },
        .{ "INSERT INTO t VALUES (4, '{ok,nope}')", "! 22P02" },
        .{ "INSERT INTO t VALUES (4, 'ok')", "! 22P02" },
        .{ "SELECT * FROM t ORDER BY id", "1|{ok,happy}|NULL;2|{sad,ok}|{};3|{NULL,sad}|{ok}" },
        .{ "SELECT a FROM t ORDER BY a", "{sad,ok};{ok,happy};{NULL,sad}" },
        .{ "SELECT a[1], a[2] = 'happy' FROM t ORDER BY id", "ok|t;sad|f;NULL|f" },
        .{ "SELECT id FROM t WHERE 'ok' = ANY (a) ORDER BY id", "1;2" },
        .{ "SELECT id FROM t WHERE 'nope' = ANY (a)", "! 22P02" },
        .{ "SELECT id FROM t WHERE a = '{ok,happy}'", "1" },
        .{ "SELECT id FROM t WHERE a > '{ok}' ORDER BY id", "1;3" },
        .{ "SELECT id FROM t WHERE a @> '{ok}' ORDER BY id", "1;2" },
        .{ "SELECT id FROM t WHERE '{sad}' <@ a ORDER BY id", "2;3" },
        .{ "SELECT id FROM t WHERE a <@ '{sad,ok}' ORDER BY id", "2" },
        .{ "SELECT id FROM t WHERE a @> '{nope}'", "! 22P02" },
        .{ "SELECT id FROM t WHERE a @> ARRAY['ok']", "! 42883" },
        .{ "SELECT array_length(a, 1), array_append(a, 'sad'), a || 'ok' FROM t " ++
            "WHERE id = 1", "! 22P02" },
        .{ "SELECT array_append(a, 'nope') FROM t WHERE id = 1", "! 22P02" },
        .{ "SELECT a || '{sad}' FROM t WHERE id = 1", "{ok,happy,sad}" },
        .{ "SELECT a || 'sad'::mood FROM t WHERE id = 1", "{ok,happy,sad}" },
        .{ "SELECT array_remove(a, 'ok'), array_position(a, 'happy') FROM t " ++
            "WHERE id = 1", "{happy}|2" },
        .{ "SELECT unnest FROM unnest('{happy,sad}'::mood[]) ORDER BY 1", "sad;happy" },
        .{ "SELECT m FROM t, unnest(a) AS m WHERE m >= 'ok' ORDER BY id, m", "ok;happy;ok" },
        .{ "SELECT a::text, a::text[] FROM t WHERE id = 1", "{ok,happy}|{ok,happy}" },
        .{ "SELECT '{ok}'::text[]::mood[]", "{ok}" },
        .{ "SELECT '{nope}'::text[]::mood[]", "! 22P02" },
        .{ "SELECT ARRAY['ok'::mood, 'sad']", "{ok,sad}" },
        .{ "SELECT ARRAY(SELECT x FROM unnest('{happy,sad}'::mood[]) AS x ORDER " ++
            "BY x)", "{sad,happy}" },
        .{ "SELECT to_json(a) FROM t WHERE id = 1", "[\"ok\",\"happy\"]" },
        .{ "SELECT enum_range(NULL::mood)", "{sad,ok,happy}" },
        .{ "SELECT enum_first(NULL::mood), enum_last('sad'::mood)", "sad|happy" },
        .{ "SELECT enum_range('ok'::mood, 'happy'), enum_range(NULL, " ++
            "'ok'::mood), enum_range('happy'::mood, NULL)", "{ok,happy}|{sad,ok}|{happy}" },
        .{ "SELECT enum_range('happy'::mood, 'sad')", "{}" },
        .{ "SELECT enum_range(1)", "! 42883" },
        .{ "SELECT enum_range(NULL)", "! 42883" },
        .{ "SELECT enum_first()", "! 42883" },
        .{ "SELECT enum_last('sad'::mood, 'ok')", "! 42883" },
        .{ "SELECT b || '{sad}', '{sad}' || b, b || NULL, NULL || a FROM t WHERE " ++
            "id = 1", "{sad}|{sad}|NULL|{ok,happy}" },
        .{ "SELECT (b || 'sad'::mood), ('sad'::mood || b) FROM t WHERE id = 1", "{sad}|{sad}" },
        .{ "ALTER TABLE t ADD COLUMN c mood DEFAULT enum_last(NULL::mood), ALTER " ++
            "b TYPE mood USING enum_first(b[1])", "" },
        .{ "SELECT id, b, c FROM t ORDER BY id", "1|sad|happy;2|sad|happy;3|sad|happy" },
        .{
            "SELECT unnest FROM unnest(enum_range(NULL::mood)) WHERE unnest <> 'ok'",
            "sad;happy",
        },
    });
}

test "ALTER TYPE ADD VALUE" {
    try expectOutcomes(&.{
        .{ "CREATE TYPE mood AS ENUM ('sad', 'happy')", "" },
        .{ "CREATE TABLE t (id INTEGER, m mood)", "" },
        .{ "INSERT INTO t VALUES (1, 'sad'), (2, 'happy')", "" },
        .{ "ALTER TYPE mood ADD VALUE 'joyful'", "" },
        .{ "ALTER TYPE mood ADD VALUE 'ok' BEFORE 'happy'", "" },
        .{ "ALTER TYPE mood ADD VALUE 'meh' AFTER 'sad'", "" },
        .{ "ALTER TYPE mood ADD VALUE 'awful' BEFORE 'sad'", "" },
        .{ "ALTER TYPE mood ADD VALUE 'elated' AFTER 'joyful'", "" },
        .{ "ALTER TYPE mood ADD VALUE 'ok'", "! 42710" },
        .{ "ALTER TYPE mood ADD VALUE IF NOT EXISTS 'ok'", "" },
        .{ "ALTER TYPE mood ADD VALUE 'x' BEFORE 'nope'", "! 22023" },
        .{ "ALTER TYPE mood ADD VALUE IF NOT EXISTS 'ok' BEFORE 'nope'", "" },
        .{ "ALTER TYPE nope ADD VALUE 'x'", "! 42704" },
        .{ "ALTER TYPE mood ADD VALUE " ++
            "'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'", "! 42602" },
        .{ "INSERT INTO t VALUES (3, 'ok'), (4, 'awful'), (5, 'elated'), (6, " ++
            "'meh'), (7, 'joyful')", "" },
        .{
            "SELECT m, id FROM t ORDER BY m",
            "awful|4;sad|1;meh|6;ok|3;happy|2;joyful|7;elated|5",
        },
        .{ "SELECT enum_range(NULL::mood)", "{awful,sad,meh,ok,happy,joyful,elated}" },
        .{ "SELECT id FROM t WHERE m < 'happy' ORDER BY m", "4;1;6;3" },
        .{ "ALTER TYPE public.mood ADD VALUE 'x'", "" },
        .{ "ALTER TYPE mood ADD VALUE x", "! 42601" },
        .{ "CREATE TABLE r (id INTEGER)", "" },
        .{ "ALTER TYPE r ADD VALUE 'x'", "! 42809" },
    });
}

test "ALTER TYPE RENAME" {
    try expectOutcomes(&.{
        .{ "CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy')", "" },
        .{ "CREATE TABLE t (id INTEGER PRIMARY KEY, m mood UNIQUE DEFAULT 'ok', " ++
            "a mood[], CHECK (m <> 'sad'))", "" },
        .{ "CREATE INDEX t_m ON t (m, id)", "" },
        .{ "INSERT INTO t VALUES (1, 'ok', '{sad,ok}'), (2, 'happy', '{}')", "" },
        .{ "CREATE VIEW v AS SELECT id, m FROM t WHERE m = 'ok'", "" },
        .{ "ALTER TYPE mood RENAME VALUE 'ok' TO 'fine'", "" },
        .{ "ALTER TYPE mood RENAME VALUE 'ok' TO 'x'", "! 22023" },
        .{ "ALTER TYPE mood RENAME VALUE 'fine' TO 'sad'", "! 42710" },
        .{ "ALTER TYPE mood RENAME VALUE 'fine' TO 'fine'", "! 42710" },
        .{ "ALTER TYPE nope RENAME VALUE 'a' TO 'b'", "! 42704" },
        .{ "SELECT * FROM t ORDER BY id", "1|fine|{sad,fine};2|happy|{}" },
        .{ "SELECT id FROM t WHERE m = 'fine'", "1" },
        .{ "SELECT id FROM t WHERE m = 'ok'", "! 22P02" },
        .{ "SELECT enum_range(NULL::mood)", "{sad,fine,happy}" },
        .{ "INSERT INTO t (id) VALUES (3)", "! 23505 t_m_key" },
        .{ "INSERT INTO t VALUES (3, 'sad')", "! 23514 t_m_check" },
        .{ "SELECT * FROM v", "1|fine" },
        .{ "ALTER TYPE mood RENAME VALUE 'sad' TO 'bad'", "" },
        .{ "INSERT INTO t VALUES (3, 'bad')", "! 23514 t_m_check" },
        .{ "INSERT INTO t VALUES (3, 'sad')", "! 22P02" },
        .{ "SELECT a FROM t WHERE id = 1", "{bad,fine}" },
        .{ "ALTER TYPE mood RENAME TO feeling", "" },
        .{ "SELECT * FROM t ORDER BY id", "1|fine|{bad,fine};2|happy|{}" },
        .{ "SELECT 'fine'::feeling", "fine" },
        .{ "SELECT 'fine'::mood", "! 42704" },
        .{ "UPDATE t SET m = 'happy' WHERE id = 1", "! 23505 t_m_key" },
        .{ "DELETE FROM t WHERE id = 2", "" },
        .{ "UPDATE t SET m = 'happy' WHERE id = 1", "" },
        .{ "INSERT INTO t VALUES (4, 'bad')", "! 23514 t_m_check" },
        .{ "CREATE TYPE mood AS ENUM ('x')", "" },
        .{ "ALTER TYPE mood RENAME TO feeling", "! 42710" },
        .{ "ALTER TYPE nope RENAME TO other", "! 42704" },
        .{ "ALTER TYPE mood RENAME TO t", "! 42710" },
        .{ "ALTER TYPE feeling RENAME TO \"Feeling\"", "" },
        .{ "SELECT 'fine'::\"Feeling\"", "fine" },
        .{ "ALTER TYPE \"Feeling\" OWNER TO CURRENT_USER", "" },
    });
}

test "what Prisma writes to take a value away" {
    try expectOutcomes(&.{
        .{ "CREATE TYPE \"Role\" AS ENUM ('USER', 'ADMIN', 'GUEST')", "" },
        .{ "CREATE TABLE \"User\" (\"id\" INTEGER NOT NULL, \"role\" \"Role\" NOT NULL " ++
            "DEFAULT 'USER', CONSTRAINT \"User_pkey\" PRIMARY KEY (\"id\"))", "" },
        .{ "CREATE INDEX \"User_role\" ON \"User\" (\"role\")", "" },
        .{ "INSERT INTO \"User\" (\"id\", \"role\") VALUES (1, 'ADMIN'), (2, 'USER')", "" },
        .{ "CREATE TYPE \"Role_new\" AS ENUM ('USER', 'ADMIN')", "" },
        .{ "ALTER TABLE \"User\" ALTER COLUMN \"role\" TYPE \"Role_new\" USING " ++
            "(\"role\"::text::\"Role_new\")", "! 42804" },
        .{ "ALTER TABLE \"User\" ALTER COLUMN \"role\" DROP DEFAULT", "" },
        .{ "ALTER TABLE \"User\" ALTER COLUMN \"role\" TYPE \"Role_new\"", "! 42804" },
        .{ "ALTER TABLE \"User\" ALTER COLUMN \"role\" TYPE \"Role_new\" USING " ++
            "(\"role\"::text::\"Role_new\")", "" },
        .{ "ALTER TYPE \"Role\" RENAME TO \"Role_old\"", "" },
        .{ "ALTER TYPE \"Role_new\" RENAME TO \"Role\"", "" },
        .{ "DROP TYPE \"Role_old\"", "" },
        .{ "ALTER TABLE \"User\" ALTER COLUMN \"role\" SET DEFAULT 'USER'", "" },
        .{ "INSERT INTO \"User\" (\"id\") VALUES (3)", "" },
        .{ "SELECT \"id\", \"role\" FROM \"User\" WHERE \"role\" = 'USER'::\"Role\" ORDER " ++
            "BY \"id\"", "2|USER;3|USER" },
        .{ "INSERT INTO \"User\" VALUES (4, 'GUEST')", "! 22P02" },
        .{ "ALTER TABLE \"User\" ALTER COLUMN \"role\" TYPE TEXT", "" },
        .{ "INSERT INTO \"User\" VALUES (4, 'GUEST')", "" },
        .{ "SELECT * FROM \"User\" ORDER BY \"id\"", "1|ADMIN;2|USER;3|USER;4|GUEST" },
        .{ "ALTER TABLE \"User\" ALTER COLUMN \"role\" DROP DEFAULT, ALTER COLUMN " ++
            "\"role\" TYPE \"Role\" USING \"role\"::\"Role\"", "! 22P02" },
        .{ "DELETE FROM \"User\" WHERE \"id\" = 4", "" },
        .{ "ALTER TABLE \"User\" ALTER COLUMN \"role\" DROP DEFAULT, ALTER COLUMN " ++
            "\"role\" TYPE \"Role\" USING \"role\"::\"Role\"", "" },
        .{ "SELECT \"role\" FROM \"User\" ORDER BY \"role\", \"id\"", "USER;USER;ADMIN" },
    });
}

test "DROP TYPE and what needs the type" {
    try expectOutcomes(&.{
        .{ "CREATE TYPE mood AS ENUM ('sad', 'ok')", "" },
        .{ "CREATE TYPE color AS ENUM ('red')", "" },
        .{ "CREATE TABLE t (id INTEGER, m mood)", "" },
        .{ "CREATE TABLE u (id INTEGER, a mood[], c color)", "" },
        .{ "CREATE VIEW v AS SELECT m FROM t", "" },
        .{ "CREATE VIEW w AS SELECT 'ok'::mood AS n", "" },
        .{ "CREATE VIEW x AS SELECT id FROM t", "" },
        .{ "INSERT INTO t VALUES (1, 'ok')", "" },
        .{ "DROP TYPE mood", "! 2BP01" },
        .{ "DROP TYPE nope", "! 42704" },
        .{ "DROP TYPE IF EXISTS nope", "" },
        .{ "DROP TYPE mood, color", "! 2BP01" },
        .{ "DROP TYPE color CASCADE", "" },
        .{ "SELECT * FROM u", "" },
        .{ "DROP TYPE mood CASCADE", "" },
        .{ "SELECT * FROM t", "1" },
        .{ "SELECT * FROM u", "" },
        .{ "SELECT * FROM v", "! 42P01" },
        .{ "SELECT * FROM w", "! 42P01" },
        .{ "SELECT * FROM x", "1" },
        .{ "DROP TYPE mood", "! 42704" },
        .{ "CREATE TYPE mood AS ENUM ('a')", "" },
        .{ "CREATE TYPE color AS ENUM ('b')", "" },
        .{ "DROP TYPE mood, color", "" },
        .{ "SELECT 'a'::mood", "! 42704" },
        .{ "CREATE TYPE mood AS ENUM ('a')", "" },
        .{ "CREATE TABLE d (x TEXT DEFAULT 'a'::mood, CHECK (x <> " ++
            "'a'::mood::text), y INTEGER)", "" },
        .{ "DROP TYPE mood", "! 2BP01" },
        .{ "DROP TYPE mood CASCADE", "" },
        .{ "INSERT INTO d (y) VALUES (1)", "" },
        .{ "SELECT * FROM d", "NULL|1" },
        .{ "DROP TYPE t", "! 2BP01" },
    });
}

test "transactions" {
    try expectOutcomes(&.{
        .{ "CREATE TYPE mood AS ENUM ('sad', 'ok')", "" },
        .{ "CREATE TABLE t (m mood, n INTEGER)", "" },
        .{ "BEGIN", "" },
        .{ "CREATE TYPE color AS ENUM ('red')", "" },
        .{ "CREATE TABLE c (c color)", "" },
        .{ "INSERT INTO c VALUES ('red')", "" },
        .{ "ROLLBACK", "" },
        .{ "SELECT 'red'::color", "! 42704" },
        .{ "BEGIN", "" },
        .{ "ALTER TYPE mood RENAME VALUE 'ok' TO 'fine'", "" },
        .{ "INSERT INTO t (m) VALUES ('fine')", "" },
        .{ "ROLLBACK", "" },
        .{ "INSERT INTO t (m) VALUES ('fine')", "! 22P02" },
        .{ "INSERT INTO t (m) VALUES ('ok')", "" },
        .{ "BEGIN", "" },
        .{ "DROP TYPE mood CASCADE", "" },
        .{ "ROLLBACK", "" },
        .{ "SELECT m FROM t WHERE m = 'ok'", "ok" },
        .{ "CREATE TABLE copy AS SELECT m, m::text AS x, ARRAY[m] AS a FROM t", "" },
        .{ "INSERT INTO copy VALUES ('sad', 'anything', '{ok,sad}')", "" },
        .{ "INSERT INTO copy VALUES ('nope', 'anything', '{ok,sad}')", "! 22P02" },
        .{ "SELECT * FROM copy ORDER BY m", "sad|anything|{ok,sad};ok|ok|{ok}" },
        .{ "CREATE TABLE l (LIKE copy)", "" },
        .{ "INSERT INTO l SELECT * FROM copy", "" },
        .{ "INSERT INTO l VALUES ('nope')", "! 22P02" },
        .{ "SELECT count(*) FROM l", "2" },
    });
}

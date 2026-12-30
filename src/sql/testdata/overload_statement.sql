CREATE FUNCTION f(integer) RETURNS text LANGUAGE sql IMMUTABLE AS $$ SELECT 'int' $$;
CREATE FUNCTION f(bigint) RETURNS text LANGUAGE sql IMMUTABLE AS $$ SELECT 'bigint' $$;
CREATE FUNCTION f(text) RETURNS text LANGUAGE sql IMMUTABLE AS $$ SELECT 'text' $$;
CREATE FUNCTION f(double precision) RETURNS text LANGUAGE sql AS $$ SELECT 'double' $$;
CREATE FUNCTION f(timestamp) RETURNS text LANGUAGE sql AS $$ SELECT 'timestamp' $$;
CREATE FUNCTION f(timestamptz) RETURNS text LANGUAGE sql AS $$ SELECT 'timestamptz' $$;
CREATE FUNCTION f(uuid) RETURNS text LANGUAGE sql AS $$ SELECT 'uuid' $$;
CREATE FUNCTION f(jsonb) RETURNS text LANGUAGE sql AS $$ SELECT 'jsonb' $$;
CREATE FUNCTION f(boolean) RETURNS text LANGUAGE sql AS $$ SELECT 'boolean' $$;
CREATE FUNCTION f(integer[]) RETURNS text LANGUAGE sql AS $$ SELECT 'integer[]' $$;
CREATE FUNCTION f(text[]) RETURNS text LANGUAGE sql AS $$ SELECT 'text[]' $$;
CREATE TABLE t (i INTEGER, b BIGINT, s TEXT, n NUMERIC, d DATE, r REAL, small SMALLINT, v VARCHAR(5), j JSONB, a INTEGER[]);
INSERT INTO t VALUES (1, 2, 's', 1.5, '2024-01-01', 1.5, 3, 'v', '{}', '{1}');
SELECT f(i), f(b), f(s), f(n), f(d), f(r), f(small), f(v), f(j), f(a) FROM t;
--> int|bigint|text|double|timestamptz|double|double|text|jsonb|integer[]
SELECT f(i + 1), f(b + 1), f(i * b), f(n + i), f(-i), f(i / 2.0) FROM t;
--> int|bigint|bigint|double|int|double
SELECT f(CASE WHEN i = 1 THEN i ELSE b END), f(coalesce(s, 'x')), f(nullif(i, 2)) FROM t;
--> bigint|text|int
SELECT f((SELECT max(i) FROM t)), f((SELECT s FROM t));
--> int|text
SELECT i FROM t WHERE f(i) = 'int' AND f(b) = 'bigint';
--> 1
SELECT f(i), count(*) FROM t GROUP BY f(i) ORDER BY f(i);
--> int|1
SELECT f(max(i)) FROM t HAVING f(max(b)) = 'bigint';
--> int
UPDATE t SET s = f(b) RETURNING s, f(s);
--> bigint|text
INSERT INTO t (i, s) VALUES (5, f(5)) RETURNING s;
--> int
DELETE FROM t WHERE f(i) = 'text';
CREATE VIEW v AS SELECT f(i) AS fi, f(b) AS fb, f(s) FROM t;
SELECT * FROM v;
--> int|bigint|text
--> int|bigint|text
CREATE INDEX t_f ON t (f(i));
CREATE FUNCTION g(integer) RETURNS integer LANGUAGE sql IMMUTABLE AS $$ SELECT $1 + 1 $$;
CREATE FUNCTION g(text) RETURNS text LANGUAGE sql IMMUTABLE AS $$ SELECT $1 || '!' $$;
CREATE INDEX t_g ON t (g(i));
CREATE INDEX t_h ON t (g(s));
SELECT i FROM t WHERE g(i) = 2;
--> 1
ALTER TABLE t ADD CONSTRAINT c CHECK (g(i) > 1);
INSERT INTO t (i) VALUES (-5);
--> ERROR 23514: new row for relation "t" violates check constraint "c"
ALTER TABLE t ADD COLUMN made INTEGER GENERATED ALWAYS AS (g(i)) STORED;
SELECT i, made FROM t ORDER BY i;
--> 1|2
--> 5|6
CREATE FUNCTION h() RETURNS text LANGUAGE plpgsql AS $$ DECLARE x integer := 1; y text := 'a'; z bigint := 5; w numeric := 3; BEGIN RETURN f(x) || ' ' || f(y) || ' ' || f(z) || ' ' || f(w) || ' ' || g(x) || ' ' || g(y); END $$;
SELECT h();
--> int text bigint double 2 a!
CREATE FUNCTION k(a integer, b text DEFAULT 'b') RETURNS text LANGUAGE sql AS $$ SELECT 'k1 ' || a || b $$;
CREATE FUNCTION k(a integer, c integer) RETURNS text LANGUAGE sql AS $$ SELECT 'k2 ' || a || c $$;
SELECT k(1), k(1, 2), k(1, 'x'), k(1, 2::text);
--> k1 1b|k2 12|k1 1x|k1 12
SELECT k(a => 1, c => 5);
--> k2 15
SELECT k(a => 1, b => 'z');
--> k1 1z
SELECT k(c => 2, a => 1);
--> k2 12
SELECT k(1, c => 3);
--> k2 13
CREATE FUNCTION s(integer) RETURNS SETOF integer LANGUAGE sql AS $$ SELECT generate_series(1, $1) $$;
CREATE FUNCTION s(text) RETURNS TABLE (a text, b integer) LANGUAGE sql AS $$ SELECT $1, length($1) $$;
SELECT * FROM s(2);
--> 1
--> 2
SELECT * FROM s('abc');
--> abc|3
SELECT * FROM s('abc') AS q(x, y);
--> abc|3
SELECT x.* FROM t, s(t.i) x WHERE t.i = 1;
--> 1
SELECT s(2);
--> 1
--> 2
SELECT s('abc');
--> (abc,3)
CREATE FUNCTION va(integer, VARIADIC integer[]) RETURNS text LANGUAGE sql AS $$ SELECT 'va' $$;
CREATE FUNCTION va(integer, integer) RETURNS text LANGUAGE sql AS $$ SELECT 'two' $$;
SELECT va(1, 2), va(1, 2, 3), va(1, VARIADIC ARRAY[1, 2]);
--> two|va|va
CREATE PROCEDURE p(integer) LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE 'p int %', $1; END $$;
CREATE PROCEDURE p(text) LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE 'p text %', $1; END $$;
CREATE PROCEDURE p(bigint, INOUT x integer) LANGUAGE plpgsql AS $$ BEGIN x := x + 1; END $$;
CALL p(1);
--> NOTICE: p int 1
CALL p('a');
--> NOTICE: p text a
CALL p(1, 2);
--> 3
CALL p(1.5);
--> ERROR 42883: procedure p(numeric) does not exist
SELECT p(1);
--> ERROR 42809: p(integer) is a procedure
CALL f(1);
--> ERROR 42809: f(integer) is not a procedure
CALL lower('x');
--> ERROR 42809: lower(unknown) is not a procedure
CALL nothing(1);
--> ERROR 42883: procedure nothing(integer) does not exist
DO $$ DECLARE a integer := 3; b text := 'q'; c integer := 7; BEGIN CALL p(a); CALL p(b); CALL p(a, c); RAISE NOTICE 'c %', c; END $$;
--> NOTICE: p int 3
--> NOTICE: p text q
--> NOTICE: c 8
PREPARE q(bigint) AS SELECT f($1);
EXECUTE q(5);
--> bigint
PREPARE q2(integer) AS SELECT f($1);
EXECUTE q2(5);
--> int
PREPARE q3 AS SELECT f($1);
EXECUTE q3('5');
--> text
SELECT 'f(bigint)'::regprocedure, 'f(int8)'::regprocedure, 'f(character varying)'::regprocedure;
--> ERROR 42883: function "f(character varying)" does not exist
SELECT to_regproc('f'), to_regprocedure('f(text)'), to_regprocedure('f(date)');
--> NULL|f(text)|NULL
COMMENT ON FUNCTION f(integer) IS 'one';
COMMENT ON FUNCTION f(bigint) IS 'two';
SELECT obj_description('f(integer)'::regprocedure, 'pg_proc'), obj_description('f(bigint)'::regprocedure, 'pg_proc');
--> one|two
DROP FUNCTION g(integer);
--> ERROR 2BP01: cannot drop function g(integer) because other objects depend on it
DROP FUNCTION g(text);
--> ERROR 2BP01: cannot drop function g(text) because other objects depend on it
DROP FUNCTION f(bigint);
--> ERROR 2BP01: cannot drop function f(bigint) because other objects depend on it
ALTER FUNCTION f(integer) RENAME TO f_int;
SELECT * FROM v;
--> int|bigint|text
--> int|bigint|text
DROP FUNCTION k(integer, integer), k(integer, text), k(integer, date);
--> ERROR 42883: function k(integer, date) does not exist
DROP FUNCTION k(integer, integer), k(integer, text);
SELECT k(1);
--> ERROR 42883: function k(integer) does not exist
DROP FUNCTION IF EXISTS nosuch, f_int(int4) CASCADE;
--> NOTICE: function nosuch() does not exist, skipping
--> NOTICE: drop cascades to 2 other objects

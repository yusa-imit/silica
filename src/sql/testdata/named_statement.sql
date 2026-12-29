CREATE TABLE t (id INT PRIMARY KEY, name TEXT, score NUMERIC(6,2), at TIMESTAMPTZ);
CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy');
CREATE TABLE p (who TEXT, m mood, tags TEXT[], data JSONB);
PREPARE ins (int, text, numeric) AS INSERT INTO t (id, name, score) VALUES ($1, $2, $3);
EXECUTE ins(1, 'a', 1.5);
EXECUTE ins(2, 'b', 2.555);
EXECUTE ins(1 + 2, upper('c'), NULL);
EXECUTE ins(1, 'a', 1.5);
--> ERROR 23505: duplicate key value violates unique constraint "t_pkey"
SELECT * FROM t ORDER BY id;
--> 1|a|1.50|NULL
--> 2|b|2.56|NULL
--> 3|C|NULL|NULL
PREPARE one AS SELECT * FROM t WHERE id = $1;
EXECUTE one(2);
--> 2|b|2.56|NULL
EXECUTE one('2');
--> 2|b|2.56|NULL
EXECUTE one('x');
--> ERROR 22P02: invalid input syntax for type integer: "x"
EXECUTE one(2.4);
--> 2|b|2.56|NULL
EXECUTE one(NULL);
EXECUTE one(true);
--> ERROR 42804: parameter $1 of type boolean cannot be coerced to the expected type integer
EXECUTE one;
--> ERROR 42601: wrong number of parameters for prepared statement "one"
EXECUTE one(1, 2);
--> ERROR 42601: wrong number of parameters for prepared statement "one"
EXECUTE one((SELECT 1));
--> ERROR 0A000: cannot use subquery in EXECUTE parameter
EXECUTE one(id);
--> ERROR 42703: column "id" does not exist
EXECUTE one(sum(1) OVER ());
--> ERROR 42P20: window functions are not allowed in EXECUTE parameters
EXECUTE nix;
--> ERROR 26000: prepared statement "nix" does not exist
EXECUTE nix(1);
--> ERROR 26000: prepared statement "nix" does not exist
PREPARE one AS SELECT 1;
--> ERROR 42P05: prepared statement "one" already exists
PREPARE bad AS SELECT nix FROM t;
--> ERROR 42703: column "nix" does not exist
PREPARE bad AS SELECT * FROM nix;
--> ERROR 42P01: relation "nix" does not exist
PREPARE bad(nix) AS SELECT 1;
--> ERROR 42704: type "nix" does not exist
PREPARE bad AS SELECT $2::int;
--> ERROR 42P18: could not determine data type of parameter $1
PREPARE types (smallint, varchar(3), mood, text[], jsonb, date, bool, uuid, interval) AS SELECT pg_typeof($1), pg_typeof($2), pg_typeof($3), pg_typeof($4), pg_typeof($5), pg_typeof($6), pg_typeof($7), pg_typeof($8), pg_typeof($9), $2, $3, $4, $5, $6;
EXECUTE types(1, 'abcdef', 'ok', '{a,b}', '{"a": 1}', '2026-12-29', true, 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', '1 day');
--> smallint|character varying|mood|text[]|jsonb|date|boolean|uuid|interval|abcdef|ok|{a,b}|{"a": 1}|2026-12-29
EXECUTE types(99999, 'abcdef', 'ok', '{a,b}', '{"a": 1}', '2026-12-29', true, NULL, NULL);
--> ERROR 22003: smallint out of range
EXECUTE types(1, 'abcdef', 'nix', '{a,b}', '{"a": 1}', '2026-12-29', true, NULL, NULL);
--> ERROR 22P02: invalid input value for enum mood: "nix"
EXECUTE types(NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
--> smallint|character varying|mood|text[]|jsonb|date|boolean|uuid|interval|NULL|NULL|NULL|NULL|NULL
PREPARE find (mood) AS SELECT who FROM p WHERE m = $1;
INSERT INTO p VALUES ('x', 'ok', '{q}', '{}'), ('y', 'sad', '{r,s}', '[1]');
EXECUTE find('ok');
--> x
EXECUTE find('sad'::mood);
--> y
PREPARE find2 AS SELECT who FROM p WHERE m = $1 AND tags && $2;
EXECUTE find2('sad', '{s}');
--> y
EXECUTE find2('sad', ARRAY['z']);
PREPARE upd (text, int) AS UPDATE t SET name = $1 WHERE id = $2 RETURNING id, name;
EXECUTE upd('new', 2);
--> 2|new
PREPARE del AS DELETE FROM t WHERE id = $1;
EXECUTE del(3);
SELECT count(*) FROM t;
--> 2
CREATE TABLE copy1 AS EXECUTE one(2);
SELECT * FROM copy1;
--> 2|new|2.56|NULL
SELECT * FROM copy2;
--> ERROR 42P01: relation "copy2" does not exist
CREATE TEMP TABLE copy3 AS EXECUTE one(1);
SELECT * FROM copy3;
--> 1|a|1.50|NULL
CREATE TABLE copy4 AS EXECUTE del(1);
--> ERROR 42809: prepared statement is not a SELECT
CREATE TABLE copy5 AS EXECUTE nix(1);
--> ERROR 26000: prepared statement "nix" does not exist
SELECT count(*) FROM t;
--> 2
ALTER TABLE t ADD COLUMN extra INT;
EXECUTE one(2);
--> ERROR 0A000: cached plan must not change result type
ALTER TABLE t DROP COLUMN extra;
EXECUTE one(2);
--> 2|new|2.56|NULL
ALTER TABLE t RENAME COLUMN name TO title;
EXECUTE one(2);
--> ERROR 0A000: cached plan must not change result type
ALTER TABLE t RENAME COLUMN title TO name;
EXECUTE upd('newer', 2);
--> 2|newer
DEALLOCATE one;
EXECUTE one(2);
--> ERROR 26000: prepared statement "one" does not exist
DEALLOCATE one;
--> ERROR 26000: prepared statement "one" does not exist
DEALLOCATE PREPARE upd;
DEALLOCATE upd;
--> ERROR 26000: prepared statement "upd" does not exist
PREPARE "Upper" AS SELECT 'q';
EXECUTE "Upper";
--> q
EXECUTE Upper;
--> ERROR 26000: prepared statement "upper" does not exist
PREPARE Lower AS SELECT 'l';
EXECUTE LOWER;
--> l
DEALLOCATE ALL;
EXECUTE lower;
--> ERROR 26000: prepared statement "lower" does not exist
PREPARE prepare AS SELECT 7;
DEALLOCATE prepare;
PREPARE v AS VALUES ($1::int, $2::text), (2, 'b');
EXECUTE v(1, 'a');
--> 1|a
--> 2|b
PREPARE w AS WITH q AS (SELECT $1::int AS n) SELECT n + 1 FROM q;
EXECUTE w(4);
--> 5
PREPARE l (bigint, bigint) AS SELECT x FROM generate_series(1, 10) x ORDER BY x LIMIT $1 OFFSET $2;
EXECUTE l(2, 3);
--> 4
--> 5
PREPARE m AS MERGE INTO t USING (SELECT $1::int AS id) s ON t.id = s.id WHEN MATCHED THEN UPDATE SET name = $2;
EXECUTE m(2, 'merged');
SELECT id, name FROM t ORDER BY id;
--> 1|a
--> 2|merged
BEGIN;
PREPARE stays AS SELECT 'here';
ROLLBACK;
EXECUTE stays;
--> here
DISCARD ALL;
EXECUTE stays;
--> ERROR 26000: prepared statement "stays" does not exist
CREATE DOMAIN positive AS INT CHECK (VALUE > 0);
PREPARE dom (positive) AS SELECT $1 + 1;
EXECUTE dom(1);
--> 2
EXECUTE dom(-1);
--> ERROR 23514: value for domain positive violates check constraint "positive_check"
CREATE SEQUENCE s;
PREPARE seq (int) AS SELECT $1;
EXECUTE seq(nextval('s'));
--> 1
EXECUTE seq(nextval('s')::int);
--> 2
EXECUTE seq(nextval('s')::int);
--> 3
PREPARE r AS SELECT $1 AS a, $2 || 'x' AS b;
EXECUTE r('q', 'w');
--> q|wx
EXECUTE r(1, 2);
--> 1|2x
EXECUTE r('q', 'w', 'e');
--> ERROR 42601: wrong number of parameters for prepared statement "r"
SELECT name, parameter_types, result_types, from_sql, generic_plans, custom_plans FROM pg_prepared_statements ORDER BY name;
--> dom|{positive}|{integer}|t|0|1
--> r|{text,text}|{text,text}|t|0|2
--> seq|{integer}|{integer}|t|0|3

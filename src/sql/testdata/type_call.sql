CREATE TYPE mood AS ENUM ('sad', 'ok');
CREATE DOMAIN small AS INT CHECK (VALUE < 10);
CREATE SCHEMA s;
CREATE TYPE s.hue AS ENUM ('red');
SELECT mood('ok'), small('5'), small(5), small(NULL);
--> ok|5|5|NULL
SELECT pg_typeof(mood('ok')), pg_typeof(small(5)), mood('ok'::text), mood(NULL);
--> mood|small|ok|NULL
SELECT mood('bad');
--> ERROR 22P02: invalid input value for enum mood: "bad"
SELECT small(12);
--> ERROR 23514: value for domain small violates check constraint "small_check"
SELECT s.hue('red');
--> red
SELECT hue('red');
--> ERROR 42883: function hue(unknown) does not exist
SELECT mood('ok', 'sad');
--> ERROR 42883: function mood(unknown, unknown) does not exist
CREATE TABLE t (id INT, m mood DEFAULT mood('ok'), CHECK (m >= mood('sad')));
INSERT INTO t (id) VALUES (1), (2) RETURNING *;
--> 1|ok
--> 2|ok
SELECT * FROM t WHERE m = mood('ok');
--> 1|ok
--> 2|ok
CREATE VIEW v AS SELECT mood('ok') m, small(1 + 1) n, s.hue('red') h;
ALTER TYPE mood RENAME TO feeling;
ALTER TYPE feeling RENAME VALUE 'ok' TO 'fine';
ALTER TYPE s.hue RENAME TO tint;
SELECT * FROM v;
--> fine|2|red
INSERT INTO t VALUES (3) RETURNING *;
--> 3|fine
SELECT mood('fine');
--> ERROR 42883: function mood(unknown) does not exist
CREATE FUNCTION feeling(x text) RETURNS text LANGUAGE sql AS 'SELECT x || $$!$$';
SELECT feeling('fine');
--> fine
CREATE FUNCTION small(x int, y int) RETURNS text LANGUAGE sql AS 'SELECT $$f$$';
SELECT small(5), small(5, 6);
--> 5|f
SET search_path = s;
SELECT tint('red');
--> red
SELECT small(5);
--> ERROR 42883: function small(integer) does not exist
RESET search_path;
DROP TYPE s.tint;
--> ERROR 2BP01: cannot drop type s.tint because other objects depend on it
DROP TYPE s.tint CASCADE;
--> NOTICE: drop cascades to view v
SELECT * FROM v;
--> ERROR 42P01: relation "v" does not exist

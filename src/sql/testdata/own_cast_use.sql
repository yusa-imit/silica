CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy');
CREATE TYPE pair AS (a int, b int);
CREATE TABLE p (id int PRIMARY KEY, m mood, d pair, i int, t text);
INSERT INTO p VALUES (1, 'sad', '(1,2)', 5, 'x'), (2, 'ok', '(3,4)', 6, 'y');
CREATE FUNCTION num(mood) RETURNS int LANGUAGE sql AS $$ SELECT length($1::text) $$;
CREATE FUNCTION num(pair) RETURNS int LANGUAGE sql AS $$ SELECT ($1).a + ($1).b $$;
CREATE FUNCTION mk(int) RETURNS pair LANGUAGE sql AS $$ SELECT ROW($1, $1)::pair $$;
CREATE FUNCTION rate(mood) RETURNS numeric LANGUAGE sql AS $$ SELECT 1.5 $$;
CREATE CAST (mood AS int) WITH FUNCTION num(mood) AS ASSIGNMENT;
CREATE CAST (pair AS int) WITH FUNCTION num(pair) AS IMPLICIT;
CREATE CAST (int AS pair) WITH FUNCTION mk(int);
CREATE CAST (mood AS numeric) WITH FUNCTION rate;
SELECT m::int, d::int, i::pair, m::numeric, m::numeric(4, 2) FROM p ORDER BY id;
--> 3|3|(5,5)|1.5|1.50
--> 2|7|(6,6)|1.5|1.50
INSERT INTO p (id, i) SELECT id + 10, m FROM p;
INSERT INTO p (id, i) SELECT id + 20, d FROM p WHERE id < 10;
SELECT id, i FROM p ORDER BY id;
--> 1|5
--> 2|6
--> 11|3
--> 12|2
--> 21|3
--> 22|7
INSERT INTO p (id, d) VALUES (30, 7);
--> ERROR 42804: column "d" is of type pair but expression is of type integer
INSERT INTO p (id, d) VALUES (30, 7::pair);
INSERT INTO p (id, i) VALUES (30, 'ok'::mood) ON CONFLICT (id) DO UPDATE SET i = 'happy'::mood RETURNING id, i, d;
--> 30|5|(7,7)
INSERT INTO p (id, i) VALUES (31, 'ok'::mood), (32, 9), (33, 'happy'::mood) RETURNING id, i;
--> 31|2
--> 32|9
--> 33|5
UPDATE p SET i = d WHERE id = 1 RETURNING id, i;
--> 1|3
UPDATE p SET (i, t) = ('happy'::mood, 'z') WHERE id = 31 RETURNING id, i, t;
--> 31|5|z
UPDATE p SET (i, t) = (SELECT 'happy'::mood, 'q') WHERE id = 32 RETURNING id, i, t;
--> 32|5|q
MERGE INTO p USING (SELECT 31 AS id, 'ok'::mood AS m) AS s ON p.id = s.id WHEN MATCHED THEN UPDATE SET i = s.m;
MERGE INTO p USING (SELECT 50 AS id, 'ok'::mood AS m) AS s ON p.id = s.id WHEN NOT MATCHED THEN INSERT (id, i) VALUES (s.id, s.m);
SELECT id, i FROM p WHERE id IN (31, 50) ORDER BY id;
--> 31|2
--> 50|2
CREATE TABLE src (m mood);
INSERT INTO src VALUES ('ok');
CREATE TABLE dst (i int);
INSERT INTO dst SELECT m FROM src ORDER BY m LIMIT 1;
SELECT * FROM dst;
--> 2
CREATE VIEW v AS SELECT m::int AS n FROM src;
ALTER FUNCTION num(mood) RENAME TO number_of;
SELECT * FROM v;
--> 2
SELECT m::int FROM src;
--> 2
SELECT castsource::regtype, casttarget::regtype, castfunc::regprocedure, castcontext, castmethod FROM pg_cast WHERE oid > 16384 ORDER BY castfunc::regprocedure::text;
--> integer|pair|mk(integer)|e|f
--> pair|integer|num(pair)|i|f
--> mood|integer|number_of(mood)|a|f
--> mood|numeric|rate(mood)|e|f
ALTER TYPE mood RENAME TO feeling;
SELECT m::int FROM src;
--> 2
DROP FUNCTION number_of(feeling);
--> ERROR 2BP01: cannot drop function number_of(feeling) because other objects depend on it
DROP FUNCTION number_of(feeling) CASCADE;
--> NOTICE: drop cascades to 2 other objects
SELECT m::int FROM src;
--> ERROR 42846: cannot cast type feeling to integer
SELECT * FROM v;
--> ERROR 42P01: relation "v" does not exist
ALTER TABLE dst ALTER COLUMN i TYPE pair USING i::pair;
SELECT * FROM dst;
--> (2,2)
PREPARE q AS SELECT $1::pair::int;
EXECUTE q('(1,2)');
--> 3
PREPARE r(int) AS SELECT $1::pair;
EXECUTE r(4);
--> (4,4)
SELECT x::int FROM (SELECT d AS x FROM p WHERE id = 1) AS s;
--> 3
SELECT sum(d::int), max((d::int) + 1) FROM p WHERE id < 3;
--> 10|8
SELECT d::int, count(*) FROM p WHERE id < 3 GROUP BY d::int ORDER BY d::int;
--> 3|1
--> 7|1
WITH w AS (SELECT d FROM p WHERE id = 2) SELECT d::int FROM w;
--> 7
CREATE TYPE size AS ENUM ('s', 'l');
CREATE FUNCTION inches(size) RETURNS int LANGUAGE sql AS $$ SELECT CASE $1 WHEN 's'::size THEN 10 ELSE 20 END $$;
CREATE CAST (size AS int) WITH FUNCTION inches(size);
CREATE TABLE shirt (id int, s size, CONSTRAINT small CHECK (s::int < 15));
CREATE VIEW w AS SELECT id, s::int AS n FROM shirt;
INSERT INTO shirt VALUES (1, 's');
INSERT INTO shirt VALUES (1, 'l');
--> ERROR 23514: new row for relation "shirt" violates check constraint "small"
SELECT * FROM w;
--> 1|10
SELECT * FROM w;
--> 1|10
INSERT INTO shirt VALUES (1, 'l');
--> ERROR 23514: new row for relation "shirt" violates check constraint "small"
CREATE FUNCTION two(size, int) RETURNS int LANGUAGE sql AS 'SELECT 1';
CREATE FUNCTION many(size) RETURNS SETOF int LANGUAGE sql AS 'SELECT 1';
CREATE PROCEDURE nobody(size) LANGUAGE sql AS 'SELECT 1';
CREATE CAST (size AS int) WITH FUNCTION many(size);
--> ERROR 42P17: cast function must not return a set
CREATE CAST (size AS int) WITH FUNCTION nobody(size);
--> ERROR 42809: nobody(size) is not a function

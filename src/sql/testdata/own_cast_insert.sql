CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy');
CREATE FUNCTION num(mood) RETURNS int LANGUAGE sql AS $$ SELECT length($1::text) $$;
CREATE CAST (mood AS int) WITH FUNCTION num(mood) AS ASSIGNMENT;
CREATE TABLE src (m mood);
INSERT INTO src VALUES ('ok'), ('happy'), ('sad'), ('ok'), ('happy');
CREATE TABLE dst (id serial, i int);
INSERT INTO dst (i) SELECT m FROM src ORDER BY m LIMIT 1;
INSERT INTO dst (i) SELECT m AS k FROM src ORDER BY k LIMIT 1;
INSERT INTO dst (i) SELECT m FROM src ORDER BY 1 LIMIT 1;
INSERT INTO dst (i) SELECT src.m FROM src ORDER BY src.m LIMIT 1;
INSERT INTO dst (i) SELECT m FROM src GROUP BY m ORDER BY m;
INSERT INTO dst (i) SELECT m AS k FROM src GROUP BY k ORDER BY k;
INSERT INTO dst (i) SELECT m AS k FROM src GROUP BY 1 ORDER BY 1;
INSERT INTO dst (i) SELECT max(m) FROM src;
INSERT INTO dst (i) SELECT max(m) AS b FROM src GROUP BY m ORDER BY b;
SELECT * FROM dst ORDER BY id;
--> 1|3
--> 2|3
--> 3|3
--> 4|3
--> 5|3
--> 6|2
--> 7|5
--> 8|3
--> 9|2
--> 10|5
--> 11|3
--> 12|2
--> 13|5
--> 14|5
--> 15|3
--> 16|2
--> 17|5
CREATE TABLE wide (id int, i int, d date, m mood, t text[], n numeric(6, 2), j jsonb, ts timestamptz);
INSERT INTO wide SELECT 1, m, '2026-01-02', 'ok', '{a,b}', 1.239, '{"a": 1}', '2026-01-02 03:04+00' FROM src ORDER BY m LIMIT 1;
INSERT INTO wide SELECT 2, m, NULL, m, ARRAY['x'], NULL, NULL, NULL FROM src ORDER BY m DESC LIMIT 1;
INSERT INTO wide (i, m) SELECT DISTINCT m, m FROM src ORDER BY m;
INSERT INTO wide (i) SELECT * FROM src;
INSERT INTO wide (i) SELECT m FROM src UNION SELECT 'sad'::mood;
INSERT INTO wide (i) WITH w AS (SELECT m FROM src ORDER BY m LIMIT 2) SELECT m FROM w;
INSERT INTO wide (i) WITH w AS (DELETE FROM src WHERE m = 'sad' RETURNING m) SELECT m FROM w RETURNING i, id;
--> ERROR 0A000: WITH clause containing a data-modifying statement must be at the top level
SELECT id, i, d, m, t, n, j, ts AT TIME ZONE 'UTC' FROM wide ORDER BY id, i, m;
--> 1|3|2026-01-02|ok|{a,b}|1.24|{"a": 1}|2026-01-02 03:04:00
--> 2|5|NULL|happy|{x}|NULL|NULL|NULL
--> NULL|2|NULL|ok|NULL|NULL|NULL|NULL
--> NULL|2|NULL|NULL|NULL|NULL|NULL|NULL
--> NULL|2|NULL|NULL|NULL|NULL|NULL|NULL
--> NULL|2|NULL|NULL|NULL|NULL|NULL|NULL
--> NULL|2|NULL|NULL|NULL|NULL|NULL|NULL
--> NULL|3|NULL|sad|NULL|NULL|NULL|NULL
--> NULL|3|NULL|NULL|NULL|NULL|NULL|NULL
--> NULL|3|NULL|NULL|NULL|NULL|NULL|NULL
--> NULL|3|NULL|NULL|NULL|NULL|NULL|NULL
--> NULL|5|NULL|happy|NULL|NULL|NULL|NULL
--> NULL|5|NULL|NULL|NULL|NULL|NULL|NULL
--> NULL|5|NULL|NULL|NULL|NULL|NULL|NULL
--> NULL|5|NULL|NULL|NULL|NULL|NULL|NULL
SELECT * FROM src ORDER BY m;
--> sad
--> ok
--> ok
--> happy
--> happy

-- Temporary tables, views and sequences.
CREATE TABLE t(id int, v text);
INSERT INTO t VALUES (1, 'stays');
CREATE TEMP TABLE t(id int PRIMARY KEY, v text);
INSERT INTO t VALUES (2, 'temp');
SELECT * FROM t;
--> 2|temp
SELECT * FROM public.t;
--> 1|stays
SELECT * FROM pg_temp.t;
--> 2|temp
CREATE TEMP TABLE t(id int);
--> ERROR 42P07: relation "t" already exists
CREATE TEMP TABLE IF NOT EXISTS t(id int);
--> NOTICE: relation "t" already exists, skipping
CREATE TEMPORARY TABLE public.u(id int);
--> ERROR 42P16: cannot create temporary relation in non-temporary schema
CREATE TEMPORARY TABLE pg_temp.u(id serial, t_id int REFERENCES t);
CREATE TABLE pg_temp.u2(id int);
INSERT INTO u(t_id) VALUES (2) RETURNING *;
--> 1|2
INSERT INTO u(t_id) VALUES (3);
--> ERROR 23503: insert or update on table "u" violates foreign key constraint "u_t_id_fkey"
CREATE TABLE stays(id int REFERENCES t);
--> ERROR 42P16: constraints on permanent tables may reference only permanent tables
CREATE TABLE has_key(id int PRIMARY KEY);
CREATE TEMP TABLE w(id int REFERENCES public.has_key);
--> ERROR 42P16: constraints on temporary tables may reference only temporary tables
CREATE LOCAL TEMP TABLE l(id int);
CREATE TEMPORARY TABLE g(id int);
CREATE INDEX t_v ON t(v);
CREATE VIEW v AS SELECT * FROM t;
--> NOTICE: view "v" will be a temporary view
SELECT * FROM v;
--> 2|temp
SELECT relname, relkind, relpersistence, relnamespace::regnamespace::text LIKE 'pg_temp_%' AS is_temp FROM pg_class WHERE relname IN ('t', 'u', 'u2', 'v', 't_v', 't_pkey', 'l', 'g', 'u_id_seq') ORDER BY 1, 3;
--> g|r|t|t
--> l|r|t|t
--> t|r|p|f
--> t|r|t|t
--> t_pkey|i|t|t
--> t_v|i|t|t
--> u|r|t|t
--> u2|r|t|t
--> u_id_seq|S|t|t
--> v|v|t|t
SELECT table_schema LIKE 'pg_temp_%', table_name, table_type FROM information_schema.tables WHERE table_name IN ('t', 'u', 'v') ORDER BY 2, 3;
--> f|t|BASE TABLE
--> t|t|LOCAL TEMPORARY
--> t|u|LOCAL TEMPORARY
--> t|v|LOCAL TEMPORARY
SELECT pg_my_temp_schema() <> 0, pg_is_other_temp_schema(pg_my_temp_schema());
--> t|f
SELECT 't'::regclass, 'public.t'::regclass, 'pg_temp.t'::regclass::text;
--> t|public.t|t
SELECT current_schemas(false), array_length(current_schemas(true), 1);
--> {public}|3
DROP TABLE t;
--> ERROR 2BP01: cannot drop table t because other objects depend on it
DROP TABLE t CASCADE;
--> NOTICE: drop cascades to 2 other objects
SELECT * FROM t;
--> 1|stays
CREATE TEMP TABLE c ON COMMIT DROP AS SELECT 1 AS a;
SELECT * FROM c;
--> ERROR 42P01: relation "c" does not exist
BEGIN;
CREATE TEMP TABLE c(a int) ON COMMIT DROP;
INSERT INTO c VALUES (1);
SELECT * FROM c;
--> 1
COMMIT;
SELECT * FROM c;
--> ERROR 42P01: relation "c" does not exist
CREATE TEMP TABLE d(a int) ON COMMIT DELETE ROWS;
INSERT INTO d VALUES (1);
SELECT count(*) FROM d;
--> 0
BEGIN;
INSERT INTO d VALUES (1), (2);
SELECT count(*) FROM d;
--> 2
COMMIT;
SELECT count(*) FROM d;
--> 0
CREATE TEMP TABLE e(a int) ON COMMIT PRESERVE ROWS;
CREATE TABLE f(a int) ON COMMIT DROP;
--> ERROR 42P16: ON COMMIT can only be used on temporary tables
BEGIN;
CREATE TEMP TABLE r(a int);
ROLLBACK;
SELECT * FROM r;
--> ERROR 42P01: relation "r" does not exist
CREATE TEMP SEQUENCE s;
SELECT nextval('s'), nextval('pg_temp.s');
--> 1|2
CREATE TEMP VIEW tv AS SELECT 5 AS five;
SELECT * FROM tv;
--> 5
CREATE OR REPLACE TEMP VIEW tv AS SELECT 6 AS five;
SELECT * FROM tv;
--> 6
CREATE FUNCTION pg_temp.f() RETURNS int LANGUAGE sql AS 'SELECT 7';
SELECT pg_temp.f();
--> 7
CREATE TYPE pg_temp.mood AS ENUM ('a');
SELECT 'a'::mood;
--> a
CREATE UNLOGGED TABLE un(a int);
ALTER TABLE un SET LOGGED;
SET search_path = public, pg_temp;
CREATE TEMP TABLE un(a text);
INSERT INTO un VALUES (1);
SELECT count(*) FROM public.un;
--> 1
RESET search_path;
SELECT count(*) FROM un;
--> 0
SELECT count(*) FROM public.un;
--> 1
SELECT * INTO TEMP it FROM t;
SELECT * FROM it;
--> 1|stays
DISCARD TEMP;
SELECT * FROM it;
--> ERROR 42P01: relation "it" does not exist
CREATE TEMP TABLE after_discard(a int);
SELECT count(*) FROM after_discard;
--> 0
DISCARD ALL;
SELECT count(*) FROM after_discard;
--> ERROR 42P01: relation "after_discard" does not exist
CREATE TEMP TABLE pg_temp_99.t(a int);
--> ERROR 3F000: schema "pg_temp_99" does not exist
SELECT * FROM pg_temp_99.t;
--> ERROR 42P01: relation "pg_temp_99.t" does not exist
INSERT INTO pg_temp_99.t VALUES (1);
--> ERROR 42P01: relation "pg_temp_99.t" does not exist
DROP TABLE pg_temp_99.t;
--> ERROR 3F000: schema "pg_temp_99" does not exist
DROP TABLE IF EXISTS pg_temp_99.t;
--> NOTICE: schema "pg_temp_99" does not exist, skipping
DROP TABLE IF EXISTS pg_temp.nothing;
--> NOTICE: table "nothing" does not exist, skipping
CREATE TABLE q(id int);
CREATE TEMP TABLE q(id int, extra int);
ALTER TABLE q ADD COLUMN more int;
ALTER TABLE q RENAME TO q2;
ALTER TABLE q2 SET SCHEMA public;
--> ERROR 0A000: cannot move objects into or out of temporary schemas
ALTER TABLE q SET SCHEMA pg_temp;
--> ERROR 0A000: cannot move objects into or out of temporary schemas
INSERT INTO q2 VALUES (1, 2, 3);
SELECT * FROM q2;
--> 1|2|3
TRUNCATE q2;
CREATE SCHEMA pg_temp;
--> ERROR 42939: unacceptable schema name "pg_temp"
SELECT id, v INTO new_one FROM t WHERE id = 1;
SELECT * FROM new_one;
--> 1|stays
WITH w AS (SELECT 5 AS a) SELECT a INTO TEMP TABLE new_two FROM w UNION ALL SELECT 6;
SELECT * FROM new_two ORDER BY a;
--> 5
--> 6
SELECT (SELECT 1 INTO nope);
--> ERROR 42601: SELECT ... INTO is not allowed here
CREATE TABLE as_one AS SELECT 1 AS a UNION SELECT 2;
CREATE TABLE IF NOT EXISTS as_one AS SELECT 1 AS a;
--> NOTICE: relation "as_one" already exists, skipping
CREATE TEMP TABLE parent(id int PRIMARY KEY) ON COMMIT DELETE ROWS;
CREATE TEMP TABLE child(id int REFERENCES parent);
--> ERROR 0A000: unsupported ON COMMIT and foreign key combination
BEGIN;
INSERT INTO parent VALUES (1);
COMMIT;
DROP TABLE child;
--> ERROR 42P01: table "child" does not exist
INSERT INTO parent VALUES (1);
SELECT count(*) FROM parent;
--> 0
DROP SCHEMA pg_temp CASCADE;
--> ERROR 3F000: schema "pg_temp" does not exist
CREATE FUNCTION uses_temp() RETURNS int LANGUAGE plpgsql AS $$ DECLARE n int; BEGIN CREATE TEMP TABLE IF NOT EXISTS inner_t(a int); INSERT INTO inner_t VALUES (1); SELECT count(*) INTO n FROM inner_t; RETURN n; END $$;
SELECT uses_temp();
--> 1
SELECT uses_temp();
--> NOTICE: relation "inner_t" already exists, skipping
--> 2
DROP TABLE inner_t;
SELECT uses_temp();
--> 1
CREATE VIEW seen AS SELECT * FROM inner_t;
--> NOTICE: view "seen" will be a temporary view
CREATE VIEW lasting AS SELECT * FROM has_key;
SELECT table_name, table_type FROM information_schema.tables WHERE table_name IN ('seen', 'lasting') ORDER BY 1;
--> lasting|VIEW
--> seen|LOCAL TEMPORARY
DISCARD PLANS;
DISCARD SEQUENCES;
CREATE TEMP TABLE like_t(LIKE has_key INCLUDING ALL) ON COMMIT DROP;

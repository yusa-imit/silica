CREATE FUNCTION f(a int, b text) RETURNS text LANGUAGE sql AS 'SELECT a || b';
CREATE PROCEDURE p(a int) LANGUAGE sql AS 'SELECT 1';
ALTER FUNCTION f(int, text) RENAME TO g;
SELECT g(1, 'x');
--> 1x
SELECT f(1, 'x');
--> ERROR 42883: function f(integer, unknown) does not exist
ALTER FUNCTION g RENAME TO f;
ALTER FUNCTION f(int, text) SET search_path = public, pg_temp;
SELECT pg_get_functiondef('f'::regproc);
--> CREATE OR REPLACE FUNCTION public.f(a integer, b text)
-->  RETURNS text
-->  LANGUAGE sql
-->  SET search_path TO 'public', 'pg_temp'
--> AS $function$SELECT a || b$function$
-->
ALTER FUNCTION f(int, text) RESET search_path;
ALTER FUNCTION f(int, text) RESET ALL;
ALTER FUNCTION f(int, text) IMMUTABLE STRICT;
SELECT pg_get_functiondef('f'::regproc);
--> CREATE OR REPLACE FUNCTION public.f(a integer, b text)
-->  RETURNS text
-->  LANGUAGE sql
-->  IMMUTABLE STRICT
--> AS $function$SELECT a || b$function$
-->
ALTER FUNCTION f(int, text) STABLE CALLED ON NULL INPUT;
SELECT pg_get_functiondef('f'::regproc);
--> CREATE OR REPLACE FUNCTION public.f(a integer, b text)
-->  RETURNS text
-->  LANGUAGE sql
-->  STABLE
--> AS $function$SELECT a || b$function$
-->
ALTER FUNCTION f(int, text) VOLATILE RETURNS NULL ON NULL INPUT;
SELECT pg_get_functiondef('f'::regproc);
--> CREATE OR REPLACE FUNCTION public.f(a integer, b text)
-->  RETURNS text
-->  LANGUAGE sql
-->  STRICT
--> AS $function$SELECT a || b$function$
-->
SELECT f(NULL, 'x'), f(1, NULL);
--> NULL|NULL
ALTER FUNCTION f(int, text) OWNER TO CURRENT_USER;
ALTER FUNCTION f(int, text) SECURITY INVOKER;
ALTER FUNCTION f(int) IMMUTABLE;
--> ERROR 42883: function f(integer) does not exist
ALTER FUNCTION nosuch(int) IMMUTABLE;
--> ERROR 42883: function nosuch(integer) does not exist
ALTER FUNCTION nosuch IMMUTABLE;
--> ERROR 42883: could not find a function named "nosuch"
ALTER FUNCTION f(int, text) IMMUTABLE STABLE;
--> ERROR 42601: conflicting or redundant options
ALTER FUNCTION p(int) RENAME TO q;
--> ERROR 42809: p(integer) is not a function
ALTER PROCEDURE p(int) RENAME TO q;
CALL q(1);
ALTER ROUTINE q(int) RENAME TO p;
ALTER ROUTINE f(int, text) IMMUTABLE;
ALTER PROCEDURE p(int) SET search_path = public;
ALTER PROCEDURE p(int) IMMUTABLE;
--> ERROR 42P13: invalid attribute in procedure definition
ALTER PROCEDURE p(int) STRICT;
--> ERROR 42P13: invalid attribute in procedure definition
CREATE SCHEMA app;
ALTER FUNCTION f(int, text) SET SCHEMA app;
SELECT app.f(1, 'x');
--> 1x
SELECT f(1, 'x');
--> ERROR 42883: function f(integer, unknown) does not exist
ALTER FUNCTION app.f SET SCHEMA public;
SELECT f(1, 'x');
--> 1x
ALTER FUNCTION f SET SCHEMA nosuch;
--> ERROR 3F000: schema "nosuch" does not exist
CREATE FUNCTION one(a int) RETURNS text LANGUAGE sql AS 'SELECT a::text';
CREATE FUNCTION other(a int) RETURNS text LANGUAGE sql AS 'SELECT a::text';
ALTER FUNCTION one RENAME TO other;
--> ERROR 42723: function other(integer) already exists in schema "public"
ALTER PROCEDURE one RENAME TO other;
--> ERROR 42883: could not find a procedure named "one"
CREATE TABLE t (a text DEFAULT one(5), CHECK (a <> one(1)));
CREATE VIEW v AS SELECT one(1) AS x;
CREATE FUNCTION trg() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN NEW.a := NEW.a || '!'; RETURN NEW; END $$;
CREATE TRIGGER tt BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION trg();
ALTER FUNCTION one(int) IMMUTABLE;
CREATE INDEX t_a ON t ((one(length(a))));
ALTER FUNCTION trg() RENAME TO trg2;
ALTER FUNCTION one RENAME TO two;
INSERT INTO t DEFAULT VALUES RETURNING *;
--> 5!
SELECT * FROM v;
--> 1
SELECT pg_get_viewdef('v');
-->  SELECT two(1) AS x;
SELECT pg_get_indexdef('t_a'::regclass);
--> CREATE INDEX t_a ON public.t USING btree (two(length(a)))
SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 't'::regclass AND contype = 'c';
--> CHECK ((a <> two(1)))
DROP TRIGGER tt ON t;
INSERT INTO t DEFAULT VALUES RETURNING *;
--> 5
INSERT INTO t VALUES ('1');
--> ERROR 23514: new row for relation "t" violates check constraint "t_a_check"
COMMENT ON FUNCTION two IS 'the second';
ALTER FUNCTION two RENAME TO three;
SELECT obj_description('three'::regproc);
--> the second
CREATE FUNCTION caller() RETURNS text LANGUAGE sql AS 'SELECT three(1)';
SELECT caller();
--> 1
ALTER FUNCTION three RENAME TO four;
BEGIN;
ALTER FUNCTION four RENAME TO five;
ROLLBACK;
SELECT four(4);
--> 4
CREATE TABLE u (id int, x text);
INSERT INTO u VALUES (1, 'a');
CREATE FUNCTION add_one(a int) RETURNS int LANGUAGE sql AS 'SELECT a + 1';
CREATE FUNCTION all_u() RETURNS SETOF u LANGUAGE sql AS 'SELECT * FROM u';
CREATE FUNCTION upto(n int) RETURNS SETOF int LANGUAGE sql AS 'SELECT generate_series(1, n)';
CREATE VIEW v1 AS SELECT add_one(1), add_one(2) + 1 AS y, abs(add_one(3)), CASE WHEN true THEN 1 ELSE add_one(5) END;
--> ERROR 42701: column "add_one" specified more than once
CREATE VIEW v2 AS SELECT * FROM all_u();
CREATE VIEW v3 AS SELECT all_u.x FROM all_u();
CREATE VIEW v4 AS SELECT * FROM upto(2);
CREATE VIEW v5 AS SELECT upto FROM upto(2);
CREATE VIEW v6 AS SELECT * FROM (SELECT add_one(1) FROM u) q;
CREATE VIEW v7 AS SELECT * FROM all_u() a, upto(2) WITH ORDINALITY;
CREATE VIEW v8 AS SELECT (SELECT add_one(1)), array(SELECT upto FROM upto(2)), upto(3);
ALTER FUNCTION add_one RENAME TO "Add One";
ALTER FUNCTION all_u RENAME TO every_u;
ALTER FUNCTION upto RENAME TO numbers;
SELECT * FROM v1;
--> ERROR 42P01: relation "v1" does not exist
SELECT * FROM v2;
--> 1|a
SELECT * FROM v3;
--> a
SELECT * FROM v4;
--> 1
--> 2
SELECT * FROM v5;
--> 1
--> 2
SELECT * FROM v6;
--> 2
SELECT * FROM v7;
--> 1|a|1|1
--> 1|a|2|2
SELECT * FROM v8;
--> 2|{1,2}|1
--> 2|{1,2}|2
--> 2|{1,2}|3
ALTER FUNCTION "Add One" SET SCHEMA app;
ALTER FUNCTION every_u SET SCHEMA app;
ALTER FUNCTION numbers SET SCHEMA app;
SELECT * FROM v1;
--> ERROR 42P01: relation "v1" does not exist
SELECT * FROM v3;
--> a
SELECT * FROM v5;
--> 1
--> 2
SELECT * FROM v7;
--> 1|a|1|1
--> 1|a|2|2
SELECT * FROM v8;
--> 2|{1,2}|1
--> 2|{1,2}|2
--> 2|{1,2}|3

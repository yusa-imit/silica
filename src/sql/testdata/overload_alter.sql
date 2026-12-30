CREATE FUNCTION four(date) RETURNS text LANGUAGE sql AS $$ SELECT 'date' $$;
CREATE OR REPLACE FUNCTION four(d date) RETURNS text LANGUAGE sql AS $$ SELECT 'date 2 ' || $1 $$;
CREATE OR REPLACE FUNCTION four(e date) RETURNS text LANGUAGE sql AS $$ SELECT 'date 3 ' || $1 $$;
--> ERROR 42P13: cannot change name of input parameter "d"
CREATE OR REPLACE FUNCTION four(date) RETURNS integer LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42P13: cannot change return type of existing function
SELECT four('2024-01-01'::date), four(d => '2024-01-02'::date);
--> date 2 2024-01-01|date 2 2024-01-02
ALTER FUNCTION four STABLE;
ALTER FUNCTION four(date) STABLE;
SELECT provolatile, pg_get_function_arguments(oid) FROM pg_proc WHERE proname = 'four' ORDER BY 2;
--> s|d date
CREATE SCHEMA app;
ALTER FUNCTION four(date) SET SCHEMA app;
SELECT app.four('2024-01-01'), four('2024-01-01'::date);
--> ERROR 42883: function four(date) does not exist
CREATE FUNCTION app.four(text) RETURNS text LANGUAGE sql AS $$ SELECT 'app text' $$;
SELECT app.four('x'), app.four('2024-01-01'::date);
--> app text|date 2 2024-01-01
ALTER FUNCTION app.four(text) RENAME TO five;
SELECT app.five('x'), app.four('2024-01-01'::date);
--> app text|date 2 2024-01-01
ALTER FUNCTION app.five(text) SET SCHEMA public;
ALTER FUNCTION five(text) RENAME TO four;
SELECT four('x'::text), four(now());
--> ERROR 42883: function four(timestamp with time zone) does not exist
DROP SCHEMA app CASCADE;
--> NOTICE: drop cascades to function app.four(date)
CREATE FUNCTION tt() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN NEW.y := 100; RETURN NEW; END $$;
CREATE FUNCTION tt(integer) RETURNS text LANGUAGE sql AS $$ SELECT 'x' $$;
CREATE TRIGGER a BEFORE INSERT ON dt FOR EACH ROW EXECUTE FUNCTION tt();
--> ERROR 42P01: relation "dt" does not exist
ALTER FUNCTION tt() RENAME TO tt2;
INSERT INTO dt VALUES (5, 5) RETURNING *;
--> ERROR 42P01: relation "dt" does not exist
SELECT pg_get_triggerdef(oid) FROM pg_trigger WHERE tgname = 'a';
DROP FUNCTION tt;
DROP FUNCTION tt2;
DROP FUNCTION tt2 CASCADE;
--> ERROR 42883: could not find a function named "tt2"
INSERT INTO dt VALUES (6, 6) RETURNING *;
--> ERROR 42P01: relation "dt" does not exist
CREATE FUNCTION a1(integer) RETURNS integer LANGUAGE sql AS $$ SELECT $1 $$;
CREATE FUNCTION b1(x integer DEFAULT a1(5)) RETURNS integer LANGUAGE sql AS $$ SELECT $1 $$;
DROP FUNCTION a1;
--> ERROR 2BP01: cannot drop function a1(integer) because other objects depend on it
DROP FUNCTION a1, b1;
SELECT b1();
--> ERROR 42883: function b1() does not exist

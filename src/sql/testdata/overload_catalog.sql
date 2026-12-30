CREATE FUNCTION f(integer) RETURNS integer LANGUAGE sql IMMUTABLE AS $$ SELECT 1 $$;
CREATE FUNCTION f(text) RETURNS integer LANGUAGE sql IMMUTABLE AS $$ SELECT 2 $$;
CREATE FUNCTION f(boolean) RETURNS integer LANGUAGE sql IMMUTABLE AS $$ SELECT 2 $$;
CREATE FUNCTION tr(integer) RETURNS integer LANGUAGE sql IMMUTABLE AS $$ SELECT 1 $$;
CREATE FUNCTION tr() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RETURN NEW; END $$;
CREATE TABLE t (i integer DEFAULT f('x'::text), s text CHECK (f(s) = 2));
CREATE INDEX ti ON t (f(i));
CREATE VIEW v AS SELECT f(i) AS a FROM t WHERE f(true) = 2;
CREATE TRIGGER trg BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION tr();
SELECT classid::regclass::text, refobjid::regprocedure::text FROM pg_depend WHERE refclassid = 'pg_proc'::regclass AND refobjid >= 16384 ORDER BY 1, 2;
--> pg_attrdef|f(text)
--> pg_class|f(integer)
--> pg_constraint|f(text)
--> pg_rewrite|f(boolean)
--> pg_rewrite|f(integer)
--> pg_trigger|tr()
SELECT tgname, tgfoid::regprocedure FROM pg_trigger;
--> trg|tr()
CREATE SCHEMA app;
CREATE FUNCTION app.g(integer) RETURNS integer LANGUAGE sql AS $$ SELECT 1 $$;
CREATE FUNCTION app.g(text, d date) RETURNS integer LANGUAGE sql AS $$ SELECT 1 $$;
CREATE PROCEDURE app.h(text, INOUT x integer) LANGUAGE sql AS $$ SELECT 1 $$;
DROP SCHEMA app;
--> ERROR 2BP01: cannot drop schema app because other objects depend on it
DROP SCHEMA app CASCADE;
--> NOTICE: drop cascades to 3 other objects

CREATE FUNCTION f(integer) RETURNS text LANGUAGE sql AS $$ SELECT 'int' $$;
CREATE FUNCTION f(integer, integer DEFAULT 0) RETURNS text LANGUAGE sql AS $$ SELECT 'int, int' $$;
SELECT f(1);
--> ERROR 42725: function f(integer) is not unique
SELECT f('1');
--> ERROR 42725: function f(unknown) is not unique
SELECT f(1::smallint);
--> ERROR 42725: function f(smallint) is not unique
SELECT f(1, 2);
--> int, int
CREATE FUNCTION f(text) RETURNS text LANGUAGE sql AS $$ SELECT 'text' $$;
SELECT f('1');
--> text
SELECT f(NULL);
--> text
SELECT f('a'::varchar);
--> text
SELECT f(1.5);
--> ERROR 42883: function f(numeric) does not exist
CREATE FUNCTION f(numeric) RETURNS text LANGUAGE sql AS $$ SELECT 'numeric' $$;
SELECT f(1.5), f(1::bigint), f(1::smallint);
--> ERROR 42725: function f(smallint) is not unique
DROP FUNCTION f;
--> ERROR 42725: function name "f" is not unique
COMMENT ON FUNCTION f IS 'x';
--> ERROR 42725: function name "f" is not unique
DROP FUNCTION f(date);
--> ERROR 42883: function f(date) does not exist
DROP FUNCTION IF EXISTS f(date);
--> NOTICE: function f(date) does not exist, skipping
ALTER FUNCTION f RENAME TO g;
--> ERROR 42725: function name "f" is not unique
ALTER FUNCTION f(text) RENAME TO g;
SELECT g('x'), 'f(text)'::regprocedure;
--> ERROR 42883: function "f(text)" does not exist
SELECT 'f'::regproc;
--> ERROR 42725: more than one function named "f"
SELECT 'g'::regproc, 'g(text)'::regprocedure;
--> g|g(text)
ALTER FUNCTION g(text) RENAME TO f;
CREATE OR REPLACE FUNCTION f(text) RETURNS text LANGUAGE sql AS $$ SELECT 'text 2' $$;
CREATE FUNCTION f(text) RETURNS text LANGUAGE sql AS $$ SELECT 'text 3' $$;
--> ERROR 42723: function "f" already exists with same argument types
CREATE OR REPLACE FUNCTION f(text) RETURNS integer LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42P13: cannot change return type of existing function
SELECT f('x');
--> text 2
CREATE PROCEDURE f(date) LANGUAGE sql AS $$ SELECT 1 $$;
CALL f('2024-01-01');
--> ERROR 42809: f(unknown) is not a procedure
CALL f(DATE '2024-01-01');
SELECT f(DATE '2024-01-01');
--> ERROR 42809: f(date) is a procedure
DROP PROCEDURE f;
SELECT proname, pg_get_function_identity_arguments(oid) FROM pg_proc WHERE proname = 'f' ORDER BY 2;
--> f|integer
--> f|integer, integer
--> f|numeric
--> f|text
DROP FUNCTION f(integer), f(text);
DROP FUNCTION f(numeric), f(date);
--> ERROR 42883: function f(date) does not exist
SELECT proname, pg_get_function_identity_arguments(oid) FROM pg_proc WHERE proname = 'f' ORDER BY 2;
--> f|integer, integer
--> f|numeric
DROP FUNCTION f;
--> ERROR 42725: function name "f" is not unique
CREATE TABLE t (id INTEGER, name TEXT);
INSERT INTO t VALUES (1, 'a');
CREATE FUNCTION look(t) RETURNS text LANGUAGE sql AS $$ SELECT 'row' $$;
CREATE FUNCTION look(text) RETURNS text LANGUAGE sql AS $$ SELECT 'text' $$;
CREATE FUNCTION look(integer[]) RETURNS text LANGUAGE sql AS $$ SELECT 'integers' $$;
SELECT look(t), look(t.name), look(ARRAY[1, 2]), look('x'), t.look FROM t;
--> row|text|integers|text|row
SELECT look('{1,2}');
--> text
GRANT EXECUTE ON FUNCTION look TO PUBLIC;
--> ERROR 42725: function name "look" is not unique
GRANT EXECUTE ON FUNCTION look(text) TO PUBLIC;
CREATE VIEW v AS SELECT look(id::text) AS s FROM t;
DROP FUNCTION look(integer[]);
DROP FUNCTION look(text);
--> ERROR 2BP01: cannot drop function look(text) because other objects depend on it
DROP FUNCTION look(text) CASCADE;
--> NOTICE: drop cascades to view v
CREATE FUNCTION tr() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN NEW.name := 'tr'; RETURN NEW; END $$;
CREATE FUNCTION tr(integer) RETURNS text LANGUAGE sql AS $$ SELECT 'x' $$;
CREATE TRIGGER a BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION tr();
INSERT INTO t VALUES (2, 'b') RETURNING *;
--> 2|tr
DROP FUNCTION tr();
--> ERROR 2BP01: cannot drop function tr() because other objects depend on it
SELECT tr(1);
--> x
SELECT f(1);
--> int, int
DROP TABLE t CASCADE;
--> NOTICE: drop cascades to function look(t)
DROP FUNCTION tr(integer);

CREATE ROLE app;
CREATE FUNCTION f(integer) RETURNS text LANGUAGE sql AS $$ SELECT 'int' $$;
CREATE FUNCTION f(text) RETURNS text LANGUAGE sql AS $$ SELECT 'text' $$;
CREATE FUNCTION f() RETURNS text LANGUAGE sql AS $$ SELECT 'none' $$;
CREATE PROCEDURE p(integer) LANGUAGE sql AS $$ SELECT 1 $$;
CREATE PROCEDURE p(text) LANGUAGE sql AS $$ SELECT 1 $$;
REVOKE EXECUTE ON FUNCTION f(integer) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION f(text), f() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION f(text) TO app;
REVOKE EXECUTE ON FUNCTION f FROM app;
--> ERROR 42725: function name "f" is not unique
REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA public FROM app;
GRANT EXECUTE ON FUNCTION f(text) TO app;
GRANT EXECUTE ON PROCEDURE p(text) TO app;
SELECT has_function_privilege('app', 'f(integer)', 'execute'), has_function_privilege('app', 'f(text)', 'execute'), has_function_privilege('app', 'f()', 'execute');
--> f|t|f
SELECT oid::regprocedure::text, has_function_privilege('app', oid, 'execute') FROM pg_proc WHERE proname IN ('f', 'p') ORDER BY 1;
--> f()|f
--> f(integer)|f
--> f(text)|t
--> p(integer)|t
--> p(text)|t
SET ROLE app;
SELECT f('x');
--> text
SELECT f(1);
--> ERROR 42501: permission denied for function f
SELECT f();
--> ERROR 42501: permission denied for function f
CALL p('x'::text);
DROP FUNCTION f(text);
--> ERROR 42501: must be owner of function f
ALTER FUNCTION f(integer) RENAME TO z;
--> ERROR 42501: must be owner of function f
CREATE OR REPLACE FUNCTION f(text) RETURNS text LANGUAGE sql AS $$ SELECT 'mine' $$;
--> ERROR 42501: permission denied for schema public
COMMENT ON FUNCTION f(text) IS 'mine';
--> ERROR 42501: must be owner of function f
RESET ROLE;
ALTER FUNCTION f(text) OWNER TO app;
ALTER FUNCTION f OWNER TO app;
--> ERROR 42725: function name "f" is not unique
SET ROLE app;
COMMENT ON FUNCTION f(text) IS 'mine';
COMMENT ON FUNCTION f(integer) IS 'mine';
--> ERROR 42501: must be owner of function f
CREATE OR REPLACE FUNCTION f(text) RETURNS text LANGUAGE sql AS $$ SELECT 'mine' $$;
--> ERROR 42501: permission denied for schema public
SELECT f('x');
--> text
RESET ROLE;
SELECT oid::regprocedure::text, pg_get_userbyid(proowner) = 'app', obj_description(oid) FROM pg_proc WHERE proname = 'f' ORDER BY 1;
--> f()|f|NULL
--> f(integer)|f|NULL
--> f(text)|t|mine
DROP ROLE app;
--> ERROR 2BP01: role "app" cannot be dropped because some objects depend on it
DROP OWNED BY app;
SELECT oid::regprocedure::text FROM pg_proc WHERE proname IN ('f', 'p') ORDER BY 1;
--> f()
--> f(integer)
--> p(integer)
--> p(text)
DROP ROLE app;
COMMENT ON FUNCTION f(integer) IS 'one';
COMMENT ON FUNCTION f() IS 'none';
COMMENT ON FUNCTION f IS 'none';
--> ERROR 42725: function name "f" is not unique
COMMENT ON PROCEDURE p(integer) IS 'proc';
DROP FUNCTION f(integer);
SELECT oid::regprocedure::text, obj_description(oid) FROM pg_proc WHERE proname IN ('f', 'p') ORDER BY 1;
--> f()|none
--> p(integer)|proc
--> p(text)|NULL
CREATE FUNCTION f(integer) RETURNS text LANGUAGE sql AS $$ SELECT 'int' $$;
SELECT oid::regprocedure::text, obj_description(oid) FROM pg_proc WHERE proname IN ('f', 'p') ORDER BY 1;
--> f()|none
--> f(integer)|NULL
--> p(integer)|proc
--> p(text)|NULL
DROP ROUTINE f(integer), p(integer);
DROP PROCEDURE f();
--> ERROR 42809: f() is not a procedure
DROP FUNCTION p(text);
--> ERROR 42809: p(text) is not a function
DROP PROCEDURE p, f;
--> ERROR 42883: could not find a procedure named "f"
SELECT routine_name, count(*) FROM information_schema.routines WHERE routine_schema = 'public' GROUP BY 1 ORDER BY 1;
--> f|1
--> p|1

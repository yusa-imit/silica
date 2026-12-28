-- CREATE PROCEDURE and CALL: what stands in them, and where the values of OUT parameters go.
CREATE TABLE t (id int primary key, name text);
CREATE PROCEDURE add_t(i int, n text DEFAULT 'none') LANGUAGE sql AS $$ INSERT INTO t VALUES (i, n) $$;
CALL add_t(1, 'one');
CALL add_t(2);
CALL add_t(n => 'three', i => 3);
CREATE FUNCTION fun(a int) RETURNS int LANGUAGE sql AS $$ SELECT a $$;
CREATE PROCEDURE fun(a int) LANGUAGE sql AS $$ SELECT a $$;
--> ERROR 42723: function "fun" already exists with same argument types
CREATE OR REPLACE PROCEDURE fun(a int) LANGUAGE sql AS $$ SELECT a $$;
--> ERROR 42809: cannot change routine kind
CREATE OR REPLACE FUNCTION add_t(i int, n text) RETURNS int LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42809: cannot change routine kind
SELECT * FROM t ORDER BY id;
--> 1|one
--> 2|none
--> 3|three
CREATE PROCEDURE p1(INOUT a int, INOUT b text) LANGUAGE plpgsql AS $$ BEGIN a := a + 1; b := b || '!'; END $$;
CALL p1(1, 'x');
--> 2|x!
CREATE PROCEDURE p2(a int, OUT b int) LANGUAGE plpgsql AS $$ BEGIN b := a * 2; END $$;
CALL p2(4, NULL);
--> 8
CREATE PROCEDURE p6(x int) LANGUAGE plpgsql AS $$ DECLARE a int := 5; b text := 'q'; BEGIN CALL p1(a, b); RAISE NOTICE '% %', a, b; CALL p2(a, x); RAISE NOTICE '%', x; END $$;
CALL p6(1);
--> NOTICE: 6 q!
--> NOTICE: 12
CREATE PROCEDURE p8() LANGUAGE plpgsql AS $$ BEGIN CALL p1(1, 'x'); END $$;
CALL p8();
--> ERROR 42601: procedure parameter "a" is an output parameter but corresponding argument is not writable
CREATE PROCEDURE p12() LANGUAGE plpgsql AS $$ BEGIN RETURN 1; END $$;
--> ERROR 42601: RETURN cannot have a parameter in a procedure
CREATE PROCEDURE p12() LANGUAGE plpgsql AS $$ BEGIN RETURN; END $$;
CALL p12();
CREATE PROCEDURE p13() LANGUAGE plpgsql STRICT AS $$ BEGIN RETURN; END $$;
--> ERROR 42P13: invalid attribute in procedure definition
CREATE PROCEDURE p13() LANGUAGE plpgsql IMMUTABLE AS $$ BEGIN RETURN; END $$;
--> ERROR 42P13: invalid attribute in procedure definition
CREATE PROCEDURE p14() LANGUAGE sql AS $$ $$;
CALL p14();
CREATE PROCEDURE p15(a int, OUT b int, OUT c text) LANGUAGE sql AS $$ SELECT a + 1, 'c' || a $$;
CALL p15(1, NULL, NULL);
--> 2|c1
CREATE PROCEDURE p16(VARIADIC a int[]) LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE '%', a; END $$;
CALL p16(1, 2, 3);
--> NOTICE: {1,2,3}
CALL p16(VARIADIC ARRAY[4]);
--> NOTICE: {4}
CREATE PROCEDURE a5(INOUT total int, step int DEFAULT 1) LANGUAGE plpgsql AS $$ BEGIN total := total + step; END $$;
CALL a5(5);
--> 6
CALL a5(5, 10);
--> 15
CALL a5(step => 3, total => 1);
--> 4
CALL a5(NULL);
--> NULL
CREATE PROCEDURE a6() LANGUAGE plpgsql AS $$ DECLARE n int := 1; r record; l int[] := '{1,2}'; BEGIN CALL a5(n, 2); RAISE NOTICE 'n %', n; SELECT 7 AS k, 'v' AS w INTO r; CALL a5(r.k); RAISE NOTICE 'r %', r; CALL a5(step => 100, total => n); RAISE NOTICE 'n %', n; CALL a5(l[1]); END $$;
CALL a6();
--> NOTICE: n 3
--> NOTICE: r (8,v)
--> NOTICE: n 103
--> ERROR 42601: procedure parameter "total" is an output parameter but corresponding argument is not writable
CREATE PROCEDURE a7() LANGUAGE plpgsql AS $$ DECLARE c CONSTANT int := 1; BEGIN CALL a5(c); END $$;
CALL a7();
--> ERROR 22005: variable "c" is declared CONSTANT
CREATE PROCEDURE a8() LANGUAGE plpgsql AS $$ BEGIN CALL a5(1 + 1); END $$;
CALL a8();
--> ERROR 42601: procedure parameter "total" is an output parameter but corresponding argument is not writable
CREATE PROCEDURE b8() LANGUAGE plpgsql AS $$ DECLARE x int; BEGIN EXECUTE 'CALL a5(41)' INTO x; RAISE NOTICE '%', x; END $$;
CALL b8();
--> NOTICE: 42
CREATE PROCEDURE nocommit(INOUT a int, INOUT b text DEFAULT 'b') LANGUAGE plpgsql AS $$ BEGIN a := a * 2; b := b || a; END $$;
CREATE PROCEDURE b9() LANGUAGE plpgsql AS $$ DECLARE x int; y text; BEGIN EXECUTE 'CALL nocommit(41)' INTO x, y; RAISE NOTICE '% %', x, y; EXECUTE 'CALL nocommit(41)'; END $$;
CALL b9();
--> NOTICE: 82 b82
CREATE FUNCTION sq() RETURNS void LANGUAGE sql AS $$ CALL nocommit(1) $$;
--> ERROR 0A000: calling procedures with output arguments is not supported in SQL functions
CREATE PROCEDURE plain(i int) LANGUAGE sql AS $$ INSERT INTO t VALUES (i, 'plain'); UPDATE t SET name = upper(name) WHERE id = i $$;
CREATE FUNCTION sq2(k int) RETURNS bigint LANGUAGE sql AS $$ CALL plain(k); SELECT count(*) FROM t WHERE id = k $$;
SELECT sq2(300);
--> 1
SELECT * FROM t WHERE id = 300;
--> 300|PLAIN
CREATE PROCEDURE sp1(INOUT a int) LANGUAGE sql AS $$ SELECT a + 1 $$;
CALL sp1(1);
--> 2
CREATE PROCEDURE sp2(INOUT a int) LANGUAGE sql AS $$ SELECT a + 1 WHERE false $$;
CREATE PROCEDURE sp3(INOUT a int) LANGUAGE sql AS $$ SELECT 1, 2 $$;
--> ERROR 42P13: return type mismatch in function declared to return record
CREATE PROCEDURE df(a int DEFAULT 1, OUT b int) LANGUAGE sql AS $$ SELECT a $$;
--> ERROR 42P13: procedure OUT parameters cannot appear after one with a default value
CREATE PROCEDURE vr(VARIADIC a int[], OUT b int) LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42P13: VARIADIC parameter must be the last parameter
CREATE PROCEDURE vr(OUT b int, VARIADIC a int[]) LANGUAGE sql AS $$ SELECT cardinality(a) $$;
CALL vr(NULL, 1, 2, 3);
--> 3
CALL vr(NULL, VARIADIC ARRAY[1,2]);
--> 2
CREATE PROCEDURE dg() LANGUAGE plpgsql AS $$ DECLARE n int; BEGIN UPDATE t SET name = name; CALL plain(301); GET DIAGNOSTICS n = ROW_COUNT; RAISE NOTICE '%', n; RAISE NOTICE '%', FOUND; END $$;
CALL dg();
--> NOTICE: 4
--> NOTICE: t
CREATE OR REPLACE PROCEDURE sp1(INOUT z int) LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42P13: cannot change return type of existing function
CREATE OR REPLACE PROCEDURE sp1(INOUT a int) LANGUAGE sql AS $$ SELECT a + 2 $$;
CALL sp1(1);
--> 3
CREATE OR REPLACE PROCEDURE sp1(a int) LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42P13: cannot change whether a procedure has output parameters
call plain(303);
CALL "plain"(304);
CALL public.plain(305);
SELECT proname, prokind, prorettype::regtype, pronargs, proargmodes FROM pg_proc WHERE proname IN ('p1','p2','fun','p15','add_t') ORDER BY 1;
--> add_t|p|void|2|NULL
--> fun|f|integer|1|NULL
--> p1|p|record|2|{b,b}
--> p15|p|record|1|{i,o,o}
--> p2|p|record|1|{i,o}
SELECT pg_get_functiondef('sp1'::regproc);
--> CREATE OR REPLACE PROCEDURE public.sp1(INOUT a integer)
-->  LANGUAGE sql
--> AS $procedure$ SELECT a + 2 $procedure$
-->
SELECT routine_name, routine_type, data_type FROM information_schema.routines WHERE routine_name IN ('sp1', 'fun', 'plain') ORDER BY 1;
--> fun|FUNCTION|integer
--> plain|PROCEDURE|NULL
--> sp1|PROCEDURE|NULL
SELECT pg_get_function_identity_arguments('p15'::regproc), pg_get_function_arguments('vr'::regproc), pg_get_function_result('p15'::regproc);
--> IN a integer, OUT b integer, OUT c text|OUT b integer, VARIADIC a integer[]|NULL
DROP FUNCTION p1;
--> ERROR 42883: could not find a function named "p1"
DROP PROCEDURE fun;
--> ERROR 42883: could not find a procedure named "fun"
DROP PROCEDURE p1(int, text);
DROP PROCEDURE p2(int, int);
DROP PROCEDURE p2;
--> ERROR 42883: could not find a procedure named "p2"
DROP PROCEDURE IF EXISTS p2;
--> NOTICE: procedure p2() does not exist, skipping
DROP ROUTINE p15;
DROP ROUTINE fun(int);
DROP ROUTINE fun;
--> ERROR 42883: could not find a function named "fun"

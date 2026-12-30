CREATE TABLE int8_tbl (q1 bigint, q2 bigint);
CREATE PROCEDURE ptest4a(INOUT a int, INOUT b int) LANGUAGE SQL AS $$ SELECT 1, 2; $$;
CALL ptest4a(NULL, NULL);
--> 1|2
CREATE PROCEDURE ptest4b(INOUT b int, INOUT a int) LANGUAGE SQL AS $$ CALL ptest4a(a, b); $$;
--> ERROR 0A000: calling procedures with output arguments is not supported in SQL functions
DROP PROCEDURE ptest4a;
CREATE OR REPLACE PROCEDURE ptest4a(OUT a int, OUT b int) LANGUAGE SQL AS $$ SELECT 1, 2; $$;
CALL ptest4a(NULL, NULL);
--> 1|2
CREATE PROCEDURE ptest4c(INOUT comp int8_tbl) LANGUAGE SQL AS $$ SELECT ROW(1, 2); $$;
CALL ptest4c(NULL);
--> (1,2)
CREATE PROCEDURE ptest4d(INOUT comp int8_tbl) LANGUAGE SQL AS $$ SELECT ROW(1, 2)::int8_tbl; $$;
CALL ptest4d(NULL);
--> (1,2)
CREATE PROCEDURE ptest4e(INOUT comp int8_tbl) LANGUAGE SQL AS $$ SELECT 1::bigint, 2::bigint; $$;
--> ERROR 42P13: return type mismatch in function declared to return record
CALL ptest4e(NULL);
--> ERROR 42883: procedure ptest4e(unknown) does not exist
CREATE FUNCTION f4c(INOUT comp int8_tbl) LANGUAGE SQL AS $$ SELECT ROW(1, 2); $$;
CREATE FUNCTION f4d(INOUT comp int8_tbl) LANGUAGE SQL AS $$ SELECT ROW(1, 2)::int8_tbl; $$;
CREATE FUNCTION f4e(INOUT comp int8_tbl) LANGUAGE SQL AS $$ SELECT 1::bigint, 2::bigint; $$;
SELECT f4d(NULL), f4e(NULL);
--> (1,2)|(1,2)
SELECT * FROM f4d(NULL);
--> 1|2
CREATE PROCEDURE p5(INOUT comp int8_tbl) LANGUAGE plpgsql AS $$ BEGIN comp := ROW(1, 2); END $$;
CALL p5(NULL);
--> (1,2)
CREATE PROCEDURE p6(INOUT comp int8_tbl, INOUT n int) LANGUAGE SQL AS $$ SELECT ROW(1, 2)::int8_tbl, 5; $$;
CALL p6(NULL, 1);
--> (1,2)|5
CREATE PROCEDURE p8(INOUT a int) LANGUAGE plpgsql AS $$ BEGIN a := a + 1; RETURN; END $$;
CALL p8(4);
--> 5
CREATE PROCEDURE p9(INOUT a int) LANGUAGE SQL AS $$ SELECT NULL::int $$;
CALL p9(4);
--> NULL
CREATE PROCEDURE p10(INOUT comp int8_tbl) LANGUAGE plpgsql AS $$ BEGIN comp.q1 := comp.q2 + 1; END $$;
CALL p10(ROW(3, 4));
--> (5,4)
CALL p10(NULL);
--> (,)
DO $$ DECLARE c int8_tbl; r record; BEGIN c := ROW(5, 6); CALL p10(c); RAISE NOTICE '% %', c, c.q1; CALL ptest4d(c); RAISE NOTICE '%', c; END $$;
--> NOTICE: (7,6) 7
--> NOTICE: (1,2)
CREATE PROCEDURE p11(INOUT a int) LANGUAGE SQL AS $$ INSERT INTO int8_tbl VALUES (a, 1) RETURNING q1::int $$;
CALL p11(4);
--> 4
CREATE TYPE pt AS (a int, b text);
CREATE FUNCTION f1(INOUT comp int8_tbl) LANGUAGE SQL AS $$ SELECT ROW(1, 2); $$;
CREATE FUNCTION f2(INOUT comp int8_tbl) LANGUAGE SQL AS $$ SELECT ROW(1, 2)::int8_tbl; $$;
CREATE FUNCTION f3(INOUT comp int8_tbl) LANGUAGE SQL AS $$ SELECT 1::bigint, 2::bigint; $$;
CREATE FUNCTION f4(OUT comp pt) LANGUAGE plpgsql AS $$ BEGIN comp := ROW(1, 'x'); END $$;
CREATE FUNCTION f5(n int, OUT comp pt) LANGUAGE plpgsql AS $$ BEGIN comp.a := n; END $$;
CREATE FUNCTION f6(n int, OUT comp pt) LANGUAGE plpgsql AS $$ BEGIN END $$;
CREATE FUNCTION f7(n int, OUT comp pt) RETURNS SETOF pt LANGUAGE plpgsql AS $$ BEGIN comp.a := n; RETURN NEXT; comp.b := 'z'; RETURN NEXT; END $$;
SELECT f1(NULL), f2(NULL), f3(NULL), f4(), f5(3), f6(1);
--> (1,2)|(1,2)|(1,2)|(1,x)|(3,)|NULL
SELECT * FROM f2(NULL);
--> 1|2
SELECT * FROM f3(NULL);
--> 1|2
SELECT * FROM f4();
--> 1|x
SELECT * FROM f5(7);
--> 7|NULL
SELECT * FROM f6(7);
--> NULL|NULL
SELECT * FROM f7(7);
--> 7|NULL
--> 7|z
SELECT f7(1);
--> (1,)
--> (1,z)
SELECT (f4()).b, (f2(NULL)).q2;
--> x|2
SELECT x FROM f4() x;
--> (1,x)
SELECT x.a, x FROM f7(2) x WHERE x.b IS NULL;
--> 2|(2,)
SELECT proname, pg_get_function_result(oid), prorettype::regtype, proretset FROM pg_proc WHERE proname IN ('f1','f2','f3','f4','f5','f6','f7') ORDER BY 1;
--> f1|int8_tbl|int8_tbl|f
--> f2|int8_tbl|int8_tbl|f
--> f3|int8_tbl|int8_tbl|f
--> f4|pt|pt|f
--> f5|pt|pt|f
--> f6|pt|pt|f
--> f7|SETOF pt|pt|t
SELECT f1(ROW(4, 5)), f2(ROW(4, 5)::int8_tbl);
--> (1,2)|(1,2)
CREATE FUNCTION f8(INOUT comp int8_tbl[]) LANGUAGE SQL AS $$ SELECT comp || ROW(8, 9)::int8_tbl; $$;
SELECT f8(ARRAY[ROW(1, 2)::int8_tbl]);
--> {"(1,2)","(8,9)"}
CREATE TYPE cty AS (a int, b text);
DO $$ DECLARE r record; BEGIN FOR r IN SELECT ROW(1, 'x')::cty LOOP RAISE NOTICE 'r: %', r; END LOOP; END; $$;
--> NOTICE: r: ("(1,x)")
DO $$ DECLARE r record; BEGIN SELECT ROW(1, 'x')::cty INTO r; RAISE NOTICE 'r: %', r; END; $$;
--> NOTICE: r: ("(1,x)")
DO $$ DECLARE r record; BEGIN EXECUTE $q$SELECT ROW(1, 'x')::cty$q$ INTO r; RAISE NOTICE 'r: %', r; END; $$;
--> NOTICE: r: ("(1,x)")
DO $$ DECLARE r record; BEGIN FOR r IN EXECUTE $q$SELECT ROW(1, 'x')::cty$q$ LOOP RAISE NOTICE 'r: %', r; END LOOP; END; $$;
--> NOTICE: r: ("(1,x)")

-- The path of a function, and functions that set it.
CREATE SCHEMA app;
CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT);
CREATE TABLE app.t (id INTEGER PRIMARY KEY, v TEXT);
INSERT INTO t VALUES (1, 'public');
INSERT INTO app.t VALUES (1, 'app'), (2, 'more');
CREATE FUNCTION d() RETURNS TEXT LANGUAGE plpgsql SET search_path = app AS 'BEGIN RETURN current_schema() || (SELECT count(*) FROM t); END';
CREATE FUNCTION d2() RETURNS TEXT LANGUAGE plpgsql SET search_path = app AS 'BEGIN RETURN current_schema(); END';
CREATE FUNCTION d3() RETURNS TEXT LANGUAGE plpgsql SET search_path = app AS 'DECLARE n INT; BEGIN SELECT count(*) INTO n FROM t; RETURN n; END';
SELECT d(), d2(), d3();
--> app2|app|2
CREATE FUNCTION b() RETURNS INT LANGUAGE sql AS 'SELECT 1';
CREATE FUNCTION app.b() RETURNS INT LANGUAGE sql AS 'SELECT 100';
CREATE FUNCTION d4() RETURNS TEXT LANGUAGE plpgsql SET search_path = app AS 'BEGIN RETURN b(); END';
CREATE FUNCTION d5() RETURNS TEXT LANGUAGE plpgsql SET search_path = app AS 'BEGIN RETURN (SELECT count(*) FROM t) + b(); END';
SELECT d4(), d5(), d5();
--> 100|102|102
CREATE FUNCTION cnt() RETURNS BIGINT LANGUAGE plpgsql AS 'BEGIN RETURN (SELECT count(*) FROM t); END';
CREATE FUNCTION cnt2() RETURNS BIGINT LANGUAGE sql AS 'SELECT count(*) FROM t';
CREATE FUNCTION s1() RETURNS TEXT LANGUAGE sql SET search_path = app AS 'SELECT current_schema() || public.cnt() || public.cnt2()';
CREATE FUNCTION s2() RETURNS TEXT LANGUAGE plpgsql SET search_path = app AS $$ BEGIN PERFORM set_config('app.x', '1', false); RETURN current_schema() || public.cnt() || public.cnt2() || public.s1() || current_schema() || (SELECT count(*) FROM t); END $$;
SELECT s1(), s2(), cnt(), cnt2(), s1();
--> app22|app22app22app2|1|1|app22
CREATE FUNCTION s3() RETURNS TEXT LANGUAGE plpgsql AS $$ BEGIN PERFORM set_config('search_path', 'app', false); RETURN current_schema() || public.cnt() || (SELECT count(*) FROM t); END $$;
SELECT s3();
--> app22
SELECT current_schema(), public.cnt(), public.cnt2();
--> app|2|2
SET search_path = public;
SELECT current_schema(), public.cnt(), public.cnt2();
--> public|1|1
CREATE FUNCTION s4() RETURNS TEXT LANGUAGE plpgsql AS $$ BEGIN SET LOCAL search_path = app; RETURN current_schema() || public.cnt() || (SELECT count(*) FROM t); END $$;
SELECT s4();
--> app22
SELECT current_schema(), cnt();
--> public|1
BEGIN;
SELECT s4();
--> app22
SELECT current_schema(), public.cnt();
--> app|2
ROLLBACK;
SELECT current_schema(), cnt();
--> public|1
CREATE FUNCTION s5() RETURNS SETOF TEXT LANGUAGE plpgsql SET search_path = app AS $$ BEGIN RETURN NEXT current_schema(); RETURN QUERY SELECT v FROM t; END $$;
SELECT * FROM s5();
--> app
--> app
--> more
SELECT s5(), current_schema(), cnt();
--> app|public|1
--> app|public|1
--> more|public|1
CREATE FUNCTION s6() RETURNS SETOF t LANGUAGE sql STABLE SET search_path = app AS $$ SELECT * FROM t $$;
SELECT s6.*, current_schema() FROM s6();
--> 1|app|public
--> 2|more|public
SELECT v FROM t WHERE id = (SELECT id FROM s6() WHERE v = 'app');
--> public
CREATE FUNCTION s7() RETURNS TEXT LANGUAGE plpgsql SET search_path = app AS $$ BEGIN PERFORM 1/0; RETURN 'x'; EXCEPTION WHEN division_by_zero THEN RETURN current_schema(); END $$;
CREATE FUNCTION s8() RETURNS TEXT LANGUAGE plpgsql SET search_path = app AS $$ BEGIN PERFORM 1/0; RETURN 'x'; END $$;
SELECT s7(), current_schema();
--> app|public
SELECT s8();
--> ERROR 22012: division by zero
SELECT current_schema(), cnt();
--> public|1
SET search_path = app;
CREATE TABLE audit(what TEXT);
CREATE FUNCTION inner_note() RETURNS INT LANGUAGE plpgsql AS $$ BEGIN INSERT INTO audit VALUES ('x'); RETURN 1; END $$;
CREATE FUNCTION note() RETURNS INT LANGUAGE sql AS 'SELECT inner_note()';
CREATE VIEW noted AS SELECT note() AS n;
SELECT note();
--> 1
SELECT * FROM noted;
--> 1
SELECT count(*) FROM audit;
--> 2
SET search_path = public;
CREATE OR REPLACE FUNCTION app.note() RETURNS INT LANGUAGE sql SET search_path = app AS 'SELECT inner_note()';
SELECT app.note() FROM generate_series(1, 3);
--> 1
--> 1
--> 1
SELECT * FROM app.noted;
--> 1
SELECT count(*) FROM app.audit;
--> 6
BEGIN;
SELECT * FROM app.noted;
--> 1
SELECT count(*) FROM app.audit;
--> 7
ROLLBACK;
SELECT count(*) FROM app.audit;
--> 6

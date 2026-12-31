SET search_path = public;
CREATE FUNCTION f1() RETURNS int LANGUAGE sql SET search_path = public, pg_temp AS 'SELECT 1';
CREATE FUNCTION f2() RETURNS text LANGUAGE sql SET work_mem = '8MB' AS 'SELECT current_setting(''work_mem'')';
CREATE FUNCTION f3() RETURNS text LANGUAGE plpgsql SET timezone TO 'Asia/Seoul' AS 'BEGIN RETURN current_setting(''TimeZone''); END';
CREATE FUNCTION f4() RETURNS text LANGUAGE plpgsql SECURITY DEFINER SET search_path = '' AS 'BEGIN RETURN current_setting(''search_path''); END';
CREATE FUNCTION f5() RETURNS text LANGUAGE plpgsql SET search_path FROM CURRENT AS 'BEGIN RETURN current_setting(''search_path''); END';
CREATE FUNCTION f6() RETURNS text LANGUAGE plpgsql SET statement_timeout = '5s' SET lock_timeout TO 100 AS 'BEGIN RETURN current_setting(''lock_timeout''); END';
SELECT f1(), f2(), f3(), f4(), f5(), f6();
--> 1|8MB|Asia/Seoul|""|public|100ms
SELECT proname, proconfig FROM pg_proc WHERE proname IN ('f1','f2','f3','f4','f5','f6') ORDER BY 1;
--> f1|{"search_path=public, pg_temp"}
--> f2|{work_mem=8MB}
--> f3|{TimeZone=Asia/Seoul}
--> f4|{"search_path=\"\""}
--> f5|{search_path=public}
--> f6|{statement_timeout=5s,lock_timeout=100}
ALTER FUNCTION f1() SET work_mem = '1MB';
ALTER FUNCTION f1() RESET ALL;
ALTER FUNCTION f2() RESET work_mem;
SELECT proname, proconfig FROM pg_proc WHERE proname IN ('f1','f2') ORDER BY 1;
--> f1|NULL
--> f2|NULL
CREATE FUNCTION f7() RETURNS text LANGUAGE plpgsql SET foo.bar = 'x' AS 'BEGIN RETURN current_setting(''foo.bar''); END';
SELECT f7(), current_setting('foo.bar', true);
--> x|
CREATE FUNCTION f8() RETURNS text LANGUAGE plpgsql SET nosuch = 'x' AS 'BEGIN RETURN 1; END';
--> ERROR 42704: unrecognized configuration parameter "nosuch"
SELECT pg_get_functiondef('f2'::regproc);
--> CREATE OR REPLACE FUNCTION public.f2()
-->  RETURNS text
-->  LANGUAGE sql
--> AS $function$SELECT current_setting('work_mem')$function$
-->
DROP FUNCTION f1, f2, f3, f4, f5, f6, f7;
CREATE FUNCTION g1() RETURNS text LANGUAGE plpgsql SET work_mem = '8MB' AS 'BEGIN SET LOCAL work_mem = ''9MB''; RETURN current_setting(''work_mem''); END';
CREATE FUNCTION g2() RETURNS text LANGUAGE plpgsql SET work_mem = '8MB' AS 'BEGIN SET work_mem = ''10MB''; RETURN current_setting(''work_mem''); END';
CREATE FUNCTION g3() RETURNS text LANGUAGE plpgsql SET work_mem = '8MB' AS 'BEGIN SET work_mem = ''11MB''; SET LOCAL work_mem = ''12MB''; RETURN current_setting(''work_mem''); END';
CREATE FUNCTION g4() RETURNS text LANGUAGE plpgsql SET work_mem = '8MB' AS 'BEGIN SET work_mem = ''13MB''; RAISE EXCEPTION ''no''; END';
CREATE FUNCTION g5() RETURNS text LANGUAGE plpgsql SET work_mem = '7MB' AS 'BEGIN BEGIN PERFORM g4(); EXCEPTION WHEN OTHERS THEN NULL; END; RETURN current_setting(''work_mem'') || g1() || current_setting(''work_mem''); END';
SELECT current_setting('work_mem'), g1(), current_setting('work_mem');
--> 4MB|9MB|4MB
SELECT g2(), current_setting('work_mem');
--> 10MB|10MB
SELECT current_setting('work_mem');
--> 10MB
RESET work_mem;
BEGIN;
SET LOCAL work_mem = '5MB';
SELECT g1(), current_setting('work_mem');
--> 9MB|5MB
SELECT g3(), current_setting('work_mem');
--> 12MB|12MB
COMMIT;
SELECT current_setting('work_mem');
--> 11MB
RESET work_mem;
SELECT g4();
--> ERROR P0001: no
SELECT current_setting('work_mem');
--> 4MB
SELECT g5(), current_setting('work_mem');
--> 7MB9MB7MB|4MB
CREATE SCHEMA app;
CREATE TABLE app.t (id int, v text);
INSERT INTO app.t VALUES (1, 'x'), (2, 'y');
CREATE FUNCTION h1() RETURNS bigint LANGUAGE sql SET search_path = app AS 'SELECT count(*) FROM t';
CREATE FUNCTION h2(a timestamptz) RETURNS text LANGUAGE sql SET timezone = 'Asia/Seoul' SET datestyle = 'German' AS 'SELECT a::text';
CREATE FUNCTION h3(a timestamptz) RETURNS text LANGUAGE plpgsql SET timezone = 'UTC' AS 'BEGIN RETURN a || '' '' || h2(a) || '' '' || a; END';
CREATE FUNCTION h4() RETURNS text LANGUAGE plpgsql AS 'BEGIN RETURN ''2020-01-01 00:00''::timestamptz::text; END';
CREATE FUNCTION h5() RETURNS text LANGUAGE sql SET timezone = 'Asia/Seoul' AS 'SELECT h4()';
CREATE FUNCTION h6() RETURNS text LANGUAGE sql SET timezone = 'America/New_York' AS 'SELECT h4()';
SELECT h1();
--> 2
SET timezone = 'UTC';
SELECT h3('2020-01-01 00:00+00'), '2020-01-01 00:00+00'::timestamptz;
--> 2020-01-01 00:00:00+00 01.01.2020 09:00:00 KST 2020-01-01 00:00:00+00|2020-01-01 00:00:00+00
SELECT h5(), h6(), h5(), h4();
--> 2020-01-01 00:00:00+09|2019-12-31 10:00:00-05|2020-01-01 00:00:00+09|2019-12-31 15:00:00+00
SELECT id, h2('2020-01-01 00:00+00'), '2020-01-01 00:00+00'::timestamptz FROM app.t ORDER BY id;
--> 1|01.01.2020 09:00:00 KST|2020-01-01 00:00:00+00
--> 2|01.01.2020 09:00:00 KST|2020-01-01 00:00:00+00
CREATE FUNCTION s1() RETURNS SETOF text LANGUAGE plpgsql SET work_mem = '3MB' AS 'BEGIN RETURN NEXT current_setting(''work_mem''); RETURN NEXT ''b''; END';
SELECT x, current_setting('work_mem') FROM s1() x;
--> 3MB|4MB
--> b|4MB
CREATE FUNCTION e1() RETURNS int LANGUAGE sql SET work_mem = 'abc' AS 'SELECT 1';
--> ERROR 22023: invalid value for parameter "work_mem": "abc"
CREATE FUNCTION e2() RETURNS int LANGUAGE sql SET server_version = '1' AS 'SELECT 1';
--> ERROR 55P02: parameter "server_version" cannot be changed
CREATE FUNCTION e4() RETURNS int LANGUAGE sql SET work_mem TO DEFAULT AS 'SELECT 1';
CREATE FUNCTION e5() RETURNS int LANGUAGE sql SET a.b.c = '1' SET work_mem = '1MB' SET work_mem = '2MB' SET TIME ZONE 'UTC' AS 'SELECT 1';
SELECT proname, proconfig FROM pg_proc WHERE proname IN ('e4','e5','h2') ORDER BY 1;
--> e4|NULL
--> e5|{a.b.c=1,work_mem=2MB,TimeZone=UTC}
--> h2|{TimeZone=Asia/Seoul,DateStyle=German}
ALTER FUNCTION e5() SET work_mem = '4MB' RESET a.b.c SET search_path = "$user", public, "My App";
SELECT proname, proconfig FROM pg_proc WHERE proname IN ('e4','e5','h2') ORDER BY 1;
--> e4|NULL
--> e5|{work_mem=4MB,TimeZone=UTC,"search_path=\"$user\", public, \"My App\""}
--> h2|{TimeZone=Asia/Seoul,DateStyle=German}
SELECT pg_get_functiondef('e5'::regproc);
--> CREATE OR REPLACE FUNCTION public.e5()
-->  RETURNS integer
-->  LANGUAGE sql
-->  SET work_mem TO '4MB'
-->  SET "TimeZone" TO 'UTC'
-->  SET search_path TO '$user', 'public', 'My App'
--> AS $function$SELECT 1$function$
-->
SELECT pg_get_functiondef('f7'::regproc);
--> ERROR 42883: function "f7" does not exist
ALTER FUNCTION e5() RESET nosuch;
--> ERROR 42704: unrecognized configuration parameter "nosuch"
ALTER FUNCTION e5() SET nosuch = 1;
--> ERROR 42704: unrecognized configuration parameter "nosuch"
ALTER FUNCTION e5() SET work_mem FROM CURRENT;
SELECT proname, proconfig FROM pg_proc WHERE proname IN ('e4','e5','h2') ORDER BY 1;
--> e4|NULL
--> e5|{work_mem=4MB,TimeZone=UTC,"search_path=\"$user\", public, \"My App\""}
--> h2|{TimeZone=Asia/Seoul,DateStyle=German}
CREATE PROCEDURE p1() LANGUAGE plpgsql SET work_mem = '3MB' AS 'BEGIN COMMIT; END';
CREATE PROCEDURE p2(INOUT v text) LANGUAGE plpgsql SET work_mem = '3MB' AS 'BEGIN SET work_mem = ''6MB''; v := current_setting(''work_mem''); END';
CALL p1();
--> ERROR 2D000: invalid transaction termination
CALL p2('');
--> 6MB
SELECT current_setting('work_mem');
--> 6MB
RESET work_mem;
CREATE FUNCTION tr() RETURNS trigger LANGUAGE plpgsql SET timezone = 'Asia/Seoul' AS 'BEGIN NEW.v := NEW.v || current_setting(''TimeZone''); RETURN NEW; END';
CREATE TRIGGER t1 BEFORE INSERT ON app.t FOR EACH ROW EXECUTE FUNCTION tr();
INSERT INTO app.t VALUES (3, 'z') RETURNING v, current_setting('TimeZone');
--> zAsia/Seoul|UTC
CREATE FUNCTION r1() RETURNS text LANGUAGE plpgsql SET work_mem = '3MB' AS 'BEGIN RESET ALL; RETURN current_setting(''work_mem''); END';
SET work_mem = '2MB';
SELECT r1(), current_setting('work_mem');
--> 4MB|4MB
SELECT current_setting('work_mem');
--> 4MB
DROP SCHEMA app CASCADE;
--> NOTICE: drop cascades to table app.t
DROP FUNCTION g1, g2, g3, g4, g5, h1, h2, h3, h4, h5, h6, s1, e4, e5, tr, r1;
DROP PROCEDURE p1, p2;
CREATE ROLE ann;
GRANT CREATE ON SCHEMA public TO ann;
SET ROLE ann;
CREATE FUNCTION m1() RETURNS int LANGUAGE sql SET foo.bar = 'x' AS 'SELECT 1';
--> ERROR 42501: permission denied to set parameter "foo.bar"
CREATE FUNCTION m1() RETURNS int LANGUAGE sql SET work_mem = '1MB' SET foo.bar = 'x' AS 'SELECT 1';
--> ERROR 42501: permission denied to set parameter "foo.bar"
CREATE FUNCTION m1() RETURNS text LANGUAGE plpgsql SECURITY DEFINER SET work_mem = '1MB' SET search_path = '' AS 'BEGIN RETURN current_user || current_setting(''work_mem'') || current_setting(''search_path''); END';
ALTER FUNCTION m1() SET foo.bar = 'x';
--> ERROR 42501: permission denied to set parameter "foo.bar"
RESET ROLE;
SELECT m1(), current_setting('work_mem');
--> ann1MB""|4MB
DROP FUNCTION m1;
REVOKE CREATE ON SCHEMA public FROM ann;
DROP ROLE ann;

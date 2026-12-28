-- SET, RESET and set_config in functions, whose rows are read when their statement has ended.
CREATE TABLE t(id int primary key, v text);
INSERT INTO t VALUES (1, 'a'), (2, 'b');
CREATE FUNCTION local_name() RETURNS text LANGUAGE plpgsql AS $$ BEGIN SET LOCAL application_name = 'local'; RETURN current_setting('application_name'); END $$;
SELECT local_name();
--> local
SELECT current_setting('application_name') = 'local';
--> f
CREATE FUNCTION named(n text) RETURNS text LANGUAGE plpgsql AS $$ BEGIN PERFORM set_config('application_name', n, false); RETURN current_setting('application_name'); END $$;
SELECT id, named(v) FROM t ORDER BY id;
--> 1|a
--> 2|b
SELECT current_setting('application_name');
--> b
CREATE FUNCTION fixed_name() RETURNS text LANGUAGE plpgsql AS $$ BEGIN SET application_name = 'fixed'; RETURN current_setting('application_name'); END $$;
SELECT id, fixed_name(), local_name(), named(v) FROM t ORDER BY id;
--> 1|fixed|local|a
--> 2|fixed|local|b
SELECT current_setting('application_name');
--> b
BEGIN;
SELECT local_name();
--> local
SELECT current_setting('application_name');
--> local
COMMIT;
SELECT current_setting('application_name');
--> b
CREATE FUNCTION zone(z text) RETURNS text LANGUAGE plpgsql AS $$ BEGIN EXECUTE format('SET LOCAL TIME ZONE %L', z); RETURN '2024-07-01 00:00+00'::timestamptz; END $$;
SELECT zone('Asia/Seoul'), zone('UTC');
--> 2024-07-01 09:00:00+09|2024-07-01 00:00:00+00
CREATE FUNCTION who(u text) RETURNS text LANGUAGE plpgsql AS $$ BEGIN EXECUTE 'SET app.who = ' || quote_literal(u); RETURN current_setting('app.who'); END $$;
SELECT who(v) FROM t ORDER BY id;
--> a
--> b
SELECT current_setting('app.who');
--> b
CREATE FUNCTION no_one() RETURNS text LANGUAGE plpgsql AS $$ BEGIN RESET app.who; RETURN current_setting('app.who', true); END $$;
SELECT coalesce(no_one(), '');
-->
CREATE FUNCTION wrong() RETURNS text LANGUAGE plpgsql AS $$ BEGIN SET application_name = 'lost'; SET no_such_setting = 1; RETURN 'x'; END $$;
SELECT wrong();
--> ERROR 42704: unrecognized configuration parameter "no_such_setting"
SELECT current_setting('application_name');
--> b
CREATE FUNCTION caught() RETURNS text LANGUAGE plpgsql AS $$ BEGIN BEGIN SET application_name = 'lost'; PERFORM 1 / 0; EXCEPTION WHEN division_by_zero THEN NULL; END; RETURN current_setting('application_name'); END $$;
SELECT caught();
--> b
CREATE FUNCTION rows() RETURNS SETOF text LANGUAGE plpgsql AS $$ BEGIN SET LOCAL application_name = 'rows'; RETURN NEXT current_setting('application_name'); RETURN QUERY SELECT v || current_setting('application_name') FROM t ORDER BY id; END $$;
SELECT * FROM rows();
--> rows
--> arows
--> brows
SELECT rows();
--> rows
--> arows
--> brows

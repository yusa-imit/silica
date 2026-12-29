CREATE ROLE maker;
CREATE ROLE ann;
CREATE ROLE bob;
GRANT CREATE ON SCHEMA public TO maker, ann;
CREATE TABLE secret (id int PRIMARY KEY, v text);
INSERT INTO secret VALUES (1, 'x'), (2, 'y');
ALTER TABLE secret OWNER TO maker;
CREATE FUNCTION who() RETURNS text LANGUAGE sql AS 'SELECT current_user';
SET ROLE maker;
CREATE FUNCTION d_sql() RETURNS bigint LANGUAGE sql SECURITY DEFINER AS 'SELECT count(*) FROM secret';
CREATE FUNCTION d_pl() RETURNS bigint LANGUAGE plpgsql SECURITY DEFINER AS $$ BEGIN RETURN (SELECT count(*) FROM secret); END $$;
CREATE FUNCTION d_set() RETURNS SETOF secret LANGUAGE sql SECURITY DEFINER AS 'SELECT * FROM secret ORDER BY id';
CREATE FUNCTION d_who() RETURNS text LANGUAGE sql EXTERNAL SECURITY DEFINER AS 'SELECT who()';
CREATE FUNCTION d_who2() RETURNS text LANGUAGE plpgsql SECURITY DEFINER AS $$ BEGIN RETURN d_who() || ' ' || who(); END $$;
CREATE FUNCTION d_add(int, text) RETURNS int LANGUAGE sql SECURITY DEFINER AS 'INSERT INTO secret VALUES ($1, $2) RETURNING id';
CREATE FUNCTION d_table() RETURNS void LANGUAGE plpgsql SECURITY DEFINER AS $$ BEGIN CREATE TABLE made (id int); END $$;
CREATE FUNCTION d_dyn(q text) RETURNS text LANGUAGE plpgsql SECURITY DEFINER AS $$ DECLARE r text; BEGIN EXECUTE q INTO r; RETURN r; END $$;
CREATE FUNCTION i_dyn(q text) RETURNS text LANGUAGE plpgsql AS $$ DECLARE r text; BEGIN EXECUTE q INTO r; RETURN r; END $$;
CREATE FUNCTION d_nest(q text) RETURNS text LANGUAGE plpgsql SECURITY DEFINER AS $$ BEGIN RETURN i_dyn(q); END $$;
CREATE PROCEDURE d_proc(INOUT n int) LANGUAGE plpgsql SECURITY DEFINER AS $$ BEGIN UPDATE secret SET v = v || '!' WHERE id = n; n := n + 1; END $$;
CREATE PROCEDURE d_commit() LANGUAGE plpgsql SECURITY DEFINER AS $$ BEGIN COMMIT; END $$;
CREATE PROCEDURE p_commit() LANGUAGE plpgsql SET search_path = public AS $$ BEGIN COMMIT; END $$;
CREATE PROCEDURE i_commit() LANGUAGE plpgsql AS $$ BEGIN COMMIT; END $$;
CREATE FUNCTION d_trg() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER AS $$ BEGIN INSERT INTO secret VALUES (NEW.id + 100, current_user); NEW.v := current_user; RETURN NEW; END $$;
GRANT EXECUTE ON FUNCTION d_trg() TO ann;
SET ROLE ann;
SELECT * FROM secret;
--> ERROR 42501: permission denied for table secret
SELECT d_sql(), d_pl();
--> 2|2
SELECT * FROM d_set();
--> 1|x
--> 2|y
SELECT d_who(), who(), d_who2(), who();
--> maker|ann|maker maker|ann
SELECT d_add(3, 'z');
--> 3
SELECT * FROM secret;
--> ERROR 42501: permission denied for table secret
SELECT d_table();
-->
SELECT d_dyn('SELECT v FROM secret WHERE id = 3');
--> z
SELECT i_dyn('SELECT v FROM secret WHERE id = 3');
--> ERROR 42501: permission denied for table secret
SELECT d_nest('SELECT v FROM secret WHERE id = 3');
--> z
SELECT d_nest('SELECT current_user');
--> maker
CALL d_proc(1);
--> 2
CALL d_commit();
--> ERROR 2D000: invalid transaction termination
CALL p_commit();
--> ERROR 2D000: invalid transaction termination
CALL i_commit();
SELECT d_dyn($$SELECT set_config('role', 'ann', false)$$);
--> ERROR 42501: cannot set parameter "role" within security-definer function
SELECT i_dyn('SELECT 1/0');
--> ERROR 22012: division by zero
SELECT d_dyn('SELECT 1/0');
--> ERROR 22012: division by zero
SELECT who();
--> ann
SELECT d_dyn('SELECT v FROM nix');
--> ERROR 42P01: relation "nix" does not exist
SELECT who();
--> ann
CREATE TABLE mine (id int, v text);
CREATE TRIGGER t BEFORE INSERT ON mine FOR EACH ROW EXECUTE FUNCTION d_trg();
INSERT INTO mine VALUES (1, 'a') RETURNING *;
--> 1|maker
SELECT who();
--> ann
SELECT d_pl();
--> 4
SELECT d_who() FROM mine WHERE d_sql() > 2 AND who() LIKE 'ann%';
--> maker
SELECT id, who(), d_who() FROM mine;
--> 1|ann|maker
DROP TABLE made;
--> ERROR 42501: must be owner of table made
RESET ROLE;
SELECT * FROM secret ORDER BY id;
--> 1|x!
--> 2|y
--> 3|z
--> 101|maker
SELECT tableowner FROM pg_tables WHERE tablename = 'made';
--> maker
SELECT proname, prosecdef FROM pg_proc WHERE proname LIKE 'd\_%' OR proname = 'who' ORDER BY proname;
--> d_add|t
--> d_commit|t
--> d_dyn|t
--> d_nest|t
--> d_pl|t
--> d_proc|t
--> d_set|t
--> d_sql|t
--> d_table|t
--> d_trg|t
--> d_who|t
--> d_who2|t
--> who|f
SELECT pg_get_functiondef('d_set'::regproc);
--> CREATE OR REPLACE FUNCTION public.d_set()
-->  RETURNS SETOF secret
-->  LANGUAGE sql
-->  SECURITY DEFINER
--> AS $function$SELECT * FROM secret ORDER BY id$function$
-->
REVOKE EXECUTE ON FUNCTION d_sql() FROM PUBLIC;
SET ROLE ann;
SELECT d_sql();
--> ERROR 42501: permission denied for function d_sql
SELECT d_dyn('SELECT d_sql()');
--> 4
RESET ROLE;
ALTER FUNCTION d_pl() SECURITY INVOKER;
ALTER FUNCTION who() SECURITY DEFINER;
ALTER FUNCTION who() OWNER TO bob;
SET ROLE ann;
SELECT d_pl();
--> ERROR 42501: permission denied for table secret
SELECT who();
--> bob
RESET ROLE;
ALTER FUNCTION d_pl() STABLE EXTERNAL SECURITY DEFINER;
SELECT pg_get_functiondef('d_pl'::regproc);
--> CREATE OR REPLACE FUNCTION public.d_pl()
-->  RETURNS bigint
-->  LANGUAGE plpgsql
-->  STABLE SECURITY DEFINER
--> AS $function$ BEGIN RETURN (SELECT count(*) FROM secret); END $function$
-->
CREATE FUNCTION x() RETURNS int LANGUAGE sql SECURITY DEFINER SECURITY INVOKER AS 'SELECT 1';
--> ERROR 42601: conflicting or redundant options
CREATE OR REPLACE FUNCTION d_dyn(q text) RETURNS text LANGUAGE plpgsql AS $$ BEGIN RETURN current_user; END $$;
SET ROLE ann;
SELECT d_dyn('');
--> ann
RESET ROLE;
CREATE ROLE pat;
CREATE ROLE quin;
GRANT CREATE ON SCHEMA public TO pat;
CREATE TABLE hidden (id int);
INSERT INTO hidden VALUES (1);
SET ROLE pat;
CREATE TABLE t (id int PRIMARY KEY, n int);
INSERT INTO t VALUES (1, 10), (2, 20);
CREATE FUNCTION f(int) RETURNS int LANGUAGE plpgsql IMMUTABLE AS $$ BEGIN RAISE NOTICE 'as %', current_user; RETURN $1; END $$;
CREATE FUNCTION g() RETURNS int LANGUAGE plpgsql AS $$ BEGIN CREATE TEMP TABLE tt (id int); RETURN 1; END $$;
CREATE FUNCTION h() RETURNS int LANGUAGE plpgsql AS $$ BEGIN RETURN (SELECT count(*) FROM hidden); END $$;
CREATE FUNCTION r() RETURNS int LANGUAGE plpgsql AS $$ BEGIN PERFORM set_config('role', 'quin', false); RETURN 1; END $$;
CREATE FUNCTION k() RETURNS int LANGUAGE plpgsql SECURITY DEFINER AS $$ BEGIN CREATE TEMP TABLE tk (id int); RETURN 1; END $$;
CREATE INDEX t_f ON t (f(n));
--> NOTICE: as pat
--> NOTICE: as pat
CREATE INDEX t_p ON t (id) WHERE f(n) > 10;
--> NOTICE: as pat
--> NOTICE: as pat
CREATE MATERIALIZED VIEW m AS SELECT f(n) AS n, current_user AS who FROM t;
--> NOTICE: as pat
--> NOTICE: as pat
CREATE MATERIALIZED VIEW mg AS SELECT g() AS g WITH NO DATA;
CREATE MATERIALIZED VIEW mh AS SELECT h() AS g WITH NO DATA;
CREATE MATERIALIZED VIEW mr AS SELECT r() AS g WITH NO DATA;
CREATE MATERIALIZED VIEW mk AS SELECT k() AS g WITH NO DATA;
INSERT INTO t VALUES (3, 30);
--> NOTICE: as pat
--> NOTICE: as pat
RESET ROLE;
REFRESH MATERIALIZED VIEW m;
--> NOTICE: as pat
--> NOTICE: as pat
--> NOTICE: as pat
SELECT * FROM m ORDER BY n;
--> 10|pat
--> 20|pat
--> 30|pat
REINDEX INDEX t_f;
--> NOTICE: as pat
--> NOTICE: as pat
--> NOTICE: as pat
REINDEX TABLE t;
--> NOTICE: as pat
--> NOTICE: as pat
--> NOTICE: as pat
--> NOTICE: as pat
--> NOTICE: as pat
--> NOTICE: as pat
CREATE INDEX t_f2 ON t (f(id));
--> NOTICE: as pat
--> NOTICE: as pat
--> NOTICE: as pat
REFRESH MATERIALIZED VIEW mg;
--> ERROR 42501: cannot create temporary table within security-restricted operation
REFRESH MATERIALIZED VIEW mh;
--> ERROR 42501: permission denied for table hidden
REFRESH MATERIALIZED VIEW mr;
--> ERROR 42501: cannot set parameter "role" within security-restricted operation
REFRESH MATERIALIZED VIEW mk;
--> ERROR 42501: cannot create temporary table within security-restricted operation
SELECT g(), h();
--> 1|1
GRANT SELECT ON hidden TO pat;
REFRESH MATERIALIZED VIEW mh;
SELECT * FROM mh;
--> 1
SELECT k();
--> 1
DROP TABLE t, hidden CASCADE;
--> NOTICE: drop cascades to materialized view m

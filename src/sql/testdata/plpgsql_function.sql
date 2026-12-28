-- Functions in PL/pgSQL.
CREATE TABLE a(id serial primary key, n int, t text, b bool, d date, ts timestamptz, j jsonb, arr int[], num numeric(6,2));
CREATE FUNCTION f1(x int, y int) RETURNS int AS $$ BEGIN RETURN x + y; END; $$ LANGUAGE plpgsql;
SELECT f1(1,2), f1(NULL,2), f1(y => 5, x => 6);
--> 3|NULL|11
CREATE FUNCTION f2(p_n int) RETURNS text AS $$ DECLARE r a%ROWTYPE; BEGIN SELECT * INTO r FROM a WHERE n = p_n; IF NOT FOUND THEN RETURN 'none'; END IF; RETURN r.t || r.num; END; $$ LANGUAGE plpgsql STABLE;
INSERT INTO a(n,t,b,d,j,arr,num) VALUES (1,'one',true,'2026-01-02','{"a":[1,2]}',ARRAY[1,2],1.5),(2,'two',false,'2026-02-03','{"b":null}','{}',2.255),(3,NULL,NULL,NULL,NULL,NULL,NULL);
SELECT f2(1), f2(2), f2(3), f2(9);
--> one1.50|two2.26|NULL|none
CREATE FUNCTION f3() RETURNS void AS $$ DECLARE r record; BEGIN FOR r IN SELECT * FROM a ORDER BY id LOOP RAISE NOTICE '%: % % % % % % %', r.id, r.t, r.b, r.d, r.j, r.arr, r.num, r.n IS NULL; END LOOP; RAISE NOTICE '%', r; END; $$ LANGUAGE plpgsql;
SELECT f3();
--> NOTICE: 1: one t 2026-01-02 {"a": [1, 2]} {1,2} 1.50 f
--> NOTICE: 2: two f 2026-02-03 {"b": null} {} 2.26 f
--> NOTICE: 3: <NULL> <NULL> <NULL> <NULL> <NULL> <NULL> f
--> NOTICE: (3,3,,,,,,,)
-->
CREATE FUNCTION f5(n int) RETURNS int AS $$ #variable_conflict use_variable
BEGIN RETURN (SELECT count(*) FROM a WHERE a.n <= n); END; $$ LANGUAGE plpgsql;
SELECT f5(1), f5(2);
--> 1|2
CREATE FUNCTION f6(n int) RETURNS int AS $$ BEGIN RETURN (SELECT count(*) FROM a WHERE a.n <= n); END; $$ LANGUAGE plpgsql;
SELECT f6(1);
--> ERROR 42702: column reference "n" is ambiguous
CREATE FUNCTION f7(n int) RETURNS int AS $$ BEGIN RETURN (SELECT count(*) FROM a WHERE a.n <= f7.n); END; $$ LANGUAGE plpgsql;
SELECT f7(1), f7(3);
--> 1|3
CREATE FUNCTION f8(k text) RETURNS text AS $$ BEGIN CASE k WHEN 'a','b' THEN RETURN 'ab'; WHEN 'c' THEN RETURN 'c'; ELSE RETURN 'other'; END CASE; END; $$ LANGUAGE plpgsql;
SELECT f8('a'), f8('b'), f8('c'), f8('d'), f8(NULL);
--> ab|ab|c|other|other
CREATE FUNCTION f9(a int) RETURNS int AS $$ BEGIN IF a > 0 THEN RETURN 1; END IF; END; $$ LANGUAGE plpgsql;
SELECT f9(1);
--> 1
SELECT f9(0);
--> ERROR 2F005: control reached end of function without RETURN
CREATE FUNCTION f10() RETURNS int AS $$ BEGIN RETURN; END; $$ LANGUAGE plpgsql;
--> ERROR 42601: missing expression at or near ";"
CREATE FUNCTION f11() RETURNS void AS $$ BEGIN RETURN 1; END; $$ LANGUAGE plpgsql;
--> ERROR 42804: RETURN cannot have a parameter in function returning void
CREATE FUNCTION f12(x int) RETURNS text AS $$ BEGIN BEGIN PERFORM 1/x; EXCEPTION WHEN division_by_zero THEN RETURN 'dz'; WHEN OTHERS THEN RETURN 'o'; END; RETURN 'fine'; END; $$ LANGUAGE plpgsql;
SELECT f12(0), f12(1);
--> dz|fine
CREATE FUNCTION f13() RETURNS int AS $$ DECLARE c int; BEGIN INSERT INTO a(n) VALUES (100); BEGIN INSERT INTO a(n) VALUES (101); RAISE EXCEPTION 'x'; EXCEPTION WHEN raise_exception THEN NULL; END; SELECT count(*) INTO c FROM a WHERE n >= 100; RETURN c; END; $$ LANGUAGE plpgsql;
SELECT f13();
--> 1
SELECT n FROM a WHERE n >= 100;
--> 100
SELECT f13() FROM generate_series(1,3);
--> 2
--> 3
--> 4
INSERT INTO a(n) VALUES (1001),(5) RETURNING n, t, arr;
--> 1001|NULL|NULL
--> 5|NULL|NULL
UPDATE a SET n = 2000 WHERE n = 5 RETURNING t, arr;
--> NULL|NULL
UPDATE a SET num = 3 WHERE n = 2000;
CREATE FUNCTION f15() RETURNS trigger AS $$ BEGIN RAISE NOTICE '% % % % % % %', TG_NAME, TG_WHEN, TG_LEVEL, TG_OP, TG_TABLE_NAME, TG_NARGS, TG_ARGV[0]; RETURN NULL; END; $$ LANGUAGE plpgsql;
CREATE TRIGGER t15 AFTER UPDATE OR DELETE ON a FOR EACH STATEMENT EXECUTE FUNCTION f15('x', 2);
UPDATE a SET n = n WHERE id < 0;
--> NOTICE: t15 AFTER STATEMENT UPDATE a 2 x
DELETE FROM a WHERE n = 2000;
--> NOTICE: t15 AFTER STATEMENT DELETE a 2 x
ALTER TABLE a DISABLE TRIGGER t15;
DELETE FROM a WHERE n = 1001;
ALTER TABLE a ENABLE TRIGGER ALL;
DELETE FROM a WHERE n = 101;
--> NOTICE: t15 AFTER STATEMENT DELETE a 2 x
DROP FUNCTION f15();
--> ERROR 2BP01: cannot drop function f15() because other objects depend on it
DROP FUNCTION f15() CASCADE;
--> NOTICE: drop cascades to trigger t15 on table a
DELETE FROM a WHERE n = 101;
DROP TRIGGER nope ON a;
--> ERROR 42704: trigger "nope" for table "a" does not exist
DROP TRIGGER IF EXISTS nope ON a;
--> NOTICE: trigger "nope" for relation "a" does not exist, skipping
CREATE TRIGGER bad BEFORE INSERT ON a FOR EACH ROW EXECUTE FUNCTION nofunc();
--> ERROR 42883: function nofunc() does not exist
CREATE TRIGGER bad BEFORE INSERT ON a FOR EACH ROW EXECUTE FUNCTION f13();
--> ERROR 42P17: function f13 must return type trigger
CREATE FUNCTION f16(x int) RETURNS int AS $$ SELECT x * 2 $$ LANGUAGE sql IMMUTABLE;
SELECT f16(4), f16(f1(1,1));
--> 8|4
CREATE FUNCTION f17(text, int) RETURNS text AS $$ BEGIN RETURN $1 || $2; END $$ LANGUAGE plpgsql;
SELECT f17('a', 5);
--> a5
CREATE FUNCTION f18() RETURNS int AS $$ DECLARE a int := 1; BEGIN DECLARE a int := 2; BEGIN a := a + 1; END; RETURN a; END $$ LANGUAGE plpgsql;
SELECT f18();
--> 1
CREATE OR REPLACE FUNCTION f1(x int, y int) RETURNS int AS $$ BEGIN RETURN x * y; END; $$ LANGUAGE plpgsql;
SELECT f1(3,4);
--> 12
CREATE OR REPLACE FUNCTION f1(x int, y int) RETURNS text AS $$ BEGIN RETURN x * y; END; $$ LANGUAGE plpgsql;
--> ERROR 42P13: cannot change return type of existing function
CREATE FUNCTION f1(x int, y int) RETURNS int AS $$ BEGIN RETURN x * y; END; $$ LANGUAGE plpgsql;
--> ERROR 42723: function "f1" already exists with same argument types

-- Rows in PL/pgSQL, and NEW and OLD as values.
CREATE TABLE emp (empname text NOT NULL, salary integer);
INSERT INTO emp VALUES ('b', 2);
DO $$ DECLARE r emp%ROWTYPE; BEGIN RAISE NOTICE '1 % % % %', r, r IS NULL, to_jsonb(r), r.salary; END $$;
--> NOTICE: 1 <NULL> t <NULL> <NULL>
DO $$ DECLARE r emp%ROWTYPE; BEGIN SELECT * INTO r FROM emp WHERE salary = 9; RAISE NOTICE '2 % % % %', r, r IS NULL, to_jsonb(r), r.salary; END $$;
--> NOTICE: 2 (,) t {"salary": null, "empname": null} <NULL>
DO $$ DECLARE r record; BEGIN SELECT * INTO r FROM emp WHERE salary = 9; RAISE NOTICE '3 % % % %', r, r IS NULL, to_jsonb(r), r.salary; END $$;
--> NOTICE: 3 (,) t {"salary": null, "empname": null} <NULL>
DO $$ DECLARE r record; BEGIN SELECT * INTO r FROM emp; RAISE NOTICE '4 % % % %', r, r IS NULL, to_jsonb(r), r.salary; r := NULL; RAISE NOTICE '5 %', r IS NULL; END $$;
--> NOTICE: 4 (b,2) f {"salary": 2, "empname": "b"} 2
--> NOTICE: 5 t
DO $$ DECLARE r record; BEGIN SELECT * INTO r FROM emp; r := NULL; RAISE NOTICE '6 %', r; END $$;
--> NOTICE: 6 <NULL>
DO $$ DECLARE r record; BEGIN SELECT * INTO r FROM emp; r := NULL; RAISE NOTICE '7 %', to_jsonb(r); END $$;
--> NOTICE: 7 <NULL>
DO $$ DECLARE r record; BEGIN SELECT * INTO r FROM emp; r := NULL; RAISE NOTICE '8 %', r.salary; END $$;
--> ERROR 55000: record "r" is not assigned yet
DO $$ DECLARE r emp%ROWTYPE; BEGIN SELECT * INTO r FROM emp; r := NULL; RAISE NOTICE '9 % % % %', r, r IS NULL, to_jsonb(r), r.salary; r.salary := 4; RAISE NOTICE '10 % % % %', r, r IS NULL, to_jsonb(r), r.salary; END $$;
--> NOTICE: 9 <NULL> t <NULL> <NULL>
--> NOTICE: 10 (,4) f {"salary": 4, "empname": null} 4
DO $$ DECLARE r record; BEGIN RAISE NOTICE '11 %', r IS NULL; END $$;
--> NOTICE: 11 t
DO $$ DECLARE r record; BEGIN RAISE NOTICE '12 %', r; END $$;
--> NOTICE: 12 <NULL>
DO $$ DECLARE r record; BEGIN RAISE NOTICE '13 %', to_jsonb(r); END $$;
--> NOTICE: 13 <NULL>
DO $$ DECLARE r record; BEGIN r.x := 1; END $$;
--> ERROR 55000: record "r" is not assigned yet
DO $$ DECLARE r record; q record; BEGIN SELECT 1 AS a INTO r; q := r; RAISE NOTICE '14 % %', q, q.a; SELECT 'x' AS b, 2 AS c INTO q; r := q; RAISE NOTICE '15 % %', r, r.b; END $$;
--> NOTICE: 14 (1) 1
--> NOTICE: 15 (x,2) x
CREATE FUNCTION tt() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE '% % % % % %', TG_OP, OLD, NEW, OLD IS NULL, NEW IS NULL, OLD.salary; RAISE NOTICE '% %', to_jsonb(OLD), row_to_json(NEW); IF TG_OP = 'DELETE' THEN RETURN OLD; END IF; RETURN NEW; END $$;
CREATE TRIGGER tt BEFORE INSERT OR UPDATE OR DELETE ON emp FOR EACH ROW EXECUTE FUNCTION tt();
INSERT INTO emp VALUES ('n', NULL);
--> NOTICE: INSERT <NULL> (n,) t f <NULL>
--> NOTICE: <NULL> {"empname":"n","salary":null}
UPDATE emp SET salary = 3 WHERE empname = 'n';
--> NOTICE: UPDATE (n,) (n,3) f f <NULL>
--> NOTICE: {"salary": null, "empname": "n"} {"empname":"n","salary":3}
DELETE FROM emp WHERE empname = 'n';
--> NOTICE: DELETE (n,3) <NULL> f t 3
--> NOTICE: {"salary": 3, "empname": "n"} <NULL>
CREATE FUNCTION ss() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE 'st %', TG_OP; RAISE NOTICE '%', OLD IS NULL; RETURN NULL; END $$;
CREATE TRIGGER ss AFTER INSERT ON emp FOR EACH STATEMENT EXECUTE FUNCTION ss();
INSERT INTO emp VALUES ('n', NULL);
--> NOTICE: INSERT <NULL> (n,) t f <NULL>
--> NOTICE: <NULL> {"empname":"n","salary":null}
--> NOTICE: st INSERT
--> NOTICE: t
CREATE OR REPLACE FUNCTION ss() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE 'x %', NEW.salary; RETURN NULL; END $$;
INSERT INTO emp VALUES ('n', NULL);
--> NOTICE: INSERT <NULL> (n,) t f <NULL>
--> NOTICE: <NULL> {"empname":"n","salary":null}
--> NOTICE: x <NULL>
DO $$ DECLARE a emp%ROWTYPE; b emp%ROWTYPE; BEGIN a := ROW('x', 1); b := a; RAISE NOTICE '% % % %', a = b, a IS DISTINCT FROM b, a <> b, a.* IS NOT NULL; b.salary := NULL; RAISE NOTICE '% % % % %', a = b, a IS DISTINCT FROM b, a <> b, b IS NOT NULL, b IS NULL; b := NULL; RAISE NOTICE '% %', a IS DISTINCT FROM b, a = b;  END $$;
--> NOTICE: t f f t
--> NOTICE: f t t f f
--> NOTICE: t <NULL>
DO $$ DECLARE a emp%ROWTYPE; j json; BEGIN a := ('k,"', 7); j := to_json(a); RAISE NOTICE '% % %', a, j, row_to_json(a, true); PERFORM 1 WHERE a.salary = 7; RAISE NOTICE '%', FOUND; END $$;
--> NOTICE: ("k,""",7) {"empname":"k,\"","salary":7} {"empname":"k,\"",
-->  "salary":7}
--> NOTICE: t
DO $$ DECLARE a emp%ROWTYPE; t text; BEGIN a := ('k,"', 7); t := a; RAISE NOTICE '% %', t, a::text; SELECT format('%s|%s', a, 1) INTO t; RAISE NOTICE '%', t; END $$;
--> NOTICE: ("k,""",7) ("k,""",7)
--> NOTICE: ("k,""",7)|1
DO $$ DECLARE a emp%ROWTYPE; BEGIN a := ('k', 7); INSERT INTO emp VALUES (a.*), (upper(a.empname), a.salary + 1); INSERT INTO emp SELECT a.*; INSERT INTO emp SELECT (a).*; UPDATE emp SET (empname, salary) = (a.empname, 99) WHERE salary = 8; END $$;
--> NOTICE: INSERT <NULL> (k,7) t f <NULL>
--> NOTICE: <NULL> {"empname":"k","salary":7}
--> NOTICE: INSERT <NULL> (K,8) t f <NULL>
--> NOTICE: <NULL> {"empname":"K","salary":8}
--> NOTICE: x <NULL>
--> NOTICE: INSERT <NULL> (k,7) t f <NULL>
--> NOTICE: <NULL> {"empname":"k","salary":7}
--> NOTICE: x <NULL>
--> NOTICE: INSERT <NULL> (k,7) t f <NULL>
--> NOTICE: <NULL> {"empname":"k","salary":7}
--> NOTICE: x <NULL>
--> NOTICE: UPDATE (K,8) (k,99) f f 8
--> NOTICE: {"salary": 8, "empname": "K"} {"empname":"k","salary":99}
SELECT * FROM emp ORDER BY salary, empname;
--> b|2
--> k|7
--> k|7
--> k|7
--> k|99
--> n|NULL
--> n|NULL

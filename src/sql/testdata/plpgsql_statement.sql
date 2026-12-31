-- Assignments, conditions, loops, and SQL in PL/pgSQL.
CREATE TABLE t(id int primary key, v int, s text);
INSERT INTO t SELECT g, g % 10, 's' || g FROM generate_series(1,1000) g;
CREATE FUNCTION addu(a int, b int) RETURNS int LANGUAGE sql AS $$ SELECT a + b $$;
SELECT addu(b => 1, a => 2), addu(1, b => 3);
--> 3|4
DO $$ DECLARE s bigint := 0; i int; BEGIN FOR i IN 1..100000 LOOP s := s + i * 2; END LOOP; RAISE NOTICE '%', s; END $$;
--> NOTICE: 10000100000
DO $$ DECLARE r record; s bigint := 0; BEGIN FOR r IN SELECT * FROM t LOOP s := s + r.v; END LOOP; RAISE NOTICE '%', s; FOR r IN SELECT * FROM t LOOP UPDATE t SET v = v + 1 WHERE id = r.id; END LOOP; END $$;
--> NOTICE: 4500
SELECT sum(v) FROM t;
--> 5500
CREATE FUNCTION trg() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN NEW.s := NEW.s || '!'; RETURN NEW; END $$;
CREATE TRIGGER trg BEFORE INSERT OR UPDATE ON t FOR EACH ROW EXECUTE FUNCTION trg();
UPDATE t SET v = 0;
SELECT count(*), min(s) FROM t WHERE s LIKE '%!';
--> 1000|s1!
INSERT INTO t SELECT g, 0, 'x' FROM generate_series(2001, 4000) g;
SELECT count(*) FROM t;
--> 3000
CREATE FUNCTION rec(n int) RETURNS int LANGUAGE plpgsql AS $$ BEGIN IF n = 0 THEN RETURN 0; END IF; RETURN 1 + rec(n - 1); END $$;
SELECT rec(10), rec(50);
--> 10|50
DO $$ DECLARE a int[] := '{}'; i int; t text := ''; BEGIN FOR i IN 1..1000 LOOP a := a || i; t := t || 'x'; END LOOP; RAISE NOTICE '% %', array_length(a,1), length(t); END $$;
--> NOTICE: 1000 1000
DO $$ DECLARE a INTEGER; b INTEGER[]; BEGIN a = CASE WHEN true THEN 5 ELSE 6 END AS chosen; b := ARRAY[a] AS "Some"; b[1] := a + 1 AS c; RAISE EXCEPTION '% %', a, b; END $$;
--> ERROR P0001: 5 {6}

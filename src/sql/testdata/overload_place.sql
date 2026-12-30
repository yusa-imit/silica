CREATE FUNCTION f(integer) RETURNS text LANGUAGE sql AS $$ SELECT 'int' $$;
CREATE FUNCTION f(a text, OUT b text, OUT c integer) LANGUAGE sql AS $$ SELECT $1, 5 $$;
CREATE FUNCTION f(text, text) RETURNS TABLE (x text, y text, z text) LANGUAGE sql AS $$ SELECT $1, $2, 'z' $$;
CREATE TABLE t (i integer, s text);
INSERT INTO t VALUES (1, 'a'), (2, 'b');
SELECT * FROM f('q');
--> q|5
SELECT (f('q')).b, (f('q')).c;
--> q|5
SELECT (f(s)).* FROM t;
--> a|5
--> b|5
SELECT t.i, q.* FROM t, f(t.s) q ORDER BY 1;
--> 1|a|5
--> 2|b|5
SELECT t.i, q.* FROM t, f(t.s, 'k') q ORDER BY 1;
--> 1|a|k|z
--> 2|b|k|z
SELECT t.i, q.* FROM t, f(t.i) q ORDER BY 1;
--> 1|int
--> 2|int
SELECT t.i, q.c FROM t LEFT JOIN LATERAL f(t.s) AS q ON true ORDER BY 1;
--> 1|5
--> 2|5
SELECT q.nothing FROM t, f(t.s) q;
--> ERROR 42703: column q.nothing does not exist
SELECT q.c, r.z FROM t, f(t.s) q, f(q.b, t.s) r ORDER BY t.i;
--> 5|z
--> 5|z
SELECT * FROM t, LATERAL f(t.s) WITH ORDINALITY AS q(p1, p2, n) ORDER BY 1;
--> 1|a|a|5|1
--> 2|b|b|5|1
SELECT count(*) FROM t WHERE EXISTS (SELECT 1 FROM f(t.s) q WHERE q.b = 'a');
--> 1
CREATE VIEW v AS SELECT t.i, q.* FROM t, f(t.s) q;
SELECT * FROM v ORDER BY 1;
--> 1|a|5
--> 2|b|5
CREATE FUNCTION loop() RETURNS text LANGUAGE plpgsql AS $$ DECLARE r record; o text := ''; BEGIN FOR r IN SELECT t.i, q.c, q.b FROM t, f(t.s) q ORDER BY 1 LOOP o := o || r.i || r.b || r.c; END LOOP; RETURN o; END $$;
SELECT loop();
--> 1a52b5
CREATE FUNCTION loop(n integer) RETURNS text LANGUAGE plpgsql AS $$ DECLARE v text; BEGIN IF n = 0 THEN RETURN loop(); END IF; v := loop(n - 1); RETURN n || ' ' || v; END $$;
SELECT loop(3);
--> 3 2 1 1a52b5
CREATE FUNCTION fact(n integer) RETURNS numeric LANGUAGE sql AS $$ SELECT CASE WHEN n < 2 THEN 1 ELSE n * fact(n - 1) END $$;
CREATE FUNCTION fact(n text) RETURNS numeric LANGUAGE sql AS $$ SELECT fact(n::integer) $$;
SELECT fact(5), fact('6'::text);
--> 120|720
CREATE FUNCTION wr(integer) RETURNS integer LANGUAGE sql AS $$ INSERT INTO t VALUES ($1, 'w') RETURNING i $$;
CREATE FUNCTION wr(text) RETURNS integer LANGUAGE sql AS $$ SELECT 1 $$;
SELECT wr(7), wr('x');
--> 7|1
SELECT count(*) FROM t;
--> 3
SELECT i, (SELECT x.c FROM f(t.s) x) FROM t ORDER BY i;
--> 1|5
--> 2|5
--> 7|5
ALTER TABLE t ADD COLUMN k text DEFAULT f(5);
SELECT * FROM t ORDER BY i;
--> 1|a|int
--> 2|b|int
--> 7|w|int
DROP FUNCTION f(integer);
--> ERROR 2BP01: cannot drop function f(integer) because other objects depend on it
DROP FUNCTION f(text);
--> ERROR 2BP01: cannot drop function f(text) because other objects depend on it
DROP FUNCTION f(text) CASCADE;
--> NOTICE: drop cascades to view v
SELECT * FROM f('a', 'b');
--> a|b|z
CREATE FUNCTION f(text) RETURNS text LANGUAGE sql AS $$ SELECT 'new' $$;
SELECT f('a'), f('a', 'b');
--> new|(a,b,z)
CREATE FUNCTION f(anyint integer, b boolean) RETURNS text LANGUAGE sql AS $$ SELECT 'ib' $$;
SELECT f(1, true), f('a', 'b');
--> ib|(a,b,z)
SELECT f(1, 1);
--> ERROR 42883: function f(integer, integer) does not exist
SELECT string_agg(f(s), ',') FROM t;
--> new,new,new
SELECT f(s) FROM t WINDOW w AS (ORDER BY f(s)) LIMIT 1;
--> new
CREATE POLICY pp ON t USING (f(s) = 'new');
DROP FUNCTION f(text);
--> ERROR 2BP01: cannot drop function f(text) because other objects depend on it
MERGE INTO t USING (SELECT 1 AS i) q ON q.i = t.i WHEN MATCHED THEN UPDATE SET s = f(t.s);
SELECT s FROM t WHERE i = 1;
--> new

CREATE FUNCTION f(integer) RETURNS integer LANGUAGE sql IMMUTABLE AS $$ SELECT 1 $$;
CREATE FUNCTION f(text) RETURNS integer LANGUAGE sql IMMUTABLE AS $$ SELECT 2 $$;
CREATE TABLE t (i integer CHECK (f(i) = 1), s text CHECK (f(s) = 2), g integer GENERATED ALWAYS AS (f(s)) STORED, d integer DEFAULT f('x'::text) + f(5));
INSERT INTO t (i, s) VALUES (1, 'a') RETURNING *;
--> 1|a|2|3
CREATE INDEX ti ON t (f(s)) WHERE f(i) = 1;
CREATE UNIQUE INDEX tu ON t (f(i), s);
INSERT INTO t (i, s) VALUES (2, 'b') ON CONFLICT (f(i), s) DO UPDATE SET i = f(EXCLUDED.s) WHERE f(t.s) = 2 RETURNING *;
--> 2|b|2|3
UPDATE t SET i = f(i) + f(s) WHERE f(s) = 2 RETURNING f(i), f(s);
--> 1|2
--> 1|2
CREATE FUNCTION tr() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN NEW.i := f(NEW.i) * 10 + f(NEW.s); RETURN NEW; END $$;
CREATE TRIGGER tr BEFORE INSERT ON t FOR EACH ROW WHEN (f(NEW.i) = 1 AND f(NEW.s) = 2) EXECUTE FUNCTION tr();
INSERT INTO t (i, s) VALUES (7, 'c') RETURNING *;
--> 12|c|2|3
CREATE DOMAIN dom AS integer CHECK (f(VALUE) = 1) DEFAULT f(3);
CREATE TABLE u (x dom);
INSERT INTO u VALUES (DEFAULT), (5);
SELECT * FROM u;
--> 1
--> 5
CREATE POLICY p ON u USING (f(x) = 1);
ALTER TABLE u ENABLE ROW LEVEL SECURITY;
SELECT * FROM u;
--> 1
--> 5
CREATE VIEW v AS SELECT f(i) AS a, f(s) AS b FROM t;
CREATE MATERIALIZED VIEW mv AS SELECT f(i) AS a, f(s) AS b FROM t;
SELECT * FROM mv ORDER BY 1;
--> 1|2
--> 1|2
--> 1|2
REFRESH MATERIALIZED VIEW mv;
SELECT sum(f(i)), sum(f(s)), count(*) FILTER (WHERE f(i) = 1) FROM t;
--> 3|6|3
SELECT f(i), f(s), count(*) FROM t GROUP BY GROUPING SETS ((f(i)), (f(s))) ORDER BY 1, 2;
--> 1|NULL|3
--> NULL|2|3
SELECT DISTINCT ON (f(s)) i FROM t ORDER BY f(s), i;
--> 3
SELECT * FROM t a JOIN t b ON f(a.i) = f(b.i) AND f(a.s) = f(b.s) WHERE a.i = 12;
--> 12|c|2|3|3|a|2|3
--> 12|c|2|3|3|b|2|3
--> 12|c|2|3|12|c|2|3
SELECT CASE f(i) WHEN f(1) THEN f(s) ELSE f('z'::text) END FROM t ORDER BY i;
--> 2
--> 2
--> 2
SELECT ARRAY[f(i), f(s)], ROW(f(i), f(s)), f(i) BETWEEN f(1) AND f('q'::text), f(i) IN (f(1), 5) FROM t LIMIT 1;
--> {1,2}|(1,2)|t|t
SELECT * FROM generate_series(f(1), f('q'::text)) g;
--> 1
--> 2
SELECT * FROM (VALUES (f(1), f('q'::text))) z;
--> 1|2
INSERT INTO u SELECT f(i) FROM t;
MERGE INTO t USING (SELECT 12 AS i) q ON f(q.i) = f(t.i) AND t.i = q.i WHEN MATCHED AND f(t.s) = 2 THEN UPDATE SET s = f(t.i)::text || f(t.s);
SELECT s FROM t WHERE i = 12;
--> 12
DELETE FROM t WHERE f(i) = 1 AND f(s) = 2 RETURNING i;
--> 3
--> 3
--> 12
ALTER TABLE t ADD CONSTRAINT q CHECK (f(s) = 2);
SELECT x, f(x) OVER () FROM (SELECT 1) z(x);
--> ERROR 42809: OVER specified, but f is not a window function nor an aggregate function
SELECT count(*) OVER (PARTITION BY f(x) ORDER BY f(x::text)) FROM (SELECT 1) z(x);
--> 1
WITH a AS (SELECT f(1) AS q) SELECT f(q) FROM a;
--> 1
BEGIN;
DECLARE c CURSOR FOR SELECT f('x'::text);
FETCH c;
--> 2
COMMIT;
VALUES (f(1)), (f('a'::text));
--> 1
--> 2
SELECT 1 ORDER BY f(1);
--> 1
SELECT 1 LIMIT f(1);
--> 1
SELECT 1 OFFSET f('x'::text);
CREATE TABLE cta AS SELECT f(1) AS a, f('x'::text) AS b;
SELECT * FROM cta;
--> 1|2

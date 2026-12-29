CREATE TYPE pt AS (x int, y int);
CREATE TYPE addr AS (street text, city text, at pt);
CREATE TABLE t (id int, pts pt[], homes addr[]);
INSERT INTO t VALUES (1, ARRAY[ROW(1,2),ROW(3,4)]::pt[], ARRAY[ROW('a','b',ROW(5,6)), NULL]::addr[]), (2, '{}', NULL), (3, ARRAY[NULL::pt], NULL);
SELECT * FROM unnest(ARRAY[ROW(1,2)::pt, ROW(3,4)::pt]);
--> 1|2
--> 3|4
SELECT * FROM unnest(ARRAY[ROW(1,2)::pt, ROW(3,4)::pt]) AS q;
--> 1|2
--> 3|4
SELECT q FROM unnest(ARRAY[ROW(1,2)::pt, ROW(3,4)::pt]) AS q;
--> (1,2)
--> (3,4)
SELECT q.x, q.y FROM unnest('{"(1,2)","(3,4)"}'::pt[]) AS q;
--> 1|2
--> 3|4
SELECT a, b FROM unnest('{"(1,2)","(3,4)"}'::pt[]) AS q (a, b);
--> 1|2
--> 3|4
SELECT a, y FROM unnest('{"(1,2)","(3,4)"}'::pt[]) AS q (a);
--> 1|2
--> 3|4
SELECT * FROM unnest('{"(1,2)","(3,4)"}'::pt[]) WITH ORDINALITY;
--> 1|2|1
--> 3|4|2
SELECT * FROM unnest('{"(1,2)","(3,4)"}'::pt[]) WITH ORDINALITY AS q (a, b, n);
--> 1|2|1
--> 3|4|2
SELECT x, ordinality FROM unnest('{"(1,2)","(3,4)"}'::pt[]) WITH ORDINALITY AS q;
--> 1|1
--> 3|2
SELECT id, x, y FROM t, unnest(pts) ORDER BY 1, 2;
--> 1|1|2
--> 1|3|4
--> 3|NULL|NULL
SELECT id, q.* FROM t LEFT JOIN unnest(pts) AS q ON true ORDER BY 1, 2;
--> 1|1|2
--> 1|3|4
--> 2|NULL|NULL
--> 3|NULL|NULL
SELECT id, q FROM t LEFT JOIN unnest(pts) AS q ON true ORDER BY 1, q;
--> 1|(1,2)
--> 1|(3,4)
--> 2|NULL
--> 3|(,)
SELECT id, city, (at).x FROM t CROSS JOIN LATERAL unnest(homes) ORDER BY 1, 2;
--> 1|b|5
--> 1|NULL|NULL
SELECT id, h.city, (h.at).y FROM t CROSS JOIN LATERAL unnest(homes) AS h ORDER BY 1, 2;
--> 1|b|6
--> 1|NULL|NULL
SELECT * FROM unnest(ARRAY[ROW(1,2)::pt], ARRAY['a','b']);
--> 1|2|a
--> NULL|NULL|b
SELECT * FROM unnest(ARRAY['a','b'], ARRAY[ROW(1,2)::pt]) AS q (l, m, n);
--> a|1|2
--> b|NULL|NULL
SELECT * FROM unnest((SELECT pts FROM t WHERE id = 1));
--> 1|2
--> 3|4
SELECT x FROM unnest((SELECT array_agg(p) FROM (SELECT unnest(pts) AS p FROM t) q));
--> 1
--> 3
--> NULL
SELECT x + 1 AS z FROM unnest(array_append(ARRAY[ROW(1,2)::pt], ROW(8,9)::pt)) WHERE y > 1 ORDER BY x DESC;
--> 9
--> 2
INSERT INTO t (id) SELECT x FROM unnest(ARRAY[ROW(11,2)::pt, ROW(12,4)::pt]);
SELECT id FROM t ORDER BY id;
--> 1
--> 2
--> 3
--> 11
--> 12
CREATE VIEW v AS SELECT id, x, y FROM t, unnest(pts);
SELECT * FROM v ORDER BY 1, 2;
--> 1|1|2
--> 1|3|4
--> 3|NULL|NULL
CREATE TABLE u AS SELECT * FROM unnest(ARRAY[ROW(1,2)::pt, ROW(3,4)::pt]);
WITH w AS (SELECT * FROM unnest(ARRAY[ROW(1,2)::pt, ROW(3,4)::pt])) SELECT sum(x), sum(y) FROM w;
--> 4|6
SELECT count(*), max(q.x) FROM unnest(ARRAY[ROW(1,2)::pt, ROW(3,4)::pt]) q GROUP BY q.x > 1 ORDER BY 2;
--> 1|1
--> 1|3
UPDATE t SET id = q.y FROM unnest(ARRAY[ROW(11,20)::pt]) q WHERE t.id = q.x RETURNING t.id;
--> 20
SELECT to_jsonb(q) FROM unnest(ARRAY[ROW(1,2)::pt]) q;
--> {"x": 1, "y": 2}
SELECT a.x, b.y FROM unnest(ARRAY[ROW(1,2)::pt]) a JOIN unnest(ARRAY[ROW(1,3)::pt]) b USING (x);
--> 1|3
SELECT EXISTS (SELECT 1 FROM unnest(pts) p WHERE p.x = 3) FROM t WHERE id < 4 ORDER BY id;
--> t
--> f
--> f
SELECT id FROM t WHERE 3 IN (SELECT p.x FROM unnest(t.pts) p);
--> 1

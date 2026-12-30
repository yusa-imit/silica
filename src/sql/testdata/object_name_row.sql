CREATE TABLE lg (kind text, rel regclass);
CREATE TABLE w (id int);
INSERT INTO lg VALUES ('a', 'w');
WITH x AS (INSERT INTO lg VALUES ('b', 'lg') RETURNING rel) SELECT rel, rel::oid = 'lg'::regclass::oid FROM x;
--> lg|t
WITH x AS (UPDATE lg SET kind = 'c' WHERE kind = 'b' RETURNING *) SELECT rel, rel = 'lg'::regclass, x FROM x;
--> lg|t|(c,lg)
INSERT INTO lg VALUES ('a', 'w') RETURNING *;
--> a|w
INSERT INTO lg VALUES ('a', 'w') RETURNING lg.*, 1 AS one, lg;
--> a|w|1|(a,w)
UPDATE lg SET rel = 'lg' FROM w RIGHT JOIN (SELECT 'w'::regclass AS rel, 1 AS n) q ON true WHERE lg.rel = q.rel RETURNING *;
--> a|lg|NULL|w|1
--> a|lg|NULL|w|1
--> a|lg|NULL|w|1
DELETE FROM lg WHERE kind = 'c' RETURNING *, rel;
--> c|lg|lg
CREATE TYPE pair AS (a regclass, b int);
CREATE TABLE ps (p pair);
INSERT INTO ps VALUES (ROW('w', 1)) RETURNING p, (p).a, (p).*;
--> (w,1)|w|w|1
SELECT p, (p).a, (p).*, to_json(p), p::text FROM ps;
--> (w,1)|w|w|1|{"a":"w","b":1}|(w,1)
SELECT row_to_json(q) FROM (SELECT 'w'::regclass AS r, ARRAY['w'::regclass] AS rs, 1 AS n) q;
--> {"r":"w","rs":["w"],"n":1}
SELECT q, q.*, ROW(q.*), ROW(q.r, 1), ROW(ROW(q.r)) FROM (SELECT 'w'::regclass AS r, 1 AS n) q;
--> (w,1)|w|1|(w,1)|(w,1)|("(w)")
SELECT q::text, 'x' || q::text, concat(q, 1), format('%s', q), to_jsonb(q), json_agg(q), json_build_object('a', q) FROM (SELECT 'w'::regclass AS r, 1 AS n) q GROUP BY q.*;
--> (w,1)|x(w,1)|(w,1)1|(w,1)|{"n": 1, "r": "w"}|[{"r":"w","n":1}]|{"a" : {"r":"w","n":1}}
SELECT DISTINCT q FROM (SELECT 'w'::regclass AS r, 1 AS n) q;
--> (w,1)
SELECT q FROM (SELECT rel, count(*) FROM lg GROUP BY rel) q ORDER BY q;
--> (lg,3)
SELECT q.t, q FROM w RIGHT JOIN (SELECT 'w'::regclass AS t) q ON true;
--> w|(w)
SELECT w, q.t FROM w LEFT JOIN (SELECT 'w'::regclass AS t) q ON true;
DO $$ DECLARE r record; t text; j json; BEGIN SELECT 'w'::regclass AS a, 1 AS b INTO r; RAISE NOTICE '%', r; t := r; RAISE NOTICE '%', t; t := r.a; RAISE NOTICE '% %', t, r.a; j := row_to_json(r); RAISE NOTICE '%', j; j := to_json(r); RAISE NOTICE '% %', j, r::text; EXECUTE 'SELECT ''lg''::regclass AS a, 2 AS b' INTO r; RAISE NOTICE '% %', r, r.a; EXECUTE 'SELECT ''lg''::regclass' INTO t; RAISE NOTICE '%', t; END $$;
--> NOTICE: (w,1)
--> NOTICE: (w,1)
--> NOTICE: w w
--> NOTICE: {"a":"w","b":1}
--> NOTICE: {"a":"w","b":1} (w,1)
--> NOTICE: (lg,2) lg
--> NOTICE: lg
CREATE FUNCTION f() RETURNS TABLE (a regclass, b text) LANGUAGE plpgsql AS $$ BEGIN a := 'w'; b := a; RETURN NEXT; RETURN QUERY SELECT 'lg'::regclass, 'x'; END $$;
SELECT * FROM f();
--> w|w
--> lg|x
SELECT f();
--> (w,w)
--> (lg,x)
SELECT row_to_json(f) FROM f();
--> {"a":"w","b":"w"}
--> {"a":"lg","b":"x"}
SELECT f, a FROM f() f;
--> (w,w)|w
--> (lg,x)|lg
PREPARE q AS SELECT $1::regclass, $1::regclass::text;
EXECUTE q('w');
--> w|w
CREATE TABLE copy_of AS SELECT * FROM lg;
SELECT * FROM copy_of;
--> a|lg
--> a|lg
--> a|lg
CREATE TABLE lg2 (t text, u varchar(3), ts text[]);
INSERT INTO lg2 SELECT 'w'::regclass, 'w'::regclass, ARRAY['w'::regclass];
INSERT INTO lg2 VALUES ('w'::regclass, 'w'::regclass, ARRAY['w'::regclass]);
SELECT * FROM lg2;
--> w|w|{w}
--> w|w|{w}

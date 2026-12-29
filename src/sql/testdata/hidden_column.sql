CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, s TEXT);
INSERT INTO t VALUES (1, 5, 'x'), (2, 5, 'y'), (3, 6, 'z') RETURNING ctid, id, xmax, xmax = 0 AS is_new;
--> (0,1)|1|0|t
--> (0,2)|2|0|t
--> (0,3)|3|0|t
SELECT ctid, * FROM t ORDER BY id;
--> (0,1)|1|5|x
--> (0,2)|2|5|y
--> (0,3)|3|6|z
SELECT t.*, ctid FROM t ORDER BY id;
--> 1|5|x|(0,1)
--> 2|5|y|(0,2)
--> 3|6|z|(0,3)
SELECT * FROM t WHERE ctid = '(0,2)';
--> 2|5|y
SELECT * FROM t WHERE ctid = '(0,2)'::tid;
--> 2|5|y
SELECT * FROM t WHERE '(0,2)' = ctid;
--> 2|5|y
SELECT id FROM t WHERE ctid IN ('(0,1)', '(0,3)', '(0,3)', '(9,9)', '(0,0)', NULL) ORDER BY id;
--> 1
--> 3
SELECT id FROM t WHERE ctid = ANY('{"(0,1)","(0,3)"}'::tid[]) ORDER BY id;
--> 1
--> 3
SELECT id FROM t WHERE ctid = ANY('{"(0,1)","(0,3)"}') ORDER BY id;
--> 1
--> 3
SELECT id FROM t WHERE ctid = ANY(ARRAY(SELECT ctid FROM t WHERE a = 5 ORDER BY id LIMIT 1));
--> 1
SELECT id FROM t WHERE ctid = '(0,3)' AND a = 5;
SELECT id FROM t WHERE ctid = '(0,3)' OR ctid = '(0,1)' ORDER BY id;
--> 1
--> 3
SELECT id FROM t WHERE ctid = '(0,3)' OR id = 2 ORDER BY id;
--> 2
--> 3
SELECT id FROM t WHERE ctid = NULL;
SELECT id FROM t WHERE ctid > '(0,1)' AND ctid <= '(0,3)' ORDER BY ctid;
--> 2
--> 3
SELECT id FROM t WHERE ctid BETWEEN '(0,2)' AND '(1,1)' ORDER BY id;
--> 2
--> 3
SELECT id FROM t WHERE ctid = (SELECT max(ctid) FROM t);
--> 3
SELECT id FROM t ORDER BY ctid DESC;
--> 3
--> 2
--> 1
SELECT max(ctid), min(ctid), count(DISTINCT ctid) FROM t;
--> (0,3)|(0,1)|3
SELECT array_agg(ctid::text ORDER BY id) FROM t;
--> {"(0,1)","(0,2)","(0,3)"}
SELECT row_number() OVER (ORDER BY ctid DESC), id FROM t ORDER BY id;
--> 3|1
--> 2|2
--> 1|3
SELECT tableoid::regclass, count(*) FROM t GROUP BY 1;
--> t|3
SELECT t.tableoid::regclass, t.ctid::text, cmin, cmax, xmax FROM t WHERE t.id = 2;
--> t|(0,2)|0|0|0
SELECT xmin = xmin AS same, xmin::text ~ '^\d+$' AS is_number, xmin::text::xid = xmin AS is_xid FROM t LIMIT 1;
--> t|t|t
SELECT pg_typeof(ctid), pg_typeof(xmin), pg_typeof(tableoid), pg_typeof(cmin) FROM t LIMIT 1;
--> tid|xid|oid|cid
SELECT coalesce(ctid, '(0,0)'), CASE WHEN id = 1 THEN ctid END, nullif(ctid, '(0,2)') FROM t ORDER BY id;
--> (0,1)|(0,1)|(0,1)
--> (0,2)|NULL|NULL
--> (0,3)|NULL|(0,3)
SELECT t FROM t WHERE ctid IS NOT NULL ORDER BY id;
--> (1,5,x)
--> (2,5,y)
--> (3,6,z)
SELECT to_jsonb(t) FROM t WHERE ctid = '(0,1)';
--> {"a": 5, "s": "x", "id": 1}
SELECT ctid || 'x', format('%s', ctid), quote_literal(ctid), split_part(ctid::text, ',', 1) FROM t WHERE id = 2;
--> (0,2)x|(0,2)|'(0,2)'|(0
SELECT '( 3, 7)'::tid, '(-1,0)'::tid, '(1,2)'::tid < '(1,10)', NULL::tid IS NULL;
--> (3,7)|(4294967295,0)|t|t
SELECT 'x'::tid;
--> ERROR 22P02: invalid input syntax for type tid: "x"
SELECT '(1,2'::tid;
--> ERROR 22P02: invalid input syntax for type tid: "(1,2"
SELECT '(1,65536)'::tid;
--> ERROR 22P02: invalid input syntax for type tid: "(1,65536)"
SELECT id FROM t WHERE ctid = 'x';
--> ERROR 22P02: invalid input syntax for type tid: "x"
SELECT '5'::xid, '5'::cid, '5'::xid = '5'::xid;
--> 5|5|t
CREATE TABLE u (id INTEGER, b INTEGER);
INSERT INTO u VALUES (1, 10), (2, 20), (20, 200);
SELECT ctid FROM t, u;
--> ERROR 42702: column reference "ctid" is ambiguous
SELECT ctid FROM t, t v;
--> ERROR 42702: column reference "ctid" is ambiguous
SELECT t.id, u.id FROM t JOIN u ON t.ctid = u.ctid ORDER BY 1;
--> 1|1
--> 2|2
--> 3|20
SELECT t.id, u.ctid, u.tableoid::regclass, u.xmin IS NULL AS is_missing FROM t LEFT JOIN u ON t.id = u.id ORDER BY 1;
--> 1|(0,1)|u|f
--> 2|(0,2)|u|f
--> 3|NULL|NULL|t
SELECT to_json(u), u.ctid FROM t LEFT JOIN u ON u.id = t.id ORDER BY t.id;
--> {"id":1,"b":10}|(0,1)
--> {"id":2,"b":20}|(0,2)
--> NULL|NULL
SELECT * FROM t NATURAL JOIN u WHERE t.ctid = u.ctid ORDER BY id;
--> 1|5|x|10
--> 2|5|y|20
SELECT id, t.ctid FROM t JOIN u USING (id) ORDER BY id;
--> 1|(0,1)
--> 2|(0,2)
SELECT u.ctid, x.n FROM u, LATERAL (SELECT count(*) AS n FROM t WHERE t.ctid > u.ctid) x ORDER BY 1;
--> (0,1)|2
--> (0,2)|1
--> (0,3)|0
SELECT (SELECT v.id FROM t v WHERE v.ctid = t.ctid) FROM t ORDER BY 1;
--> 1
--> 2
--> 3
SELECT * FROM (SELECT * FROM t) q WHERE ctid = '(0,1)';
--> ERROR 42703: column "ctid" does not exist
SELECT q.ctid, id FROM (SELECT ctid, id FROM t) q ORDER BY id;
--> (0,1)|1
--> (0,2)|2
--> (0,3)|3
SELECT ctid FROM (VALUES (1)) v(x);
--> ERROR 42703: column "ctid" does not exist
SELECT ctid FROM generate_series(1, 2) g;
--> ERROR 42703: column "ctid" does not exist
SELECT nix.ctid FROM t;
--> ERROR 42P01: missing FROM-clause entry for table "nix"
WITH x AS (SELECT ctid, id FROM u) SELECT x.id FROM x JOIN u ON u.ctid = x.ctid ORDER BY 1;
--> 1
--> 2
--> 20
WITH x AS (SELECT * FROM u) SELECT ctid FROM x;
--> ERROR 42703: column "ctid" does not exist
SELECT id, count(*) FROM u GROUP BY id, ctid ORDER BY ctid;
--> 1|1
--> 2|1
--> 20|1
UPDATE t SET s = 'q' WHERE ctid = '(0,3)' RETURNING tableoid::regclass, xmax, id, s;
--> t|0|3|q
UPDATE t SET s = 'j' FROM u WHERE t.id = u.id AND t.ctid <> '(7,7)' AND u.ctid = '(0,1)' RETURNING t.*, u.ctid, t.tableoid::regclass;
--> 1|5|j|(0,1)|t
UPDATE t SET s = 'j' FROM u WHERE t.id = u.id AND u.ctid = '(0,2)' RETURNING *;
--> 2|5|j|2|20
UPDATE u SET b = b + 1 WHERE id = 20 AND xmin = (SELECT xmin FROM u WHERE id = 20) RETURNING b;
--> 201
UPDATE u SET b = b + 1 WHERE id = 20 AND xmin = '1' RETURNING b;
INSERT INTO t VALUES (3, 1, 'n'), (4, 1, 'm') ON CONFLICT (id) DO UPDATE SET s = excluded.s RETURNING id, s, (xmax = 0) AS inserted, xmax::text = '0' AS same;
--> 3|n|f|f
--> 4|m|t|t
INSERT INTO t VALUES (4, 1, 'm') ON CONFLICT DO NOTHING RETURNING ctid;
INSERT INTO t AS q VALUES (4, 1, 'v') ON CONFLICT (id) DO UPDATE SET s = excluded.s WHERE q.xmin IS NOT NULL AND q.tableoid = 't'::regclass RETURNING *;
--> 4|1|v
SELECT id, a, s FROM t ORDER BY id;
--> 1|5|j
--> 2|5|j
--> 3|6|n
--> 4|1|v
TRUNCATE t;
INSERT INTO t SELECT g, g % 3, 's' || g FROM generate_series(1, 9) g;
DELETE FROM t WHERE ctid = ANY(ARRAY(SELECT ctid FROM t WHERE a = 2 ORDER BY id LIMIT 1)) RETURNING id;
--> 2
DELETE FROM t WHERE ctid IN (SELECT ctid FROM t ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED) RETURNING *;
--> 1|1|s1
DELETE FROM t x USING t y WHERE x.ctid < y.ctid AND x.a = y.a AND x.a = 1 RETURNING x.id, y.id;
--> 4|7
SELECT id FROM t ORDER BY id;
--> 3
--> 5
--> 6
--> 7
--> 8
--> 9
BEGIN;
DELETE FROM t WHERE ctid NOT IN (SELECT min(ctid) FROM t GROUP BY a);
SELECT id FROM t ORDER BY id;
--> 3
--> 5
--> 7
ROLLBACK;
BEGIN;
DELETE FROM t WHERE ctid IN (SELECT ctid FROM (SELECT ctid, row_number() OVER (PARTITION BY a ORDER BY ctid) AS rn FROM t) q WHERE rn > 1);
SELECT id FROM t ORDER BY id;
--> 3
--> 5
--> 7
ROLLBACK;
BEGIN;
DELETE FROM t WHERE EXISTS (SELECT 1 FROM t b WHERE b.a = t.a AND b.ctid < t.ctid);
SELECT id FROM t ORDER BY id;
--> 3
--> 5
--> 7
ROLLBACK;
BEGIN;
DELETE FROM t x WHERE x.ctid <> (SELECT max(y.ctid) FROM t y WHERE x.a = y.a);
SELECT id FROM t ORDER BY id;
--> 7
--> 8
--> 9
ROLLBACK;
WITH doomed AS (SELECT ctid FROM t WHERE a = 0 ORDER BY id LIMIT 1) DELETE FROM t USING doomed WHERE t.ctid = doomed.ctid RETURNING t.id;
--> 3
WITH x AS (UPDATE u SET b = b + 1 WHERE id = 20 RETURNING ctid, id, b) SELECT id, b, ctid IS NOT NULL AS has_place FROM x;
--> 20|202|t
WITH x AS (INSERT INTO u VALUES (30, 1), (31, 2) RETURNING ctid, id) SELECT id, ctid IS NOT NULL AS has_place FROM x ORDER BY id;
--> 30|t
--> 31|t
DO $$ DECLARE r record; n integer := 0; BEGIN FOR r IN SELECT ctid, * FROM t WHERE id > 7 LOOP DELETE FROM t WHERE ctid = r.ctid; n := n + 1; END LOOP; RAISE NOTICE 'deleted %', n; END $$;
--> NOTICE: deleted 2
SELECT id FROM t ORDER BY id;
--> 5
--> 6
--> 7
CREATE FUNCTION places() RETURNS SETOF integer LANGUAGE sql AS $$ SELECT id FROM t WHERE ctid IS NOT NULL ORDER BY ctid $$;
SELECT places();
--> 5
--> 6
--> 7
CREATE VIEW v AS SELECT * FROM t;
SELECT ctid FROM v;
--> ERROR 42703: column "ctid" does not exist
CREATE VIEW w AS SELECT ctid AS place, id FROM u;
SELECT id, pg_typeof(place), place FROM w WHERE id < 3 ORDER BY id;
--> 1|tid|(0,1)
--> 2|tid|(0,2)
CREATE TABLE copied AS SELECT ctid AS place, tableoid AS number FROM u WHERE id < 3;
INSERT INTO copied (place) VALUES ('(7,8)');
INSERT INTO copied (place) VALUES ('nix');
--> ERROR 22P02: invalid input syntax for type tid: "nix"
UPDATE copied SET place = '(8,9)' WHERE place = '(7,8)';
SELECT place, number::regclass FROM copied ORDER BY copied.place;
--> (0,1)|u
--> (0,2)|u
--> (8,9)|NULL
CREATE TEMP TABLE tt (x INTEGER);
INSERT INTO tt VALUES (1) RETURNING ctid, tableoid::regclass, x;
--> (0,1)|tt|1
BEGIN;
INSERT INTO tt VALUES (2) RETURNING cmin, cmax;
--> 0|0
INSERT INTO tt VALUES (3) RETURNING cmin, cmax;
--> 1|1
SELECT x, cmin FROM tt WHERE x > 1 ORDER BY x;
--> 2|0
--> 3|1
SELECT count(*) FROM (SELECT xmin::text FROM tt GROUP BY xmin) q;
--> 2
COMMIT;
CREATE MATERIALIZED VIEW mv AS SELECT id FROM u WHERE id < 3 ORDER BY id;
SELECT ctid, tableoid::regclass, id FROM mv ORDER BY id;
--> (0,1)|mv|1
--> (0,2)|mv|2
PREPARE p AS SELECT id FROM u WHERE ctid = $1;
EXECUTE p('(0,2)');
--> 2
EXECUTE p('nix');
--> ERROR 22P02: invalid input syntax for type tid: "nix"
PREPARE q(tid[]) AS SELECT id FROM u WHERE ctid = ANY($1) ORDER BY id;
EXECUTE q('{"(0,2)","(0,1)"}');
--> 1
--> 2
SELECT relname, tableoid::regclass FROM pg_class WHERE oid = 't'::regclass;
--> t|pg_class
SELECT oid::regtype, typname, typlen, typarray::regtype FROM pg_type WHERE typname IN ('tid', 'xid', 'cid') ORDER BY oid;
--> tid|tid|6|tid[]
--> xid|xid|4|xid[]
--> cid|cid|4|cid[]
CREATE TABLE bad (ctid INTEGER);
--> ERROR 42701: column name "ctid" conflicts with a system column name
CREATE TABLE bad (id INTEGER, xmin INTEGER);
--> ERROR 42701: column name "xmin" conflicts with a system column name
CREATE TABLE bad AS SELECT ctid FROM t;
--> ERROR 42701: column name "ctid" conflicts with a system column name
ALTER TABLE t ADD COLUMN tableoid INTEGER;
--> ERROR 42701: column name "tableoid" conflicts with a system column name
ALTER TABLE t RENAME COLUMN a TO cmax;
--> ERROR 42701: column name "cmax" conflicts with a system column name
CREATE INDEX ON t (ctid);
--> ERROR 0A000: index creation on system columns is not supported
UPDATE t SET ctid = '(0,1)';
--> ERROR 0A000: cannot assign to system column "ctid"
INSERT INTO t (ctid) VALUES ('(0,1)');
--> ERROR 42703: column "ctid" of relation "t" does not exist
DROP VIEW w, v;
DROP MATERIALIZED VIEW mv;
DROP TABLE t, u, copied, tt;

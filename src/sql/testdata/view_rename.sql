-- Views of all kinds of queries before and after new columns and new names of their tables.
CREATE TABLE t (id int PRIMARY KEY, n int, s text, at timestamptz);
INSERT INTO t VALUES (1, 10, 'a', '2024-01-01 00:00Z'), (2, 20, 'b', '2024-02-01 00:00Z'), (3, 20, 'b', NULL);
CREATE TABLE u (id int, t_id int, v text);
INSERT INTO u VALUES (1, 1, 'x'), (2, 2, 'y'), (7, 2, 'z');
CREATE TABLE "Big one" ("Key" int, "select" text, "a""b" int);
INSERT INTO "Big one" VALUES (1, 'q', 5);
CREATE VIEW nat AS SELECT * FROM t NATURAL JOIN u;
CREATE VIEW natl AS SELECT s, v FROM t NATURAL LEFT JOIN u ORDER BY s, v;
CREATE VIEW nat0 AS SELECT * FROM (SELECT 1 AS a) AS x NATURAL JOIN (SELECT 2 AS b) AS y;
CREATE VIEW us AS SELECT id, t.n, u.v FROM t JOIN u USING (id) WHERE t.id > 0 ORDER BY id;
CREATE VIEW usx AS SELECT x.*, y.* FROM t AS x LEFT JOIN u AS y USING (id) ORDER BY x.id;
--> ERROR 42701: column "id" specified more than once
CREATE VIEW win AS SELECT id, row_number() OVER (PARTITION BY s ORDER BY n DESC, id) AS r, sum(n) OVER w AS total, max(n) FILTER (WHERE s = 'b') OVER w FROM t WINDOW w AS (ORDER BY id) ORDER BY id;
CREATE VIEW agg AS SELECT s, count(*), sum(n) FILTER (WHERE id > 1), string_agg(s, ',' ORDER BY id DESC), percentile_cont(0.5) WITHIN GROUP (ORDER BY n) FROM t GROUP BY s HAVING min(n) > 0 ORDER BY s;
CREATE VIEW sets AS SELECT s, n, sum(id) FROM t GROUP BY GROUPING SETS ((s), (n), ()) ORDER BY s, n;
CREATE VIEW cor AS SELECT id, (SELECT v FROM u WHERE t_id = t.id ORDER BY v LIMIT 1) FROM t WHERE EXISTS (SELECT 1 FROM u WHERE t_id = n / 10) ORDER BY id;
CREATE VIEW lat AS SELECT * FROM t, LATERAL (SELECT v, n + 1 AS more FROM u WHERE u.t_id = t.id) AS q ORDER BY 1, 5;
CREATE VIEW rec AS WITH RECURSIVE r (a, b) AS (SELECT id, n FROM t WHERE id = 1 UNION ALL SELECT id, n + b FROM r JOIN t ON id = a + 1) SELECT * FROM r;
CREATE VIEW uni AS SELECT n, s FROM t UNION SELECT id, v FROM u ORDER BY n, s;
CREATE VIEW di AS SELECT DISTINCT ON (s) s, id FROM t ORDER BY s, id DESC;
CREATE VIEW casts AS SELECT n::text, CASE WHEN n > 10 THEN s ELSE s END, coalesce(n, 0), at AT TIME ZONE 'UTC', (id), -n AS a, n IN (10, 30) AS b, n BETWEEN 1 AND id * 10 AS c, ARRAY[n, id], ARRAY(SELECT n FROM t AS i WHERE i.id <= t.id ORDER BY n), extract(year FROM at) FROM t ORDER BY id;
--> ERROR 42701: column "array" specified more than once
CREATE VIEW self AS SELECT a.n, b.n AS m FROM t a JOIN t b ON a.id = b.id - 1 AND a.n <= b.n ORDER BY a.id;
CREATE VIEW big AS SELECT * FROM "Big one";
CREATE VIEW big2 AS SELECT "Key", b."select" FROM "Big one" AS b;
CREATE VIEW al AS SELECT * FROM t AS a (x, y);
CREATE VIEW al2 AS SELECT x, s FROM t AS a (x, y);
CREATE VIEW ov AS SELECT * FROM us;
CREATE VIEW js AS SELECT to_json(q) FROM (SELECT n, s FROM t ORDER BY id) AS q;
CREATE VIEW vals AS SELECT * FROM t WHERE (n, s) IN (VALUES (10, 'a'), (20, 'c'));
CREATE VIEW tab AS TABLE t;
CREATE VIEW ord AS SELECT id AS n, n AS id FROM t ORDER BY n DESC, id;
CREATE VIEW ord2 AS SELECT id AS n, n AS id FROM t ORDER BY n + 0 DESC, id;
CREATE VIEW grp AS SELECT n AS k, count(*) FROM t GROUP BY k ORDER BY k;
CREATE VIEW grp2 AS SELECT n % 20 AS n, count(*) FROM t GROUP BY n ORDER BY 1, 2;
ALTER TABLE t ADD COLUMN v text DEFAULT 'new';
ALTER TABLE u ADD COLUMN n int DEFAULT 99;
ALTER TABLE u ADD COLUMN s text DEFAULT 'new';
ALTER TABLE t ADD COLUMN t_id int DEFAULT 1;
SELECT * FROM nat;
--> 1|10|a|2024-01-01 00:00:00+00|1|x
--> 2|20|b|2024-02-01 00:00:00+00|2|y
SELECT * FROM natl;
--> a|x
--> b|y
--> b|NULL
SELECT * FROM nat0;
--> 1|2
SELECT * FROM us;
--> 1|10|x
--> 2|20|y
SELECT * FROM usx;
--> ERROR 42P01: relation "usx" does not exist
SELECT * FROM win;
--> 1|1|10|NULL
--> 2|1|30|20
--> 3|2|50|20
SELECT * FROM agg;
--> a|1|NULL|a|10
--> b|2|40|b,b|20
SELECT * FROM sets;
--> a|NULL|1
--> b|NULL|5
--> NULL|10|1
--> NULL|20|5
--> NULL|NULL|6
SELECT * FROM cor;
--> 1|x
--> 2|y
--> 3|NULL
SELECT * FROM lat;
--> 1|10|a|2024-01-01 00:00:00+00|x|11
--> 2|20|b|2024-02-01 00:00:00+00|y|21
--> 2|20|b|2024-02-01 00:00:00+00|z|21
SELECT * FROM rec;
--> 1|10
--> 2|30
--> 3|50
SELECT * FROM uni;
--> 1|x
--> 2|y
--> 7|z
--> 10|a
--> 20|b
SELECT * FROM di;
--> a|1
--> b|3
SELECT * FROM casts;
--> ERROR 42P01: relation "casts" does not exist
SELECT * FROM self;
--> 10|20
--> 20|20
SELECT * FROM big;
--> 1|q|5
SELECT * FROM big2;
--> 1|q
SELECT * FROM al;
--> 1|10|a|2024-01-01 00:00:00+00
--> 2|20|b|2024-02-01 00:00:00+00
--> 3|20|b|NULL
SELECT * FROM al2;
--> 1|a
--> 2|b
--> 3|b
SELECT * FROM ov;
--> 1|10|x
--> 2|20|y
SELECT * FROM js;
--> {"n":10,"s":"a"}
--> {"n":20,"s":"b"}
--> {"n":20,"s":"b"}
SELECT * FROM vals;
--> 1|10|a|2024-01-01 00:00:00+00
SELECT * FROM tab;
--> 1|10|a|2024-01-01 00:00:00+00
--> 2|20|b|2024-02-01 00:00:00+00
--> 3|20|b|NULL
SELECT * FROM ord;
--> 3|20
--> 2|20
--> 1|10
SELECT * FROM ord2;
--> 2|20
--> 3|20
--> 1|10
SELECT * FROM grp;
--> 10|1
--> 20|2
SELECT * FROM grp2;
--> 0|2
--> 10|1
ALTER TABLE t RENAME COLUMN n TO "Amount";
ALTER TABLE t RENAME COLUMN id TO nr;
ALTER TABLE t RENAME COLUMN s TO letter;
ALTER TABLE t RENAME COLUMN at TO moment;
ALTER TABLE t RENAME TO items;
ALTER TABLE u RENAME COLUMN id TO nr;
ALTER TABLE u RENAME TO t;
ALTER TABLE "Big one" RENAME COLUMN "Key" TO key;
ALTER TABLE "Big one" RENAME COLUMN "select" TO "from";
ALTER TABLE "Big one" RENAME TO big_one;
SELECT * FROM nat;
--> 1|10|a|2024-01-01 00:00:00+00|1|x
--> 2|20|b|2024-02-01 00:00:00+00|2|y
SELECT * FROM natl;
--> a|x
--> b|y
--> b|NULL
SELECT * FROM nat0;
--> 1|2
SELECT * FROM us;
--> 1|10|x
--> 2|20|y
SELECT * FROM usx;
--> ERROR 42P01: relation "usx" does not exist
SELECT * FROM win;
--> 1|1|10|NULL
--> 2|1|30|20
--> 3|2|50|20
SELECT * FROM agg;
--> a|1|NULL|a|10
--> b|2|40|b,b|20
SELECT * FROM sets;
--> a|NULL|1
--> b|NULL|5
--> NULL|10|1
--> NULL|20|5
--> NULL|NULL|6
SELECT * FROM cor;
--> 1|x
--> 2|y
--> 3|NULL
SELECT * FROM lat;
--> 1|10|a|2024-01-01 00:00:00+00|x|11
--> 2|20|b|2024-02-01 00:00:00+00|y|21
--> 2|20|b|2024-02-01 00:00:00+00|z|21
SELECT * FROM rec;
--> 1|10
--> 2|30
--> 3|50
SELECT * FROM uni;
--> 1|x
--> 2|y
--> 7|z
--> 10|a
--> 20|b
SELECT * FROM di;
--> a|1
--> b|3
SELECT * FROM casts;
--> ERROR 42P01: relation "casts" does not exist
SELECT * FROM self;
--> 10|20
--> 20|20
SELECT * FROM big;
--> 1|q|5
SELECT * FROM big2;
--> 1|q
SELECT * FROM al;
--> 1|10|a|2024-01-01 00:00:00+00
--> 2|20|b|2024-02-01 00:00:00+00
--> 3|20|b|NULL
SELECT * FROM al2;
--> 1|a
--> 2|b
--> 3|b
SELECT * FROM ov;
--> 1|10|x
--> 2|20|y
SELECT * FROM js;
--> {"n":10,"s":"a"}
--> {"n":20,"s":"b"}
--> {"n":20,"s":"b"}
SELECT * FROM vals;
--> 1|10|a|2024-01-01 00:00:00+00
SELECT * FROM tab;
--> 1|10|a|2024-01-01 00:00:00+00
--> 2|20|b|2024-02-01 00:00:00+00
--> 3|20|b|NULL
SELECT * FROM ord;
--> 3|20
--> 2|20
--> 1|10
SELECT * FROM ord2;
--> 2|20
--> 3|20
--> 1|10
SELECT * FROM grp;
--> 10|1
--> 20|2
SELECT * FROM grp2;
--> 0|2
--> 10|1

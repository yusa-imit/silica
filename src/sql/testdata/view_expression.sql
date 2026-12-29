-- Views whose queries name columns in expressions of all kinds. See `answer_file_test.zig`.
CREATE TABLE t (id int PRIMARY KEY, n int, s text);
INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b');
CREATE SCHEMA app;
CREATE TABLE app.t (id int, w text);
INSERT INTO app.t VALUES (1, 'app');
CREATE VIEW two AS SELECT * FROM t JOIN app.t AS o USING (id);
CREATE VIEW two2 AS SELECT o.w, t.n FROM app.t AS o, t WHERE o.id = t.id;
CREATE VIEW fn AS SELECT x.*, t.s FROM t, generate_series(1, n / 10) AS x ORDER BY 1, 2;
CREATE VIEW js AS SELECT j.* FROM t, jsonb_each_text(jsonb_build_object('k', n)) AS j ORDER BY 2;
CREATE VIEW row AS SELECT t, to_json(t.*) AS j, row_to_json(t) AS k FROM t ORDER BY id;
CREATE VIEW corr AS SELECT id, (SELECT count(*) FROM app.t WHERE t.id = id) FROM t ORDER BY id;
CREATE VIEW deep AS SELECT q.* FROM (SELECT r.* FROM (SELECT * FROM t) AS r) AS q ORDER BY id;
CREATE VIEW un AS (SELECT id FROM t ORDER BY n LIMIT 1) UNION ALL (SELECT id + 100 FROM t ORDER BY n DESC LIMIT 1);
CREATE VIEW ex AS SELECT id FROM t EXCEPT SELECT id FROM app.t;
CREATE VIEW cast_w AS SELECT CAST(n AS text), upper(s), s || n AS both_of, (SELECT max(n) FROM t) FROM t ORDER BY id;
CREATE VIEW sub_in AS SELECT s FROM t WHERE id IN (SELECT id FROM app.t) AND n = ANY (SELECT n FROM t);
CREATE VIEW part AS SELECT DISTINCT s, count(*) OVER (PARTITION BY n) FROM t ORDER BY s;
CREATE FUNCTION f(a int) RETURNS int LANGUAGE sql AS 'SELECT $1 * 2';
CREATE VIEW fun2 AS SELECT f(n), f(id) AS b FROM t ORDER BY 2;
CREATE TYPE mood AS ENUM ('ok', 'bad');
ALTER TABLE t ADD COLUMN m mood DEFAULT 'ok';
CREATE VIEW moods AS SELECT * FROM t WHERE m = 'ok';
CREATE VIEW onto AS SELECT n FROM t GROUP BY n HAVING sum(id) > 0 ORDER BY sum(id) DESC, n;
CREATE VIEW cte2 AS WITH t AS (SELECT id, n FROM t), z (id) AS (SELECT n FROM t) SELECT t.id, z.id AS n FROM t, z ORDER BY 1, 2;
CREATE VIEW full_v AS SELECT id, n, w FROM t FULL JOIN app.t AS a USING (id) ORDER BY id;
CREATE VIEW agg_in AS SELECT array_agg(n ORDER BY id DESC) AS a, sum(n) FILTER (WHERE id = 1) AS f FROM t;
CREATE VIEW lateral_v AS SELECT id, q.c FROM t LEFT JOIN LATERAL (SELECT count(*) AS c FROM app.t AS o WHERE o.id = t.id) AS q ON true ORDER BY id;
SELECT * FROM two;
--> 1|10|a|app
SELECT * FROM two2;
--> app|10
SELECT * FROM fn;
--> 1|a
--> 1|b
--> 2|b
SELECT * FROM js;
--> k|10
--> k|20
SELECT * FROM row;
--> (1,10,a,ok)|{"id":1,"n":10,"s":"a","m":"ok"}|{"id":1,"n":10,"s":"a","m":"ok"}
--> (2,20,b,ok)|{"id":2,"n":20,"s":"b","m":"ok"}|{"id":2,"n":20,"s":"b","m":"ok"}
SELECT * FROM corr;
--> 1|1
--> 2|1
SELECT * FROM deep;
--> 1|10|a
--> 2|20|b
SELECT * FROM un ORDER BY 1;
--> 1
--> 102
SELECT * FROM ex;
--> 2
SELECT * FROM cast_w;
--> 10|A|a10|20
--> 20|B|b20|20
SELECT * FROM sub_in;
--> a
SELECT * FROM part;
--> a|1
--> b|1
SELECT * FROM fun2;
--> 20|2
--> 40|4
SELECT * FROM moods;
--> 1|10|a|ok
--> 2|20|b|ok
SELECT * FROM onto;
--> 20
--> 10
SELECT * FROM cte2;
--> 1|10
--> 1|20
--> 2|10
--> 2|20
SELECT * FROM full_v;
--> 1|10|app
--> 2|20|NULL
SELECT * FROM agg_in;
--> {20,10}|10
SELECT * FROM lateral_v;
--> 1|1
--> 2|0
ALTER TABLE t RENAME id TO nr;
ALTER TABLE t RENAME n TO number;
ALTER TABLE t RENAME s TO text;
ALTER TABLE app.t RENAME id TO key;
ALTER TABLE app.t RENAME w TO word;
ALTER TABLE t RENAME TO q;
ALTER TABLE app.t RENAME TO r;
ALTER TABLE app.r SET SCHEMA public;
ALTER TABLE q SET SCHEMA app;
ALTER TYPE mood RENAME VALUE 'ok' TO 'fine';
SELECT * FROM two;
--> 1|10|a|app
SELECT * FROM two2;
--> app|10
SELECT * FROM fn;
--> 1|a
--> 1|b
--> 2|b
SELECT * FROM js;
--> k|10
--> k|20
SELECT * FROM row;
--> (1,10,a,fine)|{"nr":1,"number":10,"text":"a","m":"fine"}|{"nr":1,"number":10,"text":"a","m":"fine"}
--> (2,20,b,fine)|{"nr":2,"number":20,"text":"b","m":"fine"}|{"nr":2,"number":20,"text":"b","m":"fine"}
SELECT * FROM corr;
--> 1|1
--> 2|1
SELECT * FROM deep;
--> 1|10|a
--> 2|20|b
SELECT * FROM un ORDER BY 1;
--> 1
--> 102
SELECT * FROM ex;
--> 2
SELECT * FROM cast_w;
--> 10|A|a10|20
--> 20|B|b20|20
SELECT * FROM sub_in;
--> a
SELECT * FROM part;
--> a|1
--> b|1
SELECT * FROM fun2;
--> 20|2
--> 40|4
SELECT * FROM moods;
--> 1|10|a|fine
--> 2|20|b|fine
SELECT * FROM onto;
--> 20
--> 10
SELECT * FROM cte2;
--> 1|10
--> 1|20
--> 2|10
--> 2|20
SELECT * FROM full_v;
--> 1|10|app
--> 2|20|NULL
SELECT * FROM agg_in;
--> {20,10}|10
SELECT * FROM lateral_v;
--> 1|1
--> 2|0

CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT, n INTEGER);
CREATE TABLE s (id INTEGER, v TEXT, n INTEGER);
INSERT INTO t SELECT g, 't' || g, g FROM generate_series(1, 300) g;
INSERT INTO s VALUES (1, 'a', 10), (2, 'b', NULL), (500, 'c', 5), (NULL, 'd', 6), (501, 'e', 7);
MERGE INTO t USING s ON t.id = s.id WHEN MATCHED AND s.n IS NULL THEN DELETE WHEN MATCHED THEN UPDATE SET v = s.v, n = t.n + s.n WHEN NOT MATCHED AND s.id IS NOT NULL THEN INSERT VALUES (s.id, s.v, s.n);
SELECT * FROM t WHERE id < 5 OR id > 299 ORDER BY id;
--> 1|a|11
--> 3|t3|3
--> 4|t4|4
--> 300|t300|300
--> 500|c|5
--> 501|e|7
MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED THEN DO NOTHING WHEN MATCHED THEN DO NOTHING;
MERGE INTO t AS x USING (SELECT id, max(n) AS n FROM s GROUP BY id) y ON x.id = y.id AND x.n > 3 WHEN MATCHED THEN UPDATE SET n = y.n + x.n;
SELECT * FROM t WHERE id < 5 OR id > 299 ORDER BY id;
--> 1|a|21
--> 3|t3|3
--> 4|t4|4
--> 300|t300|300
--> 500|c|10
--> 501|e|14
INSERT INTO s VALUES (1, 'z', 0);
MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET v = s.v;
--> ERROR 21000: MERGE command cannot affect row a second time
MERGE INTO t USING s ON t.id = s.id WHEN MATCHED AND s.v = 'z' THEN UPDATE SET v = s.v;
SELECT * FROM t WHERE id < 5 ORDER BY id;
--> 1|z|21
--> 3|t3|3
--> 4|t4|4
MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED THEN INSERT (id, v) VALUES (id + 1000, v);
--> ERROR 23502: null value in column "id" of relation "t" violates not-null constraint
MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED AND id > 5 THEN INSERT (id, v) VALUES (id + 1000, v);
MERGE INTO t USING (VALUES (7, 'seven'), (8, 'eight')) q (k, w) ON t.id = k WHEN MATCHED THEN UPDATE SET v = w;
SELECT * FROM t WHERE id IN (7, 8) ORDER BY id;
--> 7|seven|7
--> 8|eight|8
MERGE INTO t USING s ON true WHEN MATCHED THEN DO NOTHING WHEN NOT MATCHED THEN INSERT VALUES (s.id);
MERGE INTO t USING (SELECT 1 AS a WHERE false) q ON t.id = q.a WHEN MATCHED THEN DELETE;
MERGE INTO t USING s ON t.id = s.id AND s.n > (SELECT min(n) FROM t) WHEN MATCHED THEN DELETE;
SELECT count(*) FROM t;
--> 298
WITH w AS (SELECT 9 AS id) MERGE INTO t USING w ON t.id = w.id WHEN MATCHED THEN UPDATE SET n = (SELECT count(*) FROM w);
SELECT * FROM t WHERE id = 9;
--> 9|t9|1
MERGE INTO t USING t AS o ON t.id = o.id + 1 WHEN MATCHED AND t.id < 20 THEN UPDATE SET n = o.n WHEN NOT MATCHED AND o.id < 290 THEN INSERT VALUES (o.id + 5000);
SELECT * FROM t WHERE id < 21 ORDER BY id;
--> 3|t3|3
--> 4|t4|3
--> 5|t5|4
--> 6|t6|5
--> 7|seven|6
--> 8|eight|7
--> 9|t9|8
--> 10|t10|1
--> 11|t11|10
--> 12|t12|11
--> 13|t13|12
--> 14|t14|13
--> 15|t15|14
--> 16|t16|15
--> 17|t17|16
--> 18|t18|17
--> 19|t19|18
--> 20|t20|20
MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET nix = 1;
--> ERROR 42703: column "nix" of relation "t" does not exist
MERGE INTO t USING s ON nix = s.id WHEN MATCHED THEN DELETE;
--> ERROR 42703: column "nix" does not exist
MERGE INTO t USING s ON id = 5 WHEN MATCHED THEN DELETE;
--> ERROR 42702: column reference "id" is ambiguous
MERGE INTO t USING unnest(ARRAY[11, 12]) AS k ON t.id = k WHEN MATCHED THEN DELETE;
SELECT count(*) FROM t;
--> 296
MERGE INTO t USING s JOIN t AS u ON s.id = u.id ON t.id = u.id AND t.ctid = u.ctid WHEN MATCHED THEN DELETE;
SELECT count(*) FROM t;
--> 296
CREATE FUNCTION tell() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE '% % %', TG_OP, OLD.id, NEW.id; RETURN coalesce(NEW, OLD); END $$;
CREATE TRIGGER told BEFORE INSERT OR UPDATE OR DELETE ON t FOR EACH ROW EXECUTE FUNCTION tell();
MERGE INTO t USING (VALUES (20, 1), (21, 2), (9999, 3)) q (id, x) ON t.id = q.id WHEN MATCHED AND x = 1 THEN DELETE WHEN MATCHED THEN UPDATE SET n = x WHEN NOT MATCHED THEN INSERT VALUES (q.id);
--> NOTICE: DELETE 20 <NULL>
--> NOTICE: UPDATE 21 21
--> NOTICE: INSERT <NULL> 9999
CREATE TABLE p (a INT, b INT, PRIMARY KEY (a, b));
INSERT INTO p SELECT g % 10, g FROM generate_series(1, 200) g;
MERGE INTO p USING (VALUES (1, 11), (2, 13)) q (a, b) ON p.a = q.a AND p.b = q.b WHEN MATCHED THEN DELETE WHEN NOT MATCHED THEN INSERT VALUES (q.a, q.b);
SELECT count(*), sum(b) FROM p;
--> 200|20102
MERGE INTO p USING (VALUES (1, 11), (2, 13)) q (a, b) ON p.a < q.a AND p.b < q.b WHEN MATCHED THEN DELETE;
--> ERROR 21000: MERGE command cannot affect row a second time
CREATE TABLE m (id INTEGER PRIMARY KEY, a INT[]);
INSERT INTO m VALUES (1, '{1}'), (2, '{3}');
MERGE INTO m USING unnest(a) k ON m.id = k WHEN MATCHED THEN DELETE;
--> ERROR 42703: column "a" does not exist
MERGE INTO m USING nix ON m.id = k WHEN MATCHED THEN DELETE;
--> ERROR 42P01: relation "nix" does not exist
MERGE INTO m USING m AS a JOIN m AS b ON a.id = b.id + 1 ON m.id = b.id WHEN MATCHED THEN UPDATE SET a = ARRAY[a.id, b.id] WHEN NOT MATCHED THEN INSERT VALUES (a.id, b.a);
SELECT * FROM m ORDER BY id;
--> 1|{2,1}
--> 2|{3}
MERGE INTO m USING (VALUES (1)) q (k) ON m.id = k WHEN NOT MATCHED AND id = 5 THEN DO NOTHING;
--> ERROR 42703: column "id" does not exist

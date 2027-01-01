CREATE TABLE t (id INT PRIMARY KEY, v TEXT, n INT DEFAULT 7);
CREATE TABLE s (id INT, v TEXT);
INSERT INTO t VALUES (1, 'a', 1), (2, 'b', 2), (3, 'c', 3);
INSERT INTO s VALUES (1, 'x'), (2, NULL), (9, 'z');
MERGE INTO t USING s ON t.id = s.id WHEN MATCHED AND s.v IS NULL THEN DELETE WHEN MATCHED THEN UPDATE SET v = s.v WHEN NOT MATCHED THEN INSERT (id, v) VALUES (s.id, s.v) WHEN NOT MATCHED BY SOURCE THEN UPDATE SET n = 0 RETURNING merge_action(), *;
--> UPDATE|1|x|1|x|1
--> DELETE|2|NULL|2|b|2
--> INSERT|9|z|9|z|7
--> UPDATE|NULL|NULL|3|c|0
MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET v = s.v || '!' RETURNING t.*, lower(merge_action()) AS what, (SELECT merge_action() || count(*) FROM s), t.ctid, t.tableoid = 't'::regclass AS here, s.v IS NULL;
--> 1|x!|1|update|UPDATE3|(0,1)|t|f
--> 9|z!|7|update|UPDATE3|(0,4)|t|f
WITH m AS (MERGE INTO t USING (VALUES (5), (1)) q (k) ON id = k WHEN MATCHED THEN DELETE WHEN NOT MATCHED THEN INSERT VALUES (k, 'new') RETURNING merge_action() AS a, t.id, k) SELECT * FROM m ORDER BY id;
--> DELETE|1|1
--> INSERT|5|5
WITH m AS (MERGE INTO t USING (VALUES (6)) q (k) ON id = k WHEN NOT MATCHED THEN INSERT VALUES (k, 'six')) SELECT count(*) FROM t;
--> 3
SELECT * FROM t ORDER BY id;
--> 3|c|0
--> 5|new|7
--> 6|six|7
--> 9|z!|7
SELECT merge_action();
--> ERROR 42601: MERGE_ACTION() can only be used in the RETURNING list of a MERGE command
UPDATE t SET n = 1 RETURNING merge_action();
--> ERROR 42601: MERGE_ACTION() can only be used in the RETURNING list of a MERGE command
MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE RETURNING nix;
--> ERROR 42703: column "nix" does not exist
MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED THEN INSERT VALUES (100) RETURNING t.ctid IS NOT NULL, xmin IS NOT NULL;
--> ERROR 42702: column reference "xmin" is ambiguous
MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DO NOTHING RETURNING *;
DROP TABLE t, s;
CREATE TABLE t (id INT PRIMARY KEY, v TEXT, n INT DEFAULT 7, twice INT GENERATED ALWAYS AS (n * 2) STORED);
CREATE TABLE s (id INT, v TEXT);
INSERT INTO t VALUES (1, 'a', 1), (2, 'b', 2), (3, 'c', 3);
INSERT INTO s VALUES (1, 'x'), (2, NULL), (9, 'z');
MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET v = s.v || '!', n = t.n + 10 WHEN NOT MATCHED THEN INSERT (id) VALUES (s.id) RETURNING t.ctid, t.tableoid = 't'::regclass AS here, t.xmin IS NOT NULL AS has_writer, merge_action() AS what, t.id, twice, s.v AS given, n;
--> (0,1)|t|t|UPDATE|1|22|x|11
--> (0,2)|t|t|UPDATE|2|24|NULL|12
--> (0,4)|t|t|INSERT|9|14|z|7
MERGE INTO t AS o USING (SELECT id, v AS v, 1 AS v FROM s) q ON o.id = q.id WHEN MATCHED THEN DO NOTHING WHEN NOT MATCHED BY SOURCE THEN DELETE RETURNING q.*, o.v, *;
--> NULL|NULL|NULL|c|NULL|NULL|NULL|3|c|3|6
MERGE INTO t USING s a JOIN s b USING (id) ON t.id = a.id WHEN MATCHED AND t.id = 9 THEN DELETE RETURNING *;
--> 9|z|z|9|NULL|7|14
CREATE TABLE log (what TEXT, id INT, at SERIAL);
WITH m AS (MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET n = 0 WHEN NOT MATCHED THEN INSERT (id, v) VALUES (s.id, 'new') RETURNING merge_action() AS what, t.id) INSERT INTO log (what, id) SELECT what, id FROM m ORDER BY id RETURNING *;
--> UPDATE|1|1
--> UPDATE|2|2
--> INSERT|9|3
CREATE TABLE made AS WITH m AS (MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE RETURNING merge_action(), t.*) SELECT * FROM m;
SELECT * FROM made ORDER BY id;
--> DELETE|1|x!|0|0
--> DELETE|2|NULL|0|0
--> DELETE|9|new|7|14
SELECT pg_typeof(merge_action), pg_typeof(twice) FROM made LIMIT 1;
--> text|integer
WITH m AS (MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED THEN INSERT (id) VALUES (s.id)) SELECT * FROM m;
--> ERROR 0A000: WITH query "m" does not have a RETURNING clause
WITH m (a, b) AS (MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED THEN INSERT (id, n) VALUES (s.id, s.id) RETURNING t.id, n) UPDATE made SET v = b::text FROM m WHERE made.id = m.a RETURNING made.id, made.v;
--> 1|1
--> 2|2
--> 9|9
SELECT id, n FROM t ORDER BY id;
--> 1|1
--> 2|2
--> 9|9
SELECT * FROM (WITH m AS (MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE RETURNING 1) SELECT * FROM m) q;
--> ERROR 0A000: WITH clause containing a data-modifying statement must be at the top level
CREATE FUNCTION merged() RETURNS SETOF INT LANGUAGE sql AS $$ MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET n = n + 1 RETURNING t.n $$;
SELECT * FROM merged() x ORDER BY x;
--> 2
--> 3
--> 10
CREATE FUNCTION told() RETURNS TEXT LANGUAGE plpgsql AS $$ DECLARE a text; i int; r record; all_of text := ''; BEGIN MERGE INTO t USING (VALUES (1)) q (k) ON t.id = k WHEN MATCHED THEN UPDATE SET n = 100 RETURNING merge_action(), t.n INTO a, i; FOR r IN MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE RETURNING merge_action() AS what, t.id LOOP all_of := all_of || r.what || r.id || ' '; END LOOP; RETURN a || i || ' ' || all_of; END $$;
SELECT told();
--> UPDATE100 DELETE1 DELETE2 DELETE9 
DO $$ BEGIN MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED THEN INSERT (id) VALUES (s.id) RETURNING t.id; END $$;
--> ERROR 42601: query has no destination for result data
CREATE TABLE p (id INT, k INT, PRIMARY KEY (id, k)) PARTITION BY LIST (k);
CREATE TABLE p1 PARTITION OF p FOR VALUES IN (1);
CREATE TABLE p2 PARTITION OF p FOR VALUES IN (2);
INSERT INTO p VALUES (1, 1), (2, 1), (3, 2);
MERGE INTO p USING (VALUES (1, 2), (2, 1), (3, 2), (4, 2)) q (id, k) ON p.id = q.id WHEN MATCHED AND p.id = 3 THEN DELETE WHEN MATCHED THEN UPDATE SET k = q.k WHEN NOT MATCHED THEN INSERT VALUES (q.id, q.k) RETURNING merge_action(), p.tableoid::regclass, p.*, q.*;
--> UPDATE|p2|1|2|1|2
--> UPDATE|p1|2|1|2|1
--> DELETE|p2|3|2|3|2
--> INSERT|p2|4|2|4|2
SELECT tableoid::regclass, * FROM p ORDER BY id;
--> p2|1|2
--> p1|2|1
--> p2|4|2
MERGE INTO p USING (VALUES (5, 1)) q (id, k) ON p.id = q.id WHEN NOT MATCHED THEN INSERT VALUES (q.id, q.k) RETURNING merge_action(), p.*;
--> INSERT|5|1
CREATE FUNCTION upper_v() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN IF NEW.id = 2 THEN RETURN NULL; END IF; NEW.v := upper(NEW.v); RETURN NEW; END $$;
CREATE TABLE g (id INT PRIMARY KEY, v TEXT);
CREATE TRIGGER g_up BEFORE INSERT OR UPDATE ON g FOR EACH ROW EXECUTE FUNCTION upper_v();
MERGE INTO g USING s ON g.id = s.id WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v) RETURNING merge_action(), g.*, ctid IS NULL;
--> ERROR 42702: column reference "ctid" is ambiguous
MERGE INTO g USING s ON g.id = s.id WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v) RETURNING merge_action(), g.*, g.ctid;
--> INSERT|1|X|(0,1)
--> INSERT|9|Z|(0,2)
MERGE INTO g USING s ON g.id = s.id WHEN MATCHED THEN UPDATE SET v = 'w' || s.v RETURNING merge_action(), g.*, g.ctid;
--> UPDATE|1|WX|(0,1)
--> UPDATE|9|WZ|(0,2)
PREPARE m (int) AS MERGE INTO g USING (SELECT $1 AS k) q ON id = k WHEN MATCHED THEN DELETE WHEN NOT MATCHED THEN INSERT VALUES (k, 'p') RETURNING merge_action(), id, v;
EXECUTE m (1);
--> DELETE|1|WX
EXECUTE m (1);
--> INSERT|1|P
EXECUTE m (2);
CREATE VIEW w AS WITH m AS (MERGE INTO g USING s ON g.id = s.id WHEN MATCHED THEN DELETE RETURNING 1) SELECT * FROM m;
--> ERROR 0A000: views must not contain data-modifying statements in WITH
MERGE INTO g USING s ON g.id = s.id WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v) RETURNING count(*);
--> ERROR 42803: aggregate functions are not allowed in RETURNING
MERGE INTO g USING s ON g.id = s.id WHEN NOT MATCHED THEN INSERT VALUES (s.id, merge_action()) RETURNING 1;
--> ERROR 42601: MERGE_ACTION() can only be used in the RETURNING list of a MERGE command
SELECT count(*) FROM g;
--> 2
DROP FUNCTION merged, told;
DROP TABLE t, s;
CREATE TABLE t (id INT PRIMARY KEY, owner TEXT, v INT);
CREATE TABLE s (id INT, v INT);
INSERT INTO t VALUES (1, 'ann', 1), (2, 'bob', 2), (3, 'ann', 3);
INSERT INTO s VALUES (1, 10), (2, 20), (4, 40);
CREATE ROLE ann;
GRANT SELECT (id, v), INSERT, UPDATE (v), DELETE ON t TO ann;
GRANT SELECT ON s TO ann;
SET ROLE ann;
MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET v = s.v RETURNING merge_action(), t.id, t.v;
--> UPDATE|1|10
--> UPDATE|2|20
MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET v = s.v RETURNING t.owner;
--> ERROR 42501: permission denied for table t
MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET v = s.v RETURNING *;
--> ERROR 42501: permission denied for table t
RESET ROLE;
GRANT SELECT ON t TO ann;
ALTER TABLE t ENABLE ROW LEVEL SECURITY;
CREATE POLICY own ON t FOR SELECT TO ann USING (owner = 'ann');
CREATE POLICY put ON t FOR INSERT TO ann WITH CHECK (true);
CREATE POLICY put2 ON t FOR UPDATE TO ann USING (true);
SET ROLE ann;
MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET v = s.v + 1 RETURNING merge_action(), t.*;
--> UPDATE|1|ann|11
MERGE INTO t USING (VALUES (7)) q (k) ON id = k WHEN NOT MATCHED THEN INSERT VALUES (k, 'bob', 1) RETURNING id;
--> ERROR 42501: new row violates row-level security policy for table "t"
MERGE INTO t USING (VALUES (7)) q (k) ON id = k WHEN NOT MATCHED THEN INSERT VALUES (k, 'bob', 1);
MERGE INTO t USING (VALUES (8)) q (k) ON id = k WHEN NOT MATCHED THEN INSERT VALUES (k, 'ann', 1) RETURNING merge_action(), *;
--> INSERT|8|8|ann|1
RESET ROLE;
SELECT * FROM t ORDER BY id;
--> 1|ann|11
--> 3|ann|3
--> 8|ann|1

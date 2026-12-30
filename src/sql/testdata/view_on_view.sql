CREATE TABLE base (a INTEGER PRIMARY KEY, b TEXT DEFAULT 'Unspecified', d DATE DEFAULT DATE '2024-01-01', n INTEGER);
INSERT INTO base SELECT i, 'Row ' || i, DATE '2024-01-01' + i, i * 10 FROM generate_series(-2, 5) g(i);
CREATE VIEW v1 AS SELECT a, b AS bb, n * 2 AS twice, d FROM base WHERE a > 0;
CREATE VIEW v2 AS SELECT a AS aaa, bb AS bbb, twice, d AS day FROM v1 WHERE a < 5;
CREATE VIEW v3 (x, y) AS SELECT aaa, bbb FROM v2 WHERE twice > 20;
SELECT * FROM v3 ORDER BY x;
--> 2|Row 2
--> 3|Row 3
--> 4|Row 4
INSERT INTO v2 (aaa, bbb) VALUES (4 + 6, 'new');
SELECT * FROM base ORDER BY a;
--> -2|Row -2|2023-12-30|-20
--> -1|Row -1|2023-12-31|-10
--> 0|Row 0|2024-01-01|0
--> 1|Row 1|2024-01-02|10
--> 2|Row 2|2024-01-03|20
--> 3|Row 3|2024-01-04|30
--> 4|Row 4|2024-01-05|40
--> 5|Row 5|2024-01-06|50
--> 10|new|2024-01-01|NULL
UPDATE v2 SET bbb = 'up ' || bbb WHERE aaa >= 3 RETURNING *;
--> 3|up Row 3|60|2024-01-04
--> 4|up Row 4|80|2024-01-05
UPDATE v3 SET y = y || '!' RETURNING x, y;
--> 2|Row 2!
--> 3|up Row 3!
--> 4|up Row 4!
UPDATE v3 SET y = 'no' WHERE x = 1;
DELETE FROM v3 WHERE x = 2 RETURNING *;
--> 2|Row 2!
SELECT * FROM base ORDER BY a;
--> -2|Row -2|2023-12-30|-20
--> -1|Row -1|2023-12-31|-10
--> 0|Row 0|2024-01-01|0
--> 1|Row 1|2024-01-02|10
--> 3|up Row 3!|2024-01-04|30
--> 4|up Row 4!|2024-01-05|40
--> 5|Row 5|2024-01-06|50
--> 10|new|2024-01-01|NULL
UPDATE v2 SET twice = 1;
--> ERROR 0A000: cannot update column "twice" of view "v1"
INSERT INTO v2 (twice) VALUES (1);
--> ERROR 0A000: cannot insert into column "twice" of view "v1"
UPDATE v3 SET z = 1;
--> ERROR 42703: column "z" of relation "v3" does not exist
SELECT table_name, is_updatable, is_insertable_into FROM information_schema.views WHERE table_schema = 'public' ORDER BY table_name;
--> v1|YES|YES
--> v2|YES|YES
--> v3|YES|YES
SELECT table_name, column_name, is_updatable FROM information_schema.columns WHERE table_name LIKE 'v_' ORDER BY table_name, ordinal_position;
--> v1|a|YES
--> v1|bb|YES
--> v1|twice|NO
--> v1|d|YES
--> v2|aaa|YES
--> v2|bbb|YES
--> v2|twice|NO
--> v2|day|YES
--> v3|x|YES
--> v3|y|YES
CREATE VIEW c1 AS SELECT * FROM base WHERE a < 100;
CREATE VIEW c2 AS SELECT * FROM c1 WHERE a > 0 WITH LOCAL CHECK OPTION;
CREATE VIEW c3 AS SELECT * FROM c1 WHERE a > 0 WITH CASCADED CHECK OPTION;
CREATE VIEW c4 AS SELECT * FROM c2 WHERE a <> 50;
CREATE VIEW c5 AS SELECT * FROM c4 WITH CASCADED CHECK OPTION;
INSERT INTO c2 VALUES (200);
INSERT INTO c2 VALUES (-200);
--> ERROR 44000: new row violates check option for view "c2"
INSERT INTO c3 VALUES (201);
--> ERROR 44000: new row violates check option for view "c1"
INSERT INTO c3 VALUES (-201);
--> ERROR 44000: new row violates check option for view "c3"
INSERT INTO c4 VALUES (50);
INSERT INTO c4 VALUES (-50);
--> ERROR 44000: new row violates check option for view "c2"
INSERT INTO c5 VALUES (51), (50);
--> ERROR 23505: duplicate key value violates unique constraint "base_pkey"
INSERT INTO c5 VALUES (300);
--> ERROR 44000: new row violates check option for view "c1"
UPDATE c5 SET a = -a - 500 WHERE a = 1;
--> ERROR 44000: new row violates check option for view "c2"
UPDATE c5 SET a = a + 1000 WHERE a = 1;
--> ERROR 44000: new row violates check option for view "c1"
SELECT count(*) FROM base;
--> 10
CREATE VIEW g1 AS SELECT b, count(*) AS c FROM base GROUP BY b;
CREATE VIEW g2 AS SELECT * FROM g1;
INSERT INTO g2 VALUES ('a', 1);
--> ERROR 55000: cannot insert into view "g1"
UPDATE g2 SET b = 'x';
--> ERROR 55000: cannot update view "g1"
DELETE FROM g2;
--> ERROR 55000: cannot delete from view "g1"
CREATE VIEW q1 AS SELECT a, (SELECT max(n) FROM base i WHERE i.a <= o.a) AS top FROM base o;
CREATE VIEW q2 AS SELECT a, top FROM q1 WHERE top > 10 AND a < 10;
SELECT * FROM q2 ORDER BY a;
--> 3|30
--> 4|40
--> 5|50
UPDATE q2 SET a = a + 100 WHERE top = 40 RETURNING a, top;
--> 104|50
CREATE VIEW q3 AS SELECT a FROM q1 WHERE EXISTS (SELECT 1 FROM base b2 WHERE b2.n = q1.top);
UPDATE q3 SET a = a WHERE a < 4 RETURNING a;
--> -2
--> -1
--> 0
--> 1
--> 3
DELETE FROM q3 WHERE a = 3;
SELECT a FROM base ORDER BY a;
--> -2
--> -1
--> 0
--> 1
--> 5
--> 10
--> 50
--> 104
--> 200
UPDATE v2 SET aaa = 1 WHERE aaa = 1 AND EXISTS (SELECT 1 FROM base WHERE a = 1);
INSERT INTO v2 (aaa, bbb) VALUES (1, 'dup') ON CONFLICT (aaa) DO UPDATE SET bbb = excluded.bbb RETURNING *;
--> 1|dup|20|2024-01-02
INSERT INTO v2 (aaa, bbb) VALUES (1, 'dup') ON CONFLICT DO NOTHING;
DROP VIEW IF EXISTS v1, v2 CASCADE;
--> NOTICE: drop cascades to view v3
CREATE TABLE p (id INT, a INT DEFAULT 7, note TEXT) PARTITION BY RANGE (id);
CREATE TABLE p1 PARTITION OF p FOR VALUES FROM (0) TO (10);
CREATE TABLE p2 (note TEXT, junk INT, a INT, id INT);
ALTER TABLE p2 DROP COLUMN junk;
ALTER TABLE p ATTACH PARTITION p2 FOR VALUES FROM (10) TO (20);
CREATE VIEW v1 AS SELECT id, a AS b, note, a * 2 AS twice FROM p WHERE a < 50;
CREATE VIEW v2 AS SELECT note AS n, b, id FROM v1 WHERE b > 5 WITH CASCADED CHECK OPTION;
INSERT INTO v2 (id, b, n) VALUES (1, 10, 'x'), (11, 12, 'y');
INSERT INTO v2 (id, n) VALUES (12, 'default');
INSERT INTO v2 (id, b) VALUES (2, 3);
--> ERROR 44000: new row violates check option for view "v2"
INSERT INTO v2 (id, b) VALUES (13, 60);
--> ERROR 44000: new row violates check option for view "v1"
SELECT tableoid::regclass, * FROM p ORDER BY id;
--> p1|1|10|x
--> p2|11|12|y
--> p2|12|7|default
UPDATE v2 SET id = id + 5 WHERE b = 7;
UPDATE v2 SET id = 3 WHERE id = 17;
SELECT tableoid::regclass, * FROM p ORDER BY id;
--> p1|1|10|x
--> p1|3|7|default
--> p2|11|12|y
UPDATE v2 SET b = 55;
--> ERROR 44000: new row violates check option for view "v1"
UPDATE v2 SET b = 1 WHERE id = 11;
--> ERROR 44000: new row violates check option for view "v2"
UPDATE v2 SET id = 5, b = 1 WHERE id = 11;
--> ERROR 44000: new row violates check option for view "v2"
UPDATE v2 SET n = n || '!' RETURNING *;
--> x!|10|1
--> default!|7|3
--> y!|12|11
DELETE FROM v2 WHERE id = 11 RETURNING n, b;
--> y!|12
SELECT tableoid::regclass, * FROM p ORDER BY id;
--> p1|1|10|x!
--> p1|3|7|default!
MERGE INTO v2 USING (VALUES (1)) s(x) ON id = x WHEN MATCHED THEN UPDATE SET b = 8;
--> ERROR 0A000: cannot execute MERGE on relation "v2"

CREATE TABLE base (id INT PRIMARY KEY, a INT DEFAULT 3, note TEXT, at DATE DEFAULT '2024-01-02');
INSERT INTO base SELECT i, i * 10, 'n' || i FROM generate_series(1, 6) i;
CREATE TABLE other (id INT PRIMARY KEY, x INT);
INSERT INTO other VALUES (1, 100), (2, 200), (2 + 1, 300), (9, 900);
CREATE VIEW v1 AS SELECT note AS n, id, a AS b, a + id AS total FROM base WHERE id < 6;
CREATE VIEW v2 AS SELECT id AS key, total, n, b FROM v1 WHERE b > 10 WITH CASCADED CHECK OPTION;
UPDATE v1 SET b = o.x FROM other o WHERE o.id = v1.id RETURNING *;
--> n1|1|100|101|1|100
--> n2|2|200|202|2|200
--> n3|3|300|303|3|300
UPDATE v2 t SET b = t.b + o.x, n = t.n || o.id FROM other o WHERE o.id = t.key RETURNING t.*, o.x;
--> 1|201|n11|200|100
--> 2|402|n22|400|200
--> 3|603|n33|600|300
UPDATE v2 SET b = o.x - 1000 FROM other o WHERE o.id = key;
--> ERROR 44000: new row violates check option for view "v2"
SELECT * FROM base ORDER BY id;
--> 1|200|n11|2024-01-02
--> 2|400|n22|2024-01-02
--> 3|600|n33|2024-01-02
--> 4|40|n4|2024-01-02
--> 5|50|n5|2024-01-02
--> 6|60|n6|2024-01-02
DELETE FROM v2 USING other WHERE other.id = key AND x > 250 RETURNING *;
--> 3|603|n33|600|3|300
DELETE FROM v2 USING v1 WHERE v1.id = v2.key + 1 RETURNING v2.key, v1.id, v2.total;
--> 1|2|201
--> 4|5|44
SELECT * FROM base ORDER BY id;
--> 2|400|n22|2024-01-02
--> 5|50|n5|2024-01-02
--> 6|60|n6|2024-01-02
UPDATE v1 SET b = v2.b FROM v2 WHERE v2.key = v1.id + 1;
UPDATE v1 SET b = s.id FROM (SELECT id FROM base) s WHERE s.id = v1.id AND v1.id = 5 RETURNING v1.id, v1.b, v1.total, s.id;
--> 5|5|10|5
UPDATE v1 SET total = o.x FROM other o WHERE o.id = v1.id;
--> ERROR 0A000: cannot update column "total" of view "v1"
UPDATE v2 SET b = q.x FROM (VALUES (5, 77), (4, 66)) q(id, x) WHERE q.id = v2.key RETURNING key, b;
WITH gone AS (DELETE FROM v1 USING other o WHERE o.id = v1.id RETURNING v1.*, o.x) SELECT * FROM gone ORDER BY id;
--> n22|2|400|402|200
SELECT * FROM base ORDER BY id;
--> 5|5|n5|2024-01-02
--> 6|60|n6|2024-01-02
CREATE TABLE p (id INT, a INT, note TEXT) PARTITION BY RANGE (id);
CREATE TABLE p1 PARTITION OF p FOR VALUES FROM (0) TO (10);
CREATE TABLE p2 (note TEXT, a INT, id INT);
ALTER TABLE p ATTACH PARTITION p2 FOR VALUES FROM (10) TO (20);
INSERT INTO p VALUES (1, 1, 'one'), (11, 11, 'eleven'), (12, 12, 'twelve');
CREATE VIEW vp AS SELECT a AS b, note, id FROM p WHERE a > 0;
UPDATE vp SET b = b + 1 FROM (VALUES (1), (12)) q(id) WHERE q.id = vp.id RETURNING vp.*, q.id;
--> 2|one|1|1
--> 13|twelve|12|12
UPDATE vp SET id = vp.id - 5 FROM (VALUES (12)) q(id) WHERE q.id = vp.id RETURNING vp.*, q.id;
--> 13|twelve|7|12
DELETE FROM vp USING other o WHERE o.x > 800 AND o.id < vp.id RETURNING *;
--> 11|eleven|11|9|900
SELECT tableoid::regclass, * FROM p ORDER BY id;
--> p1|1|2|one
--> p1|7|13|twelve

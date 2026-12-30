CREATE TABLE ev (id INTEGER, at DATE NOT NULL, note TEXT) PARTITION BY RANGE (at);
CREATE TABLE ev_2024 PARTITION OF ev FOR VALUES FROM ('2024-01-01') TO ('2025-01-01');
CREATE TABLE ev_2025 PARTITION OF ev FOR VALUES FROM ('2025-01-01') TO ('2026-01-01');
CREATE TABLE ev_d PARTITION OF ev DEFAULT;
INSERT INTO ev SELECT i, DATE '2024-01-01' + i * 40, 'n' || i FROM generate_series(1, 25) AS i;
CREATE INDEX ev_at ON ev (at);
UPDATE ev SET note = 'x' WHERE id = 3 RETURNING *, tableoid::regclass;
--> 3|2024-04-30|x|ev_2024
UPDATE ev SET note = note || '!' WHERE at BETWEEN '2024-12-01' AND '2025-02-10' RETURNING id, tableoid::regclass, note;
--> 9|ev_2024|n9!
--> 10|ev_2025|n10!
UPDATE ev SET at = '2024-01-05' WHERE id IN (20, 11, 2) RETURNING *, tableoid::regclass;
--> 2|2024-01-05|n2|ev_2024
--> 11|2024-01-05|n11|ev_2024
--> 20|2024-01-05|n20|ev_2024
SELECT tableoid::regclass, count(*) FROM ev GROUP BY 1 ORDER BY 1;
--> ev_2024|11
--> ev_2025|8
--> ev_d|6
UPDATE ev SET at = NULL WHERE id = 2;
--> ERROR 23502: null value in column "at" of relation "ev_d" violates not-null constraint
DELETE FROM ev WHERE id IN (4, 14) RETURNING id, at, tableoid::regclass;
--> 4|2024-06-09|ev_2024
--> 14|2025-07-14|ev_2025
DELETE FROM ev WHERE at = '2024-01-05' RETURNING id;
--> 2
--> 11
--> 20
UPDATE ev AS e SET note = v.x, at = v.d FROM (VALUES (5, 'five', DATE '2025-05-05'), (24, 'tf', '2024-02-02')) AS v(i, x, d) WHERE v.i = e.id RETURNING e.id, e.at, e.note, e.tableoid::regclass, v.i;
--> 5|2025-05-05|five|ev_2025|5
--> 24|2024-02-02|tf|ev_2024|24
DELETE FROM ev USING (VALUES (5), (6)) AS v(i) WHERE v.i = ev.id RETURNING ev.*, ev.tableoid::regclass;
--> 6|2024-08-28|n6|ev_2024
--> 5|2025-05-05|five|ev_2025
MERGE INTO ev USING (VALUES (7, 'seven', DATE '2025-05-05'), (100, 'new', '2030-02-02'), (8, 'del', NULL)) AS v(i, x, d) ON v.i = ev.id WHEN MATCHED AND v.x = 'del' THEN DELETE WHEN MATCHED THEN UPDATE SET at = v.d, note = v.x WHEN NOT MATCHED THEN INSERT VALUES (v.i, v.d, v.x);
SELECT *, tableoid::regclass FROM ev ORDER BY id;
--> 1|2024-02-10|n1|ev_2024
--> 3|2024-04-30|x|ev_2024
--> 7|2025-05-05|seven|ev_2025
--> 9|2024-12-26|n9!|ev_2024
--> 10|2025-02-04|n10!|ev_2025
--> 12|2025-04-25|n12|ev_2025
--> 13|2025-06-04|n13|ev_2025
--> 15|2025-08-23|n15|ev_2025
--> 16|2025-10-02|n16|ev_2025
--> 17|2025-11-11|n17|ev_2025
--> 18|2025-12-21|n18|ev_2025
--> 19|2026-01-30|n19|ev_d
--> 21|2026-04-20|n21|ev_d
--> 22|2026-05-30|n22|ev_d
--> 23|2026-07-09|n23|ev_d
--> 24|2024-02-02|tf|ev_2024
--> 25|2026-09-27|n25|ev_d
--> 100|2030-02-02|new|ev_d
WITH d AS (DELETE FROM ev WHERE id < 12 RETURNING *) SELECT count(*), min(at) FROM d;
--> 5|2024-02-10
WITH d AS (UPDATE ev SET at = '2025-07-07' WHERE id = 13 RETURNING *) SELECT * FROM d;
--> 13|2025-07-07|n13
SELECT count(*), min(id), max(id) FROM ev;
--> 13|12|100
UPDATE ev_2025 SET at = '2024-07-07' WHERE id = 13;
--> ERROR 23514: new row for relation "ev_2025" violates partition constraint
UPDATE ev_2025 SET at = '2025-07-08' WHERE id = 13;
INSERT INTO ev VALUES (13, '2025-07-08', 'z') RETURNING *, tableoid::regclass;
--> 13|2025-07-08|z|ev_2025
UPDATE ev SET note = 'both' WHERE ctid = (SELECT ctid FROM ev WHERE id = 13 LIMIT 1) AND tableoid = 'ev_2025'::regclass RETURNING id;
--> 13

CREATE TABLE ev (id INTEGER, at DATE NOT NULL, note TEXT) PARTITION BY RANGE (at);
CREATE TABLE ev_2024 PARTITION OF ev FOR VALUES FROM ('2024-01-01') TO ('2025-01-01');
CREATE TABLE ev_2025 PARTITION OF ev FOR VALUES FROM ('2025-01-01') TO ('2026-01-01');
CREATE TABLE ev_x PARTITION OF ev FOR VALUES FROM ('2025-06-01') TO ('2026-06-01');
--> ERROR 42P17: partition "ev_x" would overlap partition "ev_2025"
CREATE TABLE ev_y PARTITION OF ev FOR VALUES FROM ('2027-06-01') TO ('2026-06-01');
--> ERROR 42P17: empty range bound specified for partition "ev_y"
INSERT INTO ev VALUES (1, '2024-03-01', 'a'), (2, '2025-03-01', 'b'), (3, '2024-12-31', 'c');
INSERT INTO ev VALUES (4, '2030-03-01', 'a');
--> ERROR 23514: no partition of relation "ev" found for row
INSERT INTO ev VALUES (4, NULL, 'a');
--> ERROR 23514: no partition of relation "ev" found for row
SELECT * FROM ev_2024 ORDER BY id;
--> 1|2024-03-01|a
--> 3|2024-12-31|c
SELECT * FROM ev_2025 ORDER BY id;
--> 2|2025-03-01|b
CREATE TABLE ev_d PARTITION OF ev DEFAULT;
INSERT INTO ev VALUES (4, '2030-03-01', 'a');
SELECT * FROM ev_d;
--> 4|2030-03-01|a
CREATE TABLE ev_2030 PARTITION OF ev FOR VALUES FROM ('2030-01-01') TO ('2031-01-01');
--> ERROR 23514: updated partition constraint for default partition "ev_d" would be violated by some row
INSERT INTO ev_2024 VALUES (9, '2025-03-01', 'b');
--> ERROR 23514: new row for relation "ev_2024" violates partition constraint
CREATE TABLE li (id INTEGER, k TEXT) PARTITION BY LIST (k);
CREATE TABLE li_a PARTITION OF li FOR VALUES IN ('a', 'b');
CREATE TABLE li_n PARTITION OF li FOR VALUES IN (NULL);
CREATE TABLE li_x PARTITION OF li FOR VALUES IN ('c', 'b');
--> ERROR 42P17: partition "li_x" would overlap partition "li_a"
INSERT INTO li VALUES (1, 'a'), (2, 'b'), (3, NULL);
INSERT INTO li VALUES (1, 'z');
--> ERROR 23514: no partition of relation "li" found for row
SELECT * FROM li_a ORDER BY id;
--> 1|a
--> 2|b
SELECT * FROM li_n ORDER BY id;
--> 3|NULL
CREATE TABLE ha (id INTEGER PRIMARY KEY, k TEXT) PARTITION BY HASH (id);
CREATE TABLE ha_0 PARTITION OF ha FOR VALUES WITH (MODULUS 3, REMAINDER 0);
CREATE TABLE ha_1 PARTITION OF ha FOR VALUES WITH (MODULUS 3, REMAINDER 1);
CREATE TABLE ha_2 PARTITION OF ha FOR VALUES WITH (MODULUS 3, REMAINDER 2);
INSERT INTO ha SELECT i, 'k' || i FROM generate_series(1, 10) AS i;
SELECT * FROM ha_0 ORDER BY id;
--> 2|k2
--> 4|k4
--> 6|k6
--> 8|k8
SELECT * FROM ha_1 ORDER BY id;
--> 3|k3
--> 7|k7
--> 10|k10
SELECT * FROM ha_2 ORDER BY id;
--> 1|k1
--> 5|k5
--> 9|k9
INSERT INTO ha VALUES (3, 'x');
--> ERROR 23505: duplicate key value violates unique constraint "ha_1_pkey"
CREATE TABLE bad (id INTEGER PRIMARY KEY, k TEXT) PARTITION BY HASH (k);
--> ERROR 0A000: unique constraint on partitioned table must include all partitioning columns

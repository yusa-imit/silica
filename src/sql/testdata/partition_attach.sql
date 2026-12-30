CREATE TABLE m (id INTEGER NOT NULL, city INTEGER, name TEXT DEFAULT 'none', CONSTRAINT pos CHECK (id > 0), PRIMARY KEY (id, city)) PARTITION BY LIST (city);
CREATE INDEX m_name ON m (name);
CREATE TABLE a1 (id INTEGER NOT NULL, city INTEGER NOT NULL, name TEXT);
ALTER TABLE m ATTACH PARTITION a1 FOR VALUES IN (1);
--> ERROR 42804: child table is missing constraint "pos"
ALTER TABLE a1 ADD CONSTRAINT pos CHECK (id > 1);
ALTER TABLE m ATTACH PARTITION a1 FOR VALUES IN (1);
--> ERROR 42804: child table "a1" has different definition for check constraint "pos"
ALTER TABLE a1 DROP CONSTRAINT pos;
ALTER TABLE a1 ADD CONSTRAINT pos CHECK (id > 0);
INSERT INTO a1 VALUES (1, 1, 'a'), (2, 1, 'b'), (3, 2, 'c');
ALTER TABLE m ATTACH PARTITION a1 FOR VALUES IN (1);
--> ERROR 23514: partition constraint of relation "a1" is violated by some row
ALTER TABLE m ATTACH PARTITION a1 FOR VALUES IN (1, 2);
SELECT *, tableoid::regclass FROM m ORDER BY id;
--> 1|1|a|a1
--> 2|1|b|a1
--> 3|2|c|a1
INSERT INTO m VALUES (1, 1, 'x');
--> ERROR 23505: duplicate key value violates unique constraint "a1_pkey"
INSERT INTO a1 VALUES (1, 3, 'x');
--> ERROR 23514: new row for relation "a1" violates partition constraint
INSERT INTO a1 (id, city) VALUES (9, 1) RETURNING *;
--> 9|1|NULL
ALTER TABLE m ATTACH PARTITION a1 FOR VALUES IN (5);
--> ERROR 42809: "a1" is already a partition
CREATE TABLE a2 (name TEXT, id INTEGER NOT NULL, city INTEGER NOT NULL, CONSTRAINT pos CHECK (id > 0));
ALTER TABLE m ATTACH PARTITION a2 FOR VALUES IN (2);
--> ERROR 42P17: partition "a2" would overlap partition "a1"
INSERT INTO a2 VALUES ('d', 4, 4), ('e', 5, 4), ('f', 6, NULL);
--> ERROR 23502: null value in column "city" of relation "a2" violates not-null constraint
INSERT INTO a2 VALUES ('d', 4, 4), ('e', 5, 4);
CREATE INDEX a2_name ON a2 (name);
CREATE INDEX a2_id ON a2 (id);
ALTER TABLE m ATTACH PARTITION a2 FOR VALUES IN (4);
SELECT id, city, name, tableoid::regclass FROM m WHERE name >= 'c' ORDER BY id;
--> 3|2|c|a1
--> 4|4|d|a2
--> 5|4|e|a2
SELECT id, city, name FROM a2 ORDER BY id;
--> 4|4|d
--> 5|4|e
UPDATE m SET city = 4 WHERE id = 3;
SELECT id, city, name, tableoid::regclass FROM m WHERE name >= 'c' ORDER BY id;
--> 3|4|c|a2
--> 4|4|d|a2
--> 5|4|e|a2
CREATE TABLE b (id INTEGER NOT NULL, city INTEGER NOT NULL, name TEXT, more INTEGER, CONSTRAINT pos CHECK (id > 0));
ALTER TABLE m ATTACH PARTITION b DEFAULT;
--> ERROR 42804: table "b" contains column "more" not found in parent "m"
ALTER TABLE b DROP COLUMN more, DROP COLUMN name;
ALTER TABLE m ATTACH PARTITION b DEFAULT;
--> ERROR 42804: child table is missing column "name"
ALTER TABLE b ADD COLUMN name VARCHAR(5);
ALTER TABLE m ATTACH PARTITION b DEFAULT;
--> ERROR 42804: child table "b" has different type for column "name"
ALTER TABLE b ALTER COLUMN name TYPE TEXT, ALTER COLUMN id DROP NOT NULL;
ALTER TABLE m ATTACH PARTITION b DEFAULT;
--> ERROR 42804: column "id" in child table must be marked NOT NULL
ALTER TABLE b ALTER COLUMN id SET NOT NULL;
INSERT INTO b VALUES (7, 4, 'z');
ALTER TABLE m ATTACH PARTITION b DEFAULT;
--> ERROR 23514: partition constraint of relation "b" is violated by some row
UPDATE b SET city = 9;
ALTER TABLE m ATTACH PARTITION b DEFAULT;
ALTER TABLE m ATTACH PARTITION nothing FOR VALUES IN (9);
--> ERROR 42P01: relation "nothing" does not exist
CREATE TABLE c9 (LIKE m INCLUDING ALL);
ALTER TABLE m ATTACH PARTITION c9 FOR VALUES IN (9);
--> ERROR 23514: updated partition constraint for default partition "b" would be violated by some row
DELETE FROM m WHERE city = 9;
ALTER TABLE m ATTACH PARTITION c9 FOR VALUES IN (9);
ALTER TABLE m ATTACH PARTITION m FOR VALUES IN (10);
--> ERROR 42P07: circular inheritance not allowed
CREATE VIEW v AS SELECT 1 AS id;
ALTER TABLE m ATTACH PARTITION v FOR VALUES IN (10);
--> ERROR 42809: ALTER action ATTACH PARTITION cannot be performed on relation "v"
CREATE TABLE sub (id INTEGER NOT NULL, city INTEGER NOT NULL, name TEXT, CONSTRAINT pos CHECK (id > 0)) PARTITION BY RANGE (id);
CREATE TABLE sub1 PARTITION OF sub FOR VALUES FROM (0) TO (100);
INSERT INTO sub VALUES (20, 20, 's'), (21, 21, 's');
ALTER TABLE m ATTACH PARTITION sub FOR VALUES IN (20);
--> ERROR 23514: partition constraint of relation "sub1" is violated by some row
ALTER TABLE m ATTACH PARTITION sub FOR VALUES IN (20, 21);
ALTER TABLE sub ATTACH PARTITION m FOR VALUES FROM (100) TO (200);
--> ERROR 42P07: circular inheritance not allowed
SELECT id, city, name, tableoid::regclass FROM m ORDER BY id;
--> 1|1|a|a1
--> 2|1|b|a1
--> 3|4|c|a2
--> 4|4|d|a2
--> 5|4|e|a2
--> 9|1|NULL|a1
--> 20|20|s|sub1
--> 21|21|s|sub1
INSERT INTO m VALUES (20, 20, 'dup');
--> ERROR 23505: duplicate key value violates unique constraint "sub1_pkey"
ALTER TABLE m DETACH PARTITION nothing;
--> ERROR 42P01: relation "nothing" does not exist
ALTER TABLE m DETACH PARTITION sub1;
--> ERROR 42P01: relation "sub1" is not a partition of relation "m"
ALTER TABLE m DETACH PARTITION sub;
ALTER TABLE m DETACH PARTITION sub;
--> ERROR 42P01: relation "sub" is not a partition of relation "m"
SELECT id, city, name, tableoid::regclass FROM m ORDER BY id;
--> 1|1|a|a1
--> 2|1|b|a1
--> 3|4|c|a2
--> 4|4|d|a2
--> 5|4|e|a2
--> 9|1|NULL|a1
SELECT id, city, name, tableoid::regclass FROM sub ORDER BY id;
--> 20|20|s|sub1
--> 21|21|s|sub1
INSERT INTO sub VALUES (20, 20, 'dup');
--> ERROR 23505: duplicate key value violates unique constraint "sub1_pkey"
INSERT INTO sub VALUES (20, 77, 'any');
INSERT INTO sub VALUES (-20, 77, 'any');
--> ERROR 23514: no partition of relation "sub" found for row
ALTER TABLE sub1 DROP COLUMN name;
--> ERROR 42P16: cannot drop inherited column "name"
ALTER TABLE sub DROP CONSTRAINT pos;
ALTER TABLE m DETACH PARTITION b CONCURRENTLY;
--> ERROR 55000: cannot detach partitions concurrently when a default partition exists
ALTER TABLE m DETACH PARTITION b;
ALTER TABLE m DETACH PARTITION c9 CONCURRENTLY;
ALTER TABLE m DETACH PARTITION c9 FINALIZE;
--> ERROR 42P01: relation "c9" is not a partition of relation "m"
BEGIN;
ALTER TABLE m DETACH PARTITION a2 CONCURRENTLY;
--> ERROR 25001: ALTER TABLE ... DETACH CONCURRENTLY cannot run inside a transaction block
ROLLBACK;
INSERT INTO m VALUES (90, 90, 'x');
--> ERROR 23514: no partition of relation "m" found for row
CREATE TABLE child (id INTEGER, city INTEGER, FOREIGN KEY (id, city) REFERENCES m);
INSERT INTO child VALUES (4, 4);
DO $$ BEGIN ALTER TABLE m DETACH PARTITION a2; EXCEPTION WHEN foreign_key_violation THEN RAISE NOTICE 'refused'; END $$;
--> NOTICE: refused
DELETE FROM child;
ALTER TABLE m DETACH PARTITION a2;
SELECT id, city, name, tableoid::regclass FROM m ORDER BY id;
--> 1|1|a|a1
--> 2|1|b|a1
--> 9|1|NULL|a1
DROP TABLE a1;
--> ERROR 2BP01: cannot drop table a1 because other objects depend on it
INSERT INTO child VALUES (1, 1);
DROP TABLE a1;
--> ERROR 2BP01: cannot drop table a1 because other objects depend on it
DROP TABLE m;
--> ERROR 2BP01: cannot drop table m because other objects depend on it
DROP TABLE m CASCADE;
--> NOTICE: drop cascades to constraint child_id_city_fkey on table child
SELECT * FROM a1;
--> ERROR 42P01: relation "a1" does not exist
SELECT id, city, name FROM a2 ORDER BY id;
--> 3|4|c
--> 4|4|d
--> 5|4|e
SELECT * FROM child;
--> 1|1

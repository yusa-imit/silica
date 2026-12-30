CREATE TABLE plain (id INTEGER);
ALTER TABLE plain ATTACH PARTITION nothing DEFAULT;
--> ERROR 42P17: table "plain" is not partitioned
CREATE TABLE m (id INTEGER, city INTEGER NOT NULL, name TEXT, CHECK (id > 0)) PARTITION BY LIST (city);
CREATE TABLE m1 PARTITION OF m FOR VALUES IN (1);
CREATE TABLE m2 PARTITION OF m FOR VALUES IN (2) PARTITION BY RANGE (id);
CREATE TABLE m2a PARTITION OF m2 FOR VALUES FROM (0) TO (100);
INSERT INTO m SELECT i, i % 2 + 1, 'n' || i FROM generate_series(1, 10) AS i;
ALTER TABLE m1 ADD COLUMN x INTEGER;
--> ERROR 42809: cannot add column to a partition
ALTER TABLE m1 DROP COLUMN name;
--> ERROR 42P16: cannot drop inherited column "name"
ALTER TABLE m1 ALTER COLUMN name TYPE VARCHAR(5);
--> ERROR 42P16: cannot alter inherited column "name"
ALTER TABLE m1 ALTER COLUMN city DROP NOT NULL;
--> ERROR 42P16: column "city" is marked NOT NULL in parent table
ALTER TABLE m1 RENAME COLUMN name TO other;
--> ERROR 42P16: cannot rename inherited column "name"
ALTER TABLE m1 DROP CONSTRAINT m_id_check;
--> ERROR 42P16: cannot drop inherited constraint "m_id_check" of relation "m1"
ALTER TABLE m1 RENAME CONSTRAINT m_id_check TO other;
--> ERROR 42P16: cannot rename inherited constraint "m_id_check"
ALTER TABLE ONLY m ADD COLUMN x INTEGER;
--> ERROR 42P16: column must be added to child tables too
ALTER TABLE ONLY m DROP COLUMN name;
--> ERROR 42P16: cannot drop column from only the partitioned table when partitions exist
ALTER TABLE ONLY m ALTER COLUMN name TYPE VARCHAR(5);
--> ERROR 42P16: type of inherited column "name" must be changed in child tables too
ALTER TABLE ONLY m ALTER COLUMN name SET NOT NULL;
--> ERROR 42P16: constraint must be added to child tables too
ALTER TABLE ONLY m ALTER COLUMN city DROP NOT NULL;
--> ERROR 42P16: cannot remove constraint from only the partitioned table when partitions exist
ALTER TABLE ONLY m RENAME COLUMN name TO other;
--> ERROR 42P16: inherited column "name" must be renamed in child tables too
ALTER TABLE ONLY m ADD CONSTRAINT c CHECK (id < 1000);
--> ERROR 42P16: constraint must be added to child tables too
ALTER TABLE ONLY m DROP CONSTRAINT m_id_check;
--> ERROR 42P16: cannot remove constraint from only the partitioned table when partitions exist
ALTER TABLE ONLY m RENAME CONSTRAINT m_id_check TO other;
--> ERROR 42P16: inherited constraint "m_id_check" must be renamed in child tables too
ALTER TABLE m DROP COLUMN city;
--> ERROR 42P16: cannot drop column "city" because it is part of the partition key of relation "m"
ALTER TABLE m ALTER COLUMN city TYPE BIGINT;
--> ERROR 42P16: cannot alter column "city" because it is part of the partition key of relation "m"
ALTER TABLE m DROP COLUMN id;
--> ERROR 42P16: cannot drop column "id" because it is part of the partition key of relation "m2"
ALTER TABLE m ADD COLUMN n INTEGER GENERATED ALWAYS AS IDENTITY;
--> ERROR 42P16: cannot recursively add identity column to table that has child tables
ALTER TABLE m ADD COLUMN extra INTEGER NOT NULL DEFAULT 7 CHECK (extra > 0);
SELECT * FROM m ORDER BY city, id;
--> 2|1|n2|7
--> 4|1|n4|7
--> 6|1|n6|7
--> 8|1|n8|7
--> 10|1|n10|7
--> 1|2|n1|7
--> 3|2|n3|7
--> 5|2|n5|7
--> 7|2|n7|7
--> 9|2|n9|7
ALTER TABLE m ADD COLUMN num SERIAL;
SELECT count(DISTINCT num), min(num), max(num) FROM m;
--> 10|1|10
INSERT INTO m1 (id, city) VALUES (50, 1) RETURNING num > 10;
--> t
ALTER TABLE m ADD COLUMN twice INTEGER GENERATED ALWAYS AS (id * 2) STORED;
SELECT tableoid::regclass, * FROM m WHERE id < 3 ORDER BY city, id;
--> m1|2|1|n2|7|1|4
--> m2a|1|2|n1|7|6|2
ALTER TABLE m ALTER COLUMN twice DROP EXPRESSION;
ALTER TABLE m1 ALTER COLUMN extra SET DEFAULT 70;
INSERT INTO m (id, city) VALUES (51, 1), (52, 2) RETURNING extra, twice;
--> 7|NULL
--> 7|NULL
ALTER TABLE m ALTER COLUMN extra SET DEFAULT 700;
INSERT INTO m (id, city) VALUES (53, 1), (54, 2) RETURNING extra, twice;
--> 700|NULL
--> 700|NULL
ALTER TABLE m ALTER COLUMN name SET NOT NULL;
--> ERROR 23502: column "name" of relation "m1" contains null values
UPDATE m SET name = 'x' WHERE name IS NULL;
ALTER TABLE m ALTER COLUMN name SET NOT NULL;
INSERT INTO m1 (id, city) VALUES (60, 1);
--> ERROR 23502: null value in column "name" of relation "m1" violates not-null constraint
ALTER TABLE m1 ALTER COLUMN name DROP NOT NULL;
--> ERROR 42P16: column "name" is marked NOT NULL in parent table
ALTER TABLE m ALTER COLUMN name DROP NOT NULL;
INSERT INTO m1 (id, city) VALUES (60, 1);
ALTER TABLE m RENAME COLUMN name TO title;
SELECT id, title FROM m1 WHERE id < 3 ORDER BY id;
--> 2|n2
ALTER TABLE m ALTER COLUMN extra TYPE TEXT USING 'e' || extra;
--> ERROR 42883: operator does not exist: text > integer
SELECT extra, count(*) FROM m2 GROUP BY extra ORDER BY extra;
--> 7|6
--> 700|1
ALTER TABLE m DROP COLUMN extra;
ALTER TABLE m DROP COLUMN num, DROP COLUMN twice;
SELECT * FROM m2a WHERE id < 5 ORDER BY id;
--> 1|2|n1
--> 3|2|n3
ALTER TABLE m ADD CONSTRAINT small CHECK (id < 50);
--> ERROR 23514: check constraint "small" of relation "m1" is violated by some row
ALTER TABLE m ADD CONSTRAINT small CHECK (id < 500);
INSERT INTO m2a VALUES (600, 2, 'x');
--> ERROR 23514: new row for relation "m2a" violates check constraint "small"
INSERT INTO m1 VALUES (600, 1, 'x');
--> ERROR 23514: new row for relation "m1" violates check constraint "small"
ALTER TABLE m RENAME CONSTRAINT small TO tiny;
INSERT INTO m1 VALUES (600, 1, 'x');
--> ERROR 23514: new row for relation "m1" violates check constraint "tiny"
ALTER TABLE m DROP CONSTRAINT tiny;
INSERT INTO m1 VALUES (600, 1, 'x');
ALTER TABLE m ADD CONSTRAINT late CHECK (id < 600) NOT VALID;
INSERT INTO m1 VALUES (601, 1, 'x');
--> ERROR 23514: new row for relation "m1" violates check constraint "late"
ALTER TABLE m VALIDATE CONSTRAINT late;
--> ERROR 23514: check constraint "late" of relation "m1" is violated by some row
DELETE FROM m WHERE id = 600;
ALTER TABLE m VALIDATE CONSTRAINT late;
ALTER TABLE m ADD PRIMARY KEY (id);
--> ERROR 0A000: unique constraint on partitioned table must include all partitioning columns
ALTER TABLE m ADD PRIMARY KEY (id, city);
DELETE FROM m WHERE id = 60;
ALTER TABLE m ADD PRIMARY KEY (id, city);
--> ERROR 42P16: multiple primary keys for table "m" are not allowed
INSERT INTO m1 VALUES (1, 2, 'x');
--> ERROR 23514: new row for relation "m1" violates partition constraint
INSERT INTO m1 VALUES (2, 1, 'x');
--> ERROR 23505: duplicate key value violates unique constraint "m1_pkey"
ALTER TABLE m1 DROP CONSTRAINT m1_pkey;
--> ERROR 42P16: cannot drop inherited constraint "m1_pkey" of relation "m1"
ALTER TABLE m DROP CONSTRAINT m_pkey;
INSERT INTO m1 VALUES (2, 1, 'x');
CREATE TABLE city (id INTEGER PRIMARY KEY);
INSERT INTO city VALUES (1), (2);
ALTER TABLE ONLY m ADD CONSTRAINT to_city FOREIGN KEY (city) REFERENCES city;
--> ERROR 42809: cannot use ONLY for foreign key on partitioned table "m" referencing relation "city"
ALTER TABLE m ADD CONSTRAINT to_city FOREIGN KEY (city) REFERENCES city;
DELETE FROM city WHERE id = 1;
--> ERROR 23503: update or delete on table "city" violates foreign key constraint "to_city" on table "m"
ALTER TABLE m1 DROP CONSTRAINT to_city;
--> ERROR 42P16: cannot drop inherited constraint "to_city" of relation "m1"
ALTER TABLE m DROP CONSTRAINT to_city;
DELETE FROM city WHERE id = 1;
CREATE UNIQUE INDEX one ON m (id);
--> ERROR 0A000: unique constraint on partitioned table must include all partitioning columns
CREATE UNIQUE INDEX one ON m (id, city);
--> ERROR 23505: could not create unique index "m1_id_city_idx"
DELETE FROM m WHERE id = 2;
CREATE UNIQUE INDEX one ON m (id, city);
ALTER TABLE m ADD CONSTRAINT one UNIQUE USING INDEX one;
--> ERROR 0A000: ALTER TABLE / ADD CONSTRAINT USING INDEX is not supported on partitioned tables
DROP INDEX m1_id_city_idx;
--> ERROR 2BP01: cannot drop index m1_id_city_idx because index one requires it
DROP INDEX one;
CREATE INDEX CONCURRENTLY two ON m (id);
--> ERROR 0A000: cannot create index on partitioned table "m" concurrently
CREATE INDEX two ON ONLY m (id);
CREATE INDEX two_1 ON m1 (id);
ALTER INDEX two ATTACH PARTITION two_1;
ALTER INDEX two ATTACH PARTITION two_1;
CREATE INDEX wrong_1 ON m1 (title);
ALTER INDEX two ATTACH PARTITION wrong_1;
--> ERROR 55000: cannot attach index "wrong_1" as a partition of index "two"
CREATE INDEX right_1 ON m1 (id);
ALTER INDEX two ATTACH PARTITION right_1;
--> ERROR 55000: cannot attach index "right_1" as a partition of index "two"
ALTER INDEX two ATTACH PARTITION one_1;
--> ERROR 42P01: relation "one_1" does not exist
ALTER INDEX two_1 ATTACH PARTITION right_1;
--> ERROR 42809: ALTER action ATTACH PARTITION cannot be performed on relation "two_1"

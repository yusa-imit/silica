CREATE FUNCTION f(INTEGER) RETURNS INTEGER LANGUAGE sql IMMUTABLE AS 'SELECT $1 % 3';
CREATE TYPE mood AS ENUM ('sad', 'ok');
CREATE TABLE m (id INTEGER, at DATE, how mood) PARTITION BY LIST (f(id));
CREATE TABLE m0 PARTITION OF m FOR VALUES IN (0);
CREATE TABLE m1 PARTITION OF m FOR VALUES IN (1, 2) PARTITION BY LIST (how);
CREATE TABLE m1s PARTITION OF m1 FOR VALUES IN ('sad');
INSERT INTO m VALUES (3, NULL, 'ok'), (4, NULL, 'sad');
INSERT INTO m VALUES (4, NULL, 'ok');
--> ERROR 23514: no partition of relation "m1" found for row
SELECT tableoid::regclass, * FROM m ORDER BY id;
--> m0|3|NULL|ok
--> m1s|4|NULL|sad
DROP FUNCTION f;
--> ERROR 2BP01: cannot drop function f(integer) because other objects depend on it
DROP TYPE mood;
--> ERROR 2BP01: cannot drop type mood because other objects depend on it
ALTER TABLE m RENAME COLUMN id TO num;
ALTER TABLE m DROP COLUMN num;
--> ERROR 42P16: cannot drop column "num" because it is part of the partition key of relation "m"
ALTER TABLE m DROP COLUMN num CASCADE;
--> ERROR 42P16: cannot drop column "num" because it is part of the partition key of relation "m"
ALTER TYPE mood RENAME VALUE 'sad' TO 'bad';
SELECT pg_get_partkeydef('m'::regclass), pg_get_expr(relpartbound, oid) FROM pg_class WHERE relname IN ('m1s');
--> LIST (f(num))|FOR VALUES IN ('bad')
INSERT INTO m VALUES (4, NULL, 'bad');
CREATE TABLE copy1 (LIKE m INCLUDING ALL);
SELECT relkind, relispartition FROM pg_class WHERE relname = 'copy1';
--> r|f
CREATE TABLE copy2 AS SELECT * FROM m;
CREATE TABLE src (id INTEGER, how mood);
INSERT INTO src VALUES (4, 'ok'), (9, 'ok');
MERGE INTO ONLY m USING src ON m.num = src.id WHEN MATCHED THEN DELETE WHEN NOT MATCHED THEN INSERT VALUES (src.id, NULL, src.how);
--> ERROR 23514: no partition of relation "m1" found for row
SELECT count(*) FROM m;
--> 3
DROP FUNCTION f CASCADE;
--> NOTICE: drop cascades to table m
SELECT count(*) FROM pg_class WHERE relname IN ('m', 'm0', 'm1', 'm1s');
--> 0
CREATE TABLE t (id INTEGER) PARTITION BY RANGE (id);
LOCK TABLE t IN SHARE MODE;
--> ERROR 25P01: LOCK TABLE can only be used in transaction blocks
SELECT * FROM t FOR UPDATE;
CREATE TABLE t1 PARTITION OF t FOR VALUES FROM (0) TO (10);
CREATE TABLE t2 (id INTEGER);
INSERT INTO t2 VALUES (50);
ALTER TABLE t ATTACH PARTITION t2 FOR VALUES FROM (10) TO (20);
--> ERROR 23514: partition constraint of relation "t2" is violated by some row
COMMENT ON COLUMN t.id IS 'x';
CREATE TABLE u (id INTEGER PRIMARY KEY) PARTITION BY RANGE (id) WITH (fillfactor=70);
--> ERROR 42809: cannot specify storage parameters for a partitioned table
CREATE UNLOGGED TABLE u2 (id INTEGER) PARTITION BY RANGE (id);
CREATE TABLE u3 (id INTEGER) PARTITION BY RANGE (id) TABLESPACE pg_default;
--> ERROR 0A000: cannot specify default tablespace for partitioned relations
CREATE TYPE e AS ENUM ('a', 'c');
CREATE TABLE pe (x e, n INTEGER) PARTITION BY LIST (x);
CREATE TABLE pe1 PARTITION OF pe FOR VALUES IN ('a');
CREATE TABLE pe2 PARTITION OF pe FOR VALUES IN ('c');
CREATE TABLE pr (x e, n INTEGER) PARTITION BY RANGE (x, n);
CREATE TABLE pr1 PARTITION OF pr FOR VALUES FROM ('a', MINVALUE) TO ('c', 5);
CREATE TABLE ph (x e) PARTITION BY HASH (x);
CREATE TABLE ph1 PARTITION OF ph FOR VALUES WITH (MODULUS 1, REMAINDER 0);
INSERT INTO pe VALUES ('a', 1), ('c', 2);
INSERT INTO pr VALUES ('a', 1), ('c', 2);
ALTER TYPE e RENAME VALUE 'c' TO 'z';
ALTER TYPE e ADD VALUE 'b' BEFORE 'z';
SELECT relname, pg_get_expr(relpartbound, oid) FROM pg_class WHERE relname LIKE 'p__' AND relispartition ORDER BY 1;
--> pe1|FOR VALUES IN ('a')
--> pe2|FOR VALUES IN ('z')
--> ph1|FOR VALUES WITH (modulus 1, remainder 0)
--> pr1|FOR VALUES FROM ('a', MINVALUE) TO ('z', 5)
INSERT INTO pr VALUES ('b', 3), ('z', 4);
INSERT INTO pr VALUES ('z', 6);
--> ERROR 23514: no partition of relation "pr" found for row
INSERT INTO pe VALUES ('z', 3);
INSERT INTO pe VALUES ('b', 3);
--> ERROR 23514: no partition of relation "pe" found for row
SELECT tableoid::regclass, * FROM pe ORDER BY n;
--> pe1|a|1
--> pe2|z|2
--> pe2|z|3
SELECT tableoid::regclass, * FROM pr ORDER BY n;
--> pr1|a|1
--> pr1|z|2
--> pr1|b|3
--> pr1|z|4
SELECT * FROM pe WHERE x = 'z' ORDER BY n;
--> z|2
--> z|3
CREATE TABLE um (id INTEGER) PARTITION BY RANGE (id) USING heap;
--> ERROR 0A000: specifying a table access method is not supported on a partitioned table
CREATE TABLE uj (id JSON) PARTITION BY LIST (id);
--> ERROR 42704: data type json has no default operator class for access method "btree"
CREATE TABLE uj (id JSON) PARTITION BY HASH (id);
--> ERROR 42704: data type json has no default operator class for access method "hash"

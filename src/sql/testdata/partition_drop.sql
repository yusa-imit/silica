CREATE TABLE m (id INTEGER, city INTEGER NOT NULL, name TEXT, PRIMARY KEY (id, city)) PARTITION BY LIST (city);
CREATE TABLE m1 PARTITION OF m FOR VALUES IN (1);
CREATE TABLE m2 PARTITION OF m FOR VALUES IN (2) PARTITION BY RANGE (id);
CREATE TABLE m2a PARTITION OF m2 FOR VALUES FROM (0) TO (50);
CREATE TABLE m2b PARTITION OF m2 FOR VALUES FROM (50) TO (200);
CREATE INDEX m_name ON m (name);
INSERT INTO m SELECT i, i % 2 + 1, 'n' || i % 5 FROM generate_series(1, 100) AS i;
ANALYZE m;
SELECT relname, reltuples FROM pg_class WHERE relname IN ('m', 'm1', 'm2', 'm2a', 'm2b') ORDER BY 1;
--> m|100
--> m1|50
--> m2|50
--> m2a|25
--> m2b|25
SELECT tablename, attname, null_frac, n_distinct FROM pg_stats WHERE tablename LIKE 'm%' ORDER BY 1, 2;
--> m|city|0|2
--> m|id|0|-1
--> m|name|0|5
--> m1|city|0|1
--> m1|id|0|-1
--> m1|name|0|5
--> m2|city|0|1
--> m2|id|0|-1
--> m2|name|0|5
--> m2a|city|0|1
--> m2a|id|0|-1
--> m2a|name|0|-0.2
--> m2b|city|0|1
--> m2b|id|0|-1
--> m2b|name|0|-0.2
ANALYZE;
VACUUM m;
VACUUM ANALYZE m;
REINDEX TABLE m;
REINDEX INDEX m_name;
REINDEX INDEX m_pkey;
LOCK TABLE m;
--> ERROR 25P01: LOCK TABLE can only be used in transaction blocks
SELECT count(*) FROM m WHERE name = 'n1';
--> 20
TRUNCATE ONLY m;
--> ERROR 42809: cannot truncate only a partitioned table
TRUNCATE ONLY m2a;
SELECT count(*) FROM m;
--> 75
CREATE TABLE child (id INTEGER, city INTEGER, FOREIGN KEY (id, city) REFERENCES m ON DELETE CASCADE);
INSERT INTO child VALUES (1, 2);
--> ERROR 23503: insert or update on table "child" violates foreign key constraint "child_id_city_fkey"
INSERT INTO child VALUES (51, 2), (2, 1);
TRUNCATE m;
--> ERROR 0A000: cannot truncate a table referenced in a foreign key constraint
TRUNCATE m2b;
--> ERROR 0A000: cannot truncate a table referenced in a foreign key constraint
TRUNCATE m2b, child;
SELECT count(*) FROM m;
--> 50
INSERT INTO child VALUES (2, 1);
TRUNCATE m1 CASCADE;
--> NOTICE: truncate cascades to table "child"
SELECT count(*) FROM child;
--> 0
ALTER TABLE m RENAME TO big;
ALTER TABLE m2 RENAME TO big2;
ALTER TABLE m2a RENAME TO big2a;
INSERT INTO big VALUES (7, 2, 'seven'), (8, 1, 'eight') RETURNING tableoid::regclass, *;
--> big2a|7|2|seven
--> m1|8|1|eight
ALTER INDEX m_name RENAME TO big_name;
ALTER TABLE big RENAME CONSTRAINT m_pkey TO big_pkey;
CREATE TABLE big3 PARTITION OF big FOR VALUES IN (3);
INSERT INTO big VALUES (7, 3, 'x'), (7, 3, 'y');
--> ERROR 23505: duplicate key value violates unique constraint "big3_pkey"
DROP INDEX big_name;
INSERT INTO big VALUES (7, 3, 'x') ON CONFLICT DO NOTHING RETURNING *;
--> 7|3|x
CREATE SCHEMA other;
ALTER TABLE big2 SET SCHEMA other;
SELECT tableoid::regclass, * FROM big ORDER BY city, id;
--> m1|8|1|eight
--> big2a|7|2|seven
--> big3|7|3|x
ALTER TABLE big SET SCHEMA other;
SELECT tableoid::regclass, * FROM other.big ORDER BY city, id;
--> m1|8|1|eight
--> big2a|7|2|seven
--> big3|7|3|x
ALTER TABLE other.big DROP CONSTRAINT big_pkey;
--> ERROR 2BP01: cannot drop constraint big_pkey on table other.big because other objects depend on it
ALTER TABLE other.big DROP CONSTRAINT big_pkey CASCADE;
--> NOTICE: drop cascades to constraint child_id_city_fkey on table child
INSERT INTO other.big VALUES (7, 3, 'x'), (7, 3, 'y');
SELECT count(*) FROM other.big;
--> 5
DROP TABLE big3;
SELECT count(*) FROM other.big;
--> 2
INSERT INTO other.big VALUES (7, 3, 'x');
--> ERROR 23514: no partition of relation "big" found for row
CREATE VIEW v AS SELECT * FROM big2a;
DROP TABLE other.big;
--> ERROR 2BP01: cannot drop table other.big because other objects depend on it
DROP TABLE other.big CASCADE;
--> NOTICE: drop cascades to view v
SELECT * FROM big2a;
--> ERROR 42P01: relation "big2a" does not exist
SELECT relname FROM pg_class WHERE relname LIKE 'big%' OR relname LIKE 'm%' ORDER BY 1;

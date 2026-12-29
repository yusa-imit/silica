-- Views that keep the rows of their query. See `answer_file_test.zig`.
CREATE TABLE t (id int PRIMARY KEY, n int, s text);
INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'a');
CREATE MATERIALIZED VIEW m AS SELECT s, sum(n) AS total, count(*) FROM t GROUP BY s;
SELECT * FROM m ORDER BY 1;
--> a|40|2
--> b|20|1
INSERT INTO t VALUES (4, 40, 'c');
SELECT * FROM m ORDER BY 1;
--> a|40|2
--> b|20|1
REFRESH MATERIALIZED VIEW m;
SELECT * FROM m ORDER BY 1;
--> a|40|2
--> b|20|1
--> c|40|1
CREATE MATERIALIZED VIEW m AS SELECT 1;
--> ERROR 42P07: relation "m" already exists
CREATE MATERIALIZED VIEW IF NOT EXISTS m AS SELECT 1;
--> NOTICE: relation "m" already exists, skipping
CREATE MATERIALIZED VIEW e (a, b) AS SELECT id, n FROM t WHERE n > 15 WITH NO DATA;
SELECT * FROM e;
--> ERROR 55000: materialized view "e" has not been populated
SELECT count(*) FROM e WHERE a = 1;
--> ERROR 55000: materialized view "e" has not been populated
CREATE VIEW over_e AS SELECT a FROM e;
SELECT * FROM over_e;
--> ERROR 55000: materialized view "e" has not been populated
SELECT 1 WHERE EXISTS (SELECT 1 FROM e);
--> ERROR 55000: materialized view "e" has not been populated
REFRESH MATERIALIZED VIEW CONCURRENTLY e;
--> ERROR 0A000: CONCURRENTLY cannot be used when the materialized view is not populated
CREATE UNIQUE INDEX e_a ON e (a);
SELECT * FROM e WHERE a = 1;
--> ERROR 55000: materialized view "e" has not been populated
REFRESH MATERIALIZED VIEW CONCURRENTLY e;
--> ERROR 0A000: CONCURRENTLY cannot be used when the materialized view is not populated
REFRESH MATERIALIZED VIEW e WITH DATA;
SELECT * FROM e ORDER BY a;
--> 2|20
--> 3|30
--> 4|40
UPDATE t SET n = 21 WHERE id = 2;
REFRESH MATERIALIZED VIEW CONCURRENTLY e;
SELECT * FROM e WHERE a = 2;
--> 2|21
REFRESH MATERIALIZED VIEW CONCURRENTLY e WITH NO DATA;
--> ERROR 42601: CONCURRENTLY and WITH NO DATA options cannot be used together
REFRESH MATERIALIZED VIEW CONCURRENTLY m;
--> ERROR 55000: cannot refresh materialized view "public.m" concurrently
REFRESH MATERIALIZED VIEW e WITH NO DATA;
SELECT * FROM e;
--> ERROR 55000: materialized view "e" has not been populated
REFRESH MATERIALIZED VIEW e;
SELECT * FROM over_e ORDER BY 1;
--> 2
--> 3
--> 4
INSERT INTO m VALUES ('x', 1, 1);
--> ERROR 42809: cannot change materialized view "m"
UPDATE m SET s = 'x';
--> ERROR 42809: cannot change materialized view "m"
DELETE FROM m;
--> ERROR 42809: cannot change materialized view "m"
TRUNCATE m;
--> ERROR 42809: "m" is not a table
MERGE INTO m USING t ON false WHEN NOT MATCHED THEN INSERT VALUES ('x', 1, 1);
--> ERROR 0A000: cannot execute MERGE on relation "m"
SELECT * FROM m FOR UPDATE;
--> ERROR 42809: cannot lock rows in materialized view "m"
CREATE TRIGGER tr BEFORE INSERT ON m FOR EACH ROW EXECUTE FUNCTION nothing();
--> ERROR 42809: relation "m" cannot have triggers
CREATE POLICY p ON m USING (true);
--> ERROR 42809: "m" is not a table
ALTER TABLE m ENABLE ROW LEVEL SECURITY;
--> ERROR 42809: ALTER action ENABLE ROW SECURITY cannot be performed on relation "m"
CREATE TABLE child (id int REFERENCES e);
--> ERROR 42809: referenced relation "e" is not a table
ALTER TABLE m ADD COLUMN x int;
--> ERROR 42809: ALTER action ADD COLUMN cannot be performed on relation "m"
ALTER TABLE m DROP COLUMN s;
--> ERROR 42809: ALTER action DROP COLUMN cannot be performed on relation "m"
ALTER TABLE m ADD CHECK (total > 0);
--> ERROR 42809: ALTER action ADD CONSTRAINT cannot be performed on relation "m"
ALTER TABLE m ALTER COLUMN s SET DEFAULT 'x';
--> ERROR 42809: ALTER action ALTER COLUMN ... SET DEFAULT cannot be performed on relation "m"
ALTER TABLE m ALTER COLUMN s TYPE int;
--> ERROR 42809: ALTER action ALTER COLUMN ... SET DATA TYPE cannot be performed on relation "m"
DROP TABLE m;
--> ERROR 42809: "m" is not a table
DROP VIEW m;
--> ERROR 42809: "m" is not a view
DROP MATERIALIZED VIEW t;
--> ERROR 42809: "t" is not a materialized view
DROP MATERIALIZED VIEW over_e;
--> ERROR 42809: "over_e" is not a materialized view
DROP MATERIALIZED VIEW nothing;
--> ERROR 42P01: materialized view "nothing" does not exist
DROP MATERIALIZED VIEW IF EXISTS nothing;
--> NOTICE: materialized view "nothing" does not exist, skipping
REFRESH MATERIALIZED VIEW t;
--> ERROR 0A000: "t" is not a materialized view
REFRESH MATERIALIZED VIEW over_e;
--> ERROR 42809: "over_e" is not a table or materialized view
REFRESH MATERIALIZED VIEW nothing;
--> ERROR 42P01: relation "nothing" does not exist
DROP TABLE t;
--> ERROR 2BP01: cannot drop table t because other objects depend on it
DROP MATERIALIZED VIEW e;
--> ERROR 2BP01: cannot drop materialized view e because other objects depend on it
SELECT relname, relkind, relispopulated, relhasindex FROM pg_class WHERE relname IN ('m', 'e', 't', 'over_e') ORDER BY 1;
--> e|m|t|t
--> m|m|t|f
--> over_e|v|t|f
--> t|r|t|t
SELECT schemaname, matviewname, hasindexes, ispopulated FROM pg_matviews ORDER BY 2;
--> public|e|t|t
--> public|m|f|t
SELECT pg_get_viewdef('e'::regclass) IS NOT NULL;
--> t
SELECT viewname FROM pg_views WHERE schemaname = 'public' ORDER BY 1;
--> over_e
SELECT table_name, table_type FROM information_schema.tables WHERE table_schema = 'public' ORDER BY 1;
--> over_e|VIEW
--> t|BASE TABLE
SELECT count(*) FROM information_schema.columns WHERE table_name = 'm';
--> 0
SELECT attname, format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'm'::regclass AND attnum > 0 ORDER BY attnum;
--> s|text
--> total|bigint
--> count|bigint
COMMENT ON MATERIALIZED VIEW m IS 'sums';
COMMENT ON TABLE m IS 'sums';
--> ERROR 42809: "m" is not a table
COMMENT ON COLUMN m.s IS 'a letter';
SELECT obj_description('m'::regclass), col_description('m'::regclass, 1);
--> sums|a letter
COMMENT ON MATERIALIZED VIEW t IS 'x';
--> ERROR 42809: "t" is not a materialized view
COMMENT ON VIEW m IS 'x';
--> ERROR 42809: "m" is not a view
ALTER MATERIALIZED VIEW m RENAME TO sums;
ALTER MATERIALIZED VIEW sums RENAME COLUMN s TO letter;
SELECT letter, total FROM sums ORDER BY 1;
--> a|40
--> b|20
--> c|40
REFRESH MATERIALIZED VIEW sums;
SELECT letter, total FROM sums ORDER BY 1;
--> a|40
--> b|21
--> c|40
ALTER MATERIALIZED VIEW t RENAME TO tt;
--> ERROR 42809: "t" is not a materialized view
ALTER MATERIALIZED VIEW IF EXISTS nothing RENAME TO tt;
--> NOTICE: relation "nothing" does not exist, skipping
ALTER MATERIALIZED VIEW nothing RENAME TO tt;
--> ERROR 42P01: relation "nothing" does not exist
ALTER TABLE sums RENAME TO m;
CREATE SCHEMA app;
ALTER MATERIALIZED VIEW m SET SCHEMA app;
SELECT count(*) FROM app.m;
--> 3
REFRESH MATERIALIZED VIEW app.m;
SELECT 'app.m'::regclass;
--> app.m
DROP MATERIALIZED VIEW app.m;
CREATE MATERIALIZED VIEW a AS SELECT a FROM e;
CREATE MATERIALIZED VIEW b AS SELECT * FROM over_e;
REFRESH MATERIALIZED VIEW e;
DROP MATERIALIZED VIEW e CASCADE;
--> NOTICE: drop cascades to 3 other objects
SELECT count(*) FROM pg_matviews;
--> 0
CREATE TEMP TABLE tmp (a int);
CREATE MATERIALIZED VIEW x AS SELECT * FROM tmp;
--> ERROR 0A000: materialized views must not use temporary tables or views
CREATE MATERIALIZED VIEW x AS SELECT 1 AS a, 2 AS a;
--> ERROR 42701: column "a" specified more than once
CREATE MATERIALIZED VIEW x (a, b, c) AS SELECT 1, 2;
--> ERROR 42601: too many column names were specified
CREATE MATERIALIZED VIEW x AS SELECT * FROM nothing;
--> ERROR 42P01: relation "nothing" does not exist
CREATE MATERIALIZED VIEW x AS SELECT 1 / 0;
--> ERROR 22012: division by zero
CREATE MATERIALIZED VIEW x AS VALUES (1, 'a'), (1, 'b');
CREATE UNIQUE INDEX ON x (column1);
--> ERROR 23505: could not create unique index "x_column1_idx"
CREATE UNIQUE INDEX ON x (column2);
CREATE INDEX ON x (column1);
SELECT column2 FROM x WHERE column1 = 1 ORDER BY 1;
--> a
--> b
DROP MATERIALIZED VIEW x;
CREATE TABLE d (a int);
CREATE MATERIALIZED VIEW x AS SELECT a FROM d;
CREATE UNIQUE INDEX x_a ON x (a);
INSERT INTO d VALUES (1), (1);
REFRESH MATERIALIZED VIEW x;
--> ERROR 23505: could not create unique index "x_a"
REFRESH MATERIALIZED VIEW CONCURRENTLY x;
--> ERROR 21000: new data for materialized view "x" contains duplicate rows without any null columns
SELECT * FROM x;
BEGIN;
DELETE FROM d;
REFRESH MATERIALIZED VIEW x;
INSERT INTO d VALUES (5);
REFRESH MATERIALIZED VIEW x;
SELECT * FROM x;
--> 5
ROLLBACK;
SELECT * FROM x;
DROP TABLE d CASCADE;
--> NOTICE: drop cascades to materialized view x
SELECT * FROM x;
--> ERROR 42P01: relation "x" does not exist
-- A trigger that keeps such a view up to date, and what depends on it.
CREATE TABLE sales (id int PRIMARY KEY, n int, s text);
INSERT INTO sales VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'a');
CREATE MATERIALIZED VIEW big AS SELECT s, n * 2 AS twice, ARRAY[id] AS ids FROM sales WITH DATA;
CREATE UNIQUE INDEX big_twice ON big (twice);
CREATE INDEX ON big (lower(s)) WHERE twice > 5;
SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'big' ORDER BY 1;
--> big_lower_idx|CREATE INDEX big_lower_idx ON public.big USING btree (lower(s)) WHERE (twice > 5)
--> big_twice|CREATE UNIQUE INDEX big_twice ON public.big USING btree (twice)
CREATE FUNCTION again() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN REFRESH MATERIALIZED VIEW CONCURRENTLY big; RETURN NULL; END $$;
CREATE TRIGGER again AFTER INSERT OR UPDATE OR DELETE ON sales FOR EACH STATEMENT EXECUTE FUNCTION again();
INSERT INTO sales (id, n, s) VALUES (4, 40, 'd');
SELECT * FROM big ORDER BY twice;
--> a|20|{1}
--> b|40|{2}
--> a|60|{3}
--> d|80|{4}
UPDATE sales SET n = 11 WHERE id = 1;
SELECT * FROM big WHERE twice = 22;
--> a|22|{1}
DELETE FROM sales WHERE id = 4;
SELECT * FROM big ORDER BY twice;
--> a|22|{1}
--> b|40|{2}
--> a|60|{3}
WITH x AS (INSERT INTO sales (id, n) VALUES (9, 9) RETURNING id) SELECT * FROM x;
--> 9
SELECT * FROM big WHERE twice = 18;
--> NULL|18|{9}
DO $$ BEGIN EXECUTE 'REFRESH MATERIALIZED VIEW ' || quote_ident('big'); END $$;
CREATE MATERIALIZED VIEW w AS WITH x AS (SELECT id FROM sales) SELECT * FROM x;
SELECT big.s, w.id FROM big JOIN w ON w.id * 10 = big.twice / 2 ORDER BY 2;
--> b|2
--> a|3
SELECT count(*) FROM (SELECT * FROM sales JOIN big ON big.twice = sales.n * 2 FOR UPDATE OF sales) AS q;
--> 4
CREATE TABLE like_big (LIKE big INCLUDING INDEXES);
SELECT count(*) FROM pg_indexes WHERE tablename = 'like_big';
--> 2
SELECT row_to_json(x) FROM big x ORDER BY twice LIMIT 1;
--> {"s":null,"twice":18,"ids":[9]}
CREATE TYPE big AS ENUM ('a');
--> ERROR 42710: type "big" already exists
CREATE TABLE big (a int);
--> ERROR 42P07: relation "big" already exists
CREATE VIEW big AS SELECT 1;
--> ERROR 42P07: relation "big" already exists
CREATE SEQUENCE big;
--> ERROR 42P07: relation "big" already exists
CREATE MATERIALIZED VIEW sales AS SELECT 1;
--> ERROR 42P07: relation "sales" already exists
ALTER INDEX big_twice RENAME TO big_double;
DROP INDEX big_double;
REFRESH MATERIALIZED VIEW CONCURRENTLY big;
--> ERROR 55000: cannot refresh materialized view "public.big" concurrently
DROP TABLE sales;
--> ERROR 2BP01: cannot drop table sales because other objects depend on it
CREATE FUNCTION rows_of_w() RETURNS SETOF w LANGUAGE sql AS 'SELECT * FROM w';
SELECT count(*) FROM rows_of_w();
--> 4
DROP MATERIALIZED VIEW w;
--> ERROR 2BP01: cannot drop materialized view w because other objects depend on it
DROP MATERIALIZED VIEW w CASCADE;
--> NOTICE: drop cascades to function rows_of_w()
CREATE FUNCTION twice(int) RETURNS int LANGUAGE sql AS 'SELECT $1 * 2';
CREATE MATERIALIZED VIEW w AS SELECT twice(id) FROM sales;
DROP FUNCTION twice(int);
--> ERROR 2BP01: cannot drop function twice(integer) because other objects depend on it
DROP FUNCTION twice(int) CASCADE;
--> NOTICE: drop cascades to materialized view w
SELECT count(*) FROM pg_class WHERE relname = 'w';
--> 0
CREATE SCHEMA shop;
CREATE MATERIALIZED VIEW shop.one AS SELECT 1 AS a;
SET search_path = shop;
SELECT a FROM one;
--> 1
REFRESH MATERIALIZED VIEW one;
RESET search_path;
DROP SCHEMA shop;
--> ERROR 2BP01: cannot drop schema shop because other objects depend on it
DROP SCHEMA shop CASCADE;
--> NOTICE: drop cascades to materialized view shop.one
SELECT relname FROM pg_class WHERE relkind = 'm' ORDER BY 1;
--> big

CREATE TABLE t (a int, b int GENERATED ALWAYS AS (a * 2) STORED, c int, i int GENERATED ALWAYS AS IDENTITY);
INSERT INTO t (a, c) VALUES (1, 2);
ALTER TABLE t ALTER COLUMN c DROP EXPRESSION;
--> ERROR 55000: column "c" of relation "t" is not a stored generated column
ALTER TABLE t ALTER c DROP EXPRESSION IF EXISTS;
--> NOTICE: column "c" of relation "t" is not a stored generated column, skipping
ALTER TABLE t ALTER COLUMN nix DROP EXPRESSION IF EXISTS;
--> ERROR 42703: column "nix" of relation "t" does not exist
ALTER TABLE t ALTER COLUMN i DROP EXPRESSION;
--> ERROR 55000: column "i" of relation "t" is not a stored generated column
ALTER TABLE t ALTER COLUMN b DROP DEFAULT;
--> ERROR 42601: column "b" of relation "t" is a generated column
ALTER TABLE t ALTER COLUMN b DROP IDENTITY;
--> ERROR 55000: column "b" of relation "t" is not an identity column
ALTER TABLE t ALTER COLUMN b DROP IDENTITY IF EXISTS;
--> NOTICE: column "b" of relation "t" is not an identity column, skipping
ALTER TABLE t ALTER COLUMN b DROP EXPRESSION;
INSERT INTO t VALUES (5, 6, 7);
SELECT * FROM t ORDER BY a;
--> 1|2|2|1
--> 5|6|7|2
UPDATE t SET a = 9 WHERE a = 1;
SELECT * FROM t ORDER BY a;
--> 5|6|7|2
--> 9|2|2|1
ALTER TABLE t DROP COLUMN a;
SELECT * FROM t ORDER BY b;
--> 2|2|1
--> 6|7|2
SELECT attname, attgenerated, atthasdef FROM pg_attribute WHERE attrelid = 't'::regclass AND attnum > 0 AND NOT attisdropped ORDER BY attnum;
--> b||f
--> c||f
--> i||f
CREATE VIEW v AS SELECT 1 AS a;
ALTER VIEW v ALTER COLUMN a DROP EXPRESSION;
--> ERROR 42809: ALTER action ALTER COLUMN ... DROP EXPRESSION cannot be performed on relation "v"
ALTER TABLE v ALTER COLUMN a DROP EXPRESSION;
--> ERROR 42809: ALTER action ALTER COLUMN ... DROP EXPRESSION cannot be performed on relation "v"
CREATE MATERIALIZED VIEW mv AS SELECT 1 AS a;
ALTER TABLE mv ALTER COLUMN a DROP EXPRESSION;
--> ERROR 42809: ALTER action ALTER COLUMN ... DROP EXPRESSION cannot be performed on relation "mv"

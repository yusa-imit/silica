CREATE TABLE t (id int, a int, b int GENERATED ALWAYS AS (a * 2) STORED, c text, d int GENERATED ALWAYS AS (length(c)) STORED, e int GENERATED ALWAYS AS (a + 1) STORED);
INSERT INTO t (id, a, c) VALUES (0, 1, 'x');
CREATE INDEX bi ON t (b);
CREATE VIEW v AS SELECT b FROM t;
CREATE VIEW w AS SELECT id FROM t;
ALTER TABLE t DROP COLUMN a;
--> ERROR 2BP01: cannot drop column a of table t because other objects depend on it
ALTER TABLE t DROP COLUMN c;
--> ERROR 2BP01: cannot drop column c of table t because other objects depend on it
ALTER TABLE t DROP COLUMN c CASCADE;
--> NOTICE: drop cascades to column d of table t
SELECT * FROM t;
--> 0|1|2|2
ALTER TABLE t DROP COLUMN a CASCADE;
--> NOTICE: drop cascades to 3 other objects
SELECT * FROM t;
--> 0
SELECT * FROM v;
--> ERROR 42P01: relation "v" does not exist
SELECT * FROM w;
--> 0
CREATE TABLE x (a int, b int CHECK (b > a), c int GENERATED ALWAYS AS (a) STORED);
CREATE INDEX xi ON x ((a + b));
ALTER TABLE x DROP COLUMN a;
--> ERROR 2BP01: cannot drop column a of table x because other objects depend on it
ALTER TABLE x DROP COLUMN IF EXISTS a CASCADE;
--> NOTICE: drop cascades to column c of table x
ALTER TABLE x DROP COLUMN IF EXISTS c;
--> NOTICE: column "c" of relation "x" does not exist, skipping
INSERT INTO x VALUES (1);
SELECT * FROM x;
--> 1
CREATE TABLE k (a int, b int GENERATED ALWAYS AS (a * 2) STORED UNIQUE, c int);
CREATE TABLE f (b int REFERENCES k (b));
CREATE VIEW kv AS SELECT a, b FROM k;
ALTER TABLE k DROP COLUMN b;
--> ERROR 2BP01: cannot drop column b of table k because other objects depend on it
ALTER TABLE k DROP COLUMN a;
--> ERROR 2BP01: cannot drop column a of table k because other objects depend on it
ALTER TABLE k DROP COLUMN a CASCADE;
--> NOTICE: drop cascades to 3 other objects
INSERT INTO f VALUES (7);
SELECT * FROM k;
SELECT * FROM kv;
--> ERROR 42P01: relation "kv" does not exist
CREATE TYPE mood AS ENUM ('a', 'b');
CREATE TABLE m (m mood, is_a boolean GENERATED ALWAYS AS (m = 'a') STORED, n int);
DROP TYPE mood;
--> ERROR 2BP01: cannot drop type mood because other objects depend on it
DROP TYPE mood CASCADE;
--> NOTICE: drop cascades to 2 other objects
SELECT * FROM m;

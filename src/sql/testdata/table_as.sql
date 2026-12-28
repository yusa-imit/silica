-- CREATE TABLE AS and SELECT INTO.
CREATE TABLE b(id int, n int);
INSERT INTO b VALUES (1, 2), (3, 4);
CREATE TABLE a1 (x, y) AS SELECT id, n FROM b;
SELECT * FROM a1;
--> 1|2
--> 3|4
CREATE TABLE a2 AS SELECT id, n FROM b WITH NO DATA;
SELECT * FROM a2;
CREATE TABLE a3 AS SELECT id, n FROM b WITH DATA;
SELECT * FROM a3;
--> 1|2
--> 3|4
CREATE TEMP TABLE a5 (z) ON COMMIT DROP AS SELECT 1;
CREATE TABLE a6 (x, y, z) AS SELECT id, n FROM b;
--> ERROR 42601: too many column names were specified
CREATE TABLE a7 (x) AS SELECT id, n FROM b;
SELECT * FROM a7;
--> 1|2
--> 3|4
CREATE TABLE a8 AS TABLE b;
CREATE TABLE a9 AS VALUES (1, 'a');
SELECT * FROM a9;
--> 1|a
CREATE TABLE a10 AS (SELECT 1 AS q);
CREATE TABLE IF NOT EXISTS a10 (p) AS SELECT 2;
--> NOTICE: relation "a10" already exists, skipping
SELECT * FROM a10;
--> 1
CREATE TABLE a11 (x) AS WITH w AS (SELECT 5) SELECT * FROM w WITH NO DATA;
SELECT * FROM a11;
CREATE TABLE a12 (x, x) AS SELECT 1, 2;
--> ERROR 42701: column "x" specified more than once
CREATE TABLE a13 (x) AS SELECT x FROM a11;
SELECT id INTO a14 FROM b UNION SELECT 9 ORDER BY 1;
SELECT * FROM a14;
--> 1
--> 3
--> 9
SELECT (SELECT 1 INTO a17);
--> ERROR 42601: SELECT ... INTO is not allowed here
SELECT id FROM (SELECT id INTO a18 FROM b) q;
--> ERROR 42601: SELECT ... INTO is not allowed here
INSERT INTO b SELECT 1, 2 INTO a19;
--> ERROR 42601: SELECT ... INTO is not allowed here
SELECT * INTO a20 FROM (VALUES (1), (2)) v(n) WHERE n > 1;
SELECT * FROM a20;
--> 2
SELECT a.id INTO TEMPORARY TABLE a21 FROM b a FOR UPDATE;
SELECT * FROM a21;
--> 1
--> 3
CREATE TABLE a22 (x) ON COMMIT DROP AS SELECT 1;
--> ERROR 42P16: ON COMMIT can only be used on temporary tables
CREATE TABLE a23 (id int, PRIMARY KEY (id));
CREATE TEMP TABLE a24 (id, n) ON COMMIT DELETE ROWS AS SELECT * FROM b;
SELECT count(*) FROM a24;
--> 0
CREATE TABLE a26 (a, a) AS SELECT 1 AS x, 2 AS x;
--> ERROR 42701: column "a" specified more than once
CREATE TABLE a27 (a, b) AS SELECT 1 AS x, 2 AS x;
SELECT * FROM a27;
--> 1|2
SELECT column_name, data_type, is_nullable FROM information_schema.columns WHERE table_name IN ('a7', 'a9', 'a14') ORDER BY table_name, ordinal_position;
--> id|integer|YES
--> x|integer|YES
--> n|integer|YES
--> column1|integer|YES
--> column2|text|YES

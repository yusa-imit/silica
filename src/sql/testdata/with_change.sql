-- A new table from a query whose WITH changes tables. See `answer_file_test.zig`.
CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER);
INSERT INTO t VALUES (1, 10), (2, 20);
WITH x AS (UPDATE t SET n = n + 1 WHERE id = 2 RETURNING *) SELECT * INTO a FROM x;
SELECT * FROM a;
--> 2|21
CREATE TABLE b (k) AS WITH x AS (UPDATE t SET n = n + 1 WHERE id = 2 RETURNING *) SELECT * FROM x;
SELECT k, n FROM b;
--> 2|22
PREPARE p (INTEGER) AS WITH x AS (UPDATE t SET n = $1 RETURNING *) SELECT * FROM x;
CREATE TABLE c AS EXECUTE p(7);
SELECT * FROM c ORDER BY id;
--> 1|7
--> 2|7
CREATE TABLE d AS WITH x AS (INSERT INTO t SELECT g, g FROM generate_series(100, 3000) g RETURNING id), y AS (DELETE FROM t WHERE id = 1) SELECT * FROM x;
SELECT count(*), min(id), max(id) FROM d;
--> 2901|100|3000
CREATE TABLE IF NOT EXISTS d AS WITH x AS (DELETE FROM t) SELECT 1;
--> NOTICE: relation "d" already exists, skipping
CREATE TABLE e AS WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x WITH NO DATA;
SELECT count(*), (SELECT count(*) FROM e) AS e FROM t;
--> 2902|0
CREATE TABLE f AS WITH x AS (DELETE FROM t RETURNING *) SELECT id / 0 FROM x;
--> ERROR 22012: division by zero
WITH x AS (DELETE FROM t RETURNING *) SELECT id, id INTO f FROM x;
--> ERROR 42701: column "id" specified more than once
CREATE TABLE f AS SELECT * FROM (WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x) q;
--> ERROR 0A000: WITH clause containing a data-modifying statement must be at the top level
CREATE VIEW f AS WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x;
--> ERROR 0A000: views must not contain data-modifying statements in WITH
CREATE MATERIALIZED VIEW f AS WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x;
--> ERROR 0A000: materialized views must not use data-modifying statements in WITH
SELECT count(*) FROM t;
--> 2902

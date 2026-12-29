CREATE ROLE ann LOGIN;
CREATE ROLE bob LOGIN;
CREATE ROLE crew;
GRANT crew TO bob;
CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b TEXT);
INSERT INTO t VALUES (1, 10, 'x'), (2, 20, 'y');
CREATE TABLE u (id INTEGER, t_id INTEGER);
CREATE VIEW v AS SELECT id, a FROM t;
CREATE SEQUENCE s;
CREATE FUNCTION f(x INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT x + 1';
SET SESSION AUTHORIZATION ann;
SELECT current_user, session_user, current_role;
--> ann|ann|ann
SELECT * FROM t ORDER BY id;
--> ERROR 42501: permission denied for table t
SELECT count(*) FROM t;
--> ERROR 42501: permission denied for table t
SELECT 1 FROM t;
--> ERROR 42501: permission denied for table t
INSERT INTO t VALUES (3, 30, 'z');
--> ERROR 42501: permission denied for table t
UPDATE t SET a = 1;
--> ERROR 42501: permission denied for table t
DELETE FROM t;
--> ERROR 42501: permission denied for table t
TRUNCATE t;
--> ERROR 42501: permission denied for table t
SELECT * FROM v;
--> ERROR 42501: permission denied for view v
SELECT nextval('s');
--> ERROR 42501: permission denied for sequence s
SELECT currval('s');
--> ERROR 42501: permission denied for sequence s
SELECT f(1);
--> 2
DROP TABLE t;
--> ERROR 42501: must be owner of table t
ALTER TABLE t ADD COLUMN c INTEGER;
--> ERROR 42501: must be owner of table t
ALTER TABLE t RENAME TO tt;
--> ERROR 42501: must be owner of table t
CREATE INDEX i ON t (a);
--> ERROR 42501: must be owner of table t
DROP VIEW v;
--> ERROR 42501: must be owner of view v
DROP SEQUENCE s;
--> ERROR 42501: must be owner of sequence s
ALTER SEQUENCE s RESTART;
--> ERROR 42501: must be owner of sequence s
DROP FUNCTION f(INTEGER);
--> ERROR 42501: must be owner of function f
CREATE OR REPLACE FUNCTION f(x INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT x + 2';
--> ERROR 42501: permission denied for schema public
CREATE TABLE mine (id INTEGER);
--> ERROR 42501: permission denied for schema public
CREATE VIEW w AS SELECT 1;
--> ERROR 42501: permission denied for schema public
CREATE ROLE new5;
--> ERROR 42501: permission denied to create role
ALTER ROLE bob NOLOGIN;
--> ERROR 42501: permission denied to alter role
DROP ROLE bob;
--> ERROR 42501: permission denied to drop role
GRANT SELECT ON t TO bob;
--> ERROR 42501: permission denied for table t
REVOKE SELECT ON t FROM bob;
--> ERROR 42501: permission denied for table t
COMMENT ON TABLE t IS 'x';
--> ERROR 42501: must be owner of table t
CREATE TRIGGER tr BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION nix();
--> ERROR 42501: permission denied for table t
CREATE POLICY p ON t USING (true);
--> ERROR 42501: must be owner of table t
ALTER TABLE t ENABLE ROW LEVEL SECURITY;
--> ERROR 42501: must be owner of table t
VACUUM t;
--> WARNING: permission denied to vacuum "t", skipping it
ANALYZE t;
--> WARNING: permission denied to analyze "t", skipping it
REINDEX TABLE t;
--> ERROR 42501: must be owner of table t
LOCK TABLE t IN ACCESS SHARE MODE;
--> ERROR 25P01: LOCK TABLE can only be used in transaction blocks
CREATE TEMP TABLE tmp (id INTEGER);
INSERT INTO tmp VALUES (1);
SELECT * FROM tmp;
--> 1
SELECT has_table_privilege('t', 'SELECT'), has_table_privilege('tmp', 'SELECT');
--> f|t
SET ROLE crew;
--> ERROR 42501: permission denied to set role "crew"
SET ROLE ann;
SET ROLE NONE;
SET SESSION AUTHORIZATION bob;
RESET SESSION AUTHORIZATION;
GRANT SELECT (id, a), INSERT (id), UPDATE (a) ON t TO ann;
SET SESSION AUTHORIZATION ann;
SELECT * FROM t ORDER BY id;
--> ERROR 42501: permission denied for table t
SELECT id, a FROM t ORDER BY 1;
--> 1|10
--> 2|20
SELECT b FROM t;
--> ERROR 42501: permission denied for table t
SELECT id FROM t WHERE b = 'x';
--> ERROR 42501: permission denied for table t
SELECT id FROM t ORDER BY b, id;
--> ERROR 42501: permission denied for table t
SELECT count(*) FROM t;
--> 2
SELECT 1 FROM t;
--> 1
--> 1
SELECT t FROM t;
--> ERROR 42501: permission denied for table t
SELECT t.* FROM t;
--> ERROR 42501: permission denied for table t
SELECT count(b) FROM t;
--> ERROR 42501: permission denied for table t
SELECT x.id FROM t AS x JOIN t AS y USING (id) ORDER BY 1;
--> 1
--> 2
SELECT x.id FROM t AS x JOIN t AS y USING (b);
--> ERROR 42501: permission denied for table t
INSERT INTO t (id) VALUES (3);
INSERT INTO t (id, a) VALUES (4, 1);
--> ERROR 42501: permission denied for table t
INSERT INTO t VALUES (4);
INSERT INTO t (id) VALUES (5) RETURNING id;
--> 5
INSERT INTO t (id) VALUES (6) RETURNING b;
--> ERROR 42501: permission denied for table t
INSERT INTO t (id) VALUES (3) ON CONFLICT DO NOTHING;
INSERT INTO t (id) VALUES (3) ON CONFLICT (id) DO UPDATE SET a = 5;
INSERT INTO t (id) VALUES (3) ON CONFLICT (id) DO UPDATE SET b = 'q';
--> ERROR 42501: permission denied for table t
UPDATE t SET a = 7 WHERE id = 3;
UPDATE t SET a = a + 1;
UPDATE t SET a = 1 WHERE b = 'x';
--> ERROR 42501: permission denied for table t
UPDATE t SET b = 'x';
--> ERROR 42501: permission denied for table t
UPDATE t SET a = 7 WHERE id = 3 RETURNING b;
--> ERROR 42501: permission denied for table t
DELETE FROM t WHERE id = 1;
--> ERROR 42501: permission denied for table t
SELECT id FROM t WHERE id = 1 FOR UPDATE;
--> 1
SELECT id FROM t WHERE id = 1 FOR SHARE;
--> 1
SELECT id FROM v;
--> ERROR 42501: permission denied for view v
WITH q AS (SELECT b FROM t) SELECT * FROM q;
--> ERROR 42501: permission denied for table t
SELECT (SELECT max(b) FROM t);
--> ERROR 42501: permission denied for table t
SELECT 1 WHERE EXISTS (SELECT b FROM t);
--> ERROR 42501: permission denied for table t
SELECT 1 WHERE EXISTS (SELECT 1 FROM t WHERE b = 'x');
--> ERROR 42501: permission denied for table t
EXPLAIN (COSTS OFF) SELECT b FROM t;
--> ERROR 42501: permission denied for table t
CREATE TEMP TABLE c AS SELECT b FROM t;
--> ERROR 42501: permission denied for table t
RESET SESSION AUTHORIZATION;

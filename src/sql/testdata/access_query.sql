CREATE ROLE ann LOGIN;
CREATE ROLE maker;
CREATE ROLE crew;
GRANT CREATE ON SCHEMA public TO maker;
SET ROLE maker;
CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b TEXT, o TEXT);
CREATE TABLE u (id INTEGER PRIMARY KEY, name TEXT);
INSERT INTO t VALUES (1, 10, 'x', 'ann'), (2, 20, 'y', 'maker');
INSERT INTO u VALUES (1, 'ann');
ALTER TABLE t ENABLE ROW LEVEL SECURITY;
CREATE POLICY p ON t USING (o IN (SELECT name FROM u));
GRANT SELECT, INSERT, UPDATE, DELETE ON t TO ann;
RESET ROLE;
SET SESSION AUTHORIZATION ann;
SELECT * FROM t;
--> ERROR 42501: permission denied for table u
RESET SESSION AUTHORIZATION;
GRANT SELECT (id) ON u TO ann;
SET SESSION AUTHORIZATION ann;
SELECT * FROM t;
--> ERROR 42501: permission denied for table u
RESET SESSION AUTHORIZATION;
GRANT SELECT (name) ON u TO ann;
SET SESSION AUTHORIZATION ann;
SELECT * FROM t;
--> 1|10|x|ann
INSERT INTO t VALUES (3, 1, 'w', 'ann');
INSERT INTO t VALUES (4, 1, 'w', 'nobody');
--> ERROR 42501: new row violates row-level security policy for table "t"
UPDATE t SET a = 5;
DELETE FROM t;
RESET SESSION AUTHORIZATION;
CREATE VIEW vj AS SELECT x.id, x.a FROM t x JOIN u y ON x.o = y.name;
GRANT SELECT ON vj TO ann;
SET SESSION AUTHORIZATION ann;
SELECT * FROM vj;
SELECT x.a FROM t AS x (i, k) WHERE x.i = 1;
--> ERROR 42703: column x.a does not exist
SELECT q.a FROM (SELECT * FROM t) q;
SELECT u.id FROM u;
--> 1
SELECT * FROM u;
--> 1|ann
SELECT u.* FROM u;
--> 1|ann
SELECT u FROM u;
--> (1,ann)
SELECT to_json(u) FROM u;
--> {"id":1,"name":"ann"}
SELECT count(u) FROM u;
--> 1
SELECT count(u.*) FROM u;
--> 1
SELECT (u).name FROM u;
--> ann
SELECT x.name FROM u AS x;
--> ann
SELECT id FROM u WHERE name = 'ann';
--> 1
SELECT a.id FROM u a, u b WHERE a.id = b.id;
--> 1
SELECT id FROM u NATURAL JOIN (SELECT 1 AS id) q;
--> 1
SELECT max(id) FROM u HAVING max(name) > 'a';
--> 1
SELECT DISTINCT ON (name) id FROM u;
--> 1
SELECT CASE WHEN EXISTS (SELECT FROM u) THEN 1 END;
--> 1
SELECT ARRAY(SELECT name FROM u);
--> {ann}
SELECT unnest(ARRAY(SELECT id FROM u));
--> 1
SELECT * FROM generate_series(1, (SELECT max(id) FROM u));
--> 1
SELECT * FROM generate_series(1, (SELECT max(length(name)) FROM u));
--> 1
--> 2
--> 3
VALUES ((SELECT id FROM u));
--> 1
WITH RECURSIVE r AS (SELECT id FROM u UNION ALL SELECT id + 1 FROM r WHERE id < 3) SELECT * FROM r;
--> 1
--> 2
--> 3
WITH RECURSIVE r AS (SELECT id FROM u UNION ALL SELECT r.id + 1 FROM r JOIN t ON t.id = r.id WHERE r.id < 3) SELECT * FROM r;
--> 1
RESET SESSION AUTHORIZATION;
REVOKE SELECT ON u FROM ann;
REVOKE ALL ON t FROM ann;
REVOKE SELECT (id), SELECT (name) ON u FROM ann;
SET SESSION AUTHORIZATION ann;
SELECT u.id FROM u;
--> ERROR 42501: permission denied for table u
SELECT CASE WHEN EXISTS (SELECT FROM u) THEN 1 END;
--> ERROR 42501: permission denied for table u
SELECT ARRAY(SELECT name FROM u);
--> ERROR 42501: permission denied for table u
SELECT unnest(ARRAY(SELECT id FROM u));
--> ERROR 42501: permission denied for table u
SELECT * FROM generate_series(1, (SELECT max(id) FROM u));
--> ERROR 42501: permission denied for table u
VALUES ((SELECT id FROM u));
--> ERROR 42501: permission denied for table u
WITH RECURSIVE r AS (SELECT id FROM u UNION ALL SELECT id + 1 FROM r WHERE id < 3) SELECT * FROM r;
--> ERROR 42501: permission denied for table u
INSERT INTO u VALUES (5, 'q');
--> ERROR 42501: permission denied for table u
INSERT INTO nix VALUES (5, 'q');
--> ERROR 42P01: relation "nix" does not exist
SELECT nix FROM u;
--> ERROR 42703: column "nix" does not exist
SELECT 1 FROM u LIMIT 0;
--> ERROR 42501: permission denied for table u
SELECT 1 WHERE 1 IN (SELECT id FROM u);
--> ERROR 42501: permission denied for table u
SELECT 1 LIMIT (SELECT max(id) FROM u);
--> ERROR 42501: permission denied for table u
SELECT 1 ORDER BY (SELECT max(id) FROM u);
--> ERROR 42501: permission denied for table u
SELECT sum(1) FILTER (WHERE (SELECT true FROM u));
--> ERROR 42501: permission denied for table u
UPDATE t SET (a, b) = (SELECT 1, 'x');
--> ERROR 42501: permission denied for table t
CREATE TEMP TABLE own (id INTEGER, x TEXT DEFAULT (1)::TEXT);
INSERT INTO own SELECT id FROM u;
--> ERROR 42501: permission denied for table u
INSERT INTO own VALUES ((SELECT id FROM u));
--> ERROR 42501: permission denied for table u
UPDATE own SET id = (SELECT id FROM u);
--> ERROR 42501: permission denied for table u
UPDATE own SET id = u.id FROM u;
--> ERROR 42501: permission denied for table u
DELETE FROM own USING u;
--> ERROR 42501: permission denied for table u
DELETE FROM own WHERE id = (SELECT id FROM u);
--> ERROR 42501: permission denied for table u
INSERT INTO own VALUES (1) RETURNING (SELECT id FROM u);
--> ERROR 42501: permission denied for table u
CREATE FUNCTION pg_temp.f() RETURNS INTEGER LANGUAGE sql AS 'SELECT id FROM u';
SELECT pg_temp.f();
--> ERROR 42501: permission denied for table u
RESET SESSION AUTHORIZATION;
GRANT maker TO ann;
SET SESSION AUTHORIZATION ann;
SELECT u.id FROM u;
--> 1
INSERT INTO u VALUES (7, 'q');
ALTER TABLE u ADD COLUMN z INTEGER;
CREATE INDEX u_z ON u (z);
COMMENT ON TABLE u IS 'x';
GRANT SELECT ON u TO crew;
SELECT relacl FROM pg_class WHERE relname = 'u';
--> {maker=arwdDxt/maker,crew=r/maker}
REVOKE SELECT ON u FROM crew;
CREATE TABLE made (id INTEGER);
SELECT tableowner FROM pg_tables WHERE tablename = 'made';
--> ann
SET ROLE maker;
CREATE TABLE made2 (id INTEGER);
SELECT tableowner FROM pg_tables WHERE tablename = 'made2';
--> maker
CREATE VIEW mv AS SELECT * FROM made;
SELECT * FROM mv;
--> ERROR 42501: permission denied for table made
SELECT * FROM made;
--> ERROR 42501: permission denied for table made
RESET ROLE;
SELECT * FROM mv;
--> ERROR 42501: permission denied for table made
DROP TABLE made CASCADE;
--> NOTICE: drop cascades to view mv
DROP TABLE made2;
TRUNCATE u;
LOCK TABLE u;
--> ERROR 25P01: LOCK TABLE can only be used in transaction blocks
RESET SESSION AUTHORIZATION;

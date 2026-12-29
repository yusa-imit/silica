CREATE ROLE chief SUPERUSER;
CREATE ROLE ann LOGIN CREATEROLE;
CREATE ROLE bob LOGIN;
CREATE ROLE crew;
CREATE ROLE nina NOINHERIT;
GRANT crew TO bob;
GRANT crew TO nina;
CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b TEXT);
CREATE INDEX t_a ON t (a);
CREATE VIEW v AS SELECT id, a FROM t;
CREATE MATERIALIZED VIEW m AS SELECT id, a FROM t;
CREATE SEQUENCE s;
CREATE TYPE mood AS ENUM ('a');
CREATE DOMAIN d AS INTEGER;
CREATE SCHEMA app;
CREATE FUNCTION tf() RETURNS TRIGGER LANGUAGE plpgsql AS 'BEGIN RETURN NEW; END';
CREATE FUNCTION f(x INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT x + 1';
CREATE PROCEDURE p(x INTEGER) LANGUAGE plpgsql AS 'BEGIN NULL; END';
CREATE TRIGGER tr BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION tf();
CREATE POLICY po ON t USING (true);
GRANT CREATE ON SCHEMA public TO bob;
SET SESSION AUTHORIZATION bob;
DROP MATERIALIZED VIEW m;
--> ERROR 42501: must be owner of materialized view m
REFRESH MATERIALIZED VIEW m;
--> ERROR 42501: must be owner of materialized view m
DROP INDEX t_a;
--> ERROR 42501: must be owner of index t_a
ALTER INDEX t_a RENAME TO t_b;
--> ERROR 42501: must be owner of index t_a
REINDEX INDEX t_a;
--> ERROR 42501: must be owner of index t_a
CLUSTER t USING t_a;
--> ERROR 42501: must be owner of table t
DROP TYPE mood;
--> ERROR 42501: must be owner of type mood
DROP DOMAIN d;
--> ERROR 42501: must be owner of type d
ALTER TYPE mood ADD VALUE 'b';
--> ERROR 42501: must be owner of type mood
ALTER TYPE mood RENAME TO mo;
--> ERROR 42501: must be owner of type mood
ALTER DOMAIN d SET NOT NULL;
--> ERROR 42501: must be owner of type d
DROP SCHEMA app;
--> ERROR 42501: must be owner of schema app
ALTER SCHEMA app RENAME TO app2;
--> ERROR 42501: must be owner of schema app
DROP TRIGGER tr ON t;
--> ERROR 42501: must be owner of relation t
DROP POLICY po ON t;
--> ERROR 42501: must be owner of relation t
ALTER TABLE t DISABLE TRIGGER tr;
--> ERROR 42501: must be owner of table t
ALTER VIEW v RENAME TO v2;
--> ERROR 42501: must be owner of view v
ALTER TABLE v RENAME TO v2;
--> ERROR 42501: must be owner of view v
ALTER MATERIALIZED VIEW m RENAME TO m2;
--> ERROR 42501: must be owner of materialized view m
ALTER FUNCTION f(INTEGER) RENAME TO g;
--> ERROR 42501: must be owner of function f
ALTER FUNCTION f(INTEGER) IMMUTABLE;
--> ERROR 42501: must be owner of function f
ALTER PROCEDURE p(INTEGER) RENAME TO g;
--> ERROR 42501: must be owner of function p
DROP PROCEDURE p(INTEGER);
--> ERROR 42501: must be owner of procedure p
DROP ROUTINE f(INTEGER);
--> ERROR 42501: must be owner of routine f
CREATE OR REPLACE FUNCTION f(x INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT x + 1';
--> ERROR 42501: must be owner of function f
CREATE OR REPLACE VIEW v AS SELECT id, a FROM t;
--> ERROR 42501: must be owner of view v
ALTER TABLE t OWNER TO bob;
--> ERROR 42501: must be owner of table t
ALTER SEQUENCE s OWNER TO bob;
--> ERROR 42501: must be owner of sequence s
COMMENT ON COLUMN t.a IS 'x';
--> ERROR 42501: must be owner of relation t
COMMENT ON VIEW v IS 'x';
--> ERROR 42501: must be owner of view v
COMMENT ON SCHEMA app IS 'x';
--> ERROR 42501: must be owner of schema app
COMMENT ON FUNCTION f(INTEGER) IS 'x';
--> ERROR 42501: must be owner of function f
COMMENT ON TYPE mood IS 'x';
--> ERROR 42501: must be owner of type mood
COMMENT ON DOMAIN d IS 'x';
--> ERROR 42501: must be owner of type d
COMMENT ON SEQUENCE s IS 'x';
--> ERROR 42501: must be owner of sequence s
COMMENT ON INDEX t_a IS 'x';
--> ERROR 42501: must be owner of index t_a
COMMENT ON TRIGGER tr ON t IS 'x';
--> ERROR 42501: must be owner of relation t
COMMENT ON POLICY po ON t IS 'x';
--> ERROR 42501: must be owner of relation t
COMMENT ON CONSTRAINT t_pkey ON t IS 'x';
--> ERROR 42501: must be owner of relation t
CREATE TABLE w (id INTEGER REFERENCES t);
--> ERROR 42501: permission denied for table t
CREATE TABLE w (LIKE t);
--> ERROR 42501: permission denied for table t
CREATE TABLE w (id INTEGER, m mood);
ALTER TABLE w ADD FOREIGN KEY (id) REFERENCES t;
--> ERROR 42501: permission denied for table t
ALTER TABLE w ADD COLUMN t_id INTEGER REFERENCES t (id);
--> ERROR 42501: permission denied for table t
CREATE TABLE app.w (id INTEGER);
--> ERROR 42501: permission denied for schema app
ALTER TABLE w SET SCHEMA app;
--> ERROR 42501: permission denied for schema app
ALTER TABLE w OWNER TO crew;
--> ERROR 42501: permission denied for schema public
ALTER TABLE w OWNER TO ann;
--> ERROR 42501: must be able to SET ROLE "ann"
ALTER TABLE w OWNER TO bob;
DROP EXTENSION plpgsql;
--> ERROR 42501: must be owner of extension plpgsql
TRUNCATE t, w;
--> ERROR 42501: permission denied for table t
LOCK TABLE t;
--> ERROR 25P01: LOCK TABLE can only be used in transaction blocks
SELECT setval('s', 5);
--> ERROR 42501: permission denied for sequence s
SELECT nextval('s');
--> ERROR 42501: permission denied for sequence s
ALTER SEQUENCE s OWNED BY w.id;
--> ERROR 42501: must be owner of sequence s
VACUUM t;
--> WARNING: permission denied to vacuum "t", skipping it
ANALYZE t;
--> WARNING: permission denied to analyze "t", skipping it
GRANT SELECT ON t TO ann;
--> ERROR 42501: permission denied for table t
GRANT ALL ON t TO ann;
--> ERROR 42501: permission denied for table t
GRANT USAGE ON SCHEMA app TO ann;
--> ERROR 42501: permission denied for schema app
GRANT EXECUTE ON FUNCTION f(INTEGER) TO ann;
--> WARNING: no privileges were granted for "f"
GRANT USAGE ON TYPE mood TO ann;
--> WARNING: no privileges were granted for "mood"
REVOKE SELECT ON t FROM ann;
--> ERROR 42501: permission denied for table t
REVOKE EXECUTE ON FUNCTION f(INTEGER) FROM PUBLIC;
--> WARNING: no privileges could be revoked for "f"

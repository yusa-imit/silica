CREATE ROLE ann;
CREATE SEQUENCE s START 5;
CREATE TABLE t (id SERIAL);
SELECT last_value, is_called FROM s;
--> 5|f
SELECT nextval('s');
--> 5
SELECT * FROM t_id_seq;
--> 1|0|f
SELECT last_value, is_called FROM s;
--> 5|t
SELECT a.last_value, b.is_called FROM s a, t_id_seq b;
--> 5|f
SELECT s.last_value FROM s WHERE s.is_called;
--> 5
TABLE t_id_seq;
--> 1|0|f
SELECT count(*) FROM s;
--> 1
SELECT attname, atttypid::regtype FROM pg_attribute WHERE attrelid = 't_id_seq'::regclass AND attnum > 0 ORDER BY attnum;
--> last_value|bigint
--> log_cnt|bigint
--> is_called|boolean
INSERT INTO s VALUES (1);
--> ERROR 42809: cannot change sequence "s"
UPDATE s SET last_value = 1;
--> ERROR 42809: cannot change sequence "s"
DELETE FROM s;
--> ERROR 42809: cannot change sequence "s"
CREATE VIEW vs AS SELECT last_value + 1 AS n FROM s;
SELECT * FROM vs;
--> 6
DROP SEQUENCE s;
--> ERROR 2BP01: cannot drop sequence s because other objects depend on it
ALTER SEQUENCE s RENAME TO s2;
SELECT * FROM vs;
--> 6
SELECT nextval('s2');
--> 6
SELECT * FROM vs;
--> 7
CREATE SCHEMA app;
ALTER SEQUENCE s2 SET SCHEMA app;
SELECT * FROM vs;
--> 7
ALTER SEQUENCE app.s2 SET SCHEMA public;
GRANT USAGE ON SCHEMA public TO ann;
SET ROLE ann;
SELECT * FROM s2;
--> ERROR 42501: permission denied for sequence s2
SELECT last_value FROM t_id_seq;
--> ERROR 42501: permission denied for sequence t_id_seq
SELECT * FROM vs;
--> ERROR 42501: permission denied for view vs
SELECT rolname FROM pg_authid;
--> ERROR 42501: permission denied for table pg_authid
SELECT usename FROM pg_shadow;
--> ERROR 42501: permission denied for view pg_shadow
SELECT count(*) > 0 FROM pg_roles;
--> t
RESET ROLE;
GRANT SELECT ON SEQUENCE s2 TO ann;
SET ROLE ann;
SELECT last_value FROM s2;
--> 6
RESET ROLE;
CREATE VIEW vt AS SELECT last_value FROM t_id_seq;
DROP TABLE t;
--> ERROR 2BP01: cannot drop table t because other objects depend on it
DROP TABLE t CASCADE;
--> NOTICE: drop cascades to view vt
SELECT * FROM vt;
--> ERROR 42P01: relation "vt" does not exist
DROP SEQUENCE s2 CASCADE;
--> NOTICE: drop cascades to view vs
SELECT * FROM vs;
--> ERROR 42P01: relation "vs" does not exist
DROP SCHEMA app;
DROP OWNED BY ann;
DROP ROLE ann;

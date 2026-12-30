CREATE SCHEMA s;
CREATE ROLE reader;
CREATE TABLE s.a (id INTEGER, k INTEGER);
CREATE TABLE b (id INTEGER, k INTEGER);
INSERT INTO s.a VALUES (1, 1);
INSERT INTO b VALUES (1, 1), (2, 2);
GRANT ALL ON b, s.a TO reader;
CREATE POLICY p ON b USING (k IN (SELECT k FROM s.a)) WITH CHECK (EXISTS (SELECT 1 FROM s.a WHERE a.id = b.id));
ALTER TABLE b ENABLE ROW LEVEL SECURITY;
SET ROLE reader;
SELECT * FROM b;
--> 1|1
INSERT INTO b VALUES (1, 5);
INSERT INTO b VALUES (3, 1);
--> ERROR 42501: new row violates row-level security policy for table "b"
UPDATE b SET k = 7;
SELECT * FROM b;
DELETE FROM b;
SELECT * FROM s.a;
--> ERROR 42501: permission denied for schema s
SELECT * FROM b WHERE k IN (SELECT k FROM s.a);
--> ERROR 42501: permission denied for schema s
RESET ROLE;
REVOKE SELECT ON s.a FROM reader;
SET ROLE reader;
SELECT * FROM b;
--> ERROR 42501: permission denied for table a
INSERT INTO b VALUES (1, 5);
--> ERROR 42501: permission denied for table a
SELECT relname FROM pg_catalog.pg_class WHERE relname = 'b';
--> b
RESET ROLE;
CREATE TABLE c (id INTEGER);
CREATE FUNCTION s.f(x INTEGER) RETURNS BOOLEAN LANGUAGE sql AS 'SELECT x > 1';
INSERT INTO c VALUES (1), (2);
CREATE POLICY p ON c USING (s.f(id));
ALTER TABLE c ENABLE ROW LEVEL SECURITY;
GRANT SELECT ON c TO reader;
SET ROLE reader;
SELECT * FROM c;
--> 2
SELECT s.f(1);
--> ERROR 42501: permission denied for schema s
INSERT INTO c SELECT id FROM s.a;
--> ERROR 42501: permission denied for schema s
INSERT INTO c SELECT 1;
--> ERROR 42501: permission denied for table c
INSERT INTO s.a SELECT id FROM c;
--> ERROR 42501: permission denied for schema s
UPDATE c SET id = 1 WHERE id IN (SELECT id FROM s.a);
--> ERROR 42501: permission denied for schema s
RESET ROLE;
CREATE TABLE e (id INTEGER PRIMARY KEY, name TEXT);
INSERT INTO e VALUES (1, 'a');
GRANT ALL ON e TO reader;
ALTER TABLE e ENABLE ROW LEVEL SECURITY;
CREATE POLICY p ON e USING (id > (SELECT count(*) - 10 FROM e));
SET ROLE reader;
SELECT * FROM e;
--> ERROR 42P17: infinite recursion detected in policy for relation "e"
INSERT INTO e VALUES (2, 'x');
--> ERROR 42P17: infinite recursion detected in policy for relation "e"
UPDATE e SET name = 'n';
--> ERROR 42P17: infinite recursion detected in policy for relation "e"
DELETE FROM e;
--> ERROR 42P17: infinite recursion detected in policy for relation "e"

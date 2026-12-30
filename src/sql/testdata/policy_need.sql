CREATE ROLE reader;
CREATE TABLE members (team_id INTEGER, who TEXT);
CREATE TABLE posts (id INTEGER, tid INTEGER);
INSERT INTO members VALUES (1, 'reader');
INSERT INTO posts VALUES (1, 1), (2, 2);
GRANT SELECT ON members, posts TO reader;
CREATE POLICY p ON posts USING (EXISTS (SELECT * FROM members WHERE team_id = tid AND who = current_user));
ALTER TABLE posts ENABLE ROW LEVEL SECURITY;
SET ROLE reader;
SELECT * FROM posts;
--> 1|1
RESET ROLE;
ALTER TABLE posts RENAME tid TO team_id;
SET ROLE reader;
SELECT * FROM posts;
--> 1|1
RESET ROLE;
ALTER TABLE posts RENAME team_id TO t;
ALTER TABLE members ADD COLUMN t INTEGER;
SET ROLE reader;
SELECT * FROM posts;
--> 1|1
RESET ROLE;
ALTER TABLE members DROP COLUMN who;
--> ERROR 2BP01: cannot drop column who of table members because other objects depend on it
ALTER TABLE members DROP COLUMN t;
DROP TABLE members;
--> ERROR 2BP01: cannot drop table members because other objects depend on it
ALTER TABLE posts DROP COLUMN t;
--> ERROR 2BP01: cannot drop column t of table posts because other objects depend on it
ALTER TABLE posts DROP COLUMN id;
ALTER TABLE members ALTER COLUMN who TYPE VARCHAR(20);
--> ERROR 0A000: cannot alter type of a column used in a policy definition
CREATE FUNCTION f(x INTEGER) RETURNS BOOLEAN LANGUAGE sql AS 'SELECT true';
CREATE POLICY q ON members USING (f(t));
--> ERROR 42703: column "t" does not exist
DROP FUNCTION f;
DROP TABLE members CASCADE;
--> NOTICE: drop cascades to policy p on table posts
SELECT policyname FROM pg_policies;
DROP TABLE posts;
CREATE FUNCTION tf() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RETURN NEW; END $$;
CREATE TABLE a (id INTEGER, x INTEGER, y INTEGER, z INTEGER);
CREATE TABLE b (id INTEGER, x INTEGER);
CREATE TRIGGER t1 AFTER UPDATE OF x ON a FOR EACH ROW EXECUTE FUNCTION tf();
CREATE TRIGGER t2 AFTER UPDATE ON a FOR EACH ROW WHEN (NEW.y > 1) EXECUTE FUNCTION tf();
CREATE TRIGGER t3 AFTER UPDATE OF x, y ON a FOR EACH ROW EXECUTE FUNCTION tf();
CREATE POLICY p1 ON a USING (z > 1);
CREATE POLICY p2 ON b USING (id IN (SELECT z FROM a));
CREATE VIEW v AS SELECT id, z FROM a;
CREATE POLICY p3 ON b USING (id IN (SELECT id FROM v));
CREATE POLICY p4 ON b USING (true) WITH CHECK (EXISTS (SELECT 1 FROM a WHERE a.id = b.id));
ALTER TABLE a DROP COLUMN x;
--> ERROR 2BP01: cannot drop column x of table a because other objects depend on it
ALTER TABLE a DROP COLUMN y;
--> ERROR 2BP01: cannot drop column y of table a because other objects depend on it
ALTER TABLE a DROP COLUMN z;
--> ERROR 2BP01: cannot drop column z of table a because other objects depend on it
ALTER TABLE a ALTER COLUMN x TYPE BIGINT;
--> ERROR 0A000: cannot alter type of a column used in a trigger definition
ALTER TABLE a ALTER COLUMN y TYPE BIGINT;
--> ERROR 0A000: cannot alter type of a column used in a trigger definition
ALTER TABLE a ALTER COLUMN z TYPE BIGINT;
--> ERROR 0A000: cannot alter type of a column used in a policy definition
DROP VIEW v;
--> ERROR 2BP01: cannot drop view v because other objects depend on it
DROP TABLE a;
--> ERROR 2BP01: cannot drop table a because other objects depend on it
ALTER TABLE a DROP COLUMN x CASCADE;
--> NOTICE: drop cascades to 2 other objects
SELECT tgname FROM pg_trigger ORDER BY 1;
--> t2
ALTER TABLE a DROP COLUMN z CASCADE;
--> NOTICE: drop cascades to 4 other objects
SELECT policyname FROM pg_policies ORDER BY 1;
--> p4
CREATE POLICY p5 ON b USING (id IN (SELECT y FROM a));
ALTER TABLE a DROP COLUMN y CASCADE;
--> NOTICE: drop cascades to 2 other objects
SELECT policyname FROM pg_policies ORDER BY 1;
--> p4
DROP TABLE a CASCADE;
--> NOTICE: drop cascades to policy p4 on table b
SELECT policyname FROM pg_policies ORDER BY 1;
CREATE SCHEMA s;
CREATE TABLE s.a (id INTEGER);
CREATE TABLE s.b (id INTEGER);
CREATE POLICY p ON s.b USING (id IN (SELECT id FROM s.a));
CREATE POLICY self ON s.a USING (id IN (SELECT a.id FROM s.a));
DROP TABLE s.a;
--> ERROR 2BP01: cannot drop table s.a because other objects depend on it
DROP TABLE s.a, s.b;
CREATE TABLE s.a (id INTEGER);
CREATE TABLE s.b (id INTEGER);
CREATE POLICY p ON s.b USING (id IN (SELECT id FROM s.a));
DROP SCHEMA s;
--> ERROR 2BP01: cannot drop schema s because other objects depend on it
DROP SCHEMA s CASCADE;
--> NOTICE: drop cascades to 2 other objects
SELECT count(*) FROM pg_policies;
--> 0

CREATE ROLE reader;
CREATE TABLE teams (id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE posts (id INTEGER PRIMARY KEY, team_id INTEGER REFERENCES teams, title TEXT);
CREATE TABLE notes (id INTEGER PRIMARY KEY, post_id INTEGER);
INSERT INTO teams VALUES (1, 'a'), (2, 'b');
INSERT INTO posts VALUES (1, 1, 'x'), (2, 2, 'y');
INSERT INTO notes VALUES (1, 1), (2, 2);
GRANT ALL ON teams, posts, notes TO reader;
ALTER TABLE posts ENABLE ROW LEVEL SECURITY;
ALTER TABLE notes ENABLE ROW LEVEL SECURITY;
CREATE POLICY own ON posts USING (EXISTS (SELECT 1 FROM teams WHERE teams.id = posts.team_id AND teams.name = 'a')) WITH CHECK (title <> 'bad');
CREATE POLICY simple ON posts AS RESTRICTIVE USING (posts.title IS NOT NULL AND id > 0);
CREATE POLICY of_posts ON notes USING (post_id IN (SELECT posts.id FROM posts WHERE posts.team_id = 1));
COMMENT ON POLICY own ON posts IS 'mine';
SET ROLE reader;
SELECT id FROM posts;
--> 1
SELECT id FROM notes;
--> 1
RESET ROLE;
ALTER TABLE posts RENAME TO articles;
SET ROLE reader;
SELECT id FROM articles;
--> 1
SELECT id FROM notes;
--> 1
INSERT INTO articles VALUES (3, 1, 'bad');
--> ERROR 42501: new row violates row-level security policy for table "articles"
INSERT INTO articles VALUES (3, 1, 'good');
RESET ROLE;
ALTER TABLE teams RENAME TO groups;
ALTER TABLE groups RENAME COLUMN name TO label;
ALTER TABLE articles RENAME COLUMN team_id TO group_id;
ALTER TABLE articles RENAME COLUMN title TO heading;
SET ROLE reader;
SELECT id FROM articles ORDER BY 1;
--> 1
--> 3
SELECT id FROM notes;
--> 1
INSERT INTO articles VALUES (4, 1, 'bad');
--> ERROR 42501: new row violates row-level security policy for table "articles"
INSERT INTO articles VALUES (4, 1, 'good');
RESET ROLE;
CREATE SCHEMA s;
ALTER TABLE articles SET SCHEMA s;
ALTER TABLE groups SET SCHEMA s;
SET ROLE reader;
SELECT id FROM notes;
--> 1
SELECT id FROM s.articles;
--> ERROR 42501: permission denied for schema s
RESET ROLE;
GRANT USAGE ON SCHEMA s TO reader;
SET ROLE reader;
SELECT id FROM s.articles ORDER BY 1;
--> 1
--> 3
--> 4
RESET ROLE;
SELECT schemaname, tablename, policyname, permissive FROM pg_policies ORDER BY 1, 2, 3;
--> public|notes|of_posts|PERMISSIVE
--> s|articles|own|PERMISSIVE
--> s|articles|simple|RESTRICTIVE
SELECT obj_description(oid, 'pg_policy') FROM pg_policy WHERE polname = 'own';
--> mine
SELECT relname, relrowsecurity FROM pg_class WHERE relname IN ('articles', 'notes', 'groups') ORDER BY 1;
--> articles|t
--> groups|f
--> notes|t
DROP TABLE notes, s.articles, s.groups;
SELECT count(*) FROM pg_policies;
--> 0
CREATE TABLE posts (id INTEGER PRIMARY KEY, parent INTEGER, owner TEXT);
CREATE TABLE names (id INTEGER, who TEXT);
INSERT INTO posts VALUES (1, NULL, 'a'), (2, 1, 'b'), (3, 1, 'a');
INSERT INTO names VALUES (1, 'a'), (2, 'b');
GRANT ALL ON posts, names TO reader;
CREATE POLICY a ON names USING (EXISTS (SELECT 1 FROM posts p WHERE p.owner = who AND p.parent IS NULL) OR EXISTS (SELECT owner FROM posts WHERE posts.owner = 'zz' AND names.id = posts.id));
ALTER TABLE names ENABLE ROW LEVEL SECURITY;
ALTER TABLE posts RENAME owner TO "select";
ALTER TABLE posts RENAME parent TO "The parent";
ALTER TABLE posts RENAME TO "Order";
ALTER TABLE names RENAME TO "user";
ALTER TABLE "user" RENAME who TO "table";
SET ROLE reader;
SELECT * FROM "user";
--> 1|a
RESET ROLE;
CREATE POLICY b ON "Order" USING ("Order".id = 1 OR "Order"."select" IN (SELECT "Order"."table" FROM "user" AS "Order" WHERE "Order".id = 2));
CREATE POLICY c ON "Order" AS RESTRICTIVE USING (("Order").id < 10 AND "Order" IS DISTINCT FROM NULL);
ALTER TABLE "Order" ENABLE ROW LEVEL SECURITY;
ALTER TABLE "Order" RENAME id TO n;
ALTER TABLE "user" RENAME "table" TO "select";
DROP POLICY a ON "user";
CREATE POLICY a ON "user" USING ("user".id = 2);
ALTER TABLE "Order" RENAME TO q;
ALTER TABLE "user" RENAME TO u;
SET ROLE reader;
SELECT n FROM q ORDER BY 1;
--> 1
--> 2
SELECT * FROM u;
--> 2|b
RESET ROLE;
DROP TABLE q, u;
CREATE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE '% on %.%', TG_NAME, TG_TABLE_SCHEMA, TG_TABLE_NAME; RETURN NEW; END $$;
CREATE TABLE a (x INTEGER, "Y y" INTEGER, z INTEGER);
CREATE TRIGGER t1 AFTER UPDATE OF x, "Y y" ON a FOR EACH ROW WHEN (OLD.x IS DISTINCT FROM NEW.x OR (NEW)."Y y" > 5) EXECUTE FUNCTION f();
CREATE TRIGGER t2 AFTER UPDATE ON a FOR EACH ROW WHEN (OLD.* IS DISTINCT FROM NEW.*) EXECUTE FUNCTION f();
COMMENT ON TRIGGER t1 ON a IS 'first';
INSERT INTO a VALUES (1, 1, 1);
ALTER TABLE a RENAME x TO "New x";
ALTER TABLE a RENAME "Y y" TO "from";
ALTER TABLE a RENAME TO b;
UPDATE b SET z = 2;
--> NOTICE: t2 on public.b
UPDATE b SET "New x" = 2;
--> NOTICE: t1 on public.b
--> NOTICE: t2 on public.b
UPDATE b SET "from" = 9;
--> NOTICE: t1 on public.b
--> NOTICE: t2 on public.b
ALTER TRIGGER t1 ON b RENAME TO t9;
ALTER TRIGGER t1 ON b RENAME TO t8;
--> ERROR 42704: trigger "t1" for table "b" does not exist
ALTER TRIGGER t2 ON b RENAME TO t9;
--> ERROR 42710: trigger "t9" for relation "b" already exists
ALTER TRIGGER t2 ON b RENAME TO t2;
ALTER TRIGGER t2 ON nothing RENAME TO t3;
--> ERROR 42P01: relation "nothing" does not exist
SELECT obj_description(oid, 'pg_trigger') FROM pg_trigger WHERE tgname = 't9';
--> first
UPDATE b SET "from" = 10;
--> NOTICE: t2 on public.b
--> NOTICE: t9 on public.b
ALTER TABLE b SET SCHEMA s;
UPDATE s.b SET "from" = 11;
--> NOTICE: t2 on s.b
--> NOTICE: t9 on s.b
ALTER TABLE s.b DISABLE TRIGGER t9;
ALTER TABLE s.b RENAME TO c;
UPDATE s.c SET "from" = 12;
--> NOTICE: t2 on s.c
BEGIN;
ALTER TRIGGER t2 ON s.c RENAME TO x;
ALTER TABLE s.c RENAME TO d;
UPDATE s.d SET "from" = 13;
--> NOTICE: x on s.d
ROLLBACK;
UPDATE s.c SET "from" = 14;
--> NOTICE: t2 on s.c
SELECT tgname, tgrelid::regclass, tgenabled FROM pg_trigger ORDER BY 1;
--> t2|s.c|O
--> t9|s.c|D
DROP TRIGGER t2 ON s.c;
UPDATE s.c SET "from" = 15;
CREATE TABLE p (id INTEGER, k INTEGER) PARTITION BY LIST (k);
CREATE TABLE p1 PARTITION OF p FOR VALUES IN (1);
CREATE TABLE p2 PARTITION OF p FOR VALUES IN (2);
CREATE TRIGGER t AFTER INSERT ON p FOR EACH ROW EXECUTE FUNCTION f();
ALTER TABLE p2 DISABLE TRIGGER t;
INSERT INTO p VALUES (1, 1), (2, 2);
--> NOTICE: t on public.p1
ALTER TRIGGER t ON p RENAME TO u;
INSERT INTO p VALUES (1, 1), (2, 2);
--> NOTICE: u on public.p1
ALTER TABLE p RENAME TO q;
ALTER TABLE p1 RENAME TO q1;
INSERT INTO q VALUES (1, 1), (2, 2);
--> NOTICE: u on public.q1
DROP TRIGGER u ON q;
INSERT INTO q VALUES (1, 1), (2, 2);
SELECT count(*) FROM pg_trigger WHERE NOT tgisinternal;
--> 1

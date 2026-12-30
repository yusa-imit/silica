CREATE TABLE log (what TEXT);
CREATE TABLE tenants (id INTEGER PRIMARY KEY);
CREATE TABLE users (tenant INTEGER REFERENCES tenants ON DELETE CASCADE, id INTEGER, PRIMARY KEY (tenant, id));
CREATE TABLE posts (tenant INTEGER REFERENCES tenants ON DELETE CASCADE, id INTEGER, author INTEGER, editor INTEGER DEFAULT 0, PRIMARY KEY (tenant, id), FOREIGN KEY (tenant, author) REFERENCES users ON DELETE SET NULL (author), CONSTRAINT by_editor FOREIGN KEY (tenant, editor) REFERENCES users (tenant, id) ON UPDATE CASCADE ON DELETE SET DEFAULT (editor));
INSERT INTO tenants VALUES (1), (2);
INSERT INTO users VALUES (1, 0), (1, 1), (1, 2), (2, 1), (2, 2);
INSERT INTO posts VALUES (1, 1, 1, 1), (1, 2, 2, 2), (2, 1, 1, 2);
CREATE FUNCTION note() RETURNS TRIGGER LANGUAGE plpgsql AS 'BEGIN INSERT INTO log VALUES (TG_NAME); RETURN NEW; END';
CREATE TRIGGER of_author AFTER UPDATE OF author ON posts FOR EACH ROW EXECUTE FUNCTION note();
CREATE TRIGGER of_tenant AFTER UPDATE OF tenant ON posts FOR EACH ROW EXECUTE FUNCTION note();
CREATE TRIGGER of_editor BEFORE UPDATE OF editor ON posts FOR EACH ROW EXECUTE FUNCTION note();
DELETE FROM users WHERE tenant = 1 AND id = 1;
SELECT what, count(*) FROM log GROUP BY what ORDER BY 1;
--> of_author|1
--> of_editor|1
SELECT * FROM posts ORDER BY 1, 2;
--> 1|1|NULL|0
--> 1|2|2|2
--> 2|1|1|2
DELETE FROM users WHERE tenant = 2 AND id = 2;
--> ERROR 23503: insert or update on table "posts" violates foreign key constraint "by_editor"
SELECT what, count(*) FROM log GROUP BY what ORDER BY 1;
--> of_author|1
--> of_editor|1
UPDATE users SET id = 7 WHERE tenant = 2 AND id = 2;
SELECT what, count(*) FROM log GROUP BY what ORDER BY 1;
--> of_author|1
--> of_editor|2
--> of_tenant|1
SELECT * FROM posts ORDER BY 1, 2;
--> 1|1|NULL|0
--> 1|2|2|2
--> 2|1|1|7
DELETE FROM users WHERE tenant = 1 AND id = 2;
SELECT what, count(*) FROM log GROUP BY what ORDER BY 1;
--> of_author|2
--> of_editor|3
--> of_tenant|1
SELECT * FROM posts ORDER BY 1, 2;
--> 1|1|NULL|0
--> 1|2|NULL|0
--> 2|1|1|7
SELECT conname, confdeltype, confupdtype, confdelsetcols, conkey, pg_get_constraintdef(oid) FROM pg_constraint WHERE contype = 'f' ORDER BY 1;
--> by_editor|d|c|{4}|{1,4}|FOREIGN KEY (tenant, editor) REFERENCES users(tenant, id) ON UPDATE CASCADE ON DELETE SET DEFAULT (editor)
--> posts_tenant_author_fkey|n|a|{3}|{1,3}|FOREIGN KEY (tenant, author) REFERENCES users(tenant, id) ON DELETE SET NULL (author)
--> posts_tenant_fkey|c|a|NULL|{1}|FOREIGN KEY (tenant) REFERENCES tenants(id) ON DELETE CASCADE
--> users_tenant_fkey|c|a|NULL|{1}|FOREIGN KEY (tenant) REFERENCES tenants(id) ON DELETE CASCADE
ALTER TABLE posts RENAME COLUMN author TO writer;
SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'posts_tenant_author_fkey';
--> FOREIGN KEY (tenant, writer) REFERENCES users(tenant, id) ON DELETE SET NULL (writer)
DELETE FROM users WHERE tenant = 2 AND id = 1;
SELECT what, count(*) FROM log GROUP BY what ORDER BY 1;
--> of_author|3
--> of_editor|3
--> of_tenant|1
SELECT * FROM posts ORDER BY 1, 2;
--> 1|1|NULL|0
--> 1|2|NULL|0
--> 2|1|NULL|7
ALTER TABLE posts ADD CONSTRAINT more FOREIGN KEY (tenant, writer) REFERENCES users ON DELETE SET NULL (writer, writer, tenant);
SELECT confdelsetcols, pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'more';
--> {3,1}|FOREIGN KEY (tenant, writer) REFERENCES users(tenant, id) ON DELETE SET NULL (writer, tenant)
CREATE TABLE a (x INTEGER, y INTEGER, FOREIGN KEY (x, y) REFERENCES users ON DELETE SET NULL (z));
--> ERROR 42703: column "z" referenced in foreign key constraint does not exist
CREATE TABLE a (x INTEGER, y INTEGER, z INTEGER, FOREIGN KEY (x, y) REFERENCES users ON DELETE SET NULL (z));
--> ERROR 42P10: column "z" referenced in ON DELETE SET action must be part of foreign key
CREATE TABLE a (x INTEGER, y INTEGER, z INTEGER, FOREIGN KEY (x, y) REFERENCES users ON UPDATE SET NULL (x));
--> ERROR 0A000: a column list with SET NULL is only supported for ON DELETE actions
CREATE TABLE p (tenant INTEGER, id INTEGER, author INTEGER, FOREIGN KEY (tenant, author) REFERENCES users ON DELETE SET NULL (author)) PARTITION BY LIST (tenant);
CREATE TABLE p1 PARTITION OF p FOR VALUES IN (1);
CREATE TABLE p2 PARTITION OF p FOR VALUES IN (2);
INSERT INTO users VALUES (1, 5), (2, 5);
INSERT INTO p VALUES (1, 1, 5), (2, 1, 5);
CREATE TRIGGER of_part AFTER UPDATE OF author ON p FOR EACH ROW EXECUTE FUNCTION note();
DELETE FROM users WHERE id = 5;
SELECT what, count(*) FROM log GROUP BY what ORDER BY 1;
--> of_author|3
--> of_editor|3
--> of_part|2
--> of_tenant|1
SELECT tableoid::regclass, * FROM p ORDER BY tenant;
--> p1|1|1|NULL
--> p2|2|1|NULL
SELECT conrelid::regclass, confdelsetcols, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid IN ('p1'::regclass, 'p2'::regclass) ORDER BY conrelid::regclass::text;
--> p1|{3}|FOREIGN KEY (tenant, author) REFERENCES users(tenant, id) ON DELETE SET NULL (author)
--> p2|{3}|FOREIGN KEY (tenant, author) REFERENCES users(tenant, id) ON DELETE SET NULL (author)
CREATE TABLE one (x INTEGER REFERENCES tenants ON DELETE SET NULL (x));
SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'one'::regclass;
--> FOREIGN KEY (x) REFERENCES tenants(id) ON DELETE SET NULL (x)

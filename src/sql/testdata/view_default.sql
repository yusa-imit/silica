CREATE TABLE base (id SERIAL PRIMARY KEY, a INT DEFAULT 3, note TEXT DEFAULT 'table', at DATE DEFAULT '2024-01-02');
CREATE VIEW v1 AS SELECT id, note AS n, a AS b, at, a * 2 AS twice FROM base;
CREATE VIEW v2 AS SELECT * FROM v1;
ALTER VIEW v1 ALTER COLUMN n SET DEFAULT 'v1';
ALTER VIEW v1 ALTER b SET DEFAULT 1 + 1;
ALTER VIEW v1 ALTER COLUMN at SET DEFAULT DATE '2020-05-06';
INSERT INTO v1 DEFAULT VALUES;
INSERT INTO v2 DEFAULT VALUES;
INSERT INTO base DEFAULT VALUES;
ALTER VIEW v2 ALTER COLUMN n SET DEFAULT upper('v2');
ALTER TABLE v2 ALTER COLUMN b SET DEFAULT NULL;
INSERT INTO v2 (at) VALUES (DEFAULT);
INSERT INTO v1 (n, b) VALUES (DEFAULT, DEFAULT), ('x', 5);
UPDATE v2 SET n = DEFAULT, b = DEFAULT WHERE id = 1;
UPDATE v1 SET n = DEFAULT, b = DEFAULT WHERE id = 3;
SELECT * FROM base ORDER BY id;
--> 1|NULL|V2|2020-05-06
--> 2|2|v1|2020-05-06
--> 3|2|v1|2024-01-02
--> 4|2|V2|2020-05-06
--> 5|2|v1|2020-05-06
--> 6|5|x|2020-05-06
ALTER VIEW v2 ALTER COLUMN n DROP DEFAULT;
ALTER VIEW v2 ALTER COLUMN id SET DEFAULT -5;
INSERT INTO v2 (b) VALUES (DEFAULT) RETURNING *;
--> -5|v1|2|2020-05-06|4
ALTER VIEW v1 ALTER COLUMN nope SET DEFAULT 1;
--> ERROR 42703: column "nope" of relation "v1" does not exist
ALTER VIEW v1 ALTER COLUMN nope DROP DEFAULT;
--> ERROR 42703: column "nope" of relation "v1" does not exist
ALTER VIEW v1 ALTER COLUMN b SET DEFAULT 'text';
--> ERROR 22P02: invalid input syntax for type integer: "text"
ALTER VIEW v1 ALTER COLUMN b SET DEFAULT DATE '2020-01-01';
--> ERROR 42804: column "b" is of type integer but default expression is of type date
ALTER VIEW v1 ALTER COLUMN b SET DEFAULT id + 1;
--> ERROR 0A000: cannot use column reference in DEFAULT expression
ALTER VIEW v1 ALTER COLUMN twice SET DEFAULT 5;
INSERT INTO v1 (n) VALUES ('t');
--> ERROR 0A000: cannot insert into column "twice" of view "v1"
ALTER VIEW v1 ALTER COLUMN twice DROP DEFAULT;
ALTER VIEW v2 ALTER COLUMN twice SET DEFAULT 5;
INSERT INTO v2 (n) VALUES ('t');
--> ERROR 0A000: cannot insert into column "twice" of view "v1"
ALTER VIEW v2 ALTER COLUMN twice DROP DEFAULT;
ALTER VIEW v1 ALTER COLUMN b SET NOT NULL;
--> ERROR 42809: ALTER action ALTER COLUMN ... SET NOT NULL cannot be performed on relation "v1"
ALTER VIEW v1 ALTER COLUMN b TYPE BIGINT;
--> ERROR 42809: ALTER action ALTER COLUMN ... SET DATA TYPE cannot be performed on relation "v1"
ALTER VIEW IF EXISTS missing ALTER COLUMN b SET DEFAULT 1;
--> NOTICE: relation "missing" does not exist, skipping
ALTER VIEW v1 RENAME COLUMN n TO label;
ALTER VIEW v1 RENAME TO w1;
SELECT table_name, column_name, column_default FROM information_schema.columns WHERE table_schema = 'public' AND column_default IS NOT NULL AND table_name <> 'base' AND column_name NOT IN ('at', 'b', 'id') ORDER BY 1, 2;
--> w1|label|'v1'::text
INSERT INTO w1 (b) VALUES (9) RETURNING *;
--> 7|v1|9|2020-05-06|18
SELECT c.relname, a.attname, pg_get_expr(d.adbin, d.adrelid) FROM pg_attrdef d JOIN pg_class c ON c.oid = d.adrelid JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum = d.adnum WHERE c.relkind = 'v' AND a.attname NOT IN ('at', 'b', 'id') ORDER BY 1, 2;
--> w1|label|'v1'::text
CREATE FUNCTION five() RETURNS INT LANGUAGE sql AS 'SELECT 5';
ALTER VIEW w1 ALTER COLUMN b SET DEFAULT five();
DROP FUNCTION five();
--> ERROR 2BP01: cannot drop function five() because other objects depend on it
INSERT INTO w1 (label) VALUES ('five') RETURNING *;
--> 8|five|5|2020-05-06|10
DROP FUNCTION five() CASCADE;
--> NOTICE: drop cascades to default value for column b of view w1
INSERT INTO w1 (label) VALUES ('none') RETURNING *;
--> 9|none|3|2020-05-06|6
CREATE OR REPLACE VIEW w1 AS SELECT id, note AS label, a AS b, at, a * 2 AS twice, a * 3 AS thrice FROM base;
INSERT INTO w1 (b) VALUES (9) RETURNING *;
--> 10|v1|9|2020-05-06|18|27
DROP VIEW v2;
DROP VIEW w1;
CREATE VIEW w1 AS SELECT id, note AS label, a AS b FROM base;
INSERT INTO w1 (id) VALUES (50) RETURNING *;
--> 50|table|3
CREATE FUNCTION keep() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN INSERT INTO base (id, note, a) VALUES (NEW.id, NEW.label, NEW.b); RETURN NEW; END $$;
CREATE TRIGGER keep INSTEAD OF INSERT ON w1 FOR EACH ROW EXECUTE FUNCTION keep();
ALTER VIEW w1 ALTER COLUMN label SET DEFAULT 'by trigger';
INSERT INTO w1 (id) VALUES (51) RETURNING *;
--> 51|by trigger|NULL
INSERT INTO w1 (id, b, label) VALUES (52, 7, DEFAULT) RETURNING *;
--> 52|by trigger|7
CREATE TYPE mood AS ENUM ('sad', 'ok');
CREATE TABLE feel (id INT, m mood);
CREATE VIEW vfeel AS SELECT id, m FROM feel;
ALTER VIEW vfeel ALTER COLUMN m SET DEFAULT 'sad';
ALTER TYPE mood RENAME VALUE 'sad' TO 'blue';
INSERT INTO vfeel VALUES (1) RETURNING *;
--> 1|blue

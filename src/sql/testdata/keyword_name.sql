-- Keywords as names. See `answer_file_test.zig`.
CREATE TABLE a (id int NOT NULL, s text, n int);
INSERT INTO a VALUES (1, 'x', 1), (2, 'y', NULL);
CREATE TABLE if (id int);
CREATE TABLE IF NOT EXISTS if (id int);
--> NOTICE: relation "if" already exists, skipping
INSERT INTO if VALUES (1);
SELECT * FROM if;
--> 1
SELECT if.id FROM if;
--> 1
ALTER TABLE if ADD COLUMN x int;
ALTER TABLE IF EXISTS if ADD COLUMN if int;
ALTER TABLE if ADD COLUMN IF NOT EXISTS if int;
--> NOTICE: column "if" of relation "if" already exists, skipping
ALTER TABLE if DROP COLUMN if;
CREATE INDEX if ON if (id);
--> ERROR 42P07: relation "if" already exists
CREATE INDEX IF NOT EXISTS if2 ON if (id);
DROP INDEX if2;
CREATE VIEW if3 AS SELECT * FROM if;
DROP VIEW IF EXISTS if3;
DROP TABLE if;
DROP TABLE IF EXISTS if;
--> NOTICE: table "if" does not exist, skipping
CREATE SCHEMA if;
DROP SCHEMA IF EXISTS if;
CREATE SEQUENCE if;
DROP SEQUENCE if;
CREATE TYPE if AS ENUM ('a');
DROP TYPE if;
SELECT 1 value, 2 type, 3 action, 4 name, 5 status, 6 key, 7 text, 8 date, 9 time, 10 count, 11 first, 12 last, 13 begin, 14 order_id, 15 user_id;
--> 1|2|3|4|5|6|7|8|9|10|11|12|13|14|15
SELECT 1 AS year;
--> 1
SELECT 1 user;
--> 1
SELECT 1 all;
--> 1
SELECT 1 end;
--> 1
SELECT 1 desc;
--> 1
SELECT 1 table;
--> 1
SELECT t.x FROM (SELECT 1 AS x) type JOIN (SELECT 1 AS x) t ON t.x = type.x;
--> 1
SELECT * FROM (SELECT 1 AS x) value, (SELECT 2 AS y) key;
--> 1|2
SELECT * FROM (SELECT 1 AS x) set;
--> 1
SELECT * FROM (SELECT 1 AS x) values;
--> 1
SELECT * FROM a type WHERE type.id = 1;
--> 1|x|1
SELECT * FROM a key WHERE key.id = 1;
--> 1|x|1
UPDATE a value SET n = 3 WHERE value.id = 1;
DELETE FROM a action WHERE action.id = 77;
SELECT * FROM a no ORDER BY id;
--> 1|x|3
--> 2|y|NULL
SELECT * FROM a replace ORDER BY id;
--> 1|x|3
--> 2|y|NULL
SELECT '1' text;
--> 1
SELECT id text, s type FROM a ORDER BY text;
--> 1|x
--> 2|y
SELECT CASE WHEN true THEN 1 END end;
--> 1
SELECT count(*) count, max(id) max FROM a;
--> 2|2
INSERT INTO a VALUES (9, 'n', 1) RETURNING id value, s type;
--> 9|n

CREATE TABLE z (id INTEGER, d REGCLASS);
INSERT INTO z SELECT 1, 'z';
SELECT * FROM z;
--> 1|z
UPDATE z SET d = 'pg_class';
UPDATE z SET d = 'nix';
--> ERROR 42P01: relation "nix" does not exist
INSERT INTO z VALUES (1, 'nix');
--> ERROR 42P01: relation "nix" does not exist
INSERT INTO z VALUES (3, NULL), (2, 'pg_type');
INSERT INTO z (d) VALUES ('pg_type');
SELECT * FROM z ORDER BY id, d;
--> 1|pg_class
--> 2|pg_type
--> 3|NULL
--> NULL|pg_type
SELECT * FROM z WHERE d = 'pg_type'::regclass ORDER BY id;
--> 2|pg_type
--> NULL|pg_type
DELETE FROM z WHERE d = 'pg_class'::regclass RETURNING d, id;
--> pg_class|1
SELECT d, count(*) FROM z GROUP BY d ORDER BY count(*), d NULLS FIRST;
--> NULL|1
--> pg_type|2
CREATE VIEW v AS SELECT d AS c, id FROM z;
SELECT * FROM v WHERE c = 'pg_type'::regclass AND id = 2;
--> pg_type|2
SELECT c::oid = 'pg_type'::regclass::oid AS same FROM v WHERE id = 2;
--> t
CREATE TABLE copied AS SELECT * FROM v WHERE id IS NOT NULL;
SELECT * FROM copied ORDER BY id;
--> pg_type|2
--> NULL|3
SELECT attname, atttypid::regtype FROM pg_attribute WHERE attrelid = 'copied'::regclass AND attnum > 0 ORDER BY attnum;
--> c|regclass
--> id|integer
INSERT INTO copied VALUES ('z', 4);
SELECT copied.c FROM copied WHERE id = 4;
--> z
CREATE OR REPLACE VIEW v AS SELECT d AS c, id, 1 AS more FROM z;
SELECT * FROM v WHERE id = 2;
--> pg_type|2|1
DROP VIEW v;
DROP TABLE z, copied;

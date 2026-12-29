CREATE TYPE addr AS (street text, city text);
CREATE TABLE p (id int primary key, home addr);
LOCK TABLE addr;
--> ERROR 25P01: LOCK TABLE can only be used in transaction blocks
GRANT SELECT ON addr TO PUBLIC;
--> ERROR 42809: "addr" is a composite type
CREATE TABLE l (LIKE addr);
SELECT * FROM l;
CREATE TABLE l2 (LIKE addr INCLUDING ALL, x int);
ALTER TABLE addr RENAME TO b;
--> ERROR 42809: "addr" is a composite type
ALTER VIEW addr RENAME TO b;
--> ERROR 42809: "addr" is not a view
ALTER INDEX addr RENAME TO b;
--> ERROR 42809: "addr" is a composite type
ALTER TABLE addr DROP COLUMN city;
--> ERROR 42809: "addr" is a composite type
UPDATE addr SET city = 'a';
--> ERROR 42809: cannot open relation "addr"
DELETE FROM addr;
--> ERROR 42809: cannot open relation "addr"
REFRESH MATERIALIZED VIEW addr;
--> ERROR 42809: "addr" is not a table or materialized view
CREATE VIEW addr AS SELECT 1 a;
--> ERROR 42P07: relation "addr" already exists
CREATE OR REPLACE VIEW addr AS SELECT 1 a;
--> ERROR 42809: "addr" is not a view
CREATE SEQUENCE addr;
--> ERROR 42P07: relation "addr" already exists
CREATE INDEX addr ON p (id);
--> ERROR 42P07: relation "addr" already exists
CREATE TRIGGER t BEFORE INSERT ON addr EXECUTE FUNCTION x();
--> ERROR 42809: cannot open relation "addr"
MERGE INTO addr USING p ON true WHEN MATCHED THEN DELETE;
--> ERROR 42809: cannot open relation "addr"

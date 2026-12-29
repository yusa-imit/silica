CREATE TYPE mood AS ENUM ('sad','ok');
CREATE TYPE geo AS (lat float8, lon float8);
CREATE TYPE addr AS (street varchar(20), city text, at geo, m mood, n numeric(5,2), tags text[]);
CREATE TABLE p (id int primary key, home addr, others addr[]);
SELECT typname, typtype, typcategory, typrelid::regclass, typlen, typbyval, typalign, typstorage FROM pg_type WHERE typname IN ('addr','_addr','geo') ORDER BY 1;
--> _addr|b|A|-|-1|f|d|x
--> addr|c|C|addr|-1|f|d|x
--> geo|c|C|geo|-1|f|d|x
SELECT attname, attnum, atttypid::regtype, format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'addr'::regclass AND attnum > 0 ORDER BY attnum;
--> street|1|character varying|character varying(20)
--> city|2|text|text
--> at|3|geo|geo
--> m|4|mood|mood
--> n|5|numeric|numeric(5,2)
--> tags|6|text[]|text[]
SELECT column_name, data_type, udt_name, udt_schema FROM information_schema.columns WHERE table_name = 'p' ORDER BY ordinal_position;
--> id|integer|int4|pg_catalog
--> home|USER-DEFINED|addr|public
--> others|ARRAY|_addr|public
SELECT table_name FROM information_schema.tables WHERE table_name IN ('addr','p');
--> p
SELECT 'addr'::regtype, 'addr'::regclass, 'addr[]'::regtype;
--> addr|addr|addr[]
SELECT pg_typeof(home), pg_typeof(others), pg_typeof(others[1]), pg_typeof((others[1]).at) FROM p RIGHT JOIN (SELECT 1) q ON true;
--> addr|addr[]|addr|geo
COMMENT ON TYPE addr IS 'where';
SELECT obj_description('addr'::regtype, 'pg_type');
--> where
COMMENT ON COLUMN addr.city IS 'c';
SELECT col_description('addr'::regclass, 2);
--> c
SELECT * FROM addr;
--> ERROR 42809: cannot open relation "addr"
INSERT INTO addr VALUES (1);
--> ERROR 42809: cannot open relation "addr"
DROP TABLE addr;
--> ERROR 42809: "addr" is not a table
DROP VIEW addr;
--> ERROR 42809: "addr" is not a view
DROP INDEX addr;
--> ERROR 42809: "addr" is not an index
CREATE TABLE addr (a int);
--> ERROR 42P07: relation "addr" already exists
ALTER TABLE addr ADD COLUMN x int;
--> ERROR 42809: "addr" is a composite type
CREATE INDEX ON addr (city);
--> ERROR 42809: cannot open relation "addr"
GRANT USAGE ON TYPE addr TO PUBLIC;
SELECT to_regtype('addr'), to_regclass('addr'), to_regclass('nix');
--> addr|addr|NULL
SELECT attribute_name, ordinal_position, data_type FROM information_schema.attributes WHERE udt_name = 'addr' ORDER BY 2;
--> street|1|character varying
--> city|2|text
--> at|3|USER-DEFINED
--> m|4|USER-DEFINED
--> n|5|numeric
--> tags|6|ARRAY
SELECT typname FROM pg_type t WHERE typtype = 'c' AND typnamespace = 'public'::regnamespace ORDER BY 1;
--> addr
--> geo
--> p

CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy');
CREATE CAST (varchar AS mood) WITH INOUT AS IMPLICIT;
CREATE TABLE p (id int, m mood, j jsonb, u uuid);
INSERT INTO p (id, m) VALUES (1, 'sad'::varchar);
INSERT INTO p (id, m) SELECT 2, ('o' || 'k')::varchar;
UPDATE p SET m = 'happy'::varchar WHERE id = 1;
SELECT m, 'nope'::varchar::mood FROM p;
--> ERROR 22P02: invalid input value for enum mood: "nope"
CREATE CAST (varchar AS mood) WITH INOUT AS IMPLICIT;
--> ERROR 42710: cast from type character varying to type mood already exists
CREATE CAST (varchar AS jsonb) WITH INOUT AS ASSIGNMENT;
UPDATE p SET j = '{"a": 1}'::varchar WHERE id = 1;
SELECT castsource::regtype, casttarget::regtype, castfunc, castcontext, castmethod FROM pg_cast WHERE oid > 16384 ORDER BY casttarget::regtype::text;
--> character varying|jsonb|0|a|i
--> character varying|mood|0|i|i
CREATE FUNCTION mood_int(mood) RETURNS int IMMUTABLE LANGUAGE sql AS $$ SELECT CASE $1 WHEN 'sad' THEN -1 WHEN 'ok' THEN 0 ELSE 1 END $$;
CREATE CAST (mood AS int) WITH FUNCTION mood_int(mood) AS ASSIGNMENT;
SELECT m, m::int, CAST(m AS int) + 1 FROM p ORDER BY id;
--> happy|1|2
--> ok|0|1
UPDATE p SET id = m;
SELECT id, m FROM p ORDER BY id;
--> 0|ok
--> 1|happy
CREATE CAST (mood AS int) WITH FUNCTION mood_int;
--> ERROR 42710: cast from type mood to type integer already exists
DROP CAST (mood AS int);
SELECT m::int FROM p;
--> ERROR 42846: cannot cast type mood to integer
SELECT 1::mood;
--> ERROR 42846: cannot cast type integer to mood
SELECT ARRAY['ok', 'sad']::mood[], NULL::mood, NULL::int::mood;
--> ERROR 42846: cannot cast type integer to mood
DROP CAST (mood AS int);
--> ERROR 42704: cast from type mood to type integer does not exist
DROP CAST IF EXISTS (mood AS uuid);
--> NOTICE: cast from type mood to type uuid does not exist, skipping
DROP CAST IF EXISTS (missing AS int);
--> NOTICE: type "missing" does not exist, skipping
DROP CAST (missing AS int);
--> ERROR 42704: type "missing" does not exist
CREATE CAST (missing AS int) WITH INOUT;
--> ERROR 42704: type "missing" does not exist
CREATE CAST (mood AS int) WITH FUNCTION missing(mood);
--> ERROR 42883: function missing(mood) does not exist
CREATE CAST (mood AS int) WITHOUT FUNCTION;
--> ERROR 42P17: enum data types are not binary-compatible
CREATE CAST (mood AS mood) WITH INOUT;
--> ERROR 42P17: source data type and target data type are the same
CREATE CAST (int AS mood) WITH FUNCTION mood_int(mood);
--> ERROR 42P17: argument of cast function must match or be binary-coercible from source data type
CREATE CAST (mood AS text) WITH FUNCTION mood_int(mood);
--> ERROR 42P17: return data type of cast function must match or be binary-coercible to target data type
CREATE CAST (int AS text) WITH INOUT;
CREATE CAST (int AS varchar) WITH INOUT AS IMPLICIT;
COMMENT ON CAST (varchar AS mood) IS 'for the driver';
SELECT casttarget::regtype, obj_description(oid, 'pg_cast') FROM pg_cast WHERE oid > 16384 ORDER BY casttarget::regtype::text;
--> character varying|NULL
--> jsonb|NULL
--> mood|for the driver
--> text|NULL
COMMENT ON CAST (varchar AS mood) IS NULL;
COMMENT ON CAST (mood AS varchar) IS 'for the driver';
--> ERROR 42704: cast from type mood to type character varying does not exist
DROP TYPE mood;
--> ERROR 2BP01: cannot drop type mood because other objects depend on it
CREATE DOMAIN posint AS int CHECK (VALUE > 0);
CREATE CAST (text AS posint) WITH INOUT;
--> WARNING: cast will be ignored because the target data type is a domain
DROP CAST (text AS posint);
CREATE CAST (uuid AS varchar) WITH INOUT AS IMPLICIT;
CREATE CAST (varchar AS uuid) WITH INOUT AS IMPLICIT;
INSERT INTO p (id, u) VALUES (9, '5b30857f-0bfa-48b5-ac0b-5c64e28078d1'::varchar);
SELECT u FROM p WHERE id = 9;
--> 5b30857f-0bfa-48b5-ac0b-5c64e28078d1
CREATE CAST (varchar(10) AS inet) WITH INOUT;

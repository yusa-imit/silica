-- COMMENT ON for functions, types, constraints, triggers and policies, and where the comments go.
CREATE TABLE t (id int PRIMARY KEY, name text CONSTRAINT named CHECK (name <> ''));
CREATE VIEW v AS SELECT id FROM t;
CREATE FUNCTION f(a int, b text) RETURNS int LANGUAGE sql AS $$ SELECT 1 $$;
CREATE PROCEDURE p(a int, OUT b int) LANGUAGE sql AS $$ SELECT 1 $$;
CREATE FUNCTION trg() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RETURN NEW; END $$;
CREATE TRIGGER tr BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION trg();
CREATE TYPE mood AS ENUM ('sad', 'ok');
CREATE DOMAIN posint AS int CONSTRAINT positive CHECK (VALUE > 0);
CREATE POLICY own ON t USING (true);
COMMENT ON FUNCTION f(int, text) IS 'the function';
COMMENT ON FUNCTION f IS 'the function f';
COMMENT ON FUNCTION f(int) IS 'x';
--> ERROR 42883: function f(integer) does not exist
COMMENT ON FUNCTION nope IS 'x';
--> ERROR 42883: could not find a function named "nope"
COMMENT ON FUNCTION p IS 'x';
--> ERROR 42883: could not find a function named "p"
COMMENT ON PROCEDURE f IS 'x';
--> ERROR 42883: could not find a procedure named "f"
COMMENT ON PROCEDURE p(int) IS 'x';
COMMENT ON PROCEDURE p(int, OUT int) IS 'proc';
COMMENT ON ROUTINE p IS 'the procedure';
COMMENT ON TYPE mood IS 'how it is';
COMMENT ON TYPE nope IS 'x';
--> ERROR 42704: type "nope" does not exist
COMMENT ON DOMAIN posint IS 'more than 0';
COMMENT ON TYPE posint IS 'more than zero';
COMMENT ON DOMAIN mood IS 'x';
--> ERROR 42809: "mood" is not a domain
COMMENT ON DOMAIN nope IS 'x';
--> ERROR 42704: type "nope" does not exist
COMMENT ON CONSTRAINT named ON t IS 'a name';
COMMENT ON CONSTRAINT t_pkey ON t IS 'the key';
COMMENT ON INDEX t_pkey IS 'the index of the key';
COMMENT ON CONSTRAINT nope ON t IS 'x';
--> ERROR 42704: constraint "nope" for table "t" does not exist
COMMENT ON CONSTRAINT nope ON nope IS 'x';
--> ERROR 42P01: relation "nope" does not exist
COMMENT ON CONSTRAINT positive ON DOMAIN posint IS 'a check';
COMMENT ON CONSTRAINT nope ON DOMAIN posint IS 'x';
--> ERROR 42704: constraint "nope" for domain posint does not exist
COMMENT ON CONSTRAINT nope ON DOMAIN nope IS 'x';
--> ERROR 42704: type "nope" does not exist
COMMENT ON TRIGGER tr ON t IS 'a trigger';
COMMENT ON TRIGGER nope ON t IS 'x';
--> ERROR 42704: trigger "nope" for table "t" does not exist
COMMENT ON TRIGGER tr ON nope IS 'x';
--> ERROR 42P01: relation "nope" does not exist
COMMENT ON POLICY own ON t IS 'a policy';
COMMENT ON POLICY nope ON t IS 'x';
--> ERROR 42704: policy "nope" for table "t" does not exist
COMMENT ON POLICY own ON nope IS 'x';
--> ERROR 42P01: relation "nope" does not exist
SELECT classoid::regclass, objsubid, description FROM pg_description WHERE objoid >= 16384 ORDER BY description;
--> pg_constraint|0|a check
--> pg_constraint|0|a name
--> pg_policy|0|a policy
--> pg_trigger|0|a trigger
--> pg_type|0|how it is
--> pg_type|0|more than zero
--> pg_proc|0|the function f
--> pg_class|0|the index of the key
--> pg_constraint|0|the key
--> pg_proc|0|the procedure
SELECT obj_description('f'::regproc, 'pg_proc'), obj_description('mood'::regtype, 'pg_type'), obj_description('t'::regclass, 'pg_class');
--> the function f|how it is|NULL
SELECT conname, obj_description(oid, 'pg_constraint') FROM pg_constraint WHERE conname IN ('named', 't_pkey', 'positive') ORDER BY 1;
--> named|a name
--> positive|a check
--> t_pkey|the key
COMMENT ON TRIGGER tr ON t IS NULL;
COMMENT ON POLICY own ON t IS '';
SELECT description FROM pg_description WHERE objoid >= 16384 ORDER BY description;
--> a check
--> a name
--> how it is
--> more than zero
--> the function f
--> the index of the key
--> the key
--> the procedure
DROP FUNCTION f;
CREATE FUNCTION f(a int, b text) RETURNS int LANGUAGE sql AS $$ SELECT 1 $$;
SELECT obj_description('f'::regproc, 'pg_proc');
--> NULL
ALTER TABLE t RENAME CONSTRAINT named TO renamed;
ALTER DOMAIN posint RENAME CONSTRAINT positive TO over_zero;
ALTER DOMAIN posint RENAME TO above;
ALTER TYPE mood RENAME TO feeling;
SELECT conname, obj_description(oid, 'pg_constraint') FROM pg_constraint WHERE conname IN ('renamed', 't_pkey', 'over_zero') ORDER BY 1;
--> over_zero|a check
--> renamed|a name
--> t_pkey|the key
SELECT typname, obj_description(oid, 'pg_type') FROM pg_type WHERE typname IN ('above', 'feeling') ORDER BY 1;
--> above|more than zero
--> feeling|how it is
ALTER TABLE t DROP CONSTRAINT renamed;
ALTER TABLE t ADD CONSTRAINT renamed CHECK (id > 0);
ALTER DOMAIN above DROP CONSTRAINT over_zero;
SELECT description FROM pg_description WHERE objoid >= 16384 ORDER BY description;
--> how it is
--> more than zero
--> the index of the key
--> the key
--> the procedure
DROP POLICY own ON t;
DROP TRIGGER tr ON t;
ALTER TABLE t RENAME TO t2;
SELECT description FROM pg_description WHERE objoid >= 16384 ORDER BY description;
--> how it is
--> more than zero
--> the index of the key
--> the key
--> the procedure
DROP VIEW v;
DROP TABLE t2;
DROP DOMAIN above;
DROP TYPE feeling;
DROP PROCEDURE p;
SELECT description FROM pg_description WHERE objoid >= 16384 ORDER BY description;
CREATE PROCEDURE p(a int, OUT b int) LANGUAGE sql AS $$ SELECT 1 $$;
DROP PROCEDURE p(int);
CREATE PROCEDURE p(OUT b text, a int) LANGUAGE sql AS $$ SELECT 'x' $$;
DROP PROCEDURE p(text, int);

CREATE TABLE x (a int);
ALTER TABLE x DROP COLUMN IF EXISTS c;
--> NOTICE: column "c" of relation "x" does not exist, skipping
ALTER TABLE x DROP CONSTRAINT IF EXISTS c;
--> NOTICE: constraint "c" of relation "x" does not exist, skipping
ALTER TABLE x ADD COLUMN IF NOT EXISTS a int;
--> NOTICE: column "a" of relation "x" already exists, skipping
ALTER TABLE IF EXISTS y ADD COLUMN a int;
--> NOTICE: relation "y" does not exist, skipping
CREATE TABLE IF NOT EXISTS x (a int);
--> NOTICE: relation "x" already exists, skipping
CREATE INDEX i ON x (a);
CREATE INDEX IF NOT EXISTS i ON x (a);
--> NOTICE: relation "i" already exists, skipping
DROP TRIGGER IF EXISTS t ON x;
--> NOTICE: trigger "t" for relation "x" does not exist, skipping
DROP POLICY IF EXISTS t ON x;
--> NOTICE: policy "t" for relation "x" does not exist, skipping
DROP TRIGGER IF EXISTS t ON y;
--> NOTICE: relation "y" does not exist, skipping
CREATE VIEW v AS SELECT 1 AS a;
ALTER TABLE x ALTER COLUMN a DROP EXPRESSION IF EXISTS;
--> NOTICE: column "a" of relation "x" is not a stored generated column, skipping
ALTER TABLE x ALTER COLUMN a DROP IDENTITY IF EXISTS;
--> NOTICE: column "a" of relation "x" is not an identity column, skipping
ALTER TYPE nix ADD VALUE IF NOT EXISTS 'a';
--> ERROR 42704: type "nix" does not exist
CREATE TYPE m AS ENUM ('a');
ALTER TYPE m ADD VALUE IF NOT EXISTS 'a';
--> NOTICE: enum label "a" already exists, skipping
DROP OWNED BY nix;
--> ERROR 42704: role "nix" does not exist
ALTER SEQUENCE IF EXISTS s RESTART;
--> NOTICE: relation "s" does not exist, skipping
ALTER VIEW IF EXISTS w RENAME TO q;
--> NOTICE: relation "w" does not exist, skipping
ALTER INDEX IF EXISTS w RENAME TO q;
--> NOTICE: relation "w" does not exist, skipping
ALTER TABLE IF EXISTS w RENAME TO q;
--> NOTICE: relation "w" does not exist, skipping
DROP DOMAIN IF EXISTS d;
--> NOTICE: type "d" does not exist, skipping
DROP TYPE IF EXISTS d;
--> NOTICE: type "d" does not exist, skipping
DROP ROLE IF EXISTS d;
--> NOTICE: role "d" does not exist, skipping
DROP EXTENSION IF EXISTS d;
--> NOTICE: extension "d" does not exist, skipping
DROP SCHEMA IF EXISTS d;
--> NOTICE: schema "d" does not exist, skipping
CREATE SCHEMA IF NOT EXISTS public;
--> NOTICE: schema "public" already exists, skipping
CREATE SEQUENCE IF NOT EXISTS s;
CREATE SEQUENCE IF NOT EXISTS s;
--> NOTICE: relation "s" already exists, skipping
CREATE MATERIALIZED VIEW mv AS SELECT 1 AS a;
CREATE MATERIALIZED VIEW IF NOT EXISTS mv AS SELECT 1 AS a;
--> NOTICE: relation "mv" already exists, skipping
DROP MATERIALIZED VIEW IF EXISTS mw;
--> NOTICE: materialized view "mw" does not exist, skipping
DROP PROCEDURE IF EXISTS mw;
--> NOTICE: procedure mw() does not exist, skipping
CREATE TABLE IF NOT EXISTS x AS SELECT 1;
--> NOTICE: relation "x" already exists, skipping

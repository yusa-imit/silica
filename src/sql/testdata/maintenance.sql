-- VACUUM, ANALYZE, CLUSTER, REINDEX and LOCK TABLE. See `answer_file_test.zig`.
CREATE TABLE a (id int, s text);
INSERT INTO a VALUES (1, 'x'), (2, 'y'), (2, 'z');
CREATE TABLE st (s text STORAGE EXTERNAL COLLATE "C" NOT NULL, t text COMPRESSION pglz DEFAULT 'x', u text COLLATE "C" CHECK (u <> ''));
INSERT INTO st VALUES ('a');
INSERT INTO st VALUES (NULL);
--> ERROR 23502: null value in column "s" of relation "st" violates not-null constraint
SELECT * FROM st;
--> a|x|NULL
ALTER TABLE st ADD COLUMN w text STORAGE plain COMPRESSION lz4 DEFAULT 'w';
SELECT * FROM st;
--> a|x|NULL|w
CREATE TABLE g (id int STORAGE plain, s text COMPRESSION pglz);
CREATE TABLE g2 (s text COMPRESSION nix);
--> ERROR 22023: invalid compression method "nix"
VACUUM;
VACUUM a;
VACUUM FULL a;
VACUUM ANALYZE a;
VACUUM (ANALYZE, VERBOSE FALSE) a;
VACUUM (FULL) a;
VACUUM (FREEZE, SKIP_LOCKED) a (id);
--> ERROR 0A000: ANALYZE option must be specified when a column list is provided
VACUUM a, st;
ANALYZE a (id);
ANALYZE a, st;
ANALYZE;
VACUUM nix;
--> ERROR 42P01: relation "nix" does not exist
ANALYZE nix;
--> ERROR 42P01: relation "nix" does not exist
CREATE INDEX i1 ON a (id);
CLUSTER a USING i1;
CLUSTER;
CLUSTER nix;
--> ERROR 42P01: relation "nix" does not exist
CLUSTER a USING nix;
--> ERROR 42704: index "nix" for table "a" does not exist
REINDEX TABLE a;
REINDEX INDEX i1;
REINDEX INDEX CONCURRENTLY i1;
REINDEX TABLE nix;
--> ERROR 42P01: relation "nix" does not exist
BEGIN;
LOCK TABLE a IN SHARE ROW EXCLUSIVE MODE;
LOCK a, st IN ACCESS EXCLUSIVE MODE NOWAIT;
LOCK ONLY a;
LOCK a IN ACCESS SHARE MODE;
LOCK a IN ROW SHARE MODE;
LOCK a IN ROW EXCLUSIVE MODE;
LOCK a IN SHARE UPDATE EXCLUSIVE MODE;
LOCK a IN SHARE MODE;
LOCK a IN EXCLUSIVE MODE;
ROLLBACK;
BEGIN;
LOCK nix;
--> ERROR 42P01: relation "nix" does not exist
ROLLBACK;
LOCK TABLE a;
--> ERROR 25P01: LOCK TABLE can only be used in transaction blocks
BEGIN;
LOCK TABLE i1;
--> ERROR 42809: cannot lock relation "i1"
ROLLBACK;
CHECKPOINT;
BEGIN;
CHECKPOINT;
COMMIT;
DROP DATABASE IF EXISTS nix;
--> NOTICE: database "nix" does not exist, skipping
DROP DATABASE IF EXISTS nix WITH (FORCE);
--> NOTICE: database "nix" does not exist, skipping
DROP DATABASE nix;
--> ERROR 3D000: database "nix" does not exist
BEGIN;
DROP DATABASE IF EXISTS nix;
--> ERROR 25001: DROP DATABASE cannot run inside a transaction block
ROLLBACK;
CREATE ROLE joe;
SET ROLE joe;
CHECKPOINT;
--> ERROR 42501: permission denied to execute CHECKPOINT command
RESET ROLE;
GRANT pg_checkpoint TO joe;
SET ROLE joe;
CHECKPOINT;
RESET ROLE;
DROP ROLE joe;

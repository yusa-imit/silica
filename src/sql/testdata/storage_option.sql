-- How a table and its like are stored, which changes nothing in Silica. See `answer_file_test.zig`.
CREATE TABLE a (id int PRIMARY KEY WITH (fillfactor=70), s text) WITH (fillfactor=70, autovacuum_enabled=false);
CREATE TABLE a1 (id int) WITH (toast.autovacuum_enabled = off, autovacuum_enabled);
CREATE TABLE a2 (id int) WITHOUT OIDS;
CREATE TABLE a3 (id int) WITH (oids = false);
CREATE TABLE a4 (id int) WITH (oids = true);
--> ERROR 0A000: tables declared WITH OIDS are not supported
CREATE TABLE b (id int, s text) USING heap;
CREATE TABLE b1 (id int, s text) USING nix;
--> ERROR 42704: access method "nix" does not exist
CREATE TABLE b2 (id int, s text) USING heap WITH (fillfactor=20) TABLESPACE pg_default;
CREATE TABLE b3 (id int) TABLESPACE nix;
--> ERROR 42704: tablespace "nix" does not exist
CREATE TABLE b4 (id int) TABLESPACE pg_global;
--> ERROR 22023: only shared relations can be placed in pg_global tablespace
CREATE TABLE c (id int UNIQUE USING INDEX TABLESPACE pg_default, s text) TABLESPACE pg_default;
CREATE TABLE d (id int UNIQUE WITH (fillfactor=70), s text);
CREATE TABLE d1 (id int, s text, UNIQUE (id) WITH (fillfactor=70), PRIMARY KEY (s) USING INDEX TABLESPACE pg_default);
CREATE TABLE d2 (id int, s text, UNIQUE (id) WITH (nix=70));
--> ERROR 22023: unrecognized parameter "nix"
CREATE TABLE d4 WITH (fillfactor=50) AS SELECT 1 AS x;
CREATE TABLE d5 USING heap TABLESPACE pg_default AS SELECT 1 AS x;
CREATE TABLE d6 (x) WITH (nix=50) AS SELECT 1 AS x;
--> ERROR 22023: unrecognized parameter "nix"
CREATE TABLE d7 WITHOUT OIDS AS SELECT 1 AS x WITH NO DATA;
CREATE TABLE e (id int) WITH (nonsense=1);
--> ERROR 22023: unrecognized parameter "nonsense"
CREATE TABLE e3 (id int) WITH (fillfactor='x');
--> ERROR 22023: invalid value for integer option "fillfactor": x
CREATE TABLE e4 (id int) WITH (fillfactor);
--> ERROR 22023: invalid value for integer option "fillfactor": true
CREATE TABLE e5 (id int) WITH (autovacuum_enabled=maybe);
--> ERROR 22023: invalid value for boolean option "autovacuum_enabled": maybe
CREATE TABLE e6 (id int) WITH (autovacuum_vacuum_scale_factor=0.05, autovacuum_vacuum_threshold = 50, parallel_workers=4);
CREATE TABLE e8 (id int) WITH (autovacuum_vacuum_scale_factor='x');
--> ERROR 22023: invalid value for floating point option "autovacuum_vacuum_scale_factor": x
CREATE TABLE e9 (id int) WITH (vacuum_index_cleanup=auto, vacuum_truncate=on);
CREATE TABLE f0 (id int) WITH (vacuum_index_cleanup=nix);
--> ERROR 22023: invalid value for enum option "vacuum_index_cleanup": nix
CREATE TABLE f1 (id int) WITH (fillfactor=70, fillfactor=80);
--> ERROR 22023: parameter "fillfactor" specified more than once
CREATE TABLE f2 (id int) WITH (toast.fillfactor=70);
--> ERROR 22023: unrecognized parameter "fillfactor"
CREATE TABLE f3 (id int) WITH (nix.fillfactor=70);
--> ERROR 22023: unrecognized parameter namespace "nix"
CREATE TABLE f6 (id int) WITH (fillfactor=70.5);
CREATE TABLE f7 (id int) WITH ("FillFactor"=70);
--> ERROR 22023: unrecognized parameter "FillFactor"
CREATE TABLE f8 (id int) WITH (FILLFACTOR=70);
CREATE INDEX i1 ON a (s) WITH (fillfactor=70);
CREATE INDEX i2 ON a (s) TABLESPACE pg_default;
CREATE INDEX i3 ON a (s) WITH (fillfactor=70, deduplicate_items=off) TABLESPACE pg_default WHERE s <> '';
CREATE INDEX i4 ON a (s) WITH (fastupdate=off);
--> ERROR 22023: unrecognized parameter "fastupdate"
CREATE INDEX i6 ON a (s) TABLESPACE nix;
--> ERROR 42704: tablespace "nix" does not exist
CREATE INDEX i7 ON a USING gin (to_tsvector('simple', s)) WITH (fastupdate=off, gin_pending_list_limit=128);
CREATE INDEX i8 ON a USING gin (to_tsvector('simple', s)) WITH (fillfactor=50);
--> ERROR 22023: unrecognized parameter "fillfactor"
CREATE INDEX i9 ON a USING hash (s) WITH (fillfactor=50);
ALTER TABLE a SET (fillfactor=80);
ALTER TABLE a SET (fillfactor=80, autovacuum_enabled=true), ALTER COLUMN s SET NOT NULL;
ALTER TABLE a SET (nix=80);
--> ERROR 22023: unrecognized parameter "nix"
ALTER TABLE a RESET (fillfactor);
ALTER TABLE a RESET (fillfactor, autovacuum_enabled);
ALTER TABLE a RESET (nix);
ALTER TABLE a RESET (fillfactor=10);
--> ERROR 42601: RESET must not include values for parameters
ALTER TABLE a RESET (oids);
ALTER TABLE nix SET (fillfactor=80);
--> ERROR 42P01: relation "nix" does not exist
ALTER TABLE IF EXISTS nix SET (fillfactor=80);
--> NOTICE: relation "nix" does not exist, skipping
ALTER TABLE a ALTER COLUMN s SET STATISTICS 100;
ALTER TABLE a ALTER COLUMN s SET STATISTICS -1;
ALTER TABLE a ALTER COLUMN s SET STATISTICS -2;
--> ERROR 22023: statistics target -2 is too low
ALTER TABLE a ALTER COLUMN nix SET STATISTICS 100;
--> ERROR 42703: column "nix" of relation "a" does not exist
ALTER TABLE a ALTER s SET STORAGE EXTERNAL;
ALTER TABLE a ALTER COLUMN s SET STORAGE plain;
ALTER TABLE a ALTER COLUMN s SET STORAGE nix;
--> ERROR 22023: invalid storage type "nix"
ALTER TABLE a ALTER COLUMN s SET STORAGE DEFAULT;
ALTER TABLE a ALTER COLUMN nix SET STORAGE plain;
--> ERROR 42703: column "nix" of relation "a" does not exist
ALTER TABLE a ALTER COLUMN s SET COMPRESSION pglz;
ALTER TABLE a ALTER COLUMN s SET COMPRESSION default;
ALTER TABLE a ALTER COLUMN s SET COMPRESSION nix;
--> ERROR 22023: invalid compression method "nix"
ALTER TABLE a ALTER COLUMN s SET (n_distinct = 5);
ALTER TABLE a ALTER COLUMN s SET (n_distinct = -0.5, n_distinct_inherited = 1);
ALTER TABLE a ALTER COLUMN s SET (nix = 5);
--> ERROR 22023: unrecognized parameter "nix"
ALTER TABLE a ALTER COLUMN s RESET (n_distinct);
ALTER TABLE a CLUSTER ON i1;
ALTER TABLE a CLUSTER ON nix;
--> ERROR 42704: index "nix" for table "a" does not exist
ALTER TABLE a SET WITHOUT CLUSTER;
ALTER TABLE a SET WITHOUT OIDS;
ALTER TABLE a SET TABLESPACE pg_default;
ALTER TABLE a SET TABLESPACE nix;
--> ERROR 42704: tablespace "nix" does not exist
ALTER TABLE a SET ACCESS METHOD heap;
ALTER TABLE a SET ACCESS METHOD nix;
--> ERROR 42704: access method "nix" does not exist
ALTER TABLE a REPLICA IDENTITY FULL;
ALTER TABLE a REPLICA IDENTITY DEFAULT;
ALTER TABLE a REPLICA IDENTITY NOTHING;
ALTER TABLE a REPLICA IDENTITY USING INDEX a_pkey;
ALTER TABLE a REPLICA IDENTITY USING INDEX i1;
--> ERROR 42809: cannot use non-unique index "i1" as replica identity
ALTER TABLE a REPLICA IDENTITY USING INDEX nix;
--> ERROR 42704: index "nix" for table "a" does not exist
ALTER INDEX i1 SET (fillfactor=80);
ALTER INDEX i1 SET (nix=80);
--> ERROR 22023: unrecognized parameter "nix"
ALTER INDEX i1 RESET (fillfactor);
ALTER INDEX i1 SET TABLESPACE pg_default;
ALTER INDEX IF EXISTS nix SET (fillfactor=80);
--> NOTICE: relation "nix" does not exist, skipping
ALTER INDEX nix SET (fillfactor=80);
--> ERROR 42P01: relation "nix" does not exist
CREATE VIEW v WITH (security_invoker = true) AS SELECT 1 AS x;
CREATE VIEW v1 WITH (security_barrier) AS SELECT 1 AS x;
CREATE VIEW v2 WITH (nix) AS SELECT 1 AS x;
--> ERROR 22023: unrecognized parameter "nix"
CREATE VIEW v3 WITH (check_option = local) AS SELECT * FROM b WHERE id > 1;
INSERT INTO v3 VALUES (1, 'x');
--> ERROR 44000: new row violates check option for view "v3"
CREATE VIEW v4 WITH (check_option = nix) AS SELECT * FROM b WHERE id > 1;
--> ERROR 22023: invalid value for enum option "check_option": nix
CREATE OR REPLACE VIEW v WITH (security_invoker = false, security_barrier = on) AS SELECT 1 AS x;
ALTER VIEW v SET (security_invoker = on);
ALTER VIEW v RESET (security_invoker);
ALTER VIEW v SET (fillfactor = 10);
--> ERROR 22023: unrecognized parameter "fillfactor"
ALTER VIEW v3 RESET (check_option);
INSERT INTO v3 VALUES (1, 'x');
ALTER VIEW v3 SET (check_option = cascaded);
INSERT INTO v3 VALUES (1, 'x');
--> ERROR 44000: new row violates check option for view "v3"
CREATE MATERIALIZED VIEW m WITH (fillfactor = 80) AS SELECT 1 AS x;
CREATE MATERIALIZED VIEW m1 USING heap TABLESPACE pg_default AS SELECT 1 AS x WITH NO DATA;
CREATE MATERIALIZED VIEW m2 WITH (nix = 80) AS SELECT 1 AS x;
--> ERROR 22023: unrecognized parameter "nix"
ALTER MATERIALIZED VIEW m SET (fillfactor = 70);
ALTER MATERIALIZED VIEW m ALTER COLUMN x SET STATISTICS 10;
ALTER MATERIALIZED VIEW m CLUSTER ON nix;
--> ERROR 42704: index "nix" for table "m" does not exist
CREATE UNLOGGED TABLE u (id int);
CREATE UNLOGGED TABLE IF NOT EXISTS u (id int);
--> NOTICE: relation "u" already exists, skipping
CREATE UNLOGGED SEQUENCE us;
CREATE UNLOGGED TABLE u1 AS SELECT 1 AS x;
ALTER TABLE u SET LOGGED;
ALTER TABLE u SET UNLOGGED;
CREATE TABLE g (id int STORAGE plain, s text COMPRESSION pglz);
CREATE TABLE g1 (s text STORAGE EXTERNAL COLLATE "C" NOT NULL);
CREATE TABLE g2 (s text COMPRESSION nix);
--> ERROR 22023: invalid compression method "nix"
CLUSTER a USING i1;
CLUSTER a;
CLUSTER;
CLUSTER nix;
--> ERROR 42P01: relation "nix" does not exist

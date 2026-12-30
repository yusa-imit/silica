CREATE TABLE t (a int, b int, c text);
CREATE INDEX ON t (a) INCLUDE (a);
CREATE INDEX ON t (a) INCLUDE (b, b);
CREATE INDEX ON t (a) INCLUDE (x);
--> ERROR 42703: column "x" does not exist
CREATE INDEX ON t (a) NULLS NOT DISTINCT;
CREATE UNIQUE INDEX ON t (b) NULLS DISTINCT;
SELECT indexdef FROM pg_indexes WHERE tablename = 't' ORDER BY 1;
--> CREATE INDEX t_a_a1_idx ON public.t USING btree (a) INCLUDE (a)
--> CREATE INDEX t_a_b_b1_idx ON public.t USING btree (a) INCLUDE (b, b)
--> CREATE INDEX t_a_idx ON public.t USING btree (a) NULLS NOT DISTINCT
--> CREATE UNIQUE INDEX t_b_idx ON public.t USING btree (b)
ALTER TABLE t ADD UNIQUE (a) INCLUDE (x);
--> ERROR 42703: column "x" named in key does not exist
ALTER TABLE t ADD UNIQUE (x) INCLUDE (a);
--> ERROR 42703: column "x" named in key does not exist
ALTER TABLE t ADD UNIQUE (a, x);
--> ERROR 42703: column "x" named in key does not exist
CREATE TABLE bad (a int, UNIQUE (a) INCLUDE (x));
--> ERROR 42703: column "x" named in key does not exist
CREATE TABLE bad (a int, PRIMARY KEY (x) INCLUDE (a));
--> ERROR 42703: column "x" named in key does not exist
CREATE TABLE bad (a int, EXCLUDE (a WITH =) INCLUDE (x));
--> ERROR 42703: column "x" named in key does not exist
CREATE TABLE u (a int UNIQUE NULLS NOT DISTINCT, b int UNIQUE NULLS DISTINCT, c int, UNIQUE (c) INCLUDE (a), UNIQUE NULLS NOT DISTINCT (c), UNIQUE (a), UNIQUE NULLS NOT DISTINCT (a), UNIQUE (c) INCLUDE (a));
SELECT conname, pg_get_constraintdef(oid), conkey FROM pg_constraint WHERE conrelid = 'u'::regclass ORDER BY 1;
--> u_a_key|UNIQUE NULLS NOT DISTINCT (a)|{1}
--> u_a_key1|UNIQUE (a)|{1}
--> u_b_key|UNIQUE (b)|{2}
--> u_c_a_key|UNIQUE (c) INCLUDE (a)|{3}
--> u_c_key|UNIQUE NULLS NOT DISTINCT (c)|{3}
SELECT indexdef FROM pg_indexes WHERE tablename = 'u' ORDER BY 1;
--> CREATE UNIQUE INDEX u_a_key ON public.u USING btree (a) NULLS NOT DISTINCT
--> CREATE UNIQUE INDEX u_a_key1 ON public.u USING btree (a)
--> CREATE UNIQUE INDEX u_b_key ON public.u USING btree (b)
--> CREATE UNIQUE INDEX u_c_a_key ON public.u USING btree (c) INCLUDE (a)
--> CREATE UNIQUE INDEX u_c_key ON public.u USING btree (c) NULLS NOT DISTINCT
INSERT INTO u VALUES (null, null, null);
INSERT INTO u VALUES (null, null, 1);
--> ERROR 23505: duplicate key value violates unique constraint "u_a_key"
INSERT INTO u VALUES (1, null, null);
--> ERROR 23505: duplicate key value violates unique constraint "u_c_key"
INSERT INTO u VALUES (1, null, 1);
UPDATE u SET a = null;
--> ERROR 23505: duplicate key value violates unique constraint "u_a_key"
UPDATE u SET a = null WHERE a = 1;
--> ERROR 23505: duplicate key value violates unique constraint "u_a_key"
UPDATE u SET a = 5 WHERE a IS NULL;
INSERT INTO u VALUES (null, 7, 7), (null, 8, 8);
--> ERROR 23505: duplicate key value violates unique constraint "u_a_key"
INSERT INTO u VALUES (null, 7, 7);
INSERT INTO u VALUES (null, 8, 8) ON CONFLICT (a) DO UPDATE SET b = 100 + excluded.b RETURNING *;
--> NULL|108|7
INSERT INTO u VALUES (null, 8, 8) ON CONFLICT DO NOTHING RETURNING *;
SELECT * FROM u ORDER BY c;
--> 1|NULL|1
--> NULL|108|7
--> 5|NULL|NULL
CREATE TABLE w (LIKE u INCLUDING INDEXES);
SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'w'::regclass ORDER BY 1;
--> w_a_key|UNIQUE NULLS NOT DISTINCT (a)
--> w_a_key1|UNIQUE (a)
--> w_b_key|UNIQUE (b)
--> w_c_a_key|UNIQUE (c) INCLUDE (a)
--> w_c_key|UNIQUE NULLS NOT DISTINCT (c)
ALTER TABLE w RENAME a TO first;
SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'w'::regclass ORDER BY 1;
--> w_a_key|UNIQUE NULLS NOT DISTINCT (first)
--> w_a_key1|UNIQUE (first)
--> w_b_key|UNIQUE (b)
--> w_c_a_key|UNIQUE (c) INCLUDE (first)
--> w_c_key|UNIQUE NULLS NOT DISTINCT (c)
ALTER TABLE w DROP COLUMN first;
SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'w'::regclass ORDER BY 1;
--> w_b_key|UNIQUE (b)
--> w_c_key|UNIQUE NULLS NOT DISTINCT (c)
CREATE TABLE v (a int, b int, c text, PRIMARY KEY (a) INCLUDE (b));
SELECT conname, pg_get_constraintdef(oid), conkey FROM pg_constraint WHERE conrelid = 'v'::regclass;
--> v_pkey|PRIMARY KEY (a) INCLUDE (b)|{1}
SELECT attname, attnotnull FROM pg_attribute WHERE attrelid = 'v'::regclass AND attnum > 0;
--> a|t
--> b|f
--> c|f
SELECT indnatts, indnkeyatts, indkey FROM pg_index WHERE indrelid = 'v'::regclass;
--> 2|1|1 2
SELECT column_name FROM information_schema.key_column_usage WHERE table_name = 'v';
--> a
SELECT column_name FROM information_schema.constraint_column_usage WHERE table_name = 'v';
--> a
INSERT INTO v SELECT i, i * 10, 'c' || i FROM generate_series(1, 5) i;
INSERT INTO v VALUES (1, 2);
--> ERROR 23505: duplicate key value violates unique constraint "v_pkey"
INSERT INTO v VALUES (6, 10);
UPDATE v SET b = 11 WHERE a = 1;
UPDATE v SET b = null WHERE a = 2;
SELECT a, b FROM v WHERE a < 4 ORDER BY a;
--> 1|11
--> 2|NULL
--> 3|30
DELETE FROM v WHERE a = 3;
SELECT a, b FROM v WHERE a < 5 ORDER BY a;
--> 1|11
--> 2|NULL
--> 4|40
ALTER TABLE v ALTER b TYPE bigint;
SELECT a, b FROM v WHERE a < 5 ORDER BY a;
--> 1|11
--> 2|NULL
--> 4|40
INSERT INTO v VALUES (1, 2) ON CONFLICT (a) DO UPDATE SET b = excluded.b RETURNING b;
--> 2
INSERT INTO v VALUES (1, 2) ON CONFLICT (a, b) DO NOTHING;
--> ERROR 42P10: there is no unique or exclusion constraint matching the ON CONFLICT specification
INSERT INTO v VALUES (1, 2) ON CONFLICT ON CONSTRAINT v_pkey DO NOTHING;
CREATE TABLE child (v int REFERENCES v, w int REFERENCES v (a) ON DELETE CASCADE);
INSERT INTO child VALUES (1, 2);
INSERT INTO child VALUES (9, 2);
--> ERROR 23503: insert or update on table "child" violates foreign key constraint "child_v_fkey"
DELETE FROM v WHERE a = 1;
--> ERROR 23503: update or delete on table "v" violates foreign key constraint "child_v_fkey" on table "child"
DELETE FROM v WHERE a = 2;
SELECT * FROM child;
CREATE TABLE other (b bigint REFERENCES v (b));
--> ERROR 42830: there is no unique constraint matching given keys for referenced table "v"
CREATE TABLE other (b bigint REFERENCES v (a, b));
--> ERROR 42830: there is no unique constraint matching given keys for referenced table "v"
CREATE UNIQUE INDEX ui ON v (b) NULLS NOT DISTINCT WHERE a > 0;
SELECT indexdef FROM pg_indexes WHERE tablename = 'v' ORDER BY 1;
--> CREATE UNIQUE INDEX ui ON public.v USING btree (b) NULLS NOT DISTINCT WHERE (a > 0)
--> CREATE UNIQUE INDEX v_pkey ON public.v USING btree (a) INCLUDE (b)
INSERT INTO v VALUES (12, null);
INSERT INTO v VALUES (13, null);
--> ERROR 23505: duplicate key value violates unique constraint "ui"
INSERT INTO v VALUES (-1, null), (-2, null);
CREATE UNIQUE INDEX uj ON v (b) NULLS NOT DISTINCT;
--> ERROR 23505: could not create unique index "uj"
CREATE UNIQUE INDEX uj ON v (b) NULLS DISTINCT;
DROP INDEX uj;
DELETE FROM v WHERE a < 0;
CREATE UNIQUE INDEX uj ON v (b, a) NULLS NOT DISTINCT;
ALTER TABLE v ADD CONSTRAINT uj UNIQUE USING INDEX uj;
SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'v'::regclass ORDER BY 1;
--> uj|UNIQUE NULLS NOT DISTINCT (b, a)
--> v_pkey|PRIMARY KEY (a) INCLUDE (b)
CREATE TABLE e (a int, b int, c int, UNIQUE NULLS NOT DISTINCT (a, b));
INSERT INTO e VALUES (1, null, 1), (null, 1, 2), (null, null, 3), (null, 2, 4);
INSERT INTO e VALUES (1, null, 5);
--> ERROR 23505: duplicate key value violates unique constraint "e_a_b_key"
INSERT INTO e VALUES (null, null, 5);
--> ERROR 23505: duplicate key value violates unique constraint "e_a_b_key"
INSERT INTO e VALUES (null, 2, 5);
--> ERROR 23505: duplicate key value violates unique constraint "e_a_b_key"
MERGE INTO e USING (SELECT null::int AS a, 1 AS b) s ON e.a IS NOT DISTINCT FROM s.a AND e.b = s.b WHEN MATCHED THEN UPDATE SET b = null;
--> ERROR 23505: duplicate key value violates unique constraint "e_a_b_key"
SELECT * FROM e ORDER BY c;
--> 1|NULL|1
--> NULL|1|2
--> NULL|NULL|3
--> NULL|2|4
SELECT c FROM e WHERE a IS NULL AND b IS NULL;
--> 3
CREATE TABLE p (a int, b int) PARTITION BY RANGE (a);
ALTER TABLE p ADD UNIQUE NULLS NOT DISTINCT (a, b);
ALTER TABLE p ADD PRIMARY KEY (b) INCLUDE (a);
--> ERROR 0A000: unique constraint on partitioned table must include all partitioning columns
CREATE TABLE p1 PARTITION OF p FOR VALUES FROM (0) TO (10);
CREATE TABLE p2 (a int, b int, UNIQUE (a, b));
ALTER TABLE p ATTACH PARTITION p2 FOR VALUES FROM (10) TO (20);
CREATE TABLE p3 (a int, b int, UNIQUE NULLS NOT DISTINCT (a, b));
ALTER TABLE p ATTACH PARTITION p3 FOR VALUES FROM (20) TO (30);
CREATE INDEX ON p (a) INCLUDE (b);
SELECT tablename, indexdef FROM pg_indexes WHERE tablename IN ('p', 'p1', 'p2', 'p3') ORDER BY 1, 2;
--> p|CREATE INDEX p_a_b_idx ON ONLY public.p USING btree (a) INCLUDE (b)
--> p|CREATE UNIQUE INDEX p_a_b_key ON ONLY public.p USING btree (a, b) NULLS NOT DISTINCT
--> p1|CREATE INDEX p1_a_b_idx ON public.p1 USING btree (a) INCLUDE (b)
--> p1|CREATE UNIQUE INDEX p1_a_b_key ON public.p1 USING btree (a, b) NULLS NOT DISTINCT
--> p2|CREATE INDEX p2_a_b_idx ON public.p2 USING btree (a) INCLUDE (b)
--> p2|CREATE UNIQUE INDEX p2_a_b_key ON public.p2 USING btree (a, b)
--> p2|CREATE UNIQUE INDEX p2_a_b_key1 ON public.p2 USING btree (a, b) NULLS NOT DISTINCT
--> p3|CREATE INDEX p3_a_b_idx ON public.p3 USING btree (a) INCLUDE (b)
--> p3|CREATE UNIQUE INDEX p3_a_b_key ON public.p3 USING btree (a, b) NULLS NOT DISTINCT
INSERT INTO p VALUES (1, null), (1, null);
--> ERROR 23505: duplicate key value violates unique constraint "p1_a_b_key"
INSERT INTO p VALUES (11, null), (12, null), (11, null);
--> ERROR 23505: duplicate key value violates unique constraint "p2_a_b_key1"
CREATE TABLE k (id int, n int, UNIQUE NULLS NOT DISTINCT (id) DEFERRABLE INITIALLY DEFERRED);
BEGIN;
INSERT INTO k VALUES (null, 1), (null, 2);
COMMIT;
--> ERROR 23505: duplicate key value violates unique constraint "k_id_key"
BEGIN;
INSERT INTO k VALUES (null, 1), (null, 2);
DELETE FROM k WHERE n = 1;
COMMIT;
SELECT * FROM k;
--> NULL|2
CREATE TABLE words (a text, UNIQUE (a) INCLUDE (a));
SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'words'::regclass;
--> words_a_a1_key|UNIQUE (a) INCLUDE (a)

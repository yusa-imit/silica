CREATE EXTENSION btree_gist;
CREATE TABLE booking (id serial PRIMARY KEY, room int, during tsrange, cancelled boolean NOT NULL DEFAULT false, EXCLUDE USING gist (room WITH =, during WITH &&) WHERE (NOT cancelled));
INSERT INTO booking (room, during) VALUES (1, '[2024-03-01 10:00,2024-03-01 12:00)');
INSERT INTO booking (room, during) VALUES (1, '[2024-03-01 11:00,2024-03-01 13:00)');
--> ERROR 23P01: conflicting key value violates exclusion constraint "booking_room_during_excl"
INSERT INTO booking (room, during) VALUES (2, '[2024-03-01 11:00,2024-03-01 13:00)'), (1, '[2024-03-01 12:00,2024-03-01 13:00)');
INSERT INTO booking (room, during, cancelled) VALUES (1, '[2024-03-01 11:00,2024-03-01 13:00)', true);
UPDATE booking SET cancelled = false WHERE cancelled;
--> ERROR 23P01: conflicting key value violates exclusion constraint "booking_room_during_excl"
UPDATE booking SET room = 2 WHERE id = 1;
--> ERROR 23P01: conflicting key value violates exclusion constraint "booking_room_during_excl"
UPDATE booking SET during = tsrange(lower(during) - interval '1 hour', upper(during)) WHERE id = 1;
UPDATE booking SET during = NULL WHERE id = 1;
INSERT INTO booking (room, during) VALUES (1, '(,)');
--> ERROR 23P01: conflicting key value violates exclusion constraint "booking_room_during_excl"
INSERT INTO booking (room, during) VALUES (1, '(,)') ON CONFLICT DO NOTHING;
INSERT INTO booking (room, during) VALUES (1, '(,)') ON CONFLICT ON CONSTRAINT booking_room_during_excl DO NOTHING;
INSERT INTO booking (room, during) VALUES (1, '(,)') ON CONFLICT ON CONSTRAINT booking_room_during_excl DO UPDATE SET room = 3;
--> ERROR 42809: ON CONFLICT DO UPDATE not supported with exclusion constraints
INSERT INTO booking (room, during) VALUES (1, 'empty'), (1, 'empty'), (NULL, '(,)'), (NULL, '(,)');
SELECT id, room, during, cancelled FROM booking ORDER BY id;
--> 1|1|NULL|f
--> 3|2|["2024-03-01 11:00:00","2024-03-01 13:00:00")|f
--> 4|1|["2024-03-01 12:00:00","2024-03-01 13:00:00")|f
--> 5|1|["2024-03-01 11:00:00","2024-03-01 13:00:00")|t
--> 9|1|empty|f
--> 10|1|empty|f
--> 11|NULL|(,)|f
--> 12|NULL|(,)|f
SELECT indexrelid::regclass, indisunique, indisexclusion, indimmediate, pg_get_indexdef(indexrelid) FROM pg_index WHERE indrelid = 'booking'::regclass ORDER BY 1;
--> booking_pkey|t|f|t|CREATE UNIQUE INDEX booking_pkey ON public.booking USING btree (id)
--> booking_room_during_excl|f|t|t|CREATE INDEX booking_room_during_excl ON public.booking USING gist (room, during) WHERE (NOT cancelled)
DROP INDEX booking_room_during_excl;
--> ERROR 2BP01: cannot drop index booking_room_during_excl because constraint booking_room_during_excl on table booking requires it
CREATE TABLE cage (cage int, animal text, EXCLUDE USING gist (cage WITH =, animal WITH <>));
INSERT INTO cage VALUES (123, 'zebra'), (123, 'zebra');
INSERT INTO cage VALUES (123, 'lion');
--> ERROR 23P01: conflicting key value violates exclusion constraint "cage_cage_animal_excl"
INSERT INTO cage VALUES (124, 'lion');
CREATE TABLE k (a int, b text, EXCLUDE (a WITH =), CONSTRAINT lower_b EXCLUDE USING btree (lower(b) WITH =) WHERE (a > 0) DEFERRABLE INITIALLY DEFERRED, EXCLUDE USING hash (b WITH =));
INSERT INTO k VALUES (1, 'x');
INSERT INTO k VALUES (1, 'y');
--> ERROR 23P01: conflicting key value violates exclusion constraint "k_a_excl"
INSERT INTO k VALUES (2, 'x');
--> ERROR 23P01: conflicting key value violates exclusion constraint "k_b_excl"
BEGIN;
INSERT INTO k VALUES (3, 'X');
SELECT count(*) FROM k;
--> 2
COMMIT;
--> ERROR 23P01: conflicting key value violates exclusion constraint "lower_b"
BEGIN;
INSERT INTO k VALUES (3, 'X');
UPDATE k SET b = 'Z' WHERE a = 3;
COMMIT;
BEGIN;
INSERT INTO k VALUES (4, 'X');
SET CONSTRAINTS ALL IMMEDIATE;
--> ERROR 23P01: conflicting key value violates exclusion constraint "lower_b"
ROLLBACK;
SELECT * FROM k ORDER BY a;
--> 1|x
--> 3|Z
SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'k'::regclass ORDER BY 1;
--> k_a_excl|EXCLUDE USING btree (a WITH =)
--> k_b_excl|EXCLUDE USING hash (b WITH =)
--> lower_b|EXCLUDE USING btree (lower(b) WITH =) WHERE ((a > 0)) DEFERRABLE INITIALLY DEFERRED
INSERT INTO k VALUES (5, 'q') ON CONFLICT DO NOTHING;
--> ERROR 55000: ON CONFLICT does not support deferrable unique constraints/exclusion constraints as arbiters
CREATE TABLE bad (a int, r int4range, EXCLUDE USING gist (r WITH <<));
--> ERROR 42809: operator <<(anyrange,anyrange) is not commutative
CREATE TABLE bad (a int, r int4range, EXCLUDE USING gist (r WITH @>));
--> ERROR 42809: operator @>(anyrange,anyrange) is not commutative
CREATE TABLE bad (a int, r int4range, EXCLUDE USING gist (a WITH &&));
--> ERROR 42883: operator does not exist: integer && integer
CREATE TABLE bad (a int, r int4range, EXCLUDE USING gist (r WITH <>));
--> ERROR 42809: operator <>(anyrange,anyrange) is not a member of operator family "range_ops"
CREATE TABLE bad (a int, r int4range, EXCLUDE USING btree (a WITH <>));
--> ERROR 42809: operator <>(integer,integer) is not a member of operator family "integer_ops"
CREATE TABLE bad (a int, r int4range, EXCLUDE USING btree (a WITH <));
--> ERROR 42809: operator <(integer,integer) is not commutative
CREATE TABLE bad (a int, r int4range, EXCLUDE USING gin (r WITH &&));
--> ERROR 0A000: access method "gin" does not support exclusion constraints
CREATE TABLE bad (a int, r int4range, EXCLUDE USING gist (c WITH &&));
--> ERROR 42703: column "c" named in key does not exist
CREATE TABLE bad (a int, r int4range, EXCLUDE USING gist (r WITH &&) NOT VALID);
--> ERROR 0A000: EXCLUDE constraints cannot be marked NOT VALID
CREATE TABLE bad (a int, r int4range, EXCLUDE USING foo (r WITH &&));
--> ERROR 42704: access method "foo" does not exist
CREATE TABLE t (id int PRIMARY KEY, a int, r int4range, d daterange);
INSERT INTO t VALUES (1, 1, '[1,5)', '[2024-01-01,2024-01-05)'), (2, 1, '[5,8)', '[2024-01-05,2024-01-07)'), (3, 2, '[4,9)', NULL);
ALTER TABLE t ADD EXCLUDE USING gist (r WITH &&);
--> ERROR 23P01: could not create exclusion constraint "t_r_excl"
ALTER TABLE t ADD CONSTRAINT no_overlap EXCLUDE USING gist (a WITH =, r WITH &&);
ALTER TABLE t ADD CONSTRAINT no_overlap EXCLUDE USING gist (d WITH &&);
--> ERROR 42P07: relation "no_overlap" already exists
ALTER TABLE t ADD EXCLUDE USING gist (d WITH &&), ADD EXCLUDE USING gist (d WITH &&);
ALTER TABLE t ADD EXCLUDE USING gist (d WITH -|-);
--> ERROR 23P01: could not create exclusion constraint "t_d_excl2"
SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 't'::regclass ORDER BY 1;
--> no_overlap|EXCLUDE USING gist (a WITH =, r WITH &&)
--> t_d_excl|EXCLUDE USING gist (d WITH &&)
--> t_d_excl1|EXCLUDE USING gist (d WITH &&)
--> t_pkey|PRIMARY KEY (id)
INSERT INTO t VALUES (4, 1, '[7,8]', NULL);
--> ERROR 23P01: conflicting key value violates exclusion constraint "no_overlap"
INSERT INTO t VALUES (4, 1, '[8,8]', '[2024-01-06,2024-01-07]');
--> ERROR 23P01: conflicting key value violates exclusion constraint "t_d_excl"
ALTER TABLE t RENAME CONSTRAINT no_overlap TO alone;
ALTER TABLE t RENAME COLUMN r TO span;
INSERT INTO t VALUES (4, 1, '[7,8]', NULL);
--> ERROR 23P01: conflicting key value violates exclusion constraint "alone"
SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 't'::regclass ORDER BY 1;
--> alone|EXCLUDE USING gist (a WITH =, span WITH &&)
--> t_d_excl|EXCLUDE USING gist (d WITH &&)
--> t_d_excl1|EXCLUDE USING gist (d WITH &&)
--> t_pkey|PRIMARY KEY (id)
ALTER INDEX alone RENAME TO alone2;
ALTER TABLE t ALTER COLUMN a TYPE bigint;
INSERT INTO t VALUES (4, 1, '[7,8]', NULL);
--> ERROR 23P01: conflicting key value violates exclusion constraint "alone2"
ALTER TABLE t ALTER COLUMN span TYPE int8range USING int8range(lower(span), upper(span));
INSERT INTO t VALUES (4, 1, '[7,8]', NULL);
--> ERROR 23P01: conflicting key value violates exclusion constraint "alone2"
CREATE TABLE u (LIKE t INCLUDING ALL);
SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'u'::regclass ORDER BY 1;
--> u_a_span_excl|EXCLUDE USING gist (a WITH =, span WITH &&)
--> u_d_excl|EXCLUDE USING gist (d WITH &&)
--> u_d_excl1|EXCLUDE USING gist (d WITH &&)
--> u_pkey|PRIMARY KEY (id)
CREATE TABLE v (LIKE t INCLUDING CONSTRAINTS);
SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'v'::regclass ORDER BY 1;
INSERT INTO u SELECT * FROM t;
INSERT INTO u VALUES (4, 1, '[7,8]', NULL);
--> ERROR 23P01: conflicting key value violates exclusion constraint "u_a_span_excl"
ALTER TABLE t DROP COLUMN d;
SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 't'::regclass ORDER BY 1;
--> alone2|EXCLUDE USING gist (a WITH =, span WITH &&)
--> t_pkey|PRIMARY KEY (id)
ALTER TABLE t DROP CONSTRAINT alone2;
INSERT INTO t VALUES (4, 1, '[7,8]');
SELECT indexname FROM pg_indexes WHERE tablename = 't' ORDER BY 1;
--> t_pkey
ALTER TABLE t DROP CONSTRAINT nothing;
--> ERROR 42704: constraint "nothing" of relation "t" does not exist
ALTER TABLE u VALIDATE CONSTRAINT alone2;
--> ERROR 42704: constraint "alone2" of relation "u" does not exist
CREATE TABLE w (r int4range, CONSTRAINT w_pkey EXCLUDE USING gist (r WITH &&), id int PRIMARY KEY);
--> ERROR 42P07: relation "w_pkey" already exists
SELECT constraint_name, constraint_type FROM information_schema.table_constraints WHERE table_name = 'u' AND constraint_name NOT LIKE '%not_null' ORDER BY 1;
--> u_pkey|PRIMARY KEY
CREATE TABLE m (r int4multirange, EXCLUDE USING gist (r WITH &&));
INSERT INTO m VALUES ('{[1,3),[7,9)}'), ('{[3,7)}');
INSERT INTO m VALUES ('{[20,30),[8,9)}');
--> ERROR 23P01: conflicting key value violates exclusion constraint "m_r_excl"
REINDEX TABLE m;
INSERT INTO m VALUES ('{[20,30),[8,9)}');
--> ERROR 23P01: conflicting key value violates exclusion constraint "m_r_excl"
UPDATE m SET r = r + '{[100,101)}';
--> ERROR 23P01: conflicting key value violates exclusion constraint "m_r_excl"
SELECT * FROM m ORDER BY r;
--> {[1,3),[7,9)}
--> {[3,7)}
MERGE INTO m USING (VALUES ('{[1,2)}'::int4multirange)) s (r) ON false WHEN NOT MATCHED THEN INSERT VALUES (s.r);
--> ERROR 23P01: conflicting key value violates exclusion constraint "m_r_excl"
DO $$ BEGIN INSERT INTO m VALUES ('{[1,2)}'); EXCEPTION WHEN exclusion_violation THEN RAISE NOTICE '% / %', SQLSTATE, SQLERRM; END $$;
--> NOTICE: 23P01 / conflicting key value violates exclusion constraint "m_r_excl"
CREATE TABLE mixed (a int4range, b int4range, c int, EXCLUDE USING gist (a WITH =, c WITH <>, b WITH &&));
INSERT INTO mixed VALUES ('[1,3)', '[5,9)', 1), ('[1,3)', '[6,7)', 1), ('[1,2)', '[6,7)', 2);
INSERT INTO mixed VALUES ('[1,3)', '[8,10)', 2);
--> ERROR 23P01: conflicting key value violates exclusion constraint "mixed_a_c_b_excl"
INSERT INTO mixed VALUES ('[1,3)', '[9,10)', 2), ('empty', '[5,9)', 1);
INSERT INTO mixed VALUES ('empty', '[5,9)', 2);
--> ERROR 23P01: conflicting key value violates exclusion constraint "mixed_a_c_b_excl"
SELECT c FROM mixed WHERE a = '[1,3)' AND b && '[6,7)' ORDER BY c;
--> 1
--> 1
SELECT c FROM mixed WHERE a = '[1,3)' AND b && '[6,7)' AND c = 1;
--> 1
--> 1
SELECT constraint_name, constraint_type FROM information_schema.table_constraints WHERE table_name = 'mixed';

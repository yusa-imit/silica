CREATE TABLE t (id INT PRIMARY KEY, pos INT UNIQUE DEFERRABLE INITIALLY IMMEDIATE, name TEXT);
INSERT INTO t VALUES (1, 1, 'a'), (2, 2, 'b'), (3, 3, 'c'), (4, NULL, 'd'), (5, NULL, 'e');
UPDATE t SET pos = pos + 1;
SELECT * FROM t ORDER BY id;
--> 1|2|a
--> 2|3|b
--> 3|4|c
--> 4|NULL|d
--> 5|NULL|e
UPDATE t SET pos = 3 WHERE id = 1;
--> ERROR 23505: duplicate key value violates unique constraint "t_pos_key"
INSERT INTO t VALUES (6, 3, 'f');
--> ERROR 23505: duplicate key value violates unique constraint "t_pos_key"
INSERT INTO t VALUES (6, 6, 'f'), (7, 6, 'g');
--> ERROR 23505: duplicate key value violates unique constraint "t_pos_key"
SELECT count(*) FROM t;
--> 5
BEGIN;
UPDATE t SET pos = 3 WHERE id = 1;
--> ERROR 23505: duplicate key value violates unique constraint "t_pos_key"
ROLLBACK;
BEGIN;
SET CONSTRAINTS t_pos_key DEFERRED;
UPDATE t SET pos = 3 WHERE id = 1;
UPDATE t SET pos = 2 WHERE id = 2;
COMMIT;
SELECT * FROM t ORDER BY id;
--> 1|3|a
--> 2|2|b
--> 3|4|c
--> 4|NULL|d
--> 5|NULL|e
BEGIN;
SET CONSTRAINTS ALL DEFERRED;
UPDATE t SET pos = 4 WHERE id = 1;
SELECT * FROM t WHERE pos = 4 ORDER BY id;
--> 1|4|a
--> 3|4|c
COMMIT;
--> ERROR 23505: duplicate key value violates unique constraint "t_pos_key"
SELECT * FROM t ORDER BY id;
--> 1|3|a
--> 2|2|b
--> 3|4|c
--> 4|NULL|d
--> 5|NULL|e
BEGIN;
SET CONSTRAINTS ALL DEFERRED;
UPDATE t SET pos = 4 WHERE id = 1;
SET CONSTRAINTS ALL IMMEDIATE;
--> ERROR 23505: duplicate key value violates unique constraint "t_pos_key"
ROLLBACK;
BEGIN;
SET CONSTRAINTS ALL DEFERRED;
INSERT INTO t VALUES (8, 4, 'x');
DELETE FROM t WHERE id = 8;
COMMIT;
BEGIN;
SET CONSTRAINTS ALL DEFERRED;
SAVEPOINT s;
INSERT INTO t VALUES (8, 4, 'x');
ROLLBACK TO s;
COMMIT;
SELECT count(*) FROM t;
--> 5
INSERT INTO t VALUES (9, 4, 'x') ON CONFLICT (pos) DO NOTHING;
--> ERROR 55000: ON CONFLICT does not support deferrable unique constraints/exclusion constraints as arbiters
INSERT INTO t VALUES (9, 4, 'x') ON CONFLICT ON CONSTRAINT t_pos_key DO NOTHING;
--> ERROR 55000: ON CONFLICT does not support deferrable unique constraints/exclusion constraints as arbiters
INSERT INTO t VALUES (9, 4, 'x') ON CONFLICT DO NOTHING;
--> ERROR 55000: ON CONFLICT does not support deferrable unique constraints/exclusion constraints as arbiters
INSERT INTO t VALUES (1, 4, 'x') ON CONFLICT (id) DO NOTHING;
INSERT INTO t VALUES (9, 4, 'x') ON CONFLICT (id) DO NOTHING;
--> ERROR 23505: duplicate key value violates unique constraint "t_pos_key"
CREATE TABLE c (pos INT REFERENCES t (pos));
--> ERROR 55000: cannot use a deferrable unique constraint for referenced table "t"
CREATE TABLE d (a INT, b INT, CONSTRAINT pair UNIQUE (a, b) DEFERRABLE INITIALLY DEFERRED);
INSERT INTO d VALUES (1, 1), (1, 1);
--> ERROR 23505: duplicate key value violates unique constraint "pair"
BEGIN;
INSERT INTO d VALUES (1, 1), (1, 1);
SELECT count(*) FROM d;
--> 2
UPDATE d SET b = 2 WHERE a = 1;
COMMIT;
--> ERROR 23505: duplicate key value violates unique constraint "pair"
CREATE TABLE e (id INT PRIMARY KEY DEFERRABLE, x INT);
INSERT INTO e VALUES (1, 1), (2, 2), (3, 3);
UPDATE e SET id = 4 - id;
SELECT * FROM e ORDER BY id;
--> 1|3
--> 2|2
--> 3|1
CREATE TABLE f (id INT REFERENCES e);
--> ERROR 55000: cannot use a deferrable primary key for referenced table "e"
ALTER TABLE e ADD CONSTRAINT e_x UNIQUE (x) NOT DEFERRABLE INITIALLY DEFERRED;
--> ERROR 42601: constraint declared INITIALLY DEFERRED must be DEFERRABLE
ALTER TABLE e ADD CONSTRAINT e_x UNIQUE (x) DEFERRABLE INITIALLY DEFERRED;
ALTER TABLE e ADD CONSTRAINT e_x2 UNIQUE (x) INITIALLY DEFERRED;
SELECT conname, pg_get_constraintdef(oid), condeferrable, condeferred FROM pg_constraint WHERE conrelid = 'e'::regclass ORDER BY 1;
--> e_pkey|PRIMARY KEY (id) DEFERRABLE|t|f
--> e_x|UNIQUE (x) DEFERRABLE INITIALLY DEFERRED|t|t
--> e_x2|UNIQUE (x) DEFERRABLE INITIALLY DEFERRED|t|t
SELECT indexrelid::regclass, indisunique, indimmediate FROM pg_index WHERE indrelid = 'e'::regclass ORDER BY 1;
--> e_pkey|t|f
--> e_x|t|f
--> e_x2|t|f
SELECT constraint_name, is_deferrable, initially_deferred FROM information_schema.table_constraints WHERE table_name = 'e' AND constraint_type <> 'CHECK' ORDER BY 1;
--> e_pkey|YES|NO
--> e_x|YES|YES
--> e_x2|YES|YES
ALTER TABLE e ALTER CONSTRAINT e_x NOT DEFERRABLE;
--> ERROR 42809: constraint "e_x" of relation "e" is not a foreign key constraint
CREATE UNIQUE INDEX e_i ON e (x, id);
ALTER TABLE e ADD CONSTRAINT e_i UNIQUE USING INDEX e_i DEFERRABLE;
ALTER TABLE e ADD CHECK (x > 0) DEFERRABLE;
--> ERROR 0A000: CHECK constraints cannot be marked DEFERRABLE
MERGE INTO e USING (VALUES (1, 2), (9, 2)) v(id, x) ON e.id = v.id WHEN MATCHED THEN UPDATE SET x = v.x + 1 WHEN NOT MATCHED THEN INSERT VALUES (v.id, v.x);
--> ERROR 23505: duplicate key value violates unique constraint "e_x"
SELECT * FROM e ORDER BY id, x;
--> 1|3
--> 2|2
--> 3|1
CREATE TABLE q (id INT PRIMARY KEY, list INT, pos INT, CONSTRAINT q_pos UNIQUE (list, pos) DEFERRABLE);
INSERT INTO q VALUES (1, 1, 1), (2, 1, 2), (3, 1, 3), (4, 2, 1);
UPDATE q SET pos = CASE id WHEN 1 THEN 3 WHEN 3 THEN 1 ELSE pos END WHERE list = 1;
SELECT * FROM q ORDER BY list, pos;
--> 3|1|1
--> 2|1|2
--> 1|1|3
--> 4|2|1
UPDATE q SET pos = 1 WHERE id = 2;
--> ERROR 23505: duplicate key value violates unique constraint "q_pos"
SELECT * FROM q ORDER BY list, pos;
--> 3|1|1
--> 2|1|2
--> 1|1|3
--> 4|2|1
INSERT INTO q SELECT id + 10, list, pos FROM q;
--> ERROR 23505: duplicate key value violates unique constraint "q_pos"
DELETE FROM q WHERE id > 10;
MERGE INTO q USING (VALUES (1, 1), (3, 3)) v(id, pos) ON q.id = v.id WHEN MATCHED THEN UPDATE SET pos = v.pos;
SELECT * FROM q ORDER BY list, pos;
--> 1|1|1
--> 2|1|2
--> 3|1|3
--> 4|2|1
MERGE INTO q USING (VALUES (1, 2)) v(id, pos) ON q.id = v.id WHEN MATCHED THEN UPDATE SET pos = v.pos;
--> ERROR 23505: duplicate key value violates unique constraint "q_pos"
WITH moved AS (UPDATE q SET pos = 9 WHERE id = 1 RETURNING list) INSERT INTO q SELECT 20, list, 9 FROM moved;
--> ERROR 23505: duplicate key value violates unique constraint "q_pos"
WITH moved AS (UPDATE q SET pos = 9 WHERE id = 1 RETURNING list) INSERT INTO q SELECT 20, list, 1 FROM moved;
SELECT * FROM q ORDER BY list, pos;
--> 20|1|1
--> 2|1|2
--> 3|1|3
--> 1|1|9
--> 4|2|1
CREATE FUNCTION swap() RETURNS void LANGUAGE plpgsql AS 'BEGIN UPDATE q SET pos = 2 WHERE id = 3; UPDATE q SET pos = 3 WHERE id = 2; END';
SELECT swap();
--> ERROR 23505: duplicate key value violates unique constraint "q_pos"
BEGIN;
SET CONSTRAINTS q_pos DEFERRED;
SELECT swap() IS NULL;
--> f
COMMIT;
SELECT * FROM q ORDER BY list, pos;
--> 20|1|1
--> 3|1|2
--> 2|1|3
--> 1|1|9
--> 4|2|1
BEGIN;
SET CONSTRAINTS q_pos DEFERRED;
UPDATE q SET pos = 9 WHERE id = 2;
ALTER TABLE q ADD COLUMN note TEXT;
--> ERROR 55006: cannot ALTER TABLE "q" because it has pending trigger events
ROLLBACK;
BEGIN;
SET CONSTRAINTS q_pos DEFERRED;
UPDATE q SET pos = 9 WHERE id = 2;
SET CONSTRAINTS q_pos IMMEDIATE;
--> ERROR 23505: duplicate key value violates unique constraint "q_pos"
ROLLBACK;
BEGIN;
SET CONSTRAINTS q_pos DEFERRED;
SAVEPOINT s;
UPDATE q SET pos = 9 WHERE id = 2;
ROLLBACK TO s;
SET CONSTRAINTS q_pos IMMEDIATE;
COMMIT;
BEGIN;
SET CONSTRAINTS q_pos DEFERRED;
UPDATE q SET pos = 9 WHERE id = 2;
TRUNCATE q;
--> ERROR 55006: cannot TRUNCATE "q" because it has pending trigger events
ROLLBACK;
INSERT INTO q VALUES (1, 1, NULL), (2, 1, NULL), (3, NULL, 1), (4, NULL, 1);
--> ERROR 23505: duplicate key value violates unique constraint "q_pkey"
SELECT count(*) FROM q;
--> 5
CREATE TABLE r (x INT);
INSERT INTO r VALUES (1), (1);
ALTER TABLE r ADD UNIQUE (x) DEFERRABLE INITIALLY DEFERRED;
--> ERROR 23505: could not create unique index "r_x_key"
BEGIN;
DELETE FROM r;
ALTER TABLE r ADD UNIQUE (x) DEFERRABLE INITIALLY DEFERRED;
INSERT INTO r VALUES (1), (1);
SELECT * FROM r;
--> 1
--> 1
SELECT count(*) FROM r WHERE x = 1;
--> 2
COMMIT;
--> ERROR 23505: duplicate key value violates unique constraint "r_x_key"
SELECT count(*) FROM r;
--> 2
CREATE TABLE s (id INT PRIMARY KEY, b INT UNIQUE REFERENCES s (id) DEFERRABLE INITIALLY DEFERRED);
SELECT conname, contype, condeferrable, condeferred FROM pg_constraint WHERE conrelid = 's'::regclass ORDER BY 1;
--> s_b_fkey|f|t|t
--> s_b_key|u|f|f
--> s_pkey|p|f|f
CREATE TABLE u (id INT PRIMARY KEY, x INT UNIQUE DEFERRABLE, UNIQUE (x), UNIQUE (x) DEFERRABLE);
SELECT conname, condeferrable FROM pg_constraint WHERE conrelid = 'u'::regclass ORDER BY 1;
--> u_pkey|f
--> u_x_key|t
--> u_x_key1|f
CREATE TABLE w (LIKE u INCLUDING ALL);
SELECT conname, condeferrable FROM pg_constraint WHERE conrelid = 'w'::regclass ORDER BY 1;
--> w_pkey|f
--> w_x_key|t
--> w_x_key1|f
CREATE TABLE p (id INT PRIMARY KEY);
CREATE TABLE k (id INT UNIQUE DEFERRABLE REFERENCES p ON UPDATE CASCADE);
INSERT INTO p VALUES (1), (2), (3);
INSERT INTO k VALUES (1), (2);
UPDATE p SET id = id + 10;
SELECT * FROM k ORDER BY id;
--> 11
--> 12
INSERT INTO k VALUES (11), (99);
--> ERROR 23505: duplicate key value violates unique constraint "k_id_key"
INSERT INTO k VALUES (99), (11);
--> ERROR 23503: insert or update on table "k" violates foreign key constraint "k_id_fkey"
CREATE TABLE l (id INT PRIMARY KEY DEFERRABLE INITIALLY DEFERRED);
SELECT indexrelid::regclass, indimmediate FROM pg_index WHERE indrelid = 'l'::regclass;
--> l_pkey|f
SELECT pg_get_indexdef('l_pkey'::regclass);
--> CREATE UNIQUE INDEX l_pkey ON public.l USING btree (id)
BEGIN;
INSERT INTO l VALUES (1), (1);
COMMIT;
--> ERROR 23505: duplicate key value violates unique constraint "l_pkey"
BEGIN;
INSERT INTO l VALUES (1), (1);
UPDATE l SET id = 2;
COMMIT;
--> ERROR 23505: duplicate key value violates unique constraint "l_pkey"
INSERT INTO l VALUES (1);
BEGIN;
SET CONSTRAINTS nix DEFERRED;
--> ERROR 42704: constraint "nix" does not exist
ROLLBACK;
BEGIN;
SET CONSTRAINTS q_pkey DEFERRED;
--> ERROR 42809: constraint "q_pkey" is not deferrable
ROLLBACK;
ALTER TABLE l ALTER CONSTRAINT l_pkey DEFERRABLE;
--> ERROR 42809: constraint "l_pkey" of relation "l" is not a foreign key constraint

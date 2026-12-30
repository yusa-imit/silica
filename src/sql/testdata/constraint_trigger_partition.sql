CREATE TABLE p (id int) PARTITION BY RANGE (id);
CREATE TABLE p1 PARTITION OF p FOR VALUES FROM (0) TO (10);
CREATE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE '% % % % old=% new=%', TG_NAME, TG_TABLE_NAME, TG_LEVEL, TG_OP, OLD, NEW; RETURN NULL; END $$;
CREATE CONSTRAINT TRIGGER pa AFTER INSERT ON p DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION f();
SELECT conrelid::regclass, contypid, conindid, conparentid <> 0 AS has_parent, confrelid, confupdtype, confdeltype, confmatchtype, conislocal, coninhcount, connoinherit, conkey, confkey, conbin FROM pg_constraint WHERE contype = 't' ORDER BY conrelid::regclass::text;
--> p|0|0|f|0| | | |t|0|t|NULL|NULL|NULL
--> p1|0|0|f|0| | | |t|0|t|NULL|NULL|NULL
SELECT count(*) FROM pg_constraint c JOIN pg_trigger t ON t.tgconstraint = c.oid AND t.tgrelid = c.conrelid WHERE contype = 't';
--> 2
BEGIN;
INSERT INTO p VALUES (1);
ALTER TABLE p ADD COLUMN v text;
--> ERROR 55006: cannot ALTER TABLE "p1" because it has pending trigger events
ROLLBACK;
BEGIN;
INSERT INTO p VALUES (1);
ALTER TABLE p1 ALTER COLUMN id SET DEFAULT 4;
--> ERROR 55006: cannot ALTER TABLE "p1" because it has pending trigger events
ROLLBACK;
BEGIN;
INSERT INTO p VALUES (1);
TRUNCATE p;
--> ERROR 55006: cannot TRUNCATE "p1" because it has pending trigger events
ROLLBACK;
BEGIN;
INSERT INTO p VALUES (1);
DROP TABLE p;
--> ERROR 55006: cannot DROP TABLE "p1" because it has pending trigger events
ROLLBACK;
BEGIN;
INSERT INTO p VALUES (1);
DROP TABLE p1;
--> ERROR 55006: cannot DROP TABLE "p1" because it has pending trigger events
ROLLBACK;
BEGIN;
INSERT INTO p VALUES (1);
DROP TRIGGER pa ON p;
COMMIT;
BEGIN;
INSERT INTO p VALUES (1);
ALTER TRIGGER pa ON p RENAME TO pb;
--> ERROR 42704: trigger "pa" for table "p" does not exist
COMMIT;
BEGIN;
INSERT INTO p VALUES (2);
INSERT INTO p1 VALUES (3);
SET CONSTRAINTS pb IMMEDIATE;
--> ERROR 42704: constraint "pb" does not exist
COMMIT;
BEGIN;
INSERT INTO p VALUES (2);
SET CONSTRAINTS pa IMMEDIATE;
--> ERROR 42704: constraint "pa" does not exist
COMMIT;
CREATE TABLE q (id int UNIQUE DEFERRABLE INITIALLY DEFERRED);
CREATE CONSTRAINT TRIGGER zz AFTER INSERT ON q DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION f();
CREATE CONSTRAINT TRIGGER aa AFTER INSERT ON q DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION f();
INSERT INTO q VALUES (1), (2);
--> NOTICE: aa q ROW INSERT old=<NULL> new=(1)
--> NOTICE: zz q ROW INSERT old=<NULL> new=(1)
--> NOTICE: aa q ROW INSERT old=<NULL> new=(2)
--> NOTICE: zz q ROW INSERT old=<NULL> new=(2)
BEGIN;
INSERT INTO q VALUES (1);
COMMIT;
--> ERROR 23505: duplicate key value violates unique constraint "q_id_key"
SELECT count(*) FROM q;
--> 2
CREATE FUNCTION deny() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'no % for %', TG_OP, OLD.id USING HINT = 'Try later.', DETAIL = 'It is late.'; END $$;
CREATE CONSTRAINT TRIGGER d AFTER DELETE OR UPDATE ON q DEFERRABLE INITIALLY DEFERRED FOR EACH ROW WHEN (OLD.id < 5) EXECUTE FUNCTION deny();
BEGIN;
DELETE FROM q WHERE id = 1;
SELECT count(*) FROM q;
--> 1
COMMIT;
--> ERROR P0001: no DELETE for 1
SELECT count(*) FROM q;
--> 2
BEGIN;
DELETE FROM q WHERE id = 1;
DROP FUNCTION deny() CASCADE;
--> NOTICE: drop cascades to trigger d on table q
COMMIT;
SELECT count(*) FROM q;
--> 1
WITH a AS (INSERT INTO q VALUES (10), (11) RETURNING id), b AS (DELETE FROM q WHERE id = 2 RETURNING id) SELECT * FROM a UNION ALL SELECT * FROM b ORDER BY 1;
--> NOTICE: aa q ROW INSERT old=<NULL> new=(10)
--> NOTICE: zz q ROW INSERT old=<NULL> new=(10)
--> NOTICE: aa q ROW INSERT old=<NULL> new=(11)
--> NOTICE: zz q ROW INSERT old=<NULL> new=(11)
--> 2
--> 10
--> 11
DROP TABLE q, p;
CREATE TABLE a (id int PRIMARY KEY);
CREATE TABLE b (id int REFERENCES a ON DELETE CASCADE);
CREATE CONSTRAINT TRIGGER bt AFTER DELETE ON b DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION f();
INSERT INTO a VALUES (1), (2);
INSERT INTO b VALUES (1), (1), (2);
BEGIN;
DELETE FROM a WHERE id = 1;
SELECT count(*) FROM b;
--> 1
COMMIT;
--> NOTICE: bt b ROW DELETE old=(1) new=<NULL>
--> NOTICE: bt b ROW DELETE old=(1) new=<NULL>
DO $$ BEGIN DELETE FROM a; RAISE NOTICE 'in the block'; COMMIT; RAISE NOTICE 'after the commit'; END $$;
--> NOTICE: in the block
--> NOTICE: bt b ROW DELETE old=(2) new=<NULL>
--> NOTICE: after the commit

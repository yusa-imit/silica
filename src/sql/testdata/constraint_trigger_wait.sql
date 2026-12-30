CREATE TABLE t (id int PRIMARY KEY, v text);
CREATE TABLE other (id int);
CREATE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE '% % % % old=% new=%', TG_NAME, TG_WHEN, TG_LEVEL, TG_OP, OLD, NEW; RETURN NULL; END $$;
CREATE CONSTRAINT TRIGGER late AFTER INSERT OR UPDATE ON t FROM other DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION f('x');
BEGIN;
SET CONSTRAINTS late IMMEDIATE;
ROLLBACK;
BEGIN;
SET CONSTRAINTS late IMMEDIATE;
ROLLBACK;
ALTER TABLE other RENAME TO another;
SELECT tgconstrrelid::regclass FROM pg_trigger WHERE tgname = 'late';
--> another
BEGIN;
INSERT INTO t VALUES (1, 'a');
DROP TRIGGER late ON t;
ROLLBACK;
BEGIN;
INSERT INTO t VALUES (1, 'a');
ROLLBACK;
BEGIN;
INSERT INTO t VALUES (1, 'a');
ALTER TABLE t DISABLE TRIGGER late;
--> ERROR 55006: cannot ALTER TABLE "t" because it has pending trigger events
ROLLBACK;
BEGIN;
INSERT INTO t VALUES (1, 'a');
DROP TABLE t;
--> ERROR 55006: cannot DROP TABLE "t" because it has pending trigger events
ROLLBACK;
BEGIN;
INSERT INTO t VALUES (1, 'a');
DROP TABLE another;
ROLLBACK;
BEGIN;
INSERT INTO t VALUES (1, 'a');
TRUNCATE t;
--> ERROR 55006: cannot TRUNCATE "t" because it has pending trigger events
ROLLBACK;
BEGIN;
INSERT INTO t VALUES (1, 'a');
DROP FUNCTION f() CASCADE;
--> NOTICE: drop cascades to trigger late on table t
ROLLBACK;
BEGIN;
INSERT INTO t VALUES (1, 'a');
ROLLBACK;
BEGIN;
INSERT INTO t VALUES (1, 'a');
CREATE OR REPLACE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE 'new body %', NEW; RETURN NULL; END $$;
COMMIT;
--> NOTICE: new body (1,a)
BEGIN;
INSERT INTO t VALUES (2, 'b');
SAVEPOINT s;
SET CONSTRAINTS ALL IMMEDIATE;
--> NOTICE: new body (2,b)
ROLLBACK TO s;
SELECT 'again';
--> again
COMMIT;
--> NOTICE: new body (2,b)
CREATE OR REPLACE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE 'row % depth % count %', NEW, pg_trigger_depth(), (SELECT count(*) FROM t); IF NEW.id < 13 THEN INSERT INTO t VALUES (NEW.id + 1, 'next'); END IF; RETURN NULL; END $$;
INSERT INTO t VALUES (10, 'b'), (20, 'c');
--> NOTICE: row (10,b) depth 1 count 4
--> NOTICE: row (20,c) depth 1 count 5
--> NOTICE: row (11,next) depth 1 count 5
--> NOTICE: row (12,next) depth 1 count 6
--> NOTICE: row (13,next) depth 1 count 7
BEGIN;
DELETE FROM t;
INSERT INTO t VALUES (10, 'b'), (20, 'c');
SELECT count(*) FROM t;
--> 2
SET CONSTRAINTS ALL IMMEDIATE;
--> NOTICE: row (10,b) depth 1 count 2
--> NOTICE: row (11,next) depth 2 count 3
--> NOTICE: row (12,next) depth 3 count 4
--> NOTICE: row (13,next) depth 4 count 5
--> NOTICE: row (20,c) depth 1 count 5
SELECT count(*) FROM t;
--> 5
COMMIT;
CREATE OR REPLACE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN IF NEW.v = 'bad' THEN RAISE EXCEPTION 'row % is bad', NEW.id USING ERRCODE = '23514'; END IF; RETURN NULL; END $$;
INSERT INTO t VALUES (30, 'bad');
--> ERROR 23514: row 30 is bad
BEGIN;
INSERT INTO t VALUES (30, 'bad');
SELECT count(*) FROM t WHERE id = 30;
--> 1
COMMIT;
--> ERROR 23514: row 30 is bad
SELECT count(*) FROM t WHERE id = 30;
--> 0
BEGIN;
INSERT INTO t VALUES (30, 'bad');
UPDATE t SET v = 'good' WHERE id = 30;
COMMIT;
--> ERROR 23514: row 30 is bad
BEGIN;
INSERT INTO t VALUES (30, 'bad');
SAVEPOINT s;
SET CONSTRAINTS late IMMEDIATE;
--> ERROR 23514: row 30 is bad
ROLLBACK TO s;
DELETE FROM t WHERE id = 30;
COMMIT;
--> ERROR 23514: row 30 is bad
DO $$ BEGIN INSERT INTO t VALUES (31, 'good'); BEGIN INSERT INTO t VALUES (32, 'bad'); SET CONSTRAINTS ALL IMMEDIATE; EXCEPTION WHEN check_violation THEN RAISE NOTICE 'caught %', SQLERRM; END; END $$;
--> NOTICE: caught row 32 is bad
SELECT id FROM t WHERE id >= 30;
--> 31
TRUNCATE t;
CREATE OR REPLACE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN IF (SELECT sum(id) FROM t) <> 0 THEN RAISE EXCEPTION 'the sum is %', (SELECT sum(id) FROM t); END IF; RETURN NULL; END $$;
BEGIN;
INSERT INTO t VALUES (5, 'five');
INSERT INTO t VALUES (-5, 'minus five');
COMMIT;
BEGIN;
INSERT INTO t VALUES (6, 'six');
INSERT INTO t VALUES (-7, 'minus seven');
COMMIT;
--> ERROR P0001: the sum is -1
SELECT * FROM t ORDER BY id;
--> -5|minus five
--> 5|five
DROP FUNCTION f();
--> ERROR 2BP01: cannot drop function f() because other objects depend on it
DROP TABLE another;
SELECT count(*) FROM pg_trigger WHERE NOT tgisinternal;
--> 0
SELECT count(*) FROM pg_constraint WHERE contype = 't';
--> 0

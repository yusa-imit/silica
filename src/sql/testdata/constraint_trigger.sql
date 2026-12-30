CREATE TABLE t (id int PRIMARY KEY, v text);
CREATE TABLE other (id int);
CREATE SCHEMA s;
CREATE TABLE s.far (id int);
CREATE VIEW tv AS SELECT * FROM t;
CREATE TABLE p (id int) PARTITION BY RANGE (id);
CREATE TABLE p1 PARTITION OF p FOR VALUES FROM (0) TO (10);
CREATE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE '% % % % old=% new=%', TG_NAME, TG_WHEN, TG_LEVEL, TG_OP, OLD, NEW; RETURN NULL; END $$;
CREATE CONSTRAINT TRIGGER a AFTER TRUNCATE ON t FOR EACH ROW EXECUTE FUNCTION f();
--> ERROR 0A000: TRUNCATE FOR EACH ROW triggers are not supported
CREATE CONSTRAINT TRIGGER a AFTER INSERT ON tv FOR EACH ROW EXECUTE FUNCTION f();
--> ERROR 42809: "tv" is a view
CREATE OR REPLACE CONSTRAINT TRIGGER a AFTER INSERT ON t FOR EACH ROW EXECUTE FUNCTION f();
--> ERROR 0A000: CREATE OR REPLACE CONSTRAINT TRIGGER is not supported
CREATE CONSTRAINT TRIGGER a AFTER INSERT ON t NOT DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION f();
--> ERROR 42601: constraint declared INITIALLY DEFERRED must be DEFERRABLE
CREATE CONSTRAINT TRIGGER a AFTER INSERT ON t FROM nosuch FOR EACH ROW EXECUTE FUNCTION f();
--> ERROR 42P01: relation "nosuch" does not exist
CREATE CONSTRAINT TRIGGER a AFTER INSERT ON t INITIALLY DEFERRED NOT VALID FOR EACH ROW EXECUTE FUNCTION f();
--> ERROR 0A000: TRIGGER constraints cannot be marked NOT VALID
CREATE CONSTRAINT TRIGGER pa AFTER INSERT ON p DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION f();
CREATE CONSTRAINT TRIGGER plain AFTER INSERT OR UPDATE OF v OR DELETE ON t FOR EACH ROW EXECUTE FUNCTION f();
CREATE CONSTRAINT TRIGGER late AFTER INSERT OR UPDATE ON t FROM other DEFERRABLE INITIALLY DEFERRED FOR EACH ROW WHEN (NEW.id > 1) EXECUTE FUNCTION f('x');
CREATE CONSTRAINT TRIGGER can AFTER DELETE ON t FROM s.far DEFERRABLE FOR EACH ROW EXECUTE FUNCTION f();
CREATE CONSTRAINT TRIGGER can2 AFTER DELETE ON t INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION f();
CREATE CONSTRAINT TRIGGER can2 AFTER DELETE ON t INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION f();
--> ERROR 42710: trigger "can2" for relation "t" already exists
DROP TRIGGER t_pkey ON t;
--> ERROR 42704: trigger "t_pkey" for table "t" does not exist
SELECT tgname, tgdeferrable, tginitdeferred, tgconstrrelid::regclass, tgtype, tgconstraint <> 0 AS has, tgisinternal FROM pg_trigger WHERE NOT tgisinternal ORDER BY tgrelid::regclass::text, tgname;
--> pa|t|t|-|5|t|f
--> pa|t|t|-|5|t|f
--> can|t|f|s.far|9|t|f
--> can2|t|t|-|9|t|f
--> late|t|t|other|21|t|f
--> plain|f|f|-|29|t|f
SELECT conname, contype, condeferrable, condeferred, convalidated, conrelid::regclass, confrelid, conkey, pg_get_constraintdef(oid) FROM pg_constraint WHERE contype = 't' ORDER BY conname;
--> can|t|t|f|t|t|0|NULL|TRIGGER DEFERRABLE
--> can2|t|t|t|t|t|0|NULL|TRIGGER DEFERRABLE INITIALLY DEFERRED
--> late|t|t|t|t|t|0|NULL|TRIGGER DEFERRABLE INITIALLY DEFERRED
--> pa|t|t|t|t|p|0|NULL|TRIGGER DEFERRABLE INITIALLY DEFERRED
--> pa|t|t|t|t|p1|0|NULL|TRIGGER DEFERRABLE INITIALLY DEFERRED
--> plain|t|f|f|t|t|0|NULL|TRIGGER
INSERT INTO t VALUES (1, 'a'), (2, 'b');
--> NOTICE: plain AFTER ROW INSERT old=<NULL> new=(1,a)
--> NOTICE: plain AFTER ROW INSERT old=<NULL> new=(2,b)
--> NOTICE: late AFTER ROW INSERT old=<NULL> new=(2,b)
BEGIN;
INSERT INTO t VALUES (3, 'c');
--> NOTICE: plain AFTER ROW INSERT old=<NULL> new=(3,c)
UPDATE t SET v = 'cc' WHERE id = 3;
--> NOTICE: plain AFTER ROW UPDATE old=(3,c) new=(3,cc)
SELECT 'before the end';
--> before the end
COMMIT;
--> NOTICE: late AFTER ROW INSERT old=<NULL> new=(3,c)
--> NOTICE: late AFTER ROW UPDATE old=(3,c) new=(3,cc)
BEGIN;
UPDATE t SET v = v || '+' WHERE id > 1;
--> NOTICE: plain AFTER ROW UPDATE old=(2,b) new=(2,b+)
--> NOTICE: plain AFTER ROW UPDATE old=(3,cc) new=(3,cc+)
DELETE FROM t WHERE id = 3;
--> NOTICE: can AFTER ROW DELETE old=(3,cc+) new=<NULL>
--> NOTICE: plain AFTER ROW DELETE old=(3,cc+) new=<NULL>
SELECT 'still open';
--> still open
SET CONSTRAINTS late IMMEDIATE;
--> NOTICE: late AFTER ROW UPDATE old=(2,b) new=(2,b+)
--> NOTICE: late AFTER ROW UPDATE old=(3,cc) new=(3,cc+)
SELECT 'late has run';
--> late has run
UPDATE t SET v = 'now' WHERE id = 2;
--> NOTICE: late AFTER ROW UPDATE old=(2,b+) new=(2,now)
--> NOTICE: plain AFTER ROW UPDATE old=(2,b+) new=(2,now)
SET CONSTRAINTS ALL DEFERRED;
UPDATE t SET v = 'then' WHERE id = 2;
--> NOTICE: plain AFTER ROW UPDATE old=(2,now) new=(2,then)
SELECT 'at the end';
--> at the end
COMMIT;
--> NOTICE: can2 AFTER ROW DELETE old=(3,cc+) new=<NULL>
--> NOTICE: late AFTER ROW UPDATE old=(2,now) new=(2,then)
BEGIN;
SAVEPOINT a;
UPDATE t SET v = 'gone' WHERE id = 2;
--> NOTICE: plain AFTER ROW UPDATE old=(2,then) new=(2,gone)
ROLLBACK TO a;
UPDATE t SET v = 'kept' WHERE id = 2;
--> NOTICE: plain AFTER ROW UPDATE old=(2,then) new=(2,kept)
COMMIT;
--> NOTICE: late AFTER ROW UPDATE old=(2,then) new=(2,kept)
BEGIN;
SET CONSTRAINTS plain DEFERRED;
--> ERROR 42809: constraint "plain" is not deferrable
ROLLBACK;
BEGIN;
SET CONSTRAINTS nosuch DEFERRED;
--> ERROR 42704: constraint "nosuch" does not exist
ROLLBACK;
BEGIN;
SET CONSTRAINTS can DEFERRED;
COMMIT;
ALTER TABLE t DROP CONSTRAINT late;
--> ERROR 2BP01: cannot drop constraint late on table t because trigger late on table t requires it
ALTER TABLE t ALTER CONSTRAINT late NOT DEFERRABLE;
--> ERROR 42809: constraint "late" of relation "t" is not a foreign key constraint
SELECT conname FROM pg_constraint WHERE contype = 't' ORDER BY conname;
--> can
--> can2
--> late
--> pa
--> pa
--> plain
SELECT tgname FROM pg_trigger WHERE NOT tgisinternal ORDER BY tgname;
--> can
--> can2
--> late
--> pa
--> pa
--> plain
DROP TABLE other;
DROP TABLE s.far CASCADE;
SELECT tgname FROM pg_trigger WHERE NOT tgisinternal ORDER BY tgname;
--> can2
--> pa
--> pa
--> plain
INSERT INTO p VALUES (1);
--> NOTICE: pa AFTER ROW INSERT old=<NULL> new=(1)

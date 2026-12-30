CREATE TABLE p (id INTEGER, at INTEGER, note TEXT) PARTITION BY RANGE (at);
CREATE TABLE p1 PARTITION OF p FOR VALUES FROM (0) TO (10);
CREATE TABLE p2 PARTITION OF p FOR VALUES FROM (10) TO (20) PARTITION BY LIST (id);
CREATE TABLE p2a PARTITION OF p2 FOR VALUES IN (1);
CREATE TABLE p2b PARTITION OF p2 DEFAULT;
CREATE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS 'BEGIN NEW.note := COALESCE(NEW.note, '''') || TG_NAME || '':'' || TG_TABLE_NAME || '' ''; RETURN NEW; END';
CREATE TRIGGER a BEFORE INSERT ON p FOR EACH ROW EXECUTE FUNCTION f();
CREATE TRIGGER b BEFORE INSERT ON p2 FOR EACH ROW EXECUTE FUNCTION f();
CREATE TRIGGER c BEFORE INSERT ON p2a FOR EACH ROW EXECUTE FUNCTION f();
CREATE TRIGGER c BEFORE INSERT ON p FOR EACH ROW EXECUTE FUNCTION f();
--> ERROR 42710: trigger "c" for relation "p2a" already exists
CREATE TRIGGER a BEFORE INSERT ON p2b FOR EACH ROW EXECUTE FUNCTION f();
--> ERROR 42710: trigger "a" for relation "p2b" already exists
INSERT INTO p VALUES (1, 1), (1, 11), (2, 12);
ALTER TABLE p2a DISABLE TRIGGER a;
ALTER TABLE p1 DISABLE TRIGGER ALL;
ALTER TABLE p2a DISABLE TRIGGER nope;
--> ERROR 42704: trigger "nope" for table "p2a" does not exist
INSERT INTO p VALUES (3, 1), (1, 13), (4, 12);
INSERT INTO p2a VALUES (1, 14);
SELECT tgrelid::regclass::text, tgname, tgenabled FROM pg_trigger ORDER BY 1, 2;
--> p|a|O
--> p1|a|D
--> p2|a|O
--> p2|b|O
--> p2a|a|D
--> p2a|b|O
--> p2a|c|O
--> p2b|a|O
--> p2b|b|O
ALTER TABLE p2a ENABLE TRIGGER a;
ALTER TABLE p2 DISABLE TRIGGER a;
INSERT INTO p VALUES (1, 15), (4, 15);
SELECT tgrelid::regclass::text, tgname, tgenabled FROM pg_trigger ORDER BY 1, 2;
--> p|a|O
--> p1|a|D
--> p2|a|D
--> p2|b|O
--> p2a|a|D
--> p2a|b|O
--> p2a|c|O
--> p2b|a|D
--> p2b|b|O
ALTER TABLE p ENABLE TRIGGER a;
INSERT INTO p VALUES (5, 5), (1, 16), (4, 16);
SELECT tgrelid::regclass::text, tgname, tgenabled FROM pg_trigger ORDER BY 1, 2;
--> p|a|O
--> p1|a|O
--> p2|a|O
--> p2|b|O
--> p2a|a|O
--> p2a|b|O
--> p2a|c|O
--> p2b|a|O
--> p2b|b|O
SELECT * FROM p ORDER BY at, id;
--> 1|1|a:p1 
--> 3|1|NULL
--> 5|5|a:p1 
--> 1|11|a:p2a b:p2a c:p2a 
--> 2|12|a:p2b b:p2b 
--> 4|12|a:p2b b:p2b 
--> 1|13|b:p2a c:p2a 
--> 1|14|b:p2a c:p2a 
--> 1|15|b:p2a c:p2a 
--> 4|15|b:p2b 
--> 1|16|a:p2a b:p2a c:p2a 
--> 4|16|a:p2b b:p2b 
DROP TRIGGER a ON p2a;
--> ERROR 2BP01: cannot drop trigger a on table p2a because trigger a on table p2 requires it
DROP TRIGGER IF EXISTS a ON p2a;
--> ERROR 2BP01: cannot drop trigger a on table p2a because trigger a on table p2 requires it
DROP TRIGGER c ON p2a;
CREATE TABLE n (id INTEGER, at INTEGER, note TEXT);
CREATE TRIGGER a BEFORE INSERT ON n FOR EACH ROW EXECUTE FUNCTION f();
ALTER TABLE p ATTACH PARTITION n FOR VALUES FROM (30) TO (40);
--> ERROR 42710: trigger "a" for relation "n" already exists
DROP TRIGGER a ON n;
ALTER TABLE p ATTACH PARTITION n FOR VALUES FROM (30) TO (40);
ALTER TABLE p DETACH PARTITION p2;
INSERT INTO p2 VALUES (1, 17), (4, 17);
SELECT * FROM p2 WHERE at = 17 ORDER BY at, id;
--> 1|17|b:p2a 
--> 4|17|b:p2b 
DROP TRIGGER a ON p;
SELECT tgrelid::regclass::text, tgname, tgenabled FROM pg_trigger ORDER BY 1, 2;
--> p2|b|O
--> p2a|b|O
--> p2b|b|O

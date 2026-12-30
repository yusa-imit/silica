CREATE ROLE app1;
CREATE TABLE p (id INTEGER, who TEXT, at INTEGER) PARTITION BY RANGE (at);
CREATE TABLE p1 PARTITION OF p FOR VALUES FROM (0) TO (10);
CREATE TABLE p2 PARTITION OF p FOR VALUES FROM (10) TO (20);
INSERT INTO p VALUES (1, 'app1', 1), (2, 'x', 2), (3, 'app1', 12), (4, 'x', 13);
GRANT SELECT, INSERT, UPDATE (at) ON p TO app1;
SET ROLE app1;
SELECT * FROM p ORDER BY id;
--> 1|app1|1
--> 2|x|2
--> 3|app1|12
--> 4|x|13
SELECT * FROM p1;
--> ERROR 42501: permission denied for table p1
INSERT INTO p VALUES (5, 'app1', 3);
INSERT INTO p1 VALUES (6, 'app1', 3);
--> ERROR 42501: permission denied for table p1
UPDATE p SET at = 14 WHERE id = 5;
UPDATE p SET at = 4 WHERE id = 5;
UPDATE p SET who = 'z' WHERE id = 5;
--> ERROR 42501: permission denied for table p
UPDATE p1 SET at = 4 WHERE id = 5;
--> ERROR 42501: permission denied for table p1
DELETE FROM p WHERE id = 5;
--> ERROR 42501: permission denied for table p
CREATE TABLE p3 PARTITION OF p FOR VALUES FROM (20) TO (30);
--> ERROR 42501: permission denied for schema public
ALTER TABLE p DETACH PARTITION p1;
--> ERROR 42501: must be owner of table p
TRUNCATE p;
--> ERROR 42501: permission denied for table p
SELECT count(*) FROM ONLY p;
--> 0
RESET ROLE;
GRANT DELETE, TRUNCATE ON p TO app1;
SET ROLE app1;
DELETE FROM p WHERE id = 5;
RESET ROLE;
ALTER TABLE p ENABLE ROW LEVEL SECURITY;
CREATE POLICY own ON p USING (who = current_user);
CREATE POLICY nothing ON p1 USING (false);
ALTER TABLE p1 ENABLE ROW LEVEL SECURITY;
SET ROLE app1;
SELECT * FROM p ORDER BY id;
--> 1|app1|1
--> 3|app1|12
INSERT INTO p VALUES (7, 'other', 5);
--> ERROR 42501: new row violates row-level security policy for table "p"
INSERT INTO p VALUES (7, 'app1', 5);
UPDATE p SET at = 15 WHERE id = 7;
UPDATE p SET at = 16 WHERE id = 4;
DELETE FROM p;
RESET ROLE;
GRANT SELECT ON p1, p2 TO app1;
SET ROLE app1;
SELECT * FROM p ORDER BY id;
SELECT * FROM p1 ORDER BY id;
SELECT * FROM p2 ORDER BY id;
--> 4|x|13
TRUNCATE p;
RESET ROLE;
DROP TABLE p;
DROP ROLE app1;

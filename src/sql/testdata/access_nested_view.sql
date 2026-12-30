CREATE ROLE r_low;
CREATE ROLE r_mid;
CREATE ROLE r_top;
GRANT CREATE, USAGE ON SCHEMA public TO r_low, r_mid, r_top;
SET ROLE r_low;
CREATE TABLE base (a INT PRIMARY KEY, b TEXT, c INT DEFAULT 3);
INSERT INTO base VALUES (1, 'one', 1), (2, 'two', 2);
CREATE VIEW low AS SELECT a, b, c, a + c AS total FROM base;
SET ROLE r_mid;
CREATE VIEW mid AS SELECT a AS aa, b AS bb, c AS cc, total FROM low;
INSERT INTO mid VALUES (3, 'x', 1);
--> ERROR 42501: permission denied for view low
SET ROLE r_low;
GRANT INSERT (a, b), UPDATE (b) ON low TO r_mid;
SET ROLE r_mid;
INSERT INTO mid (aa, bb) VALUES (3, 'x');
INSERT INTO mid (aa, bb, cc) VALUES (4, 'x', 1);
--> ERROR 42501: permission denied for view low
UPDATE mid SET bb = 'y';
UPDATE mid SET cc = 1;
--> ERROR 42501: permission denied for view low
UPDATE mid SET bb = 'z' WHERE aa = 1;
--> ERROR 42501: permission denied for view low
SET ROLE r_low;
GRANT SELECT (a) ON low TO r_mid;
SET ROLE r_mid;
UPDATE mid SET bb = 'z' WHERE aa = 1;
--> ERROR 42501: permission denied for view low
UPDATE mid SET bb = 'w' WHERE cc = 1;
--> ERROR 42501: permission denied for view low
UPDATE mid SET bb = 'w' WHERE total = 1;
--> ERROR 42501: permission denied for view low
DELETE FROM mid;
--> ERROR 42501: permission denied for view low
DELETE FROM mid WHERE aa = 2;
--> ERROR 42501: permission denied for view low
GRANT ALL ON mid TO r_top;
SET ROLE r_top;
UPDATE mid SET bb = 'top' WHERE aa = 1;
--> ERROR 42501: permission denied for view low
UPDATE mid SET cc = 9 WHERE aa = 1;
--> ERROR 42501: permission denied for view low
UPDATE low SET b = 'top' WHERE a = 1;
--> ERROR 42501: permission denied for view low
DELETE FROM mid WHERE aa = 2;
--> ERROR 42501: permission denied for view low
SET ROLE r_low;
GRANT DELETE ON low TO r_mid;
SET ROLE r_top;
DELETE FROM mid WHERE aa = 2;
--> ERROR 42501: permission denied for view low
DELETE FROM mid WHERE bb = 'x';
--> ERROR 42501: permission denied for view low
SET ROLE r_low;
GRANT SELECT ON low TO r_mid;
SET ROLE r_top;
DELETE FROM mid WHERE bb = 'x' RETURNING *;
UPDATE mid SET bb = 'more' WHERE total > 0 RETURNING *;
--> 1|more|1|2
--> 2|more|2|4
--> 3|more|3|6
SET ROLE r_low;
ALTER VIEW low SET (security_invoker = true);
SET ROLE r_top;
UPDATE mid SET bb = 'even more' WHERE aa = 1;
--> ERROR 42501: permission denied for table base
SET ROLE r_mid;
UPDATE mid SET bb = 'even more' WHERE aa = 1;
--> ERROR 42501: permission denied for table base
SET ROLE r_low;
GRANT SELECT, UPDATE ON base TO r_top;
SET ROLE r_top;
UPDATE mid SET bb = 'even more' WHERE aa = 1 RETURNING *;
--> 1|even more|1|2
RESET ROLE;
SELECT * FROM base ORDER BY a;
--> 1|even more|1
--> 2|more|2
--> 3|more|3
DROP TABLE base CASCADE;
--> NOTICE: drop cascades to 2 other objects
REVOKE ALL ON SCHEMA public FROM r_low, r_mid, r_top;
DROP ROLE r_low, r_mid, r_top;

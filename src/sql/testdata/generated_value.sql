CREATE TABLE g (id serial, a integer, b integer GENERATED ALWAYS AS (a * 2) STORED, c text DEFAULT 'x');
INSERT INTO g VALUES (1, 2, DEFAULT, 'y'), (2, 3, DEFAULT, DEFAULT);
INSERT INTO g (a, b) VALUES (5, DEFAULT);
INSERT INTO g (a, b) VALUES (5, 1);
--> ERROR 428C9: cannot insert a non-DEFAULT value into column "b"
INSERT INTO g (a, b) VALUES (5, NULL);
--> ERROR 428C9: cannot insert a non-DEFAULT value into column "b"
INSERT INTO g VALUES (7, 1, 2, 'z');
--> ERROR 428C9: cannot insert a non-DEFAULT value into column "b"
INSERT INTO g (id, a, b) SELECT 1, 2, 3;
--> ERROR 428C9: cannot insert a non-DEFAULT value into column "b"
INSERT INTO g (id, a, b) OVERRIDING SYSTEM VALUE VALUES (1, 2, 3);
--> ERROR 428C9: cannot insert a non-DEFAULT value into column "b"
UPDATE g SET b = DEFAULT, a = 10 WHERE a = 2;
UPDATE g SET b = 1;
--> ERROR 428C9: column "b" can only be updated to DEFAULT
UPDATE g SET b = b;
--> ERROR 428C9: column "b" can only be updated to DEFAULT
CREATE UNIQUE INDEX gi ON g (a);
INSERT INTO g (a) VALUES (10) ON CONFLICT (a) DO UPDATE SET b = 5;
--> ERROR 428C9: column "b" can only be updated to DEFAULT
INSERT INTO g (a) VALUES (10) ON CONFLICT (a) DO UPDATE SET b = DEFAULT, c = 'n';
MERGE INTO g USING (SELECT 3 AS a) s ON g.a = s.a WHEN MATCHED THEN UPDATE SET b = 1;
--> ERROR 428C9: column "b" can only be updated to DEFAULT
MERGE INTO g USING (SELECT 3 AS a) s ON g.a = s.a WHEN MATCHED THEN UPDATE SET b = DEFAULT, a = 4;
MERGE INTO g USING (SELECT 30 AS a) s ON g.a = s.a WHEN NOT MATCHED THEN INSERT (a, b) VALUES (30, DEFAULT);
MERGE INTO g USING (SELECT 31 AS a) s ON g.a = s.a WHEN NOT MATCHED THEN INSERT (a, b) VALUES (31, 1);
--> ERROR 428C9: cannot insert a non-DEFAULT value into column "b"
SELECT id > 0, a, b, c FROM g ORDER BY a;
--> t|4|8|x
--> t|5|10|x
--> t|10|20|n
--> t|30|60|x
INSERT INTO g VALUES (8, 9, DEFAULT) RETURNING a, b;
--> 9|18
CREATE TABLE i (a integer GENERATED ALWAYS AS IDENTITY, b integer UNIQUE);
INSERT INTO i VALUES (1, 1);
--> ERROR 428C9: cannot insert a non-DEFAULT value into column "a"
INSERT INTO i (b) VALUES (1);
INSERT INTO i (b) VALUES (1) ON CONFLICT (b) DO UPDATE SET a = 5;
--> ERROR 428C9: column "a" can only be updated to DEFAULT
INSERT INTO g VALUES (8, 9, 10, 11, 12);
--> ERROR 42601: INSERT has more expressions than target columns
CREATE TABLE plain (a integer, b integer);
INSERT INTO plain VALUES (1);
INSERT INTO plain VALUES (1, 2, 3);
--> ERROR 42601: INSERT has more expressions than target columns
COPY g (a, b) FROM '/dev/null';
--> ERROR 42P10: column "b" is a generated column
SELECT a, b, c FROM g ORDER BY a, c;
--> 4|8|x
--> 5|10|x
--> 9|18|x
--> 10|20|n
--> 30|60|x
CREATE TABLE last (a INTEGER, b SERIAL);
INSERT INTO last VALUES (1);
INSERT INTO last SELECT 3;
SELECT * FROM last;
--> 1|1
--> 3|2
DROP TABLE g, i, plain, last;

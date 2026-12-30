CREATE TABLE h (a INT PRIMARY KEY, b TEXT);
INSERT INTO h VALUES (1, 'one'), (2, 'two');
CREATE VIEW up AS SELECT a, upper(b) FROM h;
INSERT INTO up VALUES (3);
INSERT INTO up (a) VALUES (4);
INSERT INTO up VALUES (5, 'X');
--> ERROR 0A000: cannot insert into column "upper" of view "up"
INSERT INTO up (a) VALUES (4) ON CONFLICT (a) DO UPDATE SET upper = 'x';
--> ERROR 0A000: cannot insert into column "upper" of view "up"
INSERT INTO up (a) VALUES (4) ON CONFLICT (a) DO UPDATE SET a = excluded.a + 10 RETURNING *;
--> 14|NULL
UPDATE up SET upper = 'x';
--> ERROR 0A000: cannot update column "upper" of view "up"
UPDATE up SET upper = DEFAULT;
--> ERROR 0A000: cannot update column "upper" of view "up"
CREATE VIEW twice AS SELECT a, b, a AS again FROM h;
INSERT INTO twice VALUES (6, 'six', 6);
--> ERROR 42601: multiple assignments to same column "a"
INSERT INTO twice VALUES (6, 'six');
INSERT INTO twice (b, again) VALUES ('seven', 7) RETURNING *;
--> 7|seven|7
UPDATE twice SET a = 8, again = 8 WHERE a = 7;
--> ERROR 42601: multiple assignments to same column "a"
UPDATE twice SET again = 8 WHERE a = 7 RETURNING *;
--> 8|seven|8
CREATE VIEW placed AS SELECT ctid IS NOT NULL AS has_place, tableoid::regclass AS source, a, b FROM h WHERE ctid IS NOT NULL AND a < 20 WITH CHECK OPTION;
UPDATE placed SET b = 'placed' WHERE a = 6 RETURNING *;
--> t|h|6|placed
DELETE FROM placed WHERE has_place AND a = 6 RETURNING *;
--> t|h|6|placed
CREATE VIEW named AS SELECT b AS note, source, a FROM placed WHERE source = 'h'::regclass;
UPDATE named SET note = note || '!' WHERE a < 3 RETURNING *;
--> one!|h|1
--> two!|h|2
INSERT INTO named (a, note) VALUES (10, 'ten') RETURNING note, a;
--> ten|10
SELECT * FROM h ORDER BY a;
--> 1|one!
--> 2|two!
--> 3|NULL
--> 8|seven
--> 10|ten
--> 14|NULL
CREATE TABLE t (id int PRIMARY KEY, secret int, vis boolean);
INSERT INTO t VALUES (1, 111, false), (2, 333, true);
CREATE VIEW plain AS SELECT * FROM t WHERE vis;
CREATE VIEW barrier WITH (security_barrier) AS SELECT * FROM t WHERE vis;
CREATE VIEW over AS SELECT id, secret FROM barrier WHERE secret > 0;
INSERT INTO plain VALUES (1, 0, true) ON CONFLICT (id) DO UPDATE SET secret = 5 RETURNING *;
--> ERROR 55000: conflicting row is not visible through view "plain"
UPDATE t SET vis = false WHERE id = 1;
INSERT INTO barrier VALUES (1, 0, true) ON CONFLICT (id) DO UPDATE SET secret = 6 RETURNING *;
--> ERROR 55000: conflicting row is not visible through view "barrier"
INSERT INTO barrier VALUES (1, 0, true) ON CONFLICT (id) DO UPDATE SET secret = 6 WHERE plain.id > 5 RETURNING *;
--> ERROR 42P01: missing FROM-clause entry for table "plain"
INSERT INTO barrier VALUES (1, 0, true) ON CONFLICT (id) DO UPDATE SET secret = 6 WHERE barrier.id > 5 RETURNING *;
--> ERROR 55000: conflicting row is not visible through view "barrier"
INSERT INTO barrier VALUES (1, 0, true) ON CONFLICT (id) DO NOTHING RETURNING *;
INSERT INTO over VALUES (1, 0) ON CONFLICT (id) DO UPDATE SET secret = 7 RETURNING *;
--> ERROR 55000: conflicting row is not visible through view "barrier"
INSERT INTO over VALUES (2, 0) ON CONFLICT (id) DO UPDATE SET secret = -7 RETURNING *;
--> 2|-7
INSERT INTO over VALUES (2, 0) ON CONFLICT (id) DO UPDATE SET secret = 7 RETURNING *;
--> ERROR 55000: conflicting row is not visible through view "over"
INSERT INTO over VALUES (3, 0) ON CONFLICT (id) DO UPDATE SET secret = 7 RETURNING *;
--> 3|0
SELECT * FROM t ORDER BY id;
--> 1|111|f
--> 2|-7|t
--> 3|0|NULL

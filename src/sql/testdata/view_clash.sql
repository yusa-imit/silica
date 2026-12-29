-- New names that already mean something else in a view. See `answer_file_test.zig`.
CREATE TABLE a (x int, y int);
CREATE TABLE b (x int, z int);
INSERT INTO a VALUES (1, 2), (2, 1);
INSERT INTO b VALUES (1, 3), (2, 4);
CREATE VIEW ab AS SELECT x, y, z FROM a JOIN b USING (x) WHERE x > 0 ORDER BY x;
CREATE VIEW ord AS SELECT x AS v FROM a ORDER BY y;
CREATE VIEW ord2 AS SELECT y AS x, x AS y FROM a ORDER BY a.y;
CREATE VIEW grp AS SELECT max(y) AS w FROM a GROUP BY x ORDER BY x;
CREATE VIEW inner_v AS SELECT y FROM a WHERE EXISTS (SELECT z FROM b WHERE b.x = y AND z > 3);
ALTER TABLE b RENAME z TO w;
ALTER TABLE b RENAME x TO k;
ALTER TABLE a RENAME x TO k;
ALTER TABLE b RENAME w TO x;
SELECT * FROM ab;
--> 1|2|3
--> 2|1|4
ALTER TABLE a RENAME y TO v;
SELECT * FROM ord;
--> 2
--> 1
SELECT * FROM ord2;
--> 1|2
--> 2|1
SELECT * FROM grp;
--> 2
--> 1
SELECT * FROM inner_v;
--> 2
ALTER TABLE a RENAME v TO x;
SELECT * FROM ord;
--> 2
--> 1
SELECT * FROM ord2;
--> 1|2
--> 2|1
SELECT * FROM grp;
--> 2
--> 1
SELECT * FROM inner_v;
--> 2
ALTER TABLE a RENAME x TO w;
SELECT * FROM grp;
--> 2
--> 1
ALTER TABLE b DROP COLUMN x;
--> ERROR 2BP01: cannot drop column x of table b because other objects depend on it
ALTER TABLE b ADD COLUMN y int DEFAULT 5;
SELECT * FROM ab;
--> 1|2|3
--> 2|1|4
ALTER TABLE b ALTER y TYPE text;
ALTER TABLE b DROP COLUMN y;
SELECT * FROM ab;
--> 1|2|3
--> 2|1|4
CREATE TABLE c (id int, n int);
CREATE TABLE d (id int, m int);
CREATE TABLE e (id int, k int);
INSERT INTO c VALUES (1, 10), (2, 20);
INSERT INTO d VALUES (1, 100), (3, 300);
INSERT INTO e VALUES (1, 7), (3, 9);
CREATE VIEW three (q, w, r, t, y) AS SELECT * FROM c JOIN d USING (id) JOIN e ON e.id = c.id;
CREATE VIEW three_l (q, w, r, t, y) AS SELECT * FROM c LEFT JOIN d USING (id) LEFT JOIN e ON e.k > 8 ORDER BY 1, 4;
CREATE VIEW three_r (q, w, r, t, y) AS SELECT * FROM c RIGHT JOIN d USING (id) LEFT JOIN e ON e.id = d.id ORDER BY 1, 4;
CREATE VIEW three_f (q, w, r, t, y) AS SELECT * FROM c FULL JOIN d USING (id) LEFT JOIN e ON e.id = d.id ORDER BY 1, 4;
CREATE VIEW three_n (q, w, r, t, y) AS SELECT * FROM (c NATURAL FULL JOIN d) CROSS JOIN e ORDER BY 1, 4;
CREATE VIEW three_u AS SELECT * FROM c FULL JOIN d USING (id) FULL JOIN e USING (id) ORDER BY 1;
CREATE VIEW three_a AS SELECT j.*, k FROM c JOIN d USING (id) AS j JOIN e ON e.id = j.id;
ALTER TABLE c ADD COLUMN more int DEFAULT 1;
ALTER TABLE d ADD COLUMN more int DEFAULT 2;
ALTER TABLE e ADD COLUMN k2 int DEFAULT 2;
ALTER TABLE e ADD COLUMN n int DEFAULT 2;
SELECT * FROM three;
--> 1|10|100|1|7
SELECT * FROM three_l;
--> 1|10|100|3|9
--> 2|20|NULL|3|9
SELECT * FROM three_r;
--> 1|10|100|1|7
--> 3|NULL|300|3|9
SELECT * FROM three_f;
--> 1|10|100|1|7
--> 2|20|NULL|NULL|NULL
--> 3|NULL|300|3|9
SELECT * FROM three_n;
--> 1|10|100|1|7
--> 1|10|100|3|9
--> 2|20|NULL|1|7
--> 2|20|NULL|3|9
--> 3|NULL|300|1|7
--> 3|NULL|300|3|9
SELECT * FROM three_u;
--> 1|10|100|7
--> 2|20|NULL|NULL
--> 3|NULL|300|9
SELECT * FROM three_a;
--> 1|7
ALTER TABLE c RENAME id TO nr;
ALTER TABLE e RENAME id TO nr;
SELECT * FROM three;
--> 1|10|100|1|7
SELECT * FROM three_l;
--> 1|10|100|3|9
--> 2|20|NULL|3|9
SELECT * FROM three_r;
--> 1|10|100|1|7
--> 3|NULL|300|3|9
SELECT * FROM three_f;
--> 1|10|100|1|7
--> 2|20|NULL|NULL|NULL
--> 3|NULL|300|3|9
SELECT * FROM three_n;
--> 1|10|100|1|7
--> 1|10|100|3|9
--> 2|20|NULL|1|7
--> 2|20|NULL|3|9
--> 3|NULL|300|1|7
--> 3|NULL|300|3|9
SELECT * FROM three_u;
--> 1|10|100|7
--> 2|20|NULL|NULL
--> 3|NULL|300|9
SELECT * FROM three_a;
--> 1|7

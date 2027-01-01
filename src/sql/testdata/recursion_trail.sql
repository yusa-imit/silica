CREATE TABLE e (a int, b int);
INSERT INTO e VALUES (1, 2), (2, 3), (3, 1), (1, 14), (14, 5), (2, 5);
WITH RECURSIVE r(id, x) AS (SELECT a, b FROM e WHERE a = 1 UNION ALL SELECT e.a, e.b FROM r JOIN e ON e.a = r.x) SEARCH DEPTH FIRST BY nope SET seq SELECT * FROM r;
--> ERROR 42601: search column "nope" not in WITH query column list
WITH RECURSIVE r(id, x) AS (SELECT a, b FROM e WHERE a = 1 UNION ALL SELECT e.a, e.b FROM r JOIN e ON e.a = r.x) SEARCH DEPTH FIRST BY id, id SET seq SELECT * FROM r;
--> ERROR 42701: search column "id" specified more than once
WITH RECURSIVE r(id, x) AS (SELECT a, b FROM e WHERE a = 1 UNION ALL SELECT e.a, e.b FROM r JOIN e ON e.a = r.x) CYCLE nope SET m USING p SELECT * FROM r;
--> ERROR 42601: cycle column "nope" not in WITH query column list
WITH RECURSIVE r(id, x) AS (SELECT a, b FROM e WHERE a = 1 UNION ALL SELECT e.a, e.b FROM r JOIN e ON e.a = r.x) CYCLE id, id SET m USING p SELECT * FROM r;
--> ERROR 42701: cycle column "id" specified more than once
WITH RECURSIVE r(id, x) AS (SELECT a, b FROM e WHERE a = 1 UNION ALL SELECT e.a, e.b FROM r JOIN e ON e.a = r.x) CYCLE id SET m USING m SELECT * FROM r;
--> ERROR 42601: cycle mark column name and cycle path column name are the same
WITH RECURSIVE r(id, x) AS (SELECT a, b FROM e WHERE a = 1 UNION ALL SELECT e.a, e.b FROM r JOIN e ON e.a = r.x) SEARCH DEPTH FIRST BY id SET m CYCLE id SET m USING p SELECT * FROM r;
--> ERROR 42601: search sequence column name and cycle mark column name are the same
WITH RECURSIVE r(id, x) AS (SELECT a, b FROM e WHERE a = 1 UNION ALL SELECT e.a, e.b FROM r JOIN e ON e.a = r.x) SEARCH DEPTH FIRST BY id SET p CYCLE id SET m USING p SELECT * FROM r;
--> ERROR 42601: search sequence column name and cycle path column name are the same
WITH RECURSIVE r AS (SELECT a AS id FROM e) SEARCH DEPTH FIRST BY id SET seq SELECT * FROM r;
--> ERROR 42601: WITH query is not recursive
WITH RECURSIVE r AS (SELECT a AS id FROM e) CYCLE id SET m USING p SELECT * FROM r;
--> ERROR 42601: WITH query is not recursive
WITH r AS (SELECT a AS id FROM e) SEARCH DEPTH FIRST BY id SET seq SELECT * FROM r;
--> ERROR 42601: WITH query is not recursive
WITH RECURSIVE r(id, x) AS (SELECT a, b FROM e WHERE a = 14 UNION ALL SELECT e.a + 1, e.b FROM r JOIN e ON e.a = r.id AND r.id < 4) SEARCH DEPTH FIRST BY id, x SET seq SELECT * FROM r ORDER BY seq LIMIT 9;
--> 14|5|{"(14,5)"}
WITH RECURSIVE r(id, x) AS (SELECT a, b FROM e WHERE a < 4 UNION ALL SELECT r.id + 10, e.b FROM r JOIN e ON e.a = r.x AND r.id < 20) SEARCH BREADTH FIRST BY id, x SET seq SELECT * FROM r ORDER BY seq, x LIMIT 19;
--> 1|2|(0,1,2)
--> 1|14|(0,1,14)
--> 2|3|(0,2,3)
--> 2|5|(0,2,5)
--> 3|1|(0,3,1)
--> 11|3|(1,11,3)
--> 11|5|(1,11,5)
--> 11|5|(1,11,5)
--> 12|1|(1,12,1)
--> 13|2|(1,13,2)
--> 13|14|(1,13,14)
--> 21|1|(2,21,1)
--> 22|2|(2,22,2)
--> 22|14|(2,22,14)
--> 23|3|(2,23,3)
--> 23|5|(2,23,5)
--> 23|5|(2,23,5)
WITH RECURSIVE r(id, x) AS (SELECT a, b FROM e WHERE a = 1 UNION ALL SELECT e.a, e.b FROM r JOIN e ON e.a = r.x) SEARCH DEPTH FIRST BY x SET seq CYCLE id, x SET m USING p SELECT * FROM r ORDER BY seq;
--> 1|2|{(2)}|f|{"(1,2)"}
--> 2|3|{(2),(3)}|f|{"(1,2)","(2,3)"}
--> 3|1|{(2),(3),(1)}|f|{"(1,2)","(2,3)","(3,1)"}
--> 1|2|{(2),(3),(1),(2)}|t|{"(1,2)","(2,3)","(3,1)","(1,2)"}
--> 1|14|{(2),(3),(1),(14)}|f|{"(1,2)","(2,3)","(3,1)","(1,14)"}
--> 14|5|{(2),(3),(1),(14),(5)}|f|{"(1,2)","(2,3)","(3,1)","(1,14)","(14,5)"}
--> 2|5|{(2),(5)}|f|{"(1,2)","(2,5)"}
--> 1|14|{(14)}|f|{"(1,14)"}
--> 14|5|{(14),(5)}|f|{"(1,14)","(14,5)"}
WITH RECURSIVE r(id, x) AS (SELECT a, b FROM e WHERE a = 1 UNION ALL SELECT e.a, e.b FROM r JOIN e ON e.a = r.x) SEARCH BREADTH FIRST BY x SET seq CYCLE id, x SET m TO 'yes' DEFAULT 'no' USING p SELECT *, pg_typeof(seq), pg_typeof(m), pg_typeof(p) FROM r ORDER BY seq, x, p;
--> 1|2|(0,2)|no|{"(1,2)"}|record|text|record[]
--> 1|14|(0,14)|no|{"(1,14)"}|record|text|record[]
--> 2|3|(1,3)|no|{"(1,2)","(2,3)"}|record|text|record[]
--> 2|5|(1,5)|no|{"(1,2)","(2,5)"}|record|text|record[]
--> 14|5|(1,5)|no|{"(1,14)","(14,5)"}|record|text|record[]
--> 3|1|(2,1)|no|{"(1,2)","(2,3)","(3,1)"}|record|text|record[]
--> 1|2|(3,2)|yes|{"(1,2)","(2,3)","(3,1)","(1,2)"}|record|text|record[]
--> 1|14|(3,14)|no|{"(1,2)","(2,3)","(3,1)","(1,14)"}|record|text|record[]
--> 14|5|(4,5)|no|{"(1,2)","(2,3)","(3,1)","(1,14)","(14,5)"}|record|text|record[]
WITH RECURSIVE r(id, x) AS (SELECT a, b FROM e WHERE a = 1 UNION SELECT e.a, e.b FROM r JOIN e ON e.a = r.x) CYCLE id, x SET m USING p SELECT * FROM r ORDER BY p;
--> 1|2|f|{"(1,2)"}
--> 2|3|f|{"(1,2)","(2,3)"}
--> 3|1|f|{"(1,2)","(2,3)","(3,1)"}
--> 1|2|t|{"(1,2)","(2,3)","(3,1)","(1,2)"}
--> 1|14|f|{"(1,2)","(2,3)","(3,1)","(1,14)"}
--> 14|5|f|{"(1,2)","(2,3)","(3,1)","(1,14)","(14,5)"}
--> 2|5|f|{"(1,2)","(2,5)"}
--> 1|14|f|{"(1,14)"}
--> 14|5|f|{"(1,14)","(14,5)"}
CREATE TABLE boss (id int PRIMARY KEY, name text, boss int);
INSERT INTO boss VALUES (1, 'Ann', NULL), (2, 'Bob', 1), (10, 'Cy', 1), (3, 'Di', 2), (11, 'Ed', 10), (4, 'Flo', 2);
WITH RECURSIVE t AS (SELECT id, name, boss FROM boss WHERE boss IS NULL UNION ALL SELECT b.id, b.name, b.boss FROM t JOIN boss b ON b.boss = t.id) SEARCH DEPTH FIRST BY id SET place SELECT id, name, place FROM t ORDER BY place;
--> 1|Ann|{(1)}
--> 2|Bob|{(1),(2)}
--> 3|Di|{(1),(2),(3)}
--> 4|Flo|{(1),(2),(4)}
--> 10|Cy|{(1),(10)}
--> 11|Ed|{(1),(10),(11)}
WITH RECURSIVE t AS (SELECT id, name, boss FROM boss WHERE boss IS NULL UNION ALL SELECT b.id, b.name, b.boss FROM t JOIN boss b ON b.boss = t.id) SEARCH BREADTH FIRST BY name SET place SELECT id, name, place FROM t ORDER BY place;
--> 1|Ann|(0,Ann)
--> 2|Bob|(1,Bob)
--> 10|Cy|(1,Cy)
--> 3|Di|(2,Di)
--> 11|Ed|(2,Ed)
--> 4|Flo|(2,Flo)
WITH RECURSIVE t AS (SELECT id, name, boss FROM boss WHERE boss IS NULL UNION ALL SELECT b.id, b.name, b.boss FROM t JOIN boss b ON b.boss = t.id) SEARCH DEPTH FIRST BY id SET place SELECT place, count(*) FROM t GROUP BY place ORDER BY place DESC LIMIT 2;
--> {(1),(10),(11)}|1
--> {(1),(10)}|1
SELECT pg_typeof(ARRAY[ROW(1)]), 'record[]'::regtype::oid;
--> record[]|2287
WITH RECURSIVE t(n) AS (SELECT 9 UNION ALL SELECT n + 1 FROM t WHERE n < 11) CYCLE n SET m USING p SELECT p FROM t ORDER BY p DESC;
--> {(9),(10),(11)}
--> {(9),(10)}
--> {(9)}
WITH RECURSIVE t(n) AS (SELECT 9 UNION ALL SELECT n + 1 FROM t WHERE n < 11) SEARCH BREADTH FIRST BY n SET s SELECT s, row_to_json(t) FROM t ORDER BY s DESC;
--> (2,11)|{"n":11,"s":{"*DEPTH*":2,"n":11}}
--> (1,10)|{"n":10,"s":{"*DEPTH*":1,"n":10}}
--> (0,9)|{"n":9,"s":{"*DEPTH*":0,"n":9}}
WITH RECURSIVE t(n, "Big") AS (SELECT 9, 'a' UNION ALL SELECT n + 1, "Big" FROM t WHERE n < 11) SEARCH DEPTH FIRST BY n SET s CYCLE n, "Big" SET m USING p SELECT to_json(s), to_json(p) FROM t ORDER BY s;
--> [{"n":9}]|[{"n":9,"Big":"a"}]
--> [{"n":9},{"n":10}]|[{"n":9,"Big":"a"},{"n":10,"Big":"a"}]
--> [{"n":9},{"n":10},{"n":11}]|[{"n":9,"Big":"a"},{"n":10,"Big":"a"},{"n":11,"Big":"a"}]

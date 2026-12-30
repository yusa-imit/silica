CREATE TABLE g (a INTEGER, b INTEGER, c TEXT, v INTEGER);
INSERT INTO g VALUES (1, 1, 'x', 10), (1, 2, 'x', 20), (2, 1, 'y', 30), (2, 2, 'y', 40), (NULL, 1, 'z', 50), (1, NULL, 'x', 60);
SELECT a, b, sum(v), grouping(a, b) FROM g GROUP BY a, ROLLUP (b) ORDER BY 1, 2, 4;
--> 1|1|10|0
--> 1|2|20|0
--> 1|NULL|60|0
--> 1|NULL|90|1
--> 2|1|30|0
--> 2|2|40|0
--> 2|NULL|70|1
--> NULL|1|50|0
--> NULL|NULL|50|1
SELECT a, b, c, sum(v), grouping(a, b, c) FROM g GROUP BY ROLLUP (a), CUBE (b, c) ORDER BY 1, 2, 3, 5;
--> 1|1|x|10|0
--> 1|1|NULL|10|1
--> 1|2|x|20|0
--> 1|2|NULL|20|1
--> 1|NULL|x|60|0
--> 1|NULL|x|90|2
--> 1|NULL|NULL|60|1
--> 1|NULL|NULL|90|3
--> 2|1|y|30|0
--> 2|1|NULL|30|1
--> 2|2|y|40|0
--> 2|2|NULL|40|1
--> 2|NULL|y|70|2
--> 2|NULL|NULL|70|3
--> NULL|1|x|10|4
--> NULL|1|y|30|4
--> NULL|1|z|50|0
--> NULL|1|z|50|4
--> NULL|1|NULL|50|1
--> NULL|1|NULL|90|5
--> NULL|2|x|20|4
--> NULL|2|y|40|4
--> NULL|2|NULL|60|5
--> NULL|NULL|x|60|4
--> NULL|NULL|x|90|6
--> NULL|NULL|y|70|6
--> NULL|NULL|z|50|2
--> NULL|NULL|z|50|6
--> NULL|NULL|NULL|50|3
--> NULL|NULL|NULL|60|5
--> NULL|NULL|NULL|210|7
SELECT a, b, sum(v), grouping(a, b) FROM g GROUP BY ROLLUP ((a, b)) ORDER BY 1, 2, 4;
--> 1|1|10|0
--> 1|2|20|0
--> 1|NULL|60|0
--> 2|1|30|0
--> 2|2|40|0
--> NULL|1|50|0
--> NULL|NULL|210|3
SELECT a, b, c, sum(v), grouping(a, b, c) FROM g GROUP BY ROLLUP ((a, b), c) ORDER BY 1, 2, 3, 5;
--> 1|1|x|10|0
--> 1|1|NULL|10|1
--> 1|2|x|20|0
--> 1|2|NULL|20|1
--> 1|NULL|x|60|0
--> 1|NULL|NULL|60|1
--> 2|1|y|30|0
--> 2|1|NULL|30|1
--> 2|2|y|40|0
--> 2|2|NULL|40|1
--> NULL|1|z|50|0
--> NULL|1|NULL|50|1
--> NULL|NULL|NULL|210|7
SELECT a, b, c, count(*), grouping(a, b, c) FROM g GROUP BY CUBE ((a, b), c) ORDER BY 1, 2, 3, 5;
--> 1|1|x|1|0
--> 1|1|NULL|1|1
--> 1|2|x|1|0
--> 1|2|NULL|1|1
--> 1|NULL|x|1|0
--> 1|NULL|NULL|1|1
--> 2|1|y|1|0
--> 2|1|NULL|1|1
--> 2|2|y|1|0
--> 2|2|NULL|1|1
--> NULL|1|z|1|0
--> NULL|1|NULL|1|1
--> NULL|NULL|x|3|6
--> NULL|NULL|y|2|6
--> NULL|NULL|z|1|6
--> NULL|NULL|NULL|6|7
SELECT a, b, sum(v), grouping(a, b) FROM g GROUP BY GROUPING SETS (a, ROLLUP (a, b), ()) ORDER BY 1, 2, 4;
--> 1|1|10|0
--> 1|2|20|0
--> 1|NULL|60|0
--> 1|NULL|90|1
--> 1|NULL|90|1
--> 2|1|30|0
--> 2|2|40|0
--> 2|NULL|70|1
--> 2|NULL|70|1
--> NULL|1|50|0
--> NULL|NULL|50|1
--> NULL|NULL|50|1
--> NULL|NULL|210|3
--> NULL|NULL|210|3
SELECT a, b, sum(v) FROM g GROUP BY GROUPING SETS (GROUPING SETS (a, b), GROUPING SETS (a, ())) ORDER BY 1, 2, 3;
--> 1|NULL|90
--> 1|NULL|90
--> 2|NULL|70
--> 2|NULL|70
--> NULL|1|90
--> NULL|2|60
--> NULL|NULL|50
--> NULL|NULL|50
--> NULL|NULL|60
--> NULL|NULL|210
SELECT a, sum(v) FROM g GROUP BY ALL ROLLUP (a), ROLLUP (a) ORDER BY 1, 2;
--> 1|90
--> 1|90
--> 1|90
--> 2|70
--> 2|70
--> 2|70
--> NULL|50
--> NULL|50
--> NULL|50
--> NULL|210
SELECT a, sum(v) FROM g GROUP BY DISTINCT ROLLUP (a), ROLLUP (a) ORDER BY 1, 2;
--> 1|90
--> 2|70
--> NULL|50
--> NULL|210
SELECT a, b, sum(v) FROM g GROUP BY DISTINCT ROLLUP (a, b), ROLLUP (b, a) ORDER BY 1, 2, 3;
--> 1|1|10
--> 1|2|20
--> 1|NULL|60
--> 1|NULL|90
--> 2|1|30
--> 2|2|40
--> 2|NULL|70
--> NULL|1|50
--> NULL|1|90
--> NULL|2|60
--> NULL|NULL|50
--> NULL|NULL|60
--> NULL|NULL|210
SELECT a, sum(v) FROM g GROUP BY DISTINCT a ORDER BY 1;
--> 1|90
--> 2|70
--> NULL|50
SELECT a, sum(v) FROM g GROUP BY ALL a ORDER BY 1;
--> 1|90
--> 2|70
--> NULL|50
SELECT sum(v) FROM g GROUP BY ();
--> 210
SELECT count(*) FROM g WHERE false GROUP BY ();
--> 0
SELECT count(*) FROM g WHERE false GROUP BY (), ();
--> 0
SELECT count(*) FROM g WHERE false GROUP BY GROUPING SETS ((), a);
--> 0
SELECT a, count(*) FROM g GROUP BY (), a ORDER BY 1;
--> 1|3
--> 2|2
--> NULL|1
SELECT a, b, count(*) FROM g GROUP BY (a, b) ORDER BY 1, 2;
--> 1|1|1
--> 1|2|1
--> 1|NULL|1
--> 2|1|1
--> 2|2|1
--> NULL|1|1
SELECT a + 1, count(*) FROM g GROUP BY (a) + 1 ORDER BY 1;
--> 2|3
--> 3|2
--> NULL|1
SELECT a, b, count(*) FROM g GROUP BY (a), (b) ORDER BY 1, 2;
--> 1|1|1
--> 1|2|1
--> 1|NULL|1
--> 2|1|1
--> 2|2|1
--> NULL|1|1
SELECT a AS k, count(*) FROM g GROUP BY ROLLUP (k) ORDER BY 1, 2;
--> 1|3
--> 2|2
--> NULL|1
--> NULL|6
SELECT a, b, count(*) FROM g GROUP BY ROLLUP (1, 2) ORDER BY 1, 2, 3;
--> 1|1|1
--> 1|2|1
--> 1|NULL|1
--> 1|NULL|3
--> 2|1|1
--> 2|2|1
--> 2|NULL|2
--> NULL|1|1
--> NULL|NULL|1
--> NULL|NULL|6
SELECT row(a, b), count(*) FROM g GROUP BY row(a, b) ORDER BY 1;
--> (1,1)|1
--> (1,2)|1
--> (1,)|1
--> (2,1)|1
--> (2,2)|1
--> (,1)|1
SELECT a, b, count(*) FROM g GROUP BY row(a, b) ORDER BY 1, 2;
--> ERROR 42803: column "g.a" must appear in the GROUP BY clause or be used in an aggregate function
SELECT a, count(*) FROM g GROUP BY GROUPING SETS (ROLLUP (a, b), CUBE (a, b)) HAVING grouping(a) = 0 AND grouping(b) = 1 ORDER BY 1, 2;
--> 1|3
--> 1|3
--> 2|2
--> 2|2
--> NULL|1
--> NULL|1
SELECT c, count(*) FROM g GROUP BY CUBE (a,b,c,v,a,b,c,v,a,b,c,v,a) ORDER BY 1 LIMIT 1;
--> ERROR 54011: CUBE is limited to 12 elements
SELECT count(*) FROM g GROUP BY CUBE (a,b,c,v), CUBE (a,b,c,v), CUBE (a,b,c,v), CUBE (a);
--> ERROR 54001: too many grouping sets present (maximum 4096)
SELECT count(*) FROM (SELECT 1 FROM g GROUP BY CUBE (a,b,c,v), CUBE (a,b,c,v), CUBE (a,b,c,v)) q;
--> 24361
SELECT DISTINCT a FROM g GROUP BY a, ROLLUP (a) ORDER BY 1;
--> 1
--> 2
--> NULL
CREATE VIEW gv AS SELECT a, b, sum(v) AS s FROM g GROUP BY a, ROLLUP (b);
SELECT * FROM gv ORDER BY 1, 2, 3;
--> 1|1|10
--> 1|2|20
--> 1|NULL|60
--> 1|NULL|90
--> 2|1|30
--> 2|2|40
--> 2|NULL|70
--> NULL|1|50
--> NULL|NULL|50
PREPARE p AS SELECT a, count(*) FROM g GROUP BY ROLLUP (a), ROLLUP (b) ORDER BY 1, 2;
EXECUTE p;
--> 1|1
--> 1|1
--> 1|1
--> 1|3
--> 2|1
--> 2|1
--> 2|2
--> NULL|1
--> NULL|1
--> NULL|1
--> NULL|2
--> NULL|3
--> NULL|6
CREATE TABLE a (x INTEGER, n TEXT);
CREATE TABLE b (x INTEGER, y INTEGER);
CREATE TABLE d (y INTEGER, z TEXT);
INSERT INTO a VALUES (1, 'one'), (2, 'two'), (3, 'three');
INSERT INTO b VALUES (1, 10), (2, 20);
INSERT INTO d VALUES (10, 'ten'), (30, 'thirty');
SELECT * FROM a LEFT JOIN b LEFT JOIN d ON b.y = d.y ON a.x = b.x ORDER BY 1;
--> 1|one|1|10|10|ten
--> 2|two|2|20|NULL|NULL
--> 3|three|NULL|NULL|NULL|NULL
SELECT * FROM a LEFT JOIN b JOIN d ON b.y = d.y ON a.x = b.x ORDER BY 1;
--> 1|one|1|10|10|ten
--> 2|two|NULL|NULL|NULL|NULL
--> 3|three|NULL|NULL|NULL|NULL
SELECT * FROM a JOIN b JOIN d USING (y) USING (x) ORDER BY 1;
--> 1|one|10|ten
SELECT * FROM a LEFT JOIN b CROSS JOIN d ON a.x = b.x ORDER BY 1, 4;
--> 1|one|1|10|10|ten
--> 1|one|1|10|30|thirty
--> 2|two|2|20|10|ten
--> 2|two|2|20|30|thirty
--> 3|three|NULL|NULL|NULL|NULL
SELECT * FROM a LEFT JOIN b NATURAL JOIN d ON a.x = b.x ORDER BY 1;
--> 1|one|10|1|ten
--> 2|two|NULL|NULL|NULL
--> 3|three|NULL|NULL|NULL
SELECT a.x, b2.y, d.z FROM a JOIN b LEFT JOIN d ON b.y = d.y JOIN b b2 ON b2.x = b.x ON a.x = b.x ORDER BY 1;
--> 1|10|ten
--> 2|20|NULL
SELECT * FROM a CROSS JOIN b JOIN d ON b.y = d.y ORDER BY 1;
--> 1|one|1|10|10|ten
--> 2|two|1|10|10|ten
--> 3|three|1|10|10|ten
SELECT * FROM a LEFT JOIN b LEFT JOIN d ON a.x = d.y ON a.x = b.x;
--> ERROR 42P01: invalid reference to FROM-clause entry for table "a"
SELECT x FROM a ORDER BY x USING >;
--> 3
--> 2
--> 1
SELECT x FROM a ORDER BY x USING < NULLS FIRST;
--> 1
--> 2
--> 3
SELECT x FROM a ORDER BY x USING =;
--> ERROR 42809: operator = is not a valid ordering operator
SELECT string_agg(n, ',' ORDER BY x USING >) FROM a;
--> three,two,one
SELECT x, x ISNULL, x NOTNULL, x + 1 ISNULL AS q FROM a ORDER BY x;
--> 1|f|t|f
--> 2|f|t|f
--> 3|f|t|f
SELECT count(*) FROM g WHERE a ISNULL OR b ISNULL;
--> 2
SELECT count(*) FROM g WHERE NOT a ISNULL AND b NOTNULL;
--> 4
SELECT 1 AS "isnull", 2 "notnull";
--> 1|2

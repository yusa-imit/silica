CREATE TYPE pt AS (x int, y int);
CREATE TYPE addr AS (street text, city text, at pt);
CREATE TABLE p (id int primary key, home addr, pts pt[]);
INSERT INTO p VALUES (1, '(a,"b c","(1,2)")', '{"(1,2)","(3,4)"}'), (2, NULL, '{}'), (3, '(,,)', '{NULL}');
INSERT INTO p VALUES (4, '("q""uote","back\\\\slash",)', NULL), (5, '(a,"b c","(1,2)")', '{"(5,6)"}'), (6, NULL, NULL);
INSERT INTO p VALUES (7, '(a)', NULL);
--> ERROR 22P02: malformed record literal: "(a)"
INSERT INTO p VALUES (7, '(a,b,"(x,1)")', NULL);
--> ERROR 22P02: invalid input syntax for type integer: "x"
SELECT * FROM p ORDER BY id;
--> 1|(a,"b c","(1,2)")|{"(1,2)","(3,4)"}
--> 2|NULL|{}
--> 3|(,,)|{NULL}
--> 4|("q""uote","back\\\\slash",)|NULL
--> 5|(a,"b c","(1,2)")|{"(5,6)"}
--> 6|NULL|NULL
SELECT * FROM p WHERE id > 4 ORDER BY id;
--> 5|(a,"b c","(1,2)")|{"(5,6)"}
--> 6|NULL|NULL
SELECT array_append(pts, ROW(9,9)::pt), pts || ROW(8,8)::pt, cardinality(pts) FROM p WHERE id = 1;
--> {"(1,2)","(3,4)","(9,9)"}|{"(1,2)","(3,4)","(8,8)"}|2
SELECT id FROM p WHERE ROW(3,4)::pt = ANY(pts);
--> 1
SELECT array_position(pts, ROW(3,4)::pt), array_remove(pts, ROW(1,2)::pt), pts @> ARRAY[ROW(1,2)::pt] FROM p WHERE id = 1;
--> 2|{"(3,4)"}|t
SELECT pts[1:1], pts[1].y, pts[5].y FROM p WHERE id = 1;
--> {"(1,2)"}|2|NULL
SELECT DISTINCT ON ((home).at) id, (home).at FROM p ORDER BY (home).at, id;
--> 1|(1,2)
--> 2|NULL
SELECT rank() OVER (PARTITION BY (home).city ORDER BY id), id FROM p ORDER BY id;
--> 1|1
--> 1|2
--> 2|3
--> 1|4
--> 2|5
--> 3|6
SELECT json_build_object('h', home), jsonb_agg(pts) FROM p WHERE id = 1 GROUP BY home;
--> {"h" : {"street":"a","city":"b c","at":{"x":1,"y":2}}}|[[{"x": 1, "y": 2}, {"x": 3, "y": 4}]]
PREPARE q (addr) AS SELECT ($1).city, $1;
EXECUTE q ('(a,b,)');
--> b|(a,b,)
EXECUTE q (ROW('a','c',NULL));
--> c|(a,c,)
PREPARE q2 (pt[]) AS SELECT * FROM unnest($1);
EXECUTE q2 ('{"(1,2)"}');
--> 1|2
PREPARE q3 AS INSERT INTO p (id, home) VALUES ($1, $2) RETURNING *;
EXECUTE q3 (10, '(s,t,"(5,6)")');
--> 10|(s,t,"(5,6)")|NULL
CREATE VIEW vv AS SELECT id, home, (home).at.x AS x, pts[1].y AS y FROM p WHERE (home).city IS NOT NULL;
SELECT * FROM vv ORDER BY id;
--> 1|(a,"b c","(1,2)")|1|2
--> 4|("q""uote","back\\\\slash",)|NULL|NULL
--> 5|(a,"b c","(1,2)")|1|6
--> 10|(s,t,"(5,6)")|5|NULL
CREATE MATERIALIZED VIEW mv AS SELECT home FROM p;
SELECT * FROM mv ORDER BY home;
--> (a,"b c","(1,2)")
--> (a,"b c","(1,2)")
--> ("q""uote","back\\\\slash",)
--> (s,t,"(5,6)")
--> (,,)
--> NULL
--> NULL
SELECT home < ROW('b','c',NULL)::addr, home > ROW('b','c',NULL)::addr FROM p WHERE id = 1;
--> t|f
SELECT max(id) FILTER (WHERE home IS NOT NULL), count(home) FROM p;
--> 10|5
SELECT id, CASE WHEN home IS NULL THEN 'null' WHEN home IS NOT NULL THEN 'full' ELSE 'some' END FROM p ORDER BY id;
--> 1|full
--> 2|null
--> 3|null
--> 4|some
--> 5|full
--> 6|null
--> 10|full
SELECT row_to_json(p) FROM p WHERE id = 1;
--> {"id":1,"home":{"street":"a","city":"b c","at":{"x":1,"y":2}},"pts":[{"x":1,"y":2},{"x":3,"y":4}]}
SELECT p FROM p WHERE id = 1;
--> (1,"(a,""b c"",""(1,2)"")","{""(1,2)"",""(3,4)""}")
SELECT (p).home FROM p WHERE id = 1;
--> (a,"b c","(1,2)")
SELECT (p).home.city FROM p WHERE id = 1;
--> b c
SELECT (p.home).city, p.home.city FROM p WHERE id = 1;
--> ERROR 42P01: missing FROM-clause entry for table "home"
SELECT home.city FROM p WHERE id = 1;
--> ERROR 42P01: missing FROM-clause entry for table "home"
SELECT (p.home).* FROM p WHERE id = 1;
--> a|b c|(1,2)
SELECT q.* FROM (SELECT home FROM p WHERE id = 1) q;
--> (a,"b c","(1,2)")
SELECT (q.home).city FROM (SELECT home FROM p WHERE id = 1) q;
--> b c
SELECT (SELECT home FROM p WHERE id = 1);
--> (a,"b c","(1,2)")
SELECT ((SELECT home FROM p WHERE id = 1)).city;
--> b c
SELECT (CASE WHEN true THEN home END).city FROM p WHERE id = 1;
--> b c
SELECT (coalesce(home, '(z,z,)')).city FROM p ORDER BY id;
--> b c
--> z
--> NULL
--> back\\slash
--> b c
--> z
--> t
SELECT * FROM p a JOIN p b USING (home) ORDER BY a.id, b.id;
--> (a,"b c","(1,2)")|1|{"(1,2)","(3,4)"}|1|{"(1,2)","(3,4)"}
--> (a,"b c","(1,2)")|1|{"(1,2)","(3,4)"}|5|{"(5,6)"}
--> (,,)|3|{NULL}|3|{NULL}
--> ("q""uote","back\\\\slash",)|4|NULL|4|NULL
--> (a,"b c","(1,2)")|5|{"(5,6)"}|1|{"(1,2)","(3,4)"}
--> (a,"b c","(1,2)")|5|{"(5,6)"}|5|{"(5,6)"}
--> (s,t,"(5,6)")|10|NULL|10|NULL
SELECT lower((home).city), (home).at.x + 1 FROM p ORDER BY id;
--> b c|2
--> NULL|NULL
--> NULL|NULL
--> back\\slash|NULL
--> b c|2
--> NULL|NULL
--> t|6

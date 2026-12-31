CREATE TABLE l (id INTEGER, a INTEGER, b INTEGER, name TEXT);
CREATE TABLE r (id INTEGER, c INTEGER, d INTEGER);
INSERT INTO l VALUES (1, 1, 1, 'x'), (2, 1, NULL, 'y'), (3, NULL, 2, 'z'), (4, 2, 2, NULL), (NULL, 1, 1, 'n'), (5, 0, 3, 'five');
INSERT INTO r VALUES (1, 1, 5), (2, 2, NULL), (3, NULL, 7), (4, 1, 8), (NULL, 1, 9), (5, 2, 0);
SELECT l.id, r.id FROM l, r WHERE (l.id = r.id AND a = 1 AND d > 4) OR (l.id = r.id AND a = 2) OR (l.id = r.id AND b = 3) ORDER BY 1, 2;
--> 1|1
--> 4|4
--> 5|5
SELECT l.id, r.id FROM l, r WHERE (l.id = r.id AND a = 1) OR l.id = r.id ORDER BY 1, 2;
--> 1|1
--> 2|2
--> 3|3
--> 4|4
--> 5|5
SELECT l.id, r.id FROM l, r WHERE (l.id = r.id AND a = 1) OR (r.id = l.id AND a = 2) ORDER BY 1, 2;
--> 1|1
--> 2|2
--> 4|4
SELECT l.id, r.id FROM l, r WHERE (a = 1 AND c = 2) OR (a = 2 AND c = 1) ORDER BY 1, 2;
--> 1|2
--> 1|5
--> 2|2
--> 2|5
--> 4|1
--> 4|4
--> 4|NULL
--> NULL|2
--> NULL|5
SELECT l.id, r.id FROM l, r WHERE (a = 1 AND c = 2) OR (a = 2 AND l.id = 4) ORDER BY 1, 2;
--> 1|2
--> 1|5
--> 2|2
--> 2|5
--> 4|1
--> 4|2
--> 4|3
--> 4|4
--> 4|5
--> 4|NULL
--> NULL|2
--> NULL|5
SELECT l.id, r.id FROM l LEFT JOIN r ON (l.id = r.id AND a = 1) OR (l.id = r.id AND a = 2) ORDER BY 1, 2;
--> 1|1
--> 2|2
--> 3|NULL
--> 4|4
--> 5|NULL
--> NULL|NULL
SELECT l.id, r.id FROM l LEFT JOIN r ON l.id = r.id WHERE (a = 1 AND c = 1) OR (a = 1 AND c IS NULL) ORDER BY 1, 2;
--> 1|1
--> NULL|NULL
SELECT l.id, r.id FROM l RIGHT JOIN r ON (l.id = r.id AND a = 1) OR (l.id = r.id AND c = 2) ORDER BY 1, 2;
--> 1|1
--> 2|2
--> 5|5
--> NULL|3
--> NULL|4
--> NULL|NULL
SELECT l.id, r.id FROM l FULL JOIN r ON (l.id = r.id AND a = 1) OR (l.id = r.id AND c = 2) ORDER BY 1, 2;
--> 1|1
--> 2|2
--> 3|NULL
--> 4|NULL
--> 5|5
--> NULL|3
--> NULL|4
--> NULL|NULL
--> NULL|NULL
SELECT id FROM l WHERE (a = 1 AND b = 1) OR (a = 1 AND name = 'y') ORDER BY 1;
--> 1
--> 2
--> NULL
SELECT id FROM l WHERE (a = 1 AND b = 1) OR (a = 1 AND NULL) ORDER BY 1;
--> 1
--> NULL
SELECT id FROM l WHERE NOT ((a = 1 AND b = 1) OR (a = 1 AND name = 'y')) ORDER BY 1;
--> 3
--> 4
--> 5
SELECT id, (a = 1 AND b = 1) OR (a = 1 AND name = 'y') FROM l ORDER BY 1;
--> 1|t
--> 2|t
--> 3|f
--> 4|f
--> 5|f
--> NULL|t
SELECT id FROM l WHERE (a <> 0 AND 10 / a > 5) OR (b = 3 AND a = 0) ORDER BY 1;
--> 1
--> 2
--> 5
--> NULL
SELECT id FROM l WHERE (a <> 0 AND 10 / a > 5) OR (a IS NOT NULL AND a <> 0 AND 10 / a > 5) ORDER BY 1;
--> 1
--> 2
--> NULL
SELECT id FROM l WHERE (a <> 0 AND 10 / a > 5) OR (b = 3 AND 10 / a > 5) ORDER BY 1;
--> ERROR 22012: division by zero
SELECT id FROM l WHERE (id IN (SELECT id FROM r WHERE d > 5) AND a = 1) OR (id IN (SELECT id FROM r WHERE d > 5) AND a = 2) ORDER BY 1;
--> 4
SELECT id FROM l WHERE (EXISTS (SELECT 1 FROM r WHERE r.id = l.id AND ((r.c = l.a AND d > 1) OR (r.c = l.a AND d < 1)))) ORDER BY 1;
--> 1
SELECT id FROM l WHERE ((a = 1 AND b = 1) OR (a = 1 AND b IS NULL)) AND ((name = 'x' AND id = 1) OR (name = 'x' AND id = 7) OR (name = 'y' AND id = 2)) ORDER BY 1;
--> 1
--> 2
SELECT id FROM l WHERE (a = 1 AND ((b = 1 AND id = 1) OR (b = 1 AND id = 2))) OR (a = 1 AND b = 1 AND id IS NULL) ORDER BY 1;
--> 1
--> NULL
SELECT id FROM l WHERE (lower(name) = 'x' AND id = 1) OR (LOWER(name) = 'x' AND id = 2) ORDER BY 1;
--> 1
SELECT count(*) FROM l, r, l AS m WHERE (l.id = r.id AND r.id = m.id AND l.a = 1) OR (l.id = r.id AND r.id = m.id AND m.b = 2);
--> 4
SELECT count(*) FROM l, r, l AS m WHERE (l.a = 1 AND r.c = 1 AND m.b = 1) OR (l.a = 2 AND r.c = 2 AND m.b = 2);
--> 22
CREATE INDEX ON l (a, b);
SELECT id FROM l WHERE (a = 1 AND b = 1 AND name = 'x') OR (a = 1 AND b = 1 AND name = 'n') ORDER BY 1;
--> 1
--> NULL
UPDATE l SET name = name || '!' WHERE (a = 1 AND b = 1) OR (a = 1 AND name = 'y');
SELECT id, name FROM l ORDER BY id;
--> 1|x!
--> 2|y!
--> 3|z
--> 4|NULL
--> 5|five
--> NULL|n!
UPDATE l SET b = r.d FROM r WHERE (l.id = r.id AND c = 1) OR (l.id = r.id AND d = 7);
SELECT id, b FROM l ORDER BY id;
--> 1|5
--> 2|NULL
--> 3|7
--> 4|8
--> 5|3
--> NULL|1
DELETE FROM l USING r WHERE (l.id = r.id AND a = 1 AND c = 1) OR (l.id = r.id AND a = 1 AND c = 2);
SELECT id FROM l ORDER BY 1;
--> 3
--> 4
--> 5
--> NULL
MERGE INTO l USING r ON (l.id = r.id AND d > 6) OR (l.id = r.id AND c = 2) WHEN MATCHED THEN UPDATE SET a = 100 + d WHEN NOT MATCHED THEN INSERT (id) VALUES (1000 + coalesce(r.d, 0));
SELECT id, a FROM l ORDER BY 1, 2;
--> 3|107
--> 4|108
--> 5|100
--> 1000|NULL
--> 1005|NULL
--> 1009|NULL
--> NULL|1
SELECT l.id FROM l JOIN r USING (id) WHERE (id = 3 AND c IS NULL) OR (id = 3 AND d = 1);
--> 3
SELECT x FROM (SELECT a AS x, count(*) AS n FROM l GROUP BY a) q WHERE (x = 107 AND n = 1) OR (x = 107 AND n = 2);
--> 107
SELECT a, count(*) FROM l GROUP BY a HAVING (a = 107 AND count(*) = 1) OR (a = 107 AND count(*) = 2);
--> 107|1
SELECT id FROM l WHERE (random() < 2 AND id = 3) OR (random() < 2 AND id = 4) ORDER BY 1;
--> 3
--> 4
PREPARE p AS SELECT id FROM l WHERE (a = $1 AND id = 3) OR (a = $1 AND id = $2) ORDER BY 1;
EXECUTE p (107, 4);
--> 3

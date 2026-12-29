CREATE TABLE a (id int, x text, k text, t timestamp, n numeric);
CREATE TABLE b (id int, y text, d date, r real);
INSERT INTO a VALUES (1, 'A', '1', '2024-01-01 10:00', 1.0), (2, 'b', 'n2', '2024-01-02', 2.5), (3, NULL, NULL, NULL, NULL), (4, 'C', '4', '2024-01-04', 4), (5, 'a', '5', '2024-01-01', 0);
INSERT INTO b VALUES (1, 'a', '2024-01-01', 1), (2, 'B', '2024-01-02', 2.5), (3, NULL, NULL, NULL), (4, 'x', '2024-01-05', 4), (5, 'A', '2024-01-01', -0.0);
SELECT a.id, b.id FROM a JOIN b ON lower(a.x) = lower(b.y) ORDER BY 1, 2;
--> 1|1
--> 1|5
--> 2|2
--> 5|1
--> 5|5
SELECT a.id, b.id FROM a LEFT JOIN b ON lower(a.x) = b.y ORDER BY 1, 2;
--> 1|1
--> 2|NULL
--> 3|NULL
--> 4|NULL
--> 5|1
SELECT a.id, b.id FROM a RIGHT JOIN b ON a.x = lower(b.y) ORDER BY 1, 2;
--> 2|2
--> 5|1
--> 5|5
--> NULL|3
--> NULL|4
SELECT a.id, b.id FROM a FULL JOIN b ON lower(a.x) = b.y AND a.id < b.id ORDER BY 1, 2;
--> 1|NULL
--> 2|NULL
--> 3|NULL
--> 4|NULL
--> 5|NULL
--> NULL|1
--> NULL|2
--> NULL|3
--> NULL|4
--> NULL|5
SELECT a.id, b.id FROM a JOIN b ON a.t::date = b.d ORDER BY 1, 2;
--> 1|1
--> 1|5
--> 2|2
--> 5|1
--> 5|5
SELECT a.id, b.id FROM a JOIN b ON date_trunc('day', a.t) = b.d ORDER BY 1, 2;
--> 1|1
--> 1|5
--> 2|2
--> 5|1
--> 5|5
SELECT a.id, b.id FROM a JOIN b ON a.n * 2 = b.r + b.r ORDER BY 1, 2;
--> 1|1
--> 2|2
--> 4|4
--> 5|5
SELECT a.id, b.id FROM a JOIN b ON a.id + b.id = 5 ORDER BY 1, 2;
--> 1|4
--> 2|3
--> 3|2
--> 4|1
SELECT a.id, b.id FROM a JOIN b ON a.id = 5 - b.id ORDER BY 1, 2;
--> 1|4
--> 2|3
--> 3|2
--> 4|1
SELECT a.id, b.id FROM a JOIN b ON coalesce(a.x, '') = coalesce(b.y, '') ORDER BY 1, 2;
--> 1|5
--> 3|3
--> 5|1
SELECT a.id, b.id FROM a, b WHERE coalesce(a.x, 'q') = coalesce(b.y, 'q') AND a.id > 1 ORDER BY 1, 2;
--> 3|3
--> 5|1
SELECT a.id, b.id FROM a JOIN b ON (a.x, a.id) = (upper(b.y), b.id) ORDER BY 1, 2;
--> 1|1
SELECT a.id, b.id FROM a JOIN b ON (lower(a.x), a.id) = (lower(b.y), b.id) ORDER BY 1, 2;
--> 1|1
--> 2|2
--> 5|5
SELECT a.id, b.id FROM a JOIN b ON ROW(lower(a.x)) = ROW(lower(b.y)) ORDER BY 1, 2;
--> 1|1
--> 1|5
--> 2|2
--> 5|1
--> 5|5
SELECT a.id, b.id FROM a JOIN b ON a.k::int = b.id ORDER BY 1, 2;
--> ERROR 22P02: invalid input syntax for type integer: "n2"
SELECT a.id, b.id FROM a JOIN b ON (SELECT a.id) = b.id ORDER BY 1, 2;
--> 1|1
--> 2|2
--> 3|3
--> 4|4
--> 5|5
SELECT a.id, b.id FROM a JOIN b ON a.id = (SELECT b.id + 1) ORDER BY 1, 2;
--> 2|1
--> 3|2
--> 4|3
--> 5|4
SELECT a.id, (SELECT count(*) FROM b JOIN a c ON b.id + a.id = c.id) FROM a ORDER BY 1;
--> 1|4
--> 2|3
--> 3|2
--> 4|1
--> 5|0
SELECT a.id, (SELECT count(*) FROM b JOIN a c ON b.id = c.id + a.id) FROM a ORDER BY 1;
--> 1|4
--> 2|3
--> 3|2
--> 4|1
--> 5|0
SELECT a.id, b.id FROM a JOIN b ON lower(a.x) = lower(b.y) JOIN a c ON lower(c.x) = lower(b.y) ORDER BY 1, 2;
--> 1|1
--> 1|1
--> 1|5
--> 1|5
--> 2|2
--> 5|1
--> 5|1
--> 5|5
--> 5|5
SELECT a.id, b.id, c.id FROM a, b, a c WHERE lower(a.x) = lower(c.x) AND lower(c.x) = lower(b.y) ORDER BY 1, 2, 3;
--> 1|1|1
--> 1|1|5
--> 1|5|1
--> 1|5|5
--> 2|2|2
--> 5|1|1
--> 5|1|5
--> 5|5|1
--> 5|5|5
SELECT a.id, b.id FROM a JOIN b ON ARRAY[lower(a.x)] = ARRAY[lower(b.y)] ORDER BY 1, 2;
--> 1|1
--> 1|5
--> 2|2
--> 3|3
--> 5|1
--> 5|5
SELECT a.id, b.id FROM a JOIN b ON a.n::int = b.r ORDER BY 1, 2;
--> 1|1
--> 4|4
--> 5|5
SELECT a.id, b.id FROM a JOIN b ON a.n::text = b.r::text ORDER BY 1, 2;
--> 2|2
--> 4|4
--> 5|5
SELECT a.id, b.id FROM a JOIN b ON nullif(a.id, 2) = b.id ORDER BY 1, 2;
--> 1|1
--> 3|3
--> 4|4
--> 5|5
SELECT a.id, b.id FROM a JOIN b ON (a.id > 2) = (b.id > 3) ORDER BY 1, 2;
--> 1|1
--> 1|2
--> 1|3
--> 2|1
--> 2|2
--> 2|3
--> 3|4
--> 3|5
--> 4|4
--> 4|5
--> 5|4
--> 5|5
SELECT count(*) FROM a JOIN b ON 1 = 1 AND lower(a.x) = 'a';
--> 10
SELECT count(*) FROM a CROSS JOIN b WHERE a.x || '' = b.y;
--> 2
SELECT count(*) FROM a JOIN b ON a.id + 0 = b.id WHERE a.id = 1;
--> 1
CREATE INDEX bi ON b (id);
CREATE INDEX bl ON b (lower(y));
SELECT a.id, b.id FROM a JOIN b ON a.id + 1 = b.id ORDER BY 1, 2;
--> 1|2
--> 2|3
--> 3|4
--> 4|5
SELECT a.id, b.id FROM a JOIN b ON lower(a.x) = lower(b.y) ORDER BY 1, 2;
--> 1|1
--> 1|5
--> 2|2
--> 5|1
--> 5|5
SELECT a.id, b.id FROM a LEFT JOIN b ON a.id + 1 = b.id ORDER BY 1, 2;
--> 1|2
--> 2|3
--> 3|4
--> 4|5
--> 5|NULL
SELECT a.id, b.id FROM a JOIN LATERAL (SELECT * FROM b WHERE b.id = a.id + 1) b ON true ORDER BY 1, 2;
--> 1|2
--> 2|3
--> 3|4
--> 4|5
SELECT a.id, b.id FROM a JOIN b USING (id) WHERE lower(a.x) = lower(b.y);
--> 1|1
--> 2|2
--> 5|5

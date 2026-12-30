CREATE TABLE u (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, active BOOLEAN);
INSERT INTO u SELECT i, 'n' || i, i % 90, i % 3 = 0 FROM generate_series(1, 1000) i;
CREATE TABLE o (id INTEGER PRIMARY KEY, user_id INTEGER, amount NUMERIC(8, 2), kind TEXT, at TIMESTAMPTZ);
INSERT INTO o SELECT i, i % 1000, i * 7 % 100, 'k' || i % 50, now() - i * INTERVAL '1 hour' FROM generate_series(1, 5000) i;
INSERT INTO o VALUES (6001, NULL, 5, NULL, NULL), (6002, 5000, NULL, 'k1', NULL);
CREATE INDEX o_user ON o (user_id);
CREATE INDEX o_kind ON o (kind, id);
CREATE INDEX o_at ON o (at);
CREATE INDEX u_name ON u (lower(name));
CREATE VIEW v AS SELECT id, name, age FROM u WHERE active;
CREATE VIEW v2 AS SELECT id AS key, upper(name) AS big, age + 1 AS next FROM v WHERE age > 3;
CREATE VIEW sums AS SELECT user_id, count(*) AS n, sum(amount) AS total FROM o GROUP BY user_id;
CREATE VIEW pairs AS SELECT u.id, u.name, o.id AS order_id, o.amount FROM u JOIN o ON o.user_id = u.id;
CREATE VIEW alls (id, name, source) AS SELECT id, name, 'user' FROM u UNION ALL SELECT user_id, kind, 'order' FROM o;
CREATE VIEW swapped AS SELECT age AS id, id AS age, name FROM u;
CREATE VIEW top AS SELECT id, user_id, amount FROM o ORDER BY amount DESC NULLS LAST, id LIMIT 5;
SELECT * FROM v WHERE id = 6;
--> 6|n6|6
SELECT * FROM v WHERE id = 7;
SELECT * FROM v2 WHERE key = 6;
--> 6|N6|7
SELECT * FROM v2 WHERE next = 5 ORDER BY key LIMIT 3;
SELECT * FROM v2 WHERE big = 'N33';
--> 33|N33|34
SELECT * FROM sums WHERE user_id = 7;
--> 7|5|245.00
SELECT * FROM sums WHERE user_id IS NULL;
--> NULL|1|5.00
SELECT * FROM sums WHERE user_id = 7 AND n > 5;
SELECT * FROM sums WHERE user_id IN (5000, 8, 9) ORDER BY user_id;
--> 8|5|280.00
--> 9|5|315.00
--> 5000|1|NULL
SELECT * FROM pairs WHERE id = 7 ORDER BY order_id;
--> 7|n7|7|49.00
--> 7|n7|1007|49.00
--> 7|n7|2007|49.00
--> 7|n7|3007|49.00
--> 7|n7|4007|49.00
SELECT * FROM pairs WHERE order_id = 77;
--> 77|n77|77|39.00
SELECT * FROM alls WHERE id = 5 ORDER BY source, name;
--> 5|k5|order
--> 5|k5|order
--> 5|k5|order
--> 5|k5|order
--> 5|k5|order
--> 5|n5|user
SELECT * FROM alls WHERE id = 5 AND source = 'user';
--> 5|n5|user
SELECT * FROM alls WHERE source = 'nobody';
SELECT count(*) FROM alls WHERE id > 900 AND source <> 'order';
--> 100
SELECT * FROM swapped WHERE id = 5 AND age < 200 ORDER BY age;
--> 5|5|n5
--> 5|95|n95
--> 5|185|n185
SELECT s.age, u.age FROM swapped s JOIN u ON u.id = s.age WHERE s.age = 91;
--> 91|1
SELECT * FROM top WHERE user_id > 0;
--> 57|57|99.00
--> 157|157|99.00
--> 257|257|99.00
--> 357|357|99.00
--> 457|457|99.00
SELECT * FROM top WHERE id = 1;
SELECT count(*) FROM o WHERE at > now() - INTERVAL '3 hours 30 minutes';
--> 3
SELECT count(*) FROM (SELECT * FROM o) q WHERE at > now() - INTERVAL '3 hours 30 minutes';
--> 3
SELECT * FROM (SELECT id, 'u' AS kind FROM u UNION SELECT id, 'o' FROM o) q WHERE id = 5 ORDER BY kind;
--> 5|o
--> 5|u
SELECT * FROM (SELECT id FROM u UNION ALL SELECT amount FROM o) q WHERE id = 5.00 ORDER BY id;
--> 5
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
--> 5.00
SELECT count(*) FROM (SELECT id FROM u UNION ALL SELECT amount FROM o) q WHERE id = 5;
--> 52
SELECT * FROM (SELECT id FROM u INTERSECT SELECT user_id FROM o) q WHERE id = 5;
--> 5
SELECT * FROM (SELECT id FROM u EXCEPT SELECT user_id FROM o WHERE user_id < 5) q WHERE id = 5;
--> 5
SELECT * FROM (SELECT id FROM u EXCEPT SELECT user_id FROM o WHERE user_id < 6) q WHERE id = 5;
SELECT * FROM (SELECT id, amount, rank() OVER (PARTITION BY user_id ORDER BY amount) r, user_id FROM o) q WHERE user_id = 5 AND r = 1 ORDER BY id;
--> 5|35.00|1|5
--> 1005|35.00|1|5
--> 2005|35.00|1|5
--> 3005|35.00|1|5
--> 4005|35.00|1|5
SELECT * FROM (SELECT id, user_id, count(*) OVER () AS n FROM o) q WHERE user_id = 5 ORDER BY id LIMIT 1;
--> 5|5|5002
SELECT id, user_id FROM (SELECT DISTINCT ON (user_id) * FROM o ORDER BY user_id, at DESC) q WHERE user_id = 5;
--> 5|5
SELECT id, user_id FROM (SELECT DISTINCT ON (user_id) * FROM o ORDER BY user_id, at DESC) q WHERE id = 1005;
SELECT * FROM (SELECT DISTINCT user_id, kind FROM o) q WHERE user_id = 5 ORDER BY kind;
--> 5|k5
SELECT * FROM (SELECT user_id % 10 AS last, count(*) FROM o GROUP BY 1) q WHERE last = 5;
--> 5|500
SELECT * FROM (SELECT user_id, max(amount) AS most FROM o GROUP BY user_id HAVING count(*) > 4) q WHERE user_id = 5;
--> 5|35.00
SELECT * FROM (SELECT user_id, kind, grouping(kind) AS g FROM o GROUP BY ROLLUP (user_id, kind)) q WHERE user_id = 5 ORDER BY kind, g;
--> 5|k5|0
--> 5|NULL|1
SELECT * FROM (SELECT id, unnest(ARRAY[id, 5]) AS x FROM u) q WHERE x = 5 AND id < 4 ORDER BY id;
--> 1|5
--> 2|5
--> 3|5
SELECT * FROM (SELECT * FROM u OFFSET 3) q WHERE id = 5;
--> 5|n5|5|f
SELECT q.id FROM (SELECT u.id FROM u) q, (SELECT id FROM o) u WHERE q.id = u.id AND u.id < 4 ORDER BY 1;
--> 1
--> 2
--> 3
SELECT u.id, (SELECT total FROM sums WHERE user_id = u.id) FROM u WHERE id < 4 ORDER BY id;
--> 1|35.00
--> 2|70.00
--> 3|105.00
SELECT id FROM u WHERE EXISTS (SELECT 1 FROM v WHERE v.id = u.age) AND id < 9 ORDER BY id;
--> 3
--> 6
SELECT x.id, y.id FROM u x, LATERAL (SELECT id FROM (SELECT * FROM o) z WHERE z.user_id = x.id ORDER BY id LIMIT 1) y WHERE x.id < 4 ORDER BY 1;
--> 1|1
--> 2|2
--> 3|3
SELECT u.id, (SELECT count(*) FROM (SELECT user_id AS id FROM o) q WHERE q.id = u.id) FROM u WHERE u.id = 5;
--> 5|5
SELECT u.age, (SELECT count(*) FROM (SELECT u.age, u.id FROM u) q WHERE q.age = u.age) FROM u WHERE u.id = 5;
--> 5|12
SELECT o.id, v.name FROM o JOIN v ON v.id = o.user_id WHERE o.id < 10 ORDER BY 1;
--> 3|n3
--> 6|n6
--> 9|n9
SELECT o.id, v2.big FROM o LEFT JOIN v2 ON v2.key = o.user_id WHERE o.id < 10 ORDER BY 1;
--> 1|NULL
--> 2|NULL
--> 3|NULL
--> 4|NULL
--> 5|NULL
--> 6|N6
--> 7|NULL
--> 8|NULL
--> 9|N9
SELECT u.id, s.total FROM u JOIN sums s ON s.user_id = u.id WHERE u.id < 5 ORDER BY 1;
--> 1|35.00
--> 2|70.00
--> 3|105.00
--> 4|140.00
SELECT u.id, s.total FROM u LEFT JOIN sums s ON s.user_id = u.id AND s.n > 100 WHERE u.id < 5 ORDER BY 1;
--> 1|NULL
--> 2|NULL
--> 3|NULL
--> 4|NULL
SELECT x.id, pairs.order_id FROM u x JOIN pairs ON pairs.id = x.id WHERE x.id = 5 ORDER BY 2;
--> 5|5
--> 5|1005
--> 5|2005
--> 5|3005
--> 5|4005
SELECT x.id, a.name FROM u x JOIN alls a ON a.id = x.id WHERE x.id = 5 ORDER BY 2;
--> 5|k5
--> 5|k5
--> 5|k5
--> 5|k5
--> 5|k5
--> 5|n5
SELECT x.id, s.age FROM u x JOIN swapped s ON s.age = x.id WHERE x.id < 4 ORDER BY 1;
--> 1|1
--> 2|2
--> 3|3
SELECT x.id, t.id FROM u x JOIN top t ON t.user_id = x.id ORDER BY 1, 2;
--> 57|57
--> 157|157
--> 257|257
--> 357|357
--> 457|457
SELECT x.id, y.most FROM u x JOIN (SELECT user_id, max(amount) AS most FROM o WHERE kind = 'k5' GROUP BY user_id) y ON y.user_id = x.id WHERE x.id IN (5, 6, 55) ORDER BY 1;
--> 5|35.00
--> 55|85.00
SELECT count(*) FROM pairs JOIN sums ON sums.user_id = pairs.id;
--> 4995
SELECT sums.user_id, u.name FROM sums RIGHT JOIN u ON u.id = sums.user_id WHERE u.id > 997 ORDER BY u.id;
--> 998|n998
--> 999|n999
--> NULL|n1000
SELECT sums.user_id, u.id FROM sums FULL JOIN u ON u.id = sums.user_id WHERE u.id IS NULL ORDER BY 1;
--> 0|NULL
--> 5000|NULL
--> NULL|NULL
SELECT * FROM v ORDER BY id LIMIT 3;
--> 3|n3|3
--> 6|n6|6
--> 9|n9|9
SELECT * FROM v2 ORDER BY key DESC LIMIT 3;
--> 999|N999|10
--> 996|N996|7
--> 987|N987|88
SELECT * FROM v WHERE id > 500 ORDER BY id LIMIT 2;
--> 501|n501|51
--> 504|n504|54
SELECT v.id, o.id FROM v JOIN o ON o.user_id = v.id ORDER BY v.id, o.id LIMIT 3;
--> 3|3
--> 3|1003
--> 3|2003
SELECT max(id), min(id) FROM v;
--> 999|3
SELECT * FROM alls ORDER BY id, source, name LIMIT 3;
--> 0|k0|order
--> 0|k0|order
--> 0|k0|order
SELECT * FROM swapped ORDER BY age LIMIT 2;
--> 1|1|n1
--> 2|2|n2
SELECT * FROM swapped ORDER BY id, age LIMIT 2;
--> 0|90|n90
--> 0|180|n180
SELECT * FROM (SELECT * FROM u ORDER BY name LIMIT 4) q ORDER BY id LIMIT 2;
--> 1|n1|1|f
--> 10|n10|10|f
WITH q AS (SELECT id, name FROM u) SELECT * FROM q WHERE id = 5;
--> 5|n5
WITH q AS MATERIALIZED (SELECT id, name FROM u) SELECT * FROM q WHERE id = 5;
--> 5|n5
WITH q AS NOT MATERIALIZED (SELECT id, name FROM u) SELECT a.id, b.name FROM q a JOIN q b ON a.id = b.id WHERE a.id = 5;
--> 5|n5
WITH q (a, b) AS (SELECT id, name FROM u) SELECT b FROM q WHERE a = 5;
--> n5
WITH a AS (SELECT * FROM u WHERE active), b AS (SELECT id, name FROM a WHERE age > 3) SELECT b.name, o.id FROM b JOIN o ON o.user_id = b.id WHERE b.id = 6 ORDER BY 2;
--> n6|6
--> n6|1006
--> n6|2006
--> n6|3006
--> n6|4006
WITH a AS (SELECT id FROM u WHERE id < 5), b AS (SELECT id FROM a WHERE id > 2) SELECT a.id, b.id FROM a LEFT JOIN b ON a.id = b.id ORDER BY 1;
--> 1|NULL
--> 2|NULL
--> 3|3
--> 4|4
WITH u AS (SELECT id + 1000 AS id FROM u) SELECT min(id) FROM u;
--> 1001
WITH q AS (SELECT * FROM u WHERE EXISTS (SELECT 1 FROM o WHERE o.user_id = u.id AND o.id = 7)), o AS (SELECT 1 AS id) SELECT q.id, o.id FROM q, o;
--> 7|1
WITH q AS (SELECT id FROM u WHERE id IN (SELECT user_id FROM o WHERE id < 4)) SELECT * FROM (WITH o AS (SELECT 1 AS id, 9 AS user_id) SELECT q.id, o.id AS other FROM q, o) r ORDER BY 1;
--> 1|1
--> 2|1
--> 3|1
WITH q AS (SELECT id FROM u WHERE id < 4) SELECT o.id FROM o WHERE id IN (SELECT id FROM q) ORDER BY id;
--> 1
--> 2
--> 3
WITH q AS (SELECT id FROM u WHERE id < 4) SELECT id FROM q UNION ALL SELECT 9 ORDER BY 1;
--> 1
--> 2
--> 3
--> 9
WITH q AS (SELECT id FROM u WHERE id < 4) SELECT x.id FROM q x WHERE x.id = (SELECT max(id) FROM u WHERE id < 4);
--> 3
WITH RECURSIVE n AS (SELECT 1 AS i UNION ALL SELECT i + 1 FROM n WHERE i < 5), k AS (SELECT * FROM n) SELECT sum(i) FROM k;
--> 15
WITH RECURSIVE s AS (SELECT id FROM u WHERE id = 3), n AS (SELECT id FROM s UNION ALL SELECT id + 1 FROM n WHERE id < 6) SELECT * FROM n ORDER BY 1;
--> 3
--> 4
--> 5
--> 6
WITH RECURSIVE s AS (SELECT 2 AS step), n AS (SELECT 1 AS i UNION ALL SELECT n.i + s.step FROM n, s WHERE i < 6) SELECT * FROM n ORDER BY 1;
--> 1
--> 3
--> 5
--> 7
CREATE SEQUENCE seq;
WITH q AS (SELECT id, nextval('seq') AS n FROM u WHERE id < 5) SELECT id, n > 0 AS has FROM q WHERE id = 2;
--> 2|t
SELECT last_value FROM seq;
--> 4
WITH q AS NOT MATERIALIZED (SELECT id, nextval('seq') AS n FROM u WHERE id < 5) SELECT count(*) FROM q a, q b WHERE a.n = b.n;
--> 4
SELECT last_value FROM seq;
--> 8
CREATE VIEW w AS WITH q AS (SELECT * FROM u) SELECT id, name FROM q WHERE age > 3;
SELECT * FROM w WHERE id = 5;
--> 5|n5
SELECT * FROM w WHERE id = 3;
WITH q AS (SELECT * FROM u FOR UPDATE) SELECT id FROM q WHERE id = 5;
--> 5
WITH moved AS (DELETE FROM o WHERE id < 3 RETURNING *), kept AS (SELECT * FROM moved) SELECT id, user_id FROM kept WHERE id = 2;
--> 2|2
SELECT count(*) FROM o WHERE id < 5;
--> 2
SELECT count(*) FROM u WHERE 1 = 0;
--> 0
SELECT count(*) FROM u WHERE NULL::boolean AND id = 3;
--> 0
SELECT count(*) FROM u WHERE 'a' = 'a' AND id = 3;
--> 1
SELECT count(*) FROM u WHERE id < 0 AND 1 / (id - id) = 1;
--> 0
SELECT count(*) FROM (SELECT id, random() AS r FROM u) q WHERE r < 2 AND id = 5;
--> 1
SELECT count(*) FROM (SELECT id FROM u ORDER BY id LIMIT 10) q WHERE id > 5;
--> 5
UPDATE v SET name = 'changed' WHERE id = 9;
UPDATE v SET name = 'changed' WHERE id = 10;
SELECT id, name FROM u WHERE id IN (9, 10) ORDER BY id;
--> 9|changed
--> 10|n10
CREATE VIEW named (number, called, older) AS SELECT id, name, age + 1 FROM u WHERE id < 100;
UPDATE named SET called = 'x' WHERE number = 12 AND older = 13;
UPDATE named n SET called = called || '!' WHERE n.number IN (11, 12, 500);
DELETE FROM named WHERE older = 14 AND called = 'n13';
SELECT * FROM named WHERE number BETWEEN 11 AND 14 ORDER BY number;
--> 11|n11!|12
--> 12|x!|13
--> 14|n14|15
UPDATE o SET kind = v.name FROM v WHERE v.id = o.user_id AND v.id = 12;
SELECT id, kind FROM o WHERE user_id = 12 ORDER BY id;
--> 12|x!
--> 1012|x!
--> 2012|x!
--> 3012|x!
--> 4012|x!

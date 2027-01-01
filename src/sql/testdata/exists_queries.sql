CREATE TYPE mood AS ENUM ('sad', 'ok', 'glad');
CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER, t TEXT, x NUMERIC(8, 2), d DATE, m mood, tags TEXT[], b_id INTEGER);
CREATE TABLE b (id INTEGER PRIMARY KEY, a_id INTEGER, v INTEGER, t TEXT, r DOUBLE PRECISION, at TIMESTAMP, m mood, "No" INTEGER);
INSERT INTO a SELECT i, CASE WHEN i % 5 > 0 THEN i * 3 % 70 END, 'k' || i % 11, i / 4.0, DATE '2026-01-01' + i % 60, (ARRAY['sad', 'ok', 'glad'])[i % 3 + 1]::mood, ARRAY['k' || i % 5, 'k' || i % 4], i % 50 FROM generate_series(1, 90) i;
INSERT INTO b SELECT i, CASE WHEN i % 9 > 0 THEN i * 7 % 83 END, CASE WHEN i % 13 > 0 THEN i * 13 % 101 END, 'k' || i % 17, i % 40 / 2.0, TIMESTAMP '2026-01-01' + i % 70 * INTERVAL '13 hours', (ARRAY['ok', 'glad', 'sad'])[i % 3 + 1]::mood, i % 10 FROM generate_series(1, 300) i;
CREATE INDEX b_a ON b (a_id);
CREATE INDEX b_a_v ON b (a_id, v);
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND b.v > a.n);
--> 1,2,3,4,6,7,8,9,11,12,13,14,16,17,19,22,23,24,26,27,28,31,33,34,36,37,38,39,41,42,43,44,47,48,49,51,52,53,54,56,57,58,59,61,62,63,64,66,67,68,71,72,73,74,76,77,78,79,81,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND b.v > a.n);
--> 5,10,15,18,20,21,25,29,30,32,35,40,45,46,50,55,60,65,69,70,75,80,83,84,85,86,87,88,89,90
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND v > n);
--> 5,10,15,18,20,21,25,29,30,32,35,40,45,46,50,55,60,65,69,70,75,80,83,84,85,86,87,88,89,90
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND b.t = 'k' || a.n % 17 AND v < 90);
--> 4,8,13,17,26,31,44,53,57,62,66,71
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND b.t <> a.t AND a.t <> 'k3' AND b.v BETWEEN a.n AND a.n + 20);
--> 1,2,4,8,9,11,13,17,19,23,28,34,37,39,41,43,49,54,56,61,63,64,67,71,73,74,76,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND (b.v < a.n - 30 OR b.v IS NULL));
--> 2,5,8,10,13,16,18,21,22,23,24,29,32,37,40,42,43,44,45,46,48,53,56,59,64,66,67,68,69,77,80
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND a.n IS NULL AND b.v IS NOT NULL);
--> 5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND NOT (b.v > a.n));
--> 3,7,8,9,11,12,14,16,17,18,19,21,22,23,27,29,31,32,33,34,36,38,39,42,43,44,46,51,53,56,57,58,59,62,63,64,66,67,68,69,77,78,79,81,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND (b.v > a.n) IS NULL);
--> 2,5,8,10,13,15,16,18,20,21,24,25,29,30,32,35,37,40,45,48,50,53,55,56,60,64,65,69,70,75,77,80
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND b.v IN (a.n, a.n + 1, a.id));
--> 9,13,25,37,50,61
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND b.r > a.x);
--> 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,22,23,24,25,26,27,29,30,32,33,34,36,37,40,41,43,44,47,48,50,51,54,55,57,58,61,65,68
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND b.at < a.d);
--> 3,4,5,7,8,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,65,66,67,68,70,72,73,74,75,76,77,78,79,80,81,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND b.m > a.m);
--> 1,3,4,6,7,9,10,12,13,15,16,18,19,21,22,24,25,27,28,30,31,33,34,36,37,39,40,42,43,45,46,48,49,51,52,54,55,57,58,60,61,63,64,66,67,69,70,72,73,75,76,78,79,81,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND b.t = ANY (a.tags));
--> 6,9,13,14,17,21,25,27,28,34,35,36,42,46,49,50,57,59,63,64,67,71,72
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND b.t LIKE a.t || '%' AND "No" <> a.id % 10);
--> 1,5,12,16,27,38,59,60,65,70,71,76
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND CASE WHEN a.n > 20 THEN b.v > 50 ELSE b.v < 20 END);
--> 2,3,4,5,7,8,9,10,11,12,13,14,16,17,19,22,23,27,29,31,33,34,36,37,38,39,40,41,42,43,44,45,46,47,50,51,53,54,55,57,58,59,61,62,63,64,66,67,68,74,75,77,78,79,80,81,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND a.n > 30);
--> 11,12,13,14,16,17,18,19,21,22,23,34,36,37,38,39,41,42,43,44,46,57,58,59,61,62,63,64,66,67,68,69,81,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND b.v / (a.id - 95) >= 0);
--> 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,42,43,44,45,46,47,48,49,50,51,53,54,55,56,57,58,59,60,62,63,64,65,66,67,68,69,71,74,75,77,78,80
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND b.v / (a.id - 80) < -100);
--> ERROR 22012: division by zero
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.n AND b.v > a.id);
--> 1,2,3,4,6,7,8,9,11,12,13,14,16,17,18,19,21,22,24,26,27,28,29,31,32,36,37,38,39,41,43,44,46,47,48,49,51,52,53,54,56,57,58,59,61,62,63,64,66,67,68,69,72,74,81,82,87,88,89
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND b.id = a.b_id AND b.v > a.n);
--> NULL
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.t = a.t AND b.v > a.n + 60);
--> 1,2,3,4,6,7,8,9,11,24,26,27,28,29,31,32,33,34,47,48,49,51,52,53,54,56,57,58,71,72,73,74,76,77,78,79,81,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND (b.v, b.id) > (a.n, a.id));
--> 1,2,3,4,6,7,8,9,11,12,13,14,16,17,19,22,23,24,26,27,28,31,33,34,36,37,38,39,41,42,43,44,47,48,49,51,52,53,54,56,57,58,59,61,62,63,64,66,67,68,71,72,73,74,76,77,78,79,81,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b JOIN b c ON c.a_id = b.a_id AND c.id > b.id WHERE b.a_id = a.id AND c.v - b.v > a.n);
--> 1,2,3,4,7,8,9,11,14,16,17,22,28,31,33,36,38,42,43,47,49,52,53,54,56,57,58,59,62,66,67,71,72,73,74,76,77,79,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b, b c WHERE b.a_id = a.id AND c.v = b.v AND c.id <> b.id AND c.id > a.id AND b.id > a.n);
--> 1,2,3,4,6,7,8,9,11,12,13,14,16,17,18,19,21,22,23,24,26,27,28,29,31,33,34,36,37,38,39,41,42,43,44,46,47,48,49,51,52,53,54,56,57,58,59,61,62,63,64,66,67,68,69,71,72,73,74,76,77,78,79,81,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND b.v > (SELECT avg(c.v) + a.n FROM b c));
--> 1,2,3,4,6,7,11,14,24,26,27,28,31,33,38,47,48,49,51,52,53,54,57,62,71,72,73,74,76,77,78,79
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND EXISTS (SELECT 1 FROM b c WHERE c.a_id = b.v AND c.id > a.id AND c.v < b.id));
--> 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT b.v FROM b WHERE b.a_id = a.id AND b.v > a.n ORDER BY b.v LIMIT 1);
--> 1,2,3,4,6,7,8,9,11,12,13,14,16,17,19,22,23,24,26,27,28,31,33,34,36,37,38,39,41,42,43,44,47,48,49,51,52,53,54,56,57,58,59,61,62,63,64,66,67,68,71,72,73,74,76,77,78,79,81,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT count(*) FROM b WHERE b.a_id = a.id AND b.v > a.n);
--> 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM (SELECT a_id, v * 2 AS twice FROM b) q WHERE q.a_id = a.id AND q.twice < a.n);
--> 3,8,16,18,21,22,23,27,29,32,34,39,42,43,44,46,51,53,56,58,59,63,64,66,67,68,69,77,78,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM a b WHERE b.n = a.b_id AND b.id <> a.id AND b.t > a.t);
--> 1,3,11,12,13,14,16,17,19,21,22,23,24,27,33,34,36,43,44,46,47,48,49,54,56,57,58,59,62,66,67,68,69,71,73,77,87,88,89
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND b IS NOT NULL AND b.v <> a.n);
--> 1,2,3,4,6,7,8,9,11,12,13,14,16,17,18,19,21,22,23,24,26,27,28,29,31,32,33,34,36,37,38,39,41,42,43,44,46,47,48,49,51,52,53,54,56,57,58,59,61,62,63,64,66,67,68,69,71,72,73,74,76,77,78,79,81,82
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND a IS NOT NULL AND b.v <> a.n);
--> 1,2,3,4,6,7,8,9,11,12,13,14,16,17,18,19,21,22,23,24,26,27,28,29,31,32,33,34,36,37,38,39,41,42,43,44,46,47,48,49,51,52,53,54,56,57,58,59,61,62,63,64,66,67,68,69,71,72,73,74,76,77,78,79,81,82
SELECT count(*) FILTER (WHERE EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND b.v > a.n)), count(*) FILTER (WHERE NOT EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND b.v > a.n + 50)) FROM a;
--> 60|58
SELECT a.t, sum(CASE WHEN EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND b.v > a.n) THEN 1 ELSE 10 END) FROM a GROUP BY a.t ORDER BY a.t;
--> k0|26
--> k1|27
--> k10|53
--> k2|36
--> k3|35
--> k4|26
--> k5|26
--> k6|26
--> k7|44
--> k8|26
--> k9|35
SELECT count(*) FROM a LEFT JOIN b ON b.a_id = a.id AND EXISTS (SELECT 1 FROM b c WHERE c.a_id = a.id AND c.v > b.v);
--> 171
SELECT count(*), sum(b.v) FROM a JOIN b ON b.a_id = a.id AND b.v > a.n AND b.t <> a.t;
--> 121|7958
SELECT count(*), sum(b.v) FROM a LEFT JOIN b ON b.a_id = a.id AND b.v > a.n AND (b.t = 'k1' OR a.t = 'k2');
--> 98|1059
SELECT count(*), sum(b.v), sum(a.n) FROM a FULL JOIN b ON b.a_id = a.id AND b.v > a.n;
--> 330|13995|3951
SELECT count(*), sum(b.v), sum(a.n) FROM a RIGHT JOIN b ON b.a_id = a.id AND NOT b.v > a.n AND b.m < a.m;
--> 300|13995|1114
SELECT count(*) FROM b JOIN b c ON b.a_id = c.a_id AND b.id < c.id;
--> 314
SELECT count(*) FROM a JOIN b ON b.a_id = a.id AND b.v / (a.id - 20) > 1;
--> ERROR 22012: division by zero
DELETE FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND b.v > a.n);
SELECT count(*), sum(id) FROM a;
--> 60|2508
UPDATE b SET v = -1 WHERE EXISTS (SELECT 1 FROM a WHERE a.id = b.a_id AND a.n > b.v);
SELECT count(*), sum(id) FROM b WHERE v = -1;
--> 56|8812
CREATE TABLE twice (k INTEGER, n INTEGER, w BIGINT);
INSERT INTO twice SELECT i % 30, i, i FROM generate_series(1, 90) i;
SELECT count(*) FROM twice t WHERE EXISTS (SELECT 1 FROM twice b WHERE b.k = t.k AND b.ctid < t.ctid);
--> 60
SELECT count(*) FROM twice t WHERE NOT EXISTS (SELECT 1 FROM twice WHERE k = t.k AND ctid > t.ctid);
--> 30
SELECT count(*) FROM twice t WHERE EXISTS (SELECT 1 FROM twice b WHERE b.ctid = t.ctid AND b.n < t.n + t.k);
--> 87
SELECT count(*) FROM twice t WHERE EXISTS (SELECT 1 FROM twice b WHERE b.k = t.k AND b.w = b.tableoid::bigint AND b.n > t.n);
--> 0
SELECT count(*) FROM twice t WHERE EXISTS (SELECT 1 FROM a WHERE a.id = t.k AND a.tableoid <> t.tableoid AND a.n < t.n);
--> 41
DELETE FROM twice t WHERE EXISTS (SELECT 1 FROM twice b WHERE b.k = t.k AND b.ctid < t.ctid);
SELECT count(*), sum(n) FROM twice;
--> 30|465

CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER, t TEXT, x NUMERIC);
CREATE TABLE b (id INTEGER PRIMARY KEY, a_id INTEGER, v INTEGER, t TEXT, big BIGINT);
INSERT INTO a SELECT i, CASE WHEN i % 5 > 0 THEN i % 7 END, 'k' || i % 11, i / 2.0 FROM generate_series(1, 60) i;
INSERT INTO b SELECT i, CASE WHEN i % 9 > 0 THEN i * 7 % 83 END, i * 13 % 101, 'k' || i % 17, i % 40 FROM generate_series(1, 400) i;
CREATE INDEX b_a ON b (a_id, v);
CREATE VIEW recent AS SELECT * FROM b WHERE v > 30;
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(*) FROM b WHERE a_id = a.id) AS x FROM a) q;
--> 4,5,4,4,5,3,4,5,4,4,5,4,4,5,4,5,5,4,5,4,4,5,4,4,5,4,3,5,4,4,5,4,4,4,4,5,5,4,5,5,3,5,4,4,5,4,4,4,4,4,5,4,4,5,3,5,5,4,5,5
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(*) FROM b WHERE b.a_id = a.n AND v > 50) AS x FROM a) q;
--> 2,2,1,3,0,2,2,2,2,0,3,2,2,2,0,2,1,3,2,0,2,2,2,1,0,2,2,2,2,0,1,3,2,2,0,2,2,1,3,0,2,2,2,2,0,3,2,2,2,0,2,1,3,2,0,2,2,2,1,0
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT sum(v) + 1 FROM b WHERE a.id = a_id AND t <> 'k3' AND (v > 10 OR v IS NULL)) AS x FROM a) q;
--> 199,176,139,253,161,193,164,219,205,141,236,259,163,316,271,108,333,123,202,223,89,353,176,116,269,230,101,244,135,255,261,189,208,226,174,281,243,159,298,154,153,273,107,226,180,166,179,115,252,191,278,173,136,299,94,190,216,197,215,201
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT coalesce(max(v), -1) || 'x' FROM b WHERE a_id = a.id AND b.t = a.t) AS x FROM a) q;
--> -1x,-1x,-1x,-1x,9x,-1x,-1x,-1x,-1x,-1x,-1x,-1x,-1x,-1x,-1x,72x,-1x,-1x,-1x,-1x,-1x,-1x,-1x,-1x,-1x,85x,34x,-1x,-1x,-1x,-1x,43x,-1x,-1x,-1x,-1x,47x,97x,-1x,-1x,-1x,-1x,5x,-1x,-1x,-1x,-1x,9x,-1x,-1x,-1x,-1x,-1x,68x,-1x,-1x,-1x,-1x,72x,21x
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT v FROM b WHERE a_id = a.id ORDER BY b.v DESC, b.id LIMIT 1) AS x FROM a) q;
--> 92,83,69,92,78,96,82,73,96,82,100,91,77,100,86,72,95,49,99,90,76,99,85,76,94,85,66,89,80,98,89,75,93,84,70,93,79,97,88,74,97,83,69,87,78,69,87,73,96,82,100,91,77,100,54,77,95,86,72,95
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT v FROM b WHERE a_id = a.id ORDER BY v, b.id LIMIT 1) AS x FROM a) q;
--> 23,9,0,18,9,32,13,4,22,13,4,22,8,26,49,3,26,12,3,21,7,30,16,2,25,16,2,20,6,29,15,6,24,15,33,19,10,1,19,5,60,14,0,23,9,0,18,4,27,13,4,27,8,31,17,3,26,12,3,21
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT t FROM b WHERE b.id = a.id * 3) AS x FROM a) q;
--> k3,k6,k9,k12,k15,k1,k4,k7,k10,k13,k16,k2,k5,k8,k11,k14,k0,k3,k6,k9,k12,k15,k1,k4,k7,k10,k13,k16,k2,k5,k8,k11,k14,k0,k3,k6,k9,k12,k15,k1,k4,k7,k10,k13,k16,k2,k5,k8,k11,k14,k0,k3,k6,k9,k12,k15,k1,k4,k7,k10
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT t FROM b WHERE b.id = a.id * 3 LIMIT 1) AS x FROM a) q;
--> k3,k6,k9,k12,k15,k1,k4,k7,k10,k13,k16,k2,k5,k8,k11,k14,k0,k3,k6,k9,k12,k15,k1,k4,k7,k10,k13,k16,k2,k5,k8,k11,k14,k0,k3,k6,k9,k12,k15,k1,k4,k7,k10,k13,k16,k2,k5,k8,k11,k14,k0,k3,k6,k9,k12,k15,k1,k4,k7,k10
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT v FROM b WHERE a_id = a.id) AS x FROM a) q;
--> ERROR 21000: more than one row returned by a subquery used as an expression
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT v FROM b WHERE a_id = a.id AND big < 0) AS x FROM a) q;
--> -,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(*) FROM b WHERE big = a.x) AS x FROM a) q;
--> 0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10,0,10
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(*) FROM recent r WHERE r.a_id = a.id) AS x FROM a) q;
--> 2,3,3,3,4,3,2,4,2,3,4,3,3,4,4,3,4,2,4,3,2,4,2,3,3,3,2,3,2,3,3,3,2,3,4,3,4,2,4,3,3,4,2,3,3,3,2,2,3,3,4,3,2,5,1,3,4,2,4,3
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(*) FROM b JOIN b c ON c.a_id = b.a_id WHERE b.a_id = a.id AND c.v > 40) AS x FROM a) q;
--> 8,15,4,12,20,6,8,15,8,12,10,12,8,15,16,5,20,8,15,12,4,20,8,8,15,12,3,15,8,12,15,12,8,12,8,15,20,4,20,10,9,20,4,12,15,8,8,8,12,12,15,12,8,15,3,10,15,8,10,15
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(*) FROM b JOIN b c ON c.a_id = b.a_id AND c.v > a.id WHERE b.a_id = a.id) AS x FROM a) q;
--> 16,25,12,16,25,9,16,20,16,16,20,16,12,25,16,15,25,8,20,16,8,25,8,12,20,12,6,15,8,12,15,12,8,12,12,15,20,4,20,10,9,20,4,12,10,8,8,4,12,4,15,12,4,15,0,10,15,8,10,10
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(DISTINCT v) FILTER (WHERE v > 9) FROM b WHERE a_id = a.id) AS x FROM a) q;
--> 4,4,3,4,4,3,4,4,4,4,4,4,3,5,4,3,5,4,4,4,3,5,4,3,5,4,2,5,3,4,5,3,4,4,4,5,5,3,5,4,3,5,2,4,4,3,4,2,4,4,4,4,3,5,3,3,5,4,4,5
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT string_agg(t, ' ' ORDER BY b.id) FROM b WHERE a_id = a.id) AS x FROM a) q;
--> k12 k10 k8 k4,k7 k5 k3 k1 k16,k0 k15 k13 k11,k14 k12 k10 k6,k9 k7 k5 k3 k1,k2 k0 k15,k1 k16 k14 k12,k13 k11 k9 k7 k5,k8 k4 k2 k0,k3 k1 k16 k14,k15 k13 k11 k9 k7,k10 k6 k4 k2,k5 k3 k1 k16,k2 k0 k15 k13 k11,k14 k12 k8 k6,k9 k7 k5 k3 k1,k4 k2 k0 k15 k13,k16 k14 k10 k8,k11 k9 k7 k5 k3,k6 k4 k2 k0,k3 k1 k16 k12,k15 k13 k11 k9 k7,k8 k6 k4 k2,k5 k3 k1 k14,k0 k15 k13 k11 k9,k10 k8 k6 k4,k7 k5 k3,k4 k2 k0 k15 k13,k16 k12 k10 k8,k11 k9 k7 k5,k6 k4 k2 k0 k15,k1 k14 k12 k10,k13 k11 k9 k7,k8 k6 k4 k2,k5 k3 k16 k14,k0 k15 k13 k11 k9,k12 k10 k8 k6 k4,k7 k5 k1 k16,k2 k0 k15 k13 k11,k14 k12 k10 k8 k6,k9 k7 k3,k6 k4 k2 k0 k15,k16 k14 k12 k10,k13 k11 k9 k5,k8 k6 k4 k2 k0,k1 k16 k14 k12,k15 k13 k11 k7,k10 k8 k6 k4,k7 k3 k1 k16,k2 k0 k15 k13,k14 k12 k10 k8 k6,k9 k5 k3 k1,k4 k2 k0 k15,k16 k14 k12 k10 k8,k11 k7 k5,k8 k6 k4 k2 k0,k3 k1 k16 k14 k12,k15 k13 k9 k7,k10 k8 k6 k4 k2,k5 k3 k1 k16 k14
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT max(b.v + a.id) FROM b WHERE a_id = a.id) AS x FROM a) q;
--> 93,85,72,96,83,102,89,81,105,92,111,103,90,114,101,88,112,67,118,110,97,121,108,100,119,111,93,117,109,128,120,107,126,118,105,129,116,135,127,114,138,125,112,131,123,115,134,121,145,132,151,143,130,154,109,133,152,144,131,155
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(*) FROM b WHERE a_id = a.id AND EXISTS (SELECT 1 FROM a a2 WHERE a2.id = b.v)) AS x FROM a) q;
--> 3,3,2,2,3,1,3,3,3,2,3,2,3,2,2,4,2,4,2,3,3,1,3,2,3,2,2,4,3,1,3,2,2,2,2,3,3,3,3,4,1,3,2,3,4,1,3,3,1,3,2,3,3,2,3,3,3,2,3,3
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(*) FROM b WHERE a_id = a.id AND EXISTS (SELECT 1 FROM a a2 WHERE a2.id = b.v AND a2.n = a.n)) AS x FROM a) q;
--> 0,1,0,1,0,0,0,1,0,0,1,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,1,0,1,0,1,0,0,0,0,0,0,0,0,0,0,1,0,1,0,1,0,1,0,0,0,1,0,0,0,0,0,0,1,0
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT min(v) FROM b WHERE a_id = a.id AND v / (a_id - 70) >= 0) AS x FROM a) q;
--> 23,9,0,18,9,32,13,4,22,13,4,22,8,26,49,3,26,12,3,21,7,30,16,2,25,16,2,20,6,29,15,6,24,15,33,19,10,1,19,5,-,14,0,23,9,0,18,4,-,13,4,-,8,-,-,3,-,-,3,-
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT min(v) FROM b WHERE a_id = a.id AND v / (a_id - 50) >= 0) AS x FROM a) q;
--> ERROR 22012: division by zero
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(*) FROM (SELECT * FROM b WHERE v > 20) q WHERE q.a_id = a.id) AS x FROM a) q;
--> 4,3,3,3,4,3,2,4,4,3,4,4,3,5,4,3,5,2,4,4,2,5,3,3,5,3,2,4,2,4,3,3,4,3,4,4,4,3,4,3,3,4,2,4,3,3,3,2,4,3,4,4,2,5,2,3,5,2,4,5
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT sum(z) FROM unnest(ARRAY[a.id, 2]) z WHERE z = a.id) AS x FROM a) q;
--> 1,4,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT row_number() OVER (ORDER BY v) FROM b WHERE a_id = a.id LIMIT 1) AS x FROM a) q;
--> 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(*) FROM b WHERE a_id = a.id HAVING count(*) > 1) AS x FROM a) q;
--> 4,5,4,4,5,3,4,5,4,4,5,4,4,5,4,5,5,4,5,4,4,5,4,4,5,4,3,5,4,4,5,4,4,4,4,5,5,4,5,5,3,5,4,4,5,4,4,4,4,4,5,4,4,5,3,5,5,4,5,5
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(*) FROM b WHERE a_id = a.id AND v > 20 GROUP BY a_id) AS x FROM a) q;
--> 4,3,3,3,4,3,2,4,4,3,4,4,3,5,4,3,5,2,4,4,2,5,3,3,5,3,2,4,2,4,3,3,4,3,4,4,4,3,4,3,3,4,2,4,3,3,3,2,4,3,4,4,2,5,2,3,5,2,4,5
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(*) FROM b WHERE a_id > a.id) AS x FROM a) q;
--> 348,343,339,335,330,327,323,318,314,310,305,301,297,292,288,283,278,274,269,265,261,256,252,248,243,239,236,231,227,223,218,214,210,206,202,197,192,188,183,178,175,170,166,162,157,153,149,145,141,137,132,128,124,119,116,111,106,102,97,92
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT DISTINCT t FROM b WHERE b.id = a.id) AS x FROM a) q;
--> k1,k2,k3,k4,k5,k6,k7,k8,k9,k10,k11,k12,k13,k14,k15,k16,k0,k1,k2,k3,k4,k5,k6,k7,k8,k9,k10,k11,k12,k13,k14,k15,k16,k0,k1,k2,k3,k4,k5,k6,k7,k8,k9,k10,k11,k12,k13,k14,k15,k16,k0,k1,k2,k3,k4,k5,k6,k7,k8,k9
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(*) FROM b WHERE lower(b.t) = lower(a.t)) AS x FROM a) q;
--> 24,24,24,24,24,24,24,24,24,23,23,24,24,24,24,24,24,24,24,24,23,23,24,24,24,24,24,24,24,24,24,23,23,24,24,24,24,24,24,24,24,24,23,23,24,24,24,24,24,24,24,24,24,23,23,24,24,24,24,24
SELECT string_agg(coalesce(x::text, '-'), ',' ORDER BY id) FROM (SELECT id, (SELECT count(*) FROM b WHERE a_id = a.id UNION ALL SELECT 1 WHERE a.id < 0) AS x FROM a) q;
--> 4,5,4,4,5,3,4,5,4,4,5,4,4,5,4,5,5,4,5,4,4,5,4,4,5,4,3,5,4,4,5,4,4,4,4,5,5,4,5,5,3,5,4,4,5,4,4,4,4,4,5,4,4,5,3,5,5,4,5,5
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND v > 90);
--> 1,4,6,9,11,12,14,17,19,22,25,30,33,36,38,41,49,51,52,54,57,60
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND v > 90);
--> 2,3,5,7,8,10,13,15,16,18,20,21,23,24,26,27,28,29,31,32,34,35,37,39,40,42,43,44,45,46,47,48,50,53,55,56,58,59
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id LIMIT 1);
--> 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE a_id = a.id LIMIT 1);
--> NULL
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id LIMIT 0);
--> NULL
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE a_id = a.id LIMIT 0);
--> 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.n);
--> 1,2,3,4,6,7,8,9,11,12,13,14,16,17,18,19,21,22,23,24,26,27,28,29,31,32,33,34,36,37,38,39,41,42,43,44,46,47,48,49,51,52,53,54,56,57,58,59
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE a_id = a.n);
--> 5,10,15,20,25,30,35,40,45,50,55,60
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT FROM b WHERE a_id = a.id AND v > a.n * 10);
--> 1,2,3,4,6,7,8,9,11,12,13,14,16,17,18,19,21,22,23,24,26,27,28,29,31,32,33,34,36,37,38,39,41,42,43,44,46,47,48,49,51,52,53,54,56,57,58,59
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE NOT EXISTS (SELECT FROM b WHERE a_id = a.id AND v > a.n * 10);
--> 5,10,15,20,25,30,35,40,45,50,55,60
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT count(*) FROM b WHERE a_id = a.id);
--> 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE NOT EXISTS (SELECT count(*) FROM b WHERE a_id = a.id);
--> NULL
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id GROUP BY t HAVING count(*) > 1);
--> NULL
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE a_id = a.id GROUP BY t HAVING count(*) > 1);
--> 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id OFFSET 4);
--> 2,5,8,11,14,16,17,19,22,25,28,31,36,37,39,40,42,45,51,54,56,57,59,60
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE a_id = a.id OFFSET 4);
--> 1,3,4,6,7,9,10,12,13,15,18,20,21,23,24,26,27,29,30,32,33,34,35,38,41,43,44,46,47,48,49,50,52,53,55,58
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND b.t = a.t);
--> 5,16,26,27,32,37,38,43,48,54,59,60
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND b.t = a.t);
--> 1,2,3,4,6,7,8,9,10,11,12,13,14,15,17,18,19,20,21,22,23,24,25,28,29,30,31,33,34,35,36,39,40,41,42,44,45,46,47,49,50,51,52,53,55,56,57,58
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT generate_series(1, v - 50) FROM b WHERE a_id = a.id);
--> 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE NOT EXISTS (SELECT generate_series(1, v - 50) FROM b WHERE a_id = a.id);
--> 18
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE (a_id, big) = (a.id, a.n));
--> 31,41,44,52
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE (a_id, big) = (a.id, a.n));
--> 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,32,33,34,35,36,37,38,39,40,42,43,45,46,47,48,49,50,51,53,54,55,56,57,58,59,60
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND b.v = (SELECT max(v) FROM b c WHERE c.a_id = b.a_id AND c.v < 60));
--> 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND b.v = (SELECT max(v) FROM b c WHERE c.a_id = b.a_id AND c.v < 60));
--> 41
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND b.v > (SELECT max(c.v) - a.id FROM b c));
--> 6,9,11,12,14,15,17,19,20,22,23,25,26,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE id > 7 AND EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND EXISTS (SELECT 1 FROM b c WHERE c.a_id = b.v AND c.v < a.id));
--> 9,10,12,13,16,17,19,20,21,22,23,24,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60
SELECT string_agg(id::text, ',' ORDER BY id) FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id AND b.v IN (SELECT a.n FROM b c WHERE c.a_id = b.a_id));
--> 11,59
WITH q AS MATERIALIZED (SELECT * FROM b WHERE v > 20) SELECT string_agg((SELECT count(*) FROM q WHERE q.a_id = a.id)::text, ',' ORDER BY id) FROM a;
--> 4,3,3,3,4,3,2,4,4,3,4,4,3,5,4,3,5,2,4,4,2,5,3,3,5,3,2,4,2,4,3,3,4,3,4,4,4,3,4,3,3,4,2,4,3,3,3,2,4,3,4,4,2,5,2,3,5,2,4,5
UPDATE a SET n = (SELECT count(*) FROM b WHERE a_id = a.id);
SELECT string_agg(n::text, ',' ORDER BY id) FROM a;
--> 4,5,4,4,5,3,4,5,4,4,5,4,4,5,4,5,5,4,5,4,4,5,4,4,5,4,3,5,4,4,5,4,4,4,4,5,5,4,5,5,3,5,4,4,5,4,4,4,4,4,5,4,4,5,3,5,5,4,5,5
DELETE FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE a_id = a.id AND v < 60);
SELECT string_agg(n::text, ',' ORDER BY id) FROM a;
--> 4,5,4,4,5,3,4,5,4,4,5,4,4,5,4,5,5,4,5,4,4,5,4,4,5,4,3,5,4,4,5,4,4,4,4,5,5,4,5,5,5,4,4,5,4,4,4,4,4,5,4,4,5,3,5,5,4,5,5
DELETE FROM b;
SELECT count(*) FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE a_id = a.id);
--> 59

-- Rows as values: ROW(...), and what takes them.
SELECT ROW(1, 'a b', NULL, true, 1.50), (1, 2), ROW(ARRAY[1, 2], '');
--> (1,"a b",,t,1.50)|(1,2)|("{1,2}","")
SELECT ROW('2026-01-01'::date, '1 day'::interval, 'a"b', 'c\d', '(x)');
--> (2026-01-01,"1 day","a""b","c\\d","(x)")
SELECT ROW(1, NULL) IS NULL, ROW(NULL, NULL) IS NULL, ROW(1, 2) IS NOT NULL,
  ROW(1, NULL) IS NOT NULL, ROW(NULL) IS NOT NULL;
--> f|t|t|f|f
SELECT ROW(1, 2) = ROW(1, 2), (1, NULL) = (1, NULL), (1, NULL) = (2, NULL),
  (1, 2) < (1, 3), (1, NULL) < (2, 0), (1, NULL) IS DISTINCT FROM (1, NULL),
  (1, 2) IS NOT DISTINCT FROM (1, 2), (1, NULL) IS DISTINCT FROM (NULL, 1);
--> t|NULL|f|t|t|f|t|t
SELECT (NULL, NULL) IS DISTINCT FROM NULL, ROW(NULL) IS DISTINCT FROM NULL;
--> t|t
SELECT (1, 2) IN ((1, 2), (3, 4)), (1, NULL) IN ((1, 2)), (1, 2) IN (SELECT 1, 2),
  (1, NULL) IN (SELECT 1, 2), (3, 2) NOT IN (SELECT 1, 2), ROW(1) IN (SELECT 1);
--> t|NULL|t|NULL|t|t
SELECT (1, 2) IN (SELECT 3, 4 UNION SELECT 1, 2), NOT (1, 2) IN (SELECT 1, NULL::int);
--> t|NULL
SELECT x FROM generate_series(1, 5) x
  WHERE (x, x + 1) IN (SELECT y, y + 1 FROM generate_series(2, 3) y);
--> 2
--> 3
SELECT x FROM generate_series(1, 5) x WHERE (x, 'a') IN ((2, 'a'), (3, 'b'));
--> 2
SELECT to_json(ROW(1, 'x')), to_jsonb(ROW(1, 'x')), row_to_json(ROW(1, ARRAY[1, 2], ROW(2, 3)));
--> {"f1":1,"f2":"x"}|{"f1": 1, "f2": "x"}|{"f1":1,"f2":[1,2],"f3":{"f1":2,"f2":3}}
SELECT row_to_json(ROW(1, ROW(2, 3)), true);
--> {"f1":1,
-->  "f2":{"f1":2,"f2":3}}
SELECT pg_typeof(ROW(1, 2)), ROW(1, 2)::text, 'x' || ROW(1, 2)::text;
--> record|(1,2)|x(1,2)
SELECT a FROM (VALUES (ROW(2, 1)), (ROW(1, 5)), (ROW(1, 2))) t (a) ORDER BY a;
--> (1,2)
--> (1,5)
--> (2,1)
SELECT ROW(x % 2, 1) AS k, count(*) FROM generate_series(1, 5) x GROUP BY 1 ORDER BY 1;
--> (0,1)|2
--> (1,1)|3
SELECT json_agg(ROW(x, 'a')), array_agg(ROW(x, 'a b')) FROM generate_series(1, 2) x;
--> [{"f1":1,"f2":"a"}, 
-->  {"f1":2,"f2":"a"}]|{"(1,\"a b\")","(2,\"a b\")"}
SELECT json_agg(ARRAY[x]), jsonb_agg(ARRAY[x]) FROM generate_series(1, 2) x;
--> [[1], 
-->  [2]]|[[1], [2]]
SELECT count(ROW(1, NULL)), count(ROW(NULL, NULL));
--> 1|1
SELECT CASE WHEN true THEN ROW(1, 2) END, coalesce(NULL, ROW(1, 2));
--> (1,2)|(1,2)
SELECT a FROM (SELECT 1 AS a, ROW(1, 2) AS r) q WHERE r = ROW(1, 2);
--> 1
SELECT q.a FROM (SELECT 1 AS a, ROW(1, 2) AS r) q JOIN (SELECT ROW(1, 2) AS r) p ON p.r = q.r;
--> 1
SELECT format('%s', ROW(1, 'a')), concat(ROW(1, 2), 'x'), length(ROW(1, 2)::text);
--> (1,a)|(1,2)x|5
SELECT ROW(1, 2) UNION SELECT ROW(1, 2) UNION ALL SELECT ROW(0, 5);
--> (1,2)
--> (0,5)
CREATE TABLE bad AS SELECT ROW(1, 2) AS r;
--> ERROR 42P16: column "r" has pseudo-type record

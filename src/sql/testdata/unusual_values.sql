CREATE TABLE t (n integer, m integer);
INSERT INTO t VALUES (1, 1), (1, 2), (2, 3), (2, 3), (3, NULL);
CREATE TYPE cty AS (a int, b text);
SELECT a.n FROM t a GROUP BY a.n HAVING (ROW(sum(a.m), 'x')::cty).a > 3 ORDER BY 1;
--> 2
SELECT a.n, ROW(count(*), 'x')::cty FROM t a GROUP BY a.n HAVING ROW(sum(a.m), 'x')::cty = ROW(3, 'x')::cty ORDER BY 1;
--> 1|(2,x)
SELECT ARRAY[NULL], pg_typeof(ARRAY[NULL]);
--> {NULL}|text[]
SELECT ARRAY[NULL, 1], ARRAY[[NULL], [NULL]];
--> {NULL,1}|{{NULL},{NULL}}
SELECT pg_typeof(x), pg_typeof(y), pg_typeof(z) FROM (SELECT NULL AS x, 'a' AS y, 1 AS z) q;
--> text|text|integer
SELECT round(1.5, -2147483648), length(round(1.5, 2147483647)::text), trunc(123.4, -2147483648), length(trunc(123.4, 2147483647)::text);
--> 0|16385|0|16387
SELECT round(150, -2), round(-250, -2), round(149.99, -2), round(0.5, -1), round(5, -1), trunc(-199, -2);
--> 200|-300|100|0|10|-100
SELECT round(12345678901234567890.5, -19), round(12345678901234567890.5, -20), round(52345678901234567890.5, -20);
--> 10000000000000000000|0|100000000000000000000

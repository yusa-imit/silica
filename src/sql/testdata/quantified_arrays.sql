-- `value op ANY (query)` and ALL compare the value with each row, also when a row is an array.
SELECT ARRAY['a b','','c'] > ARRAY[NULL]::text[];
--> f
SELECT ARRAY['a b','','c'] > ALL (SELECT ARRAY[NULL]::text[]);
--> f
SELECT ARRAY['a b','','c'] < ALL (SELECT ARRAY[NULL]::text[]);
--> t
SELECT ARRAY[1,2] > ALL (SELECT ARRAY[NULL]::int[]);
--> f
SELECT ARRAY[1,2] > ALL (SELECT ARRAY[1]::int[] UNION SELECT NULL);
--> NULL
SELECT ARRAY[1,2] > ANY (SELECT ARRAY[1]::int[] UNION SELECT NULL);
--> t
SELECT ARRAY[1,2] > ALL (SELECT NULL::int[]);
--> NULL
SELECT ARRAY[1] > ANY (SELECT '{0}'::int[] UNION ALL SELECT '{{1,2},{3,4}}');
--> t
SELECT '{1}' > ANY (SELECT '{0}'::int[]);
--> t
SELECT ARRAY[1,2] @> ANY (SELECT ARRAY[1]);
--> t
SELECT ARRAY[1,2] @> ALL (SELECT ARRAY[ARRAY[1,3]]);
--> f
SELECT ARRAY[1,2] < ANY (SELECT ARRAY[1,3] WHERE false);
--> f
SELECT ARRAY[1,2] < ALL (SELECT ARRAY[1,3] WHERE false);
--> t
SELECT 1 > ALL (SELECT ARRAY[0]);
--> ERROR 42883: operator does not exist: integer > integer[]
SELECT 3 > ALL (ARRAY[[0,1],[1,2]]), 3 > ALL (ARRAY[[0,1],[1,3]]);
--> t|f

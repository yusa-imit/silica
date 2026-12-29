SELECT int4range(1, 5) = 5;
--> ERROR 42883: operator does not exist: int4range = integer
SELECT int4range(1, 5) = int8range(1, 5);
--> ERROR 42883: operator does not exist: int4range = int8range
CREATE TABLE r (id int primary key, a int4range, n numrange NOT NULL DEFAULT '[0,1)', d daterange, t tstzrange, l int4range[]);
INSERT INTO r VALUES (1, '[1,5)', '[1.5,2.5)', '[2024-01-01,2024-02-01)', NULL, ARRAY[int4range(1,2), '[3,4)']);
INSERT INTO r (id, a) VALUES (2, 'empty'), (3, NULL), (4, '(,5)'), (5, '[2,)'), (6, int4range(1, 9)), (7, '[1,5]');
SELECT id, a, n, d, l FROM r ORDER BY a;
--> 2|empty|[0,1)|NULL|NULL
--> 4|(,5)|[0,1)|NULL|NULL
--> 1|[1,5)|[1.5,2.5)|[2024-01-01,2024-02-01)|{"[1,2)","[3,4)"}
--> 7|[1,6)|[0,1)|NULL|NULL
--> 6|[1,9)|[0,1)|NULL|NULL
--> 5|[2,)|[0,1)|NULL|NULL
--> 3|NULL|[0,1)|NULL|NULL
SELECT id FROM r WHERE a @> 4 ORDER BY id;
--> 1
--> 4
--> 5
--> 6
--> 7
SELECT id FROM r WHERE a && '[7,8)' ORDER BY id;
--> 5
--> 6
SELECT id FROM r WHERE a = '[1,6)';
--> 7
SELECT a, count(*) FROM r GROUP BY a ORDER BY a;
--> empty|1
--> (,5)|1
--> [1,5)|1
--> [1,6)|1
--> [1,9)|1
--> [2,)|1
--> NULL|1
SELECT DISTINCT lower(a) FROM r ORDER BY 1;
--> 1
--> 2
--> NULL
SELECT min(a), max(a) FROM r;
--> ERROR 42883: function min(int4range) does not exist
UPDATE r SET a = a * '[2,4)' WHERE id = 1 RETURNING a;
--> [2,4)
UPDATE r SET a = int4range(lower(a), 100) WHERE id = 5 RETURNING a;
--> [2,100)
SELECT l[1], l[2] @> 3, l @> ARRAY['[1,2)'::int4range] FROM r WHERE id = 1;
--> [1,2)|t|t
CREATE INDEX r_a ON r (a);
CREATE UNIQUE INDEX r_u ON r (a);
SELECT id FROM r WHERE a = '[2,100)';
--> 5
SELECT id FROM r WHERE a > '[1,5)' ORDER BY a;
--> 7
--> 6
--> 1
--> 5
INSERT INTO r (id, a) VALUES (9, '[2,100)');
--> ERROR 23505: duplicate key value violates unique constraint "r_u"
INSERT INTO r (id, a) VALUES (9, 5);
--> ERROR 42804: column "a" is of type int4range but expression is of type integer
INSERT INTO r (id, a) VALUES (9, int8range(1, 2));
--> ERROR 42804: column "a" is of type int4range but expression is of type int8range
INSERT INTO r (id, a) VALUES (9, 'x');
--> ERROR 22P02: malformed range literal: "x"
SELECT row_to_json(r) FROM r WHERE id = 1;
--> {"id":1,"a":"[2,4)","n":"[1.5,2.5)","d":"[2024-01-01,2024-02-01)","t":null,"l":["[1,2)","[3,4)"]}
SELECT to_jsonb(a), to_json(l) FROM r WHERE id = 1;
--> "[2,4)"|["[1,2)","[3,4)"]
SELECT a::text, 'a' || a::text, a || 'x' FROM r WHERE id = 1;
--> [2,4)|a[2,4)|[2,4)x
SELECT a::text::int4range = a FROM r WHERE id = 1;
--> t
SELECT '{"[1,2)",empty,NULL}'::int4range[];
--> {"[1,2)",empty,NULL}
SELECT array_agg(a ORDER BY id) FROM r;
--> {"[2,4)",empty,NULL,"(,5)","[2,100)","[1,9)","[1,6)"}
SELECT CASE WHEN id = 1 THEN a ELSE 'empty' END, coalesce(a, '[1,1]') FROM r ORDER BY id;
--> [2,4)|[2,4)
--> empty|empty
--> empty|[1,2)
--> empty|(,5)
--> empty|[2,100)
--> empty|[1,9)
--> empty|[1,6)
SELECT a FROM r WHERE id < 3 UNION SELECT '[77,78)' ORDER BY 1;
--> empty
--> [2,4)
--> [77,78)
SELECT * FROM (VALUES ('[1,2)'::int4range), ('[3,4)')) AS v (x);
--> [1,2)
--> [3,4)
SELECT int4range(1, 2) IN ('[1,2)', '[3,4)'), int4range(1, 2) = ANY (ARRAY['[1,2)'::int4range]);
--> t|t
SELECT int4range(1, 2) IS NULL, 'empty'::int4range IS NOT NULL, NULL::int4range IS NULL;
--> f|t|t
SELECT int4range(1, 2) BETWEEN '[0,1)' AND '[5,6)';
--> t
SELECT a::int8range FROM r;
--> ERROR 42846: cannot cast type int4range to int8range
SELECT 5::int4range;
--> ERROR 42846: cannot cast type integer to int4range
SELECT int4range(1, 2)::int;
--> ERROR 42846: cannot cast type int4range to integer
SELECT CAST('[1,2)' AS int4range);
--> [1,2)
SELECT '[2024-01-01,2024-12-31]'::daterange @> '2024-05-05'::date, '[2024-01-01,2024-12-31]'::daterange @> CURRENT_DATE;
--> t|f
SELECT '[2024-01-01,2024-12-31]'::daterange @> '2024-05-05';
--> ERROR 22P02: malformed range literal: "2024-05-05"
SELECT upper(d) - lower(d) FROM r WHERE id = 1;
--> 31
SELECT '[2024-01-01,infinity]'::daterange, '[-infinity,infinity]'::daterange, '[2024-01-01,infinity)'::daterange;
--> [2024-01-01,infinity]|[-infinity,infinity]|[2024-01-01,infinity)
SELECT column_name, data_type, udt_name FROM information_schema.columns WHERE table_name = 'r' ORDER BY ordinal_position;
--> id|integer|int4
--> a|int4range|int4range
--> n|numrange|numrange
--> d|daterange|daterange
--> t|tstzrange|tstzrange
--> l|ARRAY|_int4range
SELECT pg_get_expr(adbin, adrelid) FROM pg_attrdef;
--> '[0,1)'::numrange
ALTER TABLE r ALTER COLUMN a TYPE text;
SELECT a FROM r ORDER BY id LIMIT 2;
--> [2,4)
--> empty
ALTER TABLE r ALTER COLUMN a TYPE int4range USING a::int4range;
SELECT a FROM r ORDER BY id LIMIT 2;
--> [2,4)
--> empty
SELECT hashtext('x') IS NOT NULL;
--> t
SELECT r1.id, r2.id FROM r r1 JOIN r r2 ON r1.a && r2.a AND r1.id < r2.id ORDER BY 1, 2;
--> 1|4
--> 1|5
--> 1|6
--> 1|7
--> 4|5
--> 4|6
--> 4|7
--> 5|6
--> 5|7
--> 6|7
SELECT r1.id, r2.id FROM r r1 JOIN r r2 ON r1.a = r2.a ORDER BY 1, 2;
--> 1|1
--> 2|2
--> 4|4
--> 5|5
--> 6|6
--> 7|7

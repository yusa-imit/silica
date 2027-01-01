SELECT '{}'::int4multirange, '{[1,3),[5,7)}'::int4multirange, '{[5,7),[1,3),[2,4)}'::int4multirange, '{[1,3),[3,7)}'::int4multirange, '{empty,[1,2)}'::int4multirange;
--> {}|{[1,3),[5,7)}|{[1,4),[5,7)}|{[1,7)}|{[1,2)}
SELECT '{[1.5,2),(2,3]}'::nummultirange, ' { [1.5,2) , [2,3] } '::nummultirange;
--> {[1.5,2),(2,3]}|{[1.5,3]}
SELECT '{[2024-01-01,2024-01-05),[2024-02-01,)}'::datemultirange;
--> {[2024-01-01,2024-01-05),[2024-02-01,)}
SELECT '[1,3)'::int4multirange;
--> ERROR 22P02: malformed multirange literal: "[1,3)"
SELECT '{1,3}'::int4multirange;
--> ERROR 22P02: malformed multirange literal: "{1,3}"
SELECT '{[1,3)'::int4multirange;
--> ERROR 22P02: malformed multirange literal: "{[1,3)"
SELECT '{[1,3'::int4multirange;
--> ERROR 22P02: malformed multirange literal: "{[1,3"
SELECT '{[1,3)} x'::int4multirange;
--> ERROR 22P02: malformed multirange literal: "{[1,3)} x"
SELECT '{[1,3) [4,5)}'::int4multirange;
--> ERROR 22P02: malformed multirange literal: "{[1,3) [4,5)}"
SELECT '{,}'::int4multirange;
--> ERROR 22P02: malformed multirange literal: "{,}"
SELECT '{[1,3),}'::int4multirange;
--> ERROR 22P02: malformed multirange literal: "{[1,3),}"
SELECT '{[3,1)}'::int4multirange;
--> ERROR 22000: range lower bound must be less than or equal to range upper bound
SELECT '{"[1,3)"}'::int4multirange;
--> ERROR 22P02: malformed multirange literal: "{"[1,3)"}"
SELECT int4multirange(), int4multirange(int4range(1, 3)), int4multirange(int4range(5, 7), '[1,3)', 'empty');
--> {}|{[1,3)}|{[1,3),[5,7)}
SELECT int4multirange(NULL);
--> NULL
SELECT int4multirange(int8range(1, 2));
--> ERROR 42883: function int4multirange(int8range) does not exist
SELECT multirange(int4range(1, 3)), multirange('empty'::int4range), int4range(1, 3)::int4multirange;
--> {[1,3)}|{}|{[1,3)}
SELECT lower('{[1,3),[5,7)}'::int4multirange), upper('{[1,3),[5,7)}'::int4multirange), isempty('{}'::int4multirange), lower_inf('{(,3)}'::int4multirange), upper_inc('{[1,3]}'::nummultirange);
--> 1|7|t|t|t
SELECT range_merge('{[1,3),[5,7)}'::int4multirange), range_merge('{}'::int4multirange);
--> [1,7)|empty
SELECT '{[1,3),[5,7)}'::int4multirange @> 2, '{[1,3),[5,7)}'::int4multirange @> 4, 6 <@ '{[1,3),[5,7)}'::int4multirange;
--> t|f|t
SELECT '{[1,3),[5,7)}'::int4multirange @> int4range(5, 6), '{[1,3),[5,7)}'::int4multirange @> int4range(2, 6), int4range(1, 9) @> '{[1,3),[5,7)}'::int4multirange, int4range(1, 6) @> '{[1,3),[5,7)}'::int4multirange;
--> t|f|t|f
SELECT '{[1,3),[5,7)}'::int4multirange @> '{[1,2),[6,7)}', '{[1,3),[5,7)}'::int4multirange <@ '{[1,9)}';
--> t|t
SELECT '{[1,3),[5,7)}'::int4multirange && int4range(3, 5), '{[1,3),[5,7)}'::int4multirange && int4range(3, 6), int4range(3, 6) && '{[1,3),[5,7)}'::int4multirange, '{[1,3)}'::int4multirange && '{[2,3)}';
--> f|t|t|t
SELECT '{[1,3),[5,7)}'::int4multirange << int4range(7, 9), int4range(0, 1) << '{[1,3),[5,7)}'::int4multirange, '{[1,3),[5,7)}'::int4multirange >> int4range(0, 1), '{[1,3)}'::int4multirange << '{[5,6)}';
--> t|t|t|t
SELECT '{[1,3),[5,7)}'::int4multirange &< int4range(6, 7), '{[1,3),[5,7)}'::int4multirange &> int4range(1, 2), '{[1,3)}'::int4multirange -|- int4range(3, 4), '{[1,3)}'::int4multirange -|- '{[3,4)}', '{[1,3)}'::int4multirange -|- '{[4,5)}';
--> t|t|t|t|f
SELECT '{[1,3),[5,7)}'::int4multirange + '{[2,5)}', '{[1,3),[5,7)}'::int4multirange * '{[2,6)}', '{[1,9)}'::int4multirange - '{[2,3),[5,6)}', '{[1,3),[5,7)}'::int4multirange - '{[0,2),[6,9)}';
--> {[1,7)}|{[2,3),[5,6)}|{[1,2),[3,5),[6,9)}|{[2,3),[5,6)}
SELECT '{[1,3)}'::int4multirange + int4range(1, 2);
--> ERROR 42883: operator does not exist: int4multirange + int4range
SELECT '{[1,3)}'::int4multirange = '{[1,2]}', '{[1,3)}'::int4multirange < '{[1,3),[5,6)}', '{}'::int4multirange < '{[1,2)}';
--> t|t|t
SELECT '{[1,3)}'::int4multirange = int4range(1, 3);
--> ERROR 42883: operator does not exist: int4multirange = int4range
SELECT '{[1,3)}'::int4multirange::int4range;
--> ERROR 42846: cannot cast type int4multirange to int4range
SELECT pg_typeof('{[1,3)}'::int4multirange), pg_typeof(range_merge('{[1,3)}'::int4multirange)), pg_typeof(int4range(1,2)::int4multirange), pg_typeof(lower('{[1,3)}'::datemultirange));
--> ERROR 22007: invalid input syntax for type date: "1"
CREATE TABLE m (id int, a int4multirange, t tstzmultirange);
INSERT INTO m VALUES (1, '{[1,3),[5,7)}', '{}'), (2, '{}', NULL), (3, NULL, tstzmultirange(tstzrange('2024-01-01', '2024-01-02')));
SELECT id, a FROM m ORDER BY a;
--> 2|{}
--> 1|{[1,3),[5,7)}
--> 3|NULL
SELECT id FROM m WHERE a @> 6;
--> 1
SELECT id, upper(t) IS NULL FROM m ORDER BY id;
--> 1|t
--> 2|t
--> 3|f
SELECT unnest('{[1,3),[5,7)}'::int4multirange);
--> [1,3)
--> [5,7)
SELECT * FROM unnest('{[1,3),[5,7)}'::int4multirange) AS r;
--> [1,3)
--> [5,7)
SELECT id, r FROM m, unnest(a) r ORDER BY 2;
--> 1|[1,3)
--> 1|[5,7)
SELECT id, lower(r) FROM m CROSS JOIN LATERAL unnest(a) AS r ORDER BY 2;
--> 1|1
--> 1|5
SELECT range_agg(r) FROM (VALUES (int4range(1, 3)), (int4range(2, 5)), (int4range(7, 9)), (NULL), ('empty')) AS v (r);
--> {[1,5),[7,9)}
SELECT range_intersect_agg(r) FROM (VALUES (int4range(1, 3)), (int4range(2, 5)), (NULL)) AS v (r);
--> [2,3)
SELECT range_agg(a), range_intersect_agg(a) FROM m;
--> {[1,3),[5,7)}|{}
SELECT range_agg(r) FROM (SELECT int4range(1, 2) AS r) q WHERE false;
--> NULL
SELECT pg_typeof(range_agg(int4range(1, 2))), pg_typeof(range_intersect_agg(int4range(1, 2)));
--> int4multirange|int4range
SELECT id, range_agg(a) OVER (ORDER BY id) FROM m ORDER BY id;
--> 1|{[1,3),[5,7)}
--> 2|{[1,3),[5,7)}
--> 3|{[1,3),[5,7)}
SELECT range_agg(id) FROM m;
--> ERROR 42883: function range_agg(integer) does not exist
SELECT int8multirange(VARIADIC ARRAY[int8range(1,3), int8range(2,5), int8range(7,8)]);
--> {[1,5),[7,8)}
SELECT int8multirange(VARIADIC NULL);
--> NULL
SELECT int8multirange(VARIADIC NULL::int8range[]);
--> NULL
SELECT int8multirange(VARIADIC ARRAY[int8range(1,3), NULL]);
--> ERROR 22004: multirange values cannot contain null members
SELECT int8multirange(VARIADIC ARRAY[1, 2]);
--> ERROR 42883: function int8multirange(integer[]) does not exist
SELECT int8multirange(VARIADIC ARRAY[int4range(1,3)]);
--> ERROR 42883: function int8multirange(int4range[]) does not exist
SELECT int8multirange(int8range(1,2), VARIADIC ARRAY[int8range(5,6)]);
--> ERROR 42883: function int8multirange(int8range, int8range[]) does not exist
SELECT datemultirange(VARIADIC ARRAY[daterange('2024-01-01', '2024-02-01')]), nummultirange(VARIADIC ARRAY['[1,2]'::numrange]);
--> {[2024-01-01,2024-02-01)}|{[1,2]}

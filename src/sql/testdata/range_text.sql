SELECT int4range('[1,3)');
--> [1,3)
SELECT int4multirange('{[1,2)}');
--> {[1,2)}
SELECT int4multirange('[1,2)');
--> ERROR 22P02: malformed multirange literal: "[1,2)"
SELECT daterange('infinity', NULL), daterange('-infinity', 'infinity'), daterange(NULL, 'infinity', '[]'), '[-infinity,infinity]'::daterange, '[2024-01-01,infinity]'::tsrange;
--> [infinity,)|[-infinity,infinity)|(,infinity]|[-infinity,infinity]|["2024-01-01 00:00:00",infinity]
SELECT daterange('2024-01-01', 'infinity') = daterange('2024-01-01', NULL), upper_inf(daterange('2024-01-01', 'infinity')), upper(daterange('2024-01-01', 'infinity'));
--> f|f|infinity
SELECT '[2024-01-01 10:00:00.1234567,2024-01-01 11:00)'::tsrange;
--> ["2024-01-01 10:00:00.123457","2024-01-01 11:00:00")
SELECT '["2024-01-01 10:00","2024-01-01 11:00")'::tsrange, '["1","2")'::int4range, '[ 1 , 2 )'::int4range, '[1,2) '::int4range, '  [1,2)'::int4range;
--> ["2024-01-01 10:00:00","2024-01-01 11:00:00")|[1,2)|[1,2)|[1,2)|[1,2)
SELECT '["a""b",)'::int4range;
--> ERROR 22P02: invalid input syntax for type integer: "a"b"
SELECT '[1\2,)'::int4range;
--> [12,)
SELECT '[1,2'::int4range;
--> ERROR 22P02: malformed range literal: "[1,2"
SELECT '1,2)'::int4range;
--> ERROR 22P02: malformed range literal: "1,2)"
SELECT '[1)'::int4range;
--> ERROR 22P02: malformed range literal: "[1)"
SELECT '[1,2,3)'::int4range;
--> ERROR 22P02: malformed range literal: "[1,2,3)"
SELECT '[1,2)x'::int4range;
--> ERROR 22P02: malformed range literal: "[1,2)x"
SELECT 'EMPTY'::int4range, ' empty '::int4range;
--> empty|empty
SELECT 'emptyx'::int4range;
--> ERROR 22P02: malformed range literal: "emptyx"
SELECT ''::int4range;
--> ERROR 22P02: malformed range literal: ""
SELECT '[,]'::int4range, '(,)'::int4range, '["",)'::numrange;
--> ERROR 22P02: invalid input syntax for type numeric: ""
SELECT '[1,1)'::int4range, '(1,2)'::int4range, '(1,3)'::int4range, '[1,1]'::numrange, '(1,1]'::numrange;
--> empty|empty|[2,3)|[1,1]|empty
SELECT '[2147483647,2147483647]'::int4range;
--> ERROR 22003: integer out of range
SELECT '[9223372036854775806,9223372036854775806]'::int8range;
--> [9223372036854775806,9223372036854775807)
SELECT '[1,99999999999)'::int4range;
--> ERROR 22003: value "99999999999" is out of range for type integer
SELECT '[1.50,2.500]'::numrange, numrange(1.50, 2.5) = numrange(1.5, 2.50);
--> [1.50,2.500]|t
SET timezone = 'America/New_York';
SELECT '[2024-01-01,2024-07-01)'::tstzrange;
--> ["2024-01-01 00:00:00-05","2024-07-01 00:00:00-04")
SELECT tstzrange('2024-01-01', '2024-07-01') @> '2024-07-01 00:00-04'::timestamptz;
--> f
SELECT lower('[2024-01-01,2024-07-01)'::tstzrange) AT TIME ZONE 'UTC';
--> 2024-01-01 05:00:00
SELECT int4range(1, 5) << int4range(5, 9), int4range(1, 5) << int4range(4, 9), 'empty'::int4range << int4range(4, 9), int4range(4, 9) >> int4range(1, 4);
--> t|f|f|t
SELECT int4range(1, 5) -|- int4range(5, 9), numrange(1, 5, '[]') -|- numrange(5, 9), numrange(1, 5) -|- numrange(5, 9), numrange(1, 5) -|- numrange(5, 9, '()'), 'empty'::int4range -|- int4range(1, 2);
--> t|f|t|f|f
SELECT int4range(1, 5) &< int4range(3, 5), int4range(1, 5) &> int4range(1, 3), int4range(NULL, 5) &> int4range(1, 3);
--> t|t|f
SELECT int4range(1, 5) - int4range(3, 9), int4range(1, 5) - int4range(0, 3), int4range(1, 5) - int4range(7, 9), int4range(1, 5) - 'empty', int4range(1, 5) - int4range(0, 9);
--> [1,3)|[3,5)|[1,5)|[1,5)|empty
SELECT int4range(1, 5) + int4range(5, 9), int4range(1, 5) + 'empty', 'empty'::int4range + 'empty', int4range(1, 5) + int4range(NULL, 3);
--> [1,9)|[1,5)|empty|(,5)
SELECT NULL::int4range @> 3, int4range(1, 3) @> NULL::int, int4range(1, 3) && NULL, int4range(1, 3) + NULL;
--> NULL|NULL|NULL|NULL
SELECT 3 <@ int4range(1, 5), '3' <@ int4range(1, 5);
--> ERROR 22P02: malformed range literal: "3"
SELECT now() <@ tstzrange(now() - interval '1 hour', now() + interval '1 hour');
--> t
SELECT now() <@ tstzrange(NULL, NULL), current_date <@ daterange(current_date, NULL);
--> t|t
SELECT int4range(NULL, 5) < int4range(1, 5), int4range(1, NULL) > int4range(1, 5), int4range(1, 5) < int4range(1, 6), int4range(1, 5, '()') > int4range(1, 5);
--> t|t|t|t
SELECT r FROM (VALUES ('[1,5)'::int4range), ('(,5)'), ('[1,)'), ('empty'), ('(,)'), (NULL), ('[0,2)')) v (r) ORDER BY r;
--> empty
--> (,5)
--> (,)
--> [0,2)
--> [1,5)
--> [1,)
--> NULL
SELECT m FROM (VALUES ('{[1,5)}'::int4multirange), ('{(,5)}'), ('{[1,5),[7,8)}'), ('{}'), ('{(,)}'), (NULL), ('{[0,2)}')) v (m) ORDER BY m DESC NULLS LAST;
--> {[1,5),[7,8)}
--> {[1,5)}
--> {[0,2)}
--> {(,)}
--> {(,5)}
--> {}
--> NULL
SELECT int4multirange(int4range(1, 3), int4range(2, 5), int4range(NULL, 0));
--> {(,0),[1,5)}
SELECT nummultirange(numrange(1, 2), numrange(2, 3)), nummultirange(numrange(1, 2), numrange(2, 3, '()'));
--> {[1,3)}|{[1,2),(2,3)}
SELECT int4multirange(int4range(1, 2), NULL);
--> ERROR 22004: multirange values cannot contain null members
SELECT range_agg(DISTINCT r), range_agg(r ORDER BY r DESC), range_agg(r) FILTER (WHERE lower(r) > 1) FROM (VALUES (int4range(1, 2)), (int4range(2, 3))) v (r);
--> {[1,3)}|{[1,3)}|{[2,3)}
SELECT -'[1,2)'::int4range;
--> ERROR 42883: operator does not exist: - int4range
SELECT '[1,2)'::int4range::text = '[1,2)', '{[1,2)}'::int4multirange::text, int4range(1, 2)::char(3);
--> t|{[1,2)}|[1,
SELECT count(*) FROM pg_type WHERE typtype IN ('r', 'm');
--> 12
SELECT upper(int4range(1, 5)) - 1, lower(numrange(1.5, 2)) * 2, lower(int8range(5000000000, NULL)) + 1;
--> 4|3.0|5000000001
SELECT format('%s', int4range(1, 5)), format('%L', daterange('2024-01-01', '2024-01-05'));
--> [1,5)|'[2024-01-01,2024-01-05)'
SELECT int4range(a, b) FROM (VALUES (1, 5), (NULL, 3), (4, NULL)) v (a, b);
--> [1,5)
--> (,3)
--> [4,)
SELECT int4range(a, b) FROM (VALUES (5, 1)) v (a, b);
--> ERROR 22000: range lower bound must be less than or equal to range upper bound
SELECT concat_ws(' to ', lower(int4range(1, 5)), upper(int4range(1, 5)));
--> 1 to 5

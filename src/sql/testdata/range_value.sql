SELECT '[1,5)'::int4range, '[1,5]'::int4range, '(1,5]'::int4range, '(1,2)'::int4range, 'empty'::int4range, '(,5]'::int4range, '[,]'::int4range;
--> [1,5)|[1,6)|[2,6)|empty|empty|(,6)|(,)
SELECT '[1.5,2.5]'::numrange, '(2024-01-01,2024-02-01]'::daterange, '[2024-01-01 10:00,2024-01-01 12:00)'::tsrange;
--> [1.5,2.5]|[2024-01-02,2024-02-02)|["2024-01-01 10:00:00","2024-01-01 12:00:00")
SET TIME ZONE 'UTC';
SELECT '[2024-01-01 10:00+09,)'::tstzrange, '[1,9223372036854775806]'::int8range;
--> ["2024-01-01 01:00:00+00",)|[1,9223372036854775807)
SELECT int4range(1, 5), int4range(1, 5, '[]'), int4range(NULL, 5), int4range(1, NULL, '()'), numrange(1, 2.5), daterange('2024-01-01', '2024-02-01', '[]');
--> [1,5)|[1,6)|(,5)|[2,)|[1,2.5)|[2024-01-01,2024-02-02)
SELECT tstzrange('2024-01-01', '2024-01-02'), tsrange('2024-01-01', NULL);
--> ["2024-01-01 00:00:00+00","2024-01-02 00:00:00+00")|["2024-01-01 00:00:00",)
SELECT int4range(5, 1);
--> ERROR 22000: range lower bound must be less than or equal to range upper bound
SELECT int4range(1, 5, 'x');
--> ERROR 42601: invalid range bound flags
SELECT int4range(1, 5, NULL);
--> ERROR 22000: range constructor flags argument must not be null
SELECT '[5,1)'::int4range;
--> ERROR 22000: range lower bound must be less than or equal to range upper bound
SELECT '[1,5'::int4range;
--> ERROR 22P02: malformed range literal: "[1,5"
SELECT '1,5)'::int4range;
--> ERROR 22P02: malformed range literal: "1,5)"
SELECT '[1)'::int4range;
--> ERROR 22P02: malformed range literal: "[1)"
SELECT '[1,2,3)'::int4range;
--> ERROR 22P02: malformed range literal: "[1,2,3)"
SELECT '[1,2) x'::int4range;
--> ERROR 22P02: malformed range literal: "[1,2) x"
SELECT 'empty x'::int4range;
--> ERROR 22P02: malformed range literal: "empty x"
SELECT '[a,2)'::int4range;
--> ERROR 22P02: invalid input syntax for type integer: "a"
SELECT '[1,2147483647]'::int4range;
--> ERROR 22003: integer out of range
SELECT '[1,9223372036854775807]'::int8range;
--> ERROR 22003: bigint out of range
SELECT lower(int4range(1, 5)), upper(int4range(1, 5)), lower('[,3)'::int4range), upper('empty'::int4range), lower('ABC');
--> 1|5|NULL|NULL|abc
SELECT isempty('(1,2)'::int4range), lower_inc('[1,2)'::numrange), upper_inc('[1,2]'::numrange), lower_inf('(,2)'::numrange), upper_inf('(,2)'::numrange), lower_inf('empty'::numrange);
--> t|t|t|t|f|f
SELECT int4range(1, 5) @> 3, int4range(1, 5) @> 5, int4range(1, 5) @> int4range(2, 4), int4range(1, 5) @> 'empty', 3 <@ int4range(1, 5), int4range(2, 3) <@ int4range(1, 5);
--> t|f|t|t|t|t
SELECT int4range(1, 5) && int4range(4, 9), int4range(1, 5) && int4range(5, 9), int4range(1, 5) << int4range(5, 9), int4range(5, 9) >> int4range(1, 5), int4range(1, 5) -|- int4range(5, 9);
--> t|f|t|t|t
SELECT int4range(1, 5) &< int4range(4, 9), int4range(1, 5) &> int4range(4, 9);
--> t|f
SELECT int4range(1, 5) + int4range(4, 9), int4range(1, 5) * int4range(4, 9), int4range(1, 5) - int4range(4, 9);
--> [1,9)|[4,5)|[1,4)
SELECT int4range(1, 5) + int4range(6, 9);
--> ERROR 22000: result of range union would not be contiguous
SELECT int4range(1, 9) - int4range(3, 5);
--> ERROR 22000: result of range difference would not be contiguous
SELECT range_merge(int4range(1, 5), int4range(8, 9)), range_merge('empty', int4range(8, 9));
--> [1,9)|[8,9)
SELECT numrange(1, 5) -|- '[5,6]', numrange(1, 5, '[]') -|- '[5,6]', numrange(1, 5, '[]') -|- '(5,6]';
--> t|f|t
SELECT int4range(1, 5) = '[1,4]', int4range(1, 5) < '[1,6)', int4range(1, 5) <> 'empty', 'empty' < int4range(1, 5);
--> t|t|t|t
SELECT int4range(1, 5) = int8range(1, 5);
--> ERROR 42883: operator does not exist: int4range = int8range
SELECT int4range(1, 5) && int8range(1, 5);
--> ERROR 42883: operator does not exist: int4range && int8range
SELECT int4range(1, 5) @> 'x'::text;
--> ERROR 42883: operator does not exist: int4range @> text
SELECT numrange(1, 5) @> 3;
--> ERROR 42883: operator does not exist: numrange @> integer
SELECT numrange(1, 5) @> 3.0;
--> t
SELECT int4range(1, 5) + 5;
--> ERROR 42883: operator does not exist: int4range + integer
SELECT int4range(1, 5) @> NULL, int4range(1, 5) && NULL;
--> NULL|NULL
SELECT pg_typeof(int4range(1, 5)), pg_typeof(lower(numrange(1, 5))), pg_typeof(int4range(1, 5) * '[1,2)');
--> int4range|numeric|int4range
SELECT int4range('a', 5);
--> ERROR 22P02: invalid input syntax for type integer: "a"
SELECT int4range(1.5, 5);
--> ERROR 42883: function int4range(numeric, integer) does not exist
SELECT daterange(now()::timestamp, NULL);
--> ERROR 42883: function daterange(timestamp without time zone, unknown) does not exist
SELECT tstzrange(1, 2);
--> ERROR 42883: function tstzrange(integer, integer) does not exist

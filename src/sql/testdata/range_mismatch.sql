SELECT int4range(1, 2) = int8range(1, 2);
--> ERROR 42883: operator does not exist: int4range = int8range
SELECT int4range(1, 2) IN (int8range(1, 2));
--> ERROR 42883: operator does not exist: int4range = int8range
SELECT int4range(1, 2) IN (SELECT int8range(1, 2));
--> ERROR 42883: operator does not exist: int4range = int8range
SELECT int4range(1, 2) = ANY (ARRAY[int8range(1, 2)]);
--> ERROR 42883: operator does not exist: int4range = int8range
SELECT ARRAY[int4range(1, 2)] && ARRAY[int8range(1, 2)];
--> ERROR 42883: operator does not exist: int4range[] && int8range[]
SELECT int4range(1, 2) = 5;
--> ERROR 42883: operator does not exist: int4range = integer
SELECT int4range(1, 2) = int4multirange();
--> ERROR 42883: operator does not exist: int4range = int4multirange
SELECT int4range(1, 2) < 'x'::text;
--> ERROR 42883: operator does not exist: int4range < text
SELECT -int4range(1, 2);
--> ERROR 42883: operator does not exist: - int4range
SELECT sum(int4range(1, 2));
--> ERROR 42883: function sum(int4range) does not exist
SELECT avg(int4range(1, 2));
--> ERROR 42883: function avg(int4range) does not exist
SELECT int4range(1, 2) * 2;
--> ERROR 42883: operator does not exist: int4range * integer
SELECT int4range(1, 2) || 5;
--> ERROR 42883: operator does not exist: int4range || integer
SELECT int4range(1, 2)::int8range;
--> ERROR 42846: cannot cast type int4range to int8range
SELECT int4range(1, 2)::json;
--> ERROR 42846: cannot cast type int4range to json
SELECT int4range(1, 2)::int[];
--> ERROR 42846: cannot cast type int4range to integer[]
SELECT 5::int4range;
--> ERROR 42846: cannot cast type integer to int4range
SELECT ARRAY[1, 2]::int4range;
--> ERROR 42846: cannot cast type integer[] to int4range
SELECT int4range('a', 'b');
--> ERROR 22P02: invalid input syntax for type integer: "a"
SELECT int4range(1.5, 2);
--> ERROR 42883: function int4range(numeric, integer) does not exist
SELECT daterange('2024-01-01'::timestamp, NULL);
--> ERROR 42883: function daterange(timestamp without time zone, unknown) does not exist
SELECT tsrange('2024-01-01'::date, NULL);
--> ["2024-01-01 00:00:00",)
SELECT tstzrange('2024-01-01', '2023-01-01');
--> ERROR 22000: range lower bound must be less than or equal to range upper bound
SELECT numrange(1, 2.5), int8range(1, 2::smallint);
--> [1,2.5)|[1,2)
SELECT int4range(1);
--> ERROR 42883: function int4range(integer) does not exist
SELECT int4range();
--> ERROR 42883: function int4range() does not exist
SELECT int4range(1, 2, '[]', 4);
--> ERROR 42883: function int4range(integer, integer, unknown, integer) does not exist

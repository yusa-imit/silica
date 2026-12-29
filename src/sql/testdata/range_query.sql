CREATE TABLE booking (id serial PRIMARY KEY, room int, during tstzrange NOT NULL);
INSERT INTO booking (room, during) VALUES (1, '[2024-03-01 10:00+00, 2024-03-01 12:00+00)'), (1, tstzrange('2024-03-01 14:00+00', '2024-03-01 15:00+00')), (2, '[2024-03-01 11:00+00,)');
SET timezone = 'Asia/Seoul';
SELECT * FROM booking ORDER BY id;
--> 1|1|["2024-03-01 19:00:00+09","2024-03-01 21:00:00+09")
--> 2|1|["2024-03-01 23:00:00+09","2024-03-02 00:00:00+09")
--> 3|2|["2024-03-01 20:00:00+09",)
SELECT id FROM booking WHERE during && tstzrange('2024-03-01 11:30+00', '2024-03-01 14:00+00') ORDER BY id;
--> 1
--> 3
SELECT id FROM booking WHERE during @> '2024-03-01 11:30+00'::timestamptz ORDER BY id;
--> 1
--> 3
SELECT id FROM booking WHERE during @> timestamptz '2024-03-01 11:30+00' AND room = 2;
--> 3
SELECT id, upper(during) - lower(during) AS length FROM booking ORDER BY id;
--> 1|02:00:00
--> 2|01:00:00
--> 3|NULL
SELECT room, range_agg(during) FROM booking GROUP BY room ORDER BY room;
--> 1|{["2024-03-01 19:00:00+09","2024-03-01 21:00:00+09"),["2024-03-01 23:00:00+09","2024-03-02 00:00:00+09")}
--> 2|{["2024-03-01 20:00:00+09",)}
SELECT date_trunc('day', lower(during)) AS day, count(*) FROM booking GROUP BY 1;
--> 2024-03-01 00:00:00+09|3
UPDATE booking SET during = tstzrange(lower(during), lower(during) + interval '1 hour') WHERE id = 3 RETURNING during;
--> ["2024-03-01 20:00:00+09","2024-03-01 21:00:00+09")
SELECT daterange('2024-01-01', '2024-12-31', '[]') * daterange('2024-06-01', NULL);
--> [2024-06-01,2025-01-01)
SELECT upper(daterange('2024-01-01', '2024-01-31', '[]')) - lower(daterange('2024-01-01', '2024-01-31', '[]')) AS days;
--> 31
SELECT g.day FROM generate_series(lower('[2024-01-01,2024-01-04)'::daterange), upper('[2024-01-01,2024-01-04)'::daterange) - 1, interval '1 day') AS g (day);
--> 2024-01-01 00:00:00+09
--> 2024-01-02 00:00:00+09
--> 2024-01-03 00:00:00+09
SELECT count(*) FROM generate_series(1, 100) n WHERE n <@ int4range(10, 20);
--> 10
SELECT n FROM (VALUES (1), (15), (30)) v (n) WHERE int4range(10, 20) @> n;
--> 15
SELECT n, CASE WHEN n <@ '[0,10)'::int4range THEN 'low' WHEN n <@ '[10,20)'::int4range THEN 'mid' ELSE 'high' END FROM (VALUES (1), (15), (30)) v (n) ORDER BY n;
--> 1|low
--> 15|mid
--> 30|high
SELECT x, lag(x) OVER (ORDER BY x) FROM (VALUES ('[1,2)'::int4range), ('[0,9)'), ('empty')) v (x) ORDER BY x;
--> empty|NULL
--> [0,9)|empty
--> [1,2)|[0,9)
PREPARE p (int4range, int) AS SELECT $1 @> $2, $1;
EXECUTE p ('[1,5)', 3);
--> t|[1,5)
EXECUTE p (int4range(1, 2), 3);
--> f|[1,2)
PREPARE q AS SELECT id FROM booking WHERE during && $1 ORDER BY id;
EXECUTE q ('[2024-03-01 11:30+00,2024-03-01 11:45+00)');
--> 1
--> 3
PREPARE q2 AS SELECT int4range(1, 5) @> $1;
SELECT parameter_types FROM pg_prepared_statements ORDER BY name;
--> {int4range,integer}
--> {tstzrange}
--> {int4range}
CREATE TABLE c AS SELECT during, multirange(during) AS m, int4range(id, id + 1) AS i FROM booking;
SELECT attname, atttypid::regtype FROM pg_attribute WHERE attrelid = 'c'::regclass AND attnum > 0 ORDER BY attnum;
--> during|tstzrange
--> m|tstzmultirange
--> i|int4range
SELECT c1.i, c2.i FROM c c1 JOIN c c2 USING (i) ORDER BY 1;
--> [1,2)|[1,2)
--> [2,3)|[2,3)
--> [3,4)|[3,4)
SELECT c1.i FROM c c1 WHERE EXISTS (SELECT 1 FROM c c2 WHERE c2.i = c1.i) ORDER BY 1 DESC LIMIT 2;
--> [3,4)
--> [2,3)
SELECT i FROM c WHERE i IN (SELECT i FROM c) ORDER BY i;
--> [1,2)
--> [2,3)
--> [3,4)
INSERT INTO booking (id, room, during) VALUES (1, 1, 'empty') ON CONFLICT (id) DO UPDATE SET during = EXCLUDED.during RETURNING id, during, isempty(during);
--> 1|empty|t
CREATE TYPE slot AS (room int, during tstzrange);
SELECT ROW(1, '[2024-01-01 00:00+00,2024-01-02 00:00+00)')::slot, (ROW(1, '[2024-01-01 00:00+00,2024-01-02 00:00+00)')::slot).during;
--> (1,"[""2024-01-01 09:00:00+09"",""2024-01-02 09:00:00+09"")")|["2024-01-01 09:00:00+09","2024-01-02 09:00:00+09")
SELECT row_to_json(b) FROM booking b WHERE id = 3;
--> {"id":3,"room":2,"during":"[\"2024-03-01 20:00:00+09\",\"2024-03-01 21:00:00+09\")"}
SELECT * FROM jsonb_to_record('{"a": "[1,2]", "b": "{[1,2),[5,6)}"}') AS x (a int4range, b int4multirange);
--> [1,3)|{[1,2),[5,6)}
SELECT array_position(ARRAY['[1,2)', '[3,4)']::int4range[], '[3,4)'), '[3,4)'::int4range = ANY ('{"[1,2)","[3,4)"}'::int4range[]);
--> 2|t
SELECT '{"[1,2)",NULL,empty}'::int4range[], ARRAY[int4range(1, 2), int4range(3, NULL)], array_append('{}'::int4range[], '[1,2)');
--> {"[1,2)",NULL,empty}|{"[1,2)","[3,)"}|{"[1,2)"}
SELECT string_agg(i::text, ';' ORDER BY i) FROM c;
--> [1,2);[2,3);[3,4)
SELECT i::varchar(3), i::text FROM c ORDER BY 1 LIMIT 1;
--> [1,|[1,2)
SELECT int4range(1, 2)::text LIKE '[1%';
--> t
SELECT '[1,2)'::text::int4range, 'x'::text::int4range;
--> ERROR 22P02: malformed range literal: "x"
SELECT int4range(3, 1);
--> ERROR 22000: range lower bound must be less than or equal to range upper bound
SELECT int4range(1, 2, 'x');
--> ERROR 42601: invalid range bound flags
SELECT int4range(1, 2, NULL);
--> ERROR 22000: range constructor flags argument must not be null
SELECT int4range('1', '5'), int4range(NULL, NULL), int4range(NULL, NULL, '[]'), numrange(1, 1), numrange(1, 1, '[]');
--> [1,5)|(,)|(,)|empty|[1,1]
SELECT int4range(1, 2147483647, '[]');
--> ERROR 22003: integer out of range
SELECT int4range(1, 2) + int4range(5, 6);
--> ERROR 22000: result of range union would not be contiguous
SELECT int4range(1, 10) - int4range(3, 4);
--> ERROR 22000: result of range difference would not be contiguous
SELECT int4range(1, 10) + 5;
--> ERROR 42883: operator does not exist: int4range + integer
SELECT int4range(1, 10) @> '3';
--> ERROR 22P02: malformed range literal: "3"
SELECT int4range(1, 10) @> 3.5;
--> ERROR 42883: operator does not exist: int4range @> numeric
SELECT daterange('2024-01-01', '2024-02-01') @> '2024-01-15'::date, tsrange('2024-01-01', '2024-02-01') @> '2024-01-15'::date;
--> ERROR 42883: operator does not exist: tsrange @> date
SELECT numrange(1.1, 2.2) @> 2, numrange(1.1, 2.2) @> 1.5::numeric;
--> ERROR 42883: operator does not exist: numrange @> integer

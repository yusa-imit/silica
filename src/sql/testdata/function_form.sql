SELECT pg_typeof(overlay('\x1234'::bytea placing '\xff'::bytea from 1)), overlay('\x1234'::bytea placing '\xff'::bytea from 1), overlay('\x123456'::bytea, '\xff'::bytea, 2, 0);
--> bytea|\xff34|\x12ff3456
SELECT pg_typeof(like_escape('\x1234'::bytea, '\xff'::bytea)), like_escape('a%'::bytea, '#'::bytea);
--> bytea|\x6125
SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY x) FROM (VALUES (interval '1 hour'), (interval '2 days'), (interval '1 month'), (interval '3 days')) v(x);
--> 2 days 12:00:00
SELECT percentile_cont(ARRAY[0, 0.3, 1]) WITHIN GROUP (ORDER BY x) FROM (VALUES (interval '1 hour'), (interval '2 days'), (interval '1 month'), (interval '3 days')) v(x);
--> {01:00:00,"1 day 19:18:00","1 mon"}
SELECT range_adjacent(int4range(1,2), int4range(2,3)), pg_typeof(range_overleft(int4range(1,2), int4range(2,3))), pg_typeof(range_overright(int4range(1,2), int4range(2,3)));
--> t|boolean|boolean
SELECT ts_headline('{"a": "fat cats ate", "b": ["rats", 1]}'::jsonb, 'cat & rat'::tsquery), pg_typeof(ts_headline('{"a": "fat cats ate"}'::json, 'cat'::tsquery));
--> {"a": "fat <b>cats</b> ate", "b": ["<b>rats</b>", 1]}|json
SELECT ts_headline('english', '{"a": "fat cats ate", "b": ["rats", 1]}'::jsonb, to_tsquery('english', 'cat & rat'));
--> {"a": "fat <b>cats</b> ate", "b": ["<b>rats</b>", 1]}
SELECT ts_headline('english', '{"a": "fat cats ate", "b": ["rats", 1]}'::json, to_tsquery('english', 'cat & rat'), 'StartSel=<, StopSel=>');
--> {"a":"fat <cats> ate","b":["<rats>",1]}
SELECT ts_rank('fat:1 cat:2 rat:3'::tsvector, 'cat & rat'::tsquery), pg_typeof(ts_rank('fat:1 cat:2 rat:3'::tsvector, 'cat & rat'::tsquery)), ts_rank_cd('fat:1 cat:2 rat:3'::tsvector, 'cat & rat'::tsquery);
--> 0.09910322|real|0.1
SELECT width_bucket(5, ARRAY[1, 3, 5, 10]), width_bucket(0, ARRAY[1, 3]), width_bucket(2.5, ARRAY[1, 3]), width_bucket('b'::text, ARRAY['a', 'c']);
--> 3|0|1|1
SELECT width_bucket(now(), ARRAY['yesterday', 'today', 'tomorrow']::timestamptz[]) IN (2, 3);
--> t
SELECT width_bucket(5, ARRAY[1, NULL]);
--> ERROR 22004: thresholds array must not contain NULLs
SELECT width_bucket(5, ARRAY[[1], [2]]);
--> ERROR 2202E: thresholds must be one-dimensional array
SELECT width_bucket(NULL::int, ARRAY[1]);
--> NULL
SELECT width_bucket(5, '{}'::int[]);
--> 0
SELECT generate_subscripts(ARRAY[4,5,6], 1, true);
--> 3
--> 2
--> 1
SELECT * FROM generate_subscripts(ARRAY[[4,5],[6,7]], 2, false) AS s;
--> 1
--> 2
SELECT length('\xc3a4'::bytea, 'UTF8'), length('\xc3a4'::bytea, 'LATIN1');
--> 1|2
SELECT length('\xc3'::bytea, 'UTF8');
--> ERROR 22021: invalid byte sequence for encoding "UTF8": 0xc3
SELECT array_agg(a) FROM (VALUES (ARRAY[1,2]), (NULL)) v(a);
--> ERROR 22004: cannot accumulate null arrays
SELECT array_agg(a) FROM (VALUES (ARRAY[1,2]), (ARRAY[3])) v(a);
--> ERROR 2202E: cannot accumulate arrays of different dimensionality
SELECT array_agg(a) FROM (VALUES (ARRAY[1,2]), ('{}'::int[])) v(a);
--> ERROR 2202E: cannot accumulate arrays of different dimensionality
SELECT array_agg(a) FROM (VALUES ('{}'::int[]), ('{}'::int[])) v(a);
--> ERROR 2202E: cannot accumulate empty arrays
SELECT array_agg(a) FROM (VALUES (ARRAY[1,2]), (ARRAY[3,4])) v(a);
--> {{1,2},{3,4}}
SELECT array_fill(7, ARRAY[2,2]), array_fill(7, NULL);
--> ERROR 22004: dimension array or low bound array cannot be null
SELECT array_fill(7, ARRAY[2, NULL]);
--> ERROR 22004: dimension values cannot be null
SELECT array_fill(7, ARRAY[2], ARRAY[1]);
--> {7,7}
SELECT array_fill(7, ARRAY[2], NULL);
--> ERROR 22004: dimension array or low bound array cannot be null
SELECT array_fill(7, ARRAY[2,2], ARRAY[1]);
--> ERROR 2202E: wrong number of array subscripts
SELECT array_fill(7, '{}'::int[]), array_fill(NULL::int, ARRAY[2]);
--> {}|{NULL,NULL}
SELECT array_position(ARRAY[1,2,1], 1, NULL);
--> ERROR 22004: initial position must not be null
SELECT array_position(NULL::int[], 1, NULL), array_position(ARRAY[1,2,1], 1, 2), array_position(ARRAY[1,2,1], 1, 0);
--> NULL|3|1
SELECT array_position(ARRAY[[1,2],[1,2]], 1);
--> ERROR 0A000: searching for elements in multidimensional arrays is not supported
SELECT ts_filter('a:1A b:2B c:3'::tsvector, '{a,b}'), ts_filter('a:1A b:2B'::tsvector, '{a}'::"char"[]);
--> 'a':1A 'b':2B|'a':1A
SELECT ts_filter('a:1A b:2B'::tsvector, '{x}');
--> ERROR 22023: unrecognized weight: "x"
SELECT ts_rank('{0.1, 0.2, 0.4, 1.0}', 'fat:1A cat:2B rat:3'::tsvector, 'cat | rat'::tsquery);
--> 0.15198177
SELECT '{"[1,3)"}'::_int4range AS ranges, NULL::_tstzrange AS none, '{a}'::_char AS letters, '{pg_class}'::_regclass AS tables;
--> {"[1,3)"}|NULL|{a}|{pg_class}
SELECT array_append(ARRAY[1], 'x'::text);
--> ERROR 42883: function array_append(integer[], text) does not exist
SELECT array_position(ARRAY[1], 'x'::text);
--> ERROR 42883: function array_position(integer[], text) does not exist
SELECT width_bucket('5'::text, ARRAY[3, 4]::integer[]);
--> ERROR 42883: function width_bucket(text, integer[]) does not exist
SELECT width_bucket(true, ARRAY[3, 4]::integer[]);
--> ERROR 42883: function width_bucket(boolean, integer[]) does not exist
SELECT width_bucket('5', ARRAY[3, 4]::integer[]);
--> 2
SELECT width_bucket(date '2020-01-01', '{2019-01-01,2020-01-01}'::timestamp[]);
--> 2

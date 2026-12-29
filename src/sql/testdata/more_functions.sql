SELECT statement_timestamp() = now(), transaction_timestamp() = now();
--> t|t
BEGIN;
SELECT statement_timestamp() > now(), transaction_timestamp() = now(), statement_timestamp() < clock_timestamp(), statement_timestamp() = statement_timestamp();
--> t|t|t|t
COMMIT;
SELECT (DATE '2001-02-16', DATE '2001-12-21') OVERLAPS (DATE '2001-10-30', DATE '2002-10-30');
--> t
SELECT (DATE '2001-02-16', INTERVAL '100 days') OVERLAPS (DATE '2001-10-30', DATE '2002-10-30');
--> f
SELECT (DATE '2001-10-29', DATE '2001-10-30') OVERLAPS (DATE '2001-10-30', DATE '2001-10-31');
--> f
SELECT (DATE '2001-10-30', DATE '2001-10-30') OVERLAPS (DATE '2001-10-30', DATE '2001-10-31');
--> t
SELECT NOT (DATE '2001-10-30', DATE '2001-10-30') OVERLAPS (DATE '2001-10-30', DATE '2001-10-31') AS x, 1;
--> f|1
SELECT (DATE '2001-10-31', DATE '2001-10-30') OVERLAPS (DATE '2001-10-30', NULL);
--> NULL
SELECT (NULL, DATE '2001-10-30') OVERLAPS (DATE '2001-10-30', DATE '2001-10-31');
--> NULL
SELECT (NULL::date, NULL::date) OVERLAPS (DATE '2001-10-30', DATE '2001-10-31');
--> NULL
SELECT (DATE '2001-10-01', NULL) OVERLAPS (DATE '2001-10-30', DATE '2001-10-31');
--> NULL
SELECT (DATE '2001-10-01', DATE '2001-10-05') OVERLAPS (DATE '2001-10-03', NULL);
--> t
SELECT (DATE '2001-10-01', DATE '2001-10-02') OVERLAPS (DATE '2001-10-03', NULL);
--> NULL
SELECT (DATE '2001-10-01', NULL::interval) OVERLAPS (DATE '2001-10-03', NULL::interval);
--> NULL
SELECT (TIME '10:00', TIME '12:00') OVERLAPS (TIME '11:00', INTERVAL '1 hour');
--> t
SELECT (TIMESTAMPTZ '2001-10-01 10:00+00', INTERVAL '1 hour') OVERLAPS (TIMESTAMPTZ '2001-10-01 10:30+00', INTERVAL '1 hour');
--> t
SELECT (TIMESTAMP '2001-10-01 10:00', DATE '2001-10-04') OVERLAPS (DATE '2001-10-02', DATE '2001-10-03');
--> t
SELECT (1, 2, 3) OVERLAPS (1, 2);
--> ERROR 42601: wrong number of parameters on left side of OVERLAPS expression
CREATE TABLE b (id INT, s TIMESTAMP, e TIMESTAMP);
INSERT INTO b VALUES (1, '2020-01-01 10:00', '2020-01-01 11:00'), (2, '2020-01-01 11:00', '2020-01-01 12:00');
SELECT id FROM b WHERE (s, e) OVERLAPS (TIMESTAMP '2020-01-01 10:30', INTERVAL '10 minutes') OR id = 5;
--> 1
SELECT a.id, c.id FROM b a JOIN b c ON (a.s, a.e) OVERLAPS (c.s, c.e) ORDER BY 1, 2;
--> 1|1
--> 2|2
CREATE VIEW ov AS SELECT id FROM b WHERE (s, e) OVERLAPS (TIMESTAMP '2020-01-01 10:30', INTERVAL '10 minutes');
SELECT * FROM ov;
--> 1
SELECT parse_ident('a.b'), parse_ident('"Some Schema"."a""b" . C$1'), parse_ident('ABC');
--> {a,b}|{"Some Schema","a\"b",c$1}|{abc}
SELECT parse_ident('a b', false), parse_ident('foo.boo[]', false);
--> {a}|{foo,boo}
SELECT parse_ident(' first . "  second  " ."   third   ". "  ' || repeat('x',66) || '"');
--> {first,"  second  ","   third   ","  xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"}
SELECT pg_size_bytes('1 MB'), pg_size_bytes('1.5kB'), pg_size_bytes(' 100 '), pg_size_bytes('-1 gb'), pg_size_bytes('1e3'), pg_size_bytes('1TB'), pg_size_bytes('.5 kB'), pg_size_bytes('10 bytes');
--> 1048576|1536|100|-1073741824|1000|1099511627776|512|10
SELECT pg_size_bytes('+3 kb'), pg_size_bytes('1e-2 kb'), pg_size_bytes('0.0005 kB');
--> 3072|10|1
SELECT unistr('\0041'), unistr('d\0061t\+000061'), unistr('d\u0061t\U00000061'), unistr('a\\b'), unistr('\D83D\DE00'), unistr('\\');
--> A|data|data|a\b|😀|\
SELECT jsonb_set_lax('{"a":1}', '{a}', null), jsonb_set_lax('{"a":1}', '{b}', null, false), jsonb_set_lax('{"a":1}', '{b}', null, true);
--> {"a": null}|{"a": 1}|{"a": 1, "b": null}
SELECT jsonb_set_lax('{"a":1}', '{a}', null, true, 'delete_key'), jsonb_set_lax('{"a":1}', '{a}', null, true, 'return_target'), jsonb_set_lax('{"a":1}', '{a}', '5', true, 'return_target');
--> {}|{"a": 1}|{"a": 5}
SELECT jsonb_set_lax(null, '{a}', null), jsonb_set_lax('{"a":1}', null, null);
--> NULL|NULL
SELECT percentile_cont(ARRAY[0.25,0.5]) WITHIN GROUP (ORDER BY x) FROM unnest(ARRAY[1,1,2]) x;
--> {1,1}
SELECT percentile_cont(ARRAY[0, NULL, 1]) WITHIN GROUP (ORDER BY x) FROM unnest(ARRAY[1,1,2]) x;
--> {1,NULL,2}
SELECT percentile_disc(ARRAY[0.1, 0.9, 1]) WITHIN GROUP (ORDER BY x) FROM unnest(ARRAY['a','b','c']) x;
--> {a,c,c}
SELECT (percentile_cont(ARRAY[0.25,0.5]) WITHIN GROUP (ORDER BY x))[2] FROM unnest(ARRAY[1,1,2]) x;
--> 1
SELECT percentile_cont(ARRAY[0.25,0.5]) WITHIN GROUP (ORDER BY x) FROM unnest(ARRAY[]::int[]) x;
--> NULL
SELECT percentile_disc(ARRAY[]::float8[]) WITHIN GROUP (ORDER BY x) FROM unnest(ARRAY[1]) x;
--> {}

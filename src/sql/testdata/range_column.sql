SELECT typname, typtype, typcategory, typlen, typarray, typinput, typoutput, typreceive, typsend, typdelim, typelem, typstorage, typalign FROM pg_type WHERE typname IN ('int4range', 'int8range', 'numrange', 'tsrange', 'tstzrange', 'daterange', 'int4multirange', 'int8multirange', 'nummultirange', 'tsmultirange', 'tstzmultirange', 'datemultirange', '_int4range', '_datemultirange') ORDER BY oid;
--> int4range|r|R|-1|3905|range_in|range_out|range_recv|range_send|,|0|x|i
--> _int4range|b|A|-1|0|array_in|array_out|array_recv|array_send|,|3904|x|i
--> numrange|r|R|-1|3907|range_in|range_out|range_recv|range_send|,|0|x|i
--> tsrange|r|R|-1|3909|range_in|range_out|range_recv|range_send|,|0|x|d
--> tstzrange|r|R|-1|3911|range_in|range_out|range_recv|range_send|,|0|x|d
--> daterange|r|R|-1|3913|range_in|range_out|range_recv|range_send|,|0|x|i
--> int8range|r|R|-1|3927|range_in|range_out|range_recv|range_send|,|0|x|d
--> int4multirange|m|R|-1|6150|multirange_in|multirange_out|multirange_recv|multirange_send|,|0|x|i
--> nummultirange|m|R|-1|6151|multirange_in|multirange_out|multirange_recv|multirange_send|,|0|x|i
--> tsmultirange|m|R|-1|6152|multirange_in|multirange_out|multirange_recv|multirange_send|,|0|x|d
--> tstzmultirange|m|R|-1|6153|multirange_in|multirange_out|multirange_recv|multirange_send|,|0|x|d
--> datemultirange|m|R|-1|6155|multirange_in|multirange_out|multirange_recv|multirange_send|,|0|x|i
--> int8multirange|m|R|-1|6157|multirange_in|multirange_out|multirange_recv|multirange_send|,|0|x|d
--> _datemultirange|b|A|-1|0|array_in|array_out|array_recv|array_send|,|4535|x|i
SELECT rngsubopc > 0 FROM pg_range WHERE rngtypid = 'int4range'::regtype;
--> t
SELECT 'int4range'::regtype::oid, 'tstzmultirange'::regtype::oid, 'int4range[]'::regtype, format_type(3904, NULL);
--> 3904|4534|int4range[]|int4range
CREATE TABLE r (id int PRIMARY KEY, a int4range NOT NULL DEFAULT '[1,3)', t tstzrange DEFAULT tstzrange(now(), NULL), m nummultirange DEFAULT '{}', l daterange[], CHECK (NOT isempty(a)), CHECK (lower(a) > 0), CONSTRAINT short CHECK (upper(a) - lower(a) < 100));
SELECT attname, format_type(atttypid, atttypmod), atttypid::regtype FROM pg_attribute WHERE attrelid = 'r'::regclass AND attnum > 0 ORDER BY attnum;
--> id|integer|integer
--> a|int4range|int4range
--> t|tstzrange|tstzrange
--> m|nummultirange|nummultirange
--> l|daterange[]|daterange[]
INSERT INTO r (id) VALUES (1);
SELECT id, a, m, upper_inf(t), l FROM r;
--> 1|[1,3)|{}|t|NULL
INSERT INTO r (id, a) VALUES (2, 'empty');
--> ERROR 23514: new row for relation "r" violates check constraint "r_a_check"
INSERT INTO r (id, a) VALUES (2, '[0,3)');
--> ERROR 23514: new row for relation "r" violates check constraint "r_a_check1"
INSERT INTO r (id, a) VALUES (2, '[1,300)');
--> ERROR 23514: new row for relation "r" violates check constraint "short"
INSERT INTO r (id, a, l) VALUES (3, '[2,9)', ARRAY['[2024-01-01,2024-02-01)', NULL]::daterange[]);
SELECT l, l[1], array_length(l, 1), unnest(l) FROM r WHERE id = 3;
--> {"[2024-01-01,2024-02-01)",NULL}|[2024-01-01,2024-02-01)|2|[2024-01-01,2024-02-01)
--> {"[2024-01-01,2024-02-01)",NULL}|[2024-01-01,2024-02-01)|2|NULL
UPDATE r SET a = a * '[3,5)' WHERE id = 3 RETURNING a, lower(a);
--> [3,5)|3
CREATE UNIQUE INDEX ON r (a);
INSERT INTO r (id, a) VALUES (4, '[1,2]');
--> ERROR 23505: duplicate key value violates unique constraint "r_a_idx"
CREATE INDEX ON r (lower(a));
CREATE INDEX ON r USING hash (a);
SELECT id FROM r WHERE a = '[1,3)';
--> 1
SELECT id FROM r WHERE a = int4range(1, 3);
--> 1
SELECT id FROM r ORDER BY a DESC;
--> 3
--> 1
SELECT id FROM r WHERE a > '[1,3)';
--> 3
SELECT count(*), a FROM r GROUP BY a ORDER BY a;
--> 1|[1,3)
--> 1|[3,5)
SELECT DISTINCT a FROM (SELECT a FROM r UNION ALL SELECT a FROM r) q ORDER BY 1;
--> [1,3)
--> [3,5)
SELECT x.id, y.id FROM r x JOIN r y ON x.a = y.a ORDER BY 1;
--> 1|1
--> 3|3
SELECT x.id, y.id FROM r x JOIN r y ON x.a && y.a ORDER BY 1, 2;
--> 1|1
--> 3|3
CREATE VIEW v AS SELECT id, a, a && int4range(1, 2) AS hit, a -|- '[3,4)'::int4range AS beside FROM r WHERE a @> 1;
SELECT * FROM v;
--> 1|[1,3)|t|t
ALTER TABLE r ALTER COLUMN a TYPE int8range;
--> ERROR 42804: column "a" cannot be cast automatically to type int8range
DROP VIEW v;
ALTER TABLE r ALTER COLUMN a TYPE int8range;
--> ERROR 42804: column "a" cannot be cast automatically to type int8range
CREATE TABLE one (a int4range CHECK (NOT isempty(a)));
INSERT INTO one VALUES ('[1,3)');
ALTER TABLE one ALTER COLUMN a TYPE text;
--> ERROR 42883: function isempty(text) does not exist
DROP TABLE one;
SELECT a, pg_typeof(a) FROM r ORDER BY id;
--> [1,3)|int4range
--> [3,5)|int4range
ALTER TABLE r ADD COLUMN b int4range GENERATED ALWAYS AS (int4range(id, id + 5)) STORED;
SELECT id, b FROM r ORDER BY id;
--> 1|[1,6)
--> 3|[3,8)
SELECT to_json(b), to_jsonb(b), row_to_json(ROW(b)), json_build_object('b', b) FROM r WHERE id = 1;
--> "[1,6)"|"[1,6)"|{"f1":"[1,6)"}|{"b" : "[1,6)"}
SELECT b::text || '!', b || '!', concat(b, 1), format('%s %L', b, b), length(b::text), quote_literal(b) FROM r WHERE id = 1;
--> [1,6)!|[1,6)!|[1,6)1|[1,6) '[1,6)'|5|'[1,6)'
SELECT CASE WHEN true THEN int4range(1, 2) ELSE '[3,4)' END, COALESCE(NULL, int4range(1, 2)), COALESCE(NULL::int4range, '[7,8]'), NULLIF(int4range(1, 2), '[1,1]');
--> [1,2)|[1,2)|[7,9)|NULL
SELECT int4range(1, 2) UNION SELECT '[5,6)' ORDER BY 1;
--> [1,2)
--> [5,6)
SELECT int4range(1, 2) IN ('[1,1]', '[2,2]'), int4range(1, 2) = ANY (ARRAY['[1,1]', '[2,2]']::int4range[]), int4range(1, 2) IS DISTINCT FROM '[1,2)', int4range(1, 5) BETWEEN '[1,2)' AND '[1,9)';
--> t|t|f|t
SELECT greatest(int4range(1, 2), '[3,4)'), least(int4range(1, 2), '[3,4)');
--> [3,4)|[1,2)
SELECT array_agg(a ORDER BY a) FROM (VALUES (int4range(1, 2)), ('[0,1)')) v (a);
--> {"[0,1)","[1,2)"}
SELECT jsonb_populate_record(NULL::r, '{"id": 3, "b": "[1,2]"}');
--> (3,,,,,"[1,3)")
CREATE DOMAIN hours AS int4range CHECK (VALUE <@ '[0,24)');
SELECT '[1,5)'::hours, '[1,55)'::hours;
--> ERROR 23514: value for domain hours violates check constraint "hours_check"
SELECT '[1,5)'::hours, lower('[1,5)'::hours), '[1,5)'::hours @> 3;
--> [1,5)|1|t
CREATE FUNCTION f(r int4range) RETURNS int LANGUAGE sql AS 'SELECT upper(r) - lower(r)';
SELECT f('[1,5)'), f(int4range(1, 9));
--> 4|8
SELECT f(int8range(1, 9));
--> ERROR 42883: function f(int8range) does not exist
CREATE FUNCTION g(n int) RETURNS int4range LANGUAGE plpgsql AS $$
DECLARE r int4range := int4range(1, n); s int4range; t record; q int4range[] := '{}';
BEGIN
  s := '[2,4)';
  RAISE NOTICE '% % % %', r, s, r * s, lower(s);
  FOR t IN SELECT * FROM unnest('{[1,3),[5,7)}'::int4multirange) AS x LOOP RAISE NOTICE '%', t.x; q := q || t.x; END LOOP;
  RAISE NOTICE '% %', q, q[1];
  RETURN r + s;
END $$;
SELECT g(5);
--> NOTICE: [1,5) [2,4) [2,4) 2
--> NOTICE: [1,3)
--> NOTICE: [5,7)
--> NOTICE: {"[1,3)","[5,7)"} [1,3)
--> [1,5)
SELECT g(1);
--> NOTICE: empty [2,4) empty 2
--> NOTICE: [1,3)
--> NOTICE: [5,7)
--> NOTICE: {"[1,3)","[5,7)"} [1,3)
--> [2,4)
SELECT pg_get_indexdef(indexrelid), indclass::text FROM pg_index WHERE indrelid = 'r'::regclass ORDER BY 1;
--> CREATE INDEX r_a_idx1 ON public.r USING hash (a)|10077
--> CREATE INDEX r_lower_idx ON public.r USING btree (lower(a))|1978
--> CREATE UNIQUE INDEX r_a_idx ON public.r USING btree (a)|10076
--> CREATE UNIQUE INDEX r_pkey ON public.r USING btree (id)|1978
SELECT proname FROM pg_proc WHERE proname IN ('range_in', 'multirange_send', 'int4rangein') ORDER BY 1;
--> multirange_send
--> range_in
CREATE TABLE n (i inet, c cidr);
CREATE INDEX ON n (i, c);
CREATE INDEX ON n (i inet_ops);
SELECT indclass::text FROM pg_index WHERE indrelid = 'n'::regclass ORDER BY 1;
--> 10015
--> 10015 10015
SELECT '[1,5)'::hours::int4range, pg_typeof('[1,5)'::hours);
--> [1,5)|hours
CREATE TABLE d (h hours, c int4range CHECK (c <@ '[0,24)'));
INSERT INTO d VALUES ('[1,5)', '[1,5)');
INSERT INTO d VALUES ('[1,5)', '[1,25)');
--> ERROR 23514: new row for relation "d" violates check constraint "d_c_check"
INSERT INTO d VALUES ('[1,25)', '[1,5)');
--> ERROR 23514: value for domain hours violates check constraint "hours_check"
SELECT h, h @> 3, lower(h), c FROM d;
--> [1,5)|t|1|[1,5)

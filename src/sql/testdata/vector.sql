SELECT '[1]'::vector;
--> ERROR 42704: type "vector" does not exist
CREATE EXTENSION vector;
CREATE EXTENSION IF NOT EXISTS vector;
--> NOTICE: extension "vector" already exists, skipping
SELECT '[1,2,3]'::vector, ' [ 1 , 2.50 , -3e2 ] '::vector, '[1e-40]'::vector, '[1,2,3]'::halfvec(3), '[0.1]'::halfvec, '[-0]'::vector;
--> [1,2,3]|[1,2.5,-300]|[1e-40]|[1,2,3]|[0.099975586]|[-0]
SELECT ''::vector;
--> ERROR 22P02: invalid input syntax for type vector: ""
SELECT '1,2'::vector;
--> ERROR 22P02: invalid input syntax for type vector: "1,2"
SELECT '[]'::vector;
--> ERROR 22000: vector must have at least 1 dimension
SELECT '[1,]'::vector;
--> ERROR 22P02: invalid input syntax for type vector: "[1,]"
SELECT '[1 2]'::vector;
--> ERROR 22P02: invalid input syntax for type vector: "[1 2]"
SELECT '[1,2'::vector;
--> ERROR 22P02: invalid input syntax for type vector: "[1,2"
SELECT '[1,2]]'::vector;
--> ERROR 22P02: invalid input syntax for type vector: "[1,2]]"
SELECT '[a]'::vector;
--> ERROR 22P02: invalid input syntax for type vector: "[a]"
SELECT '[NaN]'::vector;
--> ERROR 22000: NaN not allowed in vector
SELECT '[-Infinity]'::vector;
--> ERROR 22000: infinite value not allowed in vector
SELECT '[4e38]'::vector;
--> ERROR 22003: "4e38" is out of range for type vector
SELECT '[65520]'::halfvec;
--> ERROR 22003: "65520" is out of range for type halfvec
SELECT '[65519]'::halfvec;
--> [65504]
SELECT '[1,2,3]'::vector(2);
--> ERROR 22000: expected 2 dimensions, not 3
SELECT '[1,2,3]'::vector(3), '[1,2,3]'::vector::vector(3);
--> [1,2,3]|[1,2,3]
SELECT '[1,2,3]'::vector::vector(4);
--> ERROR 22000: expected 4 dimensions, not 3
SELECT '[1]'::vector(0);
--> ERROR 22023: dimensions for type vector must be at least 1
SELECT '[1]'::vector(16001);
--> ERROR 22023: dimensions for type vector cannot exceed 16000
SELECT ARRAY[1,2,3]::vector, ARRAY[1.5,2]::vector(2), ARRAY[1.0::real, 2]::vector, ARRAY[1.25::float8]::halfvec;
--> [1,2,3]|[1.5,2]|[1,2]|[1.25]
SELECT ARRAY[1,NULL]::vector;
--> ERROR 22004: array must not contain nulls
SELECT ARRAY[[1,2],[3,4]]::vector;
--> ERROR 22000: array must be 1-D
SELECT ARRAY[]::int[]::vector;
--> ERROR 22000: vector must have at least 1 dimension
SELECT ARRAY['NaN'::float8]::vector;
--> ERROR 22000: NaN not allowed in vector
SELECT '[1.5,2]'::vector::real[], '[1.5,2]'::halfvec::real[], '[1,2]'::vector::text, '[1.0001,2]'::vector::halfvec, '[1,2]'::halfvec::vector;
--> {1.5,2}|{1.5,2}|[1,2]|[1,2]|[1,2]
SELECT '[70000]'::vector::halfvec;
--> ERROR 22003: "70000" is out of range for type halfvec
SELECT '[1,2,3]'::vector + '[4,5,6]', '[1,2,3]'::vector - '[4,5,6]', '[1,2,3]'::vector * '[4,5,6]', '[1,2]'::vector || '[3]', '[1,2,3]'::halfvec + '[4,5,6]';
--> [5,7,9]|[-3,-3,-3]|[4,10,18]|[1,2,3]|[5,7,9]
SELECT '[3e38]'::vector + '[3e38]';
--> ERROR 22003: value out of range: overflow
SELECT '[1e-30]'::vector * '[1e-30]';
--> ERROR 22003: value out of range: underflow
SELECT '[1,2]'::vector + '[1]';
--> ERROR 22000: different vector dimensions 2 and 1
SELECT '[1,2]'::vector / '[1,2]';
--> ERROR 42883: operator does not exist: vector / unknown
SELECT '[0,0]'::vector <-> '[3,4]', '[1,2]'::vector <#> '[3,4]', '[1,0]'::vector <=> '[0,2]', '[0,0]'::vector <+> '[3,-4]';
--> 5|-11|1|7
SELECT '[0,0]'::halfvec <-> '[3,4]', '[1,2]'::halfvec <#> '[3,4]', '[1,0]'::halfvec <=> '[0,2]', '[0,0]'::halfvec <+> '[3,-4]';
--> 5|-11|1|7
SELECT '[0,0]'::vector <=> '[0,2]', '[1,1]'::vector <=> '[-1,-1]', '[3e38]'::vector <=> '[3e38]';
--> NaN|2|NaN
SELECT '[1,2]'::vector <-> '[1,2,3]';
--> ERROR 22000: different vector dimensions 2 and 3
SELECT '[1,2]'::halfvec <=> '[1,2,3]'::halfvec;
--> ERROR 22000: different halfvec dimensions 2 and 3
SELECT '[1,2]'::vector <-> 1;
--> ERROR 42883: operator does not exist: vector <-> integer
SELECT 1 <=> 2;
--> ERROR 42883: operator does not exist: integer <=> integer
SELECT '[1,2]'::vector <-> NULL, NULL::vector <=> '[1]';
--> NULL|NULL
SELECT '[1,2]'::vector < '[1,3]', '[1,2]'::vector <= '[1]', '[1,2]'::vector = '[1,2]', '[1,2]'::vector <> '[1,2,3]', '[1,2]'::vector > '[1]', '[-1]'::vector >= '[0]';
--> t|f|t|t|t|f
SELECT '[1,2]'::vector = '[1,2]'::halfvec, '[1,2]'::halfvec < '[1,3]'::vector;
--> t|t
SELECT '[1]'::vector = ARRAY[1.0::real];
--> ERROR 42883: operator does not exist: vector = real[]
SELECT l2_distance('[0,0]'::vector, '[3,4]'), inner_product('[1,2]'::vector, '[3,4]'), cosine_distance('[1,1]'::vector, '[2,2]'), l1_distance('[0,0]'::vector, '[3,4]');
--> 5|11|0|7
SELECT l2_distance('[0,0]'::halfvec, '[3,4]'), inner_product('[1,2]'::halfvec, '[3,4]'), cosine_distance('[1,1]'::halfvec, '[2,2]'), l1_distance('[0,0]'::halfvec, '[3,4]');
--> 5|11|0|7
SELECT vector_dims('[1,2,3]'::vector), vector_dims('[1,2]'::halfvec), vector_norm('[3,4]'), l2_norm('[3,4]'::halfvec);
--> 3|2|5|5
SELECT l2_normalize('[3,4]'::vector), l2_normalize('[0,0]'::vector), l2_normalize('[3,4]'::halfvec);
--> [0.6,0.8]|[0,0]|[0.60009766,0.7998047]
SELECT subvector('[1,2,3,4,5]'::vector, 1, 3), subvector('[1,2,3,4,5]'::vector, 3, 9), subvector('[1,2,3,4,5]'::vector, -1, 4), subvector('[1,2,3,4,5]'::halfvec, 2, 2);
--> [1,2,3]|[3,4,5]|[1,2]|[2,3]
SELECT subvector('[1,2,3]'::vector, 4, 1);
--> ERROR 22000: vector must have at least 1 dimension
SELECT subvector('[1,2,3]'::vector, 1, 0);
--> ERROR 22000: vector must have at least 1 dimension
CREATE TABLE items (id bigserial PRIMARY KEY, v vector(3), h halfvec(2), any_length vector, list vector(2)[]);
INSERT INTO items (v, h, any_length) VALUES ('[1,2,3]', '[1,2]', '[1]'), ('[4,5,6]', NULL, '[1,2]'), (ARRAY[7,8,9], ARRAY[0.5, 1], NULL), (NULL, '[3,4]', '[9,9,9]') RETURNING id, v;
--> 1|[1,2,3]
--> 2|[4,5,6]
--> 3|[7,8,9]
--> 4|NULL
INSERT INTO items (v) VALUES ('[1,2]');
--> ERROR 22000: expected 3 dimensions, not 2
INSERT INTO items (v) VALUES (NULL::vector), ('[1,2]'::vector);
--> ERROR 22000: expected 3 dimensions, not 2
INSERT INTO items (h) VALUES ('[1,2,3]'::vector);
--> ERROR 22000: expected 2 dimensions, not 3
INSERT INTO items (list) VALUES (ARRAY['[1,2]', '[3,4]']::vector[]) RETURNING list, list[2] <-> '[0,0]';
--> {"[1,2]","[3,4]"}|5
INSERT INTO items (list) VALUES ('{"[1,2,3]"}');
--> ERROR 22000: expected 2 dimensions, not 3
UPDATE items SET v = v + '[1,1,1]' WHERE id = 1 RETURNING v;
--> [2,3,4]
SELECT id, v FROM items ORDER BY v <-> '[3,1,2]' LIMIT 3;
--> 1|[2,3,4]
--> 2|[4,5,6]
--> 3|[7,8,9]
SELECT id FROM items ORDER BY v <#> '[3,1,2]', id LIMIT 2;
--> 3
--> 2
SELECT id FROM items WHERE v IS NOT NULL ORDER BY 1 - (v <=> '[3,1,2]') DESC, id;
--> 3
--> 2
--> 1
SELECT id, v <-> '[3,1,2]' < 5 FROM items ORDER BY id;
--> 1|t
--> 2|f
--> 3|f
--> 4|NULL
--> 9|NULL
SELECT id FROM items WHERE v <-> (SELECT v FROM items WHERE id = 2) < 6 ORDER BY id;
--> 1
--> 2
--> 3
SELECT id FROM items WHERE v = '[4,5,6]' OR v IN ('[7,8,9]', '[0,0,0]') ORDER BY v DESC;
--> 3
--> 2
SELECT id FROM items WHERE v > '[4]' ORDER BY v;
--> 2
--> 3
SELECT sum(v), avg(v), count(v), sum(h), avg(h) FROM items;
--> [13,16,19]|[4.3333335,5.3333335,6.3333335]|3|[4.5,7]|[1.5,2.3339844]
SELECT sum(v), avg(v) FROM items WHERE id > 100;
--> NULL|NULL
SELECT avg(any_length) FROM items;
--> ERROR 22000: expected 1 dimensions, not 2
SELECT id % 2, avg(v) FROM items GROUP BY 1 ORDER BY 1;
--> 0|[4,5,6]
--> 1|[4.5,5.5,6.5]
SELECT max(v) FROM items;
--> ERROR 42883: function max(vector) does not exist
SELECT DISTINCT v FROM (VALUES ('[1,2]'::vector), ('[1,2]'), ('[2,1]')) t(v) ORDER BY v;
--> [1,2]
--> [2,1]
SELECT coalesce(v, '[0,0,0]') FROM items ORDER BY id LIMIT 5;
--> [2,3,4]
--> [4,5,6]
--> [7,8,9]
--> [0,0,0]
--> [0,0,0]
SELECT v FROM items WHERE id = 2 UNION ALL SELECT '[1,1,1]' ORDER BY 1;
--> [1,1,1]
--> [4,5,6]
SELECT array_agg(v ORDER BY id) FROM items WHERE v IS NOT NULL;
--> {"[2,3,4]","[4,5,6]","[7,8,9]"}
SELECT to_json(v), json_build_object('v', v) FROM items WHERE id = 2;
--> "[4,5,6]"|{"v" : "[4,5,6]"}
SELECT pg_typeof(v), pg_typeof(list), pg_typeof(v <-> v), pg_typeof(v + v), pg_typeof(avg(h)) FROM items GROUP BY v, list ORDER BY v LIMIT 1;
--> vector|vector[]|double precision|vector|halfvec
CREATE INDEX ON items (v);
SELECT id FROM items WHERE v = '[4,5,6]';
--> 2
CREATE UNIQUE INDEX items_v_h ON items (v, h);
INSERT INTO items (v, h) VALUES ('[2,3,4]', '[1,2]');
--> ERROR 23505: duplicate key value violates unique constraint "items_v_h"
CREATE INDEX items_hnsw ON items USING hnsw (v vector_l2_ops) WITH (m = 16, ef_construction = 64);
--> NOTICE: index "items_hnsw" is only a name: silica has no hnsw indexes, and reads every row
CREATE INDEX ON items USING hnsw (v);
--> ERROR 42704: data type vector has no default operator class for access method "hnsw"
CREATE INDEX ON items USING hnsw (v vector_l2_ops, h halfvec_l2_ops);
--> ERROR 0A000: access method "hnsw" does not support multicolumn indexes
CREATE INDEX ON items USING hnsw (any_length vector_l2_ops);
--> ERROR 22023: column does not have dimensions
CREATE INDEX ON items USING hnsw (v halfvec_l2_ops);
--> ERROR 42804: operator class "halfvec_l2_ops" does not accept data type vector
CREATE UNIQUE INDEX ON items USING hnsw (v vector_l2_ops);
--> ERROR 0A000: access method "hnsw" does not support unique indexes
CREATE INDEX ON items USING hnsw (v vector_l2_ops) WITH (m = 1);
--> ERROR 22023: value 1 out of bounds for option "m"
CREATE INDEX ON items USING hnsw (v vector_l2_ops) WITH (lists = 1);
--> ERROR 22023: unrecognized parameter "lists"
CREATE INDEX items_ivfflat ON items USING ivfflat (v) WITH (lists = 100);
--> NOTICE: index "items_ivfflat" is only a name: silica has no ivfflat indexes, and reads every row
CREATE INDEX items_half ON items USING hnsw ((any_length::halfvec(3)) halfvec_cosine_ops);
--> NOTICE: index "items_half" is only a name: silica has no hnsw indexes, and reads every row
CREATE TABLE wide (id int, a vector(2001), b halfvec(4000), c halfvec(4001));
CREATE INDEX ON wide USING hnsw (a vector_l2_ops);
--> ERROR 54000: column cannot have more than 2000 dimensions for hnsw index
CREATE INDEX ON wide USING hnsw (b halfvec_l2_ops);
--> NOTICE: index "wide_b_idx" is only a name: silica has no hnsw indexes, and reads every row
CREATE INDEX ON wide USING ivfflat (c halfvec_l2_ops);
--> ERROR 54000: column cannot have more than 4000 dimensions for ivfflat index
SELECT indexdef FROM pg_indexes WHERE tablename = 'items' ORDER BY 1;
--> CREATE INDEX items_half ON public.items USING hnsw (((any_length::halfvec(3))) halfvec_cosine_ops)
--> CREATE INDEX items_hnsw ON public.items USING hnsw (v vector_l2_ops)
--> CREATE INDEX items_ivfflat ON public.items USING ivfflat (v)
--> CREATE INDEX items_v_idx ON public.items USING btree (v)
--> CREATE UNIQUE INDEX items_pkey ON public.items USING btree (id)
--> CREATE UNIQUE INDEX items_v_h ON public.items USING btree (v, h)
SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'items'::regclass AND attnum > 0 ORDER BY attnum;
--> bigint
--> vector(3)
--> halfvec(2)
--> vector
--> vector(2)[]
SELECT id FROM items ORDER BY v <-> '[3,1,2]' LIMIT 1;
--> 1
ALTER INDEX items_hnsw RENAME TO items_near;
REINDEX INDEX items_near;
DROP INDEX items_near;
DROP INDEX items_near;
--> ERROR 42704: index "items_near" does not exist
ALTER TABLE items RENAME COLUMN v TO embedding;
SELECT indexdef FROM pg_indexes WHERE indexname = 'items_ivfflat';
--> CREATE INDEX items_ivfflat ON public.items USING ivfflat (embedding)
ALTER TABLE items ALTER COLUMN embedding TYPE vector(4);
--> ERROR 22000: expected 4 dimensions, not 3
ALTER TABLE items ALTER COLUMN h TYPE vector(2);
ALTER TABLE items DROP COLUMN embedding;
SELECT indexname FROM pg_indexes WHERE tablename = 'items' ORDER BY 1;
--> items_half
--> items_pkey
PREPARE near(vector) AS SELECT id FROM items ORDER BY list[1] <-> $1, id LIMIT 1;
EXECUTE near('[3,3]');
--> 9
EXECUTE near(ARRAY[0,0]);
--> 9
PREPARE farther AS SELECT id FROM items WHERE list[1] <-> $1::vector(2) > $2 ORDER BY id;
EXECUTE farther('[3,3]', 2);
--> 9
EXECUTE farther('[3,3,3]', 2);
--> ERROR 22000: expected 2 dimensions, not 3
CREATE FUNCTION nearest(q vector, n int) RETURNS SETOF bigint LANGUAGE sql AS $$ SELECT id FROM items ORDER BY any_length <-> q LIMIT n $$;
SELECT nearest('[9,9,9]', 1);
--> ERROR 22000: different vector dimensions 1 and 3
CREATE FUNCTION twice(q vector) RETURNS vector LANGUAGE plpgsql AS $$ DECLARE r vector := q + q; BEGIN RETURN r; END $$;
SELECT twice('[1,2]'), twice(NULL);
--> [2,4]|NULL
CREATE VIEW far AS SELECT id, h <-> '[0,0]' AS d FROM items;
SELECT * FROM far ORDER BY d, id LIMIT 2;
--> 3|1.118033988749895
--> 1|2.23606797749979
SET hnsw.ef_search = 100;
SHOW hnsw.ef_search;
--> 100
SET hnsw.ef_search = 0;
--> ERROR 22023: 0 is outside the valid range for parameter "hnsw.ef_search" (1 .. 1000)
SET hnsw.iterative_scan = relaxed_order;
SET hnsw.iterative_scan = 'on';
--> ERROR 22023: invalid value for parameter "hnsw.iterative_scan": "on"
SET ivfflat.probes = 10;
CREATE TABLE brin_day (id int, day timestamptz, name text);
CREATE INDEX brin_day_day ON brin_day USING brin (day) WITH (pages_per_range = 32, autosummarize = on);
--> NOTICE: index "brin_day_day" is only a name: silica has no brin indexes, and reads every row
CREATE INDEX brin_two ON brin_day USING brin (id int4_minmax_multi_ops, name) WHERE id > 5;
--> NOTICE: index "brin_two" is only a name: silica has no brin indexes, and reads every row
CREATE INDEX ON brin_day USING brin (id) WITH (pages_per_range = 0);
--> ERROR 22023: value 0 out of bounds for option "pages_per_range"
CREATE UNIQUE INDEX ON brin_day USING brin (id);
--> ERROR 0A000: access method "brin" does not support unique indexes
CREATE INDEX ON brin_day USING brin (id DESC);
--> ERROR 0A000: access method "brin" does not support ASC/DESC options
CREATE INDEX ON brin_day USING brin (id) INCLUDE (name);
--> ERROR 0A000: access method "brin" does not support included columns
CREATE INDEX ON brin_day USING brin (id text_minmax_ops);
--> ERROR 42804: operator class "text_minmax_ops" does not accept data type integer
ALTER TABLE brin_day ADD EXCLUDE USING brin (id WITH =);
--> ERROR 0A000: access method "brin" does not support exclusion constraints
INSERT INTO brin_day VALUES (1, '2026-01-02 03:04:05+00', 'x'), (9, NULL, NULL);
SELECT id FROM brin_day WHERE day > '2026-01-01' ORDER BY id;
--> 1
SELECT indexdef FROM pg_indexes WHERE tablename = 'brin_day' ORDER BY 1;
--> CREATE INDEX brin_day_day ON public.brin_day USING brin (day)
--> CREATE INDEX brin_two ON public.brin_day USING brin (id int4_minmax_multi_ops, name) WHERE (id > 5)
CREATE TABLE brin_like (LIKE brin_day INCLUDING ALL);
--> NOTICE: index "brin_like_day_idx" is only a name: silica has no brin indexes, and reads every row
--> NOTICE: index "brin_like_id_name_idx" is only a name: silica has no brin indexes, and reads every row
SELECT indexdef FROM pg_indexes WHERE tablename = 'brin_like' ORDER BY 1;
--> CREATE INDEX brin_like_day_idx ON public.brin_like USING brin (day)
--> CREATE INDEX brin_like_id_name_idx ON public.brin_like USING brin (id int4_minmax_multi_ops, name) WHERE (id > 5)
DROP TYPE vector;
--> ERROR 2BP01: cannot drop type vector because extension vector requires it
DROP EXTENSION vector;
--> ERROR 2BP01: cannot drop extension vector because other objects depend on it
DROP EXTENSION vector CASCADE;
--> NOTICE: drop cascades to 10 other objects
--> NOTICE: index "items_half" does not exist, skipping
SELECT '[1]'::vector;
--> ERROR 42704: type "vector" does not exist
CREATE INDEX ON brin_day USING hnsw (id);
--> ERROR 42704: access method "hnsw" does not exist
SELECT amname FROM pg_am WHERE amname IN ('brin', 'hnsw', 'ivfflat');
--> brin

CREATE EXTENSION vector;
CREATE TABLE d (id BIGINT PRIMARY KEY, kind INTEGER, v VECTOR(3), h HALFVEC(2));
INSERT INTO d SELECT i, i % 20, ARRAY[(i * 7919) % 1000, (i * 104729) % 997, i % 13]::vector, ARRAY[i % 101, (i * 7) % 103]::halfvec FROM generate_series(1::bigint, 2000) i;
INSERT INTO d VALUES (9001, 3, NULL, NULL), (9002, 4, NULL, NULL);
CREATE INDEX near ON d USING hnsw (v vector_l2_ops);
ANALYZE d;
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY v <-> '[1,2,3]' LIMIT 3;
--> Limit
-->   ->  Sort
-->         Sort Key: ((v <-> '[1,2,3]'::vector))
-->         ->  Index Scan using near on d
-->               Order By: (v <-> '[1,2,3]'::vector)
SELECT id, v, round((v <-> '[1,2,3]')::numeric, 3) FROM d ORDER BY v <-> '[1,2,3]' LIMIT 3;
--> 1111|[9,31,6]|30.232
--> 975|[25,29,0]|36.249
--> 839|[41,27,7]|47.339
SELECT id, v, round(l2_distance(v, '[1,2,3]')::numeric, 3) FROM d ORDER BY l2_distance(v, '[1,2,3]') LIMIT 3;
--> 1111|[9,31,6]|30.232
--> 975|[25,29,0]|36.249
--> 839|[41,27,7]|47.339
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY l2_distance(v, '[1,2,3]') LIMIT 3;
--> Limit
-->   ->  Sort
-->         Sort Key: (l2_distance(v, '[1,2,3]'::vector))
-->         ->  Seq Scan on d
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY '[1,2,3]' <-> v LIMIT 3;
--> Limit
-->   ->  Sort
-->         Sort Key: (('[1,2,3]'::vector <-> v))
-->         ->  Index Scan using near on d
-->               Order By: ('[1,2,3]'::vector <-> v)
SELECT id FROM d ORDER BY '[1,2,3]' <-> v LIMIT 3;
--> 1111
--> 975
--> 839
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY v <=> '[1,2,3]' LIMIT 3;
--> Limit
-->   ->  Sort
-->         Sort Key: ((v <=> '[1,2,3]'::vector))
-->         ->  Seq Scan on d
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY v <-> '[1,2,3]' DESC LIMIT 3;
--> Limit
-->   ->  Sort
-->         Sort Key: ((v <-> '[1,2,3]'::vector)) DESC
-->         ->  Seq Scan on d
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY v <-> '[1,2,3]' NULLS FIRST LIMIT 3;
--> Limit
-->   ->  Sort
-->         Sort Key: ((v <-> '[1,2,3]'::vector)) NULLS FIRST
-->         ->  Seq Scan on d
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY v <-> '[1,2,3]';
--> Sort
-->   Sort Key: ((v <-> '[1,2,3]'::vector))
-->   ->  Seq Scan on d
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY v <-> '[1,2,3]' LIMIT 500;
--> Limit
-->   ->  Sort
-->         Sort Key: ((v <-> '[1,2,3]'::vector))
-->         ->  Seq Scan on d
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY v <-> '[1,2,3]', id LIMIT 3;
--> Limit
-->   ->  Sort
-->         Sort Key: ((v <-> '[1,2,3]'::vector)), id
-->         ->  Index Scan using near on d
-->               Order By: (v <-> '[1,2,3]'::vector)
SELECT id FROM d ORDER BY v <-> '[1,2,3]', id LIMIT 3;
--> 1111
--> 975
--> 839
EXPLAIN (COSTS off) SELECT id FROM d WHERE kind < 15 ORDER BY v <-> '[1,2,3]' LIMIT 3;
--> Limit
-->   ->  Sort
-->         Sort Key: ((v <-> '[1,2,3]'::vector))
-->         ->  Index Scan using near on d
-->               Order By: (v <-> '[1,2,3]'::vector)
-->               Filter: (kind < 15)
SELECT id, kind FROM d WHERE kind < 15 ORDER BY v <-> '[1,2,3]' LIMIT 3;
--> 1111|11
--> 703|3
--> 432|12
SELECT id, kind FROM d WHERE id % 20 IN (3) AND kind < 15 ORDER BY v <-> '[1,2,3]' LIMIT 3;
--> 703|3
--> 1543|3
--> 863|3
SELECT id, kind FROM d WHERE id % 20 IN (3) AND kind < 15 ORDER BY l2_distance(v, '[1,2,3]') LIMIT 3;
--> 703|3
--> 1543|3
--> 863|3
SELECT id FROM d WHERE id + kind < 0 AND kind < 19 ORDER BY v <-> '[1,2,3]' LIMIT 3;
SELECT count(*), count(x.v) FROM (SELECT v FROM d WHERE kind < 19 ORDER BY v <-> '[1,2,3]' OFFSET 1 LIMIT 40) x;
--> 40|40
SELECT id FROM d ORDER BY v <-> '[1,2,3]' FETCH FIRST 2 ROWS WITH TIES;
--> 1111
--> 975
SELECT id FROM d ORDER BY v <-> '[1,2]' LIMIT 3;
--> ERROR 22000: different vector dimensions 3 and 2
SELECT id FROM d ORDER BY v <-> NULL LIMIT 1;
--> 1
SELECT x.n, y.id FROM (VALUES (1, '[1,2,3]'::vector), (2, '[500,500,5]')) x (n, q), LATERAL (SELECT id FROM d ORDER BY v <-> x.q LIMIT 2) y;
--> 1|1111
--> 1|975
--> 2|895
--> 2|1031
SELECT (SELECT e.id FROM d e WHERE e.id <> d.id ORDER BY e.v <-> d.v LIMIT 1) AS other FROM d WHERE id IN (1, 2) ORDER BY id;
--> 1927
--> 1928
PREPARE nearest (vector, int) AS SELECT id FROM d ORDER BY v <-> $1 LIMIT $2;
EXECUTE nearest('[1,2,3]', 2);
--> 1111
--> 975
EXECUTE nearest('[500,500,5]', 2);
--> 895
--> 1031
SET hnsw.ef_search = 200;
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY v <-> '[1,2,3]' LIMIT 3;
--> Limit
-->   ->  Sort
-->         Sort Key: ((v <-> '[1,2,3]'::vector))
-->         ->  Seq Scan on d
RESET hnsw.ef_search;
SET hnsw.ef_search = 1;
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY v <-> '[1,2,3]' LIMIT 3;
--> Limit
-->   ->  Sort
-->         Sort Key: ((v <-> '[1,2,3]'::vector))
-->         ->  Index Scan using near on d
-->               Order By: (v <-> '[1,2,3]'::vector)
SELECT count(*) FROM (SELECT id FROM d ORDER BY v <-> '[1,2,3]' LIMIT 3) x;
--> 3
RESET hnsw.ef_search;
UPDATE d SET v = '[1,2,3]' WHERE id = 77;
SELECT id FROM d ORDER BY v <-> '[1,2,3]' LIMIT 1;
--> 77
BEGIN;
INSERT INTO d VALUES (9003, 1, '[1,2,3]');
SAVEPOINT a;
DELETE FROM d WHERE id = 77;
SELECT id FROM d ORDER BY v <-> '[1,2,3]' LIMIT 1;
--> 9003
ROLLBACK TO a;
SELECT id FROM d ORDER BY v <-> '[1,2,3]', id LIMIT 2;
--> 77
--> 9003
ROLLBACK;
SELECT id FROM d ORDER BY v <-> '[1,2,3]' LIMIT 1;
--> 77
DELETE FROM d WHERE id = 77;
SELECT id FROM d ORDER BY v <-> '[1,2,3]' LIMIT 2;
--> 1111
--> 975
REINDEX INDEX near;
SELECT id FROM d ORDER BY v <-> '[1,2,3]' LIMIT 2;
--> 1111
--> 975
CREATE INDEX near_cosine ON d USING hnsw (v vector_cosine_ops) WITH (m = 8, ef_construction = 40);
CREATE INDEX near_inner ON d USING hnsw (v vector_ip_ops) WITH (m = '8');
CREATE INDEX near_city ON d USING hnsw (v vector_l1_ops);
CREATE INDEX near_half ON d USING hnsw (h halfvec_l2_ops) WHERE kind < 18;
CREATE INDEX near_cast ON d USING hnsw ((v::halfvec(3)) halfvec_cosine_ops);
CREATE INDEX ON d USING hnsw (v vector_l2_ops) WITH (m = 40, ef_construction = 50);
--> ERROR 22023: ef_construction must be greater than or equal to 2 * m
CREATE INDEX ON d USING hnsw (v vector_l2_ops) WITH (m = 40);
--> ERROR 22023: ef_construction must be greater than or equal to 2 * m
CREATE INDEX ON d USING hnsw (v vector_l2_ops) WITH (m = 'a');
--> ERROR 22023: invalid value for integer option "m": a
CREATE INDEX ON d USING hnsw (v vector_l2_ops) WITH (ef_construction = 1001);
--> ERROR 22023: value 1001 out of bounds for option "ef_construction"
SELECT indexname, substr(indexdef, strpos(indexdef, 'USING')) FROM pg_indexes WHERE tablename = 'd' ORDER BY 1;
--> d_pkey|USING btree (id)
--> near|USING hnsw (v vector_l2_ops)
--> near_cast|USING hnsw (((v::halfvec(3))) halfvec_cosine_ops)
--> near_city|USING hnsw (v vector_l1_ops)
--> near_cosine|USING hnsw (v vector_cosine_ops) WITH (m='8', ef_construction='40')
--> near_half|USING hnsw (h halfvec_l2_ops) WHERE (kind < 18)
--> near_inner|USING hnsw (v vector_ip_ops) WITH (m='8')
SELECT relname, reloptions FROM pg_class WHERE relname LIKE 'near%' ORDER BY 1;
--> near|NULL
--> near_cast|NULL
--> near_city|NULL
--> near_cosine|{m=8,ef_construction=40}
--> near_half|NULL
--> near_inner|{m=8}
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY v <=> '[1,2,3]' LIMIT 2;
--> Limit
-->   ->  Sort
-->         Sort Key: ((v <=> '[1,2,3]'::vector))
-->         ->  Index Scan using near_cosine on d
-->               Order By: (v <=> '[1,2,3]'::vector)
SELECT id FROM d ORDER BY v <=> '[10,20,1]' LIMIT 2;
--> 1208
--> 1727
SELECT id FROM d ORDER BY cosine_distance(v, '[10,20,1]') LIMIT 2;
--> 1208
--> 1727
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY v <#> '[1,2,3]' LIMIT 2;
--> Limit
-->   ->  Sort
-->         Sort Key: ((v <#> '[1,2,3]'::vector))
-->         ->  Index Scan using near_inner on d
-->               Order By: (v <#> '[1,2,3]'::vector)
SELECT id FROM d ORDER BY v <#> '[1,2,3]' LIMIT 2;
--> 1926
--> 815
SELECT id FROM d ORDER BY -inner_product(v, '[1,2,3]') LIMIT 2;
--> 1926
--> 815
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY v <+> '[1,2,3]' LIMIT 2;
--> Limit
-->   ->  Sort
-->         Sort Key: ((v <+> '[1,2,3]'::vector))
-->         ->  Index Scan using near_city on d
-->               Order By: (v <+> '[1,2,3]'::vector)
SELECT id FROM d ORDER BY v <+> '[1,2,3]' LIMIT 2;
--> 1111
--> 975
SELECT id FROM d ORDER BY l1_distance(v, '[1,2,3]') LIMIT 2;
--> 1111
--> 975
EXPLAIN (COSTS off) SELECT id FROM d WHERE kind < 18 ORDER BY h <-> '[1,2]' LIMIT 2;
--> Limit
-->   ->  Sort
-->         Sort Key: ((h <-> '[1,2]'::halfvec))
-->         ->  Index Scan using near_half on d
-->               Order By: (h <-> '[1,2]'::halfvec)
-->               Filter: (kind < 18)
EXPLAIN (COSTS off) SELECT id FROM d WHERE kind < 19 ORDER BY h <-> '[1,2]' LIMIT 2;
--> Limit
-->   ->  Sort
-->         Sort Key: ((h <-> '[1,2]'::halfvec))
-->         ->  Seq Scan on d
-->               Filter: (kind < 19)
SELECT h FROM d WHERE kind < 18 ORDER BY h <-> '[1,2]' LIMIT 2;
--> [1,3]
--> [2,0]
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY v::halfvec(3) <=> '[10,20,1]' LIMIT 2;
--> Limit
-->   ->  Sort
-->         Sort Key: (((v)::halfvec <=> '[10,20,1]'::halfvec))
-->         ->  Index Scan using near_cast on d
-->               Order By: ((v)::halfvec <=> '[10,20,1]'::halfvec)
SELECT id FROM d ORDER BY v::halfvec(3) <=> '[10,20,1]' LIMIT 2;
--> 1208
--> 1727
SELECT count(*) FROM (SELECT id FROM d ORDER BY v <=> '[0,0,0]' LIMIT 2) x;
--> 2
INSERT INTO d VALUES (9004, 1, '[0,0,0]', '[0,0]');
SELECT id FROM d WHERE id > 9000 ORDER BY v <=> '[1,1,1]' LIMIT 9;
--> 9004
--> 9001
--> 9002
DELETE FROM d WHERE id = 9004;
ALTER INDEX near RENAME TO nearer;
ALTER TABLE d RENAME COLUMN v TO w;
EXPLAIN (COSTS off) SELECT id FROM d ORDER BY w <-> '[1,2,3]' LIMIT 3;
--> Limit
-->   ->  Sort
-->         Sort Key: ((w <-> '[1,2,3]'::vector))
-->         ->  Index Scan using nearer on d
-->               Order By: (w <-> '[1,2,3]'::vector)
DROP INDEX near_cast;
ALTER TABLE d ALTER COLUMN w TYPE vector(4) USING w || '[1]'::vector;
SELECT id FROM d ORDER BY w <-> '[1,2,3,1]' LIMIT 2;
--> 1111
--> 975
ALTER TABLE d DROP COLUMN h;
SELECT id FROM d ORDER BY w <-> '[1,2,3,1]' LIMIT 2;
--> 1111
--> 975
CREATE TABLE like_d (LIKE d INCLUDING ALL);
SELECT substr(indexdef, strpos(indexdef, 'USING')) FROM pg_indexes WHERE tablename = 'like_d' ORDER BY 1;
--> USING btree (id)
--> USING hnsw (w vector_cosine_ops) WITH (m='8', ef_construction='40')
--> USING hnsw (w vector_ip_ops) WITH (m='8')
--> USING hnsw (w vector_l1_ops)
--> USING hnsw (w vector_l2_ops)
SELECT id FROM like_d ORDER BY w <-> '[1,2,3,1]' LIMIT 1;
TRUNCATE d;
SELECT id FROM d ORDER BY w <-> '[1,2,3,1]' LIMIT 2;
INSERT INTO d VALUES (1, 1, '[1,2,3,4]');
SELECT id FROM d ORDER BY w <-> '[1,2,3,1]' LIMIT 2;
--> 1
DROP TABLE d, like_d;
CREATE TABLE p (id INT, v VECTOR(2)) PARTITION BY RANGE (id);
CREATE INDEX ON p USING hnsw (v vector_l2_ops);
--> NOTICE: index "p_v_idx" is only a name: silica reads every row of a partitioned table
CREATE TABLE p1 PARTITION OF p FOR VALUES FROM (0) TO (10);
INSERT INTO p VALUES (1, '[1,2]'), (2, '[1,1]');
SELECT id FROM p ORDER BY v <-> '[1,1]' LIMIT 1;
--> 2
CREATE TABLE same (id BIGINT, v VECTOR(2));
INSERT INTO same SELECT i, CASE WHEN i % 100 = 0 THEN '[1,1]' ELSE '[5,5]' END::vector FROM generate_series(1, 2000) i;
CREATE INDEX ON same USING hnsw (v vector_l2_ops);
SELECT count(*), sum(v)::text FROM (SELECT v FROM same ORDER BY v <-> '[0,0]' LIMIT 30) x;
--> 30|[70,70]
SET maintenance_work_mem = '1MB';
CREATE TABLE much (id BIGINT, v VECTOR(200));
INSERT INTO much SELECT i, array_fill(i::real, ARRAY[200])::vector FROM generate_series(1, 5000) i;
CREATE INDEX ON much USING hnsw (v vector_l2_ops) WITH (m = 2, ef_construction = 4);
--> NOTICE: hnsw graph no longer fits into maintenance_work_mem after 4096 tuples
SELECT id FROM much ORDER BY v <-> array_fill(4999::real, ARRAY[200])::vector LIMIT 2;
--> 4999
--> 4998
DROP EXTENSION vector CASCADE;
--> NOTICE: drop cascades to 7 other objects

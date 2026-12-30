CREATE EXTENSION pg_trgm;
CREATE EXTENSION btree_gin;
CREATE TABLE p (id INTEGER PRIMARY KEY, tenant INTEGER, first TEXT, last VARCHAR(30), tags TEXT[], doc JSONB, at DATE);
INSERT INTO p SELECT i, i % 7, 'first' || i, 'last' || (i * 31 % 1000), ARRAY['t' || i % 5, 'u' || i % 11], jsonb_build_object('a', i % 13, 'b', jsonb_build_array(i % 3)), DATE '2026-01-01' + i % 30 FROM generate_series(1, 2000) i;
INSERT INTO p VALUES (3001, NULL, NULL, 'only last99', NULL, NULL, NULL), (3002, 3, 'only first99', NULL, '{}', '{}', NULL), (3003, NULL, NULL, NULL, NULL, NULL, NULL);
CREATE INDEX p_names ON p USING gin (first gin_trgm_ops, last gin_trgm_ops);
CREATE INDEX p_all ON p USING gin (tenant, tags, doc, lower(first), at) WHERE id > 100;
CREATE INDEX p_two ON p USING gin (tenant int4_ops, (doc -> 'b'));
CREATE INDEX p_gist ON p USING gist (first gist_trgm_ops, last gist_trgm_ops);
CREATE INDEX bad ON p USING gin (tenant text_ops, tags);
--> ERROR 42804: operator class "text_ops" does not accept data type integer
CREATE INDEX bad ON p USING gin (tags DESC, tenant);
--> ERROR 0A000: access method "gin" does not support ASC/DESC options
CREATE UNIQUE INDEX bad ON p USING gin (tags, tenant);
--> ERROR 0A000: access method "gin" does not support unique indexes
CREATE INDEX bad ON p USING gin (tags) INCLUDE (tenant);
--> ERROR 0A000: access method "gin" does not support included columns
SELECT count(*), min(id) FROM p WHERE first LIKE '%99%';
--> 39|99
SELECT count(*), min(id) FROM p WHERE last LIKE '%t99%';
--> 23|32
SELECT count(*), min(id) FROM p WHERE first LIKE '%99%' OR last LIKE '%99%';
--> 78|29
SELECT count(*), min(id) FROM p WHERE first LIKE '%199%' AND last LIKE '%2%';
--> 2|1991
SELECT count(*), min(id) FROM p WHERE first ILIKE '%FIRST19%' AND last ~ '9$';
--> 12|19
SELECT count(*), min(id) FROM p WHERE tenant = 3 AND tags @> '{t1}' AND id > 100;
--> 55|101
SELECT count(*), min(id) FROM p WHERE tenant IN (3, 5) AND tags @> '{t1,u4}' AND id > 200;
--> 9|411
SELECT count(*), min(id) FROM p WHERE tenant = ANY ('{3,5}') AND doc @> '{"a": 4}' AND id > 200;
--> 39|264
SELECT count(*), min(id) FROM p WHERE tenant = 3 AND id > 100;
--> 273|101
SELECT count(*), min(id) FROM p WHERE tenant = 3;
--> 287|3
SELECT count(*), min(id) FROM p WHERE tenant = 3 AND doc -> 'b' @> '1';
--> 95|10
SELECT count(*), min(id) FROM p WHERE doc -> 'b' @> '[1]';
--> 667|1
SELECT count(*), min(id) FROM p WHERE lower(first) = 'first555' AND id > 100;
--> 1|555
SELECT count(*), min(id) FROM p WHERE at = '2026-01-05' AND tenant = 2 AND id > 100;
--> 9|184
SELECT count(*), min(id) FROM p WHERE at = '2026-01-05' OR tenant = 2 AND id > 100;
--> 329|4
SELECT count(*), min(id) FROM p WHERE tenant = NULL AND id > 100;
--> 0|NULL
SELECT count(*), min(id) FROM p WHERE tenant = 99999999999 AND id > 100;
--> 0|NULL
SELECT count(*), min(id) FROM p WHERE tenant = 3.5 AND id > 100;
--> 0|NULL
SELECT count(*), min(id) FROM p WHERE tenant IN (SELECT 3) AND id > 100;
--> 273|101
SELECT count(*), min(id) FROM p WHERE tenant IS NULL AND id > 100;
--> 2|3001
UPDATE p SET tenant = 50, tags = '{zz}' WHERE id BETWEEN 500 AND 510;
DELETE FROM p WHERE id BETWEEN 520 AND 530;
SELECT count(*), min(id) FROM p WHERE tenant = 50 AND id > 100;
--> 11|500
SELECT count(*), min(id) FROM p WHERE tenant = 50 AND tags @> '{zz}' AND id > 100;
--> 11|500
SELECT count(*), min(id) FROM p WHERE tags @> '{t1}' AND id > 100;
--> 376|101
SELECT indexdef FROM pg_indexes WHERE tablename = 'p' AND indexname <> 'p_two' ORDER BY indexname;
--> CREATE INDEX p_all ON public.p USING gin (tenant, tags, doc, lower(first), at) WHERE (id > 100)
--> CREATE INDEX p_gist ON public.p USING gist (first gist_trgm_ops, last gist_trgm_ops)
--> CREATE INDEX p_names ON public.p USING gin (first gin_trgm_ops, last gin_trgm_ops)
--> CREATE UNIQUE INDEX p_pkey ON public.p USING btree (id)
ALTER TABLE p ALTER COLUMN last TYPE TEXT;
ALTER TABLE p ALTER COLUMN tenant TYPE BIGINT;
SELECT count(*), min(id) FROM p WHERE tenant = 3 AND tags @> '{t1}' AND id > 100;
--> 54|101
CREATE EXTENSION btree_gist;
CREATE TABLE a (n TEXT, EXCLUDE USING gist (n gist_trgm_ops WITH =));
INSERT INTO a VALUES ('abc');
INSERT INTO a VALUES ('abc');
--> ERROR 23P01: conflicting key value violates exclusion constraint "a_n_excl"
INSERT INTO a VALUES ('abd');
CREATE TABLE b (n TEXT, r INT4RANGE, EXCLUDE USING gist (n gist_trgm_ops WITH =, r WITH &&));
INSERT INTO b VALUES ('abc', '[1,5)');
INSERT INTO b VALUES ('abc', '[2,5)');
--> ERROR 23P01: conflicting key value violates exclusion constraint "b_n_r_excl"
INSERT INTO b VALUES ('abd', '[2,5)');
CREATE TABLE c (n TEXT, m INTEGER, EXCLUDE USING gist (n gist_trgm_ops WITH =, m WITH =));
INSERT INTO c VALUES ('abc', 1);
INSERT INTO c VALUES ('abc', 1);
--> ERROR 23P01: conflicting key value violates exclusion constraint "c_n_m_excl"
INSERT INTO c VALUES ('abc', 2);

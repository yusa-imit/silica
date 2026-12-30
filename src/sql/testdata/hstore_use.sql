CREATE EXTENSION hstore;
CREATE TABLE t (id int PRIMARY KEY, h hstore, k text, hs hstore[] DEFAULT '{}'::hstore[] NOT NULL, d hstore DEFAULT ''::hstore NOT NULL);
INSERT INTO t VALUES (1, 'a=>1,b=>2', 'a'), (2, 'a=>NULL', 'b'), (3, NULL, 'c'), (4, '', 'd'), (5, 'b=>2,a=>1', 'a');
INSERT INTO t (id, h) VALUES (6, hstore('k','v')), (7, 'x=>"y z"');
INSERT INTO t (id, h) VALUES (8, 5);
--> ERROR 42804: column "h" is of type hstore but expression is of type integer
SELECT id, h, h -> k, h ? k, h - k FROM t ORDER BY id;
--> 1|"a"=>"1", "b"=>"2"|1|t|"b"=>"2"
--> 2|"a"=>NULL|NULL|f|"a"=>NULL
--> 3|NULL|NULL|NULL|NULL
--> 4||NULL|f|
--> 5|"a"=>"1", "b"=>"2"|1|t|"b"=>"2"
--> 6|"k"=>"v"|NULL|NULL|NULL
--> 7|"x"=>"y z"|NULL|NULL|NULL
SELECT id FROM t WHERE h ? 'a' ORDER BY id;
--> 1
--> 2
--> 5
SELECT id FROM t WHERE h @> 'a=>1' ORDER BY id;
--> 1
--> 5
SELECT id FROM t WHERE h = 'b=>2,a=>1' ORDER BY id;
--> 1
--> 5
SELECT id FROM t WHERE h -> 'a' = '1' ORDER BY id;
--> 1
--> 5
SELECT id FROM t WHERE (h -> 'a')::int > 0 ORDER BY id;
--> 1
--> 5
SELECT id, h FROM t WHERE h IN ('a=>1,b=>2', 'x=>"y z"') ORDER BY id;
--> 1|"a"=>"1", "b"=>"2"
--> 5|"a"=>"1", "b"=>"2"
--> 7|"x"=>"y z"
SELECT h, count(*) FROM t GROUP BY h ORDER BY h NULLS FIRST;
--> NULL|1
--> |1
--> "a"=>NULL|1
--> "a"=>"1", "b"=>"2"|2
--> "k"=>"v"|1
--> "x"=>"y z"|1
SELECT DISTINCT h FROM t ORDER BY h;
-->
--> "a"=>NULL
--> "a"=>"1", "b"=>"2"
--> "k"=>"v"
--> "x"=>"y z"
--> NULL
SELECT max(h) FROM t;
--> ERROR 42883: function max(hstore) does not exist
SELECT array_agg(h ORDER BY id) FROM t WHERE id < 3;
--> {"\"a\"=>\"1\", \"b\"=>\"2\"","\"a\"=>NULL"}
SELECT string_agg(h::text, '; ' ORDER BY id) FROM t;
--> "a"=>"1", "b"=>"2"; "a"=>NULL; ; "a"=>"1", "b"=>"2"; "k"=>"v"; "x"=>"y z"
SELECT id, key, value FROM t, each(h) ORDER BY id, key;
--> 1|a|1
--> 1|b|2
--> 2|a|NULL
--> 5|a|1
--> 5|b|2
--> 6|k|v
--> 7|x|y z
SELECT id, (each(h)).* FROM t ORDER BY 1, 2;
--> 1|a|1
--> 1|b|2
--> 2|a|NULL
--> 5|a|1
--> 5|b|2
--> 6|k|v
--> 7|x|y z
SELECT id, e.key FROM t CROSS JOIN LATERAL each(t.h) AS e WHERE e.value = '2' ORDER BY 1;
--> 1|b
--> 5|b
SELECT DISTINCT skeys(h) FROM t ORDER BY 1;
--> a
--> b
--> k
--> x
SELECT key, count(*) FROM (SELECT (each(h)).key FROM t) AS s GROUP BY key ORDER BY 2 DESC, 1;
--> a|3
--> b|2
--> k|1
--> x|1
UPDATE t SET h = h || 'c=>3' WHERE id = 1 RETURNING h;
--> "a"=>"1", "b"=>"2", "c"=>"3"
UPDATE t SET h = h || hstore('n', id::text) WHERE id = 3 RETURNING h;
--> NULL
UPDATE t SET h['z'] = '9' WHERE id IN (1, 3) RETURNING h;
--> "a"=>"1", "b"=>"2", "c"=>"3", "z"=>"9"
--> "z"=>"9"
UPDATE t SET h['z'] = NULL WHERE id = 1 RETURNING h;
--> "a"=>"1", "b"=>"2", "c"=>"3", "z"=>NULL
UPDATE t SET h[NULL] = '9' WHERE id = 1;
--> ERROR 22004: hstore subscript in assignment must not be null
UPDATE t SET h['a']['b'] = '9' WHERE id = 1;
--> ERROR 0A000: hstore allows only one subscript
UPDATE t SET h['i'] = 5 WHERE id = 1 RETURNING h;
--> "a"=>"1", "b"=>"2", "c"=>"3", "i"=>"5", "z"=>NULL
UPDATE t SET h = delete(h, 'z') WHERE id = 1 RETURNING h;
--> "a"=>"1", "b"=>"2", "c"=>"3", "i"=>"5"
UPDATE t SET hs = ARRAY['a=>1'::hstore, 'b=>2'] WHERE id = 1 RETURNING hs;
--> {"\"a\"=>\"1\"","\"b\"=>\"2\""}
UPDATE t SET hs = hs || 'c=>3'::hstore WHERE id = 1 RETURNING hs, hs[2], hs[2] -> 'b', array_length(hs, 1);
--> {"\"a\"=>\"1\"","\"b\"=>\"2\"","\"c\"=>\"3\""}|"b"=>"2"|2|3
SELECT '{"a=>1","\"b\"=>\"2\""}'::hstore[];
--> {"\"a\"=>\"1\"","\"b\"=>\"2\""}
SELECT ARRAY[]::hstore[] || 'a=>1'::hstore;
--> {"\"a\"=>\"1\""}
SELECT hstore(t) FROM t WHERE id = 2;
--> "d"=>"", "h"=>"\"a\"=>NULL", "k"=>"b", "hs"=>"{}", "id"=>"2"
SELECT hstore(t.*) FROM t WHERE id = 2;
--> "d"=>"", "h"=>"\"a\"=>NULL", "k"=>"b", "hs"=>"{}", "id"=>"2"
SELECT hstore(ROW(1, true, NULL, 'x'));
--> "f1"=>"1", "f2"=>"t", "f3"=>NULL, "f4"=>"x"
SELECT hstore(s) FROM (SELECT 1 AS a, 'x' AS b, 1.50 AS c, true AS d, '2020-01-02'::date AS e, ARRAY[1,2] AS f) s;
--> "a"=>"1", "b"=>"x", "c"=>"1.50", "d"=>"t", "e"=>"2020-01-02", "f"=>"{1,2}"
CREATE TYPE pt AS (x int, y numeric, z text, ok boolean, at date);
SELECT populate_record(NULL::pt, 'x=>1, y=>2.50, z=>"a b", ok=>t, at=>2020-01-02, q=>7');
--> (1,2.50,"a b",t,2020-01-02)
SELECT populate_record(ROW(9,8,'z',false,NULL)::pt, 'x=>1, z=>NULL');
--> (1,8,,f,)
SELECT ROW(9,8,'z',false,NULL)::pt #= 'x=>5'::hstore;
--> (5,8,z,f,)
SELECT (ROW(9,8,'z',false,NULL)::pt #= hstore('x','5')).x;
--> 5
SELECT populate_record(NULL::pt, 'x=>abc');
--> ERROR 22P02: invalid input syntax for type integer: "abc"
SELECT populate_record(NULL::pt, NULL), populate_record(ROW(9,8,'z',false,NULL)::pt, NULL);
--> NULL|(9,8,z,f,)
SELECT (populate_record(t, 'id=>77')).id FROM t WHERE id = 1;
--> 77
CREATE TABLE audit (n serial, old hstore, new hstore, changed hstore);
CREATE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN INSERT INTO audit (old, new, changed) VALUES (hstore(OLD), hstore(NEW), hstore(NEW.*) - hstore(OLD.*) - ARRAY['hs']); NEW := NEW #= hstore('k', 'changed'); NEW.d := NEW.d || 'seen=>t'; NEW.d['by'] := 'trigger'; RETURN NEW; END $$;
CREATE TRIGGER g BEFORE UPDATE ON t FOR EACH ROW EXECUTE FUNCTION f();
UPDATE t SET h = 'only=>1' WHERE id = 4 RETURNING id, h, k, d;
--> 4|"only"=>"1"|changed|"by"=>"trigger", "seen"=>"t"
SELECT changed, old -> 'h' FROM audit;
--> "h"=>"\"only\"=>\"1\""|
CREATE FUNCTION total(h hstore) RETURNS int LANGUAGE sql AS $$ SELECT sum(value::int)::int FROM each(h) $$;
SELECT total('a=>1,b=>41');
--> 42
CREATE FUNCTION merged(a hstore, b hstore DEFAULT 'z=>0') RETURNS hstore LANGUAGE plpgsql AS $$ DECLARE r hstore := ''; e record; BEGIN r := a || b; FOR e IN SELECT * FROM each(r) LOOP r := r || hstore(e.key || '2', e.value); END LOOP; RETURN r; END $$;
SELECT merged('a=>1'), merged('a=>1', 'b=>2');
--> "a"=>"1", "z"=>"0", "a2"=>"1", "z2"=>"0"|"a"=>"1", "b"=>"2", "a2"=>"1", "b2"=>"2"
CREATE VIEW v AS SELECT id, h -> 'a' AS a, h ? 'b' AS b, h || 'v=>1' AS more, h - 'a'::text AS less, akeys(h) AS keys, hstore('a', k) AS made FROM t;
SELECT * FROM v WHERE id < 3 ORDER BY id;
--> 1|1|t|"a"=>"1", "b"=>"2", "c"=>"3", "i"=>"5", "v"=>"1"|"b"=>"2", "c"=>"3", "i"=>"5"|{a,b,c,i}|"a"=>"a"
--> 2|NULL|f|"a"=>NULL, "v"=>"1"||{a}|"a"=>"b"
CREATE VIEW w AS SELECT t.id, e.key, e.value, skeys(t.h) AS s FROM t, LATERAL each(t.h) e(key, value);
SELECT * FROM w ORDER BY 1, 2, 4;
--> 1|a|1|a
--> 1|a|1|b
--> 1|a|1|c
--> 1|a|1|i
--> 1|b|2|a
--> 1|b|2|b
--> 1|b|2|c
--> 1|b|2|i
--> 1|c|3|a
--> 1|c|3|b
--> 1|c|3|c
--> 1|c|3|i
--> 1|i|5|a
--> 1|i|5|b
--> 1|i|5|c
--> 1|i|5|i
--> 2|a|NULL|a
--> 3|z|9|z
--> 4|only|1|only
--> 5|a|1|a
--> 5|a|1|b
--> 5|b|2|a
--> 5|b|2|b
--> 6|k|v|k
--> 7|x|y z|x
ALTER TABLE t ADD CONSTRAINT c CHECK (NOT h ? 'forbidden');
INSERT INTO t (id, h) VALUES (20, 'forbidden=>1');
--> ERROR 23514: new row for relation "t" violates check constraint "c"
ALTER TABLE t ADD COLUMN g text GENERATED ALWAYS AS (h -> 'a') STORED;
SELECT id, g FROM t ORDER BY id;
--> 1|1
--> 2|NULL
--> 3|NULL
--> 4|NULL
--> 5|1
--> 6|NULL
--> 7|NULL
CREATE INDEX t_a ON t ((h -> 'a'));
CREATE INDEX t_h ON t (h);
CREATE UNIQUE INDEX t_u ON t (h, id);
CREATE INDEX t_hash ON t USING hash (h);
CREATE INDEX t_gin ON t USING gin (h);
CREATE INDEX t_gist ON t USING gist (h);
CREATE INDEX t_gin2 ON t USING gin (h gin_hstore_ops);
SELECT id FROM t WHERE h = 'x=>"y z"';
--> 7
SELECT id FROM t WHERE h ? 'x';
--> 7
SELECT id FROM t WHERE h @> 'x=>"y z"';
--> 7
SELECT id FROM t WHERE h ?& ARRAY['x'];
--> 7
SELECT id FROM t WHERE h ?| ARRAY['x','only'] ORDER BY 1;
--> 4
--> 7
SELECT h FROM t ORDER BY h;
--> "a"=>NULL
--> "a"=>"1", "b"=>"2"
--> "a"=>"1", "b"=>"2", "c"=>"3", "i"=>"5"
--> "k"=>"v"
--> "only"=>"1"
--> "x"=>"y z"
--> "z"=>"9"
SELECT h FROM t WHERE h > 'a=>1';
--> ERROR 42883: operator does not exist: hstore > unknown
CREATE TABLE u (h hstore PRIMARY KEY);
INSERT INTO u VALUES ('a=>1'), ('a=>1');
--> ERROR 23505: duplicate key value violates unique constraint "u_pkey"
INSERT INTO u VALUES ('a=>1'), ('a=>2,b=>"q"') ON CONFLICT DO NOTHING;
INSERT INTO u VALUES ('b=>q, a=>2') ON CONFLICT (h) DO UPDATE SET h = u.h || 'again=>1' RETURNING h;
--> "a"=>"2", "b"=>"q", "again"=>"1"
SELECT column_name, data_type, udt_name FROM information_schema.columns WHERE table_name = 't' ORDER BY ordinal_position;
--> id|integer|int4
--> h|USER-DEFINED|hstore
--> k|text|text
--> hs|ARRAY|_hstore
--> d|USER-DEFINED|hstore
--> g|text|text
SELECT attname, format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 't'::regclass AND attnum > 0 ORDER BY attnum;
--> id|integer
--> h|hstore
--> k|text
--> hs|hstore[]
--> d|hstore
--> g|text
SELECT extname, extversion FROM pg_extension WHERE extname = 'hstore';
--> hstore|1.8
SELECT typname, typcategory, typtype FROM pg_type WHERE typname IN ('hstore', '_hstore') ORDER BY 1;
--> _hstore|A|b
--> hstore|U|b
SELECT to_jsonb(u) FROM u ORDER BY h;
--> {"h": {"a": "1"}}
--> {"h": {"a": "2", "b": "q", "again": "1"}}
SELECT row_to_json(u) FROM u ORDER BY h;
--> {"h":{"a": "1"}}
--> {"h":{"a": "2", "b": "q", "again": "1"}}
SELECT to_json('a=>1'::hstore), to_jsonb('a=>1'::hstore), json_build_object('h', 'a=>1'::hstore), jsonb_agg(h) FROM u;
--> {"a": "1"}|{"a": "1"}|{"h" : {"a": "1"}}|[{"a": "1"}, {"a": "2", "b": "q", "again": "1"}]
SELECT u FROM u ORDER BY h;
--> ("""a""=>""1""")
--> ("""a""=>""2"", ""b""=>""q"", ""again""=>""1""")
SELECT coalesce(NULL, 'a=>1'::hstore), coalesce(h, 'a=>1') FROM t WHERE id = 7;
--> "a"=>"1"|"x"=>"y z"
SELECT CASE WHEN true THEN 'a=>1' ELSE h END FROM t WHERE id = 7;
--> "a"=>"1"
SELECT 'a=>1'::hstore UNION SELECT 'a=>1' UNION SELECT 'b=>1' ORDER BY 1;
--> "a"=>"1"
--> "b"=>"1"
PREPARE p AS SELECT id FROM t WHERE h @> $1 AND h ? $2;
EXECUTE p('x=>"y z"', 'x');
--> 7
PREPARE q(hstore) AS SELECT $1 -> 'a', $1 || 'b=>2';
EXECUTE q('a=>1');
--> 1|"a"=>"1", "b"=>"2"
ALTER TABLE t ALTER COLUMN k TYPE hstore USING hstore('was', k);
--> ERROR 0A000: cannot alter type of a column used by a view or rule
SELECT k FROM t ORDER BY id LIMIT 2;
--> a
--> b
ALTER TABLE t ALTER COLUMN k TYPE text;
--> ERROR 0A000: cannot alter type of a column used by a view or rule
SELECT k FROM t ORDER BY id LIMIT 2;
--> a
--> b
CREATE TABLE big (id int PRIMARY KEY, h hstore, j jsonb);
INSERT INTO big SELECT i, hstore('k' || i % 100, i::text) || hstore('all', NULL), jsonb_build_object('k' || i % 100, i) FROM generate_series(1, 3000) i;
CREATE INDEX big_h ON big USING gin (h);
CREATE INDEX big_j ON big USING gin (j);
SELECT count(*) FROM big WHERE h ? 'k7';
--> 30
SELECT count(*) FROM big WHERE h ?| ARRAY['k7','k8',NULL];
--> 60
SELECT count(*) FROM big WHERE h ?& ARRAY['k7','all'];
--> 30
SELECT count(*) FROM big WHERE h ?& ARRAY['k7','k8'];
--> 0
SELECT count(*) FROM big WHERE h ?& ARRAY[]::text[];
--> 3000
SELECT count(*) FROM big WHERE h ?| ARRAY[]::text[];
--> 0
SELECT id FROM big WHERE h @> 'k7=>207';
--> 207
SELECT count(*) FROM big WHERE h @> 'all=>NULL';
--> 3000
SELECT count(*) FROM big WHERE h @> '';
--> 3000
SELECT count(*) FROM big WHERE j ? 'k7';
--> 30
SELECT count(*) FROM big WHERE j ?| ARRAY['k7','k8'];
--> 60
UPDATE big SET h = delete(h, 'k7') WHERE h ? 'k7' AND id < 1000;
SELECT count(*) FROM big WHERE h ? 'k7';
--> 20
DELETE FROM big WHERE h ? 'k8';
SELECT count(*) FROM big WHERE h ?| ARRAY['k7','k8'];
--> 20
CREATE TABLE vv (v tsvector); CREATE INDEX ON vv USING gin (v tsvector_ops);
SELECT opcname, amname FROM pg_opclass c JOIN pg_am a ON a.oid = c.opcmethod WHERE opcname LIKE '%hstore%' ORDER BY 1;
--> btree_hstore_ops|btree
--> gin_hstore_ops|gin
--> gist_hstore_ops|gist
--> hash_hstore_ops|hash
SELECT proname FROM pg_proc WHERE proname = 'nothing_here';
CREATE TABLE gone (h hstore);
CREATE INDEX ON gone USING gist (h);
CREATE INDEX ON gone USING hash (h);
CREATE INDEX ON gone USING gin (h gin_hstore_ops);
CREATE INDEX ON gone USING gin (h btree_hstore_ops);
--> ERROR 42704: operator class "btree_hstore_ops" does not exist for access method "gin"
CREATE INDEX ON gone (h hstore_ops);
--> ERROR 42704: operator class "hstore_ops" does not exist for access method "btree"
SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'gone' ORDER BY 1;
--> gone_h_idx|CREATE INDEX gone_h_idx ON public.gone USING gist (h)
--> gone_h_idx1|CREATE INDEX gone_h_idx1 ON public.gone USING hash (h)
--> gone_h_idx2|CREATE INDEX gone_h_idx2 ON public.gone USING gin (h)
CREATE TABLE whole (id int, j jsonb, h hstore, a int[]);
CREATE FUNCTION parts() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN NEW.a[2] := 5; NEW.j['by'] := '1'; RETURN NEW; END $$;
CREATE TRIGGER of_parts BEFORE INSERT ON whole FOR EACH ROW EXECUTE FUNCTION parts();
INSERT INTO whole VALUES (1, '{}', '', '{1}') RETURNING *;
--> 1|{"by": 1}||{1,5}
CREATE OR REPLACE FUNCTION parts() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN NEW.h['by'] := 1; RETURN NEW; END $$;
INSERT INTO whole VALUES (1, '{}', '', '{1}') RETURNING *;
--> 1|{}|"by"=>"1"|{1}
DO $$ DECLARE h hstore; t whole; BEGIN h['a'] := '1'; h['b'] := h['a'] || 'x'; t.h := h; t.h['c'] := 'z'; RAISE NOTICE '% % %', h, t, t.h['c']; END $$;
--> NOTICE: "a"=>"1", "b"=>"1x" (,,"""a""=>""1"", ""b""=>""1x"", ""c""=>""z""",) z
CREATE TYPE ct AS (x int, h hstore);
CREATE TABLE x (c ct, hh hstore[]);
INSERT INTO x VALUES (ROW(1, 'a=>1'), ARRAY['a=>1'::hstore]);
UPDATE x SET c.h['b'] = '2', hh[1]['c'] = '5' RETURNING *;
--> ERROR 22P02: invalid input syntax for type integer: "c"
UPDATE x SET c.h['b'] = '2' RETURNING *;
--> (1,"""a""=>""1"", ""b""=>""2""")|{"\"a\"=>\"1\""}
SELECT (c).h -> 'b', (c).h['b'], hh[1] -> 'a', hh[1]['a'] FROM x;
--> ERROR 22P02: invalid input syntax for type integer: "a"
INSERT INTO x (c.h['z']) VALUES ('q') RETURNING *;
--> (,"""z""=>""q""")|NULL
DO $$ DECLARE h hstore := 'a=>1'; BEGIN h[NULL] := '1'; END $$;
--> ERROR 22004: hstore subscript in assignment must not be null
DO $$ DECLARE h hstore := 'a=>1'; BEGIN h['a']['b'] := '1'; END $$;
--> ERROR 0A000: hstore allows only one subscript
DO $$ DECLARE h hstore := 'a=>1'; BEGIN h['a'] := NULL; h[1] := 2.50; RAISE NOTICE '%', h; h := NULL; h['q'] := true; RAISE NOTICE '%', h; END $$;
--> NOTICE: "1"=>"2.50", "a"=>NULL
--> NOTICE: "q"=>"true"
DO $$ DECLARE h hstore := 'a=>1'; k text; v text; BEGIN FOR k, v IN SELECT * FROM each('a=>1,b=>NULL'::hstore) LOOP RAISE NOTICE '% %', k, v; END LOOP; h := h || hstore('n', 'm'); FOREACH k IN ARRAY akeys(h) LOOP RAISE NOTICE '%', h -> k; END LOOP; IF h ? 'a' THEN RAISE NOTICE 'yes'; END IF; END $$;
--> NOTICE: a 1
--> NOTICE: b <NULL>
--> NOTICE: 1
--> NOTICE: m
--> NOTICE: yes
DROP TABLE whole, x;
DROP TYPE ct;
DROP FUNCTION parts;
DROP EXTENSION hstore;
--> ERROR 2BP01: cannot drop extension hstore because other objects depend on it
DROP FUNCTION total;
ALTER TABLE u ALTER COLUMN h TYPE jsonb USING h::jsonb;
SELECT * FROM u ORDER BY 1;
--> {"a": "1"}
--> {"a": "2", "b": "q", "again": "1"}

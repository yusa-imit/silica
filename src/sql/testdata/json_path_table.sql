CREATE TABLE posts (id INTEGER PRIMARY KEY, data JSONB, path JSONPATH);
INSERT INTO posts VALUES (1, '{"tags": ["new", "red"], "price": 5}', '$.tags[*]'), (2, '{"tags": ["old"], "price": 12.5, "by": {"name": "Kim"}}', 'strict $.by.name'), (3, NULL, '$.price ? (@ > 10)'), (4, '{"price": "7"}', NULL);
SELECT * FROM posts ORDER BY id;
--> 1|{"tags": ["new", "red"], "price": 5}|$."tags"[*]
--> 2|{"by": {"name": "Kim"}, "tags": ["old"], "price": 12.5}|strict $."by"."name"
--> 3|NULL|$."price"?(@ > 10)
--> 4|{"price": "7"}|NULL
SELECT id FROM posts WHERE data @? '$.tags[*] ? (@ == "new")' ORDER BY id;
--> 1
SELECT id FROM posts WHERE data @@ '$.price > 6' ORDER BY id;
--> 2
SELECT id, data @@ '$.price > 6', data @? '$.by' FROM posts ORDER BY id;
--> 1|f|f
--> 2|t|t
--> 3|NULL|NULL
--> 4|NULL|f
SELECT id, data @? path FROM posts ORDER BY id;
--> 1|t
--> 2|t
--> 3|NULL
--> 4|NULL
SELECT id, jsonb_path_query(data, path, silent => true) FROM posts ORDER BY id;
--> 1|"new"
--> 1|"red"
--> 2|"Kim"
SELECT p.id, t FROM posts p, jsonb_path_query(p.data, '$.tags[*]') AS t ORDER BY 1, 2;
--> 1|"new"
--> 1|"red"
--> 2|"old"
SELECT p.id, t.* FROM posts p CROSS JOIN LATERAL jsonb_path_query(p.data, '$.tags[*]') WITH ORDINALITY AS t (tag, nr) ORDER BY 1, 3;
--> 1|"new"|1
--> 1|"red"|2
--> 2|"old"|1
SELECT p.id, t FROM posts p LEFT JOIN jsonb_path_query(p.data, '$.tags[*]') t ON true ORDER BY 1, 2;
--> 1|"new"
--> 1|"red"
--> 2|"old"
--> 3|NULL
--> 4|NULL
SELECT count(*) FROM posts WHERE NOT data @? '$.by';
--> 2
SELECT path::text, pg_typeof(path), length(path::text) FROM posts WHERE id = 1;
--> $."tags"[*]|jsonpath|11
SELECT '$.a'::text::jsonpath, '$.a'::varchar::jsonpath, jsonpath '$.b', CAST('$.c' AS JSONPATH);
--> $."a"|$."a"|$."b"|$."c"
SELECT path = path FROM posts;
--> ERROR 42883: operator does not exist: jsonpath = jsonpath
SELECT 1::jsonpath;
--> ERROR 42846: cannot cast type integer to jsonpath
SELECT '$'::jsonb::jsonpath;
--> ERROR 22P02: invalid input syntax for type json
SELECT '"$"'::jsonb::jsonpath;
--> ERROR 42846: cannot cast type jsonb to jsonpath
INSERT INTO posts VALUES (5, NULL, '$.a.');
--> ERROR 42601: syntax error at end of jsonpath input
SELECT data @? 'x' FROM posts WHERE false;
--> ERROR 42601: syntax error at end of jsonpath input
SELECT data @@ 'x' FROM posts WHERE false;
--> ERROR 42601: syntax error at end of jsonpath input
SELECT '{"a": 1}' @? '$.a';
--> t
SELECT '{"a": 1}'::jsonb @@ '$.a == 1', '{"a": 1}' @@ '$.a == 1'::jsonpath, '{"a": 1}' @? '$.a'::jsonpath;
--> t|t|t
SELECT jsonb_path_exists('{"a": 1}', NULL), jsonb_path_exists(NULL, '$'), jsonb_path_exists('{"a": 1}', '$', NULL), jsonb_path_query_first('{"a": 1}', '$', '{}', NULL);
--> NULL|NULL|NULL|NULL
SELECT * FROM jsonb_path_query(NULL, '$');
SELECT * FROM jsonb_path_query('{"a": [1, 2]}', '$.a[*]') q WHERE q::int > 1;
--> 2
SELECT sum(q::text::int) FROM jsonb_path_query('{"a": [1, 2]}', '$.a[*]') q;
--> 3
SELECT jsonb_path_query('{"a": [1, 2]}', '$.a[*]')::int + 1;
--> 2
--> 3
SELECT ARRAY['$.a', '$.b']::jsonpath[], '{$.a}'::jsonpath[];
--> {"$.\"a\"","$.\"b\""}|{"$.\"a\""}
CREATE VIEW cheap AS SELECT id, data FROM posts WHERE data @? '$.price ? (@ < 10)' AND data @@ '$.price < 10';
SELECT id FROM cheap;
--> 1
SELECT pg_get_viewdef('cheap'::regclass) LIKE '%@?%';
--> t
CREATE INDEX posts_data ON posts USING gin (data);
CREATE INDEX posts_new ON posts (id) WHERE data @? '$.tags[*] ? (@ == "new")';
SELECT id FROM posts WHERE data @? '$.tags[*] ? (@ == "new")' ORDER BY id;
--> 1
ALTER TABLE posts ADD CHECK (data @@ '$.price != 13');
UPDATE posts SET data = '{"price": 13}' WHERE id = 1;
--> ERROR 23514: new row for relation "posts" violates check constraint "posts_data_check"
UPDATE posts SET path = '$.x' WHERE id = 1 RETURNING path;
--> $."x"
ALTER TABLE posts ALTER COLUMN path TYPE text;
ALTER TABLE posts ALTER COLUMN path TYPE jsonpath USING path::jsonpath;
SELECT column_name, data_type, udt_name FROM information_schema.columns WHERE table_name = 'posts' ORDER BY 1;
--> data|jsonb|jsonb
--> id|integer|int4
--> path|jsonpath|jsonpath
SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'posts'::regclass AND attname = 'path';
--> jsonpath
SELECT COALESCE(path, '$.none') FROM posts ORDER BY id;
--> $."x"
--> strict $."by"."name"
--> $."price"?(@ > 10)
--> $."none"
SELECT CASE WHEN id = 1 THEN path ELSE '$.z' END FROM posts ORDER BY id;
--> $."x"
--> $."z"
--> $."z"
--> $."z"
SELECT path FROM posts WHERE id = 2 UNION ALL SELECT '$.u';
--> strict $."by"."name"
--> $."u"
SELECT json_build_object('p', path) FROM posts WHERE id = 2;
--> {"p" : "strict $.\"by\".\"name\""}
CREATE FUNCTION has(d JSONB, p JSONPATH) RETURNS BOOLEAN LANGUAGE sql IMMUTABLE AS 'SELECT d @? p';
SELECT has('{"a": 1}', '$.a'), has('{"a": 1}', '$.b');
--> t|f
SELECT jsonb_set(jsonb_in => '{"a": 1}', path => '{b}', replacement => '2', create_if_missing => false), jsonb_set('{"a": 1}', '{b}', replacement => '2');
--> {"a": 1}|{"a": 1, "b": 2}
SELECT jsonb_path_exists(target => '{"a": 1}', path => '$.a', silent => true);
--> t
SELECT jsonb_path_exists(path => '$.a', target => '{"a": 1}');
--> t
SELECT jsonb_path_exists('{"a": 1}', path => '$.a', path => '$.b');
--> ERROR 42601: argument name "path" used more than once
SELECT make_date(year => 2024, month => 2, day => 29), make_timestamp(2024, 2, 29, 1, 2, sec => 3);
--> 2024-02-29|2024-02-29 01:02:03

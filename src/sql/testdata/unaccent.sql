CREATE EXTENSION unaccent;
SELECT unaccent('Hôtel'), unaccent('unaccent', 'Hôtel'), unaccent('public.unaccent', 'Æsir ß ½ «x» ©'), unaccent(NULL);
--> Hotel|Hotel|AEsir ss 1/2 <<x>> (C)|NULL
SELECT unaccent('public.unaccent'::regdictionary, 'Çà et là'), unaccent('nix', 'a');
--> ERROR 42704: text search dictionary "nix" does not exist
SELECT unaccent('nix.unaccent', 'a');
--> ERROR 42704: text search dictionary "nix.unaccent" does not exist
SELECT unaccent('Ελλάδα Ёлка йод Việt Nam 서울 日本'), unaccent('é'), unaccent('');
--> Ελλαδα Елка йод Viet Nam 서울 日本|e|
SELECT unaccent('Ａｂ＃');
--> Ab#
CREATE TABLE t (id int, name text);
INSERT INTO t VALUES (1, 'José'), (2, 'Jose'), (3, 'Josef');
SELECT id FROM t WHERE unaccent(name) = 'Jose' ORDER BY id;
--> 1
--> 2
SELECT id FROM t WHERE unaccent(lower(name)) LIKE unaccent('%é') ORDER BY id;
--> 1
--> 2
CREATE INDEX ON t (unaccent(name));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE FUNCTION f_unaccent(text) RETURNS text LANGUAGE sql IMMUTABLE PARALLEL SAFE STRICT AS $func$ SELECT public.unaccent('public.unaccent', $1) $func$;
CREATE INDEX t_name ON t (f_unaccent(name));
SELECT id FROM t WHERE f_unaccent(name) = f_unaccent('José') ORDER BY id;
--> 1
--> 2
CREATE TABLE g (name text, plain text GENERATED ALWAYS AS (unaccent(name)) STORED);
--> ERROR 42P17: generation expression is not immutable
CREATE TABLE g (name text, plain text GENERATED ALWAYS AS (f_unaccent(name)) STORED);
INSERT INTO g VALUES ('Zoë');
SELECT * FROM g;
--> Zoë|Zoe
SELECT extname, extversion, obj_description(oid) FROM pg_extension WHERE extname = 'unaccent';
--> unaccent|1.1|text search dictionary that removes accents
CREATE EXTENSION citext;
SELECT unaccent('É'::citext), pg_typeof(unaccent('É'::citext));
--> E|text
DROP EXTENSION unaccent;
DROP EXTENSION unaccent CASCADE;
--> ERROR 42704: extension "unaccent" does not exist
SELECT * FROM g;
--> Zoë|Zoe

SELECT 'a'::text % 'b';
--> ERROR 42883: operator does not exist: text % unknown
CREATE EXTENSION pg_trgm;
SELECT show_trgm('Hello, World 12'), show_trgm(''), show_trgm('a'), show_trgm('--');
--> {"  1","  h","  w"," 12"," he"," wo","12 ",ell,hel,"ld ",llo,"lo ",orl,rld,wor}|{}|{"  a"," a "}|{}
SELECT similarity('word', 'two words'), similarity('', ''), similarity('a', '');
--> 0.36363637|0|0
SELECT word_similarity('word', 'two words'), strict_word_similarity('word', 'two words');
--> 0.8|0.5714286
SELECT word_similarity('slon', 'cat dog slonenok'), strict_word_similarity('slon', 'cat dog slonenok');
--> 0.8|0.4
SELECT word_similarity('two words', 'word'), strict_word_similarity('a b c', 'c b a');
--> 0.4|1
SELECT show_limit(), 'word' % 'two words', 'word' <% 'two words', 'two words' %> 'word';
--> 0.3|t|t|t
SELECT 'word' <<% 'two words', 'two words' %>> 'word', 'word' <-> 'two words';
--> t|t|0.6363636
SELECT 'word' <<-> 'two words', 'two words' <->> 'word';
--> 0.19999999|0.19999999
SELECT 'word' <<<-> 'two words', 'two words' <->>> 'word';
--> 0.4285714|0.4285714
SELECT set_limit(0.5), 'word' % 'two words', show_limit();
--> 0.5|f|0.5
SHOW pg_trgm.similarity_threshold;
--> 0.5
SET pg_trgm.similarity_threshold = 0.2;
SELECT 'word' % 'two words';
--> t
SET pg_trgm.similarity_threshold = 2;
--> ERROR 22023: 2 is outside the valid range for parameter "pg_trgm.similarity_threshold" (0 .. 1)
SET pg_trgm.word_similarity_threshold = 'much';
--> ERROR 22023: invalid value for parameter "pg_trgm.word_similarity_threshold": "much"
RESET pg_trgm.similarity_threshold;
SELECT NULL % 'a', NULL::text % 'a', show_trgm(NULL), similarity(NULL, 'a');
--> NULL|NULL|NULL|NULL
SELECT 5 % 3, 5 % '3', 1 + 5 % 3, 'abc' % 'abd' AND true;
--> 2|2|3|t
SELECT pg_typeof('a' <-> 'b'), pg_typeof('a' % 'b'), pg_typeof(similarity('a', 'b'));
--> real|boolean|real
SELECT 'word' <-> 'two' < 0.5, 'a' <-> 'b' || 'c', 'x'::name % 'x', 'x'::varchar % 'x'::char(3);
--> f|1c|t|t
SELECT to_tsquery('english', 'fat') <-> to_tsquery('english', 'cat');
--> 'fat' <-> 'cat'
CREATE TABLE t (id int PRIMARY KEY, a text, b varchar(40));
CREATE INDEX ON t ((a % 'x'));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON t (id) WHERE a %> 'x';
--> ERROR 42P17: functions in index predicate must be marked IMMUTABLE
CREATE TABLE g (a text, b boolean GENERATED ALWAYS AS (a % 'x') STORED);
--> ERROR 42P17: generation expression is not immutable
CREATE TABLE g (a text, b real GENERATED ALWAYS AS (a <-> 'xz') STORED);
INSERT INTO g VALUES ('xy');
SELECT * FROM g;
--> xy|0.8
CREATE TABLE c (a text CONSTRAINT near CHECK (a % 'word'));
INSERT INTO c VALUES ('words');
INSERT INTO c VALUES ('other');
--> ERROR 23514: new row for relation "c" violates check constraint "near"
SELECT * FROM c;
--> words
INSERT INTO t SELECT i, 'item ' || md5(i::text), 'note ' || i FROM generate_series(1, 300) i;
INSERT INTO t VALUES (501, 'Hello World', 'x'), (502, 'hello there', 'y'), (503, NULL, 'z'), (504, '100% sure', 'a_b');
CREATE INDEX t_a ON t USING gin (a gin_trgm_ops);
CREATE INDEX t_b ON t USING gist (b gist_trgm_ops);
CREATE INDEX t_lower ON t USING gin (lower(a) gin_trgm_ops) WHERE b IS NOT NULL;
CREATE INDEX ON t USING gin (id gin_trgm_ops);
--> ERROR 42804: operator class "gin_trgm_ops" does not accept data type integer
CREATE INDEX ON t USING btree (a gin_trgm_ops);
--> ERROR 42704: operator class "gin_trgm_ops" does not exist for access method "btree"
CREATE UNIQUE INDEX ON t USING gin (a gin_trgm_ops);
--> ERROR 0A000: access method "gin" does not support unique indexes
SELECT id FROM t WHERE a LIKE '%World%';
--> 501
SELECT id FROM t WHERE a ILIKE '%WORLD%';
--> 501
SELECT id FROM t WHERE a ILIKE 'hel%' ORDER BY id;
--> 501
--> 502
SELECT id FROM t WHERE a LIKE '%0\% s%';
--> 504
SELECT id FROM t WHERE a % 'hello wrld' ORDER BY similarity(a, 'hello wrld') DESC, id;
--> 501
--> 502
SELECT id FROM t WHERE 'wrld' <% a ORDER BY id;
SELECT id FROM t WHERE a ILIKE '%hello%' OR b ILIKE '%note 77%' ORDER BY id;
--> 77
--> 501
--> 502
SELECT id FROM t WHERE a ILIKE '%hello%' AND b ILIKE '%y%' ORDER BY id;
--> 502
SELECT id, a <-> 'hello' AS d FROM t WHERE a IS NOT NULL ORDER BY d, id LIMIT 3;
--> 501|0.5
--> 502|0.5
--> 1|1
SELECT id FROM t WHERE a ~ '(World|there)$' ORDER BY id;
--> 501
--> 502
SELECT id FROM t WHERE a ~* 'WORLD' AND a !~ 'world';
--> 501
SELECT id FROM t WHERE a NOT LIKE '%item%' ORDER BY id;
--> 501
--> 502
--> 504
SELECT id FROM t WHERE b LIKE 'a\_b';
--> 504
SELECT id FROM t WHERE lower(a) LIKE '%hello w%' AND b IS NOT NULL;
--> 501
SELECT count(*) FROM t WHERE a LIKE '%ab%';
--> 39
SELECT count(*) FROM t WHERE a LIKE '%a_c%';
--> 39
SELECT count(*) FROM t WHERE a LIKE '%item%';
--> 300
UPDATE t SET a = 'gone' WHERE id = 501;
DELETE FROM t WHERE id = 502;
SELECT id FROM t WHERE a LIKE '%ello%';
SELECT id FROM t WHERE a LIKE 'gon%';
--> 501
ALTER TABLE t ALTER COLUMN b TYPE text;
REINDEX TABLE t;
SELECT id FROM t WHERE b LIKE '%_b';
--> 504
SELECT opcname, amname FROM pg_opclass c JOIN pg_am a ON a.oid = opcmethod WHERE opcname LIKE '%trgm%' ORDER BY 1;
--> gin_trgm_ops|gin
--> gist_trgm_ops|gist
DROP TABLE g;
DROP INDEX t_b;
DROP INDEX t_lower;
DROP EXTENSION pg_trgm;
--> ERROR 2BP01: cannot drop extension pg_trgm because other objects depend on it
DROP INDEX t_a;
CREATE VIEW v AS SELECT id FROM t WHERE a % 'gone';
SELECT * FROM v;
--> 501
ALTER TABLE c DROP CONSTRAINT near;
DROP EXTENSION pg_trgm;
--> ERROR 2BP01: cannot drop extension pg_trgm because other objects depend on it
DROP EXTENSION pg_trgm CASCADE;
--> NOTICE: drop cascades to view v
SELECT * FROM v;
--> ERROR 42P01: relation "v" does not exist
SELECT id FROM t WHERE a % 'gone';
--> ERROR 42883: operator does not exist: text % unknown
CREATE INDEX ON t USING gin (a gin_trgm_ops);
--> ERROR 42704: operator class "gin_trgm_ops" does not exist for access method "gin"

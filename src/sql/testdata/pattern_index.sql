CREATE EXTENSION pg_trgm;
CREATE EXTENSION citext;
CREATE TABLE d (id int PRIMARY KEY, t text, c citext, n int);
INSERT INTO d SELECT g, CASE WHEN g % 10 = 0 THEN NULL ELSE md5(g::text) || ' Word' || g END, 'Name' || g, g FROM generate_series(1, 3000) g;
CREATE INDEX d_t ON d USING gin (t gin_trgm_ops);
SELECT count(*), sum(id) FROM d WHERE t LIKE ANY (ARRAY['%Word12%', '%Word77', 'abc%', NULL]);
--> 101|113714
SELECT count(*), sum(id) FROM d WHERE t ILIKE ANY ('{%WORD12%,%word77}');
--> 101|113714
SELECT count(*), sum(id) FROM d WHERE t ~ ANY (ARRAY['Word1[23]$', '^abc']);
--> 2|25
SELECT count(*), sum(id) FROM d WHERE t ~* ANY (ARRAY['word1[23]$', '^ABC']);
--> 2|25
SELECT count(*), sum(id) FROM d WHERE t LIKE ALL (ARRAY['%Word1%', '%ab%', '%']);
--> 97|134431
SELECT count(*), sum(id) FROM d WHERE t LIKE ALL (ARRAY['%Word1%', NULL]);
--> 0|NULL
SELECT count(*), sum(id) FROM d WHERE t NOT LIKE ALL (ARRAY['%Word1%', '%ab%']);
--> 1514|2422761
SELECT count(*), sum(id) FROM d WHERE t NOT LIKE ANY (ARRAY['%Word1%', '%ab%']);
--> 2603|3915569
SELECT count(*), sum(id) FROM d WHERE t !~ ALL (ARRAY['Word1', 'ab']);
--> 1514|2422761
SELECT count(*), sum(id) FROM d WHERE t LIKE ANY ('{}');
--> 0|NULL
SELECT count(*), sum(id) FROM d WHERE t LIKE ALL ('{}');
--> 3000|4501500
SELECT count(*), sum(id) FROM d WHERE t LIKE ANY (NULL);
--> 0|NULL
SELECT count(*), sum(id) FROM d WHERE c LIKE ANY (ARRAY['name12%', 'NAME7_']);
--> 121|126952
SELECT count(*), sum(id) FROM d WHERE c ~ ANY (ARRAY['name12.$']);
--> 10|1245
SELECT count(*), sum(id) FROM d WHERE c NOT ILIKE ALL (ARRAY['name12%', 'NAME7_']);
--> 2879|4374548
SELECT count(*), sum(id) FROM d WHERE NOT (t LIKE ANY (ARRAY['%Word1%', '%ab%']));
--> 1514|2422761
SELECT count(*), sum(id) FROM d WHERE t LIKE ANY (ARRAY['%Word1%', '%ab%']) AND n < 500;
--> 150|27140
SELECT n LIKE ANY (ARRAY['a']) FROM d;
--> ERROR 42883: operator does not exist: integer ~~ text
SELECT t LIKE ANY (ARRAY[1, 2]) FROM d;
--> ERROR 42883: operator does not exist: text ~~ integer
SELECT t LIKE ANY ('a'::text) FROM d;
--> ERROR 42809: op ANY/ALL (array) requires array on right side
SELECT t LIKE ANY (c) FROM d;
--> ERROR 42809: op ANY/ALL (array) requires array on right side
SELECT t LIKE ANY (SELECT id FROM d) FROM d;
--> ERROR 42883: operator does not exist: text ~~ integer
SELECT 'a' LIKE ANY (VALUES ('b'), ('a%')), 'a' NOT LIKE ALL (VALUES ('b'), ('a%')), 'ab' ~ ALL (VALUES ('b'), ('a.*'));
--> t|f|t
SELECT 'a' LIKE ALL (ARRAY[ARRAY['a', 'b'], ARRAY['a%', '%']]), 'a' LIKE ANY (ARRAY[ARRAY['a', 'b'], ARRAY['a%', '%']]);
--> f|t
SELECT 'a' || ANY (ARRAY['a']);
--> ERROR 42809: op ANY/ALL (array) requires operator to yield boolean
SELECT 1 % ANY (ARRAY[1]);
--> ERROR 42809: op ANY/ALL (array) requires operator to yield boolean
SELECT 1 = ANY (1);
--> ERROR 42809: op ANY/ALL (array) requires array on right side
SELECT 'x' LIKE ANY (ARRAY['x\']);
--> f
SELECT 'x\' LIKE ANY (ARRAY['x\\']), 'x%' LIKE ANY (ARRAY['x\%', 'y']), 'xa' LIKE ANY (ARRAY['x\%', 'y']);
--> t|t|f
PREPARE p(text, text[]) AS SELECT $1 LIKE ANY ($2), $1 !~ ALL ($2);
EXECUTE p('abc', '{a%,b}');
--> t|f
PREPARE q AS SELECT count(*) FROM d WHERE t LIKE ANY ($1);
EXECUTE q('{%Word12%}');
--> 100
SELECT count(*) FROM d WHERE t LIKE ANY (string_to_array('%Word12%,%Word77', ','));
--> 101
CREATE FUNCTION f(p text, VARIADIC l text[]) RETURNS boolean LANGUAGE sql AS 'SELECT p ILIKE ANY (l)';
SELECT f('abc', 'x', 'A%'), f('abc', 'x');
--> t|f
DO $$ DECLARE l text[] := ARRAY['a%', 'b%']; BEGIN IF 'abc' LIKE ANY (l) THEN RAISE NOTICE 'yes'; END IF; IF 'abc' NOT LIKE ALL (l) THEN RAISE NOTICE 'no'; END IF; END $$;
--> NOTICE: yes

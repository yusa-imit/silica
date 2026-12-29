CREATE EXTENSION citext;
SELECT replace('AbCabc'::citext, 'B', 'x'), replace('a.b.C'::citext, '.', '-'), replace('AbC'::citext, 'b'::text, 'x'), replace('AbC'::citext, 'B'::text, 'x');
--> AxCaxc|a-b-C|AxC|AbC
SELECT replace('AbC', 'b', 'x'), replace('abc'::citext, '', 'x');
--> AxC|xaxbxcx
SELECT strpos('AbCabc'::citext, 'cA'), strpos('AbCabc'::citext, 'cA'::text), strpos('AbCabc', 'cA');
--> 3|0|0
SELECT split_part('aXbxc'::citext, 'x', 2), split_part('aXbxc'::citext, 'x', 3), split_part('aXbxc'::citext, 'x', 9), split_part('aXbxc', 'x', 2);
--> b|c|NULL|c
SELECT translate('abcABC'::citext, 'AB', '12'), translate('abcABC', 'AB', '12');
--> 12c12C|abc12C
SELECT regexp_match('fooBAR'::citext, 'O(B)a'), regexp_match('fooBAR'::citext, 'O(B)a', 'c'), regexp_match('fooBAR'::citext, 'o(B)A', 'c'), regexp_match('fooBAR'::citext, 'O b A', 'x');
--> {B}|NULL|{B}|{oBA}
SELECT regexp_matches('fooBARfoo'::citext, 'FOO', 'g');
--> {foo}
--> {foo}
SELECT regexp_replace('fooBAR'::citext, 'OO', 'x'), regexp_replace('fooBARfoo'::citext, 'OO', 'x', 'g'), regexp_replace('fooBAR'::citext, 'OO', 'x', 'c');
--> fxBAR|fxBARfx|fooBAR
SELECT regexp_split_to_array('aXbxc'::citext, 'x'), regexp_split_to_array('aXbxc'::citext, 'x', 'c');
--> {a,b,c}|{aXb,c}
SELECT regexp_split_to_table('aXbxc'::citext, 'X');
--> a
--> b
--> c
SELECT position('B' in 'abc'::citext), substring('ABC'::citext from 2), substr('ABC'::citext, 1, 2), left('ABC'::citext, 1), trim('  a '::citext), md5('a'::citext), reverse('AB'::citext), starts_with('ABC'::citext, 'ab');
--> 0|BC|AB|A|a|0cc175b9c0f1b6a831c399e269772661|BA|f
SELECT 'x'::citext LIKE 'X', 'x'::citext NOT LIKE 'X', 'x' LIKE 'X'::citext, 'x'::text LIKE 'X'::citext;
--> t|f|t|f
SELECT 'x'::citext + 1;
--> ERROR 42883: operator does not exist: citext + integer
SELECT 'x'::citext = 1;
--> ERROR 42883: operator does not exist: citext = integer
SELECT -'x'::citext;
--> ERROR 42883: operator does not exist: - citext
CREATE TABLE t (a citext PRIMARY KEY, b text, n int);
INSERT INTO t VALUES ('One', 'one', 1), ('Two', 'Two', 2);
SELECT a FROM t WHERE a IN (SELECT b FROM t) ORDER BY 1;
--> Two
SELECT b FROM t WHERE b IN (SELECT a FROM t) ORDER BY 1;
--> Two
SELECT b FROM t WHERE (b, n) IN (SELECT a, n FROM t) ORDER BY 1;
--> Two
SELECT a FROM t WHERE (a, n) IN (SELECT b, n FROM t) ORDER BY 1;
--> Two
SELECT a FROM t WHERE a IN (SELECT a FROM t WHERE a = 'ONE');
--> One
SELECT a FROM t WHERE a = ANY (SELECT b FROM t) ORDER BY 1;
--> Two
SELECT b FROM t WHERE b = ANY (SELECT a FROM t) ORDER BY 1;
--> Two
SELECT x.a, y.b FROM t x JOIN t y ON x.a = y.b ORDER BY 1;
--> Two|Two
SELECT x.a, y.a FROM t x JOIN (VALUES ('ONE'::citext), ('tWO')) y(a) ON x.a = y.a ORDER BY 1;
--> One|ONE
--> Two|tWO
SELECT a FROM t x JOIN (VALUES ('ONE'::citext), ('tWO')) y(a) USING (a) ORDER BY 1;
--> One
--> Two
INSERT INTO t VALUES ('ONE', 'new', 3) ON CONFLICT (a) DO UPDATE SET b = excluded.b, n = excluded.n RETURNING *;
--> One|new|3
UPDATE t SET a = 'oNe' WHERE a = 'one' RETURNING a;
--> oNe
DELETE FROM t WHERE a = 'TWO' RETURNING a;
--> Two
SELECT a FROM t UNION SELECT 'ONE' ORDER BY 1;
--> oNe
SELECT a FROM t UNION SELECT b FROM t ORDER BY 1;
--> new
--> oNe
CREATE TABLE c (x citext CHECK (x <> 'BAD'), y citext DEFAULT 'Def', z citext GENERATED ALWAYS AS (lower(x)) STORED);
INSERT INTO c (x) VALUES ('ok');
INSERT INTO c (x) VALUES ('bad');
--> ERROR 23514: new row for relation "c" violates check constraint "c_x_check"
SELECT * FROM c;
--> ok|Def|ok
SELECT x FROM c WHERE y = 'DEF' AND z = 'OK';
--> ok
CREATE INDEX cx ON c (x);
CREATE UNIQUE INDEX cl ON c (lower(x));
CREATE TABLE f (id int, a citext REFERENCES t (a));
INSERT INTO f VALUES (1, 'ONE');
INSERT INTO f VALUES (1, 'THREE');
--> ERROR 23503: insert or update on table "f" violates foreign key constraint "f_a_fkey"
CREATE VIEW v AS SELECT a, a = 'ONE' AS is_one FROM t;
SELECT * FROM v WHERE a = 'one';
--> oNe|t
CREATE DOMAIN mail AS citext CHECK (value ~ '@');
SELECT 'A@b'::mail = 'a@B', 'x'::mail;
--> ERROR 23514: value for domain mail violates check constraint "mail_check"
ALTER TABLE t ALTER COLUMN b TYPE citext;
SELECT b FROM t WHERE b = 'NEW';
--> new
ALTER TABLE t ALTER COLUMN b TYPE text;
SELECT b FROM t WHERE b = 'NEW';
SELECT attname, atttypid::regtype, format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'c'::regclass AND attnum > 0 ORDER BY attnum;
--> x|citext|citext
--> y|citext|citext
--> z|citext|citext
SELECT column_name, data_type, udt_name, udt_schema FROM information_schema.columns WHERE table_name = 'c' ORDER BY ordinal_position;
--> x|USER-DEFINED|citext|public
--> y|USER-DEFINED|citext|public
--> z|USER-DEFINED|citext|public
SELECT 'citext'::regtype, 'citext[]'::regtype, to_regtype('citext');
--> citext|citext[]|citext
CREATE FUNCTION same(a citext, b citext) RETURNS boolean LANGUAGE sql AS 'SELECT a = b';
SELECT same('a', 'A');
--> t
CREATE FUNCTION pl(a citext) RETURNS citext LANGUAGE plpgsql AS $$ DECLARE v citext := 'Q'; BEGIN IF a = v THEN RETURN 'yes'; END IF; RETURN a; END $$;
SELECT pl('q'), pl('r'), pg_typeof(pl('r'));
--> yes|r|citext

CREATE TABLE k (a int, b int, c text, PRIMARY KEY (c, a));
SELECT p, similar_to_escape(p) FROM (VALUES ('[[:alpha:]_]%'), ('[]_]%'), ('[^]_]%'), ('[^_]%_'), ('[a\]_]_'), ('[a"]_'), ('[[a]_]'), ('a\'), ('a\"b\"c'), ('[\"]_'), ('[a(b]('), ('\%\_\d'), ('a{2}|b*'), ('[a.b].'), ('[^^]^'), ('[_'), (''), ('[[.a.]_]_'), ('[[=a=]_]_'), ('[[:x]_]_')) v(p);
--> [[:alpha:]_]%|^(?:[[:alpha:]_].*)$
--> []_]%|^(?:[]_].*)$
--> [^]_]%|^(?:[^]_].*)$
--> [^_]%_|^(?:[^_].*.)$
--> [a\]_]_|^(?:[a\]_].)$
--> [a"]_|^(?:[a"].)$
--> [[a]_]|^(?:[[a]_])$
--> a\|^(?:a)$
--> a\"b\"c|^(?:a){1,1}?(b){1,1}(?:c)$
--> [\"]_|^(?:[\"].)$
--> [a(b](|^(?:[a(b](?:)$
--> \%\_\d|^(?:\%\_\d)$
--> a{2}|b*|^(?:a{2}|b*)$
--> [a.b].|^(?:[a.b]\.)$
--> [^^]^|^(?:[^^]\^)$
--> [_|^(?:[_)$
--> |^(?:)$
--> [[.a.]_]_|^(?:[[.a.]_].)$
--> [[=a=]_]_|^(?:[[=a=]_].)$
--> [[:x]_]_|^(?:[[:x]_].)$
SELECT similar_to_escape('a\"b\"c\"d');
--> ERROR 2200C: SQL regular expression may not contain more than two escape-double-quote separators
SELECT similar_to_escape('a#b', '##');
--> ERROR 22025: invalid escape string
SELECT similar_to_escape('a\b%', '');
--> ^(?:a\\b.*)$
SELECT similar_to_escape('aéb%é%', 'é');
--> ^(?:a\b.*\%)$
SELECT substring('foobar' FROM '%#"o_b#"%' FOR '#'), substring('foobar' FROM '#"o_b#"%' FOR '#'), substring('foobar' SIMILAR '%#"o_b#"%' ESCAPE '#'), substring('foobar', '%#"o#"%', '#'), substring('foooobar' SIMILAR '%#"o+#"%' ESCAPE '#'), substring('foooobar' SIMILAR 'f#"%#"o%' ESCAPE '#');
--> oob|NULL|oob|o|oooo|ooo
SELECT substring('abcdefg' SIMILAR 'a#"%#"g' ESCAPE '#'), substring('abcdefg' SIMILAR '#"%#"' ESCAPE '#'), substring('abcdefg' SIMILAR 'a*#"%#"g*x' ESCAPE '#'), substring('abcdefg' SIMILAR 'a#"%#"x|g' ESCAPE '#'), substring('abcdefg' SIMILAR 'a#"%|ab#"g' ESCAPE '#'), substring('abcdefg' SIMILAR '%#"%#"%' ESCAPE '#'), substring('abcdefg' SIMILAR 'a#"%#"%g' ESCAPE '#'), substring('abcdefg' SIMILAR '#"a*#"%' ESCAPE '#');
--> bcdef|abcdefg|NULL|bcdef|bcdef|abcdefg|bcdef|a
SELECT substring('abcdefg' SIMILAR 'a%g' ESCAPE '#'), substring('abcdefg' SIMILAR '#"%g' ESCAPE '#'), substring('abc' SIMILAR NULL ESCAPE '#'), substring('abc' SIMILAR 'a%' ESCAPE NULL);
--> abcdefg|abcdefg|NULL|NULL
SELECT substring('abcdefg' FROM 'a#"%#"g' FOR '#'::text), substring('abcdefg'::varchar, 'a#"%#"g'::varchar, '#'::varchar), pg_typeof(substring('abcdefg', 'a#"%#"g', '#'));
--> bcdef|bcdef|text
SELECT 'abc' SIMILAR TO 'a#"b#"c' ESCAPE '#', 'a\' SIMILAR TO 'a\\', 'a' SIMILAR TO 'a\', 'a_' SIMILAR TO 'a#_' ESCAPE '#', 'ab' SIMILAR TO 'a#_' ESCAPE '#', 'a\b' SIMILAR TO 'a\b' ESCAPE '';
--> t|t|t|t|f|t
SELECT substring('12345', 2, '3'), substring('12345', '2', '3'), substring('12345', '2', 3);
--> 234|NULL|234
SELECT "position"('abc', 'c'), "substring"('hello', 2, 3), "overlay"('hello', 'XX', 2, 1), "left"('abc', 2), "right"('abc', 2), "extract"('year', DATE '2024-02-03');
--> 3|ell|hXXllo|ab|bc|2024
SELECT "btrim"('  x '), "date_part"('year', DATE '2024-02-03'), "timezone"('UTC', TIMESTAMPTZ '2024-02-03 00:00+00');
--> x|2024|2024-02-03 00:00:00
SELECT similar_escape('a_%', '\'), similar_escape('a|b', NULL), similar_to_escape('a%'), similar_to_escape('a%', '#'), like_escape('a#%b', '#');
--> ^(?:a..*)$|^(?:a|b)$|^(?:a.*)$|^(?:a.*)$|a\%b
SELECT 'abc' ~~ 'a%', 'abc' !~~ 'a%', 'ABC' ~~* 'a%', 'ABC' !~~* 'a%';
--> t|f|t|f
SELECT 'abc' OPERATOR(pg_catalog.~~) 'a%', 'ABC' OPERATOR(pg_catalog.~~*) 'a%', 'abc' OPERATOR(pg_catalog.!~~) 'a%', 'abc' OPERATOR(pg_catalog.!~~*) 'a%';
--> t|t|f|f
SELECT 'abc' ~ similar_escape('a(b|x)c', NULL), 'abd' ~ similar_escape('a(b|x)c', NULL);
--> t|f
CREATE TABLE t (a text, CHECK (a ~~* 'x%'));
INSERT INTO t VALUES ('Xy');
INSERT INTO t VALUES ('y');
--> ERROR 23514: new row for relation "t" violates check constraint "t_a_check"
SELECT "position"('abc'::text, 'c'::text) FROM t;
--> 3
SELECT pg_catalog."position"('abc', 'b'), pg_catalog."substring"('abc', 'b.'), pg_catalog.similar_escape('a', NULL);
--> 2|bc|^(?:a)$
SELECT "substring"('foobar', '#"o_b#"%', '#');
--> NULL
SELECT a LIKE ANY (ARRAY['X%', 'y%']), a ILIKE ANY ('{x%,y%}'), a !~~* ALL ('{x%,y%}'), a ~~* ANY ('{x%}') FROM t;
--> t|t|f|t
SELECT textin('abc'), textout('abc'), textin(int2vectorout(indkey)) FROM pg_index WHERE indexrelid = 'k_pkey'::regclass;
--> abc|abc|3 1

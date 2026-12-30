SELECT 'abc' LIKE ANY (ARRAY['a%','x']);
--> t
SELECT 'abc' ILIKE ANY (ARRAY['A%','x']);
--> t
SELECT 'abc' NOT LIKE ALL (ARRAY['a%','x']);
--> f
SELECT 'abc' NOT ILIKE ANY (ARRAY['a%','x']);
--> t
SELECT 'abc' ~ ANY (ARRAY['^a','x']);
--> t
SELECT 'abc' !~* ALL (ARRAY['^a','x']);
--> f
SELECT 'abc' LIKE ANY ('{a%,x}');
--> t
SELECT 'abc' LIKE ANY (SELECT 'a%');
--> t
SELECT 'abc' LIKE ANY (SELECT 'b%' UNION SELECT NULL);
--> NULL
SELECT 'abc' LIKE ALL (SELECT 'b%' WHERE false);
--> t
SELECT 'abc' LIKE SOME (ARRAY['a%']);
--> t
SELECT '{"a":1}'::jsonb @> ANY (ARRAY['{"a":1}', '{"b":1}']::jsonb[]);
--> t
SELECT NULL LIKE ANY (ARRAY['a%']), 'a' LIKE ANY (NULL::text[]), 'a' LIKE ANY (ARRAY['b', NULL]), 'b' LIKE ANY (ARRAY['b', NULL]), 'a' LIKE ALL (ARRAY['a', NULL]), 'a' LIKE ALL (ARRAY['b', NULL]);
--> NULL|NULL|NULL|t|NULL|f
SELECT 1 LIKE ANY (ARRAY['a']);
--> ERROR 42883: operator does not exist: integer ~~ text
SELECT 'a' LIKE ANY ('a');
--> ERROR 22P02: malformed array literal: "a"
SELECT 'a' LIKE ANY (ARRAY[1]);
--> ERROR 42883: operator does not exist: unknown ~~ integer
SELECT 'a' ~ ANY (ARRAY['(']);
--> ERROR 2201B: invalid regular expression: parentheses () not balanced
CREATE TABLE t (a text, b text[], c varchar(5), CHECK (a LIKE ANY (ARRAY['x%', 'y%'])));
INSERT INTO t VALUES ('xx', '{x%}', 'q'), ('yy', '{z%}', 'r');
INSERT INTO t VALUES ('zz');
--> ERROR 23514: new row for relation "t" violates check constraint "t_a_check"
SELECT a, a LIKE ANY (b), c LIKE ANY (ARRAY['q']), a = ANY (b) FROM t ORDER BY a;
--> xx|t|t|f
--> yy|f|f|f
SELECT a FROM t WHERE a LIKE ANY (b);
--> xx
SELECT a FROM t WHERE a LIKE ANY (SELECT unnest(b) FROM t);
--> xx
CREATE VIEW v AS SELECT a FROM t WHERE a ILIKE ANY (ARRAY['X%']) AND a !~ ALL (ARRAY['z']) AND a NOT LIKE ALL (ARRAY['z']);
SELECT * FROM v;
--> xx
SELECT 'a' LIKE ANY (ARRAY['a']) = true;
--> t
SELECT 1 + ANY (ARRAY[1]);
--> ERROR 42809: op ANY/ALL (array) requires operator to yield boolean
SELECT 'x' || ANY (ARRAY['a']);
--> ERROR 42809: op ANY/ALL (array) requires operator to yield boolean
DROP VIEW v;
DROP TABLE t;

CREATE SCHEMA ext;
CREATE EXTENSION citext SCHEMA ext;
CREATE TABLE a (e ext.citext PRIMARY KEY, f ext.citext[]);
SET search_path = public, ext;
CREATE TABLE b (e citext REFERENCES a (e), t text);
CREATE TABLE a3 (t text PRIMARY KEY);
INSERT INTO a VALUES ('X', '{a,B}');
INSERT INTO b VALUES ('x', 'X'), ('X', 'x');
INSERT INTO b VALUES ('y', 'X');
--> ERROR 23503: insert or update on table "b" violates foreign key constraint "b_e_fkey"
DELETE FROM a WHERE e = 'x';
--> ERROR 23503: update or delete on table "a" violates foreign key constraint "b_e_fkey" on table "b"
UPDATE a SET e = 'x';
SELECT * FROM a NATURAL JOIN b ORDER BY t;
--> x|{a,B}|X
--> x|{a,B}|x
SELECT a.e, b.e, b.t FROM a JOIN b ON a.e = b.t ORDER BY b.t;
--> x|X|x
SELECT a.e, b.e, b.t FROM a JOIN b ON a.e::text = b.t ORDER BY b.t;
--> x|X|x
SELECT 'x'::citext;
--> x
SELECT 'x'::ext.citext;
--> x
SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'a'::regclass AND attnum > 0 ORDER BY attnum;
--> citext
--> citext[]
SET search_path = ext, public;
SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'a'::regclass AND attnum > 0 ORDER BY attnum;
--> citext
--> citext[]
SELECT extname, extversion, n.nspname FROM pg_extension e JOIN pg_namespace n ON n.oid = extnamespace WHERE extname = 'citext';
--> citext|1.6|ext
SELECT e IN ('X', 'z'), e NOT IN ('X', 'z'), e = 'X' AND e = 'x' FROM a;
--> t|f|t
SELECT e, count(*) FROM b GROUP BY e;
--> x|2
SELECT e, count(*) FROM b GROUP BY ROLLUP (e) ORDER BY 1;
--> x|2
--> NULL|2
SELECT e, row_number() OVER (PARTITION BY e ORDER BY t) FROM b ORDER BY t;
--> x|1
--> X|2
SELECT lag(e, 1, 'none') OVER (ORDER BY t) FROM b ORDER BY t;
--> none
--> x
SELECT first_value(e) OVER (ORDER BY t DESC) FROM b;
--> X
--> X
WITH RECURSIVE r (n, e) AS (SELECT 1, 'A'::ext.citext UNION SELECT n + 1, e FROM r WHERE n < 3) SELECT * FROM r;
--> 1|A
--> 2|A
--> 3|A
SELECT 'A'::ext.citext UNION SELECT 'a'::ext.citext;
--> A
SELECT 'A'::ext.citext INTERSECT SELECT 'a'::ext.citext;
--> A
SELECT 'A'::ext.citext EXCEPT SELECT 'a'::ext.citext;
SELECT coalesce(NULL::ext.citext, 'q'), coalesce(NULL, 'q'::ext.citext) = 'Q';
--> q|t
SELECT unnest('{a,B}'::ext.citext[]) = 'b';
--> f
--> t
SELECT x = 'b' FROM unnest('{a,B}'::ext.citext[]) x;
--> f
--> t
SELECT array_remove('{a,B,b}'::ext.citext[], 'b'), array_replace('{a,B,b}'::ext.citext[], 'B', 'z');
--> {a}|{a,z,z}
SELECT cardinality(array_agg(DISTINCT x)) FROM unnest('{a,A,b}'::ext.citext[]) x;
--> 2
SELECT sum(length(x)) FROM unnest('{a,A,b}'::ext.citext[]) x;
--> 3
SELECT string_to_array('a,b'::ext.citext, ','), array_to_string('{a,B}'::ext.citext[], '-');
--> {a,b}|a-B
SELECT 'a b'::ext.citext::tsvector, to_tsvector('simple', 'A b'::ext.citext) @@ 'a'::tsquery;
--> 'a' 'b'|t
SELECT '{"a": 1}'::ext.citext::jsonb -> 'a'::ext.citext::text;
--> 1
SELECT '2024-01-01'::ext.citext::date + 1;
--> 2024-01-02
SELECT 'yes'::ext.citext::boolean, 'no'::ext.citext::boolean;
--> t|f
SELECT 'x'::ext.citext::int;
--> ERROR 22P02: invalid input syntax for type integer: "x"
SELECT concat('a'::ext.citext, 1), concat_ws(',', 'a'::ext.citext, 'b'), quote_literal('it''s'::ext.citext), quote_ident('A b'::ext.citext);
--> a1|a,b|'it''s'|"A b"
SELECT 'a'::ext.citext COLLATE "C" = 'A';
--> t
SELECT ascii('A'::ext.citext), initcap('ab cd'::ext.citext), lpad('a'::ext.citext, 3, 'x'), repeat('A'::ext.citext, 2), overlay('abc'::ext.citext placing 'X' from 2), octet_length('é'::ext.citext);
--> 65|Ab Cd|xxa|AA|aXc|2
SELECT encode('a'::ext.citext::text::bytea, 'hex'), to_number('12'::ext.citext, '99');
--> 61|12
SELECT e FROM a WHERE e = $$X$$ FOR UPDATE;
--> x
CREATE TABLE d (LIKE a INCLUDING ALL);
INSERT INTO d VALUES ('q'), ('Q');
--> ERROR 23505: duplicate key value violates unique constraint "d_pkey"
CREATE TABLE s AS SELECT e, 'x'::ext.citext AS f FROM a;
SELECT f = 'X' FROM s;
--> t
ALTER TABLE s ADD COLUMN g ext.citext DEFAULT 'G' NOT NULL, ADD CONSTRAINT gu UNIQUE (g);
SELECT g = 'g' FROM s;
--> t

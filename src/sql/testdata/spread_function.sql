SELECT concat(VARIADIC ARRAY[1, 2, 3]), concat(VARIADIC '{}'::text[]) = '', concat('a', 'b', 1);
--> 123|t|ab1
SELECT concat_ws(',', VARIADIC ARRAY[1, NULL, 3]), concat_ws(',', VARIADIC NULL::integer[]) IS NULL;
--> 1,3|t
SELECT concat(VARIADIC NULL::integer[]) IS NULL, concat_ws(NULL, VARIADIC ARRAY[1]) IS NULL;
--> t|t
SELECT concat(VARIADIC ARRAY[[1, 2], [3, 4]]);
--> 1234
SELECT concat(VARIADIC ARRAY[DATE '2024-01-02', DATE '2024-01-03']);
--> 2024-01-022024-01-03
SELECT format('%s, %s', VARIADIC ARRAY['a', 'b']), format('%2$s, %1$s', VARIADIC ARRAY[1, 2]);
--> a, b|2, 1
SELECT format('Hello', VARIADIC NULL::text[]), format('%s %s', 1, VARIADIC ARRAY[2]);
--> ERROR 42883: function format(unknown, integer, integer[]) does not exist
SELECT format('%s', VARIADIC NULL::text[]);
--> ERROR 22023: too few arguments for format()
SELECT concat(VARIADIC 10);
--> ERROR 42804: VARIADIC argument must be an array
SELECT json_build_array(VARIADIC ARRAY['a', NULL, 'c']), jsonb_build_array(VARIADIC ARRAY[1, 2]);
--> ["a", null, "c"]|[1, 2]
SELECT json_build_object(VARIADIC ARRAY['a', '1', 'b', '2']), jsonb_build_object(VARIADIC ARRAY['b', 'x', 'a', 'y']);
--> {"a" : "1", "b" : "2"}|{"a": "y", "b": "x"}
SELECT json_build_array(VARIADIC NULL::text[]) IS NULL, jsonb_build_object(VARIADIC NULL::text[]) IS NULL;
--> t|t
SELECT jsonb_build_object(VARIADIC '{}'::text[]), json_build_array(VARIADIC '{}'::text[]);
--> {}|[]
SELECT json_extract_path('{"a": {"b": [1, 2]}}', VARIADIC ARRAY['a', 'b', '1']);
--> 2
SELECT jsonb_extract_path_text('{"a": {"b": "x"}}', VARIADIC ARRAY['a', 'b']);
--> x
SELECT jsonb_extract_path('{"a": 1}', VARIADIC NULL::text[]) IS NULL;
--> t
CREATE TABLE s (a TEXT[], f TEXT);
INSERT INTO s VALUES ('{x,y}', '%s-%s'), ('{z}', '%s'), (NULL, 'none');
SELECT concat(VARIADIC a), format(f, VARIADIC a), concat_ws('+', f, VARIADIC a) FROM s ORDER BY f;
--> ERROR 42883: function concat_ws(unknown, text, text[]) does not exist
CREATE VIEW sv AS SELECT concat_ws('/', VARIADIC a) AS joined FROM s;
SELECT * FROM sv ORDER BY joined;
--> x/y
--> z
--> NULL
CREATE FUNCTION joined(VARIADIC parts TEXT[]) RETURNS TEXT LANGUAGE SQL AS $$ SELECT concat_ws('.', VARIADIC parts) $$;
SELECT joined('a', 'b', 'c'), joined(VARIADIC ARRAY['d', 'e']);
--> a.b.c|d.e
SELECT format('%1$s %4$s', 1, 2, 3);
--> ERROR 22023: too few arguments for format()
SELECT format('%1$s %13$s', 1, 2, 3);
--> ERROR 22023: too few arguments for format()
SELECT format('%0$s', 'Hello');
--> ERROR 22023: format specifies argument 0, but arguments are numbered from 1
SELECT format('%*0$s', 'Hello');
--> ERROR 22023: format specifies argument 0, but arguments are numbered from 1
SELECT format('%*1s', 5, 'Hello');
--> ERROR 22023: width argument position must be ended by "$"
SELECT format('%1$', 1);
--> ERROR 22023: unterminated format() type specifier
SELECT format('%1$1', 1);
--> ERROR 22023: unterminated format() type specifier
SELECT format('Hello %s');
--> ERROR 22023: too few arguments for format()
SELECT format('Hello %x', 20);
--> ERROR 22023: unrecognized format() type specifier "x"
SELECT format('Hello %é', 20);
--> ERROR 22023: unrecognized format() type specifier "é"
SELECT format('%I', NULL);
--> ERROR 22004: null values cannot be formatted as an SQL identifier
SELECT format('%');
--> ERROR 22023: unterminated format() type specifier
SELECT format('>>%*s<<%-*s|', 7, 'a', 4, 'b'), format('%s%%', 100);
--> >>      a<<b   ||100%
SELECT string_agg(x, ''::bytea), pg_typeof(string_agg(x, ''::bytea)) FROM (VALUES ('\xff'::bytea), ('\xaa')) v(x);
--> \xffaa|bytea
SELECT string_agg(x, '\x00'::bytea ORDER BY x) FROM (VALUES ('\xff'::bytea), ('\xaa'), (NULL)) v(x);
--> \xaa00ff
SELECT string_agg(x, ',') FROM (VALUES ('\x41'::bytea), ('\x42')) v(x);
--> \x412c42
SELECT string_agg(x, NULL) FROM (VALUES ('\x41'::bytea), ('\x42')) v(x);
--> \x4142
SELECT string_agg(x, ''::bytea) IS NULL FROM (SELECT '\x41'::bytea AS x WHERE false) v;
--> t
SELECT string_agg(x, '\x2c'::bytea) OVER (ORDER BY x) FROM (VALUES ('\x41'::bytea), ('\x42')) v(x);
--> \x41
--> \x412c42
SELECT string_agg(x, ','), string_agg(x, '') FROM (VALUES ('a'), (NULL), ('b')) v(x);
--> a,b|ab
SELECT * FROM s AS q (a, b, c);
--> ERROR 42P10: table "q" has 2 columns available but 3 columns specified
WITH q (a, b) AS (SELECT 1) SELECT * FROM q;
--> ERROR 42P10: WITH query "q" has 1 columns available but 2 columns specified
SELECT * FROM (SELECT 1) AS q (a, b);
--> ERROR 42P10: table "q" has 1 columns available but 2 columns specified

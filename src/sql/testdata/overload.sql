CREATE FUNCTION f(integer) RETURNS text LANGUAGE sql IMMUTABLE AS $$ SELECT 'int' $$;
CREATE FUNCTION f(bigint) RETURNS text LANGUAGE sql IMMUTABLE AS $$ SELECT 'bigint' $$;
CREATE FUNCTION f(text) RETURNS text LANGUAGE sql IMMUTABLE AS $$ SELECT 'text' $$;
CREATE FUNCTION f(double precision) RETURNS text LANGUAGE sql AS $$ SELECT 'double' $$;
CREATE FUNCTION f(timestamp) RETURNS text LANGUAGE sql AS $$ SELECT 'timestamp' $$;
CREATE FUNCTION f(timestamptz) RETURNS text LANGUAGE sql AS $$ SELECT 'timestamptz' $$;
CREATE FUNCTION f(uuid) RETURNS text LANGUAGE sql AS $$ SELECT 'uuid' $$;
CREATE FUNCTION f(jsonb) RETURNS text LANGUAGE sql AS $$ SELECT 'jsonb' $$;
CREATE FUNCTION f(boolean) RETURNS text LANGUAGE sql AS $$ SELECT 'boolean' $$;
CREATE FUNCTION f(integer[]) RETURNS text LANGUAGE sql AS $$ SELECT 'integer[]' $$;
CREATE FUNCTION f(text[]) RETURNS text LANGUAGE sql AS $$ SELECT 'text[]' $$;
SELECT f(1), f(1::bigint), f(3000000000), f('x'), f(1.5), f(1.5::real), f(1::smallint);
--> int|bigint|bigint|text|double|double|double
SELECT f(DATE '2024-01-01'), f(now()), f(now()::timestamp), f(CURRENT_DATE);
--> timestamptz|timestamptz|timestamp|timestamptz
SELECT f('{}'::jsonb), f('{}'::json);
--> ERROR 42883: function f(json) does not exist
SELECT f(true), f(1 = 1), f(ARRAY[1, 2]), f(ARRAY['a']), f('{1}'::int[]), f(ARRAY[1::bigint]);
--> ERROR 42883: function f(bigint[]) does not exist
SELECT f('a'::varchar(10)), f('a'::char(3)), f('a' || 'b'), f(NULL);
--> text|text|text|text
SELECT f(gen_random_uuid());
--> uuid
SELECT f(count(*)), f(sum(g)), f(max(g)), f(avg(g)) FROM generate_series(1, 3) g;
--> bigint|bigint|int|double
SELECT f(g) FROM generate_series(1, 2) g;
--> int
--> int
SELECT f(x) FROM (VALUES (1), (2)) AS q(x);
--> int
--> int
SELECT f(row_number() OVER ()) FROM generate_series(1, 2);
--> bigint
--> bigint
DROP FUNCTION f(bigint), f(double precision), f(timestamp), f(timestamptz), f(uuid), f(jsonb), f(boolean), f(integer[]), f(text[]), f(text);
CREATE DOMAIN d AS integer;
CREATE FUNCTION f(d) RETURNS text LANGUAGE sql AS $$ SELECT 'd' $$;
SELECT f(1), f(1::d);
--> int|d
CREATE TABLE dt (x d, y integer);
INSERT INTO dt VALUES (1, 2);
SELECT f(x), f(y) FROM dt;
--> d|int
CREATE TYPE mood AS ENUM ('sad', 'ok');
CREATE FUNCTION f(mood) RETURNS text LANGUAGE sql AS $$ SELECT 'mood' $$;
CREATE FUNCTION f(text) RETURNS text LANGUAGE sql AS $$ SELECT 'text' $$;
SELECT f('sad'), f('sad'::mood), f(1), f(1.5);
--> ERROR 42883: function f(numeric) does not exist
SELECT f(NULL);
--> text
CREATE TYPE pair AS (a integer, b text);
CREATE FUNCTION f(pair) RETURNS text LANGUAGE sql AS $$ SELECT 'pair' $$;
CREATE FUNCTION f(dt) RETURNS text LANGUAGE sql AS $$ SELECT 'dt' $$;
SELECT f(ROW(1, 'x')::pair), f(dt), dt.f FROM dt;
--> pair|dt|dt
CREATE FUNCTION f(mood[]) RETURNS text LANGUAGE sql AS $$ SELECT 'moods' $$;
SELECT f(ARRAY['sad']::mood[]), f(ARRAY['sad'::mood]);
--> moods|moods
CREATE FUNCTION f(int4range) RETURNS text LANGUAGE sql AS $$ SELECT 'range' $$;
SELECT f(int4range(1, 2)), f('[1,2)'::int4range);
--> range|range
CREATE FUNCTION f(inet) RETURNS text LANGUAGE sql AS $$ SELECT 'inet' $$;
SELECT f('10.0.0.1'::inet), f('10.0.0.1'::cidr);
--> inet|inet
CREATE FUNCTION f(varchar) RETURNS text LANGUAGE sql AS $$ SELECT 'varchar' $$;
SELECT f('x'::varchar), f('x'::text), f('x'), f('x'::char(1));
--> varchar|text|text|text
CREATE FUNCTION f(bytea) RETURNS text LANGUAGE sql AS $$ SELECT 'bytea' $$;
SELECT f('\x00'::bytea);
--> bytea
CREATE FUNCTION f(interval) RETURNS text LANGUAGE sql AS $$ SELECT 'interval' $$;
CREATE FUNCTION f(time) RETURNS text LANGUAGE sql AS $$ SELECT 'time' $$;
SELECT f('1 day'::interval), f('10:00'::time), f(now() - now());
--> interval|time|interval
CREATE FUNCTION f() RETURNS text LANGUAGE sql AS $$ SELECT 'nothing' $$;
SELECT f();
--> nothing
SELECT count(*) FROM pg_proc WHERE proname = 'f';
--> 14
CREATE FUNCTION two(integer, text) RETURNS text LANGUAGE sql AS $$ SELECT 'it' $$;
CREATE FUNCTION two(text, integer) RETURNS text LANGUAGE sql AS $$ SELECT 'ti' $$;
CREATE FUNCTION two(numeric, numeric) RETURNS text LANGUAGE sql AS $$ SELECT 'nn' $$;
SELECT two(1, 'x');
--> it
SELECT two('x', 1);
--> ti
SELECT two(1, 1);
--> nn
SELECT two(1.5, 1);
--> nn
SELECT two('1', '1');
--> ERROR 42725: function two(unknown, unknown) is not unique
SELECT two(1, NULL);
--> it
CREATE FUNCTION three(real) RETURNS text LANGUAGE sql AS $$ SELECT 'real' $$;
CREATE FUNCTION three(double precision) RETURNS text LANGUAGE sql AS $$ SELECT 'double' $$;
CREATE FUNCTION three(numeric) RETURNS text LANGUAGE sql AS $$ SELECT 'numeric' $$;
SELECT three(1), three(1.5), three('1'), three(1::bigint), three(1::real);
--> double|numeric|double|double|real
CREATE FUNCTION four(date) RETURNS text LANGUAGE sql AS $$ SELECT 'date' $$;
CREATE FUNCTION four(timestamp) RETURNS text LANGUAGE sql AS $$ SELECT 'timestamp' $$;
SELECT four('2024-01-01'), four(now()::date), four(now()::timestamp);
--> ERROR 42725: function four(unknown) is not unique
SELECT four(now());
--> ERROR 42883: function four(timestamp with time zone) does not exist
CREATE FUNCTION four(timestamptz) RETURNS text LANGUAGE sql AS $$ SELECT 'timestamptz' $$;
SELECT four('2024-01-01'), four(now());
--> timestamptz|timestamptz

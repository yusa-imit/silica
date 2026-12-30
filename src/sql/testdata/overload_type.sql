CREATE FUNCTION f(integer) RETURNS text LANGUAGE sql AS $$ SELECT 'int' $$;
CREATE FUNCTION f(bigint) RETURNS text LANGUAGE sql AS $$ SELECT 'bigint' $$;
CREATE FUNCTION f(numeric) RETURNS text LANGUAGE sql AS $$ SELECT 'numeric' $$;
CREATE FUNCTION f(text) RETURNS text LANGUAGE sql AS $$ SELECT 'text' $$;
CREATE FUNCTION i(integer) RETURNS text LANGUAGE sql AS $$ SELECT 'int' $$;
CREATE FUNCTION i(text) RETURNS text LANGUAGE sql AS $$ SELECT 'text' $$;
CREATE TABLE t (i integer, b bigint, s text, n numeric(10, 2), sm smallint);
INSERT INTO t VALUES (1, 2, 'x', 1.5, 3);
SELECT i(length('abc')), i(array_length(ARRAY[1,2], 1)), i(position('a' in 'ba')), i(ascii('a'));
--> int|int|int|int
SELECT i(extract(year FROM DATE '2024-01-01')::int), f(extract(year FROM DATE '2024-01-01'));
--> int|numeric
SELECT f(i), f(b), f(sm), f(n), f(i + sm), f(i % 2), f(abs(i)), f(abs(b)), f(-b), f(i::bigint + 1), f(n + 1), f(round(n)), f(round(n, 1)) FROM t;
--> ERROR 42725: function f(smallint) is not unique
SELECT f(count(*)), f(count(i)), f(sum(i)), f(sum(b)), f(sum(sm)), f(avg(i)), f(max(i)), f(min(b)), f(sum(n)) FROM t;
--> bigint|bigint|bigint|numeric|bigint|numeric|int|bigint|numeric
SELECT f(length(s)), f(char_length(s)), f(octet_length(s)), f(strpos(s, 'x')), f(cardinality(ARRAY[1])) FROM t;
--> int|int|int|int|int
SELECT f(row_number() OVER ()), f(rank() OVER (ORDER BY i)), f(ntile(2) OVER (ORDER BY i)), f(lag(i) OVER (ORDER BY i)), f(sum(i) OVER ()) FROM t;
--> bigint|bigint|int|int|bigint
SELECT f(g), f(h) FROM generate_series(1, 1) g, generate_series(1::bigint, 1) h;
--> int|bigint
SELECT f(x), f(y) FROM (SELECT i AS x, b AS y FROM t UNION SELECT 1, 2) q;
--> int|bigint
SELECT f(x) FROM (SELECT i FROM t UNION SELECT b FROM t) q(x) LIMIT 1;
--> bigint
WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 2) SELECT f(n) FROM r;
--> int
--> int
WITH q AS (SELECT i, count(*) AS c FROM t GROUP BY i) SELECT f(i), f(c) FROM q;
--> int|bigint
SELECT f(a[1]), f(a[2]) FROM (SELECT ARRAY[1, 2] AS a) q;
--> int|int
SELECT f((j->>'a')::int), f(j->>'a') FROM (SELECT '{"a": 1}'::jsonb AS j) q;
--> int|text
SELECT f(jsonb_array_length('[1]'::jsonb)), f(json_array_length('[1]'::json));
--> int|int
SELECT f(greatest(i, 2)), f(least(b, i)), f(coalesce(i, 0)), f(coalesce(b, 0)), f(nullif(b, 5)) FROM t;
--> int|bigint|int|bigint|bigint
SELECT f(CASE WHEN true THEN 1 END), f(CASE WHEN true THEN 1 ELSE 2.5 END), f(CASE WHEN true THEN i ELSE b END) FROM t;
--> int|numeric|bigint
SELECT f(floor(1.5)), f(ceil(n)), f(mod(5, 3)), f(mod(b, 3)), f(power(2, 3)::int), f(trunc(1.5)::bigint), f(5 / 2), f(5 / 2.0), f(b / 2) FROM t;
--> numeric|numeric|int|bigint|int|bigint|int|numeric|bigint
SELECT f(date '2024-01-02' - date '2024-01-01');
--> int
CREATE SEQUENCE q;
SELECT f(nextval('q')), f(lastval());
--> bigint|bigint
SELECT f(width_bucket(5.0, 0, 10, 5)), f(sign(-5)), f(gcd(4, 6)), f(factorial(3)), f(div(7, 2));
--> ERROR 42883: function f(double precision) does not exist
SELECT f(array_position(ARRAY['a'], 'a')), f(ascii('x')), f(to_number('12', '99')), f(num_nonnulls(1, 2)), f(hashtext('a'));
--> int|int|numeric|int|int
SELECT f(txid_current()) IS NOT NULL;
--> t
SELECT f((SELECT count(*) FROM t)), f((SELECT i FROM t)), f(ARRAY_UPPER(ARRAY[1], 1)), f(bit_length('a'));
--> bigint|int|int|int
SELECT f(i | 1), f(i & 1), f(i # 1), f(~i), f(i << 1), f(b >> 1), f(b | 1) FROM t;
--> int|int|int|int|int|bigint|bigint
SELECT f(string_to_array('a', ',')::text), f(to_char(1, '9')), f(md5('a')), f(upper(s)), f(s || 1), f(concat(1, 2)) FROM t;
--> text|text|text|text|text|text
SELECT f(cume_dist() OVER ()) FROM t;
--> ERROR 42883: function f(double precision) does not exist
SELECT f(i) FROM t GROUP BY i HAVING f(count(*)) = 'bigint' ORDER BY f(i);
--> int
CREATE FUNCTION use3() RETURNS text LANGUAGE plpgsql AS $$ DECLARE o text := ''; BEGIN FOR z IN 1..2 LOOP o := o || f(z) || i(z); END LOOP; RETURN o; END $$;
SELECT use3();
--> intintintint
CREATE FUNCTION use4() RETURNS text LANGUAGE plpgsql AS $$ DECLARE a integer[] := ARRAY[1, 2]; e integer; o text := ''; n integer; BEGIN FOREACH e IN ARRAY a LOOP o := o || i(e) || f(a[1]); END LOOP; GET DIAGNOSTICS n = ROW_COUNT; EXECUTE 'SELECT i($1) || f($2)' INTO o USING n, 5::bigint; RETURN o; END $$;
SELECT use4();
--> intbigint

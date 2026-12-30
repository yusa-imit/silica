SELECT 32767::smallint + 1::smallint;
--> ERROR 22003: smallint out of range
SELECT 32767::smallint + 1;
--> 32768
SELECT pg_typeof(32767::smallint + 1::smallint), pg_typeof(32767::smallint + 1);
--> ERROR 22003: smallint out of range
SELECT 2147483647 + 1;
--> ERROR 22003: integer out of range
SELECT pg_typeof(2147483647 + 1);
--> ERROR 22003: integer out of range
SELECT 2147483647::int4 * 2;
--> ERROR 22003: integer out of range
SELECT 2147483647 * 2::bigint;
--> 4294967294
SELECT -(-32768)::smallint;
--> ERROR 22003: smallint out of range
SELECT -((-32768)::smallint);
--> ERROR 22003: smallint out of range
SELECT -((-2147483648)::int);
--> ERROR 22003: integer out of range
SELECT -((-9223372036854775808)::bigint);
--> ERROR 22003: bigint out of range
SELECT abs((-32768)::smallint);
--> ERROR 22003: smallint out of range
SELECT abs((-2147483648)::int);
--> ERROR 22003: integer out of range
SELECT abs((-9223372036854775808)::bigint);
--> ERROR 22003: bigint out of range
SELECT (-32768)::smallint / (-1)::smallint;
--> ERROR 22003: smallint out of range
SELECT (-2147483648)::int / -1;
--> ERROR 22003: integer out of range
SELECT (-9223372036854775808)::bigint / -1;
--> ERROR 22003: bigint out of range
SELECT (-32768)::smallint % (-1)::smallint, (-2147483648)::int % -1, (-9223372036854775808)::bigint % -1;
--> 0|0|0
SELECT 200::smallint * 200::smallint;
--> ERROR 22003: smallint out of range
SELECT 100000 * 100000;
--> ERROR 22003: integer out of range
SELECT 1::smallint << 15, 1 << 31, 1 << 32, 1 << 33, 1::bigint << 63;
--> -32768|-2147483648|1|2|-9223372036854775808
SELECT pg_typeof(1::smallint << 15), 7::smallint << 14, 2147483647 << 1;
--> smallint|-16384|-2
SELECT gcd((-2147483648)::int, 0), gcd((-2147483648)::int, (-2147483648)::int);
--> ERROR 22003: integer out of range
SELECT gcd((-9223372036854775808)::bigint, 0::bigint);
--> ERROR 22003: bigint out of range
SELECT lcm(2147483647, 2);
--> ERROR 22003: integer out of range
SELECT lcm(9223372036854775807, 2);
--> ERROR 22003: bigint out of range
SELECT sum(x) FROM (VALUES (2147483647), (1)) v(x);
--> 2147483648
SELECT pg_typeof(sum(x)) FROM (VALUES (2147483647), (1)) v(x);
--> bigint
SELECT sum(x), pg_typeof(sum(x)) FROM (VALUES (32767::smallint), (1::smallint)) v(x);
--> 32768|bigint
SELECT sum(x), pg_typeof(sum(x)) FROM (VALUES (9223372036854775807), (1)) v(x);
--> 9223372036854775808|numeric
CREATE TABLE i4 (a int, b smallint, c bigint);
INSERT INTO i4 VALUES (2147483647, 32767, 9223372036854775807);
SELECT a + 1 FROM i4;
--> ERROR 22003: integer out of range
SELECT b + b FROM i4;
--> ERROR 22003: smallint out of range
SELECT b + a FROM i4;
--> ERROR 22003: integer out of range
SELECT c + 1 FROM i4;
--> ERROR 22003: bigint out of range
SELECT a + c FROM i4;
--> ERROR 22003: bigint out of range
SELECT a * a FROM i4;
--> ERROR 22003: integer out of range
SELECT a - -1 FROM i4;
--> ERROR 22003: integer out of range
UPDATE i4 SET a = a + 1;
--> ERROR 22003: integer out of range
UPDATE i4 SET b = b + 1::smallint;
--> ERROR 22003: smallint out of range
UPDATE i4 SET b = b + 1;
--> ERROR 22003: smallint out of range
UPDATE i4 SET c = c + 1;
--> ERROR 22003: bigint out of range
SELECT a::bigint + 1 FROM i4;
--> 2147483648
SELECT a + 1.0 FROM i4;
--> 2147483648.0
SELECT 4 + 3000000000, pg_typeof(4 + 3000000000);
--> 3000000004|bigint
SELECT count(*) + 1, pg_typeof(count(*) + 1) FROM i4;
--> 2|bigint
SELECT length('abc') * 2147483647;
--> ERROR 22003: integer out of range
SELECT 1000000 * 10000 > 5;
--> ERROR 22003: integer out of range
SELECT generate_series(2147483646, 2147483647) + 1;
--> ERROR 22003: integer out of range
SELECT date '2024-01-01' + 2147483647;
--> ERROR 22008: date out of range
SELECT (a + 1)::bigint FROM i4;
--> ERROR 22003: integer out of range
SELECT ~2147483647, ~(32767::smallint), 5::smallint & 3, 5::smallint | 3::smallint;
--> -2147483648|-32768|1|7
SELECT factorial(20), 2147483647 % 2, mod(5::smallint, 3::smallint), pg_typeof(mod(5::smallint, 3::smallint));
--> 2432902008176640000|1|2|smallint
SELECT div(7, 2), pg_typeof(div(7, 2));
--> 3|numeric
SELECT array_length(ARRAY[1,2], 1) + 2147483646;
--> ERROR 22003: integer out of range
SELECT extract(epoch from now())::int > 0;
--> t
SELECT ascii('a') * 100000000;
--> ERROR 22003: integer out of range
SELECT row_number() OVER () + 2147483647;
--> 2147483648
SELECT position('a' in 'ba') * 2147483647;
--> ERROR 22003: integer out of range
SELECT 2147483647 + 1::smallint;
--> ERROR 22003: integer out of range
SELECT '2147483647'::int + '1';
--> ERROR 22003: integer out of range
SELECT CASE WHEN true THEN 2147483647 END + 1;
--> ERROR 22003: integer out of range
SELECT coalesce(NULL, 2147483647) + 1;
--> ERROR 22003: integer out of range
SELECT max(a) + 1 FROM i4;
--> ERROR 22003: integer out of range
SELECT (SELECT a FROM i4) + 1;
--> ERROR 22003: integer out of range
CREATE TABLE t (id int primary key, a int, b smallint, c bigint);
INSERT INTO t SELECT g, g * 1000, g, g FROM generate_series(1, 100) g;
CREATE INDEX t_sum ON t ((a + b));
CREATE INDEX t_neg ON t ((-a));
CREATE INDEX t_abs ON t (abs(a));
SELECT a + b, count(*) FROM t GROUP BY a + b HAVING count(*) > 0 ORDER BY a + b LIMIT 3;
--> 1001|1
--> 2002|1
--> 3003|1
SELECT a / 10000 AS x, -(a / 10000), count(*) FROM t GROUP BY a / 10000 ORDER BY -(a / 10000) LIMIT 3;
--> 10|-10|1
--> 9|-9|10
--> 8|-8|10
SELECT DISTINCT a % 7 + 1 FROM t ORDER BY a % 7 + 1;
--> 1
--> 2
--> 3
--> 4
--> 5
--> 6
--> 7
SELECT DISTINCT ON (a / 50000) a / 50000, id FROM t ORDER BY a / 50000, id DESC;
--> 0|49
--> 1|99
--> 2|100
SELECT rank() OVER (ORDER BY -a), a FROM t ORDER BY rank() OVER (ORDER BY -a) LIMIT 2;
--> 1|100000
--> 2|99000
INSERT INTO t VALUES (101, 2147483647, 1, 1);
--> ERROR 22003: integer out of range
INSERT INTO t VALUES (102, -2147483648, 1, 1);
--> ERROR 22003: integer out of range
SELECT count(*) FROM t;
--> 100
SELECT id FROM t WHERE id = 2147483647 + 1;
--> ERROR 22003: integer out of range
SELECT id FROM t WHERE c = 2147483647 + 1;
--> ERROR 22003: integer out of range
SELECT id FROM t WHERE c = 2147483647::bigint + 1;
SELECT id FROM t WHERE a * 100000 > 5 ORDER BY id LIMIT 1;
--> 1
SELECT id FROM t WHERE a::bigint * 100000 > 5 ORDER BY id LIMIT 1;
--> 1
CREATE TABLE g (a int, b int, s int GENERATED ALWAYS AS (a + b) STORED, CHECK (a * b < 1000000));
INSERT INTO g VALUES (1, 2);
INSERT INTO g VALUES (2147483647, 1);
--> ERROR 22003: integer out of range
INSERT INTO g VALUES (100000, 100000);
--> ERROR 22003: integer out of range
SELECT * FROM g;
--> 1|2|3
CREATE VIEW v AS SELECT a + b AS x, a * 2 AS y FROM g;
SELECT * FROM v;
--> 3|2
DO $$ DECLARE a int := 2147483647; b bigint; BEGIN b := a + 1; RAISE NOTICE '%', b; END $$;
--> ERROR 22003: integer out of range
DO $$ DECLARE a int := 2147483647; b bigint; BEGIN b := a::bigint + 1; RAISE NOTICE '%', b; END $$;
--> NOTICE: 2147483648
DO $$ DECLARE a int := 2147483647; b bigint := 5; BEGIN b := a * b; RAISE NOTICE '%', b; a := a + 1; END $$;
--> NOTICE: 10737418235
--> ERROR 22003: integer out of range
DO $$ DECLARE s smallint := 32767; BEGIN RAISE NOTICE '%', s + 1; RAISE NOTICE '%', s + 1::smallint; END $$;
--> NOTICE: 32768
--> ERROR 22003: smallint out of range
CREATE FUNCTION f(a int, b int) RETURNS bigint LANGUAGE sql AS $$ SELECT a * b $$;
SELECT f(3, 4), f(100000, 100000);
--> ERROR 22003: integer out of range
CREATE FUNCTION g(a int, b int) RETURNS bigint LANGUAGE sql AS $$ SELECT a::bigint * b $$;
SELECT g(3, 4), g(100000, 100000);
--> 12|10000000000
PREPARE p AS SELECT $1 + 1, $1 * $2::int;
EXECUTE p(1, 2);
--> 2|2
EXECUTE p(2147483647, 2);
--> ERROR 22003: integer out of range
WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n * 10 FROM r) SELECT max(n) FROM r;
--> ERROR 22003: integer out of range
WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n * 10 FROM r WHERE n < 100000000) SELECT max(n) FROM r;
--> 100000000
SELECT sum(a * 10) FROM t WHERE id < 101;
--> 50500000
SELECT sum(a * 100000) FROM t;
--> ERROR 22003: integer out of range
SELECT avg(a + 1) FROM t WHERE id < 101;
--> 50501.000000000000
UPDATE t SET a = a + 1 WHERE id = 101;
UPDATE t SET a = a - 1 WHERE id = 1 RETURNING a, a + 2147483647;
--> ERROR 22003: integer out of range
UPDATE t SET a = a - 1 WHERE id = 1 RETURNING a, a - 1;
--> 999|998
SELECT extract(year FROM date '2024-05-05')::int * 100 + 5;
--> 202405
SELECT ('{"a": 5}'::jsonb->>'a')::int * 2147483647;
--> ERROR 22003: integer out of range
SELECT count(*) * 2147483647 * 2 FROM t;
--> 429496729400
SELECT (SELECT count(*) FROM t) * 2147483647 * 2;
--> 429496729400
SELECT CASE WHEN a > 5 THEN a ELSE 0 END * 2 FROM t WHERE id = 2;
--> 4000
SELECT array_agg(a * 2 ORDER BY a * 2) FROM t WHERE id < 4;
--> {1998,4000,6000}
SELECT x + 1 FROM unnest(ARRAY[1, 2147483647]) x;
--> ERROR 22003: integer out of range
SELECT x + 1 FROM unnest(ARRAY[1, 2147483648]) x;
--> 2
--> 2147483649
SELECT date '2024-01-05' - date '2024-01-01' + 2147483647;
--> ERROR 22003: integer out of range
SELECT row_number() OVER () * 2147483647 * 2;
--> 4294967294
SELECT ntile(4) OVER () * 2147483647 * 2;
--> ERROR 22003: integer out of range
SELECT max(a) + 1 FROM t WHERE id < 101;
--> 100001
SELECT random() * 5 < 6, 5 - 7 * 3, 7 / 2, -7 / 2, -7 % 3;
--> t|-16|3|-3|-1
SELECT 2147483648 - 1, pg_typeof(2147483648 - 1), -2147483648, pg_typeof(-2147483648), - 2147483648 - 1;
--> ERROR 22003: integer out of range
SELECT '5' + 3, '5' * 2147483647;
--> ERROR 22003: integer out of range
SELECT length('abc') + ascii('a') + strpos('abc', 'c') + 2147483000;
--> 2147483103
SELECT m, m + 5 FROM (SELECT max(id) AS m FROM t) q;
--> 100|105
SELECT txt::int + 1 FROM (VALUES ('2147483647')) q(txt);
--> ERROR 22003: integer out of range
CREATE TABLE big (a INTEGER, b INTEGER);
INSERT INTO big VALUES (2000000000, 2), (0, 0);
SELECT count(*) FROM big WHERE a * b = NULL;
--> 0
SELECT count(*) FROM big WHERE NOT (a * b * a + a = NULL);
--> 0
SELECT count(*) FROM big WHERE a / b > NULL::integer;
--> 0
SELECT count(*) FROM big WHERE a * b BETWEEN NULL AND (NULL);
--> 0
SELECT a / b + NULL FROM big;
--> NULL
--> NULL
SELECT NULL - a / b FROM big;
--> NULL
--> NULL
SELECT 2000000000 * 2 = NULL;
--> ERROR 22003: integer out of range
SELECT 1 / 0 = NULL;
--> ERROR 22012: division by zero
SELECT a / b = b FROM big;
--> ERROR 22012: division by zero
SELECT NULL = a * b, a * b IS NULL FROM big WHERE b = 0;
--> NULL|f
SELECT a * b IS NULL FROM big;
--> ERROR 22003: integer out of range

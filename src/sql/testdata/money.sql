SELECT '12.34'::money, '$1,234.5'::money, '-12'::money, '($12.50)'::money, ' $ 5 '::money, '-$1,000,000'::money, '0.005'::money, '0.0149'::money, '12,3,4'::money, '$-5'::money, '5-'::money, '.5'::money, '5.'::money;
--> $12.34|$1,234.50|-$12.00|-$12.50|$5.00|-$1,000,000.00|$0.01|$0.01|$1,234.00|-$5.00|-$5.00|$0.50|$5.00
SELECT 'abc'::money;
--> ERROR 22P02: invalid input syntax for type money: "abc"
SELECT ''::money;
--> $0.00
SELECT '5x'::money;
--> ERROR 22P02: invalid input syntax for type money: "5x"
SELECT '$'::money;
--> $0.00
SELECT '-'::money;
--> $0.00
SELECT '1e3'::money;
--> ERROR 22P02: invalid input syntax for type money: "1e3"
SELECT '92233720368547758.07'::money, '-92233720368547758.08'::money;
--> $92,233,720,368,547,758.07|-$92,233,720,368,547,758.08
SELECT '92233720368547758.08'::money;
--> ERROR 22003: value "92233720368547758.08" is out of range for type money
SELECT '-92233720368547758.09'::money;
--> ERROR 22003: value "-92233720368547758.09" is out of range for type money
SELECT '92233720368547758.075'::money;
--> ERROR 22003: value "92233720368547758.075" is out of range for type money
SELECT 5::money, 5::bigint::money, 5::smallint::money, 1234.567::money, (-0.005)::money, 1234.565::money;
--> ERROR 42846: cannot cast type smallint to money
SELECT 5.5::float8::money;
--> ERROR 42846: cannot cast type double precision to money
SELECT true::money;
--> ERROR 42846: cannot cast type boolean to money
SELECT '$1,234.56'::money::numeric, '-$0.05'::money::numeric, '5'::money::numeric(4,1);
--> 1234.56|-0.05|5.0
SELECT '5'::money::int;
--> ERROR 42846: cannot cast type money to integer
SELECT '5'::money::float8;
--> ERROR 42846: cannot cast type money to double precision
SELECT '5'::money::text || '!', '5'::money::varchar(3);
--> $5.00!|$5.
SELECT '5'::money + '2.5'::money, '5'::money - '7.25'::money, '5'::money + '1', '3' - '5'::money;
--> $7.50|-$2.25|$6.00|-$2.00
SELECT '5'::money * 3, 3 * '5'::money, '5'::money * 2.5, 2.5 * '5'::money, '5'::money * 0.333::float8, '0.05'::money * 0.5, '0.15'::money * 0.5::real;
--> $15.00|$15.00|$12.50|$12.50|$1.66|$0.02|$0.08
SELECT '5'::money / 3, '-5'::money / 3, '5'::money / 3.0, '5'::money / 2.5::float8, '5'::money / '2'::money, '5'::money / '2';
--> $1.66|-$1.66|$1.67|$2.00|2.5|2.5
SELECT pg_typeof('5'::money / '2'::money), pg_typeof('5'::money / 2), pg_typeof('5'::money * 2.5), pg_typeof('5'::money);
--> double precision|money|money|money
SELECT '5'::money / 0;
--> ERROR 22012: division by zero
SELECT '5'::money / 0.0;
--> ERROR 22012: division by zero
SELECT '5'::money / '0'::money;
--> ERROR 22012: division by zero
SELECT '5'::money % 2;
--> ERROR 42883: operator does not exist: money % integer
SELECT 5 / '5'::money;
--> ERROR 42883: operator does not exist: integer / money
SELECT '5'::money + 1;
--> ERROR 42883: operator does not exist: money + integer
SELECT money '5', CAST('5' AS money), CAST(5 AS money);
--> $5.00|$5.00|$5.00
SELECT '5'::money = 5;
--> ERROR 42883: operator does not exist: money = integer
SELECT '5'::money * '92233720368547758.07'::money;
--> ERROR 42883: operator does not exist: money * money
SELECT '92233720368547758.07'::money + '0.01';
--> ERROR 22003: money out of range
SELECT '92233720368547758.07'::money * 2;
--> ERROR 22003: money out of range
SELECT '92233720368547758.07'::money * 1.5;
--> ERROR 22003: money out of range
SELECT - '5'::money;
--> ERROR 42883: operator does not exist: - money
SELECT '5'::money = '5.00', '5'::money < '$10', '5'::money >= '5'::money, '5'::money <> '$5', '-5'::money < '0';
--> t|t|t|f|t
CREATE TABLE item (id int PRIMARY KEY, price money, old money DEFAULT 1.5, CHECK (price > '0'));
INSERT INTO item (id, price) VALUES (1, 12.345), (2, '$3.50'), (3, 1000000), (4, NULL);
INSERT INTO item VALUES (5, '-1');
--> ERROR 23514: new row for relation "item" violates check constraint "item_price_check"
INSERT INTO item VALUES (5, 1.5::float8);
--> ERROR 42804: column "price" is of type money but expression is of type double precision
SELECT * FROM item ORDER BY price;
--> 2|$3.50|$1.50
--> 1|$12.35|$1.50
--> 3|$1,000,000.00|$1.50
--> 4|NULL|$1.50
SELECT * FROM item ORDER BY price DESC;
--> 4|NULL|$1.50
--> 3|$1,000,000.00|$1.50
--> 1|$12.35|$1.50
--> 2|$3.50|$1.50
SELECT sum(price), min(price), max(price), count(price), sum(price) / count(price) FROM item;
--> $1,000,015.85|$3.50|$1,000,000.00|3|$333,338.61
SELECT avg(price) FROM item;
--> ERROR 42883: function avg(money) does not exist
SELECT avg(price::numeric)::money FROM item;
--> $333,338.62
SELECT sum(price) FROM item WHERE id = 99;
--> NULL
SELECT old, sum(price) FROM item GROUP BY old;
--> $1.50|$1,000,015.85
SELECT id, sum(price) OVER (ORDER BY id) FROM item ORDER BY id;
--> 1|$12.35
--> 2|$15.85
--> 3|$1,000,015.85
--> 4|$1,000,015.85
SELECT id, lag(price) OVER (ORDER BY id), price - lag(price) OVER (ORDER BY id) FROM item ORDER BY id;
--> 1|NULL|NULL
--> 2|$12.35|-$8.85
--> 3|$3.50|$999,996.50
--> 4|$1,000,000.00|NULL
CREATE INDEX ON item (price);
SELECT id FROM item WHERE price = '$3.50';
--> 2
SELECT id FROM item WHERE price > '$3.50' ORDER BY price;
--> 1
--> 3
SELECT id FROM item WHERE price BETWEEN '1' AND '100' ORDER BY id;
--> 1
--> 2
SELECT id FROM item WHERE price IN ('3.5', '12.35') ORDER BY id;
--> 1
--> 2
UPDATE item SET price = price * 1.1 WHERE id < 3 RETURNING id, price;
--> 1|$13.58
--> 2|$3.85
UPDATE item SET price = price + 1::money, old = 2 WHERE id = 1 RETURNING price, old;
--> $14.58|$2.00
SELECT to_json(price), jsonb_build_object('p', price), row_to_json(item) FROM item WHERE id = 2;
--> "$3.85"|{"p": "$3.85"}|{"id":2,"price":"$3.85","old":"$1.50"}
SELECT coalesce(price, 0::money), coalesce(price, '0') FROM item ORDER BY id;
--> $14.58|$14.58
--> $3.85|$3.85
--> $1,000,000.00|$1,000,000.00
--> $0.00|$0.00
SELECT greatest('5'::money, '10'), least('5'::money, '10'), nullif('5'::money, '5');
--> $10.00|$5.00|NULL
SELECT ARRAY['5', '6.5']::money[], '{$1,2}'::money[], ARRAY['1'::money, '2'];
--> {$5.00,$6.50}|{$1.00,$2.00}|{$1.00,$2.00}
SELECT '{"$1,000.00",2}'::money[];
--> {"$1,000.00",$2.00}
SELECT round('5.55'::money);
--> ERROR 42883: function round(money) does not exist
SELECT abs('-5'::money);
--> ERROR 42883: function abs(money) does not exist
SELECT typname, oid, typarray, typlen, typcategory FROM pg_type WHERE typname LIKE '%money%' ORDER BY oid;
--> money|790|791|8|N
--> _money|791|0|-1|A
ALTER TABLE item DROP CONSTRAINT item_price_check;
ALTER TABLE item ALTER COLUMN old DROP DEFAULT;
ALTER TABLE item ALTER COLUMN old TYPE numeric(10, 2);
SELECT old FROM item ORDER BY id;
--> 2.00
--> 1.50
--> 1.50
--> 1.50
ALTER TABLE item ALTER COLUMN old TYPE money;
SELECT old FROM item ORDER BY id;
--> $2.00
--> $1.50
--> $1.50
--> $1.50
ALTER TABLE item ALTER COLUMN old TYPE numeric USING old::numeric;
INSERT INTO item (id, old) VALUES (8, '5.25'::money) RETURNING old;
--> 5.25
SELECT CASE WHEN true THEN '5'::money ELSE 0::money END, CASE WHEN false THEN '5'::money END;
--> $5.00|NULL
SELECT '5'::money UNION SELECT '5.00' ORDER BY 1;
--> $5.00
SELECT percentile_disc(0.5) WITHIN GROUP (ORDER BY price) FROM item;
--> $14.58
SELECT array_agg(price ORDER BY price) FROM item;
--> {$3.85,$14.58,"$1,000,000.00",NULL,NULL}
SELECT string_agg(price::text, ';' ORDER BY id) FROM item;
--> $14.58;$3.85;$1,000,000.00
CREATE FUNCTION twice(money) RETURNS money LANGUAGE sql AS 'SELECT $1 * 2';
SELECT twice('5'), twice(price) FROM item WHERE id = 2;
--> $10.00|$7.70
DO $$ DECLARE m money := 5; BEGIN m := m * 2; RAISE NOTICE '%', m; END $$;
--> NOTICE: $10.00
SELECT to_char('5'::money, '99');
--> ERROR 42883: function to_char(money, unknown) does not exist
SELECT '5'::money || 'x';
--> $5.00x
SELECT format('%s', '5'::money), concat('5'::money, 1);
--> $5.00|$5.001
SELECT '1'::money IS NULL, '1'::money IS DISTINCT FROM '1.00';
--> f|f

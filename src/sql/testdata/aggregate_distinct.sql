CREATE EXTENSION citext;
CREATE TABLE sales (id INTEGER, region TEXT, amount NUMERIC, weight DOUBLE PRECISION, code CITEXT, tags TEXT[], sold DATE, note JSONB);
INSERT INTO sales SELECT i, CASE i % 5 WHEN 0 THEN NULL ELSE 'r' || i % 5 END, (i % 7)::NUMERIC / 2, i % 3, CASE WHEN i % 2 = 0 THEN 'Abc' ELSE 'aBC' END, ARRAY['t' || i % 2, NULL], DATE '2024-01-01' + i % 4, jsonb_build_object('a', i % 3) FROM generate_series(1, 100) i;
SELECT count(DISTINCT region), count(region), count(*) FROM sales;
--> 4|80|100
SELECT count(DISTINCT amount), sum(DISTINCT amount), avg(DISTINCT amount) FROM sales;
--> 7|10.50000000000000000000|1.50000000000000000000
SELECT sum(DISTINCT weight), max(DISTINCT weight), min(DISTINCT weight) FROM sales;
--> 3|2|0
SELECT count(DISTINCT code), count(DISTINCT code::TEXT) FROM sales;
--> 1|2
SELECT count(DISTINCT tags), count(DISTINCT sold), count(DISTINCT note) FROM sales;
--> 2|4|3
SELECT array_agg(DISTINCT region) FROM sales;
--> {r1,r2,r3,r4,NULL}
SELECT array_agg(DISTINCT region ORDER BY region DESC) FROM sales;
--> {NULL,r4,r3,r2,r1}
SELECT array_agg(DISTINCT region ORDER BY region DESC NULLS LAST) FROM sales;
--> {r4,r3,r2,r1,NULL}
SELECT array_agg(DISTINCT id % 6 ORDER BY id % 6 DESC) FROM sales;
--> {5,4,3,2,1,0}
SELECT string_agg(DISTINCT region, ',') FROM sales;
--> r1,r2,r3,r4
SELECT string_agg(DISTINCT region, ',' ORDER BY region DESC) FROM sales;
--> r4,r3,r2,r1
SELECT string_agg(DISTINCT region, id % 2 || ';') FROM sales WHERE id < 30;
--> r11;r10;r21;r20;r31;r30;r41;r4
SELECT json_agg(DISTINCT note) FROM sales WHERE note IS NULL;
--> NULL
SELECT jsonb_agg(DISTINCT note) FROM sales;
--> [{"a": 0}, {"a": 1}, {"a": 2}]
SELECT jsonb_agg(DISTINCT note->'a' ORDER BY note->'a' DESC) FROM sales;
--> [2, 1, 0]
SELECT region, count(DISTINCT amount), array_agg(DISTINCT weight) FROM sales GROUP BY region ORDER BY region;
--> r1|7|{0,1,2}
--> r2|7|{0,1,2}
--> r3|7|{0,1,2}
--> r4|7|{0,1,2}
--> NULL|7|{0,1,2}
SELECT region, count(DISTINCT id) FILTER (WHERE id > 50), count(DISTINCT sold) FILTER (WHERE id < 5) FROM sales GROUP BY region ORDER BY region;
--> r1|10|1
--> r2|10|1
--> r3|10|1
--> r4|10|1
--> NULL|10|0
SELECT count(DISTINCT id) FROM sales WHERE id < 0;
--> 0
SELECT array_agg(DISTINCT id) FROM sales WHERE id < 0;
--> NULL
SELECT count(DISTINCT NULL::INTEGER), array_agg(DISTINCT NULL::INTEGER) FROM sales;
--> 0|{NULL}
SELECT count(DISTINCT x), sum(DISTINCT x) FROM (VALUES (1.0), (1.00), (1), (2.50), (2.5), (NULL)) v(x);
--> 2|3.50
SELECT count(DISTINCT x) FROM (VALUES ('NaN'::REAL), ('NaN'), (0), (-0.0), ('Infinity')) v(x);
--> 3
SELECT count(DISTINCT x) FROM (VALUES (9007199254740992), (9007199254740993), (9007199254740994), (9007199254740993)) v(x);
--> 3
SELECT count(DISTINCT x) FROM (VALUES (INTERVAL '1 day'), ('24 hours'), ('1 month'), ('30 days')) v(x);
--> 2
SELECT count(DISTINCT (region, weight)), count(DISTINCT ROW(id % 2, id % 3)) FROM sales;
--> 15|6
SELECT region, weight, count(DISTINCT amount) FROM sales GROUP BY ROLLUP (region, weight) ORDER BY region NULLS FIRST, weight NULLS FIRST, 3;
--> NULL|NULL|7
--> NULL|NULL|7
--> NULL|0|6
--> NULL|1|7
--> NULL|2|7
--> r1|NULL|7
--> r1|0|7
--> r1|1|7
--> r1|2|6
--> r2|NULL|7
--> r2|0|6
--> r2|1|7
--> r2|2|7
--> r3|NULL|7
--> r3|0|7
--> r3|1|6
--> r3|2|7
--> r4|NULL|7
--> r4|0|7
--> r4|1|7
--> r4|2|6
SELECT bool_and(DISTINCT id > 0), bool_or(DISTINCT id > 99), every(DISTINCT id > 1) FROM sales;
--> t|t|f
SELECT corr(DISTINCT id % 4, id % 6), regr_count(DISTINCT id % 4, id % 6) FROM sales;
--> 0.13093073414159545|12
SELECT array_agg(DISTINCT region ORDER BY id) FROM sales;
--> ERROR 42P10: in an aggregate with DISTINCT, ORDER BY expressions must appear in argument list
SELECT count(DISTINCT region ORDER BY region), count(DISTINCT id ORDER BY id DESC) FROM sales;
--> 4|100
SELECT percentile_disc(0.5) WITHIN GROUP (ORDER BY id), mode() WITHIN GROUP (ORDER BY id % 3), count(DISTINCT id % 3) FROM sales;
--> 50|1|3

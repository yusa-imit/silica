-- Sums of a NUMERIC with a precision. See `answer_file_test.zig`.
CREATE TABLE prices (id INTEGER, a NUMERIC(6, 2), d NUMERIC(4, 1));
INSERT INTO prices VALUES (1, 9999.5, 999.9), (2, 5000, 1), (3, 5000, 1);
SELECT sum(a), sum(DISTINCT a), max(a), avg(d) FROM prices;
--> 19999.50|14999.50|9999.50|333.9666666666666667
SELECT id, sum(a), sum(d) OVER (ORDER BY id) FROM prices GROUP BY ROLLUP (id), d ORDER BY 1, 3, 2;
--> 1|9999.50|999.9
--> 2|5000.00|1000.9
--> 3|5000.00|1001.9
--> NULL|9999.50|2002.8
--> NULL|10000.00|2002.8
SELECT total - 1 FROM (SELECT sum(a) AS total FROM prices) q WHERE total > (SELECT sum(d) FROM prices);
--> 19998.50
CREATE TABLE totals AS SELECT sum(a) AS a, ceil(d) AS d FROM prices GROUP BY d;
SELECT a, d, format_type(atttypid, atttypmod) FROM totals, pg_attribute WHERE attrelid = 'totals'::regclass AND attnum = 1 ORDER BY 1;
--> 9999.50|1000|numeric
--> 10000.00|1|numeric

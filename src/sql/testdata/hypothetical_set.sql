CREATE TABLE hs (g int, x int, y text, z numeric);
INSERT INTO hs VALUES (1, 1, 'a', 1.5), (1, 2, 'b', 2.5), (1, 2, 'a', NULL), (1, 5, NULL, 0), (2, 3, 'c', 7), (2, NULL, 'd', 7);
SELECT rank(2) WITHIN GROUP (ORDER BY x), dense_rank(2) WITHIN GROUP (ORDER BY x), percent_rank(2) WITHIN GROUP (ORDER BY x), cume_dist(2) WITHIN GROUP (ORDER BY x) FROM hs;
--> 2|2|0.16666666666666666|0.5714285714285714
SELECT g, rank(3) WITHIN GROUP (ORDER BY x), dense_rank(3) WITHIN GROUP (ORDER BY x), percent_rank(3) WITHIN GROUP (ORDER BY x), cume_dist(3) WITHIN GROUP (ORDER BY x) FROM hs GROUP BY g ORDER BY g;
--> 1|4|3|0.75|0.8
--> 2|1|1|0|0.6666666666666666
SELECT rank(NULL) WITHIN GROUP (ORDER BY x), dense_rank(NULL) WITHIN GROUP (ORDER BY x), cume_dist(NULL) WITHIN GROUP (ORDER BY x NULLS FIRST) FROM hs;
--> 6|5|0.2857142857142857
SELECT rank(4) WITHIN GROUP (ORDER BY x DESC), rank(4) WITHIN GROUP (ORDER BY x DESC NULLS LAST) FROM hs;
--> 3|2
SELECT rank(2, 'a') WITHIN GROUP (ORDER BY x, y), dense_rank(2, 'b') WITHIN GROUP (ORDER BY x, y DESC) FROM hs;
--> 2|2
SELECT rank(2, 'a') WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 42883: function rank(integer, unknown, integer) does not exist
SELECT rank(2) WITHIN GROUP (ORDER BY x, y) FROM hs;
--> ERROR 42883: function rank(integer, integer, text) does not exist
SELECT rank() WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 42883: function rank(integer) does not exist
SELECT rank(2) WITHIN GROUP (ORDER BY y) FROM hs;
--> ERROR 42804: WITHIN GROUP types text and integer cannot be matched
SELECT rank('two') WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 22P02: invalid input syntax for type integer: "two"
SELECT rank('2') WITHIN GROUP (ORDER BY x) FROM hs;
--> 2
SELECT rank(2.5) WITHIN GROUP (ORDER BY x) FROM hs;
--> 4
SELECT rank(2.5) WITHIN GROUP (ORDER BY z), pg_typeof(rank(2.5) WITHIN GROUP (ORDER BY z)), pg_typeof(cume_dist(2.5) WITHIN GROUP (ORDER BY z)) FROM hs;
--> 3|bigint|double precision
SELECT rank(1) WITHIN GROUP (ORDER BY x), dense_rank(1) WITHIN GROUP (ORDER BY x), percent_rank(1) WITHIN GROUP (ORDER BY x), cume_dist(1) WITHIN GROUP (ORDER BY x) FROM hs WHERE false;
--> 1|1|0|1
SELECT rank(2) WITHIN GROUP (ORDER BY x) FILTER (WHERE g = 1) FROM hs;
--> 2
SELECT g, rank(g) WITHIN GROUP (ORDER BY x) FROM hs GROUP BY g ORDER BY g;
--> 1|1
--> 2|1
SELECT rank(x) WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 42803: column "hs.x" must appear in the GROUP BY clause or be used in an aggregate function
SELECT rank(2) WITHIN GROUP (ORDER BY x) OVER () FROM hs;
--> ERROR 0A000: OVER is not supported for ordered-set aggregate rank
SELECT rank(2) FROM hs;
--> ERROR 42809: WITHIN GROUP is required for ordered-set aggregate rank
SELECT rank() FROM hs;
--> ERROR 42809: window function rank requires an OVER clause
SELECT rank(sum(x)) WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 42803: aggregate function calls cannot be nested
SELECT rank(1, 2) WITHIN GROUP (ORDER BY x, y) FROM hs;
--> ERROR 42804: WITHIN GROUP types text and integer cannot be matched
SELECT rank(VARIADIC ARRAY[1]) WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 42601: cannot use VARIADIC with WITHIN GROUP
SELECT rank(2) WITHIN GROUP (ORDER BY x) AS r FROM hs HAVING rank(2) WITHIN GROUP (ORDER BY x) > 1;
--> 2
SELECT (SELECT rank(o.x) WITHIN GROUP (ORDER BY i.x) FROM hs i) FROM hs o ORDER BY 1;
--> 1
--> 2
--> 2
--> 4
--> 5
--> 6
CREATE VIEW hv AS SELECT g, rank(3) WITHIN GROUP (ORDER BY x DESC) AS r, percentile_disc(0.5) WITHIN GROUP (ORDER BY x) AS p FROM hs GROUP BY g;
SELECT * FROM hv ORDER BY g;
--> 1|2|2
--> 2|2|3
SELECT percentile_disc(0.5) WITHIN GROUP (ORDER BY x, y) FROM hs;
--> ERROR 42883: function percentile_disc(numeric, integer, text) does not exist
SELECT percentile_disc(0.5, 1) WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 42883: function percentile_disc(numeric, integer, integer) does not exist
SELECT percentile_cont('0.5') WITHIN GROUP (ORDER BY z) FROM hs;
--> 2.5
SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY y) FROM hs;
--> ERROR 42883: function percentile_cont(numeric, text) does not exist
SELECT percentile_cont(ARRAY[[0, 1], [0.5, NULL]]) WITHIN GROUP (ORDER BY x) FROM hs;
--> {{1,5},{2,NULL}}
SELECT percentile_disc(ARRAY[[0, 1], [0.5, NULL]]) WITHIN GROUP (ORDER BY y) FROM hs;
--> {{a,d},{b,NULL}}
SELECT mode() WITHIN GROUP (ORDER BY x, y) FROM hs;
--> ERROR 42883: function mode(integer, text) does not exist
SELECT mode(1) WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 42883: function mode(integer, integer) does not exist
SELECT percentile_cont(x) WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 42803: column "hs.x" must appear in the GROUP BY clause or be used in an aggregate function
SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY x) FROM hs WHERE false;
--> NULL
SELECT percentile_cont(1.5) WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 22003: percentile value 1.5 is not between 0 and 1
SELECT percentile_cont(ARRAY[0.5]) WITHIN GROUP (ORDER BY i) FROM (VALUES (interval '1 day'), (interval '2 days')) v(i);
--> {"1 day 12:00:00"}
SELECT percentile_cont(0.25) WITHIN GROUP (ORDER BY i) FROM (VALUES (interval '1 mon -3 days'), (interval '2 mons 5 hours'), (NULL)) v(i);
--> 1 mon 5 days 07:15:00
SELECT sum(x) WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 42883: function sum(integer, integer) does not exist
SELECT lower('A') WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 42883: function lower(unknown, integer) does not exist
SELECT row_number(1) WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 42883: function row_number(integer, integer) does not exist
SELECT rank(2) OVER () FROM hs;
--> ERROR 42809: WITHIN GROUP is required for ordered-set aggregate rank
SELECT rank(2) OVER (ORDER BY x) FROM hs;
--> ERROR 42809: WITHIN GROUP is required for ordered-set aggregate rank
SELECT rank(DISTINCT 2) WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 42601: cannot use DISTINCT with WITHIN GROUP
SELECT rank(2 ORDER BY 1) WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 42601: cannot use multiple ORDER BY clauses with WITHIN GROUP
SELECT row_number(1) FROM hs;
--> ERROR 42883: function row_number(integer) does not exist
SELECT ntile() OVER () FROM hs;
--> ERROR 42883: function ntile() does not exist
SELECT ntile(2) FROM hs;
--> ERROR 42809: window function ntile requires an OVER clause
SELECT percentile_cont(0.5) FROM hs;
--> ERROR 42883: function percentile_cont(numeric) does not exist
SELECT percentile_cont('a') WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 22P02: invalid input syntax for type double precision: "a"
SELECT percentile_disc('{0.1,0.5}'::float8[]) WITHIN GROUP (ORDER BY y) FROM hs;
--> {a,b}
SELECT g, percentile_cont(g / 4.0) WITHIN GROUP (ORDER BY x) FROM hs GROUP BY g ORDER BY g;
--> 1|1.75
--> 2|3
SELECT g, rank(g + 1) WITHIN GROUP (ORDER BY x) FROM hs GROUP BY g + 1, g ORDER BY g;
--> 1|2
--> 2|1
SELECT rank(g + 1) WITHIN GROUP (ORDER BY x) FROM hs GROUP BY g + 1 ORDER BY 1;
--> 1
--> 2
SELECT rank(g) WITHIN GROUP (ORDER BY x) FROM hs GROUP BY g + 1 ORDER BY 1;
--> ERROR 42803: column "hs.g" must appear in the GROUP BY clause or be used in an aggregate function
SELECT g, array_agg(rank) FROM (SELECT g, rank() OVER (ORDER BY x) FROM hs) q GROUP BY g ORDER BY g;
--> 1|{1,2,2,5}
--> 2|{4,6}
SELECT rank(1.5) WITHIN GROUP (ORDER BY x), pg_typeof(percentile_cont('0.5') WITHIN GROUP (ORDER BY x)) FROM hs;
--> 2|double precision
SELECT rank('abc') WITHIN GROUP (ORDER BY y COLLATE "C") FROM hs;
--> 3
SELECT rank(1, 'b', 2) WITHIN GROUP (ORDER BY x, y DESC, z) FROM hs;
--> 1
SELECT string_agg(y, ',' ORDER BY y) WITHIN GROUP (ORDER BY x) FROM hs;
--> ERROR 42601: cannot use multiple ORDER BY clauses with WITHIN GROUP

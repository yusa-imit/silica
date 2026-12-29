CREATE TABLE f (d date, t timestamp, z timestamptz, i int, b bigint, s smallint, n numeric, r real, f float8, v interval, h time, x text);
INSERT INTO f SELECT date '2024-01-01' + g, timestamp '2024-01-01' + g * interval '6 hours', timestamptz '2024-01-01' + g * interval '6 hours', g, g, g, g / 2.0, g / 4.0, g / 4.0, g * interval '1 hour', time '10:00' + g * interval '10 min', g::text FROM generate_series(1, 6) g;
SELECT d, count(*) OVER (ORDER BY d RANGE BETWEEN '1 day' PRECEDING AND CURRENT ROW) FROM f;
--> 2024-01-02|1
--> 2024-01-03|2
--> 2024-01-04|2
--> 2024-01-05|2
--> 2024-01-06|2
--> 2024-01-07|2
SELECT t, count(*) OVER (ORDER BY t RANGE BETWEEN '12 hours' PRECEDING AND '1 minute' FOLLOWING) FROM f;
--> 2024-01-01 06:00:00|1
--> 2024-01-01 12:00:00|2
--> 2024-01-01 18:00:00|3
--> 2024-01-02 00:00:00|3
--> 2024-01-02 06:00:00|3
--> 2024-01-02 12:00:00|3
SELECT z, count(*) OVER (ORDER BY z DESC RANGE BETWEEN '12 hours' PRECEDING AND '1 minute' FOLLOWING) FROM f ORDER BY 1;
--> 2024-01-01 06:00:00+00|3
--> 2024-01-01 12:00:00+00|3
--> 2024-01-01 18:00:00+00|3
--> 2024-01-02 00:00:00+00|3
--> 2024-01-02 06:00:00+00|2
--> 2024-01-02 12:00:00+00|1
SELECT i, count(*) OVER (ORDER BY i RANGE BETWEEN '1' PRECEDING AND CURRENT ROW) FROM f;
--> 1|1
--> 2|2
--> 3|2
--> 4|2
--> 5|2
--> 6|2
SELECT b, count(*) OVER (ORDER BY b RANGE BETWEEN 1 PRECEDING AND 2::smallint FOLLOWING) FROM f;
--> 1|3
--> 2|4
--> 3|4
--> 4|4
--> 5|3
--> 6|2
SELECT s, count(*) OVER (ORDER BY s RANGE BETWEEN 1 PRECEDING AND CURRENT ROW) FROM f;
--> 1|1
--> 2|2
--> 3|2
--> 4|2
--> 5|2
--> 6|2
SELECT n, count(*) OVER (ORDER BY n RANGE BETWEEN 0.5 PRECEDING AND '1' FOLLOWING) FROM f;
--> 0.50000000000000000000|3
--> 1.00000000000000000000|4
--> 1.5000000000000000|4
--> 2.0000000000000000|4
--> 2.5000000000000000|3
--> 3.0000000000000000|2
SELECT n, count(*) OVER (ORDER BY n RANGE BETWEEN 1 PRECEDING AND CURRENT ROW) FROM f;
--> 0.50000000000000000000|1
--> 1.00000000000000000000|2
--> 1.5000000000000000|3
--> 2.0000000000000000|3
--> 2.5000000000000000|3
--> 3.0000000000000000|3
SELECT f, count(*) OVER (ORDER BY f RANGE BETWEEN 0.25 PRECEDING AND '0.5' FOLLOWING) FROM f;
--> 0.25|3
--> 0.5|4
--> 0.75|4
--> 1|4
--> 1.25|3
--> 1.5|2
SELECT r, count(*) OVER (ORDER BY r RANGE BETWEEN 0.25 PRECEDING AND 1 FOLLOWING) FROM f;
--> 0.25|5
--> 0.5|6
--> 0.75|5
--> 1|4
--> 1.25|3
--> 1.5|2
SELECT v, count(*) OVER (ORDER BY v RANGE BETWEEN '1 hour' PRECEDING AND CURRENT ROW) FROM f;
--> 01:00:00|1
--> 02:00:00|2
--> 03:00:00|2
--> 04:00:00|2
--> 05:00:00|2
--> 06:00:00|2
SELECT h, count(*) OVER (ORDER BY h RANGE BETWEEN '15 min' PRECEDING AND CURRENT ROW) FROM f;
--> 10:10:00|1
--> 10:20:00|2
--> 10:30:00|2
--> 10:40:00|2
--> 10:50:00|2
--> 11:00:00|2
SELECT x, count(*) OVER (ORDER BY x RANGE BETWEEN '15 min' PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 0A000: RANGE with offset PRECEDING/FOLLOWING is not supported for column type text
SELECT d, count(*) OVER (ORDER BY d RANGE BETWEEN '-1 day' PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 22013: invalid preceding or following size in window function
SELECT i, count(*) OVER (ORDER BY i RANGE BETWEEN -1 PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 22013: invalid preceding or following size in window function
SELECT i, count(*) OVER (ORDER BY i RANGE BETWEEN NULL PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 22004: frame starting offset must not be null
SELECT i, count(*) OVER (ORDER BY i, b RANGE BETWEEN 1 PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 42P20: RANGE with offset PRECEDING/FOLLOWING requires exactly one ORDER BY column
SELECT i, count(*) OVER (RANGE BETWEEN 1 PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 42P20: RANGE with offset PRECEDING/FOLLOWING requires exactly one ORDER BY column
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN '1' PRECEDING AND CURRENT ROW) FROM f;
--> 1|1
--> 2|2
--> 3|2
--> 4|2
--> 5|2
--> 6|2
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN 1.5 PRECEDING AND CURRENT ROW) FROM f;
--> 1|1
--> 2|2
--> 3|3
--> 4|3
--> 5|3
--> 6|3
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN -1 PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 22013: frame starting offset must not be negative
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN NULL PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 22004: frame starting offset must not be null
SELECT i, count(*) OVER (ORDER BY i GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING) FROM f;
--> 1|2
--> 2|3
--> 3|3
--> 4|3
--> 5|3
--> 6|2
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN i PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 42P10: argument of ROWS must not contain variables
SELECT i, count(*) OVER w FROM f WINDOW w AS (ORDER BY d RANGE '2 days' PRECEDING);
--> 1|1
--> 2|2
--> 3|3
--> 4|3
--> 5|3
--> 6|3
SELECT i, count(*) OVER (ORDER BY d RANGE BETWEEN interval '1 day' PRECEDING AND interval '1 day' FOLLOWING) FROM f;
--> 1|2
--> 2|3
--> 3|3
--> 4|3
--> 5|3
--> 6|2
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN 1 + 1 PRECEDING AND (SELECT 1) FOLLOWING) FROM f;
--> 1|2
--> 2|3
--> 3|4
--> 4|4
--> 5|4
--> 6|3
SELECT h, count(*) OVER (ORDER BY h RANGE BETWEEN '11 hours' PRECEDING AND CURRENT ROW) FROM f;
--> 10:10:00|1
--> 10:20:00|2
--> 10:30:00|3
--> 10:40:00|4
--> 10:50:00|5
--> 11:00:00|6
SELECT h, count(*) OVER (ORDER BY h RANGE BETWEEN CURRENT ROW AND '20 hours' FOLLOWING) FROM f;
--> 10:10:00|6
--> 10:20:00|5
--> 10:30:00|4
--> 10:40:00|3
--> 10:50:00|2
--> 11:00:00|1
SELECT h, count(*) OVER (ORDER BY h DESC RANGE BETWEEN '20 hours' PRECEDING AND '10 minutes' FOLLOWING) FROM f ORDER BY 1;
--> 10:10:00|6
--> 10:20:00|6
--> 10:30:00|5
--> 10:40:00|4
--> 10:50:00|3
--> 11:00:00|2
SELECT h, count(*) OVER (ORDER BY h RANGE BETWEEN '1 day' PRECEDING AND CURRENT ROW) FROM f;
--> 10:10:00|1
--> 10:20:00|1
--> 10:30:00|1
--> 10:40:00|1
--> 10:50:00|1
--> 11:00:00|1
SELECT h, count(*) OVER (ORDER BY h RANGE BETWEEN '1 day -1 hour' PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 22013: invalid preceding or following size in window function
SELECT h, count(*) OVER (ORDER BY h RANGE BETWEEN '10:00'::time PRECEDING AND CURRENT ROW) FROM f;
--> 10:10:00|1
--> 10:20:00|2
--> 10:30:00|3
--> 10:40:00|4
--> 10:50:00|5
--> 11:00:00|6
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN 1 FOLLOWING AND 1 PRECEDING) FROM f;
--> ERROR 42P20: frame starting from following row cannot have preceding rows
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN 1 FOLLOWING AND CURRENT ROW) FROM f;
--> ERROR 42P20: frame starting from following row cannot have preceding rows
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN CURRENT ROW AND 1 PRECEDING) FROM f;
--> ERROR 42P20: frame starting from current row cannot have preceding rows
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN UNBOUNDED FOLLOWING AND CURRENT ROW) FROM f;
--> ERROR 42P20: frame start cannot be UNBOUNDED FOLLOWING
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN CURRENT ROW AND UNBOUNDED PRECEDING) FROM f;
--> ERROR 42P20: frame end cannot be UNBOUNDED PRECEDING
SELECT i, count(*) OVER (ORDER BY i ROWS UNBOUNDED FOLLOWING) FROM f;
--> ERROR 42P20: frame start cannot be UNBOUNDED FOLLOWING
SELECT i, count(*) OVER (ORDER BY i ROWS 1 FOLLOWING) FROM f;
--> ERROR 42P20: frame starting from following row cannot end with current row
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN 1 PRECEDING AND NULL FOLLOWING) FROM f;
--> ERROR 22004: frame ending offset must not be null
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN 1 PRECEDING AND -1 FOLLOWING) FROM f;
--> ERROR 22013: frame ending offset must not be negative
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN 'a' PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 22P02: invalid input syntax for type bigint: "a"
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN true PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 42804: argument of ROWS must be type bigint, not type boolean
SELECT i, count(*) OVER (ORDER BY i ROWS BETWEEN '1 day'::interval PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 42804: argument of ROWS must be type bigint, not type interval
SELECT i, count(*) OVER (GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 42P20: GROUPS mode requires an ORDER BY clause
SELECT i, count(*) OVER (GROUPS CURRENT ROW) FROM f;
--> ERROR 42P20: GROUPS mode requires an ORDER BY clause
SELECT i, count(*) OVER (ORDER BY d RANGE BETWEEN 'a' PRECEDING AND CURRENT ROW) FROM f;
--> ERROR 22007: invalid input syntax for type interval: "a"
SELECT i, count(*) OVER (w) FROM f WINDOW w AS (ORDER BY i);
--> 1|1
--> 2|2
--> 3|3
--> 4|4
--> 5|5
--> 6|6
SELECT i, count(*) OVER (w ROWS 1 PRECEDING) FROM f WINDOW w AS (ORDER BY i);
--> 1|1
--> 2|2
--> 3|2
--> 4|2
--> 5|2
--> 6|2
SELECT i, count(*) OVER (w RANGE '1 day' PRECEDING) FROM f WINDOW w AS (ORDER BY d);
--> 1|1
--> 2|2
--> 3|2
--> 4|2
--> 5|2
--> 6|2
SELECT i, count(*) OVER (w ORDER BY i ROWS 1 PRECEDING) FROM f WINDOW w AS (PARTITION BY i % 2) ORDER BY 1;
--> 1|1
--> 2|1
--> 3|2
--> 4|2
--> 5|2
--> 6|2
SELECT i, count(*) OVER v, sum(i) OVER w FROM f WINDOW w AS (PARTITION BY i % 2), v AS (w ORDER BY i) ORDER BY 1;
--> 1|1|9
--> 2|1|12
--> 3|2|9
--> 4|2|12
--> 5|3|9
--> 6|3|12
SELECT i, count(*) OVER (v ROWS 1 PRECEDING), sum(i) OVER w FROM f WINDOW w AS (PARTITION BY i % 2), v AS (w ORDER BY i) ORDER BY 1;
--> 1|1|9
--> 2|1|12
--> 3|2|9
--> 4|2|12
--> 5|2|9
--> 6|2|12
SELECT i, count(*) OVER (w PARTITION BY i) FROM f WINDOW w AS (ORDER BY i);
--> ERROR 42P20: cannot override PARTITION BY clause of window "w"
SELECT i, count(*) OVER (w PARTITION BY i) FROM f WINDOW w AS (PARTITION BY i);
--> ERROR 42P20: cannot override PARTITION BY clause of window "w"
SELECT i, count(*) OVER (w ORDER BY i) FROM f WINDOW w AS (ORDER BY i);
--> ERROR 42P20: cannot override ORDER BY clause of window "w"
SELECT i, count(*) OVER (w) FROM f WINDOW w AS (ORDER BY i ROWS 1 PRECEDING);
--> ERROR 42P20: cannot copy window "w" because it has a frame clause
SELECT i, count(*) OVER (w ROWS 2 PRECEDING) FROM f WINDOW w AS (ORDER BY i ROWS 1 PRECEDING);
--> ERROR 42P20: cannot copy window "w" because it has a frame clause
SELECT i, count(*) OVER (w ROWS 2 PRECEDING) FROM f WINDOW w AS (ORDER BY i RANGE UNBOUNDED PRECEDING);
--> ERROR 42P20: cannot copy window "w" because it has a frame clause
SELECT i, count(*) OVER w FROM f WINDOW w AS (ORDER BY i ROWS 1 PRECEDING);
--> 1|1
--> 2|2
--> 3|2
--> 4|2
--> 5|2
--> 6|2
SELECT i, count(*) OVER nix FROM f;
--> ERROR 42704: window "nix" does not exist
SELECT i, count(*) OVER (nix) FROM f WINDOW w AS (ORDER BY i);
--> ERROR 42704: window "nix" does not exist
SELECT i, count(*) OVER v FROM f WINDOW v AS (w), w AS (ORDER BY i);
--> ERROR 42704: window "w" does not exist
SELECT i, count(*) OVER w FROM f WINDOW w AS (w ORDER BY i);
--> ERROR 42704: window "w" does not exist
SELECT i FROM f WINDOW w AS (ORDER BY i), w AS (ORDER BY b);
--> ERROR 42P20: window "w" is already defined
SELECT i FROM f WINDOW w AS (ORDER BY nix);
--> ERROR 42703: column "nix" does not exist
SELECT i FROM f WINDOW w AS (ORDER BY i ROWS BETWEEN 1 FOLLOWING AND 1 PRECEDING);
--> ERROR 42P20: frame starting from following row cannot have preceding rows
SELECT i FROM f ORDER BY count(*) OVER (w ROWS 1 PRECEDING), i DESC;
--> ERROR 42704: window "w" does not exist
SELECT i FROM f WINDOW w AS (ORDER BY i DESC) ORDER BY count(*) OVER (w ROWS 1 PRECEDING), i;
--> 6
--> 1
--> 2
--> 3
--> 4
--> 5
SELECT i, first_value(i) OVER (w ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING), last_value(i) OVER (w ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW) FROM f WINDOW w AS (ORDER BY i);
--> 1|1|2
--> 2|1|3
--> 3|2|4
--> 4|3|5
--> 5|4|6
--> 6|5|5
SELECT count(*) OVER (ORDER BY i ROWS (SELECT min(i) FROM f)::int PRECEDING) FROM f;
--> 1
--> 2
--> 2
--> 2
--> 2
--> 2
SELECT n, sum(n) OVER (ORDER BY n RANGE BETWEEN '0.5' PRECEDING AND '1.5' FOLLOWING) FROM f;
--> 0.50000000000000000000|5.00000000000000000000
--> 1.00000000000000000000|7.50000000000000000000
--> 1.5000000000000000|10.00000000000000000000
--> 2.0000000000000000|9.0000000000000000
--> 2.5000000000000000|7.5000000000000000
--> 3.0000000000000000|5.5000000000000000
SELECT f, sum(f) OVER (ORDER BY f RANGE BETWEEN 'infinity' PRECEDING AND 'infinity' FOLLOWING) FROM f;
--> 0.25|5.25
--> 0.5|5.25
--> 0.75|5.25
--> 1|5.25
--> 1.25|5.25
--> 1.5|5.25
SELECT f, sum(f) OVER (ORDER BY f RANGE BETWEEN 'nan' PRECEDING AND 'infinity' FOLLOWING) FROM f;
--> ERROR 22013: invalid preceding or following size in window function
PREPARE a AS SELECT i, count(*) OVER (ORDER BY i ROWS $1 PRECEDING) FROM f;
EXECUTE a(2);
--> 1|1
--> 2|2
--> 3|3
--> 4|3
--> 5|3
--> 6|3
PREPARE b AS SELECT i, count(*) OVER (ORDER BY t RANGE BETWEEN $1 PRECEDING AND $2 FOLLOWING) FROM f;
EXECUTE b('6 hours', '1 day');
--> 1|5
--> 2|6
--> 3|5
--> 4|4
--> 5|3
--> 6|2
SELECT name, parameter_types FROM pg_prepared_statements ORDER BY name;
--> a|{bigint}
--> b|{interval,interval}
CREATE VIEW fv AS SELECT i, count(*) OVER (w RANGE '1 day' PRECEDING) AS c FROM f WINDOW w AS (ORDER BY d);
SELECT * FROM fv;
--> 1|1
--> 2|2
--> 3|2
--> 4|2
--> 5|2
--> 6|2

SELECT INTERVAL '1-2' YEAR TO MONTH, INTERVAL '3' DAY, INTERVAL '3 04' DAY TO HOUR, INTERVAL '10:30' MINUTE TO SECOND, INTERVAL '1:02:03.456' HOUR TO SECOND(1), INTERVAL '5' MINUTE, INTERVAL '5' SECOND, INTERVAL '1.5' SECOND(0), INTERVAL '7' MONTH, INTERVAL '7' YEAR, INTERVAL '-3' HOUR;
--> 1 year 2 mons|3 days|3 days 04:00:00|00:10:30|01:02:03.5|00:05:00|00:00:05|00:00:02|7 mons|7 years|-03:00:00
SELECT INTERVAL '1 2:03' day to hour, INTERVAL '1 2:03' day to minute, INTERVAL '1 2:03' day to second, INTERVAL '1 2:03:04' hour to minute, INTERVAL '999' second, INTERVAL '1' month;
--> 1 day 02:00:00|1 day 02:03:00|1 day 02:03:00|1 day 02:03:00|00:16:39|1 mon
SELECT INTERVAL '1 +2:03' DAY TO SECOND(2), INTERVAL(2) '1.23456 sec';
--> 1 day 02:03:00|00:00:01.23
CREATE TABLE iv (a interval year to month, b interval day to second(3), c interval second, d interval(4), e interval, f interval minute[]);
INSERT INTO iv VALUES ('1-2', '3 4:05:06.7891', '7.5', '1.234567', '1 day', '{2:03:04}') RETURNING *;
--> 1 year 2 mons|3 days 04:05:06.789|00:00:07.5|00:00:01.2346|1 day|{02:03:00}
SELECT attname, atttypmod, format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'iv'::regclass AND attnum > 0 ORDER BY attnum;
--> a|458751|interval year to month
--> b|470286339|interval day to second(3)
--> c|268500991|interval second
--> d|2147418116|interval(4)
--> e|-1|interval
--> f|134283263|interval minute[]
INSERT INTO iv (a, e) SELECT e, a FROM iv RETURNING *;
--> 00:00:00|NULL|NULL|NULL|1 year 2 mons|NULL
SELECT '3 days 04:05:06'::interval day, CAST('3 days 04:05:06' AS interval hour), '3 days 04:05:06'::interval::interval day to minute;
--> 3 days|3 days 04:00:00|3 days 04:05:00

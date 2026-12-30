SELECT 'January 8, 1999'::date, '1999-Jan-08'::date, 'Jan-08-1999'::date, '08-Jan-1999'::date, '990108'::date, '1999.008'::date, 'J2451187'::date, '1999 01 08'::date;
--> 1999-01-08|1999-01-08|1999-01-08|1999-01-08|1999-01-08|1999-01-08|1999-01-08|1999-01-08
SELECT '99-Jan-08'::date;
--> ERROR 22008: date/time field value out of range: "99-Jan-08"
SELECT '99 Jan 8'::date;
--> ERROR 22007: invalid input syntax for type date: "99 Jan 8"
SELECT '8 Jan 99 BC'::date, 'Friday January 8 1999'::date, '1999-1-8'::date, '01/08/69'::date, '01/08/70'::date;
--> 0099-01-08 BC|1999-01-08|1999-01-08|2069-01-08|1970-01-08
SELECT '69-01-08'::date;
--> ERROR 22008: date/time field value out of range: "69-01-08"
SELECT '1999-01-08 allballs'::timestamp, '1999-01-08T04:05:06'::timestamp, '19990108T040506'::timestamp, '1999-01-08 04:05:06.789 PM'::timestamp, '1999-01-08 040506'::timestamp;
--> 1999-01-08 00:00:00|1999-01-08 04:05:06|1999-01-08 04:05:06|1999-01-08 16:05:06.789|1999-01-08 04:05:06
SELECT 'Fri Jan 8 04:05:06.7 1999'::timestamp, 'Jan 8 04:05 1999 AD'::timestamp, '1999-01-08 24:00'::timestamp, '1999-01-08 04:05:60'::timestamp, 'epoch'::timestamp, '-infinity'::timestamp;
--> 1999-01-08 04:05:06.7|1999-01-08 04:05:00|1999-01-09 00:00:00|1999-01-08 04:06:00|1970-01-01 00:00:00|-infinity
SET timezone = 'America/New_York';
SELECT '1999-01-08 04:05:06 PST'::timestamptz, '1999-01-08 04:05:06-8'::timestamptz, '1999-01-08 04:05:06 -08:30'::timestamptz, '1999-01-08 04:05:06 Asia/Seoul'::timestamptz, '1999-07-08 04:05:06'::timestamptz;
--> 1999-01-08 07:05:06-05|1999-01-08 07:05:06-05|1999-01-08 07:35:06-05|1999-01-07 14:05:06-05|1999-07-08 04:05:06-04
SELECT '1999-01-08 04:05:06 zulu'::timestamptz, '1999-01-08 04:05:06z'::timestamptz, 'Jan 8 1999 04:05 pdt'::timestamptz, '1999-01-08 04:05:06+1530'::timestamptz, '1999-01-08 04:05 est5edt'::timestamptz;
--> 1999-01-07 23:05:06-05|1999-01-07 23:05:06-05|1999-01-08 06:05:00-05|1999-01-07 07:35:06-05|1999-01-08 04:05:00-05
SELECT '04:05'::time, '040506'::time, '04:05:06.789012345'::time, '12:00 am'::time, '12:30 pm'::time, 'allballs'::time, '24:00'::time, '04:05:06 PST'::time, '2003-04-12 04:05:06 America/New_York'::time;
--> 04:05:00|04:05:06|04:05:06.789012|00:00:00|12:30:00|00:00:00|24:00:00|04:05:06|04:05:06
SELECT '2003-02-29'::date;
--> ERROR 22008: date/time field value out of range: "2003-02-29"
SELECT '13/8/1999'::date;
--> ERROR 22008: date/time field value out of range: "13/8/1999"
SELECT '1999-01-08 25:00'::timestamp;
--> ERROR 22008: date/time field value out of range: "1999-01-08 25:00"
SELECT '1999-01-08 04:05:06+16'::timestamptz;
--> ERROR 22009: time zone displacement out of range: "1999-01-08 04:05:06+16"
SELECT '1999-01-08 04:05:06 Nowhere/Town'::timestamptz;
--> ERROR 22023: time zone "nowhere/town" not recognized
SELECT '04:05 America/New_York'::time;
--> ERROR 22007: invalid input syntax for type time: "04:05 America/New_York"
SELECT 'Jan 8'::date;
--> ERROR 22007: invalid input syntax for type date: "Jan 8"
SELECT '1999-01-08 04:05 04:06'::timestamp;
--> ERROR 22007: invalid input syntax for type timestamp: "1999-01-08 04:05 04:06"
SELECT ''::date;
--> ERROR 22007: invalid input syntax for type date: ""
SELECT 'yesterday noon'::timestamp IS NOT NULL;
--> ERROR 22007: invalid input syntax for type timestamp: "yesterday noon"
SELECT '5874898-01-01'::date;
--> ERROR 22008: date out of range: "5874898-01-01"
SELECT '4714-11-23 BC'::date;
--> ERROR 22008: date out of range: "4714-11-23 BC"
SELECT '1999-01-08 Jan'::date;
--> ERROR 22007: invalid input syntax for type date: "1999-01-08 Jan"
SELECT '24:00:01'::time;
--> ERROR 22008: date/time field value out of range: "24:00:01"
SELECT '2:03 pm am'::time;
--> ERROR 22007: invalid input syntax for type time: "2:03 pm am"
RESET timezone;
SELECT INTERVAL '1 day 2 hours 3 minutes 4.5 seconds', INTERVAL '@ 1 minute ago', INTERVAL '1-2', INTERVAL '-1-2', INTERVAL '5 04:05', INTERVAL '04:05:06.789', INTERVAL '1.5 weeks', INTERVAL '1.5 months', INTERVAL '0.7 years';
--> 1 day 02:03:04.5|-00:01:00|1 year 2 mons|-1 years -2 mons|5 days 04:05:00|04:05:06.789|10 days 12:00:00|1 mon 15 days|8 mons
SELECT INTERVAL 'P1Y2M3DT4H5M6.7S', INTERVAL 'P1W', INTERVAL 'P0001-02-03T04:05:06', INTERVAL 'PT-10M', INTERVAL 'P-1Y2M', INTERVAL 'P1.5D', INTERVAL 'P00021015T103020';
--> 1 year 2 mons 3 days 04:05:06.7|7 days|1 year 2 mons 3 days 04:05:06|-00:10:00|-10 mons|1 day 12:00:00|2 years 10 mons 15 days 10:30:20
SELECT INTERVAL '1 decade 2 centuries', INTERVAL '3 mils', INTERVAL '10 us 20 ms', INTERVAL '-3 days -04:05', INTERVAL '7';
--> 210 years|3000 years|00:00:00.02001|-3 days -04:05:00|00:00:07
SELECT INTERVAL '1y 2mon 3d 4h 5m 6s', INTERVAL '1 year 2 mons 3 days 04:05:06 ago', INTERVAL '1.23456789 s', INTERVAL '.5 day', INTERVAL '-0.5 hour';
--> 1 year 2 mons 3 days 04:05:06|-1 years -2 mons -3 days -04:05:06|00:00:01.234568|12:00:00|-00:30:00
SELECT INTERVAL '1e-3 days';
--> ERROR 22007: invalid input syntax for type interval: "1e-3 days"
SELECT INTERVAL '1 day 1 day';
--> ERROR 22007: invalid input syntax for type interval: "1 day 1 day"
SELECT INTERVAL '1 fortnight';
--> ERROR 22007: invalid input syntax for type interval: "1 fortnight"
SELECT '12 am'::time;
--> ERROR 22007: invalid input syntax for type time: "12 am"
SELECT INTERVAL 'P-1Y+2M';
--> ERROR 22007: invalid input syntax for type interval: "P-1Y+2M"
SELECT INTERVAL '-.5 hour';
--> ERROR 22007: invalid input syntax for type interval: "-.5 hour"
SELECT INTERVAL '';
--> ERROR 22007: invalid input syntax for type interval: ""
SELECT INTERVAL 'P1Y2X';
--> ERROR 22007: invalid input syntax for type interval: "P1Y2X"
SELECT INTERVAL '3000000000 months';
--> ERROR 22015: interval field value out of range: "3000000000 months"
SELECT INTERVAL '178956971 years';
--> ERROR 22008: interval out of range
SELECT INTERVAL '2562047789 hours';
--> ERROR 22015: interval field value out of range: "2562047789 hours"
SELECT INTERVAL '1 2 3:04';
--> ERROR 22007: invalid input syntax for type interval: "1 2 3:04"
SELECT INTERVAL '1:60';
--> ERROR 22015: interval field value out of range: "1:60"
SELECT make_date(2024, 2, 30);
--> ERROR 22008: date field value out of range: 2024-02-30
SELECT make_date(0, 7, 15);
--> ERROR 22008: date field value out of range: 0-07-15
SELECT make_date(-44, 3, 15), make_time(10, 5, 1.5), make_timestamp(2024, 2, 29, 24, 0, 0);
--> 0044-03-15 BC|10:05:01.5|2024-03-01 00:00:00
SELECT make_time(10, 55, 100.1);
--> ERROR 22008: time field value out of range: 10:55:100.1
SELECT make_timestamp(2024, 2, 29, 24, 0, 1);
--> ERROR 22008: time field value out of range: 24:00:01
SELECT make_timestamptz(2007, 12, 9, 2, 0, 0, '+2'), make_timestamptz(2007, 12, 9, 2, 0, 0, '-05:30'), make_timestamptz(2007, 12, 9, 2, 0, 0, 'EST'), make_timestamptz(2014, 7, 1, 2, 0, 0, 'America/New_York');
--> 2007-12-09 00:00:00+00|2007-12-09 07:30:00+00|2007-12-09 07:00:00+00|2014-07-01 06:00:00+00
SELECT make_timestamptz(2007, 12, 9, 2, 0, 0, '2');
--> ERROR 22023: invalid input syntax for type numeric time zone: "2"
SELECT make_timestamptz(2007, 12, 9, 2, 0, 0, '+16');
--> ERROR 22023: numeric time zone "+16" out of range
SELECT make_timestamptz(2007, 12, 9, 2, 0, 0, 'Nehwon/Lankhmar');
--> ERROR 22023: time zone "Nehwon/Lankhmar" not recognized
SELECT date_trunc('day', timestamptz '2024-01-01 00:00Z', 'Nehwon/Lankhmar');
--> ERROR 22023: time zone "Nehwon/Lankhmar" not recognized
SELECT date_bin('1 month', timestamp '2024-01-01', timestamp '2020-01-01');
--> ERROR 0A000: timestamps cannot be binned into intervals containing months or years
SELECT date_bin('0 days', timestamp '2024-01-01', timestamp '2020-01-01');
--> ERROR 22008: stride must be greater than zero
SELECT date_bin('-2 days', timestamp '2024-01-01', timestamp '2020-01-01');
--> ERROR 22008: stride must be greater than zero
SELECT date_bin('5 minutes', timestamp '2024-01-01 10:07:08', timestamp '2020-01-01 00:02:30'), date_bin('7 days', timestamp '1999-01-01', timestamp '2020-01-01');
--> 2024-01-01 10:02:30|1998-12-30 00:00:00
SELECT date_bin('365000 days', timestamp '4000-01-01 BC', timestamp '2020-01-01');
--> ERROR 22008: timestamp out of range
SELECT justify_hours(interval '2147483647 days 24 hrs');
--> ERROR 22008: interval out of range
SELECT justify_days(interval '2147483647 months 30 days');
--> ERROR 22008: interval out of range
SELECT justify_interval(interval '-2147483648 months -30 days');
--> ERROR 22008: interval out of range
SELECT * FROM generate_series(timestamp '2024-01-01', '2024-01-02', '0 days');
--> ERROR 22023: step size cannot equal zero
SELECT * FROM generate_series(1, 2, 0);
--> ERROR 22023: step size cannot equal zero
SELECT extract(timezone_h FROM date '2024-01-01');
--> ERROR 0A000: unit "timezone_h" not supported for type date
SELECT extract(timezone_m FROM timestamptz '2024-01-01 00:00Z'), extract(timezone_h FROM timestamptz '2024-01-01 00:00Z');
--> 0|0
SELECT string_agg(coalesce(to_char(i * interval '1 mon', 'RM|rm'), '-'), ',' ORDER BY i) FROM generate_series(-13, 13) i;
--> XII |xii ,I   |i   ,II  |ii  ,III |iii ,IV  |iv  ,V   |v   ,VI  |vi  ,VII |vii ,VIII|viii,IX  |ix  ,X   |x   ,XI  |xi  ,XII |xii ,|,I   |i   ,II  |ii  ,III |iii ,IV  |iv  ,V   |v   ,VI  |vi  ,VII |vii ,VIII|viii,IX  |ix  ,X   |x   ,XI  |xi  ,XII |xii ,I   |i   
SELECT to_timestamp(-210866803200), to_timestamp(0), to_timestamp(1.5), to_timestamp('infinity'::float8);
--> 4714-11-24 00:00:00+00 BC|1970-01-01 00:00:00+00|1970-01-01 00:00:01.5+00|infinity

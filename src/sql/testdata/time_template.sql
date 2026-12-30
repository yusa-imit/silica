SET timezone = 'America/New_York';
SELECT to_date('2024-10-Mon', 'IYYY-IW-Dy'), to_date('Mon 2024-10', 'Dy IYYY-IW'), to_date('2024-10-7', 'IYYY-IW-ID'), to_date('2024-10-8', 'IYYY-IW-ID'), to_date('2024-10-0', 'IYYY-IW-ID');
--> 2024-03-04|2024-03-04|2024-03-10|2024-03-10|2024-03-10
SELECT to_date('02-31', 'MM-DD'), to_date('10', 'DD'), to_timestamp('10:30', 'HH24:MI')::time, to_timestamp('10:30', 'HH24:MI'), to_date('', 'YYYY');
--> 0001-03-02 BC|0001-01-10 BC|10:30:00|0001-01-01 10:30:00-04:56:02 BC|0001-01-01 BC
SELECT to_date('05 06', 'MM YY'), to_date('5 44 BC', 'MM YYYY BC'), to_date('-44-02-01', 'YYYY-MM-DD'), to_date('-44-02-01 BC', 'YYYY-MM-DD BC'), to_date('44-02-01 B.C.', 'YYYY-MM-DD A.D.');
--> 2006-05-01|0044-05-01 BC|0044-02-01 BC|0044-02-01|0044-02-01 BC
SELECT to_date('20 01', 'CC YY'), to_date('6 1 BC', 'CC YY BC'), to_date('6 0 BC', 'CC YY BC'), to_date('6 BC', 'CC BC'), to_date('-6 5', 'CC YY'), to_date('2024 19', 'YYYY CC');
--> 1901-01-01|0501-01-01 BC|0600-01-01 BC|0600-01-01 BC|0505-01-01 BC|2024-01-01
SELECT to_date('Feb 29', 'Mon DD'), to_date('100 2023', 'DDD YYYY'), to_date('J0', 'JJ');
--> ERROR 22007: invalid value "J" for "J"
SELECT to_date('100', 'DDD');
--> ERROR 22007: cannot calculate day of year without year information
SELECT to_date('100 BC', 'DDD BC');
--> 0001-04-09 BC
SELECT to_date('2023 366', 'YYYY DDD');
--> ERROR 22008: date/time field value out of range: "2023 366"
SELECT to_date('2023-02-29', 'YYYY-MM-DD');
--> ERROR 22008: date/time field value out of range: "2023-02-29"
SELECT to_date('2023-13-01', 'YYYY-MM-DD');
--> ERROR 22008: date/time field value out of range: "2023-13-01"
SELECT to_date('2023-12-32', 'YYYY-MM-DD');
--> ERROR 22008: date/time field value out of range: "2023-12-32"
SELECT to_date('2024-x2-01', 'YYYY-MM-DD');
--> ERROR 22007: invalid value "x2" for "MM"
SELECT to_date('2024-2x-01', 'YYYYMMDD');
--> ERROR 22007: invalid value "x-" for "DD"
SELECT to_date('20242', 'YYYYMMDD');
--> ERROR 22007: source string too short for "MM" formatting field
SELECT to_date('2024 2025', 'YYYY YYYY');
--> ERROR 22007: conflicting values for "YYYY" field in formatting string
SELECT to_date('29 Febr 2024', 'DD Mon YYYY');
--> ERROR 22007: invalid value "r 20" for "YYYY"
SELECT to_date('29 Fxb 2024', 'DD Mon YYYY');
--> ERROR 22007: invalid value "Fxb" for "Mon"
SELECT to_date('29 fxb 2024', 'DD month YYYY');
--> ERROR 22007: invalid value "fxb" for "month"
SELECT to_date('29 XIII 2024', 'DD RM YYYY');
--> ERROR 22007: invalid value "I 20" for "YYYY"
SELECT to_date('29 Q 2024', 'DD RM YYYY');
--> ERROR 22007: invalid value "Q" for "RM"
SELECT to_date('2024-20-3', 'YYYY-IW-ID');
--> ERROR 22007: invalid combination of date conventions
SELECT to_date('99999999999', 'FMYYYY');
--> ERROR 22008: value for "YYYY" in source string is out of range
SELECT to_date('6000000', 'FMYYYY');
--> ERROR 22008: date out of range: "6000000"
SELECT to_date('12,3', 'Y,YYY'), to_date('2,024', 'Y,YYY'), to_date(' 2,0245', 'Y,YYYMM');
--> 12003-01-01|2024-01-01|2024-05-01
SELECT to_date('2024', 'Y,YYY');
--> ERROR 22007: invalid input string for "Y,YYY"
SELECT to_date('9999999,000', 'Y,YYY');
--> ERROR 22008: date out of range: "9999999,000"
SELECT to_date('99999999999,000', 'Y,YYY');
--> ERROR 22008: date out of range: "99999999999,000"
SELECT to_timestamp('2024-01-01 PST', 'YYYY-MM-DD TZ');
--> ERROR 0A000: formatting field "TZ" is only supported in to_char
SELECT to_timestamp('2024-01-01 +05', 'YYYY-MM-DD OF');
--> ERROR 0A000: formatting field "OF" is only supported in to_char
SELECT to_timestamp('2024-01-01 +05', 'YYYY-MM-DD TZH'), to_timestamp('2024-01-01 -05:30', 'YYYY-MM-DD TZH:TZM'), to_timestamp('2024-01-01 5', 'YYYY-MM-DD TZM'), to_timestamp('2024-01-01-03', 'YYYY-MM-DDTZH');
--> 2023-12-31 14:00:00-05|2024-01-01 00:30:00-05|2023-12-31 18:55:00-05|2023-12-31 22:00:00-05
SELECT to_timestamp('2024-01-01 +16', 'YYYY-MM-DD TZH');
--> ERROR 22009: time zone displacement out of range: "2024-01-01 +16"
SELECT to_timestamp('2024-01-01 +05:70', 'YYYY-MM-DD TZH:TZM');
--> ERROR 22009: time zone displacement out of range: "2024-01-01 +05:70"
SELECT to_timestamp('2024-01-01 13:00', 'YYYY-MM-DD HH:MI');
--> ERROR 22007: hour "13" is invalid for the 12-hour clock
SELECT to_timestamp('2024-01-01 00:10', 'YYYY-MM-DD HH12:MI');
--> ERROR 22007: hour "0" is invalid for the 12-hour clock
SELECT to_timestamp('2024-01-01 12:00 am', 'YYYY-MM-DD HH:MI pm'), to_timestamp('2024-01-01 12:00 P.M.', 'YYYY-MM-DD HH:MI A.M.'), to_timestamp('2024-01-01 1:00 PM', 'YYYY-MM-DD HH:MI AM');
--> 2024-01-01 00:00:00-05|2024-01-01 12:00:00-05|2024-01-01 13:00:00-05
SELECT to_timestamp('2024-01-01 1:00 xm', 'YYYY-MM-DD HH:MI AM');
--> ERROR 22007: invalid value "xm" for "AM"
SELECT to_timestamp('2024-01-01 24:00', 'YYYY-MM-DD HH24:MI');
--> ERROR 22008: date/time field value out of range: "2024-01-01 24:00"
SELECT to_timestamp('2024-01-01 86400', 'YYYY-MM-DD SSSSS');
--> ERROR 22008: date/time field value out of range: "2024-01-01 86400"
SELECT to_timestamp('2024-01-01 3661', 'YYYY-MM-DD SSSSS'), to_timestamp('2024-01-01 12:34:56.78', 'YYYY-MM-DD HH24:MI:SS.MS'), to_timestamp('2024-01-01 12:34:56.123456', 'YYYY-MM-DD HH24:MI:SS.FF3'), to_timestamp('2024-01-01 12:34:56.123456', 'YYYY-MM-DD HH24:MI:SS.US'), to_timestamp('2024-01-01 12:34:56.1236', 'YYYY-MM-DD HH24:MI:SS.FF3');
--> 2024-01-01 01:01:01-05|2024-01-01 12:34:56.78-05|2024-01-01 12:34:56.123-05|2024-01-01 12:34:56.123456-05|2024-01-01 12:34:56.124-05
SELECT to_timestamp('2024-01-01 12:34:56.1234567', 'YYYY-MM-DD HH24:MI:SS.US');
--> ERROR 22008: date/time field value out of range: "2024-01-01 12:34:56.1234567"
SELECT to_date('3rd Monday', 'DDth Day'), to_date('Monday, 3', 'TMDay, DD'), to_date('2024 1', 'YYYY Q'), to_date('2024 3 2', 'YYYY MM W');
--> 0001-01-03 BC|0001-01-03 BC|2024-01-01|2024-03-08
SELECT to_date('-4800-01-01', 'YYYY-MM-DD');
--> ERROR 22008: date out of range: "-4800-01-01"
SELECT to_timestamp('300000-01-01', 'YYYYYY-MM-DD');
--> ERROR 22007: conflicting values for "YY" field in formatting string
SELECT to_timestamp('300000-01-01', 'FMYYYY-MM-DD');
--> ERROR 22008: timestamp out of range
SELECT to_timestamp('-4714-01-01', 'YYYY-MM-DD');
--> ERROR 22008: timestamp out of range
SELECT to_date('2024 - 5', 'YYYY-MM'), to_date('+2024+5', 'YYYY+MM'), to_date('2024 -5', 'YYYY MM');
--> 2024-05-01|2024-05-01|2024-05-01
SELECT to_date('2024 --5', 'YYYY MM');
--> ERROR 22008: date/time field value out of range: "2024 --5"
SELECT to_date('20240203', 'YYYYMMDDD');
--> 2024-02-03
SELECT to_date('Sun', 'Mon');
--> ERROR 22007: invalid value "Sun" for "Mon"
SELECT to_date('2024.3.5', 'YYYY.MM.DD'), to_date('24-3-5', 'YY-MM-DD'), to_date('524-3-5', 'YYY-MM-DD'), to_date('4-3-5', 'Y-MM-DD'), to_date('2024-3-5', 'YY-MM-DD');
--> 2024-03-05|2024-03-05|1524-03-05|2004-03-05|2024-03-05
SELECT to_char(date '2024-03-05', 'TMDay, TMDD TMMonth YYYY'), to_char(date '2024-03-05', 'Day|FMDay|TMDay|TMday|TMDAY|TMMon|tmMM|TMRM|FMRM|');
--> Tuesday, 05 March 2024|Tuesday  |Tuesday|Tuesday|tuesday|TUESDAY|Mar|03|III |III|
SELECT to_char(interval '1 day', 'Month');
--> ERROR 22007: invalid format specification for an interval value
SELECT to_char(interval '1 day', 'D');
--> ERROR 22007: invalid format specification for an interval value
SELECT to_char(interval '1 day', 'BC');
--> ERROR 22007: invalid format specification for an interval value
SELECT to_char(time '10:20', 'HH24:MI Dy');
--> ERROR 22007: invalid format specification for an interval value
SELECT to_char(timestamp '2024-03-05', 'TZ|OF|TZH|');
--> |+00|+00|

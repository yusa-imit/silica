SELECT 'infinity'::timestamp, '-infinity'::timestamp, 'infinity'::timestamptz, '-infinity'::timestamptz, 'infinity'::date, '-infinity'::date;
--> infinity|-infinity|infinity|-infinity|infinity|-infinity
SELECT '+infinity'::timestamp;
--> infinity
SELECT 'INFINITY'::date, ' infinity '::date, 'Infinity'::timestamptz;
--> infinity|infinity|infinity
SELECT 'inf'::timestamp;
--> ERROR 22007: invalid input syntax for type timestamp: "inf"
SELECT 'inf'::date;
--> ERROR 22007: invalid input syntax for type date: "inf"
SELECT 'infinity'::time;
--> ERROR 22007: invalid input syntax for type time: "infinity"
SELECT 'infinity'::interval;
--> ERROR 22007: invalid input syntax for type interval: "infinity"
SELECT 'infinity 10:00'::timestamp;
--> ERROR 22007: invalid input syntax for type timestamp: "infinity 10:00"
SELECT 'infinity +09'::timestamptz;
--> ERROR 22007: invalid input syntax for type timestamp with time zone: "infinity +09"
SELECT 'infinity'::timestamp::date, 'infinity'::date::timestamp, '-infinity'::date::timestamptz, 'infinity'::timestamptz::timestamp, '-infinity'::timestamptz::date, '-infinity'::timestamp::timestamptz;
--> infinity|infinity|-infinity|infinity|-infinity|-infinity
SELECT 'infinity'::timestamp::time;
--> NULL
SELECT 'infinity'::timestamptz::time;
--> NULL
SELECT 'infinity'::timestamp > now(), '-infinity'::date < '4713-01-01 BC'::date, 'infinity'::date = 'infinity'::timestamp, 'infinity'::timestamptz = 'infinity'::date;
--> t|t|t|t
SELECT 'infinity'::timestamp + interval '1 day', '-infinity'::timestamptz - interval '1 month', 'infinity'::date + 5, 'infinity'::date - 5, 'infinity'::date + interval '1 day', 5 + '-infinity'::date;
--> infinity|-infinity|infinity|infinity|infinity|-infinity
SELECT 'infinity'::timestamp - 'infinity'::timestamp;
--> ERROR 22008: cannot subtract infinite timestamps
SELECT 'infinity'::timestamp - now()::timestamp;
--> ERROR 22008: cannot subtract infinite timestamps
SELECT now() - '-infinity'::timestamptz;
--> ERROR 22008: cannot subtract infinite timestamps
SELECT 'infinity'::date - '2026-01-01'::date;
--> ERROR 22008: cannot subtract infinite dates
SELECT '2026-01-01'::date - 'infinity'::date;
--> ERROR 22008: cannot subtract infinite dates
SELECT 'infinity'::date - 'infinity'::date;
--> ERROR 22008: cannot subtract infinite dates
SELECT 'infinity'::date + time '10:00';
--> infinity
SELECT extract(day FROM 'infinity'::timestamp), extract(hour FROM 'infinity'::timestamptz), extract(month FROM 'infinity'::date), extract(dow FROM 'infinity'::timestamp);
--> NULL|NULL|NULL|NULL
SELECT extract(quarter FROM 'infinity'::timestamp), extract(week FROM 'infinity'::timestamp), extract(doy FROM 'infinity'::timestamp), extract(isodow FROM 'infinity'::timestamp), extract(second FROM 'infinity'::timestamp), extract(milliseconds FROM 'infinity'::timestamp), extract(timezone FROM 'infinity'::timestamptz);
--> NULL|NULL|NULL|NULL|NULL|NULL|NULL
SELECT extract(nix FROM 'infinity'::timestamp);
--> ERROR 22023: unit "nix" not recognized for type timestamp without time zone
SELECT date_part('epoch', 'infinity'::timestamp), date_part('day', 'infinity'::timestamp), date_part('year', '-infinity'::date);
--> Infinity|NULL|-Infinity
SELECT date_trunc('day', 'infinity'::timestamp), date_trunc('month', '-infinity'::timestamptz), date_trunc('year', 'infinity'::date);
--> infinity|-infinity|infinity
SELECT date_trunc('nix', 'infinity'::timestamp);
--> infinity
SELECT date_trunc('day', 'infinity'::timestamptz, 'Asia/Seoul');
--> infinity
SELECT to_char('infinity'::timestamp, 'YYYY-MM-DD'), to_char('infinity'::timestamptz, 'HH24'), to_char('infinity'::date, 'YYYY') IS NULL;
--> NULL|NULL|t
SELECT isfinite('infinity'::timestamp), isfinite('2026-01-01'::date), isfinite('-infinity'::date), isfinite(now()), isfinite('infinity'::timestamptz), isfinite(interval '1 day');
--> f|t|f|t|f|t
SELECT 'infinity'::timestamp AT TIME ZONE 'Asia/Seoul', 'infinity'::timestamptz AT TIME ZONE 'Asia/Seoul', '-infinity'::timestamp AT TIME ZONE 'UTC';
--> infinity|infinity|-infinity
SELECT to_json('infinity'::timestamp), to_jsonb('-infinity'::timestamptz), to_json('infinity'::date);
--> "infinity"|"-infinity"|"infinity"
SELECT to_timestamp('infinity'::float8), to_timestamp('-infinity'::float8);
--> infinity|-infinity
SELECT to_timestamp('nan'::float8);
--> ERROR 22008: timestamp cannot be NaN
SELECT date_bin('1 day', 'infinity'::timestamp, '2026-01-01');
--> infinity
SELECT greatest('infinity'::date, '2026-01-01'), least('-infinity'::timestamptz, now());
--> infinity|-infinity
SELECT ARRAY['infinity'::date, '-infinity'], ARRAY['infinity', '-infinity']::timestamptz[];
--> {infinity,-infinity}|{infinity,-infinity}
SELECT 'infinity'::timestamp::text, 'infinity'::date::text || 'x', concat('infinity'::timestamptz);
--> infinity|infinityx|infinity
SELECT 'infinity'::timestamp(0), 'infinity'::timestamptz(3), 'infinity'::timestamptz::timestamptz(0);
--> infinity|infinity|infinity
CREATE TABLE v (id INT PRIMARY KEY, a DATE DEFAULT 'infinity', b TIMESTAMPTZ DEFAULT 'infinity', c TIMESTAMP);
INSERT INTO v (id, c) VALUES (1, '-infinity'), (2, now()), (3, 'infinity'), (4, NULL);
INSERT INTO v VALUES (5, '2026-01-01', '2026-01-01', '2026-01-01');
CREATE INDEX ON v (a);
CREATE INDEX ON v (c);
SELECT id, a, b FROM v ORDER BY a, id;
--> 5|2026-01-01|2026-01-01 00:00:00+00
--> 1|infinity|infinity
--> 2|infinity|infinity
--> 3|infinity|infinity
--> 4|infinity|infinity
SELECT id FROM v ORDER BY c DESC NULLS LAST;
--> 3
--> 2
--> 5
--> 1
--> 4
SELECT id FROM v WHERE a = 'infinity' ORDER BY id;
--> 1
--> 2
--> 3
--> 4
SELECT id FROM v WHERE c > '2100-01-01';
--> 3
SELECT id FROM v WHERE c < '1900-01-01';
--> 1
SELECT id FROM v WHERE now() BETWEEN '-infinity' AND b ORDER BY id;
--> 1
--> 2
--> 3
--> 4
SELECT max(b), min(c), max(a) FROM v;
--> infinity|-infinity|infinity
SELECT id, isfinite(a) FROM v ORDER BY id;
--> 1|f
--> 2|f
--> 3|f
--> 4|f
--> 5|t
UPDATE v SET a = b::date WHERE id = 5 RETURNING a;
--> 2026-01-01
SELECT count(*) FILTER (WHERE b = 'infinity') FROM v;
--> 4
SELECT jsonb_agg(a ORDER BY id) FROM v;
--> ["infinity", "infinity", "infinity", "infinity", "2026-01-01"]
SELECT 'infinity'::date, '-infinity'::timestamptz;
--> infinity|-infinity
RESET datestyle;
SET timezone = 'Asia/Seoul';
SELECT 'infinity'::timestamptz, '-infinity'::timestamptz::date, 'infinity'::date::timestamptz;
--> infinity|-infinity|infinity
RESET timezone;
SELECT ('infinity'::timestamp, 'infinity'::timestamp) OVERLAPS ('2026-01-01'::timestamp, '2027-01-01'::timestamp);
--> f
SELECT (now()::timestamp, 'infinity'::timestamp) OVERLAPS ('2100-01-01'::timestamp, '2127-01-01'::timestamp);
--> t
SELECT justify_days('infinity'::timestamp - '2026-01-01');
--> ERROR 22008: cannot subtract infinite timestamps
SELECT make_interval(days => 5) + 'infinity'::timestamp;
--> infinity
SELECT 'epoch'::timestamp, 'epoch'::date, 'epoch'::timestamptz;
--> 1970-01-01 00:00:00|1970-01-01|1970-01-01 00:00:00+00
SELECT 'now'::date = current_date, 'today'::date = current_date, 'tomorrow'::date - current_date;
--> t|t|1
SELECT count(DISTINCT a) FROM v;
--> 2
SELECT hashtext('infinity'::date::text) IS NOT NULL;
--> t
SELECT 'infinity'::date IS NULL, pg_typeof('infinity'::date);
--> f|date
SELECT date '294277-01-01'::timestamp;
--> ERROR 22008: date out of range for timestamp
SELECT '5874897-12-31'::date, '5874898-01-01'::date;
--> ERROR 22008: date out of range: "5874898-01-01"
SELECT '294277-01-01'::timestamp;
--> ERROR 22008: timestamp out of range: "294277-01-01"
SELECT '4714-11-24 BC'::date, '4714-11-23 BC'::date;
--> ERROR 22008: date out of range: "4714-11-23 BC"
SELECT 'now'::timestamptz = now(), 'now'::timestamp = localtimestamp, 'now'::date = current_date, 'now'::time = localtime;
--> t|t|t|t
SELECT 'today'::date - current_date, 'tomorrow'::date - current_date, 'yesterday'::date - current_date;
--> 0|1|-1
SELECT 'today'::timestamp = current_date, 'tomorrow'::timestamptz = current_date + 1, 'YESTERDAY'::timestamp = current_date - 1;
--> t|t|t
SELECT 'epoch'::date, 'epoch'::timestamp, 'epoch'::timestamptz AT TIME ZONE 'UTC';
--> 1970-01-01|1970-01-01 00:00:00|1970-01-01 00:00:00
SELECT 'allballs'::time;
--> 00:00:00
SELECT 'today 10:00'::timestamp - current_date;
--> 10:00:00
SELECT 'tomorrow 10:00:30'::timestamp - current_date;
--> 1 day 10:00:30
SELECT 'now 10:00'::timestamp - current_date;
--> ERROR 22007: invalid input syntax for type timestamp: "now 10:00"
SELECT 'epoch 10:00'::timestamp;
--> ERROR 22007: invalid input syntax for type timestamp: "epoch 10:00"
SELECT 'today'::time;
--> ERROR 22007: invalid input syntax for type time: "today"
SELECT 'epoch'::time;
--> ERROR 22007: invalid input syntax for type time: "epoch"
SELECT 'infinity'::time;
--> ERROR 22007: invalid input syntax for type time: "infinity"
SELECT 'allballs'::date;
--> ERROR 22007: invalid input syntax for type date: "allballs"
SELECT 'nows'::timestamp;
--> ERROR 22007: invalid input syntax for type timestamp: "nows"
SELECT ' now '::date = current_date;
--> t
SELECT 'today 10:00+09'::timestamptz = (current_date + time '01:00') AT TIME ZONE 'UTC';
--> t
SELECT 'infinity'::interval;
--> ERROR 22007: invalid input syntax for type interval: "infinity"
SELECT to_char('infinity'::timestamp,'YYYY') IS NULL, to_char('infinity'::date,'YYYY') IS NULL;
--> t|t
SELECT generate_series('2024-01-01'::timestamp, 'infinity', '1 day') LIMIT 3;
--> 2024-01-01 00:00:00
--> 2024-01-02 00:00:00
--> 2024-01-03 00:00:00
SELECT date_bin('1 day', '2024-01-01'::timestamp, 'infinity'::timestamp);
--> ERROR 22008: origin out of range
SELECT date_bin('1 day', 'infinity'::timestamp, '2024-01-01'::timestamp);
--> infinity
SELECT isfinite('1 day'::interval), isfinite(current_date), isfinite('infinity'::timestamptz);
--> t|t|f
SELECT isfinite(NULL::date);
--> NULL
SELECT '5874897-12-31'::date < 'infinity'::timestamp, '5874897-12-31'::date > '2024-01-01'::timestamp, '5874897-12-31'::date < 'infinity'::timestamptz;
--> t|t|t
SELECT 'infinity'::date = 'infinity'::timestamp, 'infinity'::date = 'infinity'::timestamptz, 'infinity'::timestamp = 'infinity'::timestamptz;
--> t|t|t
SELECT '-infinity'::date = '-infinity'::timestamp, '-infinity'::date < '4714-11-24 BC'::date, '-infinity'::timestamptz < '-infinity'::timestamp;
--> t|t|f
SELECT count(DISTINCT x) FROM (VALUES ('infinity'::timestamptz), ('infinity'::date), ('infinity'::timestamp)) v(x);
--> 1
SELECT a.x, b.y FROM (VALUES ('infinity'::date), ('2024-01-01')) a(x) JOIN (VALUES ('infinity'::timestamp), ('2024-01-01')) b(y) ON a.x = b.y ORDER BY 1;
--> 2024-01-01|2024-01-01 00:00:00
--> infinity|infinity
SELECT avg(x) FROM (VALUES ('infinity'::interval)) v(x);
--> ERROR 22007: invalid input syntax for type interval: "infinity"
SELECT 'infinity'::timestamp + '10000000 years'::interval;
--> infinity
SELECT 'infinity'::date + 2147483647, 'infinity'::date - 5;
--> infinity|infinity
SELECT 'infinity'::date + time '10:00', time '10:00' + '-infinity'::date;
--> infinity|-infinity
SELECT 'infinity'::date - '1 day'::interval, '1 day'::interval + '-infinity'::date;
--> infinity|-infinity
SELECT extract(hour from 'infinity'::date);
--> ERROR 0A000: unit "hour" not supported for type date
SELECT extract(month from 'infinity'::date), extract(dow from '-infinity'::date), extract(week from 'infinity'::date);
--> NULL|NULL|NULL
SELECT date_part('month', 'infinity'::date), date_part('year', '-infinity'::date), date_part('epoch', 'infinity'::timestamptz);
--> NULL|-Infinity|Infinity
SELECT date_part('timezone', 'infinity'::timestamptz), date_part('hour', 'infinity'::date);
--> NULL|NULL
SELECT date_part('nix', 'infinity'::timestamptz);
--> ERROR 22023: unit "nix" not recognized for type timestamp with time zone
SELECT date_trunc('nix', 'infinity'::timestamptz);
--> infinity
SELECT date_trunc('day', 'infinity'::timestamptz, 'Asia/Seoul'), date_trunc('day', '-infinity'::date);
--> infinity|-infinity
SELECT ('infinity'::timestamp)::time, ('infinity'::timestamptz)::time;
--> NULL|NULL
SELECT to_json('infinity'::timestamptz), to_jsonb('-infinity'::date), json_build_object('a', 'infinity'::timestamp);
--> "infinity"|"-infinity"|{"a" : "infinity"}
SELECT ('{"a":"infinity"}'::jsonb->>'a')::timestamptz;
--> infinity
SELECT ARRAY['infinity'::date, NULL, '-infinity'], '{infinity,-infinity}'::timestamp[];
--> {infinity,NULL,-infinity}|{infinity,-infinity}
SELECT ROW('infinity'::date, 'infinity'::timestamptz);
--> (infinity,infinity)
SELECT 'infinity'::timestamp(0), 'infinity'::timestamptz(3);
--> infinity|infinity
SELECT 'infinity'::timestamptz AT TIME ZONE 'Asia/Seoul', 'infinity'::timestamp AT TIME ZONE 'Asia/Seoul';
--> infinity|infinity
SELECT ('infinity'::timestamptz)::text, ('infinity'::date)::varchar(3);
--> infinity|inf
SELECT to_timestamp('Infinity'::float8), to_timestamp('-Infinity'::float8);
--> infinity|-infinity
SELECT to_timestamp('NaN'::float8);
--> ERROR 22008: timestamp cannot be NaN
SELECT 'infinity'::date - 'infinity'::date;
--> ERROR 22008: cannot subtract infinite dates
SELECT 'infinity'::timestamp - 'infinity'::timestamp;
--> ERROR 22008: cannot subtract infinite timestamps
SELECT '2024-01-01'::date - 'infinity'::date;
--> ERROR 22008: cannot subtract infinite dates
SELECT '2024-01-01'::date - 'infinity'::timestamp;
--> ERROR 22008: cannot subtract infinite timestamps
SELECT now() - 'infinity'::timestamptz;
--> ERROR 22008: cannot subtract infinite timestamps
SELECT ('infinity'::date, '1 day'::interval) OVERLAPS ('infinity'::date, '1 day'::interval);
--> t
SELECT ('2024-01-01'::date, 'infinity'::date) OVERLAPS ('2030-01-01'::date, '2031-01-01'::date);
--> t
SELECT make_date(2024,1,1) < 'infinity', greatest('2024-01-01'::date, 'infinity'), least('2024-01-01'::timestamptz, '-infinity');
--> t|infinity|-infinity
SELECT timezone('UTC', 'infinity'::timestamptz), date('infinity'::timestamp), timestamptz('infinity');
--> infinity|infinity|infinity
SELECT date_add('infinity'::timestamptz, '1 day'), date_subtract('-infinity'::timestamptz, '1 day');
--> infinity|-infinity
SELECT to_char('infinity'::timestamptz, 'TZ') IS NULL;
--> t
SELECT to_char('infinity'::date, '');
--> NULL
SELECT min(x), max(x) FROM (VALUES ('infinity'::timestamptz), ('-infinity'), ('2024-01-01')) v(x);
--> -infinity|infinity

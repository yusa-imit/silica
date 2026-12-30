SET datestyle = 'ISO, DMY';
CREATE TABLE dd (d date DEFAULT '1/8/1999', t timestamp DEFAULT '2/3/2024 10:00', z timestamptz DEFAULT '2/3/2024 10:00', CHECK (d < '1/9/2030'));
INSERT INTO dd DEFAULT VALUES RETURNING d, t;
--> 1999-08-01|2024-03-02 10:00:00
SET datestyle = 'ISO, MDY';
INSERT INTO dd DEFAULT VALUES RETURNING d, t;
--> 1999-08-01|2024-03-02 10:00:00
CREATE VIEW vd AS SELECT d FROM dd WHERE d = '8/1/1999';
SET datestyle = 'ISO, DMY';
SELECT * FROM vd;
--> 1999-08-01
--> 1999-08-01
SELECT '1/8/1999'::date, '1999-08-01'::date = '1/8/1999';
--> 1999-08-01|t
RESET datestyle;
SELECT '31/12/2024'::date;
--> ERROR 22008: date/time field value out of range: "31/12/2024"
SELECT '13/13/2024'::date;
--> ERROR 22008: date/time field value out of range: "13/13/2024"
SELECT '2024-02-30'::date;
--> ERROR 22008: date/time field value out of range: "2024-02-30"
SELECT '20240229'::date, 'today'::date = current_date, '10:30 PM'::time, 'Jan 8 04:05:06 1999 PST'::timestamptz AT TIME ZONE 'UTC';
--> 2024-02-29|t|22:30:00|1999-01-08 12:05:06
SELECT '2024-01-01 +16'::timestamptz;
--> ERROR 22009: time zone displacement out of range: "2024-01-01 +16"
SELECT '2024-01-01 Foo/Bar'::timestamptz;
--> ERROR 22023: time zone "foo/bar" not recognized
SELECT '2024-01-01 FOO'::timestamptz;
--> ERROR 22007: invalid input syntax for type timestamp with time zone: "2024-01-01 FOO"
SET timezone = 'Asia/Seoul';
CREATE TABLE dm (d date, t timestamp, z timestamptz, i interval, b bytea, a timestamp[], tm time);
INSERT INTO dm VALUES ('1999-01-08', '1999-01-08 04:05:06.789', '1999-01-08 04:05:06+09', '1 year 2 mons 3 days 04:05:06.7', '\x00415c7f80', '{1999-01-08 04:05:06,infinity}', '04:05'), ('0044-03-15 BC', '0044-03-15 12:00 BC', '0044-03-15 12:00 BC', '-1 year 5 days', 'abc', NULL, NULL), ('infinity', '-infinity', 'infinity', '0', '', '{}', NULL), ('12024-12-31', '12024-12-31 23:59:59', '1950-06-01 00:00', '-3 days -00:00:01', NULL, NULL, NULL);
SET datestyle = 'SQL';
SHOW datestyle;
--> SQL, MDY
SELECT * FROM dm;
--> 01/08/1999|01/08/1999 04:05:06.789|01/08/1999 04:05:06 KST|1 year 2 mons 3 days 04:05:06.7|\x00415c7f80|{"01/08/1999 04:05:06",infinity}|04:05:00
--> 03/15/0044 BC|03/15/0044 12:00:00 BC|03/15/0044 12:00:00 LMT BC|-1 years +5 days|\x616263|NULL|NULL
--> infinity|-infinity|infinity|00:00:00|\x|{}|NULL
--> 12/31/12024|12/31/12024 23:59:59|06/01/1950 00:00:00 KDT|-3 days -00:00:01|NULL|NULL|NULL
SET datestyle = 'dmy';
SHOW datestyle;
--> SQL, DMY
SELECT d, t, z, a, d::text, 'x' || t, row(d, t), array[d] FROM dm;
--> 08/01/1999|08/01/1999 04:05:06.789|08/01/1999 04:05:06 KST|{"08/01/1999 04:05:06",infinity}|08/01/1999|x08/01/1999 04:05:06.789|(08/01/1999,"08/01/1999 04:05:06.789")|{08/01/1999}
--> 15/03/0044 BC|15/03/0044 12:00:00 BC|15/03/0044 12:00:00 LMT BC|NULL|15/03/0044 BC|x15/03/0044 12:00:00 BC|("15/03/0044 BC","15/03/0044 12:00:00 BC")|{"15/03/0044 BC"}
--> infinity|-infinity|infinity|{}|infinity|x-infinity|(infinity,-infinity)|{infinity}
--> 31/12/12024|31/12/12024 23:59:59|01/06/1950 00:00:00 KDT|NULL|31/12/12024|x31/12/12024 23:59:59|(31/12/12024,"31/12/12024 23:59:59")|{31/12/12024}
SET datestyle = 'Postgres';
SHOW datestyle;
--> Postgres, DMY
SELECT d, t, z, a, d::text, 'x' || t, row(d, t), array[z] FROM dm;
--> 08-01-1999|Fri 08 Jan 04:05:06.789 1999|Fri 08 Jan 04:05:06 1999 KST|{"Fri 08 Jan 04:05:06 1999",infinity}|08-01-1999|xFri 08 Jan 04:05:06.789 1999|(08-01-1999,"Fri 08 Jan 04:05:06.789 1999")|{"Fri 08 Jan 04:05:06 1999 KST"}
--> 15-03-0044 BC|Fri 15 Mar 12:00:00 0044 BC|Fri 15 Mar 12:00:00 0044 LMT BC|NULL|15-03-0044 BC|xFri 15 Mar 12:00:00 0044 BC|("15-03-0044 BC","Fri 15 Mar 12:00:00 0044 BC")|{"Fri 15 Mar 12:00:00 0044 LMT BC"}
--> infinity|-infinity|infinity|{}|infinity|x-infinity|(infinity,-infinity)|{infinity}
--> 31-12-12024|Tue 31 Dec 23:59:59 12024|Thu 01 Jun 00:00:00 1950 KDT|NULL|31-12-12024|xTue 31 Dec 23:59:59 12024|(31-12-12024,"Tue 31 Dec 23:59:59 12024")|{"Thu 01 Jun 00:00:00 1950 KDT"}
SET datestyle = 'Postgres, MDY';
SELECT d, t, z FROM dm;
--> 01-08-1999|Fri Jan 08 04:05:06.789 1999|Fri Jan 08 04:05:06 1999 KST
--> 03-15-0044 BC|Fri Mar 15 12:00:00 0044 BC|Fri Mar 15 12:00:00 0044 LMT BC
--> infinity|-infinity|infinity
--> 12-31-12024|Tue Dec 31 23:59:59 12024|Thu Jun 01 00:00:00 1950 KDT
SET datestyle = 'German';
SHOW datestyle;
--> German, DMY
SELECT d, t, z FROM dm;
--> 08.01.1999|08.01.1999 04:05:06.789|08.01.1999 04:05:06 KST
--> 15.03.0044 BC|15.03.0044 12:00:00 BC|15.03.0044 12:00:00 LMT BC
--> infinity|-infinity|infinity
--> 31.12.12024|31.12.12024 23:59:59|01.06.1950 00:00:00 KDT
SET datestyle = 'ISO';
SHOW datestyle;
--> ISO, DMY
SET datestyle = 'iso, sql';
--> ERROR 22023: invalid value for parameter "DateStyle": "iso, sql"
SET datestyle = 'foo';
--> ERROR 22023: invalid value for parameter "DateStyle": "foo"
SET datestyle = default;
SHOW datestyle;
--> ISO, MDY
SET intervalstyle = 'iso_8601';
SELECT i, i::text, -i, to_json(i), array[i], interval '1 sec' - interval '1 month 1 day', interval '0' FROM dm;
--> P1Y2M3DT4H5M6.7S|P1Y2M3DT4H5M6.7S|P-1Y-2M-3DT-4H-5M-6.7S|"P1Y2M3DT4H5M6.7S"|{P1Y2M3DT4H5M6.7S}|P-1M-1DT1S|PT0S
--> P-1Y5D|P-1Y5D|P1Y-5D|"P-1Y5D"|{P-1Y5D}|P-1M-1DT1S|PT0S
--> PT0S|PT0S|PT0S|"PT0S"|{PT0S}|P-1M-1DT1S|PT0S
--> P-3DT-1S|P-3DT-1S|P3DT1S|"P-3DT-1S"|{P-3DT-1S}|P-1M-1DT1S|PT0S
SET intervalstyle = postgres_verbose;
SELECT i, i::text, -i, to_json(i), array[i], interval '1 sec' - interval '1 month 1 day', interval '0' FROM dm;
--> @ 1 year 2 mons 3 days 4 hours 5 mins 6.7 secs|@ 1 year 2 mons 3 days 4 hours 5 mins 6.7 secs|@ 1 year 2 mons 3 days 4 hours 5 mins 6.7 secs ago|"@ 1 year 2 mons 3 days 4 hours 5 mins 6.7 secs"|{"@ 1 year 2 mons 3 days 4 hours 5 mins 6.7 secs"}|@ 1 mon 1 day -1 sec ago|@ 0
--> @ 1 year -5 days ago|@ 1 year -5 days ago|@ 1 year -5 days|"@ 1 year -5 days ago"|{"@ 1 year -5 days ago"}|@ 1 mon 1 day -1 sec ago|@ 0
--> @ 0|@ 0|@ 0|"@ 0"|{"@ 0"}|@ 1 mon 1 day -1 sec ago|@ 0
--> @ 3 days 1 sec ago|@ 3 days 1 sec ago|@ 3 days 1 sec|"@ 3 days 1 sec ago"|{"@ 3 days 1 sec ago"}|@ 1 mon 1 day -1 sec ago|@ 0
SET intervalstyle = sql_standard;
SELECT i, i::text, -i, to_json(i), array[i], interval '1 sec' - interval '1 month 1 day', interval '0', interval '1 day', interval '5 sec', interval '-5.5 sec', interval '1 year' FROM dm;
--> +1-2 +3 +4:05:06.7|+1-2 +3 +4:05:06.7|-1-2 -3 -4:05:06.7|"+1-2 +3 +4:05:06.7"|{"+1-2 +3 +4:05:06.7"}|-0-1 -1 +0:00:01|0|1 0:00:00|0:00:05|-0:00:05.5|1-0
--> -1-0 +5 +0:00:00|-1-0 +5 +0:00:00|+1-0 -5 +0:00:00|"-1-0 +5 +0:00:00"|{"-1-0 +5 +0:00:00"}|-0-1 -1 +0:00:01|0|1 0:00:00|0:00:05|-0:00:05.5|1-0
--> 0|0|0|"0"|{0}|-0-1 -1 +0:00:01|0|1 0:00:00|0:00:05|-0:00:05.5|1-0
--> -3 0:00:01|-3 0:00:01|3 0:00:01|"-3 0:00:01"|{"-3 0:00:01"}|-0-1 -1 +0:00:01|0|1 0:00:00|0:00:05|-0:00:05.5|1-0
SET intervalstyle = 'nope';
--> ERROR 22023: invalid value for parameter "intervalstyle": "nope"
RESET intervalstyle;
SET bytea_output = 'escape';
SELECT b, b::text, array[b] FROM dm;
--> \000A\\\177\200|\000A\\\177\200|{"\\000A\\\\\\177\\200"}
--> abc|abc|{abc}
--> ||{""}
--> NULL|NULL|{NULL}
SET bytea_output = 'base64';
--> ERROR 22023: invalid value for parameter "bytea_output": "base64"
RESET bytea_output;
SET datestyle = 'SQL, DMY';
SELECT to_json(d), to_json(t), to_json(z), to_jsonb(a), row_to_json(dm) FROM dm;
--> "1999-01-08"|"1999-01-08T04:05:06.789"|"1999-01-08T04:05:06+09:00"|["1999-01-08T04:05:06", "infinity"]|{"d":"1999-01-08","t":"1999-01-08T04:05:06.789","z":"1999-01-08T04:05:06+09:00","i":"1 year 2 mons 3 days 04:05:06.7","b":"\\x00415c7f80","a":["1999-01-08T04:05:06","infinity"],"tm":"04:05:00"}
--> "0044-03-15 BC"|"0044-03-15T12:00:00 BC"|"0044-03-15T12:00:00+08:27:52 BC"|NULL|{"d":"0044-03-15 BC","t":"0044-03-15T12:00:00 BC","z":"0044-03-15T12:00:00+08:27:52 BC","i":"-1 years +5 days","b":"\\x616263","a":null,"tm":null}
--> "infinity"|"-infinity"|"infinity"|[]|{"d":"infinity","t":"-infinity","z":"infinity","i":"00:00:00","b":"\\x","a":[],"tm":null}
--> "12024-12-31"|"12024-12-31T23:59:59"|"1950-06-01T00:00:00+10:00"|NULL|{"d":"12024-12-31","t":"12024-12-31T23:59:59","z":"1950-06-01T00:00:00+10:00","i":"-3 days -00:00:01","b":null,"a":null,"tm":null}
SELECT jsonb_build_object('d', d, 't', t), json_agg(z) FROM dm GROUP BY d, t ORDER BY d LIMIT 2;
--> {"d": "0044-03-15 BC", "t": "0044-03-15T12:00:00 BC"}|["0044-03-15T12:00:00+08:27:52 BC"]
--> {"d": "1999-01-08", "t": "1999-01-08T04:05:06.789"}|["1999-01-08T04:05:06+09:00"]
SELECT daterange('2020-01-02', '2020-02-03'), tsrange('2020-01-02 10:00', NULL);
--> [02/01/2020,03/02/2020)|["02/01/2020 10:00:00",)
SELECT '02/03/2020'::date, '02/03/2020 KST'::timestamptz;
--> 02/03/2020|02/03/2020 00:00:00 KST
SELECT to_char(z, 'YYYY-MM-DD TZ'), date_trunc('day', t), age(t, '2000-01-01') FROM dm WHERE d > '1990-01-01' AND isfinite(d);
--> 1999-01-08 KST|08/01/1999 00:00:00|-11 mons -23 days -19:54:53.211
--> 1950-06-01 KDT|31/12/12024 00:00:00|10024 years 11 mons 30 days 23:59:59
SELECT d FROM dm WHERE d::text = '08/01/1999';
--> 08/01/1999
CREATE VIEW dmv AS SELECT * FROM dm WHERE d = '08/01/1999' AND t < '01/02/2000 10:00' AND z < '01/02/2000 10:00';
SET datestyle = 'ISO, MDY';
SELECT d FROM dmv;
--> 1999-01-08
SELECT d FROM dm WHERE d::text = '1999-01-08';
--> 1999-01-08
SET timezone = 'Asia/Dubai';
SET datestyle = 'Postgres, DMY';
SELECT z FROM dm;
--> Thu 07 Jan 23:05:06 1999 +04
--> Fri 15 Mar 07:13:20 0044 LMT BC
--> infinity
--> Wed 31 May 18:00:00 1950 +04
SELECT now()::text ~ '^[A-Z][a-z][a-z] [0-9][0-9] [A-Z][a-z][a-z] ', now()::text::timestamptz IS NOT NULL;
--> t|t
SET timezone = '+3';
SELECT z FROM dm;
--> Thu 07 Jan 22:05:06 1999 +03
--> Fri 15 Mar 06:32:08 0044 +03 BC
--> infinity
--> Wed 31 May 17:00:00 1950 +03
CREATE TABLE dm2 AS SELECT * FROM dm;
DO $$ DECLARE r record; BEGIN SELECT d, t INTO r FROM dm LIMIT 1; RAISE NOTICE '% % %', r, r.d, r.t; END $$;
--> NOTICE: (08-01-1999,"Fri 08 Jan 04:05:06.789 1999") 08-01-1999 Fri 08 Jan 04:05:06.789 1999
CREATE TABLE dmp (d date PRIMARY KEY);
INSERT INTO dmp VALUES ('2020-01-02');
INSERT INTO dmp VALUES ('2020-01-02');
--> ERROR 23505: duplicate key value violates unique constraint "dmp_pkey"
CREATE INDEX ON dm ((d::text));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON dm ((t::text));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON dm (('x' || d));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON dm ((d + 1));
CREATE INDEX ON dm ((tm::text));
CREATE TABLE tx (s text, d date, i interval, g text GENERATED ALWAYS AS (d::text) STORED);
--> ERROR 42P17: generation expression is not immutable
CREATE TABLE tx (s text, d date, i interval, n int);
CREATE INDEX ON tx ((s::date));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON tx ((s::interval));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON tx ((s::time));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON tx (d) WHERE d > '2020-01-01';
CREATE INDEX ON tx (d) WHERE s::timestamp > '2020-01-01';
--> ERROR 42P17: functions in index predicate must be marked IMMUTABLE
CREATE INDEX ON tx ((format('%s', d)));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON tx ((n::text));
CREATE INDEX ON tx ((extract(year from d)));
SET intervalstyle = sql_standard;
SELECT '-1 2:03:04'::interval, '-1 +2:03:04'::interval, '-1-2 3 4:05:06'::interval, '1 -2:03:04'::interval, '-3 days 4 hours'::interval, '-1 day'::interval;
--> -1 2:03:04|+0-0 -1 +2:03:04|-1-2 -3 -4:05:06|+0-0 +1 -2:03:04|-3 4:00:00|-1 0:00:00
CREATE TABLE ivd (i interval DEFAULT '-1 2:03:04', j interval DEFAULT '1 2:03:04', CHECK (i < interval '-1 1:00'));
RESET intervalstyle;
INSERT INTO ivd DEFAULT VALUES RETURNING *;
--> -1 days -02:03:04|1 day 02:03:04
INSERT INTO ivd VALUES ('0');
--> ERROR 23514: new row for relation "ivd" violates check constraint "ivd_i_check"

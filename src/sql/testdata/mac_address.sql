SELECT '08:00:2b:01:02:03'::macaddr, '08-00-2B-01-02-03'::macaddr, '08002b:010203'::macaddr, '08002b-010203'::macaddr, '0800.2b01.0203'::macaddr, '0800-2b01-0203'::macaddr, '08002b010203'::macaddr;
--> 08:00:2b:01:02:03|08:00:2b:01:02:03|08:00:2b:01:02:03|08:00:2b:01:02:03|08:00:2b:01:02:03|08:00:2b:01:02:03|08:00:2b:01:02:03
SELECT '08:00:2b:01:02:03'::macaddr8, '08:00:2b:01:02:03:04:05'::macaddr8, '08002b:0102030405'::macaddr8, '0800.2b01.0203.0405'::macaddr8, '08002b0102030405'::macaddr8, '08002b01:02030405'::macaddr8, '08 00 2b 01 02 03'::macaddr8;
--> ERROR 22P02: invalid input syntax for type macaddr8: "08 00 2b 01 02 03"
SELECT ' 08:00:2b:01:02:03 '::macaddr, '8:0:2b:1:2:3'::macaddr;
--> 08:00:2b:01:02:03|08:00:2b:01:02:03
SELECT '08:00:2b:01:02'::macaddr;
--> ERROR 22P02: invalid input syntax for type macaddr: "08:00:2b:01:02"
SELECT '08:00:2b:01:02:0g'::macaddr;
--> ERROR 22P02: invalid input syntax for type macaddr: "08:00:2b:01:02:0g"
SELECT '08:00:2b:01:02:100'::macaddr;
--> ERROR 22003: invalid octet value in "macaddr" value: "08:00:2b:01:02:100"
SELECT '08002b01020'::macaddr;
--> 08:00:2b:01:02:00
SELECT '08:00:2b:01:02:03x'::macaddr;
--> ERROR 22P02: invalid input syntax for type macaddr: "08:00:2b:01:02:03x"
SELECT '08:00:2b:01:02'::macaddr8;
--> ERROR 22P02: invalid input syntax for type macaddr8: "08:00:2b:01:02"
SELECT '08:00:2b:01:02:0g'::macaddr8;
--> ERROR 22P02: invalid input syntax for type macaddr8: "08:00:2b:01:02:0g"
SELECT '08:00:2b:01-02:03'::macaddr8;
--> ERROR 22P02: invalid input syntax for type macaddr8: "08:00:2b:01-02:03"
SELECT ''::macaddr;
--> ERROR 22P02: invalid input syntax for type macaddr: ""
SELECT 'not even close'::macaddr8;
--> ERROR 22P02: invalid input syntax for type macaddr8: "not even close"
SELECT trunc('12:34:56:78:90:ab'::macaddr), trunc('12:34:56:78:90:ab:cd:ef'::macaddr8), macaddr8_set7bit('00:34:56:ab:cd:ef'::macaddr8);
--> 12:34:56:00:00:00|12:34:56:00:00:00:00:00|02:34:56:ff:fe:ab:cd:ef
SELECT ~ '12:34:56:78:90:ab'::macaddr, '12:34:56:78:90:ab'::macaddr & 'ff:ff:ff:00:00:00', '12:34:56:78:90:ab'::macaddr | '00:00:00:ff:ff:ff';
--> ed:cb:a9:87:6f:54|12:34:56:00:00:00|12:34:56:ff:ff:ff
SELECT ~ '12:34:56:78:90:ab:cd:ef'::macaddr8, '12:34:56:78:90:ab:cd:ef'::macaddr8 & 'ff:ff:ff:00:00:00:00:00', '12:34:56:78:90:ab:cd:ef'::macaddr8 | '00:00:00:ff:ff:ff:00:00';
--> ed:cb:a9:87:6f:54:32:10|12:34:56:00:00:00:00:00|12:34:56:ff:ff:ff:cd:ef
SELECT '12:34:56:78:90:ab'::macaddr::macaddr8, '12:34:56:ff:fe:78:90:ab'::macaddr8::macaddr;
--> 12:34:56:ff:fe:78:90:ab|12:34:56:78:90:ab
SELECT '12:34:56:00:00:78:90:ab'::macaddr8::macaddr;
--> ERROR 22003: macaddr8 data out of range to convert to macaddr
SELECT '12:34:56:78:90:ab'::macaddr < '12:34:56:ff:90:ab'::macaddr, '12:34:56:78:90:ab'::macaddr >= '12:34:56:78:90:ab';
--> t|t
SELECT '12:34:56:78:90:ab'::macaddr::text || 'x', '12:34:56:78:90:ab'::macaddr::varchar;
--> 12:34:56:78:90:abx|12:34:56:78:90:ab
SELECT pg_typeof('12:34:56:78:90:ab'::macaddr), pg_typeof('12:34:56:78:90:ab'::macaddr8), pg_typeof(ARRAY['12:34:56:78:90:ab'::macaddr]);
--> macaddr|macaddr8|macaddr[]
CREATE TABLE nic (id int PRIMARY KEY, mac macaddr, m8 macaddr8, l macaddr[]);
INSERT INTO nic VALUES (1, '08:00:2b:01:02:03', '08:00:2b:01:02:03', '{08:00:2b:01:02:03,08:00:2b:01:02:04}'), (2, '08002b010202', NULL, '{}'), (3, NULL, '08002b0102030405', NULL), (4, 'ff:ff:ff:ff:ff:ff', NULL, NULL);
SELECT * FROM nic ORDER BY mac;
--> 2|08:00:2b:01:02:02|NULL|{}
--> 1|08:00:2b:01:02:03|08:00:2b:ff:fe:01:02:03|{08:00:2b:01:02:03,08:00:2b:01:02:04}
--> 4|ff:ff:ff:ff:ff:ff|NULL|NULL
--> 3|NULL|08:00:2b:01:02:03:04:05|NULL
SELECT * FROM nic ORDER BY mac DESC NULLS LAST;
--> 4|ff:ff:ff:ff:ff:ff|NULL|NULL
--> 1|08:00:2b:01:02:03|08:00:2b:ff:fe:01:02:03|{08:00:2b:01:02:03,08:00:2b:01:02:04}
--> 2|08:00:2b:01:02:02|NULL|{}
--> 3|NULL|08:00:2b:01:02:03:04:05|NULL
CREATE UNIQUE INDEX ON nic (mac);
CREATE INDEX nic_m8 ON nic USING hash (m8);
INSERT INTO nic (id, mac) VALUES (5, '0800.2b01.0203');
--> ERROR 23505: duplicate key value violates unique constraint "nic_mac_idx"
SELECT id FROM nic WHERE mac = '08:00:2b:01:02:03';
--> 1
SELECT id FROM nic WHERE mac > '08:00:2b:01:02:02' ORDER BY mac;
--> 1
--> 4
SELECT id FROM nic WHERE mac IN ('08:00:2b:01:02:03', 'ff:ff:ff:ff:ff:ff') ORDER BY id;
--> 1
--> 4
SELECT id FROM nic WHERE mac = ANY ('{08:00:2b:01:02:03}');
--> 1
SELECT id FROM nic WHERE '08:00:2b:01:02:04' = ANY (l);
--> 1
SELECT min(mac), max(mac), count(DISTINCT mac) FROM nic;
--> ERROR 42883: function min(macaddr) does not exist
SELECT max(mac) FROM nic WHERE id < 3;
--> ERROR 42883: function max(macaddr) does not exist
SELECT mac, count(*) FROM nic GROUP BY mac ORDER BY mac;
--> 08:00:2b:01:02:02|1
--> 08:00:2b:01:02:03|1
--> ff:ff:ff:ff:ff:ff|1
--> NULL|1
SELECT array_agg(mac ORDER BY mac) FROM nic;
--> {08:00:2b:01:02:02,08:00:2b:01:02:03,ff:ff:ff:ff:ff:ff,NULL}
SELECT to_json(mac), json_build_object('m', mac), to_jsonb(nic) FROM nic WHERE id = 1;
--> "08:00:2b:01:02:03"|{"m" : "08:00:2b:01:02:03"}|{"l": ["08:00:2b:01:02:03", "08:00:2b:01:02:04"], "id": 1, "m8": "08:00:2b:ff:fe:01:02:03", "mac": "08:00:2b:01:02:03"}
SELECT coalesce(mac, '00:00:00:00:00:00') FROM nic ORDER BY id;
--> 08:00:2b:01:02:03
--> 08:00:2b:01:02:02
--> 00:00:00:00:00:00
--> ff:ff:ff:ff:ff:ff
SELECT mac LIKE '08%' FROM nic;
--> ERROR 42883: operator does not exist: macaddr ~~ unknown
SELECT mac::text LIKE '08%' FROM nic ORDER BY id;
--> t
--> t
--> NULL
--> f
SELECT mac + 1 FROM nic;
--> ERROR 42883: operator does not exist: macaddr + integer
SELECT mac::int FROM nic;
--> ERROR 42846: cannot cast type macaddr to integer
SELECT 1::macaddr;
--> ERROR 42846: cannot cast type integer to macaddr
SELECT mac::inet FROM nic;
--> ERROR 42846: cannot cast type macaddr to inet
SELECT '12:34:56:78:90:ab'::text::macaddr, '12:34:56:78:90:ab'::varchar::macaddr8;
--> 12:34:56:78:90:ab|12:34:56:ff:fe:78:90:ab
INSERT INTO nic (id, mac) VALUES (9, 5);
--> ERROR 42804: column "mac" is of type macaddr but expression is of type integer
INSERT INTO nic (id, mac) VALUES (9, '12:34:56:ff:fe:78:90:ab'::macaddr8) RETURNING mac;
--> 12:34:56:78:90:ab
INSERT INTO nic (id, m8) VALUES (10, '12:34:56:78:90:ab'::macaddr) RETURNING m8;
--> 12:34:56:ff:fe:78:90:ab
SELECT macaddr '12:34:56:78:90:ab', macaddr8 '12:34:56:78:90:ab', CAST('12:34:56:78:90:ab' AS macaddr);
--> 12:34:56:78:90:ab|12:34:56:ff:fe:78:90:ab|12:34:56:78:90:ab
ALTER TABLE nic ALTER COLUMN mac TYPE macaddr8;
SELECT mac FROM nic ORDER BY id;
--> 08:00:2b:ff:fe:01:02:03
--> 08:00:2b:ff:fe:01:02:02
--> NULL
--> ff:ff:ff:ff:fe:ff:ff:ff
--> 12:34:56:ff:fe:78:90:ab
--> NULL
ALTER TABLE nic ALTER COLUMN mac TYPE text;
SELECT mac FROM nic ORDER BY id;
--> 08:00:2b:ff:fe:01:02:03
--> 08:00:2b:ff:fe:01:02:02
--> NULL
--> ff:ff:ff:ff:fe:ff:ff:ff
--> 12:34:56:ff:fe:78:90:ab
--> NULL
ALTER TABLE nic ALTER COLUMN mac TYPE macaddr USING mac::macaddr;
--> ERROR 22P02: invalid input syntax for type macaddr: "08:00:2b:ff:fe:01:02:03"
SELECT trunc(mac) = trunc('12:34:56:00:00:01'::macaddr) FROM nic WHERE id = 9;
--> ERROR 42883: function trunc(text) does not exist
SELECT typname, oid, typarray, typlen, typcategory FROM pg_type WHERE typname LIKE '%macaddr%' ORDER BY oid;
--> macaddr8|774|775|8|U
--> _macaddr8|775|0|-1|A
--> macaddr|829|1040|6|U
--> _macaddr|1040|0|-1|A
SELECT column_name, data_type, udt_name FROM information_schema.columns WHERE table_name = 'nic' ORDER BY ordinal_position;
--> id|integer|int4
--> mac|text|text
--> m8|macaddr8|macaddr8
--> l|ARRAY|_macaddr
CREATE DOMAIN vendor AS macaddr CHECK (trunc(VALUE) = '08:00:2b:00:00:00');
SELECT '08:00:2b:01:02:03'::vendor;
--> 08:00:2b:01:02:03
SELECT '18:00:2b:01:02:03'::vendor;
--> ERROR 23514: value for domain vendor violates check constraint "vendor_check"
CREATE FUNCTION f(macaddr) RETURNS macaddr LANGUAGE sql AS 'SELECT trunc($1)';
SELECT f('08:00:2b:01:02:03');
--> 08:00:2b:00:00:00
SELECT f('08:00:2b:01:02:0z');
--> ERROR 22P02: invalid input syntax for type macaddr: "08:00:2b:01:02:0z"
SELECT CASE WHEN true THEN '08:00:2b:01:02:03'::macaddr ELSE '08:00:2b:01:02:04' END;
--> 08:00:2b:01:02:03
SELECT '08:00:2b:01:02:03'::macaddr UNION SELECT '08002b010203' ORDER BY 1;
--> 08:00:2b:01:02:03
SELECT greatest('08:00:2b:01:02:03'::macaddr, '08:00:2b:01:02:04'), nullif('08:00:2b:01:02:03'::macaddr, '08-00-2b-01-02-03');
--> 08:00:2b:01:02:04|NULL
SELECT '08:00:2b:01:02:03'::macaddr BETWEEN '08:00:2b:01:02:02' AND '08:00:2b:01:02:04';
--> t
SELECT m FROM unnest(ARRAY['08:00:2b:01:02:03', '08002b010203']::macaddr[]) AS m;
--> 08:00:2b:01:02:03
--> 08:00:2b:01:02:03
SELECT '{"m": "08002b010203"}'::jsonb ->> 'm', (jsonb_populate_record(NULL::nic, '{"id": 1, "mac": "08002b010203"}')).mac;
--> 08002b010203|08002b010203
SELECT x.m FROM jsonb_to_record('{"m": "08002b010203"}') AS x (m macaddr);
--> 08:00:2b:01:02:03

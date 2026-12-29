SELECT '192.168.1.5'::inet, '192.168.1.5/24'::inet, '192.168.1.0/24'::cidr, '::1'::inet, '2001:db8::/32'::cidr;
--> 192.168.1.5|192.168.1.5/24|192.168.1.0/24|::1|2001:db8::/32
SELECT '10.0.0.1/32'::inet, '10.0.0.1'::cidr, '10'::cidr, '10.1'::cidr, '172.16'::cidr, '192.168'::cidr, '224'::cidr, '240'::cidr;
--> 10.0.0.1|10.0.0.1/32|10.0.0.0/8|10.1.0.0/16|172.16.0.0/16|192.168.0.0/24|224.0.0.0/4|240.0.0.0/32
SELECT '10.0.0.1/32'::inet::text, '10.0.0.1'::inet::text, '10.0.0.1'::inet || 'x', '::1'::inet::text;
--> 10.0.0.1/32|10.0.0.1/32|10.0.0.1/32x|::1/128
SELECT '::ffff:1.2.3.4'::inet, '::1.2.3.4'::inet, '1:2:3:4:5:6:7:8'::inet, '1::8'::inet, 'fe80::1/64'::inet, '::'::inet, '1:0:0:2:0:0:0:3'::inet, 'ABCD:EF01::'::inet;
--> ::ffff:1.2.3.4|::1.2.3.4|1:2:3:4:5:6:7:8|1::8|fe80::1/64|::|1:0:0:2::3|abcd:ef01::
SELECT '1:2:3:4:5:6:7::'::inet, '::2:3:4:5:6:7:8'::inet, '1:0:3:4:5:6:7:8'::inet, '0:0:3:4:0:0:7:8'::inet;
--> 1:2:3:4:5:6:7:0|0:2:3:4:5:6:7:8|1:0:3:4:5:6:7:8|::3:4:0:0:7:8
SELECT '10.0/16'::inet, '10/8'::inet, '10.1/8'::inet;
--> 10.0.0.0/16|10.0.0.0/8|10.1.0.0/8
SELECT '10/16'::cidr;
--> 10.0.0.0/16
SELECT '010.001.0.1'::inet;
--> 10.1.0.1
SELECT '10.0.0.1/08'::inet;
--> 10.0.0.1/8
SELECT abbrev('10.1.0.0/16'::inet), abbrev('10.1.0.0/16'::cidr), abbrev('10.1.0.0/32'::cidr), abbrev('10.0.0.1'::inet), abbrev('10.0.0.1/24'::inet);
--> 10.1.0.0/16|10.1/16|10.1.0.0/32|10.0.0.1|10.0.0.1/24
SELECT abbrev('2001:db8::/32'::cidr), abbrev('2001:db8:1::/48'::cidr), abbrev('::/0'::cidr), abbrev('0.0.0.0/0'::cidr), abbrev('::1'::inet), abbrev('fe80::/10'::cidr), abbrev('10.1.128.0/17'::cidr);
--> 2001:db8/32|2001:db8:1/48|::/0|0/0|::1|fe80::/10|10.1.128/17
SELECT abbrev('1:2:3:4:5:6:7:8'::cidr), abbrev('1:2:3:4::/64'::cidr), abbrev('::ffff:1.2.3.4'::cidr), abbrev('::ffff:1.2.0.0/112'::cidr), abbrev('::1.2.3.4'::cidr);
--> 1:2:3:4:5:6:7:8/128|1:2:3:4/64|::ffff:1.2.3.4/128|::ffff:1.2/112|::1.2.3.4/128
SELECT broadcast('192.168.1.5/24'::inet), broadcast('::1/64'::inet), family('::1'::inet), family('1.2.3.4'::inet), host('192.168.1.5/24'::inet), hostmask('192.168.23.20/30'::inet), hostmask('::1/64'::inet);
--> 192.168.1.255/24|::ffff:ffff:ffff:ffff/64|6|4|192.168.1.5|0.0.0.3|::ffff:ffff:ffff:ffff
SELECT inet_merge('192.168.1.5/24'::inet, '192.168.2.5/24'::inet), inet_merge('::1'::inet, '::2'::inet), inet_same_family('192.168.1.5/24'::inet, '::1'::inet);
--> 192.168.0.0/22|::/126|f
SELECT masklen('192.168.1.5/24'::inet), netmask('192.168.1.5/24'::inet), netmask('::1/65'::inet), network('192.168.1.5/24'::inet), set_masklen('192.168.1.5/24'::inet, 16), set_masklen('192.168.1.0/24'::cidr, 16), set_masklen('192.168.1.0/24'::inet, -1);
--> 24|255.255.255.0|ffff:ffff:ffff:ffff:8000::|192.168.1.0/24|192.168.1.5/16|192.168.0.0/16|192.168.1.0
SELECT '192.168.1.5'::inet << '192.168.1.0/24'::inet, inet '192.168.1/24' <<= inet '192.168.1/24', inet '192.168.1/24' >> inet '192.168.1.5', inet '192.168.1/24' >>= inet '192.168.1/24', inet '192.168.1/24' && inet '192.168.1.80/28', inet '192.168.1/24' << inet '192.168.1/24';
--> t|t|t|t|t|f
SELECT ~ inet '192.168.1.6', inet '192.168.1.6' & inet '0.0.0.255', inet '192.168.1.6' | inet '0.0.0.255', inet '192.168.1.6' + 25, 25 + inet '192.168.1.6', inet '192.168.1.43' - 36, inet '192.168.1.43' - inet '192.168.1.19', inet '::2' - inet '::1';
--> 63.87.254.249|0.0.0.6|192.168.1.255|192.168.1.31|192.168.1.31|192.168.1.7|24|1
SELECT cidr '10.0.0.0/8' + 1, cidr '10.0.0.0/8' - 1, cidr '10.0.0.0/8' & '255.0.0.0', ~ cidr '10.0.0.0/8';
--> 10.0.0.1/8|9.255.255.255/8|10.0.0.0|245.255.255.255/8
SELECT '10.0.0.1'::inet << '10.0.0.0/8', '10.0.0.1'::inet - '10.0.0.0', '10.0.0.1'::inet && '10.0.0.0/8', '10.0.0.0/8' >> '10.0.0.1'::inet;
--> t|1|t|t
SELECT '10.0.0.1'::inet = '10.0.0.1/32', '10.0.0.1'::inet < '10.0.0.2', '10.0.0.0/8'::cidr = '10.0.0.0/8'::inet, '10.0.0.1/8'::inet > '10.0.0.1/16'::inet, '::1'::inet > '255.255.255.255'::inet;
--> t|t|t|f|t
SELECT 1 + inet '10.0.0.1' << inet '10.0.0.0/24';
--> t
SELECT pg_typeof(inet '10.0.0.1' + 1), pg_typeof(~ cidr '10.0.0.0/8'), pg_typeof(inet '10.0.0.1' - inet '10.0.0.0'), pg_typeof(network(inet '10.0.0.1')), pg_typeof(set_masklen(cidr '10.0.0.0/8', 4)), pg_typeof(inet '1.1.1.1' << inet '1.1.1.1'), pg_typeof(masklen('1.1.1.1')), pg_typeof(family('::1'));
--> inet|inet|bigint|cidr|cidr|boolean|integer|integer
SELECT inet '10.0.0.1' + inet '10.0.0.1';
--> ERROR 42883: operator does not exist: inet + inet
SELECT '10.0.0.5/8'::inet::cidr, '10.0.0.0/8'::cidr::inet, text('10.0.0.1'::inet), text('10.0.0.1/8'::inet);
--> 10.0.0.0/8|10.0.0.0/8|10.0.0.1/32|10.0.0.1/8
SELECT max(a), min(a) FROM (VALUES ('10.0.0.1'::inet), ('9.0.0.1'), ('10.0.0.1/8')) t(a);
--> 10.0.0.1|9.0.0.1
SELECT a, count(*) FROM (VALUES ('10.0.0.1'::inet), ('9.0.0.1'), ('10.0.0.1'), ('::1')) t(a) GROUP BY a ORDER BY a;
--> 9.0.0.1|1
--> 10.0.0.1|2
--> ::1|1
SELECT array['10.0.0.1'::inet, '::1'], '{10.0.0.1,::1/64}'::inet[], array['10.0.0.0/8'::cidr];
--> {10.0.0.1,::1}|{10.0.0.1,::1/64}|{10.0.0.0/8}
SELECT to_json('10.0.0.1/8'::inet), to_jsonb('10.0.0.1'::inet), json_build_object('a', '10.0.0.0/8'::cidr);
--> "10.0.0.1/8"|"10.0.0.1"|{"a" : "10.0.0.0/8"}
SELECT format('%s', '10.0.0.1'::inet), concat('10.0.0.1'::inet, '10.0.0.0/8'::cidr);
--> 10.0.0.1|10.0.0.110.0.0.0/8
SELECT abbrev(a::cidr) FROM (VALUES ('1:0:3:4:5:6:7:8'), ('1:2::/33'), ('::/1'), ('8000::/1'), ('::/128'), ('::1/128'), ('::1.2.0.0/112'), ('::1.2.3.0/120'), ('::ffff:0:0/96'), ('::1:0:0/96'), ('1:0:0:4::/64'), ('::5/128'), ('0:1::/32'), ('0:0:1::/48'),('::1.2.3.128/121'),('::ffff:1.2.3.0/120'),('::ffff:1.2.3.128/121')) t(a);
--> 1::3:4:5:6:7:8/128
--> 1:2::/33
--> ::/1
--> 8000::/1
--> ::/128
--> ::1/128
--> ::1.2/112
--> ::1.2.3/120
--> ::ffff/96
--> ::1/96
--> 1::4/64
--> ::5/128
--> ::1/32
--> ::1/48
--> ::1.2.3.128/121
--> ::ffff:1.2.3/120
--> ::ffff:1.2.3.128/121
SELECT a::inet FROM (VALUES ('1:0:3:4:5:6:7:8'), ('1:0:0:2:0:3::'), ('1:2::/33'), ('::/1'), ('8000::/1'), ('::/128'), ('::1/128'), ('::1.2.0.0/112'), ('::1.2.3.0/120'), ('::ffff:0:0/96'), ('::1:0:0/96'), ('1:0:0:4::/64'), ('::5/128'), ('0:1::/32'), ('0:0:1::/48'), ('::0:2'), ('::ffff:0:1')) t(a);
--> 1:0:3:4:5:6:7:8
--> 1::2:0:3:0:0
--> 1:2::/33
--> ::/1
--> 8000::/1
--> ::
--> ::1
--> ::1.2.0.0/112
--> ::1.2.3.0/120
--> ::ffff:0.0.0.0/96
--> ::1:0:0/96
--> 1:0:0:4::/64
--> ::5
--> 0:1::/32
--> 0:0:1::/48
--> ::2
--> ::ffff:0.0.0.1
SELECT 'x' || '10.0.0.1'::inet, '10.0.0.0/8'::cidr || 'x';
--> x10.0.0.1/32|10.0.0.0/8x
CREATE TABLE hosts (id INT PRIMARY KEY, ip INET NOT NULL UNIQUE, net CIDR, ips INET[], d INET DEFAULT '127.0.0.1');
INSERT INTO hosts VALUES (1, '10.0.0.1', '10.0.0.0/8', '{::1,10.0.0.2}'), (2, '10.0.0.1/8', NULL, NULL), (3, '::1', '::/0', ARRAY['1.1.1.1'::inet]), (4, '9.255.255.255', '9/8', '{}');
SELECT * FROM hosts ORDER BY ip;
--> 4|9.255.255.255|9.0.0.0/8|{}|127.0.0.1
--> 2|10.0.0.1/8|NULL|NULL|127.0.0.1
--> 1|10.0.0.1|10.0.0.0/8|{::1,10.0.0.2}|127.0.0.1
--> 3|::1|::/0|{1.1.1.1}|127.0.0.1
INSERT INTO hosts (id, ip) VALUES (5, '10.0.0.1');
--> ERROR 23505: duplicate key value violates unique constraint "hosts_ip_key"
INSERT INTO hosts (id, ip) VALUES (5, '10.0.0.1/32');
--> ERROR 23505: duplicate key value violates unique constraint "hosts_ip_key"
SELECT id FROM hosts WHERE ip = '10.0.0.1';
--> 1
SELECT id FROM hosts WHERE ip << '10.0.0.0/8' ORDER BY id;
--> 1
SELECT id FROM hosts WHERE ip <<= '10.0.0.0/8' ORDER BY id;
--> 1
--> 2
SELECT id FROM hosts WHERE net >> '10.4.3.2' ORDER BY id;
--> 1
SELECT id FROM hosts WHERE net >>= ip ORDER BY id;
--> 1
--> 3
--> 4
SELECT id FROM hosts WHERE ip BETWEEN '9.0.0.0' AND '10.0.0.1' ORDER BY id;
--> 1
--> 2
--> 4
SELECT id FROM hosts WHERE ip IN ('10.0.0.1', '::1') ORDER BY id;
--> 1
--> 3
SELECT id FROM hosts WHERE '::1' = ANY (ips);
--> 1
SELECT id FROM hosts WHERE ips && ARRAY['::1'::inet];
--> 1
SELECT ip + id FROM hosts ORDER BY id;
--> 10.0.0.2
--> 10.0.0.3/8
--> ::4
--> 10.0.0.3
UPDATE hosts SET ip = ip + 1 WHERE id = 1 RETURNING ip;
--> 10.0.0.2
UPDATE hosts SET net = ip WHERE id = 2 RETURNING net;
--> 10.0.0.0/8
UPDATE hosts SET ip = net WHERE id = 1 RETURNING ip;
--> 10.0.0.0/8
SELECT ip::text, net::text FROM hosts ORDER BY id;
--> 10.0.0.0/8|10.0.0.0/8
--> 10.0.0.1/8|10.0.0.0/8
--> ::1/128|::/0
--> 9.255.255.255/32|9.0.0.0/8
SELECT count(DISTINCT ip) FROM hosts;
--> 4
SELECT host(ip)::text, text(ip) FROM hosts ORDER BY id;
--> 10.0.0.0|10.0.0.0/8
--> 10.0.0.1|10.0.0.1/8
--> ::1|::1/128
--> 9.255.255.255|9.255.255.255/32
SELECT table_name, column_name, data_type, udt_name FROM information_schema.columns WHERE table_name = 'hosts' ORDER BY ordinal_position;
--> hosts|id|integer|int4
--> hosts|ip|inet|inet
--> hosts|net|cidr|cidr
--> hosts|ips|ARRAY|_inet
--> hosts|d|inet|inet
SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'hosts'::regclass AND attnum > 0 ORDER BY attnum;
--> integer
--> inet
--> cidr
--> inet[]
--> inet
CREATE INDEX ON hosts (net);
SELECT COALESCE(net, ip) FROM hosts ORDER BY id;
--> 10.0.0.0/8
--> 10.0.0.0/8
--> ::/0
--> 9.0.0.0/8
SELECT CASE WHEN id = 1 THEN net ELSE ip END FROM hosts ORDER BY id;
--> 10.0.0.0/8
--> 10.0.0.1/8
--> ::1
--> 9.255.255.255
SELECT ip FROM hosts UNION SELECT net FROM hosts ORDER BY 1;
--> 9.0.0.0/8
--> 9.255.255.255
--> 10.0.0.0/8
--> 10.0.0.1/8
--> ::/0
--> ::1
SELECT ip::text LIKE '10%' FROM hosts ORDER BY id;
--> t
--> t
--> f
--> f
SELECT greatest(ip, net) FROM hosts ORDER BY id;
--> 10.0.0.0/8
--> 10.0.0.1/8
--> ::1
--> 9.255.255.255
SELECT array_agg(ip ORDER BY ip), string_agg(ip::text, ',' ORDER BY id), json_agg(ip ORDER BY id) FROM hosts;
--> {9.255.255.255,10.0.0.0/8,10.0.0.1/8,::1}|10.0.0.0/8,10.0.0.1/8,::1/128,9.255.255.255/32|["10.0.0.0/8", "10.0.0.1/8", "::1", "9.255.255.255"]
SELECT NULL::inet, NULL::inet << '10.0.0.0/8', host(NULL);
--> NULL|NULL|NULL
SELECT a.id, b.id FROM hosts a JOIN hosts b ON a.ip << b.net ORDER BY 1, 2;
--> 3|3
--> 4|4
SELECT set_masklen(ip, 16) FROM hosts WHERE family(ip) = 4 ORDER BY id;
--> 10.0.0.0/16
--> 10.0.0.1/16
--> 9.255.255.255/16
SELECT DISTINCT network(set_masklen(ip, 8)) n FROM hosts ORDER BY n;
--> 9.0.0.0/8
--> 10.0.0.0/8
--> ::/8
SELECT typname, typcategory, typlen, typarray FROM pg_type WHERE oid IN (869, 650);
--> cidr|I|-1|651
--> inet|I|-1|1041
SELECT inet '10.0.0.1' <> ALL (ARRAY['10.0.0.2', '::1']::inet[]);
--> t
WITH RECURSIVE t(a) AS (SELECT inet '10.0.0.253' UNION ALL SELECT a + 1 FROM t WHERE a < '10.0.1.2') SELECT a FROM t;
--> 10.0.0.253
--> 10.0.0.254
--> 10.0.0.255
--> 10.0.1.0
--> 10.0.1.1
--> 10.0.1.2
CREATE TABLE logs AS SELECT ('10.' || i % 4 || '.' || i % 7 || '.' || i % 256)::inet AS ip, i FROM generate_series(1, 1000) i;
CREATE INDEX logs_ip ON logs (ip);
SELECT count(*) FROM logs WHERE ip = '10.1.1.1';
--> 1
SELECT count(*) FROM logs WHERE ip > '10.2.0.0' AND ip < '10.3.0.0';
--> 250
SELECT count(*) FROM logs WHERE ip << '10.2.0.0/16';
--> 250
SELECT set_masklen(ip, 16)::cidr, count(*) FROM logs GROUP BY 1 ORDER BY 1;
--> 10.0.0.0/16|250
--> 10.1.0.0/16|250
--> 10.2.0.0/16|250
--> 10.3.0.0/16|250
SELECT network(set_masklen(ip, 16)), count(*) FROM logs GROUP BY 1 ORDER BY 1;
--> 10.0.0.0/16|250
--> 10.1.0.0/16|250
--> 10.2.0.0/16|250
--> 10.3.0.0/16|250
SELECT ip FROM logs ORDER BY ip DESC LIMIT 3;
--> 10.3.6.251
--> 10.3.6.247
--> 10.3.6.243
CREATE FUNCTION f(a inet) RETURNS boolean LANGUAGE sql AS $$ SELECT a << '10.0.0.0/8' $$;
SELECT f('10.1.1.1'), f('11.1.1.1');
--> t|f
CREATE FUNCTION g(a inet) RETURNS inet LANGUAGE plpgsql AS $$ DECLARE b inet := a; BEGIN RETURN b + 1; END $$;
SELECT g('10.1.1.1');
--> 10.1.1.2
CREATE TABLE c (ip inet CHECK (family(ip) = 4), PRIMARY KEY (ip));
INSERT INTO c VALUES ('::1');
--> ERROR 23514: new row for relation "c" violates check constraint "c_ip_check"
INSERT INTO c VALUES ('10.0.0.1') ON CONFLICT DO NOTHING;
INSERT INTO c VALUES ('10.0.0.1') ON CONFLICT (ip) DO UPDATE SET ip = c.ip + 1 RETURNING ip;
--> 10.0.0.2
CREATE VIEW v AS SELECT ip, host(ip) h, ip << '10.0.0.0/8' AS inside, ~ip AS n FROM c;
SELECT * FROM v;
--> 10.0.0.2|10.0.0.2|t|245.255.255.253
SELECT * FROM c;
--> 10.0.0.2

SELECT '0/16B3748'::pg_lsn, '16/B374D848'::pg_lsn - '0/0'::pg_lsn, '16/B374D848'::pg_lsn - '0/1';
--> 0/16B3748|97500059720|97500059719
SELECT '0/16B3748'::pg_lsn + 16, 16::numeric + '0/1'::pg_lsn, '0/FF'::pg_lsn - 16;
--> 0/16B3758|0/11|0/EF
SELECT '0/1'::pg_lsn < '0/2'::pg_lsn, greatest('0/1'::pg_lsn, '0/2'::pg_lsn), '0/a'::pg_lsn = '0/A', '0/1'::pg_lsn IN ('0/1', '0/2');
--> t|0/2|t|t
SELECT '0/x'::pg_lsn;
--> ERROR 22P02: invalid input syntax for type pg_lsn: "0/x"
SELECT 'G/0'::pg_lsn;
--> ERROR 22P02: invalid input syntax for type pg_lsn: "G/0"
SELECT '/0'::pg_lsn;
--> ERROR 22P02: invalid input syntax for type pg_lsn: "/0"
SELECT '123456789/0'::pg_lsn;
--> ERROR 22P02: invalid input syntax for type pg_lsn: "123456789/0"
SELECT '0/1 '::pg_lsn;
--> ERROR 22P02: invalid input syntax for type pg_lsn: "0/1 "
SELECT '-0/1'::pg_lsn;
--> ERROR 22P02: invalid input syntax for type pg_lsn: "-0/1"
SELECT '0/1'::pg_lsn - 5;
--> ERROR 22023: pg_lsn out of range
SELECT 'FFFFFFFF/FFFFFFFF'::pg_lsn + 1;
--> ERROR 22023: pg_lsn out of range
SELECT 'FFFFFFFF/FFFFFFFF'::pg_lsn, 'FFFFFFFF/FFFFFFFF'::pg_lsn - '0/0';
--> FFFFFFFF/FFFFFFFF|18446744073709551615
SELECT '0/1'::pg_lsn + 'NaN'::numeric;
--> ERROR 0A000: cannot add NaN to pg_lsn
SELECT '0/1'::pg_lsn - 'NaN'::numeric;
--> ERROR 0A000: cannot subtract NaN from pg_lsn
SELECT '0/1'::pg_lsn + 'Infinity'::numeric;
--> ERROR 0A000: cannot convert infinity to pg_lsn
SELECT '0/10'::pg_lsn + 2.5;
--> 0/13
SELECT pg_wal_lsn_diff('0/10', '0/1'), pg_wal_lsn_diff('0/1', '0/10'), pg_wal_lsn_diff(NULL, '0/10');
--> 15|-15|NULL
SELECT pg_size_pretty(pg_wal_lsn_diff('0/1000000', '0/1'));
--> 16 MB
SELECT max(x), min(x), count(DISTINCT x) FROM (VALUES ('0/1'::pg_lsn), ('0/3'::pg_lsn), ('0/1')) v(x);
--> 0/3|0/1|2
SELECT sum(x) FROM (VALUES ('0/1'::pg_lsn)) v(x);
--> ERROR 42883: function sum(pg_lsn) does not exist
SELECT pg_typeof(pg_current_wal_lsn()), pg_typeof(pg_current_wal_insert_lsn()), pg_typeof(pg_current_wal_flush_lsn());
--> pg_lsn|pg_lsn|pg_lsn
SELECT pg_is_wal_replay_paused();
--> ERROR 55000: recovery is not in progress
SELECT pg_walfile_name('0/16B3748'), pg_walfile_name('5/0'), pg_walfile_name('5/1'), pg_walfile_name(NULL);
--> 000000010000000000000001|0000000100000004000000FF|000000010000000500000000|NULL
SELECT '0/1'::text::pg_lsn;
--> 0/1
SELECT 5::pg_lsn;
--> ERROR 42846: cannot cast type integer to pg_lsn
SELECT 5::numeric::pg_lsn;
--> ERROR 42846: cannot cast type numeric to pg_lsn
SELECT '0/1'::pg_lsn::numeric;
--> ERROR 42846: cannot cast type pg_lsn to numeric
SELECT '0/1'::pg_lsn::text || 'x', '0/1'::pg_lsn || 'x';
--> 0/1x|0/1x
SELECT '0/1'::pg_lsn * 2;
--> ERROR 42883: operator does not exist: pg_lsn * integer
SELECT '0/1'::pg_lsn + '0/1'::pg_lsn;
--> ERROR 42883: operator does not exist: pg_lsn + pg_lsn
SELECT '0/1'::pg_lsn + 2.5::float8;
--> ERROR 42883: operator does not exist: pg_lsn + double precision
SELECT 5 - '0/1'::pg_lsn;
--> ERROR 42883: operator does not exist: integer - pg_lsn
SELECT to_json('0/1'::pg_lsn), ARRAY['0/1'::pg_lsn], '{0/2,1/0}'::pg_lsn[];
--> "0/1"|{0/1}|{0/2,1/0}
SELECT x FROM (VALUES ('1/1'::pg_lsn), ('0/FFFFFFFF'), (NULL), ('0/2')) v(x) ORDER BY x DESC;
--> NULL
--> 1/1
--> 0/FFFFFFFF
--> 0/2
CREATE TABLE p (id int PRIMARY KEY, at pg_lsn NOT NULL DEFAULT '0/0');
INSERT INTO p VALUES (1, '0/5'), (2, '1/0'), (3, DEFAULT);
CREATE INDEX p_at ON p (at);
CREATE UNIQUE INDEX p_u ON p USING btree (at pg_lsn_ops);
INSERT INTO p VALUES (4, '0/05');
--> ERROR 23505: duplicate key value violates unique constraint "p_u"
SELECT id FROM p WHERE at >= '0/5' ORDER BY at;
--> 1
--> 2
UPDATE p SET at = at + 1 RETURNING at;
--> 0/6
--> 1/1
--> 0/1
SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'p'::regclass AND attname = 'at';
--> pg_lsn
SELECT count(*) FROM pg_replication_slots;
--> 0
SELECT count(*) FROM pg_stat_wal_receiver;
--> 0
SELECT count(*) FROM pg_stat_wal;
--> 1
SELECT count(*) FROM pg_stat_subscription;
--> 0
SELECT mxid_age('5') >= 0;
--> t
SELECT pg_current_wal_lsn() > '0/0', pg_current_wal_lsn() - '0/0' > 0;
--> t|t
SELECT oid, typname, typlen, typcategory, typtype, typarray FROM pg_type WHERE typname IN ('pg_lsn', '_pg_lsn') ORDER BY 1;
--> 3220|pg_lsn|8|U|b|3221
--> 3221|_pg_lsn|-1|A|b|0
SELECT opcname, amname FROM pg_opclass c JOIN pg_am a ON a.oid = opcmethod WHERE opcintype = 'pg_lsn'::regtype ORDER BY 1, 2;
--> pg_lsn_bloom_ops|brin
--> pg_lsn_minmax_multi_ops|brin
--> pg_lsn_minmax_ops|brin
--> pg_lsn_ops|btree
--> pg_lsn_ops|hash
SELECT avg('0/1'::pg_lsn);
--> ERROR 42883: function avg(pg_lsn) does not exist
SELECT pg_typeof(age(datfrozenxid)), pg_typeof(mxid_age(datminmxid)) FROM pg_database WHERE datname = current_database();
--> integer|integer
SELECT age(5);
--> ERROR 42883: function age(integer) does not exist
SELECT count(*) FROM pg_hba_file_rules WHERE error IS NOT NULL;
--> 0
SELECT '0/1A'::pg_lsn::int;
--> ERROR 42846: cannot cast type pg_lsn to integer

-- What the time zone of a session does to the texts that the catalog keeps.
SET timezone = 'Asia/Seoul';
CREATE TABLE e (id int PRIMARY KEY, at TIMESTAMPTZ, ts TIMESTAMP, d date);
INSERT INTO e VALUES
  (1, '2024-01-01 00:00', '2024-01-01', '2024-01-01'),
  (2, '2023-12-31 23:59:59', '2023-12-31 23:59:59', '2023-12-31'),
  (3, '2024-01-01 08:00', '2024-01-01 08:00', '2024-01-01');
CREATE INDEX ON e (at) WHERE at >= '2024-01-01';
CREATE INDEX ON e (id) WHERE at >= TIMESTAMPTZ '2024-01-01';
CREATE VIEW v AS SELECT id, at FROM e WHERE at >= '2024-01-01';
CREATE VIEW v2 (a, b) AS SELECT id, at >= '2024-01-01 08:00'::timestamptz AS x FROM e;
CREATE TABLE c (id int,
  at TIMESTAMPTZ DEFAULT '2024-05-05 12:00' CHECK (at < '2030-01-01'),
  b TIMESTAMPTZ GENERATED ALWAYS AS (coalesce(at, '2024-01-01')) STORED);
INSERT INTO c (id) VALUES (1);
INSERT INTO c VALUES (2, NULL);
CREATE DOMAIN dz AS TIMESTAMPTZ DEFAULT '2024-05-05 12:00' CHECK (value > '2020-01-01');
CREATE TABLE cd (id int, z dz, w dz DEFAULT '2021-01-01');
INSERT INTO cd VALUES (1);
CREATE TABLE p (id int, at TIMESTAMPTZ);
INSERT INTO p VALUES (1, '2024-01-01 00:00'), (2, '2023-12-31 23:00');
SELECT * FROM e WHERE at >= '2024-01-01' ORDER BY id;
--> 1|2024-01-01 00:00:00+09|2024-01-01 00:00:00|2024-01-01
--> 3|2024-01-01 08:00:00+09|2024-01-01 08:00:00|2024-01-01
SELECT * FROM v ORDER BY id;
--> 1|2024-01-01 00:00:00+09
--> 3|2024-01-01 08:00:00+09
SELECT * FROM v2 ORDER BY a;
--> 1|f
--> 2|f
--> 3|t
SET timezone = 'UTC';
SELECT id, at FROM e WHERE at >= '2024-01-01' ORDER BY id;
SELECT id, at FROM e WHERE at >= '2023-12-31 15:00' ORDER BY id;
--> 1|2023-12-31 15:00:00+00
--> 3|2023-12-31 23:00:00+00
SELECT * FROM v ORDER BY id;
--> 1|2023-12-31 15:00:00+00
--> 3|2023-12-31 23:00:00+00
SELECT * FROM v2 ORDER BY a;
--> 1|f
--> 2|f
--> 3|t
INSERT INTO c (id) VALUES (3);
INSERT INTO c VALUES (4, NULL);
SELECT * FROM c ORDER BY id;
--> 1|2024-05-05 03:00:00+00|2024-05-05 03:00:00+00
--> 2|NULL|2023-12-31 15:00:00+00
--> 3|2024-05-05 03:00:00+00|2024-05-05 03:00:00+00
--> 4|NULL|2023-12-31 15:00:00+00
INSERT INTO c VALUES (5, '2029-12-31 14:59:59');
INSERT INTO c VALUES (5, '2029-12-31 15:00');
--> ERROR 23514: new row for relation "c" violates check constraint "c_at_check"
INSERT INTO cd VALUES (2);
SELECT * FROM cd ORDER BY id;
--> 1|2024-05-05 03:00:00+00|2020-12-31 15:00:00+00
--> 2|2024-05-05 03:00:00+00|2020-12-31 15:00:00+00
SELECT '2019-12-31 15:00:01'::dz;
--> 2019-12-31 15:00:01+00
CREATE INDEX ON e ((at::date));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((date_trunc('day', at)));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((date_trunc('day', at, 'UTC')));
CREATE INDEX ON e ((date_trunc('day', at AT TIME ZONE 'UTC')));
CREATE INDEX ON e (((at AT TIME ZONE 'Asia/Seoul')::date));
CREATE INDEX ON e ((at::text));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((to_char(at, 'YYYY')));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((extract(epoch FROM at)));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((extract(day FROM at)));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((at + INTERVAL '1 day'));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((at + INTERVAL '1 hour'));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((at - at));
CREATE INDEX ON e ((at - '2024-01-01'));
CREATE INDEX ON e ((at - ts));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((at > ts));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((coalesce(at, '2024-01-01')));
CREATE INDEX ON e ((coalesce(at, d)));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((greatest(at, '2024-01-01')));
CREATE INDEX ON e ((ts::timestamptz));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((d::timestamptz));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((ts::date));
CREATE INDEX ON e ((ts + INTERVAL '1 day'));
CREATE INDEX ON e ((date_bin('1 hour', at, '2024-01-01')));
CREATE INDEX ON e ((date_part('year', ts)));
CREATE INDEX ON e ((isfinite(at)));
CREATE INDEX ON e ((to_timestamp(id)));
CREATE INDEX ON e ((to_timestamp(ts::text, 'YYYY')));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((id::text || at));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((CASE WHEN id = 1 THEN at END));
CREATE INDEX ON e ((CASE WHEN id = 1 THEN at ELSE ts END));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON e ((nullif(at, '2024-01-01')));
CREATE INDEX ON e (id) WHERE at IN ('2024-01-01', '2024-01-02');
CREATE INDEX ON e (id) WHERE at BETWEEN '2024-01-01' AND '2024-01-02';
CREATE INDEX ON e (id) WHERE at > ts;
--> ERROR 42P17: functions in index predicate must be marked IMMUTABLE
CREATE INDEX ON e (id) WHERE at::date > '2024-01-01';
--> ERROR 42P17: functions in index predicate must be marked IMMUTABLE
CREATE TABLE g1 (at TIMESTAMPTZ, d DATE GENERATED ALWAYS AS (at::date) STORED);
--> ERROR 42P17: generation expression is not immutable
CREATE TABLE g2 (at TIMESTAMPTZ,
  d DATE GENERATED ALWAYS AS ((at AT TIME ZONE 'Asia/Seoul')::date) STORED);
CREATE TABLE g3 (at TIMESTAMPTZ, d text GENERATED ALWAYS AS (at::text) STORED);
--> ERROR 42P17: generation expression is not immutable
CREATE TABLE g5 (ts text, d TIMESTAMPTZ GENERATED ALWAYS AS (ts::timestamptz) STORED);
--> ERROR 42P17: generation expression is not immutable
CREATE TABLE g6 (id int, r text GENERATED ALWAYS AS (now()::text) STORED);
--> ERROR 42P17: generation expression is not immutable
CREATE TABLE g7 (id int, r float8 GENERATED ALWAYS AS (random()) STORED);
--> ERROR 42P17: generation expression is not immutable
ALTER TABLE e ADD COLUMN g DATE GENERATED ALWAYS AS (at::date) STORED;
--> ERROR 42P17: generation expression is not immutable
ALTER TABLE e ADD COLUMN g DATE GENERATED ALWAYS AS (ts::date) STORED;
ALTER TABLE e ADD CONSTRAINT k CHECK (at > '1990-01-01');
ALTER TABLE e ALTER COLUMN at SET DEFAULT '2024-02-02';
ALTER TABLE e ADD COLUMN h TIMESTAMPTZ DEFAULT '2024-02-02 02:00';
SET timezone = 'America/New_York';
INSERT INTO e (id) VALUES (9);
SELECT * FROM e ORDER BY id;
--> 1|2023-12-31 10:00:00-05|2024-01-01 00:00:00|2024-01-01|2024-01-01|2024-02-01 21:00:00-05
--> 2|2023-12-31 09:59:59-05|2023-12-31 23:59:59|2023-12-31|2023-12-31|2024-02-01 21:00:00-05
--> 3|2023-12-31 18:00:00-05|2024-01-01 08:00:00|2024-01-01|2024-01-01|2024-02-01 21:00:00-05
--> 9|2024-02-01 19:00:00-05|NULL|NULL|NULL|2024-02-01 21:00:00-05

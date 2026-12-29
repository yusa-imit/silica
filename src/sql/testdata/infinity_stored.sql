CREATE TABLE w (id INT PRIMARY KEY, a TIMESTAMP DEFAULT 'now', b TIMESTAMPTZ DEFAULT 'now'::timestamptz, c DATE DEFAULT 'today', d DATE DEFAULT 'infinity', e TIMESTAMPTZ DEFAULT 'infinity', f TIME DEFAULT 'now', g TEXT DEFAULT 'now', CHECK (d > 'yesterday'), CHECK (e >= 'epoch'), CHECK (c < 'infinity'), h BOOLEAN GENERATED ALWAYS AS (c > '-infinity') STORED);
SELECT column_name, column_default ~ '\d{4}-\d\d-\d\d', column_default ~ 'now', column_default ~ 'infinity' FROM information_schema.columns WHERE table_name = 'w' ORDER BY ordinal_position;
--> id|NULL|NULL|NULL
--> a|t|f|f
--> b|t|f|f
--> c|t|f|f
--> d|f|f|t
--> e|f|f|t
--> f|f|f|f
--> g|f|t|f
--> h|NULL|NULL|NULL
INSERT INTO w (id) VALUES (1), (2);
INSERT INTO w (id, d) VALUES (3, 'yesterday');
--> ERROR 23514: new row for relation "w" violates check constraint "w_d_check"
INSERT INTO w (id, e) VALUES (3, '-infinity');
--> ERROR 23514: new row for relation "w" violates check constraint "w_e_check"
INSERT INTO w (id, c) VALUES (3, 'infinity');
--> ERROR 23514: new row for relation "w" violates check constraint "w_c_check"
SELECT id, a <= now()::timestamp, b < now(), c = current_date, d, e, g, h FROM w ORDER BY id;
--> 1|t|t|t|infinity|infinity|now|t
--> 2|t|t|t|infinity|infinity|now|t
ALTER TABLE w ADD COLUMN i DATE DEFAULT 'tomorrow', ALTER COLUMN g SET DEFAULT 'infinity';
SELECT id, i - current_date, g FROM w ORDER BY id;
--> 1|1|now
--> 2|1|now
CREATE VIEW wv AS SELECT id, 'today'::date - current_date AS t, 'infinity'::timestamptz AS i FROM w WHERE c > 'yesterday' AND b < 'now';
SELECT * FROM wv ORDER BY id;
--> 1|0|infinity
--> 2|0|infinity
SELECT pg_get_viewdef('wv') ~ 'today|yesterday|now';
--> f
CREATE INDEX ON w ((c > 'today'));
CREATE INDEX w_open ON w (id) WHERE e = 'infinity';
SELECT id FROM w WHERE e = 'infinity' AND id = 1;
--> 1
PREPARE p (DATE) AS SELECT id FROM w WHERE d = $1 ORDER BY id;
EXECUTE p('infinity');
--> 1
--> 2
EXECUTE p('today');
DEALLOCATE p;
CREATE TABLE k (d DATE PRIMARY KEY, n INT);
INSERT INTO k VALUES ('infinity', 1), ('-infinity', 2), ('2026-01-01', 3);
INSERT INTO k VALUES ('infinity', 4);
--> ERROR 23505: duplicate key value violates unique constraint "k_pkey"
SET timezone = 'America/New_York';
SELECT n FROM k WHERE d = 'infinity'::timestamptz;
--> 1
SELECT n FROM k WHERE d > '-infinity'::timestamptz ORDER BY n;
--> 1
--> 3
SELECT n FROM k WHERE d = 'infinity'::timestamp;
--> 1
SELECT n FROM k WHERE d IN ('infinity', '-infinity') ORDER BY n;
--> 1
--> 2
SELECT n FROM k WHERE d < 'infinity'::timestamptz ORDER BY n;
--> 2
--> 3
SELECT n FROM k WHERE d BETWEEN '2020-01-01' AND 'infinity' ORDER BY n;
--> 1
--> 3
SELECT 'infinity'::timestamptz, 'infinity'::date::timestamptz, '-infinity'::timestamptz::timestamp;
--> infinity|infinity|-infinity
SELECT 'epoch'::timestamptz, 'epoch'::timestamp, 'epoch'::date;
--> 1969-12-31 19:00:00-05|1970-01-01 00:00:00|1970-01-01
SELECT 'now'::timestamptz = now(), 'now'::timestamp = localtimestamp, 'now'::time = localtime, 'today'::date = current_date;
--> t|t|t|t
SELECT 'today'::timestamptz = current_date, 'today 10:00-05'::timestamptz = current_date + time '10:00' + interval '0';
--> t|t
SET timezone = 'Asia/Seoul';
SELECT n FROM k WHERE d = 'infinity'::timestamptz;
--> 1
SELECT n FROM k WHERE d >= 'infinity'::timestamptz;
--> 1
SELECT date_trunc('month', 'infinity'::timestamptz), date_trunc('month', '-infinity'::timestamp);
--> infinity|-infinity
RESET timezone;
SELECT k.n, x.v FROM k JOIN (VALUES ('infinity'::timestamptz), ('-infinity')) x(v) ON k.d = x.v ORDER BY 1;
--> 1|infinity
--> 2|-infinity
SELECT d, count(*) FROM (SELECT d FROM k UNION ALL SELECT d FROM k) q GROUP BY d ORDER BY d;
--> -infinity|2
--> 2026-01-01|2
--> infinity|2
SELECT array_agg(d ORDER BY d DESC) FROM k;
--> {infinity,2026-01-01,-infinity}
SELECT string_agg(d::text, ',' ORDER BY d) FROM k;
--> -infinity,2026-01-01,infinity
SELECT n, lag(d) OVER (ORDER BY d), d - 1, d + 1 FROM k ORDER BY d;
--> 2|NULL|-infinity|-infinity
--> 3|-infinity|2025-12-31|2026-01-02
--> 1|2026-01-01|infinity|infinity
SELECT percentile_disc(0.5) WITHIN GROUP (ORDER BY d) FROM k;
--> 2026-01-01
SELECT row_to_json(k), to_jsonb(k) FROM k ORDER BY d;
--> {"d":"-infinity","n":2}|{"d": "-infinity", "n": 2}
--> {"d":"2026-01-01","n":3}|{"d": "2026-01-01", "n": 3}
--> {"d":"infinity","n":1}|{"d": "infinity", "n": 1}
SELECT * FROM jsonb_to_recordset('[{"d":"infinity"},{"d":"-infinity"}]') AS q(d TIMESTAMPTZ);
--> infinity
--> -infinity
SELECT jsonb_path_exists('"infinity"', '$.datetime()', silent => true);
--> NULL
SELECT format('%s %L', d, d) FROM k ORDER BY d;
--> -infinity '-infinity'
--> 2026-01-01 '2026-01-01'
--> infinity 'infinity'
CREATE DOMAIN until AS TIMESTAMPTZ DEFAULT 'infinity' CHECK (VALUE > 'epoch');
CREATE TABLE u (x INT, v until);
INSERT INTO u (x) VALUES (1);
SELECT * FROM u;
--> 1|infinity
SELECT '-infinity'::until;
--> ERROR 23514: value for domain until violates check constraint "until_check"
DROP TABLE w CASCADE;
--> NOTICE: drop cascades to view wv

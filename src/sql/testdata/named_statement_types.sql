CREATE TABLE big (id INT PRIMARY KEY, name TEXT, at DATE);
INSERT INTO big SELECT x, 'n' || x, DATE '2026-01-01' + x FROM generate_series(1, 3000) x;
CREATE INDEX ON big (name);
CREATE TABLE log (id SERIAL, what TEXT);
CREATE FUNCTION note(w TEXT) RETURNS INT LANGUAGE plpgsql AS $$ BEGIN INSERT INTO log (what) VALUES (w); RETURN 5; END $$;
PREPARE one AS SELECT name FROM big WHERE id = $1;
EXECUTE one(note('a'));
--> n5
SELECT what FROM log;
--> a
EXECUTE one(note('a')) ;
--> n5
SELECT count(*) FROM log;
--> 2
BEGIN;
EXECUTE one(note('b'));
--> n5
ROLLBACK;
SELECT count(*) FROM log;
--> 2
PREPARE writer(text) AS SELECT note($1);
EXECUTE writer('c');
--> 5
SELECT what FROM log ORDER BY id;
--> a
--> a
--> c
PREPARE f AS INSERT INTO log (what) VALUES ($1), ($2) RETURNING what;
EXECUTE f('x', NULL);
--> x
--> NULL
BEGIN;
EXECUTE f('y', 'z');
--> y
--> z
EXECUTE f('y');
--> ERROR 42601: wrong number of parameters for prepared statement "f"
ROLLBACK;
SELECT count(*) FROM log;
--> 5
CREATE TABLE IF NOT EXISTS big AS EXECUTE one(1);
--> NOTICE: relation "big" already exists, skipping
CREATE TABLE d1 AS EXECUTE one(3);
SELECT * FROM d1;
--> n3
CREATE TABLE d2 (n, m) AS EXECUTE one(3);
--> ERROR 42601: too many column names were specified
PREPARE dates (date) AS SELECT count(*) FROM big WHERE at < $1;
EXECUTE dates('2026-02-01');
--> 30
EXECUTE dates('soon');
--> ERROR 22007: invalid input syntax for type date: "soon"
EXECUTE dates(DATE '2026-01-01' + 5);
--> 4
EXECUTE dates('2026-01-05'::timestamp);
--> 3
EXECUTE dates(5);
--> ERROR 42804: parameter $1 of type integer cannot be coerced to the expected type date
PREPARE ins AS INSERT INTO big VALUES ($1, $2, $3) ON CONFLICT (id) DO UPDATE SET name = $2 || excluded.name RETURNING *;
EXECUTE ins(1, 'q', '2026-05-05');
--> 1|qq|2026-01-02
EXECUTE ins(9001, 'q', '2026-05-05');
--> 9001|q|2026-05-05
PREPARE inl AS SELECT id FROM big WHERE id IN ($1, $2, $3) ORDER BY 1;
EXECUTE inl(1, 2, 9001);
--> 1
--> 2
--> 9001
PREPARE any1 (int[]) AS SELECT id FROM big WHERE id = ANY($1) ORDER BY 1;
EXECUTE any1('{1,2,9001}');
--> 1
--> 2
--> 9001
EXECUTE any1(ARRAY[4, 5]);
--> 4
--> 5
EXECUTE any1('{x}');
--> ERROR 22P02: invalid input syntax for type integer: "x"
PREPARE lk AS SELECT name FROM big WHERE name LIKE $1 ORDER BY 1 LIMIT $2;
EXECUTE lk('n30%', 3);
--> n30
--> n300
--> n3000
PREPARE num (numeric(5,2), real, float8) AS SELECT $1, $2, $3, $1 / 3;
EXECUTE num(1.23456, 1.1, 1.1);
--> 1.23456|1.1|1.1|0.41152000000000000000
EXECUTE num(1, 2, 3);
--> 1|2|3|0.33333333333333333333
PREPARE js (json, jsonb) AS SELECT $1, $2 -> 'a', $2 @> '{"a": 1}';
EXECUTE js('{"b":  2}', '{"a": 1}');
--> {"b":  2}|1|t
EXECUTE js('{', '{"a": 1}');
--> ERROR 22P02: invalid input syntax for type json
PREPARE by (bytea, inet, time, interval) AS SELECT $1, $2, $3, $4 * 2;
EXECUTE by('\x0102', '10.0.0.1/8', '10:20', '1 hour');
--> \x0102|10.0.0.1/8|10:20:00|02:00:00
PREPARE ch (char(3), "char", name) AS SELECT $1, $2, $3;
EXECUTE ch('abcdef', 'xyz', 'someone');
--> abcdef|x|someone
PREPARE tz (timestamptz) AS SELECT $1 AT TIME ZONE 'Asia/Seoul';
EXECUTE tz('2026-12-29 00:00+00');
--> 2026-12-29 09:00:00
PREPARE cast1 AS SELECT $1::text, $1::int;
EXECUTE cast1('5');
--> 5|5
PREPARE cast2 AS SELECT $1::int + $1;
EXECUTE cast2(5);
--> 10
PREPARE cs AS SELECT CASE WHEN $1 THEN 'yes' ELSE $2 END;
EXECUTE cs(true, 'no');
--> yes
EXECUTE cs(false, 'no');
--> no
PREPARE u AS SELECT 1 AS n UNION ALL SELECT $1 ORDER BY 1;
EXECUTE u(0);
--> 0
--> 1
PREPARE sub AS SELECT name FROM big WHERE id = (SELECT max(id) FROM big WHERE id < $1);
EXECUTE sub(100);
--> n99
PREPARE un (unknown, int) AS SELECT $1, $2;
EXECUTE un('a', 1);
--> a|1
EXPLAIN EXECUTE nix;
--> ERROR 26000: prepared statement "nix" does not exist
PREPARE un AS SELECT 1;
--> ERROR 42P05: prepared statement "un" already exists
SELECT name, parameter_types, result_types FROM pg_prepared_statements ORDER BY name;
--> any1|{integer[]}|{integer}
--> by|{bytea,inet,"time without time zone",interval}|{bytea,inet,"time without time zone",interval}
--> cast1|{text}|{text,integer}
--> cast2|{integer}|{integer}
--> ch|{character,"\"char\"",name}|{character,"\"char\"",name}
--> cs|{boolean,text}|{text}
--> dates|{date}|{bigint}
--> f|{text,text}|{text}
--> inl|{integer,integer,integer}|{integer}
--> ins|{integer,text,date}|{integer,text,date}
--> js|{json,jsonb}|{json,jsonb,boolean}
--> lk|{text,bigint}|{text}
--> num|{numeric,real,"double precision"}|{numeric,real,"double precision",numeric}
--> one|{integer}|{text}
--> sub|{integer}|{text}
--> tz|{"timestamp with time zone"}|{"timestamp without time zone"}
--> u|{integer}|{integer}
--> un|{text,integer}|{text,integer}
--> writer|{text}|{integer}
DEALLOCATE ALL;
CREATE TABLE a (id INT, f NUMERIC, d DATE, t TEXT, b BOOL, r REAL, j JSONB, x INT[]);
INSERT INTO a VALUES (1, 2.5, '2026-01-01', 'q', true, 1.5, '{"a": 1}', '{1,2}');
PREPARE q01 AS SELECT id FROM a WHERE d BETWEEN $1 AND $2;
PREPARE q02 AS SELECT id FROM a WHERE id = ANY($1);
PREPARE q04 AS SELECT coalesce($1, id) FROM a;
PREPARE q05 AS SELECT coalesce(t, $1) FROM a;
PREPARE q06 AS SELECT greatest(f, $1, $2) FROM a;
PREPARE q07 AS SELECT nullif($1, id) FROM a;
PREPARE q08 AS SELECT upper($1), length($2), substr($3, $4, $5);
PREPARE q09 AS SELECT id FROM a WHERE NOT $1;
PREPARE q10 AS SELECT id FROM a WHERE $1 AND b;
PREPARE q11 AS SELECT id FROM a WHERE t LIKE $1 OR t ~ $2;
PREPARE q12 AS SELECT x || $1 FROM a;
PREPARE q13 AS SELECT id FROM a WHERE x @> $1;
PREPARE q14 AS SELECT id FROM a WHERE j @> $1 OR j ? $2 OR j -> $3 IS NULL;
PREPARE q15 AS SELECT array_append(x, $1), array_position(x, $2) FROM a;
PREPARE q16 AS SELECT id FROM a WHERE (id, t) = ($1, $2);
PREPARE q17 AS SELECT id FROM a WHERE (id, t) IN (($1, $2), ($3, $4));
PREPARE q18 AS UPDATE a SET f = f + $1, d = $2, b = NOT $3 WHERE id = $4;
PREPARE q19 AS INSERT INTO a (id, t) SELECT $1, $2;
PREPARE q20 AS INSERT INTO a (id, d) VALUES ($1, $2), ($3, now());
PREPARE q22 AS SELECT CASE WHEN id = 1 THEN $1 ELSE f END FROM a;
PREPARE q23 AS SELECT $1 * f, $2 / id, id % $3, -$4::int FROM a;
PREPARE q24 AS SELECT date_trunc($1, now()), extract(year FROM $2::date);
PREPARE q25 AS SELECT now() - $1, now() > $2, d - $3 FROM a;
PREPARE q26 AS SELECT id FROM a ORDER BY id LIMIT $1 OFFSET $2;
PREPARE q27 AS SELECT id FROM a WHERE EXISTS (SELECT 1 FROM a b WHERE b.id = $1 AND a.id = b.id);
PREPARE q28 AS WITH w AS (SELECT id FROM a WHERE id > $1) SELECT id + $2 FROM w;
PREPARE q29 AS SELECT * FROM (VALUES (1, $1), ($2, 'z')) v(n, m);
PREPARE q30 AS SELECT sum(id) FILTER (WHERE id > $1), count(*) FROM a HAVING count(*) > $2;
PREPARE q31 AS SELECT rank() OVER (ORDER BY id), lag(id, $1, $2) OVER (ORDER BY id) FROM a;
PREPARE q32 AS SELECT concat($1::text, $2::int), format('%s', $3::text);
PREPARE q33 AS DELETE FROM a WHERE r < $1 AND f IN ($2, $3);
PREPARE q34 AS SELECT x[$1] FROM a;
PREPARE q35 AS SELECT id FROM a WHERE t = $1 AND id = $1::int;
PREPARE q37 AS SELECT jsonb_build_object('a', $1::int), to_jsonb($2::text);
PREPARE q38 AS SELECT 1 UNION SELECT $1 UNION SELECT $2;
PREPARE q39 AS SELECT id FROM a WHERE t IN (SELECT $1);
PREPARE q40 AS SELECT generate_series($1, 5);
PREPARE q41 AS SELECT * FROM generate_series(1, $1) g;
PREPARE q42 AS SELECT make_date($1, $2, $3), age($4::timestamp), to_char(now(), $5);
PREPARE q43 AS SELECT string_agg(t, $1) FROM a;
PREPARE q44 AS SELECT repeat($1, $2), left($3, $4), split_part($5, $6, $7), $8 || 'x', lpad($9, $10, $11);
PREPARE q45 AS MERGE INTO a USING (SELECT $1::int AS k) s ON a.id = s.k WHEN MATCHED AND a.f > $2 THEN UPDATE SET t = $3 WHEN NOT MATCHED THEN INSERT (id, t) VALUES (s.k, $4);
PREPARE q46 AS SELECT id FROM a WHERE id IS DISTINCT FROM $1;
PREPARE q47 AS SELECT id FROM a WHERE $1 = b;
PREPARE q48 AS SELECT id FROM a WHERE x[1] = $1 AND x && $2;
PREPARE q49 AS SELECT id FROM a WHERE lower(t) = lower($1);
PREPARE q51 AS SELECT $1::int = ANY(x), $2 = ANY(x), $3 = ALL(x) FROM a;
PREPARE q52 AS SELECT interval '1 day' * $1, interval '1 day' + $2;
PREPARE q53 AS SELECT id FROM a WHERE f = $1 AND r = $2;
PREPARE q54 AS SELECT d::text || $1, id::text = $2 FROM a;
SELECT name, parameter_types, result_types FROM pg_prepared_statements ORDER BY name;
--> q01|{date,date}|{integer}
--> q02|{integer[]}|{integer}
--> q04|{integer}|{integer}
--> q05|{text}|{text}
--> q06|{numeric,numeric}|{numeric}
--> q07|{integer}|{integer}
--> q08|{text,text,text,integer,integer}|{text,integer,text}
--> q09|{boolean}|{integer}
--> q10|{boolean}|{integer}
--> q11|{text,text}|{integer}
--> q12|{integer[]}|{integer[]}
--> q13|{integer[]}|{integer}
--> q14|{jsonb,text,text}|{integer}
--> q15|{integer,integer}|{integer[],integer}
--> q16|{integer,text}|{integer}
--> q17|{integer,text,integer,text}|{integer}
--> q18|{numeric,date,boolean,integer}|NULL
--> q19|{integer,text}|NULL
--> q20|{integer,date,integer}|NULL
--> q22|{numeric}|{numeric}
--> q23|{numeric,integer,integer,integer}|{numeric,integer,integer,integer}
--> q24|{text,date}|{"timestamp with time zone",numeric}
--> q25|{"timestamp with time zone","timestamp with time zone",date}|{interval,boolean,integer}
--> q26|{bigint,bigint}|{integer}
--> q27|{integer}|{integer}
--> q28|{integer,integer}|{integer}
--> q29|{text,integer}|{integer,text}
--> q30|{integer,bigint}|{bigint,bigint}
--> q31|{integer,integer}|{bigint,integer}
--> q32|{text,integer,text}|{text,text}
--> q33|{real,numeric,numeric}|NULL
--> q34|{integer}|{integer}
--> q35|{text}|{integer}
--> q37|{integer,text}|{jsonb,jsonb}
--> q38|{integer,integer}|{integer}
--> q39|{text}|{integer}
--> q40|{integer}|{integer}
--> q41|{integer}|{integer}
--> q42|{integer,integer,integer,"timestamp without time zone",text}|{date,interval,text}
--> q43|{text}|{text}
--> q44|{text,integer,text,integer,text,text,integer,text,text,integer,text}|{text,text,text,text,text}
--> q45|{integer,numeric,text,text}|NULL
--> q46|{integer}|{integer}
--> q47|{boolean}|{integer}
--> q48|{integer,integer[]}|{integer}
--> q49|{text}|{integer}
--> q51|{integer,integer,integer}|{boolean,boolean,boolean}
--> q52|{"double precision",interval}|{interval,interval}
--> q53|{numeric,real}|{integer}
--> q54|{text,text}|{text,boolean}

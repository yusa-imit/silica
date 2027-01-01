-- The type of a condition and of both sides of an operator, where a function, a CASE or a query
-- gives the value.
CREATE TABLE u (id INT, c1 INT, t TEXT);
SELECT 1 FROM u WHERE CASE c1 WHEN id THEN c1 ELSE c1 END;
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
SELECT 1 FROM u WHERE CASE WHEN true THEN c1 END;
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
SELECT 1 FROM u WHERE coalesce(c1, 2);
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
SELECT 1 FROM u WHERE greatest(c1, 2);
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
SELECT 1 FROM u WHERE nullif(c1, 2);
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
SELECT 1 FROM u WHERE c1 + 1;
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
SELECT 1 FROM u WHERE t || 'a';
--> ERROR 42804: argument of WHERE must be type boolean, not type text
SELECT 1 FROM u WHERE abs(c1);
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
SELECT 1 FROM u WHERE lower(t);
--> ERROR 42804: argument of WHERE must be type boolean, not type text
SELECT 1 FROM u WHERE (SELECT 1);
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
SELECT 1 FROM u WHERE c1::text;
--> ERROR 42804: argument of WHERE must be type boolean, not type text
SELECT 1 FROM u WHERE ARRAY[1];
--> ERROR 42804: argument of WHERE must be type boolean, not type integer[]
SELECT 1 FROM u WHERE ROW(1, 2);
--> ERROR 42804: argument of WHERE must be type boolean, not type record
SELECT 1 FROM u WHERE (ARRAY[1])[1];
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
SELECT 1 FROM u WHERE current_date;
--> ERROR 42804: argument of WHERE must be type boolean, not type date
SELECT 1 FROM u WHERE extract(day FROM current_date);
--> ERROR 42804: argument of WHERE must be type boolean, not type numeric
SELECT 1 FROM u WHERE 'x'::text COLLATE "C";
--> ERROR 42804: argument of WHERE must be type boolean, not type text
SELECT 1 FROM u WHERE INTERVAL '1 day';
--> ERROR 42804: argument of WHERE must be type boolean, not type interval
SELECT 1 FROM u HAVING count(*);
--> ERROR 42804: argument of HAVING must be type boolean, not type bigint
SELECT 1 FROM u HAVING sum(c1);
--> ERROR 42804: argument of HAVING must be type boolean, not type bigint
SELECT 1 FROM u a JOIN u b ON a.c1;
--> ERROR 42804: argument of JOIN/ON must be type boolean, not type integer
SELECT 1 FROM u a JOIN u b ON CASE WHEN a.c1 = 1 THEN 2 END;
--> ERROR 42804: argument of JOIN/ON must be type boolean, not type integer
SELECT CASE WHEN c1 THEN 1 END FROM u;
--> ERROR 42804: argument of CASE/WHEN must be type boolean, not type integer
SELECT NOT c1 FROM u;
--> ERROR 42804: argument of NOT must be type boolean, not type integer
SELECT c1 AND true FROM u;
--> ERROR 42804: argument of AND must be type boolean, not type integer
SELECT true OR coalesce(c1, 1) FROM u;
--> ERROR 42804: argument of OR must be type boolean, not type integer
SELECT count(*) FILTER (WHERE c1) FROM u;
--> ERROR 42804: argument of FILTER must be type boolean, not type integer
SELECT c1 IS TRUE FROM u;
--> ERROR 42804: argument of IS TRUE must be type boolean, not type integer
SELECT coalesce(c1, 1) IS NOT FALSE FROM u;
--> ERROR 42804: argument of IS NOT FALSE must be type boolean, not type integer
SELECT CASE WHEN t THEN 1 END FROM u;
--> ERROR 42804: argument of CASE/WHEN must be type boolean, not type text
SELECT CASE WHEN CASE WHEN true THEN t END THEN 1 END FROM u;
--> ERROR 42804: argument of CASE/WHEN must be type boolean, not type text
SELECT coalesce(c1, 1) = TEXT 'a' FROM u;
--> ERROR 42883: operator does not exist: integer = text
SELECT CASE WHEN true THEN c1 END < lower(t) FROM u;
--> ERROR 42883: operator does not exist: integer < text
SELECT abs(c1) IN (1, 2, 3) FROM u;
SELECT abs(c1) IN (TEXT 'a') FROM u;
--> ERROR 42883: operator does not exist: integer = text
SELECT abs(c1) BETWEEN 1 AND TEXT 'a' FROM u;
--> ERROR 42883: operator does not exist: integer <= text
SELECT lower(t) + 1 FROM u;
--> ERROR 42883: operator does not exist: text + integer
SELECT 1 + lower(t) FROM u;
--> ERROR 42883: operator does not exist: integer + text
SELECT CASE lower(t) WHEN 1 THEN 2 END FROM u;
--> ERROR 42883: operator does not exist: text = integer
SELECT 1 FROM u WHERE 'yes';
SELECT 1 FROM u WHERE NULL;
UPDATE u SET c1 = 1 WHERE abs(c1);
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
DELETE FROM u WHERE coalesce(c1, 1);
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
INSERT INTO u VALUES (1, 1, 'a') ON CONFLICT DO NOTHING;
MERGE INTO u USING u v ON u.id = v.id WHEN MATCHED AND abs(u.c1) THEN DELETE;
--> ERROR 42804: argument of WHEN must be type boolean, not type integer
WITH x AS (SELECT abs(c1) a FROM u) SELECT * FROM x WHERE a;
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
SELECT * FROM (SELECT count(*) n FROM u) x WHERE n;
--> ERROR 42804: argument of WHERE must be type boolean, not type bigint
SELECT * FROM (VALUES (1), (2)) x(n) WHERE n;
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
SELECT * FROM (VALUES (true), (false)) x(n) WHERE n;
--> t
SELECT * FROM generate_series(1, 2) g WHERE g;
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
SELECT * FROM unnest(ARRAY[true, false]) g WHERE g;
--> t
SELECT 1 FROM u WHERE starts_with(t, 'a') AND NOT (t ~ 'b') OR regexp_like(t, 'x');
--> 1
SELECT 1 FROM u WHERE bool_and(true) OVER ();
--> ERROR 42P20: window functions are not allowed in WHERE
SELECT bool_or(c1 = 1) AND every(c1 = 2) FROM u;
--> f
SELECT 1 FROM u WHERE (SELECT true);
--> 1
SELECT 1 FROM u WHERE (SELECT bool_or(c1 = 1) FROM u);
--> 1
SELECT 1 FROM u WHERE ('{"a": true}'::jsonb -> 'a')::boolean;
--> 1
SELECT 1 FROM u WHERE '{"a": true}'::jsonb -> 'a';
--> ERROR 42804: argument of WHERE must be type boolean, not type jsonb
SELECT 1 FROM u WHERE '{"a": true}'::jsonb ? 'a';
--> 1
SELECT 1 FROM u WHERE row_to_json(u) IS NOT NULL;
--> 1
SELECT 1 FROM u WHERE pg_table_is_visible('u'::regclass::oid);
--> 1
SELECT 1 FROM u WHERE t LIKE 'a' AND t ILIKE 'b' AND t SIMILAR TO 'c';
SELECT 1 FROM u WHERE isfinite(now()) AND (now(), now()) OVERLAPS (now(), now());
--> 1
SELECT 1 FROM u WHERE has_table_privilege('u', 'SELECT');
--> 1
SELECT 1 FROM u WHERE EXISTS (SELECT 1) AND c1 = ANY (ARRAY[1, 2]);
--> 1
DROP TABLE u;
CREATE TABLE u (id INT, c1 INT, t TEXT, d DATE, ti TIME, i INTERVAL, b BOOLEAN, j JSON, jb JSONB, a INT[], n NUMERIC, r REAL, by BYTEA, uu UUID, ine INET);
INSERT INTO u VALUES (1, 1, 'a', '2024-01-01', '01:00', '1 hour', true, '{}', '{}', '{1}', 1, 1, 'x', 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', '1.1.1.1');
SELECT d = coalesce(i, i) FROM u;
--> ERROR 42883: operator does not exist: date = interval
SELECT coalesce(d, d) = now() FROM u;
--> f
SELECT coalesce(b, b) = 1 FROM u;
--> ERROR 42883: operator does not exist: boolean = integer
SELECT coalesce(b, b) = c1 FROM u;
--> ERROR 42883: operator does not exist: boolean = integer
SELECT coalesce(j, j) = jb FROM u;
--> ERROR 42883: operator does not exist: json = jsonb
SELECT coalesce(jb, jb) = '{}' FROM u;
--> t
SELECT coalesce(jb, jb) = t FROM u;
--> ERROR 42883: operator does not exist: jsonb = text
SELECT coalesce(a, a) = '{1}' FROM u;
--> t
SELECT coalesce(a, a) = t FROM u;
--> ERROR 42883: operator does not exist: integer[] = text
SELECT coalesce(a, a) + 1 FROM u;
--> ERROR 42883: operator does not exist: integer[] + integer
SELECT coalesce(a, a) + a FROM u;
--> ERROR 42883: operator does not exist: integer[] + integer[]
SELECT coalesce(n, n) = r, coalesce(r, n) = c1 FROM u;
--> t|t
SELECT coalesce(by, by) = 'x', coalesce(by, by) = t FROM u;
--> ERROR 42883: operator does not exist: bytea = text
SELECT coalesce(uu, uu) = 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11' FROM u;
--> t
SELECT coalesce(uu, uu) = t FROM u;
--> ERROR 42883: operator does not exist: uuid = text
SELECT coalesce(uu::text, t) = uu FROM u;
--> ERROR 42883: operator does not exist: text = uuid
SELECT coalesce(ine, ine) = '1.1.1.1', coalesce(ine, ine) = '1.1.1.1'::cidr FROM u;
--> t|t
SELECT coalesce(ine, ine) = t FROM u;
--> ERROR 42883: operator does not exist: inet = text
SELECT coalesce(ine, ine) + 1, coalesce(ine, ine) - 1 FROM u;
--> 1.1.1.2|1.1.1.0
SELECT coalesce(ine, ine) - ine FROM u;
--> 0
SELECT coalesce(ine, ine) + t FROM u;
--> ERROR 42883: operator does not exist: inet + text
SELECT coalesce(d, d) + 1, coalesce(d, d) - d, d - coalesce(i, i), ti + coalesce(d, d), coalesce(ti, ti) - ti FROM u;
--> 2024-01-02|0|2023-12-31 23:00:00|2024-01-01 01:00:00|00:00:00
SELECT coalesce(d, d) + d FROM u;
--> ERROR 42883: operator does not exist: date + date
SELECT coalesce(d, d) * 2 FROM u;
--> ERROR 42883: operator does not exist: date * integer
SELECT coalesce(d, d) + t FROM u;
--> ERROR 42883: operator does not exist: date + text
SELECT coalesce(i, i) * 2, 2 * coalesce(i, i), coalesce(i, i) / 2, coalesce(i, i) * r FROM u;
--> 02:00:00|02:00:00|00:30:00|01:00:00
SELECT coalesce(i, i) * i FROM u;
--> ERROR 42883: operator does not exist: interval * interval
SELECT coalesce(i, i) + 1 FROM u;
--> ERROR 42883: operator does not exist: interval + integer
SELECT coalesce(c1, c1) + b FROM u;
--> ERROR 42883: operator does not exist: integer + boolean
SELECT - lower(t) FROM u;
--> ERROR 42883: operator does not exist: - text
SELECT - coalesce(b, b) FROM u;
--> ERROR 42883: operator does not exist: - boolean
SELECT - t FROM u;
--> ERROR 42883: operator does not exist: - text
SELECT - b FROM u;
--> ERROR 42883: operator does not exist: - boolean
SELECT - d FROM u;
--> ERROR 42883: operator does not exist: - date
SELECT ~ lower(t) FROM u;
--> ERROR 42883: operator does not exist: ~ text
SELECT lower(t) & 1 FROM u;
--> ERROR 42883: operator does not exist: text & integer
SELECT coalesce(c1, 1) # t FROM u;
--> ERROR 42883: operator does not exist: integer # text
SELECT coalesce(c1, 1) << t FROM u;
--> ERROR 42883: operator does not exist: integer << text
SELECT coalesce(c1, 1) << '2' FROM u;
--> 4
SELECT lower(t) << 1 FROM u;
--> ERROR 42883: operator does not exist: text << integer
SELECT coalesce(n, n) % 2 FROM u;
--> 1
SELECT abs(c1) ^ 2 FROM u;
--> 1
SELECT abs(c1) LIKE 'a' FROM u;
--> ERROR 42883: operator does not exist: integer ~~ unknown
SELECT lower(t) LIKE 1 FROM u;
--> ERROR 42883: operator does not exist: text ~~ integer
SELECT abs(c1) || 'a', 1 || lower(t) FROM u;
--> 1a|1a
SELECT abs(c1) || 1 FROM u;
--> ERROR 42883: operator does not exist: integer || integer
SELECT coalesce(jb, jb) -> 1 FROM u;
--> NULL
SELECT lower(t) -> 'a' FROM u;
--> ERROR 42883: operator does not exist: text -> unknown
SELECT abs(c1) ->> 'a' FROM u;
--> ERROR 42883: operator does not exist: integer ->> unknown
SELECT coalesce(jb, jb) @> t FROM u;
--> ERROR 42883: operator does not exist: jsonb @> text
SELECT coalesce(a, a) @> '{1}', coalesce(a, a) && a FROM u;
--> t|t
SELECT abs(c1) = ANY (a), abs(c1) = ANY ('{1}') FROM u;
--> t|t
SELECT lower(t) = ANY (a) FROM u;
--> ERROR 42883: operator does not exist: text = integer
SELECT lower(t) = ANY (SELECT c1 FROM u) FROM u;
--> ERROR 42883: operator does not exist: text = integer
SELECT lower(t) IN (SELECT c1 FROM u) FROM u;
--> ERROR 42883: operator does not exist: text = integer
SELECT c1 IN (SELECT lower(t) FROM u) FROM u;
--> ERROR 42883: operator does not exist: integer = text
SELECT abs(c1) > (SELECT lower(t) FROM u) FROM u;
--> ERROR 42883: operator does not exist: integer > text
SELECT (abs(c1), t) = (1, 2) FROM u;
--> ERROR 42883: operator does not exist: text = integer
SELECT (abs(c1), t) = ('1', 'a') FROM u;
--> t
SELECT (abs(c1), t) IN (('1', 'a'), (2, 3)) FROM u;
--> ERROR 42883: operator does not exist: text = integer
SELECT ROW(abs(c1), t) < ROW(t, t) FROM u;
--> ERROR 42883: operator does not exist: integer < text
SELECT u = ROW(1) FROM u;
--> ERROR 42804: cannot compare record types with different numbers of columns
SELECT 1 FROM u x JOIN u y USING (id) WHERE abs(x.id) = lower(y.t);
--> ERROR 42883: operator does not exist: integer = text
SELECT 1 FROM u x JOIN u y ON abs(x.id) = lower(y.t);
--> ERROR 42883: operator does not exist: integer = text
SELECT 1 FROM u x JOIN (SELECT lower(t) AS id FROM u) y USING (id);
--> ERROR 42883: operator does not exist: integer = text
SELECT 1 FROM u x NATURAL JOIN (SELECT lower(t) AS id FROM u) y;
--> ERROR 42883: operator does not exist: integer = text
SELECT 1 FROM u GROUP BY id HAVING max(c1) = max(t);
--> ERROR 42883: operator does not exist: integer = text
SELECT 1 FROM u ORDER BY abs(c1) = t;
--> ERROR 42883: operator does not exist: integer = text
SELECT sum(t) FROM u;
--> ERROR 42883: function sum(text) does not exist
SELECT sum(lower(t)) FROM u;
--> ERROR 42883: function sum(text) does not exist
SELECT avg(coalesce(b, b)) FROM u;
--> ERROR 42883: function avg(boolean) does not exist
SELECT 1 FROM u LIMIT abs(2) OFFSET '0';
--> 1
DROP TABLE u;
SELECT ARRAY[1, 2] || 3, 0 || ARRAY[1, 2], ARRAY[1] || '{2,3}', ARRAY[[1, 2]] || ARRAY[3, 4];
--> {1,2,3}|{0,1,2}|{1,2,3}|{{1,2},{3,4}}
SELECT ARRAY[1, 2] || TEXT 'a';
--> ERROR 42883: operator does not exist: integer[] || text
SELECT ARRAY[1, 2] || true;
--> ERROR 42883: operator does not exist: integer[] || boolean
SELECT true || ARRAY[1, 2];
--> ERROR 42883: operator does not exist: boolean || integer[]
SELECT ARRAY['a'::text] || 1;
--> ERROR 42883: operator does not exist: text[] || integer
SELECT ARRAY['a', 'b'] || 'c', 'c' || ARRAY['a', 'b'], ARRAY['a'::text] || 'b'::varchar;
--> ERROR 22P02: malformed array literal: "c"
SELECT ARRAY[1.5] || 2;
--> {1.5,2}
SELECT ARRAY['2024-01-01'::date] || '2024-01-02'::date;
--> {2024-01-01,2024-01-02}
SELECT ARRAY['{}'::jsonb] || '1'::jsonb;
--> {"{}",1}
SELECT ARRAY[1, 2] = ARRAY['a'::text, 'b'];
--> ERROR 42883: operator does not exist: integer[] = text[]
SELECT ARRAY[1, 2] = '{1,2}', ARRAY[1, 2] <> '{1}';
--> t|t
SELECT ARRAY[1, 2] IN (ARRAY[1, 2], ARRAY[3]);
--> t
SELECT ARRAY[1, 2] IN (ARRAY[true]);
--> ERROR 42883: operator does not exist: integer[] = boolean[]
SELECT abs(1) IS TRUE;
--> ERROR 42804: argument of IS TRUE must be type boolean, not type integer
SELECT (1 = 1) IS TRUE, (1 = 2) IS NOT TRUE, NULL IS FALSE, (1 = 1) IS NOT FALSE, 'yes' IS TRUE;
--> t|t|f|t|t
SELECT 1 IS NOT TRUE;
--> ERROR 42804: argument of IS NOT TRUE must be type boolean, not type integer
SELECT 'a'::text IS FALSE;
--> ERROR 42804: argument of IS FALSE must be type boolean, not type text
SELECT lower('A') IS NOT FALSE;
--> ERROR 42804: argument of IS NOT FALSE must be type boolean, not type text
SELECT 1 IS DISTINCT FROM true;
--> ERROR 42883: operator does not exist: integer = boolean
SELECT 1 IS NOT DISTINCT FROM 1, abs(1) IS DISTINCT FROM 2;
--> t|t
SELECT abs(1) IS DISTINCT FROM 'a'::text;
--> ERROR 42883: operator does not exist: integer = text

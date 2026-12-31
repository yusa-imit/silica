SELECT jsonb_path_query('{"a":1}', now());
--> ERROR 42883: function jsonb_path_query(unknown, timestamp with time zone) does not exist
SELECT jsonb_path_query(true, 'strict $');
--> ERROR 42883: function jsonb_path_query(boolean, unknown) does not exist
SELECT * FROM jsonb_path_query('[1,2]'::jsonb, '$[*]', '{}', 3);
--> ERROR 42883: function jsonb_path_query(jsonb, unknown, unknown, integer) does not exist
SELECT pg_typeof(null, 2);
--> ERROR 42883: function pg_typeof(unknown, integer) does not exist
SELECT pg_typeof(null);
--> unknown
SELECT to_date(E'\n', '{{1,2},{3,4}}');
--> 0001-01-01 BC
SELECT to_timestamp(E'\n', '[]') AT TIME ZONE 'UTC';
--> 0001-01-01 00:00:00 BC
SELECT to_timestamp(' ', '"a"YYYY');
--> 0001-01-01 00:00:00+00 BC
CREATE PROCEDURE p(INOUT b int, a int[]) LANGUAGE sql AS $$ SELECT cardinality(a) + b $$;
CALL p(1, ARRAY[ARRAY[1,2],'{3,4}']);
--> 5
CREATE PROCEDURE many(OUT b int, VARIADIC a int[]) LANGUAGE sql AS $$ SELECT cardinality(a) $$;
CALL many(NULL, 1, 2);
--> 2
CALL many(NULL, VARIADIC ARRAY[ARRAY[1,2],'{3,4}']);
--> 4
CREATE FUNCTION f(a text, OUT b text, OUT c integer) LANGUAGE sql AS $$ SELECT $1, 5 $$;
CREATE FUNCTION f(integer) RETURNS TABLE (x text, y text, z text) LANGUAGE sql AS $$ SELECT 'x', 'y', 'z' $$;
CREATE TABLE s (id integer PRIMARY KEY, team text, p integer);
INSERT INTO s VALUES (1, 'a', 1), (2, 'b', 5);
SELECT (f(team)) FROM s ORDER BY id;
--> (a,5)
--> (b,5)
SELECT team, count(*) OVER w FROM s WINDOW w AS (ORDER BY sum(p) DESC);
--> ERROR 42803: column "s.team" must appear in the GROUP BY clause or be used in an aggregate function
SELECT count(*) OVER w FROM s WINDOW w AS (ORDER BY sum(p) DESC);
--> 1
SELECT 1 FROM s WINDOW w AS (ORDER BY sum(p) DESC);
--> 1
SELECT id FROM s WINDOW w AS (ORDER BY nope DESC);
--> ERROR 42703: column "nope" does not exist
CREATE AGGREGATE row_number(integer) (sfunc = int4pl, stype = integer, initcond = '0');
SELECT row_number() OVER (ORDER BY id) FROM s;
--> 1
--> 2
SELECT row_number(id) OVER (ORDER BY id) FROM s;
--> 1
--> 3
SELECT row_number(id) FROM s;
--> 3
CREATE TABLE ha (id integer PRIMARY KEY) PARTITION BY HASH (id);
CREATE TABLE h1 PARTITION OF ha FOR VALUES WITH (MODULUS 9223372036854775807, REMAINDER 0);
--> ERROR 42601: syntax error at or near "9223372036854775807"
CREATE TABLE h1 PARTITION OF ha FOR VALUES WITH (MODULUS 2147483647, REMAINDER 2147483648);
--> ERROR 42601: syntax error at or near "2147483648"
CREATE TABLE h1 PARTITION OF ha FOR VALUES WITH (MODULUS 0, REMAINDER 0);
--> ERROR 42P16: modulus for hash partition must be an integer value greater than zero
CREATE VIEW v AS SELECT 1 AS x;
CREATE OR REPLACE VIEW v AS SELECT row(1, 'a', NULL) AS x;
--> ERROR 42P16: cannot change data type of view column "x" from integer to record
CREATE OR REPLACE VIEW v AS SELECT 'a'::varchar(3) AS x;
--> ERROR 42P16: cannot change data type of view column "x" from integer to character varying(3)
CREATE OR REPLACE VIEW v AS SELECT ARRAY[1.5] AS x;
--> ERROR 42P16: cannot change data type of view column "x" from integer to numeric[]
CREATE INDEX s_team ON s (team);
CREATE VIEW s_team AS SELECT 1 AS x;
--> ERROR 42P07: relation "s_team" already exists
CREATE OR REPLACE VIEW s_team AS SELECT 1 AS x;
--> ERROR 42809: "s_team" is not a view
CREATE OR REPLACE VIEW s AS SELECT 1 AS x;
--> ERROR 42809: "s" is not a view
CREATE TYPE s_team AS (a integer);
--> ERROR 42P07: relation "s_team" already exists
CREATE TYPE pair AS (a integer, b text);
ALTER TYPE pair RENAME TO s_team;
--> ERROR 42P07: relation "s_team" already exists
ALTER TYPE pair RENAME TO v;
--> ERROR 42P07: relation "v" already exists
CREATE SEQUENCE s_team;
--> ERROR 42P07: relation "s_team" already exists
CREATE SEQUENCE pair;
--> ERROR 42P07: relation "pair" already exists
CREATE TABLE IF NOT EXISTS s_team (id integer);
--> NOTICE: relation "s_team" already exists, skipping
CREATE TABLE IF NOT EXISTS v (id integer);
--> NOTICE: relation "v" already exists, skipping
CREATE TABLE s_team (id integer);
--> ERROR 42P07: relation "s_team" already exists
SELECT attname FROM pg_attribute WHERE attrelid = 's_team'::regclass AND attnum > 0;
--> team
SELECT team FROM s WHERE ctid IS NULL ORDER BY id;
SELECT team FROM s WHERE ctid IS NOT NULL ORDER BY id;
--> a
--> b
SELECT team FROM s WHERE ctid = NULL ORDER BY id;
DELETE FROM s WHERE ctid IS NULL;
SELECT generate_series('2021-10-31 00:00+02'::timestamptz, '2021-11-02 00:00+01', '1 day', 3);
--> ERROR 42883: function generate_series(timestamp with time zone, unknown, unknown, integer) does not exist
SELECT generate_series('2021-10-31 00:00+02'::timestamptz, '2021-11-02 00:00+01', '1 day', interval '1 hour');
--> ERROR 42883: function generate_series(timestamp with time zone, unknown, unknown, interval) does not exist
SELECT generate_series('2021-10-31 00:00+02'::timestamptz, '2021-11-02 00:00+01', '1 day', 'nowhere');
--> ERROR 22023: time zone "nowhere" not recognized
SELECT team FROM s WHERE id > 0 GROUP BY team HAVING count(*) > 0 ORDER BY team;
--> a
--> b
SELECT * FROM generate_series(1, 2) a JOIN jsonb_array_elements('3') b ON true;
--> ERROR 22023: cannot extract elements from a scalar
SELECT * FROM generate_series(1, 2) a LEFT JOIN jsonb_array_elements('3') b ON a = b::text::int;
--> ERROR 22023: cannot extract elements from a scalar
SELECT * FROM generate_series(1, 2) UNION SELECT value::text::int FROM jsonb_array_elements('3');
--> ERROR 22023: cannot extract elements from a scalar
CREATE VIEW joined AS SELECT a.id, b.team FROM s a JOIN s b ON a.id = b.id;
MERGE INTO joined USING s ON true WHEN MATCHED THEN DELETE;
--> ERROR 0A000: cannot execute MERGE on relation "joined"
MERGE INTO joined USING nope ON true WHEN MATCHED THEN DELETE;
--> ERROR 0A000: cannot execute MERGE on relation "joined"
UPDATE joined SET team = 'x' FROM s;
--> ERROR 55000: cannot update view "joined"
DELETE FROM joined USING s;
--> ERROR 55000: cannot delete from view "joined"
DELETE FROM joined USING s WHERE nope = 1;
--> ERROR 42703: column "nope" does not exist
WITH x AS (UPDATE joined SET team = 'x' FROM s RETURNING 1) SELECT * FROM x;
--> ERROR 55000: cannot update view "joined"
CREATE FUNCTION tf() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RETURN old; END $$;
CREATE TRIGGER tg INSTEAD OF DELETE ON joined FOR EACH ROW EXECUTE FUNCTION tf();
DELETE FROM joined USING s;
UPDATE joined SET team = 'x' FROM s;
--> ERROR 55000: cannot update view "joined"
CREATE TABLE r (a int, b text, d date) PARTITION BY RANGE (a, b, d);
CREATE TABLE r1 PARTITION OF r FOR VALUES FROM (1, 'b', MINVALUE) TO (1, '', '2025-01-01');
--> ERROR 42P17: empty range bound specified for partition "r1"
CREATE TABLE l (a text) PARTITION BY LIST (a);
CREATE TABLE l1 PARTITION OF l FOR VALUES IN ('');
SELECT pg_get_expr(relpartbound, oid) FROM pg_class WHERE relname = 'l1';
--> FOR VALUES IN ('')
CREATE TABLE l2 PARTITION OF l FOR VALUES IN ('', 'a');
--> ERROR 42P17: partition "l2" would overlap partition "l1"

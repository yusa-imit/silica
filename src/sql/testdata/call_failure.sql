SELECT lower();
--> ERROR 42883: function lower() does not exist
SELECT lower('a', 'b');
--> ERROR 42883: function lower(unknown, unknown) does not exist
SELECT lower(5);
--> ERROR 42883: function lower(integer) does not exist
SELECT upper(true);
--> ERROR 42883: function upper(boolean) does not exist
SELECT length(5);
--> ERROR 42883: function length(integer) does not exist
SELECT length('a', 'b', 'c');
--> ERROR 42883: function length(unknown, unknown, unknown) does not exist
SELECT abs();
--> ERROR 42883: function abs() does not exist
SELECT abs('a'::text);
--> ERROR 42883: function abs(text) does not exist
SELECT abs(1, 2);
--> ERROR 42883: function abs(integer, integer) does not exist
SELECT round(1, 2, 3);
--> ERROR 42883: function round(integer, integer, integer) does not exist
SELECT round('x'::text);
--> ERROR 42883: function round(text) does not exist
SELECT substr('abc');
--> ERROR 42883: function substr(unknown) does not exist
SELECT substr(5, 1);
--> ERROR 42883: function substr(integer, integer) does not exist
SELECT substring('abc');
--> ERROR 42883: function substring(unknown) does not exist
SELECT now(1);
--> ERROR 42883: function now(integer) does not exist
SELECT replace('a', 'b');
--> ERROR 42883: function replace(unknown, unknown) does not exist
SELECT replace('a', 'b', 'c', 'd');
--> ERROR 42883: function replace(unknown, unknown, unknown, unknown) does not exist
SELECT split_part('a', 'b');
--> ERROR 42883: function split_part(unknown, unknown) does not exist
SELECT date_trunc('day');
--> ERROR 42883: function date_trunc(unknown) does not exist
SELECT date_trunc('day', 5);
--> ERROR 42883: function date_trunc(unknown, integer) does not exist
SELECT to_char(now());
--> ERROR 42883: function to_char(timestamp with time zone) does not exist
SELECT to_char(true, 'x');
--> ERROR 42883: function to_char(boolean, unknown) does not exist
SELECT md5(5);
--> ERROR 42883: function md5(integer) does not exist
SELECT md5();
--> ERROR 42883: function md5() does not exist
SELECT sum();
--> ERROR 42883: function sum() does not exist
SELECT sum(1, 2);
--> ERROR 42883: function sum(integer, integer) does not exist
SELECT sum('a'::text);
--> ERROR 42883: function sum(text) does not exist
SELECT avg(true);
--> ERROR 42883: function avg(boolean) does not exist
SELECT count(1, 2);
--> ERROR 42883: function count(integer, integer) does not exist
SELECT min();
--> ERROR 42883: function min() does not exist
SELECT max(1, 2);
--> ERROR 42883: function max(integer, integer) does not exist
SELECT string_agg('a');
--> ERROR 42883: function string_agg(unknown) does not exist
SELECT array_agg();
--> ERROR 42883: function array_agg() does not exist
SELECT array_agg(1, 2);
--> ERROR 42883: function array_agg(integer, integer) does not exist
SELECT bool_and(1);
--> ERROR 42883: function bool_and(integer) does not exist
SELECT array_length(5, 1);
--> ERROR 42883: function array_length(integer, integer) does not exist
SELECT cardinality('a'::text);
--> ERROR 42883: function cardinality(text) does not exist
SELECT unnest(5);
--> ERROR 42883: function unnest(integer) does not exist
SELECT generate_series(1);
--> ERROR 42883: function generate_series(integer) does not exist
SELECT generate_series('a'::text, 'b'::text);
--> ERROR 42883: function generate_series(text, text) does not exist
SELECT row_number();
--> ERROR 42809: window function row_number requires an OVER clause
SELECT row_number(1) OVER ();
--> ERROR 42883: function row_number(integer) does not exist
SELECT lag() OVER ();
--> ERROR 42883: function lag() does not exist
SELECT ntile() OVER ();
--> ERROR 42883: function ntile() does not exist
SELECT jsonb_set('{}', '{a}');
--> ERROR 42883: function jsonb_set(unknown, unknown) does not exist
SELECT json_build_object();
--> {}
SELECT random(1);
--> ERROR 42883: function random(integer) does not exist
SELECT power(2);
--> ERROR 42883: function power(integer) does not exist
SELECT power('a'::text, 2);
--> ERROR 42883: function power(text, integer) does not exist
SELECT sqrt('a'::text);
--> ERROR 42883: function sqrt(text) does not exist
SELECT concat();
--> ERROR 42883: function concat() does not exist
SELECT concat_ws();
--> ERROR 42883: function concat_ws() does not exist
SELECT format();
--> ERROR 42883: function format() does not exist
SELECT left('abc');
--> ERROR 42883: function left(unknown) does not exist
SELECT left('abc', 'x'::text);
--> ERROR 42883: function left(unknown, text) does not exist
SELECT lpad('a');
--> ERROR 42883: function lpad(unknown) does not exist
SELECT repeat('a');
--> ERROR 42883: function repeat(unknown) does not exist
SELECT repeat('a', 'b'::text);
--> ERROR 42883: function repeat(unknown, text) does not exist
SELECT date_part('day');
--> ERROR 42883: function date_part(unknown) does not exist
SELECT age();
--> ERROR 42883: function age() does not exist
SELECT age(5);
--> ERROR 42883: function age(integer) does not exist
SELECT nix(1, 'a', NULL, now());
--> ERROR 42883: function nix(integer, unknown, unknown, timestamp with time zone) does not exist
SELECT * FROM generate_series(1);
--> ERROR 42883: function generate_series(integer) does not exist
SELECT * FROM json_each();
--> ERROR 42883: function json_each() does not exist
SELECT * FROM unnest();
--> ERROR 42883: function unnest() does not exist
SELECT current_setting();
--> ERROR 42883: function current_setting() does not exist
SELECT nextval();
--> ERROR 42883: function nextval() does not exist
SELECT nextval(5, 6);
--> ERROR 42883: function nextval(integer, integer) does not exist
SELECT pg_typeof();
--> ERROR 42883: function pg_typeof() does not exist
SELECT to_date('2024');
--> ERROR 42883: function to_date(unknown) does not exist
SELECT regexp_replace('a', 'b');
--> ERROR 42883: function regexp_replace(unknown, unknown) does not exist
SELECT regexp_replace('a', 5, 'c');
--> ERROR 42883: function regexp_replace(unknown, integer, unknown) does not exist
SELECT starts_with('a');
--> ERROR 42883: function starts_with(unknown) does not exist
SELECT strpos('a');
--> ERROR 42883: function strpos(unknown) does not exist
SELECT chr('a'::text);
--> ERROR 42883: function chr(text) does not exist
SELECT ascii(5);
--> ERROR 42883: function ascii(integer) does not exist
SELECT encode('a');
--> ERROR 42883: function encode(unknown) does not exist
SELECT encode('a'::bytea);
--> ERROR 42883: function encode(bytea) does not exist
SELECT sha256(5);
--> ERROR 42883: function sha256(integer) does not exist
SELECT array_position(ARRAY[1], 'a'::text);
--> ERROR 42883: function array_position(integer[], text) does not exist
SELECT array_append(ARRAY[1], 'a'::text);
--> ERROR 42883: function array_append(integer[], text) does not exist
SELECT array_to_string(ARRAY[1]);
--> ERROR 42883: function array_to_string(integer[]) does not exist
SELECT string_to_array('a');
--> ERROR 42883: function string_to_array(unknown) does not exist
SELECT string_to_array(5, ',');
--> ERROR 42883: function string_to_array(integer, unknown) does not exist
CREATE TYPE mood AS ENUM ('sad', 'ok');
CREATE TABLE cf (id INTEGER, big BIGINT, small SMALLINT, name VARCHAR(10), body TEXT, price NUMERIC(8, 2), r REAL, dbl DOUBLE PRECISION, ok BOOLEAN, at TIMESTAMP, tz TIMESTAMPTZ, d DATE, t TIME, iv INTERVAL, doc JSON, docb JSONB, tags TEXT[], u UUID, m mood, raw BYTEA, ip INET, c CHAR(3));
INSERT INTO cf (id) VALUES (1);
SELECT nix(id, big, small, name, body, price, r, dbl, ok, at, tz, d, t, iv, doc, docb, tags, u, m, raw, ip, c) FROM cf;
--> ERROR 42883: function nix(integer, bigint, smallint, character varying, text, numeric, real, double precision, boolean, timestamp without time zone, timestamp with time zone, date, time without time zone, interval, json, jsonb, text[], uuid, mood, bytea, inet, character) does not exist
SELECT lower(name, body) FROM cf;
--> ERROR 42883: function lower(character varying, text) does not exist
SELECT lower(id + 1, id * 1.5, id || 'a', now(), 'a' || 'b', ok AND ok, id > 1) FROM cf;
--> ERROR 42883: function lower(integer, numeric, text, timestamp with time zone, text, boolean, boolean) does not exist
SELECT lower(sum(id), count(*), avg(id), max(name)) FROM cf;
--> ERROR 42883: function lower(bigint, bigint, numeric, text) does not exist
SELECT lower((SELECT id FROM cf), ARRAY[1, 2], ARRAY['a'], CASE WHEN ok THEN 1 END, coalesce(name, 'a')) FROM cf;
--> ERROR 42883: function lower(integer, integer[], text[], integer, character varying) does not exist
SELECT lower(ROW(1, 2), id) FROM cf;
--> ERROR 42883: function lower(record, integer) does not exist
CREATE FUNCTION twice(x INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT x * 2';
CREATE FUNCTION many(x INTEGER, y TEXT DEFAULT 'a') RETURNS INTEGER LANGUAGE sql AS 'SELECT x';
CREATE FUNCTION rowsof(x INTEGER) RETURNS SETOF INTEGER LANGUAGE sql AS 'SELECT x';
CREATE PROCEDURE doit(x INTEGER) LANGUAGE plpgsql AS $$ BEGIN END $$;
SELECT twice();
--> ERROR 42883: function twice() does not exist
SELECT twice(1, 2);
--> ERROR 42883: function twice(integer, integer) does not exist
SELECT twice(id, name) FROM cf;
--> ERROR 42883: function twice(integer, character varying) does not exist
SELECT twice('a'::text);
--> ERROR 42883: function twice(text) does not exist
SELECT twice(now());
--> ERROR 42883: function twice(timestamp with time zone) does not exist
SELECT many();
--> ERROR 42883: function many() does not exist
SELECT many(1);
--> 1
SELECT many(1, 'a', 3);
--> ERROR 42883: function many(integer, unknown, integer) does not exist
SELECT many(1, 2);
--> ERROR 42883: function many(integer, integer) does not exist
SELECT * FROM rowsof();
--> ERROR 42883: function rowsof() does not exist
SELECT * FROM rowsof(1, 2);
--> ERROR 42883: function rowsof(integer, integer) does not exist
SELECT * FROM cf, rowsof(cf.id, cf.name);
--> ERROR 42883: function rowsof(integer, character varying) does not exist
SELECT rowsof(1, now());
--> ERROR 42883: function rowsof(integer, timestamp with time zone) does not exist
CALL doit();
--> ERROR 42883: procedure doit() does not exist
CALL doit(1, 'a');
--> ERROR 42883: procedure doit(integer, unknown) does not exist
CALL nix(1, 'a');
--> ERROR 42883: procedure nix(integer, unknown) does not exist
SELECT twice(*);
--> ERROR 42883: function twice() does not exist
SELECT now(*);
--> ERROR 42809: now(*) specified, but now is not an aggregate function
SELECT count(*), sum(*) FROM cf;
--> ERROR 42883: function sum() does not exist
SELECT count(id, name) FROM cf;
--> ERROR 42883: function count(integer, character varying) does not exist
SELECT string_agg(name) FROM cf;
--> ERROR 42883: function string_agg(character varying) does not exist
INSERT INTO cf (id, name) VALUES (2, 'x');
SELECT lag(id, 1, 2, 3) OVER () FROM cf;
--> ERROR 42883: function lag(integer, integer, integer, integer) does not exist
SELECT ntile() OVER () FROM cf;
--> ERROR 42883: function ntile() does not exist
SELECT row_number(id) OVER () FROM cf;
--> ERROR 42883: function row_number(integer) does not exist
SELECT nix(id) OVER () FROM cf;
--> ERROR 42883: function nix(integer) does not exist
SELECT twice(id) OVER () FROM cf;
--> ERROR 42809: OVER specified, but twice is not a window function nor an aggregate function
SELECT lower(name) OVER () FROM cf;
--> ERROR 42809: OVER specified, but lower is not a window function nor an aggregate function
SELECT rowsof(id) OVER () FROM cf;
--> ERROR 42809: OVER specified, but rowsof is not a window function nor an aggregate function
SELECT mode(id) FROM cf;
--> ERROR 42809: WITHIN GROUP is required for ordered-set aggregate mode
SELECT percentile_cont(0.5, id) FROM cf;
--> ERROR 42809: WITHIN GROUP is required for ordered-set aggregate percentile_cont
SELECT percentile_cont(0.5, 0.6) WITHIN GROUP (ORDER BY id) FROM cf;
--> ERROR 42883: function percentile_cont(numeric, numeric, integer) does not exist
SELECT percentile_cont(1.5) WITHIN GROUP (ORDER BY id) FROM cf;
--> ERROR 22003: percentile value 1.5 is not between 0 and 1
SELECT sum(id) WITHIN GROUP (ORDER BY id) FROM cf;
--> ERROR 42883: function sum(integer, integer) does not exist
SELECT string_agg(name) WITHIN GROUP (ORDER BY name) FROM cf;
--> ERROR 42809: string_agg is not an ordered-set aggregate, so it cannot have WITHIN GROUP
SELECT max() WITHIN GROUP (ORDER BY id) FROM cf;
--> ERROR 42809: max is not an ordered-set aggregate, so it cannot have WITHIN GROUP
SELECT nix() WITHIN GROUP (ORDER BY id) FROM cf;
--> ERROR 42883: function nix(integer) does not exist
SELECT mode() WITHIN GROUP (ORDER BY id) OVER () FROM cf;
--> ERROR 0A000: OVER is not supported for ordered-set aggregate mode
SELECT lower(DISTINCT name) FROM cf;
--> ERROR 42809: DISTINCT specified, but lower is not an aggregate function
SELECT lower(name ORDER BY id) FROM cf;
--> ERROR 42809: ORDER BY specified, but lower is not an aggregate function
SELECT lower(name) FILTER (WHERE true) FROM cf;
--> ERROR 42809: FILTER specified, but lower is not an aggregate function
SELECT twice(DISTINCT id) FROM cf;
--> ERROR 42809: DISTINCT specified, but twice is not an aggregate function
SELECT max(id ORDER BY name) OVER () FROM cf;
--> ERROR 0A000: aggregate ORDER BY is not implemented for window functions
SELECT id FROM cf WHERE twice(id, 5) = 1;
--> ERROR 42883: function twice(integer, integer) does not exist
UPDATE cf SET id = twice(id, name);
--> ERROR 42883: function twice(integer, character varying) does not exist
DELETE FROM cf WHERE nix(id);
--> ERROR 42883: function nix(integer) does not exist
INSERT INTO cf (id) VALUES (nix(1));
--> ERROR 42883: function nix(integer) does not exist
INSERT INTO cf (id) SELECT nix(id) FROM cf;
--> ERROR 42883: function nix(integer) does not exist
WITH w AS (SELECT id AS a, name AS b FROM cf) SELECT nix(a, b) FROM w;
--> ERROR 42883: function nix(integer, character varying) does not exist
SELECT nix(s.a) FROM (SELECT price AS a FROM cf) s;
--> ERROR 42883: function nix(numeric) does not exist
SELECT nix(s.a) FROM (SELECT price * 2 AS a FROM cf) s JOIN cf ON nix(s.a);
--> ERROR 42883: function nix(numeric) does not exist
CREATE VIEW cv AS SELECT nix(id) FROM cf;
--> ERROR 42883: function nix(integer) does not exist
CREATE TABLE ct AS SELECT nix(id) FROM cf;
--> ERROR 42883: function nix(integer) does not exist
CREATE TABLE ct (id INTEGER, CHECK (nix(id)));
--> ERROR 42883: function nix(integer) does not exist
CREATE TABLE ct (id INTEGER, CHECK (lower(id, id)));
--> ERROR 42883: function lower(integer, integer) does not exist
CREATE TABLE ct (id INTEGER DEFAULT nix(5));
--> ERROR 42883: function nix(integer) does not exist
CREATE TABLE ct (id INTEGER DEFAULT lower('a', 5));
--> ERROR 42883: function lower(unknown, integer) does not exist
CREATE TABLE ct (id INTEGER, b INTEGER GENERATED ALWAYS AS (nix(id)) STORED);
--> ERROR 42883: function nix(integer) does not exist
CREATE INDEX ON cf (nix(id));
--> ERROR 42883: function nix(integer) does not exist
CREATE INDEX ON cf (lower(id, 5));
--> ERROR 42883: function lower(integer, integer) does not exist
CREATE INDEX ON cf (id) WHERE nix(id);
--> ERROR 42883: function nix(integer) does not exist
ALTER TABLE cf ALTER COLUMN id TYPE TEXT USING nix(id);
--> ERROR 42883: function nix(integer) does not exist
EXPLAIN SELECT nix(id) FROM cf;
--> ERROR 42883: function nix(integer) does not exist
SELECT cf.id FROM cf z;
--> ERROR 42P01: invalid reference to FROM-clause entry for table "cf"
SELECT cf.* FROM cf z;
--> ERROR 42P01: invalid reference to FROM-clause entry for table "cf"
SELECT zz.id FROM cf z;
--> ERROR 42P01: missing FROM-clause entry for table "zz"
SELECT (SELECT cf.id) FROM cf z;
--> ERROR 42P01: invalid reference to FROM-clause entry for table "cf"
SELECT unnest(5);
--> ERROR 42883: function unnest(integer) does not exist
SELECT * FROM unnest(5);
--> ERROR 42883: function unnest(integer) does not exist
SELECT * FROM generate_series('a'::text, 'b'::text);
--> ERROR 42883: function generate_series(text, text) does not exist
SELECT age(5);
--> ERROR 42883: function age(integer) does not exist
SELECT array_append(ARRAY[1], 'a'::text);
--> ERROR 42883: function array_append(integer[], text) does not exist
SELECT array_position(ARRAY[1], 'a'::text);
--> ERROR 42883: function array_position(integer[], text) does not exist
SELECT id IN (SELECT id, name FROM cf) FROM cf;
--> ERROR 42601: subquery has too many columns
SELECT (id, name) IN (SELECT id FROM cf) FROM cf;
--> ERROR 42601: subquery has too few columns
SELECT 1 INTERSECT SELECT 1, 2;
--> ERROR 42601: each INTERSECT query must have the same number of columns
SELECT 1 EXCEPT ALL SELECT 1, 2;
--> ERROR 42601: each EXCEPT query must have the same number of columns
SELECT ARRAY(SELECT 1, 2);
--> ERROR 42601: subquery must return only one column
SELECT pg_get_userbyid();
--> ERROR 42883: function pg_get_userbyid() does not exist
SELECT pg_get_constraintdef('a'::text, 5, 6);
--> ERROR 42883: function pg_get_constraintdef(text, integer, integer) does not exist
SELECT format_type(5);
--> ERROR 42883: function format_type(integer) does not exist
SELECT nextval();
--> ERROR 42883: function nextval() does not exist
SELECT setval('a');
--> ERROR 42883: function setval(unknown) does not exist

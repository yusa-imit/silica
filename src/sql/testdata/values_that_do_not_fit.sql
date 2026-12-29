SELECT 'abc'::int;
--> ERROR 22P02: invalid input syntax for type integer: "abc"
SELECT 'abc'::smallint;
--> ERROR 22P02: invalid input syntax for type smallint: "abc"
SELECT 'abc'::bigint;
--> ERROR 22P02: invalid input syntax for type bigint: "abc"
SELECT '99999999999'::int;
--> ERROR 22003: value "99999999999" is out of range for type integer
SELECT '99999'::smallint;
--> ERROR 22003: value "99999" is out of range for type smallint
SELECT '99999999999999999999'::bigint;
--> ERROR 22003: value "99999999999999999999" is out of range for type bigint
SELECT 99999999999::int;
--> ERROR 22003: integer out of range
SELECT 99999::smallint;
--> ERROR 22003: smallint out of range
SELECT 1e30::bigint;
--> ERROR 22003: bigint out of range
SELECT 1e30::float8::bigint;
--> ERROR 22003: bigint out of range
SELECT 'x'::numeric;
--> ERROR 22P02: invalid input syntax for type numeric: "x"
SELECT 'x'::float8;
--> ERROR 22P02: invalid input syntax for type double precision: "x"
SELECT 'x'::real;
--> ERROR 22P02: invalid input syntax for type real: "x"
SELECT '1e999'::float8;
--> ERROR 22003: "1e999" is out of range for type double precision
SELECT 1234.5::numeric(5,2);
--> ERROR 22003: numeric field overflow
SELECT '1234.5'::numeric(5,2);
--> ERROR 22003: numeric field overflow
SELECT 'x'::boolean;
--> ERROR 22P02: invalid input syntax for type boolean: "x"
SELECT 'x'::date;
--> ERROR 22007: invalid input syntax for type date: "x"
SELECT '2024-13-01'::date;
--> ERROR 22008: date/time field value out of range: "2024-13-01"
SELECT '2024-02-30'::date;
--> ERROR 22008: date/time field value out of range: "2024-02-30"
SELECT 'x'::time;
--> ERROR 22007: invalid input syntax for type time: "x"
SELECT '25:00'::time;
--> ERROR 22008: date/time field value out of range: "25:00"
SELECT 'x'::timestamp;
--> ERROR 22007: invalid input syntax for type timestamp: "x"
SELECT 'x'::timestamptz;
--> ERROR 22007: invalid input syntax for type timestamp with time zone: "x"
SELECT '2024-01-01 25:00'::timestamp;
--> ERROR 22008: date/time field value out of range: "2024-01-01 25:00"
SELECT '2024-01-01 10:00 Nix/Nowhere'::timestamptz;
--> ERROR 22023: time zone "nix/nowhere" not recognized
SELECT 'x'::interval;
--> ERROR 22007: invalid input syntax for type interval: "x"
SELECT 'x'::uuid;
--> ERROR 22P02: invalid input syntax for type uuid: "x"
SELECT 'x'::json;
--> ERROR 22P02: invalid input syntax for type json
SELECT '{"a":}'::jsonb;
--> ERROR 22P02: invalid input syntax for type json
SELECT '\xzz'::bytea;
--> ERROR 22023: invalid hexadecimal digit: "z"
SELECT '\x1'::bytea;
--> ERROR 22023: invalid hexadecimal data: odd number of digits
SELECT '\8'::bytea;
--> ERROR 22P02: invalid input syntax for type bytea
SELECT '{1,x}'::int[];
--> ERROR 22P02: invalid input syntax for type integer: "x"
SELECT '{1,2'::int[];
--> ERROR 22P02: malformed array literal: "{1,2"
SELECT 'x'::int[];
--> ERROR 22P02: malformed array literal: "x"
SELECT 'a b'::tsquery;
--> ERROR 42601: syntax error in tsquery: "a b"
SELECT ''''::tsvector;
--> ERROR 42601: syntax error in tsvector: "'"
SELECT 'x'::inet;
--> ERROR 22P02: invalid input syntax for type inet: "x"
SELECT '10.0.0.1/8'::cidr;
--> ERROR 22P02: invalid cidr value: "10.0.0.1/8"
CREATE TYPE mood AS ENUM ('ok');
SELECT 'x'::mood;
--> ERROR 22P02: invalid input value for enum mood: "x"
SELECT '"a"'::jsonb::int;
--> ERROR 22023: cannot cast jsonb string to type integer
SELECT '[1]'::jsonb::int;
--> ERROR 22023: cannot cast jsonb array to type integer
SELECT '{}'::jsonb::boolean;
--> ERROR 22023: cannot cast jsonb object to type boolean
SELECT 'null'::jsonb::numeric;
--> ERROR 22023: cannot cast jsonb null to type numeric
SELECT 'true'::jsonb::int;
--> ERROR 22023: cannot cast jsonb boolean to type integer
SELECT true::date;
--> ERROR 42846: cannot cast type boolean to date
SELECT 1::date;
--> ERROR 42846: cannot cast type integer to date
SELECT now()::int;
--> ERROR 42846: cannot cast type timestamp with time zone to integer
SELECT ARRAY[1]::int;
--> ERROR 42846: cannot cast type integer[] to integer
SELECT 1::int[];
--> ERROR 42846: cannot cast type integer to integer[]
SELECT 1::uuid;
--> ERROR 42846: cannot cast type integer to uuid
SELECT '2024-01-01'::date::boolean;
--> ERROR 42846: cannot cast type date to boolean
SELECT 1.5::boolean;
--> ERROR 42846: cannot cast type numeric to boolean
SELECT 2::boolean, true::int;
--> t|1
SELECT x::int FROM (VALUES ('abc')) t(x);
--> ERROR 22P02: invalid input syntax for type integer: "abc"
SELECT (x || 'c')::int FROM (VALUES ('abc')) t(x);
--> ERROR 22P02: invalid input syntax for type integer: "abcc"
CREATE TABLE t (i int, s smallint, v varchar(3), c char(3), n numeric(5,2), d date, b boolean, u uuid, a int[], j json, m mood, r real, ts timestamp);
INSERT INTO t (i) VALUES ('abc');
--> ERROR 22P02: invalid input syntax for type integer: "abc"
INSERT INTO t (i) VALUES (99999999999);
--> ERROR 22003: integer out of range
INSERT INTO t (i) VALUES ('99999999999');
--> ERROR 22003: value "99999999999" is out of range for type integer
INSERT INTO t (s) VALUES (99999);
--> ERROR 22003: smallint out of range
INSERT INTO t (v) VALUES ('abcd');
--> ERROR 22001: value too long for type character varying(3)
INSERT INTO t (c) VALUES ('abcd');
--> ERROR 22001: value too long for type character(3)
INSERT INTO t (n) VALUES (12345);
--> ERROR 22003: numeric field overflow
INSERT INTO t (d) VALUES ('x');
--> ERROR 22007: invalid input syntax for type date: "x"
INSERT INTO t (d) VALUES (5);
--> ERROR 42804: column "d" is of type date but expression is of type integer
INSERT INTO t (b) VALUES (1);
--> ERROR 42804: column "b" is of type boolean but expression is of type integer
INSERT INTO t (b) VALUES ('x');
--> ERROR 22P02: invalid input syntax for type boolean: "x"
INSERT INTO t (u) VALUES ('x');
--> ERROR 22P02: invalid input syntax for type uuid: "x"
INSERT INTO t (u) VALUES (5);
--> ERROR 42804: column "u" is of type uuid but expression is of type integer
INSERT INTO t (a) VALUES ('x');
--> ERROR 22P02: malformed array literal: "x"
INSERT INTO t (a) VALUES (5);
--> ERROR 42804: column "a" is of type integer[] but expression is of type integer
INSERT INTO t (j) VALUES ('x');
--> ERROR 22P02: invalid input syntax for type json
INSERT INTO t (j) VALUES (5);
--> ERROR 42804: column "j" is of type json but expression is of type integer
INSERT INTO t (m) VALUES ('x');
--> ERROR 22P02: invalid input value for enum mood: "x"
INSERT INTO t (m) VALUES (5);
--> ERROR 42804: column "m" is of type mood but expression is of type integer
INSERT INTO t (r) VALUES ('x');
--> ERROR 22P02: invalid input syntax for type real: "x"
INSERT INTO t (ts) VALUES ('x');
--> ERROR 22007: invalid input syntax for type timestamp: "x"
INSERT INTO t (i) VALUES (true);
--> ERROR 42804: column "i" is of type integer but expression is of type boolean
INSERT INTO t (i) VALUES (now());
--> ERROR 42804: column "i" is of type integer but expression is of type timestamp with time zone
INSERT INTO t (i) SELECT 'abc';
--> ERROR 22P02: invalid input syntax for type integer: "abc"
UPDATE t SET i = 'abc';
--> ERROR 22P02: invalid input syntax for type integer: "abc"
UPDATE t SET i = true;
--> ERROR 42804: column "i" is of type integer but expression is of type boolean
SELECT i FROM t WHERE i = 'abc';
--> ERROR 22P02: invalid input syntax for type integer: "abc"
SELECT i FROM t WHERE d > 'abc';
--> ERROR 22007: invalid input syntax for type date: "abc"
SELECT i FROM t WHERE i IN ('a');
--> ERROR 22P02: invalid input syntax for type integer: "a"
SELECT 5 + 'a';
--> ERROR 22P02: invalid input syntax for type integer: "a"
SELECT now() + 'a';
--> ERROR 22007: invalid input syntax for type interval: "a"
SELECT 1/0;
--> ERROR 22012: division by zero
SELECT 9223372036854775807 + 1;
--> ERROR 22003: bigint out of range
SELECT 1e308::float8 * 10;
--> ERROR 22003: value out of range: overflow
SELECT date '2024-01-01' + 2147483647;
--> ERROR 22008: date out of range
SELECT 5 / 0;
--> ERROR 22012: division by zero
SELECT x::int FROM (VALUES (1, 'a')) t(i, x) WHERE i = 'z';
--> ERROR 22P02: invalid input syntax for type integer: "z"
SELECT (1 + 'x')::text;
--> ERROR 22P02: invalid input syntax for type integer: "x"
DROP TABLE t;
CREATE TABLE t (id INTEGER, name TEXT, at DATE, b BOOLEAN, big BIGINT, v VARCHAR(5), r REAL, d DOUBLE PRECISION, a INT[], u UUID, ts TIMESTAMP, j JSONB);
INSERT INTO t VALUES (1, 'x', '2024-01-01', true, 5, 'v', 1.5, 2.5, '{1}', NULL, now(), '{}');
SELECT 1 FROM t WHERE at = 5;
--> ERROR 42883: operator does not exist: date = integer
SELECT 1 FROM t WHERE name = 1;
--> ERROR 42883: operator does not exist: text = integer
SELECT 1 FROM t WHERE v < 1;
--> ERROR 42883: operator does not exist: character varying < integer
SELECT 1 FROM t WHERE big = name;
--> ERROR 42883: operator does not exist: bigint = text
SELECT 1 FROM t WHERE name IN (1, 2);
--> ERROR 42883: operator does not exist: text = integer
SELECT 1 FROM t WHERE at BETWEEN 1 AND 2;
--> ERROR 42883: operator does not exist: date >= integer
SELECT 1 FROM t WHERE id;
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
SELECT 1 FROM t WHERE name;
--> ERROR 42804: argument of WHERE must be type boolean, not type text
SELECT 1 FROM t WHERE id AND b;
--> ERROR 42804: argument of AND must be type boolean, not type integer
SELECT 1 FROM t WHERE NOT id;
--> ERROR 42804: argument of NOT must be type boolean, not type integer
SELECT 1 FROM t GROUP BY id HAVING id;
--> ERROR 42804: argument of HAVING must be type boolean, not type integer
SELECT 1 FROM t JOIN t AS q ON t.id;
--> ERROR 42804: argument of JOIN/ON must be type boolean, not type integer
SELECT CASE WHEN id THEN 1 END FROM t;
--> ERROR 42804: argument of CASE/WHEN must be type boolean, not type integer
SELECT CASE id WHEN 'x'::text THEN 1 END FROM t;
--> ERROR 42883: operator does not exist: integer = text
SELECT count(*) FILTER (WHERE id) FROM t;
--> ERROR 42804: argument of FILTER must be type boolean, not type integer
SELECT 1 FROM t JOIN (SELECT 'x'::text AS id) AS q USING (id);
--> ERROR 42883: operator does not exist: integer = text
SELECT name * 2 FROM t;
--> ERROR 42883: operator does not exist: text * integer
SELECT name + 1 FROM t;
--> ERROR 42883: operator does not exist: text + integer
SELECT v - 1 FROM t;
--> ERROR 42883: operator does not exist: character varying - integer
SELECT b + 1 FROM t;
--> ERROR 42883: operator does not exist: boolean + integer
SELECT u = 5 FROM t;
--> ERROR 42883: operator does not exist: uuid = integer
SELECT 1 FROM t WHERE u = id;
--> ERROR 42883: operator does not exist: uuid = integer
SELECT at + at FROM t;
--> ERROR 42883: operator does not exist: date + date
SELECT at * 2 FROM t;
--> ERROR 42883: operator does not exist: date * integer
SELECT ts = 5 FROM t;
--> ERROR 42883: operator does not exist: timestamp without time zone = integer
SELECT d = name FROM t;
--> ERROR 42883: operator does not exist: double precision = text
SELECT r = b FROM t;
--> ERROR 42883: operator does not exist: real = boolean
SELECT id = (SELECT 'x'::text) FROM t;
--> ERROR 42883: operator does not exist: integer = text
SELECT id IN (SELECT name FROM t) FROM t;
--> ERROR 42883: operator does not exist: integer = text
SELECT id = ANY (ARRAY(SELECT name FROM t)) FROM t;
--> ERROR 42883: operator does not exist: integer = text
SELECT id & 1.5 FROM t;
--> ERROR 42883: operator does not exist: integer & numeric
SELECT upper(name) = 1 FROM t;
--> ERROR 42883: operator does not exist: text = integer
SELECT length(name) = 'x'::text FROM t;
--> ERROR 42883: operator does not exist: integer = text
SELECT id IS DISTINCT FROM name FROM t;
--> ERROR 42883: operator does not exist: integer = text
SELECT j = 1 FROM t;
--> ERROR 42883: operator does not exist: jsonb = integer
SELECT a = 1 FROM t;
--> ERROR 42883: operator does not exist: integer[] = integer
SELECT now() = 1;
--> ERROR 42883: operator does not exist: timestamp with time zone = integer
SELECT -name FROM t;
--> ERROR 42883: operator does not exist: - text
SELECT name || 1 FROM t;
--> x1
SELECT id || id FROM t;
--> ERROR 42883: operator does not exist: integer || integer
SELECT id LIKE 'x' FROM t;
--> ERROR 42883: operator does not exist: integer ~~ unknown
CREATE TABLE c (id INTEGER CHECK (id));
--> ERROR 42804: argument of CHECK must be type boolean, not type integer
CREATE INDEX i ON t (id) WHERE id;
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
INSERT INTO t (id) VALUES (true);
--> ERROR 42804: column "id" is of type integer but expression is of type boolean
INSERT INTO t (at) VALUES (1);
--> ERROR 42804: column "at" is of type date but expression is of type integer
UPDATE t SET id = b;
--> ERROR 42804: column "id" is of type integer but expression is of type boolean
UPDATE t SET at = 5;
--> ERROR 42804: column "at" is of type date but expression is of type integer
CREATE TABLE b (x BYTEA, e JSONB);
INSERT INTO b VALUES (decode('ab', 'escape'), NULL);
SELECT e LIKE 'a%' FROM b;
--> ERROR 42883: operator does not exist: jsonb ~~ unknown

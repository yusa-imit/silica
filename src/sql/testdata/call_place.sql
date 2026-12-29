CREATE TABLE t (id int, name text, d date);
INSERT INTO t VALUES (1, 'a', '2024-01-01'), (2, 'b', NULL);
SELECT * FROM t WHERE count(*) > 1;
--> ERROR 42803: aggregate functions are not allowed in WHERE
SELECT * FROM t JOIN t u ON count(*) > 1;
--> ERROR 42803: aggregate functions are not allowed in JOIN conditions
SELECT count(*) FROM t GROUP BY count(*);
--> ERROR 42803: aggregate functions are not allowed in GROUP BY
SELECT count(sum(id)) FROM t;
--> ERROR 42803: aggregate function calls cannot be nested
SELECT count(row_number() OVER ()) FROM t;
--> ERROR 42803: aggregate function calls cannot contain window function calls
SELECT row_number() OVER (ORDER BY row_number() OVER ()) FROM t;
--> ERROR 42P20: window functions are not allowed in window definitions
SELECT * FROM t WHERE row_number() OVER () = 1;
--> ERROR 42P20: window functions are not allowed in WHERE
SELECT * FROM t JOIN t u ON row_number() OVER () = 1;
--> ERROR 42P20: window functions are not allowed in JOIN conditions
SELECT count(*) FROM t GROUP BY row_number() OVER ();
--> ERROR 42P20: window functions are not allowed in GROUP BY
SELECT count(*) FROM t HAVING row_number() OVER () = 1;
--> ERROR 42P20: window functions are not allowed in HAVING
SELECT * FROM t LIMIT count(*);
--> ERROR 42803: aggregate functions are not allowed in LIMIT
SELECT * FROM t LIMIT row_number() OVER ();
--> ERROR 42P20: window functions are not allowed in LIMIT
INSERT INTO t VALUES (count(*));
--> ERROR 42803: aggregate functions are not allowed in VALUES
UPDATE t SET id = count(*);
--> ERROR 42803: aggregate functions are not allowed in UPDATE
UPDATE t SET id = row_number() OVER ();
--> ERROR 42P20: window functions are not allowed in UPDATE
UPDATE t SET id = 1 WHERE count(*) = 1;
--> ERROR 42803: aggregate functions are not allowed in WHERE
DELETE FROM t WHERE sum(id) = 1;
--> ERROR 42803: aggregate functions are not allowed in WHERE
DELETE FROM t RETURNING count(*);
--> ERROR 42803: aggregate functions are not allowed in RETURNING
DELETE FROM t WHERE false RETURNING row_number() OVER ();
--> ERROR 42P20: window functions are not allowed in RETURNING
SELECT * FROM t WHERE generate_series(1, 2) = 1;
--> ERROR 0A000: set-returning functions are not allowed in WHERE
SELECT count(*) FROM t HAVING generate_series(1, 2) = 1;
--> ERROR 0A000: set-returning functions are not allowed in HAVING
SELECT CASE WHEN true THEN generate_series(1, 2) END;
--> ERROR 0A000: set-returning functions are not allowed in CASE
SELECT coalesce(generate_series(1, 2), 1);
--> ERROR 0A000: set-returning functions are not allowed in COALESCE
SELECT * FROM t LIMIT generate_series(1, 2);
--> ERROR 0A000: set-returning functions are not allowed in LIMIT
SELECT sum(generate_series(1, 2));
--> ERROR 0A000: aggregate function calls cannot contain set-returning function calls
UPDATE t SET id = generate_series(1, 2);
--> ERROR 0A000: set-returning functions are not allowed in UPDATE
SELECT count(*) FILTER (WHERE count(*) > 1) FROM t;
--> ERROR 42803: aggregate functions are not allowed in FILTER
SELECT lower(name) FILTER (WHERE true) FROM t;
--> ERROR 42809: FILTER specified, but lower is not an aggregate function
SELECT lower(DISTINCT name) FROM t;
--> ERROR 42809: DISTINCT specified, but lower is not an aggregate function
SELECT lower(name ORDER BY id) FROM t;
--> ERROR 42809: ORDER BY specified, but lower is not an aggregate function
SELECT lower(name) OVER () FROM t;
--> ERROR 42809: OVER specified, but lower is not a window function nor an aggregate function
SELECT row_number() FROM t;
--> ERROR 42809: window function row_number requires an OVER clause
SELECT row_number() FILTER (WHERE true) OVER () FROM t;
--> ERROR 0A000: FILTER is not implemented for non-aggregate window functions
SELECT count(DISTINCT id) OVER () FROM t;
--> ERROR 0A000: DISTINCT is not implemented for window functions
SELECT string_agg(name, ',' ORDER BY id) OVER () FROM t;
--> ERROR 0A000: aggregate ORDER BY is not implemented for window functions
SELECT percentile_cont(0.5) FROM t;
--> ERROR 42883: function percentile_cont(numeric) does not exist
SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY name) FROM t;
--> ERROR 42883: function percentile_cont(numeric, text) does not exist
SELECT sum(id) WITHIN GROUP (ORDER BY id) FROM t;
--> ERROR 42883: function sum(integer, integer) does not exist
SELECT lower(name) WITHIN GROUP (ORDER BY id) FROM t;
--> ERROR 42883: function lower(text, integer) does not exist
SELECT mode() FROM t;
--> ERROR 42883: function mode() does not exist
SELECT mode() WITHIN GROUP (ORDER BY id) OVER () FROM t;
--> ERROR 0A000: OVER is not supported for ordered-set aggregate mode
SELECT sum(*) FROM t;
--> ERROR 42883: function sum() does not exist
SELECT lower(*) FROM t;
--> ERROR 42883: function lower() does not exist
SELECT id, count(*) FROM t;
--> ERROR 42803: column "t.id" must appear in the GROUP BY clause or be used in an aggregate function
SELECT id, count(*) FROM t GROUP BY name;
--> ERROR 42803: column "t.id" must appear in the GROUP BY clause or be used in an aggregate function
SELECT name FROM t GROUP BY id;
--> ERROR 42803: column "t.name" must appear in the GROUP BY clause or be used in an aggregate function
SELECT name FROM t ORDER BY count(*);
--> ERROR 42803: column "t.name" must appear in the GROUP BY clause or be used in an aggregate function
SELECT count(*) FROM t ORDER BY id;
--> ERROR 42803: column "t.id" must appear in the GROUP BY clause or be used in an aggregate function
SELECT id FROM t HAVING id > 1;
--> ERROR 42803: column "t.id" must appear in the GROUP BY clause or be used in an aggregate function
SELECT DISTINCT name FROM t ORDER BY id;
--> ERROR 42P10: for SELECT DISTINCT, ORDER BY expressions must appear in select list
SELECT DISTINCT ON (name) name FROM t ORDER BY id;
--> ERROR 42P10: SELECT DISTINCT ON expressions must match initial ORDER BY expressions
SELECT id AS x FROM t WHERE x = 1;
--> ERROR 42703: column "x" does not exist
SELECT id FROM t ORDER BY 5;
--> ERROR 42P10: ORDER BY position 5 is not in select list
SELECT id FROM t GROUP BY 5;
--> ERROR 42P10: GROUP BY position 5 is not in select list
SELECT id FROM t GROUP BY 'a';
--> ERROR 42601: non-integer constant in GROUP BY
SELECT id FROM t ORDER BY 'a';
--> ERROR 42601: non-integer constant in ORDER BY
SELECT grouping(id) FROM t;
--> ERROR 42803: arguments to GROUPING must be grouping expressions of the associated query level
SELECT grouping(name) FROM t GROUP BY id;
--> ERROR 42803: arguments to GROUPING must be grouping expressions of the associated query level
CREATE TABLE c (id int CHECK (count(*) > 1));
--> ERROR 42803: aggregate functions are not allowed in check constraints
CREATE TABLE c (id int CHECK (row_number() OVER () > 1));
--> ERROR 42P20: window functions are not allowed in check constraints
CREATE TABLE c (id int CHECK (generate_series(1, 2) > 1));
--> ERROR 0A000: set-returning functions are not allowed in check constraints
CREATE TABLE c (id int CHECK ((SELECT 1) > 1));
--> ERROR 0A000: cannot use subquery in check constraint
CREATE TABLE c (id int DEFAULT count(*));
--> ERROR 42803: aggregate functions are not allowed in DEFAULT expressions
CREATE TABLE c (id int DEFAULT (SELECT 1));
--> ERROR 0A000: cannot use subquery in DEFAULT expression
CREATE TABLE c (id int DEFAULT id);
--> ERROR 0A000: cannot use column reference in DEFAULT expression
CREATE TABLE c (a int, id int GENERATED ALWAYS AS (count(*)) STORED);
--> ERROR 42803: aggregate functions are not allowed in column generation expressions
CREATE TABLE c (a int, id int GENERATED ALWAYS AS ((SELECT 1)) STORED);
--> ERROR 0A000: cannot use subquery in column generation expression
CREATE TABLE c (a int, id int GENERATED ALWAYS AS (random()) STORED);
--> ERROR 42P17: generation expression is not immutable
CREATE INDEX ON t ((count(*)));
--> ERROR 42803: aggregate functions are not allowed in index expressions
CREATE INDEX ON t (id) WHERE count(*) > 1;
--> ERROR 42803: aggregate functions are not allowed in index predicates
CREATE INDEX ON t ((random()));
--> ERROR 42P17: functions in index expression must be marked IMMUTABLE
CREATE INDEX ON t (id) WHERE now() > d;
--> ERROR 42P17: functions in index predicate must be marked IMMUTABLE
SELECT count(*) OVER w FROM t;
--> ERROR 42704: window "w" does not exist
SELECT count(*) OVER (w) FROM t;
--> ERROR 42704: window "w" does not exist
SELECT count(*) OVER w FROM t WINDOW w AS (), w AS ();
--> ERROR 42P20: window "w" is already defined
SELECT array(SELECT id, name FROM t);
--> ERROR 42601: subquery must return only one column
SELECT (SELECT id, name FROM t);
--> ERROR 42601: subquery must return only one column
SELECT (SELECT id FROM t);
--> ERROR 21000: more than one row returned by a subquery used as an expression
SELECT id FROM t WHERE id = (SELECT id FROM t);
--> ERROR 21000: more than one row returned by a subquery used as an expression
SELECT id IN (SELECT id, name FROM t) FROM t;
--> ERROR 42601: subquery has too many columns
SELECT id FROM t UNION SELECT id, name FROM t;
--> ERROR 42601: each UNION query must have the same number of columns
VALUES (1), (1, 2);
--> ERROR 42601: VALUES lists must all be the same length
SELECT * FROM t LIMIT -1;
--> ERROR 2201W: LIMIT must not be negative
SELECT * FROM t OFFSET -1;
--> ERROR 2201X: OFFSET must not be negative
SELECT 1 WHERE 5;
--> ERROR 42804: argument of WHERE must be type boolean, not type integer
SELECT 1 WHERE 'a';
--> ERROR 22P02: invalid input syntax for type boolean: "a"
SELECT NOT 5;
--> ERROR 42804: argument of NOT must be type boolean, not type integer
SELECT 1 AND true;
--> ERROR 42804: argument of AND must be type boolean, not type integer
SELECT CASE WHEN 5 THEN 1 END;
--> ERROR 42804: argument of CASE/WHEN must be type boolean, not type integer
SELECT * FROM t, t;
--> ERROR 42712: table name "t" specified more than once
SELECT * FROM t a, t a;
--> ERROR 42712: table name "a" specified more than once
SELECT b.id FROM t a;
--> ERROR 42P01: missing FROM-clause entry for table "b"
SELECT t.id FROM t a;
--> ERROR 42P01: invalid reference to FROM-clause entry for table "t"
SELECT id FROM t a, t b;
--> ERROR 42702: column reference "id" is ambiguous
SELECT nix FROM t;
--> ERROR 42703: column "nix" does not exist
SELECT t.nix FROM t;
--> ERROR 42703: column t.nix does not exist
SELECT nix.id FROM t;
--> ERROR 42P01: missing FROM-clause entry for table "nix"
SELECT * FROM nix;
--> ERROR 42P01: relation "nix" does not exist
INSERT INTO t (id, id) VALUES (1, 2);
--> ERROR 42701: column "id" specified more than once
INSERT INTO t (nix) VALUES (1);
--> ERROR 42703: column "nix" of relation "t" does not exist
INSERT INTO t (id) VALUES (1, 2);
--> ERROR 42601: INSERT has more expressions than target columns
INSERT INTO t (id, name) VALUES (1);
--> ERROR 42601: INSERT has more target columns than expressions
UPDATE t SET nix = 1;
--> ERROR 42703: column "nix" of relation "t" does not exist
UPDATE t SET id = 1, id = 2;
--> ERROR 42601: multiple assignments to same column "id"

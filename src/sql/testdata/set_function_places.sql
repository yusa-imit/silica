-- Functions that give rows in joins, views, changes and other places.
CREATE TABLE users (id int primary key, name text, age int);
INSERT INTO users VALUES (1,'ann',30),(2,'bob',20),(3,'cat',NULL);
CREATE TABLE calls (n int);
CREATE FUNCTION noisy(n int) RETURNS SETOF int LANGUAGE plpgsql AS $$ BEGIN INSERT INTO calls VALUES (n); FOR i IN 1..n LOOP RETURN NEXT i; END LOOP; END $$;
SELECT u.id, x FROM users u, noisy(2) x ORDER BY 1, 2;
--> 1|1
--> 1|2
--> 2|1
--> 2|2
--> 3|1
--> 3|2
SELECT count(*) FROM calls;
--> 1
SELECT u.id, x FROM users u JOIN noisy(3) x ON x = u.id ORDER BY 1, 2;
--> 1|1
--> 2|2
--> 3|3
SELECT count(*) FROM calls;
--> 2
SELECT u.id, x FROM users u LEFT JOIN noisy(1) x ON x = u.id ORDER BY 1, 2;
--> 1|1
--> 2|NULL
--> 3|NULL
SELECT count(*) FROM calls;
--> 3
SELECT u.id, x FROM users u, noisy(u.id) x ORDER BY 1, 2;
--> 1|1
--> 2|1
--> 2|2
--> 3|1
--> 3|2
--> 3|3
SELECT count(*) FROM calls;
--> 6
SELECT id FROM users WHERE id IN (SELECT noisy(2)) ORDER BY 1;
--> 1
--> 2
SELECT count(*) FROM calls;
--> 7
SELECT id, (SELECT sum(x) FROM noisy(id) x) FROM users ORDER BY id;
--> 1|1
--> 2|3
--> 3|6
SELECT count(*) FROM calls;
--> 10
CREATE FUNCTION range2(a int, b int) RETURNS TABLE(n int, sq int) LANGUAGE sql IMMUTABLE AS $$ SELECT i, i * i FROM generate_series(a, b) i $$;
SELECT * FROM range2(1, 3) r1, range2(r1.n, 3) r2;
--> 1|1|1|1
--> 1|1|2|4
--> 1|1|3|9
--> 2|4|2|4
--> 2|4|3|9
--> 3|9|3|9
SELECT n, sum(sq) FROM range2(1, 4) GROUP BY n HAVING sum(sq) > 3 ORDER BY n DESC;
--> 4|16
--> 3|9
--> 2|4
SELECT * FROM range2(1, 100) LIMIT 2;
--> 1|1
--> 2|4
SELECT max(n) FROM range2(1, 1000);
--> 1000
SELECT DISTINCT (range2(1,3)).n % 2 AS odd ORDER BY 1;
--> 0
--> 1
SELECT range2(1,2) ORDER BY 1 DESC;
--> (2,4)
--> (1,1)
SELECT id, (range2(1, id)).* FROM users ORDER BY id, n;
--> 1|1|1
--> 2|1|1
--> 2|2|4
--> 3|1|1
--> 3|2|4
--> 3|3|9
SELECT (r).n + 1, (r).sq FROM (SELECT range2(1,2) AS r) q;
--> 2|1
--> 3|4
SELECT r.n FROM (SELECT range2(1,2) AS r) q;
--> ERROR 42P01: missing FROM-clause entry for table "r"
SELECT (r).nothing FROM (SELECT range2(1,2) AS r) q;
--> ERROR 42703: could not identify column "nothing" in record data type
SELECT (range2(1,2)).nothing;
--> ERROR 42703: could not identify column "nothing" in record data type
SELECT to_json(r) FROM range2(1, 2) r;
--> {"n":1,"sq":1}
--> {"n":2,"sq":4}
SELECT json_agg(r) FROM range2(1, 2) r;
--> [{"n":1,"sq":1}, 
-->  {"n":2,"sq":4}]
SELECT row_to_json(range2(1, 2));
--> {"n":1,"sq":1}
--> {"n":2,"sq":4}
WITH q AS (SELECT * FROM range2(2, 3)) SELECT * FROM q;
--> 2|4
--> 3|9
CREATE VIEW v AS SELECT u.name, r.sq FROM users u JOIN range2(1, 3) r ON r.n = u.id;
SELECT * FROM v ORDER BY name;
--> ann|1
--> bob|4
--> cat|9
CREATE VIEW v2 AS SELECT (range2(1,2)).*;
SELECT * FROM v2;
--> 1|1
--> 2|4
INSERT INTO calls SELECT n FROM range2(100, 102);
UPDATE users SET age = r.sq FROM range2(1, 2) r WHERE r.n = users.id;
DELETE FROM calls USING range2(100, 101) r WHERE calls.n = r.n;
SELECT count(*) FROM calls WHERE n >= 100;
--> 1
SELECT id, age FROM users ORDER BY id;
--> 1|1
--> 2|4
--> 3|NULL
CREATE FUNCTION tree(n int) RETURNS SETOF int LANGUAGE plpgsql AS $$ BEGIN RETURN NEXT n; IF n > 0 THEN RETURN QUERY SELECT * FROM tree(n - 1); END IF; END $$;
SELECT * FROM tree(3);
--> 3
--> 2
--> 1
--> 0
CREATE FUNCTION "Mixed Case"(a int) RETURNS TABLE("Col A" int) LANGUAGE sql AS $$ SELECT a $$;
SELECT * FROM "Mixed Case"(3);
--> 3
SELECT "Mixed Case"(3);
--> 3
SELECT "Col A" FROM "Mixed Case"(3);
--> 3
CREATE OR REPLACE FUNCTION range2(a int, b int) RETURNS TABLE(n int, cube int) LANGUAGE sql AS $$ SELECT 1, 2 $$;
--> ERROR 42P13: cannot change return type of existing function
CREATE OR REPLACE FUNCTION range2(a int, b int) RETURNS SETOF int LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42P13: cannot change return type of existing function
CREATE OR REPLACE FUNCTION range2(a int, b int) RETURNS TABLE(n int, sq int) LANGUAGE sql AS $$ SELECT 7, 8 $$;
SELECT * FROM range2(1, 1);
--> 7|8
SELECT pg_get_function_result('range2'::regproc), pg_get_function_arguments('range2'::regproc), pg_get_function_identity_arguments('range2'::regproc);
--> TABLE(n integer, sq integer)|a integer, b integer|a integer, b integer
CREATE FUNCTION io(a int, OUT b int, INOUT c text DEFAULT 'x', VARIADIC d int[] DEFAULT '{}') LANGUAGE sql AS $$ SELECT a, c $$;
SELECT * FROM io(1);
--> 1|x
SELECT * FROM io(1, 'y', 2, 3);
--> 1|y
CREATE FUNCTION nofinal() RETURNS SETOF int LANGUAGE sql AS $$ DELETE FROM calls $$;
--> ERROR 42P13: return type mismatch in function declared to return integer
CREATE FUNCTION del() RETURNS SETOF int LANGUAGE sql AS $$ DELETE FROM calls WHERE n > 100 RETURNING n $$;
SELECT * FROM del();
--> 102
CREATE FUNCTION whole() RETURNS SETOF users LANGUAGE sql AS $$ SELECT u FROM users u ORDER BY id $$;
SELECT * FROM whole();
--> 1|ann|1
--> 2|bob|4
--> 3|cat|NULL
SELECT name FROM whole() WHERE id = 2;
--> bob
SELECT w FROM whole() w WHERE (w).id = 1;
--> (1,ann,1)
SELECT count(w) FROM whole() w;
--> 3
SELECT * FROM now() n WHERE false;
SELECT * FROM length('abc');
--> 3
SELECT * FROM upper('abc') AS t(u);
--> ABC
SELECT * FROM range2(b => 5, a => 4);
--> 7|8
CREATE FUNCTION few() RETURNS TABLE(a int, b int, c int) LANGUAGE sql AS $$ SELECT 1, 2 $$;
--> ERROR 42P13: return type mismatch in function declared to return record
CREATE FUNCTION many() RETURNS TABLE(a int, b int) LANGUAGE sql AS $$ SELECT 1, 2, 3 $$;
--> ERROR 42P13: return type mismatch in function declared to return record
CREATE FUNCTION two() RETURNS SETOF int LANGUAGE sql AS $$ SELECT 1, 2 $$;
--> ERROR 42P13: return type mismatch in function declared to return integer
CREATE FUNCTION h6(OUT a int, OUT b text) LANGUAGE sql AS $$ SELECT 1, 2 $$;
SELECT * FROM h6();
--> 1|2
CREATE FUNCTION i3() RETURNS void LANGUAGE sql AS $$ SELECT 1, 2 $$;
DROP TABLE users;
--> ERROR 2BP01: cannot drop table users because other objects depend on it
ALTER TABLE users ADD COLUMN more int DEFAULT 3;
SELECT * FROM whole();
--> 1|ann|1|3
--> 2|bob|4|3
--> 3|cat|NULL|3
SELECT proname, proretset, pronargs, prorettype::regtype, proargnames, proargmodes, proallargtypes::regtype[] FROM pg_proc WHERE proname IN ('range2', 'tree', 'Mixed Case', 'noisy') ORDER BY 1;
--> Mixed Case|t|1|integer|{a,"Col A"}|{i,t}|{integer,integer}
--> noisy|t|1|integer|{n}|NULL|NULL
--> range2|t|2|record|{a,b,n,sq}|{i,i,t,t}|{integer,integer,integer,integer}
--> tree|t|1|integer|{n}|NULL|NULL

CREATE TABLE users (id int primary key, name text);
INSERT INTO users VALUES (1, 'a'), (2, 'b');
CREATE FUNCTION shout(u users) RETURNS text LANGUAGE sql STABLE AS 'SELECT u.name || ''!''';
CREATE FUNCTION twice(u users) RETURNS users LANGUAGE sql STABLE AS 'SELECT u.id * 2, u.name';
CREATE FUNCTION all_users() RETURNS SETOF users LANGUAGE sql STABLE AS 'SELECT * FROM users';
SELECT u.shout FROM users u ORDER BY 1;
--> a!
--> b!
SELECT users.shout FROM users ORDER BY 1;
--> a!
--> b!
SELECT u.id, u.shout, u.name FROM users u WHERE u.shout = 'a!' ORDER BY u.shout;
--> 1|a!|a
SELECT (u).shout FROM users u ORDER BY 1;
--> a!
--> b!
SELECT a.shout FROM all_users() a ORDER BY 1;
--> a!
--> b!
SELECT u.shout AS s, count(*) FROM users u GROUP BY u.shout ORDER BY 1;
--> a!|1
--> b!|1
SELECT u.nosuch FROM users u;
--> ERROR 42703: column u.nosuch does not exist
SELECT (u).nosuch FROM users u;
--> ERROR 42703: column u.nosuch does not exist
SELECT shout FROM users;
--> ERROR 42703: column "shout" does not exist
SELECT u.twice FROM users u ORDER BY 1;
--> (2,a)
--> (4,b)
SELECT (u.twice).name FROM users u ORDER BY 1;
--> a
--> b
SELECT (u.twice).shout FROM users u ORDER BY 1;
--> a!
--> b!
SELECT (q.r).shout FROM (SELECT u AS r FROM users u) q ORDER BY 1;
--> a!
--> b!
CREATE TYPE pt AS (x int, y int);
CREATE FUNCTION len(p pt) RETURNS int LANGUAGE sql IMMUTABLE AS 'SELECT p.x * p.x + p.y * p.y';
CREATE TABLE pts (id int, p pt);
INSERT INTO pts VALUES (1, (3, 4));
SELECT (p).len, (p).x, (pts.p).len FROM pts;
--> 25|3|25
SELECT ((1, 2)::pt).len;
--> 5
INSERT INTO users VALUES (3, 'c') RETURNING users.shout;
--> c!
UPDATE users SET name = users.shout WHERE id = 3 RETURNING users.shout;
--> c!!
UPDATE users u SET name = 'q' WHERE u.shout = 'a!' RETURNING u.shout;
--> q!
DELETE FROM users u WHERE u.shout = 'q!' RETURNING u.shout, u.id;
--> q!|1
CREATE FUNCTION beside(u users, n int) RETURNS text LANGUAGE sql STABLE AS 'SELECT u.name || n';
SELECT u.beside FROM users u;
--> ERROR 42703: column u.beside does not exist
CREATE VIEW v AS SELECT u.id, u.shout, (u).shout AS again, (u.twice).name AS other, ((u).twice).shout AS last FROM users u;
SELECT * FROM v ORDER BY 1;
--> 2|b!|b!|b|b!
--> 3|c!!|c!!|c!|c!!
DROP VIEW v;
CREATE VIEW v AS SELECT u.id, u.shout, (u).shout AS again FROM users u;
SELECT * FROM v ORDER BY 1;
--> 2|b!|b!
--> 3|c!!|c!!
CREATE VIEW w AS SELECT users.shout || 'x' AS y FROM public.users WHERE users.shout <> 'b!' ORDER BY users.shout;
SELECT * FROM w;
--> c!!x
DROP FUNCTION shout(users);
--> ERROR 2BP01: cannot drop function shout(users) because other objects depend on it
ALTER TABLE users ADD COLUMN shout text DEFAULT 'new';
SELECT id, shout FROM v ORDER BY 1;
--> 2|b!
--> 3|c!!
SELECT * FROM w;
--> c!!x
SELECT u.shout FROM users u ORDER BY 1;
--> new
--> new
ALTER FUNCTION shout(users) RENAME TO scream;
SELECT u.scream FROM users u ORDER BY 1;
--> b!
--> c!!
SELECT id, shout FROM v ORDER BY 1;
--> 2|b!
--> 3|c!!

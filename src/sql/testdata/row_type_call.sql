CREATE TABLE users (id int primary key, name text);
CREATE TABLE people (id int primary key, name text);
CREATE TABLE items (id int, a text, b text);
INSERT INTO users VALUES (1, 'a'), (2, 'b');
INSERT INTO people VALUES (1, 'a'), (2, 'b');
INSERT INTO items VALUES (1, 'a', 'c');
CREATE TYPE pt AS (x int, y int);
CREATE FUNCTION fname(u users) RETURNS text LANGUAGE sql STABLE AS 'SELECT u.name || ''!''';
CREATE FUNCTION pname(u users) RETURNS text LANGUAGE plpgsql STABLE AS 'BEGIN RETURN u.name; END';
SELECT fname(p) FROM people p;
--> ERROR 42883: function fname(people) does not exist
SELECT fname(i) FROM items i;
--> ERROR 42883: function fname(items) does not exist
SELECT pname(p) FROM people p;
--> ERROR 42883: function pname(people) does not exist
SELECT pname(i) FROM items i;
--> ERROR 42883: function pname(items) does not exist
SELECT fname((1, 2)::pt);
--> ERROR 42883: function fname(pt) does not exist
SELECT fname(5);
--> ERROR 42883: function fname(integer) does not exist
SELECT fname('(1,x)');
--> x!
SELECT fname(ROW(1, 'x'));
--> x!
SELECT fname(ROW(1, 'x')::users);
--> x!
SELECT fname(p::users) FROM people p;
--> ERROR 42846: cannot cast type people to users
SELECT p::text::users FROM people p;
--> (1,a)
--> (2,b)
SELECT fname(NULL);
--> NULL
INSERT INTO users SELECT * FROM people WHERE id > 5;
SELECT u = p FROM users u, people p WHERE u.id = p.id;
--> t
--> t
SELECT jsonb_populate_record(p, '{"id": 7}') FROM people p;
--> (7,a)
--> (7,b)

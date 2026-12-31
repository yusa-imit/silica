CREATE TABLE users (id int, name text, email text, age int, x int, col1 int, col2 int);
CREATE TABLE orders (id int, user_id int);
CREATE TABLE t (a int);
SELECT col1, col2;
--> ERROR 42703: column "col1" does not exist
SELECT col1, col2, FROM users;
--> ERROR 42601: syntax error at or near "FROM"
SELECT FROM users;
SELECT name, FROM users;
--> ERROR 42601: syntax error at or near "FROM"
SELECT DISTINCT FROM users;
--> ERROR 42601: syntax error at or near "FROM"
SELECT DISTINCT ON FROM users;
--> ERROR 42601: syntax error at or near "FROM"
SELECT DISTINCT ON () col FROM users;
--> ERROR 42601: syntax error at or near ")"
INSERT INTO users (name, email);
--> ERROR 42601: syntax error at or near ";"
INSERT INTO users VALUES ();
--> ERROR 42601: syntax error at or near ")"
INSERT INTO users (name, email,) VALUES ('Alice', 'alice@example.com');
--> ERROR 42601: syntax error at or near ")"
UPDATE users WHERE id = 1;
--> ERROR 42601: syntax error at or near "WHERE"
UPDATE users SET;
--> ERROR 42601: syntax error at or near ";"
UPDATE users SET name =;
--> ERROR 42601: syntax error at or near ";"
DELETE users WHERE id = 1;
--> ERROR 42601: syntax error at or near "users"
CREATE TEMP INDEX i ON t (a);
--> ERROR 42601: syntax error at or near "INDEX"
CREATE TEMPORARY FUNCTION f() RETURNS INTEGER LANGUAGE sql AS 'SELECT 1';
--> ERROR 42601: syntax error at or near "FUNCTION"
CREATE TEMP TABLE t (a INTEGER) ON COMMIT NOTHING;
--> ERROR 42601: syntax error at or near "NOTHING"
CREATE TABLE users ();
--> ERROR 42P07: relation "users" already exists
CREATE TABLE (id INTEGER);
--> ERROR 42601: syntax error at or near "("
CREATE TABLE users (id INTEGER, name TEXT,);
--> ERROR 42601: syntax error at or near ")"
CREATE TABLE twice (id INTEGER, id TEXT);
--> ERROR 42701: column "id" specified more than once
SELECT * FROM users WHERE;
--> ERROR 42601: syntax error at or near ";"
SELECT * FROM users WHERE id =;
--> ERROR 42601: syntax error at or near ";"
SELECT * FROM users WHERE NOT;
--> ERROR 42601: syntax error at or near ";"
SELECT * FROM users WHERE (id = 1));
--> ERROR 42601: syntax error at or near ")"
SELECT COUNT(id,) FROM users;
--> ERROR 42601: syntax error at or near ")"
SELECT CASE WHEN x > 0 THEN 1 ELSE 0 FROM users;
--> ERROR 42601: syntax error at or near "FROM"
SELECT CASE WHEN x > 0 1 END FROM users;
--> ERROR 42601: syntax error at or near "1"
SELECT * FROM users JOIN orders;
--> ERROR 42601: syntax error at or near ";"
SELECT * FROM users JOIN orders ON;
--> ERROR 42601: syntax error at or near ";"
SELECT * FROM users JOIN orders USING ();
--> ERROR 42601: syntax error at or near ")"
SELECT * FROM users ORDER BY;
--> ERROR 42601: syntax error at or near ";"
SELECT * FROM users ORDER BY name,;
--> ERROR 42601: syntax error at or near ";"
SELECT * FROM users GROUP BY;
--> ERROR 42601: syntax error at or near ";"
SELECT * FROM users GROUP BY name,;
--> ERROR 42601: syntax error at or near ";"
SELECT col1, count(*) FROM users HAVING count(*) > 1;
--> ERROR 42803: column "users.col1" must appear in the GROUP BY clause or be used in an aggregate function
DELETE FROM users WEHRE id = 1;
--> ERROR 42601: syntax error at or near "id"
UPDATE users SET age = 1 WEHRE id = 1;
--> ERROR 42601: syntax error at or near "WEHRE"
DELETE FROM users WHERE id = 1 ADN age = 2;
--> ERROR 42601: syntax error at or near "ADN"
DROP TABLE users IF EXISTS;
--> ERROR 42601: syntax error at or near "IF"
SELECT * FROM users JOIN orders USING (id);
INSERT INTO users VALUES (1) INSERT INTO users VALUES (2);
--> ERROR 42601: syntax error at or near "INSERT"
COMMIT now;
--> ERROR 42601: syntax error at or near "now"
SELECT * FROM users LIMIT abc;
--> ERROR 42703: column "abc" does not exist
SELECT * FROM users LIMIT;
--> ERROR 42601: syntax error at or near ";"
SELECT * FROM users LIMIT 10 OFFSET;
--> ERROR 42601: syntax error at or near ";"
SELECT * FROM users LIMIT 10 OFFSET xyz;
--> ERROR 42703: column "xyz" does not exist
SELECT * FROM users WHERE id IN ();
--> ERROR 42601: syntax error at or near ")"
SELECT * FROM users WHERE age BETWEEN 18 30;
--> ERROR 42601: syntax error at or near "30"
SELECT * FROM users WHERE age BETWEEN 18 AND;
--> ERROR 42601: syntax error at or near ";"
SELECT * FROM users WHERE age NOT BETWEEN 18 30;
--> ERROR 42601: syntax error at or near "30"
SELECT * FROM (FROM users);
--> ERROR 42601: syntax error at or near "FROM"
SELECT * FROM users WHERE EXISTS;
--> ERROR 42703: column "exists" does not exist
SELECT * FROM users UNION;
--> ERROR 42601: syntax error at or near ";"
SELECT * FROM users INTERSECT;
--> ERROR 42601: syntax error at or near ";"
SELECT * FROM users EXCEPT;
--> ERROR 42601: syntax error at or near ";"
CREATE INDEX idx_name;
--> ERROR 42601: syntax error at or near ";"
CREATE INDEX idx_name ON;
--> ERROR 42601: syntax error at or near ";"
CREATE INDEX idx_name ON users;
--> ERROR 42601: syntax error at or near ";"
CREATE INDEX idx_name ON users ();
--> ERROR 42601: syntax error at or near ")"
ALTER TABLE users;
--> ERROR 42601: syntax error at or near ";"
ALTER TABLE users ADD COLUMN;
--> ERROR 42601: syntax error at or near ";"
ALTER TABLE users DROP COLUMN;
--> ERROR 42601: syntax error at or near ";"
DROP users;
--> ERROR 42601: syntax error at or near "users"
DROP TABLE;
--> ERROR 42601: syntax error at or near ";"
DROP INDEX;
--> ERROR 42601: syntax error at or near ";"
SELECT "col1" FROM users;
SELECT id, FROM users;
--> ERROR 42601: syntax error at or near "FROM"
SELECT id, name, WHERE true;
--> ERROR 42601: syntax error at or near "WHERE"
SELECT id, ;
--> ERROR 42601: syntax error at or near ";"
SELECT 1 WHERE 1 IN ();
--> ERROR 42601: syntax error at or near ")"
SELECT 1 NOT IN () FROM users;
--> ERROR 42601: syntax error at or near ")"
DELETE FROM users WHERE id IN ();
--> ERROR 42601: syntax error at or near ")"

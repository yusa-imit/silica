CREATE TABLE users (id int primary key, name text);
INSERT INTO users VALUES (1, 'a'), (2, 'b');
CREATE FUNCTION fname(u users) RETURNS text LANGUAGE sql AS 'SELECT u.name || ''!''';
CREATE FUNCTION mk(i int) RETURNS users LANGUAGE sql AS 'SELECT * FROM users WHERE id = i';
CREATE FUNCTION bothof(a users, b int, c users[]) RETURNS int LANGUAGE sql AS 'SELECT 1';
CREATE VIEW w AS SELECT NULL::users AS m;
CREATE VIEW x AS SELECT fname(NULL) AS n;
CREATE TABLE other (id int DEFAULT 5, n text CHECK (n <> fname(ROW(1,'z'))), CHECK (NULL::users IS NULL));
ALTER TABLE users RENAME TO members;
SELECT proname FROM pg_proc WHERE proname IN ('fname','mk','bothof') ORDER BY 1;
--> bothof
--> fname
--> mk
SELECT * FROM w;
--> NULL
SELECT * FROM x;
--> NULL
INSERT INTO other VALUES (1, 'q') RETURNING *;
--> 1|q
CREATE TABLE a (id int);
CREATE VIEW va AS SELECT NULL::a AS r, 1 AS n;
ALTER TABLE a RENAME TO b;
SELECT * FROM va;
--> NULL|1
ALTER TABLE b ADD COLUMN t text;
SELECT ROW(1,'x')::b, * FROM va;
--> (1,x)|NULL|1
CREATE SCHEMA s;
ALTER TABLE b SET SCHEMA s;
SELECT * FROM va;
--> NULL|1
DROP SCHEMA s CASCADE;
--> NOTICE: drop cascades to 2 other objects
SELECT * FROM va;
--> ERROR 42P01: relation "va" does not exist
CREATE TYPE mood AS ENUM ('ok', 'sad');
CREATE FUNCTION worse(m mood, d mood DEFAULT 'sad'::mood) RETURNS mood LANGUAGE sql AS 'SELECT greatest(m, d)';
CREATE FUNCTION moods() RETURNS SETOF mood LANGUAGE plpgsql AS $$ BEGIN RETURN NEXT 'ok'; END $$;
ALTER TYPE mood RENAME TO state;
SELECT worse('ok'), pg_typeof(worse('ok'));
--> sad|state
SELECT * FROM moods();
--> ok
SELECT proname, prorettype::regtype, pg_get_function_arguments(oid) FROM pg_proc WHERE proname = 'moods';
--> moods|state|
CREATE TYPE pt AS (x int, y int);
CREATE FUNCTION swap(p pt) RETURNS pt LANGUAGE sql AS 'SELECT p.y, p.x';
CREATE FUNCTION swaps(p pt[]) RETURNS SETOF pt LANGUAGE sql AS 'SELECT * FROM unnest(p)';
ALTER TYPE pt RENAME TO place;
SELECT swap(ROW(1, 2)), (swap(ROW(1, 2))).x, pg_typeof(swap(ROW(1, 2)));
--> (2,1)|2|place
SELECT * FROM swaps('{"(1,2)"}');
--> 1|2
SELECT proname, prorettype::regtype, pg_get_function_arguments(oid) FROM pg_proc WHERE proname IN ('swap', 'swaps') ORDER BY 1;
--> swap|place|p place
--> swaps|place|p place[]

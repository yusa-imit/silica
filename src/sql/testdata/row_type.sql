CREATE TABLE users (id int primary key, name text, tags text[]);
INSERT INTO users VALUES (1, 'a', ARRAY['x']), (2, 'b', NULL);
CREATE TABLE people (id int primary key, name text, tags text[]);
INSERT INTO people VALUES (1, 'a', ARRAY['x']);
CREATE SCHEMA app;
CREATE TABLE app.items (n int, u int);
INSERT INTO app.items VALUES (1, 2);
SELECT NULL::app.items, i, pg_typeof(i), pg_typeof(i.*) FROM app.items i;
--> NULL|(1,2)|app.items|app.items
SELECT u = u2 FROM users u, users u2 ORDER BY u.id, u2.id;
--> t
--> f
--> f
--> t
SELECT u FROM users u UNION SELECT u FROM users u ORDER BY 1;
--> (1,a,{x})
--> (2,b,)
SELECT u::people FROM users u;
--> ERROR 42846: cannot cast type users to people
SELECT ROW(u.*)::people FROM users u ORDER BY id;
--> (1,a,{x})
--> (2,b,)
SELECT COALESCE(NULL, u) FROM users u ORDER BY id;
--> (1,a,{x})
--> (2,b,)
SELECT CASE WHEN id = 1 THEN u END FROM users u ORDER BY id;
--> (1,a,{x})
--> NULL
SELECT count(u), count(DISTINCT u) FROM users u;
--> 2|2
SELECT array_agg(u)::text FROM users u;
--> {"(1,a,{x})","(2,b,)"}
SELECT unnest(array_agg(u)) FROM users u;
--> (1,a,{x})
--> (2,b,)
SELECT (unnest(array_agg(u))).name FROM users u;
--> a
--> b
SELECT * FROM unnest((SELECT array_agg(u) FROM users u)) ORDER BY id;
--> 1|a|{x}
--> 2|b|NULL
SELECT x.name FROM unnest((SELECT array_agg(u) FROM users u)) x ORDER BY x.id;
--> a
--> b
SELECT * FROM unnest('{"(5,q,)","(6,r,{z})"}'::users[]);
--> 5|q|NULL
--> 6|r|{z}
INSERT INTO people SELECT * FROM unnest('{"(5,q,)","(6,r,{z})"}'::users[]) RETURNING *;
--> 5|q|NULL
--> 6|r|{z}
SELECT x FROM (SELECT u AS x FROM users u) q ORDER BY (x).id;
--> (1,a,{x})
--> (2,b,)
SELECT (x).name, pg_typeof(x) FROM (SELECT u AS x FROM users u) q ORDER BY (x).id;
--> a|users
--> b|users
WITH w AS (SELECT u FROM users u) SELECT (u).id, (u).* FROM w ORDER BY 1;
--> 1|1|a|{x}
--> 2|2|b|NULL
SELECT row_to_json(u), to_jsonb(u) FROM users u ORDER BY id;
--> {"id":1,"name":"a","tags":["x"]}|{"id": 1, "name": "a", "tags": ["x"]}
--> {"id":2,"name":"b","tags":null}|{"id": 2, "name": "b", "tags": null}
SELECT u IS NULL, u IS NOT NULL FROM users u ORDER BY id;
--> f|t
--> f|f
SELECT l.id, r, r IS NULL FROM users l LEFT JOIN users r ON r.id = l.id + 1 ORDER BY 1;
--> 1|(2,b,)|f
--> 2|NULL|t
SELECT u.nme FROM users u;
--> ERROR 42703: column u.nme does not exist
SELECT (u).nme FROM users u;
--> ERROR 42703: column u.nme does not exist
UPDATE users u SET name = 'c' WHERE id = 2 RETURNING u, pg_typeof(u);
--> (2,c,)|users
DELETE FROM users u WHERE id = 2 RETURNING u;
--> (2,c,)
INSERT INTO users VALUES (2, 'b') RETURNING users, pg_typeof(users);
--> (2,b,)|users
CREATE VIEW v AS SELECT id, name FROM users;
CREATE FUNCTION fname(u users) RETURNS text LANGUAGE sql AS 'SELECT u.name || ''!''';
SELECT fname(u), fname(users) FROM users u, users WHERE u.id = 1 AND users.id = 2;
--> a!|b!
SELECT fname(ROW(1,'z',NULL)), fname('(1,y,)'), fname(NULL);
--> z!|y!|NULL
SELECT fname(p) FROM people p;
--> ERROR 42883: function fname(people) does not exist
SELECT fname(1);
--> ERROR 42883: function fname(integer) does not exist
CREATE FUNCTION mk(i int) RETURNS users LANGUAGE sql AS 'SELECT * FROM users WHERE id = i';
SELECT mk(1), (mk(1)).name, fname(mk(1));
--> (1,a,{x})|a|a!
SELECT * FROM mk(1);
--> 1|a|{x}
SELECT pg_typeof(mk(1));
--> users
CREATE FUNCTION all_users() RETURNS SETOF users LANGUAGE sql AS 'SELECT * FROM users ORDER BY id';
SELECT all_users();
--> (1,a,{x})
--> (2,b,)
SELECT fname(a), a.name FROM all_users() a;
--> a!|a
--> b!|b
CREATE FUNCTION same(u users) RETURNS SETOF users LANGUAGE sql AS 'SELECT * FROM users WHERE name = u.name';
SELECT u.id, s.id FROM users u, same(u) s ORDER BY 1;
--> 1|1
--> 2|2
DO $$ DECLARE r users; a users[]; n int := 0; BEGIN SELECT * INTO r FROM users WHERE id = 1; r.name := 'q'; a := ARRAY[r, ROW(7,'w',NULL)::users]; a[2].name := 'k'; RAISE NOTICE '% % %', r, a, fname(r); FOREACH r IN ARRAY a LOOP n := n + r.id; END LOOP; RAISE NOTICE '%', n; END $$;
--> NOTICE: (1,q,{x}) {"(1,q,{x})","(7,k,)"} q!
--> NOTICE: 8
ALTER TABLE users ADD COLUMN age int DEFAULT 5;
SELECT fname(u), u FROM users u ORDER BY id;
--> a!|(1,a,{x},5)
--> b!|(2,b,,5)
SELECT mk(1);
--> (1,a,{x},5)
ALTER TABLE users DROP COLUMN age;
ALTER TABLE users RENAME COLUMN name TO nam;
SELECT mk(1);
--> (1,a,{x})
ALTER TABLE users RENAME COLUMN nam TO name;
ALTER TABLE users RENAME TO members;
SELECT fname(u) FROM members u ORDER BY id;
--> a!
--> b!
CREATE VIEW w AS SELECT NULL::members AS m;
SELECT * FROM w;
--> NULL
ALTER TABLE members RENAME TO users;
SELECT * FROM w;
--> NULL
DROP TABLE users;
--> ERROR 2BP01: cannot drop table users because other objects depend on it
DROP TABLE users CASCADE;
--> NOTICE: drop cascades to 6 other objects
SELECT fname(NULL);
--> ERROR 42883: function fname(unknown) does not exist
CREATE TYPE people AS ENUM ('a');
--> ERROR 42710: type "people" already exists
SELECT NULL::nothere;
--> ERROR 42704: type "nothere" does not exist

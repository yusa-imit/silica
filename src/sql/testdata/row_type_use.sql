CREATE TABLE users (id int primary key, name text);
INSERT INTO users VALUES (1, 'a'), (2, 'b');
WITH w AS (SELECT u FROM users u) SELECT (u).id FROM w ORDER BY 1;
--> 1
--> 2
WITH w AS (SELECT u FROM users u) SELECT (u).* FROM w ORDER BY 1;
--> 1|a
--> 2|b
SELECT (u).* FROM (SELECT u FROM users u) q ORDER BY 1;
--> 1|a
--> 2|b
SELECT (r).* FROM (SELECT u AS r FROM users u) q ORDER BY 1;
--> 1|a
--> 2|b
SELECT (q.r).* FROM (SELECT u AS r FROM users u) q ORDER BY 1;
--> 1|a
--> 2|b
SELECT (users).* FROM users ORDER BY 1;
--> 1|a
--> 2|b
SELECT q.r.name FROM (SELECT u AS r FROM users u) q ORDER BY 1;
--> ERROR 42P01: missing FROM-clause entry for table "r"
SELECT (SELECT u FROM users u WHERE id = 1);
--> (1,a)
SELECT ((SELECT u FROM users u WHERE id = 1)).*;
--> 1|a
SELECT ((SELECT u FROM users u WHERE id = 1)).name;
--> a
SELECT (array_agg(u ORDER BY id))[1].name FROM users u;
--> a
SELECT ((array_agg(u ORDER BY id))[1]).name FROM users u;
--> a
SELECT ((array_agg(u ORDER BY id))[1]).* FROM users u;
--> 1|a
SELECT DISTINCT ON (l.id) l.id, (r).name FROM users l JOIN LATERAL (SELECT u AS r FROM users u WHERE u.id > l.id) q ON true ORDER BY l.id;
--> 1|b
SELECT x.* FROM (SELECT (jsonb_populate_record(u, '{"name": "z"}')).* FROM users u) x ORDER BY id;
--> 1|z
--> 2|z
SELECT first_value(u) OVER (ORDER BY id DESC) FROM users u;
--> (2,b)
--> (2,b)
SELECT (first_value(u) OVER (ORDER BY id DESC)).name FROM users u;
--> b
--> b
SELECT (lag(u) OVER (ORDER BY id)).name, u.id FROM users u;
--> NULL|1
--> a|2
SELECT u FROM users u ORDER BY u DESC;
--> (2,b)
--> (1,a)
SELECT id, u FROM users u GROUP BY id, u ORDER BY id;
--> 1|(1,a)
--> 2|(2,b)
SELECT count(*) FROM users u WHERE u IN (SELECT v FROM users v WHERE v.id = 1);
--> 1
SELECT u = ANY (ARRAY(SELECT v FROM users v)) FROM users u ORDER BY id;
--> t
--> t
SELECT EXISTS (SELECT u FROM users u WHERE u.id = 3);
--> f
CREATE TABLE audit (id int, was jsonb);
CREATE FUNCTION tr() RETURNS trigger LANGUAGE plpgsql AS $$ DECLARE o users; BEGIN o := OLD; o.name := 'was ' || o.name; INSERT INTO audit VALUES (NEW.id, to_jsonb(o)); INSERT INTO audit SELECT (NEW).id, to_jsonb(jsonb_populate_record(NEW, '{"name": "j"}')); RETURN NEW; END $$;
CREATE TRIGGER t AFTER UPDATE ON users FOR EACH ROW EXECUTE FUNCTION tr();
UPDATE users SET name = 'n' WHERE id = 1;
SELECT * FROM audit;
--> 1|{"id": 1, "name": "was a"}
--> 1|{"id": 1, "name": "j"}
CREATE FUNCTION up(u users) RETURNS users LANGUAGE plpgsql AS $$ BEGIN u.name := upper(u.name); RETURN u; END $$;
SELECT up(u), (up(u)).name FROM users u ORDER BY id;
--> (1,N)|N
--> (2,B)|B
SELECT p.* FROM users u CROSS JOIN LATERAL up(u) p ORDER BY id;
--> 1|N
--> 2|B
CREATE FUNCTION cnt(us users[]) RETURNS int LANGUAGE sql AS 'SELECT cardinality(us)';
SELECT cnt(array_agg(u)) FROM users u;
--> 2
CREATE FUNCTION nx(u users, by int DEFAULT 1) RETURNS SETOF users LANGUAGE sql STABLE AS 'SELECT * FROM users WHERE id = u.id + by';
SELECT u.id, n.id FROM users u LEFT JOIN LATERAL nx(u) n ON true ORDER BY 1;
--> 1|2
--> 2|NULL
CREATE FUNCTION e(u users) RETURNS boolean LANGUAGE sql AS 'SELECT EXISTS (SELECT 1 FROM users x WHERE x.id = u.id AND x.name = $1.name)';
SELECT bool_and(e(u)) FROM users u;
--> t
CREATE TEMP TABLE tt (a int, b text);
SELECT NULL::tt, ROW(1,'x')::tt, jsonb_populate_record(NULL::tt, '{"a": 3}');
--> NULL|(1,x)|(3,)
CREATE FUNCTION upd(u users) RETURNS void LANGUAGE sql AS 'UPDATE users SET name = u.name || u.id WHERE id = u.id';
SELECT upd(u) FROM users u WHERE id = 2;
--> NULL
SELECT * FROM users ORDER BY id;
--> 1|n
--> 2|b2
SELECT r.* FROM users u, jsonb_populate_record(u, '{"id": 9}') r ORDER BY name;
--> 9|b2
--> 9|n
SELECT u::text::users FROM users u ORDER BY id;
--> (1,n)
--> (2,b2)
SELECT CAST('(1,"a b")' AS users);
--> (1,"a b")
SELECT '(1)'::users;
--> ERROR 22P02: malformed record literal: "(1)"
SELECT 'x'::users;
--> ERROR 22P02: malformed record literal: "x"
SELECT 5::users;
--> ERROR 42846: cannot cast type integer to users
SELECT ROW(1)::users;
--> ERROR 42846: cannot cast type record to users
SELECT ROW('x', 'y')::users;
--> ERROR 22P02: invalid input syntax for type integer: "x"

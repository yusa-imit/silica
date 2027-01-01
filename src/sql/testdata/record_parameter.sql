CREATE TYPE mood AS ENUM ('ok', 'sad');
CREATE TABLE users (id INT PRIMARY KEY, name TEXT, m mood, price NUMERIC(8, 2), note TEXT);
INSERT INTO users VALUES (1, 'ann', 'ok', 1.50, NULL), (2, 'bob', 'sad', 20, 'x');
CREATE FUNCTION label(r record) RETURNS TEXT AS $$ BEGIN RETURN r.name || '!'; END $$ LANGUAGE plpgsql;
SELECT label(u), label(users) FROM users u JOIN users ON u.id = users.id ORDER BY u.id;
--> ann!|ann!
--> bob!|bob!
SELECT label(q) FROM (SELECT id + 1 AS id, name || 'x' AS name FROM users) q ORDER BY id;
--> annx!
--> bobx!
SELECT label(ROW(1, 'a'));
--> ERROR 42703: record "r" has no field "name"
SELECT label(NULL), label(NULL::users);
--> ERROR 55000: record "r" is not assigned yet
SELECT label('a');
--> ERROR 0A000: input of anonymous composite types is not implemented
SELECT label(1);
--> ERROR 42883: function label(integer) does not exist
SELECT label(users, users) FROM users;
--> ERROR 42883: function label(users, users) does not exist
CREATE FUNCTION facts(r record) RETURNS TEXT AS $$ BEGIN IF r.m = 'ok' THEN RETURN r.price + 1 || ' ' || (r.note IS NULL) || ' ' || pg_typeof(r.note); END IF; r.price := '7.126'; RETURN r.price || ' ' || (r.m > 'ok'); END $$ LANGUAGE plpgsql;
SELECT facts(u) FROM users u ORDER BY id;
--> 2.50 true text
--> 7.13 true
CREATE FUNCTION as_json(r record) RETURNS JSON AS $$ BEGIN RETURN row_to_json(r); END $$ LANGUAGE plpgsql;
SELECT as_json(u) FROM users u ORDER BY id;
--> {"id":1,"name":"ann","m":"ok","price":1.50,"note":null}
--> {"id":2,"name":"bob","m":"sad","price":20.00,"note":"x"}
SELECT as_json(ROW(1, 'a', NULL));
--> {"f1":1,"f2":"a","f3":null}
CREATE FUNCTION same(a record, n INT, b record DEFAULT NULL) RETURNS TEXT AS $$ BEGIN RETURN n || ' ' || (a IS NOT DISTINCT FROM b) || ' ' || coalesce(b::text, 'none'); END $$ LANGUAGE plpgsql;
SELECT same(u, u.id, u), same(u, 4) FROM users u ORDER BY id;
--> 1 true (1,ann,ok,1.50,)|4 false none
--> 2 true (2,bob,sad,20.00,x)|4 false none
SELECT same(n => 1, b => ROW(1), a => ROW(1));
--> 1 true (1)
CREATE FUNCTION named() RETURNS TEXT AS $$ DECLARE r record; result TEXT := ''; BEGIN FOR r IN SELECT name FROM users ORDER BY id LOOP result := result || label(r); END LOOP; SELECT 'z' AS name, 3 AS other INTO r; RETURN result || label(r); END $$ LANGUAGE plpgsql;
SELECT named();
--> ann!bob!z!
CREATE FUNCTION mark() RETURNS trigger AS $$ BEGIN NEW.note = label(NEW); RETURN NEW; END $$ LANGUAGE plpgsql;
CREATE TRIGGER marks BEFORE INSERT ON users FOR EACH ROW EXECUTE FUNCTION mark();
INSERT INTO users VALUES (3, 'cat') RETURNING *;
--> 3|cat|NULL|NULL|cat!
CREATE VIEW labels AS SELECT id, label(u) AS label FROM users u;
SELECT * FROM labels ORDER BY id;
--> 1|ann!
--> 2|bob!
--> 3|cat!
CREATE FUNCTION keys(r record) RETURNS SETOF TEXT AS $$ DECLARE k TEXT; BEGIN FOR k IN SELECT key FROM json_each(row_to_json(r)) LOOP RETURN NEXT k; END LOOP; END $$ LANGUAGE plpgsql;
SELECT keys(ROW(1, 2));
--> f1
--> f2
SELECT u.id, k FROM users u, keys(u) k WHERE u.id = 1 AND k < 'n' ORDER BY k;
--> 1|id
--> 1|m
CREATE PROCEDURE tell(r record) AS $$ BEGIN RAISE NOTICE 'row %', r; END $$ LANGUAGE plpgsql;
CALL tell(ROW(1, 'x'));
--> NOTICE: row (1,x)
ALTER TABLE users DROP COLUMN m, ADD COLUMN age INT DEFAULT 7;
SELECT as_json(u) FROM users u WHERE id = 1;
--> {"id":1,"name":"ann","price":1.50,"note":null,"age":7}
ALTER TABLE users RENAME COLUMN name TO title;
SELECT label(u) FROM users u WHERE id = 1;
--> ERROR 42703: record "r" has no field "name"
CREATE FUNCTION label(r users) RETURNS TEXT AS $$ BEGIN RETURN 'user ' || r.title; END $$ LANGUAGE plpgsql;
SELECT label(u), label(ROW(1, 'a')) FROM users u WHERE id = 1;
--> ERROR 42703: record "r" has no field "name"
SELECT label(u) FROM users u WHERE id = 1;
--> user ann
SELECT oid::regprocedure, pg_get_function_arguments(oid) FROM pg_proc WHERE proname IN ('label', 'tell', 'keys') ORDER BY oid::regprocedure::text, 2;
--> keys(record)|r record
--> label(record)|r record
--> label(users)|r users
--> tell(record)|IN r record
CREATE OR REPLACE FUNCTION keys(r record) RETURNS SETOF TEXT AS $$ BEGIN RETURN NEXT 'new'; END $$ LANGUAGE plpgsql;
SELECT keys(u) FROM users u WHERE id = 1;
--> new
DROP FUNCTION keys(record);
SELECT keys(ROW(1));
--> ERROR 42883: function keys(record) does not exist
CREATE FUNCTION plain(r record) RETURNS INT LANGUAGE sql AS 'SELECT 1';
--> ERROR 42P13: SQL functions cannot have arguments of type record
CREATE FUNCTION many(VARIADIC r record) RETURNS INT AS $$ BEGIN RETURN 1; END $$ LANGUAGE plpgsql;
--> ERROR 42P13: VARIADIC parameter must be an array
CREATE FUNCTION wrong(r record) RETURNS INT AS $$ BEGIN RETURN r.nothing; END $$ LANGUAGE plpgsql;
SELECT wrong(u) FROM users u WHERE id = 1;
--> ERROR 42703: record "r" has no field "nothing"

CREATE TABLE orders (id int PRIMARY KEY, customer int, total numeric(10,2), at timestamptz);
INSERT INTO orders VALUES (1, 1, 10.5, '2026-01-01'), (2, 1, 20, '2026-01-02'), (3, 2, 5, '2026-01-03');
CREATE TYPE mood AS ENUM ('ok', 'sad');
CREATE VIEW customers AS SELECT customer AS id, sum(total) AS total, max(at) AS last, 'ok'::mood AS mood, array_agg(id ORDER BY id) AS ids FROM orders GROUP BY customer;
CREATE FUNCTION label(c customers) RETURNS text STABLE LANGUAGE sql AS $$ SELECT c.id || ': ' || c.total || ' ' || c.mood || ' ' || array_length(c.ids, 1) $$;
SELECT id, label(customers) FROM customers ORDER BY id;
--> 1|1: 30.50 ok 2
--> 2|2: 5.00 ok 1
SELECT c.id, c.label FROM customers c ORDER BY c.label DESC;
--> 2|2: 5.00 ok 1
--> 1|1: 30.50 ok 2
SELECT id FROM customers c WHERE c.label LIKE '1%';
--> 1
CREATE FUNCTION big_customers(minimum numeric) RETURNS SETOF customers STABLE LANGUAGE sql AS $$ SELECT * FROM customers WHERE total > minimum ORDER BY id $$;
SELECT * FROM big_customers(4);
--> 1|30.50|2026-01-02 00:00:00+00|ok|{1,2}
--> 2|5.00|2026-01-03 00:00:00+00|ok|{3}
SELECT b.label, b.ids[1] FROM big_customers(4) b;
--> 1: 30.50 ok 2|1
--> 2: 5.00 ok 1|3
SELECT (big_customers(4)).total;
--> 30.50
--> 5.00
SELECT json_agg(b) FROM big_customers(0) b;
--> [{"id":1,"total":30.50,"last":"2026-01-02T00:00:00+00:00","mood":"ok","ids":[1,2]}, 
-->  {"id":2,"total":5.00,"last":"2026-01-03T00:00:00+00:00","mood":"ok","ids":[3]}]
CREATE FUNCTION one_customer(wanted int) RETURNS customers LANGUAGE plpgsql AS $$ DECLARE c customers; BEGIN SELECT * INTO c FROM customers WHERE id = wanted; RETURN c; END $$;
SELECT * FROM one_customer(2);
--> 2|5.00|2026-01-03 00:00:00+00|ok|{3}
SELECT one_customer(9), one_customer(1);
--> (,,,,)|(1,30.50,"2026-01-02 00:00:00+00",ok,"{1,2}")
SELECT (one_customer(1)).mood;
--> ok
CREATE FUNCTION orders_of(c customers) RETURNS SETOF orders STABLE LANGUAGE sql AS $$ SELECT * FROM orders o WHERE o.customer = c.id ORDER BY o.id $$;
SELECT c.id, o.id, o.total FROM customers c, orders_of(c) o ORDER BY 1, 2;
--> 1|1|10.50
--> 1|2|20.00
--> 2|3|5.00
SELECT c.id, o.id FROM customers c, LATERAL orders_of(c.*) o ORDER BY 1, 2;
--> 1|1
--> 1|2
--> 2|3
SELECT row(1, 2, now(), 'ok', '{1}')::customers IS NOT NULL;
--> t
SELECT '(1,2.5,,sad,"{1,2}")'::customers;
--> (1,2.5,,sad,"{1,2}")
SELECT ('(1,2.5,,sad,"{1,2}")'::customers).ids;
--> {1,2}
SELECT * FROM json_populate_record(NULL::customers, '{"id": 7, "ids": [1, 2], "mood": "sad"}');
--> 7|NULL|NULL|sad|{1,2}
SELECT * FROM jsonb_populate_recordset(NULL::customers, '[{"id": 7}, {"total": 3}]');
--> 7|NULL|NULL|NULL|NULL
--> NULL|3|NULL|NULL|NULL
SELECT array_agg(c ORDER BY id) FROM customers c;
--> {"(1,30.50,\"2026-01-02 00:00:00+00\",ok,\"{1,2}\")","(2,5.00,\"2026-01-03 00:00:00+00\",ok,{3})"}
SELECT coalesce(c, NULL::customers) FROM customers c ORDER BY id;
--> (1,30.50,"2026-01-02 00:00:00+00",ok,"{1,2}")
--> (2,5.00,"2026-01-03 00:00:00+00",ok,{3})
SELECT CASE WHEN c.id = 1 THEN c END FROM customers c ORDER BY id;
--> (1,30.50,"2026-01-02 00:00:00+00",ok,"{1,2}")
--> NULL
SELECT DISTINCT c FROM customers c ORDER BY c;
--> (1,30.50,"2026-01-02 00:00:00+00",ok,"{1,2}")
--> (2,5.00,"2026-01-03 00:00:00+00",ok,{3})
SELECT c = c, c < ROW(5, 1, now(), 'ok', '{}'::int[])::customers FROM customers c;
--> t|t
--> t|t
SELECT c = (SELECT d FROM customers d WHERE d.id = 1) FROM customers c ORDER BY id;
--> t
--> f
ALTER TABLE orders ADD COLUMN note text;
SELECT label(c) FROM customers c ORDER BY 1;
--> 1: 30.50 ok 2
--> 2: 5.00 ok 1
CREATE OR REPLACE VIEW customers AS SELECT customer AS id, sum(total) AS total, max(at) AS last, 'sad'::mood AS mood, array_agg(id ORDER BY id) AS ids, count(*) FROM orders GROUP BY customer;
SELECT * FROM one_customer(1);
--> 1|30.50|2026-01-02 00:00:00+00|sad|{1,2}|2
SELECT * FROM big_customers(4);
--> 1|30.50|2026-01-02 00:00:00+00|sad|{1,2}|2
--> 2|5.00|2026-01-03 00:00:00+00|sad|{3}|1
SELECT label(c) FROM customers c ORDER BY 1;
--> 1: 30.50 sad 2
--> 2: 5.00 sad 1
ALTER VIEW customers RENAME COLUMN last TO latest;
SELECT * FROM one_customer(2);
--> 2|5.00|2026-01-03 00:00:00+00|sad|{3}|1
ALTER VIEW customers RENAME TO clients;
SELECT label(c) FROM clients c ORDER BY 1;
--> 1: 30.50 sad 2
--> 2: 5.00 sad 1
SELECT pg_get_function_arguments('label'::regproc), pg_get_function_result('big_customers'::regproc);
--> c clients|SETOF clients
CREATE SCHEMA app;
ALTER VIEW clients SET SCHEMA app;
SELECT pg_get_function_arguments('label'::regproc), pg_get_function_result('one_customer'::regproc);
--> c app.clients|app.clients
SELECT label(c) FROM app.clients c ORDER BY 1;
--> 1: 30.50 sad 2
--> 2: 5.00 sad 1
SELECT proname, proargtypes[0]::regtype, prorettype::regtype FROM pg_proc WHERE proname IN ('label', 'one_customer') ORDER BY 1;
--> label|app.clients|text
--> one_customer|integer|app.clients
CREATE FUNCTION trg() RETURNS trigger LANGUAGE plpgsql AS $$ DECLARE v app.clients; BEGIN SELECT * INTO v FROM app.clients WHERE id = NEW.customer; RAISE NOTICE 'had %', v.total; RETURN NEW; END $$;
CREATE TRIGGER a BEFORE INSERT ON orders FOR EACH ROW EXECUTE FUNCTION trg();
INSERT INTO orders (id, customer, total) VALUES (4, 1, 7);
--> NOTICE: had 30.50
SELECT ROW(1, 2)::app.clients;
--> ERROR 42846: cannot cast type record to app.clients
SELECT NULL::app.clients;
--> NULL
DROP VIEW app.clients;
--> ERROR 2BP01: cannot drop view app.clients because other objects depend on it
DROP FUNCTION trg CASCADE;
--> NOTICE: drop cascades to trigger a on table orders
DROP SCHEMA app CASCADE;
--> NOTICE: drop cascades to 5 other objects
SELECT count(*) FROM pg_proc WHERE proname IN ('label', 'one_customer', 'big_customers', 'orders_of');
--> 0
CREATE TABLE t (id int, n text);
INSERT INTO t VALUES (1, 'a'), (2, 'b');
CREATE VIEW v AS SELECT id, n, id * 2 AS d FROM t;
CREATE MATERIALIZED VIEW m AS SELECT * FROM v;
CREATE FUNCTION f(x v) RETURNS int LANGUAGE sql AS 'SELECT x.d';
SELECT f(v) FROM v;
--> 2
--> 4
SELECT f(v.*) FROM v;
--> 2
--> 4
SELECT v.f FROM v;
--> 2
--> 4
CREATE FUNCTION g(x v) RETURNS text LANGUAGE plpgsql AS $$ BEGIN RETURN x.n || x.d; END $$;
SELECT g(v) FROM v;
--> a2
--> b4
CREATE FUNCTION h() RETURNS SETOF v LANGUAGE sql AS 'SELECT * FROM v ORDER BY id DESC';
SELECT * FROM h();
--> 2|b|4
--> 1|a|2
CREATE FUNCTION i() RETURNS SETOF v LANGUAGE plpgsql AS $$ DECLARE r v; s v%ROWTYPE; BEGIN FOR r IN SELECT * FROM v LOOP r.d := r.d + 1; RETURN NEXT r; END LOOP; END $$;
SELECT * FROM i();
--> 1|a|3
--> 2|b|5
SELECT NULL::v, ROW(1,'a',3)::v;
--> NULL|(1,a,3)
SELECT (ROW(1,'a',3)::v).d;
--> 3
CREATE FUNCTION j(x m) RETURNS int LANGUAGE sql AS 'SELECT x.d + 1';
SELECT j(m) FROM m;
--> 3
--> 5
SELECT j(m) FROM m WHERE id = 1;
--> 3
CREATE OR REPLACE VIEW v AS SELECT id, n, id * 2 AS d, 7 AS seven FROM t;
SELECT f(v) FROM v;
--> 2
--> 4
DROP VIEW v;
--> ERROR 2BP01: cannot drop view v because other objects depend on it
DROP VIEW v CASCADE;
--> NOTICE: drop cascades to 6 other objects
CREATE VIEW v AS SELECT id, n, id * 2 AS d FROM t;
SELECT pg_typeof(m) FROM m;
--> ERROR 42P01: relation "m" does not exist
SELECT v FROM (SELECT 1) v;
--> (1)
CREATE FUNCTION k(x v) RETURNS text LANGUAGE plpgsql AS $$ DECLARE a v.d%TYPE; b v%ROWTYPE; BEGIN b := x; a := b.d; RETURN b.n || a; END $$;
CREATE VIEW v2 AS SELECT id, k(v) AS computed, v AS whole FROM v;
SELECT * FROM v2;
--> 1|a2|(1,a,2)
--> 2|b4|(2,b,4)
SELECT (whole).n, (v2.whole).d FROM v2;
--> a|2
--> b|4
SELECT pg_typeof(v), pg_typeof(whole) FROM v, v2 LIMIT 1;
--> v|v
ALTER VIEW v RENAME TO w;
ALTER TABLE t ADD COLUMN extra date;
ALTER TABLE t RENAME COLUMN n TO name;
SELECT f(w) FROM w;
--> ERROR 42883: function f(w) does not exist
DROP VIEW w CASCADE;
--> NOTICE: drop cascades to 2 other objects
ALTER TABLE t DROP COLUMN n CASCADE;
--> ERROR 42703: column "n" of relation "t" does not exist
ALTER TABLE t DROP COLUMN name CASCADE;
CREATE VIEW q AS SELECT 'x' AS unknown, NULL AS nothing, 1 + 1;
CREATE FUNCTION fq(q) RETURNS text LANGUAGE sql AS 'SELECT $1.unknown';
SELECT json_agg(q) FROM q;
--> [{"unknown":"x","nothing":null,"?column?":2}]
SELECT to_jsonb(q) FROM q;
--> {"nothing": null, "unknown": "x", "?column?": 2}
CREATE FUNCTION tbl() RETURNS SETOF q LANGUAGE sql AS 'SELECT * FROM q';
SELECT * FROM tbl();
--> x|NULL|2
SELECT q.nope FROM q;
--> ERROR 42703: column q.nope does not exist
SELECT NULL::nothing_there;
--> ERROR 42704: type "nothing_there" does not exist
DROP TABLE orders, t CASCADE;
CREATE TABLE t (id int, n text);
CREATE MATERIALIZED VIEW v AS SELECT * FROM t;
CREATE FUNCTION f(x v) RETURNS int LANGUAGE sql AS 'SELECT x.id';
DROP MATERIALIZED VIEW v;
--> ERROR 2BP01: cannot drop materialized view v because other objects depend on it
DROP TABLE t CASCADE;
--> NOTICE: drop cascades to 2 other objects
SELECT count(*) FROM pg_proc WHERE proname = 'f';
--> 0

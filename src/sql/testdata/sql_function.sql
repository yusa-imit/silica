-- Functions in SQL that change rows, defaults and named arguments.
CREATE TABLE u(id serial primary key, name text unique, n int default 0);
CREATE FUNCTION addu(nm text) RETURNS int LANGUAGE sql AS $$ INSERT INTO u(name) VALUES (nm) RETURNING id $$;
SELECT addu('a'), addu('b');
--> 1|2
SELECT * FROM u ORDER BY id;
--> 1|a|0
--> 2|b|0
CREATE FUNCTION two(nm text, k int) RETURNS bigint LANGUAGE sql AS $$ UPDATE u SET n = n + k WHERE name = nm; SELECT sum(n) FROM u; $$;
SELECT two('a', 5);
--> 5
SELECT two('b', 6);
--> 11
SELECT two(k => 1, nm => 'a');
--> 12
SELECT two(nm := 'b', k := 2);
--> 14
CREATE FUNCTION vd(nm text) RETURNS void LANGUAGE sql AS $$ DELETE FROM u WHERE name = nm $$;
SELECT vd('b');
--> NULL
SELECT * FROM u;
--> 1|a|6
CREATE FUNCTION st() RETURNS int LANGUAGE sql STABLE AS $$ INSERT INTO u(name) VALUES ('x') RETURNING id $$;
SELECT st();
--> ERROR 0A000: INSERT is not allowed in a non-volatile function
CREATE FUNCTION dflt(a int, b int DEFAULT 10, c int DEFAULT 100) RETURNS int LANGUAGE sql AS $$ SELECT a + b + c $$;
SELECT dflt(1), dflt(1,2), dflt(1,2,3), dflt(1, c => 5), dflt(c => 1, a => 2);
--> 111|103|6|16|13
CREATE FUNCTION upsert(nm text) RETURNS text LANGUAGE plpgsql AS $$ BEGIN INSERT INTO u(name) VALUES (nm); RETURN 'ins'; EXCEPTION WHEN unique_violation THEN UPDATE u SET n = n + 1 WHERE name = nm; RETURN 'upd'; END $$;
SELECT upsert('q');
--> ins
SELECT upsert('q');
--> upd
SELECT upsert('q');
--> upd
SELECT name, n FROM u ORDER BY name;
--> a|6
--> q|2
CREATE FUNCTION chk() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN IF NEW.n < 0 THEN RAISE EXCEPTION 'n must not be negative: %', NEW.n USING ERRCODE = 'check_violation', DETAIL = 'dd', HINT = 'hh', COLUMN = 'n', TABLE = TG_TABLE_NAME; END IF; RETURN NEW; END $$;
CREATE TRIGGER chk BEFORE INSERT OR UPDATE ON u FOR EACH ROW EXECUTE FUNCTION chk();
INSERT INTO u(name, n) VALUES ('neg', -1);
--> ERROR 23514: n must not be negative: -1
UPDATE u SET n = -5;
--> ERROR 23514: n must not be negative: -5
SELECT name, n FROM u ORDER BY name;
--> a|6
--> q|2
UPDATE u SET n = -5 WHERE name = 'q';
--> ERROR 23514: n must not be negative: -5
BEGIN;
SELECT upsert('w');
--> ins
SAVEPOINT s;
SELECT upsert('w');
--> upd
ROLLBACK TO s;
SELECT upsert('z');
--> ins
COMMIT;
SELECT name, n FROM u ORDER BY name;
--> a|6
--> q|2
--> w|0
--> z|0
BEGIN;
DO $$ BEGIN PERFORM upsert('tx'); RAISE EXCEPTION 'stop'; END $$;
--> ERROR P0001: stop
ROLLBACK;
SELECT count(*) FROM u WHERE name = 'tx';
--> 0
CREATE TABLE cnt(t text primary key, c int);
INSERT INTO cnt VALUES ('u', (SELECT count(*) FROM u));
CREATE FUNCTION cnt() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN IF TG_OP = 'INSERT' THEN UPDATE cnt SET c = c + 1 WHERE t = TG_TABLE_NAME; ELSIF TG_OP = 'DELETE' THEN UPDATE cnt SET c = c - 1 WHERE t = TG_TABLE_NAME; END IF; RETURN NULL; END $$;
CREATE TRIGGER cnt AFTER INSERT OR DELETE ON u FOR EACH ROW EXECUTE FUNCTION cnt();
INSERT INTO u(name) SELECT 'g' || g FROM generate_series(1,20) g;
SELECT c, (SELECT count(*) FROM u) FROM cnt;
--> 24|24
DELETE FROM u WHERE name LIKE 'g1%';
SELECT c, (SELECT count(*) FROM u) FROM cnt;
--> 13|13
INSERT INTO u(name) VALUES ('g2') ON CONFLICT (name) DO UPDATE SET n = u.n + 10 RETURNING name, n;
--> g2|10
INSERT INTO u(name) VALUES ('g2'), ('new') ON CONFLICT DO NOTHING RETURNING name;
--> new
SELECT c, (SELECT count(*) FROM u) FROM cnt;
--> 14|14
MERGE INTO u USING (VALUES ('g3', 3), ('mm', 4)) s(name, n) ON u.name = s.name WHEN MATCHED THEN UPDATE SET n = s.n WHEN NOT MATCHED THEN INSERT (name, n) VALUES (s.name, s.n);
SELECT name, n FROM u WHERE name IN ('g3','mm') ORDER BY 1;
--> g3|3
--> mm|4
SELECT c, (SELECT count(*) FROM u) FROM cnt;
--> 15|15
MERGE INTO u USING (VALUES ('g3', 3), ('mm', -4)) s(name, n) ON u.name = s.name WHEN MATCHED THEN UPDATE SET n = s.n WHEN NOT MATCHED THEN INSERT (name, n) VALUES (s.name, s.n);
--> ERROR 23514: n must not be negative: -4
CREATE FUNCTION skip() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN IF NEW.name = 'skip' THEN RETURN NULL; END IF; NEW.name := upper(NEW.name); RETURN NEW; END $$;
CREATE TRIGGER askip BEFORE INSERT ON u FOR EACH ROW EXECUTE FUNCTION skip();
INSERT INTO u(name) VALUES ('skip'),('keep') RETURNING name;
--> KEEP
INSERT INTO u(name) VALUES ('keep') ON CONFLICT (name) DO UPDATE SET n = 77 RETURNING name, n;
--> KEEP|77
CREATE TABLE p(id int primary key);
CREATE TABLE c(id int, pid int REFERENCES p ON DELETE CASCADE);
INSERT INTO p VALUES (1),(2);
INSERT INTO c VALUES (1,1),(2,1),(3,2);
CREATE FUNCTION lg() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE '% % %', TG_TABLE_NAME, TG_WHEN, OLD.id; RETURN OLD; END $$;
CREATE TRIGGER l1 BEFORE DELETE ON c FOR EACH ROW EXECUTE FUNCTION lg();
CREATE TRIGGER l2 AFTER DELETE ON c FOR EACH ROW EXECUTE FUNCTION lg();
CREATE TRIGGER l3 BEFORE DELETE ON p FOR EACH ROW EXECUTE FUNCTION lg();
CREATE TRIGGER l4 AFTER DELETE ON p FOR EACH ROW EXECUTE FUNCTION lg();
DELETE FROM p WHERE id = 1;
--> NOTICE: p BEFORE 1
--> NOTICE: c BEFORE 1
--> NOTICE: c BEFORE 2
--> NOTICE: p AFTER 1
--> NOTICE: c AFTER 1
--> NOTICE: c AFTER 2
SELECT * FROM c;
--> 3|2
SELECT proname, prorettype::regtype, provolatile, proargnames, pg_get_function_arguments(oid), pg_get_function_result(oid), prosrc FROM pg_proc WHERE proname IN ('dflt','chk','two') ORDER BY 1;
--> chk|trigger|v|NULL||trigger| BEGIN IF NEW.n < 0 THEN RAISE EXCEPTION 'n must not be negative: %', NEW.n USING ERRCODE = 'check_violation', DETAIL = 'dd', HINT = 'hh', COLUMN = 'n', TABLE = TG_TABLE_NAME; END IF; RETURN NEW; END 
--> dflt|integer|v|{a,b,c}|a integer, b integer DEFAULT 10, c integer DEFAULT 100|integer| SELECT a + b + c 
--> two|bigint|v|{nm,k}|nm text, k integer|bigint| UPDATE u SET n = n + k WHERE name = nm; SELECT sum(n) FROM u; 
CREATE FUNCTION rq() RETURNS SETOF int LANGUAGE plpgsql AS $$ BEGIN RETURN NEXT 1; END $$;
CREATE FUNCTION atomic_two(nm text) RETURNS bigint LANGUAGE sql BEGIN ATOMIC UPDATE u SET n = CASE WHEN n > 0 THEN n + 1 ELSE 1 END WHERE name = nm; SELECT sum(n) FROM u; END;
SELECT atomic_two('q'), atomic_two('q');
--> 103|104
CREATE FUNCTION atomic_one(a int, b int) RETURNS int IMMUTABLE BEGIN ATOMIC SELECT (a + b); END;
CREATE FUNCTION atomic_return(a int, b int) RETURNS int IMMUTABLE RETURN a * b;
SELECT atomic_one(1, 2), atomic_return(3, 4);
--> 3|12
CREATE FUNCTION atomic_none() RETURNS void BEGIN ATOMIC END;
SELECT atomic_none();
--> NULL
CREATE FUNCTION no_body() RETURNS void LANGUAGE sql AS ' -- nothing';
SELECT no_body();
--> NULL
CREATE FUNCTION no_rows() RETURNS int LANGUAGE sql AS '';
--> ERROR 42P13: return type mismatch in function declared to return integer
CREATE FUNCTION no_rows() RETURNS varchar(5) LANGUAGE sql AS $$ SELECT 1; DELETE FROM u $$;
--> ERROR 42P13: return type mismatch in function declared to return character varying
CREATE FUNCTION last_values() RETURNS int LANGUAGE sql AS $$ DELETE FROM cnt; VALUES (3), (4) $$;
SELECT last_values();
--> 3
CREATE FUNCTION only_values() RETURNS int LANGUAGE sql AS $$ VALUES (5), (6) $$;
SELECT only_values();
--> 5
CREATE FUNCTION in_parentheses() RETURNS int LANGUAGE sql AS $$ (SELECT 7) UNION SELECT 7 $$;
SELECT in_parentheses();
--> 7
CREATE FUNCTION one_table() RETURNS int LANGUAGE sql AS $$ TABLE p $$;
SELECT one_table() IS NULL;
--> f
INSERT INTO p VALUES (77);
SELECT one_table();
--> 2
DO $$ BEGIN VALUES (1); END $$;
--> ERROR 42601: query has no destination for result data
DO $$ DECLARE n int; BEGIN VALUES (8), (9) INTO n; RAISE NOTICE '%', n; END $$;
--> NOTICE: 8

-- Functions in PL/pgSQL that triggers call.
CREATE TABLE bs(id int primary key, n int);
INSERT INTO bs VALUES (1,1),(2,2);
CREATE FUNCTION bs_f() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN INSERT INTO bs VALUES (10,10); RETURN NULL; END $$;
CREATE TRIGGER a BEFORE UPDATE ON bs FOR EACH STATEMENT EXECUTE FUNCTION bs_f();
UPDATE bs SET n = n + 100;
SELECT * FROM bs ORDER BY id;
--> 1|101
--> 2|102
--> 10|10
DROP TRIGGER a ON bs;
CREATE FUNCTION bs_g() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN IF pg_trigger_depth() < 2 THEN UPDATE bs SET n = 0 WHERE id = 1; END IF; RETURN NULL; END $$;
CREATE TRIGGER a BEFORE UPDATE ON bs FOR EACH STATEMENT EXECUTE FUNCTION bs_g();
UPDATE bs SET n = n + 100;
--> ERROR 27000: tuple to be updated was already modified by an operation triggered by the current command
SELECT * FROM bs ORDER BY id;
--> 1|101
--> 2|102
--> 10|10
DROP TRIGGER a ON bs;
CREATE FUNCTION nxt() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN SELECT coalesce(max(n),0)+1 INTO NEW.n FROM bs; RETURN NEW; END $$;
CREATE TRIGGER b BEFORE INSERT ON bs FOR EACH ROW EXECUTE FUNCTION nxt();
INSERT INTO bs(id) VALUES (20),(21),(22);
INSERT INTO bs(id) SELECT g FROM generate_series(30,32) g;
SELECT * FROM bs ORDER BY id;
--> 1|101
--> 2|102
--> 10|10
--> 20|103
--> 21|104
--> 22|105
--> 30|106
--> 31|107
--> 32|108
DROP TRIGGER b ON bs;
CREATE FUNCTION mx() RETURNS int LANGUAGE sql VOLATILE AS 'SELECT max(n)+1 FROM bs';
CREATE FUNCTION mp() RETURNS int LANGUAGE plpgsql VOLATILE AS 'BEGIN RETURN max(n)+1 FROM bs; END';
INSERT INTO bs VALUES (40,mp()),(41,mp());
INSERT INTO bs SELECT g, mp() FROM generate_series(50,52) g;
UPDATE bs SET n = mp() WHERE id IN (1,2) RETURNING *, mp(), (SELECT max(n) FROM bs);
--> 1|114|115|113
--> 2|115|116|113
SELECT * FROM bs ORDER BY id;
--> 1|114
--> 2|115
--> 10|10
--> 20|103
--> 21|104
--> 22|105
--> 30|106
--> 31|107
--> 32|108
--> 40|109
--> 41|110
--> 50|111
--> 51|112
--> 52|113
WITH x AS (UPDATE bs SET n = n+1 WHERE id=1 RETURNING n), y AS (INSERT INTO bs VALUES (60, mp()) RETURNING n) SELECT x.n, y.n, mp(), (SELECT max(n) FROM bs) FROM x, y;
--> 115|116|117|115
CREATE FUNCTION sil() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN DELETE FROM bs WHERE id = OLD.id + 1; IF OLD.id = 1 THEN RETURN NULL; END IF; RETURN OLD; END $$;
CREATE TRIGGER c BEFORE DELETE ON bs FOR EACH ROW EXECUTE FUNCTION sil();
DELETE FROM bs WHERE id = 1 RETURNING *;
SELECT count(*) FROM bs;
--> 14
DELETE FROM bs WHERE id IN (20,30);
DELETE FROM bs WHERE id in (40,41);
--> ERROR 27000: tuple to be updated was already modified by an operation triggered by the current command
CREATE TABLE users (id serial primary key, name text, updated_at timestamp, up int GENERATED ALWAYS AS (length(name)) STORED);
CREATE OR REPLACE FUNCTION set_updated_at() RETURNS TRIGGER AS $body$
BEGIN
  IF NEW.up IS NOT NULL THEN RAISE NOTICE 'up is %', NEW.up; END IF;
  NEW.updated_at = '2026-01-01 00:00:00';
  RETURN NEW;
END;
$body$ LANGUAGE plpgsql;
CREATE TRIGGER set_ts BEFORE UPDATE ON users FOR EACH ROW EXECUTE PROCEDURE set_updated_at();
INSERT INTO users(name) VALUES ('a'),('bb');
UPDATE users SET name = name || 'x' WHERE id = 1 RETURNING *;
--> 1|ax|2026-01-01 00:00:00|2
SELECT * FROM users ORDER BY id;
--> 1|ax|2026-01-01 00:00:00|2
--> 2|bb|NULL|2
CREATE TABLE audit(op text, tab text, old_row text, new_row text, n serial);
CREATE FUNCTION audit() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE o text; w text;
BEGIN
  IF TG_OP IN ('UPDATE','DELETE') THEN o := OLD.id::text || ':' || coalesce(OLD.name,'-'); END IF;
  IF TG_OP <> 'DELETE' THEN w := NEW.id || ':' || NEW.name; END IF;
  INSERT INTO audit(op,tab,old_row,new_row) VALUES (TG_OP, TG_TABLE_NAME, o, w);
  IF TG_OP = 'DELETE' THEN RETURN OLD; END IF;
  RETURN NEW;
END $$;
CREATE TRIGGER aud AFTER INSERT OR UPDATE OR DELETE ON users FOR EACH ROW EXECUTE FUNCTION audit();
INSERT INTO users(name) VALUES ('ccc');
DELETE FROM users WHERE id = 2;
SELECT * FROM audit ORDER BY n;
--> INSERT|users|NULL|3:ccc|1
--> DELETE|users|2:bb|NULL|2
DO $$ BEGIN INSERT INTO bs VALUES (1,1); EXCEPTION WHEN unique_violation THEN RAISE NOTICE 'caught %', SQLERRM; END $$;
--> NOTICE: caught duplicate key value violates unique constraint "bs_pkey"
SELECT name FROM users ORDER BY id;
--> ax
--> ccc

-- Functions and triggers as the reference shows them, and DROP FUNCTION.
CREATE TABLE stock (item_id int primary key, count int);
INSERT INTO stock VALUES (1, 10);
CREATE FUNCTION take_from_stock(item INTEGER, wanted INTEGER) RETURNS INTEGER LANGUAGE plpgsql AS $$
DECLARE
  there INTEGER;
BEGIN
  SELECT count INTO there FROM stock WHERE item_id = item FOR UPDATE;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'there is no item %', item USING ERRCODE = 'no_data_found';
  ELSIF there < wanted THEN
    RAISE EXCEPTION 'only % left', there;
  END IF;
  UPDATE stock SET count = count - wanted WHERE item_id = item;
  RETURN there - wanted;
END;
$$;
SELECT take_from_stock(1, 3), take_from_stock(1, 3);
--> 7|4
SELECT take_from_stock(1, 30);
--> ERROR P0001: only 4 left
SELECT take_from_stock(2, 3);
--> ERROR P0002: there is no item 2
CREATE TABLE users (id serial primary key, name text);
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM users WHERE name = 'admin') THEN
    INSERT INTO users (name) VALUES ('admin');
  END IF;
END $$;
SELECT * FROM users;
--> 1|admin
DO $$
DECLARE
  c CONSTANT int := 5;
  nn int NOT NULL DEFAULT 3;
  u users%ROWTYPE;
  n users.name%TYPE;
  r record;
  arr int[] := '{1,2,3}';
  x int;
  other ALIAS FOR c;
  cnt int;
  row_no int := 0;
BEGIN
  SELECT * INTO u FROM users;
  n := u.name || other;
  FOREACH x IN ARRAY arr LOOP CONTINUE WHEN x = 2; row_no := row_no + x; END LOOP;
  WHILE row_no < 10 LOOP row_no := row_no + 1; EXIT WHEN row_no = 9; END LOOP;
  FOR r IN SELECT id, name FROM users LOOP RAISE INFO '% %', r.id, r; END LOOP;
  EXECUTE format('INSERT INTO %I (name) VALUES ($1)', 'users') USING 'dyn';
  GET DIAGNOSTICS cnt = ROW_COUNT;
  CASE row_no WHEN 9 THEN RAISE NOTICE 'nine % % %', n, nn, cnt; ELSE NULL; END CASE;
  BEGIN
    INSERT INTO users VALUES (1, 'again');
  EXCEPTION WHEN unique_violation THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM;
  END;
  ASSERT row_no = 8, 'eight';
END $$;
--> INFO: 1 (1,admin)
--> NOTICE: nine admin5 3 1
--> NOTICE: 23505 duplicate key value violates unique constraint "users_pkey"
--> ERROR P0004: eight
DROP FUNCTION take_from_stock(int);
--> ERROR 42883: function take_from_stock(integer) does not exist
DROP FUNCTION take_from_stock(int, int);
CREATE FUNCTION lv() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE '% % % % % % %', TG_OP, TG_TABLE_NAME, TG_NAME, TG_WHEN, TG_LEVEL, TG_NARGS, TG_ARGV[0]; RETURN NEW; END $$;
CREATE TRIGGER a1 BEFORE INSERT OR UPDATE OR DELETE ON users FOR EACH ROW EXECUTE FUNCTION lv('one');
CREATE TRIGGER a2 AFTER TRUNCATE ON users EXECUTE FUNCTION lv();
INSERT INTO users (name) VALUES ('t');
--> NOTICE: INSERT users a1 BEFORE ROW 1 one
UPDATE users SET name = 'q' WHERE id = 1;
--> NOTICE: UPDATE users a1 BEFORE ROW 1 one
DELETE FROM users WHERE id = 1;
--> NOTICE: DELETE users a1 BEFORE ROW 1 one
SELECT count(*) FROM users;
--> 2
TRUNCATE users;
--> NOTICE: TRUNCATE users a2 AFTER STATEMENT 0 <NULL>
DROP FUNCTION lv();
--> ERROR 2BP01: cannot drop function lv() because other objects depend on it
ALTER TABLE users DISABLE TRIGGER a1;
INSERT INTO users (name) VALUES ('t');
ALTER TABLE users ENABLE TRIGGER ALL;
INSERT INTO users (name) VALUES ('t');
--> NOTICE: INSERT users a1 BEFORE ROW 1 one
CREATE FUNCTION named(a int, b int DEFAULT 2) RETURNS int LANGUAGE sql STRICT RETURN a * 10 + b;
SELECT named(1, b => 3), named(1), named(NULL, 1), named(b => 5, a => 6);
--> 13|12|NULL|65
DROP FUNCTION nothing_there;
--> ERROR 42883: could not find a function named "nothing_there"
DROP FUNCTION IF EXISTS nothing_there;
--> NOTICE: function nothing_there() does not exist, skipping
DROP FUNCTION named(a int, b int);
DROP FUNCTION take_from_stock(numeric);
--> ERROR 42883: function take_from_stock(numeric) does not exist

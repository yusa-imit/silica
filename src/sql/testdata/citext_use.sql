CREATE EXTENSION citext;
CREATE DOMAIN email AS citext CHECK (VALUE ~ '^[a-z0-9.]+@[a-z.]+$');
SELECT 'Kim@Example.com'::email;
--> Kim@Example.com
SELECT 'nix'::email;
--> ERROR 23514: value for domain email violates check constraint "email_check"
CREATE TABLE users (id serial PRIMARY KEY, mail email UNIQUE, nick citext NOT NULL CHECK (nick <> 'admin'), t text, v varchar(10));
INSERT INTO users (mail, nick, t, v) VALUES ('Kim@Example.com', 'Kim', 'kim', 'KIM');
INSERT INTO users (mail, nick, t, v) VALUES ('kim@example.COM', 'x', 'kim', 'KIM');
--> ERROR 23505: duplicate key value violates unique constraint "users_mail_key"
INSERT INTO users (mail, nick) VALUES ('a@b.c', 'ADMIN');
--> ERROR 23514: new row for relation "users" violates check constraint "users_nick_check"
INSERT INTO users (mail, nick) VALUES ('kim@example.COM', 'x') ON CONFLICT (mail) DO UPDATE SET nick = 'changed' RETURNING mail, nick;
--> Kim@Example.com|changed
SELECT id FROM users WHERE mail = 'KIM@example.com';
--> 1
SELECT id FROM users WHERE nick = 'CHANGED';
--> 1
SELECT nick = t, nick = v, t = nick, v = nick FROM users;
--> f|f|f|f
SELECT id FROM users WHERE nick LIKE 'CH%';
--> 1
SELECT id FROM users WHERE nick ~ '^CH';
--> 1
SELECT id FROM users WHERE nick !~ '^CH';
SELECT id FROM users WHERE nick BETWEEN 'CA' AND 'CZ';
--> 1
CREATE INDEX ON users (lower(nick));
CREATE INDEX nick_i ON users (nick) WHERE nick <> 'NOBODY';
CREATE POLICY p ON users USING (nick = 'Changed');
CREATE FUNCTION same(a citext, b citext) RETURNS boolean LANGUAGE sql AS 'SELECT a = b';
SELECT same('A', 'a'), same('A', 'b');
--> t|f
CREATE FUNCTION low() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN IF NEW.nick = 'BOSS' THEN NEW.nick := 'the ' || NEW.nick; END IF; RETURN NEW; END $$;
CREATE TRIGGER tr BEFORE INSERT ON users FOR EACH ROW EXECUTE FUNCTION low();
INSERT INTO users (nick) VALUES ('boss') RETURNING nick;
--> the boss
CREATE FUNCTION f(x text) RETURNS text LANGUAGE plpgsql AS $$ DECLARE c citext := x; BEGIN IF c = 'ABC' THEN RETURN 'yes'; ELSE RETURN 'no'; END IF; END $$;
SELECT f('abc'), f('abd');
--> yes|no
SELECT max(nick), min(nick), count(DISTINCT nick) FROM users;
--> the boss|changed|2
SELECT nick FROM users ORDER BY nick DESC;
--> the boss
--> changed
SELECT nick || '!', nick || nick = 'BOSSBOSS', length(nick), upper(nick) FROM users WHERE id = 1;
--> changed!|f|7|CHANGED
CREATE VIEW vu AS SELECT nick FROM users WHERE nick = 'THE BOSS';
SELECT * FROM vu;
--> the boss
SELECT pg_typeof(nick), pg_typeof(mail), pg_typeof(nick || 'a'), pg_typeof(lower(nick)), pg_typeof(max(nick)), pg_typeof(coalesce(nick, 'a')) FROM users GROUP BY nick, mail LIMIT 1;
--> citext|email|text|text|citext|citext
SELECT CASE nick WHEN 'CHANGED' THEN 1 ELSE 2 END FROM users ORDER BY id;
--> 1
--> 2
SELECT nullif(nick, 'CHANGED') FROM users ORDER BY id;
--> NULL
--> the boss
SELECT greatest('a'::citext, 'B'), least('b'::citext, 'A');
--> B|A
SELECT nick = ANY ('{changed,X}') FROM users ORDER BY id;
--> t
--> f
SELECT nick = ANY (ARRAY['CHANGED', 'X']) FROM users ORDER BY id;
--> f
--> f
SELECT nick IN (SELECT 'CHANGED'::citext) FROM users ORDER BY id;
--> t
--> f
SELECT nick IS DISTINCT FROM 'CHANGED' FROM users ORDER BY id;
--> f
--> t
SELECT ('a'::citext, 1) = ('A'::citext, 1), ROW('b'::citext) < ROW('A'::citext);
--> t|f
ALTER TABLE users ALTER COLUMN t TYPE citext;
SELECT t = 'KIM' FROM users ORDER BY id;
--> t
--> NULL
ALTER TABLE users ALTER COLUMN t TYPE text;
SELECT t = 'KIM' FROM users ORDER BY id;
--> f
--> NULL
SELECT row_to_json(x) FROM (SELECT nick FROM users WHERE id = 1) x;
--> {"nick":"changed"}
SELECT jsonb_build_object('a', nick), to_jsonb(nick) FROM users WHERE id = 1;
--> {"a": "changed"}|"changed"
SELECT mail::text = 'KIM@example.com' FROM users WHERE id = 1;
--> f
SELECT regexp_replace('Abc'::citext, 'B', 'x'), regexp_replace('Abc'::citext, 'B', 'x', 'c'), replace('AbA'::citext, 'a', 'z'), split_part('aXb'::citext, 'x', 2), strpos('abC'::citext, 'c'), translate('aBc'::citext, 'b', 'z');
--> Axc|Abc|zbz|b|3|azc
SELECT position('C' in 'abc'::citext), left('abc'::citext, 1), substr('abc'::citext, 2), reverse('abc'::citext), trim('  a '::citext) = 'A', md5('a'::citext);
--> 0|a|bc|cba|f|0cc175b9c0f1b6a831c399e269772661
SELECT 'ÉCOLE'::citext = 'école', 'Straße'::citext = 'STRASSE';
--> t|f
SELECT 'a'::citext < 'B'::citext, 'a'::text < 'B'::text, 'a'::citext < 'B'::text;
--> t|f|f

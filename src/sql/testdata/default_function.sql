-- A function in a DEFAULT runs for each new row, and not before.
CREATE TABLE audit(what text);
CREATE FUNCTION note() RETURNS int LANGUAGE plpgsql AS $$ BEGIN INSERT INTO audit VALUES ('called'); RETURN 1; END $$;
CREATE FUNCTION loud(n int) RETURNS int LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE 'called with %', n; RETURN n; END $$;
CREATE FUNCTION fails() RETURNS int LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'never'; END $$;
CREATE FUNCTION word() RETURNS text LANGUAGE sql AS $$ SELECT 'word' $$;
CREATE TABLE t(id int, n int DEFAULT note(), m int DEFAULT loud(2) + 1, w text DEFAULT upper(word()), v varchar(10) DEFAULT word());
CREATE TABLE f(id int, n int DEFAULT fails());
CREATE DOMAIN d AS int DEFAULT loud(5) CHECK (VALUE > 0);
ALTER DOMAIN d SET DEFAULT loud(6);
SELECT count(*) FROM audit;
--> 0
INSERT INTO t(id) VALUES (1), (2);
--> NOTICE: called with 2
--> NOTICE: called with 2
SELECT * FROM t;
--> 1|1|3|WORD|word
--> 2|1|3|WORD|word
SELECT count(*) FROM audit;
--> 2
INSERT INTO f(id) VALUES (1);
--> ERROR P0001: never
INSERT INTO f VALUES (1, 1);
ALTER TABLE t ALTER COLUMN n SET DEFAULT note() + 10;
SELECT count(*) FROM audit;
--> 2
ALTER TABLE t ADD COLUMN k int DEFAULT note();
SELECT count(*) FROM audit;
--> 4
CREATE TABLE u(id int, x d);
INSERT INTO u(id) VALUES (1) RETURNING *;
--> NOTICE: called with 6
--> 1|6
CREATE TABLE w(id int, n int DEFAULT loud(id));
--> ERROR 0A000: cannot use column reference in DEFAULT expression
CREATE TABLE w(id int, n int DEFAULT loud((SELECT 1)));
--> ERROR 0A000: cannot use subquery in DEFAULT expression
CREATE TABLE w(id int, n int DEFAULT word());
--> ERROR 42804: column "n" is of type integer but default expression is of type text
CREATE TABLE w(id int, n boolean DEFAULT loud(1));
--> ERROR 42804: column "n" is of type boolean but default expression is of type integer
CREATE TABLE w(id int, n numeric(5, 2) DEFAULT loud(1));
CREATE TABLE w2(id int, n float DEFAULT loud(1), i text DEFAULT loud(1));
SELECT count(*) FROM audit;
--> 4

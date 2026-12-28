-- Functions and triggers that call themselves.
CREATE FUNCTION fact(n bigint) RETURNS bigint LANGUAGE sql AS 'SELECT CASE WHEN n <= 1 THEN 1 ELSE n * fact(n - 1) END';
SELECT fact(20);
--> 2432902008176640000
CREATE FUNCTION endless(n int) RETURNS int LANGUAGE sql AS 'SELECT endless(n + 1)';
SELECT endless(1);
--> ERROR 54001: stack depth limit exceeded
CREATE FUNCTION rec(n int) RETURNS int LANGUAGE plpgsql AS $$ BEGIN IF n = 0 THEN RETURN 0; END IF; RETURN 1 + rec(n - 1); END $$;
SELECT rec(100);
--> 100
SELECT rec(-1);
--> ERROR 54001: stack depth limit exceeded
SELECT rec(100);
--> 100
CREATE TABLE a (n int);
CREATE FUNCTION tr() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN IF NEW.n > 0 THEN INSERT INTO a VALUES (NEW.n - 1); END IF; RETURN NEW; END $$;
CREATE TRIGGER tr BEFORE INSERT ON a FOR EACH ROW EXECUTE FUNCTION tr();
INSERT INTO a VALUES (50);
SELECT count(*), min(n), max(n) FROM a;
--> 51|0|50
INSERT INTO a VALUES (100000);
--> ERROR 54001: stack depth limit exceeded
SELECT count(*), min(n), max(n) FROM a;
--> 51|0|50
DO $$ BEGIN PERFORM rec(-1); EXCEPTION WHEN statement_too_complex THEN RAISE NOTICE 'deep %', SQLERRM; END $$;
--> NOTICE: deep stack depth limit exceeded
CREATE TABLE b (n int);
CREATE FUNCTION af() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN INSERT INTO b VALUES (NEW.n + 1); RETURN NULL; END $$;
CREATE TRIGGER af AFTER INSERT ON b FOR EACH ROW EXECUTE FUNCTION af();
INSERT INTO b VALUES (1);
--> ERROR 54001: stack depth limit exceeded
SELECT count(*) FROM b;
--> 0

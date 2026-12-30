CREATE SCHEMA app;
CREATE TYPE mood AS ENUM ('sad', 'ok');
CREATE TABLE app.person (id serial PRIMARY KEY, name varchar(10) NOT NULL, mood mood, born date);
CREATE TABLE app.email (person_id int REFERENCES app.person ON DELETE CASCADE, address text, PRIMARY KEY (person_id));
CREATE VIEW app.contact AS SELECT p.id, p.name, p.mood, p.born, e.address FROM app.person p LEFT JOIN app.email e ON e.person_id = p.id;
CREATE FUNCTION app.contact_write() RETURNS trigger LANGUAGE plpgsql AS $$ DECLARE n int; BEGIN IF TG_OP = 'INSERT' THEN INSERT INTO app.person (name, mood, born) VALUES (NEW.name, NEW.mood, NEW.born) RETURNING id INTO n; NEW.id := n; IF NEW.address IS NOT NULL THEN INSERT INTO app.email VALUES (n, NEW.address); END IF; RETURN NEW; ELSIF TG_OP = 'UPDATE' THEN UPDATE app.person SET name = NEW.name, mood = NEW.mood, born = NEW.born WHERE id = OLD.id; IF NOT FOUND THEN RETURN NULL; END IF; IF NEW.address IS DISTINCT FROM OLD.address THEN INSERT INTO app.email VALUES (OLD.id, NEW.address) ON CONFLICT (person_id) DO UPDATE SET address = EXCLUDED.address; END IF; RETURN NEW; END IF; DELETE FROM app.person WHERE id = OLD.id; IF NOT FOUND THEN RETURN NULL; END IF; RETURN OLD; END $$;
CREATE TRIGGER contact_io INSTEAD OF INSERT OR UPDATE OR DELETE ON app.contact FOR EACH ROW EXECUTE FUNCTION app.contact_write();
INSERT INTO app.contact (name, mood, born, address) VALUES ('Ann', 'ok', '2000-01-02', 'ann@x'), ('Bob', NULL, NULL, NULL) RETURNING *;
--> 1|Ann|ok|2000-01-02|ann@x
--> 2|Bob|NULL|NULL|NULL
INSERT INTO app.contact (name, mood) VALUES ('Eve', 'angry');
--> ERROR 22P02: invalid input value for enum mood: "angry"
INSERT INTO app.contact (name) VALUES ('much too long a name');
--> ERROR 22001: value too long for type character varying(10)
INSERT INTO app.contact (name, born) VALUES ('Dan', 'no date');
--> ERROR 22007: invalid input syntax for type date: "no date"
INSERT INTO app.contact (name) VALUES (NULL);
--> ERROR 23502: null value in column "name" of relation "person" violates not-null constraint
INSERT INTO app.contact (nosuch) VALUES (1);
--> ERROR 42703: column "nosuch" of relation "contact" does not exist
INSERT INTO app.contact (name, name) VALUES ('a', 'b');
--> ERROR 42701: column "name" specified more than once
INSERT INTO app.contact VALUES (1, 'a', 'ok', NULL, NULL, 6);
--> ERROR 42601: INSERT has more expressions than target columns
INSERT INTO app.contact (id, name) VALUES (1);
--> ERROR 42601: INSERT has more target columns than expressions
SET search_path = app, public;
UPDATE contact AS c SET address = c.name || '@new', mood = 'sad' WHERE c.address IS NULL RETURNING c.id, c.address, mood, name;
--> 2|Bob@new|sad|Bob
UPDATE contact SET name = name || '!' RETURNING *;
--> 1|Ann!|ok|2000-01-02|ann@x
--> 2|Bob!|sad|NULL|Bob@new
UPDATE contact c SET name = v.n FROM (VALUES (1, 'one'), (1, 'uno'), (2, 'two')) AS v (i, n) WHERE v.i = c.id RETURNING c.*, v.*;
--> 1|one|ok|2000-01-02|ann@x|1|one
--> 1|uno|ok|2000-01-02|ann@x|1|uno
--> 2|two|sad|NULL|Bob@new|2|two
SELECT * FROM contact ORDER BY id;
--> 1|uno|ok|2000-01-02|ann@x
--> 2|two|sad|NULL|Bob@new
UPDATE contact c SET name = o.name FROM contact o WHERE o.id = c.id + 1 RETURNING c.id, c.name, o.id, o.name;
--> 1|two|2|two
UPDATE contact SET born = born + 1 WHERE born IS NOT NULL RETURNING born, (SELECT count(*) FROM person);
--> 2000-01-03|2
UPDATE contact SET nosuch = 1;
--> ERROR 42703: column "nosuch" of relation "contact" does not exist
UPDATE contact SET name = 'a', name = 'b';
--> ERROR 42601: multiple assignments to same column "name"
UPDATE contact SET (name, address) = ('x', 'y') WHERE id = 2 RETURNING name, address;
--> x|y
UPDATE contact SET name = DEFAULT WHERE id = 2;
--> ERROR 23502: null value in column "name" of relation "person" violates not-null constraint
WITH gone AS (DELETE FROM contact WHERE id = 2 RETURNING *), new AS (INSERT INTO contact (name) SELECT name || '2' FROM gone RETURNING *) SELECT 'gone', id, name FROM gone UNION ALL SELECT 'new', id, name FROM new;
--> gone|2|x
--> new|4|x2
SELECT * FROM contact ORDER BY id;
--> 1|two|ok|2000-01-03|ann@x
--> 4|x2|NULL|NULL|NULL
INSERT INTO contact (name, address) SELECT name || 'c', 'copy' FROM contact WHERE id < 10;
SELECT count(*) FROM contact;
--> 4
CREATE FUNCTION upper_name() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN IF NEW.name = 'skip' THEN RETURN NULL; END IF; NEW.name := upper(NEW.name); RETURN NEW; END $$;
CREATE TRIGGER a_first INSTEAD OF INSERT ON contact FOR EACH ROW EXECUTE FUNCTION upper_name();
INSERT INTO contact (name) VALUES ('low'), ('skip'), ('last') RETURNING name;
--> LOW
--> LAST
CREATE FUNCTION told() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE '% % %', TG_NAME, TG_OP, array_to_string(TG_ARGV, '+'); RETURN NULL; END $$;
CREATE TRIGGER s AFTER INSERT ON contact FOR EACH STATEMENT WHEN (pg_trigger_depth() < 1) EXECUTE FUNCTION told('a', 'b');
INSERT INTO contact (name) VALUES ('x');
--> NOTICE: s INSERT a+b
CREATE TRIGGER s2 AFTER UPDATE OF name ON contact FOR EACH STATEMENT EXECUTE FUNCTION told();
UPDATE contact SET name = 'z' WHERE name = 'X';
--> NOTICE: s2 UPDATE <NULL>
UPDATE contact SET mood = 'ok' WHERE name = 'z';
DO $$ DECLARE r record; n int; BEGIN FOR r IN SELECT * FROM contact WHERE name LIKE 'L%' LOOP DELETE FROM contact WHERE id = r.id; GET DIAGNOSTICS n = ROW_COUNT; RAISE NOTICE '% rows', n; END LOOP; END $$;
--> NOTICE: 1 rows
--> NOTICE: 1 rows
PREPARE up (int, text) AS UPDATE contact SET name = $2 WHERE id = $1 RETURNING id, name;
EXECUTE up (1, 'prep');
--> NOTICE: s2 UPDATE <NULL>
--> 1|prep
EXECUTE up (99, 'prep');
--> NOTICE: s2 UPDATE <NULL>
DEALLOCATE up;
CREATE ROLE io_writer;
CREATE ROLE io_reader;
GRANT USAGE ON SCHEMA app TO io_writer, io_reader;
GRANT SELECT, INSERT, UPDATE (name), DELETE ON contact TO io_writer;
GRANT SELECT ON contact TO io_reader;
ALTER FUNCTION contact_write() SECURITY DEFINER;
SET ROLE io_writer;
INSERT INTO contact (name) VALUES ('w');
--> NOTICE: s INSERT a+b
UPDATE contact SET name = 'ww' WHERE name = 'W';
--> NOTICE: s2 UPDATE <NULL>
UPDATE contact SET mood = 'ok' WHERE name = 'ww';
--> ERROR 42501: permission denied for view contact
DELETE FROM contact WHERE name = 'ww' RETURNING name;
--> ww
SELECT count(*) FROM person;
--> ERROR 42501: permission denied for table person
SET ROLE io_reader;
INSERT INTO contact (name) VALUES ('w');
--> ERROR 42501: permission denied for view contact
DELETE FROM contact;
--> ERROR 42501: permission denied for view contact
RESET ROLE;
DROP VIEW contact;
SELECT count(*) FROM pg_trigger WHERE NOT tgisinternal;
--> 0
CREATE VIEW stats AS SELECT mood, count(*) AS n FROM person GROUP BY mood;
UPDATE stats SET n = 0;
--> ERROR 55000: cannot update view "stats"
INSERT INTO stats VALUES ('ok', 1);
--> ERROR 55000: cannot insert into view "stats"
DELETE FROM stats;
--> ERROR 55000: cannot delete from view "stats"
CREATE VIEW d AS SELECT DISTINCT name FROM person;
DELETE FROM d;
--> ERROR 55000: cannot delete from view "d"
CREATE VIEW l AS SELECT name FROM person LIMIT 1;
UPDATE l SET name = 'x';
--> ERROR 55000: cannot update view "l"
CREATE VIEW u AS SELECT name FROM person UNION SELECT 'x';
INSERT INTO u VALUES ('x');
--> ERROR 55000: cannot insert into view "u"
CREATE VIEW ag AS SELECT max(name) AS name FROM person;
INSERT INTO ag VALUES ('x');
--> ERROR 55000: cannot insert into view "ag"
CREATE VIEW win AS SELECT name, row_number() OVER () AS r FROM person;
INSERT INTO win VALUES ('x');
--> ERROR 55000: cannot insert into view "win"
CREATE VIEW w AS WITH q AS (SELECT 1 AS a) SELECT a FROM q;
INSERT INTO w VALUES (1);
--> ERROR 55000: cannot insert into view "w"
CREATE VIEW h AS SELECT 1 AS one FROM person HAVING true;
INSERT INTO h VALUES (1);
--> ERROR 55000: cannot insert into view "h"
CREATE VIEW sr AS SELECT generate_series(1, id) AS g FROM person;
INSERT INTO sr VALUES (1);
--> ERROR 55000: cannot insert into view "sr"
CREATE VIEW calc AS SELECT id, name || '?' AS q FROM person;
INSERT INTO calc VALUES (1, 'x');
--> ERROR 0A000: cannot insert into column "q" of view "calc"
INSERT INTO calc (id, q) VALUES (1, 'x');
--> ERROR 0A000: cannot insert into column "q" of view "calc"
UPDATE calc SET q = 'x';
--> ERROR 0A000: cannot update column "q" of view "calc"
MERGE INTO calc USING (VALUES (1)) AS v (i) ON calc.id = v.i WHEN MATCHED THEN DELETE;
--> ERROR 0A000: cannot execute MERGE on relation "calc"

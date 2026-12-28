-- Triggers that keep whole rows, as in NEW.* and to_jsonb(OLD).
CREATE TABLE emp (empname text NOT NULL, salary integer);
CREATE TABLE emp_audit(operation char(1) NOT NULL, who text, empname text NOT NULL, salary integer);
CREATE OR REPLACE FUNCTION process_emp_audit() RETURNS TRIGGER AS $emp_audit$
    BEGIN
        IF (TG_OP = 'DELETE') THEN
            INSERT INTO emp_audit SELECT 'D', 'me', OLD.*;
        ELSIF (TG_OP = 'UPDATE') THEN
            INSERT INTO emp_audit SELECT 'U', 'me', NEW.*;
        ELSIF (TG_OP = 'INSERT') THEN
            INSERT INTO emp_audit VALUES ('I', 'me', NEW.*);
        END IF;
        RETURN NULL;
    END;
$emp_audit$ LANGUAGE plpgsql;
CREATE TRIGGER emp_audit AFTER INSERT OR UPDATE OR DELETE ON emp FOR EACH ROW EXECUTE FUNCTION process_emp_audit();
INSERT INTO emp VALUES ('a', 1), ('b', 2);
UPDATE emp SET salary = salary * 10;
DELETE FROM emp WHERE empname = 'a';
SELECT * FROM emp_audit;
--> I|me|a|1
--> I|me|b|2
--> U|me|a|10
--> U|me|b|20
--> D|me|a|10
CREATE TABLE log (id serial, op text, data jsonb, old jsonb);
CREATE FUNCTION jlog() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN INSERT INTO log (op, data, old) VALUES (TG_OP, to_jsonb(NEW), to_jsonb(OLD)); RETURN NULL; END $$;
CREATE TRIGGER jlog AFTER INSERT OR UPDATE OR DELETE ON emp FOR EACH ROW EXECUTE FUNCTION jlog();
INSERT INTO emp VALUES ('c', NULL);
UPDATE emp SET salary = 5 WHERE empname = 'c';
DELETE FROM emp WHERE empname = 'c';
SELECT op, data, old FROM log ORDER BY id;
--> INSERT|{"salary": null, "empname": "c"}|NULL
--> UPDATE|{"salary": 5, "empname": "c"}|{"salary": null, "empname": "c"}
--> DELETE|NULL|{"salary": 5, "empname": "c"}
CREATE FUNCTION rj() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE '% %', row_to_json(NEW), NEW; IF NEW IS DISTINCT FROM OLD THEN RAISE NOTICE 'changed'; END IF; IF NEW = OLD THEN RAISE NOTICE 'same'; END IF; IF ROW(NEW.*) IS DISTINCT FROM ROW(OLD.*) THEN RAISE NOTICE 'changed row'; END IF; RETURN NEW; END $$;
CREATE TRIGGER rj BEFORE UPDATE ON emp FOR EACH ROW EXECUTE FUNCTION rj();
UPDATE emp SET salary = 1;
--> NOTICE: {"empname":"b","salary":1} (b,1)
--> NOTICE: changed
--> NOTICE: changed row
UPDATE emp SET salary = 1;
--> NOTICE: {"empname":"b","salary":1} (b,1)
--> NOTICE: same
CREATE TRIGGER chg AFTER UPDATE ON emp FOR EACH ROW WHEN (OLD.* IS DISTINCT FROM NEW.*) EXECUTE FUNCTION jlog();
UPDATE emp SET salary = 1;
--> NOTICE: {"empname":"b","salary":1} (b,1)
--> NOTICE: same
UPDATE emp SET salary = 2;
--> NOTICE: {"empname":"b","salary":2} (b,2)
--> NOTICE: changed
--> NOTICE: changed row
SELECT count(*) FROM log;
--> 8
DO $$ DECLARE r emp%ROWTYPE; q record; BEGIN SELECT * INTO r FROM emp; r.salary := 9; INSERT INTO emp VALUES (r.*); INSERT INTO emp SELECT r.*; SELECT r.* INTO q; RAISE NOTICE '%', q; q := r; RAISE NOTICE '%', q.salary; r := ROW('x', 3); RAISE NOTICE '%', r; r := NULL; RAISE NOTICE '% %', r, r IS NULL; END $$;
--> NOTICE: (b,9)
--> NOTICE: 9
--> NOTICE: (x,3)
--> NOTICE: <NULL> t
SELECT * FROM emp ORDER BY empname, salary;
--> b|2
--> b|9
--> b|9
DO $$ DECLARE r record; BEGIN FOR r IN SELECT emp.*, 1 AS one FROM emp ORDER BY salary LOOP UPDATE emp SET salary = r.salary + r.one WHERE empname = r.empname AND salary = r.salary; RAISE NOTICE '%', to_jsonb(r); END LOOP; END $$;
--> NOTICE: {"empname":"b","salary":3} (b,3)
--> NOTICE: changed
--> NOTICE: changed row
--> NOTICE: {"one": 1, "salary": 2, "empname": "b"}
--> NOTICE: {"empname":"b","salary":10} (b,10)
--> NOTICE: changed
--> NOTICE: changed row
--> NOTICE: {"empname":"b","salary":10} (b,10)
--> NOTICE: changed
--> NOTICE: changed row
--> NOTICE: {"one": 1, "salary": 9, "empname": "b"}
--> NOTICE: {"one": 1, "salary": 9, "empname": "b"}

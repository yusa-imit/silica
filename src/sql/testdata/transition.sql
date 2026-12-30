CREATE TABLE t (id int, v text);
CREATE FUNCTION w() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN BEGIN UPDATE nt SET v = 'x'; EXCEPTION WHEN others THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; END; BEGIN DELETE FROM nt; EXCEPTION WHEN others THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; END; BEGIN INSERT INTO nt VALUES (1, 'x'); EXCEPTION WHEN others THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; END; BEGIN MERGE INTO nt USING t ON t.id = nt.id WHEN MATCHED THEN DELETE; EXCEPTION WHEN others THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; END; BEGIN PERFORM id FROM nt FOR UPDATE; EXCEPTION WHEN others THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; END; BEGIN PERFORM ctid FROM nt; EXCEPTION WHEN others THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; END; BEGIN PERFORM * FROM nt TABLESAMPLE BERNOULLI (100); EXCEPTION WHEN others THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; END; BEGIN PERFORM other(); EXCEPTION WHEN others THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; END; BEGIN PERFORM id FROM ONLY nt; RAISE NOTICE 'only is fine'; EXCEPTION WHEN others THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; END; BEGIN PERFORM id, v FROM nt GROUP BY id; EXCEPTION WHEN others THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; END; BEGIN PERFORM 'nt'::regclass; EXCEPTION WHEN others THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; END; BEGIN PERFORM nosuch FROM nt; EXCEPTION WHEN others THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; END; RETURN NULL; END $$;
CREATE FUNCTION other() RETURNS bigint LANGUAGE sql AS 'SELECT 1::bigint';
CREATE OR REPLACE FUNCTION other() RETURNS bigint LANGUAGE plpgsql AS $$ BEGIN RETURN (SELECT count(*) FROM nt); END $$;
CREATE TRIGGER w AFTER INSERT ON t REFERENCING NEW TABLE AS nt FOR EACH STATEMENT EXECUTE FUNCTION w();
INSERT INTO t VALUES (1, 'a'), (2, 'b');
--> NOTICE: 0A000 relation "nt" cannot be the target of a modifying statement
--> NOTICE: 0A000 relation "nt" cannot be the target of a modifying statement
--> NOTICE: 0A000 relation "nt" cannot be the target of a modifying statement
--> NOTICE: 0A000 relation "nt" cannot be the target of a modifying statement
--> NOTICE: 42703 column "ctid" does not exist
--> NOTICE: 0A000 TABLESAMPLE clause can only be applied to tables and materialized views
--> NOTICE: 42P01 relation "nt" does not exist
--> NOTICE: only is fine
--> NOTICE: 42803 column "nt.v" must appear in the GROUP BY clause or be used in an aggregate function
--> NOTICE: 42P01 relation "nt" does not exist
--> NOTICE: 42703 column "nosuch" does not exist
DROP TRIGGER w ON t;
CREATE FUNCTION r() RETURNS trigger LANGUAGE plpgsql AS $$ DECLARE x record; c int; s text; cur refcursor; h t%ROWTYPE; b boolean; BEGIN FOR x IN SELECT * FROM nt ORDER BY id LOOP RAISE NOTICE 'row % %', x.id, x.v; END LOOP; FOR x IN SELECT o.id, o.v AS old_v, n.v AS new_v FROM ot o JOIN nt n USING (id) WHERE o.v IS DISTINCT FROM n.v ORDER BY 1 LOOP RAISE NOTICE 'changed %', x; END LOOP; EXECUTE 'SELECT count(*) FROM nt WHERE id > $1' INTO c USING 0; RAISE NOTICE 'dynamic %', c; EXECUTE format('SELECT string_agg(v, %L ORDER BY v) FROM %I', '+', 'nt') INTO s; RAISE NOTICE 'format %', s; SELECT json_agg(nt ORDER BY id) INTO s FROM nt; RAISE NOTICE 'json %', s; SELECT to_jsonb(z) INTO s FROM nt AS z (a, b) ORDER BY a LIMIT 1; RAISE NOTICE 'renamed %', s; SELECT nt.* INTO h FROM nt ORDER BY id DESC LIMIT 1; RAISE NOTICE 'row type %', h; WITH nt AS (SELECT 7 AS seven) SELECT seven INTO c FROM nt; RAISE NOTICE 'with %', c; SELECT count(*) INTO c FROM public.nt; RAISE NOTICE 'table %', c; SELECT count(*) INTO c FROM nt a, nt b; RAISE NOTICE 'pairs %', c; c := (SELECT max(id) FROM nt); RAISE NOTICE 'max %', c; IF EXISTS (SELECT 1 FROM nt WHERE v = 'q') THEN RAISE NOTICE 'has q'; ELSE RAISE NOTICE 'no q'; END IF; OPEN cur FOR SELECT id FROM nt ORDER BY id; FETCH cur INTO c; RAISE NOTICE 'cursor %', c; CLOSE cur; FOR x IN SELECT TG_OP AS op, count(*) AS n FROM ot EXCEPT SELECT 'x', 0 LOOP RAISE NOTICE '%', x; END LOOP; INSERT INTO public.nt SELECT id + 100, v FROM nt; UPDATE t2 SET v = nt.v FROM nt WHERE nt.id = t2.id; GET DIAGNOSTICS c = ROW_COUNT; RAISE NOTICE 'updated %', c; DELETE FROM t2 USING nt WHERE nt.id = t2.id AND nt.id = 1; GET DIAGNOSTICS c = ROW_COUNT; RAISE NOTICE 'deleted %', c; SELECT min(id) INTO c FROM (TABLE nt) q; RAISE NOTICE 'min %', c; RETURN NULL; END $$;
CREATE TABLE nt (id int, v text);
CREATE TABLE t2 (id int, v text);
INSERT INTO t2 VALUES (1, '-'), (2, '-'), (5, '-');
CREATE TRIGGER r AFTER UPDATE ON t REFERENCING NEW TABLE AS nt OLD TABLE ot FOR EACH STATEMENT EXECUTE FUNCTION r();
UPDATE t SET v = v || '!' WHERE id = 1;
--> NOTICE: row 1 a!
--> NOTICE: changed (1,a,a!)
--> NOTICE: dynamic 1
--> NOTICE: format a!
--> NOTICE: json [{"id":1,"v":"a!"}]
--> NOTICE: renamed {"a": 1, "b": "a!"}
--> NOTICE: row type (1,a!)
--> NOTICE: with 7
--> NOTICE: table 0
--> NOTICE: pairs 1
--> NOTICE: max 1
--> NOTICE: no q
--> NOTICE: cursor 1
--> NOTICE: (UPDATE,1)
--> NOTICE: updated 1
--> NOTICE: deleted 1
--> NOTICE: min 1
UPDATE t SET v = CASE id WHEN 1 THEN 'q' ELSE v END;
--> NOTICE: row 1 q
--> NOTICE: row 2 b
--> NOTICE: changed (1,a!,q)
--> NOTICE: dynamic 2
--> NOTICE: format b+q
--> NOTICE: json [{"id":1,"v":"q"}, 
-->  {"id":2,"v":"b"}]
--> NOTICE: renamed {"a": 1, "b": "q"}
--> NOTICE: row type (2,b)
--> NOTICE: with 7
--> NOTICE: table 1
--> NOTICE: pairs 4
--> NOTICE: max 2
--> NOTICE: has q
--> NOTICE: cursor 1
--> NOTICE: (UPDATE,2)
--> NOTICE: updated 1
--> NOTICE: deleted 0
--> NOTICE: min 1
SELECT * FROM nt ORDER BY id;
--> 101|a!
--> 101|q
--> 102|b
SELECT * FROM t2 ORDER BY id;
--> 2|b
--> 5|-

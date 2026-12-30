CREATE TABLE t (id int PRIMARY KEY, v text DEFAULT 'none');
INSERT INTO t VALUES (1, 'a'), (2, 'b'), (3, 'c');
CREATE VIEW tv AS SELECT id, upper(v) AS v, id * 10 AS big FROM t;
CREATE VIEW agg AS SELECT count(*) AS n FROM t;
CREATE VIEW plain AS SELECT * FROM t;
CREATE FUNCTION say() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE '% % % % % old=% new=%', TG_NAME, TG_TABLE_NAME, TG_WHEN, TG_LEVEL, TG_OP, OLD, NEW; IF TG_OP = 'DELETE' THEN RETURN OLD; END IF; RETURN NEW; END $$;
CREATE FUNCTION write() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN IF TG_OP = 'INSERT' THEN INSERT INTO t VALUES (NEW.id, lower(NEW.v)); NEW.big := NEW.id * 10; RETURN NEW; ELSIF TG_OP = 'UPDATE' THEN UPDATE t SET id = NEW.id, v = lower(NEW.v) WHERE id = OLD.id; NEW.big := NEW.id * 10; RETURN NEW; ELSE IF OLD.id = 3 THEN RETURN NULL; END IF; DELETE FROM t WHERE id = OLD.id; RETURN OLD; END IF; END $$;
INSERT INTO tv VALUES (4, 'D', 0);
--> ERROR 0A000: cannot insert into column "v" of view "tv"
UPDATE tv SET v = 'X' WHERE id = 1;
--> ERROR 0A000: cannot update column "v" of view "tv"
DELETE FROM agg;
--> ERROR 55000: cannot delete from view "agg"
CREATE TRIGGER x INSTEAD OF INSERT ON t FOR EACH ROW EXECUTE FUNCTION say();
--> ERROR 42809: "t" is a table
CREATE TRIGGER x INSTEAD OF INSERT ON tv FOR EACH STATEMENT EXECUTE FUNCTION say();
--> ERROR 0A000: INSTEAD OF triggers must be FOR EACH ROW
CREATE TRIGGER x INSTEAD OF INSERT ON tv EXECUTE FUNCTION say();
--> ERROR 0A000: INSTEAD OF triggers must be FOR EACH ROW
CREATE TRIGGER x INSTEAD OF UPDATE OF v ON tv FOR EACH ROW EXECUTE FUNCTION say();
--> ERROR 0A000: INSTEAD OF triggers cannot have column lists
CREATE TRIGGER x INSTEAD OF INSERT ON tv FOR EACH ROW WHEN (NEW.id > 1) EXECUTE FUNCTION say();
--> ERROR 0A000: INSTEAD OF triggers cannot have WHEN conditions
CREATE TRIGGER x INSTEAD OF TRUNCATE ON tv FOR EACH ROW EXECUTE FUNCTION say();
--> ERROR 42809: "tv" is a view
CREATE TRIGGER x INSTEAD OF INSERT ON tv REFERENCING NEW TABLE AS nt FOR EACH ROW EXECUTE FUNCTION say();
--> ERROR 42809: "tv" is a view
CREATE TRIGGER x BEFORE INSERT ON tv FOR EACH ROW EXECUTE FUNCTION say();
--> ERROR 42809: "tv" is a view
CREATE TRIGGER x AFTER INSERT ON tv FOR EACH ROW EXECUTE FUNCTION say();
--> ERROR 42809: "tv" is a view
CREATE TRIGGER x BEFORE TRUNCATE ON tv FOR EACH STATEMENT EXECUTE FUNCTION say();
--> ERROR 42809: "tv" is a view
CREATE TRIGGER x AFTER INSERT ON tv REFERENCING NEW TABLE AS nt FOR EACH STATEMENT EXECUTE FUNCTION say();
--> ERROR 42809: "tv" is a view
CREATE TRIGGER x AFTER INSERT ON nosuch FOR EACH STATEMENT EXECUTE FUNCTION say();
--> ERROR 42P01: relation "nosuch" does not exist
CREATE TRIGGER tv_w INSTEAD OF INSERT OR UPDATE OR DELETE ON tv FOR EACH ROW EXECUTE FUNCTION write();
CREATE TRIGGER tv_b BEFORE INSERT OR UPDATE OR DELETE ON tv FOR EACH STATEMENT EXECUTE FUNCTION say();
CREATE TRIGGER tv_a AFTER INSERT OR UPDATE OR DELETE ON tv FOR EACH STATEMENT EXECUTE FUNCTION say();
CREATE TRIGGER tv_w INSTEAD OF INSERT ON tv FOR EACH ROW EXECUTE FUNCTION say();
--> ERROR 42710: trigger "tv_w" for relation "tv" already exists
SELECT tgname, tgtype, tgenabled, pg_get_triggerdef(oid) FROM pg_trigger WHERE NOT tgisinternal ORDER BY tgname;
--> tv_a|28|O|CREATE TRIGGER tv_a AFTER INSERT OR DELETE OR UPDATE ON public.tv FOR EACH STATEMENT EXECUTE FUNCTION say()
--> tv_b|30|O|CREATE TRIGGER tv_b BEFORE INSERT OR DELETE OR UPDATE ON public.tv FOR EACH STATEMENT EXECUTE FUNCTION say()
--> tv_w|93|O|CREATE TRIGGER tv_w INSTEAD OF INSERT OR DELETE OR UPDATE ON public.tv FOR EACH ROW EXECUTE FUNCTION write()
SELECT relname, relhastriggers FROM pg_class WHERE relname IN ('t', 'tv', 'agg') ORDER BY 1;
--> agg|f
--> t|f
--> tv|t
SELECT trigger_name, event_manipulation, event_object_table, action_order, action_condition, action_orientation, action_timing FROM information_schema.triggers ORDER BY 1, 2;
--> tv_a|DELETE|tv|1|NULL|STATEMENT|AFTER
--> tv_a|INSERT|tv|1|NULL|STATEMENT|AFTER
--> tv_a|UPDATE|tv|1|NULL|STATEMENT|AFTER
--> tv_b|DELETE|tv|1|NULL|STATEMENT|BEFORE
--> tv_b|INSERT|tv|1|NULL|STATEMENT|BEFORE
--> tv_b|UPDATE|tv|1|NULL|STATEMENT|BEFORE
--> tv_w|DELETE|tv|1|NULL|ROW|INSTEAD OF
--> tv_w|INSERT|tv|1|NULL|ROW|INSTEAD OF
--> tv_w|UPDATE|tv|1|NULL|ROW|INSTEAD OF
SELECT table_name, is_updatable, is_insertable_into, is_trigger_updatable, is_trigger_deletable, is_trigger_insertable_into FROM information_schema.views WHERE table_schema = 'public' ORDER BY 1;
--> agg|NO|NO|NO|NO|NO
--> plain|YES|YES|NO|NO|NO
--> tv|YES|YES|YES|YES|YES
SELECT pg_relation_is_updatable('tv'::regclass, false), pg_relation_is_updatable('tv'::regclass, true), pg_relation_is_updatable('plain'::regclass, false);
--> 28|28|28
INSERT INTO tv VALUES (4, 'D', 0);
--> NOTICE: tv_b tv BEFORE STATEMENT INSERT old=<NULL> new=<NULL>
--> NOTICE: tv_a tv AFTER STATEMENT INSERT old=<NULL> new=<NULL>
INSERT INTO tv (id) VALUES (5) RETURNING *;
--> NOTICE: tv_b tv BEFORE STATEMENT INSERT old=<NULL> new=<NULL>
--> NOTICE: tv_a tv AFTER STATEMENT INSERT old=<NULL> new=<NULL>
--> 5|NULL|50
INSERT INTO tv (v, id) VALUES ('F', 6), ('G', 7) RETURNING id, big, v;
--> NOTICE: tv_b tv BEFORE STATEMENT INSERT old=<NULL> new=<NULL>
--> NOTICE: tv_a tv AFTER STATEMENT INSERT old=<NULL> new=<NULL>
--> 6|60|F
--> 7|70|G
INSERT INTO tv SELECT id + 100, v FROM tv WHERE id < 3;
--> NOTICE: tv_b tv BEFORE STATEMENT INSERT old=<NULL> new=<NULL>
--> NOTICE: tv_a tv AFTER STATEMENT INSERT old=<NULL> new=<NULL>
UPDATE tv SET v = 'X' WHERE id = 1;
--> NOTICE: tv_b tv BEFORE STATEMENT UPDATE old=<NULL> new=<NULL>
--> NOTICE: tv_a tv AFTER STATEMENT UPDATE old=<NULL> new=<NULL>
UPDATE tv SET v = v || '!', big = 5 WHERE big >= 40 AND id < 100 RETURNING *;
--> NOTICE: tv_b tv BEFORE STATEMENT UPDATE old=<NULL> new=<NULL>
--> NOTICE: tv_a tv AFTER STATEMENT UPDATE old=<NULL> new=<NULL>
--> 4|D!|40
--> 5|NULL|50
--> 6|F!|60
--> 7|G!|70
UPDATE tv SET id = 200 FROM t WHERE t.id = tv.id AND t.v = 'x' RETURNING tv.*, t.v;
--> NOTICE: tv_b tv BEFORE STATEMENT UPDATE old=<NULL> new=<NULL>
--> NOTICE: tv_a tv AFTER STATEMENT UPDATE old=<NULL> new=<NULL>
--> 200|X|2000|x
DELETE FROM tv WHERE id IN (2, 3) RETURNING *;
--> NOTICE: tv_b tv BEFORE STATEMENT DELETE old=<NULL> new=<NULL>
--> NOTICE: tv_a tv AFTER STATEMENT DELETE old=<NULL> new=<NULL>
--> 2|B|20
DELETE FROM tv USING t WHERE t.id = tv.id AND t.v LIKE 'f%';
--> NOTICE: tv_b tv BEFORE STATEMENT DELETE old=<NULL> new=<NULL>
--> NOTICE: tv_a tv AFTER STATEMENT DELETE old=<NULL> new=<NULL>
DELETE FROM tv WHERE false;
--> NOTICE: tv_b tv BEFORE STATEMENT DELETE old=<NULL> new=<NULL>
--> NOTICE: tv_a tv AFTER STATEMENT DELETE old=<NULL> new=<NULL>
SELECT * FROM t ORDER BY id;
--> 3|c
--> 4|d!
--> 5|NULL
--> 7|g!
--> 101|a
--> 102|b
--> 200|x
INSERT INTO tv VALUES (1000, 'Z') ON CONFLICT DO NOTHING;
--> NOTICE: tv_b tv BEFORE STATEMENT INSERT old=<NULL> new=<NULL>
--> NOTICE: tv_a tv AFTER STATEMENT INSERT old=<NULL> new=<NULL>
INSERT INTO tv VALUES (1000, 'Z') ON CONFLICT (id) DO UPDATE SET v = 'q';
--> ERROR 42P10: there is no unique or exclusion constraint matching the ON CONFLICT specification
MERGE INTO tv USING (VALUES (1, 'one')) AS s (id, v) ON tv.id = s.id WHEN MATCHED THEN UPDATE SET v = s.v WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v);
--> ERROR 0A000: cannot execute MERGE on relation "tv"
SELECT * FROM t WHERE id >= 300 ORDER BY id;
--> 1000|z
WITH x AS (INSERT INTO tv VALUES (400, 'W') RETURNING *) SELECT * FROM x;
--> NOTICE: tv_b tv BEFORE STATEMENT INSERT old=<NULL> new=<NULL>
--> NOTICE: tv_a tv AFTER STATEMENT INSERT old=<NULL> new=<NULL>
--> 400|W|4000
INSERT INTO tv DEFAULT VALUES;
--> NOTICE: tv_b tv BEFORE STATEMENT INSERT old=<NULL> new=<NULL>
--> ERROR 23502: null value in column "id" of relation "t" violates not-null constraint
CREATE FUNCTION agg_w() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE 'agg % % %', TG_OP, OLD, NEW; RETURN COALESCE(NEW, OLD); END $$;
CREATE TRIGGER agg_t INSTEAD OF INSERT OR UPDATE OR DELETE ON agg FOR EACH ROW EXECUTE FUNCTION agg_w();
INSERT INTO agg VALUES (5) RETURNING *;
--> NOTICE: agg INSERT <NULL> (5)
--> 5
UPDATE agg SET n = n + 1 RETURNING *;
--> NOTICE: agg UPDATE (9) (10)
--> 10
DELETE FROM agg;
--> NOTICE: agg DELETE (9) <NULL>
ALTER VIEW tv RENAME TO tv2;
DELETE FROM tv2 WHERE id = 400;
--> NOTICE: tv_b tv2 BEFORE STATEMENT DELETE old=<NULL> new=<NULL>
--> NOTICE: tv_a tv2 AFTER STATEMENT DELETE old=<NULL> new=<NULL>
ALTER TABLE tv2 DISABLE TRIGGER tv_w;
--> ERROR 42809: ALTER action DISABLE TRIGGER cannot be performed on relation "tv2"
ALTER VIEW tv2 RENAME COLUMN big TO bigger;
ALTER TRIGGER tv_w ON tv2 RENAME TO tv_x;
DROP TRIGGER tv_x ON tv2;
DELETE FROM tv2 WHERE id = 401;
DROP TRIGGER nosuch ON tv2;
--> ERROR 42704: trigger "nosuch" for table "tv2" does not exist
DROP TRIGGER IF EXISTS nosuch ON tv2;
--> NOTICE: trigger "nosuch" for relation "tv2" does not exist, skipping
CREATE OR REPLACE VIEW agg AS SELECT count(*) + 1 AS n FROM t;
UPDATE agg SET n = n + 1 RETURNING *;
--> NOTICE: agg UPDATE (9) (10)
--> 10
DROP VIEW agg;
CREATE VIEW over AS SELECT * FROM tv2;
CREATE TRIGGER o INSTEAD OF INSERT ON tv2 FOR EACH ROW EXECUTE FUNCTION say();
CREATE TRIGGER p_t INSTEAD OF INSERT ON plain FOR EACH ROW EXECUTE FUNCTION say();
INSERT INTO plain VALUES (900, 'nine') RETURNING *;
--> NOTICE: p_t plain INSTEAD OF ROW INSERT old=<NULL> new=(900,nine)
--> 900|nine
UPDATE plain SET v = 'done' WHERE id = 1;
SELECT count(*) FROM t WHERE id = 900;
--> 0
SELECT tgname FROM pg_trigger WHERE NOT tgisinternal ORDER BY 1;
--> o
--> p_t
--> tv_a
--> tv_b

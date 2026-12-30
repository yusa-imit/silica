CREATE FUNCTION two(int, text) RETURNS int LANGUAGE sql AS 'SELECT 1';
SELECT proargtypes[0]::regtype, proargtypes[1]::regtype FROM pg_proc WHERE proname = 'two';
--> integer|text
SELECT array_to_string(proargtypes::regtype[], ',') FROM pg_proc WHERE proname = 'two';
--> integer,text
SELECT unnest(proargtypes)::regtype FROM pg_proc WHERE proname = 'two';
--> integer
--> text
SELECT array(SELECT t::regtype FROM unnest(proargtypes) t) FROM pg_proc WHERE proname = 'two';
--> {integer,text}
SELECT ARRAY[23, 25]::regtype[], '{int4,text}'::regtype[], ARRAY[23::oid]::regtype[], ARRAY['int4','text']::regtype[];
--> {integer,text}|{integer,text}|{integer}|{integer,text}
CREATE TABLE lg (kind text, rel regclass);
CREATE FUNCTION cnt(t regclass) RETURNS bigint LANGUAGE plpgsql AS $$ DECLARE n bigint; BEGIN EXECUTE format('SELECT count(*) FROM %s', t) INTO n; RETURN n; END $$;
SELECT cnt('lg'), cnt('lg'::regclass), cnt('pg_catalog.pg_class') > 1;
--> 0|0|t
SELECT cnt('nolg');
--> ERROR 42P01: relation "nolg" does not exist
CREATE FUNCTION cnt2(t regclass) RETURNS text LANGUAGE sql AS $$ SELECT 'x ' || t $$;
SELECT cnt2('lg'), cnt2(NULL);
--> x lg|NULL
CREATE FUNCTION audit() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN INSERT INTO lg VALUES (TG_RELID::regclass, TG_RELID); RAISE NOTICE '% %', TG_RELID::regclass, TG_RELID::regclass::text; RETURN NEW; END $$;
CREATE TABLE w (id int);
CREATE TRIGGER a AFTER INSERT ON w FOR EACH ROW EXECUTE FUNCTION audit();
INSERT INTO w VALUES (1);
--> NOTICE: w w
SELECT * FROM lg;
--> w|w
DO $$ DECLARE c record; x regclass; xs regclass[]; t text; o oid; BEGIN SELECT 'w'::regclass INTO x; RAISE NOTICE '%', x; SELECT 'w'::regclass INTO t; RAISE NOTICE '%', t; xs := ARRAY['w', 'lg']; RAISE NOTICE '% %', xs, xs[1]; xs := '{lg}'; RAISE NOTICE '%', xs; FOR x IN SELECT oid FROM pg_class WHERE relname IN ('w', 'lg') ORDER BY relname LOOP RAISE NOTICE '% %', x, x = 'w'::regclass; END LOOP; FOREACH x IN ARRAY ARRAY['w', 'lg']::regclass[] LOOP RAISE NOTICE '%', x; END LOOP; o := 'w'::regclass; RAISE NOTICE '%', o = 'w'::regclass::oid; t := o::regclass; RAISE NOTICE '%', t; IF x = 'lg'::regclass THEN RAISE NOTICE 'yes'; END IF; FOR c IN SELECT rel, count(*) AS n FROM lg GROUP BY rel LOOP RAISE NOTICE '% % %', c.rel, c.n, c; END LOOP; PERFORM 1 FROM pg_class WHERE oid = x; RAISE NOTICE '%', FOUND; END $$;
--> NOTICE: w
--> NOTICE: w
--> NOTICE: {w,lg} w
--> NOTICE: {lg}
--> NOTICE: lg f
--> NOTICE: w t
--> NOTICE: w
--> NOTICE: lg
--> NOTICE: t
--> NOTICE: w
--> NOTICE: yes
--> NOTICE: w 1 (w,1)
--> NOTICE: t
DO $$ DECLARE x regclass; BEGIN x := 'nothere'; END $$;
--> ERROR 42P01: relation "nothere" does not exist
SELECT to_regclass('nope') IS NULL, to_regclass('w');
--> t|w
INSERT INTO lg VALUES ('a', 'w') RETURNING *;
--> a|w
INSERT INTO lg VALUES ('a', 'w') RETURNING rel, lg.*, rel::text;
--> w|a|w|w
UPDATE lg SET kind = 'z' WHERE rel = 'w'::regclass RETURNING *;
--> z|w
--> z|w
--> z|w

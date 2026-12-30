CREATE TABLE lg (id int, kind text, rel regclass, ty regtype, rels regclass[]);
CREATE TABLE w (id int);
INSERT INTO lg VALUES (1, 'a', 'w', 'int4', '{w,lg}'), (2, 'b', 'lg', 'text', NULL), (3, 'c', NULL, 'numeric(10,2)', '{}');
SELECT * FROM lg ORDER BY id;
--> 1|a|w|integer|{w,lg}
--> 2|b|lg|text|NULL
--> 3|c|NULL|numeric|{}
SELECT lg FROM lg ORDER BY id;
--> (1,a,w,integer,"{w,lg}")
--> (2,b,lg,text,)
--> (3,c,,numeric,{})
SELECT row_to_json(lg) FROM lg ORDER BY id;
--> {"id":1,"kind":"a","rel":"w","ty":"integer","rels":["w","lg"]}
--> {"id":2,"kind":"b","rel":"lg","ty":"text","rels":null}
--> {"id":3,"kind":"c","rel":null,"ty":"numeric","rels":[]}
WITH x AS (DELETE FROM lg WHERE id = 3 RETURNING *) SELECT * FROM x;
--> 3|c|NULL|numeric|{}
WITH x AS (INSERT INTO lg SELECT 4, 'd', 'w', ty, rels FROM lg WHERE id = 1 RETURNING *), y AS (SELECT rel FROM x) SELECT x.*, y.rel FROM x, y;
--> 4|d|w|integer|{w,lg}|w
SELECT DISTINCT rel FROM lg ORDER BY rel LIMIT 0;
SELECT max(id), rel FROM lg GROUP BY rel, rel::text ORDER BY rel::text;
--> 2|lg
--> 4|w
SELECT rel FROM lg WHERE rel = 'w'::regclass AND rel IN ('w'::regclass) FOR UPDATE;
--> w
--> w
SELECT unnest(rels) FROM lg WHERE id = 1;
--> w
--> lg
SELECT u, u::oid = 'w'::regclass::oid FROM lg, unnest(rels) u WHERE id = 1;
--> w|t
--> lg|f
SELECT rels[1], rels[1]::text, array_length(rels, 1), 'w'::regclass = ANY (rels), rels || 'w'::regclass, array_append(rels, 'w'), rels @> ARRAY['w'::regclass] FROM lg WHERE id = 1;
--> w|w|2|t|{w,lg,w}|{w,lg,w}|t
SELECT to_json(rels), array_to_json(rels), array_to_string(rels, '|'), rels::text, rels::text[] FROM lg WHERE id = 1;
--> ["w","lg"]|["w","lg"]|w|lg|{w,lg}|{w,lg}
SELECT coalesce(rel, 'lg'), CASE WHEN id = 1 THEN rel ELSE 'w' END, greatest(rel, rel) FROM lg ORDER BY id;
--> w|w|w
--> lg|w|lg
--> w|w|w
SELECT json_object_agg(id, rel), jsonb_object_agg(kind, ty) FROM lg WHERE id < 3;
--> { "1" : "w", "2" : "lg" }|{"a": "integer", "b": "text"}
SELECT concat_ws(',', rel, ty), format('%s/%s', rel, ty), quote_literal(rel), rel || '/' || ty FROM lg ORDER BY id;
--> w,integer|w/integer|'w'|w/integer
--> lg,text|lg/text|'lg'|lg/text
--> w,integer|w/integer|'w'|w/integer
SELECT lower(rel::text), length(rel::text), rel::text LIKE 'w%' FROM lg ORDER BY id;
--> w|1|t
--> lg|2|f
--> w|1|t
CREATE VIEW v AS SELECT id, rel, ty, ROW(rel, 1) IS NULL AS is_null, rel::text AS t FROM lg;
SELECT * FROM v ORDER BY id;
--> 1|w|integer|f|w
--> 2|lg|text|f|lg
--> 4|w|integer|f|w
CREATE TABLE c AS SELECT rel, ty, rel::text AS t FROM lg;
SELECT * FROM c ORDER BY t;
--> lg|text|lg
--> w|integer|w
--> w|integer|w
CREATE FUNCTION names(regclass, regtype DEFAULT 'text') RETURNS text LANGUAGE plpgsql AS $$ BEGIN RETURN $1 || ' ' || $2; END $$;
SELECT names('w'), names('lg', 'int8'), names('w'::regclass, 23), names(rel, ty) FROM lg ORDER BY id;
--> w text|lg bigint|w integer|w integer
--> w text|lg bigint|w integer|lg text
--> w text|lg bigint|w integer|w integer
SELECT names('nope');
--> ERROR 42P01: relation "nope" does not exist
SELECT names('w', 'nope');
--> ERROR 42704: type "nope" does not exist
CREATE FUNCTION own_rows() RETURNS SETOF lg LANGUAGE sql AS $$ SELECT * FROM lg ORDER BY id $$;
SELECT * FROM own_rows();
--> 1|a|w|integer|{w,lg}
--> 2|b|lg|text|NULL
--> 4|d|w|integer|{w,lg}
SELECT own_rows();
--> (1,a,w,integer,"{w,lg}")
--> (2,b,lg,text,)
--> (4,d,w,integer,"{w,lg}")
SELECT (own_rows()).rel;
--> w
--> lg
--> w
SELECT row_to_json(r) FROM own_rows() r;
--> {"id":1,"kind":"a","rel":"w","ty":"integer","rels":["w","lg"]}
--> {"id":2,"kind":"b","rel":"lg","ty":"text","rels":null}
--> {"id":4,"kind":"d","rel":"w","ty":"integer","rels":["w","lg"]}
CREATE FUNCTION own_row() RETURNS lg LANGUAGE plpgsql AS $$ DECLARE r lg; BEGIN SELECT * INTO r FROM lg WHERE id = 1; r.kind := r.rel; r.ty := 'int8'; RETURN r; END $$;
SELECT own_row(), (own_row()).*;
--> (1,w,w,bigint,"{w,lg}")|1|w|w|bigint|{w,lg}
SELECT * FROM own_row();
--> 1|w|w|bigint|{w,lg}
CREATE FUNCTION audit() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN INSERT INTO lg VALUES (9, TG_RELID::regclass::text || TG_RELID::regclass, TG_RELID, NEW.a, NULL); RAISE NOTICE '% % %', TG_RELID::regclass, NEW, to_jsonb(NEW); RETURN NEW; END $$;
CREATE TABLE ev (id int, a regtype);
CREATE TRIGGER t AFTER INSERT OR UPDATE ON ev FOR EACH ROW EXECUTE FUNCTION audit();
INSERT INTO ev VALUES (1, 'int4') RETURNING *;
--> NOTICE: ev (1,integer) {"a": "integer", "id": 1}
--> 1|integer
UPDATE ev SET a = 'text' RETURNING a, ev;
--> NOTICE: ev (1,text) {"a": "text", "id": 1}
--> text|(1,text)
SELECT * FROM lg WHERE id = 9 ORDER BY ty::text;
--> 9|evev|ev|integer|NULL
--> 9|evev|ev|text|NULL
DO $$ DECLARE a regclass[]; b text[]; c text; x record; s lg; BEGIN a := '{w,lg}'; b := a; RAISE NOTICE '% %', a, b; a := array_append(a, 'ev'); RAISE NOTICE '% %', a, array_length(a, 1); c := a; RAISE NOTICE '%', c; SELECT rels INTO b FROM lg WHERE id = 1; RAISE NOTICE '%', b; SELECT rel, ty INTO c, s.ty FROM lg WHERE id = 1; RAISE NOTICE '% %', c, s; FOR c IN SELECT rel FROM lg WHERE id < 3 ORDER BY id LOOP RAISE NOTICE '%', c; END LOOP; FOR x IN EXECUTE 'SELECT rel, ty FROM lg WHERE id = 1' LOOP RAISE NOTICE '% % %', x, x.rel, x.ty; END LOOP; END $$;
--> NOTICE: {w,lg} {w,lg}
--> NOTICE: {w,lg,ev} 3
--> NOTICE: {w,lg,ev}
--> NOTICE: {w,lg}
--> NOTICE: w (,,,integer,)
--> NOTICE: w
--> NOTICE: lg
--> NOTICE: (w,integer) w integer
DO $$ DECLARE r record; n int; BEGIN FOR r IN SELECT 'w'::regclass AS t UNION ALL SELECT 'ev' LOOP EXECUTE format('SELECT count(*) FROM %s', r.t) INTO n; RAISE NOTICE '% %', r.t, n; EXECUTE 'SELECT count(*) FROM ' || r.t INTO n; EXECUTE format('SELECT count(*) FROM %I', r.t) INTO n; END LOOP; END $$;
--> NOTICE: w 0
--> NOTICE: ev 1
SELECT 'w'::regclass::oid::regclass, 'w'::regclass::int8::regclass, 'w'::regclass::text::regclass, '0'::regclass, 0::regclass, NULL::regclass;
--> w|w|w|-|-|NULL
SELECT ROW('w'::regclass, ARRAY['int4'::regtype], ROW('text'::regtype));
--> (w,{integer},"(text)")
SELECT jsonb_build_object('t', 'w'::regclass, 'r', ROW('w'::regclass), 'a', ARRAY['w'::regclass]);
--> {"a": ["w"], "r": {"f1": "w"}, "t": "w"}
SELECT array_agg(ROW(rel, id) ORDER BY id) FROM lg WHERE id < 3;
--> {"(w,1)","(lg,2)"}
SELECT json_agg(json_build_object('x', rel) ORDER BY id) FROM lg WHERE id < 3;
--> [{"x" : "w"}, {"x" : "lg"}]
SELECT ARRAY[lg] FROM lg WHERE id = 1;
--> {"(1,a,w,integer,\"{w,lg}\")"}
SELECT to_jsonb(array_agg(lg)) FROM lg WHERE id = 1;
--> [{"id": 1, "ty": "integer", "rel": "w", "kind": "a", "rels": ["w", "lg"]}]
SELECT id, row_number() OVER (ORDER BY rel::text), first_value(rel) OVER (ORDER BY id), json_agg(rel) OVER (ORDER BY id) FROM lg WHERE id < 3 ORDER BY id;
--> 1|2|w|["w"]
--> 2|1|w|["w", "lg"]
SELECT 'w'::regclass EXCEPT SELECT 'lg'::regclass;
--> w
SELECT string_agg(rel::text, ',' ORDER BY id), min(rel::text), count(DISTINCT rel) FROM lg WHERE id < 3;
--> w,lg|lg|2
SELECT * FROM lg JOIN pg_class ON rel = pg_class.oid AND false;
SELECT relname FROM pg_class WHERE oid = 'w'::regclass;
--> w
SELECT attname FROM pg_attribute WHERE attrelid = 'w'::regclass AND attnum > 0;
--> id
SELECT conrelid::regclass, count(*) FROM pg_constraint WHERE conrelid = 'w'::regclass GROUP BY conrelid;
INSERT INTO lg (id, rel) VALUES (5, 'w') ON CONFLICT DO NOTHING RETURNING rel AS r, id;
--> w|5

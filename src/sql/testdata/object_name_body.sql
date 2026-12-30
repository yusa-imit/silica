CREATE TABLE lg (kind text, rel regclass);
CREATE TABLE w (id int);
INSERT INTO lg VALUES ('a', 'w');
DO $$ DECLARE r record; t text; j json; l lg; o oid; BEGIN SELECT 'w'::regclass AS a, 1 AS b INTO r; j := row_to_json(r); RAISE NOTICE '%', j; j := to_json(r); RAISE NOTICE '% %', j, r::text; SELECT to_jsonb(r) INTO j; RAISE NOTICE '%', j; SELECT * INTO l FROM lg; RAISE NOTICE '% % %', l, l.rel, to_json(l); SELECT rel INTO o FROM lg; RAISE NOTICE '%', o = 'w'::regclass; SELECT rel, rel INTO t, o FROM lg; RAISE NOTICE '% %', t, o = 'w'::regclass; END $$;
--> NOTICE: {"a":"w","b":1}
--> NOTICE: {"a":"w","b":1} (w,1)
--> NOTICE: {"a": "w", "b": 1}
--> NOTICE: (a,w) w {"kind":"a","rel":"w"}
--> NOTICE: t
--> NOTICE: w t
SELECT rel FROM lg FOR UPDATE;
--> w
SELECT rel, count(*) FROM lg GROUP BY rel HAVING count(*) > 0 ORDER BY rel LIMIT 1;
--> w|1
BEGIN;
DECLARE c CURSOR FOR SELECT rel, lg FROM lg;
FETCH ALL FROM c;
--> w|(a,w)
COMMIT;
DO $$ DECLARE c CURSOR FOR SELECT rel, lg FROM lg; r record; t text; x regclass; BEGIN OPEN c; FETCH c INTO r; RAISE NOTICE '% %', r, r.rel = 'w'::regclass; CLOSE c; OPEN c; FETCH c INTO x, t; RAISE NOTICE '% % %', x, t, x = 'w'::regclass; CLOSE c; FOR r IN c LOOP RAISE NOTICE '%', r; END LOOP; END $$;
--> NOTICE: (w,"(a,w)") t
--> NOTICE: w (a,w) t
--> NOTICE: (w,"(a,w)")
CREATE FUNCTION g(a regclass[], b text DEFAULT 'q') RETURNS text LANGUAGE sql AS $$ SELECT array_to_string(a, ',') || b $$;
SELECT g(ARRAY['w', 'lg']::regclass[]), g('{w,lg}'), g(ARRAY['w'::regclass]);
--> w,lgq|w,lgq|wq
CREATE FUNCTION h(VARIADIC a regclass[]) RETURNS text LANGUAGE plpgsql AS $$ BEGIN RETURN a; END $$;
SELECT h('w', 'lg'), h('w'::regclass);
--> {w,lg}|{w}
CREATE FUNCTION tn(anyelement) RETURNS text LANGUAGE sql AS $$ SELECT $1::text $$;
SELECT tn('w'::regclass), tn(1);
--> w|1
CREATE FUNCTION k(OUT a regclass, OUT b text) LANGUAGE plpgsql AS $$ BEGIN a := 'w'; b := a; END $$;
SELECT k(), (k()).a, (k()).*;
--> (w,w)|w|w|w
SELECT * FROM k();
--> w|w
CREATE PROCEDURE p(INOUT a regclass, INOUT b text) LANGUAGE plpgsql AS $$ BEGIN b := a; a := 'lg'; END $$;
CALL p('w', '');
--> lg|w
SELECT * FROM lg WHERE rel = 'w'::regclass;
--> a|w
SELECT * FROM lg WHERE rel::text = 'w';
--> a|w
SELECT array_agg(rel), array_agg(rel)::text, string_agg(rel::text, ',') FROM lg;
--> {w}|{w}|w
SELECT 'a' || rel, rel || 'a', rel::text || 1 FROM lg;
--> aw|wa|w1
SELECT format('%s %I %L', rel, rel, rel), concat(rel, 1), quote_ident(rel::text) FROM lg;
--> w w 'w'|w1|w
SELECT json_build_object('a', rel), json_agg(lg), jsonb_agg(rel) FROM lg GROUP BY rel;
--> {"a" : "w"}|[{"kind":"a","rel":"w"}]|["w"]
SELECT x.rel FROM lg x JOIN lg y USING (rel);
--> w
SELECT (SELECT rel FROM lg LIMIT 1), ARRAY(SELECT rel FROM lg);
--> w|{w}
UPDATE lg SET (kind, rel) = ('q', 'lg') RETURNING *;
--> q|lg
UPDATE lg SET rel = NULL RETURNING rel, lg;
--> NULL|(q,)

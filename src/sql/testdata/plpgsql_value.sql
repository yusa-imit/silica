CREATE TABLE t (id int primary key, a int[], s text);
CREATE FUNCTION tr() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN OLD.s := 'x'; NEW.s := COALESCE(OLD.s, '?') || TG_OP || TG_ARGV[0]; NEW.a[2] := 5; RETURN NEW; END $$;
CREATE TRIGGER tt BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION tr('q');
INSERT INTO t VALUES (1, '{1}', 'n'), (2, '{7}', NULL) RETURNING *;
--> 1|{1,5}|xINSERTq
--> 2|{7,5}|xINSERTq
DO $$ DECLARE r record; q record; b text; c text[]; BEGIN r := ROW(1, 'a'::text); q := r; r := r; q.f1 := 7; q.f2 := q.f2 || r.f2; b := q.f2; b := b || b; c[1] := b; c[2] := c[1] || c[1]; c := c || c; c[3] := c[4]; RAISE NOTICE '% % % %', r, q, b, c; END $$;
--> NOTICE: (1,a) (7,aa) aaaa {aaaa,aaaaaaaa,aaaaaaaa,aaaaaaaa}
DO $$ DECLARE r t%ROWTYPE; BEGIN r.a[1] := 1; RAISE NOTICE '%', r.id; r.s := 'k'; r.s := r.s || r.s; RAISE NOTICE '%', r.s; SELECT * INTO r FROM t WHERE id = 1; r.a[1] := r.a[2]; RAISE NOTICE '%', r; r := NULL; RAISE NOTICE '%', r; END $$;
--> NOTICE: <NULL>
--> NOTICE: kk
--> NOTICE: (1,"{5,5}",xINSERTq)
--> NOTICE: <NULL>
DO $$ DECLARE a text[] := '{a,b,c}'; x text; BEGIN FOREACH x IN ARRAY a LOOP a := array_append(a, x || x); x := x || '!'; END LOOP; RAISE NOTICE '%', a; END $$;
--> NOTICE: {a,b,c,aa,bb,cc}
DO $$ DECLARE a int[] := '{1,2}'; BEGIN a := a; a[1] := a[2]; a[4] := 4; a[4] := NULL; a[2:3] := a[1:2]; RAISE NOTICE '%', a; a := NULL; a[1] := 1; RAISE NOTICE '%', a; END $$;
--> NOTICE: {2,2,2,NULL}
--> NOTICE: {1}
CREATE FUNCTION o(INOUT x text, OUT y int[]) LANGUAGE plpgsql AS $$ BEGIN x := x || x; y[1] := 4; BEGIN x := 'in'; RAISE EXCEPTION 'no %', x; EXCEPTION WHEN OTHERS THEN x := x || SQLERRM || SQLSTATE; END; END $$;
SELECT * FROM o('z');
--> inno inP0001|{4}
CREATE FUNCTION rs() RETURNS SETOF text LANGUAGE plpgsql AS $$ DECLARE s text := ''; BEGIN FOR i IN 1..4 LOOP s := s || i; RETURN NEXT s; END LOOP; END $$;
SELECT * FROM rs();
--> 1
--> 12
--> 123
--> 1234
CREATE PROCEDURE pr(INOUT v text) LANGUAGE plpgsql AS $$ BEGIN v := v || '-p'; END $$;
DO $$ DECLARE v text := 'k'; r record; BEGIN CALL pr(v); CALL pr(v); RAISE NOTICE '%', v; FOR r IN SELECT g, g::text AS t FROM generate_series(1, 3) g LOOP r.t := r.t || v; RAISE NOTICE '%', r; END LOOP; END $$;
--> NOTICE: k-p-p
--> NOTICE: (1,1k-p-p)
--> NOTICE: (2,2k-p-p)
--> NOTICE: (3,3k-p-p)

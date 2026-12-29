CREATE TYPE geo AS (lat float8, lon float8);
CREATE TYPE addr AS (street text, city text, at geo, n int, tags text[]);
CREATE TABLE p (id int primary key, home addr);
CREATE FUNCTION mk(s text, c text) RETURNS addr LANGUAGE plpgsql AS $$
DECLARE a addr;
BEGIN
  a.street := s; a.city := c; a.at.lat := 1.5; a.tags[1] := 'x'; a.tags[2] := 'y'; a.n := 1;
  a.n := a.n + 4;
  RETURN a;
END $$;
SELECT mk('s', 'c');
--> (s,c,"(1.5,)",5,"{x,y}")
SELECT (mk('s', 'c')).city;
--> c
SELECT (mk('s', 'c')).*;
--> s|c|(1.5,)|5|{x,y}
SELECT * FROM mk('s', 'c');
--> s|c|(1.5,)|5|{x,y}
SELECT m.city, (m.at).lat FROM mk('s', 'c') AS m;
--> c|1.5
SELECT pg_typeof(mk('s', 'c'));
--> addr
INSERT INTO p VALUES (1, mk('a', 'b'));
SELECT * FROM p;
--> 1|(a,b,"(1.5,)",5,"{x,y}")
CREATE FUNCTION city(a addr) RETURNS text LANGUAGE sql AS 'SELECT a.city';
CREATE FUNCTION city2(a addr) RETURNS text LANGUAGE sql AS 'SELECT ($1).city || (a.at).lat';
CREATE FUNCTION city3(a addr) RETURNS text LANGUAGE plpgsql AS 'BEGIN RETURN a.city || (a.at).lat; END';
SELECT city(home), city2(home), city3(home) FROM p;
--> b|b1.5|b1.5
SELECT city(ROW('a','B',NULL,NULL,NULL)), city('(q,w,,,)'), city(NULL);
--> B|w|NULL
SELECT city(5);
--> ERROR 42883: function city(integer) does not exist
CREATE FUNCTION many(n int) RETURNS SETOF addr LANGUAGE plpgsql AS $$
DECLARE a addr;
BEGIN
  FOR i IN 1..n LOOP a.n := i; a.city := 'c' || i; RETURN NEXT a; END LOOP;
  RETURN QUERY SELECT (home).* FROM p;
END $$;
SELECT * FROM many(2);
--> NULL|c1|NULL|1|NULL
--> NULL|c2|NULL|2|NULL
--> a|b|(1.5,)|5|{x,y}
SELECT many(1);
--> (,c1,,1,)
--> (a,b,"(1.5,)",5,"{x,y}")
SELECT (many(2)).n;
--> 1
--> 2
--> 5
CREATE FUNCTION sq() RETURNS addr LANGUAGE sql AS $$ SELECT 'a', 'b', NULL::geo, 5, ARRAY['q'] $$;
SELECT sq(), (sq()).n;
--> (a,b,,5,{q})|5
CREATE FUNCTION sq2() RETURNS addr LANGUAGE sql AS $$ SELECT home FROM p $$;
SELECT sq2();
--> (a,b,"(1.5,)",5,"{x,y}")
SELECT * FROM sq2();
--> a|b|(1.5,)|5|{x,y}
CREATE FUNCTION sq3() RETURNS SETOF addr LANGUAGE sql AS $$ SELECT home FROM p $$;
SELECT * FROM sq3();
--> a|b|(1.5,)|5|{x,y}
DO $$
DECLARE a addr; b addr := ROW('i','j',NULL,2,NULL); c p.home%TYPE; g geo; l addr[]; t text;
BEGIN
  RAISE NOTICE '% %', a, b;
  RAISE NOTICE '% %', a IS NULL, b.city;
  SELECT home INTO c FROM p WHERE id = 1;
  RAISE NOTICE '%', c;
END $$;
--> NOTICE: <NULL> (i,j,,2,)
--> NOTICE: t j
--> NOTICE: ("(a,b,""(1.5,)"",5,""{x,y}"")",,,,)
DO $$
DECLARE a addr; b addr := ROW('i','j',NULL,2,NULL); c p.home%TYPE; g geo; l addr[]; t text;
BEGIN
  SELECT (home).* INTO c FROM p WHERE id = 1;
  RAISE NOTICE '%', c;
  c.at := ROW(3,4);
  RAISE NOTICE '%', c.at;
  c.at.lon := 9;
  RAISE NOTICE '% %', c, (c.at).lon;
  g := c.at;
  RAISE NOTICE '% %', g, g.lon;
  l[1] := c;
  l[1].city := 'changed';
  l[2].at.lat := 7;
  RAISE NOTICE '%', l;
  RAISE NOTICE '%', l[1].city;
  t := (l[1]).city;
  a := b;
  a.city := NULL;
  RAISE NOTICE '% % %', a, b, a = b;
  a := NULL;
  RAISE NOTICE '%', a.city IS NULL;
  a := (SELECT home FROM p);
  RAISE NOTICE '%', a;
  UPDATE p SET home = a, id = 2 RETURNING home INTO b.city;
  RAISE NOTICE '%', b;
  INSERT INTO p VALUES (3, a);
  FOREACH a IN ARRAY l LOOP RAISE NOTICE 'el %', a.city; END LOOP;
  FOR a IN SELECT (home).* FROM p LOOP RAISE NOTICE 'row %', a.city; END LOOP;
END $$;
--> NOTICE: (a,b,"(1.5,)",5,"{x,y}")
--> NOTICE: (3,4)
--> NOTICE: (a,b,"(3,9)",5,"{x,y}") 9
--> NOTICE: (3,9) 9
--> NOTICE: {"(a,changed,\"(3,9)\",5,\"{x,y}\")","(,,\"(7,)\",,)"}
--> NOTICE: changed
--> NOTICE: (i,,,2,) (i,j,,2,) f
--> NOTICE: t
--> NOTICE: (a,b,"(1.5,)",5,"{x,y}")
--> NOTICE: (i,"(a,b,""(1.5,)"",5,""{x,y}"")",,2,)
--> NOTICE: el changed
--> NOTICE: el <NULL>
--> NOTICE: row b
--> NOTICE: row b
DO $$ DECLARE a addr; BEGIN a.nix := 1; END $$;
--> ERROR 42703: record "a" has no field "nix"
DO $$ DECLARE a addr; BEGIN a.at.nix := 1; END $$;
--> ERROR 42703: cannot assign to field "nix" of column "a" because there is no such column in data type geo
DO $$ DECLARE a addr; BEGIN a.n.x := 1; END $$;
--> ERROR 42804: cannot assign to field "x" of column "a" because its type integer is not a composite type
DO $$ DECLARE a addr; BEGIN a.n := 'x'; END $$;
--> ERROR 22P02: invalid input syntax for type integer: "x"
DO $$ DECLARE a int; BEGIN a.n := 'x'; END $$;
--> ERROR 42601: "a.n" is not a known variable
SELECT * FROM p ORDER BY id;
--> 2|(a,b,"(1.5,)",5,"{x,y}")
--> 3|(a,b,"(1.5,)",5,"{x,y}")
CREATE FUNCTION tr() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN NEW.home.city := upper((NEW.home).city); RETURN NEW; END $$;
CREATE TRIGGER t BEFORE INSERT ON p FOR EACH ROW EXECUTE FUNCTION tr();
INSERT INTO p VALUES (4, ROW('low','low',NULL,NULL,NULL)) RETURNING home;
--> (low,LOW,,,)
DROP TYPE addr;
--> ERROR 2BP01: cannot drop type addr because other objects depend on it
DROP TYPE addr CASCADE;
--> NOTICE: drop cascades to 9 other objects
CREATE TYPE spot AS (lat float8, lon float8);
CREATE TYPE place AS (street text, city text, at spot);
CREATE FUNCTION c1(a place) RETURNS text LANGUAGE sql AS 'SELECT ($1).city';
CREATE FUNCTION c2(a place) RETURNS text LANGUAGE sql AS 'SELECT (a.at).lat::text';
CREATE FUNCTION c3(a place) RETURNS text LANGUAGE sql AS 'SELECT $1.city';
CREATE FUNCTION c4(a place, OUT b place, OUT c int) LANGUAGE plpgsql AS 'BEGIN b := a; b.city := 1; c := 5; END';
SELECT c1('(a,b,"(1,2)")');
--> b
SELECT c2('(a,b,"(1,2)")');
--> 1
SELECT c3('(a,b,"(1,2)")');
--> b
SELECT c4('(a,b,"(1,2)")');
--> ("(a,1,""(1,2)"")",5)
SELECT * FROM c4('(a,b,"(1,2)")');
--> (a,1,"(1,2)")|5

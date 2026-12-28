-- Functions in PL/pgSQL that give rows: RETURN NEXT, RETURN QUERY and OUT.
CREATE TABLE users (id int primary key, name text, age int);
INSERT INTO users VALUES (1,'ann',30),(2,'bob',20),(3,'cat',NULL);
CREATE FUNCTION g1(n int) RETURNS SETOF int LANGUAGE plpgsql AS $$ BEGIN FOR i IN 1..n LOOP RETURN NEXT i * 10; END LOOP; END $$;
SELECT * FROM g1(3);
--> 10
--> 20
--> 30
SELECT * FROM g1(0);
SELECT g1(2), g1(3);
--> 10|10
--> 20|20
--> NULL|30
SELECT sum(g) FROM g1(4) g;
--> 100
CREATE FUNCTION g2(n int) RETURNS TABLE(a int, b text) LANGUAGE plpgsql AS $$ BEGIN FOR i IN 1..n LOOP a := i; b := 'row ' || i; RETURN NEXT; END LOOP; RETURN; END $$;
SELECT * FROM g2(2);
--> 1|row 1
--> 2|row 2
SELECT g2(2);
--> (1,"row 1")
--> (2,"row 2")
CREATE FUNCTION g3(lim int) RETURNS TABLE(uid int, uname text) LANGUAGE plpgsql AS $$ BEGIN RETURN QUERY SELECT id, name FROM users WHERE id <= lim ORDER BY id; IF NOT FOUND THEN RAISE NOTICE 'none'; END IF; END $$;
SELECT * FROM g3(2);
--> 1|ann
--> 2|bob
SELECT * FROM g3(0);
--> NOTICE: none
CREATE FUNCTION g4() RETURNS SETOF users LANGUAGE plpgsql AS $$ DECLARE r users%ROWTYPE; BEGIN FOR r IN SELECT * FROM users ORDER BY id LOOP r.name := upper(r.name); RETURN NEXT r; END LOOP; END $$;
SELECT * FROM g4();
--> 1|ANN|30
--> 2|BOB|20
--> 3|CAT|NULL
SELECT g4();
--> (1,ANN,30)
--> (2,BOB,20)
--> (3,CAT,)
CREATE FUNCTION g5(t text) RETURNS SETOF users LANGUAGE plpgsql AS $$ BEGIN RETURN QUERY EXECUTE 'SELECT * FROM ' || t || ' WHERE id > $1 ORDER BY id' USING 1; RETURN QUERY SELECT 9, 'zed'::text, 99; END $$;
SELECT * FROM g5('users');
--> 2|bob|20
--> 3|cat|NULL
--> 9|zed|99
CREATE FUNCTION g6(OUT a int, OUT b int) LANGUAGE plpgsql AS $$ BEGIN a := 1; b := 2; END $$;
SELECT * FROM g6();
--> 1|2
SELECT g6();
--> (1,2)
CREATE FUNCTION g7(OUT a int, INOUT b int) LANGUAGE plpgsql AS $$ BEGIN a := b * 2; b := b + 1; RETURN; END $$;
SELECT * FROM g7(5);
--> 10|6
CREATE FUNCTION g8(x int, OUT y int) LANGUAGE plpgsql AS $$ BEGIN y := x + 1; END $$;
SELECT g8(4), y FROM g8(1);
--> 5|2
CREATE FUNCTION g9() RETURNS record LANGUAGE plpgsql AS $$ BEGIN RETURN (1, 'a'::text); END $$;
SELECT g9();
--> (1,a)
SELECT * FROM g9() AS t(a int, b text);
--> 1|a
SELECT * FROM g9() AS t(a int, b int);
--> ERROR 42804: returned record type does not match expected record type
SELECT * FROM g9() AS t(a int);
--> ERROR 42804: returned record type does not match expected record type
CREATE FUNCTION g10() RETURNS users LANGUAGE plpgsql AS $$ DECLARE u users; BEGIN SELECT * INTO u FROM users WHERE id = 2; RETURN u; END $$;
SELECT * FROM g10();
--> 2|bob|20
SELECT g10();
--> (2,bob,20)
CREATE FUNCTION g11() RETURNS TABLE(id int) LANGUAGE plpgsql AS $$ BEGIN RETURN QUERY SELECT id FROM users; END $$;
SELECT * FROM g11();
--> ERROR 42702: column reference "id" is ambiguous
CREATE FUNCTION g12() RETURNS TABLE(id int) LANGUAGE plpgsql AS $$ #variable_conflict use_column
BEGIN RETURN QUERY SELECT id FROM users ORDER BY id; END $$;
SELECT * FROM g12();
--> 1
--> 2
--> 3
CREATE FUNCTION g13() RETURNS TABLE(id int, n text) LANGUAGE plpgsql AS $$ BEGIN RETURN QUERY SELECT u.name, u.id FROM users u; END $$;
SELECT * FROM g13();
--> ERROR 42804: structure of query does not match function result type
CREATE FUNCTION g14() RETURNS TABLE(id int, n text) LANGUAGE plpgsql AS $$ BEGIN RETURN QUERY SELECT u.id FROM users u; END $$;
SELECT * FROM g14();
--> ERROR 42804: structure of query does not match function result type
CREATE FUNCTION g15() RETURNS int LANGUAGE plpgsql AS $$ BEGIN RETURN NEXT 1; END $$;
--> ERROR 42804: cannot use RETURN NEXT in a non-SETOF function
CREATE FUNCTION g15() RETURNS int LANGUAGE plpgsql AS $$ BEGIN RETURN QUERY SELECT 1; END $$;
--> ERROR 42804: cannot use RETURN QUERY in a non-SETOF function
CREATE FUNCTION g15() RETURNS SETOF int LANGUAGE plpgsql AS $$ BEGIN RETURN 1; END $$;
--> ERROR 42804: RETURN cannot have a parameter in function returning set
CREATE FUNCTION g15(OUT a int) LANGUAGE plpgsql AS $$ BEGIN RETURN 1; END $$;
--> ERROR 42804: RETURN cannot have a parameter in function with OUT parameters
CREATE FUNCTION g15() RETURNS TABLE (a int) LANGUAGE plpgsql AS $$ BEGIN RETURN NEXT 1; END $$;
--> ERROR 42804: RETURN NEXT cannot have a parameter in function with OUT parameters
CREATE FUNCTION g15(a int) RETURNS TABLE (a int) LANGUAGE plpgsql AS $$ BEGIN RETURN NEXT; END $$;
--> ERROR 42P13: parameter name "a" used more than once
CREATE FUNCTION g15(a int, a int) RETURNS int LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42P13: parameter name "a" used more than once
CREATE FUNCTION g15(a int) LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42P13: function result type must be specified
CREATE FUNCTION g15(OUT a int) RETURNS text LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42P13: function result type must be integer because of OUT parameters
CREATE FUNCTION g15(OUT a int, OUT b int) RETURNS int LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42P13: function result type must be record because of OUT parameters
CREATE FUNCTION g15(OUT a int DEFAULT 1) LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42P13: only input parameters can have default values
CREATE FUNCTION g15(VARIADIC a int) RETURNS int LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42P13: VARIADIC parameter must be an array
CREATE FUNCTION g15(VARIADIC a int[], b int) RETURNS int LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42P13: VARIADIC parameter must be the last input parameter
CREATE FUNCTION g15(OUT a int) RETURNS TABLE (b int) LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42601: OUT and INOUT arguments aren't allowed in TABLE functions
CREATE FUNCTION g15() RETURNS SETOF nothing_such LANGUAGE sql AS $$ SELECT 1 $$;
--> ERROR 42704: type "nothing_such" does not exist
CREATE FUNCTION g16() RETURNS SETOF int LANGUAGE plpgsql AS $$ BEGIN RETURN NEXT 1; RAISE EXCEPTION 'stop'; END $$;
SELECT * FROM g16();
--> ERROR P0001: stop
CREATE FUNCTION g17() RETURNS SETOF int LANGUAGE plpgsql AS $$ BEGIN INSERT INTO users VALUES (4, 'dan', 1); RETURN QUERY INSERT INTO users VALUES (5,'eve',2), (6,'fay',3) RETURNING id; END $$;
SELECT * FROM g17();
--> 5
--> 6
SELECT count(*) FROM users;
--> 6
CREATE FUNCTION g18(x int) RETURNS SETOF int LANGUAGE plpgsql STRICT AS $$ BEGIN RETURN NEXT x; END $$;
SELECT * FROM g18(NULL);
SELECT id, g18(age) FROM users ORDER BY id;
--> 1|30
--> 2|20
--> 4|1
--> 5|2
--> 6|3
CREATE FUNCTION g19(x int, OUT a int, OUT b int) LANGUAGE sql STRICT AS $$ SELECT 1, 2 $$;
SELECT * FROM g19(NULL);
--> NULL|NULL
SELECT g19(NULL);
--> NULL
SELECT * FROM g19(1);
--> 1|2
CREATE FUNCTION g20() RETURNS SETOF record LANGUAGE plpgsql AS $$ DECLARE r record; BEGIN FOR r IN SELECT id, name FROM users ORDER BY id LIMIT 2 LOOP RETURN NEXT r; END LOOP; END $$;
SELECT * FROM g20() AS t(i int, n text);
--> 1|ann
--> 2|bob
SELECT * FROM g20() AS t(i int, n int);
--> ERROR 42804: wrong record type supplied in RETURN NEXT
CREATE FUNCTION g21() RETURNS SETOF users LANGUAGE plpgsql AS $$ BEGIN RETURN NEXT NULL; END $$;
SELECT * FROM g21();
--> NULL|NULL|NULL
CREATE FUNCTION g22() RETURNS SETOF int LANGUAGE plpgsql AS $$ DECLARE n int; BEGIN RETURN QUERY SELECT id FROM users; GET DIAGNOSTICS n = ROW_COUNT; RETURN NEXT -n; END $$;
SELECT * FROM g22();
--> 1
--> 2
--> 3
--> 4
--> 5
--> 6
--> -6
DROP FUNCTION g19(int);
DROP FUNCTION g8(int, OUT int);
DROP FUNCTION g7;
CREATE FUNCTION g23() RETURNS TABLE (x int, x text) LANGUAGE sql AS $$ SELECT 1, 'a' $$;
--> ERROR 42P13: parameter name "x" used more than once
SET check_function_bodies = off;
CREATE FUNCTION g24() RETURNS int LANGUAGE plpgsql AS $$ DECLARE l later%ROWTYPE; BEGIN SELECT * INTO l FROM later; RETURN l.id; END $$;
CREATE FUNCTION g25() RETURNS SETOF int LANGUAGE sql AS $$ SELECT id, id FROM later $$;
CREATE TABLE later (id int);
INSERT INTO later VALUES (7);
SELECT g24();
--> 7
SELECT * FROM g25();
--> ERROR 42P13: return type mismatch in function declared to return integer
RESET check_function_bodies;
CREATE FUNCTION g26() RETURNS int LANGUAGE plpgsql AS $$ DECLARE l nothing%ROWTYPE; BEGIN RETURN 1; END $$;
--> ERROR 42P01: relation "nothing" does not exist

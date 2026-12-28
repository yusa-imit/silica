-- Errors in PL/pgSQL.
DO $$ DECLARE x int; BEGIN x := 1 + y; END $$;
--> ERROR 42703: column "y" does not exist
DO $$ DECLARE x int; BEGIN x := 1 / 0; END $$;
--> ERROR 22012: division by zero
DO $$ DECLARE x int; BEGIN x := 'abc'; END $$;
--> ERROR 22P02: invalid input syntax for type integer: "abc"
DO $$ DECLARE x int; BEGIN SELECT nocol INTO x FROM pg_class; END $$;
--> ERROR 42703: column "nocol" does not exist
DO $$ DECLARE x int; BEGIN SELECT 1 INTO x FROM notab; END $$;
--> ERROR 42P01: relation "notab" does not exist
DO $$ BEGIN SELECT 1; END $$;
--> ERROR 42601: query has no destination for result data
DO $$ BEGIN x := 1; END $$;
--> ERROR 42601: "x" is not a known variable
DO $$ BEGIN RETURN 1; END $$;
--> ERROR 42804: RETURN cannot have a parameter in function returning void
DO $$ BEGIN IF 1 THEN NULL; END IF; END $$;
DO $$ BEGIN IF 'maybe' THEN NULL; END IF; END $$;
--> ERROR 22P02: invalid input syntax for type boolean: "maybe"
DO $$ BEGIN RAISE NOTICE '%'; END $$;
--> ERROR 42601: too few parameters specified for RAISE
DO $$ BEGIN RAISE NOTICE 'a', 1; END $$;
--> ERROR 42601: too many parameters specified for RAISE
DO $$ BEGIN RAISE; END $$;
--> ERROR 0Z002: RAISE without parameters cannot be used outside an exception handler
DO $$ BEGIN EXIT; END $$;
--> ERROR 42601: EXIT cannot be used outside a loop, unless it has a label
DO $$ BEGIN CASE 1 WHEN 2 THEN NULL; END CASE; END $$;
--> ERROR 20000: case not found
DO $$ DECLARE a int NOT NULL; BEGIN NULL; END $$;
--> ERROR 22004: variable "a" must have a default value, since it's declared NOT NULL
DO $$ DECLARE a int NOT NULL := 1; BEGIN a := NULL; END $$;
--> ERROR 22004: null value cannot be assigned to variable "a" declared NOT NULL
DO $$ DECLARE a CONSTANT int := 1; BEGIN a := 2; END $$;
--> ERROR 22005: variable "a" is declared CONSTANT
DO $$ DECLARE a int; a text; BEGIN NULL; END $$;
--> ERROR 42601: duplicate declaration at or near "a"
DO $$ DECLARE r record; BEGIN RAISE NOTICE '%', r.x; END $$;
--> ERROR 55000: record "r" is not assigned yet
DO $$ DECLARE r record; BEGIN SELECT 1 AS a INTO r; RAISE NOTICE '%', r.x; END $$;
--> ERROR 42703: record "r" has no field "x"
DO $$ DECLARE r record; BEGIN SELECT 1 AS a, 'zz' b INTO r; RAISE NOTICE '% %', r, r.b; END $$;
--> NOTICE: (1,zz) zz
DO $$ DECLARE x int; BEGIN SELECT id INTO STRICT x FROM (VALUES (1),(2)) v(id); END $$;
--> ERROR P0003: query returned more than one row
DO $$ DECLARE x int; BEGIN SELECT id INTO STRICT x FROM (VALUES (1),(2)) v(id) WHERE id > 5; END $$;
--> ERROR P0002: query returned no rows
DO LANGUAGE sql $$ SELECT 1 $$;
--> ERROR 0A000: language "sql" does not support inline code execution
DO LANGUAGE nolang $$ SELECT 1 $$;
--> ERROR 42704: language "nolang" does not exist
DO $$ BEGIN ASSERT 1 = 2, 'no way'; END $$;
--> ERROR P0004: no way
DO $$ BEGIN ASSERT false; END $$;
--> ERROR P0004: assertion failed
DO $$ DECLARE t text; BEGIN PERFORM 1/0; EXCEPTION WHEN others THEN GET STACKED DIAGNOSTICS t = MESSAGE_TEXT; RAISE NOTICE '% % %', SQLSTATE, SQLERRM, t; END $$;
--> NOTICE: 22012 division by zero division by zero
DO $$ DECLARE n int; BEGIN CREATE TABLE q(a int); INSERT INTO q SELECT generate_series(1,5); GET DIAGNOSTICS n = ROW_COUNT; RAISE NOTICE 'n %', n; DELETE FROM q WHERE a > 3; RAISE NOTICE 'found %', FOUND; UPDATE q SET a = 1 WHERE a = 77; RAISE NOTICE 'found %', FOUND; EXECUTE 'SELECT count(*) FROM q WHERE a < $1' INTO n USING 3; RAISE NOTICE 'n %', n; EXECUTE format('DROP TABLE %I', 'q'); END $$;
--> NOTICE: n 5
--> NOTICE: found t
--> NOTICE: found f
--> NOTICE: n 2
SELECT * FROM q;
--> ERROR 42P01: relation "q" does not exist
DO $$ DECLARE i int; BEGIN FOR i IN 1..3 LOOP RAISE NOTICE '%', i; END LOOP; FOR i IN REVERSE 5..1 BY 2 LOOP RAISE NOTICE '%', i; END LOOP; END $$;
--> NOTICE: 1
--> NOTICE: 2
--> NOTICE: 3
--> NOTICE: 5
--> NOTICE: 3
--> NOTICE: 1
DO $$ DECLARE i int := 0; a int[] := ARRAY[1,2,3]; e int; BEGIN <<outer>> LOOP i := i + 1; CONTINUE WHEN i = 2; EXIT outer WHEN i > 4; RAISE NOTICE 'i=%', i; END LOOP; FOREACH e IN ARRAY a LOOP RAISE NOTICE 'e %', e; END LOOP; a[2] := 9; a := a || 5; RAISE NOTICE '% %', a, array_length(a,1); WHILE i > 0 LOOP i := i - 2; END LOOP; RAISE NOTICE '%', i; END $$;
--> NOTICE: i=1
--> NOTICE: i=3
--> NOTICE: i=4
--> NOTICE: e 1
--> NOTICE: e 2
--> NOTICE: e 3
--> NOTICE: {1,9,3,5} 4
--> NOTICE: -1
DO $$ DECLARE c int; BEGIN c := count(*) FROM (VALUES (1),(2)) v(id) WHERE id > 1; IF count(*) > 1 FROM (VALUES (1),(2)) v(id) THEN RAISE NOTICE 'c %', c; END IF; END $$;
--> NOTICE: c 1
DO $$ DECLARE x int; BEGIN x := 'abc'; END $$;
--> ERROR 22P02: invalid input syntax for type integer: "abc"
DO $$ DECLARE x varchar(3); BEGIN x := 'abcd'; END $$;
--> ERROR 22001: value too long for type character varying(3)
DO $$ DECLARE x char(3); BEGIN x := 'abcd'; END $$;
--> ERROR 22001: value too long for type character(3)
DO $$ DECLARE x smallint; BEGIN x := 100000; END $$;
--> ERROR 22003: smallint out of range
DO $$ DECLARE x int; BEGIN x := 10000000000; END $$;
--> ERROR 22003: integer out of range
DO $$ DECLARE x int; BEGIN x := '10000000000'; END $$;
--> ERROR 22003: value "10000000000" is out of range for type integer
DO $$ DECLARE x numeric(3,1); BEGIN x := 1000; END $$;
--> ERROR 22003: numeric field overflow
DO $$ DECLARE x timestamp; BEGIN x := 'nope'; END $$;
--> ERROR 22007: invalid input syntax for type timestamp: "nope"
DO $$ DECLARE x timestamptz; BEGIN x := 'nope'; END $$;
--> ERROR 22007: invalid input syntax for type timestamp with time zone: "nope"
DO $$ DECLARE x date; BEGIN x := '2024-02-30'; END $$;
--> ERROR 22008: date/time field value out of range: "2024-02-30"
DO $$ DECLARE x float; BEGIN x := 'nope'; END $$;
--> ERROR 22P02: invalid input syntax for type double precision: "nope"
DO $$ DECLARE x bigint; BEGIN x := 'nope'; END $$;
--> ERROR 22P02: invalid input syntax for type bigint: "nope"
DO $$ DECLARE x int[]; BEGIN x := 'a'; END $$;
--> ERROR 22P02: malformed array literal: "a"
DO $$ DECLARE x uuid; BEGIN x := 'a'; END $$;
--> ERROR 22P02: invalid input syntax for type uuid: "a"
DO $$ DECLARE x jsonb; BEGIN x := '{a'; END $$;
--> ERROR 22P02: invalid input syntax for type json
DO $$ DECLARE x interval; BEGIN x := 'a'; END $$;
--> ERROR 22007: invalid input syntax for type interval: "a"
DO $$ DECLARE x int := 1.5; BEGIN RAISE NOTICE '%', x; x := 2.5; RAISE NOTICE '%', x; x := true; RAISE NOTICE '%', x; END $$;
--> NOTICE: 2
--> NOTICE: 3
--> ERROR 22P02: invalid input syntax for type integer: "t"
DO $$ DECLARE x text := 1; y boolean; BEGIN y := 1; RAISE NOTICE '% %', x, y; y := 'yes'; RAISE NOTICE '%', y; END $$;
--> NOTICE: 1 t
--> NOTICE: t
DO $$
BEGIN
  IF true THEN
    PERFORM 1 / 0;
  END IF;
END $$;
--> ERROR 22012: division by zero
DO $$
DECLARE x int;
BEGIN
  x := 1 / 0;
END $$;
--> ERROR 22012: division by zero
DO $$ BEGIN
  IF 1 / 0 = 1 THEN NULL; END IF;
END $$;
--> ERROR 22012: division by zero
DO $$ BEGIN
  WHILE 1 / 0 = 1 LOOP NULL; END LOOP;
END $$;
--> ERROR 22012: division by zero
DO $$ DECLARE r record; BEGIN
  FOR r IN SELECT 1 / 0 LOOP NULL; END LOOP;
END $$;
--> ERROR 22012: division by zero
DO $$ BEGIN
  FOR i IN 1 .. 1 / 0 LOOP NULL; END LOOP;
END $$;
--> ERROR 22012: division by zero
DO $$ BEGIN
  RAISE EXCEPTION '%', 1 / 0;
END $$;
--> ERROR 22012: division by zero
DO $$ BEGIN
  RAISE EXCEPTION 'x';
END $$;
--> ERROR P0001: x
DO $$ BEGIN
  EXECUTE 'SELECT 1 / 0';
END $$;
--> ERROR 22012: division by zero
CREATE FUNCTION inner_f() RETURNS int LANGUAGE plpgsql AS $$ BEGIN
  RETURN 1 / 0;
END $$;
CREATE FUNCTION outer_f() RETURNS int LANGUAGE plpgsql AS $$ DECLARE x int := inner_f(); BEGIN
  RETURN x;
END $$;
SELECT outer_f();
--> ERROR 22012: division by zero
CREATE FUNCTION sq(n int) RETURNS int LANGUAGE sql AS 'SELECT 1 / n';
SELECT sq(0);
--> ERROR 22012: division by zero
CREATE FUNCTION svol() RETURNS void LANGUAGE sql AS 'SELECT 1; SELECT 1 / 0';
SELECT svol();
--> ERROR 22012: division by zero
DO $$ BEGIN CASE 5 WHEN 1 THEN NULL; END CASE; END $$;
--> ERROR 20000: case not found
DO $$ DECLARE x int; BEGIN SELECT 1 INTO STRICT x WHERE false; END $$;
--> ERROR P0002: query returned no rows
DO $$ BEGIN ASSERT false, 'no'; END $$;
--> ERROR P0004: no
DO $$ DECLARE a int[] := '{1,2}'; e int; BEGIN FOREACH e IN ARRAY a LOOP e := 1 / 0; END LOOP; END $$;
--> ERROR 22012: division by zero

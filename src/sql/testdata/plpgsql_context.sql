-- Where an error was: the lines of its context.
CREATE FUNCTION bad(n int, t varchar(5) DEFAULT 'x') RETURNS int LANGUAGE plpgsql AS $$
BEGIN
  RAISE NOTICE 'n is %', n;
  IF n = 0 THEN
    RAISE EXCEPTION 'zero' USING HINT = 'not zero';
  END IF;
  RETURN 1 / (n - 1);
END $$;
SELECT bad(0);
--> NOTICE: n is 0
--> ERROR P0001: zero
SELECT bad(1);
--> NOTICE: n is 1
--> ERROR 22012: division by zero
SELECT bad(2);
--> NOTICE: n is 2
--> 1
CREATE FUNCTION outer_one(n int, how text) RETURNS text LANGUAGE plpgsql AS $$
DECLARE
  c text;
BEGIN
  PERFORM bad(n);
  RETURN 'fine';
EXCEPTION WHEN others THEN
  GET STACKED DIAGNOSTICS c = PG_EXCEPTION_CONTEXT;
  RAISE NOTICE '[%] %', SQLERRM, c;
  IF how = 'again' THEN
    RAISE;
  ELSIF how = 'new' THEN
    RAISE EXCEPTION 'new one';
  ELSIF how = 'twice' THEN
    BEGIN
      RAISE;
    EXCEPTION WHEN raise_exception THEN
      GET STACKED DIAGNOSTICS c = PG_EXCEPTION_CONTEXT;
      RAISE NOTICE '[%] %', SQLERRM, c;
      RAISE;
    END;
  END IF;
  RETURN c;
END $$;
SELECT outer_one(0, 'again');
--> NOTICE: n is 0
--> NOTICE: [zero] PL/pgSQL function bad(integer,character varying) line 5 at RAISE
--> SQL statement "SELECT bad(n)"
--> PL/pgSQL function outer_one(integer,text) line 5 at PERFORM
--> ERROR P0001: zero
SELECT outer_one(1, 'again');
--> NOTICE: n is 1
--> NOTICE: [division by zero] PL/pgSQL function bad(integer,character varying) line 7 at RETURN
--> SQL statement "SELECT bad(n)"
--> PL/pgSQL function outer_one(integer,text) line 5 at PERFORM
--> ERROR 22012: division by zero
SELECT outer_one(0, 'new');
--> NOTICE: n is 0
--> NOTICE: [zero] PL/pgSQL function bad(integer,character varying) line 5 at RAISE
--> SQL statement "SELECT bad(n)"
--> PL/pgSQL function outer_one(integer,text) line 5 at PERFORM
--> ERROR P0001: new one
SELECT outer_one(0, 'twice');
--> NOTICE: n is 0
--> NOTICE: [zero] PL/pgSQL function bad(integer,character varying) line 5 at RAISE
--> SQL statement "SELECT bad(n)"
--> PL/pgSQL function outer_one(integer,text) line 5 at PERFORM
--> NOTICE: [zero] PL/pgSQL function bad(integer,character varying) line 5 at RAISE
--> SQL statement "SELECT bad(n)"
--> PL/pgSQL function outer_one(integer,text) line 5 at PERFORM
--> ERROR P0001: zero
SELECT outer_one(0, 'no');
--> NOTICE: n is 0
--> NOTICE: [zero] PL/pgSQL function bad(integer,character varying) line 5 at RAISE
--> SQL statement "SELECT bad(n)"
--> PL/pgSQL function outer_one(integer,text) line 5 at PERFORM
--> PL/pgSQL function bad(integer,character varying) line 5 at RAISE
--> SQL statement "SELECT bad(n)"
--> PL/pgSQL function outer_one(integer,text) line 5 at PERFORM
DO $$
BEGIN
  RAISE EXCEPTION 'one';
EXCEPTION WHEN raise_exception THEN
  DECLARE c text;
  BEGIN
    GET STACKED DIAGNOSTICS c = PG_EXCEPTION_CONTEXT;
    RAISE NOTICE '%', c;
    PERFORM 1 / 0;
  END;
END $$;
--> NOTICE: PL/pgSQL function inline_code_block line 3 at RAISE
--> ERROR 22012: division by zero
CREATE FUNCTION tr() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN PERFORM bad(NEW.id); RETURN NEW; END $$;
CREATE TABLE tt (id int);
CREATE TRIGGER tr BEFORE INSERT ON tt FOR EACH ROW EXECUTE FUNCTION tr();
INSERT INTO tt VALUES (0);
--> NOTICE: n is 0
--> ERROR P0001: zero
CREATE FUNCTION two_args(a numeric(4,2), b timestamptz, c int[]) RETURNS void LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'x'; END $$;
SELECT two_args(1, now(), '{1}');
--> ERROR P0001: x
DO $$ BEGIN RAISE NOTICE '%', ''; RAISE NOTICE '%', NULL; END $$;
--> NOTICE: 
--> NOTICE: <NULL>

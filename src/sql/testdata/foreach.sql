CREATE TYPE pt AS (x INTEGER, y TEXT);
CREATE FUNCTION names(list pt[]) RETURNS TEXT LANGUAGE plpgsql AS $$ DECLARE a INTEGER; b TEXT; r pt; o TEXT := ''; BEGIN FOREACH a, b IN ARRAY list LOOP o := concat(o, a, '=', b, ';'); END LOOP; FOREACH r IN ARRAY list LOOP o := concat(o, r.x, ':', r.y, ';'); END LOOP; RETURN o; END $$;
SELECT names(ARRAY[ROW(1, 'one'), ROW(2, 'two')]::pt[]), names('{}'), names(ARRAY[ROW(1, NULL), NULL]::pt[]);
--> 1=one;2=two;1:one;2:two;||1=;=;1:;:;
SELECT names(ARRAY[[ROW(1, 'one')], [ROW(2, 'two')]]::pt[][]);
--> 1=one;2=two;1:one;2:two;
SELECT names(NULL);
--> ERROR 22004: FOREACH expression must not be null
CREATE FUNCTION wrong(list INTEGER[]) RETURNS VOID LANGUAGE plpgsql AS $$ DECLARE a INTEGER; b TEXT; BEGIN FOREACH a, b IN ARRAY list LOOP NULL; END LOOP; END $$;
SELECT wrong('{1}');
--> ERROR 42804: cannot assign non-composite value to a row variable
CREATE SCHEMA rs;
CREATE TABLE rs.t (a INTEGER PRIMARY KEY);
INSERT INTO rs.t VALUES (1);
REINDEX SCHEMA rs;
REINDEX SCHEMA CONCURRENTLY rs;
REINDEX (VERBOSE false) SCHEMA nope;
--> ERROR 3F000: schema "nope" does not exist
SELECT * FROM rs.t WHERE a = 1;
--> 1

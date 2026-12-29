CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT);
INSERT INTO t SELECT i, 'n' || i FROM generate_series(1, 6) i;
DO $$ DECLARE c refcursor; a integer; b text; BEGIN OPEN c FOR SELECT id, name FROM t ORDER BY id; FETCH c INTO a, b; RAISE NOTICE '% % %', a, b, FOUND; FETCH NEXT FROM c INTO a, b; RAISE NOTICE '% %', a, b; RAISE NOTICE 'name %', c; CLOSE c; RAISE NOTICE 'after %', c; END $$;
--> NOTICE: 1 n1 t
--> NOTICE: 2 n2
--> NOTICE: name <unnamed portal 1>
--> NOTICE: after <unnamed portal 1>
DO $$ DECLARE c CURSOR FOR SELECT * FROM t ORDER BY id; r record; BEGIN OPEN c; LOOP FETCH c INTO r; EXIT WHEN NOT FOUND; RAISE NOTICE '% %', r.id, r; END LOOP; CLOSE c; RAISE NOTICE '%', c; END $$;
--> NOTICE: 1 (1,n1)
--> NOTICE: 2 (2,n2)
--> NOTICE: 3 (3,n3)
--> NOTICE: 4 (4,n4)
--> NOTICE: 5 (5,n5)
--> NOTICE: 6 (6,n6)
--> NOTICE: <unnamed portal 2>
DO $$ DECLARE c CURSOR (low integer, high integer) FOR SELECT * FROM t WHERE id BETWEEN low AND high ORDER BY id; r t%ROWTYPE; BEGIN OPEN c(2, 3); FETCH c INTO r; RAISE NOTICE '%', r; CLOSE c; OPEN c(high := 6, low := 5); FETCH c INTO r; RAISE NOTICE '%', r; CLOSE c; OPEN c(high := 4, low := 4); FETCH c INTO r; RAISE NOTICE '%', r; FETCH c INTO r; RAISE NOTICE '% %', r, FOUND; CLOSE c; END $$;
--> NOTICE: (2,n2)
--> NOTICE: (5,n5)
--> NOTICE: (4,n4)
--> NOTICE: (,) f
DO $$ DECLARE c CURSOR (key integer) FOR SELECT * FROM t WHERE id > key ORDER BY id; BEGIN FOR r IN c(4) LOOP RAISE NOTICE '%', r; END LOOP; RAISE NOTICE '% %', FOUND, c; FOR r IN c(key := 5) LOOP RAISE NOTICE '%', r.name; END LOOP; FOR r IN c(9) LOOP RAISE NOTICE '%', r.name; END LOOP; RAISE NOTICE '%', FOUND; END $$;
--> NOTICE: (5,n5)
--> NOTICE: (6,n6)
--> NOTICE: t <NULL>
--> NOTICE: n6
--> NOTICE: f
DO $$ DECLARE c SCROLL CURSOR FOR SELECT id FROM t ORDER BY id; x integer; BEGIN OPEN c; FETCH LAST FROM c INTO x; RAISE NOTICE '%', x; FETCH PRIOR FROM c INTO x; RAISE NOTICE '%', x; FETCH FIRST FROM c INTO x; RAISE NOTICE '%', x; FETCH ABSOLUTE 4 FROM c INTO x; RAISE NOTICE '%', x; FETCH RELATIVE -2 FROM c INTO x; RAISE NOTICE '%', x; MOVE FORWARD 2 FROM c; RAISE NOTICE 'moved %', FOUND; FETCH c INTO x; RAISE NOTICE '%', x; MOVE LAST FROM c; MOVE NEXT FROM c; RAISE NOTICE '%', FOUND; FETCH BACKWARD FROM c INTO x; RAISE NOTICE '%', x; FETCH FORWARD FROM c INTO x; RAISE NOTICE '% %', x, FOUND; MOVE ALL FROM c; MOVE BACKWARD ALL FROM c; FETCH IN c INTO x; RAISE NOTICE '%', x; FETCH ABSOLUTE x + 2 FROM c INTO x; RAISE NOTICE '%', x; END $$;
--> NOTICE: 6
--> NOTICE: 5
--> NOTICE: 1
--> NOTICE: 4
--> NOTICE: 2
--> NOTICE: moved t
--> NOTICE: 5
--> NOTICE: f
--> NOTICE: 6
--> NOTICE: <NULL> f
--> NOTICE: 1
--> NOTICE: 3
DO $$ DECLARE c NO SCROLL CURSOR FOR SELECT id FROM t ORDER BY id; x integer; BEGIN OPEN c; FETCH c INTO x; FETCH PRIOR FROM c INTO x; END $$;
--> ERROR 55000: cursor can only scan forward
DO $$ DECLARE c refcursor; x integer; BEGIN OPEN c SCROLL FOR EXECUTE 'SELECT id FROM t WHERE id > $1 ORDER BY id' USING 3; FETCH c INTO x; RAISE NOTICE '%', x; FETCH LAST FROM c INTO x; RAISE NOTICE '%', x; CLOSE c; OPEN c NO SCROLL FOR SELECT 1; CLOSE c; OPEN c FOR EXECUTE 'SELECT ' || 5; FETCH c INTO x; RAISE NOTICE '%', x; END $$;
--> NOTICE: 4
--> NOTICE: 6
--> NOTICE: 5
DO $$ DECLARE c CURSOR FOR SELECT * FROM t ORDER BY id FOR UPDATE; r record; BEGIN OPEN c; FETCH c INTO r; UPDATE t SET name = 'first' WHERE CURRENT OF c; MOVE c; DELETE FROM t WHERE CURRENT OF c; CLOSE c; FOR r IN SELECT * FROM t ORDER BY id LIMIT 2 LOOP RAISE NOTICE '%', r; END LOOP; END $$;
--> NOTICE: (1,first)
--> NOTICE: (3,n3)
DO $$ DECLARE c refcursor; x integer; BEGIN FETCH c INTO x; END $$;
--> ERROR 22004: cursor variable "c" is null
DO $$ DECLARE c refcursor; BEGIN CLOSE c; END $$;
--> ERROR 22004: cursor variable "c" is null
DO $$ DECLARE c refcursor := 'nope'; x integer; BEGIN FETCH c INTO x; END $$;
--> ERROR 34000: cursor "nope" does not exist
DO $$ DECLARE c refcursor := 'nope'; BEGIN CLOSE c; END $$;
--> ERROR 34000: cursor "nope" does not exist
DO $$ DECLARE c CURSOR FOR SELECT 1; BEGIN OPEN c; OPEN c; END $$;
--> ERROR 42P03: cursor "<unnamed portal 12>" already in use
DO $$ DECLARE c refcursor := 'mine'; d refcursor := 'mine'; BEGIN OPEN c FOR SELECT 1; OPEN d FOR SELECT 2; END $$;
--> ERROR 42P03: cursor "mine" already in use
DO $$ DECLARE c CURSOR (a integer) FOR SELECT a; BEGIN OPEN c; END $$;
--> ERROR 42601: cursor "c" has arguments
DO $$ DECLARE c CURSOR FOR SELECT 1; BEGIN OPEN c(1); END $$;
--> ERROR 42601: cursor "c" has no arguments
DO $$ DECLARE c CURSOR (a integer) FOR SELECT a; BEGIN OPEN c(1, 2); END $$;
--> ERROR 42601: too many arguments for cursor "c"
DO $$ DECLARE c CURSOR (a integer, b integer) FOR SELECT a; BEGIN OPEN c(1); END $$;
--> ERROR 42601: not enough arguments for cursor "c"
DO $$ DECLARE c CURSOR (a integer) FOR SELECT a; BEGIN OPEN c(b := 1); END $$;
--> ERROR 42601: cursor "c" has no argument named "b"
DO $$ DECLARE c CURSOR (a integer) FOR SELECT a; BEGIN OPEN c(a := 1, a := 2); END $$;
--> ERROR 42601: too many arguments for cursor "c"
DO $$ DECLARE c integer; BEGIN OPEN c FOR SELECT 1; END $$;
--> ERROR 42804: variable "c" must be of type cursor or refcursor
DO $$ DECLARE c refcursor; r record; BEGIN FOR r IN c LOOP NULL; END LOOP; END $$;
--> ERROR 42601: cursor FOR loop must use a bound cursor variable
DO $$ BEGIN OPEN nope FOR SELECT 1; END $$;
--> ERROR 42601: "nope" is not a known variable
DO $$ DECLARE c refcursor; x integer; BEGIN OPEN c FOR SELECT 1; FETCH ALL FROM c INTO x; END $$;
--> ERROR 0A000: FETCH statement cannot return multiple rows
DO $$ DECLARE c refcursor; x integer; BEGIN OPEN c FOR SELECT 1; FETCH FORWARD 2 FROM c INTO x; END $$;
--> ERROR 0A000: FETCH statement cannot return multiple rows
DO $$ DECLARE c refcursor; x integer; BEGIN OPEN c FOR SELECT 1; FETCH 2 FROM c INTO x; END $$;
--> ERROR 0A000: FETCH statement cannot return multiple rows
DO $$ DECLARE c refcursor; x integer; BEGIN OPEN c FOR INSERT INTO t VALUES (100, 'x') RETURNING id; FETCH c INTO x; RAISE NOTICE '%', x; END $$;
--> NOTICE: 100
DO $$ DECLARE c refcursor; BEGIN OPEN c FOR SELECT nope FROM t; END $$;
--> ERROR 42703: column "nope" does not exist
DO $$ DECLARE c refcursor; x integer; BEGIN OPEN c FOR SELECT 1, 2; FETCH c INTO x; RAISE NOTICE '%', x; END $$;
--> NOTICE: 1
DO $$ DECLARE c refcursor; x integer; y integer; BEGIN OPEN c FOR SELECT 1; FETCH c INTO x, y; RAISE NOTICE '% %', x, y; END $$;
--> NOTICE: 1 <NULL>
DO $$ DECLARE c refcursor; x integer; BEGIN OPEN c FOR SELECT 'a'; FETCH c INTO x; END $$;
--> ERROR 22P02: invalid input syntax for type integer: "a"
DROP TABLE t;
CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT);
INSERT INTO t SELECT i, 'n' || i FROM generate_series(1, 6) i;
CREATE FUNCTION open_it(refcursor) RETURNS refcursor LANGUAGE plpgsql AS $$ BEGIN OPEN $1 FOR SELECT id FROM t ORDER BY id; RETURN $1; END $$;
BEGIN;
SELECT open_it('mine');
--> mine
FETCH 2 FROM mine;
--> 1
--> 2
FETCH ALL IN mine;
--> 3
--> 4
--> 5
--> 6
COMMIT;
SELECT open_it('mine');
--> mine
FETCH mine;
--> ERROR 34000: cursor "mine" does not exist
CREATE FUNCTION any_name() RETURNS refcursor LANGUAGE plpgsql AS $$ DECLARE c refcursor; BEGIN OPEN c FOR SELECT id FROM t ORDER BY id; RETURN c; END $$;
BEGIN;
SELECT any_name() IS NULL;
--> f
SELECT name IS NOT NULL, statement, is_holdable, is_binary FROM pg_cursors;
--> t|SELECT id FROM t ORDER BY id|f|f
COMMIT;
CREATE FUNCTION two(a refcursor, b refcursor) RETURNS SETOF refcursor LANGUAGE plpgsql AS $$ BEGIN OPEN a FOR SELECT id FROM t ORDER BY id; RETURN NEXT a; OPEN b FOR SELECT name FROM t ORDER BY id; RETURN NEXT b; END $$;
BEGIN;
SELECT * FROM two('x', 'y');
--> x
--> y
FETCH 1 FROM x;
--> 1
FETCH 2 FROM y;
--> n1
--> n2
COMMIT;
CREATE FUNCTION bound() RETURNS refcursor LANGUAGE plpgsql AS $$ DECLARE c CURSOR FOR SELECT id FROM t ORDER BY id; BEGIN OPEN c; RETURN c; END $$;
BEGIN;
SELECT bound();
--> <unnamed portal 18>
FETCH 1 FROM c;
--> ERROR 34000: cursor "c" does not exist
ROLLBACK;
CREATE FUNCTION total(c refcursor) RETURNS integer LANGUAGE plpgsql AS $$ DECLARE s integer := 0; x integer; BEGIN LOOP FETCH c INTO x; EXIT WHEN NOT FOUND; s := s + x; END LOOP; RETURN s; END $$;
SELECT total(any_name());
--> 21
SELECT total(open_it('mine'));
--> 21
BEGIN;
DECLARE q CURSOR FOR SELECT id * 10 FROM t;
SELECT total('q');
--> 210
SELECT total('q');
--> 0
COMMIT;
CREATE FUNCTION loops() RETURNS SETOF integer LANGUAGE plpgsql AS $$ DECLARE c CURSOR FOR SELECT id FROM t ORDER BY id; BEGIN FOR r IN c LOOP IF r.id > 2 THEN EXIT; END IF; RETURN NEXT r.id; END LOOP; FOR r IN c LOOP CONTINUE WHEN r.id < 6; RETURN NEXT r.id * 10; END LOOP; END $$;
SELECT * FROM loops();
--> 1
--> 2
--> 60
CREATE FUNCTION change_all() RETURNS integer LANGUAGE plpgsql AS $$ DECLARE c CURSOR FOR SELECT * FROM t FOR UPDATE; n integer := 0; BEGIN FOR r IN c LOOP UPDATE t SET name = r.name || '!' WHERE CURRENT OF c; n := n + 1; END LOOP; RETURN n; END $$;
SELECT change_all();
--> 6
SELECT * FROM t ORDER BY id;
--> 1|n1!
--> 2|n2!
--> 3|n3!
--> 4|n4!
--> 5|n5!
--> 6|n6!
SELECT pg_typeof(any_name()), pg_typeof('a'::refcursor), 'a'::refcursor, 'a'::refcursor::text, 'x'::text::refcursor;
--> refcursor|refcursor|a|a|x
CREATE TABLE holds (c refcursor);
INSERT INTO holds VALUES ('abc');
SELECT * FROM holds;
--> abc
CREATE FUNCTION caught() RETURNS text LANGUAGE plpgsql AS $$ DECLARE c refcursor; x integer; BEGIN BEGIN OPEN c FOR SELECT id FROM t; PERFORM 1 / 0; EXCEPTION WHEN division_by_zero THEN RAISE NOTICE '%', c IS NULL; END; BEGIN FETCH c INTO x; EXCEPTION WHEN OTHERS THEN RETURN SQLSTATE; END; RETURN x; END $$;
SELECT caught();
--> NOTICE: f
--> 34000
CREATE PROCEDURE commits() LANGUAGE plpgsql AS $$ DECLARE c CURSOR FOR SELECT id FROM t ORDER BY id; BEGIN FOR r IN c LOOP UPDATE t SET name = 'c' WHERE id = r.id; COMMIT; END LOOP; END $$;
CALL commits();
SELECT count(*) FROM t WHERE name = 'c';
--> 6
CREATE PROCEDURE commits2() LANGUAGE plpgsql AS $$ DECLARE c CURSOR FOR SELECT id FROM t ORDER BY id; x integer; BEGIN OPEN c; FETCH c INTO x; COMMIT; FETCH c INTO x; END $$;
CALL commits2();
--> ERROR 34000: cursor "<unnamed portal 26>" does not exist
SELECT count(*) FROM pg_cursors;
--> 0
DROP FUNCTION open_it(refcursor);
DROP PROCEDURE commits();
DROP PROCEDURE commits2();
DROP TABLE t;
CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT);
INSERT INTO t SELECT i, 'n' || i FROM generate_series(1, 6) i;
DO $$ DECLARE c CURSOR FOR SELECT id FROM t ORDER BY id; BEGIN FOR r IN c LOOP CLOSE c; END LOOP; END $$;
--> ERROR 24000: cannot drop pinned portal "<unnamed portal 27>"
DO $$ DECLARE c CURSOR FOR SELECT id FROM t ORDER BY id; BEGIN FOR r IN c LOOP EXECUTE 'CLOSE ALL'; END LOOP; END $$;
--> ERROR 24000: cannot drop pinned portal "<unnamed portal 28>"
DO $$ DECLARE c CURSOR FOR SELECT id FROM t ORDER BY id; BEGIN FOR r IN c LOOP FOR s IN c LOOP NULL; END LOOP; END LOOP; END $$;
--> ERROR 42P03: cursor "<unnamed portal 29>" already in use
DO $$ DECLARE c CURSOR FOR SELECT id FROM t ORDER BY id; x integer; BEGIN FOR r IN c LOOP FETCH c INTO x; RAISE NOTICE '% %', r.id, x; END LOOP; END $$;
--> NOTICE: 1 2
--> NOTICE: 3 4
--> NOTICE: 5 6
DO $$ DECLARE c CURSOR (a integer, b text) FOR SELECT id, b, a / 2 FROM t WHERE id = a; r record; BEGIN OPEN c('4', 12); FETCH c INTO r; RAISE NOTICE '%', r; CLOSE c; OPEN c(b := 'x', a := (SELECT max(id) FROM t)); FETCH c INTO r; RAISE NOTICE '%', r; CLOSE c; OPEN c(1, b := 'y'); FETCH c INTO r; RAISE NOTICE '%', r; FETCH c INTO r; RAISE NOTICE '% % %', r, r IS NULL, r.id; END $$;
--> NOTICE: (4,12,2)
--> NOTICE: (6,x,3)
--> NOTICE: (1,y,0)
--> NOTICE: (,,) t <NULL>
DO $$ DECLARE c CURSOR (a integer) FOR SELECT a; BEGIN OPEN c('x'); END $$;
--> ERROR 22P02: invalid input syntax for type integer: "x"
DO $$ DECLARE c refcursor; BEGIN OPEN c FOR EXECUTE NULL; END $$;
--> ERROR 22004: query string argument of EXECUTE is null
DO $$ DECLARE c refcursor; BEGIN OPEN c FOR INSERT INTO t VALUES (50, 'a'); END $$;
--> ERROR 42P11: cannot open INSERT query as cursor
DO $$ DECLARE c refcursor; BEGIN OPEN c FOR EXECUTE 'CREATE TABLE x (a INTEGER)'; END $$;
--> ERROR 42P11: cannot open CREATE TABLE query as cursor
DO $$ DECLARE c refcursor; BEGIN OPEN c FOR EXECUTE 'DELETE FROM t'; END $$;
--> ERROR 42P11: cannot open DELETE query as cursor
DO $$ DECLARE c refcursor; BEGIN OPEN c SCROLL FOR SELECT * FROM t FOR UPDATE; END $$;
--> ERROR 0A000: DECLARE SCROLL CURSOR ... FOR UPDATE/SHARE is not supported
DO $$ DECLARE c refcursor; x integer; n integer; BEGIN OPEN c FOR SELECT id FROM t ORDER BY id; MOVE FORWARD 3 FROM c; GET DIAGNOSTICS n = ROW_COUNT; RAISE NOTICE '% %', n, FOUND; FETCH c INTO x; GET DIAGNOSTICS n = ROW_COUNT; RAISE NOTICE '% %', x, n; MOVE FORWARD ALL FROM c; GET DIAGNOSTICS n = ROW_COUNT; RAISE NOTICE '%', n; FETCH c INTO x; GET DIAGNOSTICS n = ROW_COUNT; RAISE NOTICE '% % %', x, n, FOUND; END $$;
--> NOTICE: 3 t
--> NOTICE: 4 1
--> NOTICE: 2
--> NOTICE: <NULL> 0 f
DO $$ DECLARE c refcursor; x integer; BEGIN OPEN c FOR SELECT 1; FETCH ABSOLUTE NULL FROM c INTO x; END $$;
--> ERROR 22004: relative or absolute cursor position is null
DO $$ DECLARE c refcursor; x integer; BEGIN OPEN c FOR SELECT 1; FETCH RELATIVE 'a' FROM c INTO x; END $$;
--> ERROR 22P02: invalid input syntax for type integer: "a"
DO $$ DECLARE c refcursor; x integer; BEGIN OPEN c FOR SELECT 'zz'; FETCH c INTO x; EXCEPTION WHEN OTHERS THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; END $$;
--> NOTICE: 22P02 invalid input syntax for type integer: "zz"
DO $$ <<outside>> DECLARE c refcursor; r record; BEGIN DECLARE c integer; BEGIN OPEN outside.c FOR SELECT 1 AS one, 2 AS two; FETCH outside.c INTO r; RAISE NOTICE '%', r; CLOSE outside.c; END; END $$;
--> NOTICE: (1,2)
DO $$ DECLARE r record; BEGIN FOR r IN SELECT 1 LOOP NULL; END LOOP; DECLARE c refcursor; BEGIN OPEN c FOR SELECT 1; RAISE NOTICE '%', c IS NOT NULL; END; END $$;
--> NOTICE: t
CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy');
CREATE DOMAIN small AS INTEGER CHECK (VALUE < 100);
CREATE TYPE pair AS (a INTEGER, b TEXT);
CREATE TABLE moods (id INTEGER, m mood, s small, p pair);
INSERT INTO moods VALUES (1, 'sad', 5, ROW(1, 'x')), (2, 'happy', 6, ROW(2, 'y'));
CREATE FUNCTION typed(wanted mood, low small, whole pair) RETURNS refcursor LANGUAGE plpgsql AS $$ DECLARE c refcursor := 'typed'; BEGIN OPEN c FOR SELECT id, m, m > wanted AS more, s + low AS sum, whole, (whole).b || (p).b AS both FROM moods WHERE m >= wanted ORDER BY id; RETURN c; END $$;
BEGIN;
SELECT typed('ok', 7, ROW(9, 'z'));
--> typed
FETCH ALL FROM typed;
--> 2|happy|t|13|(9,z)|zy
COMMIT;
CREATE FUNCTION writes(n integer) RETURNS integer LANGUAGE plpgsql AS $$ BEGIN INSERT INTO t VALUES (n + 100, 'w'); RETURN n; END $$;
DO $$ DECLARE c refcursor; d refcursor; x integer; BEGIN OPEN d FOR SELECT count(*) FROM t; OPEN c FOR SELECT writes(id) FROM t WHERE id < 4 ORDER BY id; FETCH c INTO x; FETCH c INTO x; RAISE NOTICE '%', x; FETCH d INTO x; RAISE NOTICE '%', x; CLOSE c; END $$;
--> NOTICE: 2
--> NOTICE: 6
SELECT count(*) >= 2 FROM t WHERE id > 100;
--> t
DELETE FROM t WHERE id > 100;
CREATE FUNCTION peek() RETURNS trigger LANGUAGE plpgsql AS $$ DECLARE c CURSOR FOR SELECT * FROM t ORDER BY id; n integer := 0; BEGIN FOR r IN c LOOP n := n + 1; END LOOP; OPEN c; NEW.name := NEW.name || n; RETURN NEW; END $$;
CREATE TRIGGER peeks BEFORE UPDATE ON t FOR EACH ROW EXECUTE FUNCTION peek();
UPDATE t SET name = 'u' WHERE id = 2;
SELECT * FROM t ORDER BY id;
--> 1|n1
--> 2|u6
--> 3|n3
--> 4|n4
--> 5|n5
--> 6|n6
DROP TRIGGER peeks ON t;
CREATE FUNCTION keep_open(n integer) RETURNS integer LANGUAGE plpgsql AS $$ DECLARE c refcursor := 'kept' || n; BEGIN OPEN c FOR SELECT * FROM t WHERE id > 3 ORDER BY id; RETURN n; END $$;
BEGIN;
UPDATE t SET name = 'k' || keep_open(id) WHERE id < 3;
FETCH 2 FROM kept1;
--> 4|n4
--> 5|n5
FETCH ALL FROM kept2;
--> 4|n4
--> 5|n5
--> 6|n6
COMMIT;
SELECT * FROM t ORDER BY id;
--> 1|k1
--> 2|k2
--> 3|n3
--> 4|n4
--> 5|n5
--> 6|n6
CREATE FUNCTION calm() RETURNS integer STABLE LANGUAGE plpgsql AS $$ DECLARE c refcursor; x integer; BEGIN OPEN c FOR SELECT max(id) FROM t; FETCH c INTO x; CLOSE c; RETURN x; END $$;
SELECT calm();
--> 6
BEGIN;
INSERT INTO t VALUES (7, 'g');
SELECT calm();
--> 7
UPDATE t SET id = 70 + calm() WHERE id = 7;
ROLLBACK;
CREATE FUNCTION wrong() RETURNS integer STABLE LANGUAGE plpgsql AS $$ DECLARE c refcursor; x integer; BEGIN OPEN c FOR INSERT INTO t VALUES (8, 'x') RETURNING id; RETURN 1; END $$;
SELECT wrong();
--> ERROR 0A000: INSERT is not allowed in a non-volatile function
CREATE TABLE named (c INTEGER, id INTEGER);
INSERT INTO named VALUES (1, 1), (2, 2);
DO $$ DECLARE c CURSOR FOR SELECT * FROM named; r record; BEGIN OPEN c; FETCH c INTO r; UPDATE named SET id = 10 WHERE CURRENT OF c; FETCH c INTO r; DELETE FROM named WHERE CURRENT OF c; END $$;
SELECT * FROM named;
--> 1|10
CREATE PROCEDURE undoes() LANGUAGE plpgsql AS $$ DECLARE c CURSOR FOR SELECT id FROM t ORDER BY id; BEGIN FOR r IN c LOOP UPDATE t SET name = 'z' || r.id WHERE id = r.id; IF r.id % 2 = 0 THEN COMMIT; ELSE ROLLBACK; END IF; END LOOP; END $$;
CALL undoes();
SELECT * FROM t ORDER BY id;
--> 1|k1
--> 2|z2
--> 3|n3
--> 4|z4
--> 5|n5
--> 6|z6
SELECT count(*) FROM pg_cursors;
--> 0
CREATE FUNCTION fails() RETURNS integer LANGUAGE plpgsql AS $$ DECLARE c CURSOR FOR SELECT id FROM t ORDER BY id; BEGIN FOR r IN c LOOP BEGIN PERFORM 1 / (r.id - 2); EXCEPTION WHEN division_by_zero THEN RAISE NOTICE 'caught %', r.id; END; END LOOP; BEGIN FOR r IN c LOOP PERFORM 1 / (r.id - 2); END LOOP; EXCEPTION WHEN division_by_zero THEN RAISE NOTICE '% %', c IS NULL, (SELECT count(*) FROM pg_cursors); END; RETURN 1; END $$;
SELECT fails();
--> NOTICE: caught 2
--> NOTICE: f 0
--> 1
DO $$ DECLARE c SCROLL CURSOR FOR SELECT 1 / (id - 3) AS x FROM t ORDER BY id; x integer; BEGIN OPEN c; FETCH c INTO x; FETCH c INTO x; RAISE NOTICE '%', x; FETCH c INTO x; END $$;
--> NOTICE: -1
--> ERROR 22012: division by zero

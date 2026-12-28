-- COMMIT and ROLLBACK in procedures and in DO: what stays, and where they cannot stand.
CREATE TABLE t (id int primary key, name text);
CREATE TABLE child (id int, t_id int REFERENCES t(id) DEFERRABLE INITIALLY DEFERRED);
CREATE SEQUENCE s;
CREATE PROCEDURE a1() LANGUAGE plpgsql AS $$ BEGIN INSERT INTO t VALUES (1, 'kept'); COMMIT; INSERT INTO t VALUES (2, 'lost'); RAISE EXCEPTION 'stop'; END $$;
CALL a1();
--> ERROR P0001: stop
SELECT * FROM t ORDER BY id;
--> 1|kept
CREATE PROCEDURE a2() LANGUAGE plpgsql AS $$ BEGIN INSERT INTO t VALUES (3, 'x'); ROLLBACK; INSERT INTO t VALUES (4, 'y'); COMMIT; INSERT INTO t VALUES (5, 'z'); END $$;
CALL a2();
SELECT * FROM t ORDER BY id;
--> 1|kept
--> 4|y
--> 5|z
BEGIN;
CALL a2();
--> ERROR 2D000: invalid transaction termination
ROLLBACK;
SELECT count(*) FROM t;
--> 3
DO $$ BEGIN DELETE FROM t WHERE id = 5; COMMIT; DELETE FROM t; ROLLBACK; END $$;
SELECT * FROM t ORDER BY id;
--> 1|kept
--> 4|y
BEGIN;
DO $$ BEGIN DELETE FROM t; COMMIT; END $$;
--> ERROR 2D000: invalid transaction termination
ROLLBACK;
SELECT count(*) FROM t;
--> 2
CREATE FUNCTION fa() RETURNS int LANGUAGE plpgsql AS $$ BEGIN CALL a2(); RETURN 1; END $$;
SELECT fa();
--> ERROR 2D000: invalid transaction termination
SELECT count(*) FROM t;
--> 2
CREATE PROCEDURE a3() LANGUAGE plpgsql AS $$ BEGIN BEGIN INSERT INTO t VALUES (10, 'q'); COMMIT; EXCEPTION WHEN others THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; END; END $$;
CALL a3();
--> NOTICE: 2D000 cannot commit while a subtransaction is active
SELECT count(*) FROM t;
--> 2
CREATE PROCEDURE a4() LANGUAGE plpgsql AS $$ BEGIN BEGIN CALL a2(); EXCEPTION WHEN others THEN RAISE NOTICE '% %', SQLSTATE, SQLERRM; INSERT INTO t VALUES (11, 'handler'); COMMIT; END; ROLLBACK; END $$;
CALL a4();
--> NOTICE: 2D000 invalid transaction termination
SELECT * FROM t ORDER BY id;
--> 1|kept
--> 4|y
--> 11|handler
CREATE PROCEDURE a5(INOUT total int, step int DEFAULT 1) LANGUAGE plpgsql AS $$ BEGIN total := total + step; COMMIT; total := total + step; END $$;
CALL a5(5);
--> 7
CALL a5(5, 10);
--> 25
CALL a5(step => 3, total => 1);
--> 7
CALL a5(NULL);
--> NULL
CREATE PROCEDURE a6() LANGUAGE plpgsql AS $$ DECLARE n int := 1; r record; l int[] := '{1,2}'; BEGIN CALL a5(n, 2); RAISE NOTICE 'n %', n; SELECT 7 AS k, 'v' AS w INTO r; CALL a5(r.k); RAISE NOTICE 'r %', r; CALL a5(step => 100, total => n); RAISE NOTICE 'n %', n; CALL a5(l[1]); END $$;
CALL a6();
--> NOTICE: n 5
--> NOTICE: r (9,v)
--> NOTICE: n 205
--> ERROR 42601: procedure parameter "total" is an output parameter but corresponding argument is not writable
CREATE PROCEDURE a7() LANGUAGE plpgsql AS $$ DECLARE c CONSTANT int := 1; BEGIN CALL a5(c); END $$;
CALL a7();
--> ERROR 22005: variable "c" is declared CONSTANT
CREATE PROCEDURE a8() LANGUAGE plpgsql AS $$ BEGIN CALL a5(1 + 1); END $$;
CALL a8();
--> ERROR 42601: procedure parameter "total" is an output parameter but corresponding argument is not writable
CREATE PROCEDURE a9(n int) LANGUAGE plpgsql AS $$ BEGIN FOR i IN 1..n LOOP INSERT INTO t VALUES (100 + i, 'loop'); IF i % 2 = 0 THEN COMMIT; ELSE ROLLBACK; END IF; END LOOP; END $$;
CALL a9(6);
SELECT * FROM t WHERE id > 100 ORDER BY id;
--> 102|loop
--> 104|loop
--> 106|loop
CREATE PROCEDURE b1() LANGUAGE plpgsql AS $$ DECLARE r record; BEGIN FOR r IN SELECT id FROM t ORDER BY id LOOP UPDATE t SET name = name || '!' WHERE id = r.id; COMMIT; END LOOP; END $$;
CALL b1();
SELECT * FROM t ORDER BY id;
--> 1|kept!
--> 4|y!
--> 11|handler!
--> 102|loop!
--> 104|loop!
--> 106|loop!
CREATE PROCEDURE b2() LANGUAGE plpgsql AS $$ BEGIN CREATE TABLE made (x int); INSERT INTO made VALUES (1); COMMIT; INSERT INTO made VALUES (2); ROLLBACK; ALTER TABLE made ADD COLUMN y int DEFAULT 5; INSERT INTO made VALUES (3, 4); END $$;
CALL b2();
SELECT * FROM made ORDER BY x;
--> 1|5
--> 3|4
CREATE PROCEDURE b3() LANGUAGE plpgsql AS $$ BEGIN INSERT INTO child VALUES (1, 999); COMMIT; END $$;
CALL b3();
--> ERROR 23503: insert or update on table "child" violates foreign key constraint "child_t_id_fkey"
SELECT count(*) FROM child;
--> 0
CREATE PROCEDURE b4() LANGUAGE plpgsql AS $$ BEGIN PERFORM nextval('s'); ROLLBACK; PERFORM nextval('s'); RAISE NOTICE '%', currval('s'); END $$;
CALL b4();
--> NOTICE: 2
SELECT nextval('s');
--> 3
CREATE PROCEDURE b5() LANGUAGE plpgsql AS $$ BEGIN PERFORM set_config('work_mem', '1MB', true); COMMIT; RAISE NOTICE '%', current_setting('work_mem') = '1MB'; END $$;
CALL b5();
--> NOTICE: f
CREATE PROCEDURE b6() LANGUAGE plpgsql AS $$ DECLARE a timestamptz := now(); BEGIN COMMIT; RAISE NOTICE '%', now() > a; END $$;
CALL b6();
--> NOTICE: t
CREATE PROCEDURE b7() LANGUAGE plpgsql AS $$ BEGIN COMMIT; SET TRANSACTION ISOLATION LEVEL REPEATABLE READ; RAISE NOTICE '%', current_setting('transaction_isolation'); COMMIT AND CHAIN; RAISE NOTICE '%', current_setting('transaction_isolation'); COMMIT; RAISE NOTICE '%', current_setting('transaction_isolation'); END $$;
CALL b7();
--> NOTICE: repeatable read
--> NOTICE: repeatable read
--> NOTICE: read committed
CREATE FUNCTION trg() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN COMMIT; RETURN NEW; END $$;
CREATE TRIGGER tr BEFORE INSERT ON t FOR EACH ROW EXECUTE FUNCTION trg();
INSERT INTO t VALUES (200, 'trigger');
--> ERROR 2D000: invalid transaction termination
CREATE PROCEDURE d1() LANGUAGE plpgsql AS $$ BEGIN INSERT INTO t VALUES (201, 'x'); END $$;
CALL d1();
--> ERROR 2D000: invalid transaction termination
DROP TRIGGER tr ON t;
CREATE PROCEDURE lk() LANGUAGE plpgsql AS $$ BEGIN PERFORM pg_advisory_xact_lock(5); COMMIT; RAISE NOTICE '%', (SELECT count(*) FROM pg_locks WHERE locktype = 'advisory'); END $$;
CALL lk();
--> NOTICE: 0
CREATE PROCEDURE rc(n int) LANGUAGE plpgsql AS $$ BEGIN IF n > 0 THEN INSERT INTO t VALUES (1000 + n, 'rc'); IF n = 2 THEN ROLLBACK; END IF; CALL rc(n - 1); END IF; END $$;
CALL rc(4);
SELECT id FROM t WHERE id > 1000 ORDER BY id;
--> 1001
CREATE PROCEDURE wh() LANGUAGE plpgsql AS $$ DECLARE i int := 0; BEGIN <<l>> LOOP i := i + 1; COMMIT; EXIT l WHEN i = 3; END LOOP; RETURN; END $$;
CALL wh();
CREATE PROCEDURE er() LANGUAGE plpgsql AS $$ BEGIN COMMIT; INSERT INTO t VALUES (1, 'dup'); EXCEPTION WHEN unique_violation THEN RAISE NOTICE 'dup'; END $$;
CALL er();
--> ERROR 2D000: cannot commit while a subtransaction is active
CREATE PROCEDURE plain(i int) LANGUAGE sql AS $$ INSERT INTO t VALUES (i, 'plain') $$;
DO $$ BEGIN CALL plain(302); COMMIT; CALL plain(302); END $$;
--> ERROR 23505: duplicate key value violates unique constraint "t_pkey"
SELECT count(*) FROM t WHERE id = 302;
--> 1
DO $$ DECLARE x int := 5; BEGIN CALL a5(x, 1); RAISE NOTICE '%', x; END $$;
--> NOTICE: 7
CREATE PROCEDURE p11() LANGUAGE sql AS $$ INSERT INTO t VALUES (40, 'sql'); COMMIT $$;
CALL p11();
--> ERROR 0A000: COMMIT is not allowed in an SQL function
CREATE PROCEDURE p17() LANGUAGE plpgsql AS $$ BEGIN COMMIT AND CHAIN; ROLLBACK AND CHAIN; COMMIT AND NO CHAIN; END $$;
CALL p17();
CREATE PROCEDURE p18() LANGUAGE plpgsql AS $$ BEGIN SAVEPOINT a; END $$;
CALL p18();
--> ERROR 0A000: unsupported transaction command in PL/pgSQL
CREATE PROCEDURE ro() LANGUAGE plpgsql AS $$ BEGIN COMMIT; SET TRANSACTION READ ONLY; BEGIN INSERT INTO t VALUES (400, 'x'); EXCEPTION WHEN read_only_sql_transaction THEN RAISE NOTICE 'read only'; END; COMMIT; INSERT INTO t VALUES (401, 'x'); END $$;
CALL ro();
--> NOTICE: read only
CREATE PROCEDURE sc() LANGUAGE plpgsql AS $$ BEGIN SET CONSTRAINTS ALL IMMEDIATE; INSERT INTO child VALUES (2, 999); END $$;
CALL sc();
--> ERROR 23503: insert or update on table "child" violates foreign key constraint "child_t_id_fkey"
CREATE PROCEDURE dy() LANGUAGE plpgsql AS $$ BEGIN EXECUTE 'COMMIT'; END $$;
CALL dy();
--> ERROR 0A000: EXECUTE of transaction commands is not implemented

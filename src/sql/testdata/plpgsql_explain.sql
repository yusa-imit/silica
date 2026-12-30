CREATE TABLE t (id int);
CREATE FUNCTION add(n int) RETURNS int LANGUAGE plpgsql AS $$ BEGIN INSERT INTO t VALUES (n); RETURN n; END $$;
CREATE FUNCTION two() RETURNS SETOF int LANGUAGE plpgsql AS $$ BEGIN RETURN NEXT 1; RETURN NEXT 2; END $$;
EXPLAIN (ANALYZE, COSTS off, TIMING off, SUMMARY off) SELECT add(1);
--> Result (actual rows=1 loops=1)
SELECT count(*) FROM t;
--> 1
EXPLAIN (COSTS off) SELECT add(1);
--> Result
SELECT count(*) FROM t;
--> 1
EXPLAIN (ANALYZE, COSTS off, TIMING off, SUMMARY off) SELECT * FROM two();
--> Function Scan on two (actual rows=2 loops=1)
DO $$ DECLARE r record; BEGIN FOR r IN EXECUTE 'EXPLAIN (COSTS off) SELECT * FROM t WHERE id = 1' LOOP RAISE NOTICE '%', r; END LOOP; END $$;
--> NOTICE: ("Seq Scan on t")
--> NOTICE: ("  Filter: (id = 1)")
DO $$ DECLARE x text; BEGIN FOR x IN EXPLAIN (COSTS off) SELECT * FROM t LOOP RAISE NOTICE '%', x; END LOOP; END $$;
--> NOTICE: Seq Scan on t
DO $$ DECLARE x text; BEGIN EXECUTE 'EXPLAIN (COSTS off) SELECT * FROM t WHERE id = 1' INTO x; RAISE NOTICE '%', x; END $$;
--> NOTICE: Seq Scan on t
DO $$ DECLARE x text; BEGIN EXPLAIN (COSTS off) SELECT * FROM t INTO x; RAISE NOTICE '%', x; END $$;
--> NOTICE: Seq Scan on t
DO $$ DECLARE x text; BEGIN EXECUTE 'SHOW work_mem' INTO x; RAISE NOTICE '%', x; SHOW work_mem INTO x; RAISE NOTICE '%', x; END $$;
--> NOTICE: 4MB
--> NOTICE: 4MB
DO $$ DECLARE x text; BEGIN FOR x IN EXECUTE 'SHOW work_mem' LOOP RAISE NOTICE '%', x; END LOOP; FOR x IN SHOW work_mem LOOP RAISE NOTICE '%', x; END LOOP; END $$;
--> NOTICE: 4MB
--> NOTICE: 4MB
CREATE FUNCTION e1(q text) RETURNS SETOF text LANGUAGE plpgsql AS $$ BEGIN RETURN QUERY EXECUTE 'EXPLAIN (COSTS off) ' || q; END $$;
SELECT * FROM e1('SELECT * FROM t WHERE id = 3');
--> Seq Scan on t
-->   Filter: (id = 3)
CREATE FUNCTION e2() RETURNS SETOF text LANGUAGE plpgsql AS $$ BEGIN RETURN QUERY EXPLAIN (COSTS off) SELECT * FROM t; END $$;
SELECT * FROM e2();
--> Seq Scan on t
CREATE FUNCTION e4(q text) RETURNS SETOF text LANGUAGE plpgsql AS $$ DECLARE ln text; BEGIN FOR ln IN EXECUTE format('EXPLAIN (ANALYZE, COSTS off, TIMING off, SUMMARY off) %s', q) LOOP RETURN NEXT ln; END LOOP; END $$;
SELECT * FROM e4('SELECT * FROM t WHERE id = 3');
--> Seq Scan on t (actual rows=0 loops=1)
-->   Filter: (id = 3)
-->   Rows Removed by Filter: 1
SELECT * FROM e4('INSERT INTO t VALUES (6)');
--> Insert on t (actual rows=0 loops=1)
-->   ->  Result (actual rows=1 loops=1)
SELECT count(*) FROM t;
--> 2
DO $$ DECLARE r record; BEGIN FOR r IN EXECUTE 'CREATE TABLE u (a int)' LOOP RAISE NOTICE '%', r; END LOOP; END $$;
--> ERROR 42P11: cannot open CREATE TABLE query as cursor
DO $$ DECLARE r record; BEGIN FOR r IN EXECUTE 'INSERT INTO t VALUES (1)' LOOP RAISE NOTICE '%', r; END LOOP; END $$;
--> ERROR 42P11: cannot open INSERT query as cursor
DO $$ DECLARE r record; BEGIN FOR r IN EXECUTE 'INSERT INTO t VALUES (1) RETURNING id' LOOP RAISE NOTICE '%', r; END LOOP; END $$;
--> NOTICE: (1)
DO $$ BEGIN EXPLAIN SELECT 1; END $$;
--> ERROR 42601: query has no destination for result data
DO $$ BEGIN SHOW work_mem; END $$;
--> ERROR 42601: query has no destination for result data
DO $$ BEGIN EXECUTE 'EXPLAIN SELECT 1'; EXECUTE 'SHOW work_mem'; END $$;
DO $$ DECLARE v int := 1; x text; BEGIN FOR x IN EXPLAIN (COSTS off, ANALYZE, TIMING off, SUMMARY off) SELECT * FROM t WHERE id = v LOOP RAISE NOTICE '%', x; END LOOP; END $$;
--> NOTICE: Seq Scan on t (actual rows=2 loops=1)
--> NOTICE:   Filter: (id = 1)
--> NOTICE:   Rows Removed by Filter: 1
DO $$ DECLARE x text; BEGIN FOR x IN EXPLAIN (COSTS off, ANALYZE, TIMING off, SUMMARY off) INSERT INTO t VALUES (77) LOOP RAISE NOTICE '%', x; END LOOP; RAISE NOTICE '%', (SELECT count(*) FROM t WHERE id = 77); END $$;
--> NOTICE: Insert on t (actual rows=0 loops=1)
--> NOTICE:   ->  Result (actual rows=1 loops=1)
--> NOTICE: 1
DO $$ DECLARE n int; x text; BEGIN EXPLAIN SELECT 1 INTO x; GET DIAGNOSTICS n = ROW_COUNT; RAISE NOTICE '% %', n, FOUND; END $$;
--> NOTICE: 1 f
EXPLAIN (COSTS off, ANALYZE, TIMING off, SUMMARY off) SELECT * FROM e1('SELECT 1');
--> Function Scan on e1 (actual rows=1 loops=1)
DO $$ DECLARE j json; BEGIN EXECUTE 'EXPLAIN (FORMAT json) SELECT 1' INTO j; RAISE NOTICE '%', j->0->'Plan'->>'Node Type'; END $$;
--> NOTICE: Result
DO $$ DECLARE r record; BEGIN FOR r IN EXPLAIN (COSTS off) SELECT 1 LOOP RAISE NOTICE '%', r."QUERY PLAN"; END LOOP; END $$;
--> NOTICE: Result

CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, email TEXT UNIQUE);
CREATE TABLE posts (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, title TEXT, n INTEGER);
CREATE INDEX posts_user ON posts (user_id, n);
CREATE INDEX users_lower ON users (lower(name));
INSERT INTO users SELECT g, 'u' || g, g % 50, 'u' || g || '@example.org' FROM generate_series(1, 5000) g;
INSERT INTO posts SELECT g, g % 5000 + 1, 't' || g, g % 7 FROM generate_series(1, 20000) g;
ANALYZE users;
ANALYZE posts;
EXPLAIN (COSTS off) SELECT * FROM users;
--> Seq Scan on users
EXPLAIN (COSTS off) SELECT * FROM users WHERE id = 3;
--> Index Scan using users_pkey on users
-->   Index Cond: (id = 3)
EXPLAIN (COSTS off) SELECT * FROM users u WHERE u.id = 3 AND u.age > 2;
--> Index Scan using users_pkey on users u
-->   Index Cond: (id = 3)
-->   Filter: (age > 2)
EXPLAIN (COSTS off) SELECT * FROM users WHERE id > 3 AND id <= 8;
--> Index Scan using users_pkey on users
-->   Index Cond: ((id > 3) AND (id <= 8))
EXPLAIN (COSTS off) SELECT * FROM users WHERE id IN (3, 5, 9);
--> Index Scan using users_pkey on users
-->   Index Cond: (id = ANY ('{3,5,9}'::integer[]))
EXPLAIN (COSTS off) SELECT * FROM users WHERE id = ANY (ARRAY[3, 5]);
--> Index Scan using users_pkey on users
-->   Index Cond: (id = ANY ('{3,5}'::integer[]))
EXPLAIN (COSTS off) SELECT * FROM users WHERE id BETWEEN 3 AND 9 AND name IS NOT NULL;
--> Index Scan using users_pkey on users
-->   Index Cond: ((id >= 3) AND (id <= 9))
-->   Filter: (name IS NOT NULL)
EXPLAIN (COSTS off) SELECT * FROM users WHERE age = 3 OR id = 5;
--> Seq Scan on users
-->   Filter: ((age = 3) OR (id = 5))
EXPLAIN (COSTS off) SELECT * FROM posts WHERE user_id = 5 AND n = 2;
--> Index Scan using posts_user on posts
-->   Index Cond: ((user_id = 5) AND (n = 2))
EXPLAIN (COSTS off) SELECT * FROM posts WHERE user_id = 5 AND n = 2 AND id > 7;
--> Index Scan using posts_user on posts
-->   Index Cond: ((user_id = 5) AND (n = 2))
-->   Filter: (id > 7)
EXPLAIN (COSTS off) SELECT count(name) FROM users;
--> Aggregate
-->   ->  Seq Scan on users
EXPLAIN (COSTS off) SELECT age, count(*) FROM users GROUP BY age;
--> HashAggregate
-->   Group Key: age
-->   ->  Seq Scan on users
EXPLAIN (COSTS off) SELECT age, count(*) FROM users GROUP BY age HAVING count(*) > 3 ORDER BY age;
--> Sort
-->   Sort Key: age
-->   ->  HashAggregate
-->         Group Key: age
-->         Filter: (count(*) > 3)
-->         ->  Seq Scan on users
EXPLAIN (COSTS off) SELECT age, count(*) FROM users GROUP BY age HAVING count(*) > 3 ORDER BY count(*) DESC, age LIMIT 5;
--> Limit
-->   ->  Sort
-->         Sort Key: (count(*)) DESC, age
-->         ->  HashAggregate
-->               Group Key: age
-->               Filter: (count(*) > 3)
-->               ->  Seq Scan on users
EXPLAIN (COSTS off) SELECT age + 1, sum(id) FROM users WHERE id > 4000 GROUP BY age + 1;
--> HashAggregate
-->   Group Key: (age + 1)
-->   ->  Index Scan using users_pkey on users
-->         Index Cond: (id > 4000)
EXPLAIN (COSTS off) SELECT * FROM users ORDER BY age, name DESC;
--> Sort
-->   Sort Key: age, name DESC
-->   ->  Seq Scan on users
EXPLAIN (COSTS off) SELECT * FROM users ORDER BY age NULLS FIRST, name DESC NULLS LAST;
--> Sort
-->   Sort Key: age NULLS FIRST, name DESC NULLS LAST
-->   ->  Seq Scan on users
EXPLAIN (COSTS off) SELECT * FROM users ORDER BY id LIMIT 5;
--> Limit
-->   ->  Index Scan using users_pkey on users
EXPLAIN (COSTS off) SELECT * FROM users ORDER BY id DESC LIMIT 5 OFFSET 2;
--> Limit
-->   ->  Index Scan Backward using users_pkey on users
EXPLAIN (COSTS off) SELECT * FROM users WHERE id > 100 ORDER BY id LIMIT 5;
--> Limit
-->   ->  Index Scan using users_pkey on users
-->         Index Cond: (id > 100)
EXPLAIN (COSTS off) SELECT * FROM users ORDER BY id, age LIMIT 5;
--> Limit
-->   ->  Incremental Sort
-->         Sort Key: id, age
-->         Presorted Key: id
-->         ->  Index Scan using users_pkey on users
EXPLAIN (COSTS off) SELECT DISTINCT age FROM users;
--> HashAggregate
-->   Group Key: age
-->   ->  Seq Scan on users
EXPLAIN (COSTS off) SELECT DISTINCT age, id % 2 FROM users;
--> HashAggregate
-->   Group Key: age, (id % 2)
-->   ->  Seq Scan on users
EXPLAIN (COSTS off) SELECT * FROM posts p JOIN users u ON p.user_id = u.id WHERE p.id = 7;
--> Nested Loop
-->   ->  Index Scan using posts_pkey on posts p
-->         Index Cond: (id = 7)
-->   ->  Index Scan using users_pkey on users u
-->         Index Cond: (id = p.user_id)
EXPLAIN (COSTS off) SELECT * FROM posts p LEFT JOIN users u ON p.user_id = u.id WHERE p.id = 7;
--> Nested Loop Left Join
-->   ->  Index Scan using posts_pkey on posts p
-->         Index Cond: (id = 7)
-->   ->  Index Scan using users_pkey on users u
-->         Index Cond: (id = p.user_id)
EXPLAIN (COSTS off) SELECT * FROM posts p, users u WHERE p.id = 7 AND u.id = 9;
--> Nested Loop
-->   ->  Index Scan using posts_pkey on posts p
-->         Index Cond: (id = 7)
-->   ->  Index Scan using users_pkey on users u
-->         Index Cond: (id = 9)
EXPLAIN (COSTS off) SELECT 1;
--> Result
EXPLAIN (COSTS off) SELECT now(), 1 + 2;
--> Result
EXPLAIN (COSTS off) VALUES (1), (2);
--> Values Scan on "*VALUES*"
EXPLAIN (COSTS off) SELECT * FROM (VALUES (1), (2)) v(x);
--> Values Scan on "*VALUES*"
EXPLAIN (COSTS off) SELECT * FROM generate_series(1, 3);
--> Function Scan on generate_series
EXPLAIN (COSTS off) SELECT * FROM generate_series(1, 3) g WHERE g > 1;
--> Function Scan on generate_series g
-->   Filter: (g > 1)
EXPLAIN (COSTS off) SELECT generate_series(1, 3);
--> ProjectSet
-->   ->  Result
EXPLAIN (COSTS off) SELECT name FROM users UNION SELECT title FROM posts;
--> HashAggregate
-->   Group Key: users.name
-->   ->  Append
-->         ->  Seq Scan on users
-->         ->  Seq Scan on posts
EXPLAIN (COSTS off) SELECT name, row_number() OVER (ORDER BY id) FROM users WHERE id < 10;
--> WindowAgg
-->   ->  Index Scan using users_pkey on users
-->         Index Cond: (id < 10)
EXPLAIN (COSTS off) SELECT name, (SELECT title FROM posts p WHERE p.id = u.age) FROM users u WHERE u.id = 5;
--> Index Scan using users_pkey on users u
-->   Index Cond: (id = 5)
-->   SubPlan 1
-->     ->  Index Scan using posts_pkey on posts p
-->           Index Cond: (id = u.age)
EXPLAIN (COSTS off) INSERT INTO users (id) VALUES (100000);
--> Insert on users
-->   ->  Result
EXPLAIN (COSTS off) INSERT INTO users (id) VALUES (100000), (100001);
--> Insert on users
-->   ->  Values Scan on "*VALUES*"
EXPLAIN (COSTS off) INSERT INTO users (id, name) SELECT id + 100000, title FROM posts;
--> Insert on users
-->   ->  Seq Scan on posts
EXPLAIN (COSTS off) INSERT INTO users (id) VALUES (1) ON CONFLICT (id) DO NOTHING;
--> Insert on users
-->   Conflict Resolution: NOTHING
-->   Conflict Arbiter Indexes: users_pkey
-->   ->  Result
EXPLAIN (COSTS off) INSERT INTO users (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET age = 5 WHERE users.age < 3;
--> Insert on users
-->   Conflict Resolution: UPDATE
-->   Conflict Arbiter Indexes: users_pkey
-->   Conflict Filter: (users.age < 3)
-->   ->  Result
EXPLAIN (COSTS off) UPDATE users SET age = 5 WHERE id = 3;
--> Update on users
-->   ->  Index Scan using users_pkey on users
-->         Index Cond: (id = 3)
EXPLAIN (COSTS off) DELETE FROM users WHERE age = 7 RETURNING *;
--> Delete on users
-->   ->  Seq Scan on users
-->         Filter: (age = 7)
EXPLAIN (COSTS off) WITH w AS MATERIALIZED (SELECT * FROM users WHERE id < 5) SELECT * FROM w WHERE age = 3;
--> CTE Scan on w
-->   Filter: (age = 3)
-->   CTE w
-->     ->  Index Scan using users_pkey on users
-->           Index Cond: (id < 5)
EXPLAIN (COSTS off) WITH d AS (DELETE FROM users WHERE id = 5 RETURNING *) SELECT * FROM d;
--> CTE Scan on d
-->   CTE d
-->     ->  Delete on users
-->           ->  Index Scan using users_pkey on users
-->                 Index Cond: (id = 5)
EXPLAIN (COSTS off) SELECT * FROM users WHERE ctid = '(0,1)';
--> Tid Scan on users
-->   TID Cond: (ctid = '(0,1)'::tid)
EXPLAIN (COSTS off) SELECT * FROM users TABLESAMPLE SYSTEM (10);
--> Sample Scan on users
-->   Sampling: system ('10'::real)
EXPLAIN (COSTS off) SELECT * FROM users WHERE id = 5 FOR UPDATE;
--> LockRows
-->   ->  Index Scan using users_pkey on users
-->         Index Cond: (id = 5)
EXPLAIN (COSTS off) SELECT * FROM users WHERE CASE WHEN age > 3 THEN id = 5 ELSE false END;
--> Seq Scan on users
-->   Filter: CASE WHEN (age > 3) THEN (id = 5) ELSE false END
EXPLAIN (COSTS off) SELECT * FROM users WHERE coalesce(age, 0) > 5 AND length(name) = 3;
--> Seq Scan on users
-->   Filter: ((COALESCE(age, 0) > 5) AND (length(name) = 3))
EXPLAIN (COSTS off) SELECT * FROM users WHERE age > 5 AND age < 7 AND (id > 7000 OR age IS NULL);
--> Seq Scan on users
-->   Filter: ((age > 5) AND (age < 7) AND ((id > 7000) OR (age IS NULL)))
EXPLAIN (COSTS off, ANALYZE, TIMING off, SUMMARY off) SELECT * FROM users WHERE id < 5 AND age <> 3;
--> Index Scan using users_pkey on users (actual rows=3 loops=1)
-->   Index Cond: (id < 5)
-->   Filter: (age <> 3)
-->   Rows Removed by Filter: 1
EXPLAIN (COSTS off, ANALYZE, TIMING off, SUMMARY off) DELETE FROM users WHERE id = 4999;
--> Delete on users (actual rows=0 loops=1)
-->   ->  Index Scan using users_pkey on users (actual rows=1 loops=1)
-->         Index Cond: (id = 4999)
EXPLAIN (COSTS off, ANALYZE, TIMING off, SUMMARY off) SELECT * FROM posts p LEFT JOIN users u ON p.user_id = u.id WHERE p.id = 7;
--> Nested Loop Left Join (actual rows=1 loops=1)
-->   ->  Index Scan using posts_pkey on posts p (actual rows=1 loops=1)
-->         Index Cond: (id = 7)
-->   ->  Index Scan using users_pkey on users u (actual rows=1 loops=1)
-->         Index Cond: (id = p.user_id)
EXPLAIN (COSTS off, ANALYZE, TIMING off, SUMMARY off) SELECT name, (SELECT title FROM posts p WHERE p.id = u.id + 2) FROM users u WHERE u.id < 5;
--> Index Scan using users_pkey on users u (actual rows=4 loops=1)
-->   Index Cond: (id < 5)
-->   SubPlan 1
-->     ->  Index Scan using posts_pkey on posts p (actual rows=1 loops=4)
-->           Index Cond: (id = (u.id + 2))
EXPLAIN (COSTS off, ANALYZE, TIMING off, SUMMARY off) INSERT INTO users (id) VALUES (1), (100000) ON CONFLICT (id) DO NOTHING;
--> Insert on users (actual rows=0 loops=1)
-->   Conflict Resolution: NOTHING
-->   Conflict Arbiter Indexes: users_pkey
-->   Tuples Inserted: 1
-->   Conflicting Tuples: 1
-->   ->  Values Scan on "*VALUES*" (actual rows=2 loops=1)
EXPLAIN (COSTS off, ANALYZE, TIMING off, SUMMARY off) SELECT * FROM users ORDER BY id LIMIT 5;
--> Limit (actual rows=5 loops=1)
-->   ->  Index Scan using users_pkey on users (actual rows=5 loops=1)
EXPLAIN (COSTS off, FORMAT json) SELECT * FROM users WHERE id = 3 AND age > 5;
--> [
-->   {
-->     "Plan": {
-->       "Node Type": "Index Scan",
-->       "Parallel Aware": false,
-->       "Async Capable": false,
-->       "Scan Direction": "Forward",
-->       "Index Name": "users_pkey",
-->       "Relation Name": "users",
-->       "Alias": "users",
-->       "Index Cond": "(id = 3)",
-->       "Filter": "(age > 5)"
-->     }
-->   }
--> ]
EXPLAIN (COSTS off, FORMAT yaml) SELECT * FROM users WHERE id = 3 AND age > 5;
--> - Plan: 
-->     Node Type: "Index Scan"
-->     Parallel Aware: false
-->     Async Capable: false
-->     Scan Direction: "Forward"
-->     Index Name: "users_pkey"
-->     Relation Name: "users"
-->     Alias: "users"
-->     Index Cond: "(id = 3)"
-->     Filter: "(age > 5)"
EXPLAIN (COSTS off, FORMAT xml) SELECT * FROM users WHERE id = 3 AND age > 5;
--> <explain xmlns="http://www.postgresql.org/2009/explain">
-->   <Query>
-->     <Plan>
-->       <Node-Type>Index Scan</Node-Type>
-->       <Parallel-Aware>false</Parallel-Aware>
-->       <Async-Capable>false</Async-Capable>
-->       <Scan-Direction>Forward</Scan-Direction>
-->       <Index-Name>users_pkey</Index-Name>
-->       <Relation-Name>users</Relation-Name>
-->       <Alias>users</Alias>
-->       <Index-Cond>(id = 3)</Index-Cond>
-->       <Filter>(age &gt; 5)</Filter>
-->     </Plan>
-->   </Query>
--> </explain>
EXPLAIN (COSTS off, FORMAT json) INSERT INTO users (id) VALUES (1) ON CONFLICT (id) DO NOTHING;
--> [
-->   {
-->     "Plan": {
-->       "Node Type": "ModifyTable",
-->       "Operation": "Insert",
-->       "Parallel Aware": false,
-->       "Async Capable": false,
-->       "Relation Name": "users",
-->       "Alias": "users",
-->       "Conflict Resolution": "NOTHING",
-->       "Conflict Arbiter Indexes": ["users_pkey"],
-->       "Plans": [
-->         {
-->           "Node Type": "Result",
-->           "Parent Relationship": "Outer",
-->           "Parallel Aware": false,
-->           "Async Capable": false
-->         }
-->       ]
-->     }
-->   }
--> ]
EXPLAIN (COSTS off) SELECT id AS i, age FROM users ORDER BY age + 1, i;
--> Sort
-->   Sort Key: ((age + 1)), id
-->   ->  Seq Scan on users
EXPLAIN (COSTS off, VERBOSE) SELECT * FROM generate_series(1, 5) g WHERE g > 2;
--> Function Scan on pg_catalog.generate_series g
-->   Output: g
-->   Function Call: generate_series(1, 5)
-->   Filter: (g.g > 2)
EXPLAIN (COSTS off) SELECT * FROM users TABLESAMPLE BERNOULLI (12.5) REPEATABLE (3);
--> Sample Scan on users
-->   Sampling: bernoulli ('12.5'::real) REPEATABLE ('3'::double precision)
EXPLAIN (COSTS off) SELECT sum(id) FILTER (WHERE age > 3), min(age) FROM users HAVING sum(id) > 7;
--> Aggregate
-->   Filter: (sum(id) > 7)
-->   ->  Seq Scan on users
EXPLAIN (COSTS off) SELECT age, name, count(*) FROM users GROUP BY GROUPING SETS ((age), (name), ());
--> MixedAggregate
-->   Hash Key: age
-->   Hash Key: name
-->   Group Key: ()
-->   ->  Seq Scan on users
EXPLAIN (COSTS off) INSERT INTO posts SELECT id, id, email, 5 FROM users WHERE id = 5 RETURNING id;
--> Insert on posts
-->   ->  Index Scan using users_pkey on users
-->         Index Cond: (id = 5)
EXPLAIN (COSTS off) UPDATE users SET name = (SELECT max(title) FROM posts) WHERE id = 5;
--> Update on users
-->   InitPlan 1 (returns $0)
-->     ->  Aggregate
-->           ->  Seq Scan on posts
-->   ->  Index Scan using users_pkey on users
-->         Index Cond: (id = 5)
EXPLAIN (COSTS off) INSERT INTO users (id, email) VALUES (1, 'x') ON CONFLICT ON CONSTRAINT users_email_key DO UPDATE SET age = excluded.age WHERE excluded.age > users.age;
--> Insert on users
-->   Conflict Resolution: UPDATE
-->   Conflict Arbiter Indexes: users_email_key
-->   Conflict Filter: (excluded.age > users.age)
-->   ->  Result
EXPLAIN (COSTS off) INSERT INTO users (id) VALUES (1) ON CONFLICT DO NOTHING;
--> Insert on users
-->   Conflict Resolution: NOTHING
-->   ->  Result
EXPLAIN (nix) SELECT 1;
--> ERROR 42601: unrecognized EXPLAIN option "nix"
EXPLAIN (FORMAT nix) SELECT 1;
--> ERROR 22023: unrecognized value for EXPLAIN option "format": "nix"
EXPLAIN (TIMING) SELECT 1;
--> ERROR 22023: EXPLAIN option TIMING requires ANALYZE
EXPLAIN (WAL) SELECT 1;
--> ERROR 22023: EXPLAIN option WAL requires ANALYZE
EXPLAIN (COSTS off) CREATE TABLE copied AS SELECT * FROM users WHERE id = 5;
--> Index Scan using users_pkey on users
-->   Index Cond: (id = 5)
EXPLAIN (COSTS off) SELECT * FROM users WHERE id = 5 AND age > (SELECT 2);
--> Index Scan using users_pkey on users
-->   Index Cond: (id = 5)
-->   Filter: (age > $0)
-->   InitPlan 1 (returns $0)
-->     ->  Result
EXPLAIN (COSTS off) SELECT name, (SELECT title FROM posts p WHERE p.id = u.age), (SELECT 1) FROM users u WHERE u.id = 5;
--> Index Scan using users_pkey on users u
-->   Index Cond: (id = 5)
-->   InitPlan 2 (returns $1)
-->     ->  Result
-->   SubPlan 1
-->     ->  Index Scan using posts_pkey on posts p
-->           Index Cond: (id = u.age)
EXPLAIN (COSTS off) SELECT id FROM users WHERE id = 5 ORDER BY upper(name), length(name) DESC;
--> Sort
-->   Sort Key: (upper(name)), (length(name)) DESC
-->   ->  Index Scan using users_pkey on users
-->         Index Cond: (id = 5)
EXPLAIN (COSTS off) SELECT DISTINCT upper(name), age + 1 FROM users;
--> HashAggregate
-->   Group Key: upper(name), (age + 1)
-->   ->  Seq Scan on users
EXPLAIN (COSTS off) SELECT * FROM users WHERE id = 5 AND nullif(age, 3) IS NULL AND greatest(age, 2) > least(id, 5);
--> Index Scan using users_pkey on users
-->   Index Cond: (id = 5)
-->   Filter: ((NULLIF(age, 3) IS NULL) AND (GREATEST(age, 2) > LEAST(id, 5)))
EXPLAIN SELECT nix FROM users;
--> ERROR 42703: column "nix" does not exist
EXPLAIN SELECT * FROM nix;
--> ERROR 42P01: relation "nix" does not exist
SELECT count(*) FROM users;
--> 5000
-- VERBOSE and an index that finds places.
create table tagged (id int, tags int[]);
create index tagged_tags on tagged using gin (tags);
set enable_seqscan = off;
explain (costs off, verbose) select id from tagged where tags @> '{1}'::int[];
--> Bitmap Heap Scan on public.tagged
-->   Output: id
-->   Recheck Cond: (tagged.tags @> '{1}'::integer[])
-->   ->  Bitmap Index Scan on tagged_tags
-->         Index Cond: (tagged.tags @> '{1}'::integer[])
explain (costs off, verbose) select id from tagged where tags @> '{1}'::int[] and id > 3;
--> Bitmap Heap Scan on public.tagged
-->   Output: id
-->   Recheck Cond: (tagged.tags @> '{1}'::integer[])
-->   Filter: (tagged.id > 3)
-->   ->  Bitmap Index Scan on tagged_tags
-->         Index Cond: (tagged.tags @> '{1}'::integer[])
reset enable_seqscan;

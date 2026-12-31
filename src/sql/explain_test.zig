//! Plans that EXPLAIN shows and that PostgreSQL would make in another way, or that depend on what
//! Silica does itself. `testdata/explain.sql` has those that are the same.

const std = @import("std");
const allocator = std.testing.allocator;

const Session = @import("answer_test.zig").Session;

const Case = struct { []const u8, []const u8 };

fn openSession() !Session {
    return .init(&.{
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, tags TEXT[])",
        "CREATE TABLE posts (id INTEGER PRIMARY KEY, user_id INTEGER, title TEXT, n INTEGER)",
        "CREATE INDEX posts_user ON posts (user_id, n)",
        "CREATE INDEX posts_title ON posts (title) WHERE n > 3",
        "CREATE INDEX users_age ON users (age) INCLUDE (name)",
        "CREATE INDEX users_lower ON users (lower(name))",
        "CREATE INDEX users_tags ON users USING gin (tags)",
        "INSERT INTO users SELECT g, 'u' || g, g % 50, ARRAY['a' || g % 30, 'b'] FROM " ++
            "generate_series(1, 300) g",
        "INSERT INTO posts SELECT g, g % 300 + 1, 't' || g, g % 7 FROM generate_series(1, 900) g",
    });
}

/// `options` are those behind EXPLAIN.
fn expectPlans(options: []const u8, cases: []const Case) !void {
    var session = try openSession();
    defer session.deinit();
    try expectPlansOf(&session, options, cases);
}

fn expectPlansOf(session: *Session, options: []const u8, cases: []const Case) !void {
    for (cases) |case| {
        const parts = [_][]const u8{ "EXPLAIN ", options, " ", case[0] };
        const sql = try std.mem.concat(allocator, u8, &parts);
        defer allocator.free(sql);
        errdefer std.debug.print("{s}\n", .{case[0]});
        const plan = (try session.linesOf(sql)).?;
        defer allocator.free(plan);
        try std.testing.expectEqualStrings(case[1], plan);
    }
}

test "EXPLAIN of the ways to find rows" {
    try expectPlans("(COSTS off)", &.{
        .{
            "SELECT * FROM users WHERE age = 3 AND id > 5",
            \\Index Scan using users_age on users
            \\  Index Cond: (age = 3)
            \\  Filter: (id > 5)
            ,
        },
        .{
            "SELECT name FROM users WHERE age BETWEEN 3 AND 5",
            \\Index Only Scan using users_age on users
            \\  Index Cond: ((age >= 3) AND (age <= 5))
            ,
        },
        .{
            "SELECT age FROM users",
            \\Seq Scan on users
            ,
        },
        .{
            "SELECT * FROM users WHERE lower(name) = 'u5' AND age > 2",
            \\Index Scan using users_lower on users
            \\  Index Cond: (lower(name) = 'u5')
            \\  Filter: (age > 2)
            ,
        },
        .{
            "SELECT * FROM posts WHERE title = 't9' AND n > 3",
            \\Index Scan using posts_title on posts
            \\  Index Cond: (title = 't9')
            \\  Filter: (n > 3)
            ,
        },
        .{
            "SELECT * FROM posts WHERE user_id = 5 OR id = 7",
            \\Bitmap Heap Scan on posts
            \\  Recheck Cond: ((user_id = 5) OR (id = 7))
            \\  ->  BitmapOr
            \\        ->  Bitmap Index Scan on posts_user
            \\              Index Cond: (user_id = 5)
            \\        ->  Bitmap Index Scan on posts_pkey
            \\              Index Cond: (id = 7)
            ,
        },
        .{
            "SELECT * FROM posts WHERE user_id = 5 AND id = 7",
            \\Index Scan using posts_pkey on posts
            \\  Index Cond: (id = 7)
            \\  Filter: (user_id = 5)
            ,
        },
        .{
            "SELECT * FROM users WHERE tags @> ARRAY['a3'] AND age < 30",
            \\Bitmap Heap Scan on users
            \\  Recheck Cond: (tags @> ARRAY['a3'])
            \\  Filter: (age < 30)
            \\  ->  Bitmap Index Scan on users_tags
            \\        Index Cond: (tags @> ARRAY['a3'])
            ,
        },
        .{
            "SELECT * FROM users ORDER BY id DESC LIMIT 2",
            \\Limit
            \\  ->  Index Scan Backward using users_pkey on users
            ,
        },
        .{
            "SELECT * FROM posts ORDER BY user_id, title LIMIT 2",
            \\Limit
            \\  ->  Incremental Sort
            \\        Sort Key: user_id, title
            \\        Presorted Key: user_id
            \\        ->  Index Scan using posts_user on posts
            ,
        },
        .{
            "SELECT * FROM users WHERE ctid IN ('(0,1)', '(0,2)')",
            \\Tid Scan on users
            \\  TID Cond: (ctid = ANY (ARRAY['(0,1)'::tid, '(0,2)'::tid]))
            ,
        },
        .{
            "SELECT relname FROM pg_class WHERE relkind = 'r'",
            \\Seq Scan on pg_class
            \\  Filter: (relkind = 'r'::"char")
            ,
        },
    });
}

test "EXPLAIN of joins" {
    try expectPlans("(COSTS off)", &.{
        .{
            "SELECT * FROM users u JOIN posts p ON p.user_id = u.id AND p.n < u.age WHERE " ++
                "u.age > 3",
            \\Hash Join
            \\  Hash Cond: (p.user_id = u.id)
            \\  Join Filter: (p.n < u.age)
            \\  ->  Seq Scan on users u
            \\        Filter: (age > 3)
            \\  ->  Seq Scan on posts p
            ,
        },
        .{
            "SELECT * FROM users u LEFT JOIN posts p ON p.user_id = u.id AND p.n = 3 WHERE " ++
                "u.id < 5",
            \\Nested Loop Left Join
            \\  ->  Index Scan using users_pkey on users u
            \\        Index Cond: (id < 5)
            \\  ->  Index Scan using posts_user on posts p
            \\        Index Cond: ((n = 3) AND (user_id = u.id))
            ,
        },
        .{
            "SELECT * FROM users a FULL JOIN users b ON a.id = b.age",
            \\Hash Full Join
            \\  Hash Cond: (a.id = b.age)
            \\  ->  Seq Scan on users a
            \\  ->  Seq Scan on users b
            ,
        },
        .{
            "SELECT * FROM users a, posts b, users c WHERE a.id = b.user_id AND b.n = c.id AND " ++
                "a.id = 7",
            \\Nested Loop
            \\  ->  Nested Loop
            \\        ->  Index Scan using users_pkey on users a
            \\              Index Cond: (id = 7)
            \\        ->  Index Scan using posts_user on posts b
            \\              Index Cond: (user_id = a.id)
            \\  ->  Index Scan using users_pkey on users c
            \\        Index Cond: (id = b.n)
            ,
        },
        .{
            "SELECT * FROM users u, LATERAL (SELECT * FROM posts p WHERE p.user_id = u.id " ++
                "LIMIT 1) q",
            \\Nested Loop
            \\  ->  Seq Scan on users u
            \\  ->  Subquery Scan on q
            \\        ->  Limit
            \\              ->  Index Scan using posts_user on posts p
            \\                    Index Cond: (user_id = u.id)
            ,
        },
        .{
            "SELECT * FROM (VALUES (1), (2)) x (a) JOIN users u ON u.id = x.a",
            \\Nested Loop
            \\  ->  Values Scan on "*VALUES*"
            \\  ->  Index Scan using users_pkey on users u
            \\        Index Cond: (id = x.a)
            ,
        },
        .{
            "SELECT * FROM users u JOIN users v ON lower(u.name) = lower(v.name)",
            \\Hash Join
            \\  Hash Cond: (lower(u.name) = lower(v.name))
            \\  ->  Seq Scan on users u
            \\  ->  Seq Scan on users v
            ,
        },
    });
}

test "EXPLAIN of queries inside queries" {
    try expectPlans("(COSTS off)", &.{
        .{
            "SELECT * FROM users WHERE id = (SELECT max(id) FROM posts)",
            \\Index Scan using users_pkey on users
            \\  Index Cond: (id = $0)
            \\  InitPlan 1 (returns $0)
            \\    ->  Aggregate
            \\          ->  Limit
            \\                ->  Index Only Scan Backward using posts_pkey on posts
            ,
        },
        .{
            "SELECT * FROM users WHERE id IN (SELECT user_id FROM posts WHERE n = 3)",
            \\Index Scan using users_pkey on users
            \\  Index Cond: (id = ANY (SubPlan 1))
            \\  SubPlan 1
            \\    ->  Index Only Scan using posts_user on posts
            \\          Filter: (n = 3)
            ,
        },
        .{
            "SELECT * FROM users u WHERE NOT EXISTS (SELECT 1 FROM posts p WHERE p.user_id = u.id)",
            \\Seq Scan on users u
            \\  Filter: (NOT (SubPlan 1))
            \\  SubPlan 1
            \\    ->  Index Only Scan using posts_user on posts p
            \\          Index Cond: (user_id = u.id)
            ,
        },
        .{
            "SELECT id, (SELECT count(*) FROM posts p WHERE p.user_id = u.id) AS c FROM users " ++
                "u ORDER BY c",
            \\Sort
            \\  Sort Key: ((SubPlan 1))
            \\  ->  Seq Scan on users u
            \\  SubPlan 1
            \\    ->  Aggregate
            \\          ->  Index Only Scan using posts_user on posts p
            \\                Index Cond: (user_id = u.id)
            ,
        },
        .{
            "SELECT * FROM (SELECT age, sum(id) AS s FROM users GROUP BY age) q WHERE s > 100",
            \\Subquery Scan on q
            \\  Filter: (q.s > 100)
            \\  ->  HashAggregate
            \\        Group Key: users.age
            \\        ->  Seq Scan on users
            ,
        },
        .{
            "WITH w AS (SELECT * FROM users WHERE id < 9) SELECT * FROM w a JOIN w b ON a.id = " ++
                "b.age",
            \\Hash Join
            \\  Hash Cond: (a.id = b.age)
            \\  CTE w
            \\    ->  Index Scan using users_pkey on users
            \\          Index Cond: (id < 9)
            \\  ->  CTE Scan on w a
            \\  ->  CTE Scan on w b
            ,
        },
        .{
            "SELECT * FROM users a JOIN users b ON a.id = b.id WHERE (SELECT count(*) FROM " ++
                "posts p WHERE p.user_id = a.id AND p.n = b.age) > 0",
            \\Hash Join
            \\  Hash Cond: (a.id = b.id)
            \\  Filter: ((SubPlan 1) > 0)
            \\  ->  Seq Scan on users a
            \\  ->  Seq Scan on users b
            \\  SubPlan 1
            \\    ->  Aggregate
            \\          ->  Index Only Scan using posts_user on posts p
            \\                Index Cond: ((user_id = a.id) AND (n = b.age))
            ,
        },
        .{
            "WITH w AS MATERIALIZED (SELECT (SELECT 5) AS a) SELECT * FROM w WHERE a < (SELECT 3)",
            \\CTE Scan on w
            \\  Filter: (a < $1)
            \\  CTE w
            \\    ->  Result
            \\          InitPlan 1 (returns $0)
            \\            ->  Result
            \\  InitPlan 2 (returns $1)
            \\    ->  Result
            ,
        },
        .{
            "WITH RECURSIVE r AS (SELECT 1 AS n UNION SELECT n + 1 FROM r WHERE n < (SELECT " ++
                "5)) SELECT * FROM r",
            \\CTE Scan on r
            \\  CTE r
            \\    ->  Recursive Union
            \\          ->  Result
            \\          ->  WorkTable Scan on r
            \\                Filter: (n < $0)
            \\                InitPlan 1 (returns $0)
            \\                  ->  Result
            ,
        },
        .{
            "SELECT id FROM users EXCEPT ALL SELECT user_id FROM posts",
            \\HashSetOp Except All
            \\  ->  Seq Scan on users
            \\  ->  Seq Scan on posts
            ,
        },
        .{
            "SELECT DISTINCT ON (age) * FROM users ORDER BY age, id",
            \\Unique
            \\  ->  Sort
            \\        Sort Key: age, id
            \\        ->  Seq Scan on users
            ,
        },
        .{
            "SELECT age, rank() OVER (ORDER BY sum(id)) FROM users GROUP BY age",
            \\WindowAgg
            \\  ->  HashAggregate
            \\        Group Key: age
            \\        ->  Seq Scan on users
            ,
        },
    });
}

test "EXPLAIN of queries that take their rows from the row beside them" {
    try expectPlans("(COSTS off)", &.{
        .{
            "SELECT * FROM users u CROSS JOIN LATERAL (WITH RECURSIVE x(a) AS (SELECT u.age " ++
                "UNION SELECT a + 1 FROM x WHERE a < 5) SELECT * FROM x) q WHERE u.id < 9",
            \\Nested Loop
            \\  ->  Index Scan using users_pkey on users u
            \\        Index Cond: (id < 9)
            \\  ->  Subquery Scan on q
            \\        ->  CTE Scan on x
            \\              CTE x
            \\                ->  Recursive Union
            \\                      ->  Result
            \\                      ->  WorkTable Scan on x
            \\                            Filter: (a < 5)
            ,
        },
        .{
            "DELETE FROM users WHERE EXISTS (SELECT 1 FROM posts p, LATERAL (SELECT p.n " ++
                "FROM users LIMIT 2) q WHERE users.name IS NULL)",
            \\Delete on users
            \\  InitPlan 1 (returns $0)
            \\    ->  Nested Loop
            \\          Filter: (users.name IS NULL)
            \\          ->  Index Only Scan using posts_user on posts p
            \\          ->  Subquery Scan on q
            \\                ->  Limit
            \\                      ->  Seq Scan on users
            \\  ->  Seq Scan on users
            \\        Filter: $0
            ,
        },
    });
}

test "EXPLAIN of changes" {
    try expectPlans("(COSTS off)", &.{
        .{
            "UPDATE users SET name = 'x' FROM posts p WHERE p.user_id = users.id AND p.id = 6",
            \\Update on users
            \\  ->  Nested Loop
            \\        ->  Index Scan using posts_pkey on posts p
            \\              Index Cond: (id = 6)
            \\        ->  Index Scan using users_pkey on users
            \\              Index Cond: (id = p.user_id)
            ,
        },
        .{
            "DELETE FROM posts p USING users u WHERE p.user_id = u.id AND u.id = 6",
            \\Delete on posts p
            \\  ->  Nested Loop
            \\        ->  Index Scan using users_pkey on users u
            \\              Index Cond: (id = 6)
            \\        ->  Index Scan using posts_user on posts p
            \\              Index Cond: (user_id = u.id)
            ,
        },
        .{
            "UPDATE users SET age = v.age FROM (VALUES (1, 20), (2, 30)) v (id, age) WHERE " ++
                "users.id = v.id",
            \\Update on users
            \\  ->  Nested Loop
            \\        ->  Values Scan on "*VALUES*"
            \\        ->  Index Scan using users_pkey on users
            \\              Index Cond: (id = v.id)
            ,
        },
        .{
            "MERGE INTO users u USING posts p ON u.id = p.id WHEN MATCHED THEN DELETE WHEN NOT " ++
                "MATCHED THEN INSERT VALUES (p.id)",
            \\Merge on users u
            \\  ->  Nested Loop Left Join
            \\        ->  Seq Scan on posts p
            \\        ->  Index Scan using users_pkey on users u
            \\              Index Cond: (id = p.id)
            ,
        },
        .{
            "WITH d AS (DELETE FROM posts WHERE id < 40 RETURNING *) INSERT INTO users SELECT " ++
                "id + 5000, title FROM d",
            \\Insert on users
            \\  CTE d
            \\    ->  Delete on posts
            \\          ->  Index Scan using posts_pkey on posts
            \\                Index Cond: (id < 40)
            \\  ->  CTE Scan on d
            ,
        },
        .{
            "UPDATE users SET age = (SELECT max(n) FROM posts p WHERE p.user_id = users.id) " ++
                "WHERE id = 5",
            \\Update on users
            \\  ->  Index Scan using users_pkey on users
            \\        Index Cond: (id = 5)
            \\        SubPlan 1
            \\          ->  Aggregate
            \\                ->  Limit
            \\                      ->  Index Only Scan Backward using posts_user on posts p
            \\                            Index Cond: (user_id = users.id)
            ,
        },
    });
}

test "what EXPLAIN ANALYZE counts" {
    try expectPlans("(ANALYZE, COSTS off, TIMING off, SUMMARY off)", &.{
        .{
            "SELECT * FROM users u JOIN posts p ON p.user_id = u.id WHERE u.id < 4 AND p.n = 3",
            \\Nested Loop (actual rows=0 loops=1)
            \\  ->  Index Scan using users_pkey on users u (actual rows=3 loops=1)
            \\        Index Cond: (id < 4)
            \\  ->  Index Scan using posts_user on posts p (actual rows=0 loops=1)
            \\        Index Cond: ((n = 3) AND (user_id = u.id))
            ,
        },
        .{
            "SELECT * FROM users WHERE age > 25 ORDER BY name LIMIT 3",
            \\Limit (actual rows=3 loops=1)
            \\  ->  Sort (actual rows=3 loops=1)
            \\        Sort Key: name
            \\        ->  Seq Scan on users (actual rows=144 loops=1)
            \\              Filter: (age > 25)
            \\              Rows Removed by Filter: 156
            ,
        },
        .{
            "SELECT * FROM users WHERE age = 77 AND id > (SELECT 1)",
            \\Index Scan using users_age on users (actual rows=0 loops=1)
            \\  Index Cond: (age = 77)
            \\  Filter: (id > $0)
            \\  InitPlan 1 (returns $0)
            \\    ->  Result (actual rows=1 loops=1)
            ,
        },
        .{
            "SELECT * FROM (SELECT 1 AS a WHERE false) q JOIN posts p ON p.id = q.a",
            \\Hash Join (actual rows=0 loops=1)
            \\  Hash Cond: (p.id = q.a)
            \\  ->  Subquery Scan on q (actual rows=0 loops=1)
            \\        ->  Result (actual rows=0 loops=1)
            \\              One-Time Filter: false
            \\  ->  Seq Scan on posts p (never executed)
            ,
        },
        .{
            "DELETE FROM posts WHERE user_id = 5 AND id > 450 RETURNING *",
            \\Delete on posts (actual rows=1 loops=1)
            \\  ->  Index Scan using posts_user on posts (actual rows=1 loops=1)
            \\        Index Cond: (user_id = 5)
            \\        Filter: (id > 450)
            \\        Rows Removed by Filter: 2
            ,
        },
        .{
            "INSERT INTO users VALUES (1, 'x'), (5001, 'y') ON CONFLICT (id) DO UPDATE SET " ++
                "name = excluded.name",
            \\Insert on users (actual rows=0 loops=1)
            \\  Conflict Resolution: UPDATE
            \\  Conflict Arbiter Indexes: users_pkey
            \\  Tuples Inserted: 1
            \\  Conflicting Tuples: 1
            \\  ->  Values Scan on "*VALUES*" (actual rows=2 loops=1)
            ,
        },
        .{
            "UPDATE users SET age = 3 FROM posts p WHERE p.user_id = users.id AND users.id < 3",
            \\Update on users (actual rows=0 loops=1)
            \\  ->  Nested Loop (actual rows=6 loops=1)
            \\        ->  Index Scan using users_pkey on users (actual rows=2 loops=1)
            \\              Index Cond: (id < 3)
            \\        ->  Index Scan using posts_user on posts p (actual rows=6 loops=1)
            \\              Index Cond: (user_id = users.id)
            ,
        },
        .{
            "WITH d AS (DELETE FROM posts WHERE id < 40 RETURNING *) SELECT count(*) FROM d " ++
                "WHERE n = 2",
            \\Aggregate (actual rows=1 loops=1)
            \\  CTE d
            \\    ->  Delete on posts (actual rows=39 loops=1)
            \\          ->  Index Scan using posts_pkey on posts (actual rows=39 loops=1)
            \\                Index Cond: (id < 40)
            \\  ->  CTE Scan on d (actual rows=6 loops=1)
            \\        Filter: (n = 2)
            \\        Rows Removed by Filter: 33
            ,
        },
        .{
            "MERGE INTO users u USING (SELECT * FROM posts WHERE id BETWEEN 299 AND 302) p ON " ++
                "u.id = p.id WHEN MATCHED THEN DELETE WHEN NOT MATCHED THEN INSERT VALUES (p.id)",
            \\Merge on users u (actual rows=0 loops=1)
            \\  ->  Nested Loop Left Join (actual rows=4 loops=1)
            \\        ->  Subquery Scan on p (actual rows=4 loops=1)
            \\              ->  Index Scan using posts_pkey on posts (actual rows=4 loops=1)
            \\                    Index Cond: ((id >= 299) AND (id <= 302))
            \\        ->  Index Scan using users_pkey on users u (actual rows=2 loops=1)
            \\              Index Cond: (id = p.id)
            ,
        },
        .{
            "MERGE INTO users u USING (VALUES (1), (2)) v (id) ON u.id = v.id WHEN MATCHED " ++
                "THEN DO NOTHING WHEN NOT MATCHED BY SOURCE AND u.age = 3 THEN DELETE",
            \\Merge on users u (actual rows=0 loops=1)
            \\  ->  Append
            \\        ->  Nested Loop (actual rows=2 loops=1)
            \\              ->  Values Scan on "*VALUES*" (actual rows=2 loops=1)
            \\              ->  Index Scan using users_pkey on users u (actual rows=2 loops=1)
            \\                    Index Cond: (id = v.id)
            \\        ->  Seq Scan on users u (actual rows=301 loops=1)
            ,
        },
    });
}

test "what EXPLAIN ANALYZE counts in a query inside another one" {
    const sql = "SELECT id, (SELECT count(*) FROM posts p WHERE p.user_id = u.id AND EXISTS " ++
        "(SELECT 1 FROM users x WHERE x.id = p.n)) FROM users u WHERE id < 4";
    const plan =
        \\Index Only Scan using users_pkey on users u (actual rows=3 loops=1)
        \\  Index Cond: (id < 4)
        \\  Heap Fetches: 0
        \\  SubPlan 1
        \\    ->  Aggregate (actual rows=1 loops=3)
        \\          ->  Index Only Scan using posts_user on posts p (actual rows=2 loops=3)
        \\                Index Cond: (user_id = u.id)
        \\                Filter: (SubPlan 2)
        \\                Rows Removed by Filter: 1
        \\                Heap Fetches: 0
        \\                SubPlan 2
        \\                  ->  Index Only Scan using users_pkey on users x (actual rows=1 loops=9)
        \\                        Index Cond: (id = p.n)
        \\                        Heap Fetches: 0
    ;
    try expectPlans("(ANALYZE, COSTS off, TIMING off, SUMMARY off)", &.{.{ sql, plan }});
}

test "what EXPLAIN guesses" {
    try expectPlans("", &.{
        .{
            "SELECT * FROM posts",
            \\Seq Scan on posts  (cost=0.00..25.28 rows=928 width=44)
            ,
        },
        .{
            "SELECT * FROM posts WHERE id = 5",
            \\Index Scan using posts_pkey on posts  (cost=0.28..0.39 rows=1 width=44)
            \\  Index Cond: (id = 5)
            ,
        },
        .{
            "SELECT count(*) FROM posts WHERE n > 3",
            \\Aggregate  (cost=28.37..28.38 rows=1 width=8)
            \\  ->  Index Only Scan using posts_user on posts  (cost=0.00..27.60 rows=309 width=44)
            \\        Filter: (n > 3)
            ,
        },
        .{
            "SELECT * FROM users u JOIN posts p ON p.user_id = u.id ORDER BY u.age LIMIT 5",
            \\Limit  (cost=0.56..1.77 rows=5 width=116)
            \\  ->  Nested Loop  (cost=0.56..7.82 rows=30 width=116)
            \\        ->  Index Scan using users_age on users u  (cost=0.28..1.75 rows=10 width=72)
            \\        ->  Index Scan using posts_user on posts p  (cost=0.28..0.61 rows=3 width=44)
            \\              Index Cond: (user_id = u.id)
            ,
        },
        .{
            "DELETE FROM posts WHERE user_id = 5",
            \\Delete on posts  (cost=0.28..0.61 rows=0 width=0)
            \\  ->  Index Scan using posts_user on posts  (cost=0.28..0.61 rows=3 width=44)
            \\        Index Cond: (user_id = 5)
            ,
        },
        .{
            "SELECT age, count(*), sum(id) FROM users GROUP BY age",
            \\HashAggregate  (cost=11.75..13.75 rows=200 width=24)
            \\  Group Key: age
            \\  ->  Seq Scan on users  (cost=0.00..11.00 rows=300 width=72)
            ,
        },
        .{
            "SELECT id FROM users UNION ALL SELECT id FROM posts",
            \\Append  (cost=0.00..36.28 rows=1228 width=72)
            \\  ->  Seq Scan on users  (cost=0.00..11.00 rows=300 width=72)
            \\  ->  Index Only Scan using posts_pkey on posts  (cost=0.00..25.28 rows=928 width=44)
            ,
        },
    });
}

test "what EXPLAIN VERBOSE adds" {
    try expectPlans("(VERBOSE, COSTS off)", &.{
        .{
            "SELECT u.name, p.n + 1 AS m FROM users u JOIN posts p ON p.user_id = u.id WHERE " ++
                "p.id = 7",
            \\Nested Loop
            \\  Output: u.name, (p.n + 1)
            \\  ->  Index Scan using posts_pkey on public.posts p
            \\        Output: p.id, p.user_id, p.title, p.n
            \\        Index Cond: (p.id = 7)
            \\  ->  Index Scan using users_pkey on public.users u
            \\        Output: u.id, u.name, u.age, u.tags
            \\        Index Cond: (u.id = p.user_id)
            ,
        },
        .{
            "SELECT id, age FROM users WHERE id = 7 ORDER BY age",
            \\Sort
            \\  Output: id, age
            \\  Sort Key: users.age
            \\  ->  Index Scan using users_pkey on public.users
            \\        Output: id, name, age, tags
            \\        Index Cond: (users.id = 7)
            ,
        },
        .{
            "SELECT * FROM users a, posts b WHERE a.id = b.id",
            \\Hash Join
            \\  Output: a.id, a.name, a.age, a.tags, b.id, b.user_id, b.title, b.n
            \\  Hash Cond: (a.id = b.id)
            \\  ->  Seq Scan on public.users a
            \\        Output: a.id, a.name, a.age, a.tags
            \\  ->  Seq Scan on public.posts b
            \\        Output: b.id, b.user_id, b.title, b.n
            ,
        },
        .{
            "SELECT * FROM generate_series(1, 5) WITH ORDINALITY AS g (x, y) WHERE x > 2",
            \\Function Scan on pg_catalog.generate_series g
            \\  Output: x, y
            \\  Function Call: generate_series(1, 5)
            \\  Filter: (g.x > 2)
            ,
        },
        .{
            "SELECT * FROM jsonb_to_recordset('[{\"a\": 1}]') AS q (a int, b text)",
            \\Function Scan on pg_catalog.jsonb_to_recordset q
            \\  Output: a, b
            \\  Function Call: jsonb_to_recordset('[{"a": 1}]')
            ,
        },
    });
}

test "EXPLAIN ANALYZE says how long it took, and leaves nothing behind" {
    var session = try openSession();
    defer session.deinit();
    const text = (try session.linesOf("EXPLAIN ANALYZE SELECT * FROM users WHERE id = 5")).?;
    defer allocator.free(text);
    for ([_][]const u8{ "(actual time=", "\nPlanning Time: ", "\nExecution Time: " }) |part| {
        try std.testing.expect(std.mem.find(u8, text, part) != null);
    }
    const failure = try session.failureOf("EXPLAIN ANALYZE SELECT 1 / (id - 5) FROM users");
    try std.testing.expectEqualStrings("22012", failure.sqlstate);
    try session.expect("SELECT count(*) FROM users", "300");
    try session.run("BEGIN");
    try session.run("EXPLAIN ANALYZE DELETE FROM users WHERE id < 10");
    try session.expect("SELECT count(*) FROM users", "291");
    try session.run("ROLLBACK");
    try session.run("EXPLAIN DELETE FROM users");
    try session.run("BEGIN READ ONLY");
    try session.run("EXPLAIN DELETE FROM users");
    const refused = try session.failureOf("EXPLAIN ANALYZE DELETE FROM users");
    try std.testing.expectEqualStrings("25006", refused.sqlstate);
    try session.run("ROLLBACK");
    try session.expect("SELECT count(*) FROM users", "300");
}

test "EXPLAIN shows a policy, and not what a function does" {
    var session = try openSession();
    defer session.deinit();
    const statements = [_][]const u8{
        "ALTER TABLE posts ENABLE ROW LEVEL SECURITY",
        "ALTER TABLE posts FORCE ROW LEVEL SECURITY",
        "CREATE POLICY own ON posts USING (user_id = 5)",
        "CREATE FUNCTION titles(least int) RETURNS bigint LANGUAGE sql AS " ++
            "$$ SELECT count(*) FROM posts WHERE id > least $$",
        "PREPARE p (int) AS SELECT * FROM users WHERE id = $1 AND age > $1",
    };
    for (statements) |sql| try session.run(sql);
    const cases = [_]Case{
        .{
            "SELECT * FROM posts WHERE n = 3",
            \\Index Scan using posts_user on posts (actual rows=1 loops=1)
            \\  Index Cond: ((user_id = 5) AND (n = 3))
            ,
        },
        .{
            "SELECT titles(id) FROM users WHERE id < 3",
            \\Index Only Scan using users_pkey on users (actual rows=2 loops=1)
            \\  Index Cond: (id < 3)
            \\  Heap Fetches: 0
            ,
        },
        .{
            "EXECUTE p(4)",
            \\Index Scan using users_pkey on users (actual rows=0 loops=1)
            \\  Index Cond: (id = 4)
            \\  Filter: (age > 4)
            \\  Rows Removed by Filter: 1
            ,
        },
    };
    for (cases) |case| {
        const start = "EXPLAIN (ANALYZE, COSTS off, TIMING off, SUMMARY off) ";
        const sql = try std.mem.concat(allocator, u8, &.{ start, case[0] });
        defer allocator.free(sql);
        errdefer std.debug.print("{s}\n", .{case[0]});
        const plan = (try session.linesOf(sql)).?;
        defer allocator.free(plan);
        try std.testing.expectEqualStrings(case[1], plan);
    }
}

test "EXPLAIN of queries that do not have to give all of their rows" {
    var session = try openSession();
    defer session.deinit();
    try session.run("INSERT INTO posts SELECT g, g % 300 + 1, 't' || g, g % 7 FROM " ++
        "generate_series(901, 5000) g");
    const probe = "SELECT * FROM users WHERE age = 3 AND id NOT IN " ++
        "(SELECT user_id FROM posts WHERE title LIKE 't1%')";
    const list = "SELECT * FROM posts p WHERE EXISTS " ++
        "(SELECT 1 FROM users u WHERE u.id = p.user_id AND u.age = 3)";
    try expectPlansOf(&session, "(COSTS off)", &.{
        .{
            probe,
            \\Index Scan using users_age on users
            \\  Index Cond: (age = 3)
            \\  Filter: (NOT (SubPlan 1))
            \\  SubPlan 1
            \\    ->  Index Scan using posts_user on posts
            \\          Index Cond: (user_id = users.id)
            \\          Filter: (title ~~ 't1%')
            ,
        },
        .{
            "SELECT * FROM users WHERE id IN (SELECT user_id FROM posts WHERE title LIKE 't1%')",
            \\Index Scan using users_pkey on users
            \\  Index Cond: (id = ANY (SubPlan 1))
            \\  SubPlan 1
            \\    ->  Seq Scan on posts
            \\          Filter: (title ~~ 't1%')
            ,
        },
        .{
            "SELECT * FROM users WHERE name NOT IN (SELECT title FROM posts WHERE n = 2)",
            \\Seq Scan on users
            \\  Filter: (NOT (hashed SubPlan 1))
            \\  SubPlan 1
            \\    ->  Seq Scan on posts
            \\          Filter: (n = 2)
            ,
        },
        .{
            list,
            \\Index Scan using posts_user on posts p
            \\  Index Cond: (user_id = ANY (SubPlan 1))
            \\  SubPlan 1
            \\    ->  Index Scan using users_age on users u
            \\          Index Cond: (age = 3)
            ,
        },
    });
    try expectPlansOf(&session, "(ANALYZE, COSTS off, TIMING off, SUMMARY off)", &.{
        .{
            probe,
            \\Index Scan using users_age on users (actual rows=0 loops=1)
            \\  Index Cond: (age = 3)
            \\  Filter: (NOT (SubPlan 1))
            \\  Rows Removed by Filter: 6
            \\  SubPlan 1
            \\    ->  Index Scan using posts_user on posts (actual rows=1 loops=6)
            \\          Index Cond: (user_id = users.id)
            \\          Filter: (title ~~ 't1%')
            \\          Rows Removed by Filter: 5
            ,
        },
        .{
            list,
            \\Index Scan using posts_user on posts p (actual rows=100 loops=1)
            \\  Index Cond: (user_id = ANY (SubPlan 1))
            \\  SubPlan 1
            \\    ->  Index Scan using users_age on users u (actual rows=6 loops=1)
            \\          Index Cond: (age = 3)
            ,
        },
    });
}

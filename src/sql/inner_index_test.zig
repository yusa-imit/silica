//! Queries in views, in FROM and in WITH, and tables with policies, whose rows an index finds. They
//! are checked against the same queries without an index.

const std = @import("std");

const answer_test = @import("answer_test.zig");
const Session = answer_test.Session;

const gpa = std.testing.allocator;

const tables = [_][]const u8{
    "CREATE TABLE users (id INTEGER, name TEXT, city INTEGER, active BOOLEAN)",
    "INSERT INTO users SELECT g, 'user ' || g, g % 40, g % 3 = 0 FROM generate_series(1, 2000) g",
    "CREATE TABLE posts (id INTEGER, user_id INTEGER, points INTEGER)",
    "INSERT INTO posts SELECT g, g % 1900, g * 7 % 100 FROM generate_series(1, 5000) g",
    "CREATE TABLE notes (id INTEGER, user_id INTEGER, points INTEGER)",
    "INSERT INTO notes SELECT g, g % 1000, g FROM generate_series(1, 3000) g",
    "CREATE VIEW actives AS SELECT id AS number, name, city FROM users WHERE active",
    "CREATE VIEW near AS SELECT number, upper(name) AS big FROM actives WHERE city < 20",
    "CREATE VIEW sums AS SELECT user_id, count(*) AS n, sum(points) AS total FROM posts GROUP BY 1",
    "CREATE VIEW everything AS SELECT 'post' AS kind, id, user_id FROM posts " ++
        "UNION ALL SELECT 'note', id, user_id FROM notes",
    "CREATE VIEW authors AS SELECT u.id, u.name, p.id AS post FROM users u " ++
        "JOIN posts p ON p.user_id = u.id",
};

const indexes = [_][]const u8{
    "CREATE UNIQUE INDEX ON users (id)",
    "CREATE INDEX ON posts (user_id, points)",
    "CREATE INDEX ON notes (user_id)",
    "CREATE INDEX ON posts (id)",
};

/// The queries, and how many scans of an index each needs once there are indexes.
const queries = [_]struct { []const u8, u64 }{
    // Views.
    .{ "SELECT * FROM actives WHERE number = 9", 1 },
    .{ "SELECT * FROM near a WHERE a.number IN (9, 10, 12)", 1 },
    .{ "SELECT * FROM near WHERE big = 'USER 9'", 0 },
    .{ "SELECT * FROM sums WHERE user_id = 9", 1 },
    .{ "SELECT * FROM sums WHERE n = 2 AND user_id = 9", 1 },
    .{ "SELECT * FROM sums WHERE n = 1 ORDER BY 1", 0 },
    .{ "SELECT * FROM everything WHERE user_id = 9 ORDER BY 1, 2", 2 },
    .{ "SELECT * FROM everything WHERE user_id = 9 AND kind = 'note' ORDER BY 1, 2", 2 },
    .{ "SELECT * FROM authors WHERE id = 9 ORDER BY post", 2 },
    .{ "SELECT * FROM authors WHERE post = 9", 2 },
    // Queries in FROM.
    .{ "SELECT * FROM (SELECT id, rank() OVER (PARTITION BY user_id ORDER BY points, id) AS r, " ++
        "user_id FROM posts) q WHERE user_id = 9 AND r = 1", 1 },
    .{ "SELECT * FROM (SELECT id, rank() OVER (ORDER BY id) AS r FROM posts) q WHERE id = 9", 0 },
    .{ "SELECT * FROM (SELECT DISTINCT user_id FROM posts) q WHERE user_id = 9", 1 },
    .{ "SELECT * FROM (SELECT id FROM users UNION SELECT id FROM posts) q WHERE id = 9", 2 },
    .{ "SELECT * FROM (SELECT id FROM users EXCEPT SELECT id FROM notes WHERE id < 9) q " ++
        "WHERE id = 9", 1 },
    .{ "SELECT * FROM (SELECT id FROM users EXCEPT SELECT id FROM notes WHERE id < 10) q " ++
        "WHERE id = 9", 1 },
    .{ "SELECT * FROM (SELECT id FROM users ORDER BY id LIMIT 20) q WHERE id = 9", 1 },
    .{ "SELECT * FROM (SELECT * FROM (SELECT id AS a FROM users) x (b)) y WHERE b = 9", 1 },
    // Queries with a row around them.
    .{ "SELECT id, (SELECT total FROM sums WHERE user_id = u.id) FROM users u " ++
        "WHERE id IN (9, 10) ORDER BY 1", 3 },
    // Joins.
    .{ "SELECT n.id, a.name FROM notes n JOIN actives a ON a.number = n.user_id " ++
        "WHERE n.user_id = 9 ORDER BY 1", 2 },
    .{ "SELECT u.id, s.total FROM users u LEFT JOIN sums s ON s.user_id = u.id " ++
        "WHERE u.id IN (9, 1950) ORDER BY 1", 2 },
    .{ "SELECT u.id, e.id FROM users u JOIN everything e ON e.user_id = u.id " ++
        "WHERE u.id = 9 ORDER BY 1, 2", 3 },
    .{ "SELECT u.id, a.post FROM users u JOIN authors a ON a.id = u.id WHERE u.id = 9 " ++
        "ORDER BY 1, 2", 3 },
    // In the order of an index.
    .{ "SELECT * FROM actives ORDER BY number LIMIT 3", 1 },
    .{ "SELECT * FROM near ORDER BY number DESC LIMIT 3", 1 },
    .{ "SELECT max(number) FROM actives", 1 },
    // WITH.
    .{ "WITH q AS (SELECT * FROM users) SELECT * FROM q WHERE id = 9", 1 },
    .{ "WITH q AS MATERIALIZED (SELECT * FROM users) SELECT * FROM q WHERE id = 9", 0 },
    .{ "WITH q AS (SELECT * FROM users) SELECT a.id FROM q a, q b WHERE a.id = b.id " ++
        "AND a.id = 9", 0 },
    .{ "WITH q AS NOT MATERIALIZED (SELECT * FROM users) SELECT a.id FROM q a, q b " ++
        "WHERE a.id = b.id AND a.id = 9", 2 },
    .{ "WITH a AS (SELECT * FROM users), b AS (SELECT * FROM a WHERE active) " ++
        "SELECT id FROM b WHERE id = 9", 1 },
    .{ "WITH q AS (SELECT id, random() AS r FROM users) SELECT id FROM q WHERE id = 9", 0 },
};

test "views, queries in FROM and WITH have the same rows with and without indexes" {
    var session: Session = try .init(&tables);
    defer session.deinit();
    try compare(&session, &queries, &indexes);
}

fn compare(
    session: *Session,
    comptime cases: []const struct { []const u8, u64 },
    created: []const []const u8,
) !void {
    var answers: [cases.len][]u8 = undefined;
    var count: usize = 0;
    defer for (answers[0..count]) |answer| gpa.free(answer);
    for (cases, &answers) |case, *answer| {
        errdefer std.log.err("{s}", .{case[0]});
        answer.* = try session.answerOf(case[0]);
        count += 1;
    }
    for (created) |sql| try session.run(sql);
    var is_right = true;
    for (cases, answers) |case, answer| {
        const query, const scan_count = case;
        errdefer std.log.err("{s}", .{query});
        const before = session.db.index_scan_count;
        try session.expect(query, answer);
        const own_count = session.db.index_scan_count - before;
        if (own_count == scan_count) continue;
        std.log.err("{d} scans and not {d}: {s}", .{ own_count, scan_count, query });
        is_right = false;
    }
    try std.testing.expect(is_right);
}

// ── Policies ──

const policies = [_][]const u8{
    "CREATE TABLE docs (id INTEGER, tenant INTEGER, title TEXT, made INTEGER)",
    "INSERT INTO docs SELECT g, g % 100, 'doc ' || g, g * 7 % 1000 " ++
        "FROM generate_series(1, 5000) g",
    "CREATE TABLE members (doc INTEGER, person INTEGER)",
    "INSERT INTO members SELECT g, g % 200 FROM generate_series(1, 5000) g",
    "ALTER TABLE docs ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE members ENABLE ROW LEVEL SECURITY",
    "SET app.tenant = '7'",
};

const policy_indexes = [_][]const u8{
    "CREATE UNIQUE INDEX ON docs (id)",
    "CREATE INDEX ON docs (tenant, made)",
    "CREATE INDEX ON members (person, doc)",
};

const by_setting = [_][]const u8{
    "CREATE POLICY own ON docs USING (tenant = current_setting('app.tenant')::int)",
    "CREATE POLICY own ON members USING (person % 100 = current_setting('app.tenant')::int)",
};

const policy_queries = [_]struct { []const u8, u64 }{
    .{ "SELECT count(*), sum(id) FROM docs", 1 },
    .{ "SELECT * FROM docs WHERE id = 107", 1 },
    .{ "SELECT * FROM docs WHERE id = 108", 1 },
    .{ "SELECT * FROM docs d WHERE d.made < 50 ORDER BY id", 1 },
    .{ "SELECT * FROM docs WHERE made = 49 AND title LIKE '%7' ORDER BY id", 1 },
    .{ "SELECT made FROM docs ORDER BY made DESC LIMIT 3", 1 },
    .{ "SELECT max(made) FROM docs d", 1 },
    .{ "SELECT d.id, m.person FROM members m JOIN docs d ON d.id = m.doc WHERE m.person = 107 " ++
        "ORDER BY 1 LIMIT 3", 3 },
    .{ "SELECT * FROM (SELECT * FROM docs) q WHERE made < 50 ORDER BY id", 1 },
    .{ "SELECT m.doc, (SELECT title FROM docs WHERE id = m.doc) FROM members m " ++
        "WHERE person = 7 AND doc < 400 ORDER BY 1", 3 },
};

test "policies find the rows of their table through an index" {
    var session: Session = try .init(&(policies ++ by_setting));
    defer session.deinit();
    try compare(&session, &policy_queries, &policy_indexes);
    try session.expect(
        "EXPLAIN (COSTS OFF) SELECT * FROM docs d WHERE made < 50 AND title <> ''",
        "Index Scan using docs_tenant_made_idx on docs d;" ++
            "  Index Cond: ((tenant = (current_setting('app.tenant'))::integer) " ++
            "AND (made < 50));" ++
            "  Filter: (title <> '')",
    );

    // What the session says now counts, also for a plan that is known.
    try session.run("PREPARE by_date AS SELECT count(*) FROM docs WHERE made = $1");
    try session.expect("EXECUTE by_date(49)", "5");
    try session.run("SET app.tenant = '8'");
    try session.expect("EXECUTE by_date(49)", "0");
    try session.expect("EXECUTE by_date(56)", "5");

    const before = session.db.index_scan_count;
    try session.expect("UPDATE docs SET title = 'new' WHERE id IN (7, 8, 9) RETURNING id", "8");
    try session.expect("DELETE FROM docs d USING members m WHERE m.doc = d.id " ++
        "AND m.person = 108 AND d.id < 400 RETURNING d.id", "108;308");
    try std.testing.expect(session.db.index_scan_count > before);
    try session.expect("SELECT count(*) FROM docs", "48");
    try session.run("SET row_security = off");
    try session.expect("SELECT count(*) FROM docs WHERE title = 'new'", "1");
    try session.expect("SELECT count(*) FROM docs", "4998");
}

test "the queries in a policy run once, and before the rows are looked for" {
    var session: Session = try .init(&(policies ++ policy_indexes));
    defer session.deinit();
    try session.run("ALTER TABLE members DISABLE ROW LEVEL SECURITY");
    try session.run("CREATE POLICY own ON docs USING " ++
        "(docs.tenant = (SELECT current_setting('app.tenant')::int))");
    try session.expect(
        "EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF, SUMMARY OFF) " ++
            "SELECT * FROM docs d WHERE made < 50",
        "Index Scan using docs_tenant_made_idx on docs d (actual rows=5 loops=1);" ++
            "  Index Cond: ((tenant = $0) AND (made < 50));" ++
            "  InitPlan 1 (returns $0);    ->  Result (actual rows=1 loops=1)",
    );
    try session.run("DROP POLICY own ON docs");
    try session.run("CREATE POLICY own ON docs USING (id IN (SELECT doc FROM members " ++
        "WHERE person = current_setting('app.tenant')::int))");
    try session.expect("SELECT count(*), max(id) FROM docs", "25|4807");
    try session.expect(
        "SELECT id FROM docs d WHERE made < 50 ORDER BY id",
        "7;1007;2007;3007;4007",
    );
    try session.run("DROP POLICY own ON docs");

    // It reads the row, so that it runs for each.
    try session.run("CREATE POLICY own ON docs USING (EXISTS (SELECT 1 FROM members m " ++
        "WHERE m.doc = docs.id AND m.person = 7))");
    try session.expect("SELECT id FROM docs d WHERE id < 220 ORDER BY id", "7;207");
    try session.run("DROP POLICY own ON docs");

    try session.run("CREATE POLICY own ON docs USING (id = (SELECT min(id) FROM docs))");
    const failure = try session.failureOf("SELECT * FROM docs");
    try std.testing.expectEqualStrings("42P17", failure.sqlstate);
}

test "an UPDATE of a view finds the rows of its table through an index" {
    var session: Session = try .init(&(policies ++ policy_indexes));
    defer session.deinit();
    try session.run("ALTER TABLE docs DISABLE ROW LEVEL SECURITY");
    try session.run("CREATE VIEW named (number, called, twice) AS " ++
        "SELECT id, title, made * 2 FROM docs d WHERE d.tenant = 7");
    try session.expect(
        "EXPLAIN (COSTS OFF) UPDATE named n SET called = 'x' WHERE n.number = 107",
        "Update on docs n;  ->  Index Scan using docs_id_idx on docs n;" ++
            "        Index Cond: (id = 107);        Filter: (tenant = 7)",
    );
    try session.expect("UPDATE named SET called = 'x' WHERE number IN (107, 108) " ++
        "RETURNING number, called", "107|x");
    try session.expect("DELETE FROM named WHERE twice = 98 AND number < 2000 " ++
        "RETURNING number", "7;1007");
}

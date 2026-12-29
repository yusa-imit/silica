//! Row level security: which rows a statement reads and writes. The answers are those of
//! PostgreSQL 16, for a role that the policies hold for.

const std = @import("std");

const Session = @import("answer_test.zig").Session;

test "a query reads the rows that the policies of the table allow" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER, own TEXT)",
        "INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'a'), (4, 40, NULL)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, y INTEGER)",
        "INSERT INTO u VALUES (1, 100), (2, 200), (3, 300)",
        "CREATE INDEX t_x ON t (x)",
        "CREATE POLICY see ON t FOR SELECT USING (own = 'a')",
        "ALTER TABLE t ENABLE ROW LEVEL SECURITY",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM t", "1|10|a;3|30|a");
    try session.expect("SELECT id FROM t", "1;3");
    try session.expect("SELECT id FROM t ORDER BY id DESC", "3;1");
    try session.expect("SELECT id AS k FROM t WHERE x > 5 ORDER BY 1", "1;3");
    try session.expect("SELECT x FROM t WHERE x = 20", "");
    try session.expect("SELECT x FROM t WHERE x = 30", "30");
    try session.expect("SELECT * FROM t WHERE x = 20 OR x = 30", "3|30|a");
    try session.expect("SELECT count(*), sum(x) FROM t", "2|40");
    try session.expect("SELECT own, count(*) FROM t GROUP BY own", "a|2");
    try session.expect("SELECT id FROM t ORDER BY id LIMIT 1", "1");
    try session.expect("SELECT id FROM t ORDER BY id OFFSET 1", "3");
    try session.expect("SELECT DISTINCT own FROM t", "a");
    try session.expect(
        "SELECT a.id, b.id FROM t a JOIN t b ON a.id = b.id ORDER BY 1",
        "1|1;3|3",
    );
    try session.expect(
        "SELECT u.id, t.x FROM u LEFT JOIN t ON t.id = u.id ORDER BY 1",
        "1|10;2|NULL;3|30",
    );
    try session.expect(
        "SELECT u.id, t.x FROM t RIGHT JOIN u ON t.id = u.id ORDER BY 1",
        "1|10;2|NULL;3|30",
    );
    try session.expect("SELECT u.id FROM u JOIN t AS z ON z.id = u.id ORDER BY 1", "1;3");
    try session.expect("SELECT id FROM (SELECT id FROM t) s ORDER BY 1", "1;3");
    try session.expect("SELECT (SELECT count(*) FROM t)", "2");
    try session.expect("SELECT id FROM u WHERE id IN (SELECT id FROM t) ORDER BY 1", "1;3");
    try session.expect(
        "SELECT id FROM u WHERE EXISTS (SELECT 1 FROM t WHERE t.id = u.id) ORDER BY 1",
        "1;3",
    );
    try session.expect("SELECT id FROM t UNION SELECT id FROM t ORDER BY 1", "1;3");
    try session.expect("WITH c AS (SELECT id FROM t) SELECT * FROM c ORDER BY 1", "1;3");
    try session.expect("SELECT id, row_number() OVER (ORDER BY id) FROM t ORDER BY 1", "1|1;3|2");
    try session.expect("WITH t AS (SELECT id, y FROM u) SELECT id FROM t ORDER BY 1", "1;2;3");
    try session.run("UPDATE u SET y = (SELECT count(*) FROM t)");
    try session.expect("SELECT * FROM u ORDER BY id", "1|2;2|2;3|2");
}

test "no policy allows no row" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO t VALUES (1, 1), (2, 2)",
        "ALTER TABLE t ENABLE ROW LEVEL SECURITY",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM t", "");
    try session.expect("SELECT count(*) FROM t", "0");
    try session.expectError(error.RlsPolicyViolation, "INSERT INTO t VALUES (3, 3)");
    try session.run("UPDATE t SET x = 0");
    try session.run("DELETE FROM t");
    try session.run("CREATE POLICY put ON t FOR INSERT WITH CHECK (x < 10)");
    try session.run("INSERT INTO t VALUES (3, 3)");
    try session.expectError(error.RlsPolicyViolation, "INSERT INTO t VALUES (4, 10)");
    try session.expect("SELECT count(*) FROM t", "0");
    try session.run("ALTER TABLE t DISABLE ROW LEVEL SECURITY");
    try session.expect("SELECT * FROM t ORDER BY id", "1|1;2|2;3|3");
    try session.run("INSERT INTO t VALUES (4, 10)");
    try session.expect("SELECT count(*) FROM t", "4");
}

test "a statement that writes needs the policies of all that it does" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER, own TEXT)",
        "INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'a'), (4, 40, NULL)",
        "CREATE POLICY see ON t FOR SELECT USING (own = 'a')",
        "CREATE POLICY put ON t FOR INSERT WITH CHECK (x < 1000)",
        "ALTER TABLE t ENABLE ROW LEVEL SECURITY",
    });
    defer session.deinit();
    try session.run("UPDATE t SET x = 0");
    try session.run("DELETE FROM t WHERE id = 1");
    try session.run("INSERT INTO t VALUES (5, 50, 'b')");
    try session.expectError(error.RlsPolicyViolation, "INSERT INTO t VALUES (6, 5000, 'a')");
    try session.expectError(
        error.RlsPolicyViolation,
        "INSERT INTO t VALUES (6, 60, 'b') RETURNING id",
    );
    try session.expect("INSERT INTO t VALUES (6, 60, 'a') RETURNING id", "6");
    try session.run("CREATE POLICY edit ON t FOR UPDATE USING (x < 60)");
    try session.run("UPDATE t SET x = 55 WHERE id = 1");
    try session.expectError(error.RlsPolicyViolation, "UPDATE t SET x = 65 WHERE id = 1");
    try session.expectError(error.RlsPolicyViolation, "UPDATE t SET own = 'b' WHERE id = 1");
    try session.run("UPDATE t SET x = 1 WHERE id = 2");
    try session.run("UPDATE t SET x = 1 WHERE id = 6");
    try session.expect("SELECT * FROM t ORDER BY id", "1|55|a;3|30|a;6|60|a");
    try session.run("UPDATE t SET own = 'a'");
    try session.expect(
        "SELECT * FROM t ORDER BY id",
        "1|55|a;2|20|a;3|30|a;4|40|a;5|50|a;6|60|a",
    );
    try session.run("CREATE POLICY gone ON t FOR DELETE USING (id > 3)");
    try session.expect("DELETE FROM t WHERE id < 5 RETURNING id", "4");
    try session.run("DELETE FROM t WHERE id = 5");
    try session.expect("SELECT * FROM t ORDER BY id", "1|55|a;2|20|a;3|30|a;6|60|a");
}

test "permissive policies are joined with OR and restrictive ones with AND" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER, own TEXT)",
        "INSERT INTO t VALUES (1, 55, 'a'), (2, 20, 'b'), (3, 30, 'a'), (4, 40, NULL)",
        "CREATE POLICY see ON t FOR SELECT USING (own = 'a')",
        "ALTER TABLE t ENABLE ROW LEVEL SECURITY",
    });
    defer session.deinit();
    try session.run("CREATE POLICY low ON t AS RESTRICTIVE FOR SELECT USING (x < 45)");
    try session.expect("SELECT * FROM t ORDER BY id", "3|30|a");
    try session.run("CREATE POLICY all_of ON t USING (t.x > 0 AND id <> 3)");
    try session.expect("SELECT * FROM t ORDER BY id", "2|20|b;3|30|a;4|40|NULL");
    try session.expect("SELECT z.id FROM t z ORDER BY 1", "2;3;4");
    try session.run("INSERT INTO t VALUES (7, 7, 'zz')");
    try session.expectError(error.RlsPolicyViolation, "INSERT INTO t VALUES (8, 0, 'zz')");
    try session.expect("SELECT * FROM t ORDER BY id", "2|20|b;3|30|a;4|40|NULL;7|7|zz");
    try session.run("INSERT INTO t VALUES (7, 8, 'zz') ON CONFLICT (id) DO UPDATE SET x = 9");
    try session.expect("SELECT * FROM t WHERE id = 7", "7|9|zz");
    try session.expectError(
        error.RlsPolicyViolation,
        "INSERT INTO t VALUES (7, 8, 'zz') ON CONFLICT (id) DO UPDATE SET x = 0",
    );
    try session.expectError(
        error.RlsPolicyViolation,
        "INSERT INTO t VALUES (1, 8, 'zz') ON CONFLICT (id) DO UPDATE SET x = 9",
    );
    try session.run("DROP POLICY low ON t");
    try session.expect("SELECT id FROM t ORDER BY id", "1;2;3;4;7");
}

test "a policy can ask other tables" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, y INTEGER)",
        "INSERT INTO t VALUES (1, 1), (2, 2), (3, 3)",
        "INSERT INTO u VALUES (1, 100), (2, 200), (3, 300)",
        "CREATE POLICY via ON t FOR SELECT USING (k IN (SELECT id FROM u))",
        "ALTER TABLE t ENABLE ROW LEVEL SECURITY",
    });
    defer session.deinit();
    try session.expect("SELECT * FROM t ORDER BY id", "1|1;2|2;3|3");
    try session.run("CREATE POLICY high ON u USING (y > 100)");
    try session.run("ALTER TABLE u ENABLE ROW LEVEL SECURITY");
    try session.expect("SELECT * FROM t ORDER BY id", "2|2;3|3");
    try session.run("CREATE POLICY loops ON t FOR SELECT USING (k IN (SELECT k FROM t))");
    try session.expectError(error.UnsupportedExpression, "SELECT * FROM t ORDER BY id");
    try session.run("DROP POLICY loops ON t");
    try session.run("DROP POLICY via ON t");
    try session.run("CREATE POLICY pairs ON t FOR SELECT USING (EXISTS (SELECT 1 FROM u " ++
        "WHERE u.id = t.k AND u.y < 300))");
    try session.expect("SELECT q.id FROM t q ORDER BY 1", "2");
}

test "a policy asks a table, and not a WITH query with the same name" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1, 1), (2, 2), (3, 3)",
        "INSERT INTO u VALUES (1), (2)",
        "CREATE POLICY via ON t USING (k IN (SELECT id FROM u))",
        "ALTER TABLE t ENABLE ROW LEVEL SECURITY",
    });
    defer session.deinit();
    const with = "WITH u AS (SELECT 3 AS id) ";
    try session.expect(with ++ "SELECT id FROM t ORDER BY id", "1;2");
    try session.expect(with ++ "SELECT id FROM t WHERE id = 3", "");
    try session.expect(with ++ "SELECT id FROM t WHERE k > 0 AND k < 9 ORDER BY id", "1;2");
    try session.expect(with ++ "SELECT id, (SELECT count(*) FROM t) FROM u", "3|2");
    try session.expect(with ++ "SELECT u.id, t.id FROM u, t ORDER BY 2", "3|1;3|2");
    try session.expect(with ++ "SELECT u.id, q.id FROM u, LATERAL " ++
        "(SELECT id FROM t WHERE t.id >= u.id - 2) q ORDER BY 2", "3|1;3|2");
}

test "a policy names columns of its table" {
    var session = try Session.init(&.{
        "CREATE TABLE f (id INTEGER)",
    });
    defer session.deinit();
    try session.expectError(
        error.AnalysisError,
        "CREATE POLICY bad ON f FOR SELECT USING (typo = 1)",
    );
    try session.expectError(
        error.AnalysisError,
        "CREATE POLICY bad ON nothing FOR SELECT USING (true)",
    );
    try session.expectError(
        error.AnalysisError,
        "CREATE POLICY bad ON f FOR SELECT WITH CHECK (id = 1)",
    );
    try session.expectError(
        error.AnalysisError,
        "CREATE POLICY bad ON f FOR INSERT USING (id = 1)",
    );
    try session.expectError(error.TableNotFound, "ALTER TABLE nothing ENABLE ROW LEVEL SECURITY");
}

test "a policy can take its row as a whole" {
    var session = try Session.init(&.{
        "CREATE TABLE d (id INTEGER PRIMARY KEY, owner INTEGER, body TEXT)",
        "CREATE TABLE m (id INTEGER, who TEXT)",
        "INSERT INTO m VALUES (1, 'a'), (2, 'b')",
        "INSERT INTO d VALUES (1, 1, 'x'), (2, 2, 'y'), (3, NULL, 'z')",
        "ALTER TABLE d ENABLE ROW LEVEL SECURITY",
        "CREATE POLICY p ON d USING (to_jsonb(d)->>'owner' = '2')",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM d x", "2");
    try session.run("CREATE POLICY q ON d USING ((d.*) IS NOT NULL AND id = 1)");
    try session.expect("SELECT id FROM d ORDER BY id", "1;2");
    try session.run("CREATE POLICY r ON d AS RESTRICTIVE USING " ++
        "(EXISTS (SELECT 1 FROM m WHERE to_jsonb(m)->>'who' = 'a' AND m.id = d.owner))");
    try session.expect("SELECT to_jsonb(d)->>'body' FROM d", "x");
}

test "a rule of one row does not take the row as a whole" {
    var session = try Session.init(&.{"CREATE TABLE t (a INTEGER)"});
    defer session.deinit();
    for ([_][]const u8{
        "CREATE TABLE u (a INTEGER, CHECK (u IS NOT NULL))",
        "CREATE TABLE u (a INTEGER, b TEXT GENERATED ALWAYS AS (u::TEXT) STORED)",
        "CREATE INDEX i ON t ((t::TEXT))",
        "CREATE INDEX i ON t (a) WHERE t IS NOT NULL",
        "ALTER TABLE t ADD CHECK (t IS NOT NULL)",
    }) |sql| try session.expectError(error.AnalysisError, sql);
}

test "without row_security, a superuser has all rows" {
    var session = try Session.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2), (3)",
        "ALTER TABLE t ENABLE ROW LEVEL SECURITY",
        "CREATE POLICY low ON t USING (id < 3)",
        "CREATE VIEW v AS SELECT id FROM t",
    });
    defer session.deinit();
    const change = "UPDATE t SET id = 5 WHERE id = 2 RETURNING id";
    for ([_][]const u8{ "t", "v" }) |name| {
        var buffer: [80]u8 = undefined;
        const query = try std.fmt.bufPrint(&buffer, "SELECT id FROM {s} ORDER BY id", .{name});
        try session.expect(query, "1;2");
        try session.run("SET row_security = off");
        try session.expect(query, "1;2;3");
        try session.run("SET row_security = on");
        try session.expect(query, "1;2");
    }
    try session.expectError(error.RlsPolicyViolation, change);
    try session.run("BEGIN");
    try session.run("SET LOCAL row_security = off");
    try session.expect(change, "5");
    try session.expect("DELETE FROM t WHERE id = 3 RETURNING id", "3");
    try session.run("COMMIT");
    try session.expect("SELECT id FROM t", "1");
    // A statement that was prepared before
    try session.run("PREPARE all_rows AS SELECT count(*) FROM t");
    try session.expect("EXECUTE all_rows", "1");
    try session.run("SET row_security = off");
    try session.expect("EXECUTE all_rows", "2");
}

test "the policies of a role and of those that belong to it" {
    var session = try Session.init(&.{
        "CREATE ROLE staff",
        "CREATE ROLE ann",
        "GRANT staff TO ann",
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2), (3)",
        "GRANT SELECT ON t TO staff",
        "ALTER TABLE t ENABLE ROW LEVEL SECURITY",
        "CREATE POLICY one ON t TO staff USING (id = 1)",
        "CREATE POLICY two ON t TO ann USING (id = 2)",
    });
    defer session.deinit();
    // The user silica is a superuser, and so in all roles.
    try session.expect("SELECT id FROM t ORDER BY id", "1;2");
    try session.run("PREPARE own AS SELECT id FROM t ORDER BY id");
    for ([_][2][]const u8{ .{ "staff", "1" }, .{ "ann", "1;2" }, .{ "NONE", "1;2" } }) |each| {
        var buffer: [40]u8 = undefined;
        try session.run(try std.fmt.bufPrint(&buffer, "SET ROLE {s}", .{each[0]}));
        try session.expect("SELECT id FROM t ORDER BY id", each[1]);
        try session.expect("EXECUTE own", each[1]);
    }
    try session.run("ALTER ROLE ann RENAME TO kim");
    try session.run("ALTER POLICY two ON t USING (id = 3)");
    try session.run("SET ROLE kim");
    try session.expect("SELECT id FROM t ORDER BY id", "1;3");
}

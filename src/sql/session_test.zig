//! Several sessions on one database: what each of them sees, who waits for whom, and what a
//! ROLLBACK takes back.

const std = @import("std");
const engine = @import("engine.zig");
const Database = engine.Database;
const Session = @import("answer_test.zig").Session;
const allocator = std.testing.allocator;
const io = std.testing.io;

/// Two sessions on one file.
const Pair = struct {
    tmp: std.testing.TmpDir,
    path: []const u8,
    a: Session,
    b: Session,

    const options: engine.OpenOptions = .{
        .exclusive = false,
        .wal_mode = false,
        .lock_timeout_ms = 20,
    };

    fn init(statements: []const []const u8) !Pair {
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        const directory = try tmp.dir.realPathFileAlloc(io, ".", allocator);
        defer allocator.free(directory);
        const path = try std.fs.path.join(allocator, &.{ directory, "test.db" });
        errdefer allocator.free(path);
        var a: Session = .{ .db = try Database.open(io, allocator, path, options) };
        errdefer a.deinit();
        for (statements) |sql| try a.run(sql);
        const b: Session = .{ .db = try Database.open(io, allocator, path, options) };
        return .{ .tmp = tmp, .path = path, .a = a, .b = b };
    }

    fn deinit(self: *Pair) void {
        self.b.deinit();
        self.a.deinit();
        allocator.free(self.path);
        self.tmp.cleanup();
    }
};

test "a session sees what another one has committed, and nothing before" {
    var pair = try Pair.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1)",
    });
    defer pair.deinit();
    const a, const b = .{ &pair.a, &pair.b };

    try a.run("BEGIN");
    try a.run("INSERT INTO t VALUES (2)");
    try a.run("CREATE TABLE u (id INTEGER)");
    try a.expect("SELECT count(*) FROM t", "2");
    try b.expect("SELECT count(*) FROM t", "1");
    try b.expectError(error.AnalysisError, "SELECT * FROM u");
    try a.run("COMMIT");
    try b.expect("SELECT count(*) FROM t", "2");
    try b.expect("SELECT count(*) FROM u", "0");

    try b.run("INSERT INTO u VALUES (5)");
    try a.expect("SELECT id FROM u", "5");
}

test "REPEATABLE READ and SERIALIZABLE see one commit from BEGIN on" {
    for ([_][]const u8{ "REPEATABLE READ", "SERIALIZABLE" }) |isolation| {
        var pair = try Pair.init(&.{
            "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
            "INSERT INTO t VALUES (1, 10), (2, 20)",
        });
        defer pair.deinit();
        const a, const b = .{ &pair.a, &pair.b };
        var buffer: [64]u8 = undefined;
        try a.run(try std.fmt.bufPrint(&buffer, "BEGIN ISOLATION LEVEL {s}", .{isolation}));
        try b.run("UPDATE t SET n = 11 WHERE id = 1");
        try b.run("DELETE FROM t WHERE id = 2");
        try b.run("ALTER TABLE t ADD COLUMN k INTEGER");
        try a.expect("SELECT * FROM t ORDER BY id", "1|10;2|20");
        try a.expect("SELECT n FROM t WHERE id = 1", "10");

        // It would change rows that are not what it has seen.
        try a.expectError(error.SerializationFailure, "UPDATE t SET n = n + 1");
        try a.run("ROLLBACK");
        try a.expect("SELECT * FROM t", "1|11|NULL");
    }
}

test "READ COMMITTED sees the last commit in each statement" {
    var pair = try Pair.init(&.{ "CREATE TABLE t (n INTEGER)", "INSERT INTO t VALUES (1)" });
    defer pair.deinit();
    const a, const b = .{ &pair.a, &pair.b };
    try a.run("BEGIN");
    try a.expect("SELECT n FROM t", "1");
    try b.run("UPDATE t SET n = n + 1");
    try a.expect("SELECT n FROM t", "2");
    // An update is not lost.
    try a.run("UPDATE t SET n = n + 1");
    try a.run("COMMIT");
    try b.expect("SELECT n FROM t", "3");
}

test "write skew is refused in SERIALIZABLE" {
    var pair = try Pair.init(&.{
        "CREATE TABLE a (n INTEGER)",
        "CREATE TABLE b (n INTEGER)",
        "INSERT INTO a VALUES (100)",
        "INSERT INTO b VALUES (100)",
    });
    defer pair.deinit();
    const a, const b = .{ &pair.a, &pair.b };
    // Each reads what the other one changes.
    for ([_]*Session{ a, b }) |session| {
        try session.run("BEGIN ISOLATION LEVEL SERIALIZABLE");
        try session.expect("SELECT a.n + b.n FROM a, b", "200");
    }
    try a.run("UPDATE a SET n = -100");
    try a.run("COMMIT");
    try b.expectError(error.SerializationFailure, "UPDATE b SET n = -100");
    try b.run("ROLLBACK");
    try b.expect("SELECT a.n + b.n FROM a, b", "0");
}

test "transactions that only read do not disturb each other or a writer" {
    var pair = try Pair.init(&.{ "CREATE TABLE t (n INTEGER)", "INSERT INTO t VALUES (1)" });
    defer pair.deinit();
    const a, const b = .{ &pair.a, &pair.b };
    try a.run("BEGIN ISOLATION LEVEL SERIALIZABLE");
    try a.expect("SELECT n FROM t", "1");
    for (0..3) |_| try b.run("UPDATE t SET n = n + 1");
    try a.expect("SELECT n FROM t", "1");
    try a.run("COMMIT");
    try a.expect("SELECT n FROM t", "4");
}

test "a session that changes something waits for the transaction of another one" {
    var pair = try Pair.init(&.{"CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)"});
    defer pair.deinit();
    const a, const b = .{ &pair.a, &pair.b };
    try a.run("BEGIN");
    try a.run("INSERT INTO t VALUES (1, 1)");
    try b.expectError(error.LockConflict, "INSERT INTO t VALUES (2, 2)");
    try b.run("BEGIN");
    try b.expectError(error.LockConflict, "INSERT INTO t VALUES (2, 2)");
    // The transaction of `b` is as it was.
    try b.expect("SELECT count(*) FROM t", "0");

    b.db.lock_timeout_ms = 60_000;
    const thread = try std.Thread.spawn(.{}, struct {
        fn run(session: *Session, outcome: *anyerror!void) void {
            outcome.* = session.run("INSERT INTO t VALUES (2, 2)");
        }
    }.run, .{ b, &thread_outcome });
    try io.sleep(.fromMilliseconds(20), .awake);
    try a.run("COMMIT");
    thread.join();
    try thread_outcome;
    try b.run("COMMIT");
    try a.expect("SELECT id FROM t ORDER BY id", "1;2");
}

var thread_outcome: anyerror!void = {};

test "the rows of a result are those of its statement, whatever comes after" {
    var pair = try Pair.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2), (3)",
    });
    defer pair.deinit();
    const a, const b = .{ &pair.a, &pair.b };

    var result = try a.db.exec("SELECT id FROM t ORDER BY id");
    defer result.close(allocator);
    try expectNext(&result, 1);
    try b.run("DELETE FROM t");
    try a.run("INSERT INTO t VALUES (4)");
    try a.run("DROP TABLE t");
    try expectNext(&result, 2);
    try expectNext(&result, 3);
    try std.testing.expectEqual(null, try result.rows.?.next());
}

test "a result that belongs to a transaction ends with it" {
    var pair = try Pair.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2), (3)",
    });
    defer pair.deinit();
    const a = &pair.a;
    try a.run("BEGIN");
    try a.run("INSERT INTO t VALUES (4)");
    var result = try a.db.exec("SELECT id FROM t WHERE id > 0");
    defer result.close(allocator);
    try expectNext(&result, 1);
    try a.run("COMMIT");
    try std.testing.expectError(error.TransactionEnded, result.rows.?.next());
}

fn expectNext(result: *engine.QueryResult, expected: i64) !void {
    var row = (try result.rows.?.next()) orelse return error.NoRow;
    defer row.deinit();
    try std.testing.expectEqual(expected, row.values[0].integer);
}

/// Statements that change something in every way there is, for a database made by `setup`.
const setup = [_][]const u8{
    "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT UNIQUE, tags INTEGER[])",
    "CREATE INDEX by_tags ON t USING gin (tags)",
    "CREATE TABLE log (id INTEGER)",
    "INSERT INTO t VALUES (1, 'one', ARRAY[1]), (2, 'two', ARRAY[2]), (3, 'three', ARRAY[3])",
};
const changes = [_][]const u8{
    "INSERT INTO t VALUES (4, 'four', ARRAY[1, 4])",
    "INSERT INTO t VALUES (1, 'x', NULL), (5, 'five', NULL) ON CONFLICT (id) DO NOTHING",
    "INSERT INTO t VALUES (2, 'x', NULL) ON CONFLICT (id) DO UPDATE SET v = 'second'",
    "UPDATE t SET v = 'changed', tags = ARRAY[9] WHERE id = 1",
    "UPDATE t SET id = id + 10",
    "DELETE FROM t WHERE id = 1 OR id = 3",
    "MERGE INTO t USING (VALUES (1), (7)) AS s(id) ON t.id = s.id " ++
        "WHEN MATCHED THEN DELETE WHEN NOT MATCHED THEN INSERT (id, v) VALUES (s.id, 'merged')",
    "TRUNCATE t",
    "CREATE TABLE copy AS SELECT * FROM t",
    "CREATE INDEX second ON t (v, id)",
    "CREATE VIEW w AS SELECT id FROM t",
    "CREATE TRIGGER tr AFTER DELETE ON t FOR EACH ROW AS 'INSERT INTO log VALUES (OLD.id)'",
    "ALTER TABLE t ADD COLUMN k INTEGER DEFAULT 7",
    "ALTER TABLE t DROP COLUMN tags",
    "ALTER TABLE t RENAME TO other",
    "ALTER TABLE t RENAME COLUMN v TO name",
    "REINDEX TABLE t",
    "DROP TABLE t",
};
const state = "SELECT id, v FROM t ORDER BY id";
const state_before = "1|one;2|two;3|three";

fn expectAsBefore(session: *Session) !void {
    try session.expect(state, state_before);
    try session.expect("SELECT id FROM t WHERE id = 1", "1");
    try session.expect("SELECT id FROM t WHERE v = 'two'", "2");
    try session.expect("SELECT id FROM t WHERE tags @> ARRAY[3]", "3");
    try session.expect("SELECT count(*) FROM t WHERE tags @> ARRAY[9]", "0");
    try session.expect("SELECT count(*) FROM log", "0");
    try session.expectError(error.AnalysisError, "SELECT * FROM copy");
    try session.expectError(error.AnalysisError, "SELECT * FROM w");
    for ([_][]const u8{
        "INSERT INTO t VALUES (1, 'z', NULL)",
        "INSERT INTO t VALUES (9, 'one', NULL)",
    }) |sql| try session.expectError(error.UniqueConstraintViolation, sql);
}

test "ROLLBACK and ROLLBACK TO take back every kind of change" {
    var session = try Session.init(&setup);
    defer session.deinit();
    for (changes) |change| {
        errdefer std.log.err("after {s}", .{change});
        try session.run("BEGIN");
        try session.run(change);
        try session.run("ROLLBACK");
        try expectAsBefore(&session);

        try session.run("BEGIN");
        try session.run("SAVEPOINT s");
        try session.run(change);
        try session.run("ROLLBACK TO s");
        try expectAsBefore(&session);
        try session.run("COMMIT");
        try expectAsBefore(&session);
    }
    // What is taken back leaves no pages behind, but for the ones that the tree of the schema got.
    const facts = try session.db.storage.facts(io);
    try std.testing.expect(facts.page_count - facts.free_page_count < 40);
}

test "a statement that fails in a transaction is taken back alone" {
    var session = try Session.init(&setup);
    defer session.deinit();
    try session.run("BEGIN");
    try session.run("INSERT INTO t VALUES (4, 'four', NULL)");
    try session.expectError(
        error.UniqueConstraintViolation,
        "INSERT INTO t VALUES (5, 'five', ARRAY[9]), (6, 'one', NULL)",
    );
    try session.expectError(error.UniqueConstraintViolation, "UPDATE t SET v = 'same'");
    try session.expect(state, state_before ++ ";4|four");
    try session.run("COMMIT");
    try session.expect(state, state_before ++ ";4|four");
    try session.expect("SELECT count(*) FROM t WHERE tags @> ARRAY[9]", "0");
}

test "savepoints with the same name hide each other" {
    var session = try Session.init(&.{ "CREATE TABLE t (n INTEGER)", "BEGIN", "SAVEPOINT s" });
    defer session.deinit();
    try session.run("INSERT INTO t VALUES (1)");
    try session.run("SAVEPOINT s");
    try session.run("INSERT INTO t VALUES (2)");
    try session.run("ROLLBACK TO s");
    try session.run("ROLLBACK TO s");
    try session.expect("SELECT n FROM t", "1");
    try session.run("RELEASE s");
    try session.run("ROLLBACK TO s");
    try session.expect("SELECT count(*) FROM t", "0");
    try session.run("COMMIT");
}

test "two sessions in the same process share a file only if both want to" {
    var pair = try Pair.init(&.{});
    defer pair.deinit();
    try std.testing.expectError(
        error.FileLocked,
        Database.open(io, allocator, pair.path, .{}),
    );
}

test "a transaction that is open when its session ends is taken back" {
    var pair = try Pair.init(&.{"CREATE TABLE t (n INTEGER)"});
    defer pair.deinit();
    {
        var c: Session = .{ .db = try Database.open(io, allocator, pair.path, Pair.options) };
        defer c.deinit();
        try c.run("BEGIN");
        try c.run("INSERT INTO t VALUES (1)");
    }
    try pair.a.expect("SELECT count(*) FROM t", "0");
    try pair.a.run("INSERT INTO t VALUES (2)");
}

test "many sessions add to a counter and none of it is lost" {
    var pair = try Pair.init(&.{ "CREATE TABLE t (n INTEGER)", "INSERT INTO t VALUES (0)" });
    defer pair.deinit();
    const Worker = struct {
        path: []const u8,
        outcome: anyerror!void = {},

        fn run(self: *@This()) void {
            self.outcome = self.addMany();
        }

        fn addMany(self: *@This()) !void {
            const gpa = std.heap.smp_allocator;
            var options = Pair.options;
            options.lock_timeout_ms = 60_000;
            var db = try Database.open(io, gpa, self.path, options);
            defer db.close();
            for (0..rounds) |round| {
                const script = [_][]const u8{
                    "BEGIN",
                    "UPDATE t SET n = n + 1",
                    if (round % 3 == 0) "ROLLBACK" else "COMMIT",
                    "UPDATE t SET n = n + 1",
                };
                for (script) |sql| {
                    var result = try db.exec(sql);
                    result.close(gpa);
                }
            }
        }

        const rounds = 30;
    };
    var workers: [4]Worker = @splat(.{ .path = pair.path });
    var threads: [workers.len]std.Thread = undefined;
    for (&threads, &workers) |*thread, *worker| {
        thread.* = try std.Thread.spawn(.{}, Worker.run, .{worker});
    }
    for (threads) |thread| thread.join();
    for (workers) |worker| try worker.outcome;
    try pair.a.expect("SELECT n FROM t", "200"); // 4 times 20 + 30
}

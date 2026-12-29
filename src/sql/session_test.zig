//! Several sessions on one database: what each of them sees, who waits for whom, and what a
//! ROLLBACK takes back.

const std = @import("std");
const engine = @import("engine.zig");
const Database = engine.Database;
const BTree = @import("../storage/btree.zig").BTree;
const GIN = @import("../storage/gin_index.zig").GIN;
const Session = @import("answer_test.zig").Session;
const pages_mod = @import("../storage/pages.zig");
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

test "FOR UPDATE keeps everybody else from changing anything until COMMIT" {
    var pair = try Pair.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20)",
    });
    defer pair.deinit();
    // One finds its row through an index, and one reads the table.
    for ([_][]const u8{ "id = 1", "n = 10", "id = 1 AND n < 50" }) |condition| {
        try pair.a.run("BEGIN");
        const locking = try std.fmt.allocPrint(
            allocator,
            "SELECT n FROM t WHERE {s} FOR UPDATE",
            .{condition},
        );
        defer allocator.free(locking);
        try pair.a.expect(locking, "10");
        try pair.b.expectError(error.LockConflict, "UPDATE t SET n = 11 WHERE id = 1");
        try pair.b.expect("SELECT n FROM t WHERE id = 1", "10");
        try pair.a.run("COMMIT");
        try pair.b.run("UPDATE t SET n = 11 WHERE id = 1");
        try pair.b.run("UPDATE t SET n = 10 WHERE id = 1");
    }
}

test "FOR UPDATE in a query inside of the statement locks as well" {
    var pair = try Pair.init(&.{ "CREATE TABLE t (n INTEGER)", "INSERT INTO t VALUES (1)" });
    defer pair.deinit();
    const statements = [_][]const u8{
        "SELECT * FROM (SELECT n FROM t FOR UPDATE) q",
        "WITH w AS (SELECT n FROM t FOR SHARE) SELECT * FROM w",
        "SELECT (SELECT n FROM t FOR UPDATE NOWAIT)",
        "SELECT 1 WHERE EXISTS (SELECT 1 FROM t FOR UPDATE SKIP LOCKED)",
    };
    for (statements, 0..) |locking, i| {
        errdefer std.log.err("{s}", .{locking});
        try pair.a.run("BEGIN");
        try pair.a.expect(locking, "1");
        try pair.b.expectError(error.LockConflict, "UPDATE t SET n = 2");
        try pair.a.run("COMMIT");

        try pair.b.run("BEGIN");
        try pair.b.run("UPDATE t SET n = 2");
        pair.a.db.lock_timeout_ms = if (i == 2) 60_000 else 20;
        try pair.a.run("BEGIN");
        try pair.a.expectError(error.LockConflict, locking);
        try pair.a.run("ROLLBACK");
        try pair.b.run("ROLLBACK");
    }
}

test "NOWAIT fails at once, and SKIP LOCKED finds nothing" {
    var pair = try Pair.init(&.{ "CREATE TABLE t (n INTEGER)", "INSERT INTO t VALUES (1), (2)" });
    defer pair.deinit();
    pair.b.db.lock_timeout_ms = 60_000; // The test would not end if NOWAIT did not work.
    try pair.a.run("BEGIN");
    try pair.a.run("UPDATE t SET n = 3 WHERE n = 1");
    try pair.b.run("BEGIN");
    try pair.b.expectError(error.LockConflict, "SELECT n FROM t FOR UPDATE NOWAIT");
    try pair.b.expectError(error.LockConflict, "SELECT n FROM t FOR SHARE NOWAIT");
    pair.b.db.lock_timeout_ms = 20;
    try pair.b.expect("SELECT n FROM t FOR UPDATE SKIP LOCKED", "");
    try pair.b.expect("SELECT n FROM t ORDER BY n", "1;2"); // The transaction goes on.

    try pair.a.run("COMMIT");
    try pair.b.expect("SELECT n FROM t ORDER BY n FOR UPDATE SKIP LOCKED", "2;3");
    try pair.b.expect("SELECT n FROM t ORDER BY n FOR UPDATE NOWAIT", "2;3");
    try pair.b.run("COMMIT");
}

test "a session of a database in memory" {
    var a: Session = .{ .db = try Database.open(io, allocator, ":memory:", .{}) };
    var b: Session = .{
        .db = try a.db.openSession(allocator, .{ .lock_timeout_ms = 20 }),
    };
    {
        defer a.deinit();
        try a.run("CREATE TABLE t (n INTEGER)");
        try a.run("BEGIN");
        try a.run("INSERT INTO t VALUES (1)");
        try b.expect("SELECT count(*) FROM t", "0");
        try b.expectError(error.LockConflict, "INSERT INTO t VALUES (2)");
        try a.run("COMMIT");
        try b.expect("SELECT n FROM t", "1");
        try b.run("SET work_mem = '1MB'");
        try a.expect("SHOW work_mem", "4MB");
    }
    // The first one is gone, and the database is still there.
    defer b.deinit();
    try b.run("INSERT INTO t VALUES (2)");
    try b.expect("SELECT count(*) FROM t", "2");
}

test "each session knows the last number that it has taken from a sequence" {
    var a: Session = try .init(&.{ "CREATE SEQUENCE s", "CREATE TABLE t (id SERIAL, v INTEGER)" });
    defer a.deinit();
    var b: Session = .{ .db = try a.db.openSession(allocator, .{ .lock_timeout_ms = 20 }) };
    defer b.deinit();
    try a.expect("SELECT nextval('s')", "1");
    try b.expectError(error.InvalidArgument, "SELECT currval('s')");
    try b.expectError(error.InvalidArgument, "SELECT lastval()");
    try b.expect("SELECT nextval('s')", "2");
    try b.expect("INSERT INTO t (v) VALUES (0) RETURNING id", "1");
    try a.expect("SELECT currval('s'), lastval()", "1|1");
    try b.expect("SELECT currval('s'), lastval()", "2|1");

    // A transaction that has taken a number is the only one that does. It stays taken.
    try a.run("BEGIN");
    try a.expect("SELECT nextval('s')", "3");
    try b.expectError(error.LockConflict, "SELECT nextval('s')");
    try b.expect("SELECT currval('s')", "2");
    try a.run("ROLLBACK");
    try b.expect("SELECT nextval('s')", "4");

    // A transaction with an older view of the database takes none, as it changes nothing else.
    try a.run("BEGIN");
    try b.run("BEGIN ISOLATION LEVEL REPEATABLE READ");
    try b.expect("SELECT count(*) FROM t", "1");
    try a.expect("SELECT nextval('s')", "5");
    try a.run("COMMIT");
    try b.expectError(error.SerializationFailure, "SELECT nextval('s')");
    try b.run("ROLLBACK");
    try b.expect("SELECT nextval('s')", "6");
}

test "a session of a file that is open exclusively" {
    var pair = try Pair.init(&.{});
    defer pair.deinit();
    const path = try std.fmt.allocPrint(allocator, "{s}-2", .{pair.path});
    defer allocator.free(path);
    var a: Session = .{ .db = try Database.open(io, allocator, path, .{ .wal_mode = false }) };
    var b: Session = .{ .db = try a.db.openSession(allocator, .{}) };
    {
        defer b.deinit();
        try a.run("CREATE TABLE t (n INTEGER)");
        a.deinit();
        try b.run("INSERT INTO t VALUES (1)");
        try std.testing.expectError(error.FileLocked, Database.open(io, allocator, path, .{}));
    }
    var c: Session = .{ .db = try Database.open(io, allocator, path, .{ .wal_mode = false }) };
    defer c.deinit();
    try c.expect("SELECT n FROM t", "1");
}

test "the rows of a result in a transaction do not change with later statements" {
    const later = [_][]const u8{
        "DELETE FROM t",
        "UPDATE t SET v = 'new'",
        "UPDATE t SET id = id + 1000",
        "INSERT INTO t SELECT id + 5000, v FROM t",
        "TRUNCATE t",
        "ALTER TABLE t DROP COLUMN v",
        "DROP TABLE t",
        "ROLLBACK TO a",
    };
    for (later) |sql| {
        errdefer std.log.err("{s}", .{sql});
        var a: Session = try .init(&.{"CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)"});
        defer a.deinit();
        try a.run("BEGIN");
        try a.run("SAVEPOINT a");
        try a.run("INSERT INTO t SELECT generate_series, 'old' FROM generate_series(1, 1000)");
        var result = try a.db.exec("SELECT id, v FROM t");
        defer result.close(allocator);
        for (1..3) |expected| try expectNext(&result, @intCast(expected));
        try a.run(sql);
        for (3..1001) |expected| {
            errdefer std.log.err("row {d}", .{expected});
            var row = (try result.rows.?.next()) orelse return error.NoRow;
            defer row.deinit();
            try std.testing.expectEqual(@as(i64, @intCast(expected)), row.values[0].integer);
            try std.testing.expectEqualStrings("old", row.values[1].text);
        }
        try std.testing.expectEqual(null, try result.rows.?.next());
        try a.run("ROLLBACK");
    }
}

test "a transaction that can only read refuses every change" {
    var a: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1)",
    });
    defer a.deinit();
    const refused = [_][]const u8{
        "INSERT INTO t VALUES (2)",
        "UPDATE t SET id = 3",
        "DELETE FROM t",
        "TRUNCATE t",
        "CREATE TABLE u (id INTEGER)",
        "ALTER TABLE t ADD COLUMN x INTEGER",
        "CREATE INDEX i ON t (id)",
        "DROP TABLE t",
        "SELECT id FROM t FOR UPDATE",
    };
    try a.run("BEGIN READ ONLY");
    for (refused) |sql| try a.expectError(error.ReadOnlyTransaction, sql);
    try a.expect("SELECT id FROM t", "1");
    try a.expectError(error.TransactionInProgress, "SET transaction_read_only = off");
    try a.run("COMMIT");

    // Without a transaction, SELECT ... FOR UPDATE locks nothing.
    try a.run("SET default_transaction_read_only = on");
    for (refused[0 .. refused.len - 1]) |sql| try a.expectError(error.ReadOnlyTransaction, sql);
    try a.expect("SHOW transaction_read_only", "on");
    try a.run("BEGIN READ WRITE");
    try a.run("INSERT INTO t VALUES (2)");
    try a.run("COMMIT");
    try a.run("RESET default_transaction_read_only");
    try a.run("DELETE FROM t WHERE id = 1");
    try a.expect("SELECT id FROM t", "2");
}

test "lock_timeout is how long a session waits" {
    var pair = try Pair.init(&.{"CREATE TABLE t (id INTEGER)"});
    defer pair.deinit();
    const a, const b = .{ &pair.a, &pair.b };
    try std.testing.expectEqual(20, b.db.lock_timeout_ms); // From `OpenOptions`.
    try b.expect("SHOW lock_timeout", "20ms");
    try b.run("SET lock_timeout = '1min'");
    try b.expect("SELECT 1", "1");
    try std.testing.expectEqual(60_000, b.db.lock_timeout_ms);
    try std.testing.expectEqual(20, a.db.lock_timeout_ms);

    try a.run("BEGIN");
    try a.run("INSERT INTO t VALUES (1)");
    try b.run("BEGIN");
    try b.run("SET LOCAL lock_timeout = 1");
    try b.expectError(error.LockConflict, "INSERT INTO t VALUES (2)");
    try b.run("ROLLBACK");
    try a.run("COMMIT");
    try b.run("INSERT INTO t VALUES (2)");
    try std.testing.expectEqual(60_000, b.db.lock_timeout_ms);
    try b.run("SET lock_timeout = 0"); // No limit.
    try b.run("INSERT INTO t VALUES (3)");
    try std.testing.expectEqual(std.math.maxInt(u32), b.db.lock_timeout_ms);
}

test "the isolation level of the next transactions" {
    var a: Session = try .init(&.{});
    defer a.deinit();
    try a.run("SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL SERIALIZABLE");
    try a.expect("SHOW transaction_isolation", "serializable");
    try a.run("BEGIN ISOLATION LEVEL REPEATABLE READ");
    try a.expect("SHOW TRANSACTION ISOLATION LEVEL", "repeatable read");
    try a.run("SET TRANSACTION ISOLATION LEVEL READ UNCOMMITTED");
    try std.testing.expectEqual(null, a.db.current_txn.?.lease);
    try a.expect("SHOW transaction_isolation", "read committed");
    try a.run("SET transaction_isolation TO 'repeatable read'");
    try std.testing.expect(a.db.current_txn.?.lease != null);
    try a.run("COMMIT");
    try a.run("BEGIN");
    try std.testing.expectEqual(.serializable, a.db.current_txn.?.isolation);
    try a.run("COMMIT");
}

test "a table that is dropped stays whole for a session that reads it" {
    var pair = try Pair.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)",
        "INSERT INTO t SELECT generate_series, 'old' FROM generate_series(1, 1000)",
    });
    defer pair.deinit();
    var result = try pair.a.db.exec("SELECT id, v FROM t");
    defer result.close(allocator);
    try expectNext(&result, 1);

    try pair.b.run("DROP TABLE t");
    // The new table gets the pages of the old one.
    const page_count = (try pair.b.db.storage.facts(io)).page_count;
    try pair.b.run("CREATE TABLE u (id INTEGER PRIMARY KEY, v TEXT)");
    try pair.b.run("INSERT INTO u SELECT generate_series, 'new' FROM generate_series(1, 1000)");
    try std.testing.expectEqual(page_count, (try pair.b.db.storage.facts(io)).page_count);

    for (2..1001) |expected| {
        errdefer std.log.err("row {d}", .{expected});
        var row = (try result.rows.?.next()) orelse return error.NoRow;
        defer row.deinit();
        try std.testing.expectEqual(@as(i64, @intCast(expected)), row.values[0].integer);
        try std.testing.expectEqualStrings("old", row.values[1].text);
    }
    try std.testing.expectEqual(null, try result.rows.?.next());
}

test "the pages of what is dropped or written anew are used again" {
    var a: Session = try .init(&.{});
    defer a.deinit();
    const round = [_][]const u8{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT UNIQUE, long TEXT, tags INTEGER[])",
        "CREATE INDEX by_tags ON t USING gin (tags)",
        "INSERT INTO t SELECT generate_series, 'v' || generate_series, repeat('x', 9000), " ++
            "ARRAY[1, 2] FROM generate_series(1, 300)",
        "CREATE INDEX by_long ON t (long)",
        "REINDEX TABLE t",
        "UPDATE t SET long = repeat('y', 20000) WHERE id < 20",
        "UPDATE t SET long = NULL WHERE id < 10",
        "DELETE FROM t WHERE id > 100",
        "ALTER TABLE t ADD COLUMN k INTEGER DEFAULT 7",
        "ALTER TABLE t DROP COLUMN long",
        "TRUNCATE t",
        "INSERT INTO t SELECT generate_series, 'v', ARRAY[3], 8 FROM generate_series(1, 1)",
        "DROP INDEX by_tags",
        "DROP TABLE t",
    };
    for (round) |sql| {
        errdefer std.log.err("{s}", .{sql});
        try a.run(sql);
        try expectNoLostPages(&a.db);
    }
}

/// Every page that is in use belongs to a tree.
fn expectNoLostPages(db: *Database) !void {
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    var schema: BTree = .init(db.pages, pages_mod.schema_root_id);
    // Three more: two of the store, and the one with what is known about the file.
    var count: usize = 3 + (try schema.listPages(arena.allocator())).len;
    for (try db.catalog.listTables(arena.allocator())) |name| {
        const table = try db.catalog.getTable(name);
        defer table.deinit(allocator);
        var rows: BTree = .init(db.pages, table.data_root_page_id);
        count += (try rows.listPages(arena.allocator())).len;
        for (table.indexes) |index| {
            var tree: BTree = .init(db.pages, index.root_page_id);
            const page_ids = if (index.gin_opclass == .none)
                try tree.listPages(arena.allocator())
            else
                try GIN.listPages(db.pages, arena.allocator(), index.root_page_id);
            count += page_ids.len;
        }
    }
    const facts = try db.storage.facts(io);
    try std.testing.expectEqual(facts.page_count - facts.free_page_count, count);
}

test "a prepared statement and open rows have their columns whatever else runs" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)",
        "INSERT INTO t VALUES (1, 'a'), (2, 'b')",
        "CREATE VIEW v AS SELECT id AS number, name AS word FROM t",
        "CREATE TABLE other (nm TEXT, ie INTEGER, word TEXT)",
        "INSERT INTO other VALUES ('x', 1, 'y')",
    });
    defer session.deinit();
    const others = [_][]const u8{
        "SELECT a.word, a.* FROM other a, other b, other c",
        "UPDATE other SET ie = 2",
        "SELECT * FROM other",
    };
    for ([_][2][]const u8{
        .{ "SELECT * FROM t WHERE id > 0", "1|a;2|b" },
        .{ "SELECT * FROM t ORDER BY id DESC", "2|b;1|a" },
        .{ "SELECT *, 1 AS one FROM t ORDER BY name", "1|a|1;2|b|1" },
        .{ "SELECT * FROM v ORDER BY number DESC", "2|b;1|a" },
        .{ "SELECT * FROM t JOIN v ON id = number ORDER BY id", "1|a|1|a;2|b|2|b" },
        .{ "UPDATE t SET name = name WHERE id = 2 RETURNING *", "2|b" },
    }) |case| {
        errdefer std.debug.print("{s}\n", .{case[0]});
        var prepared = try session.db.prepare(allocator, case[0]);
        defer prepared.close();
        for (others) |sql| try session.run(sql);
        var result = try prepared.execute();
        defer result.close(allocator);
        var found: std.Io.Writer.Allocating = .init(allocator);
        defer found.deinit();
        while (try result.rows.?.next()) |next| {
            var row = next;
            defer row.deinit();
            for (row.values, 0..) |value, i| {
                if (i > 0) try found.writer.writeByte('|');
                switch (value) {
                    .integer => |number| try found.writer.print("{d}", .{number}),
                    else => try found.writer.writeAll(value.text),
                }
            }
            try found.writer.writeByte(';');
            for (others) |sql| try session.run(sql);
        }
        try std.testing.expectEqualStrings(case[1], std.mem.trimEnd(u8, found.written(), ";"));
    }
}

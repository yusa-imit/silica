//! Advisory locks in statements, checked against the answers of PostgreSQL 16. How sessions wait
//! for each other is in `src/tx/advisory_lock.zig`.

const std = @import("std");

const Session = @import("answer_test.zig").Session;

/// Two sessions of a database.
const Pair = struct {
    a: Session,
    b: Session,

    fn init(statements: []const []const u8) !Pair {
        var a: Session = try .init(statements);
        errdefer a.deinit();
        const b: Session = .{ .db = try a.db.openSession(std.testing.allocator, .{}) };
        return .{ .a = a, .b = b };
    }

    fn deinit(self: *Pair) void {
        self.b.deinit();
        self.a.deinit();
    }
};

test "the functions for advisory locks" {
    var pair = try Pair.init(&.{});
    defer pair.deinit();
    const a, const b = .{ &pair.a, &pair.b };
    // `void` is an empty text here.
    try a.expect("SELECT pg_advisory_lock(1) = ''", "t");
    try b.expect("SELECT pg_try_advisory_lock(1), pg_try_advisory_lock_shared(1)", "f|f");
    try b.expect("SELECT pg_advisory_unlock(1)", "f");
    try a.expect("SELECT pg_try_advisory_lock(1), pg_advisory_unlock(1)", "t|t");
    try b.expect("SELECT pg_try_advisory_lock(1)", "f");
    try a.expect("SELECT pg_advisory_unlock(1), pg_advisory_unlock(1)", "t|f");
    try b.expect("SELECT pg_try_advisory_lock(1)", "t");

    // One number is not the same lock as two.
    try a.expect("SELECT pg_try_advisory_lock(0, 1), pg_try_advisory_lock('1')", "t|f");
    try a.expect("SELECT pg_try_advisory_lock_shared(-2), pg_advisory_unlock(-2)", "t|f");
    try b.expect("SELECT pg_advisory_lock_shared(-2) = ''", "t");
    try b.expect("SELECT pg_advisory_unlock_all() = ''", "t");
    try b.expect("SELECT pg_try_advisory_lock(-2)", "f");
    try a.expect("SELECT pg_advisory_unlock_shared(-2), pg_try_advisory_lock(1)", "t|t");
    try a.expect("SELECT pg_try_advisory_lock(NULL), pg_advisory_lock(1, NULL)", "NULL|NULL");
    try a.expectError(error.TypeError, "SELECT pg_advisory_lock(1.5)");
    try a.expectError(error.ValueOutOfRange, "SELECT pg_advisory_lock(1, 3000000000)");

    try a.run("DISCARD ALL");
    try b.expect("SELECT pg_try_advisory_lock(0, 1), pg_try_advisory_lock(1)", "t|t");
}

test "an advisory lock of a transaction ends with it" {
    var pair = try Pair.init(&.{"CREATE TABLE t (id INTEGER PRIMARY KEY)"});
    defer pair.deinit();
    const a, const b = .{ &pair.a, &pair.b };
    const attempt = "SELECT pg_try_advisory_xact_lock(1)";
    const other = "SELECT pg_try_advisory_xact_lock_shared(2)";
    // Without BEGIN, it ends with the statement.
    try a.expect(attempt, "t");
    try b.expect(attempt, "t");
    for ([_][]const u8{ "COMMIT", "ROLLBACK" }) |end| {
        try a.run("BEGIN");
        try a.expect("SELECT pg_advisory_xact_lock(1) = '', pg_advisory_unlock(1)", "t|f");
        try b.expect(attempt, "f");
        try a.run("SAVEPOINT s");
        try a.expect("SELECT pg_advisory_xact_lock(2) = ''", "t");
        try a.expect("SELECT pg_advisory_lock(3) = ''", "t");
        try b.expect(other, "f");
        try a.run("ROLLBACK TO s");
        try b.expect(other, "t");
        try b.expect(attempt, "f");
        try a.run(end);
        try b.expect(attempt, "t");
        // Nothing takes back what the session has.
        try b.expect("SELECT pg_try_advisory_lock(3)", "f");
    }
    // An error ends the transaction, although it still has to say so.
    try a.run("BEGIN");
    try a.run("INSERT INTO t VALUES (1)");
    try a.expect("SELECT pg_advisory_xact_lock(1) = ''", "t");
    try b.expect(attempt, "f");
    try a.run("ROLLBACK");
    try b.expect(attempt, "t");
    // Each statement that changes something has a transaction too.
    try a.run("INSERT INTO t SELECT 1 WHERE pg_advisory_xact_lock(1) = ''");
    try b.expect(attempt, "t");
}

test "a session that ends gives its advisory locks back" {
    var pair = try Pair.init(&.{});
    defer pair.a.deinit();
    try pair.b.expect("SELECT pg_advisory_lock(1) = ''", "t");
    try pair.a.expect("SELECT pg_try_advisory_lock(1)", "f");
    pair.b.deinit();
    try pair.a.expect("SELECT pg_try_advisory_lock(1)", "t");
}

test "how long a session waits for an advisory lock" {
    var pair = try Pair.init(&.{"CREATE TABLE t (id INTEGER)"});
    defer pair.deinit();
    const a, const b = .{ &pair.a, &pair.b };
    const take = "SELECT pg_advisory_lock(1) = ''";
    try std.testing.expect(b.db.advisoryTimeout() == .none);
    try a.expect(take, "t");
    try b.run("SET lock_timeout = 1");
    const failure = try b.failureOf(take);
    try std.testing.expectEqualStrings("55P03", failure.sqlstate);
    try std.testing.expectEqualStrings("another session has the advisory lock", failure.message);
    try b.run("SET lock_timeout = 0");
    try b.expect("SELECT 1", "1");
    try std.testing.expect(b.db.advisoryTimeout() == .none);

    // One that holds back others does not wait forever.
    try b.run("RESET lock_timeout");
    try b.run("BEGIN");
    try b.expect("SELECT 1", "1");
    try std.testing.expect(b.db.advisoryTimeout() == .none);
    try b.run("INSERT INTO t VALUES (1)");
    try std.testing.expect(b.db.advisoryTimeout() == .duration);
    try b.run("COMMIT");
}

test "pg_locks has the advisory locks of all sessions" {
    var pair = try Pair.init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (7)",
    });
    defer pair.deinit();
    const a, const b = .{ &pair.a, &pair.b };
    const list = "SELECT classid, objid, objsubid, mode, granted, pid = pg_backend_pid() " ++
        "FROM pg_locks WHERE locktype = 'advisory' ORDER BY 1, 2";
    try a.expect(list, "");
    try a.expect("SELECT pg_advisory_lock(3000000000), pg_advisory_lock_shared(5, -1)", "|");
    try b.expect("SELECT pg_advisory_lock(-1)", "");
    const locks = "0|3000000000|1|ExclusiveLock|t|t;5|4294967295|2|ShareLock|t|t;" ++
        "4294967295|4294967295|1|ExclusiveLock|t|f";
    try a.expect(list, locks);
    try a.run("BEGIN");
    // That is the turn to write in the whole database, as an INSERT has it, and not on the row.
    try a.expect("SELECT id FROM t FOR UPDATE", "7");
    const others = "SELECT locktype, mode, granted, relation IS NULL FROM pg_catalog.pg_locks " ++
        "WHERE locktype <> 'advisory'";
    try b.expect(others, "transactionid|ExclusiveLock|t|t");
    try a.run("COMMIT");
    try b.expect(others, "");
}

test "the hash of a name for an advisory lock" {
    var session = try Session.init(&.{});
    defer session.deinit();
    try session.expect("SELECT hashtext('abc'), hashtext(NULL)", "-785388649|NULL");
    try session.expect("SELECT hashtextextended('abc', 0)", "-6747756470228489321");
    try session.expect("SELECT pg_try_advisory_lock(hashtext('migrations'))", "t");
}

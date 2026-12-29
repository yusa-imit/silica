//! What a session keeps of the rows that it has locked. One session writes at a time, so another
//! one cannot be in the way of a row, and only pg_locks and the end of the transaction look at it.

const std = @import("std");
const testing = std.testing;

const Session = @import("answer_test.zig").Session;

const tables = [_][]const u8{
    "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
    "INSERT INTO t SELECT i, i FROM generate_series(1, 3000) i",
    "CREATE TABLE single (n INTEGER)",
    "INSERT INTO single VALUES (7)",
};

test "a statement that writes rows keeps no locks on them" {
    var session: Session = try .init(&tables);
    defer session.deinit();
    const locks = &session.db.lock_manager;
    try testing.expectEqual(0, locks.row_locks.capacity());
    try session.run("BEGIN");
    try session.run("INSERT INTO t VALUES (3001, 1)");
    try session.run("UPDATE t SET n = n + 1");
    try session.run("DELETE FROM t WHERE id > 2000");
    try session.run("MERGE INTO t USING (SELECT 1 AS i) s ON t.id = s.i " ++
        "WHEN MATCHED THEN UPDATE SET n = 0");
    try testing.expectEqual(0, locks.activeRowLockCount());
    try session.expect("SELECT count(*) FROM pg_locks WHERE locktype = 'tuple'", "0");
    try session.run("COMMIT");
    try session.expect("SELECT count(*), sum(n) FROM t", "2000|2002998");
}

test "the locks of FOR UPDATE leave nothing behind" {
    var session: Session = try .init(&tables);
    defer session.deinit();
    const locks = &session.db.lock_manager;
    for ([_][]const u8{ "COMMIT", "ROLLBACK" }) |end| {
        try session.run("BEGIN");
        try session.expect("SELECT count(*) FROM (SELECT id FROM t FOR UPDATE) q", "3000");
        try testing.expectEqual(3000, locks.activeRowLockCount());
        try session.run(end);
        try testing.expectEqual(0, locks.activeRowLockCount());
        try testing.expectEqual(0, locks.row_locks.capacity());

        try session.run("BEGIN");
        try session.expect("SELECT n FROM single FOR UPDATE", "7");
        try testing.expectEqual(1, locks.activeRowLockCount());
        try session.run(end);
        try testing.expectEqual(0, locks.activeRowLockCount());
    }
    // The end of the session frees those of an open transaction.
    try session.run("BEGIN");
    try session.expect("SELECT n FROM single FOR UPDATE", "7");
}

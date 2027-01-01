//! `pg_stat_activity`, checked against the answers of PostgreSQL 16. What the clients of a server
//! see in it is in `tests/server/clients.py`.

const std = @import("std");

const Session = @import("answer_test.zig").Session;

test "what a session does, for itself and for others" {
    var a: Session = try .init(&.{"CREATE TABLE t (id INTEGER PRIMARY KEY)"});
    defer a.deinit();
    var b: Session = .{ .db = try a.db.openSession(std.testing.allocator, .{}) };
    defer b.deinit();

    try a.expect(
        "SELECT state, xact_start = now(), query_start >= backend_start, " ++
            "state_change = query_start, usename = current_user, datname = current_database(), " ++
            "wait_event, client_addr, client_port, backend_type, leader_pid " ++
            "FROM pg_stat_activity WHERE pid = pg_backend_pid()",
        "active|t|t|t|t|t|NULL|NULL|-1|client backend|NULL",
    );
    const own = "SELECT query FROM pg_stat_activity WHERE state = 'active'";
    try a.expect(own, own);

    const other = "SELECT state, query, xact_start IS NULL, state_change >= query_start " ++
        "FROM pg_catalog.pg_stat_activity WHERE pid <> pg_backend_pid()";
    try a.expect(other, "idle||t|NULL");
    try b.run("INSERT INTO t VALUES (1), (2), (3)");
    try a.expect(other, "idle|INSERT INTO t VALUES (1), (2), (3)|t|t");
    try b.expectError(error.DivisionByZero, "SELECT 1 / 0");
    try a.expect(other, "idle|SELECT 1 / 0|t|t");
    try b.run("BEGIN");
    try a.expect(other, "idle in transaction|BEGIN|f|t");
    try b.expect("SELECT count(*) FROM t", "3");
    try a.expect(other, "idle in transaction|SELECT count(*) FROM t|f|t");
    try b.run("COMMIT");
    try a.expect(other, "idle|COMMIT|t|t");
}

test "a session is busy until its rows are read" {
    var a: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2)",
    });
    defer a.deinit();
    var b: Session = .{ .db = try a.db.openSession(std.testing.allocator, .{}) };
    defer b.deinit();
    const state = "SELECT state FROM pg_stat_activity WHERE pid <> pg_backend_pid()";
    {
        var result = try b.db.execSQL("SELECT id FROM t");
        defer result.close(b.db.allocator);
        try a.expect(state, "active");
        var row = (try result.rows.?.next()).?;
        row.deinit();
        try a.expect(state, "active");
    }
    try a.expect(state, "idle");
}

test "the name of the program, and the end of a session" {
    var a: Session = try .init(&.{});
    defer a.deinit();
    const names = "SELECT application_name FROM pg_stat_activity WHERE pid <> pg_backend_pid()";
    {
        var b: Session = .{ .db = try a.db.openSession(std.testing.allocator, .{}) };
        defer b.deinit();
        try a.expect(names, "");
        try b.run("SET application_name = 'import'");
        try a.expect(names, "import");
        try b.run("BEGIN");
        try b.run("SET LOCAL application_name = 'part two'");
        try a.expect(names, "part two");
        try b.run("ROLLBACK");
        try a.expect(names, "import");
        // The names of the views and of their columns are as in PostgreSQL.
        try b.expect(
            "SELECT relkind, relnatts FROM pg_class WHERE relname = 'pg_stat_activity'",
            "v|22",
        );
    }
    try a.expect(names, "");
    try a.expect("SELECT count(*) FROM pg_stat_activity", "1");
}

const gpa = std.testing.allocator;
const io = std.testing.io;

/// `watcher` waits until another session does.
fn awaitWait(watcher: *Session) !void {
    for (0..5000) |_| {
        const count = try watcher.answerOf("SELECT count(*) FROM pg_locks WHERE NOT granted");
        defer gpa.free(count);
        if (std.mem.eql(u8, count, "1")) return;
        try io.sleep(.fromMilliseconds(1), .awake);
    }
    return error.NobodyWaits;
}

/// After the one of the PostgreSQL wiki, which many tools have.
const blocking_query =
    \\SELECT w.pid = (SELECT max(pid) FROM pg_stat_activity), ws.query, hs.query,
    \\    pg_blocking_pids(w.pid) = ARRAY[h.pid]
    \\FROM pg_catalog.pg_locks w
    \\JOIN pg_catalog.pg_stat_activity ws ON ws.pid = w.pid
    \\JOIN pg_catalog.pg_locks h ON h.locktype = w.locktype
    \\    AND h.database IS NOT DISTINCT FROM w.database
    \\    AND h.relation IS NOT DISTINCT FROM w.relation
    \\    AND h.virtualxid IS NOT DISTINCT FROM w.virtualxid
    \\    AND h.transactionid IS NOT DISTINCT FROM w.transactionid
    \\    AND h.classid IS NOT DISTINCT FROM w.classid
    \\    AND h.objid IS NOT DISTINCT FROM w.objid
    \\    AND h.objsubid IS NOT DISTINCT FROM w.objsubid AND h.pid <> w.pid
    \\JOIN pg_catalog.pg_stat_activity hs ON hs.pid = h.pid
    \\WHERE NOT w.granted AND h.granted
;

test "who waits for whom" {
    var a: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO t VALUES (1, 0), (2, 0)",
    });
    defer a.deinit();
    var b: Session = .{ .db = try a.db.openSession(gpa, .{}) };
    defer b.deinit();
    var c: Session = .{ .db = try a.db.openSession(gpa, .{}) };
    defer c.deinit();
    const locks = "SELECT locktype, mode, granted, transactionid IS NULL, waitstart <= " ++
        "clock_timestamp() FROM pg_locks ORDER BY granted";
    const writers = "SELECT count(backend_xid) FROM pg_stat_activity";

    try b.run("BEGIN");
    try a.expect(writers, "0");
    try b.run("UPDATE t SET n = 1 WHERE id = 1");
    try a.expect(writers, "1");
    try a.expect(locks, "transactionid|ExclusiveLock|t|f|NULL");
    const change = "UPDATE t SET n = 2 WHERE id = 2";
    var changing = try io.concurrent(Session.run, .{ &c, change });
    try awaitWait(&a);
    try a.expect(locks, "transactionid|ShareLock|f|f|t;transactionid|ExclusiveLock|t|f|NULL");
    try a.expect(blocking_query, "t|" ++ change ++ "|UPDATE t SET n = 1 WHERE id = 1|t");
    try b.run("COMMIT");
    try changing.await(io);
    try a.expect(writers, "0");
    try a.expect("SELECT count(*) FROM pg_locks", "0");
    try a.expect("SELECT pg_blocking_pids(pg_backend_pid()), pg_blocking_pids(-1)", "{}|{}");

    // The same for an advisory lock
    try b.expect("SELECT pg_advisory_lock(7)", "");
    var locking = try io.concurrent(Session.expect, .{ &c, "SELECT pg_advisory_lock(7)", "" });
    try awaitWait(&a);
    const ask = "SELECT pg_advisory_lock(7)";
    try a.expect(blocking_query, "t|" ++ ask ++ "|" ++ ask ++ "|t");
    try b.expect("SELECT pg_advisory_unlock(7)", "t");
    try locking.await(io);
}

test "a circle of an advisory lock and a change is an error at once" {
    var a: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO t VALUES (1, 0)",
    });
    defer a.deinit();
    var b: Session = .{ .db = try a.db.openSession(gpa, .{}) };
    defer b.deinit();
    var c: Session = .{ .db = try a.db.openSession(gpa, .{}) };
    defer c.deinit();
    for ([_]*Session{ &b, &c }) |session| try session.run("SET lock_timeout = 0");
    const change = "UPDATE t SET n = n + 1";
    const lock = "SELECT pg_advisory_lock(7)";

    // The one that wants to change something comes last
    try b.expect(lock, "");
    try c.run("BEGIN");
    try c.run(change);
    var locking = try io.concurrent(Session.expect, .{ &c, lock, "" });
    try awaitWait(&a);
    try b.expectError(error.DeadlockDetected, change);
    try b.expect("SELECT pg_advisory_unlock(7)", "t");
    try locking.await(io);

    // The one that wants the lock does. It goes to `b` when the transaction has failed.
    var changing = try io.concurrent(Session.run, .{ &b, change });
    try awaitWait(&a);
    try c.expect("SELECT pg_advisory_unlock(7)", "t");
    try a.expect(lock, "");
    try c.run("COMMIT");
    try changing.await(io);
    try a.expect("SELECT deadlocks FROM pg_stat_database", "1");
    try a.expect("SELECT n FROM t", "2");
}

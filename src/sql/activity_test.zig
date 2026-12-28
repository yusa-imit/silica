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

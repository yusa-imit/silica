//! Statements that are prepared once and run many times, while the tables, the settings and the
//! roles that their plans rest on change.

const std = @import("std");
const engine = @import("engine.zig");
const Database = engine.Database;
const Value = @import("executor.zig").Value;
const Session = @import("answer_test.zig").Session;
const allocator = std.testing.allocator;
const io = std.testing.io;

/// A session on a file, so that another one can change what a statement rests on.
const Pair = struct {
    tmp: std.testing.TmpDir,
    path: []const u8,
    a: Session,
    b: Session,

    const options: engine.OpenOptions = .{ .exclusive = false, .lock_timeout_ms = 20 };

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

const Prepared = struct {
    statement: engine.PreparedStatement,

    fn init(session: *Session, sql: []const u8, values: []const Value) !Prepared {
        var statement = try session.db.prepare(allocator, sql);
        errdefer statement.close();
        for (values, 0..) |value, i| try statement.bind(i, value);
        return .{ .statement = statement };
    }

    fn deinit(self: *Prepared) void {
        self.statement.close();
    }

    /// `plan` says whether it runs with the plan that it has.
    fn expect(self: *Prepared, plan: enum { kept, new }, answer: []const u8) !void {
        const before = self.statement.shared;
        var result = try self.statement.execute();
        defer result.close(allocator);
        // The old plan goes after the new one is there, so it cannot have the same address.
        try std.testing.expectEqual(plan == .kept, before == self.statement.shared);
        try expectRows(&result, answer);
    }

    fn expectError(self: *Prepared, sqlstate: []const u8) !void {
        var result = self.statement.execute() catch |err| {
            const failure = self.statement.db.failure(err);
            return std.testing.expectEqualStrings(sqlstate, failure.sqlstate);
        };
        result.close(allocator);
        return error.MissingError;
    }
};

fn expectRows(result: *engine.QueryResult, answer: []const u8) !void {
    var found: std.Io.Writer.Allocating = .init(allocator);
    defer found.deinit();
    if (result.rows) |rows| while (try rows.next()) |next| {
        var row = next;
        defer row.deinit();
        if (found.written().len > 0) try found.writer.writeByte(';');
        for (row.values, 0..) |value, i| {
            if (i > 0) try found.writer.writeByte('|');
            switch (value) {
                .null_value => try found.writer.writeAll("NULL"),
                .integer => |number| try found.writer.print("{d}", .{number}),
                .text => |text| try found.writer.writeAll(text),
                else => try found.writer.print("a {t}", .{value}),
            }
        }
    };
    try std.testing.expectEqualStrings(answer, found.written());
}

test "a plan stays until somebody changes what it rests on" {
    var pair: Pair = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)",
        "CREATE SEQUENCE s",
        "INSERT INTO t VALUES (1, 'a'), (2, 'b')",
    });
    defer pair.deinit();
    const a, const b = .{ &pair.a, &pair.b };
    var rows: Prepared = try .init(a, "SELECT * FROM t WHERE id >= $1 ORDER BY id", &.{
        .{ .integer = 2 },
    });
    defer rows.deinit();
    var add: Prepared = try .init(a, "INSERT INTO t (id) VALUES ($1)", &.{.{ .integer = 9 }});
    defer add.deinit();

    try rows.expect(.kept, "2|b");
    // Rows are no definitions, and neither is the number of a sequence.
    try b.run("INSERT INTO t VALUES (3, 'c')");
    try b.run("SELECT nextval('s')");
    try a.run("UPDATE t SET v = 'd' WHERE id = 2");
    try rows.expect(.kept, "2|d;3|c");
    try rows.statement.bind(0, .{ .integer = 3 });
    try rows.expect(.kept, "3|c");

    for ([_]*Session{ b, a }) |other| {
        try other.run("ALTER TABLE t ADD COLUMN n INTEGER DEFAULT 5");
        try rows.expect(.new, "3|c|5");
        try rows.expect(.kept, "3|c|5");
        try add.expect(.new, "");
        try a.expect("SELECT * FROM t WHERE id = 9", "9|NULL|5");
        try a.run("DELETE FROM t WHERE id = 9");
        try other.run("ALTER TABLE t DROP COLUMN n");
        try rows.expect(.new, "3|c");
        try add.expect(.new, "");
        try a.expect("SELECT * FROM t WHERE id = 9", "9|NULL");
        try a.run("DELETE FROM t WHERE id = 9");
    }

    try b.run("DROP TABLE t");
    try rows.expectError("42P01");
    try add.expectError("42P01");
    try b.run("CREATE TABLE t (v TEXT, id INTEGER)");
    try add.expect(.new, "");
    try rows.expect(.new, "NULL|9");
    try rows.expect(.kept, "NULL|9");
}

test "a plan in a transaction that changes tables" {
    var pair: Pair = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)",
        "INSERT INTO t VALUES (1, 'a')",
    });
    defer pair.deinit();
    const a, const b = .{ &pair.a, &pair.b };
    var rows: Prepared = try .init(a, "SELECT * FROM t WHERE id = $1", &.{.{ .integer = 1 }});
    defer rows.deinit();
    var own: Prepared = try .init(b, "SELECT * FROM t WHERE id = $1", &.{.{ .integer = 1 }});
    defer own.deinit();

    try a.run("BEGIN");
    try rows.expect(.kept, "1|a");
    try a.run("ALTER TABLE t ADD COLUMN n INTEGER DEFAULT 7");
    try rows.expect(.new, "1|a|7");
    try rows.expect(.kept, "1|a|7");
    try own.expect(.kept, "1|a");
    try a.run("SAVEPOINT p");
    try a.run("ALTER TABLE t DROP COLUMN v");
    try rows.expect(.new, "1|7");
    try a.run("ROLLBACK TO p");
    try rows.expect(.new, "1|a|7");
    try a.run("ROLLBACK");
    try rows.expect(.new, "1|a");

    try a.run("BEGIN");
    try a.run("ALTER TABLE t ADD COLUMN n INTEGER DEFAULT 8");
    try rows.expect(.new, "1|a|8");
    try a.run("COMMIT");
    try own.expect(.new, "1|a|8");
    var result = try rows.statement.execute();
    defer result.close(allocator);
    try expectRows(&result, "1|a|8");
}

test "a plan that begins to write" {
    var pair: Pair = try .init(&.{
        "CREATE SEQUENCE s",
        "CREATE VIEW w AS SELECT 0 AS n",
        "CREATE TABLE log (n INTEGER)",
        \\CREATE FUNCTION f() RETURNS INTEGER LANGUAGE sql AS 'INSERT INTO log VALUES (1)
        \\  RETURNING n'
        ,
    });
    defer pair.deinit();
    const a, const b = .{ &pair.a, &pair.b };
    var rows: Prepared = try .init(a, "SELECT n + $1 FROM w", &.{.{ .integer = 10 }});
    defer rows.deinit();
    try rows.expect(.kept, "10");
    try b.run("CREATE OR REPLACE VIEW w AS SELECT nextval('s')::INTEGER AS n");
    try rows.expect(.new, "11");
    try rows.expect(.kept, "12");
    try b.run("CREATE OR REPLACE VIEW w AS SELECT f() AS n");
    try rows.expect(.new, "11");
    try b.expect("SELECT count(*) FROM log", "1");
    try b.expect("SELECT nextval('s')::INTEGER", "3");
}

test "a plan follows the settings and the role" {
    var session: Session = try .init(&.{
        "CREATE SCHEMA one",
        "CREATE SCHEMA two",
        "CREATE TABLE one.t (id INTEGER, who TEXT)",
        "CREATE TABLE two.t (id INTEGER)",
        "INSERT INTO one.t VALUES (1, 'ann'), (2, 'bob')",
        "INSERT INTO two.t VALUES (3)",
        "ALTER TABLE one.t ENABLE ROW LEVEL SECURITY",
        "CREATE POLICY p ON one.t USING (who = current_user)",
        "CREATE ROLE ann",
        "CREATE ROLE bob",
        "GRANT USAGE ON SCHEMA one, two TO ann, bob",
        "GRANT SELECT ON one.t TO ann, bob",
        "SET search_path = one",
        "SET ROLE ann",
    });
    defer session.deinit();
    var rows: Prepared = try .init(&session, "SELECT id FROM t WHERE id > $1", &.{
        .{ .integer = 0 },
    });
    defer rows.deinit();
    try rows.expect(.kept, "1");
    try session.run("SET ROLE bob");
    try rows.expect(.new, "2");
    try session.run("SET search_path = two");
    try rows.expectError("42501");
    try session.run("RESET ROLE");
    try rows.expect(.new, "3");
    try session.run("SET search_path = one");
    try session.run("REVOKE SELECT ON one.t FROM bob");
    try session.run("SET ROLE bob");
    try rows.expectError("42501");
    try session.run("SET ROLE ann");
    try rows.expect(.new, "1");
    try rows.expect(.kept, "1");
}

test "rows of a plan that is no longer the one of its statement" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)",
        "INSERT INTO t SELECT g, 'v' || g FROM generate_series(1, 5) g",
    });
    defer session.deinit();
    var statement = try session.db.prepare(allocator, "SELECT v || $1 FROM t WHERE id > $2 - 0");
    var is_open = true;
    defer if (is_open) statement.close();
    try statement.bind(0, .{ .text = "!" });
    try statement.bind(1, .{ .integer = 3 });
    var first = try statement.execute();
    defer first.close(allocator);
    var row = (try first.rows.?.next()).?;
    defer row.deinit();
    try std.testing.expectEqualStrings("v4!", row.values[0].text);

    try session.run("CREATE INDEX ON t (v)");
    try statement.bind(0, .{ .text = "?" });
    var second = try statement.execute();
    defer second.close(allocator);
    statement.close();
    is_open = false;
    try expectRows(&second, "v4?;v5?");
    try expectRows(&first, "v5!");
}

test "a statement that would need another plan can leave it to its caller" {
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1)",
    });
    defer session.deinit();
    var rows: Prepared = try .init(&session, "SELECT * FROM t WHERE id = $1", &.{
        .{ .integer = 1 },
    });
    defer rows.deinit();
    {
        var result = (try rows.statement.executeIfCurrent()).?;
        defer result.close(allocator);
        try expectRows(&result, "1");
    }
    try session.run("ALTER TABLE t ADD COLUMN n INTEGER");
    try std.testing.expectEqual(null, try rows.statement.executeIfCurrent());
    try std.testing.expectEqual(null, session.db.current_txn);
    try std.testing.expectEqual(null, session.db.statement);
    try session.run("BEGIN");
    try std.testing.expectEqual(null, try rows.statement.executeIfCurrent());
    try rows.expect(.new, "1|NULL");
    try session.run("ALTER TABLE t DROP COLUMN n");
    try std.testing.expectEqual(null, try rows.statement.executeIfCurrent());
    try session.expect("SELECT * FROM t", "1");
    session.db.failTransaction();
    try std.testing.expectError(error.TransactionError, rows.statement.executeIfCurrent());
    try session.run("ROLLBACK");
    try rows.expect(.kept, "1|NULL");
}

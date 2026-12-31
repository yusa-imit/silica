//! Queries through the protocol handlers of `Connection`, from one client and from many threads,
//! each with a session of its own as in `silica server`.
//!
//! The clients read the response from memory, so the tests need no socket.

const std = @import("std");
const silica = @import("silica");
const Connection = @import("connection.zig").Connection;
const Database = silica.engine.Database;

test {
    _ = @import("archiver.zig");
    _ = @import("group.zig");
    _ = @import("listener.zig");
    _ = @import("login.zig");
    _ = @import("options.zig");
    _ = @import("protocol_test.zig");
    _ = @import("server.zig");
    _ = @import("session.zig");
    _ = @import("settings_file.zig");
    _ = @import("search_format.zig");
    _ = @import("statement.zig");
    _ = @import("value_test.zig");
    _ = @import("wire.zig");
    _ = @import("wire_fuzz.zig");
}

/// Count the messages of one type in a response, by walking the length prefixes.
fn countMessages(response: []const u8, message_type: u8) !usize {
    var count: usize = 0;
    var offset: usize = 0;
    while (offset < response.len) {
        if (response.len - offset < 5) return error.TestTruncatedResponse;
        if (response[offset] == message_type) count += 1;
        const length = std.mem.readInt(i32, response[offset + 1 ..][0..4], .big);
        offset += 1 + @as(usize, @intCast(length));
    }
    try std.testing.expectEqual(response.len, offset);
    return count;
}

/// A database with table `u` of `Client.rows` rows and an empty table `w`.
const Fixture = struct {
    tmp: std.testing.TmpDir,
    db: Database,

    fn init(target: *Fixture) !void {
        const allocator = std.testing.allocator;
        target.tmp = std.testing.tmpDir(.{});
        errdefer target.tmp.cleanup();

        const dir_path = try target.tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
        defer allocator.free(dir_path);

        const db_path = try std.fmt.allocPrint(allocator, "{s}/query.db", .{dir_path});
        defer allocator.free(db_path);

        target.db = try Database.open(std.testing.io, allocator, db_path, .{});
        errdefer target.db.close();

        _ = try target.db.execSQL("CREATE TABLE u (id INTEGER PRIMARY KEY, name TEXT)");
        _ = try target.db.execSQL("CREATE TABLE w (id INTEGER PRIMARY KEY, name TEXT)");
        var sql_buf: [128]u8 = undefined;
        for (0..Client.rows) |i| {
            _ = try target.db.execSQL(try std.fmt.bufPrint(
                &sql_buf,
                "INSERT INTO u VALUES ({d}, 'user{d}')",
                .{ i, i },
            ));
        }
    }

    fn deinit(self: *Fixture) void {
        self.db.close();
        self.tmp.cleanup();
    }
};

/// One client with its own session on the database that all share.
const Client = struct {
    db: *Database,
    client_index: usize,
    failures: *std.atomic.Value(u32),

    const clients = 20;
    const rounds = 3;
    const rows = 300;

    fn run(self: Client) void {
        self.sendQueries() catch |err| {
            std.debug.print("client {d}: {t}\n", .{ self.client_index, err });
            _ = self.failures.fetchAdd(1, .release);
        };
    }

    fn sendQueries(self: Client) !void {
        var client: TestClient = try .init(self.db);
        defer client.deinit();
        for (0..rounds) |round| {
            try std.testing.expectEqual(rows, try client.query("SELECT * FROM u"));

            client.response.clearRetainingCapacity();
            try sendPreparedQuery(&client.conn, &client.response.writer);
            const answer = client.response.written();
            try std.testing.expectEqual(100, try countMessages(answer, 'D'));

            var sql_buf: [128]u8 = undefined;
            const id = 1000 + self.client_index * rounds + round;
            _ = try client.query(try std.fmt.bufPrint(
                &sql_buf,
                "INSERT INTO w VALUES ({d}, 'written by {d}')",
                .{ id, self.client_index },
            ));
        }
    }

    fn sendPreparedQuery(conn: *Connection, writer: *std.Io.Writer) !void {
        try conn.handleClose('S', "s", writer);
        try conn.handleParse(.{
            .statement_name = "s",
            .query = "SELECT * FROM u WHERE id < ?",
            .param_types = &.{20},
        }, writer);
        try conn.handleDescribe('S', "s", writer);
        try conn.handleBind(.{
            .portal_name = "p",
            .statement_name = "s",
            .param_formats = &.{},
            .param_values = &.{"100"},
            .result_formats = &.{},
        }, writer);
        try conn.handleExecute("p", 0, writer);
        try conn.handleSync(writer);
    }
};

test "a prepared query with a parameter filters rows" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();

    var client: TestClient = try .init(&fixture.db);
    defer client.deinit();
    try Client.sendPreparedQuery(&client.conn, &client.response.writer);
    try std.testing.expectEqual(100, try countMessages(client.response.written(), 'D'));
}

test "concurrent connections read and write one database" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();

    var failures = std.atomic.Value(u32).init(0);
    var threads: [Client.clients]std.Thread = undefined;
    for (&threads, 0..) |*thread, i| {
        const client: Client = .{ .db = &fixture.db, .client_index = i, .failures = &failures };
        thread.* = try std.Thread.spawn(.{}, Client.run, .{client});
    }
    for (threads) |thread| thread.join();
    try std.testing.expectEqual(0, failures.load(.acquire));

    // No write got lost.
    var client: TestClient = try .init(&fixture.db);
    defer client.deinit();
    const row_count = Client.clients * Client.rounds;
    try std.testing.expectEqual(row_count, try client.query("SELECT * FROM w"));
}

/// A connection and the last answer to it.
const TestClient = struct {
    session: *Database,
    conn: Connection,
    response: std.Io.Writer.Allocating,

    const allocator = std.testing.allocator;

    fn init(db: *Database) !TestClient {
        const session = try allocator.create(Database);
        errdefer allocator.destroy(session);
        session.* = try db.openSession(allocator, .{ .lock_timeout_ms = 60_000 });
        errdefer session.close();
        return .{
            .session = session,
            .conn = try .init(allocator, session, "user", "db"),
            .response = .init(allocator),
        };
    }

    fn deinit(self: *TestClient) void {
        self.response.deinit();
        self.conn.deinit();
        self.session.close();
        allocator.destroy(self.session);
    }

    /// Run a statement without an error, and return how many rows came back.
    fn query(self: *TestClient, sql: []const u8) !usize {
        self.response.clearRetainingCapacity();
        try self.conn.handleSimpleQuery(.{ .query = sql }, &self.response.writer);
        try std.testing.expectEqual(0, try countMessages(self.response.written(), 'E'));
        return countMessages(self.response.written(), 'D');
    }

    /// The transaction status that ends every answer.
    fn status(self: *TestClient) u8 {
        const response = self.response.written();
        return response[response.len - 1];
    }
};

test "nobody waits to read, whatever others are doing" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();
    var a: TestClient = try .init(&fixture.db);
    defer a.deinit();
    var b: TestClient = try .init(&fixture.db);
    defer b.deinit();
    b.session.lock_timeout_ms = 0;

    _ = try a.query("BEGIN");
    _ = try a.query("DELETE FROM u WHERE id >= 10");
    _ = try a.query("CREATE TABLE x (n INTEGER)");
    try std.testing.expectEqual(10, try a.query("SELECT * FROM u"));
    try std.testing.expectEqual(Client.rows, try b.query("SELECT * FROM u"));
    b.response.clearRetainingCapacity();
    try Client.sendPreparedQuery(&b.conn, &b.response.writer);
    try std.testing.expectEqual(100, try countMessages(b.response.written(), 'D'));

    // Two transactions side by side.
    _ = try b.query("BEGIN ISOLATION LEVEL REPEATABLE READ");
    try std.testing.expectEqual(Client.rows, try b.query("SELECT * FROM u"));
    _ = try a.query("COMMIT");
    try std.testing.expectEqual(Client.rows, try b.query("SELECT * FROM u"));
    _ = try b.query("COMMIT");
    try std.testing.expectEqual(10, try b.query("SELECT * FROM u"));
    _ = try b.query("INSERT INTO x VALUES (1)");
}

test "a transaction belongs to the connection that began it" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();
    var a: TestClient = try .init(&fixture.db);
    defer a.deinit();
    var b: TestClient = try .init(&fixture.db);
    defer b.deinit();

    _ = try a.query("BEGIN");
    try std.testing.expectEqual('T', a.status());
    _ = try a.query("INSERT INTO w VALUES (1, 'a')");

    // Neither INSERT may join the transaction of `a`. It never ends here, so both give up.
    b.session.lock_timeout_ms = 20;
    const insert = "INSERT INTO w VALUES (2, 'b')";
    b.response.clearRetainingCapacity();
    try b.conn.handleSimpleQuery(.{ .query = insert }, &b.response.writer);
    try std.testing.expect(std.mem.find(u8, b.response.written(), "55P03") != null);
    try std.testing.expectEqual('I', b.status());
    b.response.clearRetainingCapacity();
    try b.conn.handleParse(
        .{ .statement_name = "s", .query = insert, .param_types = &.{} },
        &b.response.writer,
    );
    try b.conn.handleBind(.{
        .portal_name = "p",
        .statement_name = "s",
        .param_formats = &.{},
        .param_values = &.{},
        .result_formats = &.{},
    }, &b.response.writer);
    try b.conn.handleExecute("p", 0, &b.response.writer);
    try std.testing.expect(std.mem.find(u8, b.response.written(), "55P03") != null);

    _ = try a.query("ROLLBACK");
    try std.testing.expectEqual('I', a.status());
    _ = try b.query(insert);
    try std.testing.expectEqual(1, try a.query("SELECT * FROM w"));
}

test "a transaction ends with its connection" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();
    {
        var gone: TestClient = try .init(&fixture.db);
        defer gone.deinit();
        _ = try gone.query("BEGIN");
        _ = try gone.query("INSERT INTO w VALUES (1, 'gone')");
    }
    var client: TestClient = try .init(&fixture.db);
    defer client.deinit();
    try std.testing.expectEqual(0, try client.query("SELECT * FROM w"));
    _ = try client.query("INSERT INTO w VALUES (2, 'stays')");
    try std.testing.expectEqual(null, fixture.db.current_txn);
}

/// Adds 1 to a number again and again, each time in a transaction that reads it first.
const Counter = struct {
    db: *Database,
    failures: *std.atomic.Value(u32),

    const clients = 8;
    const rounds = 20;

    fn run(self: Counter) void {
        self.count() catch |err| {
            std.debug.print("counter: {t}\n", .{err});
            _ = self.failures.fetchAdd(1, .release);
        };
    }

    fn count(self: Counter) !void {
        var client: TestClient = try .init(self.db);
        defer client.deinit();
        for (0..rounds) |_| {
            _ = try client.query("BEGIN");
            _ = try client.query("UPDATE u SET id = id + 1000 WHERE id % 1000 = 7");
            _ = try client.query("COMMIT");
        }
    }
};

test "transactions of concurrent connections do not mix" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();

    var failures = std.atomic.Value(u32).init(0);
    var threads: [Counter.clients]std.Thread = undefined;
    for (&threads) |*thread| {
        const counter: Counter = .{ .db = &fixture.db, .failures = &failures };
        thread.* = try std.Thread.spawn(.{}, Counter.run, .{counter});
    }
    for (threads) |thread| thread.join();
    try std.testing.expectEqual(0, failures.load(.acquire));

    var client: TestClient = try .init(&fixture.db);
    defer client.deinit();
    try std.testing.expectEqual(1, try client.query("SELECT * FROM u WHERE id = 160007"));
}

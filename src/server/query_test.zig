//! Queries through the protocol handlers of `Connection`, from one client and from many threads
//! that share a `Database` as in `silica server` (issue #194).
//!
//! The clients read the response from memory, so the tests need no socket. `Connection` comes in
//! as a module of its own: the tests inside `connection.zig` are not part of any test run yet,
//! because some of them do not compile.

const std = @import("std");
const silica = @import("silica");
const Connection = @import("connection").Connection;
const Database = silica.engine.Database;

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

/// One client with its own connection to the database that all share.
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
        const allocator = std.testing.allocator;
        var conn = try Connection.init(allocator, self.db, "user", "db");
        defer conn.deinit();
        var response: std.Io.Writer.Allocating = .init(allocator);
        defer response.deinit();

        for (0..rounds) |round| {
            response.clearRetainingCapacity();
            try conn.handleSimpleQuery(.{ .query = "SELECT * FROM u" }, &response.writer);
            try std.testing.expectEqual(rows, try countMessages(response.written(), 'D'));

            response.clearRetainingCapacity();
            try sendPreparedQuery(&conn, &response.writer);
            try std.testing.expectEqual(100, try countMessages(response.written(), 'D'));

            response.clearRetainingCapacity();
            var sql_buf: [128]u8 = undefined;
            const id = 1000 + self.client_index * rounds + round;
            try conn.handleSimpleQuery(.{ .query = try std.fmt.bufPrint(
                &sql_buf,
                "INSERT INTO w VALUES ({d}, 'written by {d}')",
                .{ id, self.client_index },
            ) }, &response.writer);
            const errors = try countMessages(response.written(), 'E');
            try std.testing.expectEqual(0, errors);
        }
    }

    fn sendPreparedQuery(conn: *Connection, writer: *std.Io.Writer) !void {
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
    }
};

test "a prepared query with a parameter filters rows" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();

    var conn = try Connection.init(std.testing.allocator, &fixture.db, "user", "db");
    defer conn.deinit();
    var response: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer response.deinit();

    try Client.sendPreparedQuery(&conn, &response.writer);
    try std.testing.expectEqual(100, try countMessages(response.written(), 'D'));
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
    var conn = try Connection.init(std.testing.allocator, &fixture.db, "user", "db");
    defer conn.deinit();
    var response: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer response.deinit();
    try conn.handleSimpleQuery(.{ .query = "SELECT * FROM w" }, &response.writer);
    try std.testing.expectEqual(
        Client.clients * Client.rounds,
        try countMessages(response.written(), 'D'),
    );
}

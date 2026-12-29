//! A client of PostgreSQL for the tests that run servers as processes of their own. It gives up
//! after a while, as a server may have been stopped in the middle of an answer.
//!
//! Only the simple protocol, without a password.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const Failure = struct {
    sqlstate: []const u8,
    message: []const u8,
};

pub const Row = []const ?[]const u8;

/// Everything up to ReadyForQuery.
pub const Reply = struct {
    /// Of all statements of the query.
    rows: []const Row,
    failure: ?Failure,

    pub fn number(self: *const Reply, row: usize, column: usize) !i64 {
        return std.fmt.parseInt(i64, self.rows[row][column] orelse return error.IsNull, 10);
    }
};

pub const Client = struct {
    io: Io,
    gpa: Allocator,
    stream: Io.net.Stream,
    timeout: Io.Timeout,
    /// What has arrived and belongs to no reply yet starts at `start`.
    buffer: std.ArrayList(u8) = .empty,
    start: usize = 0,
    /// Whether the server has said last that another one takes changes.
    is_standby: bool = false,

    pub fn open(gpa: Allocator, io: Io, port: u16, timeout_ms: u32) !Client {
        const address: Io.net.IpAddress = .{ .ip4 = .loopback(port) };
        var self: Client = .{
            .io = io,
            .gpa = gpa,
            .stream = try address.connect(io, .{ .mode = .stream }),
            .timeout = .{ .duration = .{
                .raw = .fromMilliseconds(timeout_ms),
                .clock = .awake,
            } },
        };
        errdefer self.close();
        const settings = "user\x00test\x00database\x00test\x00\x00";
        var startup: [8 + settings.len]u8 = undefined;
        std.mem.writeInt(u32, startup[0..4], startup.len, .big);
        std.mem.writeInt(u32, startup[4..8], 3 << 16, .big);
        startup[8..].* = settings.*;
        try self.write(&startup);
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const greeting = try self.receive(arena.allocator());
        if (greeting.failure != null) return error.Refused;
        return self;
    }

    pub fn close(self: *Client) void {
        self.stream.close(self.io);
        self.buffer.deinit(self.gpa);
    }

    fn write(self: *Client, bytes: []const u8) !void {
        var writer = self.stream.writer(self.io, &.{});
        writer.interface.writeAll(bytes) catch return writer.err.?;
    }

    pub fn send(self: *Client, sql: []const u8) !void {
        const bytes = try self.gpa.alloc(u8, 5 + sql.len + 1);
        defer self.gpa.free(bytes);
        bytes[0] = 'Q';
        std.mem.writeInt(u32, bytes[1..5], @intCast(bytes.len - 1), .big);
        @memcpy(bytes[5..][0..sql.len], sql);
        bytes[bytes.len - 1] = 0;
        try self.write(bytes);
    }

    /// The reply is in `arena`.
    pub fn ask(self: *Client, arena: Allocator, sql: []const u8) !Reply {
        try self.send(sql);
        return self.receive(arena);
    }

    pub fn receive(self: *Client, arena: Allocator) !Reply {
        const deadline = self.timeout.toDeadline(self.io);
        var rows: std.ArrayList(Row) = .empty;
        var failure: ?Failure = null;
        while (true) {
            const message = try self.receiveMessage(arena, deadline);
            var reader: Io.Reader = .fixed(message.bytes);
            switch (message.type) {
                'Z' => return .{ .rows = rows.items, .failure = failure },
                'D' => try rows.append(arena, try readRow(arena, &reader)),
                'E' => failure = failure orelse try readFailure(&reader),
                'S' => {
                    const name = try reader.takeSentinel(0);
                    const value = try reader.takeSentinel(0);
                    if (std.mem.eql(u8, name, "in_hot_standby")) {
                        self.is_standby = std.mem.eql(u8, value, "on");
                    }
                },
                'A', 'C', 'I', 'K', 'N', 'R', 'T' => {},
                else => return error.InvalidReply,
            }
        }
    }

    const Message = struct { type: u8, bytes: []const u8 };

    fn receiveMessage(self: *Client, arena: Allocator, deadline: Io.Timeout) !Message {
        if (self.start == self.buffer.items.len) {
            self.buffer.clearRetainingCapacity();
            self.start = 0;
        }
        while (true) {
            const rest = self.buffer.items[self.start..];
            if (rest.len >= 5) {
                const len = std.mem.readInt(u32, rest[1..5], .big);
                if (len < 4 or len > 1 << 30) return error.InvalidReply;
                if (rest.len > len) {
                    self.start += len + 1;
                    return .{ .type = rest[0], .bytes = try arena.dupe(u8, rest[5 .. len + 1]) };
                }
            }
            try self.receiveMore(deadline);
        }
    }

    fn receiveMore(self: *Client, deadline: Io.Timeout) !void {
        try self.buffer.ensureUnusedCapacity(self.gpa, 64 * 1024);
        var data = [_][]u8{self.buffer.unusedCapacitySlice()};
        const operation: Io.Operation = .{
            .net_read = .{ .socket_handle = self.stream.socket.handle, .data = &data },
        };
        const result = try self.io.operateTimeout(operation, deadline);
        const len = (try result.net_read).data_len;
        if (len == 0) return error.Disconnected;
        self.buffer.items.len += len;
    }

    fn readRow(arena: Allocator, reader: *Io.Reader) !Row {
        const row = try arena.alloc(?[]const u8, try reader.takeInt(u16, .big));
        for (row) |*value| {
            const len = try reader.takeInt(i32, .big);
            value.* = if (len < 0) null else try reader.take(@intCast(len));
        }
        return row;
    }

    fn readFailure(reader: *Io.Reader) !Failure {
        var failure: Failure = .{ .sqlstate = "", .message = "" };
        while (true) {
            const field = try reader.takeByte();
            if (field == 0) return failure;
            const text = try reader.takeSentinel(0);
            switch (field) {
                'C' => failure.sqlstate = text,
                'M' => failure.message = text,
                else => {},
            }
        }
    }
};

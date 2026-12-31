//! A client of PostgreSQL for the tests that run servers as processes of their own. It gives up
//! after a while, as a server may have been stopped in the middle of an answer.
//!
//! Only the simple protocol, without a password.

const std = @import("std");
const Connection = @import("synod_failures").Connection;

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
    connection: Connection,
    /// Whether the server has said last that another one takes changes.
    is_standby: bool = false,

    pub fn open(gpa: Allocator, io: Io, port: u16, timeout_ms: u32) !Client {
        var self: Client = .{ .connection = try .open(gpa, io, port, timeout_ms) };
        errdefer self.close();
        const settings = "user\x00test\x00database\x00test\x00\x00";
        var startup: [8 + settings.len]u8 = undefined;
        std.mem.writeInt(u32, startup[0..4], startup.len, .big);
        std.mem.writeInt(u32, startup[4..8], 3 << 16, .big);
        startup[8..].* = settings.*;
        try self.connection.send(&startup);
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const greeting = try self.receive(arena.allocator());
        if (greeting.failure != null) return error.Refused;
        return self;
    }

    pub fn close(self: *Client) void {
        self.connection.close();
    }

    pub fn send(self: *Client, sql: []const u8) !void {
        const gpa = self.connection.gpa;
        const bytes = try gpa.alloc(u8, 5 + sql.len + 1);
        defer gpa.free(bytes);
        bytes[0] = 'Q';
        std.mem.writeInt(u32, bytes[1..5], @intCast(bytes.len - 1), .big);
        @memcpy(bytes[5..][0..sql.len], sql);
        bytes[bytes.len - 1] = 0;
        try self.connection.send(bytes);
    }

    /// The reply is in `arena`.
    pub fn ask(self: *Client, arena: Allocator, sql: []const u8) !Reply {
        try self.send(sql);
        return self.receive(arena);
    }

    pub fn receive(self: *Client, arena: Allocator) !Reply {
        const deadline = self.connection.deadline();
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
        while (true) {
            const arrived = self.connection.arrived();
            if (arrived.len >= 5) {
                const len = std.mem.readInt(u32, arrived[1..5], .big);
                if (len < 4 or len > 1 << 30) return error.InvalidReply;
                if (arrived.len > len) {
                    self.connection.take(len + 1);
                    const bytes = try arena.dupe(u8, arrived[5 .. len + 1]);
                    return .{ .type = arrived[0], .bytes = bytes };
                }
            }
            try self.connection.more(deadline);
        }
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

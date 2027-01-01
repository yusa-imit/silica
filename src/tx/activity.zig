//! What a session is doing, for the others to see in `pg_stat_activity`.
//!
//! Thread-safety: the thread of the session changes it, and any other one can `read` it.

const std = @import("std");
const Io = std.Io;
const assert = std.debug.assert;

/// Who gives a session its statements.
pub const Kind = enum {
    /// The program that has opened the database.
    program,
    /// A client of the server.
    client,
    /// Nobody: the server keeps it for itself.
    server,
};

pub const State = enum {
    active,
    idle,
    idle_in_transaction,
    /// A statement of the transaction has failed.
    idle_in_failed_transaction,
};

/// What a statement waits for.
pub const Wait = enum {
    /// The transaction of another session that changes something.
    turn,
    advisory_lock,
    /// The end of `pg_sleep`.
    sleep,
};

pub const Facts = struct {
    kind: Kind = .program,
    state: State = .idle,
    wait: ?Wait = null,
    wait_began_at: ?i64 = null,
    /// The number of its transaction, while that changes something. One session at a time has one,
    /// and the others wait for their turn.
    transaction: ?u64 = null,
    /// The name that the client has given, and its place. Empty without a client.
    user: Text(64) = .{},
    address: Text(64) = .{},
    port: u16 = 0,
    application: Text(64) = .{},
    /// The statement that runs, or the last one. PostgreSQL also keeps this much of it.
    query: Text(1024) = .{},
    // Moments, in microseconds since 1970.
    began_at: i64,
    transaction_began_at: ?i64 = null,
    query_began_at: ?i64 = null,
    state_began_at: i64,
    // How long the session was in these states before, in microseconds.
    active_micros: i64 = 0,
    idle_in_transaction_micros: i64 = 0,

    fn go(self: *Facts, state: State, now: i64) void {
        const time = @max(now - self.state_began_at, 0);
        switch (self.state) {
            .active => self.active_micros += time,
            .idle => {},
            .idle_in_transaction,
            .idle_in_failed_transaction,
            => self.idle_in_transaction_micros += time,
        }
        self.state = state;
        self.state_began_at = now;
    }
};

pub const Activity = struct {
    mutex: Io.Mutex = .init,
    facts: Facts,

    pub fn init(io: Io) Activity {
        const now = nowIn(io);
        return .{ .facts = .{ .began_at = now, .state_began_at = now } };
    }

    pub fn read(self: *Activity, io: Io) Facts {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.facts;
    }

    pub fn setClient(self: *Activity, io: Io, user: []const u8, address: Io.net.IpAddress) void {
        var buffer: [64]u8 = undefined;
        const host = hostOf(&buffer, address);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.facts.kind = .client;
        self.facts.user.set(user);
        self.facts.address.set(host);
        self.facts.port = address.getPort();
    }

    pub fn setServer(self: *Activity, io: Io) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.facts.kind = .server;
    }

    pub fn setApplication(self: *Activity, io: Io, name: []const u8) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.facts.application.set(name);
    }

    pub fn beginQuery(self: *Activity, io: Io, text: []const u8) void {
        const now = nowIn(io);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const facts = &self.facts;
        facts.query.set(text);
        facts.query_began_at = now;
        facts.go(.active, now);
    }

    pub fn beginTransaction(self: *Activity, io: Io, moment: i64) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.facts.transaction_began_at = moment;
    }

    /// The session has nothing to do until its next query.
    pub fn rest(self: *Activity, io: Io, state: State) void {
        assert(state != .active);
        const now = nowIn(io);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const facts = &self.facts;
        assert(facts.wait == null);
        facts.go(state, now);
        if (state == .idle) facts.transaction_began_at = null;
    }

    pub fn setWait(self: *Activity, io: Io, wait: ?Wait) void {
        const now = if (wait == null) null else nowIn(io);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.facts.wait = wait;
        self.facts.wait_began_at = now;
    }

    /// Null when the changes are over.
    pub fn setTransaction(self: *Activity, io: Io, number: ?u64) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.facts.transaction = number;
    }
};

fn nowIn(io: Io) i64 {
    return Io.Clock.real.now(io).toMicroseconds();
}

/// An address without its port.
fn hostOf(buffer: *[64]u8, address: Io.net.IpAddress) []const u8 {
    var writer: Io.Writer = .fixed(buffer);
    // An address that is too long would stay without its end.
    writer.print("{f}", .{address}) catch {};
    const text = writer.buffered();
    const end = std.mem.findScalarLast(u8, text, ':') orelse text.len;
    return std.mem.trim(u8, text[0..end], "[]");
}

/// A copy of a text, as much of it as there is room for.
fn Text(comptime size: usize) type {
    return struct {
        buffer: [size]u8 = undefined,
        len: usize = 0,

        const Self = @This();

        fn set(self: *Self, text: []const u8) void {
            var len = @min(text.len, size);
            // Half of a character is none.
            if (len < text.len) while (len > 0 and text[len] & 0xc0 == 0x80) {
                len -= 1;
            };
            @memcpy(self.buffer[0..len], text[0..len]);
            self.len = len;
        }

        pub fn slice(self: *const Self) []const u8 {
            return self.buffer[0..self.len];
        }
    };
}

const testing = std.testing;

test "a session goes from query to query" {
    const io = testing.io;
    var activity: Activity = .init(io);
    activity.beginTransaction(io, 5);
    activity.beginQuery(io, "SELECT 1");
    var facts = activity.read(io);
    try testing.expectEqual(.active, facts.state);
    try testing.expectEqualStrings("SELECT 1", facts.query.slice());
    try testing.expectEqual(5, facts.transaction_began_at);
    try testing.expectEqual(facts.query_began_at, facts.state_began_at);

    activity.rest(io, .idle_in_transaction);
    facts = activity.read(io);
    try testing.expectEqual(.idle_in_transaction, facts.state);
    try testing.expectEqual(5, facts.transaction_began_at);
    try testing.expect(facts.state_began_at >= facts.query_began_at.?);

    activity.rest(io, .idle);
    facts = activity.read(io);
    try testing.expectEqual(null, facts.transaction_began_at);
    try testing.expectEqualStrings("SELECT 1", facts.query.slice());
}

test "a long query is cut between two characters" {
    const io = testing.io;
    var activity: Activity = .init(io);
    var long: [1200]u8 = undefined;
    for (0..long.len / 3) |i| @memcpy(long[i * 3 ..][0..3], "가");
    activity.beginQuery(io, &long);
    const kept = activity.read(io).query;
    try testing.expectEqual(1023, kept.len);
    try testing.expect(std.unicode.utf8ValidateSlice(kept.slice()));
}

test "where a client is" {
    const io = testing.io;
    var activity: Activity = .init(io);
    activity.setClient(io, "alice", try .parse("127.0.0.1", 4711));
    try testing.expectEqualStrings("127.0.0.1", activity.read(io).address.slice());
    try testing.expectEqual(4711, activity.read(io).port);
    activity.setClient(io, "alice", try .parse("::1", 4711));
    try testing.expectEqualStrings("::1", activity.read(io).address.slice());
    try testing.expectEqualStrings("alice", activity.read(io).user.slice());
}

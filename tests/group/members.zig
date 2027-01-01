//! Servers that come into a group and go, as processes: a database that was there before gets two
//! more servers, the first one leaves, and another one takes its place.
//!
//!     group-members SILICA

const std = @import("std");
const failures = @import("synod_failures");
const Client = @import("client.zig").Client;

const Allocator = std.mem.Allocator;
const Io = std.Io;
const nowMs = failures.now_ms;
const patience_ms = 20_000;
/// Longer than a slow machine is busy with a commit of 38 MB: the test wants to know who leads.
const raft_timeout = "2000";
const servers_max = 4;

const Server = struct {
    id: u32,
    port: u16,
    group_port: u16,
    path: []const u8,
    child: ?std.process.Child = null,
};

const Test = struct {
    io: Io,
    arena: Allocator,
    exe: []const u8,
    root: []const u8,
    servers: [servers_max]Server = undefined,

    fn address(self: *Test, id: u32) ![]const u8 {
        const server = &self.servers[id - 1];
        return std.fmt.allocPrint(self.arena, "{d}=127.0.0.1:{d}@{d}", .{
            id, server.port, server.group_port,
        });
    }

    /// `nodes` is null for a server on its own.
    fn arguments(self: *Test, id: u32, nodes: ?[]const u8) ![]const []const u8 {
        const server = &self.servers[id - 1];
        const port = try std.fmt.allocPrint(self.arena, "{d}", .{server.port});
        const alone = [_][]const u8{ self.exe, "server", "--port", port, server.path };
        if (nodes == null) return self.arena.dupe([]const u8, &alone);
        return self.arena.dupe([]const u8, &(alone ++ .{
            "--raft-id",
            try std.fmt.allocPrint(self.arena, "{d}", .{id}),
            "--raft-nodes",
            nodes.?,
            "--raft-timeout",
            raft_timeout,
            "--raft-log-size",
            "16mb",
        }));
    }

    fn start(self: *Test, id: u32, nodes: ?[]const u8) !void {
        const server = &self.servers[id - 1];
        server.child = try std.process.spawn(self.io, .{
            .argv = try self.arguments(id, nodes),
            .stdin = .ignore,
            .stdout = .ignore,
            .stderr = .ignore,
        });
        const start_ms = nowMs(self.io);
        while (nowMs(self.io) - start_ms < patience_ms) {
            var client = self.connect(id) catch {
                try self.io.sleep(.fromMilliseconds(10), .awake);
                continue;
            };
            return client.close();
        }
        return error.NotStarted;
    }

    fn kill(self: *Test, id: u32) !void {
        const server = &self.servers[id - 1];
        try std.posix.kill(server.child.?.id.?, .KILL);
        const term = try server.child.?.wait(self.io);
        server.child = null;
        if (term != .signal) return error.ServerEndedByItself;
    }

    /// The server says why it does not start.
    fn expectRefusal(self: *Test, id: u32, nodes: ?[]const u8, reason: []const u8) !void {
        return self.expectEnd(try self.arguments(id, nodes), 1, reason);
    }

    /// `code`: what the program exits with. `says` is a part of what it prints.
    fn expectEnd(self: *Test, argv: []const []const u8, code: u8, says: []const u8) !void {
        const result = try std.process.run(self.arena, self.io, .{
            .argv = argv,
            .timeout = .{ .duration = .{ .raw = .fromSeconds(10), .clock = .awake } },
        });
        const has_code = result.term == .exited and result.term.exited == code;
        const text = if (code == 0) result.stdout else result.stderr;
        if (has_code and std.mem.find(u8, text, says) != null) return;
        std.debug.print("expected {d} and \"{s}\": {any} {s}{s}\n", .{
            code, says, result.term, result.stdout, result.stderr,
        });
        return error.WrongEnd;
    }

    fn connect(self: *Test, id: u32) !Client {
        return Client.open(self.arena, self.io, self.servers[id - 1].port, patience_ms);
    }

    fn run(self: *Test, id: u32, sql: []const u8) ![]const []const ?[]const u8 {
        var client = try self.connect(id);
        defer client.close();
        const reply = try client.ask(self.arena, sql);
        const failure = reply.failure orelse return reply.rows;
        std.debug.print("{s}: {s} {s}\n", .{ sql, failure.sqlstate, failure.message });
        return error.WrongReply;
    }

    fn expectFailure(self: *Test, id: u32, sqlstate: []const u8, sql: []const u8) !void {
        var client = try self.connect(id);
        defer client.close();
        const reply = try client.ask(self.arena, sql);
        const failure = reply.failure orelse return error.NoFailure;
        if (std.mem.eql(u8, failure.sqlstate, sqlstate)) return;
        std.debug.print("{s}: {s} {s}\n", .{ sql, failure.sqlstate, failure.message });
        return error.WrongReply;
    }

    /// Waits until a query gives one row with this value.
    fn awaitValue(self: *Test, id: u32, sql: []const u8, want: []const u8) !void {
        const start_ms = nowMs(self.io);
        var found: []const u8 = "nothing";
        while (nowMs(self.io) - start_ms < patience_ms) {
            var client = try self.connect(id);
            defer client.close();
            const reply = try client.ask(self.arena, sql);
            if (reply.failure) |failure| {
                found = failure.message;
            } else if (reply.rows.len == 1) {
                found = reply.rows[0][0] orelse "null";
                if (std.mem.eql(u8, found, want)) return;
            }
            try self.io.sleep(.fromMilliseconds(20), .awake);
        }
        std.debug.print("{d}: {s}: {s}, not {s}\n", .{ id, sql, found, want });
        return error.NeverSo;
    }

    /// Waits until server `id` leads and sees `count` voters and nobody else.
    fn awaitVoters(self: *Test, id: u32, count: usize) !void {
        const start_ms = nowMs(self.io);
        while (nowMs(self.io) - start_ms < patience_ms) {
            const rows = try self.run(id, "RAFT STATUS");
            const all = for (rows) |row| {
                if (!std.mem.eql(u8, row[3].?, "voter")) break false;
            } else rows.len == count;
            const leads = for (rows) |row| {
                if (std.mem.eql(u8, row[4].?, "t")) break std.mem.eql(u8, row[2].?, "leader");
            } else false;
            if (all and leads) return;
            try self.io.sleep(.fromMilliseconds(20), .awake);
        }
        return error.NeverSo;
    }

    /// The one of `ids` that leads.
    fn awaitLeader(self: *Test, ids: []const u32) !u32 {
        const start_ms = nowMs(self.io);
        while (nowMs(self.io) - start_ms < patience_ms) {
            for (ids) |id| {
                var client = try self.connect(id);
                defer client.close();
                if (!client.is_standby) return id;
            }
            try self.io.sleep(.fromMilliseconds(20), .awake);
        }
        return error.NoLeader;
    }
};

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.Usage;
    var seed: u64 = undefined;
    io.random(std.mem.asBytes(&seed));
    var self: Test = .{
        .io = io,
        .arena = arena,
        .exe = args[1],
        .root = try std.fmt.allocPrint(arena, ".zig-cache/tmp/members-{x}", .{seed}),
    };
    var listeners: [2 * servers_max]Io.net.Server = undefined;
    for (&listeners) |*listener| listener.* = try failures.server_listen(io);
    for (&self.servers, 0..) |*server, index| {
        const id: u32 = @intCast(index + 1);
        const dir = try std.fmt.allocPrint(arena, "{s}/{d}", .{ self.root, id });
        try Io.Dir.cwd().createDirPath(io, dir);
        server.* = .{
            .id = id,
            .port = listeners[2 * index].socket.address.getPort(),
            .group_port = listeners[2 * index + 1].socket.address.getPort(),
            .path = try std.fmt.allocPrint(arena, "{s}/db", .{dir}),
        };
    }
    for (&listeners) |*listener| listener.deinit(io);
    defer for (&self.servers) |*server| if (server.child) |*child| child.kill(io);
    errdefer std.debug.print("the databases stay in {s}\n", .{self.root});
    try runAll(&self);
    try Io.Dir.cwd().deleteTree(io, self.root);
    std.debug.print("members: ok\n", .{});
}

fn runAll(self: *Test) !void {
    const arena = self.arena;
    const one = try self.address(1);
    const two = try self.address(2);
    const three = try self.address(3);
    const four = try self.address(4);

    // A database that somebody has used without a group
    try self.start(1, null);
    _ = try self.run(1, "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)");
    _ = try self.run(1, "INSERT INTO t VALUES (1, repeat('x', 50000)), (2, 'two'), (3, 'three')");
    _ = try self.run(1, "DELETE FROM t WHERE id = 1"); // So that there are free pages
    try self.expectFailure(1, "55000", "RAFT STATUS");
    try self.kill(1);
    const both = try std.mem.join(arena, ",", &.{ one, two });
    try self.expectRefusal(1, both, "do not have");
    try self.expectRefusal(1, two, "raft-id");

    try self.start(1, one);
    try self.awaitVoters(1, 1);
    try self.awaitValue(1, "SELECT count(*) FROM t", "2");
    _ = try self.run(1, "INSERT INTO t VALUES (4, 'four')");
    try self.kill(1);
    try self.expectRefusal(1, null, "belongs to a server that is one of a group");
    try self.start(1, one);
    try self.awaitVoters(1, 1);

    try self.start(2, try std.fmt.allocPrint(arena, "{s},+{s}", .{ one, two }));
    _ = try self.run(1, try std.fmt.allocPrint(arena, "RAFT ADD '{s}'", .{two}));
    try self.awaitVoters(1, 2);
    try self.start(3, try std.fmt.allocPrint(arena, "{s},{s},+{s}", .{ one, two, three }));
    _ = try self.run(1, try std.fmt.allocPrint(arena, "RAFT ADD {s}", .{three}));
    try self.awaitVoters(1, 3);
    _ = try self.run(1, "INSERT INTO t VALUES (5, 'five')");
    for ([_]u32{ 1, 2, 3 }) |id| {
        try self.awaitValue(id, "SELECT string_agg(v, ' ') FROM t", "two three four five");
    }

    try expectShownInViews(self);

    try changeMuch(self);

    _ = try self.run(1, "LISTEN x; NOTIFY x, 'y'");
    for ([_]u32{ 2, 3 }) |id| {
        try self.expectFailure(id, "25006", "LISTEN x");
        try self.expectFailure(id, "25006", "SELECT pg_notify('x', 'y')");
    }

    try self.expectFailure(2, "57P01", "RAFT REMOVE 1");
    try self.expectFailure(1, "42704", "RAFT REMOVE 9");
    try self.expectFailure(1, "42710", try std.fmt.allocPrint(arena, "RAFT ADD 4{s}", .{three[1..]}));
    try self.expectFailure(1, "25001", "BEGIN; RAFT REMOVE 2");
    try self.expectFailure(1, "42601", "RAFT REMOVE");
    try self.expectFailure(1, "22023", "RAFT ADD 4");

    // The one that leads goes, and is told of it
    _ = try self.run(1, "RAFT REMOVE 1");
    const leader = try self.awaitLeader(&.{ 2, 3 });
    try self.awaitVoters(leader, 2);
    try self.expectFailure(leader, "42710", try std.fmt.allocPrint(arena, "RAFT ADD {s}", .{one}));
    try self.expectFailure(1, "25006", "INSERT INTO t VALUES (6, 'six')");
    try self.kill(1);
    _ = try self.run(leader, "INSERT INTO t VALUES (6, 'six')");
    try goAlone(self);

    try self.start(4, try std.fmt.allocPrint(arena, "{s},{s},+{s}", .{ two, three, four }));
    _ = try self.run(leader, try std.fmt.allocPrint(arena, "RAFT ADD {s}", .{four}));
    try self.awaitVoters(leader, 3);

    // They know who they are, whatever the arguments say that they were started with first
    try self.kill(leader);
    const other: u32 = 5 - leader;
    const next = try self.awaitLeader(&.{ other, 4 });
    _ = try self.run(next, "INSERT INTO t VALUES (7, 'seven')");
    try self.start(leader, try std.fmt.allocPrint(arena, "{s},+{s}", .{
        one, try self.address(leader),
    }));
    for ([_]u32{ 2, 3, 4 }) |id| {
        try self.awaitValue(id, "SELECT count(*) FROM t", "6");
        const rows = try self.run(id, "RAFT STATUS");
        if (rows.len != 3) return error.WrongServers;
    }
}

/// Programs that watch servers of PostgreSQL find those of a group in its views. Server 1 leads.
fn expectShownInViews(self: *Test) !void {
    const followers = "SELECT count(*) FROM pg_stat_replication WHERE state = 'streaming' " ++
        "AND sync_state = 'quorum' AND client_port > 0 " ++
        "AND pg_wal_lsn_diff(pg_current_wal_lsn(), replay_lsn) = 0";
    try self.awaitValue(1, followers, "2");
    try self.awaitValue(1, "SELECT count(*) FROM pg_stat_wal_receiver", "0");
    try self.awaitValue(1, "SELECT count(pg_last_wal_replay_lsn())", "0");
    const receiver = "SELECT count(*) FROM pg_stat_wal_receiver WHERE status = 'streaming' " ++
        "AND flushed_lsn = pg_last_wal_receive_lsn() AND flushed_lsn = pg_last_wal_replay_lsn()";
    const age = "SELECT now() - pg_last_xact_replay_timestamp() BETWEEN '-1 min' AND '5 min'";
    for ([_]u32{ 2, 3 }) |id| {
        try self.awaitValue(id, receiver, "1");
        try self.awaitValue(id, age, "t");
        try self.awaitValue(id, "SELECT pg_is_wal_replay_paused()", "f");
        try self.awaitValue(id, "SELECT count(*) FROM pg_stat_replication", "0");
        try self.expectFailure(id, "55000", "SELECT pg_current_wal_lsn()");
    }
}

/// Changes more in one transaction than the log can hold.
fn changeMuch(self: *Test) !void {
    _ = try self.run(1, "CREATE TABLE much AS " ++
        "SELECT g AS id, repeat(md5(g::text), 30) AS v FROM generate_series(1, 40000) g");
    const sum = "SELECT md5(string_agg(md5(v), '' ORDER BY id)) || count(*) FROM much";
    const first = (try self.run(1, sum))[0][0].?;
    for ([_]u32{ 2, 3 }) |id| try self.awaitValue(id, sum, first);
    // One that comes back in the middle of it
    try self.kill(3);
    _ = try self.run(1, "UPDATE much SET v = repeat(md5(v), 30) WHERE id <= 20000");
    try self.start(3, try self.address(3));
    const second = (try self.run(1, sum))[0][0].?;
    for ([_]u32{ 2, 3 }) |id| try self.awaitValue(id, sum, second);
}

/// The first server, which is out of the group and not running, becomes one on its own.
fn goAlone(self: *Test) !void {
    const path = self.servers[0].path;
    const shell = [_][]const u8{ self.exe, path };
    try self.expectEnd(&shell, 1, "--raft-leave");
    const leave = [_][]const u8{ self.exe, "--raft-leave", path };
    try self.expectEnd(&leave, 0, "on its own now");
    try self.expectEnd(&leave, 1, "not of a server that is one of a group");
    const nowhere = try std.fmt.allocPrint(self.arena, "{s}-nowhere", .{path});
    try self.expectEnd(&.{ self.exe, "--raft-leave", nowhere }, 1, "no such database");

    try self.start(1, null);
    try self.awaitValue(1, "SELECT string_agg(v, ' ') FROM t", "two three four five");
    _ = try self.run(1, "INSERT INTO t VALUES (6, 'another')");
    try self.kill(1);
    // Its log would take the row back.
    try self.expectRefusal(1, try self.address(1), "not the one that raft-dir belongs to");
}

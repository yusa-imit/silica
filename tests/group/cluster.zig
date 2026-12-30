//! Three servers of a group as processes, and the network between them, for tests that stop them
//! again and again.

const std = @import("std");
const Client = @import("client.zig").Client;

const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const nodes_count = 3;
/// How long the servers wait for a leader. As short as this machine allows, for there are many
/// turns.
pub const raft_timeout_ms = 250;
/// Longest that anything may take that has to happen.
pub const patience_ms = 40_000;
const log_size = "16mb";

pub const Node = struct {
    number: u32,
    port: u16,
    /// For the other servers, which get there through a `Wire`.
    group_port: u16,
    argv: []const []const u8,
    child: ?std.process.Child = null,
    starts_count: u32 = 0,
    /// Has its database in `data`, and what it has said since each start: `log1`, `log2` and so on.
    dir: []const u8,
};

pub const Cluster = struct {
    io: Io,
    gpa: Allocator,
    nodes: [nodes_count]Node,
    /// From the first one to the second.
    wires: [nodes_count][nodes_count]Wire = undefined,
    stopping: std.atomic.Value(bool) = .init(false),
    /// The number of a server that `Worker` does not go to.
    avoided: std.atomic.Value(u32) = .init(0),
    /// How often a client was told that something is done.
    done_count: std.atomic.Value(u64) = .init(0),
    /// How many of them were more than a SELECT.
    changes_count: std.atomic.Value(u64) = .init(0),
    /// How long a client waits for a reply before it tries another server.
    reply_timeout_ms: u32 = 300,

    pub fn start(self: *Cluster, node: *Node) !void {
        std.debug.assert(node.child == null);
        node.starts_count += 1;
        var buffer: [128]u8 = undefined;
        const path = try logPath(node, &buffer);
        const log = try Io.Dir.cwd().createFile(self.io, path, .{});
        defer log.close(self.io);
        node.child = try std.process.spawn(self.io, .{
            .argv = node.argv,
            .stdin = .pipe,
            .stdout = .{ .file = log },
            .stderr = .{ .file = log },
        });
    }

    fn logPath(node: *const Node, buffer: []u8) ![]const u8 {
        return std.fmt.bufPrint(buffer, "{s}/log{d}", .{ node.dir, node.starts_count });
    }

    /// For whoever has to find out why it did not go on.
    pub fn describeAll(self: *Cluster) void {
        for (&self.nodes) |*node| {
            std.debug.print("server {d}:\n", .{node.number});
            self.describeOne(node) catch |err| std.debug.print("  {t}\n", .{err});
        }
    }

    fn describeOne(self: *Cluster, node: *const Node) !void {
        var arena_state: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        var path_buffer: [128]u8 = undefined;
        const path = try logPath(node, &path_buffer);
        const log = try Io.Dir.cwd().readFileAlloc(self.io, path, arena, .limited(1 << 26));
        std.debug.print("{s}\n", .{log[log.len -| 4096..]});
        if (node.child == null) return;
        var client = try Client.open(self.gpa, self.io, node.port, self.reply_timeout_ms);
        defer client.close();
        const status = try client.ask(arena, "RAFT STATUS");
        for (status.rows) |row| {
            for (row) |value| std.debug.print("  {s}", .{value orelse "-"});
            std.debug.print("\n", .{});
        }
    }

    pub fn signal(node: *Node, what: std.posix.SIG) !void {
        try std.posix.kill(node.child.?.id.?, what);
    }

    pub fn kill(self: *Cluster, node: *Node) !void {
        try signal(node, .KILL);
        const term = try node.child.?.wait(self.io);
        node.child = null;
        if (term != .signal) return error.ServerEndedByItself;
    }

    /// End all of `nodes` at the same moment, and leave them with what their disks may have then.
    pub fn cutPower(self: *Cluster, nodes: []const *Node, random: std.Random) !void {
        for (nodes) |node| {
            var buffer: [32]u8 = undefined;
            const line = try std.fmt.bufPrint(&buffer, "{d}\n", .{random.int(u64)});
            try node.child.?.stdin.?.writeStreamingAll(self.io, line);
        }
        for (nodes) |node| {
            const term = try node.child.?.wait(self.io);
            node.child = null;
            if (term != .exited or term.exited != 0) return error.ServerEndedByItself;
            const dir = try Io.Dir.cwd().openDir(self.io, node.dir, .{});
            defer dir.close(self.io);
            try dir.deleteTree(self.io, "data");
            try dir.rename("next/data", dir, "data", self.io);
        }
    }

    /// The server that says that it leads. `other_than` does not count.
    pub fn awaitLeader(self: *Cluster, other_than: ?*const Node) !*Node {
        const start_ms = nowMs(self.io);
        while (nowMs(self.io) - start_ms < patience_ms) {
            for (&self.nodes) |*node| {
                if (node == other_than or node.child == null) continue;
                if (self.leads(node) catch false) return node;
            }
            try self.io.sleep(.fromMilliseconds(5), .awake);
        }
        return error.NoLeader;
    }

    fn leads(self: *Cluster, node: *const Node) !bool {
        var client = try Client.open(self.gpa, self.io, node.port, self.reply_timeout_ms);
        defer client.close();
        return !client.is_standby;
    }

    pub fn awaitDone(self: *Cluster, more: u64) !void {
        const until = self.done_count.load(.monotonic) + more;
        // Servers that can only read answer for a long time
        const changes_until = self.changes_count.load(.monotonic) + @min(1, more);
        const start_ms = nowMs(self.io);
        while (self.done_count.load(.monotonic) < until or
            self.changes_count.load(.monotonic) < changes_until)
        {
            if (nowMs(self.io) - start_ms > patience_ms) return error.NoProgress;
            // A client has found something wrong
            if (self.stopping.load(.monotonic)) return error.Stopped;
            try self.io.sleep(.fromMilliseconds(2), .awake);
        }
    }
};

pub fn nowMs(io: Io) u64 {
    return @intCast(Io.Clock.awake.now(io).toMilliseconds());
}

/// The way from one server to another. What goes through a wire that is cut waits in it.
pub const Wire = struct {
    io: Io,
    listener: Io.net.Server,
    to_port: u16,
    is_cut: std.atomic.Value(bool) = .init(false),
    /// How long everything takes to get there.
    delay_ms: std.atomic.Value(u32) = .init(0),
    /// The one for what the other server answers.
    back: *Wire,
    connections: Io.Group = .init,

    fn port(self: *const Wire) u16 {
        return self.listener.socket.address.getPort();
    }

    pub fn carry(self: *Wire) Io.Cancelable!void {
        defer self.connections.cancel(self.io);
        while (true) {
            const from = self.listener.accept(self.io) catch |err| switch (err) {
                error.Canceled => return error.Canceled,
                else => continue,
            };
            self.connections.concurrent(self.io, connect, .{ self, from }) catch
                from.close(self.io);
        }
    }

    fn connect(self: *Wire, from: Io.net.Stream) Io.Cancelable!void {
        defer from.close(self.io);
        const address: Io.net.IpAddress = .{ .ip4 = .loopback(self.to_port) };
        const to = address.connect(self.io, .{ .mode = .stream }) catch return;
        defer to.close(self.io);
        var answers = self.io.concurrent(pump, .{ self.back, to, from }) catch return;
        defer answers.cancel(self.io);
        self.pump(from, to);
        // Nothing comes from the other side any more either
        to.shutdown(self.io, .both) catch {};
    }

    fn pump(self: *Wire, from: Io.net.Stream, to: Io.net.Stream) void {
        self.pumpAll(from, to) catch {};
        from.shutdown(self.io, .both) catch {};
        to.shutdown(self.io, .both) catch {};
    }

    fn pumpAll(self: *Wire, from: Io.net.Stream, to: Io.net.Stream) !void {
        var buffer: [256 * 1024]u8 = undefined;
        var writer = to.writer(self.io, &.{});
        while (true) {
            var data = [_][]u8{&buffer};
            const len = try from.read(self.io, &data);
            if (len == 0) return;
            const wait_ms = self.delay_ms.load(.monotonic);
            if (wait_ms > 0) try self.io.sleep(.fromMilliseconds(wait_ms), .awake);
            while (self.is_cut.load(.monotonic)) try self.io.sleep(.fromMilliseconds(2), .awake);
            try writer.interface.writeAll(buffer[0..len]);
        }
    }
};

pub fn setNodes(cluster: *Cluster, arena: Allocator, exe: []const u8, root: []const u8) !void {
    const io = cluster.io;
    // Ports that are free now, and with all likelihood still are when the servers ask for them
    var listeners: [2 * nodes_count]Io.net.Server = undefined;
    for (&listeners) |*listener| listener.* = try listenForServer(io);
    for (&cluster.nodes, 0..) |*node, index| node.* = .{
        .number = @intCast(index + 1),
        .port = listeners[2 * index].socket.address.getPort(),
        .group_port = listeners[2 * index + 1].socket.address.getPort(),
        .argv = undefined,
        .dir = try std.fmt.allocPrint(arena, "{s}/{d}", .{ root, index + 1 }),
    };
    for (&cluster.wires, 0..) |*wires, from| for (wires, &cluster.nodes, 0..) |*wire, *node, to| {
        if (from == to) continue;
        wire.* = .{
            .io = io,
            .listener = try listenAnywhere(io),
            .to_port = node.group_port,
            .back = &cluster.wires[to][from],
        };
    };
    for (&listeners) |*listener| listener.deinit(io);
    for (&cluster.nodes, 0..) |*node, index| {
        const data_path = try std.fmt.allocPrint(arena, "{s}/data", .{node.dir});
        try Io.Dir.cwd().createDirPath(io, data_path);
        var nodes_text: Io.Writer.Allocating = .init(arena);
        for (&cluster.nodes, 0..) |*other, at| {
            if (at > 0) try nodes_text.writer.writeByte(',');
            const group_port = if (at == index) node.group_port else cluster.wires[index][at].port();
            try nodes_text.writer.print("{d}=127.0.0.1:{d}@{d}", .{
                other.number, other.port, group_port,
            });
        }
        node.argv = try arena.dupe([]const u8, &.{
            exe,
            "server",
            "--port",
            try std.fmt.allocPrint(arena, "{d}", .{node.port}),
            "--raft-id",
            try std.fmt.allocPrint(arena, "{d}", .{index + 1}),
            "--raft-nodes",
            nodes_text.written(),
            "--raft-timeout",
            std.fmt.comptimePrint("{d}", .{raft_timeout_ms}),
            "--raft-log-size",
            log_size,
            try std.fmt.allocPrint(arena, "{s}/db", .{data_path}),
        });
    }
}

/// At a port that the system does not give to clients. Otherwise one of them could have it while a
/// server is not there, which could not come back then.
pub fn listenForServer(io: Io) !Io.net.Server {
    while (true) {
        var number: u16 = undefined;
        io.random(std.mem.asBytes(&number));
        const address: Io.net.IpAddress = .{ .ip4 = .loopback(20_000 + number % 12_000) };
        return address.listen(io, .{}) catch |err| {
            if (err == error.AddressInUse) continue;
            return err;
        };
    }
}

fn listenAnywhere(io: Io) !Io.net.Server {
    const address: Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    return address.listen(io, .{});
}

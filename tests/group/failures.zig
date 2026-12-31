//! Runs three servers as a group, and stops the one that leads again and again while clients work
//! (`synod_failures`, which says what each way of stopping one is). What a client is told has to be
//! true from then on, whoever leads, and in the end all three have the same rows.
//!
//!     group-failures SILICA kill|freeze|cut|stop|slow [TURNS]
//!     group-failures POWER-SERVER power [TURNS]
//!
//! `work.zig` has what the clients do.

const std = @import("std");
const failures = @import("synod_failures");
const Client = @import("client.zig").Client;
const work_mod = @import("work.zig");

const Allocator = std.mem.Allocator;
const Cluster = failures.Cluster;
const Node = failures.Node;

/// How long the servers wait for a leader. As short as this machine allows, for there are many
/// turns.
const raft_timeout_ms = 250;

const silica: failures.Program = .{
    .argv = argvOf,
    .leads = leads,
    .describe = work_mod.describe,
    .status = status,
    .election_ms = raft_timeout_ms,
    // Each commit takes one way of the slow network twice, and each client waits for those of the
    // others.
    .reply_timeout_slow_ms = 3000,
};

pub fn main(init: std.process.Init) !void {
    return failures.run(work_mod.Work, &silica, init);
}

fn argvOf(arena: Allocator, start: *const failures.Start) Allocator.Error![]const []const u8 {
    return arena.dupe([]const u8, &.{
        start.exe,
        "server",
        "--port",
        try std.fmt.allocPrint(arena, "{d}", .{start.members[start.number - 1].port}),
        "--raft-id",
        try std.fmt.allocPrint(arena, "{d}", .{start.number}),
        "--raft-nodes",
        try start.members_text(arena, .clients_and_group),
        "--raft-timeout",
        std.fmt.comptimePrint("{d}", .{raft_timeout_ms}),
        "--raft-log-size",
        "16mb",
        try std.fmt.allocPrint(arena, "{s}/db", .{start.data_path}),
    });
}

fn leads(cluster: *Cluster, node: *const Node) !bool {
    var client: Client = try .open(cluster.gpa, cluster.io, node.port, cluster.reply_timeout_ms);
    defer client.close();
    return !client.is_standby;
}

fn status(cluster: *Cluster, arena: Allocator, node: *const Node) ![]const u8 {
    var client: Client = try .open(cluster.gpa, cluster.io, node.port, cluster.reply_timeout_ms);
    defer client.close();
    const reply = try client.ask(arena, "RAFT STATUS");
    var text: std.Io.Writer.Allocating = .init(arena);
    for (reply.rows) |row| {
        for (row) |value| try text.writer.print("  {s}", .{value orelse "-"});
        try text.writer.writeByte('\n');
    }
    return text.written();
}

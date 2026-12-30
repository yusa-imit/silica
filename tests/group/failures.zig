//! Runs three servers as a group, and stops the one that leads again and again while clients work.
//! What a client is told has to be true from then on, whoever leads, and in the end all three have
//! the same rows.
//!
//!     group-failures SILICA kill|freeze|cut|slow [TURNS]
//!     group-failures POWER-SERVER power [TURNS]
//!
//! `kill` is `kill -9`, and the server starts again later. Now and then a second one goes with it,
//! or it stays away until it can only go on from the whole database of another one. `freeze` stops
//! all of a process in the middle of what it does, and lets it go on when another one leads: it
//! still believes that it does, and must not answer with what it knows. `cut` takes away the
//! network between it and the others, in one direction or in both, while clients still reach it.
//! `slow` is `kill` in a network where an answer takes longer than the leader waits before it asks
//! again. `power` cuts the power, of all three at once every other time: what no sync had brought
//! to a disk may be gone there (`power_server.zig`).
//!
//! `work.zig` has what the clients do.

const std = @import("std");
const Cluster = cluster_mod.Cluster;
const Node = cluster_mod.Node;
const Wire = cluster_mod.Wire;
const Work = work_mod.Work;
const Worker = work_mod.Worker;
const cluster_mod = @import("cluster.zig");
const work_mod = @import("work.zig");

const Io = std.Io;
const nodes_count = cluster_mod.nodes_count;
const nowMs = cluster_mod.nowMs;
const patience_ms = cluster_mod.patience_ms;

/// How long everything takes from one server to another with `slow`.
const slow_ms = 20;
/// More than the log holds.
const away_len = 24 * 1024 * 1024;

const Failure = enum { kill, freeze, cut, slow, power };

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len < 3) return error.Usage;
    const failure = std.meta.stringToEnum(Failure, args[2]) orelse return error.Usage;
    const turns_count = if (args.len > 3) try std.fmt.parseInt(u32, args[3], 10) else 100;
    var totals: Totals = .{};
    var turns_left = turns_count;
    while (turns_left > 0) {
        // A power cut can also take what a server had made when it started for the first time
        const count = if (failure == .power) @min(turns_left, 10) else turns_left;
        try runCluster(init, args[1], failure, count, &totals);
        turns_left -= count;
    }
    std.debug.print("{t}: {d} turns in {d} s, {d} replies, {d} numbers counted\n", .{
        failure,
        turns_count,
        @divFloor(totals.lasted_ms, 1000),
        totals.replies_count,
        totals.numbers_count,
    });
}

const Totals = struct { lasted_ms: u64 = 0, replies_count: u64 = 0, numbers_count: i64 = 0 };

/// Run three servers from their first start to their end.
fn runCluster(
    init: std.process.Init,
    exe: []const u8,
    failure: Failure,
    turns_count: u32,
    totals: *Totals,
) !void {
    const io = init.io;
    const arena = init.arena.allocator();
    var seed: u64 = undefined;
    io.random(std.mem.asBytes(&seed));
    var prng = std.Random.DefaultPrng.init(seed);

    const root = try std.fmt.allocPrint(arena, ".zig-cache/tmp/group-{x}", .{seed});
    const cluster = try arena.create(Cluster);
    cluster.* = .{ .io = io, .gpa = init.gpa, .nodes = undefined };
    try cluster_mod.setNodes(cluster, arena, exe, root);
    var wires: Io.Group = .init;
    defer wires.cancel(io);
    for (&cluster.wires, 0..) |*from, index| for (from, 0..) |*wire, other| {
        if (index != other) try wires.concurrent(io, Wire.carry, .{wire});
    };
    if (failure == .slow) {
        // Each commit takes that long twice, and each client waits for those of the others.
        cluster.reply_timeout_ms = 3000;
        for (&cluster.wires, 0..) |*from, index| for (from, 0..) |*wire, other| {
            if (index != other) wire.delay_ms.store(slow_ms, .monotonic);
        };
    }
    for (&cluster.nodes) |*node| try cluster.start(node);
    defer for (&cluster.nodes) |*node| if (node.child != null) cluster.kill(node) catch {};
    errdefer std.debug.print("the data and the logs of the servers stay in {s}\n", .{root});

    var work: Work = .init(cluster);
    defer work.deinit();
    try work.prepare();
    var tasks: [work_mod.tasks_all.len]Io.Future(anyerror!void) = undefined;
    for (&tasks, work_mod.tasks_all, 0..) |*future, task, number| {
        future.* = try io.concurrent(work_mod.runTask, .{ task, &work, number });
    }
    const start_ms = nowMs(io);
    const result = runTurns(cluster, prng.random(), failure, turns_count);
    const lasted_ms = nowMs(io) - start_ms;
    result catch cluster.describeAll();
    cluster.stopping.store(true, .monotonic);
    var failed: ?anyerror = null;
    for (&tasks) |*task| task.await(io) catch |err| {
        failed = failed orelse err;
    };
    if (failed) |err| return err;
    try result;
    try checkEnd(cluster, &work);
    totals.lasted_ms += lasted_ms;
    totals.replies_count += cluster.done_count.load(.monotonic);
    totals.numbers_count += work.counted.max;
    for (&cluster.nodes) |*node| try cluster.kill(node);
    try Io.Dir.cwd().deleteTree(io, root);
}

fn runTurns(cluster: *Cluster, random: std.Random, failure: Failure, count: u32) !void {
    for (0..count) |turn| {
        if (cluster.stopping.load(.monotonic)) return;
        // Now and then the next leader is gone before it has done anything
        const is_hasty = failure == .cut and random.uintLessThan(u32, 3) == 0;
        try cluster.awaitDone(if (is_hasty) 0 else random.uintLessThan(u64, 300));
        const leader = try cluster.awaitLeader(null);
        switch (failure) {
            .kill, .slow => try runKill(cluster, random, leader, turn),
            .freeze => try runFreeze(cluster, random, leader),
            .cut => try runCut(cluster, random, leader),
            .power => try runPower(cluster, random, leader, turn),
        }
    }
    try cluster.awaitDone(500);
}

fn runKill(cluster: *Cluster, random: std.Random, leader: *Node, turn: usize) !void {
    try cluster.kill(leader);
    // Now and then another one with it, so that there is no majority for a while
    const other = &cluster.nodes[leader.number % nodes_count];
    const is_both = turn % 10 == 9;
    if (is_both) try cluster.kill(other);
    if (turn % 10 == 4) {
        try Work.fill(cluster, away_len);
    } else if (random.boolean()) {
        try cluster.io.sleep(.fromMilliseconds(random.uintLessThan(u32, 600)), .awake);
    }
    try cluster.start(leader);
    if (is_both) try cluster.start(other);
}

fn runPower(cluster: *Cluster, random: std.Random, leader: *Node, turn: usize) !void {
    var nodes: [nodes_count]*Node = undefined;
    for (&nodes, 0..) |*node, index| {
        node.* = &cluster.nodes[(leader.number - 1 + index) % nodes_count];
    }
    const count = if (turn % 2 == 0) nodes_count else random.intRangeAtMost(usize, 1, 2);
    const victims = nodes[0..count];
    try cluster.cutPower(victims, random);
    if (turn % 10 == 5 and count == 1) try Work.fill(cluster, away_len);
    for (victims) |node| try cluster.start(node);
    if (random.uintLessThan(u32, 3) > 0) return;
    // Once more, while they find out what they have
    try cluster.io.sleep(.fromMilliseconds(random.uintLessThan(u32, 100)), .awake);
    try cluster.cutPower(victims, random);
    for (victims) |node| try cluster.start(node);
}

fn runFreeze(cluster: *Cluster, random: std.Random, leader: *Node) !void {
    // Then the others cannot tell it at once that they have a new leader. If there is nothing for
    // it to write either, for which it would need them, it does not even suspect that. Whoever
    // only reads may be told something old now
    const is_alone = random.boolean();
    if (is_alone) {
        cluster.avoided.store(leader.number, .monotonic);
        try cluster.io.sleep(.fromMilliseconds(20), .awake);
        cutOff(cluster, leader, true, true);
    }
    defer if (is_alone) {
        cutOff(cluster, leader, false, false);
        cluster.avoided.store(0, .monotonic);
    };
    try Cluster.signal(leader, .STOP);
    {
        errdefer Cluster.signal(leader, .CONT) catch {};
        _ = try cluster.awaitLeader(leader);
        try cluster.awaitDone(random.uintLessThan(u64, 200));
        // Somebody should have asked it something after others have been told something new
        const pause_ms = random.uintLessThan(u32, cluster.reply_timeout_ms);
        try cluster.io.sleep(.fromMilliseconds(pause_ms), .awake);
    }
    try Cluster.signal(leader, .CONT);
    if (is_alone) try cluster.io.sleep(.fromMilliseconds(cluster_mod.raft_timeout_ms / 2), .awake);
}

fn runCut(cluster: *Cluster, random: std.Random, leader: *Node) !void {
    const which = random.uintLessThan(u32, 3);
    cutOff(cluster, leader, which != 1, which != 2);
    defer cutOff(cluster, leader, false, false);
    _ = try cluster.awaitLeader(leader);
    const is_hasty = random.uintLessThan(u32, 3) == 0;
    try cluster.awaitDone(if (is_hasty) 0 else random.uintLessThan(u64, 200));
}

/// Whether nothing goes from `node` to the others, and nothing from them to it.
fn cutOff(cluster: *Cluster, node: *const Node, from: bool, to: bool) void {
    const at = node.number - 1;
    for (0..nodes_count) |other| {
        if (other == at) continue;
        cluster.wires[at][other].is_cut.store(from, .monotonic);
        cluster.wires[other][at].is_cut.store(to, .monotonic);
    }
}

fn checkEnd(cluster: *Cluster, work: *Work) !void {
    var worker: Worker = .init(cluster, 0);
    defer worker.deinit();
    try work.check(&worker);

    // The other servers are a little behind
    var arena_state: std.heap.ArenaAllocator = .init(cluster.gpa);
    defer arena_state.deinit();
    const start_ms = nowMs(cluster.io);
    while (true) {
        _ = arena_state.reset(.retain_capacity);
        const arena = arena_state.allocator();
        const leader = try cluster.awaitLeader(null);
        const want = try work_mod.describe(cluster, arena, leader);
        const are_same = for (&cluster.nodes) |*node| {
            const found = try work_mod.describe(cluster, arena, node);
            if (!std.mem.eql(u8, want, found)) break false;
        } else true;
        if (are_same) return;
        if (nowMs(cluster.io) - start_ms > patience_ms) return error.ServersDiffer;
        try cluster.io.sleep(.fromMilliseconds(50), .awake);
    }
}

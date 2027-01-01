//! Finds the vectors that are near another one without a look at all of them: a graph in which each
//! vector, a node, knows some of its neighbors. A search goes from neighbor to neighbor towards the
//! wanted vector. It can miss some, and mostly finds nearly all.
//!
//! This is HNSW, "Efficient and robust approximate nearest neighbor search using Hierarchical
//! Navigable Small World graphs" by Malkov and Yashunin (2016). Most nodes are only on level 0, and
//! each level above has fewer of them, so that a search comes near in a few long steps.
//!
//! `Nodes` says where the nodes are: in memory while an index is made (`graph_memory.zig`), and in
//! a B+Tree otherwise (`graph_tree.zig`). It has:
//!
//! - `top() !?Start`: a node on the highest level.
//! - `distanceTo(target: []const u8, node: u32) !?f32`: null for a node that is gone. Others can
//!   still have it in their lists.
//! - `codeOf(node: u32) !?[]const u8`: valid until the change of the graph is done.
//! - `distanceOf(a: []const u8, b: []const u8) f32`.
//! - `neighborsOf(node: u32, level: u8, list: *List) !void`: none for a node that is gone.
//! - `setNeighbors(node: u32, level: u8, list: []const Neighbor) !void`.
//! - `isFirstVisit(node: u32) !bool`, and `forgetVisits() void`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const assert = std.debug.assert;

pub const Neighbor = struct {
    /// From the node that has it in its list, or from the vector that is searched for.
    distance: f32,
    node: u32,

    fn isNearer(_: void, a: Neighbor, b: Neighbor) bool {
        return orderOf({}, a, b) == .lt;
    }

    fn orderOf(_: void, a: Neighbor, b: Neighbor) Order {
        const by_distance = std.math.order(a.distance, b.distance);
        return if (by_distance == .eq) std.math.order(a.node, b.node) else by_distance;
    }

    fn orderFromFarthest(_: void, a: Neighbor, b: Neighbor) Order {
        return orderOf({}, b, a);
    }
};

pub const List = std.ArrayList(Neighbor);

pub const Start = struct { node: u32, level: u8 };

/// How many neighbors a node has at most on the levels above 0. On level 0 it has twice as many.
pub const degree_max = 100;
pub const level_max = 15;

pub const Options = struct {
    /// `m` of CREATE INDEX.
    degree: u16 = 16,
    /// `ef_construction`: how many near nodes a new one chooses its neighbors from.
    width: u16 = 64,

    pub fn degreeOn(self: Options, level: u8) usize {
        return if (level == 0) 2 * @as(usize, self.degree) else self.degree;
    }

    /// The highest level of a node. The same one each time, so that a server and its copies, and a
    /// test and its next run, have the same graph.
    pub fn levelOf(self: Options, node: u32) u8 {
        const bits = std.hash.int(@as(u64, node) +% 0x9e37_79b9_7f4a_7c15);
        const share = (@as(f64, @floatFromInt(bits >> 11)) + 1) * 0x1p-53;
        const level = -@log(share) / @log(@as(f64, @floatFromInt(@max(2, self.degree))));
        return @intFromFloat(@min(level, level_max));
    }
};

/// The lists of a search, which can be used again for the next one.
pub const Room = struct {
    /// Those whose neighbors have not been looked at yet.
    waiting: std.PriorityQueue(Neighbor, void, Neighbor.orderOf) = .empty,
    /// The nearest ones so far, the farthest of them first.
    nearest: std.PriorityQueue(Neighbor, void, Neighbor.orderFromFarthest) = .empty,
    list: List = .empty,

    pub fn deinit(self: *Room, gpa: Allocator) void {
        self.waiting.deinit(gpa);
        self.nearest.deinit(gpa);
        self.list.deinit(gpa);
    }
};

pub fn Graph(comptime Nodes: type) type {
    return struct {
        gpa: Allocator,
        nodes: *Nodes,
        options: Options,
        room: Room = .{},

        pub fn deinit(self: *@This()) void {
            self.room.deinit(self.gpa);
        }
    };
}

/// Puts nodes near `target` into `found`, the nearest first. There are at most `width`.
pub fn search(graph: anytype, target: []const u8, width: usize, found: *List) !void {
    found.clearRetainingCapacity();
    const start = try graph.nodes.top() orelse return;
    try descend(graph, target, start, 0, found);
    try searchLevel(graph, target, width, 0, found);
}

/// Goes to the node that is nearest to `target` on the level above `level`.
fn descend(
    graph: anytype,
    target: []const u8,
    start: Start,
    level: u8,
    found: *List,
) !void {
    found.clearRetainingCapacity();
    const own = try graph.nodes.distanceTo(target, start.node) orelse return error.PageCorrupt;
    try found.append(graph.gpa, .{ .distance = own, .node = start.node });
    var above = start.level;
    while (above > level) : (above -= 1) try searchLevel(graph, target, 1, above, found);
}

/// Goes from the nodes in `found` to the `width` nearest ones on a level.
fn searchLevel(
    graph: anytype,
    target: []const u8,
    width: usize,
    level: u8,
    found: *List,
) !void {
    assert(width > 0);
    graph.room.waiting.clearRetainingCapacity();
    graph.room.nearest.clearRetainingCapacity();
    graph.nodes.forgetVisits();
    for (found.items) |start| {
        assert(try graph.nodes.isFirstVisit(start.node));
        try graph.room.waiting.push(graph.gpa, start);
        try graph.room.nearest.push(graph.gpa, start);
    }
    while (graph.room.waiting.pop()) |next| {
        const is_full = graph.room.nearest.count() >= width;
        if (is_full and next.distance > graph.room.nearest.peek().?.distance) break;
        try graph.nodes.neighborsOf(next.node, level, &graph.room.list);
        for (graph.room.list.items) |neighbor| {
            if (!try graph.nodes.isFirstVisit(neighbor.node)) continue;
            const own = try graph.nodes.distanceTo(target, neighbor.node) orelse continue;
            const has_room = graph.room.nearest.count() < width;
            if (!has_room and own >= graph.room.nearest.peek().?.distance) continue;
            const reached: Neighbor = .{ .distance = own, .node = neighbor.node };
            try graph.room.waiting.push(graph.gpa, reached);
            try graph.room.nearest.push(graph.gpa, reached);
            if (!has_room) _ = graph.room.nearest.pop();
        }
    }
    while (graph.room.nearest.count() > width) _ = graph.room.nearest.pop();
    try found.resize(graph.gpa, graph.room.nearest.count());
    var place = found.items.len;
    while (graph.room.nearest.pop()) |each| {
        place -= 1;
        found.items[place] = each;
    }
}

/// Connects a new node with its neighbors. `nodes` has its code already, and does not give
/// it as the `top` yet. Returns a node with the same code if there is one. Then nothing
/// has changed.
pub fn connect(graph: anytype, node: u32, code: []const u8) !?u32 {
    const level = graph.options.levelOf(node);
    const start = try graph.nodes.top() orelse {
        for (0..level + 1) |own| try graph.nodes.setNeighbors(node, @intCast(own), &.{});
        return null;
    };
    var found: List = .empty;
    defer found.deinit(graph.gpa);
    var lists: [level_max + 1]List = @splat(.empty);
    defer for (&lists) |*list| list.deinit(graph.gpa);

    const common = @min(level, start.level);
    try descend(graph, code, start, common, &found);
    var left: usize = @as(usize, common) + 1;
    while (left > 0) {
        left -= 1;
        const own: u8 = @intCast(left);
        try searchLevel(graph, code, graph.options.width, own, &found);
        if (own == 0) for (found.items) |near| {
            const other = try graph.nodes.codeOf(near.node) orelse continue;
            if (std.mem.eql(u8, other, code)) return near.node;
        };
        try lists[own].appendSlice(graph.gpa, found.items);
        // On level 0 too: the others come with the nodes behind this one.
        try choose(graph, &lists[own], graph.options.degree);
    }
    for (lists[0 .. level + 1], 0..) |*list, own| {
        try graph.nodes.setNeighbors(node, @intCast(own), list.items);
    }
    for (lists[0 .. common + 1], 0..) |*list, own| for (list.items) |neighbor| {
        const back: Neighbor = .{ .distance = neighbor.distance, .node = node };
        try addNeighbor(graph, neighbor.node, @intCast(own), back);
    };
    return null;
}

fn addNeighbor(graph: anytype, node: u32, level: u8, neighbor: Neighbor) !void {
    const count_max = graph.options.degreeOn(level);
    try graph.nodes.neighborsOf(node, level, &graph.room.list);
    try graph.room.list.append(graph.gpa, neighbor);
    if (graph.room.list.items.len > count_max) {
        std.mem.sort(Neighbor, graph.room.list.items, {}, Neighbor.isNearer);
        try choose(graph, &graph.room.list, count_max);
    }
    try graph.nodes.setNeighbors(node, level, graph.room.list.items);
}

/// Keeps at most `count_max` neighbors of a list, which has the nearest first. One that is
/// nearer to another neighbor than to the node is left out if there are enough others: the
/// way to it goes through that one. So some of them are far away, and no group of nodes is
/// without a way to the others.
fn choose(graph: anytype, list: *List, count_max: usize) !void {
    if (list.items.len <= count_max) return;
    var codes: [2 * degree_max][]const u8 = undefined; // SAFETY: see `count`.
    var left_out: List = .empty;
    defer left_out.deinit(graph.gpa);
    var count: usize = 0;
    for (list.items) |candidate| {
        if (count == count_max) break;
        const code = try graph.nodes.codeOf(candidate.node) orelse continue;
        const is_behind = for (codes[0..count]) |other| {
            if (graph.nodes.distanceOf(code, other) < candidate.distance) break true;
        } else false;
        if (is_behind) {
            try left_out.append(graph.gpa, candidate);
            continue;
        }
        codes[count] = code;
        list.items[count] = candidate;
        count += 1;
    }
    const more = @min(left_out.items.len, count_max - count);
    @memcpy(list.items[count..][0..more], left_out.items[0..more]);
    list.shrinkRetainingCapacity(count + more);
}

/// Connects the neighbors of a node with each other before it goes. Some nodes still have
/// it in their lists after that, where a search does not find it.
pub fn disconnect(graph: anytype, node: u32) !void {
    var around: List = .empty;
    defer around.deinit(graph.gpa);
    const level_count = graph.options.levelOf(node) + 1;
    for (0..level_count) |place| {
        const level: u8 = @intCast(place);
        try graph.nodes.neighborsOf(node, level, &around);
        for (around.items) |neighbor| {
            try replaceNeighbor(graph, neighbor.node, level, node, around.items);
        }
    }
}

/// Gives `node` the best of its neighbors without `gone`, and of `others`.
fn replaceNeighbor(
    graph: anytype,
    node: u32,
    level: u8,
    gone: u32,
    others: []const Neighbor,
) !void {
    const list = &graph.room.list;
    try graph.nodes.neighborsOf(node, level, list);
    const place = for (list.items, 0..) |neighbor, i| {
        if (neighbor.node == gone) break i;
    } else return; // Nothing changes for it.
    _ = list.orderedRemove(place);
    const count = list.items.len;
    const code = try graph.nodes.codeOf(node) orelse return;
    for (others) |other| {
        if (other.node == node) continue;
        const is_there = for (list.items[0..count]) |neighbor| {
            if (neighbor.node == other.node) break true;
        } else false;
        if (is_there) continue;
        const other_code = try graph.nodes.codeOf(other.node) orelse continue;
        const own = graph.nodes.distanceOf(code, other_code);
        try list.append(graph.gpa, .{ .distance = own, .node = other.node });
    }
    std.mem.sort(Neighbor, list.items, {}, Neighbor.isNearer);
    try choose(graph, list, graph.options.degreeOn(level));
    try graph.nodes.setNeighbors(node, level, list.items);
}

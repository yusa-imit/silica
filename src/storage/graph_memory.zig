//! The nodes of a `nearest_graph.zig` in memory. CREATE INDEX makes the graph here as long as it
//! has the room, because that is many times faster than to change it in a B+Tree.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const nearest_graph = @import("nearest_graph.zig");
const List = nearest_graph.List;
const Neighbor = nearest_graph.Neighbor;
const Options = nearest_graph.Options;
const Start = nearest_graph.Start;
const vector_code = @import("vector_code.zig");

pub const Memory = struct {
    gpa: Allocator,
    measure: vector_code.Measure,
    options: Options,
    code_length: usize,
    count: u32 = 0,
    /// One behind another.
    codes: std.ArrayList(u8) = .empty,
    /// The lists of level 0, each with room for all neighbors that it can have.
    lists: std.ArrayList(Neighbor) = .empty,
    counts: std.ArrayList(u16) = .empty,
    /// Those of the other levels.
    upper_lists: std.ArrayList(Neighbor) = .empty,
    upper_counts: std.ArrayList(u16) = .empty,
    /// Where the lists of each node for the levels above 0 begin.
    upper_places: std.ArrayList(u32) = .empty,
    /// The number of the last search that came to each node.
    visits: std.ArrayList(u32) = .empty,
    search_number: u32 = 0,
    start: ?Start = null,
    /// What the graph keeps from one vector to the next.
    room: nearest_graph.Room = .{},

    pub fn init(
        gpa: Allocator,
        measure: vector_code.Measure,
        options: Options,
        code_length: usize,
    ) Memory {
        return .{
            .gpa = gpa,
            .measure = measure,
            .options = options,
            .code_length = code_length,
        };
    }

    pub fn deinit(self: *Memory) void {
        self.codes.deinit(self.gpa);
        self.lists.deinit(self.gpa);
        self.counts.deinit(self.gpa);
        self.upper_lists.deinit(self.gpa);
        self.upper_counts.deinit(self.gpa);
        self.upper_places.deinit(self.gpa);
        self.visits.deinit(self.gpa);
        self.room.deinit(self.gpa);
    }

    /// About how many bytes one more node needs.
    pub fn nodeSize(self: *const Memory) usize {
        return self.code_length + (self.options.degreeOn(0) + 2) * @sizeOf(Neighbor);
    }

    /// Adds a vector. Returns its node, which is an older one if that has the same code.
    pub fn addRow(self: *Memory, code: []const u8) !u32 {
        var graph: nearest_graph.Graph(Memory) = .{
            .gpa = self.gpa,
            .nodes = self,
            .options = self.options,
            .room = self.room,
        };
        defer self.room = graph.room;
        const node = try self.add(code);
        if (try nearest_graph.connect(&graph, node, self.codeAt(node))) |other| {
            self.removeLast();
            return other;
        }
        const level = self.options.levelOf(node);
        if (self.start == null or self.start.?.level < level) {
            self.start = .{ .node = node, .level = level };
        }
        return node;
    }

    fn add(self: *Memory, code: []const u8) Allocator.Error!u32 {
        assert(code.len == self.code_length);
        const node = self.count;
        const level = self.options.levelOf(node);
        const none: Neighbor = .{ .distance = 0, .node = 0 };
        try self.codes.appendSlice(self.gpa, code);
        try self.lists.appendNTimes(self.gpa, none, self.options.degreeOn(0));
        try self.counts.append(self.gpa, 0);
        try self.upper_places.append(self.gpa, @intCast(self.upper_counts.items.len));
        try self.upper_counts.appendNTimes(self.gpa, 0, level);
        try self.upper_lists.appendNTimes(self.gpa, none, @as(usize, level) * self.options.degree);
        try self.visits.append(self.gpa, self.search_number);
        self.count += 1;
        return node;
    }

    /// Takes back the last `add`.
    fn removeLast(self: *Memory) void {
        self.count -= 1;
        self.codes.shrinkRetainingCapacity(self.count * self.code_length);
        self.lists.shrinkRetainingCapacity(self.count * self.options.degreeOn(0));
        self.counts.shrinkRetainingCapacity(self.count);
        // SAFETY: each node has one.
        const first = self.upper_places.pop() orelse unreachable;
        self.upper_counts.shrinkRetainingCapacity(first);
        self.upper_lists.shrinkRetainingCapacity(@as(usize, first) * self.options.degree);
        self.visits.shrinkRetainingCapacity(self.count);
    }

    pub fn codeAt(self: *const Memory, node: u32) []const u8 {
        return self.codes.items[node * self.code_length ..][0..self.code_length];
    }

    pub fn listAt(self: *const Memory, node: u32, level: u8) []const Neighbor {
        const room, const count = self.placeOf(node, level);
        return room[0..count.*];
    }

    fn placeOf(self: *const Memory, node: u32, level: u8) struct { []Neighbor, *u16 } {
        const length = self.options.degreeOn(level);
        if (level == 0) {
            return .{ self.lists.items[node * length ..][0..length], &self.counts.items[node] };
        }
        const place = @as(usize, self.upper_places.items[node]) + level - 1;
        const list = self.upper_lists.items[place * length ..][0..length];
        return .{ list, &self.upper_counts.items[place] };
    }

    // ── What the graph asks for ──

    pub fn top(self: *Memory) error{}!?Start {
        return self.start;
    }

    pub fn distanceTo(self: *Memory, target: []const u8, node: u32) error{}!?f32 {
        return vector_code.distance(self.measure, target, self.codeAt(node));
    }

    pub fn codeOf(self: *Memory, node: u32) error{}!?[]const u8 {
        return self.codeAt(node);
    }

    pub fn distanceOf(self: *const Memory, a: []const u8, b: []const u8) f32 {
        return vector_code.distance(self.measure, a, b);
    }

    pub fn neighborsOf(self: *Memory, node: u32, level: u8, list: *List) Allocator.Error!void {
        list.clearRetainingCapacity();
        try list.appendSlice(self.gpa, self.listAt(node, level));
    }

    pub fn setNeighbors(self: *Memory, node: u32, level: u8, list: []const Neighbor) error{}!void {
        const room, const count = self.placeOf(node, level);
        @memcpy(room[0..list.len], list);
        count.* = @intCast(list.len);
    }

    pub fn isFirstVisit(self: *Memory, node: u32) error{}!bool {
        const own = &self.visits.items[node];
        defer own.* = self.search_number;
        return own.* != self.search_number;
    }

    pub fn forgetVisits(self: *Memory) void {
        self.search_number += 1;
    }
};

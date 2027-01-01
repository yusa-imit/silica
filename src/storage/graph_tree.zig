//! A `nearest_graph.zig` in a B+Tree: the entries of an index `USING hnsw`. A node stands for all
//! rows with the same code, so that many equal vectors do not keep each other away from the rest.
//!
//! The entries, with numbers in big-endian keys:
//!
//! - `head`: what CREATE INDEX said, and the number of the next node.
//! - `list`, level, node: the neighbors of the node on the level. The list has room for all that it
//!   can have, so that most changes are written over the old ones.
//! - `code`, node: the vector, see `vector_code.zig`.
//! - `row`, node, row: nothing. The rows that the node stands for.
//! - `node`, row: the node of the row.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const BTree = @import("btree.zig").BTree;
const Cursor = @import("btree.zig").Cursor;
const Memory = @import("graph_memory.zig").Memory;
const nearest_graph = @import("nearest_graph.zig");
const Graph = nearest_graph.Graph;
const List = nearest_graph.List;
const Neighbor = nearest_graph.Neighbor;
const Options = nearest_graph.Options;
const Pages = @import("pages.zig").Pages;
const TestPages = @import("pages.zig").TestPages;
const Start = nearest_graph.Start;
const vector_code = @import("vector_code.zig");
const Measure = vector_code.Measure;

/// The key of a row in its table.
pub const RowKey = [8]u8;

const Tag = enum(u8) {
    head = 0x01,
    /// The level comes on top of it.
    list = 0x10,
    code = 0x20,
    row = 0x30,
    node = 0x40,
};

fn listKey(node: u32, level: u8) [5]u8 {
    assert(level <= nearest_graph.level_max);
    return [1]u8{@backingInt(Tag.list) + level} ++ bytesOf(node);
}

fn codeKey(node: u32) [5]u8 {
    return [1]u8{@backingInt(Tag.code)} ++ bytesOf(node);
}

fn rowKey(node: u32, row: RowKey) [13]u8 {
    return [1]u8{@backingInt(Tag.row)} ++ bytesOf(node) ++ row;
}

fn nodeKey(row: RowKey) [9]u8 {
    return [1]u8{@backingInt(Tag.node)} ++ row;
}

fn bytesOf(node: u32) [4]u8 {
    return std.mem.toBytes(std.mem.nativeToBig(u32, node));
}

/// What an index keeps for all of its nodes.
pub const Head = struct {
    measure: Measure,
    options: Options = .{},
    next_node: u32 = 0,

    const key = [1]u8{@backingInt(Tag.head)};
    const version = 1;
    const length = 10;

    fn encode(self: Head) [length]u8 {
        var bytes: [length]u8 = @splat(version);
        bytes[1] = @backingInt(self.measure);
        std.mem.writeInt(u16, bytes[2..4], self.options.degree, .little);
        std.mem.writeInt(u16, bytes[4..6], self.options.width, .little);
        std.mem.writeInt(u32, bytes[6..10], self.next_node, .little);
        return bytes;
    }

    fn decode(bytes: []const u8) !Head {
        if (bytes.len != length or bytes[0] != version) return error.PageCorrupt;
        const options: Options = .{
            .degree = std.mem.readInt(u16, bytes[2..4], .little),
            .width = std.mem.readInt(u16, bytes[4..6], .little),
        };
        if (options.degree == 0 or options.degree > nearest_graph.degree_max or options.width == 0)
            return error.PageCorrupt;
        return .{
            .measure = std.enums.fromInt(Measure, bytes[1]) orelse return error.PageCorrupt,
            .options = options,
            .next_node = std.mem.readInt(u32, bytes[6..10], .little),
        };
    }

    pub fn read(pages: *Pages, root_page_id: u32) !Head {
        var tree: BTree = .init(pages, root_page_id);
        var buffer: [64]u8 = undefined; // SAFETY: the allocator gives parts that are written.
        var own: std.heap.FixedBufferAllocator = .init(&buffer);
        const bytes = try tree.get(own.allocator(), &key) orelse return error.PageCorrupt;
        return decode(bytes);
    }
};

/// Makes an index without rows. Returns its root page.
pub fn create(pages: *Pages, head: Head) !u32 {
    const root_page_id = try BTree.create(pages);
    var tree: BTree = .init(pages, root_page_id);
    try tree.insert(&Head.key, &head.encode());
    return root_page_id;
}

/// A row that a search found.
pub const Found = struct { distance: f32, row: RowKey };

/// An index that is open for one statement.
pub const Tree = struct {
    gpa: Allocator,
    tree: BTree,
    head: Head,
    /// Keeps the codes up to the end of a change.
    arena: std.heap.ArenaAllocator,
    codes: std.AutoHashMapUnmanaged(u32, []const u8) = .empty,
    visits: std.AutoHashMapUnmanaged(u32, void) = .empty,
    is_changing: bool = false,

    pub fn open(gpa: Allocator, pages: *Pages, root_page_id: u32) !Tree {
        return .{
            .gpa = gpa,
            .tree = .init(pages, root_page_id),
            .head = try .read(pages, root_page_id),
            .arena = .init(gpa),
        };
    }

    pub fn close(self: *Tree) void {
        self.arena.deinit();
        self.visits.deinit(self.gpa);
    }

    fn graph(self: *Tree) Graph(Tree) {
        return .{ .gpa = self.gpa, .nodes = self, .options = self.head.options };
    }

    fn beginChange(self: *Tree) void {
        self.codes = .empty;
        _ = self.arena.reset(.retain_capacity);
        self.is_changing = true;
    }

    // ── Rows ──

    /// The rows near a vector, the nearest first. `width` nodes are looked for, and a node can
    /// stand for several rows. `gpa` owns what is in `found`.
    pub fn search(
        self: *Tree,
        target: []const u8,
        width: usize,
        gpa: Allocator,
        found: *std.ArrayList(Found),
    ) !void {
        found.clearRetainingCapacity();
        self.is_changing = false;
        var own = self.graph();
        defer own.deinit();
        var nodes: List = .empty;
        defer nodes.deinit(self.gpa);
        try nearest_graph.search(&own, target, width, &nodes);
        for (nodes.items) |near| {
            const prefix = rowKey(near.node, @splat(0));
            var cursor: Cursor = .init(self.gpa, &self.tree);
            defer cursor.deinit();
            try cursor.seek(&prefix);
            while (try cursor.read()) |entry| {
                if (!isOfNode(entry.key, near.node)) break;
                const row = entry.key[5..][0..8].*;
                try found.append(gpa, .{ .distance = near.distance, .row = row });
            }
        }
    }

    fn isOfNode(key: []const u8, node: u32) bool {
        const prefix = rowKey(node, @splat(0));
        return key.len == prefix.len and std.mem.eql(u8, key[0..5], prefix[0..5]);
    }

    /// Adds a row, which has no entry yet.
    pub fn insertRow(self: *Tree, row: RowKey, code: []const u8) !void {
        self.beginChange();
        const node = self.head.next_node;
        var own = self.graph();
        defer own.deinit();
        // The nodes around it compare it with their neighbors before it has an entry.
        try self.codes.put(self.arena.allocator(), node, code);
        const other = try nearest_graph.connect(&own, node, code);
        if (other == null) {
            try self.tree.insert(&codeKey(node), code);
            self.head.next_node = std.math.add(u32, node, 1) catch return error.KeyTooLarge;
            try self.tree.replace(&Head.key, &self.head.encode());
        }
        try self.nameRow(other orelse node, row);
    }

    fn nameRow(self: *Tree, node: u32, row: RowKey) !void {
        try self.tree.insert(&rowKey(node, row), "");
        try self.tree.insert(&nodeKey(row), &bytesOf(node));
    }

    /// The node of a row, or null if the index has no entry for it.
    pub fn nodeOf(self: *Tree, row: RowKey) !?u32 {
        const bytes = try self.tree.get(self.gpa, &nodeKey(row)) orelse return null;
        defer self.gpa.free(bytes);
        if (bytes.len != 4) return error.PageCorrupt;
        return std.mem.readInt(u32, bytes[0..4], .big);
    }

    /// It is no error if the row has no entry.
    pub fn deleteRow(self: *Tree, row: RowKey) !void {
        const node = try self.nodeOf(row) orelse return;
        try self.tree.delete(&nodeKey(row));
        try self.tree.delete(&rowKey(node, row));
        if (try self.hasRows(node)) return;

        self.beginChange();
        var own = self.graph();
        defer own.deinit();
        try nearest_graph.disconnect(&own, node);
        for (0..self.head.options.levelOf(node) + 1) |level| {
            try self.tree.delete(&listKey(node, @intCast(level)));
        }
        try self.tree.delete(&codeKey(node));
    }

    /// The code of the node of a row, or null if the index has no entry for it. `gpa` owns it.
    pub fn codeOfRow(self: *Tree, gpa: Allocator, row: RowKey) !?[]const u8 {
        const node = try self.nodeOf(row) orelse return null;
        const entry = try self.tree.get(gpa, &rowKey(node, row)) orelse return null;
        gpa.free(entry);
        return self.tree.get(gpa, &codeKey(node));
    }

    /// How many rows the index has.
    pub fn countRows(self: *Tree) !usize {
        var cursor: Cursor = .init(self.gpa, &self.tree);
        defer cursor.deinit();
        try cursor.seek(&.{@backingInt(Tag.node)});
        var count: usize = 0;
        while (try cursor.read()) |_| count += 1;
        return count;
    }

    fn hasRows(self: *Tree, node: u32) !bool {
        var cursor: Cursor = .init(self.gpa, &self.tree);
        defer cursor.deinit();
        try cursor.seek(&rowKey(node, @splat(0)));
        const entry = try cursor.read() orelse return false;
        return isOfNode(entry.key, node);
    }

    /// Writes the graph that CREATE INDEX made in memory into an index that has nothing yet.
    /// `nodes` has the node of each row, in the order of the rows.
    pub fn fill(
        self: *Tree,
        memory: *const Memory,
        rows: []const RowKey,
        nodes: []const u32,
    ) !void {
        assert(self.head.next_node == 0);
        const options = self.head.options;
        for (0..nearest_graph.level_max + 1) |place| {
            const level: u8 = @intCast(place);
            for (0..memory.count) |i| {
                const node: u32 = @intCast(i);
                if (options.levelOf(node) < level) continue;
                try self.insertList(node, level, memory.listAt(node, level));
            }
        }
        for (0..memory.count) |i| {
            const node: u32 = @intCast(i);
            try self.tree.insert(&codeKey(node), memory.codeAt(node));
        }
        for (rows, nodes) |row, node| try self.nameRow(node, row);
        self.head.next_node = memory.count;
        try self.tree.replace(&Head.key, &self.head.encode());
    }

    // ── Lists ──

    const list_length_max = 2 + 2 * nearest_graph.degree_max * 8;

    /// The count, and then the distance and the number of each neighbor.
    fn encodeList(
        self: *const Tree,
        level: u8,
        list: []const Neighbor,
        buffer: *[list_length_max]u8,
    ) []const u8 {
        const room = self.head.options.degreeOn(level);
        assert(list.len <= room);
        const bytes = buffer[0 .. 2 + 8 * room];
        @memset(bytes, 0);
        std.mem.writeInt(u16, bytes[0..2], @intCast(list.len), .little);
        for (list, 0..) |neighbor, i| {
            const own = bytes[2 + 8 * i ..][0..8];
            std.mem.writeInt(u32, own[0..4], @bitCast(neighbor.distance), .little);
            std.mem.writeInt(u32, own[4..8], neighbor.node, .little);
        }
        return bytes;
    }

    fn insertList(self: *Tree, node: u32, level: u8, list: []const Neighbor) !void {
        var buffer: [list_length_max]u8 = undefined; // SAFETY: only the written part is used.
        try self.tree.insert(&listKey(node, level), self.encodeList(level, list, &buffer));
    }

    // ── What the graph asks for ──

    pub fn top(self: *Tree) !?Start {
        var cursor: Cursor = .init(self.gpa, &self.tree);
        defer cursor.deinit();
        try cursor.seekBefore(&.{@backingInt(Tag.list) + nearest_graph.level_max + 1});
        const entry = try cursor.prev() orelse return null;
        defer cursor.freeEntry(entry);
        if (entry.key.len != 5 or entry.key[0] < @backingInt(Tag.list)) return null;
        return .{
            .node = std.mem.readInt(u32, entry.key[1..5], .big),
            .level = entry.key[0] - @backingInt(Tag.list),
        };
    }

    pub fn distanceTo(self: *Tree, target: []const u8, node: u32) !?f32 {
        if (self.is_changing) {
            const code = try self.codeOf(node) orelse return null;
            return self.distanceOf(target, code);
        }
        const code = try self.tree.get(self.gpa, &codeKey(node)) orelse return null;
        defer self.gpa.free(code);
        if (code.len != target.len) return error.PageCorrupt;
        return self.distanceOf(target, code);
    }

    pub fn codeOf(self: *Tree, node: u32) !?[]const u8 {
        const arena = self.arena.allocator();
        const place = try self.codes.getOrPut(arena, node);
        if (place.found_existing) return if (place.value_ptr.len > 0) place.value_ptr.* else null;
        place.value_ptr.* = "";
        const code = try self.tree.get(arena, &codeKey(node)) orelse return null;
        place.value_ptr.* = code;
        return code;
    }

    pub fn distanceOf(self: *const Tree, a: []const u8, b: []const u8) f32 {
        return vector_code.distance(self.head.measure, a, b);
    }

    pub fn neighborsOf(self: *Tree, node: u32, level: u8, list: *List) !void {
        list.clearRetainingCapacity();
        const bytes = try self.tree.get(self.gpa, &listKey(node, level)) orelse return;
        defer self.gpa.free(bytes);
        if (bytes.len < 2) return error.PageCorrupt;
        const count = std.mem.readInt(u16, bytes[0..2], .little);
        if (bytes.len < 2 + 8 * @as(usize, count)) return error.PageCorrupt;
        try list.ensureTotalCapacity(self.gpa, count);
        for (0..count) |i| {
            const own = bytes[2 + 8 * i ..][0..8];
            list.appendAssumeCapacity(.{
                .distance = @bitCast(std.mem.readInt(u32, own[0..4], .little)),
                .node = std.mem.readInt(u32, own[4..8], .little),
            });
        }
    }

    /// The lists of a new node are there from now on.
    pub fn setNeighbors(self: *Tree, node: u32, level: u8, list: []const Neighbor) !void {
        if (node == self.head.next_node) return self.insertList(node, level, list);
        var buffer: [list_length_max]u8 = undefined; // SAFETY: only the written part is used.
        const bytes = self.encodeList(level, list, &buffer);
        try self.tree.replace(&listKey(node, level), bytes);
    }

    pub fn isFirstVisit(self: *Tree, node: u32) !bool {
        return !(try self.visits.getOrPut(self.gpa, node)).found_existing;
    }

    pub fn forgetVisits(self: *Tree) void {
        self.visits.clearRetainingCapacity();
    }
};

// ── Tests ──

const testing = std.testing;
const dimensions_for_test = 20;

const TestVector = struct {
    numbers: [dimensions_for_test]f32,

    fn random(source: std.Random) TestVector {
        var self: TestVector = .{ .numbers = @splat(0) };
        // Around one of a few points.
        const center: f32 = @floatFromInt(source.uintLessThan(u8, 5));
        for (&self.numbers) |*number| number.* = 3 * center + source.floatNorm(f32);
        return self;
    }

    fn at(self: *const TestVector, place: usize) f32 {
        return self.numbers[place];
    }

    fn code(self: *const TestVector) [vector_code.lengthOf(dimensions_for_test)]u8 {
        // SAFETY: `encode` writes all of it.
        var bytes: [vector_code.lengthOf(dimensions_for_test)]u8 = undefined;
        testing.expect(vector_code.encode(.l2, self, at, &bytes)) catch unreachable;
        return bytes;
    }
};

fn rowForTest(i: usize) RowKey {
    return std.mem.toBytes(std.mem.nativeToBig(u64, i));
}

/// Checks that a search with each vector finds what is nearest to it, mostly.
fn expectGoodAnswers(tree: *Tree, vectors: []const TestVector, is_there: []const bool) !void {
    const gpa = testing.allocator;
    var found: std.ArrayList(Found) = .empty;
    defer found.deinit(gpa);
    var right_count: usize = 0;
    var wanted_count: usize = 0;
    for (0..20) |i| {
        const target = vectors[i * 7 % vectors.len].code();
        try tree.search(&target, 40, gpa, &found);
        var last: f32 = -std.math.inf(f32);
        for (found.items) |*own| {
            const place = std.mem.readInt(u64, &own.row, .big);
            try testing.expect(is_there[place]);
            try testing.expectEqual(tree.distanceOf(&target, &vectors[place].code()), own.distance);
            try testing.expect(own.distance >= last);
            last = own.distance;
        }
        // How many of the ten nearest are there?
        var nearer: [10]f32 = @splat(std.math.inf(f32));
        for (vectors, is_there) |*vector, there| {
            if (!there) continue;
            const own = tree.distanceOf(&target, &vector.code());
            if (own >= nearer[9]) continue;
            nearer[9] = own;
            std.mem.sort(f32, &nearer, {}, std.sort.asc(f32));
        }
        for (nearer, 0..) |distance, k| {
            if (std.math.isInf(distance)) break;
            wanted_count += 1;
            if (k < found.items.len and found.items[k].distance == distance) right_count += 1;
        }
    }
    try testing.expect(right_count * 100 >= wanted_count * 95);
}

test "a graph in a tree finds the rows near a vector, also after others are gone" {
    const gpa = testing.allocator;
    var fixture: TestPages = undefined;
    try fixture.init(1024, 2000);
    defer fixture.deinit();
    const root = try create(&fixture.pages, .{ .measure = .l2, .options = .{ .degree = 6 } });

    var prng: std.Random.DefaultPrng = .init(3);
    const random = prng.random();
    var vectors: [400]TestVector = undefined; // SAFETY: the loop fills all of them.
    for (&vectors, 0..) |*vector, i| {
        // Some are there several times.
        vector.* = if (i % 10 == 9) vectors[random.uintLessThan(usize, i)] else .random(random);
    }
    var is_there: [vectors.len]bool = @splat(false);
    {
        var tree: Tree = try .open(gpa, &fixture.pages, root);
        defer tree.close();
        var found: std.ArrayList(Found) = .empty;
        defer found.deinit(gpa);
        try tree.search(&vectors[0].code(), 10, gpa, &found);
        try testing.expectEqual(0, found.items.len);
        for (&vectors, &is_there, 0..) |*vector, *there, i| {
            try tree.insertRow(rowForTest(i), &vector.code());
            there.* = true;
        }
        try expectGoodAnswers(&tree, &vectors, &is_there);
        try testing.expectEqual(vectors.len, try tree.countRows());
    }
    try fixture.reopen();
    var tree: Tree = try .open(gpa, &fixture.pages, root);
    defer tree.close();
    try testing.expectEqual(6, tree.head.options.degree);
    try expectGoodAnswers(&tree, &vectors, &is_there);
    while (true) {
        const left = std.mem.count(bool, &is_there, &.{true});
        if (left == 0) break;
        for (0..left / 2 + 1) |_| {
            const i = random.uintLessThan(usize, vectors.len);
            const place = for (0..vectors.len) |step| {
                const own = (i + step) % vectors.len;
                if (is_there[own]) break own;
            } else break;
            try tree.deleteRow(rowForTest(place));
            try tree.deleteRow(rowForTest(place)); // Nothing is left to do.
            is_there[place] = false;
        }
        try expectGoodAnswers(&tree, &vectors, &is_there);
    }
    // Only the head is left.
    try testing.expectEqual(1, try tree.tree.guessEntryCount());
}

test "a graph that was made in memory goes on in a tree" {
    const gpa = testing.allocator;
    var fixture: TestPages = undefined;
    try fixture.init(4096, 2000);
    defer fixture.deinit();
    const options: Options = .{ .degree = 4, .width = 20 };
    const root = try create(&fixture.pages, .{ .measure = .l2, .options = options });
    var tree: Tree = try .open(gpa, &fixture.pages, root);
    defer tree.close();

    var prng: std.Random.DefaultPrng = .init(5);
    var vectors: [300]TestVector = undefined; // SAFETY: the loop fills all of them.
    for (&vectors) |*vector| vector.* = .random(prng.random());
    vectors[7] = vectors[3];

    var memory: Memory = .init(gpa, .l2, options, vectors[0].code().len);
    defer memory.deinit();
    var rows: [200]RowKey = undefined; // SAFETY: the loop fills both.
    var nodes: [200]u32 = undefined;
    for (&rows, &nodes, 0..) |*row, *node, i| {
        row.* = rowForTest(i);
        node.* = try memory.addRow(&vectors[i].code());
    }
    try testing.expectEqual(199, memory.count);
    try testing.expectEqual(3, nodes[7]);
    try tree.fill(&memory, &rows, &nodes);
    var is_there: [vectors.len]bool = @splat(false);
    @memset(is_there[0..200], true);
    try expectGoodAnswers(&tree, &vectors, &is_there);
    for (200..vectors.len) |i| try tree.insertRow(rowForTest(i), &vectors[i].code());
    @memset(&is_there, true);
    try expectGoodAnswers(&tree, &vectors, &is_there);
}

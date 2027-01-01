//! Chooses the order in which joins read their tables.
//!
//! Every join has the rows of the tables before it on its left side, and one more table on its
//! right side: `JoinOp` puts the rows of that one into a hash table, or finds them through an
//! index. So what counts is how many rows there are after each step. `row_guess.zig` knows how
//! many each table has, and this file how many are left when the conditions between them are true.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

/// Some of the tables, with a bit for each.
pub const Set = u64;
pub const table_count_max = @bitSizeOf(Set);
/// With more tables than this, not all orders are compared.
const compared_count_max = 10;

/// What it costs to do something with a row, if to read one from a table is 1.
const find_cost = 4;
const store_cost = 2;
const ask_cost = 1;
const make_cost = 1;

/// An order that is about as good as that of the statement is not worth a surprise.
const gain_min = 1.25;
/// Nor is one for joins that are over in no time.
const cost_min = 2000;

pub const Table = struct {
    /// About how many rows its own conditions leave.
    row_count: f64,
    /// About how many have to be read to find them. One through an index counts as several.
    read_count: f64,
};

/// Columns of several tables that are all equal in a row of the result.
pub const Class = struct {
    /// Each is of another table.
    members: []const Member,

    pub const Member = struct {
        table: usize,
        /// About how many different values the column has.
        distinct: f64,
        /// About how many rows of the table an index finds for one value. Null if there is none.
        found: ?f64 = null,
    };

    pub fn tables(self: *const Class) Set {
        var set: Set = 0;
        for (self.members) |*member| set |= bit(member.table);
        return set;
    }

    /// Of all pairs of rows, the share that has the same value: each value of the column with the
    /// fewest of them is in the others too.
    fn shareIn(self: *const Class, set: Set) f64 {
        var share: f64 = 1;
        var fewest: f64 = 0;
        for (self.members) |*member| if (has(set, member.table)) {
            share /= member.distinct;
            fewest = if (fewest == 0) member.distinct else @min(fewest, member.distinct);
        };
        return if (fewest == 0) 1 else share * fewest;
    }
};

/// Another condition that reads several tables.
pub const Link = struct {
    tables: Set,
    /// The share of the rows for which it is true.
    share: f64,
    /// Whether it says that a value of one table is equal to a value of another one.
    is_tie: bool = false,
};

/// Columns that are unique together. They have fewer pairs of values than their numbers of
/// different values would make.
pub const Key = struct {
    table: usize,
    /// The place in `Graph.classes` of each of its columns.
    classes: []const usize,
    /// How many times fewer.
    share: f64,
};

pub const Graph = struct {
    tables: []const Table,
    classes: []const Class = &.{},
    links: []const Link = &.{},
    keys: []const Key = &.{},

    /// A clearly faster order than `written`, or null. The arena owns it.
    pub fn findFaster(
        self: *const Graph,
        arena: Allocator,
        written: []const usize,
    ) Allocator.Error!?[]const usize {
        assert(written.len == self.tables.len);
        if (self.tables.len > table_count_max or !self.isConnected()) return null;
        const written_cost = self.costOf(written);
        if (written_cost < cost_min or !std.math.isFinite(written_cost)) return null;
        const best = if (self.tables.len <= compared_count_max)
            try self.findBest(arena)
        else
            try self.findGood(arena);
        const best_cost = self.costOf(best);
        return if (best_cost * gain_min < written_cost) best else null;
    }

    /// Whether equal values lead from each table to all others.
    fn isConnected(self: *const Graph) bool {
        var joined: Set = 1;
        var count: usize = 1;
        while (true) {
            const before = count;
            for (0..self.tables.len) |table| {
                if (has(joined, table) or !self.isTied(joined, table)) continue;
                joined |= bit(table);
                count += 1;
            }
            if (count == before) return count == self.tables.len;
        }
    }

    fn isTied(self: *const Graph, joined: Set, table: usize) bool {
        for (self.classes) |*class| {
            const tables = class.tables();
            if (has(tables, table) and tables & joined != 0) return true;
        }
        for (self.links) |*link| {
            if (link.is_tie and has(link.tables, table) and
                link.tables & ~(joined | bit(table)) == 0) return true;
        }
        return false;
    }

    /// About how many rows the joins of these tables have.
    fn rowCount(self: *const Graph, set: Set) f64 {
        var count: f64 = 1;
        for (self.tables, 0..) |*table, i| if (has(set, i)) {
            count *= @max(1, table.row_count);
        };
        for (self.classes) |*class| count *= class.shareIn(set);
        for (self.links) |*link| if (link.tables & ~set == 0) {
            count *= link.share;
        };
        for (self.keys) |*key| if (self.isKeyKnown(key, set)) {
            count /= key.share;
        };
        return @max(1, count);
    }

    /// Whether other tables give a value to each column of a key.
    fn isKeyKnown(self: *const Graph, key: *const Key, set: Set) bool {
        if (!has(set, key.table)) return false;
        return for (key.classes) |class| {
            const others = self.classes[class].tables() & ~bit(key.table);
            if (others & set == 0) break false;
        } else true;
    }

    fn costOf(self: *const Graph, order: []const usize) f64 {
        var cost = self.tables[order[0]].read_count;
        var joined = bit(order[0]);
        var count = self.rowCount(joined);
        for (order[1..]) |table| {
            const next_count = self.rowCount(joined | bit(table));
            cost += self.stepCost(joined, count, table, next_count);
            joined |= bit(table);
            count = next_count;
        }
        return cost;
    }

    /// What it costs to join `table` to the `joined` ones, which have `count` rows.
    fn stepCost(
        self: *const Graph,
        joined: Set,
        count: f64,
        table: usize,
        next_count: f64,
    ) f64 {
        const next = &self.tables[table];
        var reading = next.read_count + next.row_count * store_cost;
        for (self.classes) |*class| {
            if (class.tables() & joined == 0) continue;
            for (class.members) |*member| if (member.table == table) {
                const found = member.found orelse continue;
                reading = @min(reading, count * @max(1, found) * find_cost);
            };
        }
        const pairs = if (self.isTied(joined, table)) count else count * @max(1, next.row_count);
        return reading + pairs * ask_cost + next_count * make_cost;
    }

    /// The best order of all. The best one for some tables begins with the best one for all of them
    /// but the last, since only the set of tables counts for the steps behind.
    fn findBest(self: *const Graph, arena: Allocator) Allocator.Error![]const usize {
        const table_count = self.tables.len;
        assert(table_count <= compared_count_max);
        const Best = struct { cost: f64 = std.math.inf(f64), last: usize = 0, row_count: f64 = 0 };
        const bests = try arena.alloc(Best, @as(usize, 1) << @intCast(table_count));
        @memset(bests, .{});
        for (self.tables, 0..) |*table, i| {
            const count = self.rowCount(bit(i));
            bests[@intCast(bit(i))] = .{ .cost = table.read_count, .last = i, .row_count = count };
        }
        for (bests, 0..) |*best, set| {
            if (best.cost == std.math.inf(f64)) continue;
            for (0..table_count) |table| {
                if (has(set, table) or !self.isTied(set, table)) continue;
                const next = &bests[@intCast(set | bit(table))];
                if (next.row_count == 0) next.row_count = self.rowCount(set | bit(table));
                const step = self.stepCost(set, best.row_count, table, next.row_count);
                if (best.cost + step >= next.cost) continue;
                next.cost = best.cost + step;
                next.last = table;
            }
        }
        const order = try arena.alloc(usize, table_count);
        var set = bests.len - 1;
        var i = table_count;
        while (i > 0) {
            i -= 1;
            order[i] = bests[set].last;
            set &= ~@as(usize, @intCast(bit(order[i])));
        }
        return order;
    }

    /// Of the orders that begin with one of the smallest tables and go on with the cheapest step
    /// each time, the best one.
    fn findGood(self: *const Graph, arena: Allocator) Allocator.Error![]const usize {
        const start_count = 4;
        const starts = try arena.alloc(usize, self.tables.len);
        for (starts, 0..) |*start, i| start.* = i;
        std.mem.sort(usize, starts, self, isSmaller);
        var best: ?[]const usize = null;
        for (starts[0..@min(start_count, starts.len)]) |start| {
            const order = try self.goOnFrom(arena, start);
            if (best) |other| if (self.costOf(other) <= self.costOf(order)) continue;
            best = order;
        }
        return best.?;
    }

    fn isSmaller(self: *const Graph, a: usize, b: usize) bool {
        return self.tables[a].read_count < self.tables[b].read_count;
    }

    fn goOnFrom(self: *const Graph, arena: Allocator, start: usize) Allocator.Error![]const usize {
        const order = try arena.alloc(usize, self.tables.len);
        order[0] = start;
        var joined = bit(start);
        var count = self.rowCount(joined);
        for (order[1..]) |*place| {
            var best: ?struct { table: usize, cost: f64, count: f64 } = null;
            for (0..self.tables.len) |table| {
                if (has(joined, table) or !self.isTied(joined, table)) continue;
                const next_count = self.rowCount(joined | bit(table));
                const cost = self.stepCost(joined, count, table, next_count);
                if (best) |other| if (other.cost <= cost) continue;
                best = .{ .table = table, .cost = cost, .count = next_count };
            }
            place.* = best.?.table; // Equal values lead from each table to all others.
            joined |= bit(place.*);
            count = best.?.count;
        }
        return order;
    }
};

pub fn bit(table: usize) Set {
    return @as(Set, 1) << @intCast(table);
}

pub fn has(set: Set, table: usize) bool {
    return set & bit(table) != 0;
}

// ── Tests ────────────────────────────

const testing = std.testing;

fn expectOrder(graph: *const Graph, written: []const usize, expected: ?[]const usize) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const order = try graph.findFaster(arena.allocator(), written);
    if (expected) |wanted| {
        try testing.expectEqualSlices(usize, wanted, order orelse return error.NoFasterOrder);
    } else try testing.expectEqual(null, order);
}

/// Customers, their orders, and the lines of these.
fn shop(customers: Table, orders: Table, lines: Table) Graph {
    const static = struct {
        var tables: [3]Table = undefined; // SAFETY: set below.
        const classes = [_]Class{
            .{ .members = &.{
                .{ .table = 0, .distinct = 1000, .found = 1 },
                .{ .table = 1, .distinct = 1000, .found = 10 },
            } },
            .{ .members = &.{
                .{ .table = 1, .distinct = 10_000, .found = 1 },
                .{ .table = 2, .distinct = 10_000, .found = 4 },
            } },
        };
    };
    static.tables = .{ customers, orders, lines };
    return .{ .tables = &static.tables, .classes = &static.classes };
}

test "the table with the fewest rows comes first" {
    const customers: Table = .{ .row_count = 1000, .read_count = 1000 };
    const orders: Table = .{ .row_count = 10_000, .read_count = 10_000 };
    const lines: Table = .{ .row_count = 40_000, .read_count = 40_000 };
    // A few orders: what belongs to them is found through indexes.
    var graph = shop(customers, .{ .row_count = 5, .read_count = 20 }, lines);
    try expectOrder(&graph, &.{ 2, 1, 0 }, &.{ 1, 0, 2 });
    // One line.
    graph = shop(customers, orders, .{ .row_count = 1, .read_count = 4 });
    try expectOrder(&graph, &.{ 0, 1, 2 }, &.{ 2, 1, 0 });
    // One customer.
    graph = shop(.{ .row_count = 1, .read_count = 4 }, orders, lines);
    try expectOrder(&graph, &.{ 2, 1, 0 }, &.{ 0, 1, 2 });
    try expectOrder(&graph, &.{ 0, 1, 2 }, null);
    // All of them: no order saves much.
    graph = shop(customers, orders, lines);
    try expectOrder(&graph, &.{ 0, 1, 2 }, null);
    try expectOrder(&graph, &.{ 1, 0, 2 }, null);
}

test "small tables stay as they are" {
    const few: Table = .{ .row_count = 20, .read_count = 20 };
    var graph = shop(.{ .row_count = 1, .read_count = 1 }, few, few);
    try expectOrder(&graph, &.{ 2, 1, 0 }, null);
}

test "tables that nothing ties together stay as they are" {
    const many: Table = .{ .row_count = 100_000, .read_count = 100_000 };
    const one: Table = .{ .row_count = 1, .read_count = 1 };
    const graph: Graph = .{
        .tables = &.{ many, many, one },
        .classes = &.{.{ .members = &.{
            .{ .table = 0, .distinct = 100_000 },
            .{ .table = 1, .distinct = 100_000 },
        } }},
        // It leaves pairs out, but nobody can look for them.
        .links = &.{.{ .tables = 0b101, .share = 0.001 }},
    };
    try expectOrder(&graph, &.{ 0, 1, 2 }, null);
}

test "columns that are equal to a third one tie their tables" {
    // Regions have nations, and nations have both customers and suppliers.
    const nations: Table = .{ .row_count = 5, .read_count = 25 };
    const customers: Table = .{ .row_count = 3000, .read_count = 3000 };
    const orders: Table = .{ .row_count = 30_000, .read_count = 30_000 };
    const graph: Graph = .{
        .tables = &.{ customers, orders, nations },
        .classes = &.{
            .{ .members = &.{
                .{ .table = 0, .distinct = 3000, .found = 1 },
                .{ .table = 1, .distinct = 3000, .found = 10 },
            } },
            .{ .members = &.{
                .{ .table = 0, .distinct = 25, .found = 120 },
                .{ .table = 2, .distinct = 25 },
            } },
        },
    };
    try expectOrder(&graph, &.{ 1, 0, 2 }, &.{ 2, 0, 1 });
}

test "the columns of a key belong together" {
    // For each line, the stock of its product at its supplier.
    const lines: Table = .{ .row_count = 60_000, .read_count = 60_000 };
    const stock: Table = .{ .row_count = 8000, .read_count = 8000 };
    var graph: Graph = .{
        .tables = &.{ lines, stock },
        .classes = &.{
            .{ .members = &.{
                .{ .table = 0, .distinct = 2000 },
                .{ .table = 1, .distinct = 2000 },
            } },
            .{ .members = &.{
                .{ .table = 0, .distinct = 200 },
                .{ .table = 1, .distinct = 200 },
            } },
        },
        .keys = &.{.{ .table = 1, .classes = &.{ 0, 1 }, .share = 8000.0 / 400_000.0 }},
    };
    try testing.expectApproxEqRel(60_000, graph.rowCount(0b11), 1e-9);
    graph.keys = &.{};
    try testing.expectApproxEqRel(1200, graph.rowCount(0b11), 1e-9);
}

test "many tables" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    // Each has the key of the one before it. The last one has one row that is wanted.
    const tables = try gpa.alloc(Table, table_count_max);
    @memset(tables, .{ .row_count = 1000, .read_count = 1000 });
    tables[tables.len - 1] = .{ .row_count = 1, .read_count = 4 };
    const classes = try gpa.alloc(Class, tables.len - 1);
    for (classes, 0..) |*class, i| {
        const members = try gpa.alloc(Class.Member, 2);
        members[0] = .{ .table = i, .distinct = 1000, .found = 1 };
        members[1] = .{ .table = i + 1, .distinct = 1000, .found = 1 };
        class.* = .{ .members = members };
    }
    const graph: Graph = .{ .tables = tables, .classes = classes };
    const written = try gpa.alloc(usize, tables.len);
    for (written, 0..) |*table, i| table.* = i;
    const order = (try graph.findFaster(gpa, written)).?;
    for (order, 0..) |table, i| try testing.expectEqual(tables.len - 1 - i, table);
}

//! The entries of a GiST index over a range or a multirange. It finds the ranges that overlap
//! another one, or that have a value in them, wherever they begin and however long they are.
//!
//! An order by one end does not do that: a range that begins long before a value can still have it.
//! So a range is kept under a number between its ends, its node: the first one that a search in a
//! binary tree of all numbers meets on its way from the root. Ranges that have a value `v` in them
//! and are not under a number between the ends that are asked for can only be under the few nodes
//! on the way to `v`, at most one for each bit of a number. This is the relational interval tree
//! of Kriegel, Pötke and Seidl (2000).
//!
//! Each row has two entries, one with the lower end behind the node and one with the upper end.
//! The values of the other columns of the index come first. PostgreSQL finds the same rows with a
//! tree of boxes.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const IndexInfo = catalog.IndexInfo;
const TableInfo = catalog.TableInfo;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const exclusion = @import("exclusion.zig");
const Pages = @import("../storage/pages.zig").Pages;
const range_function = @import("range_function.zig");
const range_mod = @import("range.zig");
const Range = range_mod.Range;
const Relation = range_mod.Relation;
const table_index = @import("table_index.zig");
const Span = table_index.Span;
const value_key = @import("value_key.zig");
const Value = @import("executor.zig").Value;

/// Where the values of the columns of an index are in its entries.
pub const Layout = struct {
    /// The column that the entries are about.
    place: usize,
    /// The operators of the columns if the index is that of an EXCLUDE.
    signs: ?[]const []const u8,

    pub fn of(db: *Database, table: *const TableInfo, index: *const IndexInfo) EngineError!Layout {
        assert(index.gin_opclass == .range_ops);
        const signs = exclusion.signsOf(table, index);
        const rule = if (index.isPlain()) null else try db.index_rules.of(db, table, index);
        defer if (rule) |opened| opened.release();
        var first: ?usize = null;
        for (0..index.columnCount()) |i| {
            const expression = if (rule) |opened| opened.expressions[i] else null;
            const own: cast.Target = if (expression) |typed|
                typed.type
            else
                .ofColumn(&table.columns[index.columnAt(i)]);
            if (!range_function.isRange(own)) continue;
            if (first == null) first = i;
            // One that has to be equal can stand before another one.
            if (signs) |texts| if (std.mem.eql(u8, texts[i], "=")) continue;
            return .{ .place = i, .signs = signs };
        }
        return .{ .place = first orelse return EngineError.StorageError, .signs = signs };
    }

    /// Whether the value of a column stands before the entries of a row. For another operator than
    /// `=`, it would keep the rows apart that the constraint has to find.
    pub fn isInGroup(self: *const Layout, i: usize) bool {
        if (i == self.place) return false;
        const signs = self.signs orelse return true;
        return std.mem.eql(u8, signs[i], "=");
    }

    pub fn groupOf(
        self: *const Layout,
        arena: Allocator,
        pages: *const Pages,
        values: []const Value,
    ) ![]const u8 {
        var others: std.ArrayList(Value) = .empty;
        for (values, 0..) |value, i| if (self.isInGroup(i)) try others.append(arena, value);
        if (others.items.len == 0) return "";
        return table_index.keyOf(arena, pages, others.items, values.len);
    }
};

/// The keys of the entries of a row with these values in the columns of an index. `arena` owns
/// them.
pub fn keysFor(
    db: *Database,
    arena: Allocator,
    table: *const TableInfo,
    index: *const IndexInfo,
    values: []const Value,
) ![]const []const u8 {
    const layout: Layout = try .of(db, table, index);
    if (values[layout.place] == .null_value) return &.{};
    const group = try layout.groupOf(arena, db.pages, values);
    return keysOf(arena, group, values[layout.place]);
}

// ── Numbers ──

/// The place of a value among all others as a number. Two values can have the same one, but the
/// larger value never has the smaller number.
fn numberOf(arena: Allocator, value: Value) Allocator.Error!u64 {
    var key: std.ArrayList(u8) = .empty;
    try value_key.append(arena, &key, value);
    var bytes: [8]u8 = @splat(0);
    // The first byte is the same for all values.
    const count = @min(key.items.len - 1, bytes.len);
    @memcpy(bytes[0..count], key.items[1..][0..count]);
    return std.mem.readInt(u64, &bytes, .big);
}

/// All numbers from one end of a range to the other. Both ends belong to it here, because the
/// condition is asked again of each row that is found.
const Interval = struct {
    low: u64,
    high: u64,

    /// Null for the empty range.
    fn of(arena: Allocator, parts: []const Range) Allocator.Error!?Interval {
        const range = range_mod.whole(parts);
        if (range.is_empty) return null;
        return .{
            .low = if (range.lower == .null_value) 0 else try numberOf(arena, range.lower),
            .high = if (range.upper == .null_value)
                std.math.maxInt(u64)
            else
                try numberOf(arena, range.upper),
        };
    }

    /// The number between the ends that can be divided by two the most times.
    fn node(self: Interval) u64 {
        assert(self.low <= self.high);
        const differing = self.low ^ self.high;
        if (differing == 0) return self.low;
        const bit: u6 = @intCast(63 - @clz(differing));
        return self.high >> bit << bit;
    }
};

// ── Entries ──

/// What stands behind the values of the other columns.
const Kind = enum(u8) {
    empty = 1,
    /// The node, and the upper end.
    by_upper = 2,
    /// The node, and the lower end.
    by_lower = 3,
};

fn keyOf(
    arena: Allocator,
    group: []const u8,
    kind: Kind,
    numbers: []const u64,
) Allocator.Error![]const u8 {
    var key: std.ArrayList(u8) = try .initCapacity(arena, group.len + 1 + 8 * numbers.len);
    key.appendSliceAssumeCapacity(group);
    key.appendAssumeCapacity(@backingInt(kind));
    for (numbers) |number| {
        std.mem.writeInt(u64, key.addManyAsArrayAssumeCapacity(8), number, .big);
    }
    return key.items;
}

/// The keys of the entries of a row whose range is `value`. A NULL has none.
pub fn keysOf(
    arena: Allocator,
    group: []const u8,
    value: Value,
) Allocator.Error![]const []const u8 {
    if (value == .null_value) return &.{};
    const interval = try Interval.of(arena, range_mod.partsOf(value)) orelse {
        return arena.dupe([]const u8, &.{try keyOf(arena, group, .empty, &.{})});
    };
    const node = interval.node();
    return arena.dupe([]const u8, &.{
        try keyOf(arena, group, .by_upper, &.{ node, interval.high }),
        try keyOf(arena, group, .by_lower, &.{ node, interval.low }),
    });
}

// ── Searches ──

/// How the ranges that are wanted lie to a given one.
pub const Wanted = union(enum) {
    /// `range = given`
    equal,
    relation: Relation,
};

/// Adds the entries behind `group` of all ranges that are wanted, and of some others. Each range
/// that is wanted has one entry in them. False if they would be all ranges.
pub fn addSpans(
    arena: Allocator,
    spans: *std.ArrayList(Span),
    group: []const u8,
    wanted: Wanted,
    given: Value,
) Allocator.Error!bool {
    const parts: []const Range = if (range_mod.isValue(given))
        range_mod.partsOf(given)
    else
        // A value is a range with nothing else in it.
        &.{.{ .lower = given, .upper = given, .has_lower = true, .has_upper = true }};
    var search: Search = .{ .arena = arena, .spans = spans, .group = group };
    const relation = switch (wanted) {
        .equal => {
            const keys = try keysOf(arena, group, given);
            // The entry with the lower end, or that of the empty range.
            try spans.append(arena, try .ofPrefix(arena, keys[keys.len - 1]));
            return true;
        },
        .relation => |relation| relation,
    };
    const interval = try Interval.of(arena, parts) orelse {
        switch (relation) {
            .contains => return false, // Every range has the empty one in it.
            .is_contained => try search.addEmpty(),
            else => {}, // Nothing is before, behind or beside it.
        }
        return true;
    };
    switch (relation) {
        .overlaps => try search.addMeeting(interval),
        .contains => try search.addMeeting(.{ .low = interval.low, .high = interval.low }),
        .is_contained => {
            try search.addEmpty();
            try search.addNodes(interval.low, interval.high);
        },
        .is_before => try search.addNodes(0, interval.low),
        .is_after => try search.addNodes(interval.high, std.math.maxInt(u64)),
        .ends_not_after => try search.addNodes(0, interval.high),
        .begins_not_before => try search.addNodes(interval.low, std.math.maxInt(u64)),
        .touches => {
            try search.addMeeting(.{ .low = interval.low, .high = interval.low });
            if (interval.high == interval.low) return true;
            // A range that has both ends in it has all of the given one, and does not touch it.
            try search.addMeeting(.{ .low = interval.high, .high = interval.high });
        },
    }
    return true;
}

const Search = struct {
    arena: Allocator,
    spans: *std.ArrayList(Span),
    group: []const u8,

    /// The ranges whose node is one of these numbers.
    fn addNodes(self: *const Search, low: u64, high: u64) Allocator.Error!void {
        const last = try keyOf(self.arena, self.group, .by_lower, &.{high});
        try self.spans.append(self.arena, .{
            .low = try keyOf(self.arena, self.group, .by_lower, &.{low}),
            .high = (try Span.ofPrefix(self.arena, last)).high,
        });
    }

    fn addEmpty(self: *const Search) Allocator.Error!void {
        const key = try keyOf(self.arena, self.group, .empty, &.{});
        try self.spans.append(self.arena, try .ofPrefix(self.arena, key));
    }

    /// The ranges that have one of the numbers in them.
    fn addMeeting(self: *const Search, interval: Interval) Allocator.Error!void {
        const low, const high = .{ interval.low, interval.high };
        try self.addNodes(low, high);
        for (0..64) |i| {
            const bit: u6 = @intCast(i);
            // A node before `low` has the bits of `low` down to a one, and only zeros behind it.
            const before = low >> bit << bit;
            if (low >> bit & 1 == 1 and before < low) {
                const first = try keyOf(self.arena, self.group, .by_upper, &.{ before, low });
                const own = try keyOf(self.arena, self.group, .by_upper, &.{before});
                const end = (try Span.ofPrefix(self.arena, own)).high;
                try self.spans.append(self.arena, .{ .low = first, .high = end });
            }
            // One behind `high` has a one where `high` has a zero, and only zeros behind that.
            if (high >> bit & 1 == 0) {
                const behind = (high >> bit | 1) << bit;
                const last = try keyOf(self.arena, self.group, .by_lower, &.{ behind, high });
                try self.spans.append(self.arena, .{
                    .low = try keyOf(self.arena, self.group, .by_lower, &.{behind}),
                    .high = (try Span.ofPrefix(self.arena, last)).high,
                });
            }
        }
    }
};

// ── Tests ──

test "a search has one entry of each range that it is for" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const ends = [_]Value{
        .null_value,                              .{ .integer = std.math.minInt(i64) },
        .{ .integer = -257 },                     .{ .integer = -1 },
        .{ .integer = 0 },                        .{ .integer = 1 },
        .{ .integer = 2 },                        .{ .integer = 5 },
        .{ .integer = 6 },                        .{ .integer = 256 },
        .{ .integer = std.math.maxInt(i64) - 1 },
    };
    var values: std.ArrayList(Value) = .empty;
    try values.append(arena, .{ .multirange = &.{} });
    for (ends) |lower| for (ends) |upper| {
        const range = try arena.create(Range);
        range.* = Range.init(.int8, .{
            .lower = lower,
            .upper = upper,
            .has_lower = lower != .null_value,
        }) catch continue; // The lower end is above the upper one.
        try values.append(arena, .{ .range = range });
    };
    var keys: std.ArrayList([]const []const u8) = .empty;
    for (values.items) |value| try keys.append(arena, try keysOf(arena, "group", value));

    for (values.items) |given| for (std.enums.values(Relation)) |relation| {
        var spans: std.ArrayList(Span) = .empty;
        const is_limited =
            try addSpans(arena, &spans, "group", .{ .relation = relation }, given);
        const joined = table_index.joinSpans(spans.items);
        for (values.items, keys.items) |value, own_keys| {
            const is_wanted =
                relation.has(range_mod.partsOf(value), range_mod.partsOf(given));
            var count: usize = if (is_limited) 0 else 1;
            for (joined) |span| for (own_keys) |key| {
                if (span.has(key)) count += 1;
            };
            if (is_wanted) try std.testing.expectEqual(1, count);
        }
    };
}

test "a number of a value keeps the order" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var random_state: std.Random.DefaultPrng = .init(std.testing.random_seed);
    const random = random_state.random();
    for (0..2000) |_| {
        const a, const b = if (random.boolean()) .{
            Value{ .integer = random.int(i64) >> random.int(u6) },
            Value{ .integer = random.int(i64) >> random.int(u6) },
        } else .{
            Value{ .numeric = .{ .value = random.int(i40), .scale = random.uintLessThan(u8, 9) } },
            Value{ .numeric = .{ .value = random.int(i40), .scale = random.uintLessThan(u8, 9) } },
        };
        const order = std.math.order(try numberOf(arena, a), try numberOf(arena, b));
        if (order != .eq) try std.testing.expectEqual(order, a.compare(b));
    }
}

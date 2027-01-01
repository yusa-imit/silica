//! Copies of rows for an operator that needs many of them at once: a join, a sort or a window
//! function.
//!
//! The rows of a table have a NULL in each column that the query does not read. These take no
//! memory here, so that a table with many columns does not make a sort by one of them slow.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const Value = @import("executor.zig").Value;

/// The values of a row that are not NULL, and where they are in it.
pub const KeptRow = struct {
    places: []const u32,
    values: [*]const Value,

    /// Writes the whole row.
    pub fn load(self: *const KeptRow, values: []Value) void {
        @memset(values, .null_value);
        for (self.places, self.values) |place, value| values[place] = value;
    }

    pub fn valueAt(self: *const KeptRow, place: usize) Value {
        for (self.places, self.values) |own, value| if (own == place) return value;
        return .null_value;
    }
};

/// A row from before ALTER TABLE ADD COLUMN can be shorter.
pub fn copy(from: []const Value, to: []Value) void {
    @memcpy(to[0..from.len], from);
    @memset(to[from.len..], .null_value);
}

/// Short lists of values out of longer pieces of an arena, one for each row. To ask the arena for
/// each of them would take longer than to write the values.
pub const ValueLists = struct {
    /// What is left of the last piece.
    free: []Value = &.{},
    piece_len: usize = piece_min,

    const piece_min = 32;
    const piece_max = 2048;

    /// Nothing is in the result yet.
    pub fn take(self: *ValueLists, arena: Allocator, count: usize) Allocator.Error![]Value {
        if (self.free.len < count) {
            self.free = try arena.alloc(Value, @max(count, self.piece_len));
            self.piece_len = @min(2 * self.piece_len, piece_max);
        }
        defer self.free = self.free[count..];
        return self.free[0..count];
    }
};

pub const RowStore = struct {
    /// Has all that the rows need.
    arena: std.heap.ArenaAllocator,
    lists: ValueLists = .{},
    /// Those of the last row. Most rows have the same.
    places: []const u32 = &.{},

    pub fn init(gpa: Allocator) RowStore {
        return .{ .arena = .init(gpa) };
    }

    pub fn deinit(self: *RowStore) void {
        self.arena.deinit();
    }

    /// The rows are gone after this.
    pub fn clear(self: *RowStore) void {
        self.places = &.{};
        self.lists = .{};
        _ = self.arena.reset(.retain_capacity);
    }

    pub fn add(self: *RowStore, values: []const Value) Allocator.Error!KeptRow {
        const arena = self.arena.allocator();
        if (!self.hasSamePlaces(values)) {
            var places: std.ArrayList(u32) = .empty;
            for (values, 0..) |value, place| {
                if (value != .null_value) try places.append(arena, @intCast(place));
            }
            self.places = places.items;
        }
        const own = try self.lists.take(arena, self.places.len);
        for (own, self.places) |*to, place| to.* = try values[place].dupe(arena);
        return .{ .places = self.places, .values = own.ptr };
    }

    fn hasSamePlaces(self: *const RowStore, values: []const Value) bool {
        var count: usize = 0;
        for (values, 0..) |value, place| {
            if (value == .null_value) continue;
            if (count == self.places.len or self.places[count] != place) return false;
            count += 1;
        }
        return count == self.places.len;
    }
};

const testing = std.testing;

test "rows come back as they were" {
    var store: RowStore = .init(testing.allocator);
    defer store.deinit();
    var prng: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = prng.random();
    for (0..3) |_| {
        store.clear();
        var rows: [100][5]Value = undefined;
        var kept: [rows.len]KeptRow = undefined;
        for (&rows, &kept) |*row, *own| {
            for (row, 0..) |*value, i| value.* = switch (random.uintLessThan(u8, 8)) {
                0 => .null_value,
                1 => .{ .text = "a text" },
                else => if (i == 3) .null_value else .{ .integer = random.int(i64) },
            };
            own.* = try store.add(row);
        }
        for (&rows, &kept) |*row, *own| {
            var values: [5]Value = undefined;
            own.load(&values);
            try testing.expectEqualDeep(row, &values);
            for (row, 0..) |value, place| try testing.expectEqualDeep(value, own.valueAt(place));
        }
    }
}

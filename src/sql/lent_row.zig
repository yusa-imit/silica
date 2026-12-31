//! Rows that an operator lends. A query that counts rows or adds up their values looks at each one
//! for a moment, so nobody has to make a list of values and copies of the texts for each of them.

const std = @import("std");
const Allocator = std.mem.Allocator;

const extended = @import("extended.zig");
const executor = @import("executor.zig");
const HiddenValues = executor.HiddenValues;
const index_row = @import("index_row.zig");
const Label = @import("enumeration.zig").Label;
const LentEntry = @import("../storage/btree.zig").Cursor.LentEntry;
const Network = @import("network.zig").Network;
const numeric = @import("numeric.zig");
const Range = @import("range.zig").Range;
const Row = executor.Row;
const Value = executor.Value;
const RowNames = @import("row_names.zig").RowNames;

const ReadError = error{ OutOfMemory, InvalidRowData };

/// The memory of rows that an operator lends: each one takes the place of the one before it.
pub const LentRow = struct {
    arena: std.heap.ArenaAllocator,
    /// Which columns somebody reads, or null for all. The others are NULL.
    needed: ?[]const bool,
    values: []Value = &.{},
    /// Whether the columns that nobody reads are NULL already, from the row before.
    is_blank: bool = false,

    pub fn init(gpa: Allocator, needed: ?[]const bool) LentRow {
        return .{ .arena = .init(gpa), .needed = needed };
    }

    pub fn deinit(self: *LentRow) void {
        self.arena.child_allocator.free(self.values);
        self.arena.deinit();
    }

    /// Like `readStored`. The row needs `bytes`, and `names` with all that is in them.
    pub fn read(
        self: *LentRow,
        bytes: []const u8,
        names: *RowNames,
        defaults: ?[]const Value,
        hidden: ?HiddenValues,
    ) ReadError!Row {
        // A row has no more columns than its table: DROP COLUMN writes all rows anew.
        const values = try self.start(names);
        const own_count = names.list.len - if (hidden) |*last| last.len else 0;
        const own = values[0..own_count];
        if (!self.is_blank) @memset(own, .null_value);
        self.is_blank = true;
        const count = try lendNeeded(self.arena.allocator(), bytes, self.needed, own);
        for (own[count..], count..) |*value, place| if (isIn(self.needed, place)) {
            value.* = if (defaults) |known| known[place] else .null_value;
        };
        if (hidden) |*last| @memcpy(values[own_count..], last);
        return self.rowOf(names);
    }

    /// The place for the values of the next row, which takes that of the last one.
    fn start(self: *LentRow, names: *const RowNames) Allocator.Error![]Value {
        _ = self.arena.reset(.retain_capacity);
        if (self.values.len > 0) return self.values;
        self.values = try self.arena.child_allocator.alloc(Value, names.list.len);
        return self.values;
    }

    fn rowOf(self: *LentRow, names: *RowNames) Row {
        return .{
            .columns = names.list,
            .names = names,
            .values = self.values,
            .allocator = self.arena.child_allocator,
            .is_lent = true,
        };
    }

    /// Takes the row out of an entry of an index, with NULL in the columns that nobody needs. Null
    /// if only the table has all values. The row needs `entry` and `names`.
    pub fn readEntry(
        self: *LentRow,
        source: *const index_row.Source,
        entry: LentEntry,
        names: *RowNames,
    ) ReadError!?Row {
        const values = try self.start(names);
        @memset(values, .null_value);
        self.is_blank = false;
        const arena = self.arena.allocator();
        if (!try source.read(arena, entry, values)) return null;
        return self.rowOf(names);
    }
};

/// Like `deserializeColumns` for a row that nobody frees: its texts are parts of `data`, and what
/// else needs memory is in `arena`. The result says how many of `values` the row has.
pub fn lendColumns(
    arena: Allocator,
    data: []const u8,
    values: []Value,
) ReadError!usize {
    return lendNeeded(arena, data, null, values);
}

/// The same, without a change of the values that nobody needs.
fn lendNeeded(
    arena: Allocator,
    data: []const u8,
    needed: ?[]const bool,
    values: []Value,
) ReadError!usize {
    if (data.len < 2) return error.InvalidRowData;
    const count = std.mem.readInt(u16, data[0..2], .little);
    if (count > values.len) return error.InvalidRowData;
    var pos: usize = 2;
    for (values[0..executor.endOfNeeded(needed, count)], 0..) |*value, place| {
        const size = try executor.sizeAt(data, pos);
        if (isIn(needed, place)) value.* = try lendValue(arena, data, pos, size);
        pos += size;
    }
    return count;
}

fn isIn(needed: ?[]const bool, place: usize) bool {
    const columns = needed orelse return true;
    return place >= columns.len or columns[place];
}

fn lendValue(
    arena: Allocator,
    data: []const u8,
    start: usize,
    size: usize,
) ReadError!Value {
    const bytes = data[start..][0..size];
    const tag = bytes[0];
    return switch (tag) {
        0x03, 0x04, 0x0F, 0x10, 0x11, 0x12, 0x18, 0x19 => executor.valueOfBytes(tag, bytes[5..]),
        0x14 => .{ .@"enum" = .{
            .place = std.mem.readInt(u64, bytes[1..9], .little),
            .text = bytes[13..],
        } },
        0x1D => if (extended.isValid(bytes[5..]))
            .{ .extended = bytes[5..] }
        else
            return error.InvalidRowData,
        0x1C => .{ .numeric = numeric.load(bytes[5..]) orelse return error.InvalidRowData },
        else => (try executor.deserializeValue(arena, data, start)).value,
    };
}

// ── Tests ────────────────────────────

const testing = std.testing;

test "a lent row has the values that one of its own has" {
    const gpa = testing.allocator;
    const mood: Label = .{ .text = "good", .place = 7 };
    const range: Range = .{ .lower = .{ .integer = 1 }, .has_lower = true };
    const values = [_]Value{
        .null_value,
        .{ .integer = -5 },
        .{ .real = 0.5 },
        .{ .text = "a text" },
        .{ .blob = "\x00\xff" },
        .{ .boolean = true },
        .{ .date = 20_000 },
        .{ .time = 1 },
        .{ .timestamp = 2 },
        .{ .timestamptz = 3 },
        .{ .interval = .{ .months = 1, .days = 2, .micros = 3 } },
        .{ .numeric = .of(1234, 2) },
        .{ .numeric = .nan },
        .{ .uuid = @splat(9) },
        .{ .array = &.{ .{ .text = "x" }, .null_value } },
        .{ .record = .{ .values = &.{ .{ .integer = 1 }, .{ .text = "y" } } } },
        .{ .json = "{}" },
        .{ .jsonb = "[1]" },
        .{ .citext = "Name" },
        .{ .@"enum" = mood },
        .{ .range = &range },
        .{ .multirange = &.{range} },
        .{ .inet = try .parseInet("10.0.0.1") },
        .{ .text = "" },
    };
    const bytes = try executor.serializeRow(gpa, &values);
    defer gpa.free(bytes);
    // Two columns are newer than the row.
    const defaults = values ++ [_]Value{ .{ .text = "later" }, .null_value };
    var list: [defaults.len][]const u8 = @splat("t.a");
    const names = try RowNames.create(gpa, try gpa.dupe([]const u8, &list));
    defer names.release();

    // The row of before ALTER TABLE has only the first columns.
    const old_bytes = try executor.serializeRow(gpa, values[0..5]);
    defer gpa.free(old_bytes);

    var prng: std.Random.DefaultPrng = .init(testing.random_seed);
    for (0..100) |round| {
        var needed: [defaults.len]bool = undefined;
        const share = prng.random().uintAtMost(u8, 4);
        for (&needed) |*is_needed| is_needed.* = prng.random().uintLessThan(u8, 4) < share;
        const wanted: ?[]const bool = if (round == 0) null else &needed;
        var lent: LentRow = .init(gpa, wanted);
        defer lent.deinit();
        for (0..5) |_| {
            const stored = if (prng.random().boolean()) bytes else old_bytes;
            const own = try executor.deserializeColumns(gpa, stored, wanted);
            defer {
                for (own) |value| value.free(gpa);
                gpa.free(own);
            }
            var row = try lent.read(stored, names, &defaults, null);
            defer row.deinit();
            try testing.expectEqual(defaults.len, row.values.len);
            try testing.expectEqualDeep(own, row.values[0..own.len]);
            for (defaults[own.len..], own.len..) |default, place| {
                const expected: Value = if (isIn(wanted, place)) default else .null_value;
                try testing.expectEqualDeep(expected, row.values[place]);
            }
            const copy = try row.clone(gpa);
            defer @constCast(&copy).deinit();
            try testing.expectEqualDeep(own, copy.values[0..own.len]);
        }
    }
}

test "a damaged row is an error" {
    const gpa = testing.allocator;
    const values = [_]Value{ .{ .text = "a text" }, .{ .array = &.{.{ .text = "x" }} } };
    const bytes = try executor.serializeRow(gpa, &values);
    defer gpa.free(bytes);
    const names = try RowNames.create(gpa, try gpa.dupe([]const u8, &.{ "a", "b" }));
    defer names.release();
    var lent: LentRow = .init(gpa, null);
    defer lent.deinit();
    for (0..bytes.len) |length| {
        const row = lent.read(bytes[0..length], names, null, null);
        try testing.expectError(error.InvalidRowData, row);
    }
}

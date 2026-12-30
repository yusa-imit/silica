//! ANALYZE: says what is in the columns of a table, from some of its rows. What it finds out are
//! guesses in the way of PostgreSQL, and exact for a table with fewer rows than it looks at.
//!
//! The rows are those of leaves that are chosen by chance, and of these rows again some by chance.
//! So neither the time nor the memory grow with the table once it has more than `row_count_max`
//! leaves.

const std = @import("std");
const Allocator = std.mem.Allocator;

const btree = @import("../storage/btree.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const ColumnInfo = catalog.ColumnInfo;
const TableInfo = catalog.TableInfo;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const executor = @import("executor.zig");
const Value = executor.Value;
const interrupt = @import("interrupt.zig");
const partition_define = @import("partition_define.zig");
const stats = @import("stats.zig");
const system_types = @import("system_types.zig");
const value_key = @import("value_key.zig");

/// 300 for each entry of a list. This many show how large its parts are, with an error of a
/// hundredth.
const row_count_max = 300 * list_length_max;

/// Of the common values and of the parts between the bounds.
const list_length_max = 100;

/// Longer values are counted, but in no list.
const value_size_max = 1024;

pub fn analyze(db: *Database, name: []const u8) EngineError!void {
    const table = try db.openTable(name);
    defer table.deinit(db.allocator);
    var sample: Sample = .{ .gpa = db.allocator };
    defer sample.deinit();
    try sample.take(db, name);

    var facts: stats.TableStats = .init(db.io, @intFromFloat(@round(sample.row_count)));
    facts.page_count = sample.leaf_count;
    db.catalog.createTableStats(name, facts) catch |err| return Database.catalogError(err);
    if (sample.rows.items.len == 0) return;
    var arena_state: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena_state.deinit();
    // The partitions of a table have its columns at the same places.
    for (table.columns, 0..) |*column, place| {
        _ = arena_state.reset(.retain_capacity);
        const found = try sample.describe(arena_state.allocator(), column, place);
        db.catalog.createColumnStats(name, column.name, &found) catch |err|
            return Database.catalogError(err);
    }
}

const Sample = struct {
    gpa: Allocator,
    rows: std.ArrayList(Row) = .empty,
    /// How many rows the table has, or about how many.
    row_count: f64 = 0,
    leaf_count: usize = 0,

    const Row = struct {
        /// How many rows of the sample come before it in the table.
        place: u64,
        /// As `executor.serializeRow` writes it. A value that is too long is a NULL here.
        values: []const u8,
        long_values: []const LongValue,

        fn deinit(self: *const Row, gpa: Allocator) void {
            gpa.free(self.values);
            gpa.free(self.long_values);
        }

        fn longValue(self: *const Row, column: usize) ?LongValue {
            return for (self.long_values) |long| {
                if (long.column == column) break long;
            } else null;
        }
    };

    const LongValue = struct { column: usize, width: usize };

    fn deinit(self: *Sample) void {
        for (self.rows.items) |*row| row.deinit(self.gpa);
        self.rows.deinit(self.gpa);
    }

    /// A page with rows, and the table or partition that it belongs to.
    const Leaf = struct { table: usize, page: u32 };

    fn take(self: *Sample, db: *Database, name: []const u8) EngineError!void {
        var arena_state: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const names = try partition_define.leavesOf(db, arena, name);
        var tables: std.ArrayList(TableInfo) = .empty;
        defer for (tables.items) |*table| table.deinit(db.allocator);
        try tables.ensureTotalCapacity(arena, names.len);
        var all: std.ArrayList(Leaf) = .empty;
        for (names, 0..) |table_name, i| {
            const table = try db.openTable(table_name);
            tables.appendAssumeCapacity(table);
            var tree: btree.BTree = .init(db.pages, table.data_root_page_id);
            const pages = tree.listLeaves(arena) catch |err| return storageError(err);
            for (pages) |page| try all.append(arena, .{ .table = i, .page = page });
        }
        const leaves = all.items;
        self.leaf_count = leaves.len;

        // The same table gives the same answer each time.
        var source: std.Random.DefaultPrng = .init(leaves.len);
        const random = source.random();
        const wanted_count = @min(leaves.len, row_count_max);
        var chosen_count: usize = 0;
        var seen_count: u64 = 0;
        for (leaves, 0..) |leaf, i| {
            // So each choice of leaves is as likely as any other.
            if (random.uintLessThan(usize, leaves.len - i) >= wanted_count - chosen_count) continue;
            chosen_count += 1;
            const table = &tables.items[leaf.table];
            var tree: btree.BTree = .init(db.pages, table.data_root_page_id);
            try self.readLeaf(table, &tree, leaf.page, random, &seen_count);
        }
        if (chosen_count == 0) return; // A table without partitions.
        const share = @as(f64, @floatFromInt(leaves.len)) / @as(f64, @floatFromInt(chosen_count));
        self.row_count = @as(f64, @floatFromInt(seen_count)) * share;
        std.mem.sort(Row, self.rows.items, {}, isBefore);
    }

    fn isBefore(_: void, a: Row, b: Row) bool {
        return a.place < b.place;
    }

    fn readLeaf(
        self: *Sample,
        table: *const TableInfo,
        tree: *btree.BTree,
        leaf: u32,
        random: std.Random,
        seen_count: *u64,
    ) EngineError!void {
        const gpa = self.gpa;
        var cursor: btree.Cursor = .init(gpa, tree);
        defer cursor.deinit();
        cursor.seekLeaf(leaf) catch |err| return storageError(err);
        while (cursor.valid and cursor.page_id == leaf) {
            try interrupt.goOn();
            const entry = (cursor.next() catch |err| return storageError(err)).?;
            defer cursor.freeEntry(entry);
            const place = seen_count.*;
            seen_count.* += 1;
            // A later row takes the place of an earlier one, so that all have the same chance.
            const slot = if (place < row_count_max) place else random.uintAtMost(u64, place);
            if (slot >= row_count_max) continue;
            const row = try readRow(gpa, table, entry.value, place);
            errdefer row.deinit(gpa);
            if (slot == self.rows.items.len) {
                try self.rows.append(gpa, row);
            } else {
                self.rows.items[@intCast(slot)].deinit(gpa);
                self.rows.items[@intCast(slot)] = row;
            }
        }
    }

    fn readRow(gpa: Allocator, table: *const TableInfo, data: []const u8, place: u64) !Row {
        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const stored = Database.readRow(arena, table, data) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.StorageError;
        var long_values: std.ArrayList(LongValue) = .empty;
        for (stored.values, table.columns, 0..) |*value, *column, number| {
            const width = widthOf(column, value.*);
            if (width <= value_size_max) continue;
            try long_values.append(arena, .{ .column = number, .width = width });
            value.* = .null_value;
        }
        const values = try executor.serializeRow(gpa, stored.values);
        errdefer gpa.free(values);
        return .{
            .place = place,
            .values = values,
            .long_values = try gpa.dupe(LongValue, long_values.items),
        };
    }

    fn describe(
        self: *const Sample,
        arena: Allocator,
        column: *const ColumnInfo,
        place: usize,
    ) EngineError!stats.ColumnStats {
        const needed = try arena.alloc(bool, place + 1);
        @memset(needed, false);
        needed[place] = true;
        var facts: Facts = .{ .row_count = self.row_count, .sample_count = self.rows.items.len };
        for (self.rows.items) |*row| {
            try interrupt.goOn();
            if (row.longValue(place)) |long| {
                facts.long_count += 1;
                facts.width_sum += long.width;
                continue;
            }
            const values = executor.deserializeColumns(arena, row.values, needed) catch |err|
                return if (err == error.OutOfMemory) error.OutOfMemory else error.StorageError;
            const value = values[place];
            if (value == .null_value) {
                facts.null_count += 1;
                continue;
            }
            facts.width_sum += widthOf(column, value);
            var key: std.ArrayList(u8) = .empty;
            try value_key.append(arena, &key, value);
            const row_number = facts.items.items.len;
            try facts.items.append(arena, .{ .key = key.items, .value = value, .row = row_number });
        }
        return facts.describe(arena, column);
    }
};

/// What the rows of the sample have in one column.
const Facts = struct {
    /// Of the table.
    row_count: f64,
    sample_count: usize,
    null_count: usize = 0,
    long_count: usize = 0,
    width_sum: usize = 0,
    /// The others.
    items: std.ArrayList(Item) = .empty,

    const Item = struct {
        /// For the order of the values.
        key: []const u8,
        value: Value,
        /// How many of the others come before it in the table.
        row: usize,

        fn isBefore(_: void, a: Item, b: Item) bool {
            return switch (std.mem.order(u8, a.key, b.key)) {
                .lt => true,
                .gt => false,
                .eq => a.row < b.row,
            };
        }
    };

    /// Items with the same value.
    const Group = struct {
        start: usize,
        count: usize,

        fn isMoreCommon(_: void, a: Group, b: Group) bool {
            return if (a.count == b.count) a.start < b.start else a.count > b.count;
        }
    };

    fn describe(
        self: *Facts,
        arena: Allocator,
        column: *const ColumnInfo,
    ) Allocator.Error!stats.ColumnStats {
        const rows: f64 = @floatFromInt(self.sample_count);
        const value_count = self.items.items.len + self.long_count;
        var result: stats.ColumnStats = .{};
        // PostgreSQL has a REAL for it, and what it makes of it has the digits of one.
        const null_fraction: f32 = @floatCast(@as(f64, @floatFromInt(self.null_count)) / rows);
        result.null_fraction = null_fraction;
        const own_width = if (value_count > 0) self.width_sum / value_count else 0;
        result.width = @intCast(sizeOf(column) orelse own_width);
        if (value_count == 0) return result;
        switch (column.column_type) {
            .json, .jsonpath => return result, // Nobody can say whether two of them are equal.
            // PostgreSQL has other facts about these, which are not here.
            .tsvector, .range, .multirange => {
                result.distinct = result.null_fraction - 1;
                return result;
            },
            else => {},
        }

        const items = self.items.items;
        std.mem.sort(Item, items, {}, Item.isBefore);
        var groups: std.ArrayList(Group) = .empty;
        for (items, 0..) |*item, i| {
            if (i > 0 and std.mem.eql(u8, item.key, items[i - 1].key)) {
                groups.items[groups.items.len - 1].count += 1;
            } else try groups.append(arena, .{ .start = i, .count = 1 });
        }
        var repeated: std.ArrayList(Group) = .empty;
        for (groups.items) |group| if (group.count > 1) try repeated.append(arena, group);
        result.distinct = self.guessDistinct(
            result.null_fraction,
            groups.items.len,
            repeated.items.len,
        );

        std.mem.sort(Group, repeated.items, {}, Group.isMoreCommon);
        const common = self.chooseCommon(repeated.items, groups.items.len, &result);
        const common_values = try arena.alloc(Value, common.len);
        const fractions = try arena.alloc(f64, common.len);
        for (common, common_values, fractions) |group, *value, *fraction| {
            value.* = items[group.start].value;
            fraction.* = @as(f64, @floatFromInt(group.count)) / rows;
        }
        result.common_values = common_values;
        result.common_fractions = fractions;
        result.bounds = try self.boundsBeside(arena, common, groups.items.len);
        if (items.len > 1) result.correlation = self.correlation();
        return result;
    }

    /// How many different values the table has, if the sample has so many, and so many of them more
    /// than once. This is the estimator of Haas and Stokes that PostgreSQL has: values that come
    /// once here stand for others that the sample does not have.
    fn guessDistinct(
        self: *const Facts,
        null_fraction: f64,
        distinct: usize,
        repeated: usize,
    ) f64 {
        const sample: f64 = @floatFromInt(self.sample_count - self.null_count);
        const share = 1 - null_fraction;
        if (repeated == 0) return -share; // Each row has a value of its own.
        const once: f64 = @floatFromInt(distinct - repeated + self.long_count);
        const all = once + @as(f64, @floatFromInt(repeated));
        const total = self.row_count * share;
        // Without a value that comes once, these are all.
        const guess = sample * all / ((sample - once) + once * sample / total);
        const count = @floor(std.math.clamp(guess, all, @max(all, total)) + 0.5);
        // So many that a larger table will have more of them.
        return if (count > 0.1 * self.row_count) -(count / self.row_count) else count;
    }

    /// The groups whose values are worth a place in the list. `groups` is in the order of their
    /// counts.
    fn chooseCommon(
        self: *const Facts,
        groups: []const Group,
        distinct: usize,
        found: *const stats.ColumnStats,
    ) []const Group {
        var kept = groups[0..@min(groups.len, list_length_max)];
        const has_all = kept.len == distinct and self.long_count == 0;
        const sample: f64 = @floatFromInt(self.sample_count);
        const total = self.row_count;
        if (has_all and found.distinct > 0 or sample >= total or total <= 1) return kept;

        // A value stays if it is clearly more common than one outside of the list would be, by
        // two standard deviations of what a sample can have of it by chance.
        var others: f64 = 0;
        for (kept) |group| others += @floatFromInt(group.count);
        while (kept.len > 0) : (kept.len -= 1) {
            const count: f64 = @floatFromInt(kept[kept.len - 1].count);
            others -= count;
            const rest = std.math.clamp(1 - others / sample - found.null_fraction, 0, 1);
            const other_values = found.distinctIn(total) - @as(f64, @floatFromInt(kept.len - 1));
            const usual = if (other_values > 1) rest / other_values else rest;
            const in_table = total * count / sample;
            const variance = sample * in_table * (total - in_table) * (total - sample) /
                (total * total * (total - 1));
            if (count > usual * sample + 2 * @sqrt(variance) + 0.5) break;
        }
        return kept;
    }

    fn boundsBeside(
        self: *const Facts,
        arena: Allocator,
        common: []const Group,
        distinct: usize,
    ) Allocator.Error![]const Value {
        const count = @min(distinct - common.len, list_length_max + 1);
        if (count < 2) return &.{};
        const items = self.items.items;
        const is_common = try arena.alloc(bool, items.len);
        @memset(is_common, false);
        for (common) |group| @memset(is_common[group.start..][0..group.count], true);
        var others: std.ArrayList(Value) = .empty;
        for (items, is_common) |*item, is_listed| {
            if (!is_listed) try others.append(arena, item.value);
        }
        const bounds = try arena.alloc(Value, count);
        for (bounds, 0..) |*bound, i| {
            bound.* = others.items[i * (others.items.len - 1) / (count - 1)];
        }
        return bounds;
    }

    /// Between the places of the values in their order and those of their rows.
    fn correlation(self: *const Facts) f64 {
        const count: f64 = @floatFromInt(self.items.items.len);
        var products: f64 = 0;
        for (self.items.items, 0..) |*item, i| {
            products += @as(f64, @floatFromInt(i)) * @as(f64, @floatFromInt(item.row));
        }
        // Both are the numbers from 0 on.
        const sum = (count - 1) * count / 2;
        const squares = (count - 1) * count * (2 * count - 1) / 6;
        return (count * products - sum * sum) / (count * squares - sum * sum);
    }
};

/// How many bytes PostgreSQL needs for a value in a row. For some types it is only about right.
fn widthOf(column: *const ColumnInfo, value: Value) usize {
    if (sizeOf(column)) |size| return size;
    return switch (value) {
        .null_value => 0,
        .@"enum" => 4,
        .text, .citext, .blob, .json, .jsonb, .jsonpath => |bytes| withLength(bytes.len),
        .numeric => |number| withLength(2 + 2 * decimalGroups(number)),
        .inet, .cidr => |network| withLength(if (network.is_v6) 18 else 6),
        else => withLength(executor.serializedValueSize(value)),
    };
}

/// Null if the values of the type have not all the same size.
fn sizeOf(column: *const ColumnInfo) ?usize {
    const target: cast.Target = .ofColumn(column);
    const number = system_types.numberOf(target.withoutDomain()) orelse return null;
    const found = system_types.find(number) orelse return null;
    return if (found.is_array or found.type.size < 0) null else @intCast(found.type.size);
}

/// PostgreSQL writes the length of a value before it, in a byte if that is enough.
fn withLength(length: usize) usize {
    return if (length < 127) length + 1 else length + 4;
}

/// How many groups of four digits the number has, without those at the ends that are zero.
fn decimalGroups(number: Value.Numeric) usize {
    if (number.value == 0) return 0;
    var digits: u256 = @abs(number.value);
    // The point is between two groups.
    for (0..(4 - number.scale % 4) % 4) |_| digits *= 10;
    while (digits % 10_000 == 0) digits /= 10_000;
    var count: usize = 0;
    while (digits > 0) : (digits /= 10_000) count += 1;
    return count;
}

fn storageError(err: anyerror) EngineError {
    return if (err == error.OutOfMemory) EngineError.OutOfMemory else EngineError.StorageError;
}

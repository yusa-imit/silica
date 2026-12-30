//! The entries of an index that lists what is in the values of its columns, see
//! `storage/gin_index.zig`. An index of more than one column has the elements of each of them
//! behind the number of the column. A column whose values have no parts, such as an INTEGER, has
//! the value itself for an element.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const catalog = @import("catalog.zig");
const ColumnType = catalog.ColumnType;
const IndexInfo = catalog.IndexInfo;
const TableInfo = catalog.TableInfo;
const Database = @import("engine.zig").Database;
const engine = @import("engine.zig");
const executor = @import("executor.zig");
const Value = executor.Value;
const gin_index = @import("../storage/gin_index.zig");
const Wanted = gin_index.Wanted;
const value_key = @import("value_key.zig");

/// The elements of a row with these values in the columns of an index. `arena` owns them.
pub fn elementsOf(
    db: *Database,
    arena: Allocator,
    table: *const TableInfo,
    index: *const IndexInfo,
    values: []const Value,
) ![]const []const u8 {
    assert(index.entries() == .lists);
    assert(values.len == index.columnCount());
    var elements: std.ArrayList([]const u8) = .empty;
    for (values, 0..) |value, i| {
        if (value == .null_value) continue; // It contains nothing that the index could list.
        const class = index.listClass(i, try typeAt(db, table, index, i));
        const found: []const []const u8 = if (class == .none)
            try arena.dupe([]const u8, &.{try elementOf(arena, value)})
        else found: {
            const bytes = try executor.serializeValueBytes(arena, value);
            break :found try engine.ginOpClassImpl(class).extractValue(arena, bytes);
        };
        if (values.len == 1) return found;
        try elements.ensureUnusedCapacity(arena, found.len);
        for (found) |element| {
            elements.appendAssumeCapacity(try gin_index.marked(arena, markOf(i), element));
        }
    }
    return elements.items;
}

/// The rows that have any of these values in a column without a class. Null if there are none.
pub fn wantedValues(arena: Allocator, values: []const Value) Allocator.Error!?Wanted {
    if (values.len == 0) return null;
    const parts = try arena.alloc(Wanted, values.len);
    for (parts, values) |*part, value| part.* = .{ .element = try elementOf(arena, value) };
    return .{ .any = parts };
}

/// What to look for in the index if `wanted` is about its column `i`.
pub fn wantedAt(
    arena: Allocator,
    index: *const IndexInfo,
    i: usize,
    wanted: Wanted,
) Allocator.Error!Wanted {
    return if (index.columnCount() == 1) wanted else wanted.behind(arena, markOf(i));
}

/// Values that are equal have the same one.
fn elementOf(arena: Allocator, value: Value) Allocator.Error![]const u8 {
    var key: std.ArrayList(u8) = .empty;
    try value_key.append(arena, &key, value);
    return key.items;
}

/// No index has as many columns, see `table_index.columnCountMax`.
fn markOf(i: usize) u8 {
    return @intCast(i);
}

fn typeAt(db: *Database, table: *const TableInfo, index: *const IndexInfo, i: usize) !ColumnType {
    if (index.placeAt(i) != IndexInfo.expression_place) {
        return table.columns[index.columnAt(i)].column_type;
    }
    if (index.columnCount() == 1) return .untyped; // Its class says enough.
    const rule = try db.index_rules.of(db, table, index);
    defer rule.release();
    return rule.expressions[i].?.type.column_type;
}

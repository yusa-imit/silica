//! Rows out of the entries of an index. A query that needs no other columns than an index has does
//! not have to find each row in the table.
//!
//! The entries of an index with INCLUDE have the values themselves, those of others have them in
//! their keys (`value_key.zig`). These do not tell the values of all types, and the end of a long
//! one is missing: the table has it.

const std = @import("std");
const Allocator = std.mem.Allocator;

const catalog = @import("catalog.zig");
const ColumnInfo = catalog.ColumnInfo;
const IndexInfo = catalog.IndexInfo;
const index_entry = @import("index_entry.zig");
const LentEntry = @import("../storage/btree.zig").Cursor.LentEntry;
const lent_row = @import("lent_row.zig");
const Network = @import("network.zig").Network;
const Pages = @import("../storage/pages.zig").Pages;
const stored_row = @import("stored_row.zig");
const table_index = @import("table_index.zig");
const TableInfo = catalog.TableInfo;
const Value = @import("executor.zig").Value;
const value_key = @import("value_key.zig");

/// Where the entries of an index have the columns that a query needs.
pub const Source = union(enum) {
    /// The columns of the key, up to the last that is needed.
    key: struct { columns: []const KeyColumn, whole_max: usize },
    /// The place in the table of each value of an entry.
    entry: []const u16,

    const KeyColumn = struct {
        kind: value_key.Kind,
        /// The place in the table, or null if nobody needs it.
        place: ?u16,
    };

    /// Null if the entries do not have all columns for which `needed` is true. `arena` owns the
    /// result, which borrows from `table`.
    pub fn of(
        arena: Allocator,
        pages: *const Pages,
        table: *const TableInfo,
        index: *const IndexInfo,
        needed: []const bool,
    ) Allocator.Error!?Source {
        if (index.state != .valid or !index.hasRowEntries()) return null;
        if (index.isCovering()) return ofEntries(arena, table, index, needed);
        if (index.expressions.len > 0) return null;
        for (needed, 0..) |is_needed, place| {
            if (is_needed and !index.hasColumn(@intCast(place))) return null;
        }
        const columns = try arena.alloc(KeyColumn, index.columnCount());
        var count: usize = 0;
        for (columns, 0..) |*column, i| {
            const place = index.columnAt(i);
            column.* = .{ .kind = .integer, .place = if (needed[place]) place else null };
            if (column.place != null) count = i + 1;
        }
        for (columns[0..count], 0..) |*column, i| {
            column.kind = kindOf(&table.columns[index.columnAt(i)]) orelse return null;
            if (column.kind == .unknown and column.place != null) return null;
        }
        const whole_max = table_index.wholeMax(pages, index.columnCount());
        return .{ .key = .{ .columns = columns[0..count], .whole_max = whole_max } };
    }

    fn ofEntries(
        arena: Allocator,
        table: *const TableInfo,
        index: *const IndexInfo,
        needed: []const bool,
    ) Allocator.Error!?Source {
        const key_count = index.columnCount();
        const places = try arena.alloc(u16, key_count + index.included_columns.len);
        for (places[0..key_count], 0..) |*place, i| place.* = index.columnAt(i);
        for (places[key_count..], index.included_columns) |*place, name| {
            place.* = @intCast(table.columnIndex(name) orelse return null);
        }
        for (needed, 0..) |is_needed, place| {
            if (!is_needed) continue;
            if (std.mem.findScalar(u16, places, @intCast(place)) == null) return null;
        }
        return .{ .entry = places };
    }

    /// Whether a statement can go by the entries. Those with values also say who has written the
    /// row.
    pub fn isFor(self: Source, reader: stored_row.Reader) bool {
        return self == .entry or reader.transaction == 0;
    }

    /// Whether the statement sees the row of an entry.
    pub fn shows(self: *const Source, reader: stored_row.Reader, entry: LentEntry) !bool {
        if (self.* == .key) return true;
        const stored = index_entry.split(entry.value) orelse return error.InvalidRowData;
        return reader.sees(stored.header);
    }

    /// Puts the values that the query needs into `values`, which are those of a row of the table.
    /// False if the entry does not tell all of them. They have parts of the entry, and `arena` has
    /// what else they need.
    pub fn read(
        self: *const Source,
        arena: Allocator,
        entry: LentEntry,
        values: []Value,
    ) error{ OutOfMemory, InvalidRowData }!bool {
        switch (self.*) {
            .key => |*key| {
                const end = entry.key.len - table_index.row_key_length;
                var start: usize = 0;
                for (key.columns) |*column| {
                    // A longer value is not there as a whole.
                    const bytes = entry.key[start..@min(start + key.whole_max, end)];
                    const part = try value_key.read(arena, column.kind, bytes) orelse return false;
                    if (column.place) |place| values[place] = part.value;
                    start += part.length;
                }
            },
            .entry => |places| {
                const stored = index_entry.split(entry.value) orelse return error.InvalidRowData;
                const found = try arena.alloc(Value, places.len);
                const count = try lent_row.lendColumns(arena, stored.values, null, found);
                if (count < places.len) return error.InvalidRowData;
                for (found, places) |value, place| values[place] = value;
            },
        }
        return true;
    }
};

/// How the keys of an index have the values of a column. Null if nobody can find their end.
fn kindOf(column: *const ColumnInfo) ?value_key.Kind {
    const modifier = &column.modifier;
    return switch (column.column_type) {
        .integer => .integer,
        // Without a scale, 1.5 and 1.50 can both be in the column.
        .numeric => if (modifier.precision > 0)
            .{ .numeric = @intCast(@max(modifier.scale, 0)) }
        else
            .{ .unknown = .number },
        .boolean => .boolean,
        .date => .date,
        .time => .time,
        .timestamp => .timestamp,
        .timestamptz => .timestamptz,
        .uuid => .uuid,
        .text => .text,
        .blob => .blob,
        .citext => .{ .unknown = .bytes },
        .extended => null, // An index of vectors helps with nothing that reads only itself.
        .@"enum" => if (modifier.enumeration) |enumeration|
            .{ .@"enum" = enumeration }
        else
            .{ .unknown = .{ .length = 8 } },
        // NaN and -0 have the bytes of other values.
        .real => .{ .unknown = .{ .length = 8 } },
        .interval => .{ .unknown = .{ .length = 16 } },
        .inet, .cidr => .{ .unknown = .{ .length = Network.key_length } },
        else => null,
    };
}

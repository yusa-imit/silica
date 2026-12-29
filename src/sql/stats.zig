//! What ANALYZE has found out about a table and its columns, and how the catalog keeps it: an entry
//! for the table, and one for each column. `analyze.zig` makes them.
//!
//! The entry of a table: count of the rows u64, time of ANALYZE i64, count of the pages u64. The
//! last one is not there in files of v2.0.0.
//!
//! The entry of a column: `magic`, share of NULL f64, `distinct` f64, `width` u32, correlation f64,
//! the common values, the share of each one f64, the bounds. Values are a length u32 and a row as
//! `executor.serializeRow` writes it. Everything is little-endian. The entries of v2.0.0 had
//! another form, and nothing read them.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;

const executor = @import("executor.zig");
const Value = executor.Value;

pub const TableStats = struct {
    row_count: u64,
    /// In microseconds since 1970.
    last_analyze_time: i64,
    /// Of the rows alone, without the indexes.
    page_count: u64 = 0,

    pub fn init(io: Io, row_count: u64) TableStats {
        const now = Io.Clock.real.now(io).toMicroseconds();
        return .{ .row_count = row_count, .last_analyze_time = now };
    }
};

pub const ColumnStats = struct {
    /// Which share of the rows has a NULL.
    null_fraction: f64 = 0,
    /// How many different values there are. If it is negative, it is a share of the rows: -1 if
    /// each row has another one, so that it stays right when the table grows.
    distinct: f64 = 0,
    /// How many bytes a value has on average.
    width: u32 = 0,
    /// Whether the rows are in the order of the values: 1 if they are, and -1 if they are in the
    /// opposite order. Null if the type has no order.
    correlation: ?f64 = null,
    /// The values that many rows have, the most common one first.
    common_values: []const Value = &.{},
    /// The share of the rows that has each of them.
    common_fractions: []const f64 = &.{},
    /// These divide the other values into parts with the same number of rows. The first one is the
    /// smallest value and the last one the largest.
    bounds: []const Value = &.{},

    /// How many different values a table with so many rows has.
    pub fn distinctIn(self: *const ColumnStats, row_count: f64) f64 {
        return if (self.distinct < 0) -self.distinct * row_count else self.distinct;
    }
};

/// An entry of v2.0.0 begins with the count of the distinct values, which was never as large.
const magic: u64 = std.math.maxInt(u64) - 2;

pub fn serializeTableStats(gpa: Allocator, stats: TableStats) Allocator.Error![]u8 {
    const data = try gpa.alloc(u8, 24);
    std.mem.writeInt(u64, data[0..8], stats.row_count, .little);
    std.mem.writeInt(i64, data[8..16], stats.last_analyze_time, .little);
    std.mem.writeInt(u64, data[16..24], stats.page_count, .little);
    return data;
}

pub fn deserializeTableStats(data: []const u8) error{InvalidData}!TableStats {
    var reader: Io.Reader = .fixed(data);
    return readTableStats(&reader) catch return error.InvalidData;
}

fn readTableStats(reader: *Io.Reader) Io.Reader.Error!TableStats {
    return .{
        .row_count = try reader.takeInt(u64, .little),
        .last_analyze_time = try reader.takeInt(i64, .little),
        .page_count = if (reader.bufferedLen() > 0) try reader.takeInt(u64, .little) else 0,
    };
}

pub fn serializeColumnStats(gpa: Allocator, stats: *const ColumnStats) Allocator.Error![]u8 {
    var buffer: Io.Writer.Allocating = .init(gpa);
    errdefer buffer.deinit();
    // An Allocating writer can only fail for lack of memory.
    writeColumnStats(gpa, &buffer.writer, stats) catch return error.OutOfMemory;
    return buffer.toOwnedSlice();
}

fn writeColumnStats(gpa: Allocator, writer: *Io.Writer, stats: *const ColumnStats) !void {
    std.debug.assert(stats.common_values.len == stats.common_fractions.len);
    try writer.writeInt(u64, magic, .little);
    try writeReal(writer, stats.null_fraction);
    try writeReal(writer, stats.distinct);
    try writer.writeInt(u32, stats.width, .little);
    try writeReal(writer, stats.correlation orelse std.math.nan(f64));
    try writeValues(gpa, writer, stats.common_values);
    for (stats.common_fractions) |fraction| try writeReal(writer, fraction);
    try writeValues(gpa, writer, stats.bounds);
}

fn writeReal(writer: *Io.Writer, real: f64) Io.Writer.Error!void {
    try writer.writeInt(u64, @bitCast(real), .little);
}

fn writeValues(gpa: Allocator, writer: *Io.Writer, values: []const Value) !void {
    const row = try executor.serializeRow(gpa, values);
    defer gpa.free(row);
    try writer.writeInt(u32, @intCast(row.len), .little);
    try writer.writeAll(row);
}

/// Null for an entry of v2.0.0. `arena` owns the values.
pub fn deserializeColumnStats(arena: Allocator, data: []const u8) !?ColumnStats {
    var reader: Io.Reader = .fixed(data);
    return readColumnStats(arena, &reader) catch |err|
        if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidData;
}

fn readColumnStats(arena: Allocator, reader: *Io.Reader) !?ColumnStats {
    if (try reader.takeInt(u64, .little) != magic) return null;
    var stats: ColumnStats = .{
        .null_fraction = try takeReal(reader),
        .distinct = try takeReal(reader),
        .width = try reader.takeInt(u32, .little),
    };
    const correlation = try takeReal(reader);
    if (!std.math.isNan(correlation)) stats.correlation = correlation;
    stats.common_values = try takeValues(arena, reader);
    const fractions = try arena.alloc(f64, stats.common_values.len);
    for (fractions) |*fraction| fraction.* = try takeReal(reader);
    stats.common_fractions = fractions;
    stats.bounds = try takeValues(arena, reader);
    return stats;
}

fn takeReal(reader: *Io.Reader) Io.Reader.Error!f64 {
    return @bitCast(try reader.takeInt(u64, .little));
}

fn takeValues(arena: Allocator, reader: *Io.Reader) ![]const Value {
    const length = try reader.takeInt(u32, .little);
    if (length > reader.bufferedLen()) return error.InvalidData;
    return executor.deserializeRow(arena, try reader.take(length));
}

const testing = std.testing;

test "the entry of a table, also one of v2.0.0" {
    const gpa = testing.allocator;
    const stats: TableStats = .{ .row_count = 1000, .last_analyze_time = -5, .page_count = 7 };
    const data = try serializeTableStats(gpa, stats);
    defer gpa.free(data);
    try testing.expectEqual(stats, try deserializeTableStats(data));
    var old = stats;
    old.page_count = 0;
    try testing.expectEqual(old, try deserializeTableStats(data[0..16]));
    for (0..data.len) |length| {
        if (length == 16) continue;
        try testing.expectError(error.InvalidData, deserializeTableStats(data[0..length]));
    }
    try testing.expect(TableStats.init(testing.io, 1).last_analyze_time > 0);
}

test "the entry of a column comes back, and one that is cut off is refused" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const stats: ColumnStats = .{
        .null_fraction = 0.25,
        .distinct = -0.5,
        .width = 12,
        .correlation = -1,
        .common_values = &.{ .{ .text = "a" }, .{ .text = "" } },
        .common_fractions = &.{ 0.5, 0.1 },
        .bounds = &.{ .{ .integer = 1 }, .{ .array = &.{ .null_value, .{ .real = 2.5 } } } },
    };
    const data = try serializeColumnStats(arena, &stats);
    const back = (try deserializeColumnStats(arena, data)).?;
    try testing.expectEqualDeep(stats, back);
    for (0..data.len) |length| {
        const result = deserializeColumnStats(arena, data[0..length]);
        try testing.expectError(error.InvalidData, result);
    }
    try testing.expectEqual(500, back.distinctIn(1000));

    const empty = (try deserializeColumnStats(arena, try serializeColumnStats(arena, &.{}))).?;
    try testing.expectEqual(null, empty.correlation);
    try testing.expectEqual(0, empty.common_values.len);
}

test "the entry of a column in a file of v2.0.0 says nothing" {
    // 3 distinct values, no NULL, 4 bytes, no correlation, and no list.
    const old = [_]u8{3} ++ @as([7]u8, @splat(0)) ++ @as([28]u8, @splat(0));
    try testing.expectEqual(null, try deserializeColumnStats(testing.allocator, &old));
}

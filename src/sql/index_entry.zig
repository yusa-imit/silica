//! What an index with INCLUDE has with a key: the key of the row, its header, and the values of the
//! columns of the index and of the included ones (`executor.serializeRow`). The key of the row has
//! its length in two bytes before it.

const std = @import("std");
const Allocator = std.mem.Allocator;

const executor = @import("executor.zig");
const RowHeader = @import("stored_row.zig").RowHeader;
const Value = executor.Value;

/// The caller owns the bytes.
pub fn encode(
    gpa: Allocator,
    row_key: []const u8,
    header: RowHeader,
    values: []const Value,
) Allocator.Error![]u8 {
    const value_bytes = try executor.serializeRow(gpa, values);
    defer gpa.free(value_bytes);
    var length: [2]u8 = undefined;
    std.mem.writeInt(u16, &length, @intCast(row_key.len), .little);
    var header_bytes: [RowHeader.size]u8 = undefined;
    header.write(&header_bytes);
    return std.mem.concat(gpa, u8, &.{ &length, row_key, &header_bytes, value_bytes });
}

/// The parts of an entry.
pub const Entry = struct {
    row_key: []const u8,
    header: RowHeader,
    values: []const u8,
};

/// The parts of `bytes`, or null if there are too few of them.
pub fn split(bytes: []const u8) ?Entry {
    if (bytes.len < 2) return null;
    const key_end = 2 + @as(usize, std.mem.readInt(u16, bytes[0..2], .little));
    const header_end = key_end + RowHeader.size;
    if (bytes.len < header_end) return null;
    return .{
        .row_key = bytes[2..key_end],
        .header = .read(bytes[key_end..][0..RowHeader.size]),
        .values = bytes[header_end..],
    };
}

test "an entry has what it was made of" {
    const gpa = std.testing.allocator;
    const header: RowHeader = .{ .transaction = 100, .command = 70_000 };
    const rows = [_][]const Value{
        &.{},
        &.{ .{ .integer = 42 }, .{ .text = "hello world" }, .null_value, .{ .real = 3.5 } },
        &.{ .{ .array = &.{ .{ .integer = 10 }, .null_value } }, .{ .text = "behind it" } },
    };
    for (rows) |values| for ([_][]const u8{ "\x00\x00\x00\x00\x00\x00\x00\x07", "" }) |row_key| {
        const bytes = try encode(gpa, row_key, header, values);
        defer gpa.free(bytes);
        const entry = split(bytes).?;
        try std.testing.expectEqualStrings(row_key, entry.row_key);
        try std.testing.expectEqual(header, entry.header);
        const read = try executor.deserializeRow(gpa, entry.values);
        defer {
            for (read) |value| value.free(gpa);
            gpa.free(read);
        }
        try std.testing.expectEqualDeep(values, read);
        const start = bytes.len - entry.values.len;
        for (0..start) |length| try std.testing.expectEqual(null, split(bytes[0..length]));
    };
}

//! A row as it is stored in the tree of its table: which transaction wrote it, then the values.
//!
//! Layout: 0xAA, transaction ID u64 LE, command u16 LE (its low bits), 0, command u8 (its high
//! bits), then the values as `executor.serializeRow` writes them. A covering index has the same
//! 12 bytes after the marker in its entries.
//!
//! Rows of other transactions are always visible: a reader has the pages of one commit, or those of
//! its own transaction, and what was rolled back is on none of them. Only a row that the running
//! statement has written itself must stay hidden from it, so that an UPDATE does not find its own
//! new rows. That is all the header is for.

const std = @import("std");
const executor = @import("executor.zig");

const Allocator = std.mem.Allocator;
const Value = executor.Value;
const assert = std.debug.assert;

/// Numbers the statements of a transaction. COPY and triggers run one or more for each row.
pub const Command = u24;

pub const RowHeader = struct {
    /// 0 for a row without a header, as v0.x wrote them.
    transaction: u64,
    command: Command,

    pub const size = 12;

    pub fn write(self: RowHeader, bytes: *[size]u8) void {
        std.mem.writeInt(u64, bytes[0..8], self.transaction, .little);
        std.mem.writeInt(u16, bytes[8..10], @truncate(self.command), .little);
        bytes[10] = 0;
        bytes[11] = @intCast(self.command >> 16);
    }

    pub fn read(bytes: *const [size]u8) RowHeader {
        return .{
            .transaction = std.mem.readInt(u64, bytes[0..8], .little),
            .command = @as(Command, bytes[11]) << 16 | std.mem.readInt(u16, bytes[8..10], .little),
        };
    }
};

/// Who reads.
pub const Reader = struct {
    /// 0 for one that has changed nothing.
    transaction: u64 = 0,
    command: Command = 0,

    /// Whether it sees the rows that there are without a look at them.
    pub fn seesAll(self: Reader) bool {
        return self.transaction == 0;
    }

    pub fn sees(self: Reader, header: RowHeader) bool {
        if (self.seesAll()) return true;
        return header.transaction != self.transaction or header.command < self.command;
    }
};

const marker: u8 = 0xAA;
const values_offset = 1 + RowHeader.size;

/// The caller owns the bytes.
pub fn write(gpa: Allocator, header: RowHeader, values: []const Value) Allocator.Error![]u8 {
    const value_bytes = try executor.serializeRow(gpa, values);
    defer gpa.free(value_bytes);
    return join(gpa, header, value_bytes);
}

/// The opposite of `split`. The caller owns the bytes.
pub fn join(gpa: Allocator, header: RowHeader, value_bytes: []const u8) Allocator.Error![]u8 {
    const bytes = try gpa.alloc(u8, values_offset + value_bytes.len);
    bytes[0] = marker;
    header.write(bytes[1..values_offset]);
    @memcpy(bytes[values_offset..], value_bytes);
    return bytes;
}

pub const Parts = struct {
    header: RowHeader,
    /// For `executor.deserializeRow`.
    values: []const u8,
};

/// v0.x wrote rows without a header. They begin with the number of values, so one with 170 values
/// cannot be told apart. No file has any since version 3 of the format.
pub fn hasHeader(bytes: []const u8) bool {
    return bytes.len >= values_offset + 2 and bytes[0] == marker;
}

pub fn split(bytes: []const u8) Parts {
    const none: RowHeader = .{ .transaction = 0, .command = 0 };
    if (!hasHeader(bytes)) return .{ .header = none, .values = bytes };
    return .{
        .header = .read(bytes[1..values_offset]),
        .values = bytes[values_offset..],
    };
}

// ── Tests ────────────────────────────

test "a stored row gives back its header and its values" {
    const gpa = std.testing.allocator;
    const header: RowHeader = .{ .transaction = 1 << 40 | 7, .command = 1 << 20 | 3 };
    const bytes = try write(gpa, header, &.{ .{ .integer = 5 }, .null_value });
    defer gpa.free(bytes);
    const parts = split(bytes);
    try std.testing.expectEqual(header, parts.header);
    const values = try executor.deserializeRow(gpa, parts.values);
    defer gpa.free(values);
    try std.testing.expectEqual(2, values.len);
    try std.testing.expectEqual(5, values[0].integer);
    try std.testing.expectEqual(.null_value, values[1]);
}

test "a statement does not see the rows that it writes, but all others" {
    const reader: Reader = .{ .transaction = 9, .command = 2 };
    try std.testing.expect(!reader.sees(.{ .transaction = 9, .command = 2 }));
    try std.testing.expect(reader.sees(.{ .transaction = 9, .command = 1 }));
    try std.testing.expect(reader.sees(.{ .transaction = 8, .command = 5 }));
    const nobody: Reader = .{};
    try std.testing.expect(nobody.sees(.{ .transaction = 0, .command = 0 }));
}

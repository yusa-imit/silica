//! The entries that a GIN index has for an array: one for each element. Equal elements have the
//! same entry, also where their bytes differ, such as 1.5 and 1.50 or 0 and -0.

const std = @import("std");
const Allocator = std.mem.Allocator;

const executor = @import("executor.zig");
const gin_index = @import("../storage/gin_index.zig");
const value_key = @import("value_key.zig");
const Value = executor.Value;

pub const class: gin_index.OpClass = .{ .extractValue = ofArray, .wantedBy = wantedBy };

fn wantedBy(arena: Allocator, query: []const u8) gin_index.OpClassError!?gin_index.Wanted {
    return .allOf(arena, try ofArray(arena, query));
}

/// The entries of an array in the form of `executor.serializeValueBytes`.
fn ofArray(gpa: Allocator, stored: []const u8) gin_index.OpClassError![][]const u8 {
    const value = executor.deserializeValueBytes(gpa, stored) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidKey;
    defer value.free(gpa);
    if (value != .array) return error.InvalidKey;
    var entries: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (entries.items) |entry| gpa.free(entry);
        entries.deinit(gpa);
    }
    try addEntries(gpa, &entries, value.array);
    return entries.toOwnedSlice(gpa);
}

/// The elements of all dimensions, because `@>` does not tell these apart.
fn addEntries(
    gpa: Allocator,
    entries: *std.ArrayList([]const u8),
    elements: []const Value,
) error{OutOfMemory}!void {
    try entries.ensureUnusedCapacity(gpa, elements.len);
    for (elements) |element| {
        if (element == .array) {
            try addEntries(gpa, entries, element.array);
            continue;
        }
        const entry = try value_key.ofRow(gpa, &.{element});
        errdefer gpa.free(entry);
        try entries.append(gpa, entry);
    }
}

// ── Tests ──

const testing = std.testing;

fn testEntries(elements: []const Value) ![][]const u8 {
    const stored = try executor.serializeValueBytes(testing.allocator, .{ .array = elements });
    defer testing.allocator.free(stored);
    return ofArray(testing.allocator, stored);
}

fn freeEntries(entries: [][]const u8) void {
    for (entries) |entry| testing.allocator.free(entry);
    testing.allocator.free(entries);
}

test "an entry for each element, and the same one for equal elements" {
    const entries = try testEntries(&.{
        .{ .numeric = .{ .value = 15, .scale = 1 } },
        .{ .numeric = .{ .value = 150, .scale = 2 } },
        .{ .real = 0.0 },
        .{ .real = -0.0 },
        .{ .@"enum" = .{ .text = "ok", .place = 7 } },
        .null_value,
        .{ .text = "ok" },
    });
    defer freeEntries(entries);
    try testing.expectEqual(7, entries.len);
    try testing.expectEqualStrings(entries[0], entries[1]);
    try testing.expectEqualStrings(entries[2], entries[3]);
    const different = [_][]const u8{ entries[0], entries[2], entries[4], entries[5], entries[6] };
    for (different, 0..) |entry, i| {
        for (different[0..i]) |other| try testing.expect(!std.mem.eql(u8, entry, other));
    }
}

test "an empty array has no entries" {
    const entries = try testEntries(&.{});
    defer freeEntries(entries);
    try testing.expectEqual(0, entries.len);
}

test "bytes that are no array" {
    for ([_][]const u8{ "", "\x01", "\x03\x00\x00\x00\x00", "\x0c\x02\x00\x00\x00\x00" }) |bytes| {
        try testing.expectError(error.InvalidKey, ofArray(testing.allocator, bytes));
    }
}

test "memory that runs out" {
    try testing.checkAllAllocationFailures(testing.allocator, struct {
        fn run(gpa: Allocator, stored: []const u8) !void {
            const entries = try ofArray(gpa, stored);
            for (entries) |entry| gpa.free(entry);
            gpa.free(entries);
        }
    }.run, .{"\x0c\x02\x00\x00\x00\x03\x01\x00\x00\x00a\x03\x01\x00\x00\x00b"});
}

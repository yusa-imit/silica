//! The entries that a GIN index has for an `hstore`: one for each key, and one for each key with
//! its value.

const std = @import("std");
const Allocator = std.mem.Allocator;

const extended = @import("extended.zig");
const executor = @import("executor.zig");
const gin_index = @import("../storage/gin_index.zig");
const hstore = @import("hstore.zig");
const Value = executor.Value;
const Wanted = gin_index.Wanted;

pub const class: gin_index.OpClass = .{ .extractValue = ofValue, .wantedBy = wantedBy };

/// What the first byte of an entry says.
const Mark = enum(u8) { key = 'K', pair = 'P', null_pair = 'N' };

/// The entries of a value in the form of `executor.serializeValueBytes`.
fn ofValue(gpa: Allocator, stored: []const u8) gin_index.OpClassError![][]const u8 {
    const value = try read(gpa, stored);
    defer value.free(gpa);
    const pairs: hstore.Pairs = .of(value.extended);
    const entries = try gpa.alloc([]const u8, 2 * pairs.count);
    var count: usize = 0;
    errdefer {
        for (entries[0..count]) |entry| gpa.free(entry);
        gpa.free(entries);
    }
    for (0..pairs.count) |i| {
        const pair = pairs.at(i);
        entries[count] = try ofKey(gpa, pair.key);
        count += 1;
        entries[count] = try ofPair(gpa, pair);
        count += 1;
    }
    return entries;
}

fn read(gpa: Allocator, stored: []const u8) gin_index.OpClassError!Value {
    const value = executor.deserializeValueBytes(gpa, stored) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidKey;
    if (value == .extended and extended.Kind.ofValue(value.extended) == .hstore) return value;
    value.free(gpa);
    return error.InvalidKey;
}

fn ofKey(gpa: Allocator, key: []const u8) Allocator.Error![]const u8 {
    return std.mem.concat(gpa, u8, &.{ &.{@backingInt(Mark.key)}, key });
}

fn ofPair(gpa: Allocator, pair: hstore.Pair) Allocator.Error![]const u8 {
    const value = pair.value orelse
        return std.mem.concat(gpa, u8, &.{ &.{@backingInt(Mark.null_pair)}, pair.key });
    var length: [4]u8 = undefined;
    std.mem.writeInt(u32, &length, @intCast(pair.key.len), .big);
    const mark = [_]u8{@backingInt(Mark.pair)};
    return std.mem.concat(gpa, u8, &.{ &mark, &length, pair.key, value });
}

/// For `values @> wanted`.
fn wantedBy(arena: Allocator, stored: []const u8) gin_index.OpClassError!?Wanted {
    const pairs: hstore.Pairs = .of((try read(arena, stored)).extended);
    const entries = try arena.alloc([]const u8, pairs.count);
    for (entries, 0..) |*entry, i| entry.* = try ofPair(arena, pairs.at(i));
    return .allOf(arena, entries);
}

/// For `values ? key`.
pub fn wantedKey(arena: Allocator, key: []const u8) Allocator.Error!Wanted {
    return .{ .element = try ofKey(arena, key) };
}

// ── Tests ──

const testing = std.testing;

test "a key and its value are entries of their own" {
    const gpa = testing.allocator;
    const value = try hstore.read(gpa, "a=>1, b=>NULL");
    defer gpa.free(value);
    const stored = try executor.serializeValueBytes(gpa, .{ .extended = value });
    defer gpa.free(stored);
    const entries = try class.extractValue(gpa, stored);
    defer {
        for (entries) |entry| gpa.free(entry);
        gpa.free(entries);
    }
    const expected = [_][]const u8{ "Ka", "P\x00\x00\x00\x01a1", "Kb", "Nb" };
    try testing.expectEqualDeep(&expected, entries);
    try testing.expectError(error.InvalidKey, class.extractValue(gpa, "\x03\x00\x00\x00\x00"));
}

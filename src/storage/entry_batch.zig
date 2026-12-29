//! Entries for a new B+Tree, collected so that they can go into it in the order of their keys.
//!
//! In any other order, each entry changes another page. As soon as the tree is larger than the
//! cache, most entries then read a page and write one, which is what makes a large index slow.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

pub const EntryBatch = struct {
    gpa: Allocator,
    /// The keys and the values, in the order in which they came.
    bytes: std.ArrayList(u8) = .empty,
    entries: std.ArrayList(Entry) = .empty,
    size_max: usize,

    pub const Entry = struct {
        /// The first bytes of the key, which decide most comparisons.
        start: u64,
        /// Where the key begins. The value is behind it.
        at: u32,
        key_length: u32,
        value_length: u32,
        /// For whoever collects them. It has no meaning here.
        note: bool,
    };

    pub fn init(gpa: Allocator, size_max: usize) EntryBatch {
        return .{ .gpa = gpa, .size_max = size_max };
    }

    pub fn deinit(self: *EntryBatch) void {
        self.bytes.deinit(self.gpa);
        self.entries.deinit(self.gpa);
    }

    /// Whether it is time to take them out. There is room for one more all the same.
    pub fn isFull(self: *const EntryBatch) bool {
        return self.bytes.items.len + self.entries.items.len * @sizeOf(Entry) >= self.size_max;
    }

    /// The key is made of two parts.
    pub fn add(
        self: *EntryBatch,
        key: [2][]const u8,
        value: []const u8,
        note: bool,
    ) Allocator.Error!void {
        const at = std.math.cast(u32, self.bytes.items.len) orelse return error.OutOfMemory;
        for ([_][]const u8{ key[0], key[1], value }) |part| {
            try self.bytes.appendSlice(self.gpa, part);
        }
        const key_length: u32 = @intCast(key[0].len + key[1].len);
        try self.entries.append(self.gpa, .{
            .start = startOf(self.bytes.items[at..][0..key_length]),
            .at = at,
            .key_length = key_length,
            .value_length = @intCast(value.len),
            .note = note,
        });
    }

    fn startOf(key: []const u8) u64 {
        var bytes: [8]u8 = @splat(0);
        const length = @min(key.len, bytes.len);
        @memcpy(bytes[0..length], key[0..length]);
        return std.mem.readInt(u64, &bytes, .big);
    }

    pub fn keyOf(self: *const EntryBatch, entry: *const Entry) []const u8 {
        return self.bytes.items[entry.at..][0..entry.key_length];
    }

    pub fn valueOf(self: *const EntryBatch, entry: *const Entry) []const u8 {
        return self.bytes.items[entry.at + entry.key_length ..][0..entry.value_length];
    }

    /// The entries in the order of their keys. They are good until the next call of `add`.
    pub fn sorted(self: *EntryBatch) []const Entry {
        std.mem.sortUnstable(Entry, self.entries.items, self, isBefore);
        return self.entries.items;
    }

    fn isBefore(self: *EntryBatch, a: Entry, b: Entry) bool {
        if (a.start != b.start) return a.start < b.start;
        return std.mem.order(u8, self.keyOf(&a), self.keyOf(&b)) == .lt;
    }

    pub fn clear(self: *EntryBatch) void {
        self.bytes.clearRetainingCapacity();
        self.entries.clearRetainingCapacity();
    }
};

// ── Tests ──

const testing = std.testing;

test "entries come out in the order of their keys" {
    var random_state: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = random_state.random();
    var batch: EntryBatch = .init(testing.allocator, 10_000);
    defer batch.deinit();
    for (0..3) |_| {
        var count: u32 = 0;
        while (!batch.isFull()) : (count += 1) {
            var key: [12]u8 = undefined;
            for (&key) |*byte| byte.* = if (random.uintLessThan(u8, 9) == 0) random.int(u8) else 0;
            const length = random.uintAtMost(usize, key.len);
            const middle = random.uintAtMost(usize, length);
            // The value says what the key is.
            const value = key[0..length];
            try batch.add(.{ key[0..middle], key[middle..length] }, value, length % 2 == 0);
        }
        var previous: []const u8 = "";
        for (batch.sorted()) |*entry| {
            const key = batch.keyOf(entry);
            try testing.expect(std.mem.order(u8, previous, key) != .gt);
            try testing.expectEqualSlices(u8, key, batch.valueOf(entry));
            try testing.expectEqual(key.len % 2 == 0, entry.note);
            previous = key;
        }
        try testing.expectEqual(count, batch.entries.items.len);
        batch.clear();
    }
}

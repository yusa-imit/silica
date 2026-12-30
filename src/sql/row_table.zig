//! Finds the places of rows by the hash of their key, for a join.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

/// The rows whose hashes end alike are a chain, in the order of the rows.
pub const RowTable = struct {
    /// The first row of each chain. There is a power of two of them.
    heads: std.ArrayList(Link) = .empty,
    entries: std.ArrayList(Entry) = .empty,

    const Link = enum(u32) {
        none = std.math.maxInt(u32),
        _,

        fn of(place: usize) Allocator.Error!Link {
            const number = std.math.cast(u32, place) orelse return error.OutOfMemory;
            if (number == @backingInt(Link.none)) return error.OutOfMemory;
            return @fromBackingInt(number);
        }
    };

    const Entry = struct {
        hash: u64,
        /// Nothing finds a row without a key.
        has_key: bool,
        next: Link = .none,
    };

    pub fn deinit(self: *RowTable, gpa: Allocator) void {
        self.heads.deinit(gpa);
        self.entries.deinit(gpa);
    }

    pub fn clear(self: *RowTable) void {
        self.heads.clearRetainingCapacity();
        self.entries.clearRetainingCapacity();
    }

    /// Adds the next row. Null is a key that is equal to nothing.
    pub fn add(self: *RowTable, gpa: Allocator, hash: ?u64) Allocator.Error!void {
        assert(self.heads.items.len == 0);
        try self.entries.append(gpa, .{ .hash = hash orelse 0, .has_key = hash != null });
    }

    /// After this there can be no more rows, and the table finds those that it has.
    pub fn link(self: *RowTable, gpa: Allocator) Allocator.Error!void {
        assert(self.heads.items.len == 0);
        const count = self.entries.items.len;
        const chain_count = std.math.ceilPowerOfTwo(usize, @max(count, 1)) catch
            return error.OutOfMemory;
        try self.heads.appendNTimes(gpa, .none, chain_count);
        var place = count;
        while (place > 0) {
            place -= 1;
            const entry = &self.entries.items[place];
            if (!entry.has_key) continue;
            const head = self.headOf(entry.hash);
            entry.next = head.*;
            head.* = try .of(place);
        }
    }

    fn headOf(self: *const RowTable, hash: u64) *Link {
        const heads = self.heads.items;
        assert(std.math.isPowerOfTwo(heads.len));
        return &heads[@intCast(hash & (heads.len - 1))];
    }

    /// The place of the first row with this hash.
    pub fn first(self: *const RowTable, hash: u64) ?usize {
        return self.search(self.headOf(hash).*, hash);
    }

    /// The place of the next row with the hash of this one.
    pub fn after(self: *const RowTable, place: usize) ?usize {
        const entry = &self.entries.items[place];
        assert(entry.has_key);
        return self.search(entry.next, entry.hash);
    }

    fn search(self: *const RowTable, from: Link, hash: u64) ?usize {
        var next = from;
        while (next != .none) {
            const place: usize = @backingInt(next);
            const entry = &self.entries.items[place];
            if (entry.hash == hash) return place;
            next = entry.next;
        }
        return null;
    }
};

const testing = std.testing;

test "each row is found once, in its order" {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = prng.random();
    var table: RowTable = .{};
    defer table.deinit(gpa);
    for ([_]usize{ 0, 1, 2, 3, 100, 1000 }) |count| {
        table.clear();
        var hashes: [1000]?u64 = @splat(null);
        for (hashes[0..count]) |*hash| {
            // Some have the same chain, but not the same hash.
            const number = random.uintLessThan(u64, count);
            hash.* = if (random.uintLessThan(u8, 10) == 0) null else number << 7 | number % 4;
            try table.add(gpa, hash.*);
        }
        try table.link(gpa);
        for (0..count + 1) |number| {
            const hash = number << 7 | number % 4;
            var next = table.first(hash);
            for (hashes[0..count], 0..) |own, place| {
                if (own == null or own.? != hash) continue;
                try testing.expectEqual(place, next);
                next = table.after(place);
            }
            try testing.expectEqual(null, next);
        }
    }
}

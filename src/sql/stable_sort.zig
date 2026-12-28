//! Sorts the rows of a statement, which can be so many that the statement has to stop before the
//! end. `std.sort.block` cannot.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const interrupt = @import("interrupt.zig");

pub const Error = Allocator.Error || interrupt.Error;

/// So many are sorted in one go.
const run_len_max = 4096;

/// Equal items stay in their order. After an error, all of them are still there, in some order.
pub fn sort(
    comptime T: type,
    gpa: Allocator,
    items: []T,
    context: anytype,
    comptime lessThan: fn (@TypeOf(context), T, T) bool,
) Error!void {
    if (items.len <= run_len_max) return std.sort.block(T, items, context, lessThan);
    const Sorting = struct {
        context: @TypeOf(context),
        /// Room for half of the items.
        room: []T,

        const Sorting = @This();

        fn part(self: *const Sorting, own: []T) interrupt.Error!void {
            if (own.len <= run_len_max) {
                std.sort.block(T, own, self.context, lessThan);
                return interrupt.look();
            }
            const middle = own.len / 2;
            try self.part(own[0..middle]);
            try self.part(own[middle..]);
            if (!lessThan(self.context, own[middle], own[middle - 1])) return;
            try self.merge(own, middle);
        }

        /// Both parts are sorted.
        fn merge(self: *const Sorting, own: []T, middle: usize) interrupt.Error!void {
            const left = self.room[0..middle];
            @memcpy(left, own[0..middle]);
            var left_count: usize = 0;
            var right_count: usize = 0;
            // What is left of `left` belongs into the gap, also if the statement stops here.
            defer {
                const gap = own[left_count + right_count .. middle + right_count];
                @memcpy(gap, left[left_count..]);
            }
            while (left_count < middle and middle + right_count < own.len) {
                try interrupt.goOn();
                const place = left_count + right_count;
                const right = own[middle + right_count];
                if (lessThan(self.context, right, left[left_count])) {
                    own[place] = right;
                    right_count += 1;
                } else {
                    own[place] = left[left_count];
                    left_count += 1;
                }
            }
        }
    };
    // Half of any part is no more than half of all.
    const room = try gpa.alloc(T, items.len / 2);
    defer gpa.free(room);
    const sorting: Sorting = .{ .context = context, .room = room };
    try sorting.part(items);
}

const testing = std.testing;

const Pair = struct {
    key: u16,
    place: u32,

    fn lessThan(_: void, a: Pair, b: Pair) bool {
        return a.key < b.key;
    }
};

test "the order is the one of std.sort.block" {
    var random_state: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = random_state.random();
    for ([_]usize{ 0, 1, 2, run_len_max, run_len_max + 1, 3 * run_len_max - 1, 50_000 }) |len| {
        for ([_]u16{ 1, 5, std.math.maxInt(u16) }) |key_max| {
            const items = try testing.allocator.alloc(Pair, len);
            defer testing.allocator.free(items);
            for (items, 0..) |*item, place| {
                item.* = .{ .key = random.uintAtMost(u16, key_max), .place = @intCast(place) };
            }
            const wanted = try testing.allocator.dupe(Pair, items);
            defer testing.allocator.free(wanted);
            std.sort.block(Pair, wanted, {}, Pair.lessThan);
            try sort(Pair, testing.allocator, items, {}, Pair.lessThan);
            try testing.expectEqualSlices(Pair, wanted, items);
        }
    }
}

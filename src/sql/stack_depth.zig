//! How much of the stack the functions and triggers of a session have taken. A function that calls
//! itself without an end is an error before the stack is full, and does not end the server.
//!
//! Counting the calls is not enough: a call takes 10 KB or 100, by what is around it.

const std = @import("std");

/// The smallest stack that Silica runs on has 8 MiB, the one of a program's main thread. The rest
/// is for the statement around the first call and what the last one computes, which `depth_max` of
/// parser.zig limits.
const bytes_max = 4 * 1024 * 1024;

pub const StackDepth = struct {
    /// How many functions and triggers are running, each in the one before.
    count: u32 = 0,
    /// Where the stack was when the first of them began. A session can go on in another thread, but
    /// not between two of them.
    first: usize = 0,

    pub fn enter(self: *StackDepth) error{StackTooDeep}!void {
        const here = @frameAddress();
        if (self.count == 0) self.first = here;
        const taken = @max(self.first, here) - @min(self.first, here);
        if (taken > bytes_max) return error.StackTooDeep;
        self.count += 1;
    }

    pub fn leave(self: *StackDepth) void {
        self.count -= 1;
    }
};

test "calls that go too deep are an error, and the next ones work" {
    const Calls = struct {
        depth: StackDepth = .{},

        fn endless(self: *@This(), padding: [1000]u8) error{StackTooDeep}!usize {
            try self.depth.enter();
            defer self.depth.leave();
            return padding.len + try @call(.never_inline, endless, .{ self, padding });
        }
    };
    var calls: Calls = .{};
    for (0..2) |_| {
        try std.testing.expectError(error.StackTooDeep, calls.endless(@splat(0)));
        try std.testing.expectEqual(0, calls.depth.count);
    }
}

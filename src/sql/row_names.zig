//! The names of the columns of rows. All rows that an operator gives share one list of them.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

/// A list of names, which lives as long as somebody holds it. The names themselves belong to a plan
/// or an operator. Only one session has the list, so counting its holders takes no lock.
pub const RowNames = struct {
    gpa: Allocator,
    list: []const []const u8,
    holder_count: usize,

    /// Takes `list`. The caller is the first who holds the result.
    pub fn create(gpa: Allocator, list: []const []const u8) Allocator.Error!*RowNames {
        const self = try gpa.create(RowNames);
        self.* = .{ .gpa = gpa, .list = list, .holder_count = 1 };
        return self;
    }

    pub fn hold(self: *RowNames) *RowNames {
        assert(self.holder_count > 0);
        self.holder_count += 1;
        return self;
    }

    pub fn release(self: *RowNames) void {
        assert(self.holder_count > 0);
        self.holder_count -= 1;
        if (self.holder_count > 0) return;
        self.gpa.free(self.list);
        self.gpa.destroy(self);
    }
};

/// What an operator gives its rows for their names.
pub const SharedNames = struct {
    names: ?*RowNames = null,

    /// The names for one more row, or null for the first one.
    pub fn next(self: *const SharedNames) ?*RowNames {
        return (self.names orelse return null).hold();
    }

    /// Takes `list` for all rows. Gives the names for the first of them.
    pub fn start(
        self: *SharedNames,
        gpa: Allocator,
        list: []const []const u8,
    ) Allocator.Error!*RowNames {
        assert(self.names == null);
        errdefer gpa.free(list);
        const names = try RowNames.create(gpa, list);
        self.names = names;
        return names.hold();
    }

    /// The names for one more row, with a copy of `list` for the first one.
    pub fn of(
        self: *SharedNames,
        gpa: Allocator,
        list: []const []const u8,
    ) Allocator.Error!*RowNames {
        return self.next() orelse self.start(gpa, try gpa.dupe([]const u8, list));
    }

    /// The rows that somebody has keep the names.
    pub fn close(self: *SharedNames) void {
        const names = self.names orelse return;
        names.release();
        self.names = null;
    }
};

test "the names stay as long as a row has them" {
    var shared: SharedNames = .{};
    const first = try shared.of(std.testing.allocator, &.{ "a", "b" });
    const second = try shared.of(std.testing.allocator, &.{ "a", "b" });
    try std.testing.expectEqual(first, second);
    shared.close();
    first.release();
    try std.testing.expectEqualStrings("b", second.list[1]);
    second.release();
}

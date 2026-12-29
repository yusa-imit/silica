//! The names of the columns of rows. All rows that an operator gives share one list of them.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const executor = @import("executor.zig");

/// A list of names, which lives as long as somebody holds it. The names themselves belong to a plan
/// or an operator. Only one session has the list, so counting its holders takes no lock.
pub const RowNames = struct {
    gpa: Allocator,
    list: []const []const u8,
    holder_count: usize,
    /// Where names of an expression were found before. An expression looks for the same ones in
    /// each row.
    known: [8]Known = @splat(.{}),

    const Known = struct {
        name: []const u8 = "",
        prefix: ?[]const u8 = null,
        place: usize = 0,

        /// Whether it is the same name at the same address. Another text can be there by now.
        fn isFor(self: *const Known, name: *const ast.Name) bool {
            if (self.name.ptr != name.name.ptr or self.name.len != name.name.len) return false;
            const known = self.prefix orelse return name.prefix == null;
            const other = name.prefix orelse return false;
            return known.ptr == other.ptr and known.len == other.len;
        }
    };

    /// The same as `executor.findColumn` for the list.
    pub fn placeOf(self: *RowNames, name: ast.Name) ?usize {
        const address = @intFromPtr(name.name.ptr);
        const known = &self.known[(address ^ address >> 3 ^ address >> 6) % self.known.len];
        if (known.isFor(&name) and executor.isNamed(self.list[known.place], name)) {
            return known.place;
        }
        const place = executor.findColumn(self.list, name) orelse return null;
        // A name that stands for a place, and one with a table that is not in the list, are rare.
        if (place < self.list.len and executor.isNamed(self.list[place], name)) {
            known.* = .{ .name = name.name, .prefix = name.prefix, .place = place };
        }
        return place;
    }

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

test "a name is found where the list has it" {
    const gpa = std.testing.allocator;
    const list = [_][]const u8{ "t.a", "t.b", "u.a", "c", "u.B", "t.long_name" };
    const names = try RowNames.create(gpa, try gpa.dupe([]const u8, &list));
    defer names.release();
    var prng: std.Random.DefaultPrng = .init(std.testing.random_seed);
    const random = prng.random();
    // The texts change at the same addresses.
    var texts: [6][9]u8 = undefined;
    const columns = [_][]const u8{ "a", "b", "B", "c", "d", "long_name" };
    for (0..5000) |_| {
        const text = &texts[random.uintLessThan(usize, texts.len)];
        const wanted = columns[random.uintLessThan(usize, columns.len)];
        @memcpy(text[0..wanted.len], wanted);
        const table = &texts[random.uintLessThan(usize, texts.len)];
        table[0] = "tuv"[random.uintLessThan(usize, 3)];
        const name: ast.Name = .{
            .name = text[0..wanted.len],
            .prefix = if (random.boolean()) table[0..1] else null,
        };
        const expected = executor.findColumn(&list, name);
        try std.testing.expectEqual(expected, names.placeOf(name));
        try std.testing.expectEqual(expected, names.placeOf(name));
    }
}

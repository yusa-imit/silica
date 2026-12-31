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
    /// Where names of expressions were found before, since they look for the same ones in each row.
    /// The address of a name says where in here it is, or up to `step_count` places behind that.
    known: []Known,
    first_known: [known_min]Known = @splat(.{}),
    /// How many names were looked for in `list` since `known` has its size.
    miss_count: usize = 0,

    const known_min = 8;
    const known_max = 128;
    const step_count = 4;

    const Known = struct {
        name: []const u8 = "",
        prefix: ?[]const u8 = null,
        place: usize = 0,
        /// The same name and table in the text of the column.
        own_name: []const u8 = "",
        own_table: []const u8 = "",

        /// Whether it is the same name at the same address. Another text can be there by now.
        fn isFor(self: *const Known, name: *const ast.Name) bool {
            if (self.name.ptr != name.name.ptr or self.name.len != name.name.len) return false;
            // Most names are written like their columns, and this is faster to see.
            const is_same = std.mem.eql(u8, self.own_name, name.name) or
                std.ascii.eqlIgnoreCase(self.own_name, name.name);
            if (!is_same) return false;
            const known = self.prefix orelse return name.prefix == null;
            const other = name.prefix orelse return false;
            return known.ptr == other.ptr and std.mem.eql(u8, self.own_table, other);
        }
    };

    /// The same as `executor.findColumn` for the list.
    pub fn placeOf(self: *RowNames, name: ast.Name) ?usize {
        for (0..step_count) |step| {
            const known = self.knownAt(name.name.ptr, step);
            if (known.isFor(&name)) return known.place;
        }
        const place = executor.findColumn(self.list, name) orelse return null;
        // A name that stands for a place, and one with a table that is not in the list, are rare.
        if (place < self.list.len and executor.isNamed(self.list[place], name)) {
            self.learn(name, place);
        }
        return place;
    }

    fn learn(self: *RowNames, name: ast.Name, place: usize) void {
        self.miss_count += 1;
        if (self.miss_count > 4 * self.known.len) self.growKnown();
        const known = for (0..step_count) |step| {
            const known = self.knownAt(name.name.ptr, step);
            if (known.name.len == 0 or known.name.ptr == name.name.ptr) break known;
        } else self.knownAt(name.name.ptr, 0);
        const column = self.list[place];
        const bare = executor.bareName(column);
        const is_whole = name.prefix == null and !std.ascii.eqlIgnoreCase(bare, name.name);
        known.* = .{
            .name = name.name,
            .prefix = name.prefix,
            .place = place,
            .own_name = if (is_whole) column else bare,
            .own_table = if (name.prefix) |table| column[0..table.len] else "",
        };
    }

    fn knownAt(self: *RowNames, name: [*]const u8, step: usize) *Known {
        // The golden ratio puts addresses that are next to each other far apart.
        const hash = @as(u64, @intFromPtr(name)) *% 0x9e3779b97f4a7c15;
        comptime assert(known_max == 1 << 7);
        const first: usize = @truncate(hash >> (64 - 7));
        // Their number is a power of two.
        return &self.known[(first +% step) & (self.known.len - 1)];
    }

    /// Names take the place of each other all the time, so there have to be more places.
    fn growKnown(self: *RowNames) void {
        self.miss_count = 0;
        if (self.known.len >= known_max) return;
        // Without memory for it, some names are looked for again.
        const known = self.gpa.alloc(Known, self.known.len * 4) catch return;
        assert(std.math.isPowerOfTwo(known.len));
        @memset(known, .{});
        self.freeKnown();
        self.known = known;
    }

    fn freeKnown(self: *RowNames) void {
        if (self.known.ptr != &self.first_known) self.gpa.free(self.known);
    }

    /// Takes `list`. The caller is the first who holds the result.
    pub fn create(gpa: Allocator, list: []const []const u8) Allocator.Error!*RowNames {
        const self = try gpa.create(RowNames);
        self.* = .{ .gpa = gpa, .list = list, .holder_count = 1, .known = &.{} };
        self.known = &self.first_known;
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
        self.freeKnown();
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

test "many names keep their places" {
    const gpa = std.testing.allocator;
    const letters = "abcdefghijklmnopqrstuvwxyz";
    var text: [300]u8 = undefined;
    // Wherever they are in memory.
    for (0..text.len - letters.len) |start| {
        const written = text[start..][0..letters.len];
        @memcpy(written, letters);
        const list = try gpa.alloc([]const u8, letters.len);
        for (list, 0..) |*column, i| column.* = letters[i..][0..1];
        const names = try RowNames.create(gpa, list);
        defer names.release();
        for (0..100) |_| for (0..list.len) |i| {
            try std.testing.expectEqual(i, names.placeOf(.{ .name = written[i..][0..1] }));
        };
        names.miss_count = 0;
        for (0..list.len) |i| _ = names.placeOf(.{ .name = written[i..][0..1] });
        try std.testing.expectEqual(0, names.miss_count);
    }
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

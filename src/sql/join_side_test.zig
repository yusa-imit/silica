//! Tests that a join holds the side with fewer rows in memory, and that its result does not depend
//! on which one that is.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ast = @import("ast.zig");
const executor = @import("executor.zig");
const answer_test = @import("answer_test.zig");

const JoinOp = executor.JoinOp;
const Row = executor.Row;
const Value = executor.Value;
const testing = std.testing;

/// Gives one row for each key, with its place.
const Source = struct {
    names: [2][]const u8,
    keys: []const ?i64,
    count_read: usize = 0,

    fn iterator(self: *Source) executor.RowIterator {
        return .{ .ptr = self, .vtable = &.{ .next = next, .close = close, .columns = columns } };
    }

    fn next(context: *anyopaque) executor.ExecError!?Row {
        const self: *Source = @ptrCast(@alignCast(context));
        if (self.count_read == self.keys.len) return null;
        const gpa = testing.allocator;
        const values = try gpa.alloc(Value, 2);
        errdefer gpa.free(values);
        const key = self.keys[self.count_read];
        values[0] = if (key) |integer| .{ .integer = integer } else .null_value;
        values[1] = .{ .integer = @intCast(self.count_read) };
        self.count_read += 1;
        const names = try gpa.dupe([]const u8, &self.names);
        return .{ .columns = names, .values = values, .allocator = gpa };
    }

    fn close(_: *anyopaque) void {}

    fn columns(context: *anyopaque, gpa: Allocator) Allocator.Error![]const []const u8 {
        const self: *Source = @ptrCast(@alignCast(context));
        return gpa.dupe([]const u8, &self.names);
    }
};

const condition: ast.Expr = .{ .binary_op = .{
    .op = .equal,
    .left = &.{ .column_ref = .{ .name = "key", .prefix = "l" } },
    .right = &.{ .column_ref = .{ .name = "key", .prefix = "r" } },
} };

const Sides = struct {
    left: Source,
    right: Source,

    fn init(left: []const ?i64, right: []const ?i64) Sides {
        return .{
            .left = .{ .names = .{ "l.key", "l.place" }, .keys = left },
            .right = .{ .names = .{ "r.key", "r.place" }, .keys = right },
        };
    }

    fn join(self: *Sides, join_type: ast.JoinType) JoinOp {
        const left = self.left.iterator();
        const right = self.right.iterator();
        var op: JoinOp = .init(testing.io, testing.allocator, left, right, join_type, &condition);
        op.is_hashed = true;
        return op;
    }
};

/// The places of a row of each side, or -1 for NULL.
const Match = [2]i64;

fn lessThan(_: void, a: Match, b: Match) bool {
    return std.mem.order(i64, &a, &b) == .lt;
}

fn placeOf(value: Value) i64 {
    return if (value == .null_value) -1 else value.integer;
}

fn expectMatches(join_type: ast.JoinType, left: []const ?i64, right: []const ?i64) !void {
    const gpa = testing.allocator;
    var expected: std.ArrayList(Match) = .empty;
    defer expected.deinit(gpa);
    const is_matched = try gpa.alloc(bool, right.len);
    defer gpa.free(is_matched);
    @memset(is_matched, false);
    for (left, 0..) |a, i| {
        const count = expected.items.len;
        if (a != null) for (right, 0..) |b, j| {
            if (a.? != b orelse continue) continue;
            is_matched[j] = true;
            try expected.append(gpa, .{ @intCast(i), @intCast(j) });
        };
        const is_kept = join_type == .left or join_type == .full;
        if (is_kept and count == expected.items.len) try expected.append(gpa, .{ @intCast(i), -1 });
    }
    if (join_type == .right or join_type == .full) for (is_matched, 0..) |has_match, j| {
        if (!has_match) try expected.append(gpa, .{ -1, @intCast(j) });
    };
    std.mem.sort(Match, expected.items, {}, lessThan);

    var matches: std.ArrayList(Match) = .empty;
    defer matches.deinit(gpa);
    var sides: Sides = .init(left, right);
    var op = sides.join(join_type);
    defer op.close();
    while (try op.next()) |found| {
        var row = found;
        defer row.deinit();
        try matches.append(gpa, .{ placeOf(row.values[1]), placeOf(row.values[3]) });
    }
    std.mem.sort(Match, matches.items, {}, lessThan);
    try testing.expectEqualSlices(Match, expected.items, matches.items);
}

test "join side: the result is the same whichever side has fewer rows" {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = prng.random();
    const sizes = [_]usize{ 0, 1, 1023, 1024, 1025, 2500 };
    for (sizes) |left_size| for (sizes) |right_size| {
        const keys = try gpa.alloc(?i64, left_size + right_size);
        defer gpa.free(keys);
        for (keys) |*key| {
            key.* = if (random.uintLessThan(u8, 20) == 0) null else random.uintLessThan(u16, 2000);
        }
        for ([_]ast.JoinType{ .inner, .left, .right, .full }) |join_type| {
            errdefer std.debug.print("{t} {d} {d}\n", .{ join_type, left_size, right_size });
            try expectMatches(join_type, keys[0..left_size], keys[left_size..]);
        }
    };
}

test "join side: the longer side is read row by row" {
    const gpa = testing.allocator;
    const many = try gpa.alloc(?i64, 100_000);
    defer gpa.free(many);
    for (many, 0..) |*key, i| key.* = @intCast(i);
    const few = many[0..10];
    for ([_]ast.JoinType{ .inner, .left, .right, .full }) |join_type| {
        for ([_]bool{ true, false }) |is_left_short| {
            var sides: Sides = if (is_left_short) .init(few, many) else .init(many, few);
            var op = sides.join(join_type);
            defer op.close();
            var row = (try op.next()).?;
            row.deinit();
            const long = if (is_left_short) &sides.right else &sides.left;
            try testing.expect(long.count_read <= 1024);
        }
    }
}

test "join side: an order of the left side stays" {
    const gpa = testing.allocator;
    const many = try gpa.alloc(?i64, 5000);
    defer gpa.free(many);
    for (many, 0..) |*key, i| key.* = @intCast(i % 7);
    const few = many[0..100];
    var sides: Sides = .init(few, many);
    var op = sides.join(.inner);
    op.has_order = true;
    defer op.close();
    var last_place: i64 = 0;
    while (try op.next()) |found| {
        var row = found;
        defer row.deinit();
        try testing.expect(row.values[1].integer >= last_place);
        last_place = row.values[1].integer;
    }
    try testing.expectEqual(99, last_place);
}

test "join side: with an index that is given up halfway" {
    var session: answer_test.Session = try .init(&.{
        "CREATE TABLE users (id INTEGER, name TEXT)",
        "CREATE TABLE posts (user_id INTEGER, title TEXT)",
        "INSERT INTO users SELECT i, 'u' || i FROM generate_series(1, 3000) i",
        "INSERT INTO posts SELECT i % 1500, 'p' || i FROM generate_series(1, 6000) i",
        "CREATE INDEX by_user ON posts (user_id)",
    });
    defer session.deinit();
    const counts = "SELECT count(*), count(p.title), sum(u.id), min(u.name), max(p.title) FROM ";
    try session.expect(
        counts ++ "users u LEFT JOIN posts p ON p.user_id = u.id",
        "7497|5996|7874250|u1|p999",
    );
    try session.expect(
        counts ++ "posts p RIGHT JOIN users u ON p.user_id = u.id",
        "7497|5996|7874250|u1|p999",
    );
    try session.expect(
        counts ++ "users u FULL JOIN posts p ON p.user_id = u.id",
        "7501|6000|7874250|u1|p999",
    );
}

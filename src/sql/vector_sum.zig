//! `sum` and `avg` of vectors.

const std = @import("std");
const Allocator = std.mem.Allocator;

const extended = @import("extended.zig");
const Kind = extended.Kind;
const vector = @import("vector.zig");
const Error = vector.Error;

pub const VectorSum = struct {
    /// How PostgreSQL adds: numbers of 8 bytes for an average, and those of the type for a sum.
    kind: union(enum) {
        /// The sum. It is empty as long as there is no value.
        sum: []u8,
        totals: struct { kind: Kind, numbers: []f64 },
    },

    pub fn init(func: enum { sum, avg }) VectorSum {
        return .{ .kind = switch (func) {
            .sum => .{ .sum = &.{} },
            .avg => .{ .totals = .{ .kind = .vector, .numbers = &.{} } },
        } };
    }

    pub fn deinit(self: *VectorSum, gpa: Allocator) void {
        switch (self.kind) {
            .sum => |sum| gpa.free(sum),
            .totals => |*totals| gpa.free(totals.numbers),
        }
    }

    pub fn add(self: *VectorSum, gpa: Allocator, value: []const u8) Error!void {
        switch (Kind.ofValue(value)) {
            inline else => |kind| try self.addOf(kind, gpa, value),
        }
    }

    fn addOf(self: *VectorSum, comptime kind: Kind, gpa: Allocator, value: []const u8) Error!void {
        const Own = vector.Of(kind);
        switch (self.kind) {
            .sum => |*sum| {
                const next = if (sum.len == 0)
                    try gpa.dupe(u8, value)
                else
                    try vector.combined(kind, gpa, .add, sum.*, value);
                gpa.free(sum.*);
                sum.* = next;
            },
            .totals => |*totals| {
                const count = Own.dimensionsOf(value);
                if (totals.numbers.len == 0) {
                    totals.numbers = try gpa.alloc(f64, count);
                    totals.kind = kind;
                    @memset(totals.numbers, 0);
                }
                try vector.expectDimensions(totals.numbers.len, count);
                for (totals.numbers, 0..) |*total, i| total.* += Own.at(value, i);
            },
        }
    }

    /// The caller owns it.
    pub fn result(self: *const VectorSum, gpa: Allocator, count: i64) Error![]u8 {
        switch (self.kind) {
            .sum => |sum| return gpa.dupe(u8, sum),
            .totals => |*totals| {
                const means = try gpa.alloc(f64, totals.numbers.len);
                defer gpa.free(means);
                const divisor: f64 = @floatFromInt(count);
                for (means, totals.numbers) |*mean, total| mean.* = total / divisor;
                switch (totals.kind) {
                    inline else => |kind| return vector.ofNumbers(kind, gpa, means, 0),
                }
            },
        }
    }
};

const testing = std.testing;

fn expectResult(func: anytype, values: []const []const u8, expected: []const u8) !void {
    const gpa = testing.allocator;
    var sum: VectorSum = .init(func);
    defer sum.deinit(gpa);
    for (values) |text| {
        const value = try vector.read(.vector, gpa, text, 0);
        defer gpa.free(value);
        try sum.add(gpa, value);
    }
    const value = try sum.result(gpa, @intCast(values.len));
    defer gpa.free(value);
    const text = try extended.format(gpa, value);
    defer gpa.free(text);
    try testing.expectEqualStrings(expected, text);
}

test "sum and avg of vectors" {
    try expectResult(.sum, &.{ "[1,2,3]", "[3,5,7]" }, "[4,7,10]");
    try expectResult(.avg, &.{ "[1,2,3]", "[3,5,7]" }, "[2,3.5,5]");
    // The sum has no room in 4 bytes, but the average has.
    try expectResult(.avg, &.{ "[3e38]", "[3e38]" }, "[3e+38]");
    const both = &.{ "[3e38]", "[3e38]" };
    try testing.expectError(error.ValueOutOfRange, expectResult(.sum, both, ""));
    const mixed = &.{ "[1,2]", "[3]" };
    try testing.expectError(error.InvalidValue, expectResult(.avg, mixed, ""));
}

//! Runs a query inside an expression once, if it reads nothing of the row that the expression is
//! for: `WHERE id IN (SELECT user_id FROM posts)`.
//!
//! Nobody has to find out from the text of a query what it reads. A row tells who reads it. A query
//! that has not read the row has done nothing that depends on it, so it does the same for the next
//! one.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Operand = executor.Operand;
const Row = executor.Row;
const Truth = executor.Truth;
const Value = executor.Value;
const grouped_query = @import("grouped_query.zig");
const planner = @import("planner.zig");
const probed_query = @import("probed_query.zig");
const rewrite = @import("rewrite.zig");

/// The answers of the queries that are inside the expressions of one query. They live as long as
/// the operators that give its rows.
pub const Results = struct {
    gpa: Allocator,
    runs: std.AutoHashMapUnmanaged(*const ast.SelectStmt, *Entry) = .empty,
    /// The operators have this row around them, so that each of their rows leads here. It has no
    /// columns.
    scope: Row,

    pub fn create(gpa: Allocator, outer: ?*const Row) Allocator.Error!*Results {
        const self = try gpa.create(Results);
        self.* = .{ .gpa = gpa, .scope = .{
            .columns = &.{},
            .values = &.{},
            .allocator = Allocator.failing,
            .outer = outer,
            .results = self,
        } };
        return self;
    }

    pub fn destroy(self: *Results) void {
        const gpa = self.gpa;
        var entries = self.runs.valueIterator();
        while (entries.next()) |entry| {
            entry.*.clear(gpa);
            if (entry.*.plan) |plan| plan.release();
            entry.*.grouped.deinit();
            entry.*.probed.deinit();
            gpa.destroy(entry.*);
        }
        self.runs.deinit(gpa);
        gpa.destroy(self);
    }

    /// Those of the query that a row is from. Null if nobody keeps them.
    fn around(first: *const Row) ?*Results {
        var next: ?*const Row = first;
        while (next) |row| : (next = row.outer) {
            if (row.results) |results| return results;
            if (row.is_read != null) return null; // The rest are rows of another query.
        }
        return null;
    }
};

/// What is known of a query inside an expression.
pub const Entry = struct {
    /// Whether it has read the row that the expression is for, or one around that in its query.
    reads_row: bool = false,
    answer: ?Answer = null,
    /// How it runs, for the next row.
    plan: ?*Plan = null,
    /// For one that reads the row, which does not have to run for each of them.
    grouped: grouped_query.State = .{},
    /// For one behind IN, whose rows may not all be needed.
    probed: probed_query.State = .{},

    fn clear(self: *Entry, gpa: Allocator) void {
        if (self.answer) |*answer| switch (answer.*) {
            .value => |value| value.free(gpa),
            .exists => {},
            .list => |*list| list.deinit(gpa),
        };
        self.answer = null;
    }
};

const Answer = union(enum) { value: Value, exists: bool, list: List };

/// The plan of a query, which each use of it holds.
pub const Plan = struct {
    gpa: Allocator,
    /// Has the plan.
    arena: ast.AstArena,
    logical: planner.LogicalPlan = undefined,
    /// `Catalog.table_version` for which it was made.
    table_version: u64,
    holder_count: u32 = 1,

    /// The caller is the first who holds it, and gives it its plan.
    pub fn create(gpa: Allocator, table_version: u64) Allocator.Error!*Plan {
        const self = try gpa.create(Plan);
        self.* = .{ .gpa = gpa, .arena = .init(gpa), .table_version = table_version };
        return self;
    }

    pub fn release(self: *Plan) void {
        assert(self.holder_count > 0);
        self.holder_count -= 1;
        if (self.holder_count > 0) return;
        self.arena.deinit();
        self.gpa.destroy(self);
    }
};

/// One use of a query, for one row.
pub const Run = struct {
    results: ?*Results,
    entry: *Entry,
    /// What the query has around it.
    row: Row,

    /// In place, because the query points to `row`.
    pub fn start(self: *Run, query: *const ast.SelectStmt, row: *const Row) EvalError!void {
        self.* = .{ .results = .around(row), .entry = undefined, .row = row.* };
        const results = self.results orelse return;
        const found = try results.runs.getOrPut(results.gpa, query);
        if (!found.found_existing) {
            errdefer _ = results.runs.remove(query);
            found.value_ptr.* = try results.gpa.create(Entry);
            found.value_ptr.*.* = .{};
        }
        self.entry = found.value_ptr.*;
        self.row = .{
            .columns = &.{},
            .values = &.{},
            .allocator = Allocator.failing,
            .outer = row,
            .is_read = &self.entry.reads_row,
        };
    }

    /// The answer of an earlier row, which is also the one for this row.
    pub fn known(self: *const Run) ?*const Answer {
        if (self.results == null) return null;
        return if (self.entry.answer) |*answer| answer else null;
    }

    /// The plan of an earlier row, if the tables are the same as then. The caller holds it.
    pub fn plan(self: *const Run, table_version: u64) ?*Plan {
        if (self.results == null) return null;
        const own = self.entry.plan orelse return null;
        if (own.table_version != table_version) return null;
        own.holder_count += 1;
        return own;
    }

    /// Keeps the plan for the next row.
    pub fn keepPlan(self: *Run, own: *Plan) void {
        if (self.results == null) return;
        own.holder_count += 1;
        if (self.entry.plan) |last| last.release();
        self.entry.plan = own;
    }

    /// What is known of the query if it reads the row that it is for.
    pub fn ofRow(self: *const Run) ?*Entry {
        return if (self.results != null and self.entry.reads_row) self.entry else null;
    }

    /// Whether the answer could be the same for all rows.
    pub fn isOpen(self: *const Run) bool {
        return self.results != null and !self.entry.reads_row;
    }

    /// Keeps a copy of the answer, if it is the same for all rows.
    pub fn keep(self: *Run, answer: union(enum) { value: Value, exists: bool }) EvalError!void {
        const results = self.results orelse return;
        if (self.entry.reads_row) return;
        assert(self.entry.answer == null);
        self.entry.answer = switch (answer) {
            .value => |value| .{ .value = try value.dupe(results.gpa) },
            .exists => |exists| .{ .exists = exists },
        };
    }

    /// Takes all rows of the query. Keeps them if they are the same for all rows.
    pub fn keepList(self: *Run, taken: List) void {
        var list = taken;
        if (self.entry.reads_row) return list.deinit(self.allocator());
        assert(self.entry.answer == null);
        self.entry.answer = .{ .list = list };
    }

    /// For the lists that `keepList` takes.
    pub fn allocator(self: *const Run) Allocator {
        return self.results.?.gpa;
    }
};

/// The rows of a query that IN looks through.
pub const List = struct {
    /// Without the NULLs, and most values only once. A row that is compared with one is a record.
    values: std.ArrayList(Value) = .empty,
    /// By their hashes.
    places: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    has_null: bool = false,
    /// Whether equal values have equal hashes.
    is_hashed: bool = true,

    pub fn deinit(self: *List, gpa: Allocator) void {
        for (self.values.items) |value| value.free(gpa);
        self.values.deinit(gpa);
        self.places.deinit(gpa);
        self.* = undefined;
    }

    pub fn add(self: *List, gpa: Allocator, value: Value) Allocator.Error!void {
        if (value == .null_value) {
            self.has_null = true;
            return;
        }
        if (!isSimple(value)) self.is_hashed = false;
        try self.values.ensureUnusedCapacity(gpa, 1);
        if (self.is_hashed) {
            const found = try self.places.getOrPut(gpa, hashOf(value));
            if (found.found_existing) {
                // Values that are not equal can have one hash, but not often.
                if (self.values.items[found.value_ptr.*].eql(value)) return;
                self.is_hashed = false;
            } else found.value_ptr.* = @intCast(self.values.items.len);
        }
        self.values.appendAssumeCapacity(try value.dupe(gpa));
    }

    /// `needle IN (...)`.
    pub fn contains(self: *const List, gpa: Allocator, needle: Operand) EvalError!Truth {
        const nothing: Truth = if (self.has_null) null else false;
        const values = self.values.items;
        if (values.len == 0) return nothing;
        if (self.is_hashed) {
            // The first one is asked to have the error for a value of another type.
            const is_first = try equals(gpa, needle, values[0]);
            if (is_first != false) return is_first;
            const value = try needle.valueBeside(gpa, values[0]);
            defer value.free(gpa);
            if (isSimple(value)) {
                const place = self.places.get(hashOf(value)) orelse return nothing;
                const is_equal = try equals(gpa, needle, values[place]);
                return if (is_equal == true) true else nothing;
            }
        }
        var found = nothing;
        for (values) |value| {
            found = executor.truthOr(found, try equals(gpa, needle, value));
            if (found == true) break;
        }
        return found;
    }

    fn equals(gpa: Allocator, needle: Operand, value: Value) EvalError!Truth {
        const other: Operand = .{ .value = value, .is_query_row = needle.isRow() };
        return executor.compareOperands(gpa, .equal, needle, other);
    }

    fn hashOf(value: Value) u64 {
        var hasher: std.hash.Wyhash = .init(0);
        executor.hashValue(&hasher, value);
        return hasher.final();
    }
};

/// Whether values of its type that are equal have equal hashes.
pub fn isSimple(value: Value) bool {
    return switch (value) {
        .integer, .real, .numeric, .text, .citext, .uuid, .inet, .cidr, .boolean => true,
        .@"enum" => true,
        .date, .time, .timestamp, .timestamptz => true,
        else => false,
    };
}

/// Whether one of the expressions in a plan has a query.
pub fn hasQueries(comptime T: type, plan: T) bool {
    const Query = struct {
        pub const enters_queries = true;

        pub fn holds(_: @This(), _: *const Expr) ?bool {
            return null;
        }

        pub fn holdsForQuery(_: @This(), _: *const ast.SelectStmt) bool {
            return true;
        }
    };
    return rewrite.any(Query{}, T, plan);
}

test "a list knows what it has" {
    const gpa = std.testing.allocator;
    var list: List = .{};
    defer list.deinit(gpa);
    try std.testing.expectEqual(false, try list.contains(gpa, .{ .value = .null_value }));
    for ([_]Value{
        .{ .integer = 3 }, .{ .real = 3 }, .{ .integer = 5 }, .{ .real = 2.5 },
    }) |value| try list.add(gpa, value);
    try std.testing.expectEqual(3, list.values.items.len);
    for ([_]struct { Value, Truth }{
        .{ .{ .integer = 3 }, true },  .{ .{ .real = 5 }, true },
        .{ .{ .integer = 4 }, false }, .{ .{ .real = 2.5 }, true },
        .{ .null_value, null },        .{ .{ .real = -0.0 }, false },
    }) |case| {
        const value, const truth = case;
        try std.testing.expectEqual(truth, try list.contains(gpa, .{ .value = value }));
    }
    const text: Operand = .{ .value = .{ .text = "a" } };
    try std.testing.expectError(error.TypeError, list.contains(gpa, text));
    try list.add(gpa, .null_value);
    try std.testing.expectEqual(null, try list.contains(gpa, .{ .value = .{ .integer = 4 } }));
    try std.testing.expectEqual(true, try list.contains(gpa, .{ .value = .{ .integer = 5 } }));
}

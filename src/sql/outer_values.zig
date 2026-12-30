//! What a query in FROM reads of the row around the statement, after `push_into.zig` has taken a
//! condition into it: `SELECT 1 FROM v WHERE v.id = u.id` inside a query over `u`. The names in the
//! query of `v` can be the same as those outside, so the values come under names of their own.

const std = @import("std");
const Allocator = std.mem.Allocator;

const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const Row = executor.Row;
const Value = executor.Value;
const PlanNode = @import("planner.zig").PlanNode;

pub const OuterValues = struct {
    gpa: Allocator,
    /// Stands around the rows of the query.
    row: Row,

    pub fn create(
        db: *Database,
        wanted: []const PlanNode.OuterValue,
        /// The row that has them.
        around: *const Row,
        /// What the query can read besides.
        beyond: ?*const Row,
    ) EngineError!*OuterValues {
        const gpa = db.allocator;
        const self = try gpa.create(OuterValues);
        errdefer gpa.destroy(self);
        const names = try gpa.alloc([]const u8, wanted.len);
        errdefer gpa.free(names);
        for (names, wanted) |*name, *own| name.* = own.name;
        const values = try gpa.alloc(Value, wanted.len);
        var count: usize = 0;
        errdefer {
            for (values[0..count]) |value| value.free(gpa);
            gpa.free(values);
        }
        for (values, wanted) |*value, *own| {
            value.* = executor.evalExpr(db.io, gpa, own.expr, around, &db.catalog) catch |err|
                return engine.evalError(err);
            count += 1;
        }
        self.* = .{ .gpa = gpa, .row = .{
            .columns = names,
            .values = values,
            .allocator = gpa,
            .outer = beyond,
        } };
        return self;
    }

    pub fn destroy(self: *OuterValues) void {
        self.row.deinit();
        self.gpa.destroy(self);
    }
};

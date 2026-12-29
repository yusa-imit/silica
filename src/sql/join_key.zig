//! What a join finds the partners of a row by: the values on both sides of each `=` that has to be
//! true for its ON condition to be true.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const executor = @import("executor.zig");
const Value = executor.Value;
const rewrite = @import("rewrite.zig");
const stability = @import("stability.zig");

pub const Side = enum {
    left,
    right,

    pub fn other(side: Side) Side {
        return if (side == .left) .right else .left;
    }
};

/// The columns of a pair of rows, first those of the left side.
pub const Pair = struct {
    names: []const []const u8,
    left_width: usize,

    fn sideOf(self: Pair, place: usize) Side {
        return if (place < self.left_width) .left else .right;
    }
};

/// One side of an `=`.
pub const Operand = union(enum) {
    /// The place in the pair.
    column: usize,
    /// It reads columns of one side only.
    computed: *const Expr,
};

pub const Key = struct {
    left: Operand,
    right: Operand,
    /// The kind of the values that the rows of the right side have. Null if all are NULL.
    kind: ?Kind = null,

    pub fn at(self: *const Key, side: Side) Operand {
        return if (side == .left) self.left else self.right;
    }
};

/// Two equal values have the same hash if they are of one kind.
pub const Kind = enum {
    number,
    moment,
    address,
    text,
    caseless,
    /// The types that are never equal to a value of another one.
    other,

    pub fn of(value: Value) Kind {
        return switch (value) {
            .integer, .real, .numeric => .number,
            .date, .timestamp, .timestamptz => .moment,
            .inet, .cidr => .address,
            .text => .text,
            .citext => .caseless,
            else => .other,
        };
    }
};

/// Whether values that `condition` compares can be computed once for each row: they are the same
/// each time, and there are no queries in them.
pub fn canCompute(db: *Database, condition: *const Expr) EngineError!bool {
    if (!hasComputed(condition)) return false;
    return try stability.changing(db, condition, .in_statement) == null;
}

/// Whether there is an `=` with something else than a column.
fn hasComputed(condition: *const Expr) bool {
    const expr = rewrite.bare(condition);
    if (expr.* != .binary_op) return false;
    const left, const right = .{ expr.binary_op.left, expr.binary_op.right };
    return switch (expr.binary_op.op) {
        .@"and" => hasComputed(left) or hasComputed(right),
        .equal => rewrite.bare(left).* != .column_ref or rewrite.bare(right).* != .column_ref,
        else => false,
    };
}

/// Adds the equalities that have to be true for the condition to be true. The result says whether
/// that is all: two rows whose keys are equal have a condition that is true.
pub fn addKeys(
    gpa: Allocator,
    keys: *std.ArrayList(Key),
    pair: Pair,
    condition: *const Expr,
    can_compute: bool,
) Allocator.Error!bool {
    const expr = rewrite.bare(condition);
    if (expr.* != .binary_op) return false;
    const op = expr.binary_op;
    switch (op.op) {
        .@"and" => {
            const is_all_of_left = try addKeys(gpa, keys, pair, op.left, can_compute);
            const is_all_of_right = try addKeys(gpa, keys, pair, op.right, can_compute);
            return is_all_of_left and is_all_of_right;
        },
        .equal => {
            const a = operandOf(pair, op.left, can_compute) orelse return false;
            const b = operandOf(pair, op.right, can_compute) orelse return false;
            if (a[0] == b[0]) return false;
            const left, const right = if (a[0] == .left) .{ a[1], b[1] } else .{ b[1], a[1] };
            try keys.append(gpa, .{ .left = left, .right = right });
            return true;
        },
        else => return false,
    }
}

fn operandOf(pair: Pair, expr: *const Expr, can_compute: bool) ?struct { Side, Operand } {
    const own = rewrite.bare(expr);
    if (own.* == .column_ref) {
        const place = executor.findColumn(pair.names, own.column_ref) orelse return null;
        return .{ pair.sideOf(place), .{ .column = place } };
    }
    if (!can_compute) return null;
    var side: ?Side = null;
    if (rewrite.any(Reads{ .pair = pair, .side = &side }, *const Expr, own)) return null;
    return .{ side orelse return null, .{ .computed = own } };
}

/// Finds something that stands in the way of computing an expression from one side.
const Reads = struct {
    pair: Pair,
    side: *?Side,

    pub const enters_queries = false;

    pub fn holds(self: Reads, expr: *const Expr) ?bool {
        switch (expr.*) {
            .column_ref => |name| {
                // One that is not here belongs to a query around this one.
                const place = executor.findColumn(self.pair.names, name) orelse return true;
                const own = self.pair.sideOf(place);
                defer self.side.* = own;
                return own != self.side.* orelse own;
            },
            .subquery, .array_subquery, .exists => return true,
            .window_function, .ordered_set_agg, .column_default => return true,
            else => return null,
        }
    }
};

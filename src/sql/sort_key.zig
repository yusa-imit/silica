//! Keys of rows: their values, and the order that ORDER BY gives them.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const ast = @import("ast.zig");
const Catalog = @import("catalog.zig").Catalog;
const executor = @import("executor.zig");
const Row = executor.Row;
const Value = executor.Value;

pub const Error = executor.EvalError;

/// Evaluates expressions for the rows of an operator.
pub const Evaluator = struct {
    /// For expressions that read the clock or randomness, e.g. now() and random().
    io: Io,
    gpa: Allocator,
    /// For functions of the user and for subqueries.
    catalog: ?*Catalog,

    /// The caller owns the value.
    pub fn eval(self: Evaluator, expr: *const ast.Expr, row: *const Row) Error!Value {
        return executor.evalExpr(self.io, self.gpa, expr, row, self.catalog);
    }

    /// The caller frees the result with `freeValues`.
    pub fn evalAll(
        self: Evaluator,
        exprs: []const *const ast.Expr,
        row: *const Row,
    ) Error![]Value {
        const values = try self.gpa.alloc(Value, exprs.len);
        var count: usize = 0;
        errdefer {
            for (values[0..count]) |value| value.free(self.gpa);
            self.gpa.free(values);
        }
        for (values, exprs) |*value, expr| {
            value.* = try self.eval(expr, row);
            count += 1;
        }
        return values;
    }

    /// Puts the values of a row into `glance`, in the place of those of the row before it.
    pub fn look(
        self: Evaluator,
        glance: *Glance,
        exprs: []const *const ast.Expr,
        row: *const Row,
    ) Error![]const Value {
        glance.forget(self.gpa);
        for (exprs) |expr| try self.lookAt(glance, expr, row);
        return glance.values[0..exprs.len];
    }

    /// The same for the items of ORDER BY.
    pub fn lookAtKeys(
        self: Evaluator,
        glance: *Glance,
        items: []const ast.OrderByItem,
        row: *const Row,
    ) Error![]const Value {
        glance.forget(self.gpa);
        for (items) |item| try self.lookAt(glance, item.expr, row);
        return glance.values[0..items.len];
    }

    /// Puts the value of one more expression into `glance`.
    pub fn lookAt(
        self: Evaluator,
        glance: *Glance,
        expr: *const ast.Expr,
        row: *const Row,
    ) Error!void {
        if (executor.lentValue(row, expr)) |value| return glance.addLent(value);
        glance.values[glance.count] = try self.eval(expr, row);
        glance.are_lent[glance.count] = false;
        glance.count += 1;
    }

    /// The values of the items of ORDER BY. The caller frees the result with `freeValues`.
    pub fn evalKeys(
        self: Evaluator,
        items: []const ast.OrderByItem,
        row: *const Row,
    ) Error![]Value {
        const values = try self.gpa.alloc(Value, items.len);
        var count: usize = 0;
        errdefer {
            for (values[0..count]) |value| value.free(self.gpa);
            self.gpa.free(values);
        }
        for (values, items) |*value, item| {
            value.* = try self.eval(item.expr, row);
            count += 1;
        }
        return values;
    }

    /// Whether FILTER (WHERE condition) keeps a row.
    pub fn keeps(self: Evaluator, condition: ?*const ast.Expr, row: *const Row) Error!bool {
        const expr = condition orelse return true;
        return try executor.evalCondition(self.io, self.gpa, expr, row, self.catalog) == true;
    }
};

/// Values that somebody looks at as long as a row is there. Those of columns belong to the row.
pub const Glance = struct {
    values: []Value,
    are_lent: []bool,
    count: usize = 0,

    /// For rows with so many values.
    pub fn init(gpa: Allocator, count: usize) Allocator.Error!Glance {
        const values = try gpa.alloc(Value, count);
        errdefer gpa.free(values);
        return .{ .values = values, .are_lent = try gpa.alloc(bool, count) };
    }

    pub fn deinit(self: *Glance, gpa: Allocator) void {
        self.forget(gpa);
        gpa.free(self.values);
        gpa.free(self.are_lent);
    }

    /// Adds a value of the row.
    pub fn addLent(self: *Glance, value: Value) void {
        self.values[self.count] = value;
        self.are_lent[self.count] = true;
        self.count += 1;
    }

    /// Frees what does not belong to the row.
    pub fn forget(self: *Glance, gpa: Allocator) void {
        for (self.values[0..self.count], self.are_lent[0..self.count]) |value, is_lent| {
            if (!is_lent) value.free(gpa);
        }
        self.count = 0;
    }
};

pub fn freeValues(gpa: Allocator, values: []const Value) void {
    for (values) |value| value.free(gpa);
    gpa.free(values);
}

/// The order of two keys. NULL comes after all other values, and before them if DESC turns the
/// order around, unless NULLS FIRST or NULLS LAST says where it is.
pub fn compare(item: ast.OrderByItem, a: Value, b: Value) Order {
    const has_null = a == .null_value or b == .null_value;
    const order = a.compare(b); // NULL is the greatest.
    if (has_null) if (item.nulls) |nulls| {
        return if (nulls == .last) order else order.invert();
    };
    return if (item.direction == .asc) order else order.invert();
}

pub fn compareAll(items: []const ast.OrderByItem, a: []const Value, b: []const Value) Order {
    std.debug.assert(items.len == a.len and items.len == b.len);
    for (items, a, b) |item, x, y| {
        const order = compare(item, x, y);
        if (order != .eq) return order;
    }
    return .eq;
}

/// Whether two rows belong to one group. NULL belongs to NULL.
pub fn equalAll(a: []const Value, b: []const Value) bool {
    std.debug.assert(a.len == b.len);
    for (a, b) |x, y| if (x.compare(y) != .eq) return false;
    return true;
}

test compare {
    const one: Value = .{ .integer = 1 };
    const two: Value = .{ .integer = 2 };
    const expr: ast.Expr = .null_literal;
    const Case = struct { ast.OrderDirection, ?ast.NullsOrder, Value, Value, Order };
    const cases = [_]Case{
        .{ .asc, null, one, two, .lt },
        .{ .desc, null, one, two, .gt },
        .{ .desc, .last, one, two, .gt },
        .{ .asc, null, one, .null_value, .lt },
        .{ .desc, null, one, .null_value, .gt },
        .{ .asc, .first, one, .null_value, .gt },
        .{ .desc, .first, one, .null_value, .gt },
        .{ .asc, .last, one, .null_value, .lt },
        .{ .desc, .last, .null_value, one, .gt },
        .{ .desc, .last, .null_value, .null_value, .eq },
    };
    for (cases) |case| {
        const direction, const nulls, const a, const b, const expected = case;
        const item: ast.OrderByItem = .{ .expr = &expr, .direction = direction, .nulls = nulls };
        try std.testing.expectEqual(expected, compare(item, a, b));
        try std.testing.expectEqual(expected.invert(), compare(item, b, a));
    }
}

//! What EXPLAIN says about the rows and the cost of a plan before it runs. Silica chooses a plan by
//! the rows that it has to read, which are guessed from the size of the trees. The rest are the
//! usual shares of PostgreSQL. A cost has the unit of PostgreSQL: to read a page is 1.

const std = @import("std");

const ast = @import("ast.zig");
const Expr = ast.Expr;
const catalog = @import("catalog.zig");
const Database = @import("engine.zig").Database;
const Child = @import("explain.zig").Child;
const Found = @import("explain.zig").Found;
const Node = @import("explain.zig").Node;
const rewrite = @import("rewrite.zig");

/// For a row, for a condition or a function, and for a page of a table.
const row_cost = 0.01;
const operator_cost = 0.0025;
const page_size = 4096.0;
/// How many groups there are if nobody knows.
const group_count_usual = 200;

pub const Estimate = struct {
    rows: f64 = 0,
    width: u32 = 0,
    /// Before the first row, and with the last one.
    startup: f64 = 0,
    total: f64 = 0,
    /// The rows of the table that the rows are from.
    table_rows: f64 = 0,

    /// For all rows of a table.
    pub fn ofTable(rows: f64, width: u32) Estimate {
        const pages = @ceil(rows * @as(f64, @floatFromInt(width + 24)) / page_size);
        return .{
            .rows = rows,
            .width = width,
            .total = @max(1, pages) + rows * row_cost,
            .table_rows = rows,
        };
    }

    /// For `rows` of them that an index finds. Each has to be found by its key.
    pub fn throughIndex(table: Estimate, rows: f64) Estimate {
        const found = @max(1, @round(rows));
        const share = table.total / @max(1, table.rows);
        return .{
            .rows = @min(found, @max(1, table.rows)),
            .width = table.width,
            .startup = 0.28,
            .total = 0.28 + found * Database.index_cost * share,
            .table_rows = table.rows,
        };
    }

    /// For the entries of an index alone.
    pub fn ofIndex(rows: f64) Estimate {
        return .{ .rows = rows, .total = 0.28 + rows * (row_cost + operator_cost) };
    }

    pub fn ofValues(rows: []const []const *const Expr) Estimate {
        const count: f64 = @floatFromInt(rows.len);
        const width: u32 = @intCast(if (rows.len == 0) 0 else rows[0].len * 4);
        return .{ .rows = count, .width = width, .total = count * operator_cost };
    }

    /// For an operator with its children. A scan has `own` already.
    pub fn of(node: *const Node, own: Estimate) Estimate {
        const children = node.children.items;
        if (children.len == 0) return own;
        const first = estimateOf(&children[0]);
        var result = own;
        result.table_rows = first.table_rows;
        if (result.width == 0) result.width = first.width;
        switch (node.kind) {
            .nested_loop, .hash_join => result.join(node),
            .append, .merge_append, .recursive_union, .bitmap_or, .bitmap_and => {
                for (children) |child| {
                    result.rows += estimateOf(&child).rows;
                    result.total += estimateOf(&child).total;
                }
            },
            .set_op => {
                result.rows = first.rows;
                for (children) |child| {
                    result.total += estimateOf(&child).total +
                        estimateOf(&child).rows * operator_cost;
                }
            },
            .sort, .incremental_sort => {
                const steps = std.math.log2(@max(2, first.rows));
                result.rows = first.rows;
                result.startup = first.total + first.rows * steps * 2 * operator_cost;
                result.total = result.startup + first.rows * operator_cost;
            },
            .aggregate => {
                result.rows = 1;
                result.startup = first.total + first.rows * operator_cost;
                result.total = result.startup + row_cost;
            },
            .unique => {
                result.rows = @max(1, @min(first.rows, group_count_usual));
                result.startup = first.startup;
                result.total = first.total + first.rows * operator_cost;
            },
            .hash_aggregate, .grouping_sets => {
                result.rows = @max(1, @min(first.rows, group_count_usual));
                result.startup = first.total + first.rows * operator_cost;
                result.total = result.startup + result.rows * row_cost;
            },
            .group_aggregate => {
                result.rows = @max(1, @min(first.rows, group_count_usual));
                result.startup = first.startup;
                result.total = first.total + first.rows * operator_cost + result.rows * row_cost;
            },
            .modify_table => {
                result.rows = 0;
                result.width = 0;
                result.startup = first.startup;
                result.total = first.total;
            },
            .limit => {
                result.rows = if (own.rows > 0) @min(own.rows, first.rows) else first.rows;
                const share = if (first.rows > 0) result.rows / first.rows else 1;
                result.startup = first.startup;
                result.total = first.startup + (first.total - first.startup) * share;
            },
            else => {
                result.rows = first.rows;
                result.startup = first.startup;
                result.total = first.total + first.rows * operator_cost;
            },
        }
        return result;
    }

    fn join(self: *Estimate, node: *const Node) void {
        const left = estimateOf(&node.children.items[0]);
        self.startup = left.startup;
        self.total = left.total;
        self.rows = left.rows;
        if (node.children.items.len < 2) return;
        const right = estimateOf(&node.children.items[1]);
        if (node.found) |found| if (found.is_planned) return self.joinFound(node, found);
        self.width = left.width + right.width;
        self.table_rows = @max(left.table_rows, right.table_rows);
        const pairs = left.rows * right.rows;
        if (node.has_key) {
            // One of the two has a value once, mostly the smaller table.
            const values = @min(@max(1, left.table_rows), @max(1, right.table_rows));
            self.rows = @max(1, pairs / values);
        } else self.rows = @max(1, pairs);
        const join_type = node.join_type orelse .inner;
        if (join_type == .left or join_type == .full) self.rows = @max(self.rows, left.rows);
        if (join_type == .right or join_type == .full) self.rows = @max(self.rows, right.rows);
        const compared = if (node.has_key) left.rows + right.rows else pairs;
        self.startup += right.total;
        self.total += right.total + compared * operator_cost + self.rows * row_cost;
    }

    /// For each row of one side, an index finds those of the other.
    fn joinFound(self: *Estimate, node: *const Node, found: *const Found) void {
        const sides = node.children.items;
        const other = estimateOf(&sides[if (found.side == .right) 0 else 1]);
        const own = if (found.part.root) |root| root.estimate else Estimate{};
        self.* = .{
            .rows = @max(1, other.rows * own.rows),
            .width = other.width + own.width,
            .startup = other.startup + own.startup,
            .total = other.total + other.rows * own.total,
            .table_rows = @max(other.table_rows, own.table_rows),
        };
    }

    /// Leaves the rows that the conditions are true for.
    pub fn filterBy(self: *Estimate, conditions: []const *const Expr) void {
        for (conditions) |condition| {
            self.total += self.rows * operator_cost;
            self.rows = @max(1, self.rows * shareOf(condition));
        }
    }
};

fn estimateOf(child: *const Child) Estimate {
    return if (child.root()) |node| node.estimate else .{ .rows = 1 };
}

/// Of how many rows a condition is true, as PostgreSQL guesses without statistics.
fn shareOf(condition: *const Expr) f64 {
    const expr = rewrite.bare(condition);
    return switch (expr.*) {
        .binary_op => |binary| switch (binary.op) {
            .@"and" => shareOf(binary.left) * shareOf(binary.right),
            .@"or" => share: {
                const left, const right = .{ shareOf(binary.left), shareOf(binary.right) };
                break :share left + right - left * right;
            },
            .equal => 0.005,
            .not_equal => 0.995,
            .less_than, .greater_than, .less_than_or_equal, .greater_than_or_equal => 1.0 / 3.0,
            else => 0.01,
        },
        .unary_op => |unary| if (unary.op == .not) 1 - shareOf(unary.operand) else 0.5,
        .is_null => |is| if (is.negated) 0.995 else 0.005,
        .in_list => |in| @min(1, 0.005 * @as(f64, @floatFromInt(in.list.len))),
        .between => 0.005,
        .like => 0.005,
        .any => 0.05,
        .boolean_literal => |value| if (value) 1 else 0,
        .null_literal => 0,
        else => 0.5,
    };
}

pub fn widthOfAll(table: *const catalog.TableInfo) u32 {
    var width: u32 = 0;
    for (table.columns) |*column| width += widthOf(column);
    return width;
}

/// About how many bytes a value of a column has.
fn widthOf(column: *const catalog.ColumnInfo) u32 {
    return switch (column.column_type) {
        .integer => switch (column.modifier.precision) {
            0 => 8,
            2 => 2,
            else => 4,
        },
        .boolean => 1,
        .date => 4,
        .real, .time, .timestamp, .timestamptz => 8,
        .interval, .uuid => 16,
        else => 32,
    };
}

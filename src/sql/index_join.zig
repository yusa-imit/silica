//! Reads one side of a join through an index, if the other side has few rows. The rows of the side
//! that is read first list the values that a column has to have on the other one.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const OperatorChain = engine.OperatorChain;
const executor = @import("executor.zig");
const explain = @import("explain.zig");
const ExecError = executor.ExecError;
const ListedColumn = executor.ListedColumn;
const RowIterator = executor.RowIterator;
const Value = executor.Value;
const Side = executor.JoinOp.Side;
const index_lookup = @import("index_lookup.zig");
const IndexInfo = @import("catalog.zig").IndexInfo;
const TableInfo = @import("catalog.zig").TableInfo;
const PlanNode = @import("planner.zig").PlanNode;
const rewrite = @import("rewrite.zig");

/// What the rows of a part of a query have to have in some columns. Rows without it are not wanted,
/// but do no harm.
pub const Hint = struct {
    listed: []const ListedColumn,
    /// What an operator around this one wants of the same rows.
    next: ?*Hint = null,
    /// Whether an index was used to find rows with the values, and about how many it has.
    is_used: bool = false,
    row_count: f64 = 0,
    /// Whether the values are not known, for EXPLAIN. Then any will do.
    is_sample: bool = false,

    /// What a hint and those behind it say about the columns of a table.
    pub fn columnsOf(
        hint: ?*Hint,
        arena: Allocator,
        table: *const TableInfo,
        name: []const u8,
    ) Allocator.Error![]const index_lookup.Condition.ListedColumn {
        var columns: std.ArrayList(index_lookup.Condition.ListedColumn) = .empty;
        var next = hint;
        while (next) |own| : (next = own.next) {
            for (own.listed) |*listed| {
                const place = placeOf(listed, table, name) orelse continue;
                const column = &table.columns[place];
                var values = listed.values;
                if (own.is_sample) if (index_lookup.sampleOf(.ofColumn(column))) |sample| {
                    values = try arena.dupe(Value, &.{sample});
                };
                try columns.append(arena, .{
                    .place = place,
                    .values = values,
                    .other = listed.other,
                });
            }
        }
        return columns.items;
    }

    /// Tell the operators around this one that a search found about `row_count` rows with values
    /// for the first `listed_count` columns of an index.
    pub fn noteSearch(
        hint: ?*Hint,
        table: *const TableInfo,
        name: []const u8,
        index: *const IndexInfo,
        listed_count: usize,
        row_count: f64,
    ) void {
        var next = hint;
        while (next) |own| : (next = own.next) {
            for (own.listed) |*listed| {
                const place = placeOf(listed, table, name) orelse continue;
                for (0..listed_count) |i| {
                    if (index.placeAt(i) != place) continue;
                    own.is_used = true;
                    own.row_count = row_count;
                }
            }
        }
    }

    fn placeOf(listed: *const ListedColumn, table: *const TableInfo, name: []const u8) ?u16 {
        const rest = std.mem.cutPrefix(u8, listed.name, name) orelse return null;
        const column = std.mem.cutPrefix(u8, rest, ".") orelse return null;
        return table.columnIndex(column);
    }
};

/// One side of a join, to be opened with the rows that can have a match alone.
pub const JoinSide = struct {
    db: *Database,
    node: *const PlanNode,
    /// The chain of the join.
    ops: *const OperatorChain,
    /// About how many rows can be found in all before it is better to read the whole side.
    row_count_max: f64,
    row_count: f64 = 0,
    /// What the operators around the join want of the rows of this side.
    outer_hint: ?*Hint,
    hint: Hint = .{ .listed = &.{} },
    /// The operators of the last rows.
    own_ops: ?*OperatorChain = null,
    /// What EXPLAIN shows of them.
    explained: ?*explain.Found = null,

    pub fn find(context: *anyopaque, listed: []const ListedColumn) ExecError!?RowIterator {
        const self: *JoinSide = @ptrCast(@alignCast(context));
        self.closeOps();
        const gpa = self.db.allocator;
        const ops = try gpa.create(OperatorChain);
        ops.* = self.ops.below();
        self.own_ops = ops;
        self.hint = .{
            .listed = listed,
            .next = self.outer_hint,
            .is_sample = listed.len > 0 and listed[0].values.len == 0,
        };
        ops.hint = &self.hint;
        const scope = self.db.explainPart(if (self.explained) |found| &found.part else null);
        defer self.db.leavePart(&scope);
        const rows = self.db.buildIterator(self.node, ops) catch |err|
            return Database.subqueryError(err);
        self.row_count += self.hint.row_count;
        if (self.hint.is_used and self.row_count <= self.row_count_max) return rows;
        rows.close();
        return null;
    }

    fn closeOps(self: *JoinSide) void {
        if (self.own_ops) |ops| ops.deinit(self.db.allocator); // Destroys itself too.
        self.own_ops = null;
    }

    pub fn destroy(self: *JoinSide) void {
        self.closeOps();
        self.db.allocator.destroy(self);
    }
};

/// Finds out for EXPLAIN how a join is going to find the rows of one of its sides, before it has
/// the values to look for.
pub fn look(
    explanation: *explain.Explanation,
    side: *JoinSide,
    join: *executor.JoinOp,
) EngineError!?*explain.Found {
    if (!explanation.isNew()) {
        // The next node is that of the join.
        const nodes = explanation.part.nodes.items;
        return if (explanation.next_node < nodes.len) nodes[explanation.next_node].found else null;
    }
    const arena = explanation.arena;
    const listed = try join.listedColumns(arena) orelse return null;
    const found = try arena.create(explain.Found);
    found.* = .{ .side = join.finder.?.side };
    side.explained = found;
    const was_looking = explanation.is_looking;
    explanation.is_looking = true;
    defer explanation.is_looking = was_looking;
    const rows = JoinSide.find(side, listed) catch |err| return engine.rowError(err);
    if (rows) |own| own.close();
    side.closeOps();
    side.row_count = 0;
    if (rows == null) return null;
    // For each row of the other side, about as many as for this one.
    const nodes = explanation.open.items;
    const other = nodes[if (found.side == .right) nodes.len - 2 else nodes.len - 1];
    const row_count = @max(1, side.hint.row_count) * other.estimate.rows;
    found.is_planned = row_count <= side.row_count_max;
    return found;
}

/// Whether a row without a match on the other side is not in the result, so that it does not have
/// to be read.
pub fn canLeaveOut(join: *const PlanNode.Join, side: Side) bool {
    if (join.is_lateral) return false;
    return switch (join.join_type) {
        .inner => true,
        .left => side == .right,
        .right => side == .left,
        .full => false,
        else => false,
    };
}

/// Whether a row of one side that is not wanted leads to no wanted row of the join.
pub fn keepsHint(join: *const PlanNode.Join, side: Side) bool {
    return join.join_type == .inner or
        join.join_type == if (side == .left) ast.JoinType.left else ast.JoinType.right;
}

/// Which side of a join to look for in an index with the values of the other one.
pub fn sideToFind(
    db: *Database,
    join: *const PlanNode.Join,
    has_order: bool,
    row_goal: ?u64,
    ops: *const OperatorChain,
) EngineError!?Side {
    const condition = join.on_condition orelse return null;
    // The whole side can be read more than once, but not the tables of a join in it.
    const finds_right = canLeaveOut(join, .right) and isOfOneTable(join.right) and
        try hasIndex(db, join.right, condition);
    const finds_left = !has_order and canLeaveOut(join, .left) and
        try hasIndex(db, join.left, condition);
    if (!finds_right or !finds_left) {
        return if (finds_right) .right else if (finds_left) .left else null;
    }
    var left_count = try guessRowCount(db, join.left, ops);
    // Not all rows on the left have to have a match.
    if (row_goal) |goal| left_count = @min(left_count, 2 * @as(f64, @floatFromInt(goal)));
    return if (left_count <= try guessRowCount(db, join.right, ops)) .right else .left;
}

fn isOfOneTable(node: *const PlanNode) bool {
    return switch (node.*) {
        .scan => true,
        .filter => |filter| isOfOneTable(filter.input),
        else => false,
    };
}

/// Whether an index has one of the columns that have to be equal to a column of the other side.
fn hasIndex(db: *Database, node: *const PlanNode, condition: *const Expr) EngineError!bool {
    const expr = rewrite.bare(condition);
    if (expr.* != .binary_op) return false;
    const operation = expr.binary_op;
    return switch (operation.op) {
        .@"and" => try hasIndex(db, node, operation.left) or
            try hasIndex(db, node, operation.right),
        .equal => try hasIndexOf(db, node, operation.left) or
            try hasIndexOf(db, node, operation.right),
        else => false,
    };
}

fn hasIndexOf(db: *Database, node: *const PlanNode, expr: *const Expr) EngineError!bool {
    const inner = rewrite.bare(expr);
    if (inner.* != .column_ref) return false;
    switch (node.*) {
        .filter => |filter| return hasIndexOf(db, filter.input, expr),
        .arrange => |arrange| return hasIndexOf(db, arrange.input, expr),
        .shared_columns => |shared| return hasIndexOf(db, shared.input, expr),
        .join => |*join| {
            if (canLeaveOut(join, .right) and try hasIndexOf(db, join.left, expr)) return true;
            return canLeaveOut(join, .left) and try hasIndexOf(db, join.right, expr);
        },
        .scan => {
            const scan = Database.indexableScan(node) orelse return false;
            // It has fewer columns than the rows that are found.
            if (scan.index_only) return false;
            const column = inner.column_ref;
            if (!std.mem.eql(u8, column.prefix orelse return false, scan.name())) return false;
            const table = db.catalog.getTable(scan.table) catch return false;
            defer table.deinit(db.allocator);
            const place = table.columnIndex(column.name) orelse return false;
            for (table.indexes) |*index| {
                if (index.state != .valid or !index.hasRowEntries()) continue;
                if (index.hasColumn(place)) return true;
            }
            return false;
        },
        else => return false,
    }
}

/// About how many rows have to be read for a part of a query, or more than there are if nobody
/// knows. `ops` is a chain of operators around it.
pub fn guessRowCount(
    db: *Database,
    node: *const PlanNode,
    ops: *const OperatorChain,
) EngineError!f64 {
    return switch (node.*) {
        .scan => |scan| if (Database.indexableScan(node) == null)
            std.math.inf(f64)
        else
            try db.guessScannedCount(scan, null, ops),
        .filter => |filter| if (Database.indexableScan(filter.input)) |scan|
            try db.guessScannedCount(scan, filter.predicate, ops)
        else
            try guessRowCount(db, filter.input, ops),
        .arrange => |arrange| try guessRowCount(db, arrange.input, ops),
        .shared_columns => |shared| try guessRowCount(db, shared.input, ops),
        .join => |join| {
            const left = try guessRowCount(db, join.left, ops);
            const right = try guessRowCount(db, join.right, ops);
            return switch (join.join_type) {
                // The smaller side finds its matches through an index, it hopes.
                .inner => @min(left, right),
                .left => left,
                .right => right,
                else => left + right,
            };
        },
        else => std.math.inf(f64),
    };
}

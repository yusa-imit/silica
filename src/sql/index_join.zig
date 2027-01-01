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
const push_into = @import("push_into.zig");
const rewrite = @import("rewrite.zig");
const row_guess = @import("row_guess.zig");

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

/// A hint for the rows of a query in FROM, in the names that they have inside it.
pub const InnerHints = struct {
    arena: ast.AstArena,
    items: std.ArrayList(*Item) = .empty,

    pub const Item = struct {
        /// Gives the rows inside the query.
        node: *const PlanNode,
        hint: Hint,
        listed: std.ArrayList(ListedColumn) = .empty,
        /// What it is made of.
        source: *Hint,
    };

    pub fn create(
        gpa: Allocator,
        query: *const PlanNode,
        hint: *Hint,
    ) Allocator.Error!*InnerHints {
        const self = try gpa.create(InnerHints);
        self.* = .{ .arena = .init(gpa) };
        errdefer self.destroy(gpa);
        const arena = self.arena.allocator();
        var next: ?*Hint = hint;
        while (next) |source| : (next = source.next) for (source.listed) |*listed| {
            const rest = std.mem.cutPrefix(u8, listed.name, query.subquery_scan.alias) orelse
                continue;
            const column: ast.Name = .{
                .name = std.mem.cutPrefix(u8, rest, ".") orelse continue,
                .prefix = query.subquery_scan.alias,
            };
            const origins = try push_into.originsOf(&self.arena, query, column) orelse continue;
            for (origins) |*origin| {
                const item = try self.itemFor(origin.node, source);
                var own = listed.*;
                own.name = try executor.qualifiedName(
                    arena,
                    origin.column.prefix orelse "",
                    origin.column.name,
                );
                try item.listed.append(arena, own);
            }
        };
        for (self.items.items, 0..) |item, i| {
            item.hint.listed = item.listed.items;
            for (self.items.items[0..i]) |other| {
                if (other.node == item.node) item.hint.next = &other.hint;
            }
        }
        return self;
    }

    fn itemFor(
        self: *InnerHints,
        node: *const PlanNode,
        source: *Hint,
    ) Allocator.Error!*Item {
        for (self.items.items) |item| {
            if (item.node == node and item.source == source) return item;
        }
        const arena = self.arena.allocator();
        const item = try arena.create(Item);
        const is_sample = source.is_sample;
        item.* = .{
            .node = node,
            .hint = .{ .listed = &.{}, .is_sample = is_sample },
            .source = source,
        };
        try self.items.append(arena, item);
        return item;
    }

    pub fn destroy(self: *InnerHints, gpa: Allocator) void {
        self.arena.deinit();
        gpa.destroy(self);
    }

    /// What the operator of a node gets, or null if there is nothing for it.
    pub fn of(self: *const InnerHints, node: *const PlanNode) ?*Hint {
        var i = self.items.items.len;
        while (i > 0) {
            i -= 1; // The last one has the others behind it.
            if (self.items.items[i].node == node) return &self.items.items[i].hint;
        }
        return null;
    }

    /// Tells the hints that these are made of whether an index has served them: in each query of a
    /// UNION.
    pub fn settle(self: *const InnerHints) void {
        for (self.items.items) |item| {
            var is_used = true;
            var row_count: f64 = 0;
            for (self.items.items) |other| if (other.source == item.source) {
                is_used = is_used and other.hint.is_used;
                row_count += other.hint.row_count;
            };
            if (!is_used) continue;
            item.source.is_used = true;
            item.source.row_count = row_count;
        }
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
    /// About how many rows the other side has, or null if nobody knows or if not all are needed.
    other_count: ?f64 = null,
    /// For how many of them this one was asked.
    asked_count: f64 = 0,
    /// What the operators around the join want of the rows of this side.
    outer_hint: ?*Hint,
    hint: Hint = .{ .listed = &.{} },
    /// The operators of the last rows.
    own_ops: ?*OperatorChain = null,
    /// What EXPLAIN shows of them.
    explained: ?*explain.Found = null,

    /// Guesses are wrong by this factor at times.
    const guess_margin = 4;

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
        if (listed.len > 0) self.asked_count += @floatFromInt(listed[0].values.len);
        const is_worth_it = self.row_count <= self.row_count_max and !self.hasTooMany();
        if (self.hint.is_used and is_worth_it) return rows;
        rows.close();
        return null;
    }

    /// Whether so many rows are going to be found, if it goes on like this, that the whole side
    /// will have to be read anyway. To find the first ones is a waste then.
    fn hasTooMany(self: *const JoinSide) bool {
        const other_count = self.other_count orelse return false;
        if (self.asked_count == 0) return false;
        const count = self.row_count * other_count / self.asked_count;
        return count > guess_margin * self.row_count_max;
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
    // The rows on the right are looked for more than once.
    const finds_right = canLeaveOut(join, .right) and
        try hasIndex(db, join.right, condition, .often);
    const finds_left = !has_order and canLeaveOut(join, .left) and
        try hasIndex(db, join.left, condition, .once);
    if (!finds_right or !finds_left) {
        return if (finds_right) .right else if (finds_left) .left else null;
    }
    var left_count = try guessRowCount(db, join.left, ops);
    // Not all rows on the left have to have a match.
    if (row_goal) |goal| left_count = @min(left_count, 2 * @as(f64, @floatFromInt(goal)));
    return if (left_count <= try guessRowCount(db, join.right, ops)) .right else .left;
}

/// About how many rows a side of a join has, or null if nobody knows.
pub fn guessResultCount(db: *Database, node: *const PlanNode) EngineError!?f64 {
    var guesser: row_guess.Guesser = .init(db);
    defer guesser.deinit();
    const rows = try guesser.rowsOf(node, &.{}) orelse return null;
    return rows.count;
}

/// How many times somebody looks for some rows of a node. If it is a join and it is often, an index
/// has to find all of its rows: those of the other table must not be read whole each time.
const Times = enum { once, often };

/// Whether an index has one of the columns that have to be equal to a column of the other side.
fn hasIndex(
    db: *Database,
    node: *const PlanNode,
    condition: *const Expr,
    times: Times,
) EngineError!bool {
    const expr = rewrite.bare(condition);
    if (expr.* != .binary_op) return false;
    const operation = expr.binary_op;
    return switch (operation.op) {
        .@"and" => try hasIndex(db, node, operation.left, times) or
            try hasIndex(db, node, operation.right, times),
        .equal => try hasIndexOf(db, node, operation.left, times) or
            try hasIndexOf(db, node, operation.right, times),
        else => false,
    };
}

fn hasIndexOf(
    db: *Database,
    node: *const PlanNode,
    expr: *const Expr,
    times: Times,
) EngineError!bool {
    const inner = rewrite.bare(expr);
    if (inner.* != .column_ref) return false;
    switch (node.*) {
        .filter => |filter| return hasIndexOf(db, filter.input, expr, times),
        .arrange => |arrange| return hasIndexOf(db, arrange.input, expr, times),
        .shared_columns => |shared| return hasIndexOf(db, shared.input, expr, times),
        .join => |*join| {
            const left = canLeaveOut(join, .right) and
                try hasIndexOf(db, join.left, expr, times);
            if (left and try canFindRest(db, join, .right, times)) return true;
            return canLeaveOut(join, .left) and try hasIndexOf(db, join.right, expr, times) and
                try canFindRest(db, join, .left, times);
        },
        .subquery_scan => {
            var arena: ast.AstArena = .init(db.allocator);
            defer arena.deinit();
            const column = inner.column_ref;
            const origins = try push_into.originsOf(&arena, node, column) orelse return false;
            for (origins) |*origin| {
                const own: Expr = .{ .column_ref = origin.column };
                if (!try hasIndexOf(db, origin.node, &own, times)) return false;
            }
            return true;
        },
        .scan => {
            const scan = Database.joinableScan(node) orelse return false;
            const column = inner.column_ref;
            if (!std.mem.eql(u8, column.prefix orelse return false, scan.name())) return false;
            const held = db.holdTable(scan.table) catch return false;
            defer held.release();
            const table = &held.table;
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

/// Whether the rows of one side of a join can be found for those of the other one.
fn canFindRest(
    db: *Database,
    join: *const PlanNode.Join,
    side: Side,
    times: Times,
) EngineError!bool {
    if (times == .once) return true;
    const condition = join.on_condition orelse return false;
    if (!canLeaveOut(join, side)) return false;
    return hasIndex(db, if (side == .left) join.left else join.right, condition, .often);
}

/// About how many rows have to be read for a part of a query, or more than there are if nobody
/// knows. `ops` is a chain of operators around it.
pub fn guessRowCount(
    db: *Database,
    node: *const PlanNode,
    ops: *const OperatorChain,
) EngineError!f64 {
    return switch (node.*) {
        .scan => |scan| if (Database.joinableScan(node) == null)
            std.math.inf(f64)
        else
            try db.guessScannedCount(scan, null, ops),
        .filter => |filter| if (Database.joinableScan(filter.input)) |scan|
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
        .set_op => |set| try guessRowCount(db, set.left, ops) +
            try guessRowCount(db, set.right, ops),
        inline .subquery_scan,
        .project,
        .sort,
        .distinct,
        .aggregate,
        .window,
        .unfold,
        .limit,
        => |own| try guessRowCount(db, own.input, ops),
        else => std.math.inf(f64),
    };
}

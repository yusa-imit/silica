//! GROUP BY and DISTINCT for a query that wants only the first groups.
//!
//! `SELECT user_id, count(*) FROM orders GROUP BY user_id ORDER BY user_id LIMIT 10` does not have
//! to count the orders of all users. If an index has the rows in the order of the users, those of
//! one user come one after the other, and the rows behind those of the tenth user are never read.
//! The same goes for `SELECT DISTINCT user_id FROM orders ORDER BY user_id LIMIT 10`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const executor = @import("executor.zig");
const OperatorChain = @import("engine.zig").OperatorChain;
const planner = @import("planner.zig");
const PlanNode = planner.PlanNode;
const push_into = @import("push_into.zig");
const rewrite = @import("rewrite.zig");
const row_guess = @import("row_guess.zig");

/// What the ORDER BY and the LIMIT above GROUP BY or DISTINCT want.
pub const Wanted = struct {
    items: []const ast.OrderByItem,
    group_goal: u64,

    /// Null if `sort` does not sort groups.
    pub fn of(sort: *const PlanNode.Sort, row_goal: u64) ?Wanted {
        const has_condition = sort.input.* == .filter;
        const source = if (has_condition) sort.input.filter.input else sort.input;
        if (source.* != .aggregate and sort.input.* != .distinct) return null;
        // Nobody knows how many groups HAVING leaves out.
        const group_goal = if (has_condition) row_goal *| 10 else row_goal;
        return .{ .items = sort.order_by, .group_goal = group_goal };
    }
};

/// The rows to group, with the order that they and so the groups have.
pub const Ordered = struct {
    rows: Database.OrderedRows,
    /// The places of the keys in GROUP BY that the rows are sorted by.
    places: []const usize,
};

/// The rows for the first groups, if this is a faster way to them than to read all.
pub fn open(
    db: *Database,
    aggregate: *const PlanNode.Aggregate,
    wanted: Wanted,
    ops: *OperatorChain,
) EngineError!?Ordered {
    if (aggregate.grouping_sets != null or aggregate.group_by.len == 0) return null;
    const chain = try chainWithArena(db, ops);
    const gpa = chain.arena.?.allocator();

    const names = try namesOf(gpa, aggregate.input);
    const items = try gpa.dupe(ast.OrderByItem, wanted.items);
    const places = try gpa.alloc(usize, items.len);
    const count = for (items, places, 0..) |*item, *place, i| {
        place.* = placeOf(aggregate, names, item.expr) orelse break i;
        item.expr = aggregate.group_by[place.*];
    } else items.len;
    if (count == 0) return null;

    const rows = try openRows(db, aggregate.input, items[0..count], wanted.group_goal, chain) orelse
        return null;
    return .{ .rows = rows, .places = places[0..rows.sorted_by.?.item_count] };
}

/// The same for DISTINCT: the rows of the SELECT list, some of them more than once.
pub fn openDistinct(
    db: *Database,
    distinct: *const PlanNode.Distinct,
    wanted: Wanted,
    ops: *OperatorChain,
) EngineError!?Database.OrderedRows {
    if (distinct.on_exprs.len > 0 or distinct.input.* != .project) return null;
    const project = &distinct.input.project;
    const chain = try chainWithArena(db, ops);
    const items = try push_into.orderOfInput(chain.arena.?, project, wanted.items) orelse
        return null;
    var result = try openRows(db, project.input, items, wanted.group_goal, chain) orelse
        return null;
    result.rows = try db.projectRows(project.*, result.rows, chain);
    return result;
}

/// The chain has the arena for expressions, which live as long as the operators.
fn chainWithArena(db: *Database, ops: *OperatorChain) EngineError!*OperatorChain {
    const chain = try db.childChain(ops);
    const arena = try db.allocator.create(ast.AstArena);
    arena.* = .init(db.allocator);
    chain.arena = arena;
    return chain;
}

fn openRows(
    db: *Database,
    input: *const PlanNode,
    items: []const ast.OrderByItem,
    group_goal: u64,
    chain: *OperatorChain,
) EngineError!?Database.OrderedRows {
    const rows_per_group = try rowsPerGroup(db, input, items);
    const row_goal = @as(f64, @floatFromInt(group_goal)) * rows_per_group;
    if (row_goal >= std.math.maxInt(u32)) return null;
    return db.buildOrderedRows(input, items, @intFromFloat(@ceil(row_goal)), .all, chain);
}

/// The names of the columns of the rows, as the operators give them.
fn namesOf(gpa: Allocator, node: *const PlanNode) Allocator.Error![]const []const u8 {
    const columns = try planner.planColumns(gpa, node);
    const names = try gpa.alloc([]const u8, columns.len);
    for (names, columns) |*name, column| name.* = if (column.table.len == 0)
        column.column
    else
        try executor.qualifiedName(gpa, column.table, column.column);
    return names;
}

/// The place in GROUP BY of what an item of ORDER BY is.
fn placeOf(
    aggregate: *const PlanNode.Aggregate,
    names: []const []const u8,
    item: *const Expr,
) ?usize {
    const expr = rewrite.bare(item);
    const same: Same = .{ .names = names };
    for (aggregate.group_by, 0..) |key, i| {
        const slot = if (i < aggregate.group_names.len) aggregate.group_names[i] else null;
        const is_key = if (slot) |name|
            expr.* == .column_ref and std.mem.eql(u8, expr.column_ref.name, name)
        else
            same.same(expr, key);
        if (is_key) return i;
    }
    return null;
}

/// For `rewrite.equal`: `x` and `t.x` can be the same column.
const Same = struct {
    names: []const []const u8,

    pub fn same(self: Same, a: *const Expr, b: *const Expr) bool {
        const x = rewrite.bare(a);
        const y = rewrite.bare(b);
        if (x.* == .column_ref and y.* == .column_ref) {
            const place = executor.findColumn(self.names, x.column_ref) orelse return false;
            return place == executor.findColumn(self.names, y.column_ref);
        }
        return rewrite.equal(self, Expr, x.*, y.*);
    }
};

/// About how many rows of the table that gives the order have the same values for the items.
fn rowsPerGroup(
    db: *Database,
    input: *const PlanNode,
    items: []const ast.OrderByItem,
) EngineError!f64 {
    var node = input;
    while (true) node = switch (node.*) {
        .filter => |filter| filter.input,
        .join => |join| join.left,
        .arrange => |arrange| arrange.input,
        .shared_columns => |shared| shared.input,
        else => break,
    };
    const scan = Database.indexableScan(node) orelse return 1;
    var guesser: row_guess.Guesser = .init(db);
    defer guesser.deinit();
    return guesser.rowsPerKey(scan, items);
}

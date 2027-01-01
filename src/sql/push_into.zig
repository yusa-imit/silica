//! Takes the conditions on the rows of a query in FROM, or of a view, into that query, where they
//! can find its rows through an index.
//!
//! `SELECT * FROM (SELECT user_id, count(*) FROM orders GROUP BY user_id) q WHERE user_id = 5`
//! counts the orders of one user then, and not those of all of them. Each column of the query
//! stands for an expression, which takes the place of the column in the condition. The condition
//! goes past what gives the same rows without those that it leaves out: past ORDER BY and
//! DISTINCT, into the queries of UNION, and past GROUP BY and PARTITION BY if it reads nothing but
//! their columns. It stays above a LIMIT.
//!
//! As in `push_down.zig`, only a condition that cannot fail moves.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const executor = @import("executor.zig");
const planner = @import("planner.zig");
const PlanNode = planner.PlanNode;
const push_down = @import("push_down.zig");
const rewrite = @import("rewrite.zig");
const select_plan = @import("select_plan.zig");

/// The rows of a query in FROM for which `condition` is true.
pub fn filterQuery(
    arena: *ast.AstArena,
    query: *const PlanNode,
    condition: *const Expr,
) Allocator.Error!*const PlanNode {
    const gpa = arena.allocator();
    const self: Mover = .{ .arena = arena };
    var scan = query.subquery_scan;
    var parts: std.ArrayList(*const Expr) = .empty;
    try push_down.splitParts(gpa, condition, &parts);
    var above: std.ArrayList(*const Expr) = .empty;
    // With FOR UPDATE, the query locks the rows that it reads.
    if (scan.locking_clauses.len == 0) {
        const names = try self.namesOf(query);
        for (parts.items) |part| {
            if (!try self.enter(&scan, names, part)) try above.append(gpa, part);
        }
        if (above.items.len < parts.items.len) {
            const rest = try arena.create(PlanNode, .{ .subquery_scan = scan });
            return push_down.filter(arena, rest, above.items);
        }
    }
    return arena.create(PlanNode, .{ .filter = .{ .input = query, .predicate = condition } });
}

/// Where a column of a query in FROM comes from: a column of the rows of a node in the query.
pub const Origin = struct { node: *const PlanNode, column: ast.Name };

/// Where the values of a column come from, one place for each query of a UNION. The rows of the
/// query with some values in the column are made of the rows with these values there alone. Null if
/// a condition on the column could not move into the query.
pub fn originsOf(
    arena: *ast.AstArena,
    query: *const PlanNode,
    column: ast.Name,
) Allocator.Error!?[]const Origin {
    var scan = query.subquery_scan;
    if (scan.locking_clauses.len > 0) return null;
    var origins: std.ArrayList(Origin) = .empty;
    const self: Mover = .{ .arena = arena, .origins = &origins };
    const names = try self.namesOf(query);
    if (executor.findColumn(names, column) == null) return null;
    const is_known = try self.enter(&scan, names, &.{ .column_ref = column });
    return if (is_known) origins.items else null;
}

/// The keys of ORDER BY in terms of the rows that a query in FROM makes its own of. Null if they
/// are not all there.
pub fn orderInside(
    arena: *ast.AstArena,
    query: *const PlanNode,
    items: []const ast.OrderByItem,
) Allocator.Error!?[]const ast.OrderByItem {
    const self: Mover = .{ .arena = arena };
    const scan = &query.subquery_scan;
    const outputs = try self.outputsOf(&scan.input.project) orelse return null;
    var finder: Finder = .{
        .arena = arena,
        .names = try self.namesOf(query),
        .alias = scan.alias,
        .outer = .empty,
    };
    var filler: Filler = .{ .arena = arena, .outputs = outputs };
    const result = try arena.allocator().dupe(ast.OrderByItem, items);
    for (result) |*item| item.expr = try filler.expr(try finder.expr(item.expr));
    return if (finder.is_known and finder.outer.items.len == 0) result else null;
}

/// The same for a SELECT list and an ORDER BY that reads its places.
pub fn orderOfInput(
    arena: *ast.AstArena,
    project: *const PlanNode.Project,
    items: []const ast.OrderByItem,
) Allocator.Error!?[]const ast.OrderByItem {
    const self: Mover = .{ .arena = arena };
    const outputs = try self.outputsOf(project) orelse return null;
    var filler: Filler = .{ .arena = arena, .outputs = outputs };
    const result = try arena.allocator().dupe(ast.OrderByItem, items);
    for (result) |*item| {
        const expr = rewrite.bare(item.expr);
        if (expr.* != .column_ref or select_plan.placeOfName(expr.column_ref) == null) return null;
        item.expr = try filler.expr(expr);
    }
    return result;
}

/// The names of what a condition reads of a row around the statement begin with this.
pub const outer_mark = "\x00outer";

fn isOuter(name: ast.Name) bool {
    return std.mem.startsWith(u8, name.name, outer_mark);
}

const Mover = struct {
    arena: *ast.AstArena,
    /// If this is there, the condition is a column, and no node gets it.
    origins: ?*std.ArrayList(Origin) = null,

    const Error = Allocator.Error;

    fn create(self: Mover, value: PlanNode) Error!*const PlanNode {
        return self.arena.create(PlanNode, value);
    }

    /// The names of the columns in the rows of a node, as its operator gives them.
    fn namesOf(self: Mover, node: *const PlanNode) Error![]const []const u8 {
        const gpa = self.arena.allocator();
        const columns = try planner.planColumns(gpa, node);
        const names = try gpa.alloc([]const u8, columns.len);
        for (names, columns) |*name, column| {
            name.* = if (column.table.len == 0)
                column.column
            else
                try executor.qualifiedName(gpa, column.table, column.column);
        }
        return names;
    }

    /// Returns false for a part that has to stay above the query.
    fn enter(
        self: Mover,
        scan: *PlanNode.SubqueryScan,
        names: []const []const u8,
        expr: *const Expr,
    ) Error!bool {
        if (!push_down.isSafe(expr)) return false;
        const gpa = self.arena.allocator();
        var finder: Finder =
            .{ .arena = self.arena, .names = names, .alias = scan.alias, .outer = .empty };
        try finder.outer.appendSlice(gpa, scan.outer);
        const part = try finder.expr(expr);
        if (!finder.is_known) return false;
        scan.input = try self.intoResult(scan.input, part) orelse return false;
        scan.outer = finder.outer.items;
        return true;
    }

    /// `part` names places in the result.
    fn intoResult(self: Mover, node: *const PlanNode, part: *const Expr) Error!?*const PlanNode {
        switch (node.*) {
            .project => |project| {
                const outputs = try self.outputsOf(&project) orelse return null;
                var filler: Filler = .{ .arena = self.arena, .outputs = outputs };
                const named = try filler.expr(part);
                if (!push_down.isSafe(named)) return null;
                var own = project;
                own.input = try self.intoRows(project.input, named) orelse return null;
                return try self.create(.{ .project = own });
            },
            .sort => |sort| {
                var own = sort;
                own.input = try self.intoResult(sort.input, part) orelse return null;
                return try self.create(.{ .sort = own });
            },
            .distinct => |distinct| {
                if (distinct.on_exprs.len > 0) return null;
                var own = distinct;
                own.input = try self.intoResult(distinct.input, part) orelse return null;
                return try self.create(.{ .distinct = own });
            },
            .set_op => |set| {
                var caster: Caster = .{ .arena = self.arena, .types = set.types };
                const typed = try caster.expr(part);
                var own = set;
                own.left = try self.intoResult(set.left, typed) orelse return null;
                // A row of the second query still has to take away one of the first that is equal,
                // and the condition can tell them apart.
                const is_except = set.op == .except or set.op == .except_all;
                if (!is_except) {
                    own.right = try self.intoResult(set.right, typed) orelse return null;
                }
                return try self.create(.{ .set_op = own });
            },
            else => return null,
        }
    }

    /// `part` names the columns of the rows of `node`.
    fn intoRows(self: Mover, node: *const PlanNode, part: *const Expr) Error!?*const PlanNode {
        switch (node.*) {
            .filter => |filter| if (isStep(filter.input)) {
                var own = filter;
                own.input = try self.intoRows(filter.input, part) orelse return null;
                return try self.create(.{ .filter = own });
            },
            .sort => |sort| {
                const keys = try self.arena.allocator().alloc(*const Expr, sort.order_by.len);
                for (keys, sort.order_by) |*key, item| key.* = item.expr;
                const named = try self.withKeys(sort.kept_as, keys, part) orelse return null;
                var own = sort;
                own.input = try self.intoRows(sort.input, named) orelse return null;
                return try self.create(.{ .sort = own });
            },
            .aggregate => |aggregate| {
                // Without a key, there is one row even if there is none to read.
                if (aggregate.group_by.len == 0 or aggregate.grouping_sets != null) return null;
                const names = aggregate.group_names;
                const keys = aggregate.group_by;
                const reader: ReadsOther = .{
                    .names = try self.namesOf(aggregate.input),
                    .keys = keys,
                    .slots = names,
                };
                if (rewrite.any(reader, *const Expr, part)) return null;
                const named = try self.withKeys(names, keys, part) orelse return null;
                var own = aggregate;
                own.input = try self.intoRows(aggregate.input, named) orelse return null;
                return try self.create(.{ .aggregate = own });
            },
            .window => |window| {
                const names = try self.namesOf(window.input);
                for (window.funcs) |call| {
                    const keys = call.window_function.partition_by;
                    const reader: ReadsOther = .{ .names = names, .keys = keys };
                    if (rewrite.any(reader, *const Expr, part)) return null;
                }
                var own = window;
                own.input = try self.intoRows(window.input, part) orelse return null;
                return try self.create(.{ .window = own });
            },
            .distinct => |distinct| {
                // DISTINCT ON takes the first row of those with the same keys.
                const keys = distinct.on_exprs;
                const names = try self.namesOf(distinct.input);
                const reader: ReadsOther = .{ .names = names, .keys = keys };
                if (rewrite.any(reader, *const Expr, part)) return null;
                var own = distinct;
                own.input = try self.intoRows(distinct.input, part) orelse return null;
                return try self.create(.{ .distinct = own });
            },
            .unfold => |unfold| {
                var own = unfold;
                own.input = try self.intoRows(unfold.input, part) orelse return null;
                return try self.create(.{ .unfold = own });
            },
            .scan,
            .join,
            .arrange,
            .shared_columns,
            .subquery_scan,
            .table_function_scan,
            .values_table_scan,
            => {},
            else => return null,
        }
        const reader: Mistakes = .{ .names = try self.namesOf(node) };
        if (rewrite.any(reader, *const Expr, part)) return null;
        if (self.origins) |origins| {
            const own = rewrite.bare(part);
            if (own.* != .column_ref) return null;
            const place = executor.findColumn(reader.names, own.column_ref).?;
            const column = (try planner.planColumns(self.arena.allocator(), node))[place];
            const name: ast.Name = .{ .name = column.column, .prefix = column.table };
            try origins.append(self.arena.allocator(), .{ .node = node, .column = name });
            return node;
        }
        return try push_down.filter(self.arena, node, &.{part});
    }

    /// The part with what the slots in it stand for. Null if this can fail.
    fn withKeys(
        self: Mover,
        slots: []const ?[]const u8,
        keys: []const *const Expr,
        part: *const Expr,
    ) Error!?*const Expr {
        var filler: SlotFiller = .{ .arena = self.arena, .slots = slots, .keys = keys };
        const named = try filler.expr(part);
        return if (push_down.isSafe(named)) named else null;
    }

    /// What gives each column of a SELECT list. Null if the plan does not tell.
    fn outputsOf(self: Mover, project: *const PlanNode.Project) Error!?[]const *const Expr {
        const gpa = self.arena.allocator();
        var outputs: std.ArrayList(*const Expr) = .empty;
        const input = try planner.planColumns(gpa, project.input);
        for (project.columns) |*item| {
            if (!select_plan.isStar(item.expr)) {
                try outputs.append(gpa, item.value orelse item.expr);
                continue;
            }
            const table = item.expr.column_ref.prefix;
            for (input, 0..) |column, place| {
                if (!std.mem.eql(u8, table orelse column.table, column.table)) continue;
                const name: ast.Name = .{
                    .name = column.column,
                    .prefix = if (column.table.len > 0) column.table else null,
                };
                const is_first = for (input[0..place]) |other| {
                    if (!std.ascii.eqlIgnoreCase(other.column, column.column)) continue;
                    if (std.mem.eql(u8, other.table, column.table)) break false;
                } else true;
                // The name would mean the first of two columns.
                const own = if (is_first) name else try select_plan.placeName(gpa, place);
                try outputs.append(gpa, try self.arena.create(Expr, .{ .column_ref = own }));
            }
        }
        const columns = try planner.planColumns(gpa, &.{ .project = project.* });
        return if (columns.len == outputs.items.len) outputs.items else null;
    }
};

/// Whether a condition can go past the node to the one below it.
fn isStep(node: *const PlanNode) bool {
    return switch (node.*) {
        .filter, .sort, .aggregate, .window, .distinct, .unfold => true,
        else => false,
    };
}

/// Puts places in the result of a query in the place of its columns.
const Finder = struct {
    arena: *ast.AstArena,
    names: []const []const u8,
    alias: []const u8,
    outer: std.ArrayList(PlanNode.OuterValue),
    /// Whether it is known what all names mean.
    is_known: bool = true,

    pub const Error = Allocator.Error;
    pub const enters_queries = false;

    pub fn expr(self: *Finder, from: *const Expr) Error!*const Expr {
        const gpa = self.arena.allocator();
        if (from.* != .column_ref) return rewrite.children(gpa, self, from);
        const name = from.column_ref;
        if (executor.findColumn(self.names, name)) |place| {
            const own = try select_plan.placeName(gpa, place);
            return self.arena.create(Expr, .{ .column_ref = own });
        }
        // It can mean the whole row.
        const is_row = std.ascii.eqlIgnoreCase(name.name, self.alias);
        if (is_row or select_plan.isStar(from)) self.is_known = false;
        const count = self.outer.items.len;
        const own = try std.fmt.allocPrint(gpa, outer_mark ++ "{d}", .{count});
        try self.outer.append(gpa, .{ .name = own, .expr = from });
        return self.arena.create(Expr, .{ .column_ref = .{ .name = own } });
    }
};

/// Puts the expressions of a SELECT list in the place of their places.
const Filler = struct {
    arena: *ast.AstArena,
    outputs: []const *const Expr,

    pub const Error = Allocator.Error;
    pub const enters_queries = false;

    pub fn expr(self: *Filler, from: *const Expr) Error!*const Expr {
        if (from.* != .column_ref) return rewrite.children(self.arena.allocator(), self, from);
        return self.outputs[select_plan.placeOfName(from.column_ref) orelse return from];
    }
};

/// Puts keys in the place of the slots that have their values.
const SlotFiller = struct {
    arena: *ast.AstArena,
    slots: []const ?[]const u8,
    keys: []const *const Expr,

    pub const Error = Allocator.Error;
    pub const enters_queries = false;

    pub fn expr(self: *SlotFiller, from: *const Expr) Error!*const Expr {
        if (from.* != .column_ref) return rewrite.children(self.arena.allocator(), self, from);
        for (self.slots, 0..) |slot, i| {
            const own = slot orelse continue;
            if (std.mem.eql(u8, own, from.column_ref.name)) return self.keys[i];
        }
        return from;
    }
};

/// Gives the columns of a result the types that UNION gives them.
const Caster = struct {
    arena: *ast.AstArena,
    /// Null for one that has its type already.
    types: []const ?ast.TypeName,

    pub const Error = Allocator.Error;
    pub const enters_queries = false;

    pub fn expr(self: *Caster, from: *const Expr) Error!*const Expr {
        if (from.* != .column_ref) return rewrite.children(self.arena.allocator(), self, from);
        const place = select_plan.placeOfName(from.column_ref) orelse return from;
        if (place >= self.types.len) return from;
        const own = self.types[place] orelse return from;
        return self.arena.create(Expr, .{ .cast = .{
            .expr = from,
            .target_type = own.data_type,
            .modifier = own.modifier,
        } });
    }
};

/// Whether an expression reads a column that is no key.
const ReadsOther = struct {
    /// The columns of the rows that have the keys.
    names: []const []const u8,
    keys: []const *const Expr,
    slots: []const ?[]const u8 = &.{},

    pub const enters_queries = false;

    pub fn holds(self: ReadsOther, expr: *const Expr) ?bool {
        if (expr.* != .column_ref) return null;
        const name = expr.column_ref;
        if (isOuter(name)) return false;
        for (self.slots) |slot| {
            if (std.mem.eql(u8, slot orelse continue, name.name)) return false;
        }
        const place = executor.findColumn(self.names, name);
        for (self.keys) |key| {
            const own = rewrite.bare(key);
            if (own.* != .column_ref) continue;
            if (std.mem.eql(u8, own.column_ref.name, name.name) and place == null) return false;
            if (place != null and executor.findColumn(self.names, own.column_ref) == place) {
                return false;
            }
        }
        return true;
    }
};

/// Whether a name in a part would mean something else in rows with these columns.
const Mistakes = struct {
    names: []const []const u8,

    pub const enters_queries = false;

    pub fn holds(self: Mistakes, expr: *const Expr) ?bool {
        if (expr.* != .column_ref) return null;
        const name = expr.column_ref;
        if (isOuter(name)) return false;
        return select_plan.isSlot(name.name) or executor.findColumn(self.names, name) == null;
    }
};

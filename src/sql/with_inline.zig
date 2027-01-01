//! Makes a WITH query a query in FROM if one place alone reads it, as PostgreSQL does. The rows of
//! `WITH q AS (SELECT * FROM users) SELECT * FROM q WHERE id = 5` do not have to be kept then, and
//! the condition can find the user through an index.
//!
//! A query with MATERIALIZED stays as it is, and one with NOT MATERIALIZED goes to all places that
//! read it. One stays too if it matters how often it runs, or if another query at the new place has
//! a name that means something else in it.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const executor = @import("executor.zig");
const own_function = @import("own_function.zig");
const planner = @import("planner.zig");
const CtePlan = planner.CtePlan;
const LogicalPlan = planner.LogicalPlan;
const PlanNode = planner.PlanNode;
const query_once = @import("query_once.zig");
const rewrite = @import("rewrite.zig");
const stability = @import("stability.zig");
const with_query = @import("with_query.zig");

/// `rest` is the statement without the queries of `with`, and `plan` has the plans of all.
pub fn settle(
    arena: *ast.AstArena,
    with: *const ast.With,
    rest: *const ast.SelectStmt,
    plan: *LogicalPlan,
) Allocator.Error!void {
    if (plan.ctes.len == 0 or plan.locking_clauses.len > 0) return;
    for (plan.ctes) |*cte| if (cte.change != null) return;
    const gpa = arena.allocator();
    var kept: std.ArrayList(CtePlan) = .empty;
    try kept.appendSlice(gpa, plan.ctes);
    // The last one first, because it can bring another one along.
    var i = plan.ctes.len;
    while (i > 0) {
        i -= 1;
        const later = with.queries[i + 1 ..];
        const count = readersOf(&with.queries[i], later, rest) orelse continue;
        var mover: Mover = .{ .arena = arena, .query = &kept.items[i] };
        const root = try mover.node(plan.root);
        const others = try mover.queries(kept.items[i + 1 ..]);
        // Those in expressions are planned when they run, and look for it then.
        if (mover.is_hidden or mover.count != count) continue;
        plan.root = root;
        @memcpy(kept.items[i + 1 ..], others);
        _ = kept.orderedRemove(i);
    }
    plan.ctes = kept.items;
}

/// How many places read a query that can go there. Null if it has to stay.
fn readersOf(
    cte: *const ast.CteDefinition,
    later: []const ast.CteDefinition,
    rest: *const ast.SelectStmt,
) ?usize {
    if (cte.is_materialized == true or !cte.trail.isEmpty()) return null;
    const query = cte.body.select;
    if (query.locking_clauses.len > 0 or with_query.readsItself(cte)) return null;
    if (canChange(query)) return null;
    // A query in an expression finds the WITH queries by their names when it runs.
    const has_queries = query_once.hasQueries(ast.SelectStmt, query.*);
    if (has_queries and rewrite.any(HasWith{}, ast.SelectStmt, rest.*)) return null;
    var count = with_query.references(cte.name, ast.SelectStmt, rest.*);
    for (later) |*other| {
        if (has_queries and with_query.references(other.name, ast.SelectStmt, query.*) > 0) {
            return null;
        }
        count += with_query.references(cte.name, ast.CteDefinition.Body, other.body);
    }
    if (count == 0) return null;
    return if (count == 1 or cte.is_materialized == false) count else null;
}

const HasWith = struct {
    pub const enters_queries = true;

    pub fn holds(_: HasWith, _: *const Expr) ?bool {
        return null;
    }

    pub fn holdsFor(_: HasWith, comptime T: type) bool {
        return T == ast.CteDefinition;
    }
};

/// Whether a query can have other rows when it runs again in the same statement, or do something.
pub fn canChange(query: *const ast.SelectStmt) bool {
    return rewrite.any(Volatile{}, *const ast.SelectStmt, query);
}

const Volatile = struct {
    pub const enters_queries = true;

    pub fn holds(_: Volatile, expr: *const Expr) ?bool {
        if (expr.* != .function_call) return null;
        const call = &expr.function_call;
        return if (isVolatile(call.name, call.args.len)) true else null;
    }

    pub fn holdsForTable(_: Volatile, table: *const ast.TableRef) ?bool {
        if (table.* != .table_function) return null;
        const call = &table.table_function;
        return if (isVolatile(call.name, call.args.len)) true else null;
    }
};

/// Nobody has looked into the functions of the user.
fn isVolatile(name: []const u8, argument_count: usize) bool {
    if (own_function.isBuiltin(name) and !executor.isBuiltin(name)) return false; // Sets, groups.
    return stability.isBuiltinChanging(name, argument_count, .in_statement) orelse true;
}

/// Puts a WITH query in the place of the scans that read it.
const Mover = struct {
    arena: *ast.AstArena,
    query: *const CtePlan,
    count: usize = 0,
    /// Whether another WITH query has the same name.
    is_hidden: bool = false,

    fn queries(self: *Mover, from: []const CtePlan) Allocator.Error![]const CtePlan {
        const result = try self.arena.allocator().dupe(CtePlan, from);
        for (result) |*cte| {
            if (std.mem.eql(u8, cte.name, self.query.name)) self.is_hidden = true;
            // A recursion would run it for each of its steps.
            if (cte.recursive) continue;
            cte.ctes = try self.queries(cte.ctes);
            cte.plan = try self.node(cte.plan);
        }
        return result;
    }

    /// The same node if it does not read the query.
    fn node(self: *Mover, from: *const PlanNode) Allocator.Error!*const PlanNode {
        switch (from.*) {
            .scan => |*scan| {
                const is_reader = scan.is_cte and std.mem.eql(u8, scan.table, self.query.name);
                if (!is_reader) return from;
                self.count += 1;
                return self.arena.create(PlanNode, .{ .subquery_scan = .{
                    .input = self.query.plan,
                    .alias = scan.name(),
                    .ctes = self.query.ctes,
                    .column_names = self.query.column_names,
                } });
            },
            .join => |join| {
                var copy = join;
                copy.left = try self.node(join.left);
                // The right side of a LATERAL join runs for each row.
                if (!join.is_lateral) copy.right = try self.node(join.right);
                const is_same = copy.left == join.left and copy.right == join.right;
                return if (is_same) from else self.arena.create(PlanNode, .{ .join = copy });
            },
            .set_op => |set| {
                var copy = set;
                copy.left = try self.node(set.left);
                copy.right = try self.node(set.right);
                const is_same = copy.left == set.left and copy.right == set.right;
                return if (is_same) from else self.arena.create(PlanNode, .{ .set_op = copy });
            },
            .subquery_scan => |own| {
                var copy = own;
                copy.ctes = try self.queries(own.ctes);
                copy.input = try self.node(own.input);
                return self.arena.create(PlanNode, .{ .subquery_scan = copy });
            },
            .table_function_scan, .values_table_scan, .values, .empty => return from,
            inline else => |own, tag| {
                const input = try self.node(own.input);
                if (input == own.input) return from;
                var copy = own;
                copy.input = input;
                return self.arena.create(PlanNode, @unionInit(PlanNode, @tagName(tag), copy));
            },
        }
    }
};

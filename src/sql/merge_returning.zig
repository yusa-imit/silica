//! RETURNING of a MERGE. It reads the columns of both sides, and `merge_action()` says what has
//! become of the row.
//!
//! PostgreSQL has it since version 17.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const Database = @import("engine.zig").Database;
const EvalError = @import("executor.zig").EvalError;
const planner_mod = @import("planner.zig");
const PlanError = planner_mod.PlanError;
const PlanNode = planner_mod.PlanNode;
const rewrite = @import("rewrite.zig");
const select_plan = @import("select_plan.zig");
const system_function = @import("system_function.zig");
const using = @import("using.zig");
const Value = @import("executor.zig").Value;

/// The column with `INSERT`, `UPDATE` or `DELETE`, which is the last one of the rows that RETURNING
/// reads. No statement can write this name.
pub const action_column = "\x00merge_action";

pub const misplaced = "MERGE_ACTION() can only be used in the RETURNING list of a MERGE command";

pub fn isAction(name: []const u8) bool {
    return std.ascii.eqlIgnoreCase(name, "merge_action");
}

/// `merge_action()` where there is no such column. The analyzer finds it before.
pub fn action(db: *Database, _: Allocator, _: []const Value) EvalError!Value {
    return system_function.evalError(db, db.refuse("42601", "merge_action", misplaced, .{}));
}

/// `items` with columns in the place of each `*`, which has those of the source first. `rows` is
/// the join of the target with the source.
pub fn outputs(
    planner: *planner_mod.Planner,
    rows: *const PlanNode,
    items: []const ast.ResultColumn,
) PlanError![]const ast.ResultColumn {
    const arena = planner.arena.allocator();
    const target_count = (try using.starPlaces(arena, rows.join.left)).len;
    var result: std.ArrayList(ast.ResultColumn) = .empty;
    for (items) |item| {
        const own = try select_plan.expandStars(planner, rows, &.{item});
        const first = if (item == .all_columns) target_count else 0;
        try result.appendSlice(arena, own[first..]);
        try result.appendSlice(arena, own[0..first]);
    }
    var namer: ActionNamer = .{ .arena = arena };
    for (result.items) |*item| {
        const output = &item.expr;
        output.alias = output.alias orelse ast.outputName(output.value);
        output.value = try namer.expr(output.value);
    }
    return result.items;
}

/// Puts the column in the place of the function.
const ActionNamer = struct {
    arena: Allocator,

    pub const Error = Allocator.Error;
    pub const enters_queries = true;

    pub fn expr(self: *ActionNamer, from: *const Expr) Error!*const Expr {
        if (from.* != .function_call or !isAction(from.function_call.name)) {
            return rewrite.children(self.arena, self, from);
        }
        const own = try self.arena.create(Expr);
        own.* = .{ .column_ref = .{ .name = action_column, .prefix = null } };
        return own;
    }
};

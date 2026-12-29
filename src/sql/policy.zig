//! Row security: which rows of a table the policies let a statement read, change and write.
//!
//! The rules are those of PostgreSQL. A row passes if one permissive policy for the command takes
//! it, and all restrictive ones. Without a permissive policy, no row passes. Other than
//! there, they count for a superuser and for the owner of the table too, so for every statement but
//! `.dump`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const engine = @import("engine.zig");
const executor = @import("executor.zig");
const notice = @import("notice.zig");
const query_once = @import("query_once.zig");
const relation = @import("relation.zig");
const rewrite = @import("rewrite.zig");
const schema = @import("schema.zig");

const Database = engine.Database;
const EngineError = engine.EngineError;
const Expr = ast.Expr;
const PlanNode = @import("planner.zig").PlanNode;
const Row = executor.Row;
const RowIterator = executor.RowIterator;

/// What a policy says about: the rows that are there, or the new ones that a statement writes.
pub const Subject = enum { existing, new };

/// A statement that writes. PostgreSQL applies the policies for SELECT to it too if it reads rows,
/// in WHERE, in SET or in RETURNING.
pub const Write = struct {
    kind: ast.PolicyCommand,
    reads_rows: bool,
};

pub const WritePolicies = struct {
    /// Which rows the statement can change, and what it can write.
    existing: []const *const Expr,
    new: []const *const Expr,
};

pub fn drop(db: *Database, stmt: *const ast.DropPolicyStmt) EngineError!void {
    if (try relation.kindOf(db, stmt.table_name) == null and stmt.if_exists) {
        return schema.tellMissing(db, "relation", stmt.table_name);
    }
    const table = try db.openTable(stmt.table_name);
    defer table.deinit(db.allocator);
    db.catalog.dropPolicy(table.name, stmt.policy_name, false) catch |err| {
        if (err != error.TypeNotFound) return Database.catalogError(err);
        const args = .{ stmt.policy_name, schema.ownName(table.name) };
        if (stmt.if_exists) {
            const text = "policy \"{s}\" for relation \"{s}\" does not exist";
            return notice.skip(db, "00000", text, args);
        }
        const text = "policy \"{s}\" for table \"{s}\" does not exist";
        return db.refuse("42704", stmt.policy_name, text, args);
    };
}

/// The conditions that the policies of a table put on a statement that writes to it.
pub fn forWrite(
    db: *Database,
    arena: *ast.AstArena,
    table: []const u8,
    write: Write,
) EngineError!WritePolicies {
    const gpa = arena.allocator();
    var existing: std.ArrayList(*const Expr) = .empty;
    var new: std.ArrayList(*const Expr) = .empty;
    if (write.kind != .insert) {
        if (try condition(db, arena, table, write.kind, .existing)) |expr| {
            try existing.append(gpa, expr);
        }
    }
    if (write.kind != .delete) {
        if (try condition(db, arena, table, write.kind, .new)) |expr| try new.append(gpa, expr);
    }
    if (write.reads_rows) if (try condition(db, arena, table, .select, .existing)) |expr| {
        if (write.kind != .insert) try existing.append(gpa, expr);
        // The statement must not write a row that it could not read afterwards.
        if (write.kind != .delete) try new.append(gpa, expr);
    };
    return .{ .existing = existing.items, .new = new.items };
}

/// Whether one of the values of SET reads a column.
pub fn readsColumn(assignments: []const PlanNode.ProjectColumn) bool {
    const Context = struct {
        pub const enters_queries = true;

        pub fn holds(_: @This(), expr: *const Expr) ?bool {
            return if (expr.* == .column_ref) true else null;
        }
    };
    for (assignments) |assignment| {
        if (rewrite.any(Context{}, *const Expr, assignment.expr)) return true;
    }
    return false;
}

/// The condition that the policies of a table put on a row for a command, or null if the table has
/// no row security. `arena` owns the result.
pub fn condition(
    db: *Database,
    arena: *ast.AstArena,
    table: []const u8,
    command: ast.PolicyCommand,
    subject: Subject,
) EngineError!?*const Expr {
    if (!try db.catalog.isRLSEnabled(table)) return null;
    const names = db.catalog.listPoliciesForTable(db.allocator, table) catch
        return EngineError.StorageError;
    defer {
        for (names) |name| db.allocator.free(name);
        db.allocator.free(names);
    }

    const info = db.catalog.getTable(table) catch return EngineError.StorageError;
    defer info.deinit(db.allocator);
    var permissive: ?*const Expr = null;
    var restrictive: ?*const Expr = null;
    for (names) |name| {
        // A policy that cannot be read is an error: without it, the statement would see or write
        // rows that it must not.
        const policy = db.catalog.getPolicy(table, name) catch return EngineError.StorageError;
        defer policy.deinit();
        if (policy.command != command and policy.command != .all) continue;
        const with_check = if (subject == .new) policy.with_check_expr else null;
        const sql = with_check orelse policy.using_expr orelse continue;
        const expr = try db.policyExpr(arena, &info, sql);
        switch (policy.policy_type) {
            .permissive => permissive = try join(arena, permissive, .@"or", expr),
            .restrictive => restrictive = try join(arena, restrictive, .@"and", expr),
        }
    }
    const allowed = permissive orelse try arena.create(Expr, .{ .boolean_literal = false });
    return try join(arena, restrictive, .@"and", allowed);
}

fn join(
    arena: *ast.AstArena,
    left: ?*const Expr,
    op: ast.BinaryOp,
    right: *const Expr,
) Allocator.Error!*const Expr {
    const first = left orelse return right;
    return arena.create(Expr, .{ .binary_op = .{ .left = first, .op = op, .right = right } });
}

/// How deep conditions of policies can be inside each other: a policy can read a table that has
/// policies itself.
const depth_max = 16;

/// Leaves out the rows of a table that its policies hide from a statement that reads.
pub const PolicyOp = struct {
    db: *Database,
    input: RowIterator,
    /// Owns `predicate` and `names`.
    arena: ast.AstArena,
    predicate: *const Expr = undefined,
    /// The columns without the name of the table: a policy names the table itself, and not the
    /// alias that it has in the statement.
    names: []const []const u8 = &.{},
    /// The answers of the queries in `predicate`.
    results: *query_once.Results,

    /// The caller calls `destroy` on the result, after the last row.
    pub fn create(
        db: *Database,
        input: RowIterator,
        scan: PlanNode.Scan,
    ) EngineError!*PolicyOp {
        const gpa = db.allocator;
        const results: *query_once.Results = try .create(gpa, null);
        const op = gpa.create(PolicyOp) catch |err| {
            results.destroy();
            return err;
        };
        op.* = .{ .db = db, .input = input, .arena = .init(gpa), .results = results };
        errdefer op.destroy();
        op.predicate = (try condition(db, &op.arena, scan.table, .select, .existing)).?;
        if (scan.command) |command| {
            const own = (try condition(db, &op.arena, scan.table, command, .existing)).?;
            op.predicate = try join(&op.arena, own, .@"and", op.predicate);
        }

        const input_names = try input.columns(db.allocator);
        defer db.allocator.free(input_names);
        const names = try op.arena.allocator().alloc([]const u8, input_names.len);
        for (names, input_names) |*name, column| name.* = executor.bareName(column);
        op.names = names;
        return op;
    }

    pub fn destroy(self: *PolicyOp) void {
        const gpa = self.db.allocator;
        self.results.destroy();
        self.arena.deinit();
        gpa.destroy(self);
    }

    pub fn next(self: *PolicyOp) executor.ExecError!?Row {
        while (try self.input.next()) |next_row| {
            var row = next_row;
            errdefer row.deinit();
            if (try self.isReadable(&row)) return row;
            row.deinit();
        }
        return null;
    }

    fn isReadable(self: *PolicyOp, row: *const Row) executor.EvalError!bool {
        const db = self.db;
        if (db.policy_depth == depth_max) return error.UnsupportedExpression;
        db.policy_depth += 1;
        defer db.policy_depth -= 1;
        const seen: Row = .{
            .columns = self.names,
            .values = row.values,
            .allocator = Allocator.failing,
            .outer = &self.results.scope,
        };
        const gpa = db.allocator;
        const catalog = &db.catalog;
        return try executor.evalCondition(db.io, gpa, self.predicate, &seen, catalog) == true;
    }

    pub fn close(self: *PolicyOp) void {
        self.input.close();
    }

    pub fn columns(self: *PolicyOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return self.input.columns(gpa);
    }

    pub fn iterator(self: *PolicyOp) RowIterator {
        return RowIterator.from(self);
    }
};

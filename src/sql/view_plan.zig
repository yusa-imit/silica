//! The views that a statement reads. Its plan gets the plan of the query of each view in the place
//! of the view, so that the conditions and the joins of the statement can find the rows of the
//! tables behind it.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const ExecError = executor.ExecError;
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const Parser = @import("parser.zig").Parser;
const planner = @import("planner.zig");
const CtePlan = planner.CtePlan;
const LogicalPlan = planner.LogicalPlan;
const PlanNode = planner.PlanNode;
const select_plan = @import("select_plan.zig");
const updatable_view = @import("updatable_view.zig");

/// Puts the queries of the views into a plan. `arena` owns them, as it does the plan.
pub fn expand(db: *Database, arena: *ast.AstArena, plan: *LogicalPlan) EngineError!void {
    const self: Expansion = .{ .db = db, .arena = arena };
    plan.ctes = try self.queries(plan.ctes);
    plan.root = try self.node(plan.root);
}

const Expansion = struct {
    db: *Database,
    arena: *ast.AstArena,

    fn queries(self: *const Expansion, from: []const CtePlan) EngineError![]const CtePlan {
        if (from.len == 0) return from;
        const result = try self.arena.allocator().dupe(CtePlan, from);
        for (result) |*query| {
            query.ctes = try self.queries(query.ctes);
            if (query.change) |change| {
                var own = change.*;
                try expand(self.db, self.arena, &own);
                query.change = try self.arena.create(LogicalPlan, own);
            } else query.plan = try self.node(query.plan);
        }
        return result;
    }

    /// The same node if it reads no view.
    fn node(self: *const Expansion, from: *const PlanNode) EngineError!*const PlanNode {
        switch (from.*) {
            .scan => |*scan| return if (scan.is_view) self.queryOf(scan) else from,
            inline .join, .set_op => |own, tag| {
                const left = try self.node(own.left);
                const right = try self.node(own.right);
                if (left == own.left and right == own.right) return from;
                var copy = own;
                copy.left = left;
                copy.right = right;
                return self.create(@unionInit(PlanNode, @tagName(tag), copy));
            },
            .subquery_scan => |own| {
                var copy = own;
                copy.ctes = try self.queries(own.ctes);
                copy.input = try self.node(own.input);
                return self.create(.{ .subquery_scan = copy });
            },
            .table_function_scan, .values_table_scan, .values, .empty => return from,
            inline else => |own, tag| {
                const input = try self.node(own.input);
                if (input == own.input) return from;
                var copy = own;
                copy.input = input;
                return self.create(@unionInit(PlanNode, @tagName(tag), copy));
            },
        }
    }

    fn create(self: *const Expansion, value: PlanNode) Allocator.Error!*const PlanNode {
        return self.arena.create(PlanNode, value);
    }

    fn queryOf(self: *const Expansion, scan: *const PlanNode.Scan) EngineError!*const PlanNode {
        const db = self.db;
        const gpa = self.arena.allocator();
        if (scan.command) |command| {
            const target = try updatable_view.find(db, self.arena, scan.table);
            if (target == null) return updatable_view.refuse(db, scan.table, command);
        }
        const info = db.catalog.getView(scan.table) catch |err| return Database.catalogError(err);
        defer info.deinit();
        const reader = try db.enterView(scan.table);
        defer db.leaveView(reader);

        // The plan keeps the names.
        const sql = try gpa.dupe(u8, info.sql);
        const names = try gpa.alloc([]const u8, info.column_names.len);
        for (names, info.column_names) |*to, name| to.* = try gpa.dupe(u8, name);
        var parser = Parser.init(db.allocator, sql, self.arena) catch return error.ParseError;
        defer parser.deinit();
        try db.restoreNames(&parser);
        const stmt = (parser.parseStatement() catch return error.ParseError) orelse
            return error.ParseError;
        const query = switch (stmt) {
            .create_view => |create_view| create_view.select,
            .select => |select| select,
            else => return error.ExecutionError,
        };
        const typed = try db.typedQuery(self.arena, .{ .select = query });
        var plan = try db.plainPlan(self.arena, typed);
        if (scan.command) |command| plan.root = try withKeys(self, plan.root, command);
        try expand(db, self.arena, &plan);
        return self.create(.{ .subquery_scan = .{
            .input = plan.root,
            .alias = scan.name(),
            .ctes = plan.ctes,
            .column_names = names,
            .locking_clauses = plan.locking_clauses,
            .view = try gpa.dupe(u8, scan.table),
        } });
    }
};

/// The plan of the query of a view through which a statement changes rows, with the key of each row
/// in one more column.
fn withKeys(
    self: *const Expansion,
    from: *const PlanNode,
    command: ast.PolicyCommand,
) EngineError!*const PlanNode {
    const gpa = self.arena.allocator();
    switch (from.*) {
        .scan => |own| return self.create(.{
            .scan = try select_plan.withKey(gpa, own, command),
        }),
        .filter => |own| {
            var copy = own;
            copy.input = try withKeys(self, own.input, command);
            return self.create(.{ .filter = copy });
        },
        .project => |own| {
            var copy = own;
            copy.input = try withKeys(self, own.input, command);
            const key = try self.arena.create(ast.Expr, .{
                .column_ref = .{ .name = select_plan.row_key },
            });
            copy.columns = try std.mem.concat(gpa, PlanNode.ProjectColumn, &.{
                own.columns, &.{.{ .expr = key }},
            });
            return self.create(.{ .project = copy });
        },
        // SAFETY: `updatable_view.zig` refuses any other query.
        else => unreachable,
    }
}

/// Gives the rows of the query of a view, which reads its tables for the owner of the view.
pub const ViewOp = struct {
    db: *Database,
    input: RowIterator,
    owner: []const u8,

    pub fn next(self: *ViewOp) ExecError!?Row {
        const reader = self.db.acting;
        defer self.db.acting = reader;
        self.db.acting = self.owner;
        return self.input.next();
    }

    pub fn lend(self: *ViewOp) ExecError!?Row {
        const reader = self.db.acting;
        defer self.db.acting = reader;
        self.db.acting = self.owner;
        return self.input.lend();
    }

    pub fn close(self: *ViewOp) void {
        self.input.close();
    }

    pub fn columns(self: *ViewOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return self.input.columns(gpa);
    }

    pub fn iterator(self: *ViewOp) RowIterator {
        return .from(self);
    }
};

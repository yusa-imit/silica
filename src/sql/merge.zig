//! MERGE. Reads the source and the rows of the target, decides what the WHEN clauses do with them,
//! and writes the rows with the functions that INSERT, UPDATE and DELETE use.
//!
//! All is decided before the first row is written. So every expression reads the tables as they
//! were before the statement, as in PostgreSQL.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const engine = @import("engine.zig");
const executor = @import("executor.zig");
const planner = @import("planner.zig");
const policy = @import("policy.zig");

const ChangedRow = Database.ChangedRow;
const Database = engine.Database;
const EngineError = engine.EngineError;
const RowScan = Database.RowScan;
const RowUpdate = Database.RowUpdate;
const Row = executor.Row;
const Value = executor.Value;
const WriteTarget = Database.WriteTarget;

/// Executes the plan of a MERGE, and frees `arena`.
pub fn execute(
    db: *Database,
    arena: *ast.AstArena,
    plan: planner.LogicalPlan,
) EngineError!engine.QueryResult {
    defer {
        arena.deinit();
        db.allocator.destroy(arena);
    }
    try db.checkWriteAllowed();
    const stmt = plan.merge.?;

    const write: policy.Write = .{ .kind = .update, .reads_rows = false };
    const target = try db.writeTarget(arena, stmt.target, write);
    defer target.table.deinit(db.allocator);
    if (target.view != null) return EngineError.ViewNotUpdatable;
    try db.ssiRegisterRead(target.table.data_root_page_id);
    try db.ssiRegisterWrite(target.table.data_root_page_id);

    const table_name = target.table.name;
    const readable = try policy.condition(db, arena, table_name, .select, .existing);
    const inserts = try policy.forWrite(
        db,
        arena,
        table_name,
        .{ .kind = .insert, .reads_rows = false },
    );
    const deletes = try policy.forWrite(
        db,
        arena,
        table_name,
        .{ .kind = .delete, .reads_rows = false },
    );
    var insert_target = target;
    insert_target.row_policies = inserts.new;
    var merge: Merge = .{
        .db = db,
        .arena = arena,
        .stmt = stmt,
        .target = &target,
        .insert_target = &insert_target,
        .readable = readable,
        .delete_policies = deletes.existing,
    };
    try merge.readClauses();
    merge.fireBeforeTriggers();
    try merge.readSource(plan);
    try merge.visitTarget();
    try merge.visitSource();
    try merge.write();
    const count = merge.updates.items.len + merge.deletes.items.len + merge.inserts.items.len;
    return .{ .rows_affected = count, .message = "MERGE" };
}

const Clause = struct {
    match: ast.MergeMatchCondition,
    condition: ?*const ast.Expr,
    action: Action,
};

const Action = union(enum) {
    nothing,
    delete,
    update: struct {
        /// The places of the columns that get a value, and the values.
        columns: []const u16,
        assignments: []const planner.PlanNode.ProjectColumn,
    },
    insert: struct {
        columns: []const u16,
        values: []const *const ast.Expr,
    },
};

const Merge = struct {
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.MergeStmt,
    target: *const WriteTarget,
    /// The same table with the policies for new rows.
    insert_target: *const WriteTarget,
    /// Which rows of the target the policies let the statement read, and which ones delete.
    readable: ?*const ast.Expr,
    delete_policies: []const *const ast.Expr,
    clauses: []const Clause = &.{},
    source: []const []const Value = &.{},
    /// For each row of the source: whether ON is true for some row of the target.
    is_matched: []bool = &.{},
    /// A row of the target, and behind it one of the source.
    pair: Row = undefined,
    updates: std.ArrayList(RowUpdate) = .empty,
    deletes: std.ArrayList(RowScan.StoredEntry) = .empty,
    inserts: std.ArrayList([]Value) = .empty,

    /// Finds the columns that the clauses write. This does not need a row, so a wrong name is an
    /// error for empty tables too.
    fn readClauses(self: *Merge) EngineError!void {
        const gpa = self.arena.allocator();
        const clauses = try gpa.alloc(Clause, self.stmt.when_clauses.len);
        for (clauses, self.stmt.when_clauses) |*clause, when| clause.* = .{
            .match = when.condition,
            .condition = when.extra_cond,
            .action = switch (when.action) {
                .nothing => .nothing,
                .delete => .delete,
                .update => |update| try self.readUpdate(gpa, update.assignments),
                .insert => |insert| .{ .insert = .{
                    .columns = try Database.insertTargets(gpa, self.target, .{
                        .table = self.stmt.target,
                        .columns = insert.columns,
                        .rows = &.{insert.values},
                    }),
                    .values = insert.values,
                } },
            },
        };
        self.clauses = clauses;
    }

    fn readUpdate(
        self: *Merge,
        gpa: Allocator,
        assignments: []const ast.Assignment,
    ) EngineError!Action {
        const names = try gpa.alloc([]const u8, assignments.len);
        const values = try gpa.alloc(planner.PlanNode.ProjectColumn, assignments.len);
        for (names, values, assignments) |*name, *value, assignment| {
            name.* = assignment.column;
            value.* = .{ .expr = assignment.value, .alias = assignment.column };
        }
        return .{ .update = .{
            .columns = try Database.assignedColumns(gpa, self.target, names),
            .assignments = values,
        } };
    }

    fn readSource(self: *Merge, plan: planner.LogicalPlan) EngineError!void {
        const gpa = self.arena.allocator();
        const source = try self.db.readQuery(self.arena, .{
            .root = plan.root,
            .plan_type = .select_query,
            .ctes = plan.ctes,
        });
        self.source = source.rows;
        self.is_matched = try gpa.alloc(bool, source.rows.len);
        @memset(self.is_matched, false);

        const table = self.stmt.target_alias orelse self.stmt.target;
        const names = try gpa.alloc([]const u8, self.target.names.len + source.columns.len);
        for (names[0..self.target.names.len], self.target.names) |*name, column| {
            name.* = try executor.qualifiedName(gpa, table, column);
        }
        @memcpy(names[self.target.names.len..], source.columns);
        self.pair = .{
            .columns = names,
            .values = try gpa.alloc(Value, names.len),
            .allocator = Allocator.failing,
        };
    }

    /// The part of the pair that belongs to the target.
    fn targetRow(self: *const Merge) Row {
        const count = self.target.names.len;
        return .{
            .columns = self.pair.columns[0..count],
            .values = self.pair.values[0..count],
            .allocator = Allocator.failing,
        };
    }

    fn sourceRow(self: *const Merge) Row {
        const count = self.target.names.len;
        return .{
            .columns = self.pair.columns[count..],
            .values = self.pair.values[count..],
            .allocator = Allocator.failing,
        };
    }

    /// Decides what happens to the rows of the target.
    fn visitTarget(self: *Merge) EngineError!void {
        var scan: RowScan = undefined;
        try scan.init(self.db, &self.target.table);
        defer scan.deinit();
        while (try scan.next()) |stored| {
            const scratch = scan.scratch.allocator();
            @memcpy(self.pair.values[0..stored.values.len], stored.values);
            const row = self.targetRow();
            if (self.readable) |condition| {
                if (!try self.db.isTrue(scratch, condition, &row)) continue;
            }
            try self.visitTargetRow(scratch, stored);
        }
    }

    fn visitTargetRow(
        self: *Merge,
        scratch: Allocator,
        stored: RowScan.StoredEntry,
    ) EngineError!void {
        const first = self.target.names.len;
        var is_matched = false;
        var is_changed = false;
        for (self.source, self.is_matched) |source, *is_source_matched| {
            @memcpy(self.pair.values[first..], source);
            if (!try self.db.isTrue(scratch, self.stmt.on, &self.pair)) continue;
            is_matched = true;
            is_source_matched.* = true;
            const action = try self.actionFor(scratch, .matched, &self.pair);
            if (action == .nothing) continue;
            // The result would depend on the order of the rows in the source.
            if (is_changed) return EngineError.CardinalityViolation;
            is_changed = true;
            try self.change(scratch, stored, action, &self.pair);
        }
        if (is_matched) return;
        const row = self.targetRow();
        const action = try self.actionFor(scratch, .not_matched_source, &row);
        try self.change(scratch, stored, action, &row);
    }

    /// Decides what happens to the rows of the source without a partner.
    fn visitSource(self: *Merge) EngineError!void {
        const gpa = self.arena.allocator();
        for (self.source, self.is_matched) |source, is_matched| {
            if (is_matched) continue;
            @memcpy(self.pair.values[self.target.names.len..], source);
            const row = self.sourceRow();
            switch (try self.actionFor(gpa, .not_matched, &row)) {
                .nothing => {},
                .insert => |insert| {
                    const target = self.insert_target;
                    const values =
                        try self.db.evalInsertRow(gpa, target, insert.columns, insert.values, &row);
                    try self.db.checkNewRow(gpa, target, values);
                    try self.inserts.append(gpa, values);
                },
                .update, .delete => unreachable, // The parser refuses them here.
            }
        }
    }

    /// What the first clause does whose condition is true for a row.
    fn actionFor(
        self: *Merge,
        scratch: Allocator,
        match: ast.MergeMatchCondition,
        row: *const Row,
    ) EngineError!Action {
        for (self.clauses) |clause| {
            if (clause.match != match) continue;
            const condition = clause.condition orelse return clause.action;
            if (try self.db.isTrue(scratch, condition, row)) return clause.action;
        }
        return .nothing;
    }

    /// Takes down the change of a row of the target. `row` is what the clause can read.
    fn change(
        self: *Merge,
        scratch: Allocator,
        stored: RowScan.StoredEntry,
        action: Action,
        row: *const Row,
    ) EngineError!void {
        const gpa = self.arena.allocator();
        switch (action) {
            .nothing => {},
            .delete => {
                const policies = self.delete_policies;
                try self.db.checkPolicies(scratch, self.target, policies, stored.values);
                try self.db.lockRow(&self.target.table, stored.key);
                try self.deletes.append(gpa, try stored.dupe(gpa));
            },
            .update => |update| {
                const policies = self.target.conditions;
                try self.db.checkPolicies(scratch, self.target, policies, stored.values);
                try self.db.lockRow(&self.target.table, stored.key);
                const changed = try self.db.updateOf(
                    gpa,
                    self.target,
                    stored,
                    update.assignments,
                    update.columns,
                    row,
                );
                if (self.readable) |condition| {
                    const new_values = changed.new_values;
                    try self.db.checkPolicies(gpa, self.target, &.{condition}, new_values);
                }
                try self.updates.append(gpa, changed);
            },
            .insert => unreachable, // The parser refuses it here.
        }
    }

    fn write(self: *Merge) EngineError!void {
        const db = self.db;
        const gpa = self.arena.allocator();
        try db.deleteRows(&self.target.table, self.deletes.items);
        try db.updateRows(&self.target.table, self.updates.items);
        const written =
            try db.insertRows(self.arena, self.insert_target, self.inserts.items, null);
        assert(written.inserted.len == self.inserts.items.len);
        db.auto_vacuum.recordModification(
            self.target.table.name,
            self.inserts.items.len,
            self.updates.items.len,
            self.deletes.items.len,
        ) catch {};

        const deleted = try Database.deletedRows(gpa, self.deletes.items);
        const updated = try Database.updatedRows(gpa, self.updates.items);
        db.fireAfterTriggers(self.target, .insert, written.inserted, null);
        db.fireAfterTriggers(self.target, .update, updated, try self.updatedColumns(gpa));
        db.fireAfterTriggers(self.target, .delete, deleted, null);
    }

    fn fireBeforeTriggers(self: *Merge) void {
        const table = self.target.table.name;
        for ([_]ast.TriggerEvent{ .insert, .update, .delete }) |event| {
            for (self.clauses) |clause| {
                const clause_event: ast.TriggerEvent = switch (clause.action) {
                    .nothing => continue,
                    .insert => .insert,
                    .update => .update,
                    .delete => .delete,
                };
                if (clause_event != event) continue;
                self.db.fireTriggers(table, event, .before, 1, null, false, null);
                break;
            }
        }
    }

    /// The columns that some clause updates, for the triggers.
    fn updatedColumns(self: *Merge, gpa: Allocator) Allocator.Error![]const []const u8 {
        var names: std.ArrayList([]const u8) = .empty;
        for (self.clauses) |clause| if (clause.action == .update) {
            for (clause.action.update.columns) |column| {
                try names.append(gpa, self.target.names[column]);
            }
        };
        return names.items;
    }
};

//! MERGE. Reads the source and the rows of the target, decides what the WHEN clauses do with them,
//! and writes the rows with the functions that INSERT, UPDATE and DELETE use.
//!
//! All is decided before the first row is written. So every expression reads the tables as they
//! were before the statement, as in PostgreSQL.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const changed_rows = @import("changed_rows.zig");
const engine = @import("engine.zig");
const executor = @import("executor.zig");
const planner = @import("planner.zig");
const policy = @import("policy.zig");
const sequence = @import("sequence.zig");
const trigger = @import("trigger.zig");
const Triggers = trigger.Triggers;

const ChangedRow = trigger.ChangedRow;
const Database = engine.Database;
const EngineError = engine.EngineError;
const RowScan = Database.RowScan;
const RowUpdate = Database.RowUpdate;
const Row = executor.Row;
const Value = executor.Value;
const WriteTarget = Database.WriteTarget;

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
        overriding: ast.Overriding,
        values: []const *const ast.Expr,
    },
};

/// What a MERGE does. `change.zig` calls the functions in their order.
pub const Merge = struct {
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.MergeStmt,
    target: *const WriteTarget,
    /// The same table with the policies for new rows.
    insert_target: WriteTarget,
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
    inserts: std.ArrayList(ChangedRow) = .empty,
    /// The rows that the statement changes. Null without other changes in it.
    taken: ?*changed_rows.Taken = null,

    pub fn init(
        self: *Merge,
        db: *Database,
        arena: *ast.AstArena,
        stmt: *const ast.MergeStmt,
        target: *const WriteTarget,
    ) EngineError!void {
        if (target.view != null) {
            const text = "MERGE cannot change the view \"{s}\"";
            const args = .{stmt.target};
            return db.failAs("0A000", EngineError.ViewNotUpdatable, stmt.target, text, args);
        }
        const name = target.table.name;
        const inserts =
            try policy.forWrite(db, arena, name, .{ .kind = .insert, .reads_rows = false });
        const deletes =
            try policy.forWrite(db, arena, name, .{ .kind = .delete, .reads_rows = false });
        self.* = .{
            .db = db,
            .arena = arena,
            .stmt = stmt,
            .target = target,
            .insert_target = target.*,
            .readable = try policy.condition(db, arena, name, .select, .existing),
            .delete_policies = deletes.existing,
        };
        self.insert_target.row_policies = inserts.new;
        try self.readClauses();
    }

    /// Decides what happens to each row. `source` is the plan for the rows of the source.
    pub fn decide(
        self: *Merge,
        source: *const planner.PlanNode,
        ops: *const engine.OperatorChain,
        taken: ?*changed_rows.Taken,
    ) EngineError!void {
        self.taken = taken;
        try self.readSource(source, ops);
        try self.visitTarget();
        try self.visitSource();
    }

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
                .insert => |*insert| try self.readInsert(gpa, insert),
            },
        };
        self.clauses = clauses;
    }

    fn readInsert(self: *Merge, gpa: Allocator, insert: *const ast.MergeInsert) EngineError!Action {
        const db = self.db;
        const columns =
            try db.insertTargets(gpa, self.target, insert.columns, insert.values.len);
        var target = self.insert_target;
        target.overriding = insert.overriding;
        try sequence.checkInserted(db, &target, columns, &.{insert.values}, false);
        return .{ .insert = .{
            .columns = columns,
            .overriding = insert.overriding,
            .values = insert.values,
        } };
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
        const columns = try self.db.assignedColumns(gpa, self.target, names);
        for (columns, assignments) |index, assignment| {
            try sequence.checkAssigned(self.db, &self.target.table, index, assignment.value);
        }
        return .{ .update = .{ .columns = columns, .assignments = values } };
    }

    fn readSource(
        self: *Merge,
        plan: *const planner.PlanNode,
        ops: *const engine.OperatorChain,
    ) EngineError!void {
        const gpa = self.arena.allocator();
        const query: planner.LogicalPlan = .{ .root = plan, .plan_type = .select_query };
        const source = try self.db.readQuery(self.arena, query, ops);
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
            .outer = ops.outer_row,
        };
    }

    /// The part of the pair that belongs to the target.
    fn targetRow(self: *const Merge) Row {
        const count = self.target.names.len;
        return .{
            .columns = self.pair.columns[0..count],
            .values = self.pair.values[0..count],
            .allocator = Allocator.failing,
            .outer = self.pair.outer,
        };
    }

    fn sourceRow(self: *const Merge) Row {
        const count = self.target.names.len;
        return .{
            .columns = self.pair.columns[count..],
            .values = self.pair.values[count..],
            .allocator = Allocator.failing,
            .outer = self.pair.outer,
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
            var row = self.targetRow();
            row.outer = null; // A policy does not read the queries of WITH.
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
            if (is_changed) {
                const text = "MERGE would change a row of \"{s}\" twice, because more than one " ++
                    "row of the source matches it";
                return self.db.fail(EngineError.CardinalityViolation, "", text, .{
                    self.target.named,
                });
            }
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
                    const target = &self.insert_target;
                    target.overriding = insert.overriding;
                    const values =
                        try self.db.evalInsertRow(gpa, target, insert.columns, insert.values, &row);
                    try self.db.checkNewRow(gpa, target, values);
                    try self.inserts.append(gpa, .{ .old = null, .new = values });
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
        if (action != .nothing) try self.take(stored.key);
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

    /// Takes down that the statement changes a row of the target.
    fn take(self: *Merge, key: []const u8) EngineError!void {
        const taken = self.taken orelse return;
        const place: changed_rows.RowPlace = .of(&self.target.table, key);
        if (!(try taken.getOrPut(self.db.allocator, place)).found_existing) return;
        const text = "MERGE command cannot affect row a second time";
        return self.db.fail(EngineError.CardinalityViolation, "", text, .{});
    }

    /// What `decide` has found, for the triggers before the rows are written.
    pub fn changes(self: *Merge) Allocator.Error![]const ChangedRow {
        const gpa = self.arena.allocator();
        return std.mem.concat(gpa, ChangedRow, &.{
            try Database.deletedRows(gpa, self.deletes.items),
            try Database.updatedRows(gpa, self.updates.items),
            self.inserts.items,
        });
    }

    /// Writes the rows, and returns what became of them. `has_fired` is whether a trigger can have
    /// written to them after they were read.
    pub fn write(
        self: *Merge,
        triggers: *const Triggers,
        has_fired: bool,
    ) EngineError![]const ChangedRow {
        const db = self.db;
        const gpa = self.arena.allocator();
        const table = &self.target.table;
        if (has_fired) {
            for (self.deletes.items) |row| try db.checkUnchanged(table, row.key, row.data);
            for (self.updates.items) |row| try db.checkUnchanged(table, row.key, row.old_data);
        }
        try db.deleteRows(table, self.deletes.items);
        try db.updateRows(table, self.updates.items);
        const inserts = self.inserts.items;
        const inserted =
            try db.insertRows(self.arena, &self.insert_target, inserts, null, triggers);
        return std.mem.concat(gpa, ChangedRow, &.{
            try Database.deletedRows(gpa, self.deletes.items),
            try Database.updatedRows(gpa, self.updates.items),
            inserted,
        });
    }

    /// What the clauses can do. An UPDATE counts for all columns that one of them sets.
    pub fn events(self: *Merge) Allocator.Error!trigger.Events {
        var result: trigger.Events = .{};
        var names: std.ArrayList([]const u8) = .empty;
        for (self.clauses) |clause| switch (clause.action) {
            .nothing => {},
            .insert => result.insert = true,
            .delete => result.delete = true,
            .update => |update| {
                for (update.columns) |column| {
                    try names.append(self.arena.allocator(), self.target.names[column]);
                }
                result.update = names.items;
            },
        };
        return result;
    }
};

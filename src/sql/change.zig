//! Runs the statements that change tables: INSERT, UPDATE, DELETE and MERGE, alone or in WITH.
//!
//! A change goes in four steps. It begins with the BEFORE triggers for the statement. Then it
//! decides: it finds its rows, computes the new values and checks them. Then it writes, after the
//! BEFORE triggers for the rows. At last it looks after the foreign keys and fires the AFTER
//! triggers.
//!
//! All changes of a statement take each step before the first of them takes the next one. So every
//! part of the statement reads the tables as they were before it, as in PostgreSQL, and only
//! RETURNING tells one part what another does.
//!
//! The order in which they decide matters when two of them want the same row: the first one gets
//! it, and the others leave it out. A change in WITH comes when another part needs its rows. Those
//! that nobody asks for come after the statement itself, the last one first. That is the order of
//! PostgreSQL too.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const cascade = @import("cascade.zig");
const changed_rows = @import("changed_rows.zig");
const ChangedRows = changed_rows.ChangedRows;
const engine = @import("engine.zig");
const executor = @import("executor.zig");
const merge_mod = @import("merge.zig");
const planner = @import("planner.zig");
const policy = @import("policy.zig");
const query_once = @import("query_once.zig");
const sequence = @import("sequence.zig");
const trigger = @import("trigger.zig");
const TableInfo = @import("catalog.zig").TableInfo;
const with_query = @import("with_query.zig");

const ChangedRow = trigger.ChangedRow;
const CommonTable = with_query.CommonTable;
const Database = engine.Database;
const EngineError = engine.EngineError;
const LogicalPlan = planner.LogicalPlan;
const MaterializedOp = executor.MaterializedOp;
const OperatorChain = engine.OperatorChain;
const PlanNode = planner.PlanNode;
const Row = executor.Row;
const RowScan = Database.RowScan;
const RowUpdate = Database.RowUpdate;
const Triggers = trigger.Triggers;
const Value = executor.Value;
const WriteTarget = Database.WriteTarget;

/// Runs a statement that changes tables, itself or in its WITH, and frees `arena`.
pub fn execute(
    db: *Database,
    arena: *ast.AstArena,
    plan: LogicalPlan,
) EngineError!engine.QueryResult {
    defer {
        arena.deinit();
        db.allocator.destroy(arena);
    }
    try db.checkWriteAllowed();
    const ops = try db.allocator.create(OperatorChain);
    ops.* = .{};
    defer ops.deinit(db.allocator);
    if (query_once.hasQueries(LogicalPlan, plan)) try db.keepResults(ops);
    var statement: Statement = .{ .db = db, .arena = arena, .ops = ops };
    defer statement.deinit();
    return statement.run(plan);
}

const Statement = struct {
    db: *Database,
    arena: *ast.AstArena,
    /// Has the tables of WITH.
    ops: *OperatorChain,
    /// The changes in WITH, in the places that they have there. Null for a query.
    parts: []?Part = &.{},
    /// Those that have decided, in the order in which they write.
    changes: std.ArrayList(*Change) = .empty,
    /// The rows of these. Null if there is one change alone.
    taken: ?changed_rows.Taken = null,
    /// The tables of all targets.
    tables: std.ArrayList(TableInfo) = .empty,
    /// Whether a trigger has run since the first change decided. It can have written to a row that
    /// a change has read.
    has_fired: bool = false,

    const Part = struct {
        change: *Change,
        /// Gives the rows of RETURNING to the rest of the statement.
        table: *CommonTable = undefined,
        has_begun: bool = false,
        has_decided: bool = false,
    };

    fn deinit(self: *Statement) void {
        const gpa = self.db.allocator;
        for (self.changes.items) |change| change.discardReturned();
        for (self.tables.items) |table| table.deinit(gpa);
        if (self.taken) |*taken| taken.deinit(gpa);
    }

    fn run(self: *Statement, plan: LogicalPlan) EngineError!engine.QueryResult {
        const main: ?*Change = if (plan.plan_type == .select_query) null else try self.add(plan);
        try self.addParts(plan.ctes);
        try self.begin(main, plan.changes_read);
        try self.openWith(plan.ctes);

        for (plan.changes_read) |place| try self.decidePart(place);
        const change = main orelse {
            self.ops.locking_clauses = plan.locking_clauses;
            const rows = try self.db.materializePlan(plan.root, self.ops, null, &.{});
            errdefer {
                rows.close();
                self.db.allocator.destroy(rows);
            }
            try self.finish();
            return self.result("", 0, rows);
        };
        try self.decide(change, self.ops);
        try self.finish();
        const count = change.rows.len;
        const message = switch (plan.plan_type) {
            .insert => "INSERT",
            .update => "UPDATE",
            .delete => "DELETE",
            .merge => "MERGE",
            else => unreachable, // SAFETY: `begin` has taken it.
        };
        if (plan.returning == null) return .{ .rows_affected = count, .message = message };
        return self.result(message, count, try change.takeReturned());
    }

    fn result(
        self: *Statement,
        message: []const u8,
        count: usize,
        /// Belongs to the result.
        rows: *MaterializedOp,
    ) EngineError!engine.QueryResult {
        const ops = self.db.allocator.create(OperatorChain) catch |err| {
            rows.close();
            self.db.allocator.destroy(rows);
            return err;
        };
        ops.* = .{ .materialized = rows };
        return .{
            .rows = rows.iterator(),
            .rows_affected = count,
            .message = message,
            ._ops = ops,
        };
    }

    fn add(self: *Statement, plan: LogicalPlan) Allocator.Error!*Change {
        const change = try self.arena.allocator().create(Change);
        change.* = .{ .statement = self, .plan = plan };
        return change;
    }

    fn addParts(self: *Statement, ctes: []const planner.CtePlan) Allocator.Error!void {
        self.parts = try self.arena.allocator().alloc(?Part, ctes.len);
        @memset(self.parts, null);
        for (self.parts, ctes) |*part, cte| {
            const plan = cte.change orelse continue;
            part.* = .{ .change = try self.add(plan.*) };
            self.taken = .empty;
        }
    }

    /// Lets all changes begin, before anything reads a table: first the statement itself and what
    /// it reads.
    fn begin(self: *Statement, main: ?*Change, changes_read: []const usize) EngineError!void {
        if (main) |change| try change.begin();
        for (changes_read) |place| try self.beginPart(place);
        var place = self.parts.len;
        while (place > 0) {
            place -= 1;
            try self.beginPart(place);
        }
    }

    fn beginPart(self: *Statement, place: usize) EngineError!void {
        const part = &(self.parts[place] orelse return);
        if (part.has_begun) return;
        part.has_begun = true;
        try part.change.begin();
        for (part.change.plan.changes_read) |other| {
            assert(other < place);
            try self.beginPart(other);
        }
    }

    /// Lets the statement read the queries of its WITH.
    fn openWith(self: *Statement, ctes: []const planner.CtePlan) EngineError!void {
        const gpa = self.db.allocator;
        const arena = self.arena.allocator();
        for (ctes, self.parts, 0..) |cte, *maybe_part, i| {
            const part = &(maybe_part.* orelse {
                try self.db.openCommonTables(ctes[i..][0..1], self.ops);
                continue;
            });
            part.change.ops = try self.db.childChain(self.ops);
            const columns = try planner.planColumns(arena, cte.plan);
            const names = try arena.alloc([]const u8, columns.len);
            for (names, columns) |*name, column| name.* = column.column;
            part.table = try .create(gpa, cte, names, self.ops);
            errdefer part.table.destroy();
            try self.ops.common_tables.append(gpa, part.table);
            self.ops.common = part.table;
            self.ops.outer_row = &part.table.scope;
        }
    }

    /// Lets the change at a place of WITH decide, unless it has already. First come those that it
    /// reads.
    fn decidePart(self: *Statement, place: usize) EngineError!void {
        const part = &(self.parts[place] orelse return);
        if (part.has_decided) return;
        part.has_decided = true;
        const change = part.change;
        for (change.plan.changes_read) |other| try self.decidePart(other);
        try self.db.openCommonTables(change.plan.ctes, change.ops);
        try self.decide(change, change.ops);
        const returned = change.returned orelse return;
        change.returned = null;
        try part.table.give(returned);
    }

    /// `ops` has the queries of WITH that the change can read.
    fn decide(self: *Statement, change: *Change, ops: *OperatorChain) EngineError!void {
        change.ops = ops;
        change.target.scope = ops.outer_row;
        errdefer change.discardReturned();
        try change.decide();
        try self.changes.append(self.arena.allocator(), change);
    }

    /// Lets the rest of the changes decide, and does what all have decided.
    fn finish(self: *Statement) EngineError!void {
        var place = self.parts.len;
        while (place > 0) {
            place -= 1;
            try self.decidePart(place);
        }
        for (self.changes.items) |change| try change.write();
        for (self.changes.items) |change| {
            try cascade.finish(&change.target.table, &change.triggers, change.rows);
        }
    }

    fn openTarget(
        self: *Statement,
        name: []const u8,
        write: policy.Write,
    ) EngineError!WriteTarget {
        try self.tables.ensureUnusedCapacity(self.arena.allocator(), 1);
        const target = try self.db.writeTarget(self.arena, name, write);
        self.tables.appendAssumeCapacity(target.table);
        return target;
    }
};

/// One INSERT, UPDATE, DELETE or MERGE.
const Change = struct {
    statement: *Statement,
    plan: LogicalPlan,
    ops: *OperatorChain = undefined,
    target: WriteTarget = undefined,
    triggers: Triggers = undefined,
    work: Work = undefined,
    /// What became of each row, once `write` has run.
    rows: []const ChangedRow = &.{},
    /// What RETURNING gives. The allocator of the database owns it.
    returned: ?[]const []Value = null,
    has_returned: bool = false,

    const Work = union(enum) {
        insert: []const ChangedRow,
        update: struct {
            /// The columns that SET names, in its order.
            columns: []const u16,
            rows: []const RowUpdate = &.{},
        },
        delete: []const RowScan.StoredEntry,
        merge: merge_mod.Merge,
    };

    /// Looks at the table, and fires the triggers that come before the statement finds its rows.
    fn begin(self: *Change) EngineError!void {
        const events = switch (self.plan.plan_type) {
            .insert => try self.beginInsert(self.plan.root.values),
            .update => try self.beginUpdate(self.plan.root.project),
            .delete => try self.beginDelete(),
            .merge => try self.beginMerge(self.plan.merge.?),
            else => return EngineError.ExecutionError,
        };
        const statement = self.statement;
        self.triggers = try .load(statement.db, statement.arena, &self.target, events);
        try self.triggers.beforeStatement();
    }

    fn decide(self: *Change) EngineError!void {
        switch (self.work) {
            .insert => try self.decideInsert(self.plan.root.values),
            .update => try self.decideUpdate(self.plan.root.project),
            .delete => try self.decideDelete(),
            .merge => |*merge| {
                const taken = if (self.statement.taken) |*taken| taken else null;
                try merge.decide(self.plan.root, self.ops, taken);
            },
        }
    }

    /// Does what has been decided. It can be done again after the statement has gone back to a
    /// savepoint.
    fn write(self: *Change) EngineError!void {
        const db = self.statement.db;
        const arena = self.statement.arena;
        const gpa = arena.allocator();
        const table = &self.target.table;
        switch (self.work) {
            .insert => |rows| {
                try self.fireBefore(rows);
                const clause = self.plan.root.values.on_conflict;
                self.rows =
                    try db.insertRows(arena, &self.target, rows, clause, &self.triggers);
                if (!self.has_returned) try self.returnNewRows(self.rows);
            },
            .update => |update| {
                self.rows = try Database.updatedRows(gpa, update.rows);
                try self.fireBefore(self.rows);
                if (self.statement.has_fired) for (update.rows) |row| {
                    try db.checkUnchanged(table, row.key, row.old_data);
                };
                try db.updateRows(table, update.rows);
            },
            .delete => |deletes| {
                self.rows = try Database.deletedRows(gpa, deletes);
                try self.fireBefore(self.rows);
                if (self.statement.has_fired) for (deletes) |stored| {
                    try db.checkUnchanged(table, stored.key, stored.data);
                };
                try db.deleteRows(table, deletes);
            },
            .merge => |*merge| {
                try self.fireBefore(try merge.changes());
                self.rows = try merge.write(&self.triggers, self.statement.has_fired);
            },
        }
    }

    fn fireBefore(self: *Change, rows: []const ChangedRow) EngineError!void {
        if (try self.triggers.beforeRows(rows)) self.statement.has_fired = true;
    }

    // ── INSERT ──

    fn beginInsert(self: *Change, insert: PlanNode.Values) EngineError!trigger.Events {
        self.target = try self.statement.openTarget(insert.table, .{
            .kind = .insert,
            .reads_rows = insert.returning != null,
        });
        self.target.overriding = insert.overriding;
        self.work = .{ .insert = &.{} };
        const clause = insert.on_conflict orelse return .{ .insert = true };
        const db = self.statement.db;
        try db.checkConflictTarget(&self.target.table, clause.conflict_target);
        return .{ .insert = true, .update = try self.updatedOnConflict(clause) };
    }

    fn decideInsert(self: *Change, insert: PlanNode.Values) EngineError!void {
        const rows = try self.newRows(insert);
        self.work = .{ .insert = rows };
        if (insert.on_conflict == null) {
            try self.returnNewRows(rows);
        } else if (self.statement.taken != null) {
            try self.tryInsert();
        }
    }

    /// What ON CONFLICT makes of the new rows shows when they are written. If another part of the
    /// statement waits for the answer, they are written for that, and then it is all taken back.
    fn tryInsert(self: *Change) EngineError!void {
        const db = self.statement.db;
        const savepoint = try db.newSavepoint();
        for (self.statement.changes.items) |before| try before.write();
        try self.write();
        const taken = &self.statement.taken.?;
        for (self.rows) |row| {
            if (row.old == null) continue;
            const entry = try taken.getOrPut(db.allocator, .of(&self.target.table, row.key));
            // `insertRows` refuses to change a row twice, also one that another change has written.
            assert(!entry.found_existing);
        }
        try db.takeBackTo(savepoint);
        db.endSavepoint(savepoint);
    }

    /// The rows that INSERT writes. All are there before the first is written: a query in them
    /// does not see the rows of this statement.
    fn newRows(self: *Change, insert: PlanNode.Values) EngineError![]ChangedRow {
        const db = self.statement.db;
        const arena = self.statement.arena;
        const gpa = arena.allocator();
        const found: Database.QueryRows = if (insert.query) |query|
            try db.readSelect(arena, query, self.ops)
        else
            .{ .columns = &.{}, .rows = &.{} };
        const target = &self.target;
        const width = if (insert.query != null) found.columns.len else insert.rows[0].len;
        const targets = try db.insertTargets(gpa, target, insert.columns, width);
        try sequence.checkInserted(db, target, targets, insert.rows, insert.query != null);
        const rows = try gpa.alloc(ChangedRow, insert.rows.len + found.rows.len);
        const no_columns: Row = .{
            .columns = &.{},
            .values = &.{},
            .allocator = Allocator.failing,
            .outer = self.ops.outer_row,
        };
        for (rows[0..insert.rows.len], insert.rows) |*row, exprs| {
            const values = try db.evalInsertRow(gpa, target, targets, exprs, &no_columns);
            row.* = .{ .old = null, .new = values };
        }
        for (rows[insert.rows.len..], found.rows) |*row, own| {
            if (own.len != targets.len) return db.wrongWidth(own.len, targets.len);
            const given = try gpa.alloc(?Value, target.table.columns.len);
            @memset(given, null);
            for (own, targets) |value, index| {
                if (target.takesValueOf(index)) given[index] = value;
            }
            row.* = .{ .old = null, .new = try db.wholeRow(gpa, target, given) };
        }
        for (rows) |row| try db.checkNewRow(gpa, target, row.new.?);
        return rows;
    }

    /// The columns of the table that ON CONFLICT DO UPDATE sets, or null if it updates nothing.
    fn updatedOnConflict(
        self: *Change,
        clause: *const ast.OnConflictClause,
    ) EngineError!?[]const []const u8 {
        if (clause.action == .nothing) return null;
        const arena = self.statement.arena.allocator();
        const names = try arena.alloc([]const u8, clause.assignments.len);
        for (names, clause.assignments) |*name, assignment| name.* = assignment.column;
        const db = self.statement.db;
        const columns = try db.assignedColumns(arena, &self.target, names);
        for (columns, clause.assignments) |index, assignment| {
            try sequence.checkAssigned(db, &self.target.table, index, assignment.value);
        }
        for (names, columns) |*name, index| name.* = self.target.names[index];
        return names;
    }

    // ── UPDATE and DELETE ──

    /// The columns of `set` are the assignments.
    fn beginUpdate(self: *Change, set: PlanNode.Project) EngineError!trigger.Events {
        const gpa = self.statement.arena.allocator();
        self.target = try self.openChanged(.{
            .kind = .update,
            .reads_rows = set.input.* != .scan or self.plan.returning != null or
                policy.readsColumn(set.columns),
        });
        const names = try gpa.alloc([]const u8, set.columns.len);
        for (names, set.columns) |*name, assignment| {
            name.* = assignment.alias orelse return EngineError.ExecutionError;
        }
        const db = self.statement.db;
        const columns = try db.assignedColumns(gpa, &self.target, names);
        for (columns, set.columns) |index, assignment| {
            try sequence.checkAssigned(db, &self.target.table, index, assignment.expr);
        }
        for (names, columns) |*name, index| name.* = self.target.names[index];
        self.work = .{ .update = .{ .columns = columns } };
        return .{ .update = names };
    }

    fn decideUpdate(self: *Change, set: PlanNode.Project) EngineError!void {
        const db = self.statement.db;
        const gpa = self.statement.arena.allocator();
        const columns = self.work.update.columns;
        var updates: std.ArrayList(RowUpdate) = .empty;
        var shown: std.ArrayList(Row) = .empty;
        var rows: ChangedRows = undefined;
        try self.findRows(&rows, set.input);
        defer rows.deinit();
        while (try rows.next()) |found| {
            const target = &self.target;
            const update =
                try db.updateOf(gpa, target, found.stored, set.columns, columns, &found.row);
            try updates.append(gpa, update);
            if (self.plan.returning == null) continue;
            try shown.append(gpa, try rows.after(gpa, update.new_values));
        }
        self.work.update.rows = updates.items;
        try self.returnRows(shown.items);
    }

    fn beginDelete(self: *Change) EngineError!trigger.Events {
        self.target = try self.openChanged(.{
            .kind = .delete,
            .reads_rows = self.plan.root.* != .scan or self.plan.returning != null,
        });
        self.work = .{ .delete = &.{} };
        return .{ .delete = true };
    }

    fn decideDelete(self: *Change) EngineError!void {
        const gpa = self.statement.arena.allocator();
        var deletes: std.ArrayList(RowScan.StoredEntry) = .empty;
        var shown: std.ArrayList(Row) = .empty;
        var rows: ChangedRows = undefined;
        try self.findRows(&rows, self.plan.root);
        defer rows.deinit();
        while (try rows.next()) |found| {
            const stored = try found.stored.dupe(gpa);
            try deletes.append(gpa, stored);
            if (self.plan.returning == null) continue;
            try shown.append(gpa, try rows.after(gpa, stored.values));
        }
        self.work = .{ .delete = deletes.items };
        try self.returnRows(shown.items);
    }

    fn openChanged(self: *Change, write_policy: policy.Write) EngineError!WriteTarget {
        const named = self.plan.target.?;
        const target = try self.statement.openTarget(named.table, write_policy);
        if (target.view == null or !named.is_joined) return target;
        const text = "a statement with other tables beside it cannot change the view \"{s}\"";
        const db = self.statement.db;
        return db.failAs("0A000", EngineError.ViewNotUpdatable, named.table, text, .{named.table});
    }

    /// Finds the rows that an UPDATE or a DELETE changes. Nothing is written before the last one.
    fn findRows(self: *Change, rows: *ChangedRows, plan: *const PlanNode) EngineError!void {
        const statement = self.statement;
        const taken = if (statement.taken) |*taken| taken else null;
        try rows.init(statement.db, &self.target, .{
            .plan = plan,
            .is_joined = self.plan.target.?.is_joined,
            .ops = self.ops,
        }, taken);
    }

    // ── MERGE ──

    fn beginMerge(self: *Change, stmt: *const ast.MergeStmt) EngineError!trigger.Events {
        const statement = self.statement;
        self.target = try statement.openTarget(stmt.target, .{
            .kind = .update,
            .reads_rows = false,
        });
        self.work = .{ .merge = undefined };
        try self.work.merge.init(statement.db, statement.arena, stmt, &self.target);
        return self.work.merge.events();
    }

    // ── RETURNING ──

    fn returnNewRows(self: *Change, rows: []const ChangedRow) EngineError!void {
        if (self.plan.returning == null) return;
        const gpa = self.statement.arena.allocator();
        const shown = try gpa.alloc(Row, rows.len);
        for (shown, rows) |*to, row| {
            to.* = try self.statement.db.namedRow(gpa, &self.target, row.new.?);
        }
        try self.returnRows(shown);
    }

    /// Computes what RETURNING gives for `rows`.
    fn returnRows(self: *Change, rows: []const Row) EngineError!void {
        const returning = self.plan.returning orelse return;
        assert(!self.has_returned);
        const gpa = self.statement.db.allocator;
        const width = try self.returningWidth(returning);
        const results = try gpa.alloc([]Value, rows.len);
        var count: usize = 0;
        errdefer {
            for (results[0..count]) |values| freeValues(gpa, values);
            gpa.free(results);
        }
        for (rows) |*row| {
            results[count] = try self.returningRow(returning, row, width);
            count += 1;
        }
        self.returned = results;
        self.has_returned = true;
    }

    fn returningWidth(self: *Change, returning: []const ast.ResultColumn) EngineError!usize {
        var width: usize = 0;
        for (returning) |item| switch (item) {
            .all_columns, .table_all_columns => width += self.target.columns.len,
            .expr => width += 1,
        };
        return width;
    }

    fn returningRow(
        self: *Change,
        returning: []const ast.ResultColumn,
        row: *const Row,
        width: usize,
    ) EngineError![]Value {
        const db = self.statement.db;
        const gpa = db.allocator;
        const values = try gpa.alloc(Value, width);
        @memset(values, .null_value);
        errdefer freeValues(gpa, values);
        var count: usize = 0;
        for (returning) |item| switch (item) {
            .all_columns, .table_all_columns => for (row.values) |value| {
                values[count] = try value.dupe(gpa);
                count += 1;
            },
            .expr => |expr| {
                values[count] = try db.valueOf(gpa, expr.value, row);
                count += 1;
            },
        };
        assert(count == width);
        return values;
    }

    /// The rows of RETURNING with the names of their columns. The caller owns them.
    fn takeReturned(self: *Change) EngineError!*MaterializedOp {
        const gpa = self.statement.db.allocator;
        var names: std.ArrayList([]const u8) = .empty;
        errdefer {
            for (names.items) |name| gpa.free(name);
            names.deinit(gpa);
        }
        for (self.plan.returning.?) |item| switch (item) {
            .all_columns, .table_all_columns => for (self.target.columns) |column| {
                try addName(gpa, &names, column.name);
            },
            .expr => |expr| {
                try addName(gpa, &names, expr.alias orelse ast.outputName(expr.value));
            },
        };
        const op = try gpa.create(MaterializedOp);
        errdefer gpa.destroy(op);
        op.* = .init(gpa, try names.toOwnedSlice(gpa), self.returned.?);
        self.returned = null;
        return op;
    }

    fn addName(
        gpa: Allocator,
        names: *std.ArrayList([]const u8),
        name: []const u8,
    ) Allocator.Error!void {
        try names.ensureUnusedCapacity(gpa, 1);
        names.appendAssumeCapacity(try gpa.dupe(u8, name));
    }

    fn discardReturned(self: *Change) void {
        const gpa = self.statement.db.allocator;
        const rows = self.returned orelse return;
        for (rows) |values| freeValues(gpa, values);
        gpa.free(rows);
        self.returned = null;
    }
};

fn freeValues(gpa: Allocator, values: []Value) void {
    for (values) |value| value.free(gpa);
    gpa.free(values);
}

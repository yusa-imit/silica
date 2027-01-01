//! Runs the statements that change tables: INSERT, UPDATE, DELETE and MERGE, alone or in WITH.
//!
//! A change begins with the BEFORE triggers for the statement. Then it finds its rows, computes the
//! new values and gives them to a `RowWriter`. When all changes of the statement are written, each
//! of them looks after its foreign keys and fires its AFTER triggers.
//!
//! Every part of the statement reads the tables as they were before it, as in PostgreSQL, and only
//! RETURNING tells one part what another does. Where one part, a function or a trigger can write
//! while another part still reads, the statement is frozen for that (`inside.zig`).
//!
//! The order of the changes matters when two of them want the same row: the first one gets it, and
//! the others leave it out. A change in WITH comes when another part needs its rows. Those that
//! nobody asks for come after the statement itself, the last one first. That is the order of
//! PostgreSQL too.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const cascade = @import("cascade.zig");
const changed_rows = @import("changed_rows.zig");
const ChangedRows = changed_rows.ChangedRows;
const TargetRows = changed_rows.TargetRows;
const engine = @import("engine.zig");
const exclusion = @import("exclusion.zig");
const executor = @import("executor.zig");
const explain = @import("explain.zig");
const explain_plan = @import("explain_plan.zig");
const Origin = @import("hidden_column.zig").Origin;
const inside = @import("inside.zig");
const instead_of = @import("instead_of.zig");
const interrupt = @import("interrupt.zig");
const materialized_view = @import("materialized_view.zig");
const merge_mod = @import("merge.zig");
const planner = @import("planner.zig");
const policy = @import("policy.zig");
const query_once = @import("query_once.zig");
const RowWriter = @import("row_writer.zig").RowWriter;
const sequence = @import("sequence.zig");
const trigger = @import("trigger.zig");
const TableInfo = @import("catalog.zig").TableInfo;
const updatable_view = @import("updatable_view.zig");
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
const Triggers = trigger.Triggers;
const UpdatableView = updatable_view.UpdatableView;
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
    return run(db, arena, &plan);
}

/// As `execute`, without an end for `arena`. For EXPLAIN without ANALYZE, nothing changes.
pub fn run(
    db: *Database,
    arena: *ast.AstArena,
    plan: *const LogicalPlan,
) EngineError!engine.QueryResult {
    const ops = try db.allocator.create(OperatorChain);
    ops.* = .{};
    defer ops.deinit(db.allocator);
    const has_queries = query_once.hasQueries(LogicalPlan, plan.*);
    if (has_queries) try db.keepResults(ops);
    var statement: Statement = .{
        .db = db,
        .arena = arena,
        .plan = plan,
        .has_queries = has_queries,
        .ops = ops,
    };
    defer statement.deinit();
    return statement.run();
}

const Statement = struct {
    db: *Database,
    arena: *ast.AstArena,
    plan: *const LogicalPlan,
    /// Whether an expression has a query.
    has_queries: bool,
    /// Has the tables of WITH.
    ops: *OperatorChain,
    /// The changes in WITH, in the places that they have there. Null for a query.
    parts: []?Part = &.{},
    /// Those that have begun, and those that have written, each in their order.
    begun: std.ArrayList(*Change) = .empty,
    changes: std.ArrayList(*Change) = .empty,
    /// The rows of these. Null if there is one change alone.
    taken: ?changed_rows.Taken = null,
    /// The tables of all targets.
    tables: std.ArrayList(TableInfo) = .empty,
    frozen: ?inside.Frozen = null,

    const Part = struct {
        change: *Change,
        /// Gives the rows of RETURNING to the rest of the statement.
        table: *CommonTable = undefined,
        has_begun: bool = false,
        has_run: bool = false,
    };

    fn deinit(self: *Statement) void {
        const gpa = self.db.allocator;
        for (self.begun.items) |change| {
            change.discardReturned();
            change.writer.deinit();
        }
        for (self.tables.items) |table| table.deinit(gpa);
        if (self.taken) |*taken| taken.deinit(gpa);
    }

    fn run(self: *Statement) EngineError!engine.QueryResult {
        const db = self.db;
        const plan = self.plan;
        const main: ?*Change = if (plan.plan_type == .select_query) null else try self.add(plan);
        try self.addParts(plan.ctes);
        const is_change = main != null or self.taken != null;
        db.change_depth += @intFromBool(is_change);
        defer db.change_depth -= @intFromBool(is_change);
        try self.begin(main, plan.changes_read);
        self.shareTriggers();
        const is_dry = db.isLooking();
        if (!is_dry and try self.hasCompany()) self.frozen = try inside.freeze(db);
        defer self.thaw();
        if (!is_dry) for (self.begun.items) |change| try change.triggers.beforeStatement();
        try self.openWith(plan.ctes);

        for (plan.changes_read) |place| try self.runPart(place);
        const change = main orelse {
            self.ops.locking_clauses = plan.locking_clauses;
            const rows = try db.materializePlan(plan.root, self.ops, null, &.{});
            errdefer {
                rows.close();
                db.allocator.destroy(rows);
            }
            try self.finish();
            return self.result("", 0, rows);
        };
        try self.runChange(change, self.ops);
        try self.finish();
        const count = change.writer.count;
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

    /// Whether something can write while the statement still reads.
    fn hasCompany(self: *const Statement) EngineError!bool {
        if (self.callsCompany() or self.taken != null) return true;
        for (self.begun.items) |change| {
            const writer = &change.writer;
            if (change.triggers.hasAnyBefore() or writer.batch != null) return true;
            if (writer.is_prompt) return true;
            // A query in ON CONFLICT or RETURNING runs when some rows are written.
            if (change.conflictClause() != null and self.has_queries) return true;
            const reads = change.work != .insert or change.conflictClause() != null or
                change.plan.root.values.query != null;
            if (!reads or !change.target.table.isPartitioned()) continue;
            const gpa = self.arena.allocator();
            const name = change.target.table.name;
            if (try trigger.familyHasBefore(self.db, gpa, name)) return true;
        }
        return false;
    }

    /// Whether a function in an expression writes, or looks at what is written.
    fn callsCompany(self: *const Statement) bool {
        return self.plan.calls_writer or self.plan.calls_reader;
    }

    fn thaw(self: *Statement) void {
        const frozen = self.frozen orelse return;
        self.frozen = null;
        inside.thaw(self.db, &frozen);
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

    fn add(self: *Statement, plan: *const LogicalPlan) Allocator.Error!*Change {
        const change = try self.arena.allocator().create(Change);
        change.* = .{ .statement = self, .plan = plan };
        return change;
    }

    fn addParts(self: *Statement, ctes: []const planner.CtePlan) Allocator.Error!void {
        self.parts = try self.arena.allocator().alloc(?Part, ctes.len);
        @memset(self.parts, null);
        for (self.parts, ctes) |*part, cte| {
            const plan = cte.change orelse continue;
            part.* = .{ .change = try self.add(plan) };
            self.taken = .empty;
        }
    }

    fn beginChange(self: *Statement, change: *Change) EngineError!void {
        try self.begun.ensureUnusedCapacity(self.arena.allocator(), 1);
        try change.begin();
        self.begun.appendAssumeCapacity(change);
    }

    /// Lets all changes begin, before anything reads a table: first the statement itself and what
    /// it reads.
    fn begin(self: *Statement, main: ?*Change, changes_read: []const usize) EngineError!void {
        if (main) |change| try self.beginChange(change);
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
        try self.beginChange(part.change);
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

    /// Runs the change at a place of WITH, unless it has run already. First come those that it
    /// reads.
    fn runPart(self: *Statement, place: usize) EngineError!void {
        const part = &(self.parts[place] orelse return);
        if (part.has_run) return;
        part.has_run = true;
        const change = part.change;
        for (change.plan.changes_read) |other| try self.runPart(other);
        const explanation = self.db.explanation;
        const common_count = if (explanation) |own| own.common.items.len else 0;
        try self.db.openCommonTables(change.plan.ctes, change.ops);
        try self.runChange(change, change.ops);
        if (explanation) |own| {
            try own.giveCommon(common_count);
            try own.keepCommon(self.plan.ctes[place].name);
        }
        if (change.plan.returning == null) return;
        try part.table.give(try change.returned.toOwnedSlice(self.db.allocator));
    }

    /// `ops` has the queries of WITH that the change can read.
    fn runChange(self: *Statement, change: *Change, ops: *OperatorChain) EngineError!void {
        change.ops = ops;
        change.target.scope = ops.outer_row;
        if (self.db.explanation) |explanation| {
            try change.explainRun(explanation);
        } else try change.run();
        try self.changes.append(self.arena.allocator(), change);
    }

    /// Runs the rest of the changes, and does what comes after all of them.
    fn finish(self: *Statement) EngineError!void {
        var place = self.parts.len;
        while (place > 0) {
            place -= 1;
            try self.runPart(place);
        }
        self.thaw();
        if (self.db.explanation) |explanation| {
            try explanation.giveCommon(0);
            if (explanation.isDry()) return;
        }
        const scope = self.db.explainPart(null);
        defer self.db.leavePart(&scope);
        for (self.changes.items) |change| {
            const writer = &change.writer;
            const all = try self.allRowsOf(change);
            const triggers = &change.triggers;
            const done = writer.done.items;
            try cascade.finish(&change.target.table, triggers, done, all, writer.leaves);
        }
    }

    /// The triggers for a statement fire once for each table and event.
    fn shareTriggers(self: *Statement) void {
        const all = self.begun.items;
        for (all, 0..) |change, i| for (all[i + 1 ..]) |later| {
            if (!std.mem.eql(u8, change.target.table.name, later.target.table.name)) continue;
            later.triggers.begun_by_other.setUnion(change.events);
        };
    }

    /// The rows that all changes of the statement have written to the table of this one. The later
    /// ones of them fire the triggers of the statement.
    fn allRowsOf(self: *Statement, change: *Change) Allocator.Error![]const ChangedRow {
        const name = change.target.table.name;
        var rows: std.ArrayList(ChangedRow) = .empty;
        var is_later = false;
        for (self.changes.items) |other| {
            if (other == change) {
                is_later = true;
            } else {
                if (!std.mem.eql(u8, name, other.target.table.name)) continue;
                if (is_later) change.triggers.ended_by_other.setUnion(other.events);
            }
            if (!change.triggers.hasTransition()) continue;
            try rows.appendSlice(self.arena.allocator(), other.writer.done.items);
        }
        return rows.items;
    }

    fn openTarget(
        self: *Statement,
        name: []const u8,
        write: policy.Write,
        use: materialized_view.Use,
    ) EngineError!WriteTarget {
        try self.tables.ensureUnusedCapacity(self.arena.allocator(), 1);
        const target = try self.db.writeTarget(self.arena, name, write);
        self.tables.appendAssumeCapacity(target.table);
        try materialized_view.checkUse(self.db, &target.table, use);
        return target;
    }
};

/// One INSERT, UPDATE, DELETE or MERGE.
pub const Change = struct {
    statement: *Statement,
    plan: *const LogicalPlan,
    ops: *OperatorChain = undefined,
    target: WriteTarget = undefined,
    /// The clause of an INSERT, with the keys of the table and not those of a view.
    on_conflict: ?*const ast.OnConflictClause = null,
    /// Whether it is a view, and its triggers do the work.
    is_instead: bool = false,
    triggers: Triggers = undefined,
    /// What it can do to rows.
    events: trigger.EventSet = .empty,
    work: Work = undefined,
    writer: RowWriter = undefined,
    /// What RETURNING gives. The allocator of the database owns it.
    returned: std.ArrayList([]Value) = .empty,

    const Work = union(enum) {
        insert,
        /// The columns that SET names, in its order.
        update: []const u16,
        delete,
        merge: merge_mod.Merge,
    };

    /// Looks at the table.
    fn begin(self: *Change) EngineError!void {
        const events = switch (self.plan.plan_type) {
            .insert => try self.beginInsert(self.plan.root.values),
            .update => try self.beginUpdate(self.plan.root.project),
            .delete => try self.beginDelete(),
            .merge => try self.beginMerge(self.plan.merge.?),
            else => return EngineError.ExecutionError,
        };
        const statement = self.statement;
        const db = statement.db;
        const arena = statement.arena.allocator();
        if (self.plan.shows_hidden and !self.is_instead) try self.target.showHidden(db, arena);
        self.events = events.kinds();
        self.triggers = try .load(db, statement.arena, &self.target, events);
        const calls_company = statement.callsCompany();
        self.writer = .init(db, statement.arena, &self.target, &self.triggers, calls_company);
        if (self.work == .merge and self.plan.returning != null and
            self.target.hidden_table != null)
        {
            // A row has a place only when it is written.
            self.writer.is_prompt = true;
        }
        if (self.target.table.isPartitioned()) {
            const writer = &self.writer;
            writer.leaves = try .create(db, statement.arena, &self.target, writer, events);
        }
        if (try self.canForget()) self.writer.batch = .init(db.allocator);
    }

    /// Whether nothing looks at a row of the query of an INSERT when it is written.
    fn canForget(self: *const Change) EngineError!bool {
        if (self.work != .insert or self.plan.returning != null) return false;
        if (self.writer.is_prompt) return false;
        const insert = &self.plan.root.values;
        if (insert.query == null or insert.on_conflict != null) return false;
        if (self.statement.taken != null or self.statement.db.explanation != null) return false;
        if (self.triggers.items.len > 0 or cascade.checksNew(&self.target.table)) return false;
        const leaves = self.writer.leaves orelse return true;
        return !try leaves.anyNeedsRows();
    }

    fn run(self: *Change) EngineError!void {
        switch (self.work) {
            .insert => try self.insertRows(self.plan.root.values),
            .update => |columns| if (self.is_instead)
                try self.updateInstead(self.plan.root.project, columns)
            else
                try self.updateRows(self.plan.root.project, columns),
            .delete => if (self.is_instead) try self.deleteInstead() else try self.deleteRows(),
            .merge => |*merge| {
                const taken = if (self.statement.taken) |*taken| taken else null;
                const returned = if (self.plan.returning == null) null else self;
                try merge.run(self.plan.root, self.ops, taken, &self.writer, returned);
            },
        }
    }

    fn explainRun(self: *Change, explanation: *explain.Explanation) EngineError!void {
        const returning = self.plan.returning orelse &.{};
        for (returning) |*column| if (column.* == .expr) {
            try explanation.expectQueries(column.expr.value);
        };
        var counts: explain.Counts = .{};
        var watch = explanation.watch(&counts);
        watch.begin();
        try self.run();
        watch.end(false);
        counts.rows = self.returned.items.len;
        const done = self.writer.done.items;
        try explain_plan.change(explanation, self.plan, &self.target, done, counts);
    }

    fn conflictClause(self: *const Change) ?*const ast.OnConflictClause {
        return self.on_conflict;
    }

    // ── INSERT ──

    fn beginInsert(self: *Change, insert: PlanNode.Values) EngineError!trigger.Events {
        const db = self.statement.db;
        self.is_instead = instead_of.has(&db.catalog, insert.table, .insert) catch |err|
            return Database.catalogError(err);
        self.target = if (self.is_instead)
            try instead_of.target(db, self.statement.arena, insert.table)
        else
            try self.statement.openTarget(insert.table, .{
                .kind = .insert,
                // `ON CONFLICT (id)` looks for the row that is there.
                .reads_rows = insert.returning != null or
                    (insert.on_conflict != null and insert.on_conflict.?.conflict_target != null),
            }, .change);
        self.target.overriding = insert.overriding;
        self.work = .insert;
        const clause = try self.clauseOnTable(insert.on_conflict) orelse return .{ .insert = true };
        self.on_conflict = clause;
        try db.checkConflictTarget(&self.target.table, clause.conflict_target);
        if (clause.action == .update) {
            try exclusion.checkUpdate(db, &self.target.table, clause.conflict_target);
        }
        return .{ .insert = true, .update = try self.updatedOnConflict(clause) };
    }

    /// The clause with the keys of the table where the statement has columns of a view.
    fn clauseOnTable(
        self: *Change,
        clause: ?*const ast.OnConflictClause,
    ) EngineError!?*const ast.OnConflictClause {
        const given = clause orelse return null;
        const view = if (self.target.view) |*view| view else return given;
        const target = given.conflict_target orelse return given;
        if (target == .constraint) return given;
        const gpa = self.statement.arena.allocator();
        const items = try gpa.dupe(ast.IndexItem, target.index.items);
        for (items) |*item| item.expr = try self.exprOnTable(view, item.expr);
        const condition = if (target.index.condition) |expr|
            try self.exprOnTable(view, expr)
        else
            null;
        const own = try gpa.create(ast.OnConflictClause);
        own.* = given.*;
        own.conflict_target = .{ .index = .{ .items = items, .condition = condition } };
        return own;
    }

    fn exprOnTable(
        self: *Change,
        view: *const UpdatableView,
        expr: *const ast.Expr,
    ) EngineError!*const ast.Expr {
        const gpa = self.statement.arena.allocator();
        const columns = view.levels[0].columns;
        if (try updatable_view.onTable(gpa, columns, expr, .refused)) |found| return found;
        // Nothing but the name of a column that the view does not have stands in the way.
        const db = self.statement.db;
        return db.noColumn(self.target.named, updatable_view.unknownColumn(columns, expr) orelse
            return db.refuse("0A000", "", "cannot use subquery in index expression", .{}));
    }

    fn insertRows(self: *Change, insert: PlanNode.Values) EngineError!void {
        const db = self.statement.db;
        const arena = self.statement.arena;
        const gpa = arena.allocator();
        const target = &self.target;
        if (insert.query) |query| {
            const ops = try db.allocator.create(OperatorChain);
            ops.* = .{};
            defer ops.deinit(db.allocator);
            const found = try db.openSelect(arena, query, self.ops, ops);
            defer found.close();
            if (db.isLooking()) return;
            try self.insertFound(insert, found);
        } else {
            if (db.explanation) |explanation| {
                try explain_plan.givenRows(explanation, insert.rows);
                if (explanation.isDry()) return;
            }
            const targets = try db.insertTargets(gpa, target, insert.columns, insert.rows[0].len);
            try sequence.checkInserted(db, target, targets, insert.rows, false);
            const no_columns: Row = .{
                .columns = &.{},
                .values = &.{},
                .allocator = Allocator.failing,
                .outer = self.ops.outer_row,
            };
            for (insert.rows) |exprs| {
                try self.insertRow(try db.evalInsertRow(gpa, target, targets, exprs, &no_columns));
            }
        }
        if (self.writer.is_prompt or self.is_instead) return;
        try self.writer.finishInserts(target, self.on_conflict);
        if (!self.returnsWritten()) return;
        for (self.writer.done.items) |row| try self.takeInserted(row);
    }

    /// Inserts the rows of a query.
    fn insertFound(
        self: *Change,
        insert: PlanNode.Values,
        found: executor.RowIterator,
    ) EngineError!void {
        const db = self.statement.db;
        const target = &self.target;
        const width = width: {
            const columns = try found.columns(db.allocator);
            defer db.allocator.free(columns);
            break :width columns.len;
        };
        const arena = self.statement.arena.allocator();
        const targets = try db.insertTargets(arena, target, insert.columns, width);
        try sequence.checkInserted(db, target, targets, insert.rows, true);
        const gpa = self.writer.insertArena().allocator();
        while (found.next() catch |err| return engine.rowError(err)) |next| {
            var row = next;
            defer row.deinit();
            if (row.values.len != targets.len) return db.wrongWidth(row.values.len, targets.len);
            const given = try gpa.alloc(?Value, target.table.columns.len);
            @memset(given, null);
            for (row.values, targets) |value, index| {
                if (target.takesValueOf(index)) given[index] = value;
            }
            try self.insertRow(try db.wholeRow(gpa, target, given));
        }
    }

    fn insertRow(self: *Change, values: []Value) EngineError!void {
        if (self.is_instead) {
            const gpa = self.statement.arena.allocator();
            const new = try self.insteadOf(gpa, .{ .old = null, .new = values }) orelse return;
            return self.returnInserted(.{ .old = null, .new = new });
        }
        const row = try self.writer.insert(&self.target, values, self.on_conflict) orelse return;
        if (!self.returnsWritten()) return self.returnInserted(row);
        if (self.writer.is_prompt) try self.takeInserted(row);
    }

    /// Whether RETURNING has to wait until a row of INSERT is written: what ON CONFLICT makes of it
    /// shows then, and where it is.
    fn returnsWritten(self: *const Change) bool {
        const has_origin = self.target.hidden_table != null;
        return has_origin or self.on_conflict != null;
    }

    /// Takes down what became of a row with ON CONFLICT.
    fn takeInserted(self: *Change, row: ChangedRow) EngineError!void {
        const db = self.statement.db;
        if (row.old != null) if (self.statement.taken) |*taken| {
            const table = &(try self.targetOf(&row)).table;
            const entry = try taken.getOrPut(db.allocator, .of(table, row.key));
            // `insertRows` refuses to change a row twice, also one that another change has written.
            assert(!entry.found_existing);
        };
        try self.returnInserted(row);
    }

    fn returnInserted(self: *Change, row: ChangedRow) EngineError!void {
        if (self.plan.returning == null) return;
        const gpa = self.statement.arena.allocator();
        const db = self.statement.db;
        const origin: Origin = .{
            .key = row.key,
            .header = try db.newRowHeader(),
            .is_conflict = row.old != null,
        };
        const shown = try db.namedRow(gpa, try self.targetOf(&row), row.new.?, &origin);
        try self.returnRow(&shown);
    }

    /// The table that has a row that was written: the target, or a partition of it.
    pub fn targetOf(self: *Change, row: *const ChangedRow) EngineError!*const WriteTarget {
        const leaves = self.writer.leaves orelse return &self.target;
        return &(try leaves.leafNamed(row.partition)).target;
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
        const columns = try db.assignedColumns(arena, &self.target, names, .insert);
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
        const columns = try db.assignedColumns(gpa, &self.target, names, .update);
        for (columns, set.columns) |index, assignment| {
            try sequence.checkAssigned(db, &self.target.table, index, assignment.expr);
        }
        for (names, columns) |*name, index| name.* = self.target.names[index];
        self.work = .{ .update = columns };
        return .{ .update = names };
    }

    fn updateRows(
        self: *Change,
        set: PlanNode.Project,
        columns: []const u16,
    ) EngineError!void {
        var rows: ChangedRows = undefined;
        try self.findRows(&rows, set.input);
        defer rows.deinit();
        if (self.statement.db.explanation) |explanation| {
            for (set.columns) |*column| try explanation.meetHere(column.expr);
            if (explanation.isDry()) return;
        }
        while (try rows.next()) |found| {
            const stored = &found.entry.stored;
            const writer = found.entry.writerOf(&self.writer);
            if (self.writer.leaves) |leaves| leaves.moved_to = null;
            const values = try writer.update(stored.*, set.columns, columns, &found.row) orelse
                continue;
            if (self.plan.returning == null) continue;
            const header = try self.statement.db.newRowHeader();
            const origin: Origin = .{ .key = stored.key, .header = header };
            const moved_to = if (self.writer.leaves) |leaves| leaves.moved_to else null;
            const target =
                if (moved_to) |leaf| &leaf.target else found.entry.targetOf(&self.target);
            try self.returnChanged(&rows, target, values, &origin);
        }
        try self.writer.finish();
    }

    fn returnChanged(
        self: *Change,
        rows: *ChangedRows,
        target: *const WriteTarget,
        values: []const Value,
        origin: *const Origin,
    ) EngineError!void {
        if (self.plan.returning == null) return;
        const shown = try rows.after(self.statement.arena.allocator(), target, values, origin);
        try self.returnRow(&shown);
    }

    fn beginDelete(self: *Change) EngineError!trigger.Events {
        self.target = try self.openChanged(.{
            .kind = .delete,
            .reads_rows = self.plan.root.* != .scan or self.plan.returning != null,
        });
        self.work = .delete;
        return .{ .delete = true };
    }

    fn deleteRows(self: *Change) EngineError!void {
        var rows: ChangedRows = undefined;
        try self.findRows(&rows, self.plan.root);
        defer rows.deinit();
        if (self.statement.db.isLooking()) return;
        while (try rows.next()) |found| {
            const stored = &found.entry.stored;
            const writer = found.entry.writerOf(&self.writer);
            const values = try writer.delete(stored.*) orelse continue;
            const target = found.entry.targetOf(&self.target);
            try self.returnChanged(&rows, target, values, &stored.origin());
        }
        try self.writer.finish();
    }

    // ── A view whose triggers do the work ──

    /// Lets the triggers of the view do what the statement wants of a row. The result is what
    /// RETURNING shows of it, or null if they have left the row out. `gpa` owns the result.
    fn insteadOf(self: *Change, gpa: Allocator, row: ChangedRow) EngineError!?[]const Value {
        try interrupt.goOn();
        const done = try self.triggers.insteadOfRow(gpa, row) orelse return null;
        self.writer.count += 1;
        return done.new orelse done.old;
    }

    fn openView(self: *Change) EngineError!instead_of.Rows {
        const statement = self.statement;
        const named = &self.plan.target.?;
        const root = self.plan.root;
        const plan = if (root.* == .project) root.project.input else root;
        const name = named.alias orelse named.table;
        const gpa = statement.arena.allocator();
        return .open(statement.db, gpa, plan, name, self.target.names, self.ops);
    }

    fn updateInstead(
        self: *Change,
        set: PlanNode.Project,
        columns: []const u16,
    ) EngineError!void {
        const db = self.statement.db;
        var rows = try self.openView();
        defer rows.close();
        if (db.explanation) |explanation| {
            for (set.columns) |*column| try explanation.meetHere(column.expr);
        }
        if (db.isLooking()) return;
        var arena: std.heap.ArenaAllocator = .init(db.allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        while (try rows.next()) |row| {
            _ = arena.reset(.retain_capacity);
            const old = try rows.values(gpa);
            const target = &self.target;
            const new = try db.assignValues(gpa, target, set.columns, columns, old, row);
            const shown = try self.insteadOf(gpa, .{ .old = old, .new = new }) orelse continue;
            try self.returnRow(&try rows.with(gpa, shown));
        }
    }

    fn deleteInstead(self: *Change) EngineError!void {
        const db = self.statement.db;
        var rows = try self.openView();
        defer rows.close();
        if (db.isLooking()) return;
        var arena: std.heap.ArenaAllocator = .init(db.allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        while (try rows.next()) |row| {
            _ = arena.reset(.retain_capacity);
            const old = try rows.values(gpa);
            if (try self.insteadOf(gpa, .{ .old = old, .new = null }) == null) continue;
            try self.returnRow(row);
        }
    }

    fn openChanged(self: *Change, write_policy: policy.Write) EngineError!WriteTarget {
        const named = self.plan.target.?;
        if (named.is_instead) {
            self.is_instead = true;
            return instead_of.target(self.statement.db, self.statement.arena, named.table);
        }
        return self.statement.openTarget(named.table, write_policy, .change);
    }

    /// Finds the rows that an UPDATE or a DELETE changes.
    fn findRows(self: *Change, rows: *ChangedRows, plan: *const PlanNode) EngineError!void {
        const statement = self.statement;
        const taken = if (statement.taken) |*taken| taken else null;
        try rows.init(statement.db, &self.target, self.writer.leaves, .{
            .plan = plan,
            .is_joined = self.plan.target.?.is_joined,
            .ops = self.ops,
        }, taken);
    }

    // ── MERGE ──

    fn beginMerge(self: *Change, stmt: *const ast.MergeStmt) EngineError!trigger.Events {
        const statement = self.statement;
        try merge_mod.checkTarget(statement.db, stmt.target);
        self.target = try statement.openTarget(stmt.target, .{
            .kind = .update,
            .reads_rows = false,
        }, .merge);
        self.work = .{ .merge = undefined };
        try self.work.merge.init(statement.db, statement.arena, stmt, &self.target);
        return self.work.merge.events();
    }

    // ── RETURNING ──

    /// Computes what RETURNING gives for a row.
    pub fn returnRow(self: *Change, row: *const Row) EngineError!void {
        const returning = self.plan.returning orelse return;
        const gpa = self.statement.db.allocator;
        try self.returned.ensureUnusedCapacity(gpa, 1);
        const width = self.returningWidth(returning);
        self.returned.appendAssumeCapacity(try self.returningRow(returning, row, width));
    }

    fn returningWidth(self: *const Change, returning: []const ast.ResultColumn) usize {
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
        const own_count = self.target.columns.len;
        var count: usize = 0;
        for (returning) |item| switch (item) {
            // The hidden columns are the last ones.
            .all_columns, .table_all_columns => for (row.values[0..own_count]) |value| {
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
        const rows = try self.returned.toOwnedSlice(gpa);
        op.* = .init(gpa, names.toOwnedSlice(gpa) catch |err| {
            self.returned = .fromOwnedSlice(rows);
            return err;
        }, rows);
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
        for (self.returned.items) |values| freeValues(gpa, values);
        self.returned.clearAndFree(gpa);
    }
};

fn freeValues(gpa: Allocator, values: []Value) void {
    for (values) |value| value.free(gpa);
    gpa.free(values);
}

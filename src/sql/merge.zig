//! MERGE. Reads the source and the rows of the target, decides what the WHEN clauses do with them,
//! and gives them to the `RowWriter` that INSERT, UPDATE and DELETE use.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Change = @import("change.zig").Change;
const changed_rows = @import("changed_rows.zig");
const TargetRows = changed_rows.TargetRows;
const engine = @import("engine.zig");
const executor = @import("executor.zig");
const explain = @import("explain.zig");
const explain_plan = @import("explain_plan.zig");
const Origin = @import("hidden_column.zig").Origin;
const merge_returning = @import("merge_returning.zig");
const planner = @import("planner.zig");
const policy = @import("policy.zig");
const RowWriter = @import("row_writer.zig").RowWriter;
const schema = @import("schema.zig");
const sequence = @import("sequence.zig");
const trigger = @import("trigger.zig");

const Database = engine.Database;
const EngineError = engine.EngineError;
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

/// Refuses a view as the target.
pub fn checkTarget(db: *Database, name: []const u8) EngineError!void {
    const is_view = db.catalog.viewExists(name) catch |err| return Database.catalogError(err);
    if (!is_view) return;
    const text = "cannot execute MERGE on relation \"{s}\"";
    const args = .{schema.ownName(name)};
    const err = db.failAs("0A000", EngineError.ViewNotUpdatable, name, text, args);
    db.detail.explain("This operation is not supported for views.", .{});
    return err;
}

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
    writer: *RowWriter = undefined,
    /// The rows that the statement changes, or those of all changes in it.
    taken: *changed_rows.Taken = undefined,
    own_taken: changed_rows.Taken = .empty,
    /// The rows of the target that have a partner in the source, if a clause is for the others.
    matched: ?changed_rows.Taken = null,
    /// Null without RETURNING.
    shown: ?Shown = null,

    /// What RETURNING reads for the row that was written last: the columns of the join, and what
    /// has become of the row.
    const Shown = struct {
        /// Computes RETURNING.
        owner: *Change,
        columns: []const []const u8,
        values: []Value,
        /// The columns of the target are before it, and those of the source behind it.
        key_place: usize,
    };

    pub fn init(
        self: *Merge,
        db: *Database,
        arena: *ast.AstArena,
        stmt: *const ast.MergeStmt,
        target: *const WriteTarget,
    ) EngineError!void {
        const name = target.table.name;
        const inserts = try policy.forWrite(db, arena, name, .{
            .kind = .insert,
            .reads_rows = stmt.returning != null,
        });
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

    /// Changes the rows. `plan` joins the source to the target.
    pub fn run(
        self: *Merge,
        plan: *const planner.PlanNode,
        ops: *const engine.OperatorChain,
        taken: ?*changed_rows.Taken,
        writer: *RowWriter,
        /// Gets the rows for its RETURNING. Null if it has none.
        returned: ?*Change,
    ) EngineError!void {
        self.taken = taken orelse &self.own_taken;
        self.writer = writer;
        const gpa = self.db.allocator;
        defer self.own_taken.deinit(gpa);
        for (self.clauses) |*clause| {
            if (clause.match == .not_matched_source) self.matched = .empty;
        }
        defer if (self.matched) |*matched| matched.deinit(gpa);

        var join: changed_rows.Join =
            try .open(self.db, .{ .plan = plan, .is_joined = true, .ops = ops });
        defer join.close();
        if (returned) |own| self.shown = try self.shownBy(own, &join);
        var rest: ?explain.Watch = null;
        if (self.db.explanation) |explanation| {
            if (self.matched != null) {
                rest = try explain_plan.restOfTarget(explanation, self.target, self.stmt);
            }
            if (explanation.isDry()) return;
        }
        try self.visitJoined(&join);
        if (self.matched != null) try self.visitRest(ops.outer_row, if (rest) |*own| own else null);
        try writer.finish();
        try writer.finishInserts(&self.insert_target, null);
    }

    fn shownBy(self: *Merge, returned: *Change, join: *changed_rows.Join) EngineError!Shown {
        const gpa = self.arena.allocator();
        const names = try join.rows.columns(gpa);
        const columns = try gpa.alloc([]const u8, names.len + 1);
        // The operators keep the names, and they can be gone before the last row is written.
        for (columns[0..names.len], names) |*to, from| to.* = try gpa.dupe(u8, from);
        columns[names.len] = merge_returning.action_column;
        return .{
            .owner = returned,
            .columns = columns,
            .values = try gpa.alloc(Value, columns.len),
            .key_place = changed_rows.Join.findKey(names),
        };
    }

    /// Gives RETURNING a row that was written. `target` is the table or the partition that has it.
    fn giveBack(
        self: *Merge,
        action: []const u8,
        target: *const WriteTarget,
        written: []const Value,
        origin: *const Origin,
        /// The row of the join. Null for a row of the target without a partner.
        joined: ?*const Row,
    ) EngineError!void {
        const shown = if (self.shown) |*own| own else return;
        const values = shown.values;
        const place = shown.key_place;
        @memcpy(values[0..written.len], written);
        if (target.hidden_table) |table| {
            @memcpy(values[written.len..place], &origin.values(table));
        } else assert(written.len == place);
        values[place] = .null_value;
        const last = values.len - 1;
        if (joined) |row| {
            @memcpy(values[place + 1 .. last], row.values[place + 1 ..]);
        } else @memset(values[place + 1 .. last], .null_value);
        values[last] = .{ .text = action };
        try shown.owner.returnRow(&.{
            .columns = shown.columns,
            .values = values,
            .allocator = Allocator.failing,
            .outer = self.target.scope,
        });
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
        const columns = try self.db.assignedColumns(gpa, self.target, names, .update);
        for (columns, assignments) |index, assignment| {
            try sequence.checkAssigned(self.db, &self.target.table, index, assignment.value);
        }
        return .{ .update = .{ .columns = columns, .assignments = values } };
    }

    /// Decides what happens to the rows that ON is true for, and to those of the source without a
    /// partner.
    fn visitJoined(self: *Merge, join: *changed_rows.Join) EngineError!void {
        var rows: TargetRows = undefined; // SAFETY: the next line sets it.
        try rows.init(self.db, self.target, self.writer.leaves, &.{});
        defer rows.deinit();
        while (try join.nextRow()) |row| {
            const place = join.key_place.?;
            if (row.values[place] == .null_value) {
                try self.visitSource(&partOf(row, place + 1, row.values.len), row);
                continue;
            }
            const key = row.values[place].blob;
            if (self.matched) |*matched| {
                try matched.put(self.db.allocator, try rows.placeOf(key), {});
            }
            const entry = try rows.find(key) orelse continue;
            const action = try self.actionFor(entry.scratch, .matched, row);
            try self.change(&entry, action, row, row);
        }
    }

    /// The columns of one side alone, because a clause can name them without their table.
    fn partOf(row: *const Row, start: usize, end: usize) Row {
        return .{
            .columns = row.columns[start..end],
            .values = row.values[start..end],
            .allocator = Allocator.failing,
            .outer = row.outer,
        };
    }

    /// Decides what happens to a row of the source without a partner. `joined` is the row of the
    /// join that has it.
    fn visitSource(self: *Merge, row: *const Row, joined: *const Row) EngineError!void {
        const gpa = self.arena.allocator();
        switch (try self.actionFor(gpa, .not_matched, row)) {
            .nothing => {},
            .insert => |insert| {
                const target = &self.insert_target;
                target.overriding = insert.overriding;
                const values =
                    try self.db.evalInsertRow(gpa, target, insert.columns, insert.values, row);
                const written = try self.writer.insert(target, values, null) orelse return;
                const shown = self.shown orelse return;
                const origin: Origin = .{
                    .key = written.key,
                    .header = try self.db.newRowHeader(),
                };
                const own_target = try shown.owner.targetOf(&written);
                try self.giveBack("INSERT", own_target, written.new.?, &origin, joined);
            },
            .update, .delete => unreachable, // The parser refuses them here.
        }
    }

    /// Decides what happens to the rows of the target without a partner.
    fn visitRest(self: *Merge, outer: ?*const Row, watch: ?*explain.Watch) EngineError!void {
        var rows: TargetRows = undefined; // SAFETY: the next line sets it.
        try rows.init(self.db, self.target, self.writer.leaves, &.{});
        defer rows.deinit();
        while (true) {
            if (watch) |own| own.begin();
            const found = while (true) {
                if (try rows.next()) |entry| break entry;
                if (!try rows.nextPart()) break null;
            };
            if (watch) |own| own.end(found != null);
            const entry = found orelse return;
            const scratch = entry.scratch;
            const target = entry.targetOf(self.target);
            const stored = &entry.stored;
            if (self.matched.?.contains(.of(&target.table, stored.key))) continue;
            const origin = stored.origin();
            var row = try self.db.namedRow(scratch, target, stored.values, &origin);
            row.outer = null; // A policy does not read the queries of WITH.
            if (self.readable) |condition| {
                if (!try self.db.isTrue(scratch, condition, &row)) continue;
            }
            row.outer = outer;
            const action = try self.actionFor(scratch, .not_matched_source, &row);
            try self.change(&entry, action, &row, null);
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
        entry: *const TargetRows.Entry,
        action: Action,
        row: *const Row,
        /// The row of the join, unless the row has no partner.
        joined: ?*const Row,
    ) EngineError!void {
        const scratch = entry.scratch;
        const stored = &entry.stored;
        const target = entry.targetOf(self.target);
        const writer = entry.writerOf(self.writer);
        if (action != .nothing) try self.take(.of(&target.table, stored.key));
        switch (action) {
            .nothing => {},
            .delete => {
                const policies = self.delete_policies;
                try self.db.checkPolicies(scratch, target, .changed, policies, stored.values);
                const values = try writer.delete(stored.*) orelse return;
                try self.giveBack("DELETE", target, values, &stored.origin(), joined);
            },
            .update => |update| {
                const policies = target.conditions;
                try self.db.checkPolicies(scratch, target, .changed, policies, stored.values);
                if (self.writer.leaves) |leaves| leaves.moved_to = null;
                const found = try writer.update(
                    stored.*,
                    update.assignments,
                    update.columns,
                    row,
                );
                const values = found orelse return;
                if (self.readable) |condition| {
                    try self.db.checkPolicies(scratch, target, .new, &.{condition}, values);
                }
                if (self.shown == null) return;
                const header = try self.db.newRowHeader();
                const origin: Origin = .{ .key = stored.key, .header = header };
                const moved_to = if (self.writer.leaves) |leaves| leaves.moved_to else null;
                const written_to = if (moved_to) |leaf| &leaf.target else target;
                try self.giveBack("UPDATE", written_to, values, &origin, joined);
            },
            .insert => unreachable, // The parser refuses it here.
        }
    }

    /// Takes down that the statement changes a row of the target.
    fn take(self: *Merge, place: changed_rows.RowPlace) EngineError!void {
        if (!(try self.taken.getOrPut(self.db.allocator, place)).found_existing) return;
        // The result would depend on the order of the rows in the source.
        self.db.detail.suggest(
            "Ensure that not more than one source row matches any one target row.",
            .{},
        );
        const text = "MERGE command cannot affect row a second time";
        return self.db.fail(EngineError.CardinalityViolation, "", text, .{});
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

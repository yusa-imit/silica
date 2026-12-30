//! What a statement does after it has written its rows: it looks after the DEFERRABLE keys and the
//! foreign keys, and fires the AFTER triggers.
//!
//! The order is the one of PostgreSQL. Each row that changed waits in a queue. When its turn comes,
//! its keys are first and its triggers second. What ON DELETE or ON UPDATE does to the rows
//! of another table is written at once, and these rows go to the end of the queue. So a check sees
//! what all actions for the rows before it have done, and a long chain needs no deep stack.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const deferrable_key = @import("deferrable_key.zig");
const deferred = @import("deferred.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const foreign_key = @import("foreign_key.zig");
const Reference = foreign_key.Reference;
const PlanNode = @import("planner.zig").PlanNode;
const StoredEntry = Database.RowScan.StoredEntry;
const TableInfo = @import("catalog.zig").TableInfo;
const RowWriter = @import("row_writer.zig").RowWriter;
const trigger = @import("trigger.zig");
const ChangedRow = trigger.ChangedRow;
const Triggers = trigger.Triggers;
const Value = executor.Value;

/// Whether the end of a statement looks at the rows that are new in `table`.
pub fn checksNew(table: *const TableInfo) bool {
    return foreign_key.hasAny(table) or deferrable_key.hasAny(table);
}

/// `changes` are all rows that a statement has written to `table`. Those of an INSERT can be
/// missing if `checksNew` is false and the table has no triggers.
pub fn finish(
    table: *const TableInfo,
    triggers: *const Triggers,
    changes: []const ChangedRow,
) EngineError!void {
    if (table.children.len == 0 and !checksNew(table)) return triggers.after(changes);
    var arena: ast.AstArena = .init(triggers.db.allocator);
    defer arena.deinit();
    var scratch: std.heap.ArenaAllocator = .init(triggers.db.allocator);
    defer scratch.deinit();
    var cascade: Cascade = .{ .db = triggers.db, .arena = &arena, .scratch = &scratch };
    defer cascade.deinit();
    try cascade.start(table.name, triggers, changes);
    while (cascade.next()) |step| try cascade.take(step);
}

const Table = struct {
    info: TableInfo,
    has_deferrable_key: bool,
    /// The rows that its rows name. Null until something asks for them.
    parents: ?[]Reference = null,
    /// The rows that name its rows.
    children: ?[]Child = null,
    /// For each event: whether the triggers before a statement have run, and the place in the queue
    /// of those after it. They run once, however many rows of the parent change.
    has_begun: std.EnumArray(ast.TriggerEvent, bool) = .initFill(false),
    end: std.EnumArray(ast.TriggerEvent, usize) = .initFill(0),
};

const Child = struct {
    reference: Reference,
    table: *Table,
    /// What an action needs to write its rows. Null until there is one.
    delete: ?*Statement = null,
    update: ?*Statement = null,
};

const Statement = struct { target: Database.WriteTarget, triggers: Triggers };

const Step = struct {
    table: *Table,
    triggers: *const Triggers,
    work: union(enum) { row: ChangedRow, end: ast.TriggerEvent },
};

/// What an action writes into the columns that name the row.
const NewKey = union(enum) {
    /// The row of the parent as it is now.
    of_parent: []const Value,
    null,
    default,
};

const Cascade = struct {
    db: *Database,
    /// Owns all that a later step needs.
    arena: *ast.AstArena,
    /// Owns what one step needs.
    scratch: *std.heap.ArenaAllocator,
    tables: std.ArrayList(*Table) = .empty,
    statements: std.ArrayList(*Statement) = .empty,
    steps: std.ArrayList(Step) = .empty,
    steps_done: usize = 0,

    fn deinit(self: *Cascade) void {
        for (self.tables.items) |table| table.info.deinit(self.db.allocator);
        for (self.statements.items) |statement| statement.target.table.deinit(self.db.allocator);
    }

    fn start(
        self: *Cascade,
        name: []const u8,
        triggers: *const Triggers,
        changes: []const ChangedRow,
    ) EngineError!void {
        const table = try self.openTable(name) orelse return self.db.noTable(name);
        try self.wait(table, triggers, changes);
        for (trigger.events_after) |event| {
            table.has_begun.set(event, triggers.hasBefore(event));
            try self.waitForEnd(table, triggers, event);
        }
        // From here on, a scan sees what the statement has written.
        try self.db.advanceStatement();
    }

    // ── Queue ──

    fn wait(
        self: *Cascade,
        table: *Table,
        triggers: *const Triggers,
        changes: []const ChangedRow,
    ) Allocator.Error!void {
        const steps = try self.steps.addManyAsSlice(self.arena.allocator(), changes.len);
        for (steps, changes) |*step, change| {
            step.* = .{ .table = table, .triggers = triggers, .work = .{ .row = change } };
        }
    }

    fn waitForEnd(
        self: *Cascade,
        table: *Table,
        triggers: *const Triggers,
        event: ast.TriggerEvent,
    ) Allocator.Error!void {
        table.end.set(event, self.steps.items.len);
        try self.steps.append(self.arena.allocator(), .{
            .table = table,
            .triggers = triggers,
            .work = .{ .end = event },
        });
    }

    fn next(self: *Cascade) ?Step {
        if (self.steps_done == self.steps.items.len) return null;
        defer self.steps_done += 1;
        return self.steps.items[self.steps_done];
    }

    fn take(self: *Cascade, step: Step) EngineError!void {
        _ = self.scratch.reset(.retain_capacity);
        const change = switch (step.work) {
            .row => |change| change,
            .end => |event| {
                // Another statement for the same table can have come since.
                const is_last = step.table.end.get(event) == self.steps_done - 1;
                return if (is_last) step.triggers.afterStatement(event);
            },
        };
        if (change.new) |new| {
            const table = &step.table.info;
            if (step.table.has_deferrable_key) {
                try deferrable_key.check(self.db, self.scratch.allocator(), table, new);
            }
        }
        if (change.old != null and try self.changesKey(&step.table.info, change)) {
            for (try self.childrenOf(step.table)) |*child| try self.follow(child, change);
        }
        if (change.new != null) {
            for (try self.parentsOf(step.table)) |*reference| try self.check(reference, change);
        }
        try step.triggers.afterRow(change);
    }

    // ── Tables ──

    fn openTable(self: *Cascade, name: []const u8) EngineError!?*Table {
        for (self.tables.items) |table| {
            if (std.mem.eql(u8, table.info.name, name)) return table;
        }
        const gpa = self.arena.allocator();
        try self.tables.ensureUnusedCapacity(gpa, 1);
        const table = try gpa.create(Table);
        const info = try foreign_key.openTable(self.db, name) orelse return null;
        table.* = .{ .info = info, .has_deferrable_key = deferrable_key.hasAny(&info) };
        self.tables.appendAssumeCapacity(table);
        return table;
    }

    fn parentsOf(self: *Cascade, table: *Table) EngineError![]const Reference {
        if (table.parents) |references| return references;
        const gpa = self.arena.allocator();
        var references: std.ArrayList(Reference) = .empty;
        for (table.info.constraints) |constraint| {
            if (constraint.rule != .foreign_key) continue;
            const parent = try self.openTable(constraint.rule.foreign_key.parent) orelse
                return EngineError.TableNotFound;
            try references.append(gpa, try .init(gpa, constraint, &table.info, &parent.info));
        }
        table.parents = references.items;
        return references.items;
    }

    fn childrenOf(self: *Cascade, table: *Table) EngineError![]Child {
        if (table.children) |children| return children;
        const gpa = self.arena.allocator();
        var children: std.ArrayList(Child) = .empty;
        for (table.info.children) |name| {
            const child = try self.openTable(name) orelse continue;
            for (child.info.constraints) |constraint| {
                if (constraint.rule != .foreign_key) continue;
                const parent = constraint.rule.foreign_key.parent;
                if (!std.mem.eql(u8, parent, table.info.name)) continue;
                try children.append(gpa, .{
                    .reference = try .init(gpa, constraint, &child.info, &table.info),
                    .table = child,
                });
            }
        }
        table.children = children.items;
        return children.items;
    }

    // ── Rows that name a row ──

    /// Whether a row that is there no more, or not as it was, had another key. Most updates of a
    /// parent do not change one, and need no look at its children.
    fn changesKey(self: *Cascade, table: *const TableInfo, change: ChangedRow) EngineError!bool {
        if (table.children.len == 0) return false;
        const new = change.new orelse return true;
        for (table.indexes) |index| {
            // A foreign key names the columns of a plain one.
            if (!index.allowsOne() or !index.isPlain()) continue;
            for (0..index.columnCount()) |i| {
                const place = index.columnAt(i);
                if (!try self.isSame(change.old.?[place], new[place])) return true;
            }
        }
        return false;
    }

    /// Whether two values are written the same way. 1.5 and 1.50 are not, and ON UPDATE CASCADE
    /// gives the difference on.
    fn isSame(self: *Cascade, a: Value, b: Value) EngineError!bool {
        const scratch = self.scratch.allocator();
        return std.mem.eql(
            u8,
            try executor.serializeValueBytes(scratch, a),
            try executor.serializeValueBytes(scratch, b),
        );
    }

    /// Do what ON DELETE or ON UPDATE says.
    fn follow(self: *Cascade, child: *Child, change: ChangedRow) EngineError!void {
        const reference = &child.reference;
        const old = change.old.?;
        if (change.new) |new| {
            const is_same = for (0..reference.places.len) |i| {
                const place = reference.index.columnAt(i);
                if (!try self.isSame(old[place], new[place])) break false;
            } else true;
            if (is_same) return;
        }
        const scratch = self.scratch.allocator();
        const key = try reference.keyOfParent(self.db, scratch, old) orelse return;
        const actions = &reference.key;
        switch (if (change.new == null) actions.on_delete else actions.on_update) {
            .no_action => try self.refuse(reference, key, old, .if_gone_at_the_end),
            .restrict => try self.refuse(reference, key, old, .always),
            .cascade => {
                const rows = try self.allRowsWith(reference, key, old);
                if (change.new) |new|
                    try self.updateRows(child, rows, .{ .of_parent = new })
                else
                    try self.deleteRows(child, rows);
            },
            .set_null => {
                const rows = try self.allRowsWith(reference, key, old);
                try self.updateRows(child, rows, .null);
            },
            .set_default => {
                const rows = try self.allRowsWith(reference, key, old);
                try self.updateRows(child, rows, .default);
                // The default can be the key that is gone.
                try self.refuse(reference, key, old, .if_gone);
            },
        }
    }

    /// An error if a row still has the key.
    fn refuse(
        self: *Cascade,
        reference: *const Reference,
        key: []const u8,
        old: []const Value,
        when: enum { always, if_gone, if_gone_at_the_end },
    ) EngineError!void {
        // Another row can have got the key in the same statement.
        if (when != .always and try reference.hasParent(self.db, key)) return;
        const scratch = self.scratch.allocator();
        const rows = try reference.rowsWith(self.db, scratch, key, old, 1);
        if (rows.len == 0) return;
        if (when == .if_gone_at_the_end and try self.waits(reference, .parent, old)) return;
        return reference.isNamed(self.db, scratch, old);
    }

    /// Whether a broken key is left to the end of the transaction. `row` is of the table that has
    /// changed.
    fn waits(
        self: *Cascade,
        reference: *const Reference,
        changed: deferred.Side,
        row: []const Value,
    ) EngineError!bool {
        const waiting = &self.db.current_txn.?.deferred;
        if (!waiting.waits(reference.name, reference.flags)) return false;
        try waiting.keep(reference, changed, row);
        return true;
    }

    fn allRowsWith(
        self: *Cascade,
        reference: *const Reference,
        key: []const u8,
        old: []const Value,
    ) EngineError![]const StoredEntry {
        const all = std.math.maxInt(usize);
        return reference.rowsWith(self.db, self.arena.allocator(), key, old, all);
    }

    // ── Actions ──

    /// The statement that an action is. Row security does not hold it back, as in PostgreSQL.
    fn begin(self: *Cascade, child: *Child, event: ast.TriggerEvent) EngineError!*Statement {
        const cached = switch (event) {
            .delete => &child.delete,
            .update => &child.update,
            .insert, .truncate => unreachable, // No action is one of them.
        };
        const statement = cached.* orelse try self.newStatement(child, event);
        cached.* = statement;
        if (!child.table.has_begun.get(event)) {
            child.table.has_begun.set(event, true);
            try statement.triggers.beforeStatement();
        }
        return statement;
    }

    fn newStatement(
        self: *Cascade,
        child: *const Child,
        event: ast.TriggerEvent,
    ) EngineError!*Statement {
        const gpa = self.arena.allocator();
        const table = &child.table.info;
        try self.statements.ensureUnusedCapacity(gpa, 1);
        const statement = try gpa.create(Statement);
        statement.target = try self.db.writeTarget(self.arena, table.name, .{
            .kind = if (event == .delete) .delete else .update,
            .reads_rows = false,
        });
        self.statements.appendAssumeCapacity(statement);
        statement.target.row_policies = &.{};
        const names = try gpa.alloc([]const u8, child.reference.places.len);
        for (names, child.reference.places) |*name, place| name.* = table.columns[place].name;
        statement.triggers = try .load(self.db, self.arena, &statement.target, switch (event) {
            .delete => .{ .delete = true },
            else => .{ .update = names },
        });
        return statement;
    }

    fn deleteRows(self: *Cascade, child: *Child, rows: []const StoredEntry) EngineError!void {
        const db = self.db;
        const statement = try self.begin(child, .delete);
        const triggers = &statement.triggers;
        var writer: RowWriter = .init(db, self.arena, &statement.target, triggers, false);
        for (rows) |row| {
            _ = try writer.delete(row);
        }
        try writer.finish();
        try self.wait(child.table, triggers, writer.done.items);
        try self.waitForEnd(child.table, triggers, .delete);
        try db.advanceStatement();
    }

    fn updateRows(
        self: *Cascade,
        child: *Child,
        rows: []const StoredEntry,
        new_key: NewKey,
    ) EngineError!void {
        const db = self.db;
        const gpa = self.arena.allocator();
        const statement = try self.begin(child, .update);
        const triggers = &statement.triggers;
        const places = child.reference.places;
        const assignments = try self.assignmentsOf(&child.reference, new_key);
        // The assignments read no column.
        const no_columns: executor.Row = .{ .columns = &.{}, .values = &.{}, .allocator = gpa };
        var writer: RowWriter = .init(db, self.arena, &statement.target, triggers, false);
        for (rows) |row| {
            _ = try writer.update(row, assignments, places, &no_columns);
        }
        try writer.finish();
        try self.wait(child.table, triggers, writer.done.items);
        try self.waitForEnd(child.table, triggers, .update);
        try db.advanceStatement();
    }

    fn assignmentsOf(
        self: *Cascade,
        reference: *const Reference,
        new_key: NewKey,
    ) Allocator.Error![]const PlanNode.ProjectColumn {
        const gpa = self.arena.allocator();
        const assignments = try gpa.alloc(PlanNode.ProjectColumn, reference.places.len);
        for (assignments, 0..) |*assignment, i| {
            const expr = try gpa.create(ast.Expr);
            expr.* = switch (new_key) {
                .of_parent => |row| try cast.toExpr(gpa, row[reference.index.columnAt(i)]),
                .null => try cast.toExpr(gpa, .null_value),
                .default => .column_default,
            };
            assignment.* = .{ .expr = expr };
        }
        return assignments;
    }

    // ── Rows that a row names ──

    /// Refuse a row that names one which is not there.
    fn check(self: *Cascade, reference: *const Reference, change: ChangedRow) EngineError!void {
        const new = change.new.?;
        if (change.old) |old| {
            const is_same = for (reference.places) |place| {
                if (!try self.isSame(old[place], new[place])) break false;
            } else true;
            if (is_same) return;
        }
        const scratch = self.scratch.allocator();
        const key = try reference.keyOfChild(self.db, scratch, new) orelse return;
        if (try reference.hasParent(self.db, key)) return;

        // A trigger or an action can have changed the row since. That has a check of its own.
        assert(change.key.len > 0);
        var scan: Database.RowScan = undefined;
        try scan.init(self.db, reference.child);
        defer scan.deinit();
        const row = try scan.find(change.key) orelse return;
        const key_now = try reference.keyOfChild(self.db, scratch, row.values) orelse return;
        if (!std.mem.eql(u8, key, key_now)) return;
        if (try self.waits(reference, .child, new)) return;
        return reference.noParent(self.db, scratch, new);
    }
};

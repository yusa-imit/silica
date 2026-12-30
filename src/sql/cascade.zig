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
const Leaves = @import("partition_write.zig").Leaves;
const interrupt = @import("interrupt.zig");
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

/// Whether something happens for the rows that a statement has written to `table`, or comes from
/// the parents of it.
fn needsRows(table: *const TableInfo) bool {
    return table.children.len > 0 or table.isPartition() or checksNew(table);
}

/// `changes` are all rows that a statement has written to `table`. Those of an INSERT can be
/// missing if `checksNew` is false and the table has no triggers.
pub fn finish(
    table: *const TableInfo,
    triggers: *const Triggers,
    changes: []ChangedRow,
    /// These, and those of the other changes that the statement has made in `table`.
    all: []const ChangedRow,
    /// Has the partitions if the table is divided.
    leaves: ?*Leaves,
) EngineError!void {
    if (leaves) |own| {
        const needs_rows = own.needsRows();
        if (needs_rows or triggers.hasTransition()) {
            std.mem.sort(ChangedRow, changes, {}, ChangedRow.comesBefore);
        }
        if (!needs_rows) return triggers.afterStatements(all);
    } else if (!needsRows(table)) return triggers.after(changes, all);
    var arena: ast.AstArena = .init(triggers.db.allocator);
    defer arena.deinit();
    var scratch: std.heap.ArenaAllocator = .init(triggers.db.allocator);
    defer scratch.deinit();
    var cascade: Cascade = .{ .db = triggers.db, .arena = &arena, .scratch = &scratch };
    defer cascade.deinit();
    try cascade.start(table.name, triggers, changes, all, leaves);
    while (cascade.next()) |step| {
        try interrupt.goOn();
        try cascade.take(step);
    }
}

const Table = struct {
    info: TableInfo,
    has_deferrable_key: bool,
    /// The tables with a foreign key to this one, or to one that it is a partition of.
    named_by: []const NamedBy,
    /// The rows that its rows name. Null until something asks for them.
    parents: ?[]Reference = null,
    /// The rows that name its rows.
    children: ?[]Child = null,
    /// For each event: whether the triggers before a statement have run, and the place in the queue
    /// of those after it. They run once, however many rows of the parent change.
    has_begun: std.EnumArray(ast.TriggerEvent, bool) = .initFill(false),
    end: std.EnumArray(ast.TriggerEvent, usize) = .initFill(0),
    /// All rows that have changed, if a trigger has a name for them.
    changed: std.ArrayList(ChangedRow) = .empty,

    fn note(
        self: *Table,
        arena: Allocator,
        triggers: *const Triggers,
        changes: []const ChangedRow,
    ) Allocator.Error!void {
        if (triggers.hasTransition()) try self.changed.appendSlice(arena, changes);
    }
};

/// A table with a foreign key, and the table that the key names.
const NamedBy = struct { child: []const u8, parent: []const u8 };

const Child = struct {
    reference: Reference,
    table: *Table,
    /// What an action needs to write its rows. Null until there is one.
    delete: ?*Statement = null,
    update: ?*Statement = null,
    /// The UPDATE of `ON DELETE SET NULL (column)`, which changes only a part of the key.
    clear: ?*Statement = null,
};

const Statement = struct {
    target: Database.WriteTarget,
    triggers: Triggers,
    /// Null for a table without partitions, which gets a writer for each action.
    divided: ?Divided = null,

    /// For the partitions of the table that the foreign key was given to. A row can go from one to
    /// another.
    const Divided = struct {
        table: *Table,
        /// The columns that the action sets.
        places: []const u16,
        event: ast.TriggerEvent,
        writer: RowWriter,
    };
};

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
        for (self.statements.items) |statement| {
            if (statement.divided) |*divided| divided.writer.deinit();
        }
        for (self.tables.items) |table| table.info.deinit(self.db.allocator);
        for (self.statements.items) |statement| statement.target.table.deinit(self.db.allocator);
    }

    fn start(
        self: *Cascade,
        name: []const u8,
        triggers: *const Triggers,
        changes: []const ChangedRow,
        all: []const ChangedRow,
        leaves: ?*Leaves,
    ) EngineError!void {
        const table = try self.openTable(name) orelse return self.db.noTable(name);
        try table.note(self.arena.allocator(), triggers, all);
        if (leaves == null) {
            try self.wait(table, triggers, changes);
        } else try self.waitForParts(changes, leaves.?);
        for (trigger.events_after) |event| {
            table.has_begun.set(event, triggers.hasBefore(event));
            try self.waitForEnd(table, triggers, event);
        }
        // From here on, a scan sees what the statement has written.
        try self.db.advanceStatement();
    }

    // ── Queue ──

    /// As `wait`, for rows of partitions.
    fn waitForParts(
        self: *Cascade,
        changes: []const ChangedRow,
        leaves: *Leaves,
    ) EngineError!void {
        for (changes) |*change| {
            const table = try self.openTable(change.partition) orelse
                return self.db.noTable(change.partition);
            const leaf = try leaves.leafNamed(change.partition);
            try self.wait(table, &leaf.triggers, change[0..1]);
        }
    }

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
                return if (is_last) step.triggers.afterStatement(event, step.table.changed.items);
            },
        };
        if (change.new) |new| {
            const table = &step.table.info;
            if (step.table.has_deferrable_key) {
                try deferrable_key.check(self.db, self.scratch.allocator(), table, new);
            }
        }
        if (change.old != null) {
            // For a foreign key, a row that goes to another partition is an UPDATE.
            var keyed = change;
            if (change.new == null) keyed.new = change.moved;
            if (try self.changesKey(step.table, keyed)) {
                for (try self.childrenOf(step.table)) |*child| try self.follow(child, keyed);
            }
        }
        if (change.new != null) {
            for (try self.parentsOf(step.table)) |*reference| try self.check(reference, change);
        }
        try step.triggers.afterRow(change, step.table.changed.items);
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
        table.* = .{
            .info = info,
            .has_deferrable_key = deferrable_key.hasAny(&info),
            .named_by = &.{},
        };
        self.tables.appendAssumeCapacity(table);
        table.named_by = try self.namedBy(&table.info);
        return table;
    }

    fn namedBy(self: *Cascade, table: *const TableInfo) EngineError![]const NamedBy {
        const gpa = self.arena.allocator();
        var all: std.ArrayList(NamedBy) = .empty;
        for (table.children) |child| {
            try all.append(gpa, .{ .child = child, .parent = table.name });
        }
        if (table.isPartition()) if (try self.openTable(table.parent)) |parent| {
            try all.appendSlice(gpa, parent.named_by);
        };
        return all.items;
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
        for (table.named_by) |named_by| {
            const child = try self.openTable(named_by.child) orelse continue;
            if (child.info.isPartitioned()) continue; // Its partitions have the rows and the key.
            for (child.info.constraints) |constraint| {
                if (constraint.rule != .foreign_key) continue;
                const parent = constraint.rule.foreign_key.parent;
                if (!std.mem.eql(u8, parent, named_by.parent)) continue;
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
    fn changesKey(self: *Cascade, table: *const Table, change: ChangedRow) EngineError!bool {
        if (table.named_by.len == 0) return false;
        const new = change.new orelse return true;
        for (table.info.indexes) |index| {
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
        const places = if (change.new == null) reference.cleared_places else reference.places;
        switch (if (change.new == null) actions.on_delete else actions.on_update) {
            .no_action => try self.refuse(reference, key, old, .if_gone_at_the_end),
            .restrict => try self.refuse(reference, key, old, .always),
            .cascade => {
                const rows = try self.allRowsWith(reference, key, old);
                if (change.new) |new|
                    try self.updateRows(child, rows, .{ .of_parent = new }, places)
                else
                    try self.deleteRows(child, rows);
            },
            .set_null => {
                const rows = try self.allRowsWith(reference, key, old);
                try self.updateRows(child, rows, .null, places);
            },
            .set_default => {
                const rows = try self.allRowsWith(reference, key, old);
                try self.updateRows(child, rows, .default, places);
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
        const scratch = self.scratch.allocator();
        if (when != .always and try reference.hasKeyOf(self.db, scratch, old)) return;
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
    fn begin(
        self: *Cascade,
        child: *Child,
        event: ast.TriggerEvent,
        /// Those of the columns that an UPDATE changes.
        places: []const u16,
    ) EngineError!*Statement {
        const is_part = places.len < child.reference.places.len;
        const cached = switch (event) {
            .delete => &child.delete,
            .update => if (is_part) &child.clear else &child.update,
            .insert, .truncate => unreachable, // No action is one of them.
        };
        const statement = cached.* orelse if (try self.tableOfKey(child)) |table|
            try self.dividedStatement(table, event, places)
        else
            try self.newStatement(child.table, event, places);
        cached.* = statement;
        const table = if (statement.divided) |*divided| divided.table else child.table;
        if (!table.has_begun.get(event)) {
            table.has_begun.set(event, true);
            try statement.triggers.beforeStatement();
        }
        return statement;
    }

    /// The partitioned table that has the foreign key of a partition too. Null if there is none.
    fn tableOfKey(self: *Cascade, child: *const Child) EngineError!?*Table {
        if (!child.table.info.isPartition()) return null;
        const name = try child.reference.tableOfKey(self.db, self.arena.allocator());
        if (std.mem.eql(u8, name, child.table.info.name)) return null;
        return self.openTable(name);
    }

    /// The other partitions share the statement.
    fn dividedStatement(
        self: *Cascade,
        table: *Table,
        event: ast.TriggerEvent,
        places: []const u16,
    ) EngineError!*Statement {
        for (self.statements.items) |statement| {
            const divided = &(statement.divided orelse continue);
            if (divided.table != table or divided.event != event) continue;
            if (std.mem.eql(u16, divided.places, places)) return statement;
        }
        const statement = try self.newStatement(table, event, places);
        const target = &statement.target;
        statement.divided = .{
            .table = table,
            .places = places,
            .event = event,
            .writer = .init(self.db, self.arena, target, &statement.triggers, false),
        };
        const writer = &statement.divided.?.writer;
        const events = eventsOf(try self.namesOf(&table.info, places), event);
        writer.leaves = try .create(self.db, self.arena, target, writer, events);
        return statement;
    }

    fn namesOf(
        self: *Cascade,
        table: *const TableInfo,
        places: []const u16,
    ) Allocator.Error![]const []const u8 {
        const names = try self.arena.allocator().alloc([]const u8, places.len);
        for (names, places) |*name, place| name.* = table.columns[place].name;
        return names;
    }

    fn eventsOf(names: []const []const u8, event: ast.TriggerEvent) trigger.Events {
        return if (event == .delete) .{ .delete = true } else .{ .update = names };
    }

    fn newStatement(
        self: *Cascade,
        target: *Table,
        event: ast.TriggerEvent,
        places: []const u16,
    ) EngineError!*Statement {
        const gpa = self.arena.allocator();
        const table = &target.info;
        try self.statements.ensureUnusedCapacity(gpa, 1);
        const statement = try gpa.create(Statement);
        statement.divided = null;
        statement.target = try self.db.writeTarget(self.arena, table.name, .{
            .kind = if (event == .delete) .delete else .update,
            .reads_rows = false,
        });
        self.statements.appendAssumeCapacity(statement);
        statement.target.row_policies = &.{};
        const events = eventsOf(try self.namesOf(table, places), event);
        statement.triggers = try .load(self.db, self.arena, &statement.target, events);
        return statement;
    }

    fn deleteRows(self: *Cascade, child: *Child, rows: []const StoredEntry) EngineError!void {
        const db = self.db;
        const statement = try self.begin(child, .delete, child.reference.places);
        if (statement.divided) |*divided| {
            const leaf = try divided.writer.leaves.?.leafNamed(child.table.info.name);
            for (rows) |row| _ = try leaf.writer.delete(row);
            return self.finishDivided(statement);
        }
        const triggers = &statement.triggers;
        var writer: RowWriter = .init(db, self.arena, &statement.target, triggers, false);
        for (rows) |row| {
            _ = try writer.delete(row);
        }
        try writer.finish();
        try child.table.note(self.arena.allocator(), triggers, writer.done.items);
        try self.wait(child.table, triggers, writer.done.items);
        try self.waitForEnd(child.table, triggers, .delete);
        try db.advanceStatement();
    }

    /// Writes the rows that an action has changed in partitions.
    fn finishDivided(self: *Cascade, statement: *Statement) EngineError!void {
        const divided = &statement.divided.?;
        const writer = &divided.writer;
        try writer.finish();
        const done = writer.done.items;
        writer.done = .empty;
        std.mem.sort(ChangedRow, done, {}, ChangedRow.comesBefore);
        try divided.table.note(self.arena.allocator(), &statement.triggers, done);
        try self.waitForParts(done, writer.leaves.?);
        try self.waitForEnd(divided.table, &statement.triggers, divided.event);
        try self.db.advanceStatement();
    }

    fn updateRows(
        self: *Cascade,
        child: *Child,
        rows: []const StoredEntry,
        new_key: NewKey,
        places: []const u16,
    ) EngineError!void {
        const db = self.db;
        const gpa = self.arena.allocator();
        const statement = try self.begin(child, .update, places);
        const triggers = &statement.triggers;
        const assignments = try self.assignmentsOf(&child.reference, new_key, places.len);
        // The assignments read no column.
        const no_columns: executor.Row = .{ .columns = &.{}, .values = &.{}, .allocator = gpa };
        if (statement.divided) |*divided| {
            const leaf = try divided.writer.leaves.?.leafNamed(child.table.info.name);
            for (rows) |row| _ = try leaf.writer.update(row, assignments, places, &no_columns);
            return self.finishDivided(statement);
        }
        var writer: RowWriter = .init(db, self.arena, &statement.target, triggers, false);
        for (rows) |row| {
            _ = try writer.update(row, assignments, places, &no_columns);
        }
        try writer.finish();
        try child.table.note(self.arena.allocator(), triggers, writer.done.items);
        try self.wait(child.table, triggers, writer.done.items);
        try self.waitForEnd(child.table, triggers, .update);
        try db.advanceStatement();
    }

    fn assignmentsOf(
        self: *Cascade,
        reference: *const Reference,
        new_key: NewKey,
        count: usize,
    ) Allocator.Error![]const PlanNode.ProjectColumn {
        const gpa = self.arena.allocator();
        const assignments = try gpa.alloc(PlanNode.ProjectColumn, count);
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
        if (try reference.hasParentOf(self.db, scratch, new)) return;
        const key = try reference.keyOfChild(self.db, scratch, new) orelse return;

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

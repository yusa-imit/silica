//! Writes the rows that a statement changes, and fires the BEFORE triggers for each of them.
//!
//! Most statements write when all their rows are computed. If a trigger or a function can look at
//! the table in between, each row is written before the next one is computed, as in PostgreSQL. So
//! a trigger that numbers the rows with `max(number) + 1` sees the rows before its own.
//!
//! If nothing needs the rows of an INSERT once they are written, they are written and forgotten in
//! batches. So the rows of a query do not have to fit in memory.

const std = @import("std");

const ast = @import("ast.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const inside = @import("inside.zig");
const PlanNode = @import("planner.zig").PlanNode;
const stored_row = @import("stored_row.zig");
const trigger = @import("trigger.zig");
const ChangedRow = trigger.ChangedRow;
const Triggers = trigger.Triggers;
const executor = @import("executor.zig");
const Row = executor.Row;
const Value = executor.Value;

const RowUpdate = Database.RowUpdate;
const StoredEntry = Database.RowScan.StoredEntry;
const WriteTarget = Database.WriteTarget;

pub const RowWriter = struct {
    db: *Database,
    /// Owns the rows.
    arena: *ast.AstArena,
    target: *const WriteTarget,
    triggers: *const Triggers,
    /// Whether each row is written at once.
    is_prompt: bool,
    /// Whether a trigger or a function can have written to a row since the statement has read it.
    has_company: bool,
    /// Those that wait for `finish`.
    updates: std.ArrayList(RowUpdate) = .empty,
    deletes: std.ArrayList(StoredEntry) = .empty,
    inserts: std.ArrayList(ChangedRow) = .empty,
    /// What became of each row that is written, unless there are batches.
    done: std.ArrayList(ChangedRow) = .empty,
    /// How many rows are written.
    count: usize = 0,
    /// Has the rows of a batch, in place of `arena`.
    batch: ?ast.AstArena = null,

    const batch_max = 1000;

    pub fn init(
        db: *Database,
        arena: *ast.AstArena,
        target: *const WriteTarget,
        triggers: *const Triggers,
        /// Whether an expression of the statement calls a function that can change rows, or sees
        /// what the statement has done so far.
        calls_company: bool,
    ) RowWriter {
        return .{
            .db = db,
            .arena = arena,
            .target = target,
            .triggers = triggers,
            .is_prompt = calls_company or triggers.hasBeforeRow(),
            .has_company = calls_company or triggers.hasAnyBefore(),
        };
    }

    pub fn deinit(self: *RowWriter) void {
        if (self.batch) |*batch| batch.deinit();
    }

    /// One row of an UPDATE. Each expression of SET reads `row`. Returns the new values, or null
    /// if a trigger leaves the row as it is.
    pub fn update(
        self: *RowWriter,
        stored: StoredEntry,
        assignments: []const PlanNode.ProjectColumn,
        columns: []const u16,
        row: *const Row,
    ) EngineError!?[]const Value {
        const db = self.db;
        const gpa = self.arena.allocator();
        const old = try stored.dupe(gpa);
        const target = self.target;
        const given = try db.assignValues(gpa, target, assignments, columns, old.values, row);
        try self.checkUnchanged(&old);
        const change: ChangedRow = .{ .old = old.values, .new = given, .key = old.key };
        const values = try self.triggers.complete(gpa, target, change, given) orelse return null;
        const header = try db.newRowHeader();
        try self.updates.append(gpa, .{
            .key = old.key,
            .old_data = old.data,
            .old_values = old.values,
            .new_data = try stored_row.write(gpa, header, values),
            .new_values = values,
            .new_header = header,
        });
        if (self.is_prompt) try self.finish();
        return values;
    }

    /// One row of a DELETE. Returns its values, or null if a trigger leaves the row as it is.
    pub fn delete(self: *RowWriter, stored: StoredEntry) EngineError!?[]const Value {
        const gpa = self.arena.allocator();
        const old = try stored.dupe(gpa);
        try self.checkUnchanged(&old);
        const change: ChangedRow = .{ .old = old.values, .new = null, .key = old.key };
        _ = try self.triggers.beforeRow(gpa, change) orelse return null;
        try self.deletes.append(gpa, old);
        if (self.is_prompt) try self.finish();
        return old.values;
    }

    /// One row of an INSERT. Returns what is known of it by now, or null if a trigger or ON
    /// CONFLICT leaves it out.
    pub fn insert(
        self: *RowWriter,
        target: *const WriteTarget,
        given: []Value,
        on_conflict: ?*const ast.OnConflictClause,
    ) EngineError!?ChangedRow {
        const gpa = self.insertArena().allocator();
        const proposed: ChangedRow = .{ .old = null, .new = given };
        const values = try self.triggers.complete(gpa, target, proposed, given) orelse return null;
        const row: ChangedRow = .{ .old = null, .new = values };
        if (!self.is_prompt) {
            try self.inserts.append(gpa, row);
            if (self.batch == null or self.inserts.items.len < batch_max) return row;
            try self.finishInserts(target, on_conflict);
            return null;
        }
        const written = try self.write(target, &.{row}, on_conflict);
        return if (written.len == 0) null else written[0];
    }

    /// Owns a row to insert, and all that is made for it.
    pub fn insertArena(self: *RowWriter) *ast.AstArena {
        return if (self.batch) |*batch| batch else self.arena;
    }

    /// Writes the rows of `insert` that wait.
    pub fn finishInserts(
        self: *RowWriter,
        target: *const WriteTarget,
        on_conflict: ?*const ast.OnConflictClause,
    ) EngineError!void {
        _ = try self.write(target, self.inserts.items, on_conflict);
        if (self.batch) |*batch| {
            self.inserts = .empty;
            _ = batch.arena.reset(.retain_capacity);
        } else self.inserts.clearRetainingCapacity();
    }

    fn write(
        self: *RowWriter,
        target: *const WriteTarget,
        rows: []const ChangedRow,
        on_conflict: ?*const ast.OnConflictClause,
    ) EngineError![]const ChangedRow {
        const arena = self.insertArena();
        const written = try self.db.insertRows(arena, target, rows, on_conflict, self.triggers);
        self.count += written.len;
        if (self.batch == null) try self.done.appendSlice(self.arena.allocator(), written);
        return written;
    }

    /// Writes the rows of `update` and `delete` that wait.
    pub fn finish(self: *RowWriter) EngineError!void {
        const db = self.db;
        const gpa = self.arena.allocator();
        const table = &self.target.table;
        for (self.deletes.items) |*row| try self.checkUnchanged(row);
        for (self.updates.items) |*row| {
            const old: StoredEntry =
                .{ .key = row.key, .data = row.old_data, .values = row.old_values };
            try self.checkUnchanged(&old);
        }
        const outer = inside.readNow(db);
        defer db.pages.source = outer;
        try db.deleteRows(table, self.deletes.items);
        try db.updateRows(table, self.updates.items);
        for (self.deletes.items) |row| {
            try self.done.append(gpa, .{ .old = row.values, .new = null, .key = row.key });
        }
        for (self.updates.items) |row| {
            const change: ChangedRow =
                .{ .old = row.old_values, .new = row.new_values, .key = row.key };
            try self.done.append(gpa, change);
        }
        self.count += self.deletes.items.len + self.updates.items.len;
        self.deletes.clearRetainingCapacity();
        self.updates.clearRetainingCapacity();
    }

    /// Refuses a row that is no longer what the statement has read.
    fn checkUnchanged(self: *RowWriter, row: *const StoredEntry) EngineError!void {
        if (!self.has_company) return;
        const outer = inside.readNow(self.db);
        defer self.db.pages.source = outer;
        try self.db.checkUnchanged(&self.target.table, row.key, row.data);
    }
};

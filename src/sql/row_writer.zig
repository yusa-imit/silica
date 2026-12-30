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
const partition_write = @import("partition_write.zig");
const Leaf = partition_write.Leaf;
const Leaves = partition_write.Leaves;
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
    /// How many rows wait in the partitions, if there are batches.
    waiting_count: usize = 0,
    /// The partitions, if the table has its rows in them. Each has a writer of its own.
    leaves: ?*Leaves = null,
    /// The partition that this one writes to.
    leaf: ?*Leaf = null,
    /// How many rows the statement has had for partitions.
    turn_count: u64 = 0,
    /// Whether it inserts a row that an UPDATE puts into another partition.
    is_moving: bool = false,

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

    /// The writer for a partition of the table that `whole` is for.
    pub fn initForLeaf(whole: *RowWriter, leaf: *Leaf) RowWriter {
        return .{
            .db = whole.db,
            .arena = whole.insertArena(),
            .target = &leaf.target,
            .triggers = &leaf.triggers,
            .is_prompt = whole.is_prompt or leaf.triggers.hasBeforeRow(),
            .has_company = whole.has_company or leaf.triggers.hasAnyBefore(),
            .leaf = leaf,
        };
    }

    pub fn deinit(self: *RowWriter) void {
        if (self.batch) |*batch| batch.deinit();
        if (self.leaves) |leaves| leaves.deinit();
    }

    /// The writer of the statement.
    fn ofStatement(self: *RowWriter) *RowWriter {
        return if (self.leaf) |leaf| leaf.leaves.writer else self;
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
        const named = if (self.leaf) |leaf| leaf.leaves.root else target;
        const given = try db.assignValues(gpa, named, assignments, columns, old.values, row);
        try self.checkUnchanged(&old);
        const change: ChangedRow = .{ .old = old.values, .new = given, .key = old.key };
        const values = try self.triggers.proposed(gpa, target, change, given) orelse return null;
        if (self.leaf) |leaf| if (!try leaf.has(values)) return self.move(old, values);
        try db.completeRow(gpa, target, values);
        const turn = self.nextTurn();
        const header = try db.newRowHeader();
        try db.checkViews(gpa, target, values, &.{ .key = old.key, .header = header });
        try self.updates.append(gpa, .{
            .key = old.key,
            .old_data = old.data,
            .old_values = old.values,
            .new_data = try stored_row.write(gpa, header, values),
            .new_values = values,
            .new_header = header,
            .turn = turn,
        });
        if (self.is_prompt) try self.finish();
        return values;
    }

    /// An UPDATE of a row that belongs to another partition then. For the triggers, it is a DELETE
    /// and an INSERT.
    fn move(self: *RowWriter, old: StoredEntry, given: []Value) EngineError!?[]const Value {
        const gpa = self.arena.allocator();
        const leaf = self.leaf.?;
        const gone: ChangedRow = .{ .old = old.values, .new = null, .key = old.key };
        _ = try self.triggers.beforeRow(gpa, gone) orelse return null;
        var deleted = old;
        deleted.turn = self.nextTurn();
        try self.deletes.append(gpa, deleted);
        leaf.moved_count += 1;
        const statement = self.ofStatement();
        const done_count = statement.done.items.len;
        if (self.is_prompt) try self.finish();
        statement.is_moving = true;
        defer statement.is_moving = false;
        const row = try statement.insert(leaf.leaves.root, given, null) orelse return null;
        if (self.is_prompt)
            statement.done.items[done_count].moved = row.new
        else
            self.deletes.items[self.deletes.items.len - 1].moved = row.new;
        leaf.leaves.moved_to = try leaf.leaves.leafNamed(row.partition);
        return row.new;
    }

    fn nextTurn(self: *RowWriter) u64 {
        const statement = self.ofStatement();
        statement.turn_count += 1;
        return statement.turn_count;
    }

    /// One row of a DELETE. Returns its values, or null if a trigger leaves the row as it is.
    pub fn delete(self: *RowWriter, stored: StoredEntry) EngineError!?[]const Value {
        const gpa = self.arena.allocator();
        const old = try stored.dupe(gpa);
        try self.checkUnchanged(&old);
        const change: ChangedRow = .{ .old = old.values, .new = null, .key = old.key };
        _ = try self.triggers.beforeRow(gpa, change) orelse return null;
        var deleted = old;
        deleted.turn = self.nextTurn();
        try self.deletes.append(gpa, deleted);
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
        if (self.leaves) |leaves| {
            const leaf = try leaves.leafFor(given);
            leaf.target.row_policies = target.row_policies;
            const row = try leaf.writer.insert(&leaf.target, given, on_conflict) orelse return null;
            if (self.batch == null) return row;
            self.waiting_count += 1;
            if (self.waiting_count < batch_max) return row;
            try self.finishInserts(target, on_conflict);
            return null;
        }
        const gpa = self.insertArena().allocator();
        const proposed: ChangedRow = .{ .old = null, .new = given };
        const values = try self.triggers.proposed(gpa, target, proposed, given) orelse return null;
        if (self.leaf) |leaf| if (self.triggers.hasBeforeRow()) try leaf.checkStays(values);
        try self.db.completeRow(gpa, target, values);
        const partition = if (self.leaf == null) "" else target.table.name;
        const row: ChangedRow = .{
            .old = null,
            .new = values,
            .partition = partition,
            .turn = self.nextTurn(),
            .has_arrived = self.ofStatement().is_moving,
        };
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
        if (self.leaves) |leaves| {
            for (leaves.known.values()) |leaf| {
                leaf.target.row_policies = target.row_policies;
                try leaf.writer.finishInserts(&leaf.target, on_conflict);
                if (self.batch != null) leaf.writer.inserts = .empty;
            }
            self.waiting_count = 0;
        } else _ = try self.write(target, self.inserts.items, on_conflict);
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
        const statement = self.ofStatement();
        statement.count += written.len;
        if (statement.batch != null) return written;
        try statement.done.appendSlice(statement.arena.allocator(), written);
        return written;
    }

    /// Writes the rows of `update` and `delete` that wait.
    pub fn finish(self: *RowWriter) EngineError!void {
        if (self.leaves) |leaves| {
            for (leaves.known.values()) |leaf| try leaf.writer.finish();
            // An UPDATE has put them into another partition.
            const has_moved = for (leaves.known.values()) |leaf| {
                if (leaf.writer.inserts.items.len > 0) break true;
            } else false;
            if (has_moved) try self.finishInserts(leaves.root, null);
            return;
        }
        const db = self.db;
        const statement = self.ofStatement();
        const gpa = statement.arena.allocator();
        const table = &self.target.table;
        const partition = if (self.leaf == null) "" else table.name;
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
        for (self.deletes.items) |row| try statement.done.append(gpa, .{
            .old = row.values,
            .new = null,
            .key = row.key,
            .partition = partition,
            .turn = row.turn,
            .moved = row.moved,
        });
        for (self.updates.items) |row| try statement.done.append(gpa, .{
            .old = row.old_values,
            .new = row.new_values,
            .key = row.key,
            .partition = partition,
            .turn = row.turn,
        });
        statement.count += self.deletes.items.len + self.updates.items.len;
        if (self.leaf) |leaf| {
            statement.count -= leaf.moved_count; // The INSERT counts.
            leaf.moved_count = 0;
        }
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

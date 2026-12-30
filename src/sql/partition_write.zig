//! Writes to the partitions of a table. A statement names the table, and each of its rows goes to
//! the partition that takes it, with the rules, the indexes and the triggers of that one. An UPDATE
//! that changes the key of a row takes it out of its partition and puts it into another one.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const cascade = @import("cascade.zig");
const IndexInfo = @import("catalog.zig").IndexInfo;
const TableInfo = @import("catalog.zig").TableInfo;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const index_rule = @import("index_rule.zig");
const partition = @import("partition.zig");
const partition_bound = @import("partition_bound.zig");
const RowWriter = @import("row_writer.zig").RowWriter;
const schema = @import("schema.zig");
const trigger = @import("trigger.zig");
const ChangedRow = trigger.ChangedRow;
const Triggers = trigger.Triggers;
const Value = @import("executor.zig").Value;
const WriteTarget = Database.WriteTarget;

/// A partition that has rows itself.
pub const Leaf = struct {
    leaves: *Leaves,
    target: WriteTarget,
    triggers: Triggers,
    writer: RowWriter = undefined, // SAFETY: `Leaves.open` sets it.
    /// How many rows the statement has taken out of it that are in another one now.
    moved_count: usize = 0,

    /// Whether a row belongs to it.
    pub fn has(self: *const Leaf, values: []const Value) EngineError!bool {
        return std.mem.eql(u8, try self.leaves.route(values), self.target.table.name);
    }

    /// For a new row that a trigger has changed.
    pub fn checkStays(self: *const Leaf, values: []const Value) EngineError!void {
        if (try self.has(values)) return;
        const text = "moving row to another partition during a BEFORE FOR EACH ROW trigger is " ++
            "not supported";
        return self.leaves.db.refuse("0A000", "", text, .{});
    }
};

/// The partitions that a statement writes to. Each is opened when the first row goes to it.
pub const Leaves = struct {
    db: *Database,
    arena: *ast.AstArena,
    root: *const WriteTarget,
    /// The one of the statement.
    writer: *RowWriter,
    events: trigger.Events,
    levels: std.StringHashMapUnmanaged(*const Level) = .empty,
    known: std.StringArrayHashMapUnmanaged(*Leaf) = .empty,
    /// Where the last row went that an UPDATE has moved.
    moved_to: ?*Leaf = null,
    /// Has the key of one row.
    scratch: std.heap.ArenaAllocator,

    /// A partitioned table: the one that the statement names, or a partition that is divided
    /// again.
    const Level = struct { table: TableInfo, partitions: []const partition.Partition };

    /// The arena of the statement owns the result, and the caller calls `deinit`.
    pub fn create(
        db: *Database,
        arena: *ast.AstArena,
        root: *const WriteTarget,
        writer: *RowWriter,
        events: trigger.Events,
    ) EngineError!*Leaves {
        const leaves = try arena.allocator().create(Leaves);
        leaves.* = .{
            .db = db,
            .arena = arena,
            .root = root,
            .writer = writer,
            .events = events,
            .scratch = .init(db.allocator),
        };
        return leaves;
    }

    pub fn deinit(self: *Leaves) void {
        self.scratch.deinit();
        var levels = self.levels.valueIterator();
        while (levels.next()) |level| {
            const is_root = std.mem.eql(u8, level.*.table.name, self.root.table.name);
            if (!is_root) level.*.table.deinit(self.db.allocator);
        }
        for (self.known.values()) |leaf| leaf.target.table.deinit(self.db.allocator);
    }

    /// Whether something has to be done for the rows that are written.
    pub fn needsRows(self: *const Leaves) bool {
        const root = &self.root.table;
        if (root.children.len > 0 or root.isPartition()) return true;
        for (self.known.values()) |leaf| {
            const table = &leaf.target.table;
            // A foreign key can name a table between them.
            if (!std.mem.eql(u8, table.parent, root.name)) return true;
            if (leaf.triggers.items.len > 0 or table.children.len > 0) return true;
            if (cascade.checksNew(table)) return true;
        }
        return false;
    }

    /// As `needsRows`, for all partitions that there are.
    pub fn anyNeedsRows(self: *Leaves) EngineError!bool {
        const arena = self.arena.allocator();
        const names = partition.leavesOf(&self.db.catalog, arena, self.root.table.name) catch |err|
            return Database.catalogError(err);
        for (names) |name| _ = try self.leafNamed(name);
        return self.needsRows();
    }

    /// The partition that takes a row.
    pub fn leafFor(self: *Leaves, values: []const Value) EngineError!*Leaf {
        return self.leafNamed(try self.route(values));
    }

    /// The name of the table that takes a row.
    pub fn route(self: *Leaves, values: []const Value) EngineError![]const u8 {
        if (self.root.own_bound) |*own| {
            // The table is a partition itself, and its rows cannot go to another one.
            _ = self.scratch.reset(.retain_capacity);
            try own.check(self.db, self.scratch.allocator(), &self.root.table, values);
        }
        var level = try self.levelOf(self.root.table.name);
        while (true) {
            const own = try self.next(level, values) orelse return self.noPartition(level, values);
            const name = own.name;
            if (self.known.contains(name)) return name;
            if (self.levels.get(name)) |known| {
                level = known;
                continue;
            }
            const table = try self.db.openTable(name);
            errdefer table.deinit(self.db.allocator);
            if (!table.isPartitioned()) {
                _ = try self.open(table);
                return name;
            }
            level = try self.addLevel(table);
        }
    }

    fn next(
        self: *Leaves,
        level: *const Level,
        values: []const Value,
    ) EngineError!?*const partition.Partition {
        _ = self.scratch.reset(.retain_capacity);
        const gpa = self.scratch.allocator();
        const key = try partition_bound.keyValues(self.db, gpa, &level.table, values);
        const strategy = level.table.partitioning.?.strategy;
        const found = try partition_bound.find(gpa, strategy, level.partitions, key);
        return &level.partitions[found orelse return null];
    }

    fn levelOf(self: *Leaves, name: []const u8) EngineError!*const Level {
        if (self.levels.get(name)) |level| return level;
        assert(std.mem.eql(u8, name, self.root.table.name));
        return self.addLevel(self.root.table);
    }

    fn addLevel(self: *Leaves, table: TableInfo) EngineError!*const Level {
        const gpa = self.arena.allocator();
        const level = try gpa.create(Level);
        const partitions = partition.list(&self.db.catalog, gpa, table.name) catch |err|
            return Database.catalogError(err);
        level.* = .{ .table = table, .partitions = partitions };
        try self.levels.putNoClobber(gpa, table.name, level);
        return level;
    }

    pub fn leafNamed(self: *Leaves, name: []const u8) EngineError!*Leaf {
        if (self.known.get(name)) |leaf| return leaf;
        const table = try self.db.openTable(name);
        errdefer table.deinit(self.db.allocator);
        return self.open(table);
    }

    fn open(self: *Leaves, table: TableInfo) EngineError!*Leaf {
        const gpa = self.arena.allocator();
        try self.known.ensureUnusedCapacity(gpa, 1);
        const leaf = try gpa.create(Leaf);
        var events = self.events;
        // A row that goes to another partition is deleted in one and inserted into the other.
        if (events.update != null) {
            events.insert = true;
            events.delete = true;
        }
        const writes_rows = events.insert or events.update != null;
        leaf.* = .{
            .leaves = self,
            .target = try self.db.partitionTarget(self.arena, &table, self.root, writes_rows),
            .triggers = undefined, // SAFETY: set below, once it can point to the target.
        };
        leaf.target.leaf = leaf;
        leaf.triggers = try .loadForPartition(self.db, self.arena, &leaf.target, events);
        leaf.writer = .initForLeaf(self.writer, leaf);
        self.known.putAssumeCapacityNoClobber(leaf.target.table.name, leaf);
        return leaf;
    }

    fn noPartition(
        self: *Leaves,
        level: *const Level,
        values: []const Value,
    ) EngineError {
        const db = self.db;
        const table = &level.table;
        const name = schema.ownName(table.name);
        const text = "no partition of relation \"{s}\" found for row";
        const err = db.failAs("23514", EngineError.CheckConstraintViolation, "", text, .{name});
        db.detail.about(.{ .table = table.name });
        const gpa = self.scratch.allocator();
        const own = partition_bound.keyValues(db, gpa, table, values) catch return err;
        var key = Database.keyText(gpa, table, &table.partitioning.?.key, own) catch
            return error.OutOfMemory;
        key.sign = " = ";
        db.detail.explain("Partition key of the failing row contains {f}.", .{key});
        return err;
    }
};

/// What a partition asks of the rows that a statement writes to it by its own name.
pub const OwnBound = struct {
    /// First that of its parent, then that of the parent of it, and so on.
    levels: []const Level,

    const Level = struct {
        strategy: partition.Strategy,
        key: IndexInfo,
        partitions: []const partition.Partition,
        /// The one that has the row.
        name: []const u8,
    };

    /// `arena` owns the result.
    pub fn open(db: *Database, arena: Allocator, table: *const TableInfo) EngineError!OwnBound {
        var levels: std.ArrayList(Level) = .empty;
        var name = try arena.dupe(u8, table.name);
        var parent_name = try arena.dupe(u8, table.parent);
        while (parent_name.len > 0) {
            const parent = try db.openTable(parent_name);
            defer parent.deinit(db.allocator);
            const partitioning = &(parent.partitioning orelse return EngineError.StorageError);
            try levels.append(arena, .{
                .strategy = partitioning.strategy,
                .key = try dupeKey(arena, &partitioning.key),
                .partitions = partition.list(&db.catalog, arena, parent_name) catch |err|
                    return Database.catalogError(err),
                .name = name,
            });
            name = parent_name;
            parent_name = try arena.dupe(u8, parent.parent);
        }
        return .{ .levels = levels.items };
    }

    /// For a table that `parent` has not in its list yet. `partitions` is that with it.
    pub fn openFor(
        db: *Database,
        arena: Allocator,
        parent: *const TableInfo,
        partitions: []const partition.Partition,
        name: []const u8,
    ) EngineError!OwnBound {
        const partitioning = &parent.partitioning.?;
        const first: Level = .{
            .strategy = partitioning.strategy,
            .key = try dupeKey(arena, &partitioning.key),
            .partitions = partitions,
            .name = name,
        };
        const above: OwnBound = try .open(db, arena, parent);
        return .{ .levels = try std.mem.concat(arena, Level, &.{ &.{first}, above.levels }) };
    }

    pub fn has(
        self: *const OwnBound,
        db: *Database,
        scratch: Allocator,
        table: *const TableInfo,
        row: []const Value,
    ) EngineError!bool {
        return for (self.levels) |*level| {
            const values = (try index_rule.valuesOf(db, scratch, table, &level.key, row)).?;
            const partitions = level.partitions;
            const found = try partition_bound.find(scratch, level.strategy, partitions, values);
            const place = found orelse break false;
            if (!std.mem.eql(u8, partitions[place].name, level.name)) break false;
        } else true;
    }

    pub fn check(
        self: *const OwnBound,
        db: *Database,
        scratch: Allocator,
        table: *const TableInfo,
        row: []const Value,
    ) EngineError!void {
        if (try self.has(db, scratch, table, row)) return;
        const text = "new row for relation \"{s}\" violates partition constraint";
        const own = schema.ownName(table.name);
        const err = db.failAs("23514", EngineError.CheckConstraintViolation, "", text, .{own});
        db.detail.about(.{ .table = table.name });
        return db.withRow(table, row, err);
    }
};

/// The columns of a table and of its partitions have the same places.
fn dupeKey(arena: Allocator, key: *const IndexInfo) Allocator.Error!IndexInfo {
    const expressions = try arena.alloc([]const u8, key.expressions.len);
    for (expressions, key.expressions) |*to, from| to.* = try arena.dupe(u8, from);
    var copy = key.*;
    copy.index_name = try arena.dupe(u8, key.index_name);
    copy.column_name = try arena.dupe(u8, key.column_name);
    copy.other_columns = try arena.dupe(u16, key.other_columns);
    copy.expressions = expressions;
    copy.classes = &.{};
    copy.orders = &.{};
    return copy;
}

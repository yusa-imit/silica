//! Which rows an UPDATE or a DELETE changes.
//!
//! Without other tables, these are the rows of the target that WHERE takes. With them, as in
//! `UPDATE t SET ... FROM u WHERE ...`, the plan is a join of all tables, in which a scan gives the
//! rows of the target together with their keys. Every expression reads a row of that join. A row of
//! the target that comes again with another partner is left out: as in PostgreSQL, it changes once.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const engine = @import("engine.zig");
const executor = @import("executor.zig");
const explain = @import("explain.zig");
const Explanation = explain.Explanation;
const explain_plan = @import("explain_plan.zig");
const Origin = @import("hidden_column.zig").Origin;
const partition_scan = @import("partition_scan.zig");
const Leaf = @import("partition_write.zig").Leaf;
const Leaves = @import("partition_write.zig").Leaves;
const planner = @import("planner.zig");
const RowWriter = @import("row_writer.zig").RowWriter;
const select_plan = @import("select_plan.zig");
const TableInfo = @import("catalog.zig").TableInfo;

const Database = engine.Database;
const EngineError = engine.EngineError;
const ExecError = executor.ExecError;
const Expr = ast.Expr;
const PlanNode = planner.PlanNode;
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const RowScan = Database.RowScan;
const Value = executor.Value;
const WriteTarget = Database.WriteTarget;

/// The rows that a statement changes. With changes in WITH, there can be several tables.
pub const Taken = std.AutoHashMapUnmanaged(RowPlace, void);

pub const RowPlace = struct {
    table: u32,
    key: [8]u8,

    pub fn of(table: *const TableInfo, key: []const u8) RowPlace {
        return .{ .table = table.data_root_page_id, .key = key[0..8].* };
    }
};

const row_key_length = 8;

/// The rows of a target as they are stored. If it is a partitioned table, they are in its
/// partitions, and come one partition after another.
pub const TargetRows = struct {
    db: *Database,
    target: *const WriteTarget,
    wanted: Database.WantedRows,
    /// Null if the table has the rows itself.
    leaves: ?*Leaves,
    /// The names of the partitions that can have wanted rows, and the place of the next one.
    names: []const []const u8 = &.{},
    place: usize = 0,
    /// The partition that `scan` reads.
    leaf: ?*Leaf = null,
    scan: ?RowScan = null,
    /// Those that `find` uses.
    finders: std.AutoHashMapUnmanaged(*Leaf, *RowScan) = .empty,

    pub const Entry = struct {
        stored: RowScan.StoredEntry,
        /// The partition that has the row.
        leaf: ?*Leaf,
        /// Owns the row, until the next one.
        scratch: Allocator,

        /// What the row is stored in, for a statement that changes rows of `target`.
        pub fn targetOf(self: *const Entry, target: *const WriteTarget) *const WriteTarget {
            return if (self.leaf) |leaf| &leaf.target else target;
        }

        pub fn writerOf(self: *const Entry, writer: *RowWriter) *RowWriter {
            return if (self.leaf) |leaf| &leaf.writer else writer;
        }
    };

    /// In place, because the scan points to itself. What `wanted` has must live as long.
    pub fn init(
        self: *TargetRows,
        db: *Database,
        target: *const WriteTarget,
        leaves: ?*Leaves,
        wanted: *const Database.WantedRows,
    ) EngineError!void {
        self.* = .{ .db = db, .target = target, .wanted = wanted.*, .leaves = leaves };
        const own = leaves orelse {
            self.scan = @as(RowScan, undefined);
            errdefer self.scan = null;
            return self.scan.?.initFor(db, &target.table, wanted);
        };
        const parts = try self.wanted.read(db, own.arena, &target.table);
        self.names = try partition_scan.choose(&parts);
        _ = try self.nextPart();
    }

    pub fn deinit(self: *TargetRows) void {
        if (self.scan) |*scan| scan.deinit();
        var finders = self.finders.valueIterator();
        while (finders.next()) |scan| scan.*.deinit();
    }

    /// Goes on to the next partition. False if there is none.
    pub fn nextPart(self: *TargetRows) EngineError!bool {
        const leaves = self.leaves orelse return false;
        if (self.scan) |*scan| scan.deinit();
        self.scan = null;
        if (self.place == self.names.len) return false;
        const leaf = try leaves.leafNamed(self.names[self.place]);
        self.leaf = leaf;
        self.place += 1;
        self.scan = @as(RowScan, undefined);
        errdefer self.scan = null;
        try self.scan.?.initFor(self.db, &leaf.target.table, &self.wanted);
        return true;
    }

    /// The next row of the table or partition, valid until the next call.
    pub fn next(self: *TargetRows) EngineError!?Entry {
        const scan = if (self.scan) |*own| own else return null;
        const stored = try scan.next() orelse return null;
        return .{ .stored = stored, .leaf = self.leaf, .scratch = scan.scratch.allocator() };
    }

    /// The row with a key that a join has, valid until the next call.
    pub fn find(self: *TargetRows, key: []const u8) EngineError!?Entry {
        const leaf = try self.leafOf(key);
        const scan = try self.finder(leaf);
        const stored = try scan.find(key[0..row_key_length]) orelse return null;
        return .{ .stored = stored, .leaf = leaf, .scratch = scan.scratch.allocator() };
    }

    /// `key` is one that a join has.
    pub fn placeOf(self: *TargetRows, key: []const u8) EngineError!RowPlace {
        const target = if (try self.leafOf(key)) |leaf| &leaf.target else self.target;
        return .of(&target.table, key);
    }

    fn leafOf(self: *TargetRows, key: []const u8) EngineError!?*Leaf {
        const leaves = self.leaves orelse return null;
        return try leaves.leafNamed(key[row_key_length..]);
    }

    fn finder(self: *TargetRows, maybe_leaf: ?*Leaf) EngineError!*RowScan {
        const leaf = maybe_leaf orelse return &self.scan.?;
        const gpa = self.leaves.?.arena.allocator();
        const found = try self.finders.getOrPut(gpa, leaf);
        if (found.found_existing) return found.value_ptr.*;
        errdefer _ = self.finders.remove(leaf);
        const scan = try gpa.create(RowScan);
        try scan.init(self.db, &leaf.target.table);
        found.value_ptr.* = scan;
        return scan;
    }
};

/// The rows of the target, one after the other. Nothing may be written before the last one, unless
/// the statement is frozen (`inside.zig`): every expression reads the tables as they were before.
pub const ChangedRows = struct {
    db: *Database,
    target: *const WriteTarget,
    /// The WHERE. Null in a join, which has it inside.
    predicate: ?*const Expr,
    rows: TargetRows,
    join: ?Join,
    /// Gets each row that `next` gives. Null if no row can come twice.
    taken: ?*Taken,
    /// Is `taken` if the caller has none.
    own_taken: Taken = .empty,
    /// Count for EXPLAIN the rows that are read, and those that are changed, of the table or of
    /// each partition. A join counts itself.
    watches: []explain_plan.TargetWatches = &.{},
    /// Counts the rows of several partitions.
    append_watch: ?explain.Watch = null,

    /// Where the rows come from.
    pub const Source = struct {
        plan: *const PlanNode,
        /// Whether the plan has other tables than the target.
        is_joined: bool,
        /// Has the queries of WITH that the plan can read.
        ops: *const engine.OperatorChain,
    };

    pub const Found = struct {
        entry: TargetRows.Entry,
        /// What the expressions of the statement can read.
        row: Row,
    };

    /// Rows that are in `taken` are left out. In place, because the scan points to itself.
    pub fn init(
        self: *ChangedRows,
        db: *Database,
        target: *const WriteTarget,
        leaves: ?*Leaves,
        source: Source,
        taken: ?*Taken,
    ) EngineError!void {
        const is_joined = source.is_joined;
        const is_filter = source.plan.* == .filter;
        self.* = .{
            .db = db,
            .target = target,
            .predicate = if (!is_joined and is_filter) source.plan.filter.predicate else null,
            .rows = undefined, // SAFETY: set below.
            .join = null,
            .taken = taken,
        };
        // A row of the target can have several partners.
        if (is_joined and taken == null) self.taken = &self.own_taken;
        if (is_joined) self.join = try .open(db, source);
        errdefer if (self.join) |*join| join.close();
        var own_arena: std.heap.ArenaAllocator = .init(db.allocator);
        defer own_arena.deinit();
        const arena = if (leaves) |own| own.arena.allocator() else own_arena.allocator();
        const wanted: Database.WantedRows = .{
            .name = if (self.predicate == null) "" else source.plan.filter.input.scan.name(),
            .condition = if (self.predicate) |own|
                try target.onTable(arena, own)
            else
                null,
            .outer = target.scope,
            .rules = target.conditions,
        };
        try self.rows.init(db, target, leaves, &wanted);
        if (is_joined) return;
        errdefer self.rows.deinit();
        if (db.explanation) |explanation| {
            self.watches = try self.describe(explanation, source.plan);
        }
    }

    fn describe(
        self: *ChangedRows,
        explanation: *Explanation,
        plan: *const PlanNode,
    ) EngineError![]explain_plan.TargetWatches {
        const wanted = &self.rows.wanted;
        const leaves = self.rows.leaves orelse {
            const watches = try explain_plan.target(explanation, self.target, plan, wanted, 0);
            return explanation.arena.dupe(explain_plan.TargetWatches, &.{watches});
        };
        const names = self.rows.names;
        const all = try explanation.arena.alloc(explain_plan.TargetWatches, names.len);
        for (all, names, 1..) |*watches, name, i| {
            const target = &(try leaves.leafNamed(name)).target;
            watches.* = try explain_plan.target(explanation, target, plan, wanted, i);
        }
        self.append_watch = try explain_plan.appendTargets(explanation, names.len);
        return all;
    }

    pub fn deinit(self: *ChangedRows) void {
        self.rows.deinit();
        if (self.join) |*join| join.close();
        self.own_taken.deinit(self.db.allocator);
    }

    /// The result is valid until the next call.
    pub fn next(self: *ChangedRows) EngineError!?Found {
        if (self.join != null) return self.nextJoined();
        if (self.append_watch) |*watch| watch.begin();
        const found = try self.nextOfAll();
        if (self.append_watch) |*watch| watch.end(found != null);
        return found;
    }

    fn nextOfAll(self: *ChangedRows) EngineError!?Found {
        while (true) {
            const watches = self.watchesNow();
            if (watches) |own| own.kept.begin();
            const found = try self.nextOfPart(watches);
            if (watches) |own| own.kept.end(found != null);
            if (found != null) return found;
            if (!try self.rows.nextPart()) return null;
        }
    }

    fn watchesNow(self: *ChangedRows) ?*explain_plan.TargetWatches {
        if (self.watches.len == 0) return null;
        return &self.watches[self.rows.place -| 1];
    }

    fn nextJoined(self: *ChangedRows) EngineError!?Found {
        const join = &self.join.?;
        while (try join.next()) |key| {
            if (!try self.take(try self.rows.placeOf(key))) continue;
            const entry = try self.rows.find(key) orelse continue;
            return .{ .entry = entry, .row = join.row.? };
        }
        return null;
    }

    /// The next row of the table or partition that is read now.
    fn nextOfPart(self: *ChangedRows, watches: ?*explain_plan.TargetWatches) EngineError!?Found {
        const db = self.db;
        while (true) {
            if (watches) |own| own.scanned.begin();
            const found = try self.rows.next();
            if (watches) |own| own.scanned.end(found != null);
            const entry = found orelse return null;
            const target = entry.targetOf(self.target);
            const scratch = entry.scratch;
            const origin = entry.stored.origin();
            const values = entry.stored.values;
            if (!try db.takesRow(scratch, target, self.predicate, values, &origin)) continue;
            if (!try self.take(.of(&target.table, entry.stored.key))) continue;
            const row = try db.namedRow(scratch, target, values, &origin);
            return .{ .entry = entry, .row = row };
        }
    }

    /// False if the statement changes the row already.
    fn take(self: *ChangedRows, place: RowPlace) Allocator.Error!bool {
        const taken = self.taken orelse return true;
        return !(try taken.getOrPut(self.db.allocator, place)).found_existing;
    }

    /// What RETURNING reads for the row that `next` gave last. `values` are those of the target
    /// after the statement, and `origin` is the row that has them. `gpa` owns the rest.
    pub fn after(
        self: *ChangedRows,
        gpa: Allocator,
        /// What has the row now: the target, or a partition.
        target: *const WriteTarget,
        values: []const Value,
        origin: *const Origin,
    ) EngineError!Row {
        const join = if (self.join) |*join| join else {
            return self.db.namedRow(gpa, target, values, origin);
        };
        if (target.view != null) {
            const row = try self.db.namedRow(gpa, target, values, origin);
            return join.after(gpa, row.values);
        }
        const table = target.hidden_table orelse return join.after(gpa, values);
        const all = try std.mem.concat(gpa, Value, &.{ values, &origin.values(table) });
        return join.after(gpa, all);
    }
};

/// The rows of the target with their partners.
pub const Join = struct {
    db: *Database,
    rows: RowIterator,
    ops: *engine.OperatorChain,
    /// The last one that `rows` gave.
    row: ?Row = null,
    /// The columns, once there is a row that RETURNING reads.
    names: ?[]const []const u8 = null,
    /// Where the key is in each row.
    key_place: ?usize = null,

    pub fn open(db: *Database, source: ChangedRows.Source) EngineError!Join {
        const ops = try db.allocator.create(engine.OperatorChain);
        ops.* = .{ .common = source.ops.common, .outer_row = source.ops.outer_row };
        errdefer ops.deinit(db.allocator);
        const plan: planner.LogicalPlan = .{ .root = source.plan, .plan_type = .select_query };
        return .{ .db = db, .rows = try db.openQuery(plan, ops), .ops = ops };
    }

    pub fn close(self: *Join) void {
        if (self.row) |*row| row.deinit();
        self.rows.close();
        self.ops.deinit(self.db.allocator);
    }

    /// The key of the row of the target in the next row.
    fn next(self: *Join) EngineError!?[]const u8 {
        const row = try self.nextRow() orelse return null;
        return row.values[self.key_place.?].blob;
    }

    /// The result is valid until the next call.
    pub fn nextRow(self: *Join) EngineError!?*const Row {
        if (self.row) |*row| row.deinit();
        self.row = null;
        self.row = self.rows.next() catch |err| return engine.rowError(err);
        const row = if (self.row) |*row| row else return null;
        if (self.key_place == null) self.key_place = findKey(row.columns);
        return row;
    }

    /// The scan of the target gives its columns, the hidden ones if they are asked for, and the
    /// key behind them.
    pub fn findKey(columns: []const []const u8) usize {
        for (columns, 0..) |column, i| {
            if (std.mem.eql(u8, executor.bareName(column), select_plan.row_key)) return i;
        }
        unreachable; // SAFETY: `withKey` puts it there, and joins keep all columns.
    }

    /// `new_values` has one for each column of the table or view that the statement names, the
    /// hidden ones with them.
    fn after(self: *Join, gpa: Allocator, new_values: []const Value) Allocator.Error!Row {
        const row = &self.row.?;
        const names = self.names orelse names: {
            // The operators keep the names, and they are gone when RETURNING reads the row.
            const names = try gpa.alloc([]const u8, row.columns.len);
            for (names, row.columns) |*to, from| to.* = try gpa.dupe(u8, from);
            break :names names;
        };
        self.names = names;
        const values = try gpa.alloc(Value, row.values.len);
        const end = self.key_place.?;
        const start = end - new_values.len;
        for (values, row.values, 0..) |*to, from, i| {
            to.* = if (i >= start and i < end) new_values[i - start] else try from.dupe(gpa);
        }
        return .{ .columns = names, .values = values, .allocator = gpa, .outer = row.outer };
    }
};

/// Gives the rows of the table that a statement changes, with their keys in one more column.
pub const TargetScanOp = struct {
    db: *Database,
    table: TableInfo,
    names: []const []const u8,
    /// The number of the table if the statement can name its hidden columns.
    hidden_table: ?u32,
    /// The name of the table if it is a partition of the target. It stands behind each key.
    part: ?[]const u8,
    arena: std.heap.ArenaAllocator,
    scan: RowScan,

    /// Rows that are not wanted can be left out. The caller calls `destroy`.
    pub fn create(
        db: *Database,
        plan: PlanNode.Scan,
        wanted: *const Database.WantedRows,
    ) EngineError!*TargetScanOp {
        const gpa = db.allocator;
        const self = try gpa.create(TargetScanOp);
        errdefer gpa.destroy(self);
        const table = try db.openTable(plan.table);
        errdefer table.deinit(gpa);
        self.* = .{
            .db = db,
            .table = table,
            .names = &.{},
            .hidden_table = if (plan.shows_hidden) try db.numberOfTable(plan.table) else null,
            .part = if (plan.root == null) null else plan.table,
            .arena = .init(gpa),
            .scan = undefined,
        };
        errdefer self.arena.deinit();
        const arena = self.arena.allocator();
        const names = try arena.alloc([]const u8, plan.columns.len);
        for (names, plan.columns) |*name, column| {
            name.* = try executor.qualifiedName(arena, plan.name(), column.column);
        }
        self.names = names;
        try self.scan.initFor(db, &self.table, wanted);
        return self;
    }

    pub fn destroy(self: *TargetScanOp) void {
        const gpa = self.db.allocator;
        self.scan.deinit();
        self.arena.deinit();
        self.table.deinit(gpa);
        gpa.destroy(self);
    }

    pub fn next(self: *TargetScanOp) ExecError!?Row {
        const gpa = self.db.allocator;
        const found = self.scan.next() catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.Stopped => error.Stopped,
            else => error.StorageError,
        };
        const stored = found orelse return null;
        assert(stored.key.len == row_key_length);
        const values = try gpa.alloc(Value, self.names.len);
        var count: usize = 0;
        errdefer {
            for (values[0..count]) |value| value.free(gpa);
            gpa.free(values);
        }
        for (stored.values) |value| {
            values[count] = try value.dupe(gpa);
            count += 1;
        }
        if (self.hidden_table) |number| {
            const hidden = stored.origin().values(number);
            @memcpy(values[count..][0..hidden.len], &hidden);
            count += hidden.len;
        }
        const part = self.part orelse "";
        values[count] = .{ .blob = try std.mem.concat(gpa, u8, &.{ stored.key, part }) };
        count += 1;
        assert(count == values.len);
        const names = try gpa.dupe([]const u8, self.names);
        return .{ .columns = names, .values = values, .allocator = gpa };
    }

    /// `destroy` does the rest.
    pub fn close(_: *TargetScanOp) void {}

    pub fn columns(self: *TargetScanOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return gpa.dupe([]const u8, self.names);
    }

    pub fn iterator(self: *TargetScanOp) RowIterator {
        return RowIterator.from(self);
    }
};

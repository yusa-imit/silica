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
const explain_plan = @import("explain_plan.zig");
const Origin = @import("hidden_column.zig").Origin;
const planner = @import("planner.zig");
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

/// The rows of the target, one after the other. Nothing may be written before the last one, unless
/// the statement is frozen (`inside.zig`): every expression reads the tables as they were before.
pub const ChangedRows = struct {
    db: *Database,
    target: *const WriteTarget,
    /// The WHERE. Null in a join, which has it inside.
    predicate: ?*const Expr,
    scan: RowScan,
    join: ?Join,
    /// Gets each row that `next` gives. Null if no row can come twice.
    taken: ?*Taken,
    /// Is `taken` if the caller has none.
    own_taken: Taken = .empty,
    /// Count for EXPLAIN the rows that are read, and those that are changed. A join counts itself.
    watches: ?explain_plan.TargetWatches = null,

    /// Where the rows come from.
    pub const Source = struct {
        plan: *const PlanNode,
        /// Whether the plan has other tables than the target.
        is_joined: bool,
        /// Has the queries of WITH that the plan can read.
        ops: *const engine.OperatorChain,
    };

    pub const Found = struct {
        stored: RowScan.StoredEntry,
        /// What the expressions of the statement can read.
        row: Row,
    };

    /// Rows that are in `taken` are left out. In place, because the scan points to itself.
    pub fn init(
        self: *ChangedRows,
        db: *Database,
        target: *const WriteTarget,
        source: Source,
        taken: ?*Taken,
    ) EngineError!void {
        const is_joined = source.is_joined;
        const is_filter = source.plan.* == .filter;
        self.* = .{
            .db = db,
            .target = target,
            .predicate = if (!is_joined and is_filter) source.plan.filter.predicate else null,
            .scan = undefined,
            .join = null,
            .taken = taken,
        };
        // A row of the target can have several partners.
        if (is_joined and taken == null) self.taken = &self.own_taken;
        if (is_joined) self.join = try .open(db, source);
        errdefer if (self.join) |*join| join.close();
        var arena: std.heap.ArenaAllocator = .init(db.allocator);
        defer arena.deinit();
        const wanted: Database.WantedRows = .{
            .name = if (self.predicate == null) "" else source.plan.filter.input.scan.name(),
            .condition = if (self.predicate) |own|
                try target.onTable(arena.allocator(), own)
            else
                null,
            .outer = target.scope,
            .rules = target.conditions,
        };
        try self.scan.initFor(db, &target.table, &wanted);
        if (is_joined) return;
        if (db.explanation) |explanation| {
            self.watches = try explain_plan.target(explanation, target, source.plan, &wanted);
        }
    }

    pub fn deinit(self: *ChangedRows) void {
        self.scan.deinit();
        if (self.join) |*join| join.close();
        self.own_taken.deinit(self.db.allocator);
    }

    /// The result is valid until the next call.
    pub fn next(self: *ChangedRows) EngineError!?Found {
        if (self.watches) |*watches| watches.kept.begin();
        const found = try self.findNext();
        if (self.watches) |*watches| watches.kept.end(found != null);
        return found;
    }

    fn findNext(self: *ChangedRows) EngineError!?Found {
        const db = self.db;
        if (self.join) |*join| {
            while (try join.next()) |key| {
                if (!try self.take(key)) continue;
                const stored = try self.scan.find(key) orelse continue;
                return .{ .stored = stored, .row = join.row.? };
            }
            return null;
        }
        while (true) {
            if (self.watches) |*watches| watches.scanned.begin();
            const found = try self.scan.next();
            if (self.watches) |*watches| watches.scanned.end(found != null);
            const stored = found orelse return null;
            const scratch = self.scan.scratch.allocator();
            const origin = stored.origin();
            const values = stored.values;
            if (!try db.takesRow(scratch, self.target, self.predicate, values, &origin)) continue;
            if (!try self.take(stored.key)) continue;
            const row = try db.namedRow(scratch, self.target, values, &origin);
            return .{ .stored = stored, .row = row };
        }
    }

    /// False if the statement changes the row already.
    fn take(self: *ChangedRows, key: []const u8) Allocator.Error!bool {
        const taken = self.taken orelse return true;
        const place: RowPlace = .of(&self.target.table, key);
        return !(try taken.getOrPut(self.db.allocator, place)).found_existing;
    }

    /// What RETURNING reads for the row that `next` gave last. `values` are those of the target
    /// after the statement, and `origin` is the row that has them. `gpa` owns the rest.
    pub fn after(
        self: *ChangedRows,
        gpa: Allocator,
        values: []const Value,
        origin: *const Origin,
    ) EngineError!Row {
        const join = if (self.join) |*join| join else {
            return self.db.namedRow(gpa, self.target, values, origin);
        };
        const table = self.target.hidden_table orelse return join.after(gpa, values);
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
        if (self.key_place == null) self.key_place = findKey(row);
        return row;
    }

    /// The scan of the target gives its columns, the hidden ones if they are asked for, and the
    /// key behind them.
    fn findKey(row: *const Row) usize {
        for (row.columns, 0..) |column, i| {
            if (std.mem.eql(u8, executor.bareName(column), select_plan.row_key)) return i;
        }
        unreachable; // SAFETY: `planTargetScan` puts it there, and joins keep all columns.
    }

    /// `new_values` has one for each column of the target, the hidden ones with them.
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
        assert(stored.key.len == 8);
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
        values[count] = .{ .blob = try gpa.dupe(u8, stored.key) };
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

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

/// The rows of the target, one after the other. Nothing may be written before the last one, so that
/// every expression reads the tables as they were before the statement.
pub const ChangedRows = struct {
    db: *Database,
    target: *const WriteTarget,
    /// The WHERE. Null in a join, which has it inside.
    predicate: ?*const Expr,
    scan: RowScan,
    join: ?Join,

    pub const Found = struct {
        stored: RowScan.StoredEntry,
        /// What the expressions of the statement can read.
        row: Row,
    };

    /// `rows` is the plan for the rows. In place, because the scan points to itself.
    pub fn init(
        self: *ChangedRows,
        db: *Database,
        target: *const WriteTarget,
        is_joined: bool,
        rows: *const PlanNode,
    ) EngineError!void {
        self.* = .{
            .db = db,
            .target = target,
            .predicate = if (!is_joined and rows.* == .filter) rows.filter.predicate else null,
            .scan = undefined,
            .join = null,
        };
        if (is_joined) self.join = try .open(db, rows);
        errdefer if (self.join) |*join| join.close();
        try self.scan.initFor(db, &target.table, target.onTable(self.predicate));
    }

    pub fn deinit(self: *ChangedRows) void {
        self.scan.deinit();
        if (self.join) |*join| join.close();
    }

    /// The result is valid until the next call.
    pub fn next(self: *ChangedRows) EngineError!?Found {
        const db = self.db;
        if (self.join) |*join| {
            while (try join.next()) |key| {
                const stored = try self.scan.find(key) orelse continue;
                try db.lockRow(&self.target.table, stored.key);
                return .{ .stored = stored, .row = join.row.? };
            }
            return null;
        }
        while (try self.scan.next()) |stored| {
            const scratch = self.scan.scratch.allocator();
            if (!try db.takesRow(scratch, self.target, self.predicate, stored.values)) continue;
            try db.lockRow(&self.target.table, stored.key);
            const row = try db.namedRow(scratch, self.target, stored.values);
            return .{ .stored = stored, .row = row };
        }
        return null;
    }

    /// What RETURNING reads for the row that `next` gave last. `values` are those of the target
    /// after the statement. `gpa` owns the rest.
    pub fn after(self: *ChangedRows, gpa: Allocator, values: []const Value) EngineError!Row {
        if (self.join) |*join| return join.after(gpa, values);
        return self.db.namedRow(gpa, self.target, values);
    }
};

/// The rows of the target with their partners.
const Join = struct {
    db: *Database,
    rows: RowIterator,
    ops: *engine.OperatorChain,
    /// The last one that `rows` gave.
    row: ?Row = null,
    /// The keys of the rows of the target that came already.
    seen: std.AutoHashMapUnmanaged([8]u8, void) = .empty,
    /// The columns, once there is a row that RETURNING reads.
    names: ?[]const []const u8 = null,

    fn open(db: *Database, rows: *const PlanNode) EngineError!Join {
        const ops = try db.allocator.create(engine.OperatorChain);
        ops.* = .{};
        errdefer ops.deinit(db.allocator);
        const plan: planner.LogicalPlan = .{ .root = rows, .plan_type = .select_query };
        return .{ .db = db, .rows = try db.openQuery(plan, ops), .ops = ops };
    }

    fn close(self: *Join) void {
        if (self.row) |*row| row.deinit();
        self.rows.close();
        self.ops.deinit(self.db.allocator);
        self.seen.deinit(self.db.allocator);
    }

    /// The key of the next row of the target that did not come before.
    fn next(self: *Join) EngineError!?[]const u8 {
        while (true) {
            if (self.row) |*row| row.deinit();
            self.row = null;
            self.row = self.rows.next() catch |err| return engine.rowError(err);
            const row = self.row orelse return null;
            const key = row.values[keyPlace(&row)].blob;
            const entry = try self.seen.getOrPut(self.db.allocator, key[0..8].*);
            if (!entry.found_existing) return key;
        }
    }

    /// The scan of the target gives its columns, and the key behind them.
    fn keyPlace(row: *const Row) usize {
        for (row.columns, 0..) |column, i| {
            if (std.mem.eql(u8, executor.bareName(column), select_plan.row_key)) return i;
        }
        unreachable; // SAFETY: `select_plan.planBeside` puts it there, and joins keep all columns.
    }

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
        const end = keyPlace(row);
        const start = end - new_values.len;
        for (values, row.values, 0..) |*to, from, i| {
            to.* = if (i >= start and i < end) new_values[i - start] else try from.dupe(gpa);
        }
        return .{ .columns = names, .values = values, .allocator = gpa };
    }
};

/// Gives the rows of the table that a statement changes, with their keys in one more column.
pub const TargetScanOp = struct {
    db: *Database,
    table: TableInfo,
    names: []const []const u8,
    arena: std.heap.ArenaAllocator,
    scan: RowScan,

    /// Rows that `condition` does not take can be left out. The caller calls `destroy`.
    pub fn create(
        db: *Database,
        plan: PlanNode.Scan,
        condition: ?*const Expr,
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
            .arena = .init(gpa),
            .scan = undefined,
        };
        errdefer self.arena.deinit();
        const arena = self.arena.allocator();
        const names = try arena.alloc([]const u8, table.columns.len + 1);
        for (names[0..table.columns.len], table.columns) |*name, column| {
            name.* = try executor.qualifiedName(arena, plan.alias orelse plan.table, column.name);
        }
        const key = select_plan.row_key;
        names[table.columns.len] =
            try executor.qualifiedName(arena, plan.alias orelse plan.table, key);
        self.names = names;
        try self.scan.initFor(db, &self.table, condition);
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

//! The rows that a query gives a new table: those of CREATE TABLE AS and of a materialized view.
//! They are read and written in batches, so that they do not have to fit in memory.

const std = @import("std");

const ast = @import("ast.zig");
const catalog = @import("catalog.zig");
const change = @import("change.zig");
const ColumnInfo = catalog.ColumnInfo;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const RowIterator = executor.RowIterator;
const Value = executor.Value;
const trigger = @import("trigger.zig");
const ChangedRow = trigger.ChangedRow;
const Triggers = trigger.Triggers;

pub const NewRows = struct {
    db: *Database,
    columns: []const ColumnInfo,
    ops: *engine.OperatorChain,
    source: RowIterator,
    is_at_end: bool = false,
    /// Owns `rows`.
    batch: ast.AstArena,
    rows: std.ArrayList(ChangedRow) = .empty,

    const batch_max = 1000;

    /// Reads the first batch, so that most queries that fail do so before there is a table.
    /// `arena` and `columns` have to stay until `deinit`.
    pub fn open(
        db: *Database,
        arena: *ast.AstArena,
        columns: []const ColumnInfo,
        query: ast.Stmt,
    ) EngineError!NewRows {
        // The query sees what the statements before it in the transaction have done.
        try db.advanceStatement();
        const ops, const source = try openQuery(db, arena, query);
        var new: NewRows = .{
            .db = db,
            .columns = columns,
            .ops = ops,
            .source = source,
            .batch = .init(db.allocator),
        };
        errdefer {
            new.source.close();
            ops.deinit(db.allocator);
            new.batch.deinit();
        }
        try new.read();
        return new;
    }

    fn openQuery(
        db: *Database,
        arena: *ast.AstArena,
        query: ast.Stmt,
    ) EngineError!struct { *engine.OperatorChain, RowIterator } {
        if (query.select.with.hasChanges()) {
            // The changes come first, and the rows wait in memory until they are done.
            const plan = try db.planOf(arena, query, &.{}, .none);
            const result = try change.run(db, arena, &plan);
            return .{ result._ops.?, result.rows.? };
        }
        const typed = try db.typedQuery(arena, query);
        const ops = try db.allocator.create(engine.OperatorChain);
        ops.* = .{};
        errdefer ops.deinit(db.allocator);
        return .{ ops, try db.openSelect(arena, &typed.select, &.{}, ops) };
    }

    pub fn deinit(self: *NewRows) void {
        self.source.close();
        self.ops.deinit(self.db.allocator);
        self.batch.deinit();
    }

    /// Writes all rows and returns how many there are. `arena` belongs to the statement.
    pub fn write(
        self: *NewRows,
        arena: *ast.AstArena,
        target: *const Database.WriteTarget,
    ) EngineError!u64 {
        const triggers: Triggers = try .load(self.db, arena, target, .{ .insert = true });
        var count: u64 = 0;
        while (self.rows.items.len > 0) {
            const rows = self.rows.items;
            const written = try self.db.insertRows(&self.batch, target, rows, null, &triggers);
            count += written.len;
            try self.read();
        }
        return count;
    }

    /// Puts the next batch in the place of the one before it.
    fn read(self: *NewRows) EngineError!void {
        self.rows = .empty;
        _ = self.batch.arena.reset(.retain_capacity);
        const gpa = self.batch.allocator();
        while (!self.is_at_end and self.rows.items.len < batch_max) {
            const found = self.source.next() catch |err| return engine.rowError(err);
            var row = found orelse {
                self.is_at_end = true;
                return;
            };
            defer row.deinit();
            if (row.values.len != self.columns.len) {
                // `SELECT *` of a materialized view, and its table has another column since then.
                const text = "the query gives {d} columns now, and the view has {d}";
                const counts = .{ row.values.len, self.columns.len };
                return self.db.refuse("0A000", "", text, counts);
            }
            const values = try gpa.alloc(Value, self.columns.len);
            for (values, row.values, self.columns) |*value, own, *column| {
                value.* = try self.db.valueFor(gpa, column, own);
            }
            try self.rows.append(gpa, .{ .old = null, .new = values });
        }
    }
};

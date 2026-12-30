//! Finds the partition that has a row of a partitioned table, for somebody who does not write to
//! it: a foreign key can name such a table. What it reads of the catalog stays in memory up to the
//! end of the statement.

const std = @import("std");
const Allocator = std.mem.Allocator;

const TableInfo = @import("catalog.zig").TableInfo;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const partition = @import("partition.zig");
const partition_bound = @import("partition_bound.zig");
const Value = @import("executor.zig").Value;

pub const Routes = struct {
    gpa: Allocator,
    /// By the names of their tables.
    known: std.StringHashMapUnmanaged(*Known) = .empty,

    const Known = struct {
        /// Has the partitions.
        arena: std.heap.ArenaAllocator,
        table: TableInfo,
        partitions: []const partition.Partition,
        /// `Catalog.table_version` when it was read.
        table_version: u64,
    };

    pub fn init(gpa: Allocator) Routes {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *Routes) void {
        self.forget();
        self.known.deinit(self.gpa);
    }

    pub fn forget(self: *Routes) void {
        if (self.known.size == 0) return;
        var all = self.known.valueIterator();
        while (all.next()) |own| self.free(own.*);
        self.known.clearRetainingCapacity();
    }

    fn free(self: *Routes, own: *Known) void {
        own.table.deinit(self.gpa);
        own.arena.deinit();
        self.gpa.destroy(own);
    }

    fn of(self: *Routes, db: *Database, name: []const u8) EngineError!*const Known {
        if (self.known.get(name)) |own| {
            if (own.table_version == db.catalog.table_version) return own;
            self.forget();
        }
        const own = try self.gpa.create(Known);
        errdefer self.gpa.destroy(own);
        own.* = .{
            .arena = .init(self.gpa),
            .table = undefined, // SAFETY: the next step sets it.
            .partitions = &.{},
            .table_version = db.catalog.table_version,
        };
        errdefer own.arena.deinit();
        own.table = try db.openTable(name);
        errdefer own.table.deinit(self.gpa);
        const arena = own.arena.allocator();
        if (own.table.isPartitioned()) {
            own.partitions = partition.list(&db.catalog, arena, name) catch |err|
                return Database.catalogError(err);
        }
        try self.known.putNoClobber(self.gpa, own.table.name, own);
        return own;
    }

    /// The table that has a row of `table`: one of its partitions, or null if there is none for the
    /// row. The result is valid until the next statement changes the catalog.
    pub fn leafFor(
        self: *Routes,
        db: *Database,
        scratch: Allocator,
        table: []const u8,
        row: []const Value,
    ) EngineError!?*const TableInfo {
        var own = try self.of(db, table);
        while (own.table.partitioning) |*partitioning| {
            const key = try partition_bound.keyValues(db, scratch, &own.table, row);
            const strategy = partitioning.strategy;
            const found = try partition_bound.find(scratch, strategy, own.partitions, key);
            own = try self.of(db, own.partitions[found orelse return null].name);
        }
        return &own.table;
    }
};

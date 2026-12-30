//! The statements of a dump that make partitions. Each is a table of its own first, with its rows,
//! and becomes a part of its parent afterwards, as `pg_dump` does it. So the indexes and the
//! constraints of the partitions keep their names.

const std = @import("std");
const Allocator = std.mem.Allocator;

const catalog = @import("catalog.zig");
const Constraint = catalog.Constraint;
const TableInfo = catalog.TableInfo;
const Dump = @import("dump.zig").Dump;
const partition = @import("partition.zig");
const partition_alter = @import("partition_alter.zig");
const partition_bound = @import("partition_bound.zig");

/// ` PARTITION BY RANGE (at)`, behind the columns.
pub fn writeKey(dump: *Dump, table: *const TableInfo) !void {
    const partitioning = if (table.partitioning) |*own| own else return;
    try dump.out.writeAll(switch (partitioning.strategy) {
        .range => " PARTITION BY RANGE ",
        .list => " PARTITION BY LIST ",
        .hash => " PARTITION BY HASH ",
    });
    try dump.writeIndexParts(table, &partitioning.key, null);
}

/// Whether the constraint comes with `writeAll` or from the parent, and not with the table.
pub fn makes(
    dump: *Dump,
    table: *const TableInfo,
    constraint: *const Constraint,
) !bool {
    if (constraint.hasIndex()) return table.isPartitioned();
    if (!table.isPartition()) return false;
    const db = dump.db;
    const parent = try db.catalog.getTable(table.parent);
    defer parent.deinit(db.allocator);
    return partition_alter.originOf(&parent, table, constraint) != null;
}

/// All tables are there, and have their rows.
pub fn writeAll(dump: *Dump, tables: []const catalog.Catalog.Entry) !void {
    const db = dump.db;
    for (tables) |entry| {
        const table = try db.catalog.getTable(entry.name);
        defer table.deinit(db.allocator);
        try writeAttach(dump, &table);
    }
    for (tables) |entry| {
        const table = try db.catalog.getTable(entry.name);
        defer table.deinit(db.allocator);
        if (!table.isPartitioned()) continue;
        for (table.constraints) |*constraint| {
            if (!constraint.hasIndex()) continue;
            try dump.out.writeAll("ALTER TABLE ONLY ");
            try dump.writeFullName(table.name);
            try dump.out.writeAll(" ADD");
            try dump.writeConstraint(&table, constraint);
            try dump.out.writeAll(";\n");
        }
        try dump.writeIndexes(&table, .without_partitions);
    }
    for (tables) |entry| {
        const table = try db.catalog.getTable(entry.name);
        defer table.deinit(db.allocator);
        for (table.indexes) |*index| if (index.parent.len > 0) {
            try dump.out.writeAll("ALTER INDEX ");
            try dump.writeFullName(index.parent);
            try dump.out.writeAll(" ATTACH PARTITION ");
            try dump.writeFullName(index.index_name);
            try dump.out.writeAll(";\n");
        };
    }
}

/// Makes a table a partition, if it is one.
pub fn writeAttach(dump: *Dump, table: *const TableInfo) !void {
    if (!table.isPartition()) return;
    const db = dump.db;
    const arena = dump.arena.allocator();
    const parent = try db.catalog.getTable(table.parent);
    defer parent.deinit(db.allocator);
    const types = try partition_bound.keyTypes(db, arena, &parent);
    for (try partition.list(&db.catalog, arena, parent.name)) |*own| {
        if (!std.mem.eql(u8, own.name, table.name)) continue;
        try dump.out.writeAll("ALTER TABLE ONLY ");
        try dump.writeFullName(parent.name);
        try dump.out.writeAll(" ATTACH PARTITION ");
        try dump.writeFullName(table.name);
        const bound = try partition_bound.textOf(arena, types, &own.bound);
        try dump.out.print(" {s};\n", .{bound});
    }
}

/// The triggers of a partitioned table that are off for some of its partitions.
pub fn writeDisabled(dump: *Dump, tables: []const catalog.Catalog.Entry) !void {
    for (tables) |entry| {
        const arena = dump.arena.allocator();
        for (try partition.list(&dump.db.catalog, arena, entry.name)) |*own| {
            for (own.silenced) |name| try dump.writeDisabled(own.name, name);
        }
    }
}

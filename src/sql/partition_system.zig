//! What the catalog of PostgreSQL and its functions say about partitions.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

const cast = @import("cast.zig");
const Target = cast.Target;
const catalog = @import("catalog.zig");
const TableInfo = catalog.TableInfo;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Value = executor.Value;
const partition = @import("partition.zig");
const partition_bound = @import("partition_bound.zig");
const partition_trigger = @import("partition_trigger.zig");
const SetFunction = @import("set_function.zig").Function;
const StoredTrigger = @import("stored_trigger.zig").StoredTrigger;
const system_catalog = @import("system_catalog.zig");
const Relation = system_catalog.Relation;
const Snapshot = system_catalog.Snapshot;
const system_function = @import("system_function.zig");
const evalError = system_function.evalError;
const system_text = @import("system_text.zig");

/// What the partitions of the tables take, for `pg_class.relpartbound`.
pub const Bounds = struct {
    /// By the names of the partitions. Those of a table are read together.
    texts: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Null for a table that is no partition.
    pub fn textOf(
        self: *Bounds,
        arena: Allocator,
        snapshot: *Snapshot,
        table: *const TableInfo,
    ) !?[]const u8 {
        if (!table.isPartition()) return null;
        if (self.texts.get(table.name)) |text| return text;
        const parent = snapshot.findRelation(table.parent) orelse return null;
        const types = try partition_bound.keyTypes(snapshot.db, arena, parent.kind.table);
        for (try partition.list(&snapshot.catalog, arena, table.parent)) |*own| {
            const text = try partition_bound.textOf(arena, types, &own.bound);
            try self.texts.put(arena, own.name, text);
        }
        return self.texts.get(table.name);
    }
};

/// `RANGE (day)`, behind PARTITION BY.
pub fn writeKey(
    out: *Writer,
    snapshot: *const Snapshot,
    table: *const TableInfo,
) Writer.Error!void {
    const partitioning = &table.partitioning.?;
    try out.writeAll(switch (partitioning.strategy) {
        .range => "RANGE (",
        .list => "LIST (",
        .hash => "HASH (",
    });
    const index: Relation.Index = .{ .info = &partitioning.key, .table = table, .table_number = 0 };
    try system_text.writeParts(out, snapshot, index, null, false);
}

fn numberIn(db: *Database, arena: Allocator, value: Value) EvalError!?u32 {
    const number = try system_function.numberOfRelation(db, arena, value);
    return if (number == .integer) std.math.cast(u32, number.integer) else null;
}

/// `pg_get_partkeydef`. NULL for another table.
pub fn keyText(db: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const number = try numberIn(db, arena, values[0]) orelse return .null_value;
    const snapshot = Snapshot.open(db) catch |err| return evalError(db, err);
    defer snapshot.release();
    const found = snapshot.relations.getPtr(number) orelse return .null_value;
    if (found.kind != .table or !found.kind.table.isPartitioned()) return .null_value;
    var out: Writer.Allocating = .init(arena);
    writeKey(&out.writer, snapshot, found.kind.table) catch return error.OutOfMemory;
    return .{ .text = out.written() };
}

// ── The triggers ──

pub const Trigger = struct {
    trigger: StoredTrigger,
    number: u32,
    /// The number of the one that a partition has it from, or 0.
    parent: u32 = 0,
};

/// All triggers. One for each row of a table is also one of each of its partitions.
pub fn triggers(snapshot: *Snapshot, arena: Allocator) ![]const Trigger {
    var all: std.ArrayList(Trigger) = .empty;
    for (try snapshot.catalog.listTriggers(arena)) |trigger| {
        var next = all.items.len;
        try all.append(arena, .{ .trigger = trigger.*, .number = try numberOf(snapshot, trigger) });
        if (trigger.level != .row) continue;
        while (next < all.items.len) : (next += 1) {
            const of = all.items[next];
            for (try partition.list(&snapshot.catalog, arena, of.trigger.table)) |*own| {
                var copy = of.trigger;
                copy.table = own.name;
                if (partition_trigger.has(own.silenced, copy.name)) copy.is_enabled = false;
                const number = try numberOf(snapshot, &copy);
                try all.append(arena, .{
                    .trigger = copy,
                    .number = number,
                    .parent = of.number,
                });
            }
        }
    }
    return all.items;
}

fn numberOf(snapshot: *Snapshot, trigger: *const StoredTrigger) Allocator.Error!u32 {
    return snapshot.numberFor("trigger", trigger.table, trigger.name);
}

// ── The tree of a table ──

const Node = struct {
    number: u32,
    /// 0 for the table at the top.
    parent: u32,
    is_leaf: bool,
    level: u32,
};

/// The name of the table or index that something is a part of, or empty.
fn parentOf(relation: *const Relation) []const u8 {
    return switch (relation.kind) {
        .table => |table| table.parent,
        .index => |index| index.info.parent,
        else => "",
    };
}

fn isDivided(relation: *const Relation) bool {
    return switch (relation.kind) {
        .table => |table| table.isPartitioned(),
        .index => |index| index.table.isPartitioned(),
        else => false,
    };
}

fn hasPlace(relation: *const Relation) bool {
    return isDivided(relation) or parentOf(relation).len > 0;
}

/// Adds a table with its partitions, all of one level before those of the next.
fn addTree(
    arena: Allocator,
    snapshot: *Snapshot,
    nodes: *std.ArrayList(Node),
    top: *const Relation,
) !void {
    try nodes.append(arena, .{
        .number = top.number,
        .parent = if (snapshot.findRelation(parentOf(top))) |parent| parent.number else 0,
        .is_leaf = !isDivided(top),
        .level = 0,
    });
    var next: usize = 0;
    while (next < nodes.items.len) : (next += 1) {
        const node = nodes.items[next];
        if (node.is_leaf) continue;
        const relation = snapshot.relations.getPtr(node.number).?;
        for (try partsOf(arena, snapshot, relation)) |part| try nodes.append(arena, .{
            .number = part.number,
            .parent = node.number,
            .is_leaf = !isDivided(part),
            .level = node.level + 1,
        });
    }
}

fn partsOf(
    arena: Allocator,
    snapshot: *Snapshot,
    relation: *const Relation,
) ![]const *const Relation {
    const table = if (relation.kind == .table) relation.kind.table else relation.kind.index.table;
    var parts: std.ArrayList(*const Relation) = .empty;
    for (try partition.list(&snapshot.catalog, arena, table.name)) |*own| {
        const part = snapshot.findRelation(own.name) orelse continue;
        if (relation.kind == .table) {
            try parts.append(arena, part);
            continue;
        }
        for (part.kind.table.indexes) |*index| {
            if (!std.mem.eql(u8, index.parent, relation.kind.index.info.index_name)) continue;
            try parts.append(arena, snapshot.findRelation(index.index_name) orelse continue);
        }
    }
    return parts.items;
}

const regclass = system_function.objectTarget(.regclass);
const integer: Target = .{ .column_type = .integer, .modifier = .{ .precision = 4 } };

pub const tree_function: SetFunction = .{
    .columns = &.{ "relid", "parentrelid", "isleaf", "level" },
    .types = &.{ regclass, regclass, .{ .column_type = .boolean }, integer },
    .rows = treeRows,
};

fn treeRows(
    db: *Database,
    arena: Allocator,
    arguments: []const Value,
) EvalError![]const []const Value {
    const number = try numberIn(db, arena, arguments[0]) orelse return &.{};
    const snapshot = Snapshot.open(db) catch |err| return evalError(db, err);
    defer snapshot.release();
    const top = snapshot.relations.getPtr(number) orelse return &.{};
    if (!hasPlace(top)) return &.{};
    var nodes: std.ArrayList(Node) = .empty;
    addTree(arena, snapshot, &nodes, top) catch |err|
        return evalError(db, Database.catalogError(err));
    const rows = try arena.alloc([]const Value, nodes.items.len);
    for (rows, nodes.items) |*row, node| row.* = try arena.dupe(Value, &.{
        .{ .integer = node.number },
        if (node.parent == 0) .null_value else .{ .integer = node.parent },
        .{ .boolean = node.is_leaf },
        .{ .integer = node.level },
    });
    return rows;
}

pub const ancestors_function: SetFunction = .{
    .columns = &.{"relid"},
    .types = &.{regclass},
    .rows = ancestorRows,
};

/// The table itself comes first.
fn ancestorRows(
    db: *Database,
    arena: Allocator,
    arguments: []const Value,
) EvalError![]const []const Value {
    const number = try numberIn(db, arena, arguments[0]) orelse return &.{};
    const snapshot = Snapshot.open(db) catch |err| return evalError(db, err);
    defer snapshot.release();
    var next: ?*const Relation = snapshot.relations.getPtr(number) orelse return &.{};
    if (!hasPlace(next.?)) return &.{};
    var rows: std.ArrayList([]const Value) = .empty;
    while (next) |relation| {
        try rows.append(arena, try arena.dupe(Value, &.{.{ .integer = relation.number }}));
        next = snapshot.findRelation(parentOf(relation));
    }
    return rows.items;
}

/// `pg_partition_root`
pub fn rootOf(db: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const rows = try ancestorRows(db, arena, values);
    return if (rows.len == 0) .null_value else rows[rows.len - 1][0];
}

//! ALTER TABLE ... ATTACH PARTITION and DETACH PARTITION, and ALTER INDEX ... ATTACH PARTITION.
//!
//! A table that becomes a partition has to have the columns and the conditions of its parent, and
//! all of its rows have to belong there. It gets the indexes and foreign keys that it has none for
//! yet. A table that is a partition no more keeps all of them.

const std = @import("std");
const Allocator = std.mem.Allocator;

const alter_table = @import("alter_table.zig");
const ast = @import("ast.zig");
const catalog = @import("catalog.zig");
const ColumnInfo = catalog.ColumnInfo;
const Constraint = catalog.Constraint;
const IndexInfo = catalog.IndexInfo;
const TableInfo = catalog.TableInfo;
const constraint_mod = @import("constraint.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const dump = @import("dump.zig");
const foreign_key = @import("foreign_key.zig");
const maintenance = @import("maintenance.zig");
const partition = @import("partition.zig");
const Bound = partition.Bound;
const Partition = partition.Partition;
const partition_bound = @import("partition_bound.zig");
const partition_define = @import("partition_define.zig");
const partition_trigger = @import("partition_trigger.zig");
const OwnBound = @import("partition_write.zig").OwnBound;
const relation = @import("relation.zig");
const rewrite = @import("rewrite.zig");
const schema = @import("schema.zig");
const temporary = @import("temporary.zig");

const wrong_kind = "42809";
const wrong_type = "42804";
const own_name = schema.ownName;

// ── ATTACH ──

/// The names have to live as long as the statement.
pub fn attach(
    db: *Database,
    arena: *ast.AstArena,
    parent: *const TableInfo,
    given: *const ast.AttachedPartition,
) EngineError!void {
    const gpa = arena.allocator();
    try checkDivided(db, parent);
    try checkKind(db, given.name);
    {
        const table = try db.openTable(given.name);
        defer table.deinit(db.allocator);
        try checkTable(db, gpa, parent, &table);
        const bound = try partition_bound.read(db, arena, parent, given.name, &given.bound);
        const others = partition.list(&db.catalog, gpa, parent.name) catch |err|
            return Database.catalogError(err);
        try partition_define.checkOthers(db, others, given.name, &bound);
        try partition_trigger.checkAttached(db, gpa, parent.name, given.name);
        for (parent.columns) |*column| try checkColumn(db, arena, &table, column);
        for (parent.constraints) |*constraint| {
            if (constraint.rule == .check) try checkCondition(db, arena, &table, constraint);
        }
        try alter_table.orderColumns(db, arena, given.name, parent.columns);
        try checkRows(db, gpa, parent, others, given.name, &bound);
        try partition_define.addToList(db, gpa, parent, given.name, bound, .attach);
    }
    try partition_define.setParent(db, given.name, parent.name);
    try partition_define.giveIndexes(db, arena, parent.name, given.name);
    try giveForeignKeys(db, gpa, parent, given.name);
}

fn checkDivided(db: *Database, parent: *const TableInfo) EngineError!void {
    if (parent.isPartitioned()) return;
    const text = "table \"{s}\" is not partitioned";
    return db.refuse("42P17", "", text, .{own_name(parent.name)});
}

fn checkKind(db: *Database, name: []const u8) EngineError!void {
    const kind = try relation.kindOf(db, name) orelse return db.noTable(name);
    if (kind == .table) return;
    const text = "ALTER action ATTACH PARTITION cannot be performed on relation \"{s}\"";
    const err = db.refuse(wrong_kind, name, text, .{own_name(name)});
    const word = @tagName(kind);
    const ending = if (kind == .index) "es" else "s";
    db.detail.explain("This operation is not supported for {s}{s}.", .{ word, ending });
    return err;
}

/// Whether the table can belong to another one at all, and has no other columns.
fn checkTable(
    db: *Database,
    gpa: Allocator,
    parent: *const TableInfo,
    table: *const TableInfo,
) EngineError!void {
    const name = own_name(table.name);
    if (table.isPartition()) {
        return db.refuse(wrong_kind, "", "\"{s}\" is already a partition", .{name});
    }
    var above: []const u8 = parent.name;
    while (above.len > 0) {
        if (std.mem.eql(u8, above, table.name)) {
            const err = db.refuse("42P07", "", "circular inheritance not allowed", .{});
            const why = "\"{s}\" is already a child of \"{s}\".";
            db.detail.explain(why, .{ own_name(parent.name), name });
            return err;
        }
        const info = try db.openTable(above);
        defer info.deinit(db.allocator);
        above = try gpa.dupe(u8, info.parent);
    }
    const is_of_session = temporary.isName(table.name);
    if (is_of_session != temporary.isName(parent.name)) {
        const own, const other = if (is_of_session)
            .{ "temporary", "permanent" }
        else
            .{ "permanent", "temporary" };
        const text = "cannot attach a {s} relation as partition of {s} relation \"{s}\"";
        return db.refuse(wrong_kind, "", text, .{ own, other, own_name(parent.name) });
    }
    for (table.columns) |*column| {
        if (parent.columnIndex(column.name) != null) continue;
        const text = "table \"{s}\" contains column \"{s}\" not found in parent \"{s}\"";
        const err = db.refuse(wrong_type, "", text, .{ name, column.name, own_name(parent.name) });
        const why = "The new partition may contain only the columns present in parent.";
        db.detail.explain(why, .{});
        return err;
    }
}

fn checkColumn(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    wanted: *const ColumnInfo,
) EngineError!void {
    const name = wanted.name;
    const place = table.columnIndex(name) orelse {
        return db.refuse(wrong_type, "", "child table is missing column \"{s}\"", .{name});
    };
    const own = &table.columns[place];
    const gpa = arena.allocator();
    const own_type = try dump.typeText(gpa, .ofColumn(own));
    if (!std.mem.eql(u8, own_type, try dump.typeText(gpa, .ofColumn(wanted)))) {
        const text = "child table \"{s}\" has different type for column \"{s}\"";
        return db.refuse(wrong_type, "", text, .{ own_name(table.name), name });
    }
    if (wanted.flags.not_null and !own.flags.not_null) {
        const text = "column \"{s}\" in child table must be marked NOT NULL";
        return db.refuse(wrong_type, "", text, .{name});
    }
    if (wanted.flags.is_generated != own.flags.is_generated) {
        const word = if (wanted.flags.is_generated) "must" else "must not";
        const text = "column \"{s}\" in child table {s} be a generated column";
        return db.refuse(wrong_type, "", text, .{ name, word });
    }
    if (!wanted.flags.is_generated) return;
    if (try isSame(db, arena, wanted.generated_expr, own.generated_expr)) return;
    const text = "column \"{s}\" in child table has a conflicting generation expression";
    return db.refuse(wrong_type, "", text, .{name});
}

fn checkCondition(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    wanted: *const Constraint,
) EngineError!void {
    const name = wanted.name;
    const own = table.findConstraint(name);
    if (own == null or own.?.rule != .check) {
        return db.refuse(wrong_type, "", "child table is missing constraint \"{s}\"", .{name});
    }
    if (!try isSame(db, arena, wanted.rule.check, own.?.rule.check)) {
        const text = "child table \"{s}\" has different definition for check constraint \"{s}\"";
        return db.refuse(wrong_type, "", text, .{ own_name(table.name), name });
    }
    if (own.?.flags.is_not_valid and !wanted.flags.is_not_valid) {
        const text =
            "constraint \"{s}\" conflicts with NOT VALID constraint on child table \"{s}\"";
        return db.refuse("55000", "", text, .{ name, own_name(table.name) });
    }
}

const WithoutParentheses = struct {
    pub fn same(self: WithoutParentheses, a: *const ast.Expr, b: *const ast.Expr) bool {
        return rewrite.equal(self, ast.Expr, rewrite.bare(a).*, rewrite.bare(b).*);
    }
};

fn isSame(db: *Database, arena: *ast.AstArena, a: []const u8, b: []const u8) EngineError!bool {
    if (std.mem.eql(u8, a, b)) return true;
    const first = try db.parseStoredExpr(arena, a);
    const second = try db.parseStoredExpr(arena, b);
    return (WithoutParentheses{}).same(first, second);
}

/// Whether all rows of the new partition belong there. If the parent is a partition itself, they
/// have to belong to that one too.
fn checkRows(
    db: *Database,
    gpa: Allocator,
    parent: *const TableInfo,
    others: []const Partition,
    name: []const u8,
    bound: *const Bound,
) EngineError!void {
    const all = try std.mem.concat(gpa, Partition, &.{
        others,
        &.{.{ .name = name, .bound = bound.* }},
    });
    std.mem.sort(Partition, all, {}, partition_bound.comesBefore);
    const own: OwnBound = try .openFor(db, gpa, parent, all, name);
    for (try partition_define.leavesOf(db, gpa, name)) |leaf| {
        const table = try db.openTable(leaf);
        defer table.deinit(db.allocator);
        var scan: Database.RowScan = undefined;
        try scan.init(db, &table);
        defer scan.deinit();
        while (try scan.next()) |row| {
            if (try own.has(db, scan.scratch.allocator(), &table, row.values)) continue;
            const text = "partition constraint of relation \"{s}\" is violated by some row";
            const failure = EngineError.CheckConstraintViolation;
            const err = db.failAs("23514", failure, "", text, .{own_name(leaf)});
            db.detail.about(.{ .table = leaf });
            return err;
        }
    }
}

/// A foreign key with the same name and columns is taken for the one of the parent.
fn giveForeignKeys(
    db: *Database,
    gpa: Allocator,
    parent: *const TableInfo,
    name: []const u8,
) EngineError!void {
    const table = try db.openTable(name);
    defer table.deinit(db.allocator);
    var missing: std.ArrayList(Constraint) = .empty;
    for (parent.constraints) |*constraint| {
        if (constraint.rule != .foreign_key) continue;
        const own = table.findConstraint(constraint.name) orelse {
            try missing.append(gpa, constraint.*);
            continue;
        };
        if (own.rule == .foreign_key and foreign_key.areSame(own, constraint)) continue;
        return constraint_mod.exists(db, name, constraint.name);
    }
    if (missing.items.len > 0) try giveKeysTo(db, gpa, name, missing.items);
}

fn giveKeysTo(
    db: *Database,
    gpa: Allocator,
    name: []const u8,
    keys: []const Constraint,
) EngineError!void {
    const table = try db.openTable(name);
    defer table.deinit(db.allocator);
    try foreign_key.checkRows(db, gpa, &table, keys);
    try foreign_key.add(db, gpa, name, keys);
    const partitions = partition.list(&db.catalog, gpa, name) catch |err|
        return Database.catalogError(err);
    for (partitions) |*own| try giveKeysTo(db, gpa, own.name, keys);
}

// ── DETACH ──

pub fn detach(
    db: *Database,
    arena: *ast.AstArena,
    parent: *const TableInfo,
    given: *const ast.DetachedPartition,
) EngineError!void {
    const gpa = arena.allocator();
    try checkDivided(db, parent);
    const partitions = partition.list(&db.catalog, gpa, parent.name) catch |err|
        return Database.catalogError(err);
    if (given.mode == .concurrently) {
        if (partitions.len > 0 and partitions[partitions.len - 1].bound == .default) {
            const text = "cannot detach partitions concurrently when a default partition exists";
            return db.refuse("55000", "", text, .{});
        }
        try maintenance.checkAlone(db, "ALTER TABLE ... DETACH CONCURRENTLY");
    }
    if (try relation.kindOf(db, given.name) == null) return db.noTable(given.name);
    const place = for (partitions, 0..) |*own, i| {
        if (std.mem.eql(u8, own.name, given.name)) break i;
    } else {
        const text = "relation \"{s}\" is not a partition of relation \"{s}\"";
        return db.refuse("42P01", "", text, .{ own_name(given.name), own_name(parent.name) });
    };
    if (given.mode == .finalize) {
        const text = "cannot complete detaching partition \"{s}\"";
        const err = db.refuse("55000", "", text, .{own_name(given.name)});
        db.detail.explain("There's no pending concurrent detach.", .{});
        return err;
    }
    try foreign_key.checkGoing(db, gpa, parent, given.name);
    const rest = try std.mem.concat(gpa, Partition, &.{
        partitions[0..place],
        partitions[place + 1 ..],
    });
    partition.store(&db.catalog, parent.name, rest) catch |err|
        return Database.catalogError(err);
    try partition_define.setParent(db, given.name, "");
    try partition_define.freeIndexes(db, gpa, given.name);
}

// ── Indexes ──

/// Makes an index of a partition the part of an index of its parent.
pub fn attachIndex(
    db: *Database,
    arena: Allocator,
    name: []const u8,
    part_name: []const u8,
) EngineError!void {
    const found = (try db.findNamedIndex(name)).?;
    const parent = &found.table;
    defer parent.deinit(db.allocator);
    const index = &parent.indexes[found.place];
    if (!parent.isPartitioned()) {
        const text = "ALTER action ATTACH PARTITION cannot be performed on relation \"{s}\"";
        const err = db.refuse(wrong_kind, "", text, .{own_name(name)});
        db.detail.explain("This operation is not supported for indexes.", .{});
        return err;
    }
    try relation.checkNamed(db, part_name, .index);
    const part = (try db.findNamedIndex(part_name)).?;
    const table = &part.table;
    defer table.deinit(db.allocator);
    const own = &table.indexes[part.place];
    if (std.mem.eql(u8, own.parent, index.index_name)) return;
    if (own.parent.len > 0) {
        const why = "Index \"{s}\" is already attached to another index.";
        return cannotAttach(db, part_name, name, why, .{own_name(part_name)});
    }
    if (!std.mem.eql(u8, table.parent, parent.name)) {
        const why = "Index \"{s}\" is not an index on any partition of table \"{s}\".";
        const args = .{ own_name(part_name), own_name(parent.name) };
        return cannotAttach(db, part_name, name, why, args);
    }
    for (table.indexes) |*other| if (std.mem.eql(u8, other.parent, index.index_name)) {
        const why = "Another index is already attached for partition \"{s}\".";
        return cannotAttach(db, part_name, name, why, .{own_name(table.name)});
    };
    const constraint = parent.constraintOf(index);
    if (!partition_define.isLike(parent, index, null, table, own)) {
        return cannotAttach(db, part_name, name, "The index definitions do not match.", .{});
    }
    if (!partition_define.isLike(parent, index, constraint, table, own)) {
        const why = "The index \"{s}\" belongs to a constraint in table \"{s}\" but no " ++
            "constraint exists for index \"{s}\".";
        const args = .{ own_name(name), own_name(parent.name), own_name(part_name) };
        return cannotAttach(db, part_name, name, why, args);
    }
    try partition_define.setIndexParent(db, arena, table.name, own.index_name, index.index_name);
    try partition_define.settleIndex(db, arena, parent.name, index.index_name);
}

fn cannotAttach(
    db: *Database,
    part_name: []const u8,
    name: []const u8,
    comptime why: []const u8,
    args: anytype,
) EngineError {
    const text = "cannot attach index \"{s}\" as a partition of index \"{s}\"";
    const err = db.refuse("55000", "", text, .{ own_name(part_name), own_name(name) });
    db.detail.explain(why, args);
    return err;
}

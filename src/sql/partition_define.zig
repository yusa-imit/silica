//! CREATE TABLE ... PARTITION BY, and CREATE TABLE ... PARTITION OF.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const catalog = @import("catalog.zig");
const Constraint = catalog.Constraint;
const IndexInfo = catalog.IndexInfo;
const TableInfo = catalog.TableInfo;
const constraint_mod = @import("constraint.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const foreign_key = @import("foreign_key.zig");
const hidden_column = @import("hidden_column.zig");
const index_rule = @import("index_rule.zig");
const partition = @import("partition.zig");
const Bound = partition.Bound;
const Partition = partition.Partition;
const partition_bound = @import("partition_bound.zig");
const relation = @import("relation.zig");
const rewrite = @import("rewrite.zig");
const schema = @import("schema.zig");
const table_like = @import("table_like.zig");
const temporary = @import("temporary.zig");

const wrong_object = "42P17";

// ── PARTITION BY ──

/// Says in the catalog how a new table is divided. It has no pages.
pub fn divide(
    db: *Database,
    arena: *ast.AstArena,
    name: []const u8,
    by: *const ast.PartitionBy,
) EngineError!void {
    const table = try db.openTable(name);
    defer table.deinit(db.allocator);
    assert(table.data_root_page_id == 0);
    if (by.items.len > 32) {
        return db.refuse("54011", "", "cannot partition using more than 32 columns", .{});
    }
    for (by.items) |*item| try checkItem(db, &table, item);
    const stmt: ast.CreateIndexStmt = .{ .name = "", .table = name, .columns = by.items };
    const method: catalog.IndexType = if (by.strategy == .hash) .hash else .btree;
    const definition = try index_rule.define(db, arena, &table, &stmt, method, .partition_key);
    var divided = table;
    divided.partitioning = .{ .strategy = by.strategy, .key = definition.index };
    for (try partition_bound.keyTypes(db, arena.allocator(), &divided)) |target| {
        if (target.column_type != .json) continue;
        const text = "data type json has no default operator class for access method \"{t}\"";
        return db.refuse("42704", "", text, .{method});
    }
    for (table.indexes) |*index| try checkUnique(db, &divided, index);
    db.catalog.storeTable(&divided) catch |err| return Database.catalogError(err);
}

fn checkItem(db: *Database, table: *const TableInfo, item: *const ast.IndexItem) EngineError!void {
    const generated_text = "cannot use generated column in partition key";
    if (item.column()) |name| {
        const place = table.columnIndex(name) orelse {
            if (hidden_column.Column.named(name) != null) {
                const text = "cannot use system column \"{s}\" in partition key";
                return db.refuse(wrong_object, name, text, .{name});
            }
            const text = "column \"{s}\" named in partition key does not exist";
            return db.refuse("42703", name, text, .{name});
        };
        if (!table.columns[place].flags.is_generated) return;
        const err = db.refuse(wrong_object, name, generated_text, .{});
        db.detail.explain("Column \"{s}\" is a generated column.", .{name});
        return err;
    }
    const reads: Reads = .{ .table = table };
    if (!rewrite.any(reads, *const ast.Expr, item.expr)) {
        const text = "cannot use constant expression as partition key";
        return db.refuse(wrong_object, "", text, .{});
    }
    const generated: Reads = .{ .table = table, .is_generated = true };
    if (rewrite.any(generated, *const ast.Expr, item.expr)) {
        return db.refuse(wrong_object, "", generated_text, .{});
    }
}

/// Looks for a column, or for a generated one.
const Reads = struct {
    table: *const TableInfo,
    is_generated: bool = false,

    pub const enters_queries = true;

    pub fn holds(self: Reads, expr: *const ast.Expr) ?bool {
        if (expr.* != .column_ref) return null;
        if (!self.is_generated) return true;
        const place = self.table.columnIndex(expr.column_ref.name) orelse return null;
        return self.table.columns[place].flags.is_generated;
    }
};

/// A key can only be asked of the rows of one partition, so it has to say which one that is.
pub fn checkUnique(
    db: *Database,
    table: *const TableInfo,
    index: *const IndexInfo,
) EngineError!void {
    const partitioning = &(table.partitioning orelse return);
    if (!index.is_unique) return;
    const is_primary = if (table.constraintOf(index)) |own| own.rule == .primary_key else false;
    const word = if (is_primary) "PRIMARY KEY" else "UNIQUE";
    const key = &partitioning.key;
    for (0..key.columnCount()) |i| {
        const place = switch (key.partAt(i)) {
            .column => |place| place,
            .expression => {
                const text = "unsupported {s} constraint with partition key definition";
                const err = db.refuse("0A000", "", text, .{word});
                const why = "{s} constraints cannot be used when partition keys include " ++
                    "expressions.";
                db.detail.explain(why, .{word});
                return err;
            },
        };
        if (index.hasColumn(place)) continue;
        const text = "unique constraint on partitioned table must include all partitioning columns";
        const err = db.refuse("0A000", "", text, .{});
        const why = "{s} constraint on table \"{s}\" lacks column \"{s}\" which is part of the " ++
            "partition key.";
        const own_name = schema.ownName(table.name);
        db.detail.explain(why, .{ word, own_name, table.columns[place].name });
        return err;
    }
}

// ── PARTITION OF ──

/// The definition of a new partition with the columns and the conditions of its parent. What the
/// statement says of them comes on top.
pub fn expanded(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateTableStmt,
) EngineError!ast.CreateTableStmt {
    const gpa = arena.allocator();
    const parent_name = stmt.partition_of.?.parent;
    const parent = try db.openTable(parent_name);
    defer parent.deinit(db.allocator);
    if (!parent.isPartitioned()) {
        const text = "\"{s}\" is not partitioned";
        return db.refuse(wrong_object, "", text, .{schema.ownName(parent_name)});
    }
    try checkTemporary(db, parent_name, stmt.name);
    const from = try table_like.definitionOf(db, arena, &parent, .{
        .constraints = true,
        .defaults = true,
        .generated = true,
    });
    const columns = try gpa.dupe(ast.ColumnDef, from.columns);
    for (stmt.columns, 0..) |*own, i| {
        for (stmt.columns[0..i]) |*other| if (std.mem.eql(u8, own.name, other.name)) {
            const text = "column \"{s}\" specified more than once";
            return db.refuse("42701", own.name, text, .{own.name});
        };
        const column = for (columns) |*column| {
            if (std.mem.eql(u8, own.name, column.name)) break column;
        } else {
            return db.refuse("42703", own.name, "column \"{s}\" does not exist", .{own.name});
        };
        try addOptions(db, gpa, column, own);
    }
    var whole = stmt.*;
    whole.columns = columns;
    whole.table_constraints =
        try std.mem.concat(gpa, ast.TableConstraint, &.{
            from.table_constraints,
            stmt.table_constraints,
        });
    whole.partition_of = null;
    return whole;
}

/// Adds the constraints of a column. A DEFAULT takes the place of the one of the parent.
fn addOptions(
    db: *Database,
    gpa: Allocator,
    column: *ast.ColumnDef,
    own: *const ast.ColumnDef,
) EngineError!void {
    if (own.identity != null) {
        return db.refuse("0A000", "", "identity columns are not supported on partitions", .{});
    }
    const has_default = for (own.constraints) |constraint| {
        if (constraint.rule == .default) break true;
    } else false;
    if (own.generated_expr_sql) |sql| {
        if (column.generated_expr_sql == null) {
            const text = "child column \"{s}\" specifies generation expression";
            const err = db.refuse("42P16", own.name, text, .{own.name});
            db.detail.suggest("A child table column cannot be generated unless its parent " ++
                "column is.", .{});
            return err;
        }
        column.generated_expr_sql = sql;
    } else if (has_default and column.generated_expr_sql != null) {
        const text = "column \"{s}\" inherits from generated column but specifies default";
        return db.refuse("42P16", own.name, text, .{own.name});
    }
    var constraints: std.ArrayList(ast.ColumnConstraint) = .empty;
    for (column.constraints) |constraint| {
        if (has_default and constraint.rule == .default) continue;
        try constraints.append(gpa, constraint);
    }
    try constraints.appendSlice(gpa, own.constraints);
    column.constraints = constraints.items;
}

fn checkTemporary(db: *Database, parent: []const u8, name: []const u8) EngineError!void {
    const is_of_session = temporary.isName(parent);
    if (is_of_session == temporary.isName(name)) return;
    const own, const other = if (is_of_session)
        .{ "permanent", "temporary" }
    else
        .{ "temporary", "permanent" };
    const text = "cannot create a {s} relation as partition of {s} relation \"{s}\"";
    return db.refuse("42809", "", text, .{ own, other, schema.ownName(parent) });
}

/// Makes a new table a partition of its parent.
pub fn addNew(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateTableStmt,
) EngineError!void {
    const of = &stmt.partition_of.?;
    const parent = try db.openTable(of.parent);
    defer parent.deinit(db.allocator);
    const bound = try partition_bound.read(db, arena, &parent, stmt.name, &of.bound);
    try addToList(db, arena.allocator(), &parent, stmt.name, bound, .create);
    try setParent(db, stmt.name, of.parent);
    try giveIndexes(db, arena, of.parent, stmt.name);
    try giveForeignKeys(db, arena.allocator(), &parent, stmt.name);
}

/// Puts a partition into the list of its parent, unless another one has some of its rows.
pub fn addToList(
    db: *Database,
    gpa: Allocator,
    parent: *const TableInfo,
    name: []const u8,
    bound: Bound,
    way: Way,
) EngineError!void {
    const others = partition.list(&db.catalog, gpa, parent.name) catch |err|
        return Database.catalogError(err);
    try checkOthers(db, others, name, &bound);
    try checkDefault(db, gpa, parent, others, &bound, way);
    const own = try db.openTable(name);
    defer own.deinit(db.allocator);
    const all = try std.mem.concat(gpa, Partition, &.{
        others,
        &.{.{ .name = name, .is_divided = own.isPartitioned(), .bound = bound }},
    });
    std.mem.sort(Partition, all, {}, partition_bound.comesBefore);
    partition.store(&db.catalog, parent.name, all) catch |err| return Database.catalogError(err);
}

pub fn checkOthers(
    db: *Database,
    others: []const Partition,
    name: []const u8,
    bound: *const Bound,
) EngineError!void {
    if (bound.* == .hash) try checkModulus(db, others, bound.hash.modulus);
    for (others) |*other| {
        const is_taken = switch (bound.*) {
            .default => other.bound == .default,
            .hash => |hash| taken: {
                const own = other.bound.hash;
                const least = @min(hash.modulus, own.modulus);
                break :taken hash.remainder % least == own.remainder % least;
            },
            .keys => |*keys| other.bound == .keys and
                partition_bound.overlap(keys.spans, other.bound.keys.spans),
        };
        if (!is_taken) continue;
        const args = .{ schema.ownName(name), schema.ownName(other.name) };
        if (bound.* == .default) {
            const text = "partition \"{s}\" conflicts with existing default partition \"{s}\"";
            return db.refuse(wrong_object, "", text, args);
        }
        const text = "partition \"{s}\" would overlap partition \"{s}\"";
        return db.refuse(wrong_object, "", text, args);
    }
}

/// Else a row could belong to two partitions, or to none though there is one for each remainder.
fn checkModulus(db: *Database, others: []const Partition, modulus: u32) EngineError!void {
    var before: ?*const Partition = null;
    var behind: ?*const Partition = null;
    for (others) |*other| {
        if (other.bound.hash.modulus <= modulus) {
            before = other;
        } else if (behind == null) behind = other;
    }
    const text = "every hash partition modulus must be a factor of the next larger modulus";
    if (before) |other| if (modulus % other.bound.hash.modulus != 0) {
        const err = db.refuse("42P16", "", text, .{});
        const why = "The new modulus {d} is not divisible by {d}, the modulus of existing " ++
            "partition \"{s}\".";
        db.detail.explain(why, .{ modulus, other.bound.hash.modulus, schema.ownName(other.name) });
        return err;
    };
    if (behind) |other| if (other.bound.hash.modulus % modulus != 0) {
        const err = db.refuse("42P16", "", text, .{});
        const why = "The new modulus {d} is not a factor of {d}, the modulus of existing " ++
            "partition \"{s}\".";
        db.detail.explain(why, .{ modulus, other.bound.hash.modulus, schema.ownName(other.name) });
        return err;
    };
}

/// How a table becomes a partition.
const Way = enum { create, attach };

/// The rows of a new partition must not be in the default one.
fn checkDefault(
    db: *Database,
    gpa: Allocator,
    parent: *const TableInfo,
    others: []const Partition,
    bound: *const Bound,
    way: Way,
) EngineError!void {
    if (others.len == 0 or bound.* != .keys) return;
    const last = &others[others.len - 1];
    if (last.bound != .default) return;
    const new = [_]Partition{.{ .name = "", .bound = bound.* }};
    const strategy = parent.partitioning.?.strategy;
    for (try leavesOf(db, gpa, last.name)) |name| {
        const table = try db.openTable(name);
        defer table.deinit(db.allocator);
        var scan: Database.RowScan = undefined;
        try scan.init(db, &table);
        defer scan.deinit();
        while (try scan.next()) |row| {
            const scratch = scan.scratch.allocator();
            const values = try partition_bound.keyValues(db, scratch, parent, row.values);
            if (try partition_bound.find(scratch, strategy, &new, values) == null) continue;
            const text = "updated partition constraint for default partition \"{s}\" would be " ++
                "violated by some row";
            const failure = EngineError.CheckConstraintViolation;
            const shown = if (way == .create) last.name else name;
            const err = db.failAs("23514", failure, "", text, .{schema.ownName(shown)});
            db.detail.about(.{ .table = shown });
            return err;
        }
    }
}

/// The table itself, or for a partitioned one its partitions that have rows. `gpa` is an arena.
pub fn leavesOf(db: *Database, gpa: Allocator, name: []const u8) EngineError![]const []const u8 {
    const table = try db.openTable(name);
    defer table.deinit(db.allocator);
    if (!table.isPartitioned()) return gpa.dupe([]const u8, &.{name});
    return partition.leavesOf(&db.catalog, gpa, name) catch |err| Database.catalogError(err);
}

/// `parent` is empty for a table that is no partition any more.
pub fn setParent(db: *Database, name: []const u8, parent: []const u8) EngineError!void {
    const table = try db.openTable(name);
    defer table.deinit(db.allocator);
    var new = table;
    new.parent = parent;
    db.catalog.storeTable(&new) catch |err| return Database.catalogError(err);
}

// ── What a partition gets from its parent ──

/// Gives a partition an index for each one of its parent that it has none for yet.
pub fn giveIndexes(
    db: *Database,
    arena: *ast.AstArena,
    parent_name: []const u8,
    name: []const u8,
) EngineError!void {
    const parent = try db.openTable(parent_name);
    defer parent.deinit(db.allocator);
    for (parent.indexes) |*index| try giveIndex(db, arena, &parent, index, name);
}

/// Gives each partition of a table an index like one of the table.
pub fn spreadIndex(
    db: *Database,
    arena: *ast.AstArena,
    table_name: []const u8,
    index_name: []const u8,
) EngineError!void {
    const table = try db.openTable(table_name);
    defer table.deinit(db.allocator);
    if (!table.isPartitioned()) return;
    const index = for (table.indexes) |*index| {
        if (std.mem.eql(u8, index.index_name, index_name)) break index;
    } else return;
    const partitions = partition.list(&db.catalog, arena.allocator(), table_name) catch |err|
        return Database.catalogError(err);
    for (partitions) |*own| try giveIndex(db, arena, &table, index, own.name);
}

fn giveIndex(
    db: *Database,
    arena: *ast.AstArena,
    parent: *const TableInfo,
    index: *const IndexInfo,
    name: []const u8,
) EngineError!void {
    const gpa = arena.allocator();
    const constraint = parent.constraintOf(index);
    const table = try db.openTable(name);
    defer table.deinit(db.allocator);
    for (table.indexes) |*own| {
        if (std.mem.eql(u8, own.parent, index.index_name)) return;
        if (own.parent.len > 0 or !isLike(parent, index, constraint, &table, own)) continue;
        return setIndexParent(db, gpa, name, own.index_name, index.index_name);
    }
    if (constraint) |own| {
        const names = own.keyColumns().?;
        if (own.rule == .primary_key and table.primaryKey() != null) {
            const text = "multiple primary keys for table \"{s}\" are not allowed";
            return db.refuse("42P16", "", text, .{schema.ownName(name)});
        }
        const count = table.indexes.len;
        try constraint_mod.add(db, arena, &table, &.{
            .name = null,
            .rule = if (own.rule == .primary_key)
                .{ .primary_key = .{ .columns = names, .index = parent.keyIndexOf(own) } }
            else
                .{ .unique = .{ .columns = names, .index = parent.keyIndexOf(own) } },
            .flags = own.flags,
        });
        const new = try db.openTable(name);
        defer new.deinit(db.allocator);
        assert(new.indexes.len == count + 1);
        return setIndexParent(db, gpa, name, new.indexes[count].index_name, index.index_name);
    }
    var stmt = try index_rule.statementOf(db, arena, parent, index);
    stmt.table = name;
    stmt.name = try relation.nameForIndex(db, gpa, &stmt);
    _ = try db.executeCreateIndex(&stmt);
    return setIndexParent(db, gpa, name, stmt.name, index.index_name);
}

/// Whether the index of a partition can be the part of an index of its parent.
pub fn isLike(
    parent: *const TableInfo,
    index: *const IndexInfo,
    constraint: ?*const Constraint,
    table: *const TableInfo,
    own: *const IndexInfo,
) bool {
    const own_constraint = table.constraintOf(own);
    if (constraint) |wanted| {
        const found = own_constraint orelse return false;
        if (std.meta.activeTag(found.rule) != wanted.rule) return false;
    }
    if (index.is_unique != own.is_unique or index.index_type != own.index_type) return false;
    if (index.are_nulls_equal != own.are_nulls_equal) return false;
    if (index.columnCount() != own.columnCount()) return false;
    if (index.included_columns.len != own.included_columns.len) return false;
    if (index.gin_opclass != own.gin_opclass) return false;
    for (0..index.columnCount()) |i| {
        if (index.orderAt(i) != own.orderAt(i)) return false;
        switch (index.partAt(i)) {
            .column => |place| {
                if (own.placeAt(i) == IndexInfo.expression_place) return false;
                const name = table.columns[own.columnAt(i)].name;
                if (!std.mem.eql(u8, parent.columns[place].name, name)) return false;
            },
            .expression => |sql| {
                if (own.placeAt(i) != IndexInfo.expression_place) return false;
                if (!std.mem.eql(u8, sql, own.partAt(i).expression)) return false;
            },
        }
    }
    for (index.included_columns, own.included_columns) |a, b| if (!std.mem.eql(u8, a, b)) {
        return false;
    };
    return std.mem.eql(u8, index.condition, own.condition);
}

pub fn setIndexParent(
    db: *Database,
    gpa: Allocator,
    table_name: []const u8,
    index_name: []const u8,
    parent: []const u8,
) EngineError!void {
    const table = try db.openTable(table_name);
    defer table.deinit(db.allocator);
    const indexes = try gpa.dupe(IndexInfo, table.indexes);
    for (indexes) |*index| {
        if (std.mem.eql(u8, index.index_name, index_name)) index.parent = parent;
    }
    var new = table;
    new.indexes = indexes;
    db.catalog.storeTable(&new) catch |err| return Database.catalogError(err);
}

/// The indexes of a table that is no partition any more belong to it alone.
pub fn freeIndexes(db: *Database, gpa: Allocator, name: []const u8) EngineError!void {
    const table = try db.openTable(name);
    defer table.deinit(db.allocator);
    const indexes = try gpa.dupe(IndexInfo, table.indexes);
    for (indexes) |*index| index.parent = "";
    var new = table;
    new.indexes = indexes;
    db.catalog.storeTable(&new) catch |err| return Database.catalogError(err);
}

/// An index of a partitioned table is valid once each of the partitions has its part of it.
pub fn settleIndex(
    db: *Database,
    gpa: Allocator,
    table_name: []const u8,
    index_name: []const u8,
) EngineError!void {
    const table = try db.openTable(table_name);
    defer table.deinit(db.allocator);
    const partitions = partition.list(&db.catalog, gpa, table_name) catch |err|
        return Database.catalogError(err);
    const is_whole = for (partitions) |*own| {
        const part = try db.openTable(own.name);
        defer part.deinit(db.allocator);
        for (part.indexes) |*index| {
            if (std.mem.eql(u8, index.parent, index_name) and index.state == .valid) break;
        } else break false;
    } else true;
    const indexes = try gpa.dupe(IndexInfo, table.indexes);
    const index = for (indexes) |*index| {
        if (std.mem.eql(u8, index.index_name, index_name)) break index;
    } else return;
    const state: catalog.IndexState = if (is_whole) .valid else .invalid;
    if (index.state == state) return;
    index.state = state;
    var new = table;
    new.indexes = indexes;
    db.catalog.storeTable(&new) catch |err| return Database.catalogError(err);
    if (index.parent.len == 0) return;
    const parent_name = try gpa.dupe(u8, table.parent);
    const parent_index = try gpa.dupe(u8, index.parent);
    try settleIndex(db, gpa, parent_name, parent_index);
}

/// The indexes of the partitions follow one of the table that has got another name.
pub fn renameIndex(
    db: *Database,
    gpa: Allocator,
    table_name: []const u8,
    old_name: []const u8,
    new_name: []const u8,
) EngineError!void {
    for (try partsOf(db, gpa, table_name, old_name)) |part| {
        try setIndexParent(db, gpa, part.table, part.index, new_name);
    }
}

pub const IndexPart = struct { table: []const u8, index: []const u8 };

/// The indexes of the partitions of a table that are parts of one of its own. `gpa` is an arena.
pub fn partsOf(
    db: *Database,
    gpa: Allocator,
    table_name: []const u8,
    index_name: []const u8,
) EngineError![]const IndexPart {
    var parts: std.ArrayList(IndexPart) = .empty;
    const partitions = partition.list(&db.catalog, gpa, table_name) catch |err|
        return Database.catalogError(err);
    for (partitions) |*own| {
        const table = try db.openTable(own.name);
        defer table.deinit(db.allocator);
        for (table.indexes) |*index| {
            if (!std.mem.eql(u8, index.parent, index_name)) continue;
            const name = try gpa.dupe(u8, index.index_name);
            try parts.append(gpa, .{ .table = own.name, .index = name });
        }
    }
    return parts.items;
}

fn giveForeignKeys(
    db: *Database,
    gpa: Allocator,
    parent: *const TableInfo,
    name: []const u8,
) EngineError!void {
    var keys: std.ArrayList(Constraint) = .empty;
    for (parent.constraints) |constraint| {
        if (constraint.rule == .foreign_key) try keys.append(gpa, constraint);
    }
    try foreign_key.add(db, gpa, name, keys.items);
}

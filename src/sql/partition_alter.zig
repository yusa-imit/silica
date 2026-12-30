//! What ALTER TABLE has to do with partitions. A partition always has the columns of its parent, so
//! that a statement changes them in the parent, and all partitions follow. The same goes for the
//! constraints that a partition has from there.

const std = @import("std");
const Allocator = std.mem.Allocator;

const alter_table = @import("alter_table.zig");
const ast = @import("ast.zig");
const Action = ast.AlterTableAction;
const catalog = @import("catalog.zig");
const Constraint = catalog.Constraint;
const IndexInfo = catalog.IndexInfo;
const TableInfo = catalog.TableInfo;
const column_names = @import("column_names.zig");
const constraint_mod = @import("constraint.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const notice = @import("notice.zig");
const partition = @import("partition.zig");
const schema = @import("schema.zig");
const table_like = @import("table_like.zig");

const wrong_definition = "42P16";
const without_only = "Do not specify the ONLY keyword.";

/// Before an action. `is_followed` says that the parent of the table has done it already.
pub fn check(
    db: *Database,
    stmt: *const ast.AlterTableStmt,
    table: *const TableInfo,
    action: *const Action,
    is_followed: bool,
) EngineError!void {
    if (table.isPartition() and !is_followed) try checkPartition(db, table, action);
    if (!table.isPartitioned()) return;
    try checkKey(db, table, action);
    if (action.* == .add_key) {
        const text = "ALTER TABLE / ADD CONSTRAINT USING INDEX is not supported on partitioned " ++
            "tables";
        return db.refuse("0A000", "", text, .{});
    }
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const partitions = partition.list(&db.catalog, arena.allocator(), table.name) catch |err|
        return Database.catalogError(err);
    if (stmt.is_only) try checkOnly(db, table, partitions, action);
    if (partitions.len == 0 or action.* != .add_column) return;
    if (action.add_column.col_def.identity == null) return;
    const text = "cannot recursively add identity column to table that has child tables";
    return db.refuse("42P16", "", text, .{});
}

/// A partition cannot change what it has from its parent.
fn checkPartition(db: *Database, table: *const TableInfo, action: *const Action) EngineError!void {
    const parent = try db.openTable(table.parent);
    defer parent.deinit(db.allocator);
    const own_name = schema.ownName(table.name);
    switch (action.*) {
        .add_column => return db.refuse("42809", "", "cannot add column to a partition", .{}),
        .drop_column => |*dropped| {
            if (table.columnIndex(dropped.name) == null) return;
            const text = "cannot drop inherited column \"{s}\"";
            return db.refuse(wrong_definition, dropped.name, text, .{dropped.name});
        },
        .rename_column => |*names| {
            if (table.columnIndex(names.old_name) == null) return;
            const text = "cannot rename inherited column \"{s}\"";
            return db.refuse(wrong_definition, names.old_name, text, .{names.old_name});
        },
        .alter_column => |*alter| {
            const name = alter.col_name;
            const place = parent.columnIndex(name) orelse return;
            switch (alter.action) {
                .set_type => {
                    const text = "cannot alter inherited column \"{s}\"";
                    return db.refuse(wrong_definition, name, text, .{name});
                },
                .drop_not_null => if (parent.columns[place].flags.not_null) {
                    const text = "column \"{s}\" is marked NOT NULL in parent table";
                    return db.refuse(wrong_definition, name, text, .{name});
                },
                .drop_expression => if (parent.columns[place].flags.is_generated) {
                    const text = "cannot drop generation expression from inherited column";
                    return db.refuse(wrong_definition, name, text, .{});
                },
                else => {},
            }
        },
        .drop_constraint => |*dropped| {
            const constraint = table.findConstraint(dropped.name) orelse return;
            if (originOf(&parent, table, constraint) == null) return;
            const text = "cannot drop inherited constraint \"{s}\" of relation \"{s}\"";
            return db.refuse(wrong_definition, "", text, .{ dropped.name, own_name });
        },
        .rename_constraint => |*names| {
            const constraint = table.findConstraint(names.old_name) orelse return;
            if (constraint.rule != .check) return;
            if (originOf(&parent, table, constraint) == null) return;
            const text = "cannot rename inherited constraint \"{s}\"";
            return db.refuse(wrong_definition, "", text, .{names.old_name});
        },
        .alter_constraint => |*alter| {
            const constraint = table.findConstraint(alter.name) orelse return;
            const origin = originOf(&parent, table, constraint) orelse return;
            const text = "cannot alter constraint \"{s}\" on relation \"{s}\"";
            const err = db.refuse("55000", "", text, .{ alter.name, own_name });
            const why =
                "Constraint \"{s}\" is derived from constraint \"{s}\" of relation \"{s}\".";
            const parent_name = schema.ownName(parent.name);
            db.detail.explain(why, .{ alter.name, origin.name, parent_name });
            db.detail.suggest("You may alter the constraint it derives from instead.", .{});
            return err;
        },
        else => {},
    }
}

/// The constraint of the parent that a partition has a constraint from. One with an index says so
/// there, and the others have the same name.
pub fn originOf(
    parent: *const TableInfo,
    table: *const TableInfo,
    constraint: *const Constraint,
) ?*const Constraint {
    if (constraint.hasIndex()) {
        const index = indexOf(table, constraint) orelse return null;
        for (parent.indexes) |*own| {
            if (std.mem.eql(u8, own.index_name, index.parent)) return parent.constraintOf(own);
        }
        return null;
    }
    const found = parent.findConstraint(constraint.name) orelse return null;
    return if (std.meta.activeTag(found.rule) == constraint.rule) found else null;
}

pub fn indexOf(table: *const TableInfo, constraint: *const Constraint) ?*const IndexInfo {
    for (table.indexes) |*index| {
        if (table.constraintOf(index) == constraint) return index;
    }
    return null;
}

/// Where a row belongs must not change.
fn checkKey(db: *Database, table: *const TableInfo, action: *const Action) EngineError!void {
    const name, const word = switch (action.*) {
        .drop_column => |*dropped| .{ dropped.name, "drop" },
        .alter_column => |*alter| if (alter.action == .set_type)
            .{ alter.col_name, "alter" }
        else
            return,
        else => return,
    };
    if (!isInKey(table, name)) return;
    const text = "cannot {s} column \"{s}\" because it is part of the partition key of relation " ++
        "\"{s}\"";
    const args = .{ word, name, schema.ownName(table.name) };
    return db.refuse(wrong_definition, name, text, args);
}

fn isInKey(table: *const TableInfo, column: []const u8) bool {
    const place = table.columnIndex(column) orelse return false;
    const key = &table.partitioning.?.key;
    if (key.hasColumn(place)) return true;
    return for (key.expressions) |sql| {
        if (column_names.isIn(sql, column)) break true;
    } else false;
}

/// ONLY leaves out the partitions, and most things need them.
fn checkOnly(
    db: *Database,
    table: *const TableInfo,
    partitions: []const partition.Partition,
    action: *const Action,
) EngineError!void {
    if (action.* == .add_constraint and action.add_constraint.rule == .foreign_key) {
        const text = "cannot use ONLY for foreign key on partitioned table \"{s}\" referencing " ++
            "relation \"{s}\"";
        const key = &action.add_constraint.rule.foreign_key;
        const args = .{ schema.ownName(table.name), schema.ownName(key.references.table) };
        return db.refuse("42809", "", text, args);
    }
    if (partitions.len == 0) return;
    const text = switch (action.*) {
        .add_column => "column must be added to child tables too",
        .drop_column => "cannot drop column from only the partitioned table when partitions exist",
        .add_constraint => |*constraint| switch (constraint.rule) {
            .check => "constraint must be added to child tables too",
            else => return,
        },
        .drop_constraint => "cannot remove constraint from only the partitioned table when " ++
            "partitions exist",
        .rename_column => |*names| {
            const text = "inherited column \"{s}\" must be renamed in child tables too";
            return db.refuse(wrong_definition, names.old_name, text, .{names.old_name});
        },
        .rename_constraint => |*names| {
            const constraint = table.findConstraint(names.old_name) orelse return;
            if (constraint.rule != .check) return;
            const text = "inherited constraint \"{s}\" must be renamed in child tables too";
            return db.refuse(wrong_definition, "", text, .{names.old_name});
        },
        .alter_column => |*alter| {
            return checkOnlyColumn(db, partitions, alter.col_name, &alter.action);
        },
        else => return,
    };
    const err = db.refuse(wrong_definition, "", "{s}", .{text});
    if (action.* == .drop_column or action.* == .drop_constraint) {
        db.detail.suggest(without_only, .{});
    }
    return err;
}

fn checkOnlyColumn(
    db: *Database,
    partitions: []const partition.Partition,
    name: []const u8,
    action: *const ast.AlterColumnAction,
) EngineError!void {
    switch (action.*) {
        .set_type => {
            const text = "type of inherited column \"{s}\" must be changed in child tables too";
            return db.refuse(wrong_definition, name, text, .{name});
        },
        .set_not_null => for (partitions) |*own| {
            const table = try db.openTable(own.name);
            defer table.deinit(db.allocator);
            const place = table.columnIndex(name) orelse return;
            if (table.columns[place].flags.not_null) continue;
            const text = "constraint must be added to child tables too";
            const err = db.refuse(wrong_definition, name, text, .{});
            const why = "Column \"{s}\" of relation \"{s}\" is not already NOT NULL.";
            db.detail.explain(why, .{ name, schema.ownName(own.name) });
            db.detail.suggest(without_only, .{});
            return err;
        },
        .drop_not_null => {
            const text = "cannot remove constraint from only the partitioned table when " ++
                "partitions exist";
            const err = db.refuse(wrong_definition, name, text, .{});
            db.detail.suggest(without_only, .{});
            return err;
        },
        .drop_expression => {
            const text = "ALTER TABLE / DROP EXPRESSION must be applied to child tables too";
            return db.refuse(wrong_definition, name, text, .{});
        },
        else => {},
    }
}

/// Does to the partitions of a table what some actions have done to the table. `before` is what it
/// was.
pub fn follow(
    db: *Database,
    arena: *ast.AstArena,
    before: *const TableInfo,
    actions: []const Action,
) EngineError!void {
    if (!before.isPartitioned()) return;
    const gpa = arena.allocator();
    const partitions = partition.list(&db.catalog, gpa, before.name) catch |err|
        return Database.catalogError(err);
    if (partitions.len == 0) return;
    const after = try db.openTable(before.name);
    defer after.deinit(db.allocator);
    for (partitions) |*own| {
        var list: std.ArrayList(Action) = .empty;
        for (actions) |*action| {
            const table = try db.openTable(own.name);
            defer table.deinit(db.allocator);
            const change: Change = .{
                .db = db,
                .arena = arena,
                .before = before,
                .after = &after,
                .table = &table,
                .out = &list,
            };
            try change.add(action);
        }
        if (list.items.len == 0) continue;
        const stmt: ast.AlterTableStmt = .{ .table_name = own.name, .actions = list.items };
        try alter_table.followParent(db, arena, &stmt);
    }
}

const Change = struct {
    db: *Database,
    arena: *ast.AstArena,
    /// The parent before and after the action.
    before: *const TableInfo,
    after: *const TableInfo,
    /// The partition.
    table: *const TableInfo,
    out: *std.ArrayList(Action),

    fn append(self: *const Change, action: Action) Allocator.Error!void {
        return self.out.append(self.arena.allocator(), action);
    }

    /// Adds what an action on the parent means for the partition.
    fn add(self: *const Change, action: *const Action) EngineError!void {
        switch (action.*) {
            .add_column => |*added| {
                if (self.before.columnIndex(added.col_def.name) != null) return;
                try self.addColumn(added.col_def.name);
                try self.addConstraints();
            },
            .drop_column => |*dropped| {
                if (self.before.columnIndex(dropped.name) == null) return;
                const part: ast.DroppedPart = .{ .name = dropped.name, .cascade = dropped.cascade };
                try self.append(.{ .drop_column = part });
            },
            .alter_column => |*alter| switch (alter.action) {
                .set_type, .set_default, .drop_default => try self.append(action.*),
                .set_not_null, .drop_not_null, .drop_expression => try self.append(action.*),
                .add_identity, .set_identity, .drop_identity, .no_change => {},
            },
            .add_constraint => try self.addConstraints(),
            .drop_constraint => |*dropped| try self.dropConstraint(dropped),
            .rename_constraint => |*names| {
                const old = self.before.findConstraint(names.old_name) orelse return;
                if (!old.hasIndex()) try self.append(action.*);
            },
            .rename_column, .validate_constraint, .alter_constraint => {
                try self.append(action.*);
            },
            .row_security, .trigger, .owner, .no_change, .check_index => {},
            .set_check_option, .add_key, .rename_to, .set_schema => {},
            .attach_partition, .detach_partition => {},
        }
    }

    /// The new column gets its numbers from the sequence of the parent, if it has one.
    fn addColumn(self: *const Change, name: []const u8) EngineError!void {
        const definition = try table_like.definitionOf(self.db, self.arena, self.after, .{
            .defaults = true,
            .generated = true,
        });
        for (definition.columns) |column| if (std.mem.eql(u8, column.name, name)) {
            return self.append(.{ .add_column = .{ .col_def = column } });
        };
    }

    /// Those that the parent has got. `constraint.add` does it for keys, which have indexes.
    fn addConstraints(self: *const Change) EngineError!void {
        const definition =
            try table_like.definitionOf(self.db, self.arena, self.after, .{ .constraints = true });
        for (definition.table_constraints) |constraint| {
            if (self.before.findConstraint(constraint.name.?) != null) continue;
            const own = self.after.findConstraint(constraint.name.?).?;
            const other = self.table.findConstraint(own.name) orelse {
                var new = constraint;
                new.flags = own.flags;
                try self.append(.{ .add_constraint = new });
                continue;
            };
            const is_same =
                other.rule == .check and std.mem.eql(u8, own.rule.check, other.rule.check);
            if (!is_same) return constraint_mod.exists(self.db, self.table.name, own.name);
            const text = "merging constraint \"{s}\" with inherited definition";
            try notice.tell(self.db, text, .{own.name});
        }
        for (self.after.constraints) |*own| {
            if (own.rule != .foreign_key or self.before.findConstraint(own.name) != null) continue;
            const key = &own.rule.foreign_key;
            try self.append(.{ .add_constraint = .{
                .name = own.name,
                .flags = own.flags,
                .rule = .{ .foreign_key = .{
                    .columns = key.columns,
                    .references = .{
                        .table = key.parent,
                        .columns = key.parent_columns,
                        .on_delete = key.on_delete,
                        .on_update = key.on_update,
                    },
                } },
            } });
        }
    }

    fn dropConstraint(self: *const Change, dropped: *const ast.DroppedPart) EngineError!void {
        const old = self.before.findConstraint(dropped.name) orelse return;
        for (self.table.constraints) |*constraint| {
            if (originOf(self.before, self.table, constraint) != old) continue;
            const name = try self.arena.allocator().dupe(u8, constraint.name);
            const part: ast.DroppedPart = .{ .name = name, .cascade = dropped.cascade };
            return self.append(.{ .drop_constraint = part });
        }
    }
};

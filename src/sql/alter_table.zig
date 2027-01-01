//! ALTER TABLE. `constraint.zig` has what it does to constraints, and `foreign_key.zig` to foreign
//! keys.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const BTree = @import("../storage/btree.zig").BTree;
const cast = @import("cast.zig");
const TypeName = @import("cast_failure.zig").TypeName;
const catalog = @import("catalog.zig");
const ColumnInfo = catalog.ColumnInfo;
const Constraint = catalog.Constraint;
const column_names = @import("column_names.zig");
const constraint_mod = @import("constraint.zig");
const domain_type = @import("domain_type.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const enum_type = @import("enum_type.zig");
const dump = @import("dump.zig");
const executor = @import("executor.zig");
const foreign_key = @import("foreign_key.zig");
const IndexInfo = catalog.IndexInfo;
const index_build = @import("index_build.zig");
const index_rule = @import("index_rule.zig");
const materialized_view = @import("materialized_view.zig");
const notice = @import("notice.zig");
const partition = @import("partition.zig");
const partition_alter = @import("partition_alter.zig");
const partition_attach = @import("partition_attach.zig");
const partition_bound = @import("partition_bound.zig");
const partition_define = @import("partition_define.zig");
const relation = @import("relation.zig");
const rewrite = @import("rewrite.zig");
const routine = @import("routine.zig");
const rule_text = @import("rule_text.zig");
const schema = @import("schema.zig");
const sequence = @import("sequence.zig");
const stored_row = @import("stored_row.zig");
const stored_time = @import("stored_time.zig");
const system_function = @import("system_function.zig");
const table_rules = @import("table_rules.zig");
const temporary = @import("temporary.zig");
const TableInfo = catalog.TableInfo;
const trigger = @import("trigger.zig");
const TypeChange = @import("type_change.zig").TypeChange;
const Value = executor.Value;
const view = @import("view.zig");
const view_text = @import("view_text.zig");

/// All actions are done, or none.
pub fn execute(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.AlterTableStmt,
) EngineError!void {
    return executeAll(db, arena, stmt, false);
}

/// Does to a partition what the statement has done to its parent.
pub fn followParent(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.AlterTableStmt,
) EngineError!void {
    return executeAll(db, arena, stmt, true);
}

fn executeAll(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.AlterTableStmt,
    is_followed: bool,
) EngineError!void {
    const kind = try relation.kindOf(db, stmt.table_name);
    if (stmt.if_exists and kind == null) {
        return schema.tellMissing(db, "relation", stmt.table_name);
    }
    switch (stmt.kind) {
        .table => if (kind == .@"composite type") {
            relation.checkNamed(db, stmt.table_name, .table) catch |err| {
                db.detail.suggest("Use ALTER TYPE instead.", .{});
                return err;
            };
        },
        .view => try relation.checkNamed(db, stmt.table_name, .view),
        .materialized_view => {
            try relation.checkNamed(db, stmt.table_name, .@"materialized view");
        },
    }
    if (kind == .view) return view.alter(db, arena, stmt);
    try db.current_txn.?.deferred.checkTable(db, stmt.table_name, "ALTER TABLE");
    const actions = try arena.allocator().dupe(ast.AlterTableAction, stmt.actions);
    std.mem.sort(ast.AlterTableAction, actions, stmt, comesBefore);
    var rest: []const ast.AlterTableAction = actions;
    while (rest.len > 0) {
        const table = try db.openTable(stmt.table_name);
        defer table.deinit(db.allocator);
        if (table.isView()) {
            try materialized_view.checkAction(db, table.name, .@"materialized view", &rest[0]);
        }
        // The rows that the action before this one wrote are there too.
        try db.advanceStatement();
        const type_count = countOfNewTypes(rest);
        const done = rest[0..@max(type_count, 1)];
        for (done) |*action| try partition_alter.check(db, stmt, &table, action, is_followed);
        // The DEFAULT of a partition can need the sequence that goes with a column.
        const partitions_first = rest[0] == .drop_column;
        if (!stmt.is_only and partitions_first) try partition_alter.follow(db, arena, &table, done);
        if (type_count > 0) {
            try setTypes(db, arena, &table, done);
        } else {
            try alterTable(db, arena, &table, &rest[0], stmt.is_only);
        }
        if (!stmt.is_only and !partitions_first) {
            try partition_alter.follow(db, arena, &table, done);
        }
        rest = rest[done.len..];
    }
    for (stmt.actions) |*action| switch (action.*) {
        .add_column, .add_constraint, .alter_column => {
            return stored_time.settleTable(db, arena, stmt.table_name);
        },
        else => {},
    };
}

/// The order in which PostgreSQL does the actions of one statement. So a constraint can be about a
/// column that comes after it, and a DEFAULT that does not fit a new type can go before.
const Pass = enum {
    drop,
    set_type,
    drop_source,
    add_column,
    set_not_null,
    add_key,
    add_constraint,
    others,
};

fn passOf(stmt: *const ast.AlterTableStmt, action: *const ast.AlterTableAction) Pass {
    return switch (action.*) {
        .drop_constraint => .drop,
        .drop_column => |*dropped| if (isSource(stmt, dropped.name)) .drop_source else .drop,
        .add_column => .add_column,
        .add_constraint => |*constraint| switch (constraint.rule) {
            .primary_key, .unique, .exclusion => .add_key,
            .check, .foreign_key => .add_constraint,
        },
        .alter_column => |*alter| switch (alter.action) {
            .drop_default, .drop_not_null, .drop_identity, .drop_expression => .drop,
            .set_type => .set_type,
            .set_not_null => .set_not_null,
            .set_default, .add_identity => .add_constraint,
            .set_identity, .no_change => .others,
        },
        .add_key => .add_key,
        .validate_constraint, .alter_constraint, .row_security, .trigger, .owner => .others,
        .no_change, .check_index, .set_view_options => .others,
        // Alone in their statement.
        .rename_column, .rename_constraint, .rename_to, .set_schema => .others,
        .attach_partition, .detach_partition => .others,
    };
}

/// Whether a USING of the statement reads the column. It does so before the column goes.
fn isSource(stmt: *const ast.AlterTableStmt, column: []const u8) bool {
    for (stmt.actions) |*action| {
        const using = if (newTypeOf(action)) |new| new.using orelse continue else continue;
        if (column_names.isIn(using.sql, column)) return true;
    }
    return false;
}

fn comesBefore(
    stmt: *const ast.AlterTableStmt,
    a: ast.AlterTableAction,
    b: ast.AlterTableAction,
) bool {
    return @backingInt(passOf(stmt, &a)) < @backingInt(passOf(stmt, &b));
}

fn newTypeOf(action: *const ast.AlterTableAction) ?*const ast.NewType {
    if (action.* != .alter_column) return null;
    const change = &action.alter_column.action;
    return if (change.* == .set_type) &change.set_type else null;
}

fn countOfNewTypes(actions: []const ast.AlterTableAction) usize {
    for (actions, 0..) |*action, i| if (newTypeOf(action) == null) return i;
    return actions.len;
}

fn alterTable(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    action: *const ast.AlterTableAction,
    is_only: bool,
) EngineError!void {
    const gpa = arena.allocator();
    return switch (action.*) {
        .add_column => |*add| addColumn(db, arena, table, &add.col_def, add.if_not_exists),
        .add_constraint => |*definition| if (is_only)
            addToParent(db, arena, table, definition)
        else
            constraint_mod.add(db, arena, table, definition),
        .drop_constraint => |*dropped| constraint_mod.drop(db, gpa, table, dropped),
        .validate_constraint => |name| constraint_mod.validate(db, arena, table, name),
        .alter_constraint => |*alter| {
            return constraint_mod.alter(db, gpa, table, alter.name, alter.flags);
        },
        .rename_constraint => |*names| constraint_mod.rename(db, gpa, table, names),
        .drop_column => |*dropped| dropColumn(db, arena, table, dropped),
        .rename_column => |*names| renameColumn(db, arena, table, names),
        .rename_to => |name| renameTable(db, arena, table, name),
        .set_schema => |name| moveTable(db, arena, table, name),
        .alter_column => |*alter| alterColumn(db, arena, table, alter.col_name, alter.action),
        .row_security => |change| setRowSecurity(db, table.name, change),
        .trigger => |own| {
            return routine.enableTriggers(db, gpa, table.name, own.name, own.is_enabled);
        },
        .add_key => |*key| constraint_mod.addToIndex(db, arena, table, key),
        .check_index => |own| try relation.checkIndexOf(db, table, own.name, own.is_unique),
        .attach_partition => |*own| partition_attach.attach(db, arena, table, own),
        .detach_partition => |*own| partition_attach.detach(db, arena, table, own),
        .set_view_options => {}, // See `view.alter`.
        .owner, .no_change => {},
    };
}

/// ADD CONSTRAINT for a table without its partitions. ALTER INDEX ... ATTACH PARTITION gives it
/// their indexes, one after the other.
fn addToParent(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    definition: *const ast.TableConstraint,
) EngineError!void {
    try constraint_mod.addAlone(db, arena, table, definition);
    const altered = try db.openTable(table.name);
    defer altered.deinit(db.allocator);
    if (!altered.isPartitioned() or altered.indexes.len == table.indexes.len) return;
    const index = &altered.indexes[table.indexes.len];
    try partition_define.settleIndex(db, arena.allocator(), table.name, index.index_name);
}

/// The policies hold for the owner of a table too, so FORCE has nothing to say.
fn setRowSecurity(db: *Database, table: []const u8, change: ast.RowSecurity) EngineError!void {
    return switch (change) {
        .enable => db.catalog.enableRLS(table),
        .disable => db.catalog.disableRLS(table),
        .force, .no_force => {},
    };
}

/// The expressions of a column that ALTER TABLE adds.
const AddedColumn = struct {
    index: u16,
    default: ?*const ast.Expr,
    generated: ?*const ast.Expr,
    foreign_keys: foreign_key.Added,
};

fn addColumn(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    definition: *const ast.ColumnDef,
    if_not_exists: bool,
) EngineError!void {
    try db.checkColumnName(definition.name);
    if (table.columnIndex(definition.name) != null) {
        if (!if_not_exists) return db.columnExists(table.name, definition.name);
        const text = "column \"{s}\" of relation \"{s}\" already exists";
        const args = .{ definition.name, schema.ownName(table.name) };
        return notice.skip(db, "42701", text, args);
    }
    const gpa = arena.allocator();
    try view_text.settleReaders(db, arena, table.name);
    try sequence.checkColumn(db, table.name, definition);
    const index: u16 = @intCast(table.columns.len);
    const columns =
        try std.mem.concat(gpa, ColumnInfo, &.{ table.columns, &.{.fromAst(definition)} });
    const column = &columns[index];
    const flags = column.flags;
    var altered = table.*;
    altered.columns = columns;
    try table_rules.checkColumn(db, arena, &altered, definition);
    const added_constraints =
        try constraint_mod.ofNewColumn(db, gpa, &altered, definition);
    altered.constraints = added_constraints.constraints;
    altered.indexes = added_constraints.indexes; // `rewriteTable` makes the new ones.
    const keys = try foreign_key.ofColumn(db, gpa, &altered, definition);
    try foreign_key.giveNames(db, gpa, &altered, keys);
    if (flags.autoincrement) column.numbering =
        try sequence.addToColumn(db, gpa, table.name, column, definition.identity);
    const foreign_keys: foreign_key.Added = try .init(db, gpa, &altered, keys);
    defer foreign_keys.deinit(db);
    const added: AddedColumn = .{
        .index = index,
        .default = try table_rules.checkedDefault(db, arena, definition),
        .generated = if (flags.is_generated)
            try db.storedValue(arena, table, column, column.generated_expr)
        else
            null,
        .foreign_keys = foreign_keys,
    };

    // A row without a value for the last columns has NULL there.
    const takes_null = if (column.modifier.domain) |domain| domain.takesAll() else true;
    const is_null_everywhere = added.default == null and !flags.is_generated and takes_null and
        !flags.autoincrement and !flags.not_null and added_constraints.new.len == 0;
    if (is_null_everywhere) {
        db.catalog.replaceTable(&altered) catch |err| return Database.catalogError(err);
    } else {
        const sources = try gpa.alloc(?u16, altered.columns.len);
        for (sources, 0..) |*source, i| source.* = if (i == index) null else @intCast(i);
        try rewriteTable(db, arena, table, altered, .{
            .sources = sources,
            .added = added,
            .checks = try table_rules.checksOf(db, arena, &altered, added_constraints.new),
            .not_null = if (flags.not_null) &.{index} else &.{},
        });
    }
    db.catalog.storeColumnEntries(table.name, column) catch |err|
        return Database.catalogError(err);
    try foreign_key.add(db, gpa, table.name, keys);
}

/// The conditions of policies and triggers are for the type that the column has.
fn checkRules(
    db: *Database,
    arena: *ast.AstArena,
    table: []const u8,
    column: []const u8,
) EngineError!void {
    const text = "cannot alter type of a column used in a {s} definition";
    const triggers = try trigger.readersOf(db, arena, table, column, .conditions);
    if (triggers.len > 0) {
        const err = db.refuse("0A000", column, text, .{"trigger"});
        const detail = "trigger {s} on table {f} depends on column \"{s}\"";
        db.detail.explain(detail, .{ triggers[0].name, schema.shown(table), column });
        return err;
    }
    const policies = try rule_text.readersOf(db, arena, table, column);
    if (policies.len > 0) {
        const err = db.refuse("0A000", column, text, .{"policy"});
        const detail = "policy {s} on table {f} depends on column \"{s}\"";
        const own = &policies[0];
        const args = .{ own.policy_name, schema.shown(own.table_name), column };
        db.detail.explain(detail, args);
        return err;
    }
}

pub fn dropColumn(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    part: *const ast.DroppedPart,
) EngineError!void {
    const name = part.name;
    const dropped = table.columnIndex(name) orelse {
        if (!part.if_exists) return db.noColumn(table.name, name);
        const text = "column \"{s}\" of relation \"{s}\" does not exist";
        return notice.skip(db, "00000", text, .{ name, schema.ownName(table.name) });
    };
    if (table.columns.len == 1) {
        const text = "a table needs a column, and \"{s}\" is the only one of \"{s}\"";
        return db.refuse("0A000", name, text, .{ name, table.name });
    }
    const gpa = arena.allocator();
    if (try relation.dropUsersOf(db, arena, table, name, part.cascade)) |generated| {
        for (generated) |other| {
            const now = try db.openTable(table.name);
            defer now.deinit(db.allocator);
            try dropColumn(db, arena, &now, &.{ .name = other, .cascade = true });
        }
        const again = try db.openTable(table.name);
        defer again.deinit(db.allocator);
        return dropColumn(db, arena, &again, part);
    }
    try sequence.dropOf(db, gpa, &.{table.name}, table.columns[dropped].name, part.cascade);
    var columns: std.ArrayList(ColumnInfo) = .empty;
    var sources: std.ArrayList(?u16) = .empty;
    for (table.columns, 0..) |column, i| {
        if (i == dropped) continue;
        try columns.append(gpa, column);
        try sources.append(gpa, @intCast(i));
    }

    var altered = table.*;
    altered.columns = columns.items;
    altered.constraints = try constraintsWithout(gpa, table.constraints, name);
    altered.indexes = try indexesWithout(gpa, table.indexes, dropped, name);
    altered.idle_indexes = try indexesWithout(gpa, table.idle_indexes, dropped, name);
    if (altered.partitioning) |*partitioning| {
        partitioning.key = try indexWithout(gpa, partitioning.key, dropped);
    }
    try rewriteTable(db, arena, table, altered, .{ .sources = sources.items });
    db.catalog.deleteColumnEntries(table.name, table.columns[dropped].name) catch |err|
        return Database.catalogError(err);
    try foreign_key.forget(db, gpa, table, altered.constraints);
}

fn constraintsWithout(
    gpa: Allocator,
    constraints: []const Constraint,
    column: []const u8,
) Allocator.Error![]const Constraint {
    var rest: std.ArrayList(Constraint) = .empty;
    for (constraints) |constraint| {
        const needs_it = switch (constraint.rule) {
            .primary_key, .unique => |names| column_names.has(names, column),
            .check => |sql| column_names.isIn(sql, column),
            .foreign_key => |*key| column_names.has(key.columns, column),
            // It goes with its index.
            .exclusion => false,
        };
        if (!needs_it) try rest.append(gpa, constraint);
    }
    return rest.items;
}

/// The indexes that do not need the column at `dropped`, with the new places of their columns.
fn indexesWithout(
    gpa: Allocator,
    indexes: []const IndexInfo,
    dropped: u16,
    column: []const u8,
) Allocator.Error![]const IndexInfo {
    var rest: std.ArrayList(IndexInfo) = .empty;
    for (indexes) |index| {
        if (index.hasColumn(dropped) or column_names.has(index.included_columns, column)) continue;
        const reads_it = for (index.expressions) |sql| {
            if (column_names.isIn(sql, column)) break true;
        } else column_names.isIn(index.condition, column);
        if (reads_it) continue;
        try rest.append(gpa, try indexWithout(gpa, index, dropped));
    }
    return rest.items;
}

fn indexWithout(gpa: Allocator, index: IndexInfo, dropped: u16) Allocator.Error!IndexInfo {
    const others = try gpa.dupe(u16, index.other_columns);
    for (others) |*place| place.* = placeWithout(place.*, dropped);
    var moved = index;
    moved.column_index = placeWithout(moved.column_index, dropped);
    moved.other_columns = others;
    return moved;
}

fn placeWithout(place: u16, dropped: u16) u16 {
    const is_moved = place != IndexInfo.expression_place and place > dropped;
    return place - @intFromBool(is_moved);
}

/// What `rewriteTable` does to each row.
const RowChange = struct {
    /// The place that each column has in the old table, or null for the one in `added`.
    sources: []const ?u16,
    added: ?AddedColumn = null,
    converted: []const Converted = &.{},
    /// What the new rows have to fulfil. The old ones may not.
    checks: []const Database.Check = &.{},
    not_null: []const u16 = &.{},
    changed_type: ?*const TypeChange = null,

    /// A column with another type than in the old table.
    const Converted = struct {
        place: u16,
        /// Reads the old row. Null if the old value is the new one.
        using: ?*const ast.Expr,
    };
};

/// Gives the values of a type in all rows of a table what ALTER TYPE makes of them.
pub fn changeOwnType(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    change: *const TypeChange,
) EngineError!void {
    if (table.isPartitioned()) {
        try partition_bound.changeType(db, arena.allocator(), table, change);
    }
    const sources = try arena.allocator().alloc(?u16, table.columns.len);
    for (sources, 0..) |*source, i| source.* = @intCast(i);
    return rewriteTable(db, arena, table, table.*, .{
        .sources = sources,
        .changed_type = change,
    });
}

/// Write all rows of a table in the form that `altered` has, with new indexes, and make it the
/// table.
fn rewriteTable(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    altered: TableInfo,
    change: RowChange,
) EngineError!void {
    assert(change.sources.len == altered.columns.len);
    // What is known of the indexes is about the old columns.
    db.index_rules.forget();
    defer db.index_rules.forget();
    if (altered.isPartitioned()) { // Its partitions have the rows.
        return db.catalog.replaceTable(&altered) catch |err| Database.catalogError(err);
    }
    const gpa = arena.allocator();
    var new = altered;
    new.data_root_page_id = BTree.create(db.pages) catch |err| return Database.catalogError(err);
    const table_rewrite: TableRewrite = .{
        .db = db,
        .old = table,
        .new = &new,
        .old_names = try namesOf(gpa, table.columns),
        .names = try namesOf(gpa, altered.columns),
        .change = change,
    };
    try table_rewrite.copyRows();

    const indexes = try gpa.dupe(IndexInfo, altered.indexes);
    for (indexes) |*index| {
        index.* = try db.emptyIndex(index.*);
        try index_build.fill(db, &new, index, .refuse_duplicates);
    }
    new.indexes = indexes;
    db.catalog.replaceTable(&new) catch |err| return Database.catalogError(err);
}

fn namesOf(gpa: Allocator, columns: []const ColumnInfo) Allocator.Error![]const []const u8 {
    const names = try gpa.alloc([]const u8, columns.len);
    for (names, columns) |*name, *column| name.* = column.name;
    return names;
}

const TableRewrite = struct {
    db: *Database,
    old: *const TableInfo,
    new: *const TableInfo,
    old_names: []const []const u8,
    names: []const []const u8,
    change: RowChange,

    fn copyRows(self: *const TableRewrite) EngineError!void {
        var arena: std.heap.ArenaAllocator = .init(self.db.allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        var tree = BTree.init(self.db.pages, self.new.data_root_page_id);
        var scan: Database.RowScan = undefined;
        try scan.init(self.db, self.old);
        defer scan.deinit();
        while (try scan.next()) |stored| {
            _ = arena.reset(.retain_capacity);
            const values = try self.newValues(gpa, stored.values);
            try self.checkValues(gpa, values);
            const header = stored_row.split(stored.data).header;
            const data = try stored_row.write(gpa, header, values);
            tree.insert(stored.key, data) catch |err| return Database.rowWriteError(err);
        }
    }

    fn newValues(
        self: *const TableRewrite,
        gpa: Allocator,
        old_values: []const Value,
    ) EngineError![]Value {
        const values = try gpa.alloc(Value, self.change.sources.len);
        for (values, self.change.sources) |*value, source| {
            value.* = if (source) |index| old_values[index] else .null_value;
        }
        if (self.change.changed_type) |changed| {
            for (values, self.new.columns) |*value, *column| {
                const target: cast.Target = .ofColumn(column);
                if (changed.changes(target)) value.* = try changed.value(gpa, target, value.*);
            }
        }
        const old_row = Database.borrowedRow(gpa, self.old_names, old_values);
        for (self.change.converted) |*converted| {
            const column = &self.new.columns[converted.place];
            const value = &values[converted.place];
            value.* = if (converted.using) |expr|
                try self.db.columnValueOf(gpa, column, expr, &old_row)
            else
                try self.db.valueFor(gpa, column, value.*);
        }
        const added = self.change.added orelse return values;
        const column = &self.new.columns[added.index];
        const row = Database.borrowedRow(gpa, self.names, values);
        if (added.default orelse added.generated) |expr| {
            values[added.index] = try self.db.columnValueOf(gpa, column, expr, &row);
        }
        if (column.flags.autoincrement) {
            values[added.index] = try sequence.numberFor(self.db, self.new, column);
        }
        return values;
    }

    /// The rows that are there have to fulfil the new rules.
    fn checkValues(
        self: *const TableRewrite,
        gpa: Allocator,
        values: []const Value,
    ) EngineError!void {
        for (self.change.not_null) |place| {
            if (values[place] == .null_value) {
                return self.db.hasNull(self.new.name, self.new.columns[place].name);
            }
        }
        const row = Database.borrowedRow(gpa, self.names, values);
        for (self.change.checks) |check| {
            if (try self.db.truthOf(gpa, check.expr, &row) == false) {
                return constraint_mod.isBroken(self.db, self.new.name, check.name);
            }
        }
        for (self.change.converted) |*converted| {
            try self.checkDomain(gpa, converted.place, values);
        }
        const added = self.change.added orelse return;
        try self.checkDomain(gpa, added.index, values);
        try added.foreign_keys.check(self.db, gpa, values);
    }

    fn checkDomain(
        self: *const TableRewrite,
        gpa: Allocator,
        place: usize,
        values: []const Value,
    ) EngineError!void {
        const domain = self.new.columns[place].modifier.domain orelse return;
        try domain_type.check(self.db, gpa, domain, values[place]);
    }
};

/// Gives the columns of a table, and of its partitions, the order of `wanted`, which has the same
/// ones.
pub fn orderColumns(
    db: *Database,
    arena: *ast.AstArena,
    name: []const u8,
    wanted: []const ColumnInfo,
) EngineError!void {
    const table = try db.openTable(name);
    defer table.deinit(db.allocator);
    const gpa = arena.allocator();
    const sources = try gpa.alloc(?u16, wanted.len);
    const columns = try gpa.alloc(ColumnInfo, wanted.len);
    const places = try gpa.alloc(u16, wanted.len);
    for (wanted, 0..) |*column, i| {
        const place = table.columnIndex(column.name).?;
        sources[i] = place;
        columns[i] = table.columns[place];
        places[place] = @intCast(i);
    }
    const is_ordered = for (places, 0..) |place, i| {
        if (place != i) break false;
    } else true;
    if (is_ordered) return;

    var altered = table;
    altered.columns = columns;
    for ([_]*[]const IndexInfo{ &altered.indexes, &altered.idle_indexes }) |list| {
        const indexes = try gpa.dupe(IndexInfo, list.*);
        for (indexes) |*index| try moveColumns(gpa, index, places);
        list.* = indexes;
    }
    if (altered.partitioning) |*partitioning| try moveColumns(gpa, &partitioning.key, places);
    try rewriteTable(db, arena, &table, altered, .{ .sources = sources });
    const partitions = partition.list(&db.catalog, gpa, name) catch |err|
        return Database.catalogError(err);
    for (partitions) |*own| try orderColumns(db, arena, own.name, wanted);
}

/// `places` has the new place of each column.
fn moveColumns(gpa: Allocator, index: *IndexInfo, places: []const u16) Allocator.Error!void {
    if (index.column_index != IndexInfo.expression_place) {
        index.column_index = places[index.column_index];
    }
    const others = try gpa.dupe(u16, index.other_columns);
    for (others) |*place| if (place.* != IndexInfo.expression_place) {
        place.* = places[place.*];
    };
    index.other_columns = others;
}

// ── New types ──

/// ALTER COLUMN ... TYPE for one or more columns. All expressions read the rows as they were before
/// the statement, so that two columns can take the values of each other.
fn setTypes(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    actions: []const ast.AlterTableAction,
) EngineError!void {
    const gpa = arena.allocator();
    var altered = table.*;
    const columns = try gpa.dupe(ColumnInfo, table.columns);
    altered.columns = columns;
    const names = try gpa.alloc([]const u8, actions.len);
    var converted: std.ArrayList(RowChange.Converted) = .empty;
    var not_null: std.ArrayList(u16) = .empty;
    for (actions, names, 0..) |*action, *name, i| {
        const alter = &action.alter_column;
        name.* = alter.col_name;
        if (column_names.has(names[0..i], name.*)) {
            const text = "cannot alter type of column \"{s}\" twice";
            return db.refuse("0A000", name.*, text, .{name.*});
        }
        const place = table.columnIndex(name.*) orelse return db.noColumn(table.name, name.*);
        const column = &columns[place];
        const old: cast.Target = .ofColumn(column);
        const using = try setType(db, arena, table, column, &alter.action.set_type);
        if (using == null and cast.keepsAll(old, .ofColumn(column))) continue;
        try converted.append(gpa, .{ .place = place, .using = using });
        if (column.flags.not_null) try not_null.append(gpa, place);
    }
    for (altered.indexLists()) |indexes| {
        for (indexes) |*index| try checkIndex(db, arena, &altered, index, names);
    }

    var checked: std.ArrayList(Constraint) = .empty;
    for (table.constraints) |constraint| {
        if (constraint.rule != .check) continue;
        const sql = constraint.rule.check;
        for (names) |name| if (column_names.isIn(sql, name)) {
            try table_rules.checkCondition(db, arena, &altered, sql);
            break if (!constraint.flags.is_not_valid) try checked.append(gpa, constraint);
        };
    }
    if (converted.items.len == 0) {
        db.catalog.replaceTable(&altered) catch |err| return Database.catalogError(err);
    } else {
        const sources = try gpa.alloc(?u16, columns.len);
        for (sources, 0..) |*source, i| source.* = @intCast(i);
        try rewriteTable(db, arena, table, altered, .{
            .sources = sources,
            .converted = converted.items,
            .checks = try table_rules.checksOf(db, arena, &altered, checked.items),
            .not_null = not_null.items,
        });
    }
    for (names) |name| {
        const column = &columns[table.columnIndex(name).?];
        storeType(db, table.name, column) catch |err| return Database.catalogError(err);
    }
    if (converted.items.len > 0) try foreign_key.checkAgain(db, gpa, table.name, names);
}

fn storeType(db: *Database, table: []const u8, column: *const ColumnInfo) !void {
    try db.catalog.storeColumnEntries(table, column);
    try db.catalog.dropColumnStats(table, column.name); // Of values that are not there any more.
}

/// Gives `column`, which is one of `table`, its new type. Returns the expression for its values, or
/// null if they come from the old ones.
fn setType(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    column: *ColumnInfo,
    new: *const ast.NewType,
) EngineError!?*const ast.Expr {
    const gpa = arena.allocator();
    const name = column.name;
    const old: cast.Target = .ofColumn(column);
    const to: cast.Target = .fromAst(new.type_name.data_type, new.type_name.modifier);
    if (column.numbering.identity != null and !sequence.canCount(to)) {
        return sequence.wrongType(db, name);
    }
    if (column.flags.autoincrement and to.column_type != .integer) {
        const text = "column \"{s}\" numbers its rows, so it has to be an INTEGER";
        return db.refuse("0A000", name, text, .{name});
    }
    const new_type: TypeName = .{ .target = to };
    var using: ?*const ast.Expr = null;
    if (new.using) |*given| {
        using = try usingFor(db, arena, table, column, to, given.sql);
    } else if (!cast.isAssignable(old, to)) {
        const text = "column \"{s}\" cannot be cast automatically to type {f}";
        const err = db.failAs("42804", EngineError.TypeMismatch, name, text, .{ name, new_type });
        db.detail.suggest("You might need to specify \"USING {s}::{f}\".", .{ name, new_type });
        return err;
    } else if (system_function.textFunction(old) != null and to.isText()) {
        // The value of a `regclass` is a number, and its text is the name.
        const list = if (to.column_type == .array) "[]" else "";
        const own_name = try column_names.quoted(gpa, name);
        const sql = try std.fmt.allocPrint(gpa, "{s}::text{s}", .{ own_name, list });
        using = try usingFor(db, arena, table, column, to, sql);
    }
    if (column.flags.has_default and !cast.isAssignable(old, to)) {
        const text = "default for column \"{s}\" cannot be cast automatically to type {f}";
        return db.failAs("42804", EngineError.TypeMismatch, name, text, .{ name, new_type });
    }
    for (table.columns) |*other| {
        if (!column_names.isIn(other.generated_expr, name)) continue;
        const text = "cannot alter type of a column used by a generated column";
        const err = db.refuse("0A000", name, text, .{});
        const detail = "Column \"{s}\" is used by generated column \"{s}\".";
        db.detail.explain(detail, .{ name, other.name });
        return err;
    }
    try checkRules(db, arena, table.name, name);
    const readers = try view_text.readersOf(db, arena, table.name, name, .its_values);
    if (readers.len > 0) {
        const text = "cannot alter type of a column used by a view or rule";
        const err = db.refuse("0A000", name, text, .{});
        const detail = "rule _RETURN on {t} {f} depends on column \"{s}\"";
        const reader = &readers[0];
        db.detail.explain(detail, .{ reader.kind, schema.shown(reader.name), name });
        return err;
    }
    if (old.column_type != to.column_type) {
        column.default_expr = try castFrom(db, arena, old, column.default_expr);
        column.generated_expr = try castFrom(db, arena, old, column.generated_expr);
    }
    if (column.numbering.identity != null) {
        const sequence_type = sequence.typeFor(to);
        _ = try sequence.alterColumn(db, gpa, table, column, null, &.{ .type = sequence_type });
    }
    column.column_type = to.column_type;
    column.modifier = to.modifier;
    column.flags.has_modifier = to.modifier.needsEntry(to.column_type);
    return using;
}

/// The expression behind USING, which has to give values for a column of type `to`.
fn usingFor(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    column: *const ColumnInfo,
    to: cast.Target,
    sql: []const u8,
) EngineError!*const ast.Expr {
    const name = column.name;
    if (column.flags.is_generated) {
        const text = "cannot specify USING when altering type of generated column";
        const err = db.refuse("42611", name, text, .{});
        db.detail.explain("Column \"{s}\" is a generated column.", .{name});
        return err;
    }
    const using = try table_rules.usingExpr(db, arena, table, sql, .transform);
    if (isUnknown(using.expr) or cast.isAssignable(using.type, to)) return using.expr;
    const new_type: TypeName = .{ .target = to };
    const text = "result of USING clause for column \"{s}\" cannot be cast automatically " ++
        "to type {f}";
    const err = db.failAs("42804", EngineError.TypeMismatch, name, text, .{ name, new_type });
    db.detail.suggest("You might need to add an explicit cast.", .{});
    return err;
}

/// The SQL of a DEFAULT or a generated column gave a value of the old type, and the new one is made
/// from that.
fn castFrom(
    db: *Database,
    arena: *ast.AstArena,
    old: cast.Target,
    sql: []const u8,
) EngineError![]const u8 {
    if (sql.len == 0 or try isValueOf(db, arena, sql, old.column_type)) return sql;
    const gpa = arena.allocator();
    const type_text = try dump.typeText(gpa, old);
    return std.fmt.allocPrint(gpa, "(CAST({s} AS {s}))", .{ sql, type_text });
}

/// A text without a type, which goes into every column.
fn isUnknown(expr: *const ast.Expr) bool {
    return rewrite.bare(expr).* == .string_literal;
}

/// Whether an expression is a plain value, such as 0 or 'none', of this type.
fn isValueOf(
    db: *Database,
    arena: *ast.AstArena,
    sql: []const u8,
    column_type: catalog.ColumnType,
) EngineError!bool {
    const expr = try db.parseStoredExpr(arena, sql);
    return switch (rewrite.bare(expr).*) {
        .integer_literal => column_type == .integer,
        .string_literal => column_type == .text,
        .boolean_literal => column_type == .boolean,
        .null_literal => true,
        else => false,
    };
}

/// An expression or a condition of an index can need the old type of a column, and an index of
/// what is in the values knows a few types only.
fn checkIndex(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    index: *const IndexInfo,
    names: []const []const u8,
) EngineError!void {
    const types = if (index.isPlain() and index.entries() != .graph) plain: {
        const types = try arena.allocator().alloc(catalog.ColumnType, index.columnCount());
        for (types, 0..) |*column_type, i| {
            column_type.* = table.columns[index.columnAt(i)].column_type;
        }
        break :plain types;
    } else types: {
        const stmt = try index_rule.statementOf(db, arena, table, index);
        const method = index.index_type;
        const definition = try index_rule.define(db, arena, table, &stmt, method, .expression);
        try index_rule.checkOfExtension(db, &stmt, &definition, method);
        break :types definition.types;
    };
    if (knowsTypes(index, types)) return;
    const text = "the index \"{s}\" cannot have values of type {t}, drop it first";
    return db.refuse("42704", names[0], text, .{ index.index_name, types[0] });
}

fn knowsTypes(index: *const IndexInfo, types: []const catalog.ColumnType) bool {
    return switch (index.gin_opclass) {
        .none => true,
        .trgm_ops => types[0] == .text,
        // `checkOfExtension` has looked at it.
        .vector_ops => true,
        .several_ops => for (types, 0..) |column_type, i| {
            if (index.listClass(i, column_type) == .trgm_ops and column_type != .text) break false;
        } else true,
        .range_ops => for (types) |column_type| {
            if (column_type == .range or column_type == .multirange) break true;
        } else false,
        else => |class| catalog.GinOpClass.of(types[0]) == class,
    };
}

// ── Other changes of a column ──

fn alterColumn(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    name: []const u8,
    action: ast.AlterColumnAction,
) EngineError!void {
    const gpa = arena.allocator();
    const index = table.columnIndex(name) orelse return db.noColumn(table.name, name);
    const columns = try gpa.dupe(ColumnInfo, table.columns);
    const column = &columns[index];
    switch (action) {
        .no_change => return,
        .set_default => |default| {
            try checkNoSource(db, table, column, action);
            column.flags.autoincrement = false;
            _ = try table_rules.typedDefault(db, arena, column, default.expr);
            column.default_expr = default.sql;
        },
        .drop_default => {
            try checkNoSource(db, table, column, action);
            column.flags.autoincrement = false;
            column.default_expr = "";
        },
        .set_not_null => {
            try db.checkNoNull(table, index);
            column.flags.not_null = true;
        },
        .drop_not_null => {
            try checkNoIdentity(db, table, column, action);
            if (column_names.has(table.primaryKey() orelse &.{}, name)) {
                const text = "column \"{s}\" is in a primary key";
                return db.refuse("42P16", name, text, .{name});
            }
            column.flags.not_null = false;
        },
        .set_type => unreachable, // See `setTypes`.
        .add_identity => |*identity| {
            column.numbering = try sequence.addIdentity(db, gpa, table, column, identity);
            column.flags.autoincrement = true;
        },
        .set_identity => |*change| {
            column.numbering =
                try sequence.alterColumn(db, gpa, table, column, change.kind, &change.options);
        },
        .drop_identity => |*part| {
            if (!try dropIdentity(db, gpa, table, column, part.if_exists)) return;
        },
        .drop_expression => |*part| {
            if (!try dropExpression(db, table, column, part.if_exists)) return;
        },
    }
    if (!column.flags.autoincrement) column.numbering = .{};
    column.flags.has_default = column.default_expr.len > 0;

    var altered = table.*;
    altered.columns = columns;
    const is_default = action == .set_default or action == .drop_default;
    if (is_default and try hasShortRows(db, table)) {
        // They would take the new DEFAULT for what they had until now.
        const sources = try gpa.alloc(?u16, columns.len);
        for (sources, 0..) |*source, i| source.* = @intCast(i);
        try rewriteTable(db, arena, table, altered, .{ .sources = sources });
    } else {
        db.catalog.replaceTable(&altered) catch |err| return Database.catalogError(err);
    }
    db.catalog.storeColumnEntries(table.name, column) catch |err|
        return Database.catalogError(err);
}

/// False if the column is no identity column, and need not be one.
fn dropIdentity(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    column: *ColumnInfo,
    if_exists: bool,
) EngineError!bool {
    if (column.numbering.identity == null) {
        if (!if_exists) return sequence.notIdentity(db, table.name, column.name);
        const text = "column \"{s}\" of relation \"{s}\" is not an identity column";
        try notice.skip(db, "00000", text, .{ column.name, schema.ownName(table.name) });
        return false;
    }
    try sequence.dropIdentity(db, gpa, table, column);
    column.flags.autoincrement = false;
    return true;
}

/// False if the column is no generated one, and need not be one.
fn dropExpression(
    db: *Database,
    table: *const TableInfo,
    column: *ColumnInfo,
    if_exists: bool,
) EngineError!bool {
    if (!column.flags.is_generated) {
        const text = "column \"{s}\" of relation \"{s}\" is not a stored generated column";
        const args = .{ column.name, schema.ownName(table.name) };
        if (!if_exists) return db.refuse("55000", column.name, text, args);
        try notice.skip(db, "00000", text, args);
        return false;
    }
    column.flags.is_generated = false;
    column.generated_expr = "";
    return true;
}

/// Neither an identity column nor a generated one can have a DEFAULT.
fn checkNoSource(
    db: *Database,
    table: *const TableInfo,
    column: *const ColumnInfo,
    action: ast.AlterColumnAction,
) EngineError!void {
    try checkNoIdentity(db, table, column, action);
    if (!column.flags.is_generated) return;
    const text = "column \"{s}\" of relation \"{s}\" is a generated column";
    const args = .{ column.name, schema.ownName(table.name) };
    const err = db.refuse("42601", column.name, text, args);
    if (action != .drop_default) return err;
    const hint = "Use ALTER TABLE ... ALTER COLUMN ... DROP EXPRESSION instead.";
    db.detail.suggest(hint, .{});
    return err;
}

/// The values of an identity column come from its sequence, and it has one for each row.
fn checkNoIdentity(
    db: *Database,
    table: *const TableInfo,
    column: *const ColumnInfo,
    action: ast.AlterColumnAction,
) EngineError!void {
    if (column.numbering.identity == null) return;
    const text = "column \"{s}\" of relation \"{s}\" is an identity column";
    const args = .{ column.name, schema.ownName(table.name) };
    const err = db.refuse("42601", column.name, text, args);
    if (action != .drop_default) return err;
    const hint = "Use ALTER TABLE ... ALTER COLUMN ... DROP IDENTITY instead.";
    db.detail.suggest(hint, .{});
    return err;
}

/// Whether a row has fewer values than the table has columns, see `missingValue`.
fn hasShortRows(db: *Database, table: *const TableInfo) EngineError!bool {
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    var scan: Database.RowScan = undefined;
    try scan.init(db, table);
    defer scan.deinit();
    while (try scan.next()) |stored| {
        _ = arena.reset(.retain_capacity);
        const own = stored_row.split(stored.data).values;
        const values = executor.deserializeRow(arena.allocator(), own) catch
            return EngineError.StorageError;
        if (values.len < table.columns.len) return true;
    }
    return false;
}

fn renameColumn(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    names: *const ast.NewName,
) EngineError!void {
    const old_name = names.old_name;
    const new_name = names.new_name;
    const renamed = table.columnIndex(old_name) orelse return noColumnToRename(db, old_name);
    if (table.columnIndex(new_name)) |other| {
        if (other != renamed) return db.columnExists(table.name, new_name);
    }
    try db.checkColumnName(new_name);
    if ((try trigger.readersOf(db, arena, table.name, old_name, .statements)).len > 0) {
        const text = "a trigger of \"{s}\" needs column \"{s}\", drop it first";
        return db.refuse("2BP01", old_name, text, .{ table.name, old_name });
    }

    const gpa = arena.allocator();
    const own_names = try namesOf(gpa, table.columns);
    const texts: view_text.Renaming =
        try .ofColumn(db, arena, table.name, table.columns[renamed].name, new_name, own_names);
    const rules: rule_text.Renaming = try .of(db, arena, &texts.change);
    const columns = try gpa.dupe(ColumnInfo, table.columns);
    columns[renamed].name = new_name;
    for (columns) |*column| {
        column.generated_expr =
            try column_names.renamedInSql(gpa, column.generated_expr, old_name, new_name);
    }
    const constraints = try gpa.dupe(Constraint, table.constraints);
    for (constraints) |*constraint| switch (constraint.rule) {
        inline .primary_key, .unique => |*columns_of| {
            columns_of.* = try column_names.renamed(gpa, columns_of.*, old_name, new_name);
        },
        .check => |*sql| sql.* = try column_names.renamedInSql(gpa, sql.*, old_name, new_name),
        .foreign_key => |*key| {
            for ([_]*[]const []const u8{ &key.columns, &key.cleared_columns }) |own| {
                own.* = try column_names.renamed(gpa, own.*, old_name, new_name);
            }
        },
        .exclusion => {},
    };
    var altered = table.*;
    for ([_]*[]const IndexInfo{ &altered.indexes, &altered.idle_indexes }) |list| {
        const indexes = try gpa.dupe(IndexInfo, list.*);
        for (indexes) |*index| try renameInIndex(gpa, index, renamed, names);
        list.* = indexes;
    }
    if (altered.partitioning) |*partitioning| {
        try renameInIndex(gpa, &partitioning.key, renamed, names);
    }
    altered.columns = columns;
    altered.constraints = constraints;
    storeRenamedColumn(db, &altered, table.columns[renamed].name, new_name) catch |err|
        return Database.catalogError(err);
    try sequence.renameOwner(
        db,
        gpa,
        .{ .table = table.name, .column = old_name },
        .{ .table = table.name, .column = new_name },
    );
    try foreign_key.renameColumn(db, gpa, table, old_name, new_name);
    try texts.finish();
    try rules.finish();
}

fn renameInIndex(
    gpa: Allocator,
    index: *IndexInfo,
    renamed: u16,
    names: *const ast.NewName,
) Allocator.Error!void {
    const old_name = names.old_name;
    const new_name = names.new_name;
    if (index.column_index == renamed) index.column_name = new_name;
    index.included_columns =
        try column_names.renamed(gpa, index.included_columns, old_name, new_name);
    const expressions = try gpa.dupe([]const u8, index.expressions);
    for (expressions) |*sql| {
        sql.* = try column_names.renamedInSql(gpa, sql.*, old_name, new_name);
    }
    index.expressions = expressions;
    index.condition = try column_names.renamedInSql(gpa, index.condition, old_name, new_name);
}

/// PostgreSQL does not name the table here.
pub fn noColumnToRename(db: *Database, name: []const u8) EngineError {
    return db.fail(EngineError.ColumnNotFound, name, "column \"{s}\" does not exist", .{name});
}

fn storeRenamedColumn(
    db: *Database,
    table: *const TableInfo,
    old_name: []const u8,
    new_name: []const u8,
) !void {
    try db.catalog.replaceTable(table);
    try db.catalog.moveColumnEntries(table.name, old_name, table.name, new_name);
    for (table.columns) |*column| try db.catalog.storeColumnEntries(table.name, column);
}

/// SET SCHEMA. The indexes and the sequences of the columns go with the table.
fn moveTable(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    new_name: []const u8,
) EngineError!void {
    try temporary.checkMove(db, table.name, new_name);
    if (std.mem.eql(u8, table.name, new_name)) return;
    const gpa = arena.allocator();
    if (try constraint_mod.isRelation(db, new_name)) return schema.isTaken(db, new_name);
    const indexes = try std.mem.concat(gpa, IndexInfo, &table.indexLists());
    for (indexes) |*index| {
        const own = schema.ownName(index.index_name);
        const name = try schema.beside(gpa, new_name, own);
        if (try constraint_mod.isRelation(db, name)) return schema.isTaken(db, name);
        index.index_name = name;
    }
    // Two of them can be columns with old counters, which get a name first.
    for (table.columns) |*column| {
        if (column.flags.autoincrement) _ = try sequence.nameOf(db, gpa, table, column);
    }
    try renameTable(db, arena, table, new_name);
    var moved = try db.openTable(new_name);
    defer moved.deinit(db.allocator);
    const old_indexes = try std.mem.concat(gpa, IndexInfo, &table.indexLists());
    for (old_indexes, indexes) |*old, *new| {
        db.catalog.moveComment(old.index_name, new.index_name) catch |err|
            return Database.catalogError(err);
        try partition_define.renameIndex(db, gpa, new_name, old.index_name, new.index_name);
    }
    var altered = moved;
    altered.indexes = indexes[0..table.indexes.len];
    altered.idle_indexes = indexes[table.indexes.len..];
    db.catalog.replaceTable(&altered) catch |err| return Database.catalogError(err);
    try sequence.moveOf(db, gpa, new_name);
}

fn renameTable(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    new_name: []const u8,
) EngineError!void {
    const gpa = arena.allocator();
    if (try constraint_mod.isRelation(db, new_name)) return db.tableExists(new_name);
    try enum_type.checkTableName(db, new_name);
    const functions: routine.Renaming = try .of(db, arena, table.name, new_name);
    const texts: view_text.Renaming = try .ofTable(db, arena, table.name, new_name);
    const rules: rule_text.Renaming = try .of(db, arena, &texts.change);
    try enum_type.renameInTexts(db, arena, table.name, new_name, .without_views);
    db.catalog.renameTable(table.name, new_name) catch |err| return Database.catalogError(err);
    try sequence.renameOwner(
        db,
        gpa,
        .{ .table = table.name, .column = "" },
        .{ .table = new_name, .column = "" },
    );
    try foreign_key.renameTable(db, gpa, table, new_name);
    try functions.finish(new_name);
    try texts.finish();
    try rules.finish();
}

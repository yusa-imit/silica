//! CREATE VIEW and ALTER VIEW. `view_text.zig` has what the catalog keeps of a view.

const std = @import("std");
const assert = std.debug.assert;

const alter_table = @import("alter_table.zig");
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const ColumnInfo = @import("catalog.zig").ColumnInfo;
const constraint_mod = @import("constraint.zig");
const Database = @import("engine.zig").Database;
const default_privilege = @import("default_privilege.zig");
const dump = @import("dump.zig");
const EngineError = @import("engine.zig").EngineError;
const enum_type = @import("enum_type.zig");
const instead_of = @import("instead_of.zig");
const materialized_view = @import("materialized_view.zig");
const notice = @import("notice.zig");
const relation = @import("relation.zig");
const rewrite = @import("rewrite.zig");
const routine = @import("routine.zig");
const rule_text = @import("rule_text.zig");
const schema = @import("schema.zig");
const sequence = @import("sequence.zig");
const stored_time = @import("stored_time.zig");
const system_catalog = @import("system_catalog.zig");
const table_rules = @import("table_rules.zig");
const temporary = @import("temporary.zig");
const typing = @import("typing.zig");
const view_text = @import("view_text.zig");

/// `text` is the whole statement.
pub fn create(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateViewStmt,
    text: []const u8,
) EngineError!void {
    const name = stmt.name;
    const query: ast.Stmt = .{ .select = stmt.select };
    try db.checkStatement(query);
    const columns = try columnsOf(db, arena, query, stmt.column_names);

    const is_taken = system_catalog.has(name) or try sequence.exists(db, name);
    if (is_taken) return db.tableExists(name);
    const is_composite = try relation.kindOf(db, name) == .@"composite type";
    if (is_composite and stmt.or_replace) return relation.checkNamed(db, name, .view);
    try enum_type.checkTableName(db, name);
    if (stmt.becomes_temporary) {
        const told = "view \"{s}\" will be a temporary view";
        try notice.tell(db, told, .{schema.ownName(name)});
    }
    if (stmt.or_replace) if (try relation.kindOf(db, name) != null) {
        try relation.checkNamed(db, name, .view);
        try checkColumns(db, arena, name, columns);
    };

    const is_new = try relation.kindOf(db, name) == null;
    const own_query = view_text.queryOf(text, stmt.options);
    const settled = try stored_time.settledView(db, arena, own_query);
    db.catalog.createView(
        name,
        try view_text.settled(db, arena, settled),
        stmt.or_replace,
        stmt.if_not_exists,
        stmt.column_names,
        stmt.options,
    ) catch |err| return switch (err) {
        error.ViewAlreadyExists, error.TableAlreadyExists => db.tableExists(name),
        else => Database.catalogError(err),
    };
    if (is_new) return default_privilege.apply(db, &.{ .kind = .table, .name = name });
    // Functions and other views can name the type of its rows, and its own query can call them.
    db.catalog.has_typed_itself = false;
    const row = db.catalog.findRowType(name) catch |err| return Database.catalogError(err);
    // Views that only read each other in a circle are for the statement that reads them.
    if (row != null or !db.catalog.has_typed_itself) return;
    const text_of_cycle = "the query of view \"{s}\" needs the type of the view's own rows";
    return db.refuse("0A000", "", text_of_cycle, .{schema.ownName(name)});
}

/// The columns of a view. The first ones get `names`.
fn columnsOf(
    db: *Database,
    arena: *ast.AstArena,
    query: ast.Stmt,
    names: []const []const u8,
) EngineError![]const typing.Column {
    const own = typing.columnsOfQuery(arena, db.typeSource(), &query.select) catch |err|
        return db.typingError(err);
    const columns = try arena.allocator().dupe(typing.Column, own);
    if (names.len > columns.len) {
        const text = "CREATE VIEW specifies more column names than columns";
        return db.refuse("42601", "", text, .{});
    }
    for (columns, 0..) |*column, i| {
        if (i < names.len) column.name = names[i];
        for (columns[0..i]) |*other| {
            if (!std.ascii.eqlIgnoreCase(other.name, column.name)) continue;
            const text = "column \"{s}\" specified more than once";
            return db.refuse("42701", column.name, text, .{column.name});
        }
        // It becomes a text in PostgreSQL.
        if (column.type.column_type == .untyped) column.type = .{ .column_type = .text };
    }
    return columns;
}

/// CREATE OR REPLACE can only add columns, as others can use the ones that are there.
fn checkColumns(
    db: *Database,
    arena: *ast.AstArena,
    name: []const u8,
    columns: []const typing.Column,
) EngineError!void {
    const gpa = arena.allocator();
    const old_columns = typing.columnsOfView(arena, db.typeSource(), name) catch |err|
        return if (err == error.OutOfMemory) EngineError.OutOfMemory; // It is broken.
    if (columns.len < old_columns.len) {
        return db.refuse("42P16", name, "cannot drop columns from view", .{});
    }
    for (old_columns, columns[0..old_columns.len]) |*old, *new| {
        if (!std.mem.eql(u8, old.name, new.name)) {
            const text = "cannot change name of view column \"{s}\" to \"{s}\"";
            const err = db.refuse("42P16", new.name, text, .{ old.name, new.name });
            db.detail.suggest("Use ALTER VIEW ... RENAME COLUMN ... to change name of view " ++
                "column instead.", .{});
            return err;
        }
        const is_typed = old.type.column_type != .untyped;
        const old_type: cast.Target = if (is_typed) old.type else .{ .column_type = .text };
        const from = try dump.typeText(gpa, old_type);
        const to = try dump.typeText(gpa, new.type);
        if (std.mem.eql(u8, from, to)) continue;
        const text = "cannot change data type of view column \"{s}\" from {s} to {s}";
        return db.refuse("42P16", new.name, text, .{ old.name, from, to });
    }
}

/// ALTER VIEW, or an ALTER TABLE that names a view.
pub fn alter(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.AlterTableStmt,
) EngineError!void {
    for (stmt.actions) |*action| {
        try materialized_view.checkAction(db, stmt.table_name, .view, action);
        switch (action.*) {
            .rename_to, .set_schema => |name| {
                if (action.* == .set_schema) {
                    try temporary.checkMove(db, stmt.table_name, name);
                    if (std.mem.eql(u8, stmt.table_name, name)) continue;
                    if (try constraint_mod.isRelation(db, name)) return schema.isTaken(db, name);
                }
                try rename(db, arena, stmt.table_name, name);
            },
            .rename_column => |*names| try renameColumn(db, arena, stmt.table_name, names),
            .set_view_options => |*change| try setOptions(db, stmt.table_name, change),
            .alter_column => |*change| switch (change.action) {
                .set_default => |*default| {
                    try setDefault(db, arena, stmt.table_name, change.col_name, default);
                },
                .drop_default => {
                    try setDefault(db, arena, stmt.table_name, change.col_name, null);
                },
                else => {},
            },
            else => {},
        }
    }
}

/// What an INSERT through the view gives a column that it does not name. Without one, the column
/// has the default of what the view reads.
fn setDefault(
    db: *Database,
    arena: *ast.AstArena,
    view: []const u8,
    name: []const u8,
    default: ?*const ast.SqlExpr,
) EngineError!void {
    const column = for (try instead_of.typesOf(db, arena, view)) |*column| {
        if (std.ascii.eqlIgnoreCase(column.name, name)) break column;
    } else return db.noColumn(view, name);
    const sql = if (default) |given| sql: {
        const own: ColumnInfo = .{
            .name = column.name,
            .column_type = column.type.column_type,
            .flags = .{},
            .modifier = column.type.modifier,
        };
        _ = try table_rules.typedDefault(db, arena, &own, given.expr);
        // As in PostgreSQL, NULL is no default.
        if (rewrite.bare(given.expr).* == .null_literal) break :sql "";
        break :sql try stored_time.settledExpr(db, arena, &.{}, given.sql, column.type);
    } else "";
    db.catalog.setViewDefault(view, column.name, sql) catch |err|
        return Database.catalogError(err);
}

fn setOptions(db: *Database, name: []const u8, change: *const ast.ViewChange) EngineError!void {
    const view = db.catalog.getView(name) catch |err| return Database.catalogError(err);
    defer view.deinit();
    var options = view.options;
    change.applyTo(&options);
    db.catalog.createView(name, view.sql, true, false, view.column_names, options) catch |err|
        return Database.catalogError(err);
}

fn rename(
    db: *Database,
    arena: *ast.AstArena,
    old_name: []const u8,
    new_name: []const u8,
) EngineError!void {
    if (try constraint_mod.isRelation(db, new_name)) return db.tableExists(new_name);
    try enum_type.checkTableName(db, new_name);
    const functions: routine.Renaming = try .of(db, arena, old_name, new_name);
    const texts: view_text.Renaming = try .ofTable(db, arena, old_name, new_name);
    const rules: rule_text.Renaming = try .of(db, arena, &texts.change);
    try enum_type.renameInTexts(db, arena, old_name, new_name, .without_views);
    db.catalog.renameView(old_name, new_name) catch |err| return Database.catalogError(err);
    try functions.finish(new_name);
    try texts.finish();
    try rules.finish();
}

fn renameColumn(
    db: *Database,
    arena: *ast.AstArena,
    view: []const u8,
    names: *const ast.NewName,
) EngineError!void {
    const gpa = arena.allocator();
    const columns = typing.columnsOfView(arena, db.typeSource(), view) catch |err|
        return db.typingError(err);
    const own_names = try gpa.alloc([]const u8, columns.len);
    var renamed: ?usize = null;
    for (own_names, columns, 0..) |*name, *column, i| {
        name.* = column.name;
        if (std.ascii.eqlIgnoreCase(column.name, names.old_name)) renamed = i;
    }
    const place = renamed orelse return alter_table.noColumnToRename(db, names.old_name);
    for (own_names, 0..) |name, i| {
        const is_taken = i != place and std.ascii.eqlIgnoreCase(name, names.new_name);
        if (is_taken) return db.columnExists(view, names.new_name);
    }
    const old_name = own_names[place];
    const texts: view_text.Renaming =
        try .ofColumn(db, arena, view, old_name, names.new_name, own_names);
    const rules: rule_text.Renaming = try .of(db, arena, &texts.change);
    const renamed_names = try gpa.dupe([]const u8, own_names);
    renamed_names[place] = names.new_name;
    db.catalog.renameViewColumns(view, renamed_names) catch |err|
        return Database.catalogError(err);
    db.catalog.moveColumnEntries(view, old_name, view, names.new_name) catch |err|
        return Database.catalogError(err);
    try texts.finish();
    try rules.finish();
}

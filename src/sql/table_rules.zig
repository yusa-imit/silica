//! What a new table or column has to fulfil before the catalog keeps it. A constraint that cannot
//! be asked of a row would otherwise fail for every row, or say nothing.

const std = @import("std");

const Analyzer = @import("analyzer.zig").Analyzer;
const ast = @import("ast.zig");
const Expr = ast.Expr;
const catalog = @import("catalog.zig");
const constraint_mod = @import("constraint.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const planner = @import("planner.zig");
const rewrite = @import("rewrite.zig");
const typing = @import("typing.zig");

pub fn checkTable(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateTableStmt,
) EngineError!void {
    const columns = try arena.allocator().alloc(catalog.ColumnInfo, stmt.columns.len);
    var primary_key_count: usize = 0;
    for (columns, stmt.columns) |*column, *definition| {
        column.* = .fromAst(definition);
        for (definition.constraints) |constraint| {
            primary_key_count += @intFromBool(constraint.rule == .primary_key);
        }
    }
    const table: catalog.TableInfo = .{
        .name = stmt.name,
        .columns = columns,
        .constraints = &.{},
        .data_root_page_id = 0,
    };
    for (stmt.columns) |*definition| try checkColumn(db, arena, &table, definition);
    for (stmt.table_constraints) |constraint| switch (constraint.rule) {
        .primary_key => |key| {
            primary_key_count += 1;
            try checkKey(db, &table, key.columns);
        },
        .unique => |key| try checkKey(db, &table, key.columns),
        .check => |check| try checkCondition(db, arena, &table, check.sql),
        .foreign_key => {}, // See `foreign_key.zig`.
    };
    if (primary_key_count > 1) return hasPrimaryKey(db, stmt.name);
    try checkNames(db, arena.allocator(), &table, stmt);
}

/// The names that a statement gives to constraints. Nothing else can have them.
fn checkNames(
    db: *Database,
    gpa: std.mem.Allocator,
    table: *const catalog.TableInfo,
    stmt: *const ast.CreateTableStmt,
) EngineError!void {
    var names: std.ArrayList([]const u8) = .empty;
    for (stmt.columns) |*definition| {
        for (definition.constraints) |constraint| {
            const name = constraint.name orelse continue;
            const is_key = switch (constraint.rule) {
                .primary_key, .unique => true,
                .check, .foreign_key => false,
                .not_null, .default => continue,
            };
            try constraint_mod.checkName(db, table, name, is_key);
            try names.append(gpa, name);
        }
    }
    for (stmt.table_constraints) |constraint| {
        const name = constraint.name orelse continue;
        const is_key = constraint.rule == .primary_key or constraint.rule == .unique;
        try constraint_mod.checkName(db, table, name, is_key);
        try names.append(gpa, name);
    }
    for (names.items, 0..) |name, i| for (names.items[0..i]) |other| {
        if (std.mem.eql(u8, name, other)) return constraint_mod.exists(db, table.name, name);
    };
}

pub fn hasPrimaryKey(db: *Database, table: []const u8) EngineError {
    const text = "multiple primary keys for table \"{s}\" are not allowed";
    return db.refuse("42P16", table, text, .{table});
}

pub fn checkKey(
    db: *Database,
    table: *const catalog.TableInfo,
    names: []const []const u8,
) EngineError!void {
    try db.checkIndexWidth(names.len);
    for (names, 0..) |name, i| {
        if (table.columnIndex(name) == null) {
            const text = "column \"{s}\" named in key does not exist";
            return db.fail(EngineError.ColumnNotFound, name, text, .{name});
        }
        for (names[0..i]) |other| {
            if (!std.ascii.eqlIgnoreCase(name, other)) continue;
            return db.refuse("42701", name, "column \"{s}\" appears twice in a key", .{name});
        }
    }
}

/// `table` has the column already.
pub fn checkColumn(
    db: *Database,
    arena: *ast.AstArena,
    table: *const catalog.TableInfo,
    definition: *const ast.ColumnDef,
) EngineError!void {
    for (definition.constraints) |constraint| {
        if (constraint.rule != .check) continue;
        try checkCondition(db, arena, table, constraint.rule.check.sql);
    }
    if (definition.generated_expr_sql) |sql| {
        const expr = try rowExpr(db, arena, table, sql);
        // It is not computed yet, or no longer right, when this one is.
        const others: GeneratedColumns = .{ .table = table };
        if (!rewrite.any(others, *const Expr, expr)) return;
        const text = "column \"{s}\" reads a generated column, and is one itself";
        return db.refuse("42P17", definition.name, text, .{definition.name});
    }
}

pub fn checkCondition(
    db: *Database,
    arena: *ast.AstArena,
    table: *const catalog.TableInfo,
    sql: []const u8,
) EngineError!void {
    const expr = try rowExpr(db, arena, table, sql);
    const schema = db.schemaProvider();
    const column_type = typing.typeIn(arena, &db.catalog, schema, expr, table) catch |err|
        return db.typingError(err);
    // Only its value tells the type of `NULL`, and of some functions.
    if (column_type == .boolean or column_type == .untyped) return;
    const text = "a CHECK must be type boolean, not type {t}";
    return db.fail(EngineError.TypeMismatch, "", text, .{column_type});
}

/// An expression that needs nothing but one row of the table.
fn rowExpr(
    db: *Database,
    arena: *ast.AstArena,
    table: *const catalog.TableInfo,
    sql: []const u8,
) EngineError!*const Expr {
    const expr = try db.storedExpr(arena, table, &.{}, sql);
    if (rewrite.any(OtherRows{}, *const Expr, expr)) {
        const text = "a CHECK or a generated column reads one row, so it has no subquery and no " ++
            "aggregate function";
        return db.refuse("0A000", "", text, .{});
    }
    var analyzer: Analyzer = .init(db.allocator, db.schemaProvider());
    defer analyzer.deinit();
    analyzer.analyzeRowExpr(table, expr);
    try db.checkAnalysis(&analyzer);
    return expr;
}

/// Finds what reads more than one row.
const OtherRows = struct {
    pub const enters_queries = true;

    pub fn holds(_: OtherRows, expr: *const Expr) ?bool {
        return switch (expr.*) {
            .subquery, .array_subquery, .exists, .window_function, .ordered_set_agg => true,
            .function_call => |call| if (planner.aggFuncFromName(call.name) != null) true else null,
            else => null,
        };
    }
};

const GeneratedColumns = struct {
    table: *const catalog.TableInfo,

    pub const enters_queries = true;

    pub fn holds(self: GeneratedColumns, expr: *const Expr) ?bool {
        if (expr.* != .column_ref) return null;
        const place = self.table.columnIndex(expr.column_ref.name) orelse return null;
        return self.table.columns[place].flags.is_generated;
    }
};

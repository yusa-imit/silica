//! What a new table or column has to fulfil before the catalog keeps it. A constraint that cannot
//! be asked of a row would otherwise fail for every row, or say nothing.

const std = @import("std");

const Analyzer = @import("analyzer.zig").Analyzer;
const ast = @import("ast.zig");
const Expr = ast.Expr;
const catalog = @import("catalog.zig");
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
        primary_key_count += @intFromBool(column.flags.primary_key);
    }
    const table: catalog.TableInfo = .{
        .name = stmt.name,
        .columns = columns,
        .table_constraints = &.{},
        .data_root_page_id = 0,
    };
    for (stmt.columns) |*definition| try checkColumn(db, arena, &table, definition);
    for (stmt.table_constraints) |constraint| switch (constraint) {
        .primary_key => |key| {
            primary_key_count += 1;
            try checkKey(db, key.columns);
        },
        .unique => |key| try checkKey(db, key.columns),
        .check => |check| try checkCondition(db, arena, &table, check.sql),
        .foreign_key => {}, // See `foreign_key.zig`.
    };
    if (primary_key_count > 1) {
        const text = "\"{s}\" has more than one PRIMARY KEY";
        return db.refuse("42P16", stmt.name, text, .{stmt.name});
    }
}

fn checkKey(db: *Database, names: []const []const u8) EngineError!void {
    try db.checkIndexWidth(names.len);
    for (names, 0..) |name, i| for (names[0..i]) |other| {
        if (!std.ascii.eqlIgnoreCase(name, other)) continue;
        return db.refuse("42701", name, "column \"{s}\" appears twice in a key", .{name});
    };
}

/// `table` has the column already.
pub fn checkColumn(
    db: *Database,
    arena: *ast.AstArena,
    table: *const catalog.TableInfo,
    definition: *const ast.ColumnDef,
) EngineError!void {
    for (definition.constraints) |constraint| {
        if (constraint != .check) continue;
        try checkCondition(db, arena, table, constraint.check.sql);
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

fn checkCondition(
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

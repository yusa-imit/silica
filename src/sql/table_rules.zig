//! What a new table or column has to fulfil before the catalog keeps it. A constraint that cannot
//! be asked of a row would otherwise fail for every row, or say nothing.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Analyzer = @import("analyzer.zig").Analyzer;
const ast = @import("ast.zig");
const Expr = ast.Expr;
const Place = @import("call_place.zig").Place;
const cast = @import("cast.zig");
const cast_failure = @import("cast_failure.zig");
const catalog = @import("catalog.zig");
const ColumnInfo = catalog.ColumnInfo;
const TableInfo = catalog.TableInfo;
const constraint_mod = @import("constraint.zig");
const domain_type = @import("domain_type.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const rewrite = @import("rewrite.zig");
const schema = @import("schema.zig");
const select_plan = @import("select_plan.zig");
const stability = @import("stability.zig");
const stored_time = @import("stored_time.zig");
const typing = @import("typing.zig");

pub fn checkTable(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateTableStmt,
) EngineError!void {
    const columns = try arena.allocator().alloc(ColumnInfo, stmt.columns.len);
    var primary_key_count: usize = 0;
    for (columns, stmt.columns) |*column, *definition| {
        column.* = .fromAst(definition);
        for (definition.constraints) |constraint| {
            primary_key_count += @intFromBool(constraint.rule == .primary_key);
        }
    }
    const table: TableInfo = .{
        .name = stmt.name,
        .columns = columns,
        .constraints = &.{},
        .data_root_page_id = 0,
    };
    for (stmt.columns) |*definition| try checkColumn(db, arena, &table, definition);
    for (stmt.table_constraints) |constraint| switch (constraint.rule) {
        .primary_key => |key| {
            primary_key_count += 1;
            try checkKey(db, &table, &key);
        },
        .unique => |key| try checkKey(db, &table, &key),
        .check => |check| try checkCondition(db, arena, &table, check.sql),
        .foreign_key => {}, // See `foreign_key.zig`.
        .exclusion => {}, // See `exclusion.zig`.
    };
    if (primary_key_count > 1) return hasPrimaryKey(db, stmt.name);
    try checkNames(db, arena.allocator(), &table, stmt);
}

/// The names that a statement gives to constraints. Nothing else can have them.
fn checkNames(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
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
        const is_key = switch (constraint.rule) {
            .primary_key, .unique, .exclusion => true,
            .check, .foreign_key => false,
        };
        try constraint_mod.checkName(db, table, name, is_key);
        try names.append(gpa, name);
    }
    for (names.items, 0..) |name, i| for (names.items[0..i]) |other| {
        if (std.mem.eql(u8, name, other)) return constraint_mod.exists(db, table.name, name);
    };
}

pub fn hasPrimaryKey(db: *Database, table: []const u8) EngineError {
    const text = "multiple primary keys for table \"{s}\" are not allowed";
    return db.refuse("42P16", table, text, .{schema.ownName(table)});
}

pub fn checkKey(
    db: *Database,
    table: *const TableInfo,
    key: *const ast.Key,
) EngineError!void {
    const included = key.index.included_columns;
    try db.checkIndexWidth(key.columns.len + included.len);
    try checkKeyColumns(db, table, key.columns);
    for (key.columns, 0..) |name, i| for (key.columns[0..i]) |other| {
        if (!std.ascii.eqlIgnoreCase(name, other)) continue;
        return db.refuse("42701", name, "column \"{s}\" appears twice in a key", .{name});
    };
    try checkKeyColumns(db, table, included);
}

pub fn checkKeyColumns(
    db: *Database,
    table: *const TableInfo,
    names: []const []const u8,
) EngineError!void {
    for (names) |name| {
        if (table.columnIndex(name) != null) continue;
        const text = "column \"{s}\" named in key does not exist";
        return db.fail(EngineError.ColumnNotFound, name, text, .{name});
    }
}

/// `table` has the column already.
pub fn checkColumn(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    definition: *const ast.ColumnDef,
) EngineError!void {
    for (definition.constraints) |constraint| {
        if (constraint.rule != .check) continue;
        try checkCondition(db, arena, table, constraint.rule.check.sql);
    }
    if (definition.generated_expr_sql) |sql| {
        const expr = try rowExpr(db, arena, table, sql, .generated);
        // It is not computed yet, or no longer right, when this one is.
        const others: GeneratedColumns = .{ .table = table };
        if (rewrite.any(others, *const Expr, expr)) {
            const text = "column \"{s}\" reads a generated column, and is one itself";
            return db.refuse("42P17", definition.name, text, .{definition.name});
        }
        const column: ColumnInfo = .fromAst(definition);
        try checkUnchanging(db, arena, table, .{ .expr = expr, .sql = sql }, .ofColumn(&column));
    }
}

/// Refuse an expression that would have another value if the row was read again, because nothing
/// tells the column.
fn checkUnchanging(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    code: ast.SqlExpr,
    target: cast.Target,
) EngineError!void {
    const text = "generation expression is not immutable";
    if (try stability.changing(db, code.expr, .always)) |name| {
        const err = db.refuse("42P17", name, text, .{});
        db.detail.explain("{s}() is not.", .{name});
        return err;
    }
    if (try stored_time.changesWithSession(db, arena, table, code.sql, target)) {
        const err = db.refuse("42P17", "", text, .{});
        db.detail.explain(stored_time.why_changing, .{});
        db.detail.suggest(stored_time.how_to_fix, .{});
        return err;
    }
}

/// The DEFAULT of a column definition or its domain, or null if there is none. It has to give a
/// value of the type of the column.
pub fn checkedDefault(
    db: *Database,
    arena: *ast.AstArena,
    definition: *const ast.ColumnDef,
) EngineError!?*const ast.Expr {
    const column: ColumnInfo = .fromAst(definition);
    for (definition.constraints) |constraint| {
        if (constraint.rule != .default) continue;
        return try typedDefault(db, arena, &column, constraint.rule.default.expr);
    }
    const domain_sql = domain_type.defaultOf(&column);
    if (domain_sql.len > 0) {
        return try typedDefault(db, arena, &column, try db.parseStoredExpr(arena, domain_sql));
    }
    return null;
}

/// The expression of a DEFAULT once its types are known.
pub fn typedDefault(
    db: *Database,
    arena: *ast.AstArena,
    column: *const ColumnInfo,
    default: *const ast.Expr,
) EngineError!*const ast.Expr {
    const gpa = arena.allocator();
    if (column.flags.is_generated) {
        const text = "column \"{s}\" is a generated column, which takes no DEFAULT";
        return db.refuse("42601", column.name, text, .{column.name});
    }
    try checkReadsNothing(db, default);
    const no_table: TableInfo = .{ .name = "", .columns = &.{}, .constraints = &.{} };
    try analyze(db, &no_table, default, .default);
    const target: cast.Target = .ofColumn(column);
    const expr = typing.shareTypesFor(arena, db.typeSource(), default, &.{}, target) catch |err|
        return db.typingError(err);
    // A user's function can do anything, such as add rows. It must not run before there is a row.
    if (rewrite.any(OwnCall{ .db = db }, *const ast.Expr, expr)) {
        try checkDefaultType(db, arena, column, expr);
        return expr;
    }
    db.sequences.is_trial = true;
    defer db.sequences.is_trial = false;
    const value = db.columnValueOf(gpa, column, expr, &Database.no_columns) catch |err| {
        if (err == error.TypeMismatch) try checkDefaultType(db, arena, column, expr);
        if (err != error.ExecutionError) return err;
        const text = "the DEFAULT of column \"{s}\" has no value without a row";
        return db.refuse("0A000", column.name, text, .{column.name});
    };
    value.free(gpa);
    return expr;
}

/// Refuses a DEFAULT whose type has no conversion to that of the column.
fn checkDefaultType(
    db: *Database,
    arena: *ast.AstArena,
    column: *const ColumnInfo,
    expr: *const ast.Expr,
) EngineError!void {
    const no_table: TableInfo = .{ .name = "", .columns = &.{}, .constraints = &.{} };
    const own_type = typing.typeIn(arena, db.typeSource(), expr, &no_table) catch |err|
        return db.typingError(err);
    if (cast.isAssignable(own_type, .ofColumn(column))) return;
    const text = "column \"{s}\" is of type {f} but default expression is of type {f}";
    const wanted: cast_failure.TypeName = .{ .target = .ofColumn(column) };
    const own: cast_failure.TypeName = .{ .target = own_type };
    return db.fail(error.TypeMismatch, "", text, .{ column.name, wanted, own });
}

/// There is no row yet that the expression of a DEFAULT could read.
fn checkReadsNothing(db: *Database, expr: *const ast.Expr) EngineError!void {
    const text = "cannot use {s} in DEFAULT expression";
    if (rewrite.any(ReadsRow{ .of_query = true }, *const ast.Expr, expr)) {
        return db.refuse("0A000", "", text, .{"subquery"});
    }
    if (rewrite.any(ReadsRow{ .of_query = false }, *const ast.Expr, expr)) {
        return db.refuse("0A000", "", text, .{"column reference"});
    }
}

/// A value in the bound of a partition, once its types are known.
pub fn boundExpr(
    db: *Database,
    arena: *ast.AstArena,
    expr: *const ast.Expr,
) EngineError!TypedExpr {
    if (rewrite.any(ReadsRow{ .of_query = false }, *const ast.Expr, expr)) {
        const text = "cannot use column reference in partition bound expression";
        return db.refuse("0A000", "", text, .{});
    }
    if (rewrite.any(ReadsRow{ .of_query = true }, *const ast.Expr, expr)) {
        return db.refuse("0A000", "", "cannot use subquery in partition bound", .{});
    }
    const no_table: TableInfo = .{ .name = "", .columns = &.{}, .constraints = &.{} };
    try analyze(db, &no_table, expr, .partition_bound);
    const typed = typing.shareTypesIn(arena, db.typeSource(), expr, &.{}) catch |err|
        return db.typingError(err);
    const found = typing.typeIn(arena, db.typeSource(), typed, &no_table) catch |err|
        return db.typingError(err);
    return .{ .expr = typed, .type = found };
}

const ReadsRow = struct {
    /// Looks for a query, or for a column.
    of_query: bool,

    pub const enters_queries = true;

    pub fn holds(self: ReadsRow, expr: *const ast.Expr) ?bool {
        if (expr.* != .column_ref or self.of_query) return null;
        return if (select_plan.isStar(expr)) null else true; // The one of `count(*)`.
    }

    pub fn holdsForQuery(self: ReadsRow, _: *const ast.SelectStmt) bool {
        return self.of_query;
    }
};

/// A call of a function that a user has made.
const OwnCall = struct {
    db: *Database,

    pub const enters_queries = true;

    pub fn holds(self: OwnCall, expr: *const ast.Expr) ?bool {
        if (expr.* != .function_call) return null;
        // The expression has its types already, so the catalog can be read.
        const is_own = self.db.catalog.functionExists(expr.function_call.name) catch true;
        return if (is_own) true else null;
    }
};

pub fn checksOf(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    constraints: []const catalog.Constraint,
) EngineError![]const Database.Check {
    var checks: std.ArrayList(Database.Check) = .empty;
    for (constraints) |constraint| {
        if (constraint.rule != .check) continue;
        const expr = try db.storedExpr(arena, table, &.{}, constraint.rule.check);
        try checks.append(arena.allocator(), .{ .expr = expr, .name = constraint.name });
    }
    return checks.items;
}

pub fn checkCondition(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    sql: []const u8,
) EngineError!void {
    return checkRowCondition(db, arena, table, sql, .check);
}

pub fn checkRowCondition(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    sql: []const u8,
    place: Place,
) EngineError!void {
    const expr = try rowExpr(db, arena, table, sql, place);
    const found = typing.typeIn(arena, db.typeSource(), expr, table) catch |err|
        return db.typingError(err);
    const column_type = found.column_type;
    // Only its value tells the type of `NULL`, and of some functions.
    if (column_type == .boolean or column_type == .untyped) return;
    const text = "argument of {s} must be type boolean, not type {f}";
    const name: cast_failure.TypeName = .{ .target = found };
    const word = if (place == .check) "CHECK" else "WHERE";
    return db.fail(EngineError.TypeMismatch, "", text, .{ word, name });
}

pub const TypedExpr = struct { expr: *const Expr, type: cast.Target };

/// What ALTER COLUMN ... TYPE ... USING or an index makes from a row.
pub fn usingExpr(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    sql: []const u8,
    place: Place,
) EngineError!TypedExpr {
    const expr = try rowExpr(db, arena, table, sql, place);
    const found = typing.typeIn(arena, db.typeSource(), expr, table) catch |err|
        return db.typingError(err);
    return .{ .expr = expr, .type = found };
}

/// An expression that needs nothing but one row of the table.
fn rowExpr(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    sql: []const u8,
    place: Place,
) EngineError!*const Expr {
    const expr = try db.parseStoredExpr(arena, sql);
    if (rewrite.any(Queries{}, *const Expr, expr)) {
        return db.refuse("0A000", "", "cannot use subquery in {s}", .{place.nameOfOne()});
    }
    try analyze(db, table, expr, place);
    return db.typedRowExpr(arena, table, &.{}, expr);
}

fn analyze(
    db: *Database,
    table: *const TableInfo,
    expr: *const Expr,
    place: Place,
) EngineError!void {
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit(); // It has the tables that the analyzer looks up.
    var analyzer: Analyzer = .init(arena.allocator(), db.schemaProvider());
    defer analyzer.deinit();
    analyzer.analyzeRowExpr(table, expr, place);
    try db.checkAnalysis(&analyzer, .{ .row = .{ .expr = expr, .table = table } });
}

const Queries = struct {
    pub const enters_queries = true;

    pub fn holds(_: Queries, _: *const Expr) ?bool {
        return null;
    }

    pub fn holdsForQuery(_: Queries, _: *const ast.SelectStmt) bool {
        return true;
    }
};

const GeneratedColumns = struct {
    table: *const TableInfo,

    pub const enters_queries = true;

    pub fn holds(self: GeneratedColumns, expr: *const Expr) ?bool {
        if (expr.* != .column_ref) return null;
        const place = self.table.columnIndex(expr.column_ref.name) orelse return null;
        return self.table.columns[place].flags.is_generated;
    }
};

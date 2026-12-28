//! Runs the functions of a database whose language is SQL.
//!
//! The body is a query, or one expression, which stands for `SELECT expression`. It runs like a
//! subquery with the arguments as the row around it: a name that is no column of its tables is a
//! parameter. The first row gives the result, and no row gives NULL.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Catalog = @import("catalog.zig").Catalog;
const executor_mod = @import("executor.zig");
const EvalError = executor_mod.EvalError;
const Row = executor_mod.Row;
const Value = executor_mod.Value;
const Parser = @import("parser.zig").Parser;
const rewrite = @import("rewrite.zig");
const select_plan = @import("select_plan.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;

/// A function that calls itself without an end has to stop before the stack is full.
const depth_max = 64;

/// The result of a function. `row` is the one that the arguments read. The caller owns the result.
pub fn call(
    io: Io,
    gpa: Allocator,
    catalog: *Catalog,
    function: *const Catalog.FunctionInfo,
    arguments: []const *const ast.Expr,
    row: *const Row,
) EvalError!Value {
    if (!isSql(function.language)) return error.UnsupportedExpression;
    const result: cast.Target = switch (function.return_type) {
        .scalar => |data_type| .fromAst(data_type, .{}),
        .table, .setof => return error.UnsupportedExpression,
    };
    if (arguments.len != function.parameters.len) return error.TypeError;

    var arena: ast.AstArena = .init(gpa);
    defer arena.deinit();
    const parameters = try bindArguments(io, arena.allocator(), catalog, function, arguments, row);
    const query = parse(catalog, &arena, function.body, arguments.len) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.ParseFailed, error.UnknownParameter => return error.UnsupportedExpression,
    };

    if (catalog.function_depth == depth_max) return error.UnsupportedExpression;
    catalog.function_depth += 1;
    defer catalog.function_depth -= 1;
    const evaluator: *const executor_mod.SubqueryEvaluator = try .of(catalog);
    const value = try evaluator.evalScalar(gpa, &query, &parameters, .any_number);
    defer value.free(gpa);
    return cast.cast(gpa, value, result, .assignment);
}

/// Refuse a function that cannot run. Tables and columns can still come after it, so the names in
/// the body are looked up by a call.
pub fn check(
    gpa: Allocator,
    catalog: *Catalog,
    function: *const ast.CreateFunctionStmt,
) error{ OutOfMemory, ParseFailed, UnknownParameter, NotOneColumn }!void {
    if (!isSql(function.language) or function.return_type != .scalar) return;
    var arena: ast.AstArena = .init(gpa);
    defer arena.deinit();
    const query = try parse(catalog, &arena, function.body, function.parameters.len);
    if (query.columns.len != 1) return error.NotOneColumn;
}

fn isSql(language: []const u8) bool {
    return std.ascii.eqlIgnoreCase(language, "sql");
}

/// The arguments as a row. Each has the name of its parameter, `f.x`, and its number, `$1`.
fn bindArguments(
    io: Io,
    arena: Allocator,
    catalog: *Catalog,
    function: *const Catalog.FunctionInfo,
    arguments: []const *const ast.Expr,
    row: *const Row,
) EvalError!Row {
    const count = arguments.len;
    const names = try arena.alloc([]const u8, 2 * count);
    const values = try arena.alloc(Value, 2 * count);
    for (arguments, function.parameters, 0..) |argument, parameter, i| {
        const value = try executor_mod.evalExpr(io, arena, argument, row, catalog);
        const target: cast.Target = .fromAst(parameter.data_type, .{});
        const operand: executor_mod.Operand = .{ .value = value, .expr = argument };
        if (!operand.isUntyped() and !isAccepted(value, target.column_type)) {
            return error.TypeError;
        }
        values[i] = try cast.cast(arena, value, target, .assignment);
        values[count + i] = values[i];
        names[i] = try executor_mod.qualifiedName(arena, function.name, parameter.name);
        names[count + i] = try numberName(arena, i);
    }
    return .{ .columns = names, .values = values, .allocator = arena };
}

/// Whether a parameter takes a value without a CAST.
fn isAccepted(value: Value, parameter: cast.ColumnType) bool {
    if (cast.isOfType(value, parameter)) return true;
    return switch (parameter) {
        .real => value == .integer or value == .numeric,
        // 2.5 is a REAL in this database and a NUMERIC in others.
        .numeric => value == .integer or value == .real,
        .timestamp => value == .date or value == .timestamptz,
        .timestamptz => value == .date or value == .timestamp,
        else => false,
    };
}

/// The name of a parameter by its number. No statement can have it.
fn numberName(arena: Allocator, index: usize) Allocator.Error![]const u8 {
    return std.fmt.allocPrint(arena, .{select_plan.slot_mark} ++ "${d}", .{index + 1});
}

/// The query that a body stands for, which can be an expression.
pub fn queryText(arena: Allocator, body: []const u8) Allocator.Error![]const u8 {
    var tokens: Tokenizer = .init(body);
    return switch (tokens.next().type) {
        .kw_select, .kw_with => body,
        else => try std.mem.concat(arena, u8, &.{ "SELECT ", body }),
    };
}

/// The query of a body.
fn parse(
    catalog: *Catalog,
    arena: *ast.AstArena,
    body: []const u8,
    parameter_count: usize,
) error{ OutOfMemory, ParseFailed, UnknownParameter }!ast.SelectStmt {
    const gpa = arena.allocator();
    const text = try queryText(gpa, body);
    var parser = Parser.init(gpa, text, arena) catch return error.ParseFailed;
    catalog.restoreNames(&parser) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.ParseFailed;
    const statement = try parser.parseOnlyStatement() orelse return error.ParseFailed;
    if (statement != .select) return error.ParseFailed;
    var numbers: Numbers = .{ .arena = gpa, .count = parameter_count };
    return rewrite.map(gpa, &numbers, ast.SelectStmt, statement.select);
}

/// Writes the names of parameters in the places of their numbers.
const Numbers = struct {
    arena: Allocator,
    count: usize,

    pub const Error = error{ OutOfMemory, UnknownParameter };
    pub const enters_queries = true;

    pub fn expr(self: *Numbers, from: *const ast.Expr) Error!*const ast.Expr {
        if (from.* != .bind_parameter) return rewrite.children(self.arena, self, from);
        if (from.bind_parameter >= self.count) return error.UnknownParameter;
        const to = try self.arena.create(ast.Expr);
        to.* = .{ .column_ref = .{ .name = try numberName(self.arena, from.bind_parameter) } };
        return to;
    }
};

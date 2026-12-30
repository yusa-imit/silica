//! Calls the functions that a user has made, and runs the simple ones in SQL.
//!
//! The body of these is a query, or one expression, which stands for `SELECT expression`. It runs
//! like a subquery with the arguments as the row around it: a name that is no column of its tables
//! is a parameter. The first row gives the result, and no row gives NULL.
//!
//! `plpgsql.zig` runs the ones in PL/pgSQL, and those in SQL that have several statements, change
//! rows, or have to see what the statement around them has done.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const ast = @import("ast.zig");
const call_failure = @import("call_failure.zig");
const cast = @import("cast.zig");
const cast_failure = @import("cast_failure.zig");
const Catalog = @import("catalog.zig").Catalog;
const executor_mod = @import("executor.zig");
const EvalError = executor_mod.EvalError;
const Row = executor_mod.Row;
const Value = executor_mod.Value;
const overload = @import("overload.zig");
const Parser = @import("parser.zig").Parser;
const reason = @import("reason.zig");
const rewrite = @import("rewrite.zig");
const select_plan = @import("select_plan.zig");
const stored_function = @import("stored_function.zig");
const StoredFunction = stored_function.StoredFunction;
const schema = @import("schema.zig");
const sequence_text = @import("sequence_text.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const TokenType = @import("tokenizer.zig").TokenType;

/// The result of a function. `row` is the one that the arguments read. The caller owns the result.
pub fn call(
    io: Io,
    gpa: Allocator,
    catalog: *Catalog,
    function: *const StoredFunction,
    arguments: []const *const ast.Expr,
    row: *const Row,
) EvalError!Value {
    if (function.aggregate != null) {
        const text = "aggregate functions are not allowed here";
        return reason.give(@as(EvalError, error.UnsupportedExpression), "42803", text, .{});
    }
    if (function.result.kind == .trigger or function.result.is_set) {
        const evaluator: *const executor_mod.SubqueryEvaluator = try .of(catalog);
        return evaluator.call_function_fn(evaluator.ptr, gpa, function, &.{}); // It refuses.
    }
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const values = try readArguments(io, arena.allocator(), catalog, function, arguments, row);
    if (function.is_strict) for (values) |value| if (value == .null_value) return .null_value;
    return callWith(gpa, catalog, function, values);
}

/// The result of a function that gives one value. The caller owns it.
pub fn callWith(
    gpa: Allocator,
    catalog: *Catalog,
    function: *const StoredFunction,
    values: []const Value,
) EvalError!Value {
    if (function.language == .unknown) return error.UnsupportedExpression;
    const evaluator: *const executor_mod.SubqueryEvaluator = try .of(catalog);
    if (function.has_statements) {
        return evaluator.call_function_fn(evaluator.ptr, gpa, function, values);
    }

    var arena: ast.AstArena = .init(gpa);
    defer arena.deinit();
    const count = function.parameters.len;
    const query = parse(catalog, &arena, function.body, count) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        // CREATE FUNCTION did not read the body. The other way to run it says what is wrong.
        error.ParseFailed => {
            return evaluator.call_function_fn(evaluator.ptr, gpa, function, values);
        },
        error.UnknownParameter => return error.UnsupportedExpression,
    };
    if (query.columns.len > 1) {
        return evaluator.call_function_fn(evaluator.ptr, gpa, function, values);
    }
    try catalog.stack_depth.enter();
    defer catalog.stack_depth.leave();
    const parameters = try rowOf(arena.allocator(), function, values);
    const value = try evaluator.evalScalar(gpa, &query, &parameters, .{
        .of_function = function,
    });
    if (function.result.kind == .nothing) {
        value.free(gpa);
        return .null_value;
    }
    defer value.free(gpa);
    return evaluator.convert(gpa, value, function.result.kind.value);
}

/// Whether a body is more than a query that can run like a subquery.
pub fn hasStatements(body: []const u8, volatility: ast.FunctionVolatility) bool {
    var tokens: Tokenizer = .init(body);
    switch (tokens.next().type) {
        .kw_select, .kw_with, .kw_values, .kw_table => {},
        .identifier => return startsWithWord(body),
        else => |first| return isStatement(first),
    }
    if (volatility == .vol) {
        if (sequence_text.mayChangeRows(body) or sequence_text.mayReadRows(body)) return true;
    }
    while (true) switch (tokens.next().type) {
        .semicolon => return tokens.next().type != .eof,
        .eof => return false,
        else => {},
    };
}

/// Whether a body begins with a statement that has no keyword, and is not an expression that begins
/// with a name like that.
fn startsWithWord(body: []const u8) bool {
    var tokens: Tokenizer = .init(body);
    const first = tokens.next();
    const words = [_][]const u8{
        "call", "close", "declare", "fetch", "listen", "move", "notify", "unlisten",
    };
    const is_word = for (words) |word| {
        if (std.ascii.eqlIgnoreCase(body[first.start..][0..first.len], word)) break true;
    } else false;
    return is_word and switch (tokens.next().type) {
        .identifier, .quoted_identifier => true,
        .integer_literal, .kw_all, .kw_from => true, // FETCH 1, CLOSE ALL
        .star => tokens.next().type != .identifier, // UNLISTEN *
        else => false,
    };
}

/// Whether a body that begins with it is no expression.
fn isStatement(first: TokenType) bool {
    return switch (first) {
        .kw_insert, .kw_update, .kw_delete, .kw_merge, .kw_create, .kw_drop, .kw_alter => true,
        .kw_truncate, .kw_set, .kw_grant, .kw_revoke => true,
        .eof => true, // Nothing at all, which is no query.
        else => false,
    };
}

/// Refuse a function that cannot run. Tables and columns can still come after it, so the names in
/// the body are looked up by a call.
pub fn check(
    gpa: Allocator,
    catalog: *Catalog,
    function: *const StoredFunction,
) error{ OutOfMemory, ParseFailed, UnknownParameter }!void {
    assert(function.language == .sql and !function.has_statements);
    var arena: ast.AstArena = .init(gpa);
    defer arena.deinit();
    _ = try parse(catalog, &arena, function.body, function.parameters.len);
}

/// How many columns a statement gives. Null if only its tables say that, or nothing.
pub fn countOf(
    catalog: *Catalog,
    arena: *ast.AstArena,
    text: []const u8,
) Allocator.Error!?usize {
    var parser = Parser.init(arena.allocator(), text, arena) catch return null;
    catalog.useSessionNames(&parser) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
    const statement = parser.parseOnlyStatement() catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
    const columns = switch (statement orelse return null) {
        .select => |query| query.columns,
        .insert => |insert| insert.returning,
        .update => |update| update.returning,
        .delete => |delete| delete.returning,
        else => null,
    } orelse return null;
    for (columns) |*column| if (column.* != .expr) return null;
    return columns.len;
}

/// The values of the parameters. Those that the call does not give have their DEFAULT.
pub fn readArguments(
    io: Io,
    arena: Allocator,
    catalog: *Catalog,
    function: *const StoredFunction,
    arguments: []const *const ast.Expr,
    row: *const Row,
) EvalError![]const Value {
    const has_fitting_count = arguments.len <= function.parameters.len and
        arguments.len >= function.requiredCount();
    // CALL has arguments for OUT too, and leaves them out here.
    if (!has_fitting_count and !function.is_procedure) return error.TypeError;
    const evaluator: *const executor_mod.SubqueryEvaluator = try .of(catalog);
    const values = try arena.alloc(Value, function.parameters.len);
    for (values, function.parameters, 0..) |*to, *parameter, i| {
        if (i >= arguments.len) {
            to.* = try evaluator.parameter_default_fn(evaluator.ptr, arena, parameter);
            continue;
        }
        const value = try executor_mod.evalExpr(io, arena, arguments[i], row, catalog);
        const operand: executor_mod.Operand = .{ .value = value, .expr = arguments[i] };
        if (!operand.isUntyped() and !isAccepted(value, parameter.type.column_type)) {
            return noFunction(io, arena, function, arguments, row, catalog);
        }
        to.* = try evaluator.convert(arena, value, parameter.type);
        if (parameter.type.modifier.domain) |domain| {
            try evaluator.check_domain_fn(evaluator.ptr, arena, domain, to.*);
        }
    }
    return values;
}

/// Says which types the arguments have.
fn noFunction(
    io: Io,
    arena: Allocator,
    function: *const StoredFunction,
    arguments: []const *const ast.Expr,
    row: *const Row,
    catalog: *Catalog,
) EvalError {
    const values = try arena.alloc(Value, arguments.len);
    for (values, arguments) |*value, argument| {
        value.* = try executor_mod.evalExpr(io, arena, argument, row, catalog);
    }
    const err: EvalError = error.TypeError;
    return call_failure.tellOf(err, arena, schema.ownName(function.name), arguments, values);
}

/// The arguments as a row. Each has the name of its parameter, `f.x`, and its number, `$1`.
fn rowOf(
    arena: Allocator,
    function: *const StoredFunction,
    arguments: []const Value,
) Allocator.Error!Row {
    const count = arguments.len;
    const names = try arena.alloc([]const u8, 2 * count);
    const values = try arena.alloc(Value, 2 * count);
    const own_name = schema.ownName(function.name);
    for (arguments, function.parameters, 0..) |value, *parameter, i| {
        values[i] = value;
        values[count + i] = value;
        names[i] = try executor_mod.qualifiedName(arena, own_name, parameter.name);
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
        .inet => value == .cidr,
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
        .kw_select, .kw_with, .kw_values, .kw_table => body,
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
    catalog.useSessionNames(&parser) catch |err|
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

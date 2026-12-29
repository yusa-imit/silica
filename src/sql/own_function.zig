//! What the parser has to know of the functions that a user has made: how many arguments they
//! take, whether they give a set of rows, and which columns these have. Only the catalog knows
//! that, so a statement that calls one is parsed again with it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const cast = @import("cast.zig");
const executor = @import("executor.zig");
const function_rows = @import("function_rows.zig");
const Parser = @import("parser.zig").Parser;
const planner = @import("planner.zig");
const set_function = @import("set_function.zig");
const StoredFunction = @import("stored_function.zig").StoredFunction;
const Token = @import("tokenizer.zig").Token;
const typing = @import("typing.zig");

pub const needs_columns_text = "a column definition list is required for functions returning " ++
    "\"record\"";
const known_columns_text = "a column definition list is redundant for a function with OUT " ++
    "parameters";
pub const no_columns_text = "a column definition list is only allowed for functions returning " ++
    "\"record\"";

/// The function that a user has made with this name. Null if there is none, or no catalog.
pub fn find(parser: *Parser, name: []const u8) Parser.Error!?*const StoredFunction {
    if (isBuiltin(name)) return null;
    const catalog = parser.catalog orelse {
        parser.names_own_type = true;
        return null;
    };
    return catalog.getFunction(name) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
}

/// The function of the user that an expression calls, or FROM.
pub fn findCalled(
    parser: *Parser,
    start: Token,
    name: []const u8,
) Parser.Error!?*const StoredFunction {
    const function = try find(parser, name) orelse return null;
    if (!function.is_procedure) return function;
    return parser.refuse(start, "42809", "{s} is a procedure: use CALL", .{name});
}

/// CALL, behind that word.
pub fn parseCall(parser: *Parser) Parser.Error!ast.CallStmt {
    const start = parser.peek();
    const name = try parser.expectName(.function);
    if (isBuiltin(name)) {
        return parser.refuse(start, "42809", "{s} is not a procedure: use SELECT", .{name});
    }
    _ = try parser.expect(.left_paren);
    var args: std.ArrayListUnmanaged(*const Expr) = .empty;
    const is_spread = try parser.parseArguments(start, name, &args);
    _ = try parser.expect(.right_paren);
    if (try find(parser, name)) |function| {
        if (!function.is_procedure) {
            return parser.refuse(start, "42809", "{s} is not a procedure: use SELECT", .{name});
        }
        try fitArguments(parser, start, function, &args, is_spread);
    }
    return .{ .name = name, .args = args.items };
}

pub fn isBuiltin(name: []const u8) bool {
    return executor.isBuiltin(name) or set_function.find(name) != null or
        planner.aggFuncFromName(name) != null;
}

/// Refuses a call with too many or too few arguments, and puts the last ones into an array for a
/// VARIADIC parameter.
pub fn fitArguments(
    parser: *Parser,
    start: Token,
    function: *const StoredFunction,
    args: *std.ArrayListUnmanaged(*const Expr),
    /// The call has the word, and the array itself.
    is_spread: bool,
) Parser.Error!void {
    const arena = parser.arena.allocator();
    const count = function.arguments().len;
    if (function.isVariadic() and !is_spread and args.items.len >= count) {
        const elements = try arena.dupe(*const Expr, args.items[count - 1 ..]);
        const array = try parser.arena.create(Expr, .{ .array_constructor = elements });
        args.shrinkRetainingCapacity(count - 1);
        try args.append(arena, try withType(parser, array, function));
    }
    const takes_word = !is_spread or function.isVariadic() and args.items.len == count;
    const has_fitting_count = args.items.len <= count and
        args.items.len >= function.requiredCount();
    if (has_fitting_count and takes_word) return;
    const kind = if (function.is_procedure) "procedure" else "function";
    const text = "{s} {s} does not take {d} arguments";
    return parser.refuse(start, "42883", text, .{ kind, function.name, args.items.len });
}

/// Texts of the statement get the type of the parameter, as they do in a list of arguments.
fn withType(
    parser: *Parser,
    array: *const Expr,
    function: *const StoredFunction,
) Parser.Error!*const Expr {
    for (array.array_constructor) |element| if (element.* != .string_literal) return array;
    const parameters = function.arguments();
    const own = parameters[parameters.len - 1].type.toAst() orelse return array;
    return parser.arena.create(Expr, .{ .cast = .{
        .expr = array,
        .target_type = own.data_type,
        .modifier = own.modifier,
    } });
}

/// The columns of a function that stands for a table. Empty if it is no function of the user, or
/// gives nothing.
pub fn columnsOf(
    parser: *Parser,
    start: Token,
    name: []const u8,
    /// The one with this name.
    found: ?*const StoredFunction,
    alias: ?[]const u8,
    /// Those in the statement: `AS t (id INTEGER, name TEXT)`.
    given: []const ast.FunctionParam,
) Parser.Error![]const ast.FunctionParam {
    const function = found orelse {
        const is_unknown = parser.catalog == null and parser.names_own_type;
        if (given.len == 0 or is_unknown) return &.{};
        if (set_function.find(name)) |function| if (function.columns.len > 1) {
            return parser.refuse(start, "42601", known_columns_text, .{});
        };
        return parser.refuse(start, "42601", no_columns_text, .{});
    };
    const arena = parser.arena.allocator();
    // SAFETY: `find` has found the function there.
    const known = function_rows.columnsOf(parser.catalog.?, arena, function) catch |err|
        switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.TableNotFound, error.StorageError => {
                const text = "type \"{s}\" does not exist";
                return parser.refuse(start, "42704", text, .{function.result.kind.row});
            },
        };
    const columns = known orelse {
        if (function.result.kind != .record or given.len > 0) return given;
        return parser.refuse(start, "42601", needs_columns_text, .{});
    };
    if (given.len > 0) return parser.refuse(start, "42601", "{s}", .{switch (function.result.kind) {
        .record => known_columns_text,
        .row => "a column definition list is redundant for a function returning a named " ++
            "composite type",
        else => no_columns_text,
    }});
    const result = try arena.alloc(ast.FunctionParam, columns.len);
    for (result, columns) |*to, *column| to.* = .{
        .name = column.name,
        .type = column.type.toAst() orelse .{ .data_type = .type_text },
    };
    const is_named = function.outputs.len > 0 or function.result.kind != .value;
    // `FROM names(1) AS n` has a column `n`.
    if (!is_named) result[0].name = alias orelse function.name;
    return result;
}

// ── Fields of a row ──

/// Refuses `(f(1)).name` if the rows of the function have no such column.
pub fn checkField(
    parser: *Parser,
    start: Token,
    row: *const Expr,
    name: []const u8,
) Parser.Error!void {
    const columns = try fieldsOf(parser, row);
    if (std.mem.eql(u8, name, "*")) {
        if (columns != null or parser.names_own_type and parser.catalog == null) return;
        const text = "the columns of the row before .* are not known";
        return parser.refuse(start, "0A000", text, .{});
    }
    for (columns orelse return) |*column| if (std.mem.eql(u8, column.name, name)) return;
    if (try find(parser, row.function_call.name)) |function| if (function.result.kind == .row) {
        const text = "column \"{s}\" not found in data type {s}";
        return parser.refuse(start, "42703", text, .{ name, function.result.kind.row });
    };
    const text = "could not identify column \"{s}\" in record data type";
    return parser.refuse(start, "42703", text, .{name});
}

/// `(f(1)).*` is `(f(1)).a, (f(1)).b`.
pub fn addFields(
    parser: *Parser,
    results: *std.ArrayListUnmanaged(ast.ResultColumn),
    row: *const Expr,
) Parser.Error!void {
    const arena = parser.arena.allocator();
    for (try fieldsOf(parser, row) orelse &.{}) |*column| {
        const field: Expr = .{ .field = .{ .row = row, .name = column.name } };
        const value = try parser.arena.create(Expr, field);
        try results.append(arena, .{ .expr = .{ .value = value } });
    }
}

fn fieldsOf(parser: *Parser, row: *const Expr) Parser.Error!?[]const typing.Column {
    if (row.* != .function_call) return null;
    const name = row.function_call.name;
    if (try set_function.fieldsOf(parser.arena.allocator(), name)) |fields| return fields;
    const function = try find(parser, name) orelse return null;
    if (!function.givesRows()) return null;
    // SAFETY: `find` has found the function there.
    const catalog = parser.catalog.?;
    return function_rows.columnsOf(catalog, parser.arena.allocator(), function) catch |err|
        if (err == error.OutOfMemory) error.OutOfMemory else null;
}

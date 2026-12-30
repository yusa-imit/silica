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
const overload = @import("overload.zig");
const Parser = @import("parser.zig").Parser;
const planner = @import("planner.zig");
const polymorphic = @import("polymorphic.zig");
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

/// The functions that users have made with this name. None if there is no catalog.
pub fn findAll(parser: *Parser, name: []const u8) Parser.Error![]const *const StoredFunction {
    return if (isBuiltin(name)) &.{} else allNamed(parser, name);
}

/// As `findAll`, also those that only CALL finds, because every database has a function with the
/// name.
fn allNamed(parser: *Parser, name: []const u8) Parser.Error![]const *const StoredFunction {
    const catalog = parser.catalog orelse {
        parser.names_own_type = true;
        return &.{};
    };
    return overload.all(catalog, parser.arena.allocator(), name) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else &.{};
}

/// The function of the user that a call means.
pub const Called = struct {
    /// Null if it is none of a user. If `overload` is `open`, one with the shape of those that the
    /// call can mean: how many arguments it has, whether it gives a set, and which columns.
    function: ?*const StoredFunction = null,
    overload: ast.Overload = .only,

    pub fn isSet(self: *const Called) bool {
        return if (self.function) |function| function.result.is_set else false;
    }

    pub fn isAggregate(self: *const Called) bool {
        return if (self.function) |function| function.aggregate != null else false;
    }
};

/// The function of the user that an expression calls, or FROM. Puts the arguments for a VARIADIC
/// parameter together.
pub fn findCalled(
    parser: *Parser,
    start: Token,
    name: []const u8,
    args: *std.ArrayListUnmanaged(*const Expr),
    /// The call has the word VARIADIC, and the array itself.
    is_spread: bool,
) Parser.Error!Called {
    const called = try search(parser, name, args.items, is_spread, .function);
    const function = called.function orelse return called;
    try fitArguments(parser, start, function, args, is_spread);
    return called;
}

fn search(
    parser: *Parser,
    name: []const u8,
    args: []const *const Expr,
    is_spread: bool,
    wanted: enum { function, procedure },
) Parser.Error!Called {
    const arena = parser.arena.allocator();
    const functions = if (wanted == .procedure)
        try allNamed(parser, name)
    else
        try findAll(parser, name);
    if (functions.len == 0) return .{};
    const is_only = functions.len == 1 and !overload.isChosen(functions[0].name);
    if (is_only and !polymorphic.has(functions[0])) return .{ .function = functions[0] };
    var fits: std.ArrayList(*const StoredFunction) = .empty;
    for (functions) |function| {
        if (!function.takesCount(args.len)) continue;
        if (is_spread and (!function.isVariadic() or args.len < function.arguments().len)) continue;
        try fits.append(arena, function);
    }
    if (fits.items.len == 0 and !is_spread) {
        for (functions) |function| {
            if (!function.isVariadic() or args.len < function.arguments().len) continue;
            try fits.append(arena, function);
        }
    }
    if (fits.items.len == 0) return chosen(functions[0]);
    if (fits.items.len == 1) {
        const function = fits.items[0];
        const is_wanted = function.is_procedure == (wanted == .procedure);
        return if (is_wanted) chosen(function) else .{ .function = function, .overload = .open };
    }
    const types = try arena.alloc(cast.Target, args.len);
    var are_known = true;
    for (types, args) |*to, arg| to.* = typeOf(arg) orelse unknown: {
        are_known = false;
        break :unknown .{ .column_type = .untyped };
    };
    return switch (try overload.choose(arena, fits.items, types)) {
        // `typing.zig` says that it is of the other kind.
        .one => |function| if (are_known and function.is_procedure == (wanted == .procedure))
            chosen(function)
        else
            .{ .function = function, .overload = .open },
        // `typing.zig` says what is wrong if it stays so.
        .none, .many => .{ .function = fits.items[0], .overload = .open },
    };
}

fn chosen(function: *const StoredFunction) Called {
    // The types of the arguments give it its own.
    if (polymorphic.has(function)) return .{ .function = function, .overload = .open };
    return .{ .function = function, .overload = .{ .one = function.name } };
}

/// The type of an argument, if that needs no table and no other function.
fn typeOf(expr: *const Expr) ?cast.Target {
    return switch (expr.*) {
        .string_literal, .null_literal => .{ .column_type = .untyped },
        .boolean_literal => .{ .column_type = .boolean },
        .numeric_literal => .{ .column_type = .numeric },
        .integer_literal => |number| .{
            .column_type = .integer,
            .modifier = .{ .precision = if (std.math.cast(i32, number) != null) 4 else 0 },
        },
        .cast => |*own| .fromAst(own.target_type, own.modifier),
        .paren => |inner| typeOf(inner),
        else => null,
    };
}

/// CALL, behind that word.
pub fn parseCall(parser: *Parser) Parser.Error!ast.CallStmt {
    const start = parser.peek();
    const name = try parser.expectName(.function);
    _ = try parser.expect(.left_paren);
    var args: std.ArrayListUnmanaged(*const Expr) = .empty;
    const is_spread = try parser.parseArguments(start, name, &args);
    _ = try parser.expect(.right_paren);
    const called = try search(parser, name, args.items, is_spread, .procedure);
    if (called.function) |function| {
        try fitArguments(parser, start, function, &args, is_spread);
    }
    return .{ .name = name, .args = args.items, .overload = called.overload };
}

pub fn isBuiltin(name: []const u8) bool {
    return executor.isBuiltin(name) or set_function.find(name) != null or
        planner.aggFuncFromName(name) != null;
}

/// Puts the last arguments into an array for a VARIADIC parameter. The analyzer refuses a call with
/// too many or too few of them.
fn fitArguments(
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
    if (takes_word) return;
    const text = "{s} {s} has no VARIADIC parameter at this place";
    const kind = if (function.is_procedure) "procedure" else "function";
    return parser.refuse(start, "42883", text, .{ kind, overload.nameOf(function.name) });
}

/// Texts of the statement get the type of the parameter, as they do in a list of arguments.
fn withType(
    parser: *Parser,
    array: *const Expr,
    function: *const StoredFunction,
) Parser.Error!*const Expr {
    for (array.array_constructor) |element| if (element.* != .string_literal) return array;
    const parameters = function.arguments();
    const declared = parameters[parameters.len - 1].type;
    if (polymorphic.Kind.of(declared) != null) return array;
    const own = declared.toAst() orelse return array;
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
    return written(arena, function, columns, alias);
}

/// The columns of `columnsOf` for the rows that `function_rows.columnsOf` knows.
pub fn written(
    arena: Allocator,
    function: *const StoredFunction,
    columns: []const typing.Column,
    alias: ?[]const u8,
) Allocator.Error![]const ast.FunctionParam {
    const result = try arena.alloc(ast.FunctionParam, columns.len);
    for (result, columns) |*to, *column| to.* = .{
        .name = column.name,
        .type = column.type.toAst() orelse .{ .data_type = .type_text },
    };
    const is_named = function.outputs.len > 0 or function.result.kind != .value;
    // `FROM names(1) AS n` has a column `n`.
    if (!is_named) result[0].name = alias orelse overload.nameOf(function.name);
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
        return; // `typing.zig` has the columns of the others.
    }
    for (columns orelse return) |*column| if (std.mem.eql(u8, column.name, name)) return;
    if (try findOf(parser, row)) |function| if (function.result.kind == .row) {
        const text = "column \"{s}\" not found in data type {s}";
        return parser.refuse(start, "42703", text, .{ name, function.result.kind.row });
    };
    const text = "could not identify column \"{s}\" in record data type";
    return parser.refuse(start, "42703", text, .{name});
}

/// `(f(1)).*` is `(f(1)).a, (f(1)).b`. False if the row is another one.
pub fn addFields(
    parser: *Parser,
    results: *std.ArrayListUnmanaged(ast.ResultColumn),
    row: *const Expr,
) Parser.Error!bool {
    const arena = parser.arena.allocator();
    for (try fieldsOf(parser, row) orelse return false) |*column| {
        const field: Expr = .{ .field = .{ .row = row, .name = column.name } };
        const value = try parser.arena.create(Expr, field);
        try results.append(arena, .{ .expr = .{ .value = value } });
    }
    return true;
}

/// The function that a call means, or one like it.
fn findOf(parser: *Parser, expr: *const Expr) Parser.Error!?*const StoredFunction {
    const call = &expr.function_call;
    const functions = try findAll(parser, call.overload.nameFor(call.name));
    for (functions) |function| if (function.takesCount(call.args.len)) return function;
    return if (functions.len == 0) null else functions[0];
}

fn fieldsOf(parser: *Parser, row: *const Expr) Parser.Error!?[]const typing.Column {
    if (row.* != .function_call) return null;
    const name = row.function_call.name;
    if (try set_function.fieldsOf(parser.arena.allocator(), name)) |fields| return fields;
    const function = try findOf(parser, row) orelse return null;
    if (!function.givesRows()) return null;
    // SAFETY: `find` has found the function there.
    const catalog = parser.catalog.?;
    return function_rows.columnsOf(catalog, parser.arena.allocator(), function) catch |err|
        if (err == error.OutOfMemory) error.OutOfMemory else null;
}

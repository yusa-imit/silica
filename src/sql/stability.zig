//! Whether an expression always has the same value for the same row. An index has the values of
//! its expressions from the day when it got the row, so they must not change on their own.

const std = @import("std");

const ast = @import("ast.zig");
const Expr = ast.Expr;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const executor = @import("executor.zig");
const extension = @import("extension.zig");
const rewrite = @import("rewrite.zig");
const system_function = @import("system_function.zig");

pub const Span = enum { always, in_statement };

/// The functions with other answers at another time or in another session, and how long they hold.
/// Nobody knows it of the others about the system.
const changing_functions = std.StaticStringMapWithEql(
    ?Span,
    std.ascii.eqlIgnoreCase,
).initComptime(.{
    .{ "current_catalog", .in_statement },
    .{ "current_database", .in_statement },
    .{ "current_date", .in_statement },
    .{ "current_role", .in_statement },
    .{ "current_schema", .in_statement },
    .{ "current_setting", .in_statement },
    .{ "current_time", .in_statement },
    .{ "current_timestamp", .in_statement },
    .{ "current_user", .in_statement },
    .{ "localtimestamp", .in_statement },
    .{ "now", .in_statement },
    .{ "session_user", .in_statement },
    .{ "statement_timestamp", .in_statement },
    .{ "transaction_timestamp", .in_statement },
    .{ "gen_random_uuid", null },
    .{ "pg_database_size", null },
    .{ "random", null },
    .{ "setseed", null },
});

/// The name of a function in the expression whose answers can change within the span, or null if
/// there is none.
pub fn changing(db: *Database, expr: *const Expr, span: Span) EngineError!?[]const u8 {
    var found: Found = .{};
    _ = rewrite.any(Search{ .db = db, .span = span, .found = &found }, *const Expr, expr);
    return if (found.failure) |err| err else found.name;
}

const Found = struct { name: ?[]const u8 = null, failure: ?EngineError = null };

/// Whether a function that is not in `function.zig` depends on its arguments alone for so long.
fn isFixed(function: *const system_function.Function, span: Span) bool {
    if (function.kind != .plain) return false;
    const holds = function.kind.plain.holds orelse return false;
    return holds == .always or holds == span;
}

/// Whether the answers of a function can change within the span, or null if it is none of ours.
pub fn isBuiltinChanging(name: []const u8, argument_count: usize, span: Span) ?bool {
    if (changing_functions.get(name)) |holds_for| return holds_for != span;
    // With one argument, it counts from today.
    if (std.ascii.eqlIgnoreCase(name, "age")) return argument_count == 1 and span == .always;
    if (executor.isAboutSystem(name)) return true;
    if (system_function.find(name)) |function| return !isFixed(function, span);
    return if (executor.isBuiltin(name)) false else null;
}

const Search = struct {
    db: *Database,
    span: Span,
    found: *Found,

    pub const enters_queries = true;

    pub fn holds(self: Search, expr: *const Expr) ?bool {
        if (expr.* != .function_call) return null;
        const call = &expr.function_call;
        const is_changing = self.isChanging(call.name, call.args.len) catch |err| {
            self.found.failure = err;
            return true;
        };
        if (!is_changing) return null;
        self.found.name = call.name;
        return true;
    }

    fn isChanging(self: Search, name: []const u8, argument_count: usize) EngineError!bool {
        if (isBuiltinChanging(name, argument_count, self.span)) |is_changing| return is_changing;
        const of_extension = extension.findFunction(&self.db.catalog, name) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.StorageError;
        if (of_extension) |function| return !isFixed(function, self.span);
        const function = self.db.catalog.getFunction(name) catch |err| return switch (err) {
            // An operator, or a form of SQL that is called like a function.
            error.TypeNotFound => false,
            error.OutOfMemory => EngineError.OutOfMemory,
            else => EngineError.StorageError,
        };
        return switch (function.volatility) {
            .immutable => false,
            .stable => self.span == .always,
            .vol => true,
        };
    }
};

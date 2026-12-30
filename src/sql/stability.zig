//! Whether an expression always has the same value for the same row. An index has the values of
//! its expressions from the day when it got the row, so they must not change on their own.

const std = @import("std");

const ast = @import("ast.zig");
const Expr = ast.Expr;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const executor = @import("executor.zig");
const extension = @import("extension.zig");
const overload = @import("overload.zig");
const rewrite = @import("rewrite.zig");
const StoredFunction = @import("stored_function.zig").StoredFunction;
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
    .{ "system_user", .in_statement },
    .{ "transaction_timestamp", .in_statement },
    .{ "gen_random_uuid", null },
    .{ "pg_database_size", null },
    .{ "array_sample", null },
    .{ "array_shuffle", null },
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
        const is_changing = self.isChanging(call) catch |err| {
            self.found.failure = err;
            return true;
        };
        if (!is_changing) return null;
        self.found.name = call.name;
        return true;
    }

    fn isChanging(self: Search, call: anytype) EngineError!bool {
        const name = call.name;
        if (isBuiltinChanging(name, call.args.len, self.span)) |is_changing| return is_changing;
        const of_extension = extension.findFunction(&self.db.catalog, name) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.StorageError;
        if (of_extension) |function| return !isFixed(function, self.span);
        const function = self.functionOf(call) catch |err| return switch (err) {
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

    /// If nobody has chosen one of several functions yet, the one that changes the most.
    fn functionOf(self: Search, call: anytype) !*const StoredFunction {
        const own = &self.db.catalog;
        if (call.overload != .open) return own.getFunction(call.overload.nameFor(call.name));
        var arena: std.heap.ArenaAllocator = .init(self.db.allocator);
        defer arena.deinit();
        var found: ?*const StoredFunction = null;
        for (try overload.all(own, arena.allocator(), call.name)) |function| {
            if (!function.takesCount(call.args.len)) continue;
            const is_less = if (found) |known| switch (known.volatility) {
                .immutable => false,
                .stable => function.volatility == .immutable,
                .vol => true,
            } else false;
            if (!is_less) found = function;
        }
        return found orelse error.TypeNotFound;
    }
};

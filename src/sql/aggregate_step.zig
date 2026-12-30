//! Runs the functions of an aggregate that a user has made, see `own_aggregate.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const call_failure = @import("call_failure.zig");
const cast = @import("cast.zig");
const Target = cast.Target;
const Catalog = @import("catalog.zig").Catalog;
const Database = @import("engine.zig").Database;
const executor = @import("executor.zig");
const Error = executor.EvalError;
const Row = executor.Row;
const Value = executor.Value;
const extension = @import("extension.zig");
const function_mod = @import("function.zig");
const own_function = @import("own_function.zig");
const overload = @import("overload.zig");
const polymorphic = @import("polymorphic.zig");
const reason = @import("reason.zig");
const schema = @import("schema.zig");
const select_plan = @import("select_plan.zig");
const Evaluator = @import("sort_key.zig").Evaluator;
const stored_function = @import("stored_function.zig");
const StoredFunction = stored_function.StoredFunction;
const system_function = @import("system_function.zig");

/// What a call of an aggregate runs, for all of its groups.
pub const OwnAggregate = struct {
    database: *Database,
    evaluator: Evaluator,
    /// Reads the state and the arguments of a row from a row with the columns `names`.
    step: *const ast.Expr,
    /// Reads the last state. Null if that is the result.
    final: ?*const ast.Expr,
    names: []const []const u8,
    /// The first state.
    initial: Value,
    /// Whether SFUNC leaves out the rows with a NULL.
    is_strict: bool,

    /// `arena` keeps the result. `name` is the one in the catalog, with the types of a call.
    pub fn open(
        arena: Allocator,
        evaluator: Evaluator,
        name: []const u8,
    ) Error!*const OwnAggregate {
        const own = evaluator.catalog orelse return error.UnsupportedExpression;
        const function = try find(own, name);
        const aggregate = function.aggregate orelse return error.UnsupportedExpression;
        const count = function.parameters.len;
        const names = try arena.alloc([]const u8, count + 1);
        const types = try arena.alloc(Target, count + 1);
        const reads = try arena.alloc(*const ast.Expr, count + 1);
        types[0] = aggregate.state;
        for (types[1..], function.parameters) |*to, *parameter| to.* = parameter.type;
        for (names, reads, 0..) |*column, *read, i| {
            column.* = try std.fmt.allocPrint(arena, .{select_plan.slot_mark} ++ "s{d}", .{i});
            read.* = try create(arena, .{ .column_ref = .{ .name = column.* } });
        }
        const calls: Calls = .{ .arena = arena, .catalog = own };
        const queries: *const executor.SubqueryEvaluator = try .of(own);
        const initial: Value = if (aggregate.initial) |text|
            try queries.convert(arena, .{ .text = text }, aggregate.state)
        else
            .null_value;
        const result = try arena.create(OwnAggregate);
        result.* = .{
            .database = queries.database(),
            .evaluator = evaluator,
            .step = try calls.to(aggregate.step, reads, types),
            .final = if (aggregate.final.len == 0) null else final: {
                const length = if (aggregate.has_extra) types.len else 1;
                // Those that stand for the arguments are NULL.
                for (reads[1..]) |*read| read.* = try create(arena, .null_literal);
                break :final try calls.to(aggregate.final, reads[0..length], types[0..length]);
            },
            .names = names,
            .initial = initial,
            .is_strict = try isStrict(own, aggregate.step),
        };
        return result;
    }

    /// Refuses one whose FINALFUNC changes the state, because a window goes on with it.
    pub fn checkWindow(catalog: ?*Catalog, name: []const u8) Error!void {
        const own = catalog orelse return error.UnsupportedExpression;
        const function = try find(own, name);
        const aggregate = function.aggregate orelse return error.UnsupportedExpression;
        if (aggregate.final_changes == .none) return;
        const types = try own.allocator.alloc(Target, function.parameters.len);
        defer own.allocator.free(types);
        for (types, function.parameters) |*to, *parameter| to.* = parameter.type;
        const asked = schema.asked(overload.nameOf(name));
        const shown: call_failure.Call = .{ .name = asked, .types = types };
        const text = "aggregate function {f} does not support use as a window function";
        return reason.give(@as(Error, error.UnsupportedExpression), "0A000", text, .{shown});
    }

    /// The state after one more row. The caller owns it.
    pub fn next(
        self: *const OwnAggregate,
        gpa: Allocator,
        state: Value,
        args: []const Value,
    ) Error!Value {
        // SAFETY: only the part that is written is read.
        var room: [8]Value = undefined;
        const count = self.names.len;
        const values = if (count <= room.len) room[0..count] else try gpa.alloc(Value, count);
        defer if (count > room.len) gpa.free(values);
        values[0] = state;
        @memcpy(values[1..], args);
        return self.eval(gpa, self.step, values);
    }

    /// The result of a group with the last `state`. The caller owns it.
    pub fn finish(self: *const OwnAggregate, gpa: Allocator, state: Value) Error!Value {
        const final = self.final orelse return state.dupe(gpa);
        var values = [1]Value{state};
        return self.eval(gpa, final, &values);
    }

    fn eval(
        self: *const OwnAggregate,
        gpa: Allocator,
        call: *const ast.Expr,
        values: []Value,
    ) Error!Value {
        const row: Row = .{
            .columns = self.names[0..values.len],
            .values = values,
            .allocator = gpa,
        };
        const evaluator = self.evaluator;
        const db = self.database;
        db.access.is_part = call.function_call.overload == .one;
        // A STRICT function does not begin with a NULL.
        defer db.access.is_part = false;
        return executor.evalExpr(evaluator.io, gpa, call, &row, evaluator.catalog);
    }
};

fn create(arena: Allocator, expr: ast.Expr) Allocator.Error!*const ast.Expr {
    const own = try arena.create(ast.Expr);
    own.* = expr;
    return own;
}

fn find(own: *Catalog, name: []const u8) Error!*const StoredFunction {
    return own.getFunction(name) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.TypeNotFound => {
            const queries: *const executor.SubqueryEvaluator = try .of(own);
            return queries.unknown_function_fn(queries.ptr, name);
        },
        else => error.StorageError,
    };
}

const Calls = struct {
    arena: Allocator,
    catalog: *Catalog,

    fn to(
        self: Calls,
        name: []const u8,
        reads: []const *const ast.Expr,
        types: []const Target,
    ) Error!*const ast.Expr {
        const arena = self.arena;
        const args = try arena.dupe(*const ast.Expr, reads);
        const of_extension = extension.findFunction(self.catalog, name) catch
            return error.StorageError;
        if (of_extension != null or own_function.isBuiltin(name)) {
            // A function of the user converts its arguments itself.
            for (args[1..], types[1..]) |*arg, own| {
                if (arg.*.* != .column_ref) continue;
                const type_name = own.toAst() orelse continue;
                arg.* = try create(arena, .{ .cast = .{
                    .expr = arg.*,
                    .target_type = type_name.data_type,
                    .modifier = type_name.modifier,
                } });
            }
            return create(arena, .{ .function_call = .{
                .name = name,
                .args = args,
                .of_extension = of_extension,
            } });
        }
        const function = try find(self.catalog, name);
        const full = if (polymorphic.has(function)) full: {
            const settled = try polymorphic.settle(arena, function.parameters, types) orelse
                return error.TypeError;
            break :full try polymorphic.nameFor(arena, name, &settled);
        } else name;
        return create(arena, .{ .function_call = .{
            .name = overload.nameOf(full),
            .args = args,
            .overload = .{ .one = full },
        } });
    }
};

/// Whether a function gives NULL for a NULL without looking at the rest.
pub fn isStrict(own: *Catalog, name: []const u8) Error!bool {
    const of_extension = extension.findFunction(own, name) catch return error.StorageError;
    if (of_extension orelse system_function.find(name)) |function| return function.is_strict;
    if (function_mod.find(name)) |function| return !function.takes_null;
    if (own_function.isBuiltin(name)) return false;
    return (try find(own, name)).is_strict;
}

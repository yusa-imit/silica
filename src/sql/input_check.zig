//! `pg_input_is_valid('42', 'integer')` and `pg_input_error_info('x', 'integer')`: whether a type
//! takes a text, and if not, why.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const cast_failure = @import("cast_failure.zig");
const domain_type = @import("domain_type.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Failure = @import("failure.zig").Failure;
const Parser = @import("parser.zig").Parser;
const reason = @import("reason.zig");
const system_function = @import("system_function.zig");
const Value = executor.Value;

pub fn isValid(db: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    return .{ .boolean = try failureOf(db, arena, values[0].text, values[1].text) == null };
}

/// One row with the message, the detail, the hint and the number of the error. All are NULL if the
/// type takes the text.
pub fn errorRows(
    db: *Database,
    arena: Allocator,
    values: []const Value,
) EvalError![]const []const Value {
    const row = try arena.alloc(Value, 4);
    @memset(row, .null_value);
    const has_all = values[0] == .text and values[1] == .text;
    if (has_all) if (try failureOf(db, arena, values[0].text, values[1].text)) |failure| {
        const texts = [_][]const u8{
            failure.message, failure.detail, failure.hint, failure.sqlstate,
        };
        for (row, texts) |*value, text| {
            if (text.len > 0) value.* = .{ .text = text };
        }
    };
    return arena.dupe([]const Value, &.{row});
}

fn failureOf(
    db: *Database,
    arena: Allocator,
    text: []const u8,
    type_name: []const u8,
) EvalError!?Failure {
    const target = try typeNamed(db, arena, type_name);
    const kept = db.detail; // The statement goes on, so nothing of this failure stays there.
    read(db, arena, text, target) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        var failure = db.detail.failure(err);
        failure.message = try arena.dupe(u8, failure.message);
        failure.detail = try arena.dupe(u8, failure.detail);
        failure.hint = try arena.dupe(u8, failure.hint);
        const sqlstate = try arena.create([5:0]u8);
        sqlstate.* = failure.sqlstate.*;
        failure.sqlstate = sqlstate;
        db.detail = kept;
        return failure;
    };
    return null;
}

fn typeNamed(db: *Database, arena: Allocator, name: []const u8) EvalError!cast.Target {
    var tree: ast.AstArena = .init(arena);
    var parser = Parser.init(arena, name, &tree) catch return error.OutOfMemory;
    parser.catalog = &db.catalog;
    parser.path = db.catalog.path;
    const found = parser.parseOnlyType() catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const text = "type \"{s}\" does not exist";
        return reason.give(error.InvalidArgument, "42704", text, .{name});
    };
    return .fromAst(found.data_type, found.modifier);
}

/// The text becomes a value of the type, as one that COPY reads.
fn read(
    db: *Database,
    arena: Allocator,
    text: []const u8,
    target: cast.Target,
) (EvalError || engine.EngineError)!void {
    const given: Value = .{ .text = text };
    if (system_function.inputFunction(target)) |name| {
        _ = try system_function.run(db, arena, system_function.find(name).?, &.{given});
        return;
    }
    const base = target.withoutDomain();
    const value = cast.cast(arena, given, base, .assignment) catch |err|
        return cast_failure.tell(given, base, err);
    const domain = target.modifier.domain orelse return;
    try domain_type.check(db, arena, domain, value);
}

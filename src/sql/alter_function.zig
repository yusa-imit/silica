//! ALTER FUNCTION, PROCEDURE and ROUTINE.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const AlterFunctionStmt = ast.AlterFunctionStmt;
const catalog_mod = @import("catalog.zig");
const dependents = @import("dependents.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const extension = @import("extension.zig");
const overload = @import("overload.zig");
const own_aggregate = @import("own_aggregate.zig");
const Parser = @import("parser.zig").Parser;
const plpgsql = @import("plpgsql.zig");
const routine = @import("routine.zig");
const schema = @import("schema.zig");
const stored_function = @import("stored_function.zig");
const StoredFunction = stored_function.StoredFunction;
const stored_text = @import("stored_text.zig");
const Token = @import("tokenizer.zig").Token;
const typing = @import("typing.zig");

// ── The statement ──

/// What stands behind the name and its parameters, apart from OWNER TO.
pub fn parseAction(
    parser: *Parser,
    kind: ast.RoutineKind,
    name: []const u8,
) Parser.Error!AlterFunctionStmt.Action {
    if (parser.match(.kw_rename)) {
        _ = try parser.expect(.kw_to);
        return .{ .rename = try parser.expectNameBeside(name) };
    }
    if (try parser.matchNewSchema(name)) |full| return .{ .rename = full };
    if (parser.checkWord("depends") or parser.checkWord("no")) {
        const text = "DEPENDS ON EXTENSION is not supported";
        return parser.refuse(parser.peek(), "0A000", text, .{});
    }
    var change: AlterFunctionStmt.Change = .{};
    var options: Parser.FunctionOptions = .{};
    var count: usize = 0;
    while (true) : (count += 1) {
        const start = parser.peek();
        switch (start.type) {
            .kw_language, .kw_as, .kw_return => break,
            else => if (parser.checkWord("begin")) break,
        }
        if (parser.matchWord("reset")) {
            const setting = if (parser.match(.kw_all)) "" else try parser.expectIdentifier();
            // A function has no other setting that could go.
            const is_path = setting.len == 0 or std.mem.eql(u8, setting, "search_path");
            if (is_path) change.path = .none;
            continue;
        }
        const has_path = options.search_path != null;
        if (!try parser.parseFunctionOption(&options)) break;
        if (!has_path) if (options.search_path) |text| {
            change.path = .{ .text = text };
        };
        const is_of_function = options.volatility != null or options.is_strict != null;
        if (kind != .procedure or !is_of_function) continue;
        return parser.refuse(start, "42P13", "invalid attribute in procedure definition", .{});
    }
    if (count == 0) return parser.failWith("expected RENAME TO, SET, RESET, OWNER TO or an option");
    _ = parser.match(.kw_restrict);
    change.volatility = options.volatility;
    change.is_strict = options.is_strict;
    change.is_definer = options.is_definer;
    return .{ .change = change };
}

// ── What it does ──

pub fn execute(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const AlterFunctionStmt,
) EngineError!void {
    const gpa = arena.allocator();
    const function = try routine.named(db, gpa, stmt.kind, stmt.name, stmt.parameters);
    switch (stmt.action) {
        .rename => |name| try rename(db, arena, function, name),
        .change => |*change| {
            if (function.aggregate != null) {
                const own_name = schema.ownName(function.name);
                const text = "\"{s}\" is an aggregate function";
                return db.refuse("42809", "", text, .{overload.nameOf(own_name)});
            }
            const has_kind = change.volatility != null or change.is_strict != null;
            if (function.is_procedure and has_kind) {
                const text = "invalid attribute in procedure definition";
                return db.refuse("42P13", "", text, .{});
            }
            var changed = function.*;
            if (change.volatility) |volatility| changed.volatility = volatility;
            if (change.is_strict) |is_strict| changed.is_strict = is_strict;
            if (change.is_definer) |is_definer| changed.is_definer = is_definer;
            switch (change.path) {
                .same => {},
                .none => changed.path = null,
                .text => |text| try changed.setPath(gpa, text),
            }
            db.catalog.storeFunction(&changed) catch |err| return Database.catalogError(err);
        },
    }
}

/// Gives a function another name, wherever something calls it. As in PostgreSQL, the bodies of
/// functions keep the old one.
fn rename(
    db: *Database,
    arena: *ast.AstArena,
    function: *const StoredFunction,
    name: []const u8,
) EngineError!void {
    const gpa = arena.allocator();
    try checkNewName(db, gpa, function, name);
    try renameInTexts(db, arena, function.name, name);

    const own = &db.catalog;
    const triggers = own.listTriggers(gpa) catch |err| return Database.catalogError(err);
    for (triggers) |trigger| {
        // A trigger calls the one that takes nothing.
        if (trigger.action != .function or function.parameters.len > 0) continue;
        const called = trigger.action.function.name;
        if (!std.mem.eql(u8, called, overload.nameOf(function.name))) continue;
        var changed = trigger.*;
        changed.action.function.name = name;
        own.changeTrigger(trigger, &changed) catch |err| return Database.catalogError(err);
    }
    const new_name = overload.freeName(own, gpa, name) catch |err|
        return Database.catalogError(err);
    for (try own_aggregate.callersOf(db, gpa, function.name)) |aggregate| {
        var changed = aggregate.*;
        const definition = &changed.aggregate.?;
        for ([_]*[]const u8{ &definition.step, &definition.final }) |called| {
            if (std.mem.eql(u8, called.*, function.name)) called.* = new_name;
        }
        own.storeFunction(&changed) catch |err| return Database.catalogError(err);
    }
    own.renameFunction(function, new_name) catch |err| return Database.catalogError(err);
    var renamed = function.*;
    renamed.name = new_name;
    try routine.warnOfBuiltin(db, gpa, &renamed);
}

fn checkNewName(
    db: *Database,
    arena: Allocator,
    function: *const StoredFunction,
    name: []const u8,
) EngineError!void {
    const others = overload.all(&db.catalog, arena, name) catch |err|
        return Database.catalogError(err);
    const is_taken = overload.withTypes(others, function.parameters) != null;
    const of_extension = extension.findFunction(&db.catalog, name) catch |err|
        return Database.catalogError(err);
    if (!is_taken and of_extension == null) return;
    const place = schema.split(name);
    const sign = try plpgsql.signOf(arena, schema.ownName(name), function.arguments());
    const text = "{s} {s} already exists in schema \"{s}\"";
    const kind = if (function.is_procedure) "procedure" else "function";
    return db.refuse("42723", name, text, .{ kind, sign, place.schema });
}

fn renameInTexts(
    db: *Database,
    arena: *ast.AstArena,
    /// The name in the catalog.
    function: []const u8,
    new_name: []const u8,
) EngineError!void {
    const old_name = overload.nameOf(function);
    // Nothing calls it if there is a function of Silica with its name.
    if (executor.isBuiltin(old_name)) return;
    const gpa = arena.allocator();
    const shown = try std.fmt.allocPrint(gpa, "{f}", .{schema.shown(new_name)});
    const is_moved = std.mem.eql(u8, schema.ownName(old_name), schema.ownName(new_name));
    for (try dependents.allTexts(db, gpa)) |*text| {
        if (text.owner == .function) continue;
        const parsed = try stored_text.parse(&db.catalog, arena, text) orelse continue;
        var changes: std.ArrayList(stored_text.Change) = .empty;
        const is_named = for (parsed.parts.calls.items) |call| {
            if (std.mem.eql(u8, call.text, old_name)) break true;
        } else false;
        if (!is_named) continue;
        const calls = try dependents.Dependents.callsIn(db, arena, text, &parsed);
        for (parsed.parts.calls.items) |call| {
            if (!isCallOf(calls, call.text, function)) continue;
            try changes.append(gpa, .{ .token = call.token, .text = shown });
            if (is_moved) continue;
            const last = lastOf(&parsed.parts, call.text) orelse continue;
            const own_name = schema.shown(schema.ownName(old_name));
            const named = .{ last.lexeme(text.sql), own_name };
            const kept = try std.fmt.allocPrint(gpa, "{s} AS {f}", named);
            try changes.append(gpa, .{ .token = last, .text = kept });
        }
        try dependents.replaceParts(db, gpa, text, changes.items);
    }
}

/// Whether the call with this name, which is the one in the expression, means the function.
fn isCallOf(calls: []const typing.Uses.Call, name: []const u8, function: []const u8) bool {
    return for (calls) |*call| {
        if (call.name.ptr != name.ptr) continue;
        if (std.mem.eql(u8, call.function, function)) break true;
    } else false;
}

/// The last token of the column of a query, or of the table, that has its name from the call.
fn lastOf(parts: *const Parser.Parts, called: []const u8) ?Token {
    for (parts.outputs.items) |*output| {
        const name = ast.outputName(output.value);
        if (name.ptr + name.len == called.ptr + called.len) return output.token;
    }
    for (parts.bare_calls.items) |*call| if (call.text.ptr == called.ptr) return call.token;
    return null;
}

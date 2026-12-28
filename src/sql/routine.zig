//! CREATE and DROP for functions and triggers.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const notice = @import("notice.zig");
const plpgsql = @import("plpgsql.zig");
const sql_function = @import("sql_function.zig");
const stored_function = @import("stored_function.zig");
const Language = stored_function.Language;
const StoredFunction = stored_function.StoredFunction;
const StoredTrigger = @import("stored_trigger.zig").StoredTrigger;
const trigger = @import("trigger.zig");

pub fn execute(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.Stmt,
) EngineError!engine.QueryResult {
    try db.checkWriteAllowed();
    switch (stmt.*) {
        .create_function => |*create| {
            try createFunction(db, create);
            return .{ .message = "CREATE FUNCTION" };
        },
        .drop_function => |*drop| {
            try dropFunction(db, arena.allocator(), drop);
            return .{ .message = "DROP FUNCTION" };
        },
        .create_trigger => |*create| {
            try createTrigger(db, arena, create);
            return .{ .message = "CREATE TRIGGER" };
        },
        .drop_trigger => |*drop| {
            try dropTrigger(db, arena.allocator(), drop);
            return .{ .message = "DROP TRIGGER" };
        },
        .alter_trigger => |*alter| {
            try alterTrigger(db, arena.allocator(), alter);
            return .{ .message = "ALTER TRIGGER" };
        },
        else => unreachable, // SAFETY: `Database` calls this for these five.
    }
}

// ── Functions ──

fn createFunction(db: *Database, stmt: *const ast.CreateFunctionStmt) EngineError!void {
    if (stmt.or_replace) try checkReplaced(db, stmt);
    switch (Language.of(stmt.language)) {
        .unknown => {
            const text = "language \"{s}\" does not exist";
            return db.refuse("42704", stmt.language, text, .{stmt.language});
        },
        .plpgsql => try plpgsql.check(db, stmt),
        .sql => {
            if (stmt.returns == .trigger) {
                const text = "SQL functions cannot return type trigger";
                return db.refuse("42P13", "", text, .{});
            }
            if (sql_function.hasStatements(stmt.body, stmt.volatility)) {
                try plpgsql.check(db, stmt);
            } else sql_function.check(db.allocator, &db.catalog, stmt) catch |err| switch (err) {
                error.OutOfMemory => return EngineError.OutOfMemory,
                error.ParseFailed => return EngineError.ParseError,
                error.UnknownParameter => return EngineError.UnboundParameter,
                error.NotOneColumn => return EngineError.AnalysisError,
            };
        },
    }
    db.catalog.createFunction(stmt) catch |err| return switch (err) {
        error.TableAlreadyExists => exists: {
            const old = db.catalog.getFunction(stmt.name) catch |failed| {
                return Database.catalogError(failed);
            };
            if (!hasTypes(old, stmt.parameters)) break :exists refuseSecond(db, stmt.name);
            const text = "function \"{s}\" already exists with same argument types";
            break :exists db.refuse("42723", stmt.name, text, .{stmt.name});
        },
        else => Database.catalogError(err),
    };
}

/// A trigger needs a function that returns one, also after CREATE OR REPLACE.
fn checkReplaced(db: *Database, stmt: *const ast.CreateFunctionStmt) EngineError!void {
    const old = db.catalog.getFunction(stmt.name) catch |err| return switch (err) {
        error.TypeNotFound => {},
        else => Database.catalogError(err),
    };
    const has_same_result = switch (stmt.returns) {
        .trigger => old.result == .trigger,
        .nothing => old.result == .nothing,
        .scalar => |to| old.result == .value and isSameType(old.result.value, to),
        .setof => |to| old.result == .values and isSameType(old.result.values, to),
        .table => old.result == .rows,
    };
    const failed = if (!hasTypes(old, stmt.parameters))
        refuseSecond(db, stmt.name)
    else if (!has_same_result)
        db.refuse("42P13", "", "cannot change return type of existing function", .{})
    else for (old.parameters, stmt.parameters) |*from, *to| {
        if (from.name.len == 0 or std.mem.eql(u8, from.name, to.name)) continue;
        const text = "cannot change name of input parameter \"{s}\"";
        break db.refuse("42P13", "", text, .{from.name});
    } else return;
    db.detail.suggest("Use DROP FUNCTION {s} first.", .{stmt.name});
    return failed;
}

fn refuseSecond(db: *Database, name: []const u8) EngineError {
    const text = "function \"{s}\" already exists with other parameters, and a name can have " ++
        "one function only";
    return db.refuse("0A000", name, text, .{name});
}

/// Whether the parameters of a function have these types.
fn hasTypes(function: *const StoredFunction, wanted: []const ast.FunctionParam) bool {
    if (function.parameters.len != wanted.len) return false;
    return for (function.parameters, wanted) |*own, *parameter| {
        if (!isSameType(own.type, parameter.type)) break false;
    } else true;
}

fn isSameType(old: cast.Target, new: ast.TypeName) bool {
    const own: cast.Target = .fromAst(new.data_type, new.modifier);
    return std.meta.eql(old, own);
}

fn dropFunction(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.DropFunctionStmt,
) EngineError!void {
    const is_there = if (db.catalog.getFunction(stmt.name)) |function|
        stmt.parameters == null or hasTypes(function, stmt.parameters.?)
    else |err| switch (err) {
        error.TypeNotFound => false,
        else => return Database.catalogError(err),
    };
    if (!is_there) {
        const sign = try signOf(arena, stmt.name, stmt.parameters orelse &.{});
        const skipping = "function {s} does not exist, skipping";
        if (stmt.if_exists) return notice.tell(db, skipping, .{sign});
        if (stmt.parameters != null) {
            return db.refuse("42883", stmt.name, "function {s} does not exist", .{sign});
        }
        const text = "could not find a function named \"{s}\"";
        return db.refuse("42883", stmt.name, text, .{stmt.name});
    }
    const triggers = db.catalog.listTriggers(arena) catch |err| return Database.catalogError(err);
    for (triggers) |own| {
        if (own.action != .function) continue;
        if (!std.mem.eql(u8, own.action.function.name, stmt.name)) continue;
        if (!stmt.is_cascade) {
            const text = "cannot drop function {s}() because other objects depend on it";
            const failed = db.refuse("2BP01", stmt.name, text, .{stmt.name});
            db.detail.explain("trigger {s} on table {s} depends on function {s}()", .{
                own.name, own.table, stmt.name,
            });
            db.detail.suggest("Use DROP ... CASCADE to drop the dependent objects too.", .{});
            return failed;
        }
        db.catalog.dropTrigger(own) catch |err| return Database.catalogError(err);
        const text = "drop cascades to trigger {s} on table {s}";
        try notice.tell(db, text, .{ own.name, own.table });
    }
    db.catalog.dropFunction(stmt.name, false) catch |err| return Database.catalogError(err);
}

fn signOf(
    arena: Allocator,
    name: []const u8,
    parameters: []const ast.FunctionParam,
) Allocator.Error![]const u8 {
    const own = try arena.alloc(stored_function.Parameter, parameters.len);
    for (own, parameters) |*to, *from| to.* = .{
        .name = "",
        .type = .fromAst(from.type.data_type, from.type.modifier),
    };
    return plpgsql.signOf(arena, name, own);
}

// ── Triggers ──

fn createTrigger(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateTriggerStmt,
) EngineError!void {
    try trigger.check(db, arena, stmt);
    db.catalog.createTrigger(stmt) catch |err| switch (err) {
        error.TableAlreadyExists => {
            const text = "trigger \"{s}\" for relation \"{s}\" already exists";
            return db.refuse("42710", stmt.name, text, .{ stmt.name, stmt.table_name });
        },
        else => return Database.catalogError(err),
    };
}

/// The trigger that a statement names, or null if there is none. A statement of older versions does
/// not say the table, which is no question as long as one table has a trigger with the name.
fn find(
    db: *Database,
    arena: Allocator,
    name: []const u8,
    table: ?[]const u8,
) EngineError!?*const StoredTrigger {
    const catalog = &db.catalog;
    if (table) |own| return catalog.findTrigger(arena, own, name) catch |err|
        return Database.catalogError(err);
    var found: ?*const StoredTrigger = null;
    const all = catalog.listTriggers(arena) catch |err| return Database.catalogError(err);
    for (all) |own| {
        if (!std.mem.eql(u8, own.name, name)) continue;
        if (found != null) {
            const text = "more than one table has a trigger \"{s}\": say which with ON";
            return db.refuse("42725", name, text, .{name});
        }
        found = own;
    }
    return found;
}

fn noTrigger(db: *Database, name: []const u8, table: ?[]const u8) EngineError {
    const own = table orelse return db.noObject("42704", "trigger", name);
    const text = "trigger \"{s}\" for table \"{s}\" does not exist";
    return db.refuse("42704", name, text, .{ name, own });
}

fn dropTrigger(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.DropTriggerStmt,
) EngineError!void {
    if (stmt.table_name) |table| if (!stmt.if_exists) {
        const info = try db.openTable(table);
        info.deinit(db.allocator);
    };
    const found = try find(db, arena, stmt.name, stmt.table_name) orelse {
        if (!stmt.if_exists) return noTrigger(db, stmt.name, stmt.table_name);
        const text = "trigger \"{s}\" for relation \"{s}\" does not exist, skipping";
        return notice.tell(db, text, .{ stmt.name, stmt.table_name orelse "" });
    };
    db.catalog.dropTrigger(found) catch |err| return Database.catalogError(err);
}

fn alterTrigger(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.AlterTriggerStmt,
) EngineError!void {
    const found = try find(db, arena, stmt.name, stmt.table_name) orelse
        return noTrigger(db, stmt.name, stmt.table_name);
    try setEnabled(db, found, stmt.enable);
}

/// ALTER TABLE ... ENABLE or DISABLE TRIGGER. Without a name, for all of them.
pub fn enableTriggers(
    db: *Database,
    arena: Allocator,
    table: []const u8,
    name: ?[]const u8,
    is_enabled: bool,
) EngineError!void {
    const own = db.catalog.triggersOf(arena, table) catch |err| return Database.catalogError(err);
    var is_found = false;
    for (own) |each| {
        if (name) |wanted| if (!std.mem.eql(u8, wanted, each.name)) continue;
        is_found = true;
        try setEnabled(db, each, is_enabled);
    }
    if (name != null and !is_found) return noTrigger(db, name.?, table);
}

fn setEnabled(db: *Database, found: *const StoredTrigger, is_enabled: bool) EngineError!void {
    if (found.is_enabled == is_enabled) return;
    var changed = found.*;
    changed.is_enabled = is_enabled;
    const catalog = &db.catalog;
    catalog.dropTrigger(found) catch |err| return Database.catalogError(err);
    catalog.putTrigger(&changed) catch |err| return Database.catalogError(err);
}

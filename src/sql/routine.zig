//! CREATE and DROP for functions and triggers.

const std = @import("std");
const Allocator = std.mem.Allocator;

const alter_function = @import("alter_function.zig");
const WrongCall = @import("analyzer.zig").WrongCall;
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const TypeModifier = @import("catalog.zig").TypeModifier;
const default_privilege = @import("default_privilege.zig");
const Dependents = @import("dependents.zig").Dependents;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const enum_type = @import("enum_type.zig");
const executor = @import("executor.zig");
const extension = @import("extension.zig");
const Value = executor.Value;
const materialized_view = @import("materialized_view.zig");
const notice = @import("notice.zig");
const plpgsql = @import("plpgsql.zig");
const partition_trigger = @import("partition_trigger.zig");
const relation = @import("relation.zig");
const schema = @import("schema.zig");
const sql_function = @import("sql_function.zig");
const stored_function = @import("stored_function.zig");
const StoredFunction = stored_function.StoredFunction;
const stored_text = @import("stored_text.zig");
const StoredTrigger = @import("stored_trigger.zig").StoredTrigger;
const stored_time = @import("stored_time.zig");
const trigger = @import("trigger.zig");

pub fn execute(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.Stmt,
) EngineError!engine.QueryResult {
    try db.checkWriteAllowed();
    switch (stmt.*) {
        .create_function => |*create| {
            try createFunction(db, arena.allocator(), create);
            const is_procedure = create.is_procedure;
            return .{ .message = if (is_procedure) "CREATE PROCEDURE" else "CREATE FUNCTION" };
        },
        .drop_function => |*drop| {
            try dropFunction(db, arena, drop);
            return .{ .message = switch (drop.kind) {
                .function => "DROP FUNCTION",
                .procedure => "DROP PROCEDURE",
                .routine => "DROP ROUTINE",
            } };
        },
        .alter_function => |*alter| {
            try alter_function.execute(db, arena, alter);
            return .{ .message = switch (alter.kind) {
                .function => "ALTER FUNCTION",
                .procedure => "ALTER PROCEDURE",
                .routine => "ALTER ROUTINE",
            } };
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
        else => unreachable, // SAFETY: `Database` calls this for these six.
    }
}

// ── Functions ──

fn createFunction(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.CreateFunctionStmt,
) EngineError!void {
    const function: *const StoredFunction = try stored_function.ofStatement(arena, stmt);
    try checkNames(db, function.declared);
    if (stmt.or_replace) try checkReplaced(db, function);
    // The files of pg_dump and `.dump` switch it off: a body can name tables that come later.
    const is_checked = std.mem.eql(u8, db.config.get("check_function_bodies").?, "on");
    switch (function.language) {
        .unknown => {
            const text = "language \"{s}\" does not exist";
            return db.refuse("42704", stmt.language, text, .{stmt.language});
        },
        .plpgsql => if (is_checked) try plpgsql.check(db, function),
        .sql => {
            if (function.result.kind == .trigger) {
                const text = "SQL functions cannot return type trigger";
                return db.refuse("42P13", "", text, .{});
            }
            if (!is_checked) {
                // A call says what is wrong with it.
            } else if (function.has_statements) {
                try plpgsql.check(db, function);
            } else sql_function.check(db.allocator, &db.catalog, function) catch |err|
                switch (err) {
                    error.OutOfMemory => return EngineError.OutOfMemory,
                    error.ParseFailed => return EngineError.ParseError,
                    error.UnknownParameter => return EngineError.UnboundParameter,
                };
            if (is_checked and !function.has_statements) {
                const text = try sql_function.queryText(arena, function.body);
                try plpgsql.checkCount(db, function, text);
            }
        },
    }
    const of_extension = extension.findFunction(&db.catalog, stmt.name) catch |err|
        return Database.catalogError(err);
    if (of_extension != null) return nameIsTaken(db, stmt.name);
    const is_new = !(db.catalog.hasEntry(.function, stmt.name) catch |err|
        return Database.catalogError(err));
    db.catalog.createFunction(stmt) catch |err| return switch (err) {
        error.TableAlreadyExists => exists: {
            const old = db.catalog.getFunction(stmt.name) catch |failed| {
                return Database.catalogError(failed);
            };
            const has_same_types = hasTypes(old.arguments(), function.arguments());
            if (!has_same_types) break :exists refuseSecond(db, function);
            break :exists nameIsTaken(db, stmt.name);
        },
        else => Database.catalogError(err),
    };
    if (is_new) try default_privilege.apply(db, &.{ .kind = .function, .name = stmt.name });
}

/// The functions that take or give values of a type, which the rows of a table are too, while the
/// type gets another name. As in PostgreSQL, their bodies keep the old one.
pub const Renaming = struct {
    db: *Database,
    functions: []StoredFunction,
    old_name: []const u8,

    /// Reads them. The new name does not have to be there yet.
    pub fn of(
        db: *Database,
        arena: *ast.AstArena,
        old_name: []const u8,
        new_name: []const u8,
    ) EngineError!Renaming {
        const gpa = arena.allocator();
        var functions: std.ArrayList(StoredFunction) = .empty;
        const names = db.catalog.listFunctions(gpa) catch |err| return Database.catalogError(err);
        for (names) |name| {
            const function = db.catalog.getFunction(name) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => continue, // A damaged one says nothing of its types.
            };
            if (!hasType(function, old_name)) continue;
            var own = function.*;
            const declared = try gpa.dupe(stored_function.Parameter, own.declared);
            for (declared) |*parameter| {
                if (parameter.default_sql.len == 0) continue;
                const text: stored_text.StoredText = .{
                    .sql = parameter.default_sql,
                    .is_expression = true,
                    .owner = .{ .function = name },
                };
                const changed = try enum_type.renamedIn(db, arena, &text, old_name, new_name);
                parameter.default_sql = changed orelse continue;
            }
            own.declared = declared;
            try functions.append(gpa, own);
        }
        return .{ .db = db, .functions = functions.items, .old_name = old_name };
    }

    fn hasType(function: *const StoredFunction, name: []const u8) bool {
        for (function.declared) |*parameter| {
            if (std.mem.eql(u8, parameter.type.modifier.typeName(), name)) return true;
        }
        return switch (function.result.kind) {
            .row => |own| std.mem.eql(u8, own, name),
            .value => |own| std.mem.eql(u8, own.modifier.typeName(), name),
            .record, .nothing, .trigger => false,
        };
    }

    /// Stores them, once the type has its new name.
    pub fn finish(self: *const Renaming, new_name: []const u8) EngineError!void {
        if (self.functions.len == 0) return;
        const own = &self.db.catalog;
        var renamed: TypeModifier = .{};
        own.addOwnType(&renamed, new_name) catch |err| return Database.catalogError(err);
        for (self.functions) |*function| {
            for (@constCast(function.declared)) |*parameter| { // From `of`.
                self.rename(&parameter.type.modifier, &renamed);
            }
            switch (function.result.kind) {
                .row => |*row| if (std.mem.eql(u8, row.*, self.old_name)) {
                    row.* = new_name;
                },
                .value => |*value| self.rename(&value.modifier, &renamed),
                .record, .nothing, .trigger => {},
            }
            own.storeFunction(function) catch |err| return Database.catalogError(err);
        }
    }

    fn rename(
        self: *const Renaming,
        modifier: *TypeModifier,
        renamed: *const TypeModifier,
    ) void {
        if (std.mem.eql(u8, modifier.typeName(), self.old_name)) modifier.setOwn(renamed);
    }
};

fn nameIsTaken(db: *Database, name: []const u8) EngineError {
    const text = "function \"{s}\" already exists with same argument types";
    return db.refuse("42723", name, text, .{name});
}

/// Two parameters have the same name. An input and an output can, as in PostgreSQL.
fn checkNames(db: *Database, parameters: []const stored_function.Parameter) EngineError!void {
    for (parameters, 0..) |*own, i| {
        if (own.name.len == 0) continue;
        for (parameters[0..i]) |*before| {
            const are_inputs = own.mode.isInput() and before.mode.isInput();
            const are_outputs = own.mode.isOutput() and before.mode.isOutput();
            if (!are_inputs and !are_outputs) continue;
            if (!std.ascii.eqlIgnoreCase(own.name, before.name)) continue;
            const text = "parameter name \"{s}\" used more than once";
            return db.refuse("42P13", "", text, .{own.name});
        }
    }
}

/// A function that is replaced has to take and give the same as before.
fn checkReplaced(db: *Database, new: *const StoredFunction) EngineError!void {
    const old = db.catalog.getFunction(new.name) catch |err| return switch (err) {
        error.TypeNotFound => {},
        else => Database.catalogError(err),
    };
    if (old.is_procedure != new.is_procedure) {
        const failed = db.refuse("42809", "", "cannot change routine kind", .{});
        db.detail.explain("\"{s}\" is a {t}.", .{ new.name, kindOf(old) });
        return failed;
    }
    const failed = if (!hasTypes(old.arguments(), new.arguments()))
        refuseSecond(db, new)
    else if (new.is_procedure and old.result.kind != .nothing and new.result.kind == .nothing or
        new.is_procedure and old.result.kind == .nothing and new.result.kind != .nothing)
        db.refuse("42P13", "", "cannot change whether a procedure has output parameters", .{})
    else if (!hasSameResult(old, new))
        db.refuse("42P13", "", "cannot change return type of existing function", .{})
    else for (old.parameters, new.parameters) |*from, *to| {
        if (from.name.len == 0 or std.mem.eql(u8, from.name, to.name)) continue;
        const text = "cannot change name of input parameter \"{s}\"";
        break db.refuse("42P13", "", text, .{from.name});
    } else return;
    const word = if (new.is_procedure) "PROCEDURE" else "FUNCTION";
    db.detail.suggest("Use DROP {s} {s} first.", .{ word, new.name });
    return failed;
}

fn kindOf(function: *const StoredFunction) ast.RoutineKind {
    return if (function.is_procedure) .procedure else .function;
}

fn hasSameResult(old: *const StoredFunction, new: *const StoredFunction) bool {
    if (old.result.is_set != new.result.is_set) return false;
    if (old.outputs.len != new.outputs.len) return false;
    for (old.outputs, new.outputs) |*from, *to| {
        const is_same = std.mem.eql(u8, from.name, to.name) and std.meta.eql(from.type, to.type);
        if (!is_same) return false;
    }
    return switch (new.result.kind) {
        .value => |target| old.result.kind == .value and
            std.meta.eql(old.result.kind.value, target),
        .row => |table| old.result.kind == .row and std.mem.eql(u8, old.result.kind.row, table),
        .record, .nothing, .trigger => |_, tag| old.result.kind == tag,
    };
}

fn refuseSecond(db: *Database, new: *const StoredFunction) EngineError {
    const text = "{t} \"{s}\" already exists with other parameters, and a name can have one " ++
        "function only";
    return db.refuse("0A000", new.name, text, .{ kindOf(new), new.name });
}

/// Whether the parameters of a function have the types of others.
fn hasTypes(
    parameters: []const stored_function.Parameter,
    wanted: []const stored_function.Parameter,
) bool {
    if (parameters.len != wanted.len) return false;
    return for (parameters, wanted) |*own, *parameter| {
        if (!std.meta.eql(own.type, parameter.type)) break false;
    } else true;
}

pub fn dropFunction(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.DropFunctionStmt,
) EngineError!void {
    const gpa = arena.allocator();
    const wanted: Wanted = .{ .kind = stmt.kind, .name = stmt.name, .parameters = stmt.parameters };
    if (!try wanted.isThere(db, gpa)) {
        const sign, const kind = .{ try wanted.sign(gpa), wanted.shownKind() };
        if (!stmt.if_exists) return wanted.refuse(db, gpa);
        return notice.skip(db, "00000", "{t} {s} does not exist", .{ kind, sign });
    }
    const function = db.catalog.getFunction(stmt.name) catch |err|
        return Database.catalogError(err);
    const sign = try plpgsql.signOf(gpa, function.name, function.arguments());
    var others: Dependents = .{ .db = db, .arena = arena };
    const triggers = db.catalog.listTriggers(gpa) catch |err| return Database.catalogError(err);
    for (triggers) |own| {
        if (own.action != .function) continue;
        if (!std.mem.eql(u8, own.action.function.name, stmt.name)) continue;
        try others.addText(.{ .trigger = own }, sign);
    }
    // Nothing calls it if there is a function of Silica with its name.
    if (!executor.isBuiltin(stmt.name)) try others.addCallsOf(stmt.name, sign);
    const kind = if (function.is_procedure) "procedure" else "function";
    try others.dropOrRefuse(kind, &.{sign}, stmt.is_cascade);
    db.catalog.dropFunction(stmt.name, false) catch |err| return Database.catalogError(err);
}

fn isOfKind(function: *const StoredFunction, kind: ast.RoutineKind) bool {
    return kind == .routine or kind == kindOf(function);
}

/// The function that DROP or COMMENT ON names.
const Wanted = struct {
    kind: ast.RoutineKind,
    name: []const u8,
    /// Null if the statement has none.
    parameters: ?[]const ast.FunctionParam,

    /// Whether there is a function of this kind with these parameters. The statement can leave out
    /// those of a procedure that are only OUT.
    fn isThere(self: *const Wanted, db: *Database, arena: Allocator) EngineError!bool {
        const function = db.catalog.getFunction(self.name) catch |err| switch (err) {
            error.TypeNotFound => return false,
            else => return Database.catalogError(err),
        };
        if (!isOfKind(function, self.kind)) return false;
        if (self.parameters == null) return true;
        const has_outputs = function.is_procedure;
        if (hasTypes(function.arguments(), try self.typesOf(arena, has_outputs))) return true;
        return hasTypes(function.parameters, try self.typesOf(arena, false));
    }

    fn typesOf(
        self: *const Wanted,
        arena: Allocator,
        has_outputs: bool,
    ) Allocator.Error![]const stored_function.Parameter {
        var types: std.ArrayList(stored_function.Parameter) = .empty;
        for (self.parameters orelse &.{}) |*parameter| {
            if (!has_outputs and !parameter.mode.isInput()) continue;
            const target: cast.Target = .fromAst(parameter.type.data_type, parameter.type.modifier);
            try types.append(arena, .{ .name = "", .type = target });
        }
        return types.items;
    }

    fn shownKind(self: *const Wanted) ast.RoutineKind {
        return if (self.kind == .procedure) .procedure else .function;
    }

    fn sign(self: *const Wanted, arena: Allocator) Allocator.Error![]const u8 {
        const types = try self.typesOf(arena, self.kind == .procedure);
        return plpgsql.signOf(arena, schema.asked(self.name), types);
    }

    fn refuse(self: *const Wanted, db: *Database, arena: Allocator) EngineError {
        const kind = self.shownKind();
        if (self.parameters == null) {
            const text = "could not find a {t} named \"{s}\"";
            return db.refuse("42883", self.name, text, .{ kind, schema.asked(self.name) });
        }
        const sign_text = try self.sign(arena);
        const other: Wanted = .{
            .kind = if (kind == .function) .procedure else .function,
            .name = self.name,
            .parameters = self.parameters,
        };
        if (try other.isThere(db, arena)) {
            return db.refuse("42809", self.name, "{s} is not a {t}", .{ sign_text, kind });
        }
        return db.refuse("42883", self.name, "{t} {s} does not exist", .{ kind, sign_text });
    }
};

/// For COMMENT ON.
pub fn checkThere(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.CommentStmt,
) EngineError!void {
    const kind: ast.RoutineKind = switch (stmt.kind) {
        .function => .function,
        .procedure => .procedure,
        else => .routine,
    };
    return checkNamed(db, arena, kind, stmt.name, stmt.parameters);
}

/// `parameters` is null if the statement has none.
pub fn checkNamed(
    db: *Database,
    arena: Allocator,
    kind: ast.RoutineKind,
    name: []const u8,
    parameters: ?[]const ast.FunctionParam,
) EngineError!void {
    const wanted: Wanted = .{ .kind = kind, .name = name, .parameters = parameters };
    if (!try wanted.isThere(db, arena)) return wanted.refuse(db, arena);
}

/// Whether ALTER ... OWNER TO names something that is there.
pub fn isThere(db: *Database, stmt: *const ast.AlterOwnerStmt) EngineError!bool {
    const kind: ast.RoutineKind = switch (stmt.kind) {
        .function => .function,
        .procedure => .procedure,
        else => .routine,
    };
    const is_there = if (db.catalog.getFunction(stmt.name)) |function|
        isOfKind(function, kind)
    else |err| switch (err) {
        error.TypeNotFound => false,
        else => return Database.catalogError(err),
    };
    if (is_there or stmt.if_exists) return is_there;
    const err = EngineError.TableNotFound;
    const text = "{t} \"{s}\" does not exist";
    return db.failAs("42883", err, stmt.name, text, .{ kind, schema.asked(stmt.name) });
}

/// CALL. The result has a row if the procedure has parameters with OUT.
pub fn call(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.CallStmt,
) EngineError!engine.QueryResult {
    const procedure = try procedureCalled(db, stmt);
    const values = try readArguments(db, arena, procedure, stmt.args);
    const outputs = try plpgsql.callProcedure(db, arena, procedure, values, .of(db));
    if (outputs.len == 0) return .{ .message = "CALL" };

    const gpa = db.allocator;
    const names = try arena.alloc([]const u8, outputs.len);
    for (names, procedure.outputs, 1..) |*name, *output, number| {
        name.* = output.name;
        if (name.len == 0) name.* = try std.fmt.allocPrint(arena, "column{d}", .{number});
    }
    var table: Database.OwnedTable = try .init(gpa, names);
    errdefer table.deinit();
    try table.appendValues(outputs);
    return table.toResult("CALL");
}

pub fn procedureCalled(
    db: *Database,
    stmt: *const ast.CallStmt,
) EngineError!*const StoredFunction {
    const name = stmt.name;
    const function = db.catalog.getFunction(name) catch |err| switch (err) {
        error.TypeNotFound => return refuseCall(db, stmt),
        else => return Database.catalogError(err),
    };
    if (!function.is_procedure) {
        return db.refuse("42809", name, "{s} is not a procedure: use SELECT", .{name});
    }
    return if (function.takesCount(stmt.args.len)) function else refuseCall(db, stmt);
}

fn refuseCall(db: *Database, stmt: *const ast.CallStmt) EngineError {
    const wrong: WrongCall = .{ .is_procedure = true, .name = stmt.name, .args = stmt.args };
    return db.refuseCall(&wrong, stmt.name, .{ .stmt = .{ .call = stmt.* } });
}

/// The values of the arguments that the procedure reads. The others are only OUT.
pub fn readArguments(
    db: *Database,
    arena: Allocator,
    procedure: *const StoredFunction,
    arguments: []const *const ast.Expr,
) EngineError![]const Value {
    var inputs: std.ArrayList(*const ast.Expr) = .empty;
    const count = @min(arguments.len, procedure.declared.len);
    for (arguments[0..count], procedure.declared[0..count]) |argument, *parameter| {
        if (parameter.mode.isInput()) try inputs.append(arena, argument);
    }
    return sql_function.readArguments(
        db.io,
        arena,
        &db.catalog,
        procedure,
        inputs.items,
        &no_columns,
    ) catch |err| engine.evalError(err);
}

const no_columns: executor.Row = .{
    .columns = &.{},
    .values = &.{},
    .allocator = Allocator.failing,
};

// ── Triggers ──

fn createTrigger(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateTriggerStmt,
) EngineError!void {
    try materialized_view.checkName(db, stmt.table_name, .trigger);
    try trigger.check(db, arena, stmt);
    var settled = stmt.*;
    settled.when_condition_sql = try stored_time.settledWhen(db, arena, stmt);
    const gpa = arena.allocator();
    try partition_trigger.checkName(db, gpa, stmt.table_name, stmt.name, stmt.level);
    db.catalog.createTrigger(&settled) catch |err| switch (err) {
        error.TableAlreadyExists => {
            return partition_trigger.isTaken(db, stmt.table_name, stmt.name);
        },
        else => return Database.catalogError(err),
    };
}

/// The trigger that a statement names, or null if there is none. A statement of older versions does
/// not say the table, which is no question as long as one table has a trigger with the name.
pub fn findTrigger(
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
    return db.refuse("42704", name, text, .{ name, schema.ownName(own) });
}

fn dropTrigger(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.DropTriggerStmt,
) EngineError!void {
    if (stmt.table_name) |table| {
        if (stmt.if_exists and try relation.kindOf(db, table) == null) {
            return schema.tellMissing(db, "relation", table);
        }
        if (!stmt.if_exists) {
            const info = try db.openTable(table);
            info.deinit(db.allocator);
        }
    }
    const found = try findTrigger(db, arena, stmt.name, stmt.table_name) orelse {
        if (stmt.table_name) |table| {
            const of_parent = try partition_trigger.inherited(db, arena, table, stmt.name);
            if (of_parent != null) {
                return partition_trigger.refuseDrop(db, arena, table, stmt.name);
            }
        }
        if (!stmt.if_exists) return noTrigger(db, stmt.name, stmt.table_name);
        const text = "trigger \"{s}\" for relation \"{s}\" does not exist";
        const table = schema.ownName(stmt.table_name orelse "");
        return notice.skip(db, "00000", text, .{ stmt.name, table });
    };
    db.catalog.dropTrigger(found) catch |err| return Database.catalogError(err);
}

fn alterTrigger(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.AlterTriggerStmt,
) EngineError!void {
    const found = try findTrigger(db, arena, stmt.name, stmt.table_name) orelse {
        const table = stmt.table_name orelse return noTrigger(db, stmt.name, null);
        return enableTriggers(db, arena, table, stmt.name, stmt.enable);
    };
    try enableTriggers(db, arena, found.table, stmt.name, stmt.enable);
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
    var is_found = try partition_trigger.enable(db, arena, table, name, is_enabled);
    for (own) |each| {
        if (name) |wanted| if (!std.mem.eql(u8, wanted, each.name)) continue;
        is_found = true;
        try setEnabled(db, each, is_enabled);
        const is_for_rows = is_enabled and each.level == .row;
        if (is_for_rows) try partition_trigger.enableBelow(db, arena, table, &.{each.name});
    }
    if (name != null and !is_found) return noTrigger(db, name.?, table);
}

fn setEnabled(db: *Database, found: *const StoredTrigger, is_enabled: bool) EngineError!void {
    if (found.is_enabled == is_enabled) return;
    var changed = found.*;
    changed.is_enabled = is_enabled;
    db.catalog.changeTrigger(found, &changed) catch |err| return Database.catalogError(err);
}

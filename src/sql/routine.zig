//! CREATE and DROP for functions and triggers.

const std = @import("std");
const Allocator = std.mem.Allocator;

const alter_function = @import("alter_function.zig");
const WrongCall = @import("analyzer.zig").WrongCall;
const ast = @import("ast.zig");
const call_failure = @import("call_failure.zig");
const cast = @import("cast.zig");
const TypeModifier = @import("catalog.zig").TypeModifier;
const constraint_mod = @import("constraint.zig");
const default_privilege = @import("default_privilege.zig");
const Dependents = @import("dependents.zig").Dependents;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const enum_type = @import("enum_type.zig");
const executor = @import("executor.zig");
const extension = @import("extension.zig");
const function_list = @import("function_list.zig");
const Value = executor.Value;
const materialized_view = @import("materialized_view.zig");
const notice = @import("notice.zig");
const plpgsql = @import("plpgsql.zig");
const overload = @import("overload.zig");
const object_names = @import("object_names.zig");
const own_aggregate = @import("own_aggregate.zig");
const own_cast = @import("own_cast.zig");
const own_function = @import("own_function.zig");
const own_setting = @import("own_setting.zig");
const polymorphic = @import("polymorphic.zig");
const partition_trigger = @import("partition_trigger.zig");
const relation = @import("relation.zig");
const schema = @import("schema.zig");
const sql_function = @import("sql_function.zig");
const stored_function = @import("stored_function.zig");
const StoredFunction = stored_function.StoredFunction;
const stored_text = @import("stored_text.zig");
const system_types = @import("system_types.zig");
const StoredTrigger = @import("stored_trigger.zig").StoredTrigger;
const stored_time = @import("stored_time.zig");
const trigger = @import("trigger.zig");
const typing = @import("typing.zig");

pub fn execute(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.Stmt,
) EngineError!engine.QueryResult {
    switch (stmt.*) {
        .create_function => |*create| {
            try createFunction(db, arena, create);
            return .{ .message = if (create.aggregate != null)
                "CREATE AGGREGATE"
            else if (create.is_procedure)
                "CREATE PROCEDURE"
            else
                "CREATE FUNCTION" };
        },
        .drop_function => |*drop| {
            try dropFunction(db, arena, drop);
            return .{ .message = switch (drop.kind) {
                .function => "DROP FUNCTION",
                .procedure => "DROP PROCEDURE",
                .aggregate => "DROP AGGREGATE",
                .routine => "DROP ROUTINE",
            } };
        },
        .alter_function => |*alter| {
            try alter_function.execute(db, arena, alter);
            return .{ .message = switch (alter.kind) {
                .function => "ALTER FUNCTION",
                .procedure => "ALTER PROCEDURE",
                .aggregate => "ALTER AGGREGATE",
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
    tree: *ast.AstArena,
    stmt: *const ast.CreateFunctionStmt,
) EngineError!void {
    const arena = tree.allocator();
    const function: *const StoredFunction = if (stmt.aggregate != null)
        try own_aggregate.define(db, tree, stmt)
    else
        try stored_function.ofStatement(
            arena,
            stmt,
            try own_setting.changed(db, arena, &.{}, stmt.settings),
        );
    try checkNames(db, function.declared);
    const others = overload.all(&db.catalog, arena, stmt.name) catch |err|
        return Database.catalogError(err);
    const old = overload.withTypes(others, function.parameters);
    if (old) |same| if (stmt.or_replace) try checkReplaced(db, arena, same, function);
    if (polymorphic.unknownResult(function)) |kind| {
        const err = db.refuse("42P13", "", "cannot determine result data type", .{});
        db.detail.explain("{f}", .{polymorphic.Unknown{ .kind = kind }});
        return err;
    }
    // The files of pg_dump and `.dump` switch it off: a body can name tables that come later.
    const is_checked = std.mem.eql(u8, db.config.get("check_function_bodies").?, "on");
    if (stmt.aggregate == null) {
        // The body has to fit to what the settings say, and to nothing if nobody looks at it.
        const settings = if (is_checked) function.settings else &.{};
        const outer = try db.enterSettings(settings);
        defer db.leaveCall(outer);
        try checkBody(db, arena, try stored_function.withExample(arena, function), is_checked);
    }
    const of_extension = extension.findFunction(&db.catalog, stmt.name) catch |err|
        return Database.catalogError(err);
    if (of_extension != null) return nameIsTaken(db, stmt.name);
    var own = function.*;
    if (old) |same| {
        if (!stmt.or_replace) return nameIsTaken(db, stmt.name);
        own.name = same.name;
    } else own.name = overload.freeName(&db.catalog, arena, stmt.name) catch |err|
        return Database.catalogError(err);
    db.catalog.storeFunction(&own) catch |err| return Database.catalogError(err);
    try warnOfBuiltin(db, arena, &own);
    if (old == null) try default_privilege.apply(db, &.{ .kind = .function, .name = own.name });
}

/// A call means the function that every database has, whatever the arguments are. In PostgreSQL it
/// means the one that takes them better, which is never this one if both take the same.
pub fn warnOfBuiltin(
    db: *Database,
    arena: Allocator,
    function: *const StoredFunction,
) Allocator.Error!void {
    const place = schema.split(overload.nameOf(function.name));
    const is_called = !function.is_procedure and function.result.kind != .trigger;
    if (!is_called or !own_function.isBuiltin(place.own)) return;
    const types = try arena.alloc(?u32, function.parameters.len);
    for (types, function.parameters) |*to, *parameter| {
        to.* = system_types.numberOf(parameter.type);
    }
    var listed = function_list.named(place.own);
    while (listed.next()) |found| if (found.takesTypes(types)) return;
    const text = "a call of \"{s}\" means the function of every database that has the name";
    const is_public = place.isIn(schema.public);
    try db.addNotice(&.{
        .level = .warning,
        .sqlstate = "01000".*,
        .message = try std.fmt.allocPrint(arena, text, .{place.own}),
        .hint = if (is_public)
            "Give the function another name."
        else
            "Give the function another name, or write its schema before the name in each call.",
    });
}

fn checkBody(
    db: *Database,
    arena: Allocator,
    function: *const StoredFunction,
    is_checked: bool,
) EngineError!void {
    switch (function.language) {
        .unknown => {
            const text = "language \"{s}\" does not exist";
            const language = function.language_name;
            return db.refuse("42704", language, text, .{language});
        },
        .plpgsql => if (is_checked) try plpgsql.check(db, function),
        .sql => {
            if (function.result.kind == .trigger) {
                const text = "SQL functions cannot return type trigger";
                return db.refuse("42P13", "", text, .{});
            }
            for (function.parameters) |*parameter| if (parameter.type.isAnyRow()) {
                const text = "SQL functions cannot have arguments of type record";
                return db.refuse("42P13", "", text, .{});
            };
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
}

/// The functions that take or give values of a type, which the rows of a table are too, and its
/// casts, while the type gets another name. As in PostgreSQL, their bodies keep the old one.
pub const Renaming = struct {
    db: *Database,
    functions: []StoredFunction,
    casts: own_cast.Renaming,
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
        return .{
            .db = db,
            .functions = functions.items,
            .casts = try .of(db, gpa, old_name),
            .old_name = old_name,
        };
    }

    fn hasType(function: *const StoredFunction, name: []const u8) bool {
        if (function.aggregate) |*own| {
            if (std.mem.eql(u8, own.state.modifier.typeName(), name)) return true;
        }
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
        if (self.functions.len == 0 and self.casts.casts.len == 0) return;
        const own = &self.db.catalog;
        var renamed: TypeModifier = .{};
        own.addOwnType(&renamed, new_name) catch |err| return Database.catalogError(err);
        try self.casts.finish(&renamed);
        for (self.functions) |*function| {
            for (@constCast(function.declared)) |*parameter| { // From `of`.
                self.rename(&parameter.type.modifier, &renamed);
            }
            if (function.aggregate) |*aggregate| self.rename(&aggregate.state.modifier, &renamed);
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

/// A function that is replaced has to give the same as before.
fn checkReplaced(
    db: *Database,
    arena: Allocator,
    old: *const StoredFunction,
    new: *const StoredFunction,
) EngineError!void {
    if (kindOf(old) != kindOf(new)) {
        const failed = db.refuse("42809", "", "cannot change routine kind", .{});
        const kind = switch (kindOf(old)) {
            .aggregate => "an aggregate function",
            .procedure => "a procedure",
            .function, .routine => "a function",
        };
        db.detail.explain("\"{s}\" is {s}.", .{ schema.ownName(new.name), kind });
        return failed;
    }
    const gives_other = (old.result.kind == .nothing) != (new.result.kind == .nothing);
    const failed = if (new.is_procedure and gives_other)
        db.refuse("42P13", "", "cannot change whether a procedure has output parameters", .{})
    else if (!hasSameResult(old, new))
        db.refuse("42P13", "", "cannot change return type of existing function", .{})
    else for (old.parameters, new.parameters) |*from, *to| {
        if (from.name.len == 0 or std.mem.eql(u8, from.name, to.name)) continue;
        const text = "cannot change name of input parameter \"{s}\"";
        break db.refuse("42P13", "", text, .{from.name});
    } else return;
    const word = switch (kindOf(new)) {
        .procedure => "PROCEDURE",
        .aggregate => "AGGREGATE",
        .function, .routine => "FUNCTION",
    };
    const sign = try plpgsql.signOf(arena, new.name, new.parameters);
    db.detail.suggest("Use DROP {s} {s} first.", .{ word, sign });
    return failed;
}

fn kindOf(function: *const StoredFunction) ast.RoutineKind {
    if (function.aggregate != null) return .aggregate;
    return if (function.is_procedure) .procedure else .function;
}

fn hasSameResult(old: *const StoredFunction, new: *const StoredFunction) bool {
    if (old.result.is_set != new.result.is_set) return false;
    // The only output of a function is its result, and its name does not matter, as in PostgreSQL.
    const are_rows = new.is_procedure or old.outputs.len > 1 or new.outputs.len > 1;
    if (are_rows and old.outputs.len != new.outputs.len) return false;
    if (are_rows) for (old.outputs, new.outputs) |*from, *to| {
        const is_same = std.mem.eql(u8, from.name, to.name) and std.meta.eql(from.type, to.type);
        if (!is_same) return false;
    };
    return switch (new.result.kind) {
        .value => |target| old.result.kind == .value and
            std.meta.eql(old.result.kind.value, target),
        .row => |table| old.result.kind == .row and std.mem.eql(u8, old.result.kind.row, table),
        .record, .nothing, .trigger => |_, tag| old.result.kind == tag,
    };
}

pub fn dropFunction(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.DropFunctionStmt,
) EngineError!void {
    const gpa = arena.allocator();
    var functions: std.ArrayList(*const StoredFunction) = .empty;
    var names: std.ArrayList([]const u8) = .empty;
    for (stmt.functions) |*own| {
        const wanted: Wanted = .{
            .kind = stmt.kind,
            .name = own.name,
            .parameters = own.parameters,
            .is_exact = own.is_exact,
        };
        const function = try wanted.find(db, gpa) orelse {
            if (!stmt.if_exists or try wanted.isOtherKind(db, gpa)) return wanted.refuse(db, gpa);
            const args = .{ wanted.shownKind(), try wanted.sign(gpa) };
            try notice.skip(db, "00000", "{t} {s} does not exist", args);
            continue;
        };
        if (stmt.kind == .function and function.aggregate != null) {
            const text = "\"{s}\" is an aggregate function";
            const failed = db.refuse("42809", "", text, .{schema.ownName(own.name)});
            db.detail.suggest("Use DROP AGGREGATE to drop aggregate functions.", .{});
            return failed;
        }
        if (std.mem.findScalar(*const StoredFunction, functions.items, function) != null) continue;
        try functions.append(gpa, function);
        try names.append(gpa, function.name);
    }
    if (functions.items.len == 0) return;
    var others: Dependents = .{ .db = db, .arena = arena, .functions = names.items };
    var signs: std.ArrayList([]const u8) = .empty;
    for (functions.items) |function| {
        const sign = try plpgsql.signOf(gpa, function.name, function.arguments());
        try signs.append(gpa, sign);
        try addUses(db, gpa, &others, function, sign);
    }
    // As in PostgreSQL, also for a procedure.
    try others.dropOrRefuse("function", signs.items, stmt.is_cascade);
    for (names.items) |name| {
        db.catalog.dropFunction(name, false) catch |err| return Database.catalogError(err);
    }
}

fn addUses(
    db: *Database,
    arena: Allocator,
    others: *Dependents,
    function: *const StoredFunction,
    sign: []const u8,
) EngineError!void {
    const name = overload.nameOf(function.name);
    try others.addCastsOf(function.name, sign);
    // A trigger calls the one that takes nothing.
    if (function.parameters.len == 0) {
        const triggers = db.catalog.listTriggers(arena) catch |err|
            return Database.catalogError(err);
        for (triggers) |own| {
            if (own.action != .function) continue;
            if (!std.mem.eql(u8, own.action.function.name, name)) continue;
            try others.addText(.{ .trigger = own }, sign);
        }
    }
    // Nothing calls it if there is a function of Silica with its name.
    if (executor.isBuiltin(name)) return;
    try others.addCallsOf(function.name, sign);
    for (try own_aggregate.callersOf(db, arena, function.name)) |aggregate| {
        try others.addText(.{ .function = aggregate.name }, sign);
        // What calls the aggregate goes too.
        const own_sign = try plpgsql.signOf(arena, aggregate.name, aggregate.arguments());
        try others.addCallsOf(aggregate.name, own_sign);
    }
}

/// As in PostgreSQL, an aggregate is a function too.
fn isOfKind(function: *const StoredFunction, kind: ast.RoutineKind) bool {
    return switch (kind) {
        .routine => true,
        .function => !function.is_procedure,
        .procedure, .aggregate => kind == kindOf(function),
    };
}

/// The function that DROP or COMMENT ON names.
const Wanted = struct {
    kind: ast.RoutineKind,
    name: []const u8,
    /// Null if the statement has none.
    parameters: ?[]const ast.FunctionParam,
    /// `name` is the one in the catalog.
    is_exact: bool = false,

    /// The function of this kind with these parameters. Null if there is none. The statement can
    /// leave out those of a procedure that are only OUT.
    fn find(
        self: *const Wanted,
        db: *Database,
        arena: Allocator,
    ) EngineError!?*const StoredFunction {
        if (self.is_exact) return db.catalog.getFunction(self.name) catch |err| switch (err) {
            error.TypeNotFound => null,
            else => Database.catalogError(err),
        };
        const functions = overload.all(&db.catalog, arena, self.name) catch |err|
            return Database.catalogError(err);
        var found: ?*const StoredFunction = null;
        for (functions) |function| {
            if (!isOfKind(function, self.kind)) continue;
            if (self.parameters != null) {
                if (try self.hasTypesOf(arena, function)) return function;
                continue;
            }
            if (found != null) return self.refuseMany(db);
            found = function;
        }
        return found;
    }

    fn hasTypesOf(
        self: *const Wanted,
        arena: Allocator,
        function: *const StoredFunction,
    ) Allocator.Error!bool {
        const all = try self.typesOf(arena, function.is_procedure);
        if (overload.haveSameTypes(function.arguments(), all)) return true;
        return overload.haveSameTypes(function.parameters, try self.typesOf(arena, false));
    }

    fn refuseMany(self: *const Wanted, db: *Database) EngineError {
        const text = "{t} name \"{s}\" is not unique";
        const args = .{ self.kind, schema.asked(self.name) };
        const err = db.refuse("42725", self.name, text, args);
        db.detail.suggest("Specify the argument list to select the {t} unambiguously.", .{
            self.kind,
        });
        return err;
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
        return if (self.kind == .routine) .function else self.kind;
    }

    /// Whether the name is one of a function that is no aggregate, where an aggregate is wanted.
    fn isOtherKind(self: *const Wanted, db: *Database, arena: Allocator) EngineError!bool {
        if (self.kind != .aggregate) return false;
        return try findNamed(db, arena, .routine, self.name, self.parameters) != null;
    }

    fn sign(self: *const Wanted, arena: Allocator) Allocator.Error![]const u8 {
        const types = try self.typesOf(arena, self.kind == .procedure);
        if (self.kind == .aggregate and types.len == 0) {
            return std.fmt.allocPrint(arena, "{s}(*)", .{schema.asked(self.name)});
        }
        return plpgsql.signOf(arena, schema.asked(self.name), types);
    }

    fn refuse(self: *const Wanted, db: *Database, arena: Allocator) EngineError {
        const kind = self.shownKind();
        if (self.parameters == null) {
            const text = "could not find a {t} named \"{s}\"";
            return db.refuse("42883", self.name, text, .{ kind, schema.asked(self.name) });
        }
        const types = try self.typesOf(arena, self.kind == .procedure);
        const targets = try arena.alloc(cast.Target, types.len);
        for (targets, types) |*to, *own| to.* = own.type;
        const own_name = schema.asked(self.name);
        const wrong: call_failure.Call = .{ .name = own_name, .types = targets };
        if (kind == .aggregate) {
            if (try self.isOtherKind(db, arena)) {
                const text = "function {f} is not an aggregate";
                return db.refuse("42809", self.name, text, .{wrong});
            }
            if (types.len > 0) {
                const text = "aggregate {f} does not exist";
                return db.refuse("42883", self.name, text, .{wrong});
            }
            const text = "aggregate {s} does not exist";
            return db.refuse("42883", self.name, text, .{try self.sign(arena)});
        }
        const other: Wanted = .{
            .kind = if (kind == .function) .procedure else .function,
            .name = self.name,
            .parameters = self.parameters,
        };
        if (try other.find(db, arena) != null) {
            return db.refuse("42809", self.name, "{f} is not a {t}", .{ wrong, kind });
        }
        return db.refuse("42883", self.name, "{t} {f} does not exist", .{ kind, wrong });
    }
};

/// For COMMENT ON. Returns the name in the catalog.
pub fn commented(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.CommentStmt,
) EngineError![]const u8 {
    const kind: ast.RoutineKind = switch (stmt.kind) {
        .function => .function,
        .procedure => .procedure,
        .aggregate => .aggregate,
        else => .routine,
    };
    return (try named(db, arena, kind, stmt.name, stmt.parameters)).name;
}

/// The function that a statement names. `parameters` is null if the statement has none.
pub fn named(
    db: *Database,
    arena: Allocator,
    kind: ast.RoutineKind,
    name: []const u8,
    parameters: ?[]const ast.FunctionParam,
) EngineError!*const StoredFunction {
    const wanted: Wanted = .{ .kind = kind, .name = name, .parameters = parameters };
    return try wanted.find(db, arena) orelse wanted.refuse(db, arena);
}

/// As `named`, for somebody who leaves it to others to say what is wrong. Null if there is none.
pub fn findNamed(
    db: *Database,
    arena: Allocator,
    kind: ast.RoutineKind,
    name: []const u8,
    parameters: ?[]const ast.FunctionParam,
) EngineError!?*const StoredFunction {
    const wanted: Wanted = .{ .kind = kind, .name = name, .parameters = parameters };
    return wanted.find(db, arena);
}

/// The name in the catalog of what ALTER ... OWNER TO names, or null for nothing with IF EXISTS.
pub fn owned(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.AlterOwnerStmt,
) EngineError!?[]const u8 {
    const wanted: Wanted = .{
        .kind = switch (stmt.kind) {
            .function => .function,
            .procedure => .procedure,
            .aggregate => .aggregate,
            else => .routine,
        },
        .name = stmt.name,
        .parameters = stmt.parameters,
    };
    if (try wanted.find(db, arena)) |function| return function.name;
    return if (stmt.if_exists) null else wanted.refuse(db, arena);
}

/// CALL. The result has a row if the procedure has parameters with OUT.
pub fn call(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.CallStmt,
) EngineError!engine.QueryResult {
    const procedure = try procedureCalled(db, stmt, &.{});
    const values = try readArguments(db, arena, procedure, stmt.args);
    const outputs = try plpgsql.callProcedure(db, arena, procedure, values, .of(db));
    if (outputs.len == 0) return .{ .message = "CALL" };

    const gpa = db.allocator;
    const names = try arena.alloc([]const u8, outputs.len);
    const shown = try arena.dupe(Value, outputs);
    for (names, shown, procedure.outputs, 1..) |*name, *value, *output, number| {
        name.* = output.name;
        if (name.len == 0) name.* = try std.fmt.allocPrint(arena, "column{d}", .{number});
        const column: typing.Column = .{ .name = "", .type = output.type };
        value.* = object_names.shown(db, arena, value.*, &column) catch |err|
            return engine.evalError(err);
    }
    var table: Database.OwnedTable = try .init(gpa, names);
    errdefer table.deinit();
    try table.appendValues(shown);
    return table.toResult("CALL");
}

/// `parameters` has the types of `$1` and so on that the arguments can have.
pub fn procedureCalled(
    db: *Database,
    stmt: *const ast.CallStmt,
    parameters: []cast.Target,
) EngineError!*const StoredFunction {
    const name = stmt.name;
    if (stmt.overload == .open) {
        var arena: ast.AstArena = .init(db.allocator);
        defer arena.deinit();
        const found = typing.procedureOf(&arena, db.typeSource(), stmt, parameters) catch |err|
            return db.typingError(err);
        return found orelse refuseCall(db, stmt, false);
    }
    const function = db.catalog.getFunction(stmt.overload.nameFor(name)) catch |err| switch (err) {
        error.TypeNotFound => return refuseCall(db, stmt, false),
        else => return Database.catalogError(err),
    };
    if (!function.takesCount(stmt.args.len)) return refuseCall(db, stmt, false);
    return if (function.is_procedure) function else refuseCall(db, stmt, true);
}

fn refuseCall(db: *Database, stmt: *const ast.CallStmt, is_function: bool) EngineError {
    const wrong: WrongCall = .{
        .is_procedure = true,
        .is_other_kind = is_function or own_function.isBuiltin(stmt.name),
        .name = stmt.name,
        .args = stmt.args,
    };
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

/// Refuses a name that is neither one of a table nor of a view.
fn checkOwner(db: *Database, name: []const u8) EngineError!void {
    if (try relation.kindOf(db, name) == .view) return;
    const info = try db.openTable(name);
    info.deinit(db.allocator);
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
        if (!stmt.if_exists) try checkOwner(db, table);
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
    if (stmt.table_name) |table| try checkOwner(db, table);
    const found = try findTrigger(db, arena, stmt.name, stmt.table_name);
    if (stmt.change == .rename) {
        const own = found orelse {
            const table = stmt.table_name orelse return noTrigger(db, stmt.name, null);
            const of_parent = try partition_trigger.inherited(db, arena, table, stmt.name);
            if (of_parent == null) return noTrigger(db, stmt.name, table);
            return partition_trigger.refuseRename(db, arena, table, stmt.name);
        };
        return renameTrigger(db, arena, own, stmt.change.rename);
    }
    const table = if (found) |own| own.table else stmt.table_name orelse
        return noTrigger(db, stmt.name, null);
    try enableTriggers(db, arena, table, stmt.name, stmt.change == .enable);
}

fn renameTrigger(
    db: *Database,
    arena: Allocator,
    own: *const StoredTrigger,
    name: []const u8,
) EngineError!void {
    const table = own.table;
    if (std.mem.eql(u8, own.name, name)) return;
    if (try findTrigger(db, arena, name, table) != null) {
        return partition_trigger.isTaken(db, table, name);
    }
    try partition_trigger.checkName(db, arena, table, name, own.level);
    if (own.constraint != null) {
        // The rows that wait know it by its name, which ROLLBACK TO could bring back.
        if (try db.current_txn.?.deferred.withCall(db, table, own.name) != null) {
            const text = "cannot ALTER TRIGGER \"{s}\" because it has pending trigger events";
            return db.refuse("55006", own.name, text, .{own.name});
        }
        const info = try db.openTable(table);
        defer info.deinit(db.allocator);
        if (info.findConstraint(name) != null) return constraint_mod.exists(db, table, name);
    }
    var renamed = own.*;
    renamed.name = name;
    db.catalog.changeTrigger(own, &renamed) catch |err| return Database.catalogError(err);
    db.catalog.moveDescription(
        &.{ .kind = .trigger, .owner = table, .name = own.name },
        &.{ .kind = .trigger, .owner = table, .name = name },
    ) catch |err| return Database.catalogError(err);
    if (own.level != .row) return;
    try partition_trigger.renameBelow(db, arena, table, own.name, name);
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

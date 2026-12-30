//! Runs functions, triggers and DO blocks in PL/pgSQL.
//!
//! The text of a function is read once for each statement that needs it (`Functions`). Its SQL runs
//! as a part of the statement that calls it, and sees what the function has written before. An
//! EXCEPTION block goes back to a savepoint, so nothing of what failed stays.
//!
//! What the function changes is new for it at once, but the statement around it goes on with the
//! tables as they were (`inside.zig`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const access = @import("access.zig");
const array_part = @import("array_part.zig");
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Target = cast.Target;
const TypeName = @import("cast_failure.zig").TypeName;
const Composite = @import("composite.zig").Composite;
const condition_names = @import("condition_names.zig");
const cursor_mod = @import("cursor.zig");
const Cursor = cursor_mod.Cursor;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const Row = executor.Row;
const Value = executor.Value;
const failure_mod = @import("failure.zig");
const function_rows = @import("function_rows.zig");
const hstore = @import("hstore.zig");
const hstore_function = @import("hstore_function.zig");
const inside = @import("inside.zig");
const interrupt = @import("interrupt.zig");
const Level = @import("notice.zig").Level;
const names_mod = @import("plpgsql_names.zig");
const Found = names_mod.Found;
const Known = names_mod.Known;
const Pages = @import("../storage/pages.zig").Pages;
const overload = @import("overload.zig");
const parser_mod = @import("parser.zig");
const part_change = @import("part_change.zig");
const Parser = parser_mod.Parser;
const schema = @import("schema.zig");
const plpgsql_parser = @import("plpgsql_parser.zig");
const record_mod = @import("record.zig");
const rewrite = @import("rewrite.zig");
const routine = @import("routine.zig");
const sql_function = @import("sql_function.zig");
const object_names = @import("object_names.zig");
const stored_function = @import("stored_function.zig");
const Language = stored_function.Language;
const StoredFunction = stored_function.StoredFunction;
const system_function = @import("system_function.zig");
const system_types = @import("system_types.zig");
const tree = @import("plpgsql_tree.zig");
const trigger_mod = @import("trigger.zig");
const typing = @import("typing.zig");

/// What the body of a function finds when it begins.
const Given = struct {
    /// The variables that get the arguments, and those that have the result.
    inputs: []const u32 = &.{},
    outputs: []const u32 = &.{},
    found: u32,
    /// The first of the variables that a trigger has, in the order of `TriggerVariable`.
    trigger: ?u32,
};

const TriggerVariable = enum {
    new,
    old,
    tg_name,
    tg_when,
    tg_level,
    tg_op,
    tg_table_name,
    tg_relname,
    tg_table_schema,
    tg_relid,
    tg_nargs,
    tg_argv,

    fn typeOf(self: TriggerVariable) tree.VariableType {
        return switch (self) {
            .new, .old => .record,
            .tg_nargs => .{ .plain = .fromAst(.type_integer, .{}) },
            .tg_relid => .{ .plain = system_function.objectTarget(.oid) },
            .tg_argv => .{ .plain = .{
                .column_type = .array,
                .modifier = .{ .element = .text },
            } },
            else => .{ .plain = .{ .column_type = .text } },
        };
    }
};

/// A function whose text is read.
const Compiled = struct {
    arena: ast.AstArena,
    name: []const u8,
    /// The name with the types of the parameters, as in `add(integer,text)`.
    sign: []const u8,
    is_sql: bool,
    body: tree.Body,
    parameter_count: usize,
    given: Given,
    /// What the variables are before they get a value.
    known: []const Known,
    /// The types of the records that have one.
    row_types: []const ?*const Composite,
    /// The columns that records have had.
    shapes: std.ArrayList([]const typing.Column) = .empty,
    /// The SQL of the body with its variables, by its number.
    sql: []std.ArrayList(Ready),

    /// SQL for one state of the catalog and of the records.
    const Ready = struct {
        schema: u64,
        shapes: []const u32,
        transition: ast.TransitionNames,
        /// See `Run.fired_table`.
        table: []const u8,
        found: Found,
    };

    fn destroy(self: *Compiled, gpa: Allocator) void {
        self.arena.deinit();
        gpa.destroy(self);
    }
};

/// The functions that the statement of a session has read, until the next one begins.
pub const Functions = struct {
    list: std.ArrayList(Entry) = .empty,

    const Entry = struct {
        function: *const StoredFunction,
        is_trigger: bool,
        /// See `schema.Path.key`.
        path: u64,
        compiled: *Compiled,
    };

    pub fn forget(self: *Functions, gpa: Allocator) void {
        for (self.list.items) |entry| entry.compiled.destroy(gpa);
        self.list.clearRetainingCapacity();
    }

    pub fn deinit(self: *Functions, gpa: Allocator) void {
        self.forget(gpa);
        self.list.deinit(gpa);
    }

    fn get(
        self: *Functions,
        db: *Database,
        function: *const StoredFunction,
        is_trigger: bool,
    ) EngineError!*Compiled {
        for (self.list.items) |entry| {
            const is_same = entry.function == function and entry.is_trigger == is_trigger and
                entry.path == db.catalog.path.key;
            if (is_same) return entry.compiled;
        }
        const gpa = db.allocator;
        try self.list.ensureUnusedCapacity(gpa, 1);
        const setting: Setting = .of(function, is_trigger);
        const compiled = try compile(db, function.name, function.body, setting);
        self.list.appendAssumeCapacity(.{
            .function = function,
            .is_trigger = is_trigger,
            .path = db.catalog.path.key,
            .compiled = compiled,
        });
        return compiled;
    }
};

const Setting = struct {
    /// Those that the body can name.
    parameters: []const stored_function.Parameter = &.{},
    /// Those that a call has a value for.
    inputs: []const stored_function.Parameter = &.{},
    returns: plpgsql_parser.Source.Returns,
    is_trigger: bool = false,
    /// Whether the body has statements in SQL, and no block.
    is_sql: bool = false,

    fn of(function: *const StoredFunction, is_trigger: bool) Setting {
        const is_sql = function.language == .sql;
        return .{
            // As in PostgreSQL, SQL does not know the names of OUT parameters.
            .parameters = if (is_sql) function.parameters else function.declared,
            .inputs = function.parameters,
            .returns = .{
                .is_set = function.result.is_set,
                .is_procedure = function.is_procedure,
                .value = if (function.result.kind == .nothing)
                    .nothing
                else if (function.outputs.len > 0)
                    .outputs
                else
                    .one,
            },
            .is_trigger = is_trigger,
            .is_sql = is_sql,
        };
    }
};

fn compile(
    db: *Database,
    name: []const u8,
    text: []const u8,
    setting: Setting,
) EngineError!*Compiled {
    const gpa = db.allocator;
    const self = try gpa.create(Compiled);
    self.arena = .init(gpa);
    errdefer self.destroy(gpa);
    const arena = self.arena.allocator();
    self.* = .{
        .arena = self.arena,
        .name = name,
        .sign = undefined,
        .is_sql = setting.is_sql,
        .body = undefined,
        .parameter_count = setting.parameters.len,
        .given = undefined,
        .known = undefined,
        .row_types = undefined,
        .sql = undefined,
    };
    self.sign = try signOf(arena, name, setting.inputs);
    self.body = try readBody(db, &self.arena, name, text, setting, &self.given);
    const known = try arena.alloc(Known, self.body.variables.len);
    const row_types = try arena.alloc(?*const Composite, known.len);
    for (known, row_types, self.body.variables) |*to, *row_type, *variable| {
        to.* = try knownOf(db, arena, variable);
        row_type.* = switch (variable.type) {
            .plain => |target| own: {
                break :own if (target.column_type == .record) target.modifier.composite else null;
            },
            .row => |table| try rowTypeOf(db, table),
            .record, .column => null,
        };
    }
    self.known = known;
    self.row_types = row_types;
    self.sql = try arena.alloc(std.ArrayList(Compiled.Ready), self.body.sql_count);
    @memset(self.sql, .empty);
    // No record has these.
    try self.shapes.append(arena, &.{});
    return self;
}

/// An error of a function as the one kind that goes through the expressions around it as it is.
fn asFailure(db: *Database, err: EngineError) EngineError {
    switch (err) {
        // These end more than the function.
        error.OutOfMemory, error.StorageError, error.NotLeader, error.CommitUnknown => return err,
        // One in a function that this one calls.
        error.FunctionFailed, error.Stopped => return err,
        else => {},
    }
    const detail = &db.detail;
    const copy = detail.*;
    const why = copy.failure(err);
    detail.set(error.FunctionFailed, why.sqlstate, null, "{s}", .{why.message});
    detail.about(why.object);
    detail.explain("{s}", .{why.detail});
    detail.suggest("{s}", .{why.hint});
    if (why.context.len > 0) detail.place("{s}", .{why.context});
    return error.FunctionFailed;
}

/// A function as in `add(integer,text)`.
pub fn signOf(
    arena: Allocator,
    name: []const u8,
    parameters: []const stored_function.Parameter,
) Allocator.Error![]const u8 {
    if (std.mem.eql(u8, name, block_name)) return name;
    var sign: std.ArrayList(u8) = .empty;
    try sign.print(arena, "{s}(", .{overload.nameOf(name)});
    for (parameters, 0..) |*parameter, i| {
        if (i > 0) try sign.append(arena, ',');
        try sign.appendSlice(arena, try typeNameAlone(arena, parameter.declaredType()));
    }
    try sign.append(arena, ')');
    return sign.items;
}

fn readBody(
    db: *Database,
    arena: *ast.AstArena,
    name: []const u8,
    text: []const u8,
    setting: Setting,
    given: *Given,
) EngineError!tree.Body {
    const gpa = arena.allocator();
    var variables: std.ArrayList(tree.Variable) = .empty;
    var inputs: std.ArrayList(u32) = .empty;
    var outputs: std.ArrayList(u32) = .empty;
    for (setting.parameters, 0..) |*parameter, i| {
        const own: tree.VariableType = .{ .plain = parameter.type };
        try variables.append(gpa, .{ .name = parameter.name, .type = own });
        if (parameter.mode.isInput()) try inputs.append(gpa, @intCast(i));
        if (parameter.mode.isOutput()) try outputs.append(gpa, @intCast(i));
    }
    given.* = .{
        .inputs = inputs.items,
        .outputs = outputs.items,
        .found = @intCast(variables.items.len),
        .trigger = null,
    };
    try variables.append(gpa, .{ .name = if (setting.is_sql) "" else "found", .type = .{
        .plain = .{ .column_type = .boolean },
    } });
    if (setting.is_trigger) {
        given.trigger = @intCast(variables.items.len);
        for (std.enums.values(TriggerVariable)) |own| {
            try variables.append(gpa, .{ .name = @tagName(own), .type = own.typeOf() });
        }
    }
    var reader = plpgsql_parser.Reader.init(arena, &.{
        .text = text,
        .name = name,
        .given = variables.items,
        .parameter_count = setting.parameters.len,
        .returns = setting.returns,
    }) catch return error.OutOfMemory;
    try db.useSessionNames(&reader.sql);
    const read = if (setting.is_sql) reader.parseSql() else reader.parse();
    return read catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const why = try reader.sql.failure(gpa);
        const failed = EngineError.ParseError;
        db.detail.set(failed, why.sqlstate, null, "{s}", .{why.message});
        const line = 1 + std.mem.countScalar(u8, text[0..@min(why.position.?, text.len)], '\n');
        if (setting.is_sql) {
            db.detail.place("SQL function \"{s}\"", .{name});
        } else {
            const place = "compilation of PL/pgSQL function \"{s}\" near line {d}";
            db.detail.place(place, .{ name, line });
        }
        return failed;
    };
}

/// Refuse a function whose text has a mistake. The names in its SQL are looked up when it runs.
pub fn check(db: *Database, function: *const StoredFunction) EngineError!void {
    var arena: ast.AstArena = .init(db.allocator);
    defer arena.deinit();
    const setting: Setting = .of(function, function.result.kind == .trigger);
    if (!setting.is_sql) try checkParameters(db, function);
    var given: Given = undefined;
    const body = try readBody(db, &arena, function.name, function.body, setting, &given);
    // The tables whose rows and columns the variables have.
    for (body.variables) |*variable| _ = try knownOf(db, arena.allocator(), variable);
    if (setting.is_sql) try checkCalls(db, &arena, &body, function);
    if (!setting.is_sql or function.result.kind == .nothing) return;
    const list = body.main.action.block.statements;
    if (list.len > 0 and canGiveRows(list[list.len - 1].action.run.sql)) {
        return checkCount(db, function, list[list.len - 1].action.run.sql.text);
    }
    const failed = refuseResult(db, arena.allocator(), function);
    db.detail.explain("Function's final statement must be SELECT or INSERT/UPDATE/DELETE " ++
        "RETURNING.", .{});
    return failed;
}

const no_outputs_in_sql =
    "calling procedures with output arguments is not supported in SQL functions";

/// Refuses CALL in a function in SQL for a procedure whose result nothing there could take.
fn checkCalls(
    db: *Database,
    arena: *ast.AstArena,
    body: *const tree.Body,
    function: *const StoredFunction,
) EngineError!void {
    const types = try arena.allocator().alloc(Target, function.parameters.len);
    for (types, function.parameters) |*to, *parameter| to.* = parameter.type;
    for (body.main.action.block.statements) |*statement| {
        const sql = statement.action.run.sql;
        if (!Run.isCall(sql)) continue;
        const stmt = try inside.parse(db, arena, sql.text, .{});
        const procedure = try routine.procedureCalled(db, &stmt.call, types);
        if (procedure.outputs.len > 0) return db.refuse("0A000", "", no_outputs_in_sql, .{});
    }
}

/// An input and an output have the same name, and a body could not say which one it means.
fn checkParameters(db: *Database, function: *const StoredFunction) EngineError!void {
    for (function.declared, 0..) |*own, i| {
        if (own.name.len == 0) continue;
        for (function.declared[0..i]) |*before| {
            if (!std.ascii.eqlIgnoreCase(own.name, before.name)) continue;
            const text = "parameter name \"{s}\" used more than once";
            return db.refuse("42P13", "", text, .{own.name});
        }
    }
}

/// Refuses a function in SQL whose last statement has more or fewer columns than the function
/// gives, if it says how many there are.
pub fn checkCount(
    db: *Database,
    function: *const StoredFunction,
    text: []const u8,
) EngineError!void {
    if (function.result.kind == .nothing) return;
    var arena_state: ast.AstArena = .init(db.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const columns = function_rows.columnsOf(&db.catalog, arena, function) catch |err|
        return if (err == error.TableNotFound) {} else Database.catalogError(err);
    const wanted = (columns orelse return).len;
    const count = try sql_function.countOf(&db.catalog, &arena_state, text) orelse return;
    if (count == wanted or count == 1 and function.givesRows()) return;
    return refuseCount(db, arena, function, count, wanted);
}

fn refuseCount(
    db: *Database,
    arena: Allocator,
    function: *const StoredFunction,
    count: usize,
    wanted: usize,
) EngineError {
    const failed = refuseResult(db, arena, function);
    if (wanted == 1) {
        db.detail.explain("Final statement must return exactly one column.", .{});
    } else if (count < wanted) {
        db.detail.explain("Final statement returns too few columns.", .{});
    } else db.detail.explain("Final statement returns too many columns.", .{});
    return failed;
}

/// Refuses what the last statement of a function in SQL gives.
fn refuseResult(
    db: *Database,
    arena: Allocator,
    function: *const StoredFunction,
) EngineError {
    const name = switch (function.result.kind) {
        .value => |target| typeNameAlone(arena, target) catch return error.OutOfMemory,
        .row => |table| table,
        else => "record",
    };
    const text = "return type mismatch in function declared to return {s}";
    return db.refuse("42P13", "", text, .{name});
}

fn canGiveRows(sql: *const tree.Sql) bool {
    return switch (sql.tokens[0].type) {
        .kw_select, .kw_with, .kw_values, .kw_table, .left_paren => true,
        else => for (sql.tokens) |token| {
            if (token.type == .kw_returning) break true;
        } else false,
    };
}

fn knownOf(
    db: *Database,
    arena: Allocator,
    variable: *const tree.Variable,
) EngineError!Known {
    switch (variable.type) {
        .plain => |target| return knownAs(arena, target),
        .record => return .{ .record = null },
        .row => |name| {
            const table = try db.openTable(name);
            defer table.deinit(db.allocator);
            const columns = try arena.alloc(typing.Column, table.columns.len);
            for (columns, table.columns) |*to, *column| {
                to.* = .{ .name = try arena.dupe(u8, column.name), .type = .ofColumn(column) };
            }
            return .{ .record = columns };
        },
        .column => |path| {
            const table = try db.openTable(path.table);
            defer table.deinit(db.allocator);
            const place = table.columnIndex(path.name) orelse {
                const text = "column \"{s}\" of relation \"{s}\" does not exist";
                return db.refuse("42703", "", text, .{ path.name, schema.ownName(path.table) });
            };
            return knownAs(arena, .ofColumn(&table.columns[place]));
        },
    }
}

fn rowTypeOf(db: *Database, table: []const u8) EngineError!?*const Composite {
    return db.catalog.findRowType(table) catch |err| Database.catalogError(err);
}

/// A variable of a composite type is a record that has the columns of the type.
fn knownAs(arena: Allocator, target: Target) Allocator.Error!Known {
    const composite = target.modifier.composite;
    if (target.column_type != .record or composite == null) return .{ .plain = target };
    return .{ .record = try function_rows.columnsOfType(arena, composite.?) };
}

// ── Calls ────────────────────────────

/// The value that a function gives for its arguments. The caller owns it. `columns` are those of
/// the row that it is, if they are known.
pub fn call(
    db: *Database,
    gpa: Allocator,
    function: *const StoredFunction,
    columns: ?[]const typing.Column,
    arguments: []const Value,
) EngineError!Value {
    if (function.result.kind == .trigger) {
        const text = "trigger functions can only be called as triggers";
        return db.failAs("0A000", error.FunctionFailed, "", text, .{});
    }
    if (function.result.is_set) {
        const text = "set-valued function called in context that cannot accept a set";
        return db.failAs("0A000", error.FunctionFailed, "", text, .{});
    }
    var run: Run = undefined;
    try run.init(db, function, null);
    defer run.deinit();
    try run.body(arguments);
    if (function.result.kind == .nothing) {
        // PostgreSQL has this difference too.
        return if (function.language == .sql) .null_value else .{ .text = "" };
    }
    if (!run.has_result) {
        const text = "control reached end of function without RETURN";
        return run.fail(db.refuse("2F005", "", text, .{}));
    }
    const value = run.result orelse return .null_value;
    const own = run.asResult(value.*, columns) catch |err| return run.fail(err);
    return own.dupe(gpa);
}

/// Runs a procedure. The values of its OUT parameters are the result, which `gpa` owns.
pub fn callProcedure(
    db: *Database,
    gpa: Allocator,
    procedure: *const StoredFunction,
    arguments: []const Value,
    ending: Ending,
) EngineError![]const Value {
    var run: Run = undefined;
    try run.init(db, procedure, null);
    defer run.deinit();
    const has_own = procedure.path != null or procedure.is_definer;
    run.rights.ending = if (has_own) .never else ending;
    try run.body(arguments);
    const values = try gpa.alloc(Value, procedure.outputs.len);
    if (values.len == 0) return values;
    @memset(values, .null_value);
    const found = if (run.result) |own| own.* else return values;
    // Always a row with all of them. One of them can be a row itself.
    for (values, found.record.values, procedure.outputs) |*to, from, *output| {
        const value = convert(db, run.scratch.allocator(), from, output.type) catch |err|
            return run.fail(err);
        to.* = try value.dupe(gpa);
    }
    return values;
}

/// Gives all rows of a function that has any number of them.
pub fn callRows(
    db: *Database,
    function: *const StoredFunction,
    rows: *function_rows.Rows,
    arguments: []const Value,
) EngineError!void {
    assert(function.result.is_set);
    var run: Run = undefined;
    try run.init(db, function, rows);
    defer run.deinit();
    try run.body(arguments);
}

/// What PostgreSQL calls the text of a DO.
const block_name = "inline_code_block";

/// Runs a DO block.
pub fn runBlock(db: *Database, text: []const u8) EngineError!void {
    const compiled = try compile(db, block_name, text, .{ .returns = .{ .value = .nothing } });
    defer compiled.destroy(db.allocator);
    var run: Run = undefined;
    try run.begin(db, compiled, .{ .can_write = true, .ending = .of(db) });
    defer run.deinit();
    try run.whole();
}

/// What fires a trigger.
pub const Event = struct {
    trigger: *const trigger_mod.Trigger,
    event: ast.TriggerEvent,
    table: []const u8,
    names: []const []const u8,
    types: []const Target,
    row: ?trigger_mod.ChangedRow,
};

/// Runs a trigger. The result is the row that it gives, or null if it gives none. `arena` owns it.
pub fn fire(
    db: *Database,
    arena: Allocator,
    function: *const StoredFunction,
    event: *const Event,
) EngineError!?[]Value {
    const outer = try db.enterFunction(function);
    defer db.leaveCall(outer);
    const compiled = try db.functions.get(db, function, true);
    var run: Run = undefined;
    try run.begin(db, compiled, .{ .can_write = true });
    defer run.deinit();
    try run.setTriggerVariables(event);
    try run.whole();
    if (!run.has_result) {
        const text = "control reached end of trigger procedure without RETURN";
        return run.fail(db.refuse("2F005", "", text, .{}));
    }
    if (event.trigger.level == .statement or event.trigger.timing == .after) return null;
    const result = run.record_result;
    if (result.isNull()) return null;
    if (result.values.len != event.types.len) {
        const text = "returned row structure does not match the structure of the triggering table";
        return run.fail(db.refuse("42804", "", text, .{}));
    }
    const values = try arena.alloc(Value, result.values.len);
    for (values, result.values, event.types) |*to, value, target| {
        const own = convert(db, run.gpa, value, target) catch |err| return run.fail(err);
        to.* = try own.dupe(arena);
    }
    return values;
}

/// A value of an expression as one of a variable, a parameter or a result. As in PostgreSQL, a
/// type without a CAST to the other one goes through its text.
pub fn convert(db: *Database, gpa: Allocator, value: Value, target: Target) EngineError!Value {
    const given = system_function.withNumbers(db, gpa, value, target) catch |err|
        return engine.evalError(err);
    const own = value: {
        if (cast.cast(gpa, given, target, .assignment)) |own| break :value own else |err| {
            if (err != error.TypeError) return convertError(db, gpa, given, target, err);
        }
        const text: Value = .{ .text = try cast.format(gpa, given) };
        break :value cast.cast(gpa, text, target, .assignment) catch |err|
            return convertError(db, gpa, given, target, err);
    };
    if (target.modifier.domain) |domain| {
        const domain_type = @import("domain_type.zig");
        try domain_type.check(db, gpa, domain, own);
    }
    return own;
}

fn convertError(
    db: *Database,
    gpa: Allocator,
    value: Value,
    target: Target,
    cause: cast.Error,
) EngineError {
    const err = engine.evalError(cause);
    const shown = failure_mod.shortened(Run.sentText(gpa, value) catch return error.OutOfMemory);
    const type_name = typeName(gpa, target) catch return error.OutOfMemory;
    return switch (err) {
        error.InvalidValue => switch (target.column_type) {
            .json, .jsonb => db.fail(err, "", "invalid input syntax for type json", .{}),
            .array => db.fail(err, "", "malformed array literal: \"{s}\"", .{shown}),
            else => {
                // The message of PostgreSQL has not the rest of this name.
                const name = if (target.column_type == .timestamp) "timestamp" else type_name;
                const text = "invalid input syntax for type {s}: \"{s}\"";
                const state = switch (target.column_type) {
                    .date, .time, .timestamp, .timestamptz, .interval => "22007",
                    else => "22P02",
                };
                return db.failAs(state, err, "", text, .{ name, shown });
            },
        },
        error.ValueOutOfRange => switch (target.column_type) {
            .text => {
                const text = "value too long for type {s}";
                return db.failAs("22001", err, "", text, .{type_name});
            },
            .date, .time, .timestamp, .timestamptz => {
                const text = "date/time field value out of range: \"{s}\"";
                return db.failAs("22008", err, "", text, .{shown});
            },
            .numeric => db.failAs("22003", err, "", "numeric field overflow", .{}),
            else => {
                if (value != .text) {
                    return db.failAs("22003", err, "", "{s} out of range", .{type_name});
                }
                const text = "value \"{s}\" is out of range for type {s}";
                return db.failAs("22003", err, "", text, .{ shown, type_name });
            },
        },
        else => err,
    };
}

/// A type as PostgreSQL writes it, without any length.
pub fn typeNameAlone(gpa: Allocator, target: Target) Allocator.Error![]const u8 {
    var alone = target;
    alone.modifier.length = 0;
    return typeName(gpa, alone);
}

/// A type as PostgreSQL writes it, with the length of a text.
fn typeName(gpa: Allocator, target: Target) Allocator.Error![]const u8 {
    const own_name = target.modifier.typeName();
    if (own_name.len > 0) {
        const is_array = target.column_type == .array and target.modifier.domain == null;
        const end = if (is_array) "[]" else "";
        return std.fmt.allocPrint(gpa, "{f}{s}", .{ schema.shown(own_name), end });
    }
    if (target.nameInExtension()) |name| {
        const length = target.modifier.length;
        const limit = if (length > 0) try std.fmt.allocPrint(gpa, "({d})", .{length}) else "";
        const end = if (target.column_type == .array) "[]" else "";
        return std.mem.concat(gpa, u8, &.{ name, limit, end });
    }
    const number = system_types.numberOf(target) orelse return "text";
    const limits: ?i32 = if (target.column_type == .text) system_types.limitsOf(target) else null;
    var output: std.Io.Writer.Allocating = .init(gpa);
    const is_known = system_types.write(&output.writer, number, limits) catch
        return error.OutOfMemory;
    return if (is_known) output.written() else "text";
}

/// A record and its columns.
const Record = struct {
    /// The number of the columns, 0 before the record has some.
    shape: u32 = 0,
    /// None for NULL.
    values: []const Value = &.{},

    fn isNull(self: *const Record) bool {
        return self.values.len == 0;
    }
};

/// What a variable has.
const Slot = union(enum) {
    plain: Value,
    record: Record,

    fn free(self: Slot, gpa: Allocator) void {
        switch (self) {
            .plain => |plain| plain.free(gpa),
            .record => |record| (Value{ .array = record.values }).free(gpa),
        }
    }
};

/// Where the statements go on after one of them.
const Next = union(enum) {
    on,
    done,
    /// EXIT, with the label or an empty text.
    exit: []const u8,
    again: []const u8,
};

const Place = struct {
    statement: *const tree.Statement,
    /// Whether it is where the variables of a block get their first values.
    is_start: bool = false,
};

const Rights = struct {
    /// Whether the function is VOLATILE.
    can_write: bool,
    ending: Ending = .never,
};

/// Whether COMMIT and ROLLBACK can end the transaction.
pub const Ending = enum {
    never,
    /// It is a procedure or a block that the client has called itself, or another procedure has.
    allowed,
    /// As that, but a block with EXCEPTION around it needs the savepoint of the transaction.
    guarded,

    pub fn of(db: *const Database) Ending {
        return if (db.canEndInside()) .allowed else .never;
    }
};

/// One call of a function.
const Run = struct {
    db: *Database,
    /// Null for a DO block.
    function: ?*const StoredFunction = null,
    compiled: *Compiled,
    /// Where the rows of a function go that gives any number of them.
    rows: ?*function_rows.Rows = null,
    rights: Rights,
    /// For what the call needs until its end.
    arena_state: std.heap.ArenaAllocator,
    gpa: Allocator,
    /// For the values of the variables. One is freed as soon as its variable gets another, because
    /// a loop can give it millions.
    owner: Allocator,
    /// For what one statement needs.
    scratch: std.heap.ArenaAllocator,
    slots: []Slot,
    has_result: bool = false,
    /// Null for NULL.
    result: ?*const Value = null,
    /// That of a trigger.
    record_result: Record = .{},
    /// The table whose trigger runs, or empty.
    fired_table: []const u8 = "",
    /// The names of the trigger for the rows of its statement.
    transition: ast.TransitionNames = .{},
    row_count: u64 = 0,
    /// Where it is. Null before the first statement.
    place: ?Place = null,
    /// The text of the statement in SQL that is running, or empty.
    sql: []const u8 = "",
    /// The error that a handler is there for.
    caught: ?*const Caught = null,
    /// Whether the error that goes up has its place in this function already.
    is_placed: bool = false,
    /// What the statement reads that calls the function.
    outer: Pages.Source,
    outer_call: ?Database.OuterCall = null,
    outer_acting: ?[]const u8,

    fn init(
        self: *Run,
        db: *Database,
        function: *const StoredFunction,
        rows: ?*function_rows.Rows,
    ) EngineError!void {
        try access.checkExecute(db, function);
        const outer_call = try db.enterFunction(function);
        errdefer db.leaveCall(outer_call);
        const compiled = db.functions.get(db, function, false) catch |err|
            return asFailure(db, err);
        try self.begin(db, compiled, .{ .can_write = function.canWrite() });
        self.outer_call = outer_call;
        self.function = function;
        self.rows = rows;
    }

    /// In place, because `gpa` points into it.
    fn begin(self: *Run, db: *Database, compiled: *Compiled, rights: Rights) EngineError!void {
        try db.catalog.stack_depth.enter();
        errdefer db.catalog.stack_depth.leave();
        self.* = .{
            .db = db,
            .compiled = compiled,
            .rights = rights,
            .arena_state = .init(db.allocator),
            .gpa = undefined,
            .owner = db.allocator,
            .scratch = .init(db.allocator),
            .slots = undefined,
            // A function that is not VOLATILE sees what the statement sees.
            .outer = if (rights.can_write) try inside.enterNow(db) else db.pages.source,
            .outer_acting = db.acting,
        };
        // Also in a view, a function has the privileges of the one who asks.
        db.acting = null;
        errdefer db.acting = self.outer_acting;
        errdefer db.pages.source = self.outer;
        self.gpa = self.arena_state.allocator();
        errdefer self.arena_state.deinit();
        self.slots = try self.gpa.alloc(Slot, compiled.known.len);
        for (self.slots, compiled.known) |*slot, known| slot.* = switch (known) {
            .plain => .{ .plain = .null_value },
            .record => .{ .record = .{} },
        };
        self.slots[compiled.given.found] = .{ .plain = .{ .boolean = false } };
    }

    fn deinit(self: *Run) void {
        if (self.outer_call) |outer| self.db.leaveCall(outer);
        self.db.acting = self.outer_acting;
        self.db.catalog.stack_depth.leave();
        const pages = self.db.pages;
        // Its own COMMIT has begun another transaction.
        if (self.outer == .transaction) self.outer.transaction = pages.transaction_count;
        pages.source = self.outer;
        self.scratch.deinit();
        for (self.slots) |slot| slot.free(self.owner);
        self.arena_state.deinit();
    }

    fn setTriggerVariables(self: *Run, event: *const Event) EngineError!void {
        const first = self.compiled.given.trigger.?;
        const own = event.trigger;
        self.fired_table = event.table;
        self.transition = own.transition;
        for (std.enums.values(TriggerVariable), first..) |variable, place| {
            const text: []const u8 = switch (variable) {
                .new, .old => {
                    const no_row: trigger_mod.ChangedRow = .{ .old = null, .new = null };
                    const row = event.row orelse no_row;
                    const values = if (variable == .new) row.new else row.old;
                    self.slots[place] = .{ .record = try self.rowOf(event, values) };
                    continue;
                },
                .tg_nargs => {
                    const count: i64 = @intCast(own.arguments.len);
                    self.slots[place] = .{ .plain = .{ .integer = count } };
                    continue;
                },
                .tg_relid => {
                    const number = try self.db.numberOfTable(event.table);
                    self.slots[place] = .{ .plain = .{ .integer = number } };
                    continue;
                },
                .tg_argv => {
                    if (own.arguments.len == 0) continue; // NULL, as in PostgreSQL.
                    const list = try self.gpa.alloc(Value, own.arguments.len);
                    for (list, own.arguments) |*to, argument| to.* = .{ .text = argument };
                    try self.keep(place, .{ .array = list });
                    continue;
                },
                .tg_name => own.name,
                .tg_when => switch (own.timing) {
                    .before => "BEFORE",
                    .after => "AFTER",
                    .instead_of => "INSTEAD OF",
                },
                .tg_level => if (own.level == .row) "ROW" else "STATEMENT",
                .tg_op => switch (event.event) {
                    .insert => "INSERT",
                    .update => "UPDATE",
                    .delete => "DELETE",
                    .truncate => "TRUNCATE",
                },
                .tg_table_name, .tg_relname => schema.ownName(event.table),
                .tg_table_schema => schema.split(event.table).schema,
            };
            try self.keep(place, .{ .text = text });
        }
    }

    /// Without values, it is NULL with the columns of the table: OLD for a new row.
    fn rowOf(self: *Run, event: *const Event, given: ?[]const Value) EngineError!Record {
        const columns = try self.gpa.alloc(typing.Column, event.names.len);
        for (columns, event.names, event.types) |*column, name, target| {
            column.* = .{ .name = name, .type = target };
        }
        const values = given orelse return .{ .shape = try self.shapeOf(columns) };
        // A row from before ALTER TABLE ADD COLUMN is shorter.
        const own = try self.owner.alloc(Value, columns.len);
        @memset(own, .null_value);
        errdefer (Value{ .array = own }).free(self.owner);
        for (own[0..@min(own.len, values.len)], values[0..@min(own.len, values.len)]) |*to, from| {
            to.* = try from.dupe(self.owner);
        }
        return .{ .shape = try self.shapeOf(columns), .values = own };
    }

    /// The number of the columns among those that records have had.
    fn shapeOf(self: *Run, columns: []const typing.Column) Allocator.Error!u32 {
        const shapes = &self.compiled.shapes;
        for (shapes.items[1..], 1..) |known, i| {
            if (known.len != columns.len) continue;
            const is_same = for (known, columns) |*a, *b| {
                if (!std.mem.eql(u8, a.name, b.name)) break false;
                if (!std.meta.eql(a.type, b.type)) break false;
            } else true;
            if (is_same) return @intCast(i);
        }
        const arena = self.compiled.arena.allocator();
        const own = try arena.alloc(typing.Column, columns.len);
        for (own, columns) |*to, *column| {
            to.* = .{ .name = try arena.dupe(u8, column.name), .type = column.type };
        }
        try shapes.append(arena, own);
        return @intCast(shapes.items.len - 1);
    }

    /// Gives a variable a copy of the value.
    fn keep(self: *Run, place: usize, value: Value) Allocator.Error!void {
        // The value can be a part of the one that the variable has.
        self.replace(place, .{ .plain = try value.dupe(self.owner) });
    }

    /// Gives a variable a value that belongs to `owner`.
    fn replace(self: *Run, place: usize, slot: Slot) void {
        self.slots[place].free(self.owner);
        self.slots[place] = slot;
    }

    // ── Statements ──

    /// Runs the function, up to its result.
    fn body(self: *Run, arguments: []const Value) EngineError!void {
        const given = &self.compiled.given;
        assert(arguments.len == given.inputs.len);
        for (arguments, given.inputs) |value, place| switch (self.compiled.known[place]) {
            .plain => try self.keep(place, value),
            .record => try self.store(place, .{ .plain = value }),
        };
        if (self.compiled.is_sql) {
            return self.allStatements() catch |err| return self.fail(err);
        }
        try self.whole();
        if (given.outputs.len == 0 or self.rows != null) return;
        const own = try self.gpa.create(Value);
        own.* = try self.valueOfOutputs();
        self.result = own;
        self.has_result = true;
    }

    /// What the OUT parameters have: a row, or one value alone if it is of a function.
    fn valueOfOutputs(self: *Run) Allocator.Error!Value {
        const values = try self.outputValues(self.gpa);
        if (values.len == 1 and !self.function.?.is_procedure) return values[0];
        return .{ .record = .{ .values = values } };
    }

    fn outputValues(self: *Run, gpa: Allocator) Allocator.Error![]const Value {
        const outputs = self.compiled.given.outputs;
        const values = try gpa.alloc(Value, outputs.len);
        for (values, outputs) |*value, place| value.* = try self.plainOf(self.slots[place]);
        return values;
    }

    /// The result of the function with its type. It lasts until the next statement.
    fn asResult(
        self: *Run,
        value: Value,
        wanted: ?[]const typing.Column,
    ) EngineError!Value {
        const scratch = self.scratch.allocator();
        const kind = self.function.?.result.kind;
        if (kind == .value) return convert(self.db, scratch, value, kind.value);
        if (value == .null_value) return value;
        if (value != .record) return self.refuseValue();
        const catalog = &self.db.catalog;
        const known = wanted orelse
            function_rows.columnsOf(catalog, scratch, self.function.?) catch |err|
            return Database.catalogError(err);
        const columns = known orelse return value;
        const values = value.record.values;
        const types: function_rows.Types = if (self.compiled.is_sql) .any else .of_values;
        try function_rows.checkColumns(self.db, scratch, .record, columns, values, types);
        const own = try scratch.alloc(Value, values.len);
        for (own, values, columns) |*to, from, *column| {
            to.* = try convert(self.db, scratch, from, column.type);
        }
        const names = try function_rows.joinedNames(scratch, columns);
        return .{ .record = .{ .names = names, .values = own } };
    }

    fn refuseValue(self: *Run) EngineError {
        const text = "cannot return non-composite value from function returning composite type";
        return self.db.refuse("42804", "", text, .{});
    }

    fn whole(self: *Run) EngineError!void {
        const main = &self.compiled.body.main;
        self.place = .{ .statement = main, .is_start = true };
        const next = self.block(&main.action.block, "") catch |err| return self.fail(err);
        switch (next) {
            .on, .done => {},
            .exit, .again => {
                unreachable; // SAFETY: the parser refuses them outside of what they leave.
            },
        }
    }

    /// The error as the one of a function, and where it was.
    fn fail(self: *Run, err: EngineError) EngineError {
        if (self.is_placed) return err;
        self.is_placed = true;
        const failed = asFailure(self.db, err);
        if (failed == error.FunctionFailed or failed == error.Stopped) self.sayWhere();
        return failed;
    }

    /// Puts the place of the error where it can be told.
    fn sayWhere(self: *Run) void {
        const detail = &self.db.detail;
        const name = self.compiled.name;
        if (self.compiled.is_sql) {
            const statement = self.compiled.body.main.action.block.statements;
            const number = for (statement, 1..) |*own, i| {
                if (self.place != null and self.place.?.statement == own) break i;
            } else return detail.place("SQL function \"{s}\"", .{name});
            return detail.place("SQL function \"{s}\" statement {d}", .{ name, number });
        }
        if (self.sql.len > 0) detail.place("SQL statement \"{s}\"", .{self.sql});
        const sign = self.compiled.sign;
        const place = self.place orelse return detail.place("PL/pgSQL function {s}", .{sign});
        const line = place.statement.line;
        const start = "PL/pgSQL function {s} line {d} ";
        if (place.is_start) {
            const text = start ++ "during statement block local variable initialization";
            return detail.place(text, .{ sign, line });
        }
        detail.place(start ++ "at {s}", .{ sign, line, place.statement.action.title() });
    }

    /// Runs the body of a function in SQL. The first row of the last statement gives the result.
    fn allStatements(self: *Run) EngineError!void {
        const list = self.compiled.body.main.action.block.statements;
        const gives_nothing = self.function.?.result.kind == .nothing;
        self.has_result = true;
        for (list, 1..) |*statement, number| {
            self.place = .{ .statement = statement };
            _ = self.scratch.reset(.retain_capacity);
            const sql = statement.action.run.sql;
            if (!isPlanned(sql)) {
                if (isCall(sql)) try self.callSql(sql) else try self.define(sql.text);
                continue;
            }
            const stmt = try self.statementOf(sql);
            const is_last = number == list.len and !gives_nothing;
            const wants_one = is_last and self.rows == null and stmt == .select;
            const rows = try self.read(stmt, .{ .rows_max = if (wants_one) 1 else null });
            if (!is_last or rows.rows.len == 0) continue;
            if (self.rows) |all| {
                for (rows.rows) |row| {
                    const values = try self.resultColumns(row, all.columns);
                    try all.add(self.scratch.allocator(), .query, values, .any);
                }
                continue;
            }
            const own = try self.gpa.create(Value);
            own.* = try (try self.resultOf(rows.rows[0])).dupe(self.gpa);
            self.result = own;
        }
    }

    /// The first row of the last statement of a function in SQL as its value.
    fn resultOf(self: *Run, row: []const Value) EngineError!Value {
        const function = self.function.?;
        if (function.result.kind == .value) {
            const columns = [_]typing.Column{.{ .name = "" }};
            return (try self.resultColumns(row, &columns))[0];
        }
        const is_row = row.len == 1 and (row[0] == .record or row[0] == .null_value);
        if (is_row and !function.is_procedure) return row[0];
        const scratch = self.scratch.allocator();
        const catalog = &self.db.catalog;
        const known = function_rows.columnsOf(catalog, scratch, function) catch |err|
            return Database.catalogError(err);
        if (known) |columns| _ = try self.resultColumns(row, columns);
        return .{ .record = .{ .values = row } };
    }

    /// The values of a row for these columns. It can have them in one record.
    fn resultColumns(
        self: *Run,
        row: []const Value,
        wanted: ?[]const typing.Column,
    ) EngineError![]const Value {
        const function = self.function.?;
        const can_be_row = row.len == 1 and function.givesRows() and !function.is_procedure;
        if (can_be_row and row[0] == .record) return row[0].record.values;
        const columns = wanted orelse return row;
        if (can_be_row) {
            if (row[0] == .null_value and columns.len > 1) {
                const values = try self.scratch.allocator().alloc(Value, columns.len);
                @memset(values, .null_value);
                return values;
            }
        }
        if (row.len == columns.len) return row;
        const scratch = self.scratch.allocator();
        return refuseCount(self.db, scratch, function, row.len, columns.len);
    }

    fn statements(self: *Run, list: []const tree.Statement) EngineError!Next {
        for (list) |*statement| {
            const next = try self.one(statement);
            if (next != .on) return next;
        }
        return .on;
    }

    fn one(self: *Run, statement: *const tree.Statement) EngineError!Next {
        self.place = .{ .statement = statement };
        self.sql = "";
        _ = self.scratch.reset(.retain_capacity);
        switch (statement.action) {
            .block => |*own| {
                self.place.?.is_start = true;
                return self.block(own, statement.label);
            },
            .assign => |*assignment| {
                const place = &assignment.place;
                const value = try self.evalFor(assignment.value, self.typeOfPlace(place));
                try self.assign(place, value);
            },
            .choose => |*choice| {
                for (choice.branches) |*branch| {
                    const is_true = try self.isTrue(branch.condition);
                    if (is_true) return self.statements(branch.statements);
                }
                if (choice.otherwise) |list| return self.statements(list);
                const failed = self.db.refuse("20000", "", "case not found", .{});
                self.db.detail.suggest("CASE statement is missing ELSE part.", .{});
                return failed;
            },
            .loop => |*own| return self.loop(own, statement.label),
            .leave => |*leave| {
                if (leave.condition) |condition| if (!try self.isTrue(condition)) return .on;
                if (leave.is_continue) return .{ .again = leave.label };
                return .{ .exit = leave.label };
            },
            .give => |value| return self.give(value),
            .give_next => |value| try self.giveNext(value),
            .give_query => |*own| try self.giveQuery(own),
            .raise => |*raise| try self.raiseOne(raise),
            .run => |*own| try self.runSql(own.sql, if (own.into) |*into| into else null),
            .perform => |sql| {
                const query_text = sql.text["PERFORM".len..];
                const parts = [_][]const u8{ "SELECT", query_text };
                self.sql = try std.mem.concat(self.scratch.allocator(), u8, &parts);
                const rows = try self.read(try self.statementOf(sql), .{});
                self.sql = "";
                self.setFound(rows.count);
            },
            .call => |sql| try self.callSql(sql),
            .finish => |*own| {
                const word = if (own.is_commit) "commit" else "roll back";
                switch (self.rights.ending) {
                    .allowed => try self.db.endInside(own.is_commit, own.is_chained),
                    .never => {
                        return self.db.refuse("2D000", "", "invalid transaction termination", .{});
                    },
                    .guarded => {
                        const text = "cannot {s} while a subtransaction is active";
                        return self.db.refuse("2D000", "", text, .{word});
                    },
                }
            },
            .execute => |*own| try self.execute(&own.query, if (own.into) |*into| into else null),
            .open => |*own| _ = try self.open(own),
            .fetch => |*own| try self.fetch(own),
            .close => |variable| try cursor_mod.closeOne(self.db, try self.cursorOf(variable)),
            .diagnose => |*own| for (own.items) |*item| try self.diagnose(item),
            .assert => |*own| try self.assertOne(own.condition, own.message),
            .nothing => {},
        }
        return .on;
    }

    /// RETURN NEXT
    fn giveNext(self: *Run, sql: ?*tree.Sql) EngineError!void {
        // SAFETY: the parser takes it only in a function that gives a set.
        const rows = self.rows.?;
        const scratch = self.scratch.allocator();
        const value: Slot = if (sql) |own| try self.evalFor(own, self.resultType()) else value: {
            const values = try self.outputValues(scratch);
            const is_row = self.function.?.result.kind == .row; // The only output is a row.
            if (!is_row) return rows.add(scratch, .next, values, .any);
            break :value .{ .plain = values[0] };
        };
        if (!self.function.?.givesRows()) {
            return rows.add(scratch, .next, &.{try self.plainOf(value)}, .any);
        }
        if (value == .plain and value.plain != .record and value.plain != .null_value) {
            return self.refuseValue();
        }
        const record = try self.recordOf(value);
        if (!record.isNull()) {
            const types: function_rows.Types = if (value == .record)
                .{ .columns = self.compiled.shapes.items[record.shape] }
            else
                .of_values;
            return rows.add(scratch, .next, record.values, types);
        }
        return rows.addNulls(scratch);
    }

    /// RETURN QUERY
    fn giveQuery(self: *Run, own: *const tree.Query) EngineError!void {
        // SAFETY: the parser takes it only in a function that gives a set.
        const rows = self.rows.?;
        const scratch = self.scratch.allocator();
        const found = try self.query(own, .{ .has_columns = true }, scratch);
        self.setFound(found.count);
        if (rows.columns != null and found.rows.len == 0) {
            const nothing = try scratch.alloc(Value, found.columns.len);
            @memset(nothing, .null_value);
            const types: function_rows.Types = .{ .columns = found.columns };
            const check_columns = function_rows.checkColumns;
            return check_columns(self.db, scratch, .query, rows.columns.?, nothing, types);
        }
        for (found.rows) |row| try rows.add(scratch, .query, row, .{ .columns = found.columns });
    }

    fn give(self: *Run, sql: ?*tree.Sql) EngineError!Next {
        self.has_result = true;
        const value = try self.evalFor(sql orelse return .done, self.resultType());
        if (self.compiled.given.trigger != null) {
            const record = try self.recordOf(value);
            const values = try self.gpa.alloc(Value, record.values.len);
            for (values, record.values) |*to, from| to.* = try from.dupe(self.gpa);
            self.record_result = .{ .shape = record.shape, .values = values };
            return .done;
        }
        const plain = try self.plainOf(value);
        if (plain != .null_value) {
            const own = try self.gpa.create(Value);
            own.* = try plain.dupe(self.gpa);
            self.result = own;
        }
        return .done;
    }

    fn block(self: *Run, own: *const tree.Block, label: []const u8) EngineError!Next {
        const next = if (own.handlers) |*handlers|
            try self.guarded(own, handlers)
        else
            try self.blockInside(own);
        // Unlike a loop, a block is only left by its label.
        const is_left = next == .exit and label.len > 0 and
            std.ascii.eqlIgnoreCase(next.exit, label);
        return if (is_left) .on else next;
    }

    fn blockInside(self: *Run, own: *const tree.Block) EngineError!Next {
        for (own.variables) |place| {
            const variable = &self.compiled.body.variables[place];
            self.replace(place, switch (self.compiled.known[place]) {
                .plain => .{ .plain = .null_value },
                .record => .{ .record = .{} },
            });
            const initial = variable.initial orelse continue;
            _ = self.scratch.reset(.retain_capacity);
            try self.store(place, try self.evalFor(initial, self.typeOf(place)));
        }
        return self.statements(own.statements);
    }

    // ── Errors ──

    /// An error that a handler has.
    const Caught = struct { err: EngineError, detail: failure_mod.Detail };

    /// A block that has EXCEPTION.
    fn guarded(
        self: *Run,
        own: *const tree.Block,
        handlers: *const tree.Handlers,
    ) EngineError!Next {
        const db = self.db;
        const point: inside.Guard = try .begin(db);
        const ending = self.rights.ending;
        if (ending == .allowed) self.rights.ending = .guarded;
        defer self.rights.ending = ending;
        const next = self.blockInside(own) catch |err| {
            self.rights.ending = ending;
            const failed = self.fail(err);
            const caught = try self.owner.create(Caught);
            defer self.owner.destroy(caught);
            caught.* = .{ .err = failed, .detail = db.detail };
            const why = caught.detail.failure(failed);
            const handler = handlerOf(handlers, failed, why.sqlstate) orelse {
                point.end(db);
                return failed;
            };
            self.is_placed = false;
            if (failed == error.Stopped) interrupt.forget(db);
            try point.takeBack(db);
            point.end(db);
            db.detail = .{};
            const state: Value = .{ .text = why.sqlstate };
            try self.keep(handlers.state, state);
            try self.keep(handlers.message, .{ .text = why.message });
            const outer = self.caught;
            self.caught = caught;
            defer self.caught = outer;
            return self.statements(handler.statements);
        };
        point.end(db);
        return next;
    }

    fn handlerOf(
        handlers: *const tree.Handlers,
        err: EngineError,
        state: *const [5:0]u8,
    ) ?*const tree.Handler {
        switch (err) {
            error.OutOfMemory, error.StorageError, error.NotLeader, error.CommitUnknown => {
                return null;
            },
            // Nothing goes on if the session has to end.
            error.Stopped => {
                if (std.mem.eql(u8, state, "57P01")) return null;
                if (std.mem.eql(u8, state, interrupt.transaction_over.sqlstate)) return null;
            },
            else => {},
        }
        // What ASSERT gives, and query_canceled.
        const is_named = std.mem.eql(u8, state, "P0004") or std.mem.eql(u8, state, "57014");
        for (handlers.items) |*handler| for (handler.codes) |code| {
            const own = code orelse if (is_named) continue else return handler;
            if (condition_names.covers(&own, state)) return handler;
        };
        return null;
    }

    fn raiseOne(self: *Run, raise: *const tree.Raise) EngineError!void {
        const db = self.db;
        if (raise.is_again) {
            const caught = self.caught orelse {
                const text = "RAISE without parameters cannot be used outside an exception handler";
                return db.refuse("0Z002", "", text, .{});
            };
            db.detail = caught.detail;
            self.is_placed = true;
            return caught.err;
        }
        const gpa = self.scratch.allocator();
        var message: []const u8 = raise.condition;
        if (raise.format) |format| message = try self.formatted(format, raise.arguments);
        var state: [5:0]u8 = "P0001".*;
        if (raise.code) |code| state = code ++ [0:0]u8{};
        if (raise.format == null and message.len == 0) message = &state;
        var texts: std.EnumArray(tree.Raise.Kind, []const u8) = .initFill("");
        for (raise.options) |*option| {
            const text = try self.textOf(option.value, gpa);
            texts.set(option.kind, text);
            if (option.kind == .message) message = text;
            if (option.kind == .errcode) state = try self.codeOf(text);
        }
        if (raise.level != .exception) {
            return db.addNotice(&.{
                .level = switch (raise.level) {
                    .exception => unreachable, // SAFETY: it is none of these.
                    inline else => |level| @field(Level, @tagName(level)),
                },
                .sqlstate = if (raise.code == null and std.mem.eql(u8, &state, "P0001"))
                    if (raise.level == .warning) "01000".* else "00000".*
                else
                    state,
                .message = message,
                .detail = texts.get(.detail),
                .hint = texts.get(.hint),
            });
        }
        const detail = &db.detail;
        const shown = if (message.len > 0) message else " ";
        detail.set(error.FunctionFailed, &state, null, "{s}", .{shown});
        detail.about(.{
            .table = texts.get(.table),
            .column = texts.get(.column),
            .constraint = texts.get(.constraint),
        });
        detail.explain("{s}", .{texts.get(.detail)});
        detail.suggest("{s}", .{texts.get(.hint)});
        return error.FunctionFailed; // `fail` adds the place.
    }

    fn codeOf(self: *Run, text: []const u8) EngineError![5:0]u8 {
        if (condition_names.isCode(text)) return text[0..5].* ++ [0:0]u8{};
        for (&condition_names.conditions) |*condition| {
            if (std.mem.eql(u8, condition.name, text)) return condition.code.* ++ [0:0]u8{};
        }
        const why = "unrecognized exception condition \"{s}\"";
        return self.db.refuse("42704", "", why, .{text});
    }

    /// The text of RAISE with the values in the places of `%`. A NULL is `<NULL>`.
    fn formatted(
        self: *Run,
        format: []const u8,
        arguments: []const *tree.Sql,
    ) EngineError![]const u8 {
        const gpa = self.scratch.allocator();
        var text: std.ArrayList(u8) = .empty;
        var count: usize = 0;
        var i: usize = 0;
        while (i < format.len) : (i += 1) {
            if (format[i] != '%') {
                try text.append(gpa, format[i]);
            } else if (i + 1 < format.len and format[i + 1] == '%') {
                try text.append(gpa, '%');
                i += 1;
            } else {
                try text.appendSlice(gpa, try self.textOf(arguments[count], gpa));
                count += 1;
            }
        }
        return text.items;
    }

    fn textOf(self: *Run, sql: *tree.Sql, gpa: Allocator) EngineError![]const u8 {
        return switch (try self.evalFor(sql, .{ .column_type = .text })) {
            .plain => |value| if (value == .null_value) "<NULL>" else sentText(gpa, value),
            .record => unreachable, // SAFETY: a text of it is a plain value.
        };
    }

    /// A value as the server sends it.
    fn sentText(gpa: Allocator, value: Value) Allocator.Error![]const u8 {
        if (value == .boolean) return if (value.boolean) "t" else "f";
        return cast.format(gpa, value);
    }

    fn assertOne(self: *Run, condition: *tree.Sql, message: ?*tree.Sql) EngineError!void {
        if (try self.isTrue(condition)) return;
        const text = if (message) |sql|
            try self.textOf(sql, self.scratch.allocator())
        else
            "assertion failed";
        return self.db.failAs("P0004", error.FunctionFailed, "", "{s}", .{text});
    }

    fn diagnose(self: *Run, item: *const tree.Diagnosis) EngineError!void {
        const caught = self.caught;
        const why: failure_mod.Failure = if (caught) |own|
            own.detail.failure(own.err)
        else
            .{ .sqlstate = "00000", .message = "" };
        const text: []const u8 = switch (item.item) {
            .row_count => {
                const count: i64 = @intCast(self.row_count);
                return self.assign(&item.place, .{ .plain = .{ .integer = count } });
            },
            else => |own| text: {
                if (caught == null) {
                    const refused = "GET STACKED DIAGNOSTICS cannot be used outside an " ++
                        "exception handler";
                    return self.db.refuse("0Z002", "", refused, .{});
                }
                break :text switch (own) {
                    .returned_sqlstate => why.sqlstate,
                    .message_text => why.message,
                    .pg_exception_detail => why.detail,
                    .pg_exception_hint => why.hint,
                    .pg_exception_context => why.context,
                    .column_name => why.object.column,
                    .constraint_name => why.object.constraint,
                    .table_name => why.object.table,
                    .schema_name => if (why.object.table.len > 0) "public" else "",
                    .pg_datatype_name => "",
                    .row_count => unreachable, // SAFETY: it has a case of its own.
                };
            },
        };
        return self.assign(&item.place, .{ .plain = .{ .text = text } });
    }

    // ── Loops ──

    /// What the loop does after its statements, or null to go on with it.
    fn after(next: Next, label: []const u8) ?Next {
        return switch (next) {
            .on => null,
            .done => next,
            .exit => |name| if (isOwn(name, label)) .on else next,
            .again => |name| if (isOwn(name, label)) null else next,
        };
    }

    fn isOwn(name: []const u8, label: []const u8) bool {
        return name.len == 0 or std.ascii.eqlIgnoreCase(name, label);
    }

    fn loop(self: *Run, own: *const tree.Loop, label: []const u8) EngineError!Next {
        switch (own.kind) {
            .endless => while (true) {
                try interrupt.goOn();
                if (after(try self.statements(own.statements), label)) |next| return next;
            },
            .@"while" => |condition| while (true) {
                try interrupt.goOn();
                _ = self.scratch.reset(.retain_capacity);
                if (!try self.isTrue(condition)) return .on;
                if (after(try self.statements(own.statements), label)) |next| return next;
            },
            .numbers => return self.numberLoop(own, label),
            .rows => |*of| {
                // All rows are there before the first one is used, so that the statements of the
                // loop can change the tables.
                var arena: std.heap.ArenaAllocator = .init(self.db.allocator);
                defer arena.deinit();
                const wanted: inside.Wanted = .{
                    .has_columns = self.needsColumns(of.places),
                    .shown = try self.shownFor(of.places),
                };
                // PostgreSQL has a cursor without a name for it.
                self.db.cursors.last_unnamed +%= 1;
                const rows = try self.query(&of.query, wanted, arena.allocator());
                for (rows.rows) |row| {
                    try self.giveRow(of.places, rows.columns, row);
                    if (after(try self.statements(own.statements), label)) |next| {
                        self.setFound(1);
                        return next;
                    }
                }
                self.setFound(rows.rows.len);
                return .on;
            },
            .cursor => return self.cursorLoop(own, label),
            .elements => |*of| {
                const value = try self.plainValue(of.array);
                if (value == .null_value) {
                    const text = "FOREACH expression must not be null";
                    return self.db.refuse("22004", "", text, .{});
                }
                if (value != .array) {
                    const text = "FOREACH expression must yield an array";
                    return self.db.refuse("42804", "", text, .{});
                }
                // The statements of the loop can change the array.
                const copy = try value.dupe(self.owner);
                defer copy.free(self.owner);
                const list = try self.partsOf(of.places, copy.array, of.slice);
                defer self.owner.free(list);
                for (list) |element| {
                    try self.giveElement(of.places, element);
                    if (after(try self.statements(own.statements), label)) |next| return next;
                }
                self.setFound(list.len);
                return .on;
            },
        }
    }

    fn giveElement(self: *Run, places: []const tree.Place, element: Value) EngineError!void {
        if (places.len == 1) return self.assign(&places[0], .{ .plain = element });
        if (element == .null_value) return self.giveRow(places, &.{}, null);
        if (element == .record) return self.giveRow(places, &.{}, element.record.values);
        const text = "cannot assign non-composite value to a row variable";
        return self.db.refuse("42804", "", text, .{});
    }

    /// What FOREACH gives its variable, one after the other.
    fn partsOf(
        self: *Run,
        places: []const tree.Place,
        array: []const Value,
        slice: u32,
    ) EngineError![]const Value {
        const dimensions = array_part.dimensionsOf(array);
        if (slice > dimensions) {
            const text = "slice dimension ({d}) is out of the valid range 0..{d}";
            return self.db.refuse("2202E", "", text, .{ slice, dimensions });
        }
        const place = &places[0];
        const known = self.compiled.known[place.variable];
        const is_array = places.len == 1 and
            known == .plain and known.plain.column_type == .array;
        if (place.steps.len == 0 and is_array != (slice > 0)) {
            const text = if (is_array)
                "FOREACH loop variable must not be of an array type"
            else
                "FOREACH ... SLICE loop variable must be of an array type";
            return self.db.refuse("42804", "", "{s}", .{text});
        }
        return array_part.partsOf(self.owner, array, slice) catch |err| engine.evalError(err);
    }

    fn numberLoop(self: *Run, own: *const tree.Loop, label: []const u8) EngineError!Next {
        const of = &own.kind.numbers;
        const from = try self.limit(of.from, "lower bound");
        const to = try self.limit(of.to, "upper bound");
        const step = if (of.step) |sql| try self.limit(sql, "BY value") else 1;
        if (step <= 0) {
            const text = "BY value of FOR loop must be greater than zero";
            return self.db.refuse("22023", "", text, .{});
        }
        var number = from;
        var has_run = false;
        while (if (of.is_reverse) number >= to else number <= to) {
            try interrupt.goOn();
            has_run = true;
            // The statements can change the variable, but not the loop.
            self.slots[of.variable] = .{ .plain = .{ .integer = number } };
            if (after(try self.statements(own.statements), label)) |next| {
                self.setFound(1);
                return next;
            }
            number = if (of.is_reverse) number - step else number + step;
        }
        self.setFound(@intFromBool(has_run));
        return .on;
    }

    fn limit(self: *Run, sql: *tree.Sql, comptime what: []const u8) EngineError!i64 {
        const value = try self.plainValue(sql);
        if (value == .null_value) {
            const text = what ++ " of FOR loop cannot be null";
            return self.db.refuse("22004", "", text, .{});
        }
        const target: Target = .fromAst(.type_integer, .{});
        return (try convert(self.db, self.scratch.allocator(), value, target)).integer;
    }

    // ── Variables ──

    fn setFound(self: *Run, count: usize) void {
        self.slots[self.compiled.given.found] = .{ .plain = .{ .boolean = count > 0 } };
    }

    fn assign(self: *Run, place: *const tree.Place, value: Slot) EngineError!void {
        const variable = &self.compiled.body.variables[place.variable];
        if (place.steps.len == 0) return self.store(place.variable, value);
        switch (place.steps[0]) {
            .field => return self.assignField(place, value),
            .subscripts => {},
        }
        const known = self.compiled.known[place.variable];
        const has_parts = known == .plain and switch (known.plain.column_type) {
            .array, .jsonb => true,
            else => hstore_function.isOwn(known.plain),
        };
        if (!has_parts) {
            const text = "cannot subscript \"{s}\", which is no array";
            return self.db.refuse("42804", "", text, .{variable.name});
        }
        const held = &self.slots[place.variable].plain;
        return self.changePart(held, known.plain, variable.name, place.steps, value);
    }

    /// Gives a variable a value of its type.
    fn store(self: *Run, place: u32, value: Slot) EngineError!void {
        const variable = &self.compiled.body.variables[place];
        switch (self.compiled.known[place]) {
            .plain => |target| {
                const own = try self.plainOf(value);
                if (own == .null_value and variable.is_not_null) {
                    const text = "null value cannot be assigned to variable \"{s}\" declared " ++
                        "NOT NULL";
                    return self.db.refuse("22004", "", text, .{variable.name});
                }
                const scratch = self.scratch.allocator();
                try self.keep(place, try convert(self.db, scratch, own, target));
            },
            .record => |own_columns| {
                const record = try self.recordOf(value);
                if (record.isNull()) {
                    return self.replace(place, .{ .record = .{} });
                }
                const columns = own_columns orelse self.compiled.shapes.items[record.shape];
                try self.storeRow(place, columns, record.values);
            },
        }
    }

    /// Gives a record the values of a row, or NULL for those that are missing.
    fn storeRow(
        self: *Run,
        place: u32,
        columns: []const typing.Column,
        values: []const Value,
    ) EngineError!void {
        const own = try self.owner.alloc(Value, columns.len);
        @memset(own, .null_value);
        errdefer (Value{ .array = own }).free(self.owner);
        const scratch = self.scratch.allocator();
        for (own, columns, 0..) |*to, *column, i| {
            const value = if (i < values.len) values[i] else .null_value;
            to.* = try (try convert(self.db, scratch, value, column.type)).dupe(self.owner);
        }
        const shape = try self.shapeOf(columns);
        self.replace(place, .{ .record = .{ .shape = shape, .values = own } });
    }

    fn assignField(
        self: *Run,
        /// Its first step is the field.
        place: *const tree.Place,
        value: Slot,
    ) EngineError!void {
        const name = place.steps[0].field;
        const variable = &self.compiled.body.variables[place.variable];
        const slot = &self.slots[place.variable];
        if (slot.* != .record) {
            const text = "\"{s}.{s}\" is not a known variable";
            return self.db.refuse("42601", "", text, .{ variable.name, name });
        }
        if (slot.record.isNull()) {
            // The columns of `users%ROWTYPE` are known before it has a row, and those of OLD too.
            const shape = slot.record.shape;
            const known = if (shape > 0)
                self.compiled.shapes.items[shape]
            else
                self.compiled.known[place.variable].record;
            const columns = known orelse {
                const text = "record \"{s}\" is not assigned yet";
                return self.db.refuse("55000", "", text, .{variable.name});
            };
            try self.storeRow(place.variable, columns, &.{});
        }
        const columns = self.compiled.shapes.items[slot.record.shape];
        const index = for (columns, 0..) |*column, i| {
            if (std.ascii.eqlIgnoreCase(column.name, name)) break i;
        } else {
            const text = "record \"{s}\" has no field \"{s}\"";
            return self.db.refuse("42703", "", text, .{ variable.name, name });
        };
        const target = columns[index].type;
        const field = @constCast(&slot.record.values[index]); // The variable owns it.
        const rest = place.steps[1..];
        if (rest.len > 0) return self.changePart(field, target, variable.name, rest, value);
        const scratch = self.scratch.allocator();
        const new = try convert(self.db, scratch, try self.plainOf(value), target);
        const own = try new.dupe(self.owner);
        field.free(self.owner);
        field.* = own;
    }

    /// The value of a slot. It lasts until the next statement.
    fn plainOf(self: *Run, value: Slot) Allocator.Error!Value {
        const record = switch (value) {
            .plain => |plain| return plain,
            .record => |record| record,
        };
        if (record.isNull()) return .null_value;
        const columns = self.compiled.shapes.items[record.shape];
        const scratch = self.scratch.allocator();
        const names = try scratch.alloc([]const u8, columns.len);
        for (names, columns) |*name, *column| name.* = column.name;
        const joined = try record_mod.joinNames(scratch, names);
        return .{ .record = .{ .names = joined, .values = record.values } };
    }

    fn recordOf(self: *Run, value: Slot) EngineError!Record {
        const plain = switch (value) {
            .plain => |plain| plain,
            .record => |record| return record,
        };
        if (plain == .null_value) return .{};
        if (plain != .record) {
            const text = "cannot assign non-composite value to a record variable";
            return self.db.refuse("42804", "", text, .{});
        }
        const scratch = self.scratch.allocator();
        const columns = try scratch.alloc(typing.Column, plain.record.values.len);
        var names = plain.record.fieldNames();
        for (columns, plain.record.values) |*column, field| {
            const name = try scratch.dupe(u8, names.next());
            column.* = .{ .name = name, .type = .ofValue(field) };
        }
        return .{ .shape = try self.shapeOf(columns), .values = plain.record.values };
    }

    /// Changes a field, an element, a slice, or what the keys lead to, in the value of a variable.
    fn changePart(
        self: *Run,
        held: *Value,
        /// The type of the whole value.
        target: Target,
        /// The one of the variable.
        name: []const u8,
        path: []const tree.Step,
        value: Slot,
    ) EngineError!void {
        const scratch = self.scratch.allocator();
        const steps = try scratch.alloc(part_change.Step, path.len);
        var wanted = target;
        for (steps, path) |*step, own| switch (own) {
            .field => |field| {
                const names = if (wanted.modifier.composite) |composite| composite.names else "";
                wanted = part_change.fieldType(wanted, field, name) catch |err|
                    return engine.evalError(err);
                step.* = .{ .field = .{ .name = field, .names = names } };
            },
            .subscripts => |subscripts| if (wanted.column_type == .jsonb) {
                step.* = .{ .keys = try self.keysOf(subscripts) };
            } else if (hstore_function.isOwn(wanted)) {
                step.* = .{ .key = try self.keyOf(subscripts) };
                wanted = .{ .column_type = .text };
            } else {
                if (wanted.column_type != .array) {
                    const text = "cannot subscript type {f} because it does not support " ++
                        "subscripting";
                    const type_name: TypeName = .{ .target = wanted };
                    return self.db.refuse("42804", "", text, .{type_name});
                }
                const places = try self.placesOf(subscripts);
                step.* = .{ .elements = places };
                if (!array_part.hasSlice(places)) wanted = wanted.element();
            },
        };
        const new = try convert(self.db, scratch, try self.plainOf(value), wanted);
        if (steps.len == 1 and steps[0] == .elements) {
            if (try self.setElement(held, steps[0].elements, new)) return;
        }
        const changed = part_change.set(self.owner, held.*, steps, new) catch |err|
            return engine.evalError(err);
        held.free(self.owner);
        held.* = changed;
    }

    fn placesOf(
        self: *Run,
        subscripts: []const tree.Subscript,
    ) EngineError![]const array_part.Place {
        const places = try self.scratch.allocator().alloc(array_part.Place, subscripts.len);
        for (places, subscripts) |*place, subscript| place.* = .{
            .first = if (subscript.first) |first| try self.limitOf(first) else null,
            .last = if (subscript.last) |last| try self.limitOf(last) else null,
            .is_slice = subscript.is_slice,
        };
        return places;
    }

    /// Changes one element in its place, or adds one, so that a loop over a long array does not
    /// copy it each time. False if it is something else that has to change.
    fn setElement(
        self: *Run,
        held: *Value,
        places: []const array_part.Place,
        new: Value,
    ) Allocator.Error!bool {
        if (places.len > 1 or places[0].is_slice or held.* != .array) return false;
        const elements = @constCast(held.array); // The variable owns them.
        if (elements.len > 0 and elements[0] == .array) return false;
        const number = places[0].last.?;
        if (number < 1 or number > elements.len + 1) return false;
        const own = try new.dupe(self.owner);
        errdefer own.free(self.owner);
        const index: usize = @intCast(number - 1);
        if (index < elements.len) {
            elements[index].free(self.owner);
            elements[index] = own;
        } else {
            const longer = try self.owner.realloc(elements, index + 1);
            longer[index] = own;
            held.* = .{ .array = longer };
        }
        return true;
    }

    /// The keys and places in a JSONB.
    fn keysOf(self: *Run, subscripts: []const tree.Subscript) EngineError![]const Value {
        const scratch = self.scratch.allocator();
        const steps = try scratch.alloc(Value, subscripts.len);
        for (steps, subscripts) |*step, subscript| {
            if (subscript.is_slice) {
                const text = "jsonb subscript does not support slices";
                return self.db.refuse("42804", "", text, .{});
            }
            step.* = try self.plainValue(subscript.last.?);
        }
        return steps;
    }

    /// The key of an `hstore`.
    fn keyOf(self: *Run, subscripts: []const tree.Subscript) EngineError![]const u8 {
        const scratch = self.scratch.allocator();
        if (subscripts.len != 1 or subscripts[0].is_slice) {
            return engine.evalError(hstore.refuseSubscripts());
        }
        const value = try self.plainValue(subscripts[0].last.?);
        if (value == .null_value) {
            const text = "hstore subscript in assignment must not be null";
            return self.db.refuse("22004", "", text, .{});
        }
        return (try convert(self.db, scratch, value, .{ .column_type = .text })).text;
    }

    fn limitOf(self: *Run, sql: *tree.Sql) EngineError!i64 {
        const value = try self.plainValue(sql);
        if (value == .null_value) {
            const text = "array subscript in assignment must not be null";
            return self.db.refuse("22004", "", text, .{});
        }
        const target: Target = .{ .column_type = .integer };
        return (try convert(self.db, self.scratch.allocator(), value, target)).integer;
    }

    /// The places behind INTO get the columns of a row.
    fn giveRow(
        self: *Run,
        places: []const tree.Place,
        columns: []const typing.Column,
        /// Null if there is no row.
        row: ?[]const Value,
    ) EngineError!void {
        const first = &places[0];
        const is_record = places.len == 1 and first.steps.len == 0 and
            self.compiled.known[first.variable] == .record;
        if (is_record) {
            const own = self.compiled.known[first.variable].record orelse columns;
            return self.storeRow(first.variable, own, row orelse &.{});
        }
        for (places, 0..) |*place, i| {
            const values = row orelse &.{};
            var value: Value = if (i < values.len) values[i] else .null_value;
            const target = self.typeOfPlace(place);
            // A row of a cursor has the numbers of objects.
            if (i < columns.len and target != null and target.?.isText()) {
                const scratch = self.scratch.allocator();
                value = object_names.shown(self.db, scratch, value, &columns[i]) catch |err|
                    return engine.evalError(err);
            }
            try self.assign(place, .{ .plain = value });
        }
    }

    // ── SQL ──

    fn ready(self: *Run, sql: *const tree.Sql) EngineError!*const Found {
        const compiled = self.compiled;
        const list = &compiled.sql[sql.number];
        // Another path can find other tables. The function itself can have set it.
        try self.db.usePath();
        const version = self.db.pages.schema_change_count +% self.db.catalog.path.key;
        const scratch = self.scratch.allocator();
        const shapes = try scratch.alloc(u32, self.slots.len);
        for (shapes, self.slots) |*shape, *slot| {
            shape.* = if (slot.* == .record) slot.record.shape else 0;
        }
        for (list.items) |*entry| {
            if (entry.schema != version or !std.mem.eql(u32, entry.shapes, shapes)) continue;
            if (!entry.transition.eql(self.transition)) continue;
            if (std.mem.eql(u8, entry.table, self.fired_table)) return &entry.found;
        }
        const arena = compiled.arena.allocator();
        const known = try arena.dupe(Known, compiled.known);
        for (known, shapes) |*own, shape| {
            if (own.* == .record and shape > 0) own.* = .{ .record = compiled.shapes.items[shape] };
        }
        var finder: names_mod.Finder = .{
            .db = self.db,
            .arena = &compiled.arena,
            .body = &compiled.body,
            .known = known,
            .row_types = try self.rowTypes(arena),
            .parameter_count = compiled.parameter_count,
            .sql = sql,
            .transition = self.transition,
        };
        const found = try finder.find();
        if (found.code == .expr) try self.checkNames(&found);
        try list.append(arena, .{
            .schema = version,
            .shapes = try arena.dupe(u32, shapes),
            .transition = .{
                .old = try arena.dupe(u8, self.transition.old),
                .new = try arena.dupe(u8, self.transition.new),
            },
            .table = try arena.dupe(u8, self.fired_table),
            .found = found,
        });
        return &list.items[list.items.len - 1].found;
    }

    /// The types of the records, those of NEW and OLD too.
    fn rowTypes(self: *const Run, arena: Allocator) EngineError![]const ?*const Composite {
        const own = self.compiled.row_types;
        const first = self.compiled.given.trigger orelse return own;
        const types = try arena.dupe(?*const Composite, own);
        const fired = try rowTypeOf(self.db, self.fired_table);
        for ([_]TriggerVariable{ .new, .old }) |variable| {
            types[first + @backingInt(variable)] = fired;
        }
        return types;
    }

    /// Refuses an expression that names something which is not there. A statement has that check
    /// when it runs.
    fn checkNames(self: *Run, found: *const Found) EngineError!void {
        if (found.code.expr.* == .column_ref) return; // A variable alone.
        var arena: ast.AstArena = .init(self.db.allocator);
        defer arena.deinit();
        const gpa = arena.allocator();
        var values: names_mod.Values = .{
            .arena = gpa,
            .uses = found.uses,
            .names = found.names,
            .values = try self.valuesOf(found),
        };
        const expr = try rewrite.map(gpa, &values, *const ast.Expr, found.code.expr);
        const columns = [_]ast.ResultColumn{.{ .expr = .{ .value = expr } }};
        _ = try self.db.planOf(&arena, .{ .select = .{ .columns = &columns } }, &.{}, .none);
    }

    fn valuesOf(self: *Run, found: *const Found) Allocator.Error![]Value {
        const values = try self.scratch.allocator().alloc(Value, found.uses.len);
        for (values, found.uses) |*value, *use| {
            const slot = self.slots[use.variable];
            const field = use.field orelse {
                value.* = try self.plainOf(slot);
                continue;
            };
            const fields = slot.record.values;
            value.* = if (field < fields.len) fields[field] else .null_value;
        }
        return values;
    }

    /// The value of an expression. It lasts until the next statement.
    fn eval(self: *Run, sql: *const tree.Sql) EngineError!Slot {
        const found = (try self.ready(sql)).*;
        const scratch = self.scratch.allocator();
        switch (found.code) {
            .record => |variable| return self.slots[variable],
            .statement => unreachable, // SAFETY: the parser has made it an expression.
            .expr => |expr| {
                const row: Row = .{
                    .columns = found.names,
                    .values = try self.valuesOf(&found),
                    .allocator = Allocator.failing,
                };
                return .{ .plain = try self.db.valueOf(scratch, expr, &row) };
            },
        }
    }

    /// The type of a variable. Null for a record.
    fn typeOf(self: *const Run, variable: u32) ?Target {
        const known = self.compiled.known[variable];
        return if (known == .plain) known.plain else null;
    }

    /// The type of a variable, of a field of a record or of an element. Null if it is not known.
    fn typeOfPlace(self: *const Run, place: *const tree.Place) ?Target {
        if (place.steps.len == 0) return self.typeOf(place.variable);
        if (place.steps.len > 1) return null;
        switch (place.steps[0]) {
            .subscripts => {
                const list = self.typeOf(place.variable) orelse return null;
                return if (list.column_type == .array) list.element() else null;
            },
            .field => |name| {
                const slot = &self.slots[place.variable];
                const known = self.compiled.known[place.variable];
                const has_shape = slot.* == .record and slot.record.shape > 0;
                const columns = if (has_shape)
                    self.compiled.shapes.items[slot.record.shape]
                else if (known == .record)
                    known.record orelse return null
                else
                    return null;
                return for (columns) |*column| {
                    if (std.ascii.eqlIgnoreCase(column.name, name)) break column.type;
                } else null;
            },
        }
    }

    /// The type of the values that the function gives. Null if it gives rows or nothing.
    fn resultType(self: *const Run) ?Target {
        const function = self.function orelse return null;
        return if (function.result.kind == .value) function.result.kind.value else null;
    }

    /// As `eval`, for a place of a type. It gets the name of an object if it is for no numbers.
    fn evalFor(self: *Run, sql: *const tree.Sql, target: ?Target) EngineError!Slot {
        const value = try self.eval(sql);
        const wanted = target orelse return value;
        const inner = if (wanted.column_type == .array) wanted.element() else wanted;
        if (inner.column_type == .integer) return value;
        const plain = switch (value) {
            .plain => |plain| plain,
            .record => |record| return if (wanted.isText()) self.shownRow(record) else value,
        };
        const name = (try self.ready(sql)).text_function orelse return value;
        const function = system_function.find(name).?; // SAFETY: `textFunction` has its name.
        const scratch = self.scratch.allocator();
        const text = system_function.run(self.db, scratch, function, &.{plain}) catch |err|
            return engine.evalError(err);
        return .{ .plain = text };
    }

    /// A record as a value, with the names of the objects in it.
    fn shownRow(self: *Run, record: Record) EngineError!Slot {
        const plain = try self.plainOf(.{ .record = record });
        if (plain == .null_value) return .{ .plain = plain };
        const scratch = self.scratch.allocator();
        const column: typing.Column = .{
            .name = "",
            .type = .{ .column_type = .record },
            .fields = self.compiled.shapes.items[record.shape],
        };
        const own = object_names.shown(self.db, scratch, plain, &column) catch |err|
            return engine.evalError(err);
        return .{ .plain = own };
    }

    fn plainValue(self: *Run, sql: *const tree.Sql) EngineError!Value {
        return self.plainOf(try self.eval(sql));
    }

    fn isTrue(self: *Run, sql: *const tree.Sql) EngineError!bool {
        const value = try self.plainValue(sql);
        if (value == .null_value) return false;
        const target: Target = .{ .column_type = .boolean };
        return (try convert(self.db, self.scratch.allocator(), value, target)).boolean;
    }

    /// A statement with the values of its variables.
    fn statementOf(self: *Run, sql: *const tree.Sql) EngineError!ast.Stmt {
        const found = (try self.ready(sql)).*;
        const scratch = self.scratch.allocator();
        if (found.uses.len == 0) return found.code.statement;
        var values: names_mod.Values = .{
            .arena = scratch,
            .uses = found.uses,
            .names = found.names,
            .values = try self.valuesOf(&found),
        };
        return rewrite.map(scratch, &values, ast.Stmt, found.code.statement);
    }

    /// The rows of a query. `gpa` owns them.
    fn query(
        self: *Run,
        own: *const tree.Query,
        wanted: inside.Wanted,
        gpa: Allocator,
    ) EngineError!inside.Rows {
        const stmt = switch (own.*) {
            .plain => |sql| stmt: {
                self.sql = sql.text;
                break :stmt try self.statementOf(sql);
            },
            .dynamic => |*dynamic| stmt: {
                const text = try self.dynamicOf(dynamic);
                self.sql = text.sql;
                const stmt = text.stmt orelse return self.refuseToOpen(text.sql);
                if (!givesRows(&stmt)) return self.refuseToOpen(text.sql);
                break :stmt stmt;
            },
        };
        const rows = try self.readInto(gpa, stmt, wanted);
        self.sql = "";
        return rows;
    }

    /// Whether one record gets a whole row, and has to know its columns.
    fn needsColumns(self: *const Run, places: []const tree.Place) bool {
        const first = &places[0];
        if (places.len != 1 or first.steps.len > 0) return false;
        const known = self.compiled.known[first.variable];
        return known == .record and known.record == null;
    }

    /// Runs a query or a statement that changes rows. The rows last until the next statement.
    fn read(self: *Run, stmt: ast.Stmt, wanted: inside.Wanted) EngineError!inside.Rows {
        return self.readInto(self.scratch.allocator(), stmt, wanted);
    }

    fn readInto(
        self: *Run,
        gpa: Allocator,
        stmt: ast.Stmt,
        wanted: inside.Wanted,
    ) EngineError!inside.Rows {
        try self.checkCanRun(&stmt);
        const rows = try inside.read(self.db, gpa, stmt, wanted);
        self.row_count = rows.count;
        return rows;
    }

    fn checkCanRun(self: *Run, stmt: *const ast.Stmt) EngineError!void {
        const word = switch (stmt.*) {
            .select, .explain, .show => return,
            .insert => "INSERT",
            .update => "UPDATE",
            .delete => "DELETE",
            .merge => "MERGE",
            else => return self.db.refuse("0A000", "", "the statement gives no rows", .{}),
        };
        if (!self.rights.can_write) {
            const text = "{s} is not allowed in a non-volatile function";
            return self.db.refuse("0A000", "", text, .{word});
        }
    }

    fn runSql(self: *Run, sql: *tree.Sql, into: ?*const tree.Into) EngineError!void {
        self.sql = sql.text;
        if (!isPlanned(sql)) return self.define(sql.text);
        const stmt = try self.statementOf(sql);
        if (into == null and givesRows(&stmt)) {
            const failed =
                self.db.refuse("42601", "", "query has no destination for result data", .{});
            const text = "If you want to discard the results of a SELECT, use PERFORM instead.";
            self.db.detail.suggest(text, .{});
            self.sql = "";
            return failed;
        }
        const rows = try self.read(stmt, try self.wantedFor(stmt, into));
        self.sql = "";
        if (stmt == .select or changesRows(&stmt)) self.setFound(rows.count);
        if (into) |own| try self.takeRow(own, &rows, changesRows(&stmt));
    }

    /// CALL. The variables that stand for OUT parameters get their values.
    fn callSql(self: *Run, sql: *const tree.Sql) EngineError!void {
        self.sql = sql.text;
        const found = (try self.ready(sql)).*;
        const stmt = try self.statementOf(sql);
        const procedure = try routine.procedureCalled(self.db, &stmt.call, &.{});
        const scratch = self.scratch.allocator();
        var places: std.ArrayList(u32) = .empty;
        const named = found.code.statement.call.args;
        for (procedure.declared, 0..) |*parameter, i| {
            if (!parameter.mode.isOutput()) continue;
            const use = if (i < named.len) useOf(&found, named[i]) else null;
            const own = use orelse {
                self.sql = "";
                const text = "procedure parameter \"{s}\" is an output parameter but " ++
                    "corresponding argument is not writable";
                return self.db.refuse("42601", "", text, .{parameter.name});
            };
            try places.append(scratch, own);
        }
        if (self.compiled.is_sql and places.items.len > 0) {
            return self.db.refuse("0A000", "", no_outputs_in_sql, .{});
        }
        const db = self.db;
        const values = try routine.readArguments(db, scratch, procedure, stmt.call.args);
        const can_end = self.rights.ending == .allowed;
        const ending: Ending = if (can_end) .allowed else .never;
        const outputs = try callProcedure(db, scratch, procedure, values, ending);
        self.sql = "";
        for (places.items, outputs) |place, value| {
            const use = &found.uses[place];
            const plain: Slot = .{ .plain = value };
            const variable = &self.compiled.body.variables[use.variable];
            if (variable.is_constant) {
                const text = "variable \"{s}\" is declared CONSTANT";
                return db.refuse("22005", "", text, .{variable.name});
            }
            const field = use.field orelse {
                try self.store(use.variable, plain);
                continue;
            };
            const columns = self.compiled.shapes.items[self.slots[use.variable].record.shape];
            const steps: []const tree.Step = &.{.{ .field = columns[field].name }};
            try self.assignField(&.{ .variable = use.variable, .steps = steps }, plain);
        }
    }

    /// The place among the uses of the variable that an argument is, or null for another one.
    fn useOf(found: *const Found, argument: *const ast.Expr) ?u32 {
        if (argument.* != .column_ref or argument.column_ref.prefix != null) return null;
        for (found.names, 0..) |name, i| {
            if (std.mem.eql(u8, name, argument.column_ref.name)) return @intCast(i);
        }
        return null;
    }

    fn givesRows(stmt: *const ast.Stmt) bool {
        return switch (stmt.*) {
            .select, .explain, .show => true,
            inline .insert, .update, .delete => |*change| change.returning != null,
            else => false,
        };
    }

    fn changesRows(stmt: *const ast.Stmt) bool {
        return switch (stmt.*) {
            .select, .explain, .show => false,
            else => true,
        };
    }

    /// Whether the statement is one of those that read or change rows, or tell about them.
    fn isPlanned(sql: *const tree.Sql) bool {
        return switch (sql.tokens[0].type) {
            .kw_select, .kw_with, .kw_values, .kw_table, .left_paren => true,
            .kw_insert, .kw_update, .kw_delete, .kw_merge => true,
            .kw_explain, .kw_show => true,
            else => false,
        };
    }

    fn isCall(sql: *const tree.Sql) bool {
        return std.ascii.startsWithIgnoreCase(sql.text, "call") and
            sql.tokens[0].len == "call".len;
    }

    /// INTO needs only the first row of a query, and the second one to know that it is there.
    fn wantedFor(
        self: *Run,
        stmt: ast.Stmt,
        into: ?*const tree.Into,
    ) Allocator.Error!inside.Wanted {
        const own = into orelse return .{};
        return .{
            .rows_max = if (changesRows(&stmt)) null else if (own.is_strict) 2 else 1,
            .has_columns = self.needsColumns(own.places),
            .shown = try self.shownFor(own.places),
        };
    }

    /// Which columns of a row get the name of an object. A variable for a number wants the number.
    fn shownFor(self: *Run, places: []const tree.Place) Allocator.Error!typing.Shown {
        const scratch = self.scratch.allocator();
        const first = self.compiled.known[places[0].variable];
        if (places.len == 1 and places[0].steps.len == 0 and first == .record) {
            const columns = first.record orelse return .none;
            const some = try scratch.alloc(bool, columns.len);
            for (some, columns) |*to, *column| to.* = column.type.isText();
            return .{ .some = some };
        }
        const some = try scratch.alloc(bool, places.len);
        for (some, places) |*to, *place| {
            const target = self.typeOfPlace(place);
            // A text of the statement that made a record has no type.
            to.* = target != null and (target.?.isText() or target.?.column_type == .untyped);
        }
        return .{ .some = some };
    }

    fn takeRow(
        self: *Run,
        into: *const tree.Into,
        rows: *const inside.Rows,
        /// A statement that changes rows can only give one.
        is_single: bool,
    ) EngineError!void {
        const count = rows.rows.len;
        if (count == 0 and into.is_strict) {
            return self.db.refuse("P0002", "", "query returned no rows", .{});
        }
        if (count > 1 and (into.is_strict or is_single)) {
            const failed = self.db.refuse("P0003", "", "query returned more than one row", .{});
            const text = "Make sure the query returns a single row, or use LIMIT 1.";
            self.db.detail.suggest(text, .{});
            return failed;
        }
        try self.giveRow(into.places, rows.columns, if (count > 0) rows.rows[0] else null);
    }

    // ── Cursors ──

    /// The name that the variable has, or null.
    fn cursorName(self: *const Run, variable: u32) ?[]const u8 {
        const value = self.slots[variable].plain;
        return if (value == .text) value.text else null;
    }

    fn cursorOf(self: *Run, variable: u32) EngineError!*Cursor {
        if (self.cursorName(variable)) |name| return cursor_mod.existing(self.db, name);
        const name = self.compiled.body.variables[variable].name;
        return self.db.refuse("22004", "", "cursor variable \"{s}\" is null", .{name});
    }

    fn open(self: *Run, own: *const tree.Open) EngineError!*Cursor {
        const name = self.cursorName(own.variable);
        if (name) |taken| try cursor_mod.checkIsFree(self.db, taken);
        const is_scroll, const query_of = switch (own.query) {
            .given => |*given| .{ given.is_scroll, given.query },
            .declared => |arguments| query: {
                const declared = self.compiled.body.variables[own.variable].cursor.?;
                const values = try self.scratch.allocator().alloc(Slot, arguments.len);
                for (values, arguments) |*value, argument| value.* = try self.eval(argument);
                for (declared.parameters, values) |place, value| try self.store(place, value);
                break :query .{ declared.is_scroll, tree.Query{ .plain = declared.query } };
            },
        };
        const text: Text = switch (query_of) {
            .plain => |sql| .{
                .sql = sql.text,
                .stmt = if (isPlanned(sql)) try self.statementOf(sql) else null,
            },
            .dynamic => |*dynamic| try self.dynamicOf(dynamic),
        };
        const stmt = text.stmt orelse return self.refuseToOpen(text.sql);
        const has_plan = stmt != .call and stmt != .explain and stmt != .show;
        if (!has_plan or !givesRows(&stmt)) return self.refuseToOpen(text.sql);
        try self.checkCanRun(&stmt);
        if (stmt != .select) try inside.checkCanChange(self.db);
        self.sql = text.sql;
        const cursor = try cursor_mod.open(self.db, stmt, &.{
            .name = name,
            .statement = text.sql,
            .is_scroll = is_scroll,
        });
        self.sql = "";
        if (name == null) try self.keep(own.variable, .{ .text = cursor.name });
        return cursor;
    }

    /// For a statement that gives no rows.
    fn refuseToOpen(self: *Run, sql: []const u8) EngineError {
        var words = std.mem.tokenizeAny(u8, sql, &std.ascii.whitespace);
        const first = try std.ascii.allocUpperString(self.gpa, words.next() orelse "");
        const has_more = for ([_][]const u8{ "CREATE", "ALTER", "DROP" }) |word| {
            if (std.mem.eql(u8, first, word)) break true;
        } else false;
        const second = if (has_more) words.next() orelse "" else "";
        const text = "cannot open {s}{s}{s} query as cursor";
        const space = if (second.len > 0) " " else "";
        const more = try std.ascii.allocUpperString(self.gpa, second);
        return self.db.refuse("42P11", "", text, .{ first, space, more });
    }

    fn fetch(self: *Run, own: *const tree.Fetch) EngineError!void {
        const cursor = try self.cursorOf(own.variable);
        const step = if (own.count) |count| try self.stepOf(own.step, count) else own.step;
        if (own.is_move) {
            self.row_count = try cursor.move(self.db, step, .nothing);
        } else {
            const row = try cursor.fetchRow(self.db, self.scratch.allocator(), step);
            self.row_count = @intFromBool(row != null);
            try self.giveRow(own.places, cursor.columns, row);
        }
        self.setFound(self.row_count);
    }

    /// The step with a number that the function has worked out.
    fn stepOf(self: *Run, step: ast.CursorStep, sql: *tree.Sql) EngineError!ast.CursorStep {
        const value = try self.plainValue(sql);
        if (value == .null_value) {
            const text = "relative or absolute cursor position is null";
            return self.db.refuse("22004", "", text, .{});
        }
        const integer: Target = .fromAst(.type_integer, .{});
        const count = (try convert(self.db, self.scratch.allocator(), value, integer)).integer;
        return switch (step) {
            .by => |unit| .{ .by = unit * count },
            .past => |unit| .{ .past = unit * count },
            .to => |unit| .{ .to = unit * count },
            .to_end, .to_start => step, // They have no number.
        };
    }

    fn cursorLoop(self: *Run, own: *const tree.Loop, label: []const u8) EngineError!Next {
        const db = self.db;
        const of = &own.kind.cursor;
        const had_name = self.cursorName(of.variable) != null;
        const cursor = try self.open(&.{
            .variable = of.variable,
            .query = .{ .declared = of.arguments },
        });
        const number = cursor.number;
        cursor.is_pinned = true;
        errdefer db.cursors.closeNumber(number);
        const places = [_]tree.Place{.{ .variable = of.record }};
        var has_rows = false;
        const next: Next = while (true) {
            try interrupt.goOn();
            _ = self.scratch.reset(.retain_capacity);
            const row = try cursor.fetchRow(db, self.scratch.allocator(), .{ .by = 1 }) orelse
                break .on;
            has_rows = true;
            try self.giveRow(&places, cursor.columns, row);
            if (after(try self.statements(own.statements), label)) |next| break next;
        };
        db.cursors.closeNumber(number);
        if (!had_name) self.replace(of.variable, .{ .plain = .null_value });
        self.setFound(@intFromBool(has_rows));
        return next;
    }

    // ── EXECUTE ──

    /// A text as a statement. `stmt` is null if it is one like CREATE TABLE.
    const Text = struct { sql: []const u8, stmt: ?ast.Stmt };

    fn dynamicOf(self: *Run, dynamic: *const tree.Dynamic) EngineError!Text {
        const db = self.db;
        const scratch = self.scratch.allocator();
        const value = try self.plainValue(dynamic.text);
        if (value == .null_value) {
            const text = "query string argument of EXECUTE is null";
            return db.refuse("22004", "", text, .{});
        }
        const sql = try cast.format(scratch, value);
        const values = try scratch.alloc(Value, dynamic.arguments.len);
        const types = try scratch.alloc(Target, dynamic.arguments.len);
        const arena = try scratch.create(ast.AstArena);
        arena.* = .init(scratch);
        for (values, types, dynamic.arguments) |*to, *target, argument| {
            to.* = try self.plainValue(argument);
            const found = (try self.ready(argument)).*;
            target.* = try names_mod.typeOf(db, arena, &found, to.*);
        }
        const stmt = try inside.parse(db, arena, sql, self.transition);
        switch (stmt) {
            .select, .insert, .update, .delete, .merge, .call, .explain, .show => {},
            .transaction => |own| switch (own) {
                .set, .set_session, .set_constraints => return .{ .sql = sql, .stmt = null },
                else => {
                    const text = "EXECUTE of transaction commands is not implemented";
                    return db.refuse("0A000", "", text, .{});
                },
            },
            else => return .{ .sql = sql, .stmt = null },
        }
        var arguments: names_mod.Arguments = .{
            .arena = scratch,
            .values = values,
            .types = types,
        };
        const bound = try rewrite.map(scratch, &arguments, ast.Stmt, stmt);
        if (arguments.has_missing) {
            const text = "EXECUTE has a parameter that USING does not give";
            return db.refuse("42P02", "", text, .{});
        }
        return .{ .sql = sql, .stmt = bound };
    }

    fn execute(
        self: *Run,
        dynamic: *const tree.Dynamic,
        into: ?*const tree.Into,
    ) EngineError!void {
        const text = try self.dynamicOf(dynamic);
        const stmt = text.stmt orelse {
            if (into != null) {
                const refused = "INTO used with a command that cannot return data";
                return self.db.refuse("42601", "", refused, .{});
            }
            self.sql = text.sql;
            return self.define(text.sql);
        };
        self.sql = text.sql;
        if (stmt == .call) return self.callDynamic(&stmt.call, into);
        const rows = try self.read(stmt, try self.wantedFor(stmt, into));
        self.sql = "";
        // Unlike other statements, EXECUTE leaves FOUND as it is.
        const own = into orelse return;
        try self.takeRow(own, &rows, changesRows(&stmt));
    }

    /// Runs a statement such as CREATE TABLE.
    fn define(self: *Run, sql: []const u8) EngineError!void {
        const db = self.db;
        const scratch = self.scratch.allocator();
        const arena = try scratch.create(ast.AstArena);
        arena.* = .init(scratch);
        const stmt = try inside.parse(db, arena, sql, self.transition);
        const is_setting = stmt == .set or stmt == .reset or stmt == .transaction;
        if (stmt == .transaction) switch (stmt.transaction) {
            .set, .set_session, .set_constraints => {},
            else => return self.refuseTransaction(&stmt.transaction),
        };
        if (stmt == .vacuum or stmt == .copy) {
            const text = "this statement is not supported in PL/pgSQL";
            return db.refuse("0A000", "", text, .{});
        }
        if (!self.rights.can_write and !is_setting) {
            const text = "a function that is not volatile cannot change the schema";
            return db.refuse("0A000", "", text, .{});
        }
        const is_refresh = stmt == .refresh;
        self.row_count =
            try inside.runText(db, sql, if (is_refresh) .fills_view else .changes_schema);
    }

    /// CALL in EXECUTE. As in PostgreSQL, the procedure cannot end the transaction there.
    fn callDynamic(
        self: *Run,
        stmt: *const ast.CallStmt,
        into: ?*const tree.Into,
    ) EngineError!void {
        const db = self.db;
        const scratch = self.scratch.allocator();
        const procedure = try routine.procedureCalled(db, stmt, &.{});
        const values = try routine.readArguments(db, scratch, procedure, stmt.args);
        const outputs = try callProcedure(db, scratch, procedure, values, .never);
        self.sql = "";
        const own = into orelse return;
        if (outputs.len == 0) {
            const text = "INTO used with a command that cannot return data";
            return db.refuse("42601", "", text, .{});
        }
        const columns = try scratch.alloc(typing.Column, outputs.len);
        for (columns, procedure.outputs) |*column, *output| {
            column.* = .{ .name = output.name, .type = output.type };
        }
        return self.giveRow(own.places, columns, outputs);
    }

    fn refuseTransaction(self: *Run, stmt: *const ast.TransactionStmt) EngineError {
        if (self.compiled.is_sql) {
            const word = switch (stmt.*) {
                .begin => "BEGIN",
                .commit => "COMMIT",
                .savepoint => "SAVEPOINT",
                .release => "RELEASE",
                .rollback => "ROLLBACK",
                .set, .set_session, .set_constraints => "SET",
            };
            const text = "{s} is not allowed in an SQL function";
            return self.db.refuse("0A000", "", text, .{word});
        }
        self.sql = "";
        const text = "unsupported transaction command in PL/pgSQL";
        return self.db.refuse("0A000", "", text, .{});
    }
};

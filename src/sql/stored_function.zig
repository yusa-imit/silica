//! A function that a user has made, and its record in the catalog.
//!
//! Numbers are little-endian, and a text has its length (u32) before it.
//!
//!   0xffff: u16, version: u8, flags: u8, language, body
//!   count: u16, parameters: mode: u8, name, type, DEFAULT
//!   whether the result is a set: u8, its kind: u8, and its type, or the name of its table
//!   the path of its own, if that is its only setting
//!   the settings that it has while it runs, if they are others, count: u16, `name=value`
//!   of an aggregate: SFUNC, STYPE, FINALFUNC, its flags: u8, INITCOND if it has one,
//!   count: u16, the options that change nothing: name, value
//!
//! A type has the number of its `ColumnType`, the bytes of its modifier, and its name if the user
//! has made it. Older records begin with the number of their parameters, and their types are only
//! numbers, see `ast.DataType.ofSilica2`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const polymorphic = @import("polymorphic.zig");
const count16 = @import("table_record.zig").count16;
const sql_function = @import("sql_function.zig");
const TypeModifier = catalog.TypeModifier;

pub const StoredFunction = struct {
    name: []const u8,
    /// Those that a call has a value for.
    parameters: []const Parameter,
    /// The columns of the result that have a name: OUT and INOUT, or those of RETURNS TABLE.
    outputs: []const Parameter = &.{},
    /// All of them, in the order of the statement.
    declared: []const Parameter,
    result: Result,
    language: Language,
    /// The name of the language in the statement.
    language_name: []const u8,
    body: []const u8,
    volatility: ast.FunctionVolatility = .vol,
    /// The result is NULL if an argument is, without a call.
    is_strict: bool = false,
    /// Whether CREATE PROCEDURE has made it, so that only CALL runs it.
    is_procedure: bool = false,
    /// Whether the body runs statement after statement. Otherwise it is a query in SQL that can run
    /// like a subquery.
    has_statements: bool = false,
    /// The settings that a call has, as `stored_setting.zig` has them.
    settings: []const []const u8 = &.{},
    /// SECURITY DEFINER: it works with the privileges of its owner.
    is_definer: bool = false,
    /// What CREATE AGGREGATE has made it of. Such a function has neither a language nor a body.
    aggregate: ?Aggregate = null,

    /// See `own_aggregate.zig`. The names are those of the catalog.
    pub const Aggregate = struct {
        /// SFUNC
        step: []const u8,
        /// STYPE
        state: cast.Target,
        /// FINALFUNC. Empty if the last state is the result.
        final: []const u8 = "",
        /// INITCOND
        initial: ?[]const u8 = null,
        /// FINALFUNC_EXTRA
        has_extra: bool = false,
        final_changes: ast.AggregateDefinition.FinalChanges = .none,
        others: []const ast.AggregateDefinition.Option = &.{},

        /// What the statement says of a part that Silica only keeps.
        pub fn option(self: *const Aggregate, name: []const u8) ?[]const u8 {
            return for (self.others) |*own| {
                if (std.mem.eql(u8, own.name, name)) break own.value;
            } else null;
        }

        /// Whether it calls the function with this name in the catalog.
        pub fn calls(self: *const Aggregate, name: []const u8) bool {
            return std.mem.eql(u8, self.step, name) or std.mem.eql(u8, self.final, name);
        }
    };

    /// Its name in the catalog.
    pub fn keptName(self: *const StoredFunction) []const u8 {
        return polymorphic.keptName(self.name);
    }

    /// Whether it gives rows with columns of their own, and not values of one type.
    pub fn givesRows(self: *const StoredFunction) bool {
        return self.result.kind == .row or self.result.kind == .record;
    }

    /// Whether the statement has RETURNS TABLE.
    pub fn hasTable(self: *const StoredFunction) bool {
        return self.outputs.len > 0 and self.outputs[0].mode == .table;
    }

    /// The parameters that have an argument in a call: in CALL also those that are only OUT.
    pub fn arguments(self: *const StoredFunction) []const Parameter {
        return if (self.is_procedure) self.declared else self.parameters;
    }

    pub fn isVariadic(self: *const StoredFunction) bool {
        const parameters = self.arguments();
        return parameters.len > 0 and parameters[parameters.len - 1].mode == .variadic;
    }

    /// Whether a call can have this many arguments. The parser has put those of a VARIADIC
    /// parameter into one array.
    pub fn takesCount(self: *const StoredFunction, count: usize) bool {
        return count >= self.requiredCount() and count <= self.arguments().len;
    }

    /// Whether a call can change rows, and sees what the statement around it has done so far.
    pub fn canWrite(self: *const StoredFunction) bool {
        return self.language != .unknown and self.volatility == .vol;
    }

    /// How many arguments a call has to have at least.
    pub fn requiredCount(self: *const StoredFunction) usize {
        const parameters = self.arguments();
        var count = parameters.len;
        while (count > 0 and parameters[count - 1].default_sql.len > 0) count -= 1;
        return count;
    }
};

pub const Language = enum {
    sql,
    plpgsql,
    /// Silica 2.0 and older kept functions of any language, and could not run them.
    unknown,

    pub fn of(name: []const u8) Language {
        if (std.ascii.eqlIgnoreCase(name, "sql")) return .sql;
        return if (std.ascii.eqlIgnoreCase(name, "plpgsql")) .plpgsql else .unknown;
    }
};

pub const Parameter = struct {
    /// Empty if it has none.
    name: []const u8,
    type: cast.Target,
    /// If the statement has `anyelement`, `record` or their like, and `type` is the one of an
    /// argument.
    stated: ?cast.Target = null,
    mode: ast.ParameterMode = .in,
    /// Empty if a call has to give a value.
    default_sql: []const u8 = "",

    /// The type in the statement.
    pub fn declaredType(self: *const Parameter) cast.Target {
        return self.stated orelse self.type;
    }
};

/// What a function gives.
pub const Result = struct {
    /// Any number of rows, and not one.
    is_set: bool = false,
    kind: Kind,

    pub const Kind = union(enum) {
        value: cast.Target,
        /// A row of the table with this name.
        row: []const u8,
        /// A row with the columns of `outputs`. If there are none, a call says which it has.
        record,
        /// RETURNS void. It is NULL in an expression.
        nothing,
        /// RETURNS trigger. Only a trigger can call it.
        trigger,
    };
};

/// Older records have no setting but this one.
const path_setting = "search_path=";

const mark = 0xffff;
const version_now = 1;

const Flags = packed struct(u8) {
    volatility: enum(u2) { immutable, stable, vol },
    is_strict: bool,
    is_procedure: bool,
    /// The function has a path of its own, and no other setting.
    has_path: bool = false,
    is_definer: bool = false,
    is_aggregate: bool = false,
    has_settings: bool = false,
};

const AggregateFlags = packed struct(u8) {
    has_initial: bool,
    has_extra: bool,
    final_changes: enum(u2) { none, shareable, all },
    _: u4 = 0,
};

/// The kinds of `Result`, as a record has them.
const ResultByte = enum(u8) { value, row, record, nothing, trigger };

// ── Writing ──

pub const WriteError = error{ OutOfMemory, DefinitionTooLarge };

/// The record of a function. The caller owns it.
pub fn write(gpa: Allocator, function: *const StoredFunction) WriteError![]u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    writeRecord(&out.writer, function) catch |err| return switch (err) {
        // An Allocating writer can only fail for lack of memory.
        error.WriteFailed => error.OutOfMemory,
        error.DefinitionTooLarge => error.DefinitionTooLarge,
    };
    return out.toOwnedSlice();
}

const Writer = std.Io.Writer;

fn writeRecord(
    out: *Writer,
    function: *const StoredFunction,
) (Writer.Error || error{DefinitionTooLarge})!void {
    try out.writeInt(u16, mark, .little);
    const path = onlyPath(function);
    const Volatility = @FieldType(Flags, "volatility");
    const flags: Flags = .{
        .volatility = switch (function.volatility) {
            inline else => |volatility| @field(Volatility, @tagName(volatility)),
        },
        .is_strict = function.is_strict,
        .is_procedure = function.is_procedure,
        .has_path = path != null,
        .has_settings = path == null and function.settings.len > 0,
        .is_definer = function.is_definer,
        .is_aggregate = function.aggregate != null,
    };
    try out.writeAll(&.{ version_now, @bitCast(flags) });
    try writeText(out, function.language_name);
    try writeText(out, function.body);
    try out.writeInt(u16, try count16(function.declared.len), .little);
    for (function.declared) |*parameter| {
        try out.writeByte(@backingInt(parameter.mode));
        try writeText(out, parameter.name);
        try writeType(out, parameter.type);
        try writeText(out, parameter.default_sql);
    }
    try out.writeByte(@intFromBool(function.result.is_set));
    const kind: ResultByte = switch (function.result.kind) {
        inline else => |_, tag| @field(ResultByte, @tagName(tag)),
    };
    try out.writeByte(@backingInt(kind));
    switch (function.result.kind) {
        .value => |target| try writeType(out, target),
        .row => |table| try writeText(out, table),
        .record, .nothing, .trigger => {},
    }
    if (path) |text| try writeText(out, text);
    if (flags.has_settings) {
        try out.writeInt(u16, try count16(function.settings.len), .little);
        for (function.settings) |text| try writeText(out, text);
    }
    if (function.aggregate) |*aggregate| try writeAggregate(out, aggregate);
}

/// The value of `search_path` if the function has it and nothing else.
fn onlyPath(function: *const StoredFunction) ?[]const u8 {
    if (function.settings.len != 1) return null;
    return std.mem.cutPrefix(u8, function.settings[0], path_setting);
}

fn writeAggregate(
    out: *Writer,
    aggregate: *const StoredFunction.Aggregate,
) (Writer.Error || error{DefinitionTooLarge})!void {
    try writeText(out, aggregate.step);
    try writeType(out, aggregate.state);
    try writeText(out, aggregate.final);
    const Changes = @FieldType(AggregateFlags, "final_changes");
    const flags: AggregateFlags = .{
        .has_initial = aggregate.initial != null,
        .has_extra = aggregate.has_extra,
        .final_changes = switch (aggregate.final_changes) {
            inline else => |changes| @field(Changes, @tagName(changes)),
        },
    };
    try out.writeByte(@bitCast(flags));
    if (aggregate.initial) |text| try writeText(out, text);
    try out.writeInt(u16, try count16(aggregate.others.len), .little);
    for (aggregate.others) |*option| {
        try writeText(out, option.name);
        try writeText(out, option.value);
    }
}

pub fn writeText(out: *Writer, text: []const u8) Writer.Error!void {
    // The parser takes no text that is longer.
    try out.writeInt(u32, @intCast(text.len), .little);
    try out.writeAll(text);
}

pub fn writeType(out: *Writer, target: cast.Target) Writer.Error!void {
    try out.writeByte(@backingInt(target.column_type));
    try out.writeAll(&target.modifier.toBytes());
    try writeText(out, target.modifier.typeName());
}

// ── Reading ──

/// What a record has. `arena` owns the result. `types` finds the types that a user has made, with
/// `addOwnType`.
pub fn read(
    arena: Allocator,
    types: anytype,
    name: []const u8,
    record: []const u8,
) !*StoredFunction {
    const function = try arena.create(StoredFunction);
    var in: Reader = .{ .arena = arena, .rest = record };
    if (record.len < 2) return error.InvalidSchemaData;
    if (std.mem.readInt(u16, record[0..2], .little) != mark) {
        function.* = try in.readOld();
    } else {
        function.* = try in.readNew(types);
        // SAFETY: `readNew` has made the list in the arena.
        const declared: []Parameter = @constCast(function.declared);
        const given: ?polymorphic.Types = if (polymorphic.split(name)[1]) |text| given: {
            var names: Reader = .{ .arena = arena, .rest = text };
            break :given .{
                .element = try names.settled(types),
                .compatible = try names.settled(types),
                .rows = try names.rows(types),
            };
        } else null;
        if (given) |*own| polymorphic.apply(function, declared, own);
    }
    function.name = name;
    try finish(arena, function);
    return function;
}

/// What `read` gives for the record of the statement. `arena` owns it.
pub fn ofStatement(
    arena: Allocator,
    stmt: *const ast.CreateFunctionStmt,
    settings: []const []const u8,
) Allocator.Error!*StoredFunction {
    const declared = try arena.alloc(Parameter, stmt.parameters.len);
    for (declared, stmt.parameters) |*to, *from| to.* = .{
        .name = from.name,
        .type = .fromAst(from.type.data_type, from.type.modifier),
        .mode = from.mode,
        .default_sql = from.default_sql,
    };
    const function = try arena.create(StoredFunction);
    function.* = .{
        .name = stmt.name,
        .parameters = &.{},
        .declared = declared,
        .result = .{ .is_set = stmt.returns.is_set, .kind = switch (stmt.returns.kind) {
            .value => |own| .{ .value = .fromAst(own.data_type, own.modifier) },
            .row => |table| .{ .row = table },
            .record => .record,
            .nothing => .nothing,
            .trigger => .trigger,
        } },
        .language = .of(stmt.language),
        .language_name = stmt.language,
        .body = stmt.body,
        .volatility = stmt.volatility,
        .is_strict = stmt.is_strict,
        .is_procedure = stmt.is_procedure,
        .is_definer = stmt.is_definer,
        .settings = settings,
    };
    try finish(arena, function);
    return function;
}

/// The function with types for `anyelement` and its like, to look at its body before a call.
pub fn withExample(
    arena: Allocator,
    function: *const StoredFunction,
) Allocator.Error!*const StoredFunction {
    if (!polymorphic.has(function)) return function;
    const own = try arena.create(StoredFunction);
    own.* = function.*;
    const declared = try arena.dupe(Parameter, function.declared);
    own.declared = declared;
    polymorphic.apply(own, declared, &.example);
    try finish(arena, own);
    return own;
}

/// Sets what follows from the rest.
fn finish(arena: Allocator, function: *StoredFunction) Allocator.Error!void {
    try setParameters(arena, function);
    function.has_statements = switch (function.language) {
        .sql => function.result.is_set or function.givesRows() or
            function.settings.len > 0 or function.is_definer or takesRow(function) or
            sql_function.hasStatements(function.body, function.volatility),
        .plpgsql => true,
        .unknown => false,
    };
}

/// Whether a parameter has fields, which only the variables of `plpgsql.zig` have.
fn takesRow(function: *const StoredFunction) bool {
    return for (function.parameters) |*parameter| {
        if (parameter.type.column_type == .record) break true;
    } else false;
}

fn setParameters(arena: Allocator, function: *StoredFunction) Allocator.Error!void {
    var inputs: std.ArrayList(Parameter) = .empty;
    var outputs: std.ArrayList(Parameter) = .empty;
    for (function.declared) |parameter| {
        if (parameter.mode.isInput()) try inputs.append(arena, parameter);
        if (parameter.mode.isOutput()) try outputs.append(arena, parameter);
    }
    function.parameters = inputs.items;
    function.outputs = outputs.items;
}

/// For `own_cast.zig` too.
pub const Reader = struct {
    arena: Allocator,
    rest: []const u8,

    const Error = error{ OutOfMemory, InvalidSchemaData };

    fn readNew(self: *Reader, types: anytype) !StoredFunction {
        _ = try self.number(u16);
        if (try self.number(u8) != version_now) return error.InvalidSchemaData;
        const flags: Flags = @bitCast(try self.number(u8));
        const language_name = try self.text(u32);
        const body = try self.text(u32);
        const declared = try self.arena.alloc(Parameter, try self.number(u16));
        for (declared) |*parameter| parameter.* = .{
            .mode = try self.oneOf(ast.ParameterMode),
            .name = try self.text(u32),
            .type = try self.target(types),
            .default_sql = try self.text(u32),
        };
        const is_set = try self.number(u8) != 0;
        var function: StoredFunction = .{
            .name = "",
            .parameters = &.{},
            .declared = declared,
            .result = .{ .is_set = is_set, .kind = switch (try self.oneOf(ResultByte)) {
                .value => .{ .value = try self.target(types) },
                .row => .{ .row = try self.text(u32) },
                .record => .record,
                .nothing => .nothing,
                .trigger => .trigger,
            } },
            .language = .of(language_name),
            .language_name = language_name,
            .body = body,
            .volatility = switch (flags.volatility) {
                .immutable => .immutable,
                .stable => .stable,
                .vol => .vol,
            },
            .is_strict = flags.is_strict,
            .is_procedure = flags.is_procedure,
            .is_definer = flags.is_definer,
        };
        if (flags.has_path) {
            const parts = [_][]const u8{ path_setting, try self.text(u32) };
            const path = try std.mem.concat(self.arena, u8, &parts);
            function.settings = try self.arena.dupe([]const u8, &.{path});
        }
        if (flags.has_settings) {
            const settings = try self.arena.alloc([]const u8, try self.number(u16));
            for (settings) |*setting| setting.* = try self.text(u32);
            function.settings = settings;
        }
        if (flags.is_aggregate) function.aggregate = try self.readAggregate(types);
        return function;
    }

    fn readAggregate(self: *Reader, types: anytype) !StoredFunction.Aggregate {
        const step = try self.text(u32);
        const state = try self.target(types);
        const final = try self.text(u32);
        const byte = try self.number(u8);
        if (byte >> 2 & 3 == 3) return error.InvalidSchemaData;
        const flags: AggregateFlags = @bitCast(byte);
        const initial = if (flags.has_initial) try self.text(u32) else null;
        const others = try self.arena.alloc(
            ast.AggregateDefinition.Option,
            try self.number(u16),
        );
        for (others) |*option| option.* = .{
            .name = try self.text(u32),
            .value = try self.text(u32),
        };
        return .{
            .step = step,
            .state = state,
            .final = final,
            .initial = initial,
            .has_extra = flags.has_extra,
            .final_changes = switch (flags.final_changes) {
                .none => .none,
                .shareable => .shareable,
                .all => .all,
            },
            .others = others,
        };
    }

    pub fn oneOf(self: *Reader, comptime Kind: type) Error!Kind {
        return std.enums.fromInt(Kind, try self.number(u8)) orelse error.InvalidSchemaData;
    }

    pub fn target(self: *Reader, types: anytype) !cast.Target {
        const column_type = try self.oneOf(catalog.ColumnType);
        var modifier: TypeModifier = try .fromBytes(self.rest);
        self.rest = self.rest[TypeModifier.size..];
        try types.addOwnType(&modifier, try self.text(u32));
        return .{ .column_type = column_type, .modifier = modifier };
    }

    /// One of `polymorphic.Types`.
    fn settled(self: *Reader, types: anytype) !?cast.Target {
        const own = try self.target(types);
        return if (own.column_type == .untyped) null else own;
    }

    /// The others of them.
    fn rows(self: *Reader, types: anytype) ![]const cast.Target {
        var all: std.ArrayList(cast.Target) = .empty;
        while (self.rest.len > 0) try all.append(self.arena, try self.target(types));
        return all.items;
    }

    /// The record of Silica 2.0.
    fn readOld(self: *Reader) Error!StoredFunction {
        var declared: std.ArrayList(Parameter) = .empty;
        for (0..try self.number(u16)) |_| try declared.append(self.arena, .{
            .name = try self.text(u16),
            .type = try self.oldType(),
        });
        const result: Result = switch (try self.number(u8)) {
            0 => .{ .kind = .{ .value = try self.oldType() } },
            1 => rows: {
                const count = try self.number(u16);
                for (0..count) |_| {
                    const name = try self.text(u16);
                    _ = try self.number(u8); // Whether it has a type.
                    try declared.append(self.arena, .{
                        .name = name,
                        .type = try self.oldType(),
                        .mode = .table,
                    });
                }
                if (count == 0) return error.InvalidSchemaData;
                // SAFETY: the loop has added one.
                const last = declared.last().?;
                const kind: Result.Kind = if (count == 1) .{ .value = last.type } else .record;
                break :rows .{ .is_set = true, .kind = kind };
            },
            2 => .{ .is_set = true, .kind = .{ .value = try self.oldType() } },
            else => return error.InvalidSchemaData,
        };
        const language_name = try self.text(u16);
        const body = try self.text(u32);
        return .{
            .name = "",
            .parameters = &.{},
            .declared = declared.items,
            .result = result,
            .language = .of(language_name),
            .language_name = language_name,
            .body = body,
            .volatility = try self.oneOf(ast.FunctionVolatility),
        };
    }

    fn oldType(self: *Reader) Error!cast.Target {
        const found = ast.DataType.ofSilica2(try self.number(u8));
        return .fromAst(found orelse return error.InvalidSchemaData, .{});
    }

    fn number(self: *Reader, comptime T: type) Error!T {
        if (self.rest.len < @sizeOf(T)) return error.InvalidSchemaData;
        defer self.rest = self.rest[@sizeOf(T)..];
        return std.mem.readInt(T, self.rest[0..@sizeOf(T)], .little);
    }

    pub fn text(self: *Reader, comptime Length: type) Error![]const u8 {
        const len = try self.number(Length);
        if (self.rest.len < len) return error.InvalidSchemaData;
        defer self.rest = self.rest[len..];
        return self.arena.dupe(u8, self.rest[0..len]);
    }
};

// ── Tests ────────────────────────────

const testing = std.testing;

const NoTypes = struct {
    fn addOwnType(_: NoTypes, _: *TypeModifier, name: []const u8) error{InvalidSchemaData}!void {
        if (name.len > 0) return error.InvalidSchemaData;
    }
};

test "a record gives the function back" {
    const gpa = testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const stmt: ast.CreateFunctionStmt = .{
        .name = "pick",
        .parameters = &.{
            .{ .name = "", .type = .{ .data_type = .type_text } },
            .{ .name = "n", .type = .{ .data_type = .type_integer }, .default_sql = "5" },
            .{ .name = "id", .type = .{ .data_type = .type_integer }, .mode = .table },
            .{ .name = "tags", .mode = .table, .type = .{
                .data_type = .type_array,
                .modifier = .{ .element = .type_text },
            } },
        },
        .returns = .{ .is_set = true, .kind = .record },
        .language = "plpgsql",
        .body = "BEGIN END",
        .volatility = .stable,
        .is_strict = true,
    };
    const record = try write(gpa, try ofStatement(arena, &stmt, &.{}));
    defer gpa.free(record);
    const found = try read(arena, NoTypes{}, "pick", record);
    try testing.expectEqual(Language.plpgsql, found.language);
    try testing.expectEqualStrings("BEGIN END", found.body);
    try testing.expectEqual(ast.FunctionVolatility.stable, found.volatility);
    try testing.expect(found.is_strict);
    try testing.expectEqualStrings("5", found.parameters[1].default_sql);
    try testing.expectEqual(1, found.requiredCount());
    try testing.expectEqual(2, found.parameters.len);
    try testing.expectEqual(4, found.declared.len);
    try testing.expectEqual(.array, found.outputs[1].type.column_type);
    try testing.expectEqual(.text, found.outputs[1].type.modifier.element);
    try testing.expect(found.result.is_set and found.result.kind == .record);
    for (0..record.len) |len| {
        const cut = read(arena, NoTypes{}, "pick", record[0..len]);
        try testing.expectError(error.InvalidSchemaData, cut);
    }
}

test "a record of Silica 2.0 has only the numbers of the types" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const integer = 0;
    const numeric = 11;
    const record = [_]u8{ 1, 0, 1, 0, 'x', integer, 0, numeric, 3, 0 } ++ "sql".* ++
        [_]u8{ 5, 0, 0, 0 } ++ "x + 1".* ++ [_]u8{0};
    const found = try read(arena_state.allocator(), NoTypes{}, "next", &record);
    try testing.expectEqualStrings("x", found.parameters[0].name);
    try testing.expectEqual(.integer, found.parameters[0].type.column_type);
    try testing.expectEqual(.numeric, found.result.kind.value.column_type);
    try testing.expectEqual(Language.sql, found.language);
    try testing.expectEqualStrings("x + 1", found.body);
    try testing.expectEqual(ast.FunctionVolatility.immutable, found.volatility);
}

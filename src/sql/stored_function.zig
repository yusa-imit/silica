//! A function that a user has made, and its record in the catalog.
//!
//! Numbers are little-endian, and a text has its length (u32) before it.
//!
//!   0xffff: u16, version: u8, flags: u8, language, body
//!   count: u16, parameters: name, type, DEFAULT
//!   kind of the result: u8, and its type, or count: u16, columns: name, type
//!
//! A type has the number of its `ColumnType`, the bytes of its modifier, and its name if the user
//! has made it. Older records begin with the number of their parameters, and their types are only
//! an `ast.DataType`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const count16 = @import("table_record.zig").count16;
const sql_function = @import("sql_function.zig");
const TypeModifier = catalog.TypeModifier;

pub const StoredFunction = struct {
    name: []const u8,
    parameters: []const Parameter,
    result: Result,
    language: Language,
    /// The name of the language in the statement.
    language_name: []const u8,
    body: []const u8,
    volatility: ast.FunctionVolatility = .vol,
    /// The result is NULL if an argument is, without a call.
    is_strict: bool = false,
    /// Whether the body runs statement after statement. Otherwise it is a query in SQL that can run
    /// like a subquery.
    has_statements: bool = false,

    /// Whether it can stand in an expression, where it gives one value.
    pub fn givesValue(self: *const StoredFunction) bool {
        return self.result == .value or self.result == .nothing;
    }

    /// Whether a call can change rows, and sees what the statement around it has done so far.
    pub fn canWrite(self: *const StoredFunction) bool {
        return self.language != .unknown and self.volatility == .vol;
    }

    /// How many arguments a call has to have at least.
    pub fn requiredCount(self: *const StoredFunction) usize {
        var count = self.parameters.len;
        while (count > 0 and self.parameters[count - 1].default_sql.len > 0) count -= 1;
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
    /// Empty if a call has to give a value.
    default_sql: []const u8 = "",
};

/// What a function gives.
pub const Result = union(enum) {
    value: cast.Target,
    /// Any number of values.
    values: cast.Target,
    /// Any number of rows.
    rows: []const Parameter,
    /// RETURNS void. It is NULL in an expression.
    nothing,
    /// RETURNS trigger. Only a trigger can call it.
    trigger,
};

const mark = 0xffff;
const version_now = 1;

const Flags = packed struct(u8) {
    volatility: enum(u2) { immutable, stable, vol },
    is_strict: bool,
    _: u5 = 0,
};

/// The kinds of `Result`, as a record has them.
const ResultByte = enum(u8) { value, rows, values, nothing, trigger };

// ── Writing ──

pub const WriteError = error{ OutOfMemory, DefinitionTooLarge };

/// The record of what a statement makes. The caller owns it.
pub fn write(gpa: Allocator, stmt: *const ast.CreateFunctionStmt) WriteError![]u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    writeRecord(&out.writer, stmt) catch |err| return switch (err) {
        // An Allocating writer can only fail for lack of memory.
        error.WriteFailed => error.OutOfMemory,
        error.DefinitionTooLarge => error.DefinitionTooLarge,
    };
    return out.toOwnedSlice();
}

const Writer = std.Io.Writer;

fn writeRecord(
    out: *Writer,
    stmt: *const ast.CreateFunctionStmt,
) (Writer.Error || error{DefinitionTooLarge})!void {
    try out.writeInt(u16, mark, .little);
    const Volatility = @FieldType(Flags, "volatility");
    const flags: Flags = .{
        .volatility = switch (stmt.volatility) {
            inline else => |volatility| @field(Volatility, @tagName(volatility)),
        },
        .is_strict = stmt.is_strict,
    };
    try out.writeAll(&.{ version_now, @bitCast(flags) });
    try writeText(out, stmt.language);
    try writeText(out, stmt.body);
    try out.writeInt(u16, try count16(stmt.parameters.len), .little);
    for (stmt.parameters) |*parameter| {
        try writeText(out, parameter.name);
        try writeType(out, .fromAst(parameter.type.data_type, parameter.type.modifier));
        try writeText(out, parameter.default_sql);
    }
    const kind: ResultByte = switch (stmt.returns) {
        .scalar => .value,
        .setof => .values,
        .table => .rows,
        .nothing => .nothing,
        .trigger => .trigger,
    };
    try out.writeByte(@backingInt(kind));
    switch (stmt.returns) {
        .scalar, .setof => |own| try writeType(out, .fromAst(own.data_type, own.modifier)),
        .table => |columns| {
            try out.writeInt(u16, try count16(columns.len), .little);
            for (columns) |*column| {
                try writeText(out, column.name);
                try writeType(out, .fromAst(column.type.data_type, column.type.modifier));
            }
        },
        .nothing, .trigger => {},
    }
}

fn writeText(out: *Writer, text: []const u8) Writer.Error!void {
    // The parser takes no text that is longer.
    try out.writeInt(u32, @intCast(text.len), .little);
    try out.writeAll(text);
}

fn writeType(out: *Writer, target: cast.Target) Writer.Error!void {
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
    }
    function.name = name;
    function.has_statements = switch (function.language) {
        .sql => sql_function.hasStatements(function.body, function.volatility),
        .plpgsql => true,
        .unknown => false,
    };
    return function;
}

const Reader = struct {
    arena: Allocator,
    rest: []const u8,

    const Error = error{ OutOfMemory, InvalidSchemaData };

    fn readNew(self: *Reader, types: anytype) !StoredFunction {
        _ = try self.number(u16);
        if (try self.number(u8) != version_now) return error.InvalidSchemaData;
        const flags: Flags = @bitCast(try self.number(u8));
        const language_name = try self.text(u32);
        const body = try self.text(u32);
        const parameters = try self.arena.alloc(Parameter, try self.number(u16));
        for (parameters) |*parameter| parameter.* = .{
            .name = try self.text(u32),
            .type = try self.target(types),
            .default_sql = try self.text(u32),
        };
        const kind = std.enums.fromInt(ResultByte, try self.number(u8)) orelse
            return error.InvalidSchemaData;
        return .{
            .name = "",
            .parameters = parameters,
            .result = switch (kind) {
                .value => .{ .value = try self.target(types) },
                .values => .{ .values = try self.target(types) },
                .rows => .{ .rows = try self.columns(types) },
                .nothing => .nothing,
                .trigger => .trigger,
            },
            .language = .of(language_name),
            .language_name = language_name,
            .body = body,
            .volatility = switch (flags.volatility) {
                .immutable => .immutable,
                .stable => .stable,
                .vol => .vol,
            },
            .is_strict = flags.is_strict,
        };
    }

    fn columns(self: *Reader, types: anytype) ![]const Parameter {
        const result = try self.arena.alloc(Parameter, try self.number(u16));
        for (result) |*column| column.* = .{
            .name = try self.text(u32),
            .type = try self.target(types),
        };
        return result;
    }

    fn target(self: *Reader, types: anytype) !cast.Target {
        const column_type = std.enums.fromInt(catalog.ColumnType, try self.number(u8)) orelse
            return error.InvalidSchemaData;
        var modifier: TypeModifier = try .fromBytes(self.rest);
        self.rest = self.rest[TypeModifier.size..];
        try types.addOwnType(&modifier, try self.text(u32));
        return .{ .column_type = column_type, .modifier = modifier };
    }

    /// The record of Silica 2.0.
    fn readOld(self: *Reader) Error!StoredFunction {
        const parameters = try self.arena.alloc(Parameter, try self.number(u16));
        for (parameters) |*parameter| parameter.* = .{
            .name = try self.text(u16),
            .type = try self.oldType(),
        };
        const result: Result = switch (try self.number(u8)) {
            0 => .{ .value = try self.oldType() },
            1 => rows: {
                const own = try self.arena.alloc(Parameter, try self.number(u16));
                for (own) |*column| {
                    const name = try self.text(u16);
                    _ = try self.number(u8); // Whether it has a type.
                    column.* = .{ .name = name, .type = try self.oldType() };
                }
                break :rows .{ .rows = own };
            },
            2 => .{ .values = try self.oldType() },
            else => return error.InvalidSchemaData,
        };
        const language_name = try self.text(u16);
        const body = try self.text(u32);
        const volatility = std.enums.fromInt(ast.FunctionVolatility, try self.number(u8)) orelse
            return error.InvalidSchemaData;
        return .{
            .name = "",
            .parameters = parameters,
            .result = result,
            .language = .of(language_name),
            .language_name = language_name,
            .body = body,
            .volatility = volatility,
        };
    }

    fn oldType(self: *Reader) Error!cast.Target {
        const data_type = std.enums.fromInt(ast.DataType, try self.number(u8)) orelse
            return error.InvalidSchemaData;
        return .fromAst(data_type, .{});
    }

    fn number(self: *Reader, comptime T: type) Error!T {
        if (self.rest.len < @sizeOf(T)) return error.InvalidSchemaData;
        defer self.rest = self.rest[@sizeOf(T)..];
        return std.mem.readInt(T, self.rest[0..@sizeOf(T)], .little);
    }

    fn text(self: *Reader, comptime Length: type) Error![]const u8 {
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
        },
        .returns = .{ .table = &.{
            .{ .name = "id", .type = .{ .data_type = .type_integer } },
            .{ .name = "tags", .type = .{
                .data_type = .type_array,
                .modifier = .{ .element = .type_text },
            } },
        } },
        .language = "plpgsql",
        .body = "BEGIN END",
        .volatility = .stable,
        .is_strict = true,
    };
    const record = try write(gpa, &stmt);
    defer gpa.free(record);
    const found = try read(arena, NoTypes{}, "pick", record);
    try testing.expectEqual(Language.plpgsql, found.language);
    try testing.expectEqualStrings("BEGIN END", found.body);
    try testing.expectEqual(ast.FunctionVolatility.stable, found.volatility);
    try testing.expect(found.is_strict);
    try testing.expectEqualStrings("5", found.parameters[1].default_sql);
    try testing.expectEqual(1, found.requiredCount());
    try testing.expectEqual(.array, found.result.rows[1].type.column_type);
    try testing.expectEqual(.text, found.result.rows[1].type.modifier.element);
    for (0..record.len) |len| {
        const cut = read(arena, NoTypes{}, "pick", record[0..len]);
        try testing.expectError(error.InvalidSchemaData, cut);
    }
}

test "a record of Silica 2.0 has only the numbers of the types" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const integer = @backingInt(ast.DataType.type_integer);
    const record = [_]u8{ 1, 0, 1, 0, 'x', integer, 0, integer, 3, 0 } ++ "sql".* ++
        [_]u8{ 5, 0, 0, 0 } ++ "x + 1".* ++ [_]u8{0};
    const found = try read(arena_state.allocator(), NoTypes{}, "next", &record);
    try testing.expectEqualStrings("x", found.parameters[0].name);
    try testing.expectEqual(.integer, found.result.value.column_type);
    try testing.expectEqual(Language.sql, found.language);
    try testing.expectEqualStrings("x + 1", found.body);
    try testing.expectEqual(ast.FunctionVolatility.immutable, found.volatility);
}

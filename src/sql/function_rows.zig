//! The columns that a function of the user has where it stands for a table, and the rows that it
//! gives there.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Target = cast.Target;
const Catalog = @import("catalog.zig").Catalog;
const Composite = @import("composite.zig").Composite;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const Row = executor.Row;
const Value = executor.Value;
const PlanNode = @import("planner.zig").PlanNode;
const plpgsql = @import("plpgsql.zig");
const record_mod = @import("record.zig");
const sql_function = @import("sql_function.zig");
const StoredFunction = @import("stored_function.zig").StoredFunction;
const typing = @import("typing.zig");

pub const ColumnsError = error{
    OutOfMemory,
    /// The table whose rows the function gives is not there any more.
    TableNotFound,
    StorageError,
};

/// The columns of the rows of a function. Null if it does not say which they are.
pub fn columnsOf(
    catalog: *Catalog,
    arena: Allocator,
    function: *const StoredFunction,
) ColumnsError!?[]const typing.Column {
    switch (function.result.kind) {
        .nothing, .trigger => return null,
        .value => |target| {
            const has_name = function.outputs.len == 1 and function.outputs[0].name.len > 0;
            const name = if (has_name) function.outputs[0].name else function.name;
            return try arena.dupe(typing.Column, &.{.{ .name = name, .type = target }});
        },
        .record => {
            if (function.outputs.len == 0) return null;
            const columns = try arena.alloc(typing.Column, function.outputs.len);
            for (columns, function.outputs, 1..) |*column, *output, number| column.* = .{
                .name = if (output.name.len > 0)
                    output.name
                else
                    try std.fmt.allocPrint(arena, "column{d}", .{number}),
                .type = output.type,
            };
            return columns;
        },
        .row => |table| return try columnsOfTable(catalog, arena, table),
    }
}

/// The columns of a table, or of a composite type.
fn columnsOfTable(
    catalog: *Catalog,
    arena: Allocator,
    name: []const u8,
) ColumnsError![]const typing.Column {
    const composite = catalog.findComposite(name) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.StorageError;
    if (composite) |own| return columnsOfType(arena, own);
    const table = catalog.getTable(name) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.TableNotFound => error.TableNotFound,
        else => error.StorageError,
    };
    defer table.deinit(catalog.allocator);
    const columns = try arena.alloc(typing.Column, table.columns.len);
    for (columns, table.columns) |*to, *column| {
        to.* = .{ .name = try arena.dupe(u8, column.name), .type = .ofColumn(column) };
    }
    return columns;
}

pub fn columnsOfType(
    arena: Allocator,
    composite: *const Composite,
) Allocator.Error![]const typing.Column {
    const columns = try arena.alloc(typing.Column, composite.fields.len);
    for (columns, composite.fields) |*to, *field| {
        to.* = .{ .name = field.name, .type = field.type };
    }
    return columns;
}

/// The rows of a call that stands for a table, or for a set of values in a SELECT list, where
/// `scan` has no columns. `gpa` owns them. The arguments can read `row`.
pub fn rowsOf(
    db: *Database,
    gpa: Allocator,
    scan: *const PlanNode.TableFunctionScan,
    row: *const Row,
) EngineError![][]Value {
    const function = db.catalog.getFunction(scan.function_name) catch |err|
        return Database.catalogError(err);
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const catalog = &db.catalog;
    const arguments = sql_function.readArguments(
        db.io,
        arena,
        catalog,
        function,
        scan.args,
        row,
    ) catch |err| return engine.evalError(err);
    const is_null = function.is_strict and for (arguments) |argument| {
        if (argument == .null_value) break true;
    } else false;

    const known = columnsOf(catalog, arena, function) catch |err| return switch (err) {
        error.TableNotFound => error.TableNotFound,
        else => Database.catalogError(err),
    };
    const columns = known orelse
        if (scan.columns.len > 0) try givenColumns(arena, scan.columns) else null;
    var rows: Rows = .{
        .db = db,
        .gpa = gpa,
        .columns = columns,
        .has_number = scan.with_ordinality,
    };
    errdefer rows.deinit();
    if (function.result.is_set) {
        if (!is_null) try plpgsql.callRows(db, function, &rows, arguments);
    } else {
        const value = if (is_null)
            .null_value
        else if (function.givesRows())
            try plpgsql.call(db, arena, function, columns, arguments)
        else
            sql_function.callWith(arena, catalog, function, arguments) catch |err|
                return if (err == error.ColumnNotFound)
                    error.ColumnNotFound
                else
                    engine.evalError(err);
        try rows.addValue(arena, value);
    }
    const is_table = scan.columns.len > 0;
    if (!is_table and function.givesRows()) try rows.toRecords();
    return rows.list.toOwnedSlice(gpa);
}

/// The columns that the statement gives a function: `AS t (id INTEGER, name TEXT)`.
pub fn givenColumns(
    arena: Allocator,
    given: []const ast.FunctionParam,
) Allocator.Error![]const typing.Column {
    const columns = try arena.alloc(typing.Column, given.len);
    for (columns, given) |*to, *from| to.* = .{
        .name = from.name,
        .type = .fromAst(from.type.data_type, from.type.modifier),
    };
    return columns;
}

/// The names of the columns as a record has them. The caller owns them.
pub fn joinedNames(gpa: Allocator, columns: []const typing.Column) Allocator.Error![]const u8 {
    const names = try gpa.alloc([]const u8, columns.len);
    defer gpa.free(names);
    for (names, columns) |*name, *column| name.* = column.name;
    return record_mod.joinNames(gpa, names);
}

/// Gets the rows of a call.
pub const Rows = struct {
    db: *Database,
    /// Owns the rows.
    gpa: Allocator,
    /// Null if they are not known. Then each row keeps its values as they are.
    columns: ?[]const typing.Column,
    /// Whether each row gets its number as one column more.
    has_number: bool,
    list: std.ArrayList([]Value) = .empty,

    pub fn deinit(self: *Rows) void {
        for (self.list.items) |values| engine.freeValues(self.gpa, values);
        self.list.deinit(self.gpa);
    }

    /// Adds a row.
    pub fn add(
        self: *Rows,
        scratch: Allocator,
        kind: Mismatch,
        values: []const Value,
        types: Types,
    ) EngineError!void {
        if (self.columns) |columns| {
            try checkColumns(self.db, scratch, kind, columns, values, types);
        }
        try self.list.ensureUnusedCapacity(self.gpa, 1);
        const row = try self.gpa.alloc(Value, values.len + @intFromBool(self.has_number));
        @memset(row, .null_value);
        errdefer engine.freeValues(self.gpa, row);
        for (row[0..values.len], values, 0..) |*to, value, i| {
            const own = if (self.columns) |columns|
                try plpgsql.convert(self.db, scratch, value, columns[i].type)
            else
                value;
            to.* = try own.dupe(self.gpa);
        }
        const number: i64 = @intCast(self.list.items.len + 1);
        if (self.has_number) row[values.len] = .{ .integer = number };
        self.list.appendAssumeCapacity(row);
    }

    /// Adds the one row of a function that gives no set. NULL is a row of them.
    fn addValue(self: *Rows, scratch: Allocator, value: Value) EngineError!void {
        if (value == .record) return self.add(scratch, .record, value.record.values, .any);
        if (value != .null_value) return self.add(scratch, .record, &.{value}, .any);
        return self.addNulls(scratch);
    }

    /// Adds a row for a NULL that stands for one.
    pub fn addNulls(self: *Rows, scratch: Allocator) EngineError!void {
        const count = if (self.columns) |columns| columns.len else 0;
        const values = try scratch.alloc(Value, count);
        @memset(values, .null_value);
        return self.add(scratch, .record, values, .any);
    }

    /// Makes one value of each row.
    fn toRecords(self: *Rows) Allocator.Error!void {
        assert(!self.has_number);
        for (self.list.items) |*row| {
            const own = try self.gpa.alloc(Value, 1);
            errdefer self.gpa.free(own);
            const names = try joinedNames(self.gpa, self.columns orelse &.{});
            own[0] = .{ .record = .{ .names = names, .values = row.* } };
            row.* = own;
        }
    }
};

/// What has other columns than the function says.
pub const Mismatch = enum {
    /// RETURN QUERY
    query,
    /// RETURN NEXT
    next,
    /// RETURN
    record,

    fn text(self: Mismatch) []const u8 {
        return switch (self) {
            .query => "structure of query does not match function result type",
            .next => "wrong record type supplied in RETURN NEXT",
            .record => "returned record type does not match expected record type",
        };
    }
};

/// What is known of the types of a row.
pub const Types = union(enum) {
    columns: []const typing.Column,
    /// Only what the values say themselves.
    of_values,
    /// Any type is converted.
    any,
};

/// Refuses a row that has other columns than the function says.
pub fn checkColumns(
    db: *Database,
    scratch: Allocator,
    kind: Mismatch,
    columns: []const typing.Column,
    values: []const Value,
    types: Types,
) EngineError!void {
    if (values.len != columns.len) {
        const failed = db.refuse("42804", "", "{s}", .{kind.text()});
        const text = "Number of returned columns ({d}) does not match expected column count " ++
            "({d}).";
        db.detail.explain(text, .{ values.len, columns.len });
        return failed;
    }
    const known = switch (types) {
        .columns => |own| own,
        .of_values => try typesOf(scratch, values),
        .any => return,
    };
    assert(known.len == values.len);
    for (known, columns, 1..) |*from, *to, number| {
        if (isSameKind(from.type, to.type)) continue;
        const failed = db.refuse("42804", "", "{s}", .{kind.text()});
        const text = "Returned type {s} does not match expected type {s} in column {d}.";
        db.detail.explain(text, .{
            try plpgsql.typeNameAlone(scratch, from.type),
            try plpgsql.typeNameAlone(scratch, to.type),
            number,
        });
        return failed;
    }
}

/// What the values say of their types themselves.
fn typesOf(scratch: Allocator, values: []const Value) Allocator.Error![]const typing.Column {
    const columns = try scratch.alloc(typing.Column, values.len);
    for (columns, values) |*column, value| {
        column.* = .{ .name = "", .type = if (value == .null_value) untyped else .ofValue(value) };
    }
    return columns;
}

const untyped: Target = .{ .column_type = .untyped };

/// PostgreSQL takes only the very same type. Here all sizes of a number and of a text are one.
fn isSameKind(from: Target, to: Target) bool {
    if (from.column_type == .untyped or to.column_type == .untyped) return true;
    if (from.column_type != to.column_type or from.isOtherEnum(to)) return false;
    if (from.column_type != .array) return true;
    return from.modifier.element == .untyped or from.modifier.element == to.modifier.element;
}

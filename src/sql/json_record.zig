//! `jsonb_to_recordset('[{"a": 1}]') AS x (a INTEGER, b TEXT)`: rows from JSON objects, with the
//! columns that the statement gives.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const Composite = @import("composite.zig").Composite;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const Row = executor.Row;
const Value = executor.Value;
const function_rows = @import("function_rows.zig");
const json_fields = @import("json_fields.zig");
const json_function = @import("json_function.zig");
const PlanNode = @import("planner.zig").PlanNode;

pub const Function = struct {
    /// Whether the document is an array of objects, and not one object.
    is_set: bool,
    is_jsonb: bool,

    pub fn find(name: []const u8) ?Function {
        const is_jsonb = std.mem.startsWith(u8, name, "jsonb_");
        const own = std.mem.cutPrefix(u8, name, if (is_jsonb) "jsonb_" else "json_") orelse
            return null;
        const is_set = std.mem.eql(u8, own, "to_recordset");
        if (!is_set and !std.mem.eql(u8, own, "to_record")) return null;
        return .{ .is_set = is_set, .is_jsonb = is_jsonb };
    }
};

/// The rows of a call in FROM. `gpa` owns them. The argument can read `row`.
pub fn rowsOf(
    db: *Database,
    gpa: Allocator,
    scan: *const PlanNode.TableFunctionScan,
    row: *const Row,
) EngineError![][]Value {
    assert(scan.args.len == 1 and scan.columns.len > 0);
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const given = executor.evalExpr(db.io, arena, scan.args[0], row, &db.catalog) catch |err|
        return engine.evalError(err);
    const function = Function.find(scan.function_name).?;
    const document = json_function.documentAs(arena, given, function.is_jsonb) catch |err|
        return engine.evalError(err);

    const columns = try function_rows.givenColumns(arena, scan.columns);
    const fields = try arena.alloc(Composite.Field, columns.len);
    for (fields, columns) |*field, *column| {
        field.* = .{ .name = column.name, .type = column.type };
    }
    var rows: function_rows.Rows = .{
        .db = db,
        .gpa = gpa,
        .columns = null,
        .has_number = scan.with_ordinality,
    };
    errdefer rows.deinit();
    if (document == .null_value) {
        if (function.is_set) return &.{};
        const nulls = try arena.alloc(Value, columns.len);
        @memset(nulls, .null_value);
        try rows.add(arena, .record, nulls, .any);
        return rows.list.toOwnedSlice(gpa);
    }
    const text = json_function.documentOf(document) catch |err| return engine.evalError(err);
    const objects = if (function.is_set)
        json_fields.objectsOf(arena, scan.function_name, text, function.is_jsonb) catch |err|
            return engine.evalError(err)
    else
        &.{text};
    var reader: json_fields.Reader = .{
        .arena = arena,
        .catalog = &db.catalog,
        .is_jsonb = function.is_jsonb,
    };
    for (objects) |object| {
        const values = reader.rowOf(fields, object, null) catch |err| return engine.evalError(err);
        try rows.add(arena, .record, values, .any);
    }
    return rows.list.toOwnedSlice(gpa);
}

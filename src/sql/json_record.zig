//! `jsonb_to_recordset('[{"a": 1}]') AS x (a INTEGER, b TEXT)`: rows from JSON objects, with the
//! columns that the statement gives.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const array_part = @import("array_part.zig");
const cast = @import("cast.zig");
const Target = cast.Target;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const Row = executor.Row;
const Value = executor.Value;
const function_rows = @import("function_rows.zig");
const json = @import("json.zig");
const json_function = @import("json_function.zig");
const PlanNode = @import("planner.zig").PlanNode;
const plpgsql = @import("plpgsql.zig");
const Column = @import("typing.zig").Column;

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
    var rows: function_rows.Rows = .{
        .db = db,
        .gpa = gpa,
        .columns = null,
        .has_number = scan.with_ordinality,
    };
    errdefer rows.deinit();
    var reader: Reader = .{ .db = db, .arena = arena, .is_jsonb = function.is_jsonb };
    if (document == .null_value) {
        if (function.is_set) return &.{};
        const nulls = try arena.alloc(Value, columns.len);
        @memset(nulls, .null_value);
        try rows.add(arena, .record, nulls, .any);
        return rows.list.toOwnedSlice(gpa);
    }
    const text = json_function.documentOf(document) catch |err| return engine.evalError(err);
    const kind = json.kindOf(text);
    const name = scan.function_name;
    if (!function.is_set) {
        if (kind != .object) {
            const shown = if (kind == .array) "an array" else "a scalar";
            return db.refuse("22023", name, "cannot call {s} on {s}", .{ name, shown });
        }
        try rows.add(arena, .record, try reader.rowOf(columns, text), .any);
        return rows.list.toOwnedSlice(gpa);
    }
    if (kind != .array) {
        const shown = if (function.is_jsonb)
            "a non-array"
        else if (kind == .object) "an object" else "a scalar";
        return db.refuse("22023", name, "cannot call {s} on {s}", .{ name, shown });
    }
    var items: json.Items = .init(text);
    while (items.next()) |item| {
        if (json.kindOf(item) != .object) {
            const message = "argument of {s} must be an array of objects";
            return db.refuse("22023", name, message, .{name});
        }
        try rows.add(arena, .record, try reader.rowOf(columns, item), .any);
    }
    return rows.list.toOwnedSlice(gpa);
}

/// Makes values of columns from parts of a document.
const Reader = struct {
    db: *Database,
    arena: Allocator,
    is_jsonb: bool,
    /// The key whose value is read, for an error.
    key: []const u8 = "",

    /// A column whose name is no key of the object is NULL.
    fn rowOf(self: *Reader, columns: []const Column, object: []const u8) EngineError![]Value {
        const values = try self.arena.alloc(Value, columns.len);
        for (values, columns) |*value, *column| {
            self.key = column.name;
            const part = json.member(object, column.name) orelse "null";
            value.* = try self.valueOf(part, column.type);
        }
        return values;
    }

    fn valueOf(self: *Reader, part: []const u8, target: Target) EngineError!Value {
        const kind = json.kindOf(part);
        if (kind == .null) return self.convert(.null_value, target);
        switch (target.column_type) {
            .json, .jsonb => {
                const own: Value = if (self.is_jsonb) .{ .jsonb = part } else .{ .json = part };
                return self.convert(own, target);
            },
            .array => if (kind == .array) {
                var shape: array_part.Shape = .{};
                const elements = try self.elementsOf(part, target.element(), &shape, 0);
                // Lists without any element are an empty array.
                const is_empty = shape.innermost == null;
                return .{ .array = if (is_empty) &.{} else elements };
            },
            else => {},
        }
        if (target.column_type == .array and kind != .string) return self.refuseArray();
        const text = json_function.textOf(self.arena, part) catch |err|
            return engine.evalError(err);
        return self.convert(text, target);
    }

    fn elementsOf(
        self: *Reader,
        list: []const u8,
        target: Target,
        shape: *array_part.Shape,
        dimension: usize,
    ) EngineError![]const Value {
        if (dimension == array_part.dimensions_max) {
            return engine.evalError(array_part.tooManyDimensions(dimension + 1));
        }
        const elements = try self.arena.alloc(Value, json.count(list));
        var items: json.Items = .init(list);
        for (elements, 0..) |*element, i| {
            // SAFETY: `count` has found as many.
            const item = items.next() orelse unreachable;
            const is_list = json.kindOf(item) == .array;
            if (!shape.hasLists(dimension, is_list)) {
                element.* = try self.valueOf(item, target);
                continue;
            }
            if (!is_list) return self.refuseElement(i);
            const inner = try self.elementsOf(item, target, shape, dimension + 1);
            element.* = .{ .array = inner };
        }
        if (shape.takesLength(dimension, elements.len)) return elements;
        const err = self.db.refuse("22P02", "", "malformed JSON array", .{});
        const text = "Multidimensional arrays must have sub-arrays with matching dimensions.";
        self.db.detail.explain(text, .{});
        return err;
    }

    fn convert(self: *Reader, value: Value, target: Target) EngineError!Value {
        return plpgsql.convert(self.db, self.arena, value, target);
    }

    fn refuseElement(self: *Reader, index: usize) EngineError {
        const err = self.db.refuse("22P02", "", "expected JSON array", .{});
        const text = "See the array element [{d}] of key \"{s}\".";
        self.db.detail.suggest(text, .{ index, self.key });
        return err;
    }

    fn refuseArray(self: *Reader) EngineError {
        const err = self.db.refuse("22P02", "", "expected JSON array", .{});
        self.db.detail.suggest("See the value of key \"{s}\".", .{self.key});
        return err;
    }
};

//! The names of the objects in a row. A row has the number of a `regclass`, and what makes a text
//! or a JSON of the row wants the name. `record_names(row, places)` gives the row with the names,
//! or an array of such rows. `places` has the function for each field that needs one, as in
//! `(regclassout,,(,regtypeout))`, where the parentheses inside are of a row in the row.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

const cast = @import("cast.zig");
const Database = @import("engine.zig").Database;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Value = executor.Value;
const Field = @import("composite.zig").Composite.Field;
const system_function = @import("system_function.zig");
const Column = @import("typing.zig").Column;

/// For a column with rows or arrays of them. Null if none of their fields needs a function.
pub fn placesOf(arena: Allocator, column: *const Column) Allocator.Error!?[]const u8 {
    const target = column.type;
    const inner = if (target.column_type == .array) target.element() else target;
    if (inner.column_type != .record) return null;
    var text: Writer.Allocating = .init(arena);
    const has_any = writePlace(&text.writer, column) catch return error.OutOfMemory;
    return if (has_any) text.written() else null;
}

fn writePlaces(writer: *Writer, fields: anytype) Writer.Error!bool {
    var has_any = false;
    try writer.writeAll("(");
    for (fields, 0..) |*field, i| {
        if (i > 0) try writer.writeAll(",");
        if (try writePlace(writer, field)) has_any = true;
    }
    try writer.writeAll(")");
    return has_any;
}

fn writePlace(writer: *Writer, field: anytype) Writer.Error!bool {
    const target: cast.Target = field.type;
    if (system_function.textFunction(target)) |name| {
        try writer.writeAll(name);
        return true;
    }
    const inner = if (target.column_type == .array) target.element() else target;
    if (inner.column_type != .record) return false;
    if (inner.modifier.composite) |composite| return writePlaces(writer, composite.fields);
    if (@TypeOf(field.*) == Field) return false;
    return if (field.fields) |own| writePlaces(writer, own) else false;
}

/// The value of a column as a client gets it.
pub fn shown(
    db: *Database,
    arena: Allocator,
    value: Value,
    column: *const Column,
) EvalError!Value {
    return shownBy(db, arena, value, try functionOf(arena, column) orelse return value);
}

/// What `shownBy` needs for the values of a column: the name of a function, or the places of a row.
/// Null if a client gets the values as they are.
pub fn functionOf(arena: Allocator, column: *const Column) Allocator.Error!?[]const u8 {
    return system_function.textFunction(column.type) orelse try placesOf(arena, column);
}

pub fn shownBy(
    db: *Database,
    arena: Allocator,
    value: Value,
    function: []const u8,
) EvalError!Value {
    if (value == .null_value) return value;
    if (function[0] == '(') return named(db, arena, value, function);
    return nameOf(db, arena, value, function);
}

pub fn run(db: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    if (values[1] != .text) return error.TypeError;
    return named(db, arena, values[0], values[1].text);
}

/// The value with the names of the objects in the place of their numbers.
pub fn named(
    db: *Database,
    arena: Allocator,
    value: Value,
    places: []const u8,
) EvalError!Value {
    if (places.len < 2 or places[0] != '(') return error.TypeError;
    switch (value) {
        .record => |record| {
            const own = try arena.dupe(Value, record.values);
            var rest = places[1 .. places.len - 1];
            for (own) |*to| {
                const place = nextPlace(&rest);
                if (place.len == 0 or to.* == .null_value) continue;
                to.* = if (place[0] == '(')
                    try named(db, arena, to.*, place)
                else
                    try nameOf(db, arena, to.*, place);
            }
            return .{ .record = .{ .names = record.names, .values = own } };
        },
        .array => |elements| {
            const own = try arena.alloc(Value, elements.len);
            for (own, elements) |*to, element| to.* = try named(db, arena, element, places);
            return .{ .array = own };
        },
        else => return value,
    }
}

fn nameOf(db: *Database, arena: Allocator, value: Value, name: []const u8) EvalError!Value {
    const function = system_function.find(name) orelse return error.TypeError;
    return system_function.run(db, arena, function, &.{value});
}

/// What stands before the next comma, which is not one inside parentheses.
fn nextPlace(rest: *[]const u8) []const u8 {
    var depth: u32 = 0;
    const end = for (rest.*, 0..) |byte, i| switch (byte) {
        '(' => depth += 1,
        ')' => depth -|= 1,
        ',' => if (depth == 0) break i,
        else => {},
    } else rest.len;
    const place = rest.*[0..end];
    rest.* = rest.*[@min(end + 1, rest.len)..];
    return place;
}

test "the places of a row" {
    var rest: []const u8 = "a,,(b,(c,)),d";
    for ([_][]const u8{ "a", "", "(b,(c,))", "d", "", "" }) |place| {
        try std.testing.expectEqualStrings(place, nextPlace(&rest));
    }
    assert(rest.len == 0);
}

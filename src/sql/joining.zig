//! `||`: two texts, a text and any other value but an array, two lists of bytes, two arrays, an
//! array and an element, or two JSONB. The other pairs of types are errors, as in PostgreSQL.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const cast = @import("cast.zig");
const cast_failure = @import("cast_failure.zig");
const json_function = @import("json_function.zig");
const search_function = @import("search_function.zig");
const Value = @import("executor.zig").Value;
const ColumnType = @FieldType(cast.Target, "column_type");

pub const Error = json_function.Error;

/// `left || right`. The caller frees the result.
pub fn join(gpa: Allocator, given_left: Value, given_right: Value) Error!Value {
    assert(given_left != .null_value);
    assert(given_right != .null_value);
    const left, const right = if (given_left == .array or given_right == .array)
        .{ given_left, given_right }
    else
        .{ given_left.plain(), given_right.plain() };
    if (left == .array or right == .array) return joinArrays(gpa, left, right);
    if (left == .text and right == .text) {
        return .{ .text = try std.mem.concat(gpa, u8, &.{ left.text, right.text }) };
    }
    if (left == .jsonb and right == .jsonb) {
        return json_function.join(gpa, left.jsonb, right.jsonb);
    }
    if (left == .blob and right == .blob) {
        return .{ .blob = try std.mem.concat(gpa, u8, &.{ left.blob, right.blob }) };
    }
    const is_search = (left == .tsvector and right == .tsvector) or
        (left == .tsquery and right == .tsquery);
    if (is_search) return search_function.join(gpa, left, right);
    if (left == .text) {
        const text = try cast.asText(gpa, right);
        defer gpa.free(text);
        return .{ .text = try std.mem.concat(gpa, u8, &.{ left.text, text }) };
    }
    if (right != .text) {
        const err: Error = error.TypeError;
        return cast_failure.missingOperator(err, left, "||", right);
    }
    const text = try cast.asText(gpa, left);
    defer gpa.free(text);
    return .{ .text = try std.mem.concat(gpa, u8, &.{ text, right.text }) };
}

fn joinArrays(gpa: Allocator, left: Value, right: Value) Error!Value {
    const left_depth = depthOf(left);
    const right_depth = depthOf(right);
    const has_empty = (left == .array and left.array.len == 0) or
        (right == .array and right.array.len == 0);
    // An empty array has no depth of its own.
    const is_even = left_depth == right_depth or (has_empty and left == .array and right == .array);
    // A list of lists takes a list as an element.
    const is_difference_one = @max(left_depth, right_depth) - @min(left_depth, right_depth) == 1;
    if (!is_even and !is_difference_one) return error.TypeError;

    const elements = [_]Value{ left, right };
    const left_items = if (is_even or left_depth > right_depth) left.array else elements[0..1];
    const right_items = if (is_even or right_depth > left_depth) right.array else elements[1..];
    const items = try std.mem.concat(gpa, Value, &.{ left_items, right_items });
    defer gpa.free(items); // Only the list. The values belong to the caller.
    try checkLengths(items);
    return withCommonType(gpa, .{ .array = items });
}

/// A copy of the array whose elements all have the same type.
pub fn withCommonType(gpa: Allocator, array: Value) Error!Value {
    const element = try commonType(null, array) orelse return array.dupe(gpa);
    if (widthOf(element) == null) return array.dupe(gpa); // They are of this type already.
    const target: cast.Target = .{ .column_type = .array, .modifier = .{ .element = element } };
    return cast.cast(gpa, array, target, .assignment);
}

fn depthOf(value: Value) usize {
    var depth: usize = 0;
    var inner = value;
    while (inner == .array) {
        depth += 1;
        if (inner.array.len == 0) break;
        inner = inner.array[0];
    }
    return depth;
}

/// The lists in a list have the same length.
fn checkLengths(items: []const Value) Error!void {
    if (items.len == 0 or items[0] != .array) return;
    for (items) |item| {
        if (item != .array or item.array.len != items[0].array.len) return error.TypeError;
    }
}

/// The type of all elements, which is the wider one for numbers. Null if there are only NULLs.
pub fn commonType(found: ?ColumnType, value: Value) Error!?ColumnType {
    if (value == .null_value) return found;
    if (value == .array) {
        var common = found;
        for (value.array) |element| common = try commonType(common, element);
        return common;
    }
    const own = cast.typeOf(value);
    const other = found orelse return own;
    if (own == other) return own;
    const own_width = widthOf(own) orelse return error.TypeError;
    const other_width = widthOf(other) orelse return error.TypeError;
    return if (own_width > other_width) own else other;
}

/// A number can become one of a type with a higher number.
fn widthOf(column_type: ColumnType) ?u2 {
    return switch (column_type) {
        .integer => 0,
        .numeric => 1,
        .real => 2,
        else => null,
    };
}

//! The functions for arrays, as PostgreSQL has them.
//!
//! An array has one dimension here. A second one can only come from `ARRAY[a]` with an array `a`,
//! and the functions that look for an element do not take such a list of lists.

const std = @import("std");
const Allocator = std.mem.Allocator;

const cast = @import("cast.zig");
const function_mod = @import("function.zig");
const joining = @import("joining.zig");
const network_function = @import("network_function.zig");
const search_function = @import("search_function.zig");
const Argument = function_mod.Argument;
const Entry = function_mod.Entry;
const Error = function_mod.Error;
const Function = function_mod.Function;
const Value = @import("executor.zig").Value;

pub const functions = [_]Entry{
    .{ "array_append", withNull(&.{ .array, .element }, 2, append) },
    .{ "array_cat", withNull(&.{ .array, .array }, 2, cat) },
    .{ "array_dims", strict(&.{.array}, 1, dims) },
    .{ "array_fill", withNull(&.{ .any, .array }, 2, fill) },
    .{ "array_length", strict(&.{ .array, .integer }, 1, length) },
    .{ "array_lower", strict(&.{ .array, .integer }, 2, lower) },
    .{ "array_ndims", strict(&.{.array}, 1, ndims) },
    .{ "array_position", withNull(&.{ .array, .element, .integer }, 2, position) },
    .{ "array_positions", withNull(&.{ .array, .element }, 2, positions) },
    .{ "array_prepend", withNull(&.{ .element, .array }, 2, prepend) },
    .{ "array_remove", withNull(&.{ .array, .element }, 2, remove) },
    .{ "array_replace", withNull(&.{ .array, .element, .element }, 3, replace) },
    .{ "array_upper", strict(&.{ .array, .integer }, 2, length) },
    .{
        "arrayoverlap",
        .{
            .arguments = &.{ .array, .array },
            .required = 2,
            .call = overlaps,
            // `&&` stands between queries too.
            .others = &.{ search_function.both, network_function.both },
        },
    },
    .{ "trim_array", strict(&.{ .array, .integer }, 2, trim) },
    .{ "cardinality", strict(&.{.array}, 1, cardinality) },
    // `typing.zig` puts the ones below in their place, see `enum_functions`.
    .{ "enum_first", withNull(&.{.any}, 1, noEnum) },
    .{ "enum_last", withNull(&.{.any}, 1, noEnum) },
    .{ "enum_range", withNull(&.{ .any, .any }, 1, noEnum) },
    .{ "enum_first of", withNull(&.{ .array, .any }, 2, enumFirst) },
    .{ "enum_last of", withNull(&.{ .array, .any }, 2, enumLast) },
    .{ "enum_range of", withNull(&.{ .array, .any, .any }, 2, enumRange) },
};

/// The functions that tell about the enum of their arguments, and the ones that do so. These have
/// all values of the enum as one more argument in front, because a NULL does not know its type.
pub const enum_functions = std.StaticStringMapWithEql(
    []const u8,
    std.ascii.eqlIgnoreCase,
).initComptime(.{
    .{ "enum_first", "enum_first of" },
    .{ "enum_last", "enum_last of" },
    .{ "enum_range", "enum_range of" },
});

const Call = @FieldType(Function, "call");

/// NULL for an argument that is NULL.
fn strict(comptime arguments: []const Argument, required: usize, call: Call) Function {
    return .{ .arguments = arguments, .required = required, .call = call };
}

fn withNull(comptime arguments: []const Argument, required: usize, call: Call) Function {
    return .{ .arguments = arguments, .required = required, .takes_null = true, .call = call };
}

/// More would not fit into the memory that PostgreSQL gives an array.
const length_max = 134_217_727;

// ── Dimensions ────────────────────────

/// Without so many elements at the end.
fn trim(gpa: Allocator, values: []const Value) Error!Value {
    const array = values[0].array;
    const count = values[1].integer;
    if (count < 0 or count > array.len) return error.InvalidArgument;
    const kept: Value = .{ .array = array[0 .. array.len - @as(usize, @intCast(count))] };
    return kept.dupe(gpa);
}

fn cardinality(_: Allocator, values: []const Value) Error!Value {
    return .{ .integer = countOf(values[0]) };
}

/// The elements in all lists of a list.
fn countOf(value: Value) i64 {
    if (value != .array) return 1;
    var count: i64 = 0;
    for (value.array) |element| count += countOf(element);
    return count;
}

/// The length of a dimension, or null if the array does not have it. An empty array has none.
fn lengthOf(value: Value, dimension: i64) ?i64 {
    if (dimension < 1 or value != .array or value.array.len == 0) return null;
    if (dimension > 1) return lengthOf(value.array[0], dimension - 1);
    return @intCast(value.array.len);
}

fn length(_: Allocator, values: []const Value) Error!Value {
    const dimension = if (values.len > 1) values[1].integer else 1;
    return .{ .integer = lengthOf(values[0], dimension) orelse return .null_value };
}

fn lower(_: Allocator, values: []const Value) Error!Value {
    return if (lengthOf(values[0], values[1].integer) == null) .null_value else .{ .integer = 1 };
}

fn ndims(_: Allocator, values: []const Value) Error!Value {
    var count: i64 = 0;
    while (lengthOf(values[0], count + 1) != null) count += 1;
    return if (count == 0) .null_value else .{ .integer = count };
}

/// Such as `[1:3]`.
fn dims(gpa: Allocator, values: []const Value) Error!Value {
    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(gpa);
    var dimension: i64 = 1;
    while (lengthOf(values[0], dimension)) |count| : (dimension += 1) {
        try text.print(gpa, "[1:{d}]", .{count});
    }
    if (dimension == 1) return .null_value;
    return .{ .text = try text.toOwnedSlice(gpa) };
}

// ── New arrays ────────────────────────

fn append(gpa: Allocator, values: []const Value) Error!Value {
    return joined(gpa, values[0], .{ .array = values[1..2] });
}

fn prepend(gpa: Allocator, values: []const Value) Error!Value {
    return joined(gpa, .{ .array = values[0..1] }, values[1]);
}

fn cat(gpa: Allocator, values: []const Value) Error!Value {
    return joined(gpa, values[0], values[1]);
}

/// NULL adds nothing to the other array.
fn joined(gpa: Allocator, left: Value, right: Value) Error!Value {
    if (left == .null_value) return right.dupe(gpa);
    if (right == .null_value) return left.dupe(gpa);
    return joining.join(gpa, left, right);
}

fn fill(gpa: Allocator, values: []const Value) Error!Value {
    if (values[1] == .null_value) return error.InvalidArgument;
    const dimensions = values[1].array;
    if (dimensions.len == 0) return .{ .array = try gpa.alloc(Value, 0) };
    if (dimensions.len > 1) return error.TypeError; // No arrays of more dimensions yet.
    if (dimensions[0] == .null_value) return error.InvalidArgument;
    if (dimensions[0] != .integer) return error.TypeError;
    const count = dimensions[0].integer;
    if (count < 0 or count > length_max) return error.ValueOutOfRange;
    var elements: Elements = .init(gpa);
    errdefer elements.deinit();
    try elements.list.ensureTotalCapacityPrecise(gpa, @intCast(count));
    for (0..@intCast(count)) |_| try elements.add(values[0]);
    return elements.toValue();
}

/// The elements of a new array.
const Elements = struct {
    gpa: Allocator,
    list: std.ArrayList(Value) = .empty,

    fn init(gpa: Allocator) Elements {
        return .{ .gpa = gpa };
    }

    fn deinit(self: *Elements) void {
        for (self.list.items) |element| element.free(self.gpa);
        self.list.deinit(self.gpa);
    }

    /// Adds a copy.
    fn add(self: *Elements, element: Value) Error!void {
        try self.list.ensureUnusedCapacity(self.gpa, 1);
        self.list.appendAssumeCapacity(try element.dupe(self.gpa));
    }

    fn toValue(self: *Elements) Error!Value {
        return .{ .array = try self.list.toOwnedSlice(self.gpa) };
    }
};

// ── Elements ──────────────────────────

/// The type that a text of the statement gets as an element, or beside another array.
pub fn elementType(array: Value) ?cast.ColumnType {
    if (array != .array) return null;
    return joining.commonType(null, array) catch null;
}

/// Refuse an element that no element of the array can be equal to.
fn checkElement(array: []const Value, element: Value) Error!void {
    if (element == .array or (array.len > 0 and array[0] == .array)) return error.TypeError;
    const found = try joining.commonType(null, .{ .array = array });
    _ = try joining.commonType(found, element);
}

/// Whether two arrays have an element that is the same, for `&&`. NULL is none.
fn overlaps(_: Allocator, values: []const Value) Error!Value {
    const left = values[0].array;
    const right = values[1].array;
    const element = try joining.commonType(null, values[0]);
    _ = try joining.commonType(element, values[1]); // Refuse arrays of different types.
    for (left) |one| {
        if (one == .null_value) continue;
        for (right) |other| if (one.eql(other)) return .{ .boolean = true };
    }
    return .{ .boolean = false };
}

fn position(_: Allocator, values: []const Value) Error!Value {
    if (values.len > 2 and values[2] == .null_value) return error.InvalidArgument;
    if (values[0] == .null_value) return .null_value;
    const array = values[0].array;
    try checkElement(array, values[1]);
    const start = if (values.len > 2) @max(values[2].integer, 1) - 1 else 0;
    if (start >= array.len) return .null_value;
    for (array[@intCast(start)..], @intCast(start)..) |element, i| {
        if (element.eql(values[1])) return .{ .integer = @intCast(i + 1) };
    }
    return .null_value;
}

fn positions(gpa: Allocator, values: []const Value) Error!Value {
    if (values[0] == .null_value) return .null_value;
    const array = values[0].array;
    try checkElement(array, values[1]);
    var found: Elements = .init(gpa);
    errdefer found.deinit();
    for (array, 1..) |element, i| {
        if (element.eql(values[1])) try found.add(.{ .integer = @intCast(i) });
    }
    return found.toValue();
}

fn remove(gpa: Allocator, values: []const Value) Error!Value {
    if (values[0] == .null_value) return .null_value;
    const array = values[0].array;
    try checkElement(array, values[1]);
    var kept: Elements = .init(gpa);
    errdefer kept.deinit();
    for (array) |element| {
        if (!element.eql(values[1])) try kept.add(element);
    }
    return kept.toValue();
}

fn replace(gpa: Allocator, values: []const Value) Error!Value {
    if (values[0] == .null_value) return .null_value;
    const array = values[0].array;
    try checkElement(array, values[1]);
    try checkElement(array, values[2]);
    var elements: Elements = .init(gpa);
    errdefer elements.deinit();
    for (array) |element| {
        try elements.add(if (element.eql(values[1])) values[2] else element);
    }
    const replaced = try elements.toValue();
    defer replaced.free(gpa);
    // A number of a wider type makes all of them wider.
    return joining.withCommonType(gpa, replaced);
}

// ── The values of an enum ──

fn noEnum(_: Allocator, _: []const Value) Error!Value {
    return Error.TypeError;
}

fn enumFirst(gpa: Allocator, values: []const Value) Error!Value {
    const all = values[0].array;
    return if (all.len > 0) try all[0].dupe(gpa) else Error.InvalidArgument;
}

fn enumLast(gpa: Allocator, values: []const Value) Error!Value {
    const all = values[0].array;
    return if (all.len > 0) try all[all.len - 1].dupe(gpa) else Error.InvalidArgument;
}

/// All values, or the ones between two. NULL stands for the first one, or for the last one.
fn enumRange(gpa: Allocator, values: []const Value) Error!Value {
    const all = values[0].array;
    if (values.len == 2) return values[0].dupe(gpa);
    var start: usize = 0;
    var end = all.len;
    for (all, 0..) |value, i| {
        if (value.eql(values[1])) start = i;
        if (value.eql(values[2])) end = i + 1;
    }
    const range: Value = .{ .array = all[start..@max(start, end)] };
    return range.dupe(gpa);
}

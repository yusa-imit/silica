//! Arrays with more than one dimension, and parts of arrays: an element as in `a[2]` and
//! `m[1][2]`, and a slice as in `a[2:3]`.
//!
//! An array of two dimensions is a list of lists that all have the same length. An empty array has
//! no dimension. The first element of each list has the number 1, and an array has no other
//! bounds here.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const cast = @import("cast.zig");
const reason = @import("reason.zig");
const Value = @import("executor.zig").Value;

pub const Error = cast.Error;

/// As many as PostgreSQL has.
pub const dimensions_max = 6;

/// An array that grows to a place far behind its end would only be a waste of memory.
const length_max = std.math.maxInt(u24);

/// The part of one dimension.
pub const Place = struct {
    /// Where a slice begins. Null if it begins with the first element.
    first: ?i64 = null,
    /// The number of an element, or of the last one of a slice. Null for the end of the array.
    last: ?i64,
    is_slice: bool = false,
};

/// How many dimensions an array has.
pub fn dimensionsOf(array: []const Value) usize {
    var count: usize = 0;
    var inner = array;
    while (inner.len > 0) {
        count += 1;
        if (inner[0] != .array) break;
        inner = inner[0].array;
    }
    return count;
}

/// Tells whether the lists that are read one after the other make an array: they have to be of the
/// same length, and all elements in the same dimension. The dimensions begin at 0.
pub const Shape = struct {
    lengths: [dimensions_max]?usize = @splat(null),
    /// The dimension whose lists have the elements, once there was one.
    innermost: ?usize = null,

    /// Whether a list of the dimension has more lists, now that one of these or an element comes.
    pub fn hasLists(self: *Shape, dimension: usize, is_list: bool) bool {
        if (!is_list and self.innermost == null) self.innermost = dimension;
        return dimension < self.innermost orelse dimension + 1;
    }

    /// Whether a list of the dimension can have this length.
    pub fn takesLength(self: *Shape, dimension: usize, length: usize) bool {
        const others = self.lengths[dimension] orelse length;
        self.lengths[dimension] = others;
        return length == others;
    }
};

/// The parts of an array that have `count` dimensions, one after the other. They are the elements
/// for 0. The parts belong to `array`, and the list to the caller.
pub fn partsOf(gpa: Allocator, array: []const Value, count: usize) Error![]const Value {
    var parts: std.ArrayList(Value) = .empty;
    errdefer parts.deinit(gpa);
    const all = dimensionsOf(array);
    if (count > 0 and count == all) {
        try parts.append(gpa, .{ .array = array });
    } else if (count < all) try addParts(gpa, &parts, array, all - count - 1);
    return parts.toOwnedSlice(gpa);
}

fn addParts(
    gpa: Allocator,
    parts: *std.ArrayList(Value),
    array: []const Value,
    depth: usize,
) Error!void {
    if (depth == 0) return parts.appendSlice(gpa, array);
    for (array) |inner| if (inner == .array) try addParts(gpa, parts, inner.array, depth - 1);
}

/// The length of a dimension, which begin at 0.
fn lengthOf(array: []const Value, dimension: usize) usize {
    var inner = array;
    for (0..dimension) |_| {
        if (inner.len == 0 or inner[0] != .array) return 0;
        inner = inner[0].array;
    }
    return inner.len;
}

fn countOf(array: []const Value) usize {
    if (array.len == 0 or array[0] != .array) return array.len;
    return array.len * countOf(array[0].array);
}

/// Whether one of the elements, in all dimensions, is equal to the value.
pub fn contains(array: []const Value, value: Value) bool {
    return for (array) |element| {
        const is_found = if (element == .array)
            contains(element.array, value)
        else
            element != .null_value and element.eql(value);
        if (is_found) break true;
    } else false;
}

/// As in PostgreSQL, one slice makes all places slices, and `[n]` among them is `[1:n]`.
pub fn hasSlice(places: []const Place) bool {
    return for (places) |place| {
        if (place.is_slice) break true;
    } else false;
}

/// The part of the array. There is NULL for an element outside of it, and an empty array for a
/// slice. The caller owns the result.
pub fn get(gpa: Allocator, array: []const Value, places: []const Place) Error!Value {
    assert(places.len > 0);
    if (hasSlice(places)) return .{ .array = try slice(gpa, array, places) };
    var value: Value = .{ .array = array };
    for (places) |place| {
        if (value != .array) return .null_value;
        const number = place.last.?;
        if (number < 1 or number > value.array.len) return .null_value;
        value = value.array[@intCast(number - 1)];
    }
    return if (value == .array) .null_value else value.dupe(gpa);
}

fn slice(gpa: Allocator, array: []const Value, places: []const Place) Error![]const Value {
    const count = dimensionsOf(array);
    if (count < places.len) return gpa.alloc(Value, 0);
    var ranges: [dimensions_max]Range = undefined;
    for (ranges[0..count], 0..) |*range, dimension| {
        const length = lengthOf(array, dimension);
        const place: Place = if (dimension < places.len)
            places[dimension]
        else
            .{ .last = null, .is_slice = true };
        const first = @max(place.first orelse 1, 1);
        const last = @min(place.last orelse std.math.maxInt(i64), @as(i64, @intCast(length)));
        if (first > last) return gpa.alloc(Value, 0);
        range.* = .{ .start = @intCast(first - 1), .end = @intCast(last) };
    }
    return copyOf(gpa, array, ranges[0..count]);
}

const Range = struct { start: usize, end: usize };

fn copyOf(gpa: Allocator, array: []const Value, ranges: []const Range) Error![]const Value {
    // Files of Silica 2.0 can have arrays with lists of different lengths.
    const end = @min(ranges[0].end, array.len);
    const from = array[@min(ranges[0].start, end)..end];
    var list: List = try .init(gpa, from.len);
    errdefer list.deinit();
    for (from) |value| list.add(if (ranges.len > 1 and value == .array)
        .{ .array = try copyOf(gpa, value.array, ranges[1..]) }
    else
        try value.dupe(gpa));
    return list.items;
}

/// The elements of a new array, which are NULL at first.
const List = struct {
    gpa: Allocator,
    items: []Value,
    count: usize = 0,

    fn init(gpa: Allocator, length: usize) Error!List {
        const items = try gpa.alloc(Value, length);
        @memset(items, .null_value);
        return .{ .gpa = gpa, .items = items };
    }

    fn deinit(self: *List) void {
        for (self.items) |item| item.free(self.gpa);
        self.gpa.free(self.items);
    }

    fn add(self: *List, value: Value) void {
        self.items[self.count] = value;
        self.count += 1;
    }
};

/// A copy of the array with a new value for an element, or with the elements of `value` in a
/// slice. An array of one dimension grows if the place is behind its end. The caller owns it.
pub fn set(
    gpa: Allocator,
    array: []const Value,
    places: []const Place,
    value: Value,
) Error![]const Value {
    assert(places.len > 0);
    if (places.len > dimensions_max) return tooManyDimensions(places.len);
    if (hasSlice(places)) return setSlice(gpa, array, places, value);
    if (value == .array) return error.TypeError;
    var ranges: [dimensions_max]Range = undefined;
    for (ranges[0..places.len], places) |*range, place| {
        const number = place.last.?;
        if (number < 1 or number > length_max) return outOfRange();
        range.* = .{ .start = @intCast(number - 1), .end = @intCast(number) };
    }
    return change(gpa, array, ranges[0..places.len], &.{value});
}

fn setSlice(
    gpa: Allocator,
    array: []const Value,
    places: []const Place,
    value: Value,
) Error![]const Value {
    if (value == .null_value) return copyAll(gpa, array);
    if (value != .array) return error.TypeError;
    const count = if (array.len == 0) places.len else dimensionsOf(array);
    if (count < places.len) return wrongCount();
    var ranges: [dimensions_max]Range = undefined;
    for (ranges[0..count], 0..) |*range, dimension| {
        const place: Place = if (dimension < places.len) places[dimension] else .{ .last = null };
        const is_open = place.last == null or (place.is_slice and place.first == null);
        if (array.len == 0 and is_open) return emptyWithoutBounds();
        const first = place.first orelse 1;
        const last = place.last orelse @as(i64, @intCast(lengthOf(array, dimension)));
        if (first > last) {
            const text = "upper bound cannot be less than lower bound";
            return reason.give(Error.TypeError, "2202E", text, .{});
        }
        if (first < 1 or last > length_max) return outOfRange();
        range.* = .{ .start = @intCast(first - 1), .end = @intCast(last) };
    }
    var values: std.ArrayList(Value) = try .initCapacity(gpa, countOf(value.array));
    defer values.deinit(gpa); // Only the list. The elements belong to `value`.
    flatten(value.array, &values);
    return change(gpa, array, ranges[0..count], values.items);
}

/// The array with the values in the ranges, one after the other.
fn change(
    gpa: Allocator,
    array: []const Value,
    ranges: []const Range,
    values: []const Value,
) Error![]const Value {
    var count: usize = 1;
    for (ranges) |range| count *|= range.end - range.start;
    if (count > values.len) {
        return reason.give(Error.TypeError, "2202E", "source array too small", .{});
    }
    if (array.len > 0 and dimensionsOf(array) != ranges.len) return wrongCount();
    // Only an array of one dimension can grow, and an empty one gets the bounds of the ranges.
    if (array.len > 0 and ranges.len > 1) for (ranges, 0..) |range, dimension| {
        if (range.end > lengthOf(array, dimension)) return outOfRange();
    };
    var size: usize = 1;
    for (ranges) |range| size *|= range.end;
    if (size > length_max) return outOfRange();
    var rest = values;
    return withValues(gpa, array, ranges, &rest);
}

fn withValues(
    gpa: Allocator,
    array: []const Value,
    ranges: []const Range,
    rest: *[]const Value,
) Error![]const Value {
    var list: List = try .init(gpa, @max(array.len, ranges[0].end));
    errdefer list.deinit();
    for (0..list.items.len) |i| {
        const is_inside = i >= ranges[0].start and i < ranges[0].end;
        const old: Value = if (i < array.len) array[i] else .null_value;
        if (ranges.len > 1) {
            const inner: []const Value = if (old == .array) old.array else &.{};
            // A list before the first new value has as many elements as the others.
            var none: []const Value = &.{};
            const from = if (is_inside) rest else &none;
            list.add(.{ .array = try withValues(gpa, inner, ranges[1..], from) });
        } else if (is_inside and rest.len > 0) {
            list.add(try rest.*[0].dupe(gpa));
            rest.* = rest.*[1..];
        } else list.add(try old.dupe(gpa));
    }
    return list.items;
}

fn copyAll(gpa: Allocator, array: []const Value) Error![]const Value {
    return (try (Value{ .array = array }).dupe(gpa)).array;
}

fn flatten(array: []const Value, values: *std.ArrayList(Value)) void {
    for (array) |value| {
        if (value == .array) flatten(value.array, values) else values.appendAssumeCapacity(value);
    }
}

/// An array with the value in all places. The caller owns it.
pub fn filled(gpa: Allocator, lengths: []const usize, value: Value) Error![]const Value {
    var list: List = try .init(gpa, lengths[0]);
    errdefer list.deinit();
    for (0..lengths[0]) |_| list.add(if (lengths.len > 1)
        .{ .array = try filled(gpa, lengths[1..], value) }
    else
        try value.dupe(gpa));
    return list.items;
}

// ── Arrays as elements ──

/// What `ARRAY[a, b]` is for these elements, which it takes: a list of them, or an array with one
/// more dimension if they are arrays.
pub fn listOf(gpa: Allocator, elements: []Value) Error!Value {
    const list: Value = .{ .array = elements };
    errdefer list.free(gpa);
    const has_array = for (elements) |element| {
        if (element == .array) break true;
    } else false;
    if (!has_array) return list;
    return listOfArrays(gpa, elements);
}

/// As `listOf`, where all elements are arrays, or NULL.
pub fn listOfArrays(gpa: Allocator, elements: []Value) Error!Value {
    var first: ?[]const Value = null;
    var has_empty = false;
    for (elements) |element| {
        if (element != .null_value and element != .array) return error.TypeError;
        if (element == .null_value or element.array.len == 0) {
            has_empty = true;
            continue;
        }
        if (first == null) first = element.array;
        if (!haveSameDimensions(first.?, element.array)) return differentDimensions();
    }
    const some = first orelse {
        const empty = try gpa.alloc(Value, 0);
        (Value{ .array = elements }).free(gpa);
        return .{ .array = empty };
    };
    if (has_empty) return differentDimensions();
    const count = dimensionsOf(some) + 1;
    if (count > dimensions_max) return tooManyDimensions(count);
    return .{ .array = elements };
}

pub fn haveSameDimensions(a: []const Value, b: []const Value) bool {
    const count = dimensionsOf(a);
    if (count != dimensionsOf(b)) return false;
    return for (0..count) |dimension| {
        if (lengthOf(a, dimension) != lengthOf(b, dimension)) break false;
    } else true;
}

/// Whether `array_agg` can take the value after the first one. A query in ARRAY(...) is the same.
pub fn checkNext(first: ?Value, next: Value) Error!void {
    const has_arrays = next == .array or (first != null and first.? == .array);
    if (!has_arrays) return;
    if (next == .null_value or (first != null and first.? == .null_value)) {
        return reason.give(Error.TypeError, "22004", "cannot accumulate null arrays", .{});
    }
    if (first == null and next.array.len == 0) {
        return reason.give(Error.TypeError, "2202E", "cannot accumulate empty arrays", .{});
    }
    // A column without a type can have arrays and other values.
    const is_even = first == null or
        (first.? == .array and next == .array and haveSameDimensions(first.?.array, next.array));
    if (!is_even) {
        const text = "cannot accumulate arrays of different dimensionality";
        return reason.give(Error.TypeError, "2202E", text, .{});
    }
    const count = dimensionsOf(next.array) + 1;
    if (count > dimensions_max) return tooManyDimensions(count);
}

// ── Errors ──

pub fn tooManyDimensions(count: usize) Error {
    const text = "number of array dimensions ({d}) exceeds the maximum allowed ({d})";
    return reason.give(Error.TypeError, "54000", text, .{ count, dimensions_max });
}

fn differentDimensions() Error {
    const text = "multidimensional arrays must have array expressions with matching dimensions";
    return reason.give(Error.TypeError, "2202E", text, .{});
}

fn wrongCount() Error {
    return reason.give(Error.TypeError, "2202E", "wrong number of array subscripts", .{});
}

fn outOfRange() Error {
    return reason.give(Error.TypeError, "2202E", "array subscript out of range", .{});
}

fn emptyWithoutBounds() Error {
    const text = "array slice subscript must provide both boundaries";
    const refused = reason.give(Error.TypeError, "2202E", text, .{});
    reason.explain("When assigning to a slice of an empty array value, slice boundaries must be " ++
        "fully specified.", .{});
    return refused;
}

// ── Tests ──

const testing = std.testing;

fn testArray(text: []const u8) ![]const Value {
    return cast.parseArray(testing.allocator, text, .{ .column_type = .integer });
}

fn expectArray(expected: []const u8, found: []const Value) !void {
    const value: Value = .{ .array = found };
    defer value.free(testing.allocator);
    const text = try cast.format(testing.allocator, value);
    defer testing.allocator.free(text);
    try testing.expectEqualStrings(expected, text);
}

test "parts of an array" {
    const gpa = testing.allocator;
    const own: Value = .{ .array = try testArray("{{1,2,3},{4,5,6}}") };
    defer own.free(gpa);
    const array = own.array;
    try testing.expectEqual(2, dimensionsOf(array));
    const six = try get(gpa, array, &.{ .{ .last = 2 }, .{ .last = 3 } });
    try testing.expectEqual(6, six.integer);
    for ([_][]const Place{
        &.{.{ .last = 1 }},
        &.{ .{ .last = 3 }, .{ .last = 1 } },
        &.{ .{ .last = 1 }, .{ .last = 0 } },
        &.{ .{ .last = 1 }, .{ .last = 1 }, .{ .last = 1 } },
    }) |places| try testing.expect(try get(gpa, array, places) == .null_value);

    const all: Place = .{ .last = null, .is_slice = true };
    const cases = [_]struct { []const Place, []const u8 }{
        .{ &.{all}, "{{1,2,3},{4,5,6}}" },
        .{ &.{ all, .{ .first = 2, .last = 3, .is_slice = true } }, "{{2,3},{5,6}}" },
        .{ &.{ .{ .first = 2, .last = 9, .is_slice = true }, .{ .last = 1 } }, "{{4}}" },
        .{ &.{ all, .{ .first = 3, .last = 2, .is_slice = true } }, "{}" },
        .{ &.{ all, all, all }, "{}" },
    };
    for (cases) |case| {
        const places, const expected = case;
        try expectArray(expected, (try get(gpa, array, places)).array);
    }
}

test "new values in a part of an array" {
    const gpa = testing.allocator;
    const cases = [_]struct { []const u8, []const Place, []const u8, []const u8 }{
        .{ "{1,2}", &.{.{ .last = 1 }}, "9", "{9,2}" },
        .{ "{1,2}", &.{.{ .last = 4 }}, "9", "{1,2,NULL,9}" },
        .{ "{}", &.{ .{ .last = 1 }, .{ .last = 2 } }, "9", "{{NULL,9}}" },
        .{ "{{1,2},{3,4}}", &.{ .{ .last = 2 }, .{ .last = 1 } }, "9", "{{1,2},{9,4}}" },
        .{ "{1,2,3}", &.{.{ .first = 2, .last = 3, .is_slice = true }}, "{8,9}", "{1,8,9}" },
        .{ "{1}", &.{.{ .first = 3, .last = 4, .is_slice = true }}, "{8,9}", "{1,NULL,8,9}" },
        .{ "{}", &.{.{ .first = 2, .last = 2, .is_slice = true }}, "{8}", "{NULL,8}" },
        .{
            "{{1,2},{3,4}}",
            &.{ .{ .last = null, .is_slice = true }, .{ .first = 2, .last = 2, .is_slice = true } },
            "{8,9}",
            "{{1,8},{3,9}}",
        },
    };
    for (cases) |case| {
        const before, const places, const new, const expected = case;
        const array: Value = .{ .array = try testArray(before) };
        defer array.free(gpa);
        const value: Value = if (new[0] == cast.array_start)
            .{ .array = try testArray(new) }
        else
            .{ .integer = try std.fmt.parseInt(i64, new, 10) };
        defer value.free(gpa);
        try expectArray(expected, try set(gpa, array.array, places, value));
    }
}

test "values that are not all arrays, from a column without a type" {
    const Session = @import("answer_test.zig").Session;
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v)",
        "INSERT INTO t VALUES (1, 'a'), (2, ARRAY[1, 2]), (3, 7), (4, ARRAY[3, 4])",
    });
    defer session.deinit();
    const mixed = [_][]const u8{
        "SELECT array_agg(v ORDER BY id) FROM t",
        "SELECT array_agg(v ORDER BY id DESC) FROM t WHERE id > 2",
        "SELECT ARRAY(SELECT v FROM t ORDER BY id)",
        "SELECT ARRAY(SELECT v FROM t WHERE id > 1 ORDER BY id)",
    };
    for (mixed) |sql| try session.expectError(error.TypeError, sql);
    const arrays = "SELECT array_agg(v ORDER BY id) FROM t WHERE id % 2 = 0";
    try session.expect(arrays, "{{1,2},{3,4}}");
    try session.expect("SELECT array_agg(v ORDER BY id) FROM t WHERE id % 2 = 1", "{a,7}");
}

test "the order of values from a column without a type" {
    const Session = @import("answer_test.zig").Session;
    var session: Session = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v)",
        "INSERT INTO t VALUES (1, true), (2, 'b'), (3, x'01'), (4, 'a'), (5, ARRAY[1]), " ++
            "(6, DATE '2024-01-01'), (7, 5), (8, TIME '10:00'), (9, NULL), (10, false)",
    });
    defer session.deinit();
    try session.expect("SELECT id FROM t ORDER BY v", "7;6;8;4;2;3;10;1;5;9");
    try session.expect("SELECT id FROM t ORDER BY v DESC", "9;5;1;10;3;2;4;8;6;7");
    try session.expect("SELECT count(DISTINCT v) FROM t", "9");
}

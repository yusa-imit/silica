//! The functions and operators for ranges and multiranges, as PostgreSQL has them.

const std = @import("std");
const Allocator = std.mem.Allocator;

const BinaryOp = @import("ast.zig").BinaryOp;
const cast = @import("cast.zig");
const Target = cast.Target;
const function_mod = @import("function.zig");
const Entry = function_mod.Entry;
const Error = function_mod.Error;
const Function = function_mod.Function;
const range_mod = @import("range.zig");
const Kind = range_mod.Kind;
const Range = range_mod.Range;
const Relation = range_mod.Relation;
const partsOf = range_mod.partsOf;
const reason = @import("reason.zig");
const Value = @import("executor.zig").Value;

pub const functions = constructors ++ [_]Entry{
    .{ "isempty", question(isEmpty) },
    .{ "lower_inc", question(hasLower) },
    .{ "lower_inf", question(isOpenBelow) },
    .{ "multirange", .{ .arguments = &.{.range}, .required = 1, .call = multirange } },
    .{ parts_name, .{ .arguments = &.{.range}, .required = 1, .call = partsAsArray } },
    .{ "range_adjacent", comparison(.touches) },
    .{ "range_merge", .{ .arguments = &.{.range}, .required = 1, .call = whole, .others = &.{
        .{ .arguments = &.{ .range, .range }, .required = 2, .call = merged },
    } } },
    .{ "range_overleft", comparison(.ends_not_after) },
    .{ "range_overright", comparison(.begins_not_before) },
    .{ "upper_inc", question(hasUpper) },
    .{ "upper_inf", question(isOpenAbove) },
};

/// What `unnest` reads of a multirange. PostgreSQL has no function with the name.
pub const parts_name = "multirange_parts";

/// `a && b`, which stands between arrays too.
pub const both = comparison(.overlaps);

/// The forms of `lower` and `upper` for a range.
pub const lower: Function = .{ .arguments = &.{.range}, .required = 1, .call = lowerEnd };
pub const upper: Function = .{ .arguments = &.{.range}, .required = 1, .call = upperEnd };

fn question(comptime is: fn ([]const Range) bool) Function {
    const Wrapper = struct {
        fn call(_: Allocator, values: []const Value) Error!Value {
            return .{ .boolean = is(partsOf(values[0])) };
        }
    };
    return .{ .arguments = &.{.range}, .required = 1, .call = Wrapper.call };
}

fn comparison(comptime relation: Relation) Function {
    const Wrapper = struct {
        fn call(_: Allocator, values: []const Value) Error!Value {
            return .{ .boolean = relation.has(partsOf(values[0]), partsOf(values[1])) };
        }
    };
    return .{ .arguments = &.{ .range, .range }, .required = 2, .call = Wrapper.call };
}

// ── Parts of a range ──

fn isEmpty(parts: []const Range) bool {
    return parts.len == 0;
}

fn hasLower(parts: []const Range) bool {
    return parts.len > 0 and parts[0].has_lower;
}

fn hasUpper(parts: []const Range) bool {
    return parts.len > 0 and parts[parts.len - 1].has_upper;
}

fn isOpenBelow(parts: []const Range) bool {
    return parts.len > 0 and parts[0].lower == .null_value;
}

fn isOpenAbove(parts: []const Range) bool {
    return parts.len > 0 and parts[parts.len - 1].upper == .null_value;
}

fn lowerEnd(gpa: Allocator, values: []const Value) Error!Value {
    return range_mod.whole(partsOf(values[0])).lower.dupe(gpa);
}

fn upperEnd(gpa: Allocator, values: []const Value) Error!Value {
    return range_mod.whole(partsOf(values[0])).upper.dupe(gpa);
}

fn whole(gpa: Allocator, values: []const Value) Error!Value {
    const range = range_mod.whole(partsOf(values[0]));
    return .{ .range = try range.dupe(gpa) };
}

fn merged(gpa: Allocator, values: []const Value) Error!Value {
    if (values[0] != .range or values[1] != .range) return error.TypeError;
    const range = range_mod.merged(values[0].range, values[1].range);
    return .{ .range = try range.dupe(gpa) };
}

fn multirange(gpa: Allocator, values: []const Value) Error!Value {
    return .{ .multirange = try range_mod.dupeAll(gpa, partsOf(values[0])) };
}

fn partsAsArray(gpa: Allocator, values: []const Value) Error!Value {
    const parts = partsOf(values[0]);
    const array = try gpa.alloc(Value, parts.len);
    errdefer gpa.free(array);
    for (array, parts, 0..) |*element, *part, i| {
        errdefer for (array[0..i]) |own| own.free(gpa);
        element.* = .{ .range = try part.dupe(gpa) };
    }
    return .{ .array = array };
}

// ── New ranges ──

/// `int4range(1, 5, '[]')` and `int4multirange(a, b)`, for each kind.
const constructors = entries: {
    var all: []const Entry = &.{};
    for (std.enums.values(Kind)) |kind| all = all ++ .{
        .{ kind.name(), Function{
            .arguments = &.{ .any, .any, .text },
            .required = 2,
            .takes_null = true,
            .call = Constructor(kind).range,
        } },
        .{ kind.multirangeName(), Function{
            .arguments = &.{.range},
            .required = 0,
            .is_variadic = true,
            .takes_null = true,
            .call = Constructor(kind).multirange,
        } },
    };
    break :entries all[0..all.len].*;
};

fn Constructor(comptime kind: Kind) type {
    return struct {
        fn range(gpa: Allocator, values: []const Value) Error!Value {
            var made: Range = .{ .has_lower = true };
            if (values.len > 2) {
                const text = "range constructor flags argument must not be null";
                if (values[2] == .null_value) {
                    return reason.give(error.InvalidValue, "22000", text, .{});
                }
                made.has_lower, made.has_upper = try flagsOf(values[2].text);
            }
            var scratch: std.heap.ArenaAllocator = .init(gpa);
            defer scratch.deinit();
            made.lower = try endOf(scratch.allocator(), values[0]);
            made.upper = try endOf(scratch.allocator(), values[1]);
            const own = try Range.init(kind, made);
            return .{ .range = try own.dupe(gpa) };
        }

        fn endOf(arena: Allocator, value: Value) Error!Value {
            const context: cast.Context = if (value == .text) .explicit else .assignment;
            return cast.cast(arena, value, kind.element(), context);
        }

        fn multirange(gpa: Allocator, values: []const Value) Error!Value {
            if (values.len == 1 and values[0] == .null_value) return .null_value;
            const ranges = try gpa.alloc(Range, values.len);
            defer gpa.free(ranges);
            for (ranges, values) |*to, value| switch (value) {
                .range => |own| to.* = own.*,
                .null_value => {
                    const text = "multirange values cannot contain null members";
                    return reason.give(error.InvalidValue, "22004", text, .{});
                },
                else => return error.TypeError,
            };
            return .{ .multirange = try range_mod.joined(gpa, ranges) };
        }
    };
}

/// Whether the ends are in the range, for `[)` and its like.
fn flagsOf(text: []const u8) Error!struct { bool, bool } {
    const is_known = text.len == 2 and (text[0] == '[' or text[0] == '(') and
        (text[1] == ']' or text[1] == ')');
    if (is_known) return .{ text[0] == '[', text[1] == ']' };
    const err = reason.give(error.InvalidValue, "42601", "invalid range bound flags", .{});
    reason.suggest("Valid values are \"[]\", \"[)\", \"(]\", and \"()\".", .{});
    return err;
}

// ── Operators ──

const relations = std.StaticStringMap(Relation).initComptime(.{
    .{ "&&", .overlaps },          .{ "@>", .contains }, .{ "<@", .is_contained },
    .{ "<<", .is_before },         .{ ">>", .is_after }, .{ "&<", .ends_not_after },
    .{ "&>", .begins_not_before }, .{ "-|-", .touches },
});

pub fn relationOf(sign: []const u8) ?Relation {
    return relations.get(sign);
}

const combinations = std.StaticStringMap(range_mod.Combination).initComptime(.{
    .{ "+", .both }, .{ "*", .shared }, .{ "-", .without },
});

/// What a statement writes for an operator, if it can have a range beside it.
pub fn signOf(op: BinaryOp) ?[]const u8 {
    return switch (op) {
        .add => "+",
        .subtract => "-",
        .multiply => "*",
        .left_shift => "<<",
        .right_shift => ">>",
        .json_contains => "@>",
        .json_contained_by => "<@",
        .equal => "=",
        .not_equal => "<>",
        .less_than => "<",
        .greater_than => ">",
        .less_than_or_equal => "<=",
        .greater_than_or_equal => ">=",
        else => null,
    };
}

fn compares(sign: []const u8) bool {
    return std.mem.findNone(u8, sign, "<>=") == null and !relations.has(sign);
}

/// The operators that only ranges have, with the functions that the parser makes of them.
const own_signs = [_]struct { sign: []const u8, function: []const u8 }{
    .{ .sign = "-|-", .function = "range_adjacent" },
    .{ .sign = "&<", .function = "range_overleft" },
    .{ .sign = "&>", .function = "range_overright" },
};

/// The operator that a text begins with, if it is one of these.
pub fn signAt(text: []const u8) ?[]const u8 {
    return for (own_signs) |own| {
        if (std.mem.startsWith(u8, text, own.sign)) break own.sign;
    } else null;
}

pub fn functionOf(sign: []const u8) []const u8 {
    return for (own_signs) |own| {
        if (std.mem.eql(u8, own.sign, sign)) break own.function;
    } else unreachable; // SAFETY: the tokenizer has found it with `signAt`.
}

pub fn signOfFunction(name: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, name, "arrayoverlap")) return "&&";
    return for (own_signs) |own| {
        if (std.mem.eql(u8, own.function, name)) break own.sign;
    } else null;
}

/// Whether one of two values is a range or a multirange, and none is NULL.
pub fn isBeside(left: Value, right: Value) bool {
    if (left == .null_value or right == .null_value) return false;
    return range_mod.isValue(left) or range_mod.isValue(right);
}

/// The value of an operator where `isBeside` holds.
pub fn apply(gpa: Allocator, sign: []const u8, left: Value, right: Value) Error!Value {
    if (combinations.get(sign)) |how| return range_mod.combined(gpa, how, left, right);
    const relation = relations.get(sign) orelse return error.TypeError;
    if (range_mod.isValue(left) and range_mod.isValue(right)) {
        return .{ .boolean = relation.has(partsOf(left), partsOf(right)) };
    }
    const parts, const value = switch (relation) {
        .contains => .{ left, right },
        .is_contained => .{ right, left },
        else => return error.TypeError,
    };
    if (!range_mod.isValue(parts)) return error.TypeError;
    return .{ .boolean = for (partsOf(parts)) |*part| {
        if (part.holds(value)) break true;
    } else false };
}

// ── Types ──

pub fn isRange(target: Target) bool {
    return target.column_type == .range or target.column_type == .multirange;
}

/// Whether there is a cast between two types, as far as a range or a multirange is one of them.
pub fn canCast(from: Target, to: Target) bool {
    if (!isRange(from) and !isRange(to)) return true;
    return for ([_]Target{ from, to }) |own| switch (own.column_type) {
        .untyped, .text, .citext => break true, // The text of a value can become each type.
        else => {},
    } else switch (to.column_type) {
        .range => from.column_type == .range,
        .multirange => isRange(from),
        else => false,
    };
}

const boolean: Target = .{ .column_type = .boolean };

/// The types that the two sides of an operator get, and the one of its value. One of the sides is
/// a range or a multirange. Null if there is no such operator. A text of the statement is
/// `untyped`.
pub fn typesOf(sign: []const u8, left: Target, right: Target) ?struct {
    left: Target,
    right: Target,
    result: Target,
} {
    const own = if (isRange(left)) left else right;
    const kind = own.rangeKind() orelse return null;
    const relation = relations.get(sign);
    if (relation == null and !combinations.has(sign) and !compares(sign)) return null;
    var sides = [_]Target{ left, right };
    for (&sides, 0..) |*side, i| {
        if (isRange(side.*)) {
            if (side.rangeKind() != kind) return null;
            if (relation == null and side.column_type != own.column_type) return null;
        } else if (side.column_type == .untyped) {
            side.* = own; // As in PostgreSQL, also where a value could stand.
        } else {
            const can_be_value = if (i == 0) relation == .is_contained else relation == .contains;
            const element = kind.element();
            if (!can_be_value or side.column_type != element.column_type) return null;
            side.* = element;
        }
    }
    const result = if (combinations.has(sign)) own else boolean;
    return .{ .left = sides[0], .right = sides[1], .result = result };
}

/// The type of a function for the types of its arguments, if one of them is a range or a
/// multirange and the function has a type that depends on it.
pub fn resultOf(name: []const u8, arguments: []const Target) ?Target {
    const kind = for (arguments) |own| {
        if (isRange(own)) break own.rangeKind() orelse return null;
    } else return null;
    const what = results.get(name) orelse return null;
    return switch (what) {
        .element => kind.element(),
        .range => kind.range(),
        .multirange => kind.multirange(),
    };
}

const results = std.StaticStringMap(enum { element, range, multirange }).initComptime(.{
    .{ "lower", .element },         .{ "upper", .element },        .{ "range_merge", .range },
    .{ "multirange", .multirange }, .{ "range_agg", .multirange },
});

/// Whether PostgreSQL takes a value of a type for an end of a range without a cast.
pub fn takesEnd(kind: Kind, own: Target) bool {
    return switch (own.column_type) {
        .untyped => true,
        .integer => kind != .date and kind != .ts and kind != .tstz,
        .numeric => kind == .num,
        .date => kind == .date or kind == .ts or kind == .tstz,
        .timestamp => kind == .ts or kind == .tstz,
        .timestamptz => kind == .tstz,
        else => false,
    };
}

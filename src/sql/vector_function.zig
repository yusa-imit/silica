//! The functions and operators of the extension `vector`. See `vector.zig` for its types.
//!
//! Most of them take a `vector` or a `halfvec`. Beside a `halfvec`, a `vector` becomes one, as in
//! PostgreSQL.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Target = cast.Target;
const Database = @import("engine.zig").Database;
const EvalError = @import("executor.zig").EvalError;
const extended = @import("extended.zig");
const extension = @import("extension.zig");
const schema = @import("schema.zig");
const system_function = @import("system_function.zig");
const fixed = system_function.fixed;
const Function = system_function.Function;
const Value = @import("executor.zig").Value;
const vector = @import("vector.zig");
const Kind = vector.Kind;
const Measure = vector.Measure;
const Operation = vector.Operation;

pub const name = "vector";

const Run = *const fn (*Database, Allocator, []const Value) EvalError!Value;

const real: Target = .{ .column_type = .real };
const integer: Target = .{ .column_type = .integer, .modifier = .{ .precision = 4 } };
const of_vector: Target = extended.Kind.vector.target(0);
const of_halfvec: Target = extended.Kind.halfvec.target(0);
/// One of the two, the same for all arguments and the result.
const either: Target = .{ .column_type = .extended };

/// In the order of their names.
pub const functions = [_]extension.Entry{
    .{ "cosine_distance", fixed(measured(.cosine), &.{ either, either }, real) },
    .{ "halfvec_add", changed(.add, of_halfvec) },
    .{ "halfvec_cmp", fixed(compare, &.{ of_halfvec, of_halfvec }, integer) },
    .{ "halfvec_concat", fixed(concat, &.{ of_halfvec, of_halfvec }, of_halfvec) },
    .{ "halfvec_l2_squared_distance", ofOne(.l2_squared, of_halfvec) },
    .{ "halfvec_mul", changed(.multiply, of_halfvec) },
    .{ "halfvec_negative_inner_product", ofOne(.negative_inner_product, of_halfvec) },
    .{ "halfvec_spherical_distance", ofOne(.spherical, of_halfvec) },
    .{ "halfvec_sub", changed(.subtract, of_halfvec) },
    .{ "inner_product", fixed(measured(.inner_product), &.{ either, either }, real) },
    .{ "l1_distance", fixed(measured(.l1), &.{ either, either }, real) },
    .{ "l2_distance", fixed(measured(.l2), &.{ either, either }, real) },
    .{ "l2_norm", fixed(norm, &.{of_halfvec}, real) },
    .{ "l2_normalize", fixed(normalize, &.{either}, either) },
    .{ "subvector", fixed(part, &.{ either, integer, integer }, either) },
    .{ "vector_add", changed(.add, of_vector) },
    .{ "vector_cmp", fixed(compare, &.{ of_vector, of_vector }, integer) },
    .{ "vector_concat", fixed(concat, &.{ of_vector, of_vector }, of_vector) },
    .{ "vector_dims", fixed(dimensions, &.{either}, integer) },
    .{ "vector_l2_squared_distance", ofOne(.l2_squared, of_vector) },
    .{ "vector_mul", changed(.multiply, of_vector) },
    .{ "vector_negative_inner_product", ofOne(.negative_inner_product, of_vector) },
    .{ "vector_norm", fixed(norm, &.{of_vector}, real) },
    .{ "vector_spherical_distance", ofOne(.spherical, of_vector) },
    .{ "vector_sub", changed(.subtract, of_vector) },
};

// ── Functions ────────────────────────

fn ofOne(comptime measure: Measure, comptime target: Target) Function {
    return fixed(measured(measure), &.{ target, target }, real);
}

fn changed(comptime operation: Operation, comptime target: Target) Function {
    return fixed(combined(operation), &.{ target, target }, target);
}

fn measured(comptime measure: Measure) Run {
    return struct {
        fn run(_: *Database, _: Allocator, values: []const Value) EvalError!Value {
            const a, const b = .{ values[0].extended, values[1].extended };
            return .{ .real = switch (Kind.ofValue(a)) {
                inline else => |kind| try vector.distance(kind, measure, a, b),
            } };
        }
    }.run;
}

fn combined(comptime operation: Operation) Run {
    return struct {
        fn run(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
            return combine(arena, operation, values[0].extended, values[1].extended);
        }
    }.run;
}

fn combine(gpa: Allocator, operation: Operation, a: []const u8, b: []const u8) EvalError!Value {
    return .{ .extended = switch (Kind.ofValue(a)) {
        inline else => |kind| try vector.combined(kind, gpa, operation, a, b),
    } };
}

fn concat(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    return joined(arena, values[0].extended, values[1].extended);
}

fn joined(gpa: Allocator, a: []const u8, b: []const u8) EvalError!Value {
    return .{ .extended = switch (Kind.ofValue(a)) {
        inline else => |kind| try vector.joined(kind, gpa, a, b),
    } };
}

fn compare(_: *Database, _: Allocator, values: []const Value) EvalError!Value {
    return .{ .integer = switch (extended.order(values[0].extended, values[1].extended)) {
        .lt => -1,
        .eq => 0,
        .gt => 1,
    } };
}

fn dimensions(_: *Database, _: Allocator, values: []const Value) EvalError!Value {
    const value = values[0].extended;
    return .{ .integer = switch (Kind.ofValue(value)) {
        inline else => |kind| @intCast(vector.Of(kind).dimensionsOf(value)),
    } };
}

fn norm(_: *Database, _: Allocator, values: []const Value) EvalError!Value {
    const value = values[0].extended;
    return .{ .real = switch (Kind.ofValue(value)) {
        inline else => |kind| vector.norm(kind, value),
    } };
}

fn normalize(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const value = values[0].extended;
    return .{ .extended = switch (Kind.ofValue(value)) {
        inline else => |kind| try vector.normalized(kind, arena, value),
    } };
}

fn part(_: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    const value, const start, const count = .{
        values[0].extended,
        values[1].integer,
        values[2].integer,
    };
    return .{ .extended = switch (Kind.ofValue(value)) {
        inline else => |kind| try vector.part(kind, arena, value, start, count),
    } };
}

// ── Operators ────────────────────────

/// How a statement writes the distances, and their functions for a `vector` and a `halfvec`. The
/// parser makes a call of the first one, but `<->` has other meanings beside other types.
const signs = [_]struct { []const u8, []const u8, []const u8 }{
    .{ "<->", "l2_distance", "l2_distance" },
    .{ "<#>", "vector_negative_inner_product", "halfvec_negative_inner_product" },
    .{ "<=>", "cosine_distance", "cosine_distance" },
    .{ "<+>", "l1_distance", "l1_distance" },
};

/// The sign that a text begins with, if it has no other meaning.
pub fn signAt(text: []const u8) ?[]const u8 {
    return for (signs[1..]) |own| {
        if (std.mem.startsWith(u8, text, own[0])) break own[0];
    } else null;
}

/// The name that the parser gives the operator.
pub fn functionOf(sign: []const u8) []const u8 {
    return for (&signs) |*own| {
        if (std.mem.eql(u8, own[0], sign)) break own[1];
    } else unreachable; // SAFETY: the tokenizer has it from the list.
}

/// The sign of an operator that the parser has made a call of, or null.
pub fn signOfFunction(function: []const u8) ?[]const u8 {
    return for (signs[1..]) |own| {
        if (std.mem.eql(u8, own[1], function)) break own[0];
    } else null;
}

/// The function for the distance between two of a type.
pub fn distanceOf(sign: []const u8, kind: extended.Kind) []const u8 {
    return for (&signs) |*own| {
        if (std.mem.eql(u8, own[0], sign)) break if (kind == .vector) own[1] else own[2];
    } else unreachable; // SAFETY: the caller has it from the list.
}

/// The sign of an operator whose function `typing.zig` has found, or null. The function can be in
/// any schema.
pub fn signOfDistance(function: []const u8) ?[]const u8 {
    const bare = schema.ownName(function);
    return for (&signs) |*own| {
        if (std.mem.eql(u8, own[1], bare) or std.mem.eql(u8, own[2], bare)) break own[0];
    } else null;
}

/// Whether one of two values is a vector, and none is NULL.
pub fn isBeside(left: Value, right: Value) bool {
    if (left == .null_value or right == .null_value) return false;
    return left == .extended or right == .extended;
}

/// `left + right` and its like. Null if vectors have no such operator, or not beside this value. A
/// text is one of the statement. The caller owns the result.
pub fn apply(gpa: Allocator, op: ast.BinaryOp, left: Value, right: Value) EvalError!?Value {
    for ([_]Value{ left, right }) |side| if (side != .extended and side != .text) return null;
    const kind = extended.Kind.ofValues(&.{ left, right });
    const a = try cast.cast(gpa, left, kind.target(0), .assignment);
    defer a.free(gpa);
    const b = try cast.cast(gpa, right, kind.target(0), .assignment);
    defer b.free(gpa);
    const operation: Operation = switch (op) {
        .add => .add,
        .subtract => .subtract,
        .multiply => .multiply,
        .concat => return try joined(gpa, a.extended, b.extended),
        else => return null,
    };
    return try combine(gpa, operation, a.extended, b.extended);
}

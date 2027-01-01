//! The type POINT: a place in a plane, and the operators between two of them.
//!
//! A value is one byte for its type, see `extended.zig`, and the two numbers with eight bytes each.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const Writer = std.Io.Writer;
const assert = std.debug.assert;

const arithmetic = @import("arithmetic.zig");
const array_part = @import("array_part.zig");
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Target = cast.Target;
const Kind = @import("extended.zig").Kind;
const function_mod = @import("function.zig");
const Function = function_mod.Function;
const mac_address = @import("mac_address.zig");
const reason = @import("reason.zig");
const value_key = @import("value_key.zig");
const Value = @import("executor.zig").Value;

pub const Error = error{ OutOfMemory, InvalidValue, TypeError };
pub const OperatorError = arithmetic.Error;

/// As near as this, two numbers are the same for the operators.
const nearness = 1e-6;

const Point = struct {
    x: f64,
    y: f64,

    fn of(value: []const u8) Point {
        assert(isValid(value));
        return .{
            .x = @bitCast(std.mem.readInt(u64, value[1..9], .little)),
            .y = @bitCast(std.mem.readInt(u64, value[9..17], .little)),
        };
    }

    /// The caller owns the value.
    fn toValue(point: Point, gpa: Allocator) Allocator.Error![]u8 {
        const value = try gpa.alloc(u8, 1 + 2 * 8);
        value[0] = @backingInt(Kind.point);
        std.mem.writeInt(u64, value[1..9], @bitCast(point.x), .little);
        std.mem.writeInt(u64, value[9..17], @bitCast(point.y), .little);
        return value;
    }
};

/// Whether bytes of a file, whose first one is that of the type, are a value.
pub fn isValid(value: []const u8) bool {
    return value.len == 1 + 2 * 8;
}

// ── Texts ────────────

/// A text or a copy of a point. The caller owns it.
pub fn ofValue(gpa: Allocator, value: Value) Error![]u8 {
    return switch (value) {
        .text => |text| read(gpa, text),
        .extended => |bytes| if (isPoint(value)) gpa.dupe(u8, bytes) else error.TypeError,
        else => error.TypeError,
    };
}

/// `(1,2)`, or the same without parentheses. The caller owns the value.
fn read(gpa: Allocator, text: []const u8) Error![]u8 {
    const point = try parse(text) orelse {
        const message = "invalid input syntax for type point: \"{s}\"";
        return reason.give(error.InvalidValue, "22P02", message, .{text});
    };
    return point.toValue(gpa);
}

fn parse(text: []const u8) Error!?Point {
    const blanks = " \t\n\r\x0b\x0c";
    var rest = std.mem.trim(u8, text, blanks);
    if (std.mem.cutPrefix(u8, rest, "(")) |inner| {
        rest = std.mem.cutSuffix(u8, inner, ")") orelse return null;
    }
    const x, const y = std.mem.cutScalar(u8, rest, ',') orelse return null;
    return .{ .x = try number(x) orelse return null, .y = try number(y) orelse return null };
}

fn number(text: []const u8) Error!?f64 {
    return cast.toReal(.{ .text = text }) catch |err| switch (err) {
        error.ValueOutOfRange => {
            const message = "\"{s}\" is out of range for type double precision";
            const own = std.mem.trim(u8, text, " \t\n\r\x0b\x0c");
            return reason.give(error.InvalidValue, "22003", message, .{own});
        },
        else => null,
    };
}

pub fn write(out: *Writer, value: []const u8) Writer.Error!void {
    const point: Point = .of(value);
    try out.writeByte('(');
    try cast.writeReal(out, point.x);
    try out.writeByte(',');
    try cast.writeReal(out, point.y);
    try out.writeByte(')');
}

// ── Other forms ────────────

/// The caller owns it.
pub fn readBinary(gpa: Allocator, bytes: []const u8) Error![]u8 {
    if (bytes.len != 2 * 8) return mac_address.refuseBinary(bytes.len < 2 * 8);
    const point: Point = .{
        .x = @bitCast(std.mem.readInt(u64, bytes[0..8], .big)),
        .y = @bitCast(std.mem.readInt(u64, bytes[8..16], .big)),
    };
    return point.toValue(gpa);
}

pub fn writeBinary(out: *Writer, value: []const u8) Writer.Error!void {
    const point: Point = .of(value);
    try out.writeInt(u64, @bitCast(point.x), .big);
    try out.writeInt(u64, @bitCast(point.y), .big);
}

/// PostgreSQL has no order of points. Here they have one, so that DISTINCT and ORDER BY work: that
/// of the first number, and then of the second.
pub fn order(a: []const u8, b: []const u8) Order {
    const first, const second = .{ keyOf(a), keyOf(b) };
    return std.mem.order(u8, &first, &second);
}

fn keyOf(value: []const u8) [2 * 8]u8 {
    const point: Point = .of(value);
    var key: [2 * 8]u8 = undefined; // SAFETY: the two numbers fill it.
    for ([_]f64{ point.x, point.y }, 0..) |own, i| {
        const bits = value_key.orderedBits(own) ^ std.math.minInt(i64);
        std.mem.writeInt(i64, key[i * 8 ..][0..8], bits, .big);
    }
    return key;
}

/// Equal values have the same hash: 0 is equal to -0.
pub fn hash(hasher: anytype, value: []const u8) void {
    hasher.update(&keyOf(value));
}

/// Bytes with the order of the values.
pub fn appendKey(
    gpa: Allocator,
    key: *std.ArrayList(u8),
    value: []const u8,
) Allocator.Error!void {
    try key.appendSlice(gpa, &keyOf(value));
}

// ── Operators ────────────

fn isPoint(value: Value) bool {
    return value == .extended and Kind.ofValue(value.extended) == .point;
}

/// Whether it is the type of one point.
pub fn isOwn(target: Target) bool {
    return target.column_type == .extended and target.extendedKind() == .point;
}

/// Whether there is a CAST from one type to the other. True if none of them is POINT.
pub fn canCast(from: Target, to: Target) bool {
    if (!isOwn(from) and !isOwn(to)) return true;
    const other = if (isOwn(from)) to else from;
    return switch (other.column_type) {
        .untyped, .text, .citext => true,
        else => isOwn(other),
    };
}

/// Whether two sides of an operator are points, or one of them and a text of the statement.
pub fn areOwn(left: Target, right: Target) bool {
    if (!isOwn(left) and !isOwn(right)) return false;
    return (isOwn(left) or left.column_type == .untyped) and
        (isOwn(right) or right.column_type == .untyped);
}

/// What `a op b` gives. Null if there is no such operator between the two, or if none of them is a
/// point. There is no `=`, as in PostgreSQL: that is `~=`.
pub fn resultOf(op: ast.BinaryOp, left: Target, right: Target) ?Target {
    if (!areOwn(left, right)) return null;
    return switch (op) {
        .add, .subtract, .multiply, .divide => Kind.point.target(0),
        .not_equal, .left_shift, .right_shift => .{ .column_type = .boolean },
        else => null,
    };
}

/// `left op right` of two points. The caller owns the result. Null if there is no such operator.
pub fn apply(gpa: Allocator, op: ast.BinaryOp, left: Value, right: Value) OperatorError!?Value {
    if (!isPoint(left) or !isPoint(right)) return null;
    const a: Point, const b: Point = .{ .of(left.extended), .of(right.extended) };
    const result: Point = switch (op) {
        .add => .{ .x = try sum(a.x, b.x), .y = try sum(a.y, b.y) },
        .subtract => .{ .x = try sum(a.x, -b.x), .y = try sum(a.y, -b.y) },
        // Both turn and stretch the plane, as the product of two complex numbers does.
        .multiply => .{
            .x = try sum(try product(a.x, b.x), -try product(a.y, b.y)),
            .y = try sum(try product(a.x, b.y), try product(a.y, b.x)),
        },
        .divide => .{
            .x = try quotient(try sum(try product(a.x, b.x), try product(a.y, b.y)), b),
            .y = try quotient(try sum(try product(a.y, b.x), -try product(a.x, b.y)), b),
        },
        .not_equal => return .{ .boolean = !areSame(a, b) },
        .left_shift => return .{ .boolean = a.x + nearness < b.x },
        .right_shift => return .{ .boolean = a.x > b.x + nearness },
        else => return null,
    };
    return .{ .extended = try result.toValue(gpa) };
}

fn sum(a: f64, b: f64) OperatorError!f64 {
    return checked(a + b, std.math.isInf(a) or std.math.isInf(b));
}

fn product(a: f64, b: f64) OperatorError!f64 {
    const result = a * b;
    if (result == 0 and a != 0 and b != 0) return outOfRange("underflow");
    return checked(result, std.math.isInf(a) or std.math.isInf(b));
}

/// `a` divided by the square of the distance between the point and (0,0).
fn quotient(a: f64, by: Point) OperatorError!f64 {
    const divisor = try sum(try product(by.x, by.x), try product(by.y, by.y));
    if (divisor == 0) return error.DivisionByZero;
    const result = a / divisor;
    if (result == 0 and a != 0 and !std.math.isInf(divisor)) return outOfRange("underflow");
    return checked(result, std.math.isInf(a));
}

/// How far (x,y) is from (0,0), in the steps of PostgreSQL, so that the last digit is the same.
fn length(x: f64, y: f64) OperatorError!f64 {
    if (std.math.isInf(x) or std.math.isInf(y)) return std.math.inf(f64);
    if (std.math.isNan(x) or std.math.isNan(y)) return std.math.nan(f64);
    const long, const short = .{ @max(@abs(x), @abs(y)), @min(@abs(x), @abs(y)) };
    if (short == 0) return long;
    const ratio = short / long;
    return checked(long * @sqrt(1 + ratio * ratio), false);
}

fn checked(result: f64, may_be_infinite: bool) OperatorError!f64 {
    return if (std.math.isInf(result) and !may_be_infinite) outOfRange("overflow") else result;
}

fn outOfRange(comptime how: []const u8) OperatorError {
    const text = "value out of range: " ++ how;
    return reason.give(@as(OperatorError, error.ValueOutOfRange), "22003", text, .{});
}

fn areSame(a: Point, b: Point) bool {
    return isNear(a.x, b.x) and isNear(a.y, b.y);
}

fn isNear(a: f64, b: f64) bool {
    if (std.math.isNan(a) and std.math.isNan(b)) return true;
    return a == b or @abs(a - b) <= nearness;
}

pub fn refuseSlices() error{InvalidValue} {
    const text = "slices of fixed-length arrays not implemented";
    return reason.give(error.InvalidValue, "0A000", text, .{});
}

/// `p[0]` and `p[1]`, and NULL for other numbers.
pub fn part(value: []const u8, places: []const array_part.Place) Value {
    const point: Point = .of(value);
    if (places.len != 1) return .null_value;
    return switch (places[0].last.?) {
        0 => .{ .real = point.x },
        1 => .{ .real = point.y },
        else => .null_value,
    };
}

// ── Functions ────────────

pub const functions = [_]function_mod.Entry{
    .{ "point", .{
        .arguments = &.{ .number, .number },
        .required = 2,
        .call = struct {
            fn call(gpa: Allocator, values: []const Value) function_mod.Error!Value {
                const x, const y = .{ try cast.toReal(values[0]), try cast.toReal(values[1]) };
                const point: Point = .{ .x = x, .y = y };
                return .{ .extended = try point.toValue(gpa) };
            }
        }.call,
    } },
    .{ distance_function, ofTwo(struct {
        fn call(a: Point, b: Point) function_mod.Error!Value {
            return .{ .real = try length(try sum(a.x, -b.x), try sum(a.y, -b.y)) };
        }
    }.call) },
    .{ same_function, ofTwo(struct {
        fn call(a: Point, b: Point) function_mod.Error!Value {
            return .{ .boolean = areSame(a, b) };
        }
    }.call) },
};

/// That of `<->`.
pub const distance_function = "point_distance";
/// That of `~=`.
pub const same_function = "point_eq";

fn ofTwo(comptime function: fn (Point, Point) function_mod.Error!Value) Function {
    return .{
        .arguments = &.{ .point, .point },
        .required = 2,
        .call = struct {
            fn call(_: Allocator, values: []const Value) function_mod.Error!Value {
                if (!isPoint(values[0]) or !isPoint(values[1])) return error.TypeError;
                return function(.of(values[0].extended), .of(values[1].extended));
            }
        }.call,
    };
}

/// The type of the functions of this file. Null for others.
pub fn resultOfCall(lower: []const u8) ?Target {
    if (std.mem.eql(u8, lower, "point")) return Kind.point.target(0);
    if (std.mem.eql(u8, lower, distance_function)) return .{ .column_type = .real };
    return if (std.mem.eql(u8, lower, same_function)) .{ .column_type = .boolean } else null;
}

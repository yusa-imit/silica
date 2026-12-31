//! The operators and functions for BIT and BIT VARYING. `bits.zig` does the work.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const bits = @import("bits.zig");
const Bits = bits.Bits;
const cast = @import("cast.zig");
const Target = cast.Target;
const Kind = @import("extended.zig").Kind;
const function_mod = @import("function.zig");
const Argument = function_mod.Argument;
const Error = function_mod.Error;
const Function = function_mod.Function;
const Value = @import("executor.zig").Value;

pub const bit: Target = Kind.bit.target(0);
const varbit: Target = Kind.varbit.target(0);
const integer: Target = .{ .column_type = .integer, .modifier = .{ .precision = 4 } };

/// Whether it is a type for one value of bits.
pub fn isOwn(target: Target) bool {
    return target.column_type == .extended and target.hasBits();
}

fn isBits(value: Value) bool {
    return value == .extended and Kind.ofValue(value.extended).isBits();
}

/// Whether there is a CAST from one type to the other. True if none of them has bits.
pub fn canCast(from: Target, to: Target) bool {
    if (!isOwn(from) and !isOwn(to)) return true;
    // There is none between a BIT VARYING and a number, nor one for a SMALLINT.
    const own = if (isOwn(from)) from else to;
    const other = if (isOwn(from)) to else from;
    return switch (other.column_type) {
        .untyped, .text, .citext => true,
        .extended => isOwn(other),
        .integer => own.extendedKind() == .bit and
            (other.modifier.precision == 0 or other.modifier.precision == 4),
        else => false,
    };
}

// ── Operators ────────────────────────

/// What `a op b` gives, where a text of the statement is `untyped`. Null if there is no such
/// operator between the two, or if none of them has bits.
pub fn resultOf(op: ast.BinaryOp, left: Target, right: Target) ?Target {
    if (!isOwn(left) and !isOwn(right)) return null;
    const has_steps = op == .left_shift or op == .right_shift;
    if (has_steps) {
        const is_number = right.column_type == .integer or right.column_type == .untyped;
        return if (isOwn(left) and is_number) bit else null;
    }
    for ([_]Target{ left, right }) |side| {
        if (!isOwn(side) and side.column_type != .untyped) return null;
    }
    return switch (op) {
        .bitwise_and, .bitwise_or, .bitwise_xor => bit,
        .concat => varbit,
        .equal, .not_equal, .less_than, .greater_than => .{ .column_type = .boolean },
        .less_than_or_equal, .greater_than_or_equal => .{ .column_type = .boolean },
        else => null,
    };
}

/// `left op right` where one of them has bits, and a text is one of the statement that has no type.
/// The caller owns the result. Null for a comparison,
/// which all values have, and if there is no such operator.
pub fn apply(gpa: Allocator, op: ast.BinaryOp, left: Value, right: Value) Error!?Value {
    if (!isBits(left) and !isBits(right)) return null;
    const a = try asBits(gpa, left) orelse return null;
    defer gpa.free(a);
    if (op == .left_shift or op == .right_shift) {
        const steps = switch (right) {
            .integer => |number| number,
            .text => (try cast.cast(gpa, right, integer, .explicit)).integer,
            else => return null,
        };
        const distance = if (op == .left_shift) steps else 0 -| steps;
        return .{ .extended = try bits.shifted(gpa, a, distance) };
    }
    const operation: ?bits.Operation = switch (op) {
        .bitwise_and => .@"and",
        .bitwise_or => .@"or",
        .bitwise_xor => .xor,
        .concat => null,
        else => return null,
    };
    const b = try asBits(gpa, right) orelse return null;
    defer gpa.free(b);
    return .{ .extended = if (operation) |own|
        try bits.combined(gpa, own, a, b)
    else
        try bits.joined(gpa, a, b) };
}

/// A text of the statement becomes bits beside others. The caller owns them.
fn asBits(gpa: Allocator, value: Value) Error!?[]u8 {
    return switch (value) {
        .text => |text| try bits.read(gpa, .varbit, text),
        .extended => |bytes| if (isBits(value)) try gpa.dupe(u8, bytes) else null,
        else => null,
    };
}

/// `~value`, or null if it has no bits. The caller owns the result.
pub fn inverted(gpa: Allocator, value: Value) Allocator.Error!?Value {
    if (!isBits(value)) return null;
    return .{ .extended = try bits.inverted(gpa, value.extended) };
}

/// What `bit_and` and its like have after one more value.
pub fn folded(
    gpa: Allocator,
    operation: bits.Operation,
    before: []const u8,
    value: []const u8,
) Error![]u8 {
    if (!Kind.ofValue(value).isBits()) return error.TypeError;
    return bits.combined(gpa, operation, before, value);
}

// ── Functions ────────────────────────

/// The forms of functions that others have too.
pub const count = form(&.{.bits}, 1, countOnes);
pub const get = form(&.{ .bits, .integer }, 2, getBit);
pub const length = form(&.{.bits}, 1, lengthOf);
pub const octets = form(&.{.bits}, 1, octetsOf);
pub const overlay = form(&.{ .bits, .bits, .integer, .integer }, 3, replace);
pub const position = form(&.{ .bits, .bits }, 2, positionOf);
pub const set = form(&.{ .bits, .integer, .integer }, 3, setBit);
pub const substring = form(&.{ .bits, .integer, .integer }, 2, partOf);

/// Whether the function gives bits if its first argument has some.
pub fn givesBits(lower: []const u8) bool {
    const names = [_][]const u8{
        "bit_and", "bit_or", "bit_xor", "overlay", "set_bit", "substring",
    };
    return for (names) |name| {
        if (std.mem.eql(u8, name, lower)) break true;
    } else false;
}

const Call = fn (Allocator, []const Value) Error!Value;

fn form(
    comptime arguments: []const Argument,
    comptime required: usize,
    comptime run: Call,
) Function {
    return .{
        .arguments = arguments,
        .required = required,
        .call = struct {
            /// A value of another type of `extended.zig` can come here too.
            fn call(gpa: Allocator, values: []const Value) Error!Value {
                for (values[0..@min(values.len, arguments.len)], 0..) |value, i| {
                    if (arguments[i] == .bits and !isBits(value)) return error.TypeError;
                }
                return run(gpa, values);
            }
        }.call,
    };
}

fn ofCount(number: usize) Value {
    return .{ .integer = @intCast(number) };
}

fn countOnes(_: Allocator, values: []const Value) Error!Value {
    return ofCount(Bits.of(values[0].extended).ones());
}

fn lengthOf(_: Allocator, values: []const Value) Error!Value {
    return ofCount(Bits.of(values[0].extended).count);
}

fn octetsOf(_: Allocator, values: []const Value) Error!Value {
    return ofCount(Bits.of(values[0].extended).bytes.len);
}

fn positionOf(_: Allocator, values: []const Value) Error!Value {
    return ofCount(bits.positionOf(values[0].extended, values[1].extended));
}

fn getBit(_: Allocator, values: []const Value) Error!Value {
    const own: Bits = .of(values[0].extended);
    return ofCount(own.at(try bits.checkPlace(own, values[1].integer)));
}

fn setBit(gpa: Allocator, values: []const Value) Error!Value {
    const place, const new = .{ values[1].integer, values[2].integer };
    return .{ .extended = try bits.withBit(gpa, values[0].extended, place, new) };
}

fn partOf(gpa: Allocator, values: []const Value) Error!Value {
    const wanted = if (values.len > 2) values[2].integer else null;
    return .{ .extended = try bits.part(gpa, values[0].extended, values[1].integer, wanted) };
}

fn replace(gpa: Allocator, values: []const Value) Error!Value {
    const whole, const new = .{ values[0].extended, values[1].extended };
    const wanted = if (values.len > 3) values[3].integer else null;
    return .{ .extended = try bits.replaced(gpa, whole, new, values[2].integer, wanted) };
}

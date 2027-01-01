//! The type `pg_lsn`, for a place in the log of a database, and its operators. Silica counts
//! commits there, where PostgreSQL counts bytes: `0/1A` is the 26th.
//!
//! A value is one byte for its type, see `extended.zig`, and the number, the highest byte first. So
//! the order of the bytes is that of the places.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const Writer = std.Io.Writer;
const assert = std.debug.assert;

const arithmetic = @import("arithmetic.zig");
const ast = @import("ast.zig");
const Target = @import("cast.zig").Target;
const Database = @import("engine.zig").Database;
const EvalError = @import("executor.zig").EvalError;
const Kind = @import("extended.zig").Kind;
const mac_address = @import("mac_address.zig");
const numeric = @import("numeric.zig");
const Numeric = numeric.Numeric;
const reason = @import("reason.zig");
const Value = @import("executor.zig").Value;

pub const Error = error{ OutOfMemory, InvalidValue, TypeError };
const OperatorError = arithmetic.Error;

const size = 9;

/// Whether bytes of a file, whose first one is that of the type, are a value.
pub fn isValid(value: []const u8) bool {
    return value.len == size;
}

pub fn numberOf(value: []const u8) u64 {
    assert(isValid(value));
    return std.mem.readInt(u64, value[1..size], .big);
}

/// The caller owns it.
pub fn ofNumber(gpa: Allocator, number: u64) Allocator.Error![]u8 {
    const value = try gpa.alloc(u8, size);
    value[0] = @backingInt(Kind.pg_lsn);
    std.mem.writeInt(u64, value[1..size], number, .big);
    return value;
}

// ── Texts ────────────────────────

/// A text or a copy of a place. The caller owns it.
pub fn ofValue(gpa: Allocator, value: Value) Error![]u8 {
    return switch (value) {
        .text => |text| ofNumber(gpa, try read(text)),
        .extended => |bytes| if (isPlace(value)) gpa.dupe(u8, bytes) else error.TypeError,
        else => error.TypeError,
    };
}

/// `16/B374D848`: the upper and the lower half.
fn read(text: []const u8) Error!u64 {
    const high, const low = std.mem.cutScalar(u8, text, '/') orelse return refuse(text);
    return @as(u64, try readHalf(high, text)) << 32 | try readHalf(low, text);
}

fn readHalf(digits: []const u8, text: []const u8) Error!u32 {
    if (digits.len == 0 or digits.len > 8) return refuse(text);
    for (digits) |digit| if (!std.ascii.isHex(digit)) return refuse(text);
    // SAFETY: eight digits fit, and there is nothing else.
    return std.fmt.parseInt(u32, digits, 16) catch unreachable;
}

fn refuse(text: []const u8) Error {
    const message = "invalid input syntax for type pg_lsn: \"{s}\"";
    return reason.give(error.InvalidValue, "22P02", message, .{text});
}

pub fn write(out: *Writer, value: []const u8) Writer.Error!void {
    try writeNumber(out, numberOf(value));
}

pub fn writeNumber(out: *Writer, number: u64) Writer.Error!void {
    try out.print("{X}/{X}", .{ number >> 32, number & std.math.maxInt(u32) });
}

// ── Other forms ────────────────────────

/// The caller owns it.
pub fn readBinary(gpa: Allocator, bytes: []const u8) Error![]u8 {
    if (bytes.len != 8) return mac_address.refuseBinary(bytes.len < 8);
    return ofNumber(gpa, std.mem.readInt(u64, bytes[0..8], .big));
}

pub fn writeBinary(out: *Writer, value: []const u8) Writer.Error!void {
    try out.writeInt(u64, numberOf(value), .big);
}

pub fn order(a: []const u8, b: []const u8) Order {
    return std.math.order(numberOf(a), numberOf(b));
}

/// The bytes of a value have its order.
pub fn appendKey(
    gpa: Allocator,
    key: *std.ArrayList(u8),
    value: []const u8,
) Allocator.Error!void {
    assert(isValid(value));
    try key.appendSlice(gpa, value[1..]);
}

// ── Operators ────────────────────────

fn isPlace(value: Value) bool {
    return value == .extended and Kind.ofValue(value.extended) == .pg_lsn;
}

/// Whether it is the type of one place.
pub fn isOwn(target: Target) bool {
    return target.column_type == .extended and target.extendedKind() == .pg_lsn;
}

fn isNumber(target: Target) bool {
    return switch (target.column_type) {
        .integer => target.objectType() == null,
        .numeric => true,
        else => false,
    };
}

/// Whether there is a CAST from one type to the other. True if none of them is `pg_lsn`.
pub fn canCast(from: Target, to: Target) bool {
    if (!isOwn(from) and !isOwn(to)) return true;
    const other = if (isOwn(from)) to else from;
    return switch (other.column_type) {
        .untyped, .text, .citext => true,
        else => isOwn(other),
    };
}

/// What `a op b` gives, where a text of the statement is `untyped`. Null if there is no such
/// operator between the two, or if none of them is a place.
pub fn resultOf(op: ast.BinaryOp, left: Target, right: Target) ?Target {
    if (!isOwn(left) and !isOwn(right)) return null;
    const place = Kind.pg_lsn.target(0);
    if (op == .add) return if (isNumber(left) or isNumber(right)) place else null;
    if (op == .subtract and isOwn(left) and isNumber(right)) return place;
    for ([_]Target{ left, right }) |side| {
        if (!isOwn(side) and side.column_type != .untyped) return null;
    }
    return switch (op) {
        .subtract => .{ .column_type = .numeric },
        .equal, .not_equal, .less_than, .greater_than => .{ .column_type = .boolean },
        .less_than_or_equal, .greater_than_or_equal => .{ .column_type = .boolean },
        else => null,
    };
}

/// `left op right` of two places, or of one and a number. The caller owns the result. Null for a
/// comparison, which all values have, and if there is no such operator.
pub fn apply(gpa: Allocator, op: ast.BinaryOp, left: Value, right: Value) OperatorError!?Value {
    if (op != .add and op != .subtract) return null;
    if (isPlace(left) and isPlace(right)) {
        return if (op == .subtract) between(left.extended, right.extended) else null;
    }
    const is_first = isPlace(left);
    if (!is_first and (op != .add or !isPlace(right))) return null;
    const number: Numeric = switch (if (is_first) right else left) {
        .integer => |integer| .ofInteger(integer),
        .numeric => |own| own,
        else => return null,
    };
    if (number.kind == .nan) {
        const words = if (op == .add) .{ "add", "to" } else .{ "subtract", "from" };
        return reason.give(error.InvalidValue, "0A000", "cannot {s} NaN {s} pg_lsn", words);
    }
    const place = numericOf((if (is_first) left else right).extended);
    const moved = if (op == .add)
        try numeric.add(gpa, place, number)
    else
        try numeric.subtract(gpa, place, number);
    defer moved.free(gpa);
    if (!moved.isFinite()) {
        return reason.give(error.InvalidValue, "0A000", "cannot convert infinity to pg_lsn", .{});
    }
    const result = numeric.toWhole(u64, moved, .nearest) orelse
        return reason.give(error.InvalidValue, "22023", "pg_lsn out of range", .{});
    return .{ .extended = try ofNumber(gpa, result) };
}

fn numericOf(value: []const u8) Numeric {
    return .of(numberOf(value), 0);
}

fn between(a: []const u8, b: []const u8) Value {
    return .{ .numeric = .of(@as(i128, numberOf(a)) - numberOf(b), 0) };
}

// ── Functions ────────────────────────

/// `pg_wal_lsn_diff(a, b)`
pub fn difference(_: *Database, _: Allocator, arguments: []const Value) EvalError!Value {
    return between(arguments[0].extended, arguments[1].extended);
}

/// The bytes of a file of the log in PostgreSQL.
const file_size = 16 * 1024 * 1024;

/// `pg_walfile_name(place)`. The files of Silica have other names, so this is only one that
/// programs expect.
pub fn fileName(_: *Database, arena: Allocator, arguments: []const Value) EvalError!Value {
    const file = (numberOf(arguments[0].extended) -% 1) / file_size;
    const per_half = (1 << 32) / file_size;
    const parts = .{ @as(u32, 1), file / per_half, file % per_half };
    return .{ .text = try std.fmt.allocPrint(arena, "{X:0>8}{X:0>8}{X:0>8}", parts) };
}

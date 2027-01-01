//! The types MACADDR and MACADDR8: the addresses of network cards, and their operators.
//!
//! A value is one byte for its type, see `extended.zig`, and the six or eight bytes of the address.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const Writer = std.Io.Writer;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Target = @import("cast.zig").Target;
const Kind = @import("extended.zig").Kind;
const function_mod = @import("function.zig");
const Function = function_mod.Function;
const reason = @import("reason.zig");
const Value = @import("executor.zig").Value;

pub const Error = error{ OutOfMemory, InvalidValue, TypeError };

fn sizeOf(kind: Kind) usize {
    return switch (kind) {
        .macaddr => 6,
        .macaddr8 => 8,
        else => unreachable, // SAFETY: the callers ask `isAddress` first.
    };
}

/// Whether bytes of a file, whose first one is that of a `Kind` of this file, are a value.
pub fn isValid(value: []const u8) bool {
    return value.len == 1 + sizeOf(@fromBackingInt(value[0]));
}

fn bytesOf(value: []const u8) []const u8 {
    assert(isValid(value));
    return value[1..];
}

/// The caller owns it.
fn ofBytes(gpa: Allocator, kind: Kind, bytes: []const u8) Allocator.Error![]u8 {
    assert(bytes.len == sizeOf(kind));
    return std.mem.concat(gpa, u8, &.{ &.{@backingInt(kind)}, bytes });
}

// ── Texts ────────────────────────

/// A text or another address as one of the type. The caller owns it.
pub fn ofValue(gpa: Allocator, value: Value, kind: Kind) Error![]u8 {
    if (value == .text) return read(gpa, kind, value.text);
    return if (isAddress(value)) converted(gpa, value.extended, kind) else error.TypeError;
}

/// The caller owns the value.
fn read(gpa: Allocator, kind: Kind, text: []const u8) Error![]u8 {
    const is_long = kind == .macaddr8;
    if (is_long) if (try readLong(text)) |bytes| return ofBytes(gpa, kind, &bytes);
    if (!is_long) if (try readShort(text)) |bytes| return ofBytes(gpa, kind, &bytes);
    const message = "invalid input syntax for type {s}: \"{s}\"";
    return reason.give(error.InvalidValue, "22P02", message, .{ kind.name(), text });
}

/// The ways to write a MACADDR, tried one after the other. An `x` is a number of any length, and
/// a `2` one of up to two digits.
const short_forms = [_][]const u8{
    "x:x:x:x:x:x", "x-x-x-x-x-x", "222:222", "222-222", "22.22.22", "22-22-22", "222222",
};

fn readShort(text: []const u8) Error!?[6]u8 {
    for (short_forms) |form| {
        const numbers = scanned(form, text) orelse continue;
        var bytes: [6]u8 = undefined;
        for (numbers, &bytes) |number, *byte| byte.* = std.math.cast(u8, number) orelse {
            const message = "invalid octet value in \"macaddr\" value: \"{s}\"";
            return reason.give(error.InvalidValue, "22003", message, .{text});
        };
        return bytes;
    }
    return null;
}

fn scanned(form: []const u8, text: []const u8) ?[6]u32 {
    var numbers: [6]u32 = undefined;
    var count: usize = 0;
    var rest = text;
    for (form) |sign| switch (sign) {
        'x', '2' => {
            rest = std.mem.trimStart(u8, rest, &std.ascii.whitespace);
            const limit = if (sign == '2') @min(2, rest.len) else rest.len;
            const length = for (rest[0..limit], 0..) |digit, i| {
                if (!std.ascii.isHex(digit)) break i;
            } else limit;
            // A number that is too large is too large for a byte too.
            const digits = std.mem.trimStart(u8, rest[0..length], "0");
            const number = std.fmt.parseInt(u32, digits, 16) catch std.math.maxInt(u32);
            numbers[count] = if (digits.len == 0) 0 else number;
            if (length == 0) return null;
            count += 1;
            rest = rest[length..];
        },
        else => {
            if (rest.len == 0 or rest[0] != sign) return null;
            rest = rest[1..];
        },
    };
    assert(count == numbers.len);
    const has_more = std.mem.trimStart(u8, rest, &std.ascii.whitespace).len > 0;
    return if (has_more) null else numbers;
}

/// Six or eight pairs of digits, with one sign between any of them.
fn readLong(text: []const u8) Error!?[8]u8 {
    const own = std.mem.trim(u8, text, &std.ascii.whitespace);
    var bytes: [8]u8 = undefined;
    var count: usize = 0;
    var spacer: ?u8 = null;
    var i: usize = 0;
    while (i < own.len) {
        if (count == bytes.len or i + 1 == own.len) return null;
        const high = std.fmt.charToDigit(own[i], 16) catch return null;
        const low = std.fmt.charToDigit(own[i + 1], 16) catch return null;
        bytes[count] = high << 4 | low;
        count += 1;
        i += 2;
        if (i == own.len or std.mem.findScalar(u8, ":-.", own[i]) == null) continue;
        if (spacer) |known| if (known != own[i]) return null;
        spacer = own[i];
        i += 1;
    }
    return switch (count) {
        6 => longOf(bytes[0..6]),
        8 => bytes,
        else => null,
    };
}

fn longOf(short: *const [6]u8) [8]u8 {
    return short[0..3].* ++ [_]u8{ 0xff, 0xfe } ++ short[3..6].*;
}

/// `08:00:2b:01:02:03`
pub fn write(out: *Writer, value: []const u8) Writer.Error!void {
    for (bytesOf(value), 0..) |byte, i| {
        if (i > 0) try out.writeByte(':');
        try out.print("{x:0>2}", .{byte});
    }
}

/// An address as one of the other type, or a copy. The caller owns it.
fn converted(gpa: Allocator, value: []const u8, kind: Kind) Error![]u8 {
    const bytes = bytesOf(value);
    if (bytes.len == sizeOf(kind)) return gpa.dupe(u8, value);
    if (kind == .macaddr8) return ofBytes(gpa, kind, &longOf(bytes[0..6]));
    if (bytes[3] != 0xff or bytes[4] != 0xfe) {
        const message = "macaddr8 data out of range to convert to macaddr";
        return reason.give(error.InvalidValue, "22003", message, .{});
    }
    return ofBytes(gpa, kind, &(bytes[0..3].* ++ bytes[5..8].*));
}

/// Of a value that a client has sent in the binary format, and that has another length.
pub fn refuseBinary(is_short: bool) error{InvalidValue} {
    if (is_short) {
        const text = "insufficient data left in message";
        return reason.give(error.InvalidValue, "08P01", text, .{});
    }
    return reason.give(error.InvalidValue, "22P03", "incorrect binary data format", .{});
}

/// The caller owns it.
pub fn readBinary(gpa: Allocator, kind: Kind, bytes: []const u8) Error![]u8 {
    if (bytes.len == sizeOf(kind)) return ofBytes(gpa, kind, bytes);
    if (kind == .macaddr8 and bytes.len == 6) return ofBytes(gpa, kind, &longOf(bytes[0..6]));
    return refuseBinary(bytes.len < sizeOf(kind));
}

pub fn writeBinary(out: *Writer, value: []const u8) Writer.Error!void {
    try out.writeAll(bytesOf(value));
}

/// Of two values of the same type. It is that of their bytes, so that these are a key too.
pub fn order(a: []const u8, b: []const u8) Order {
    return std.mem.order(u8, bytesOf(a), bytesOf(b));
}

pub fn appendKey(
    gpa: Allocator,
    key: *std.ArrayList(u8),
    value: []const u8,
) Allocator.Error!void {
    try key.appendSlice(gpa, bytesOf(value));
}

// ── Operators and functions ───────

fn isAddress(value: Value) bool {
    return value == .extended and Kind.ofValue(value.extended).isAddress();
}

/// Whether it is a type for one address.
pub fn isOwn(target: Target) bool {
    const kind = target.extendedKind() orelse return false;
    return target.column_type == .extended and kind.isAddress();
}

/// Whether there is a CAST from one type to the other. True if none of them is for addresses.
pub fn canCast(from: Target, to: Target) bool {
    if (!isOwn(from) and !isOwn(to)) return true;
    const other = if (isOwn(from)) to else from;
    return switch (other.column_type) {
        .untyped, .text, .citext => true,
        else => isOwn(other),
    };
}

/// What `a op b` gives, where a text of the statement is `untyped`. Null if there is no such
/// operator between the two, or if none of them is an address.
pub fn resultOf(op: ast.BinaryOp, left: Target, right: Target) ?Target {
    if (!isOwn(left) and !isOwn(right)) return null;
    const own = if (isOwn(left)) left else right;
    for ([_]Target{ left, right }) |side| {
        if (side.column_type == .untyped) continue;
        if (!isOwn(side) or side.extendedKind() != own.extendedKind()) return null;
    }
    return switch (op) {
        .bitwise_and, .bitwise_or => own.extendedKind().?.target(0),
        .equal, .not_equal, .less_than, .greater_than => .{ .column_type = .boolean },
        .less_than_or_equal, .greater_than_or_equal => .{ .column_type = .boolean },
        else => null,
    };
}

/// `left op right` of two addresses. The caller owns the result. Null for a comparison, which all
/// values have, and if there is no such operator.
pub fn apply(
    gpa: Allocator,
    op: ast.BinaryOp,
    left: Value,
    right: Value,
) Allocator.Error!?Value {
    if (!isAddress(left) or !isAddress(right)) return null;
    const is_and = op == .bitwise_and;
    if (!is_and and op != .bitwise_or) return null;
    const a, const b = .{ left.extended, right.extended };
    if (a[0] != b[0]) return null;
    const result = try gpa.dupe(u8, a);
    for (result[1..], b[1..]) |*to, from| {
        if (is_and) to.* &= from else to.* |= from;
    }
    return .{ .extended = result };
}

/// `~value`, or null if it is no address. The caller owns the result.
pub fn inverted(gpa: Allocator, value: Value) Allocator.Error!?Value {
    if (!isAddress(value)) return null;
    const result = try gpa.dupe(u8, value.extended);
    for (result[1..]) |*byte| byte.* = ~byte.*;
    return .{ .extended = result };
}

pub const functions = [_]function_mod.Entry{.{ "macaddr8_set7bit", set7bit }};

/// The form of `trunc` for an address: the three bytes of the maker of the card.
pub const trunc: Function = .{
    .arguments = &.{.address},
    .required = 1,
    .call = struct {
        fn call(gpa: Allocator, values: []const Value) function_mod.Error!Value {
            if (!isAddress(values[0])) return error.TypeError;
            const result = try gpa.dupe(u8, values[0].extended);
            @memset(result[4..], 0);
            return .{ .extended = result };
        }
    }.call,
};

/// Makes the address of a card one for IPv6.
const set7bit: Function = .{
    .arguments = &.{.address},
    .required = 1,
    .call = struct {
        fn call(gpa: Allocator, values: []const Value) function_mod.Error!Value {
            if (!isAddress(values[0])) return error.TypeError;
            const result = try converted(gpa, values[0].extended, .macaddr8);
            result[1] |= 0x02;
            return .{ .extended = result };
        }
    }.call,
};

/// The type of `name(value)` for the functions of this file. Null for others.
pub fn resultOfCall(lower: []const u8, arguments: []const Target) ?Target {
    if (arguments.len == 0) return null;
    if (std.mem.eql(u8, lower, "macaddr8_set7bit")) return Kind.macaddr8.target(0);
    if (!std.mem.eql(u8, lower, "trunc") or !isOwn(arguments[0])) return null;
    return arguments[0].extendedKind().?.target(0);
}

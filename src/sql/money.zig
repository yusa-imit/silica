//! The type MONEY: whole cents in 64 bits, and their operators. Silica writes them as PostgreSQL
//! does without a language: `-$1,234.50`.
//!
//! A value is one byte for its type, see `extended.zig`, and the cents, the highest byte first and
//! with the sign turned around. So the order of the bytes is that of the amounts.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const Writer = std.Io.Writer;
const assert = std.debug.assert;

const arithmetic = @import("arithmetic.zig");
const ast = @import("ast.zig");
const Target = @import("cast.zig").Target;
const Kind = @import("extended.zig").Kind;
const mac_address = @import("mac_address.zig");
const numeric = @import("numeric.zig");
const Numeric = numeric.Numeric;
const reason = @import("reason.zig");
const Value = @import("executor.zig").Value;

pub const Error = error{ OutOfMemory, InvalidValue, ValueOutOfRange, TypeError };
const OperatorError = Error || error{DivisionByZero};

const size = 9;
const sign_bit: u64 = 1 << 63;

/// Whether bytes of a file, whose first one is that of the type, are a value.
pub fn isValid(value: []const u8) bool {
    return value.len == size;
}

fn centsOf(value: []const u8) i64 {
    assert(isValid(value));
    return @bitCast(std.mem.readInt(u64, value[1..size], .big) ^ sign_bit);
}

/// The caller owns it.
fn ofCents(gpa: Allocator, cents: i64) Allocator.Error![]u8 {
    const value = try gpa.alloc(u8, size);
    value[0] = @backingInt(Kind.money);
    std.mem.writeInt(u64, value[1..size], @as(u64, @bitCast(cents)) ^ sign_bit, .big);
    return value;
}

// ── Texts ────────────────────────

const Scanner = struct {
    text: []const u8,
    at: usize = 0,

    fn take(self: *Scanner, sign: u8) bool {
        const is_it = self.at < self.text.len and self.text[self.at] == sign;
        if (is_it) self.at += 1;
        return is_it;
    }

    fn skipSpaces(self: *Scanner) void {
        while (self.at < self.text.len and std.ascii.isWhitespace(self.text[self.at])) self.at += 1;
    }

    /// The symbol of the currency can stand before the sign and behind it.
    fn skipSymbol(self: *Scanner) void {
        self.skipSpaces();
        _ = self.take('$');
        self.skipSpaces();
    }

    fn digit(self: *Scanner) ?i64 {
        if (self.at == self.text.len or !std.ascii.isDigit(self.text[self.at])) return null;
        self.at += 1;
        return self.text[self.at - 1] - '0';
    }
};

/// A text, a whole number, a NUMERIC or a copy of an amount. The caller owns it.
pub fn ofValue(gpa: Allocator, value: Value) Error![]u8 {
    return switch (value) {
        .text => |text| read(gpa, text),
        .integer, .numeric => ofNumber(gpa, value),
        .extended => |bytes| if (isMoney(value)) gpa.dupe(u8, bytes) else error.TypeError,
        else => error.TypeError,
    };
}

/// `$1,234.5`, `-5` or `(5)`. A third digit behind the point rounds the cents. The caller owns the
/// value.
fn read(gpa: Allocator, text: []const u8) Error![]u8 {
    return ofCents(gpa, try readCents(text));
}

fn readCents(text: []const u8) Error!i64 {
    var scanner: Scanner = .{ .text = text };
    scanner.skipSymbol();
    var is_negative = scanner.take('-') or scanner.take('(');
    if (!is_negative) _ = scanner.take('+');
    scanner.skipSymbol();

    // There is one more amount below zero than above it, so this goes downwards.
    var cents: i64 = 0;
    var places: ?u2 = null;
    while (true) {
        if (scanner.take(',')) continue;
        if (places == null and scanner.take('.')) {
            places = 0;
            continue;
        }
        const is_full = places != null and places.? == 2;
        const digit = scanner.digit() orelse break;
        if (is_full) {
            if (digit >= 5) cents = std.math.sub(i64, cents, 1) catch return beyond(text);
            break;
        }
        const moved = std.math.mul(i64, cents, 10) catch return beyond(text);
        cents = std.math.sub(i64, moved, digit) catch return beyond(text);
        if (places) |*count| count.* += 1;
    }
    for (places orelse 0..2) |_| {
        cents = std.math.mul(i64, cents, 10) catch return beyond(text);
    }

    while (scanner.digit() != null) {}
    while (scanner.at < text.len) {
        scanner.skipSpaces();
        if (scanner.take('-')) {
            is_negative = true;
        } else if (!scanner.take(')') and !scanner.take('+') and !scanner.take('$')) {
            if (scanner.at == text.len) break;
            const message = "invalid input syntax for type money: \"{s}\"";
            return reason.give(error.InvalidValue, "22P02", message, .{text});
        }
    }
    if (is_negative) return cents;
    return std.math.negate(cents) catch beyond(text);
}

fn beyond(text: []const u8) Error {
    const message = "value \"{s}\" is out of range for type money";
    return reason.give(error.ValueOutOfRange, "22003", message, .{text});
}

/// `-$1,234.50`
pub fn write(out: *Writer, value: []const u8) Writer.Error!void {
    const cents = centsOf(value);
    const amount = @abs(cents);
    var buffer: [20]u8 = undefined;
    // SAFETY: a u64 has at most 20 digits.
    const digits = std.fmt.bufPrint(&buffer, "{d}", .{amount / 100}) catch unreachable;
    try out.writeAll(if (cents < 0) "-$" else "$");
    for (digits, 0..) |digit, i| {
        if (i > 0 and (digits.len - i) % 3 == 0) try out.writeByte(',');
        try out.writeByte(digit);
    }
    try out.print(".{d:0>2}", .{amount % 100});
}

// ── Other types ────────────────────────

/// The value of a whole number or a NUMERIC. The caller owns it.
fn ofNumber(gpa: Allocator, number: Value) Error![]u8 {
    const exact: Numeric = switch (number) {
        .integer => |integer| .ofInteger(integer),
        .numeric => |own| own,
        else => return error.TypeError,
    };
    const whole = try numeric.multiply(gpa, exact, .ofInteger(100));
    defer whole.free(gpa);
    const cents = numeric.toWhole(i64, whole, .nearest) orelse {
        return reason.give(error.ValueOutOfRange, "22003", "bigint out of range", .{});
    };
    return ofCents(gpa, cents);
}

pub fn toNumeric(value: []const u8) Numeric {
    return .of(centsOf(value), 2);
}

/// The caller owns it.
pub fn readBinary(gpa: Allocator, bytes: []const u8) Error![]u8 {
    if (bytes.len != 8) return mac_address.refuseBinary(bytes.len < 8);
    return ofCents(gpa, std.mem.readInt(i64, bytes[0..8], .big));
}

pub fn writeBinary(out: *Writer, value: []const u8) Writer.Error!void {
    try out.writeInt(i64, centsOf(value), .big);
}

pub fn order(a: []const u8, b: []const u8) Order {
    return std.math.order(centsOf(a), centsOf(b));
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

fn isMoney(value: Value) bool {
    return value == .extended and Kind.ofValue(value.extended) == .money;
}

/// Whether it is the type of one amount.
pub fn isOwn(target: Target) bool {
    return target.column_type == .extended and target.extendedKind() == .money;
}

fn isNumber(target: Target) bool {
    return switch (target.column_type) {
        .integer => target.objectType() == null,
        .real, .numeric => true,
        else => false,
    };
}

/// Whether there is a CAST from one type to the other. True if none of them is MONEY.
pub fn canCast(from: Target, to: Target) bool {
    if (isOwn(to)) return switch (from.column_type) {
        .untyped, .text, .citext, .numeric => true,
        .integer => isNumber(from) and from.modifier.precision != 2,
        else => isOwn(from),
    };
    return !isOwn(from) or switch (to.column_type) {
        .untyped, .text, .citext, .numeric => true,
        else => false,
    };
}

/// What `a op b` gives, where a text of the statement is `untyped`. Null if there is no such
/// operator between the two, or if none of them is an amount.
pub fn resultOf(op: ast.BinaryOp, left: Target, right: Target) ?Target {
    if (!isOwn(left) and !isOwn(right)) return null;
    const money = Kind.money.target(0);
    const has_number = isNumber(left) or isNumber(right);
    for ([_]Target{ left, right }) |side| {
        if (!isOwn(side) and !isNumber(side) and side.column_type != .untyped) return null;
    }
    return switch (op) {
        .multiply => if (has_number) money else null,
        .divide => if (!isOwn(left))
            (if (has_number) null else .{ .column_type = .real })
        else if (has_number) money else .{ .column_type = .real },
        .add, .subtract => if (has_number) null else money,
        .equal, .not_equal, .less_than, .greater_than => truth(has_number),
        .less_than_or_equal, .greater_than_or_equal => truth(has_number),
        else => null,
    };
}

fn truth(has_number: bool) ?Target {
    return if (has_number) null else .{ .column_type = .boolean };
}

/// `left op right` of two amounts, or of one and a number. The caller owns the result. Null for a
/// comparison, which all values have, and if there is no such operator.
pub fn apply(gpa: Allocator, op: ast.BinaryOp, left: Value, right: Value) OperatorError!?Value {
    if (!isMoney(left) and !isMoney(right)) return null;
    if (isMoney(left) and isMoney(right)) {
        const a, const b = .{ centsOf(left.extended), centsOf(right.extended) };
        if (op == .divide) return .{ .real = try quotient(a, b) };
        const cents = switch (op) {
            .add => std.math.add(i64, a, b),
            .subtract => std.math.sub(i64, a, b),
            else => return null,
        } catch return tooMuch();
        return .{ .extended = try ofCents(gpa, cents) };
    }
    const is_first = isMoney(left);
    if (op != .multiply and (op != .divide or !is_first)) return null;
    const cents = centsOf(if (is_first) left.extended else right.extended);
    const number = if (is_first) right else left;
    if (number == .integer) {
        if (op == .divide and number.integer == 0) return error.DivisionByZero;
        const result = if (op == .divide)
            std.math.divTrunc(i64, cents, number.integer)
        else
            std.math.mul(i64, cents, number.integer);
        return .{ .extended = try ofCents(gpa, result catch return tooMuch()) };
    }
    const real = number.toReal() orelse return null;
    const amount: f64 = @floatFromInt(cents);
    if (op == .divide and real == 0) return error.DivisionByZero;
    const result = if (op == .divide) amount / real else amount * real;
    return .{ .extended = try ofCents(gpa, try wholeOf(result)) };
}

fn quotient(a: i64, b: i64) error{DivisionByZero}!f64 {
    if (b == 0) return error.DivisionByZero;
    return @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(b));
}

/// A half goes to the even number, as for all numbers with a floating point.
fn wholeOf(real: f64) Error!i64 {
    const limit: f64 = 1 << 63;
    const nearest = arithmetic.halfToEven(real);
    if (!(nearest >= -limit and nearest < limit)) return tooMuch();
    return @trunc(nearest);
}

/// The sum of two amounts, for `sum`. The caller owns it.
pub fn sumOf(gpa: Allocator, before: ?[]const u8, value: []const u8) Error![]u8 {
    if (Kind.ofValue(value) != .money) return error.TypeError;
    const start = if (before) |own| centsOf(own) else 0;
    const cents = std.math.add(i64, start, centsOf(value)) catch return tooMuch();
    return ofCents(gpa, cents);
}

fn tooMuch() Error {
    return reason.give(error.ValueOutOfRange, "22003", "money out of range", .{});
}

//! The functions and operators for INET and CIDR, as PostgreSQL has them.

const std = @import("std");
const Allocator = std.mem.Allocator;

const BinaryOp = @import("ast.zig").BinaryOp;
const cast = @import("cast.zig");
const ColumnType = cast.ColumnType;
const function_mod = @import("function.zig");
const Argument = function_mod.Argument;
const Entry = function_mod.Entry;
const Error = function_mod.Error;
const Function = function_mod.Function;
const network_mod = @import("network.zig");
const Network = network_mod.Network;
const Value = @import("executor.zig").Value;

pub const functions = [_]Entry{
    .{ "abbrev", .{ .arguments = &.{.network}, .required = 1, .call = abbreviated } },
    .{ "broadcast", fixed(&.{.network}, broadcast) },
    .{ "family", fixed(&.{.network}, family) },
    .{ "host", .{ .arguments = &.{.network}, .required = 1, .call = host } },
    .{ "hostmask", fixed(&.{.network}, hostMask) },
    .{ "inet_merge", fixed(&.{ .network, .network }, merged) },
    .{ "inet_same_family", fixed(&.{ .network, .network }, haveSameFamily) },
    .{ "inetand", fixed(&.{ .network, .network }, bitsOfBoth) },
    .{ "inetmi", fixed(&.{ .network, .network }, distance) },
    .{ "inetmi_int8", fixed(&.{ .network, .integer }, addressBefore) },
    .{ "inetnot", fixed(&.{.network}, otherBits) },
    .{ "inetor", fixed(&.{ .network, .network }, bitsOfAny) },
    .{ "int8pl_inet", fixed(&.{ .integer, .network }, numberAndAddress) },
    .{ "inetpl", fixed(&.{ .network, .integer }, addressAfter) },
    .{ "masklen", fixed(&.{.network}, maskLength) },
    .{ "netmask", fixed(&.{.network}, netMask) },
    .{ "network", fixed(&.{.network}, networkOf) },
    .{ "network_overlap", both },
    .{ "network_sub", fixed(&.{ .network, .network }, isInside) },
    .{ "network_subeq", fixed(&.{ .network, .network }, isInsideOrEqual) },
    .{ "network_sup", fixed(&.{ .network, .network }, isAround) },
    .{ "network_supeq", fixed(&.{ .network, .network }, isAroundOrEqual) },
    .{ "set_masklen", fixed(&.{ .network, .integer }, withMaskLength) },
};

/// `a && b`, which stands between arrays too.
pub const both = fixed(&.{ .network, .network }, overlap);

fn fixed(
    comptime arguments: []const Argument,
    comptime function: fn ([]const Value) Error!Value,
) Function {
    const Wrapper = struct {
        fn call(_: Allocator, values: []const Value) Error!Value {
            return function(values);
        }
    };
    return .{ .arguments = arguments, .required = arguments.len, .call = Wrapper.call };
}

/// An operator with a network at one side, or at both.
pub const Operator = struct {
    call: *const fn ([]const Value) Error!Value,
    result: ColumnType,
    /// The types of the two sides.
    left: ColumnType = .inet,
    right: ColumnType = .inet,

    /// `sign` is what a statement writes. Null if there is no such operator between the types. A
    /// text of the statement is `untyped`.
    pub fn find(sign: []const u8, left: ColumnType, right: ColumnType) ?Operator {
        if (!isNetwork(left) and !isNetwork(right)) return null;
        for (operators) |entry| {
            const own, const operator = entry;
            if (!std.mem.eql(u8, own, sign)) continue;
            if (fits(left, operator.left) and fits(right, operator.right)) return operator;
        }
        return null;
    }

    fn fits(own: ColumnType, wanted: ColumnType) bool {
        return own == .untyped or own == wanted or (own == .cidr and wanted == .inet);
    }

    /// The first one that fits a text of the statement comes before the others.
    const operators = [_]struct { []const u8, Operator }{
        .{ "&", .{ .call = bitsOfBoth, .result = .inet } },
        .{ "|", .{ .call = bitsOfAny, .result = .inet } },
        .{ "&&", .{ .call = overlap, .result = .boolean } },
        .{ "<<", .{ .call = isInside, .result = .boolean } },
        .{ "<<=", .{ .call = isInsideOrEqual, .result = .boolean } },
        .{ ">>", .{ .call = isAround, .result = .boolean } },
        .{ ">>=", .{ .call = isAroundOrEqual, .result = .boolean } },
        .{ "-", .{ .call = distance, .result = .integer } },
        .{ "-", .{ .call = addressBefore, .result = .inet, .right = .integer } },
        .{ "+", .{ .call = addressAfter, .result = .inet, .right = .integer } },
        .{ "+", .{ .call = numberAndAddress, .result = .inet, .left = .integer } },
    };
};

/// The value of an operator with a network at one side at least. None of the two is NULL. A text is
/// one of the statement.
pub fn apply(gpa: Allocator, sign: []const u8, left: Value, right: Value) Error!Value {
    const operator = Operator.find(sign, openType(left), openType(right)) orelse
        return error.TypeError;
    const a = try cast.cast(gpa, left, .{ .column_type = operator.left }, .assignment);
    defer a.free(gpa);
    const b = try cast.cast(gpa, right, .{ .column_type = operator.right }, .assignment);
    defer b.free(gpa);
    return operator.call(&.{ a, b });
}

/// Whether one of two values is a network, and none is NULL.
pub fn isBeside(left: Value, right: Value) bool {
    if (left == .null_value or right == .null_value) return false;
    return isNetwork(cast.typeOf(left)) or isNetwork(cast.typeOf(right));
}

fn openType(value: Value) ColumnType {
    return if (value == .text) .untyped else cast.typeOf(value);
}

/// What a statement writes for an operator, if it can have a network beside it.
pub fn signOf(op: BinaryOp) ?[]const u8 {
    return switch (op) {
        .add => "+",
        .subtract => "-",
        .bitwise_and => "&",
        .bitwise_or => "|",
        .left_shift => "<<",
        .right_shift => ">>",
        else => null,
    };
}

/// The function that the parser makes of `<<=` or `>>=`.
pub fn nameOf(sign: []const u8) []const u8 {
    return if (std.mem.eql(u8, sign, "<<=")) "network_subeq" else "network_supeq";
}

/// What a statement writes for an operator that the parser makes a function of.
pub fn signOfFunction(name: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, name, "arrayoverlap")) return "&&";
    if (std.mem.eql(u8, name, "network_subeq")) return "<<=";
    return if (std.mem.eql(u8, name, "network_supeq")) ">>=" else null;
}

pub fn isNetwork(column_type: ColumnType) bool {
    return column_type == .inet or column_type == .cidr;
}

fn networkAt(arguments: []const Value, index: usize) Network {
    return switch (arguments[index]) {
        .inet, .cidr => |network| network,
        else => unreachable, // SAFETY: `Argument.network` takes nothing else.
    };
}

fn printed(gpa: Allocator, comptime write: anytype, network: Network) Error!Value {
    var text: std.Io.Writer.Allocating = .init(gpa);
    errdefer text.deinit();
    write(&network, &text.writer) catch return error.OutOfMemory;
    return .{ .text = try text.toOwnedSlice() };
}

/// `10.1/16` for a CIDR: without the zeros behind the network.
fn abbreviated(gpa: Allocator, arguments: []const Value) Error!Value {
    const network = networkAt(arguments, 0);
    if (arguments[0] == .inet) return printed(gpa, Network.writeInet, network);
    return printed(gpa, Network.writeShort, network);
}

fn host(gpa: Allocator, arguments: []const Value) Error!Value {
    return printed(gpa, Network.writeAddress, networkAt(arguments, 0));
}

fn family(arguments: []const Value) Error!Value {
    return .{ .integer = if (networkAt(arguments, 0).is_v6) 6 else 4 };
}

fn maskLength(arguments: []const Value) Error!Value {
    return .{ .integer = networkAt(arguments, 0).prefix };
}

/// The last address of the network.
fn broadcast(arguments: []const Value) Error!Value {
    var network = networkAt(arguments, 0);
    const mask = network.maskBytes();
    for (network.address[0..network.bytes().len], mask[0..network.bytes().len]) |*byte, own| {
        byte.* |= ~own;
    }
    return .{ .inet = network };
}

fn netMask(arguments: []const Value) Error!Value {
    const network = networkAt(arguments, 0);
    const mask = network.maskBytes();
    return .{ .inet = .{
        .address = mask,
        .is_v6 = network.is_v6,
        .prefix = network.width(),
    } };
}

fn hostMask(arguments: []const Value) Error!Value {
    var mask = (try netMask(arguments)).inet;
    invert(&mask);
    return .{ .inet = mask };
}

fn invert(network: *Network) void {
    for (network.address[0..network.bytes().len]) |*byte| byte.* = ~byte.*;
}

fn networkOf(arguments: []const Value) Error!Value {
    return .{ .cidr = networkAt(arguments, 0).masked() };
}

/// -1 is for all bits.
fn withMaskLength(arguments: []const Value) Error!Value {
    var network = networkAt(arguments, 0);
    const length = arguments[1].integer;
    if (length < -1 or length > network.width()) return error.InvalidArgument;
    network.prefix = if (length == -1) network.width() else @intCast(length);
    return if (arguments[0] == .cidr) .{ .cidr = network.masked() } else .{ .inet = network };
}

fn haveSameFamily(arguments: []const Value) Error!Value {
    return .{ .boolean = networkAt(arguments, 0).is_v6 == networkAt(arguments, 1).is_v6 };
}

fn merged(arguments: []const Value) Error!Value {
    const a, const b = try ofOneFamily(arguments);
    return .{ .cidr = a.merged(b) };
}

fn ofOneFamily(arguments: []const Value) Error![2]Network {
    const a = networkAt(arguments, 0);
    const b = networkAt(arguments, 1);
    return if (a.is_v6 == b.is_v6) .{ a, b } else error.InvalidArgument;
}

// ── Operators ──

fn overlap(arguments: []const Value) Error!Value {
    const a = networkAt(arguments, 0);
    const b = networkAt(arguments, 1);
    return .{ .boolean = a.contains(b) or b.contains(a) };
}

fn isInside(arguments: []const Value) Error!Value {
    return isAround(&.{ arguments[1], arguments[0] });
}

fn isInsideOrEqual(arguments: []const Value) Error!Value {
    return isAroundOrEqual(&.{ arguments[1], arguments[0] });
}

fn isAround(arguments: []const Value) Error!Value {
    const outer = networkAt(arguments, 0);
    const inner = networkAt(arguments, 1);
    return .{ .boolean = outer.prefix < inner.prefix and outer.contains(inner) };
}

fn isAroundOrEqual(arguments: []const Value) Error!Value {
    return .{ .boolean = networkAt(arguments, 0).contains(networkAt(arguments, 1)) };
}

pub fn otherBits(arguments: []const Value) Error!Value {
    var network = networkAt(arguments, 0);
    invert(&network);
    return .{ .inet = network };
}

fn bitsOfBoth(arguments: []const Value) Error!Value {
    var a, const b = try ofOneFamily(arguments);
    for (&a.address, b.address) |*byte, other| byte.* &= other;
    a.prefix = @max(a.prefix, b.prefix);
    return .{ .inet = a };
}

fn bitsOfAny(arguments: []const Value) Error!Value {
    var a, const b = try ofOneFamily(arguments);
    for (&a.address, b.address) |*byte, other| byte.* |= other;
    a.prefix = @max(a.prefix, b.prefix);
    return .{ .inet = a };
}

fn addressAfter(arguments: []const Value) Error!Value {
    return moved(networkAt(arguments, 0), arguments[1].integer);
}

fn numberAndAddress(arguments: []const Value) Error!Value {
    return moved(networkAt(arguments, 1), arguments[0].integer);
}

fn addressBefore(arguments: []const Value) Error!Value {
    return moved(networkAt(arguments, 0), -@as(i65, arguments[1].integer));
}

fn moved(network: Network, by: i65) Error!Value {
    const number = std.math.cast(u128, @as(i130, network.toInt()) + by) orelse
        return error.ValueOutOfRange;
    return .{ .inet = network.withInt(number) orelse return error.ValueOutOfRange };
}

/// How many addresses are between two.
fn distance(arguments: []const Value) Error!Value {
    const a, const b = try ofOneFamily(arguments);
    const difference = @as(i130, a.toInt()) - b.toInt();
    return .{ .integer = std.math.cast(i64, difference) orelse return error.ValueOutOfRange };
}

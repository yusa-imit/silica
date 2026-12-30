//! `vector` and `halfvec`, the types of the extension `vector`: lists of numbers of 4 and of 2
//! bytes, such as the embeddings of texts and pictures. They are as in pgvector 0.8.
//!
//! A value is one byte for its type, see `extended.zig`, and the numbers behind it, each with its
//! lowest byte first. The bytes can be those of a page, so that they stand at any address.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const Writer = std.Io.Writer;
const assert = std.debug.assert;

const extended = @import("extended.zig");
const reason = @import("reason.zig");

pub const Error = error{ OutOfMemory, InvalidValue, ValueOutOfRange };

pub const dimensions_max = 16_000;

/// The two types, with the numbers that `extended.Kind` gives them.
pub const Kind = enum(u8) {
    vector = @backingInt(extended.Kind.vector),
    halfvec = @backingInt(extended.Kind.halfvec),

    pub fn ofValue(value: []const u8) Kind {
        // SAFETY: the caller has a vector.
        return std.enums.fromInt(Kind, value[0]) orelse unreachable;
    }
};

/// How two vectors are compared.
pub const Measure = enum {
    /// `<->`, the length of the straight line between them.
    l2,
    /// The same squared, which has the same order.
    l2_squared,
    inner_product,
    /// `<#>`, the inner product with the other sign: the nearest vector has the least.
    negative_inner_product,
    /// `<=>`, 1 without the cosine of the angle between them.
    cosine,
    /// `<+>`, the sum of the distances in each dimension.
    l1,
    /// The angle between two vectors of the length 1, as a part of half a turn.
    spherical,
};

pub const Operation = enum { add, subtract, multiply };

/// How the numbers of a type lie in its values.
pub fn Of(comptime kind: Kind) type {
    return struct {
        pub const Element = switch (kind) {
            .vector => f32,
            .halfvec => f16,
        };
        pub const size = @sizeOf(Element);
        pub const Bits = @Int(.unsigned, 8 * size);

        pub fn dimensionsOf(value: []const u8) usize {
            assert(value[0] == @backingInt(kind));
            assert((value.len - 1) % size == 0);
            return (value.len - 1) / size;
        }

        pub fn at(value: []const u8, place: usize) Element {
            return @bitCast(std.mem.readInt(Bits, value[1 + place * size ..][0..size], .little));
        }

        pub fn set(value: []u8, place: usize, element: Element) void {
            const to = value[1 + place * size ..][0..size];
            std.mem.writeInt(Bits, to, @bitCast(element), .little);
        }
    };
}

/// As many numbers as are computed at a time. A compiler makes several steps of it where a register
/// has less room, which can run side by side.
const lanes = 16;
const Lanes = @Vector(lanes, f32);

fn create(comptime kind: Kind, gpa: Allocator, dimensions: usize) Error![]u8 {
    const Own = Of(kind);
    if (dimensions == 0) return refuseEmpty(kind);
    if (dimensions > dimensions_max) return refuseLong(kind);
    const value = try gpa.alloc(u8, 1 + dimensions * Own.size);
    value[0] = @backingInt(kind);
    return value;
}

pub fn refuseEmpty(comptime kind: Kind) Error {
    const text = "{t} must have at least 1 dimension";
    return reason.give(Error.InvalidValue, "22000", text, .{kind});
}

fn refuseLong(comptime kind: Kind) Error {
    const text = "{t} cannot have more than {d} dimensions";
    return reason.give(Error.ValueOutOfRange, "54000", text, .{ kind, dimensions_max });
}

/// 0 stands for any number of dimensions.
pub fn expectDimensions(wanted: usize, found: usize) Error!void {
    if (wanted == 0 or wanted == found) return;
    const text = "expected {d} dimensions, not {d}";
    return reason.give(Error.InvalidValue, "22000", text, .{ wanted, found });
}

fn expectSame(comptime kind: Kind, a: []const u8, b: []const u8) Error!usize {
    const Own = Of(kind);
    const count = Own.dimensionsOf(a);
    const other = Own.dimensionsOf(b);
    if (count == other) return count;
    const text = "different {t} dimensions {d} and {d}";
    return reason.give(Error.InvalidValue, "22000", text, .{ kind, count, other });
}

fn checked(comptime kind: Kind, element: Of(kind).Element) Error!Of(kind).Element {
    if (std.math.isNan(element)) {
        const text = "NaN not allowed in {t}";
        return reason.give(Error.InvalidValue, "22000", text, .{kind});
    }
    if (std.math.isInf(element)) {
        const text = "infinite value not allowed in {t}";
        return reason.give(Error.InvalidValue, "22000", text, .{kind});
    }
    return element;
}

/// A number that is too large for a `halfvec` is an error of its own. That of a `vector`
/// becomes infinite, which it cannot have either.
pub fn elementOf(comptime kind: Kind, number: f64) Error!Of(kind).Element {
    const Own = Of(kind);
    const short: f32 = @floatCast(number);
    const element: Own.Element = @floatCast(short);
    if (Own.Element == f16 and std.math.isInf(element) and !std.math.isInf(short)) {
        var buffer: [extended.number_length_max]u8 = undefined;
        const shown = extended.shortText(&buffer, short);
        const text = "\"{s}\" is out of range for type {t}";
        return reason.give(Error.ValueOutOfRange, "22003", text, .{ shown, kind });
    }
    return checked(kind, element);
}

/// The caller owns it. `wanted` is how many dimensions the type has, or 0.
pub fn ofNumbers(
    comptime kind: Kind,
    gpa: Allocator,
    numbers: []const f64,
    wanted: usize,
) Error![]u8 {
    const Own = Of(kind);
    const value = try create(kind, gpa, numbers.len);
    errdefer gpa.free(value);
    try expectDimensions(wanted, numbers.len);
    for (numbers, 0..) |number, i| Own.set(value, i, try elementOf(kind, number));
    return value;
}

/// `[1, 2.5, 3]`
pub fn read(comptime kind: Kind, gpa: Allocator, text: []const u8, wanted: usize) Error![]u8 {
    const Own = Of(kind);
    var reader: Reader = .{ .kind = kind, .text = text };
    reader.skipBlanks();
    if (!reader.take('[')) {
        const err = reader.refuse();
        reason.explain("Vector contents must start with \"[\".", .{});
        return err;
    }
    reader.skipBlanks();
    if (reader.take(']')) return refuseEmpty(kind);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(gpa);
    try bytes.append(gpa, @backingInt(kind));
    while (true) {
        if (Own.dimensionsOf(bytes.items) == dimensions_max) return refuseLong(kind);
        const element = try checked(kind, try shortOf(kind, &reader, reader.word()));
        const place = Own.dimensionsOf(bytes.items);
        try bytes.appendNTimes(gpa, 0, Own.size);
        Own.set(bytes.items, place, element);
        if (reader.take(',')) continue;
        if (reader.take(']')) break;
        return reader.refuse();
    }
    reader.skipBlanks();
    if (reader.at < text.len) {
        const err = reader.refuse();
        reason.explain("Junk after closing right brace.", .{});
        return err;
    }
    try expectDimensions(wanted, Own.dimensionsOf(bytes.items));
    return bytes.toOwnedSlice(gpa);
}

/// The number that a word of the text means.
fn shortOf(comptime kind: Kind, reader: *const Reader, word: []const u8) Error!Of(kind).Element {
    if (std.mem.findScalar(u8, word, '_') != null) return reader.refuse();
    const number = std.fmt.parseFloat(f32, word) catch return reader.refuse();
    const own: Of(kind).Element = @floatCast(number);
    const is_name = std.mem.findAny(u8, word, "0123456789") == null;
    if (std.math.isInf(own) and !is_name) {
        const text = "\"{s}\" is out of range for type {t}";
        return reason.give(Error.ValueOutOfRange, "22003", text, .{ word, kind });
    }
    return own;
}

const Reader = struct {
    kind: Kind,
    text: []const u8,
    at: usize = 0,

    fn skipBlanks(self: *Reader) void {
        const rest = self.text[self.at..];
        self.at += rest.len - std.mem.trimStart(u8, rest, " \t\n\r\x0b\x0c").len;
    }

    fn take(self: *Reader, character: u8) bool {
        if (self.at == self.text.len or self.text[self.at] != character) return false;
        self.at += 1;
        return true;
    }

    /// Goes on behind a number and the blanks around it.
    fn word(self: *Reader) []const u8 {
        self.skipBlanks();
        const rest = self.text[self.at..];
        const length = std.mem.findAny(u8, rest, ",] \t\n\r\x0b\x0c") orelse rest.len;
        self.at += length;
        self.skipBlanks();
        return rest[0..length];
    }

    fn refuse(self: *const Reader) Error {
        const text = "invalid input syntax for type {t}: \"{s}\"";
        return reason.give(Error.InvalidValue, "22P02", text, .{ self.kind, self.text });
    }
};

pub fn write(comptime kind: Kind, out: *Writer, value: []const u8) Writer.Error!void {
    const Own = Of(kind);
    var buffer: [extended.number_length_max]u8 = undefined;
    try out.writeByte('[');
    for (0..Own.dimensionsOf(value)) |i| {
        if (i > 0) try out.writeByte(',');
        try out.writeAll(extended.shortText(&buffer, Own.at(value, i)));
    }
    try out.writeByte(']');
}

/// The numbers from the first on, and then how many there are.
pub fn order(comptime kind: Kind, a: []const u8, b: []const u8) Order {
    const Own = Of(kind);
    const count, const other = .{ Own.dimensionsOf(a), Own.dimensionsOf(b) };
    for (0..@min(count, other)) |i| {
        const own = std.math.order(Own.at(a, i), Own.at(b, i));
        if (own != .eq) return own;
    }
    return std.math.order(count, other);
}

pub fn hash(comptime kind: Kind, hasher: anytype, value: []const u8) void {
    const Own = Of(kind);
    for (0..Own.dimensionsOf(value)) |i| hasher.update(&sortable(kind, Own.at(value, i)));
}

pub fn appendKey(
    comptime kind: Kind,
    gpa: Allocator,
    key: *std.ArrayList(u8),
    value: []const u8,
) Allocator.Error!void {
    const Own = Of(kind);
    try key.ensureUnusedCapacity(gpa, Own.dimensionsOf(value) * (1 + Own.size) + 1);
    for (0..Own.dimensionsOf(value)) |i| {
        key.appendAssumeCapacity(1);
        key.appendSliceAssumeCapacity(&sortable(kind, Own.at(value, i)));
    }
    key.appendAssumeCapacity(0);
}

/// -0 is equal to 0.
fn sortable(comptime kind: Kind, element: Of(kind).Element) [Of(kind).size]u8 {
    const Own = Of(kind);
    const bits: Own.Bits = @bitCast(if (element == 0) 0 else element);
    const sign: Own.Bits = 1 << (8 * Own.size - 1);
    var bytes: [Own.size]u8 = undefined;
    std.mem.writeInt(Own.Bits, &bytes, if (bits & sign == 0) bits | sign else ~bits, .big);
    return bytes;
}

// ── Distances ──────────────────

fn lanesAt(comptime kind: Kind, value: []const u8, place: usize) Lanes {
    const Own = Of(kind);
    const Bits = @Vector(lanes, Own.Bits);
    // A `@bitCast` of the bytes would put them together one by one.
    const bytes = value[1 + place * Own.size ..][0 .. lanes * Own.size];
    var bits: Bits = @as(*align(1) const Bits, @ptrCast(bytes)).*;
    if (comptime @import("builtin").cpu.arch.endian() == .big) bits = @byteSwap(bits);
    if (Own.Element == f32) return @bitCast(bits);
    // Most processors get a call of a function for each number otherwise. None of them is infinite,
    // so that a shift and a product give all numbers.
    const Wide = @Vector(lanes, u32);
    const Shift = @Vector(lanes, u5);
    const wide: Wide = bits;
    const magnitude = (wide & @as(Wide, @splat(0x7fff))) << @as(Shift, @splat(13));
    const scaled = @as(Lanes, @bitCast(magnitude)) * @as(Lanes, @splat(0x1p112));
    const sign = (wide & @as(Wide, @splat(0x8000))) << @as(Shift, @splat(16));
    return @bitCast(@as(Wide, @bitCast(scaled)) | sign);
}

/// The sums of what `Term` makes of the numbers in each place.
fn sum(comptime kind: Kind, comptime Term: type, a: []const u8, b: []const u8) [Term.count]f32 {
    const Own = Of(kind);
    const count = Term.count;
    const dimensions = Own.dimensionsOf(a);
    var sums: [count]Lanes = @splat(@splat(0));
    var i: usize = 0;
    while (i + lanes <= dimensions) : (i += lanes) {
        const terms = Term.of(Lanes, lanesAt(kind, a, i), lanesAt(kind, b, i));
        for (&sums, terms) |*own, more| own.* += more;
    }
    var result: [count]f32 = undefined;
    for (&result, sums) |*to, own| to.* = @reduce(.Add, own);
    while (i < dimensions) : (i += 1) {
        const terms = Term.of(f32, Own.at(a, i), Own.at(b, i));
        for (&result, terms) |*own, more| own.* += more;
    }
    return result;
}

const Square = struct {
    const count = 1;

    fn of(comptime T: type, x: T, y: T) [count]T {
        return .{(x - y) * (x - y)};
    }
};

const Difference = struct {
    const count = 1;

    fn of(comptime T: type, x: T, y: T) [count]T {
        return .{@abs(x - y)};
    }
};

const Product = struct {
    const count = 1;

    fn of(comptime T: type, x: T, y: T) [count]T {
        return .{x * y};
    }
};

/// Of both, and of each one with itself.
const Products = struct {
    const count = 3;

    fn of(comptime T: type, x: T, y: T) [count]T {
        return .{ x * y, x * x, y * y };
    }
};

pub fn distance(comptime kind: Kind, measure: Measure, a: []const u8, b: []const u8) Error!f64 {
    _ = try expectSame(kind, a, b);
    return switch (measure) {
        .l2 => @sqrt(@as(f64, sum(kind, Square, a, b)[0])),
        .l2_squared => sum(kind, Square, a, b)[0],
        .l1 => sum(kind, Difference, a, b)[0],
        .inner_product => sum(kind, Product, a, b)[0],
        .negative_inner_product => -@as(f64, sum(kind, Product, a, b)[0]),
        .cosine => cosine: {
            const both, const own, const other = sum(kind, Products, a, b);
            const length = @sqrt(@as(f64, own) * @as(f64, other));
            break :cosine 1 - withinOne(@as(f64, both) / length);
        },
        .spherical => std.math.acos(withinOne(sum(kind, Product, a, b)[0])) / std.math.pi,
    };
}

/// A NaN stays one.
fn withinOne(cosine: f64) f64 {
    return if (cosine > 1) 1 else if (cosine < -1) -1 else cosine;
}

pub fn norm(comptime kind: Kind, value: []const u8) f64 {
    const Own = Of(kind);
    var total: f64 = 0;
    for (0..Own.dimensionsOf(value)) |i| total += @as(f64, Own.at(value, i)) * Own.at(value, i);
    return @sqrt(total);
}

// ── Other vectors ──────────────

/// With the length 1. One of zeros stays as it is.
pub fn normalized(comptime kind: Kind, gpa: Allocator, value: []const u8) Error![]u8 {
    const Own = Of(kind);
    const length = norm(kind, value);
    const result = try gpa.dupe(u8, value);
    errdefer gpa.free(result);
    if (length > 0) for (0..Own.dimensionsOf(value)) |i| {
        const element: Own.Element = @floatCast(@as(f64, Own.at(value, i)) / length);
        Own.set(result, i, try withoutOverflow(kind, element));
    };
    return result;
}

fn withoutOverflow(comptime kind: Kind, element: Of(kind).Element) Error!Of(kind).Element {
    if (!std.math.isInf(element)) return element;
    return reason.give(Error.ValueOutOfRange, "22003", "value out of range: overflow", .{});
}

pub fn combined(
    comptime kind: Kind,
    gpa: Allocator,
    operation: Operation,
    a: []const u8,
    b: []const u8,
) Error![]u8 {
    const Own = Of(kind);
    const count = try expectSame(kind, a, b);
    const result = try gpa.dupe(u8, a);
    errdefer gpa.free(result);
    for (0..count) |i| {
        const x, const y = .{ Own.at(a, i), Own.at(b, i) };
        const element = try withoutOverflow(kind, switch (operation) {
            .add => x + y,
            .subtract => x - y,
            .multiply => x * y,
        });
        if (operation == .multiply and element == 0 and x != 0 and y != 0) {
            const text = "value out of range: underflow";
            return reason.give(Error.ValueOutOfRange, "22003", text, .{});
        }
        Own.set(result, i, element);
    }
    return result;
}

pub fn joined(comptime kind: Kind, gpa: Allocator, a: []const u8, b: []const u8) Error![]u8 {
    const Own = Of(kind);
    const result = try create(kind, gpa, Own.dimensionsOf(a) + Own.dimensionsOf(b));
    @memcpy(result[1..a.len], a[1..]);
    @memcpy(result[a.len..], b[1..]);
    return result;
}

/// `count` numbers from the place `start` on, which begins with 1. Those before the first
/// one and behind the last one do not come, as with `substring`.
pub fn part(
    comptime kind: Kind,
    gpa: Allocator,
    value: []const u8,
    start: i64,
    count: i64,
) Error![]u8 {
    const Own = Of(kind);
    const dimensions: i64 = @intCast(Own.dimensionsOf(value));
    const first = @max(start, 1);
    const end = if (count < 1) first else @min(start + count, dimensions + 1);
    if (first >= end) return refuseEmpty(kind);
    const result = try create(kind, gpa, @intCast(end - first));
    const from = 1 + @as(usize, @intCast(first - 1)) * Own.size;
    @memcpy(result[1..], value[from..][0 .. result.len - 1]);
    return result;
}

/// The numbers of the other type.
pub fn converted(
    comptime kind: Kind,
    gpa: Allocator,
    value: []const u8,
    comptime to: Kind,
) Error![]u8 {
    const Own = Of(kind);
    const Other = Of(to);
    const result = try create(to, gpa, Own.dimensionsOf(value));
    errdefer gpa.free(result);
    for (0..Own.dimensionsOf(value)) |i| {
        Other.set(result, i, try elementOf(to, Own.at(value, i)));
    }
    return result;
}

// ── The binary protocol ────────

/// How many dimensions there are and a zero, both with 2 bytes, and the numbers.
pub fn writeBinary(comptime kind: Kind, out: *Writer, value: []const u8) Writer.Error!void {
    const Own = Of(kind);
    const dimensions = Own.dimensionsOf(value);
    try out.writeInt(u16, @intCast(dimensions), .big);
    try out.writeInt(u16, 0, .big);
    for (0..dimensions) |i| try out.writeInt(Own.Bits, @bitCast(Own.at(value, i)), .big);
}

pub fn readBinary(
    comptime kind: Kind,
    gpa: Allocator,
    bytes: []const u8,
    wanted: usize,
) Error![]u8 {
    const Own = Of(kind);
    const damaged = "insufficient data left in message";
    if (bytes.len < 4) return reason.give(Error.InvalidValue, "08P01", damaged, .{});
    const dimensions = std.mem.readInt(u16, bytes[0..2], .big);
    const value = try create(kind, gpa, dimensions);
    errdefer gpa.free(value);
    try expectDimensions(wanted, dimensions);
    const unused = std.mem.readInt(i16, bytes[2..4], .big);
    if (unused != 0) {
        const text = "expected unused to be 0, not {d}";
        return reason.give(Error.InvalidValue, "22000", text, .{unused});
    }
    if (bytes.len != 4 + dimensions * Own.size) {
        return reason.give(Error.InvalidValue, "08P01", damaged, .{});
    }
    for (0..dimensions) |i| {
        const bits = std.mem.readInt(Own.Bits, bytes[4 + i * Own.size ..][0..Own.size], .big);
        Own.set(value, i, try checked(kind, @bitCast(bits)));
    }
    return value;
}

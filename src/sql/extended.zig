//! The types that extensions bring and that silica makes itself, such as `vector`, and BIT and BIT
//! VARYING. They have one tag in `Value`, in the catalog and in the records of rows, so that a new
//! one is made here and nowhere else.
//!
//! A value is a list of bytes. The first one is the `Kind`, and the rest is up to the type.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const Writer = std.Io.Writer;

const bits = @import("bits.zig");
const cast = @import("cast.zig");
const reason = @import("reason.zig");
const hstore = @import("hstore.zig");
const log_place = @import("log_place.zig");
const mac_address = @import("mac_address.zig");
const money = @import("money.zig");
const point = @import("point.zig");
const system_types = @import("system_types.zig");
const vector = @import("vector.zig");
const Value = @import("executor.zig").Value;

pub const Error = vector.Error || error{TypeError};

/// The numbers stand in files.
pub const Kind = enum(u8) {
    vector = 1,
    halfvec = 2,
    hstore = 3,
    bit = 4,
    varbit = 5,
    macaddr = 6,
    macaddr8 = 7,
    money = 8,
    point = 9,
    pg_lsn = 10,

    /// That of a modifier. Null if the record is damaged, or if a newer silica has written it.
    pub fn of(precision: u16) ?Kind {
        return std.enums.fromInt(Kind, precision);
    }

    pub fn ofValue(value: []const u8) Kind {
        return @fromBackingInt(value[0]); // SAFETY: `isValid` has looked at one of a file.
    }

    pub fn name(kind: Kind) []const u8 {
        return @tagName(kind);
    }

    pub fn ofName(text: []const u8) ?Kind {
        return std.meta.stringToEnum(Kind, text);
    }

    /// Whether it is a list of numbers.
    pub fn isVector(kind: Kind) bool {
        return switch (kind) {
            .vector, .halfvec => true,
            .hstore, .bit, .varbit, .macaddr, .macaddr8, .money, .point, .pg_lsn => false,
        };
    }

    /// Whether it is a BIT or a BIT VARYING.
    pub fn isBits(kind: Kind) bool {
        return kind == .bit or kind == .varbit;
    }

    /// Whether it is a MACADDR or a MACADDR8.
    pub fn isAddress(kind: Kind) bool {
        return kind == .macaddr or kind == .macaddr8;
    }

    /// Whether every database has it, and no extension.
    pub fn isOfSystem(kind: Kind) bool {
        return switch (kind) {
            .bit, .varbit, .macaddr, .macaddr8, .money, .point, .pg_lsn => true,
            .vector, .halfvec, .hstore => false,
        };
    }

    /// Whether there is a CAST from one to the other.
    pub fn becomes(kind: Kind, other: Kind) bool {
        return kind == other or (kind.isVector() and other.isVector()) or
            (kind.isBits() and other.isBits()) or (kind.isAddress() and other.isAddress());
    }

    /// The type of operators between the two, or null if there are none. A `vector` becomes a
    /// `halfvec` beside one, a BIT a BIT VARYING, and a MACADDR a MACADDR8.
    pub fn beside(kind: Kind, other: Kind) ?Kind {
        if (kind == other) return kind;
        if (!kind.becomes(other)) return null;
        if (kind.isAddress()) return .macaddr8;
        return if (kind.isBits()) .varbit else .halfvec;
    }

    /// The type that all vectors among these values get.
    pub fn ofValues(values: []const Value) Kind {
        var result: ?Kind = null;
        for (values) |value| if (value == .extended) {
            const kind = ofValue(value.extended);
            if (!kind.isVector()) continue;
            result = if (result) |own| own.beside(kind) else kind;
        };
        return result orelse .vector;
    }

    /// The type of a value. `length` is what stands in the parentheses behind the name, or 0.
    pub fn target(kind: Kind, length: u32) cast.Target {
        return .{
            .column_type = .extended,
            .modifier = .{ .precision = @backingInt(kind), .length = length },
        };
    }

    /// The numbers of the type and of its arrays in `pg_type`. PostgreSQL gives them when the
    /// extension is made, and clients ask for them. Here they are always the same, so that the
    /// server knows them too.
    pub fn numbers(kind: Kind) struct { type: u32, array: u32 } {
        const first: u32 = switch (kind) {
            .bit => system_types.bit,
            .varbit => system_types.varbit,
            .macaddr => return .{ .type = system_types.macaddr, .array = 1040 },
            .macaddr8 => system_types.macaddr8,
            .money => system_types.money,
            .pg_lsn => system_types.pg_lsn,
            .point => return .{ .type = system_types.point, .array = 1017 },
            .vector, .halfvec, .hstore => 16_384 + 2 * @as(u32, @backingInt(kind)),
        };
        return .{ .type = first, .array = first + 1 };
    }

    pub fn ofNumber(number: u32) ?Kind {
        return for (std.enums.values(Kind)) |kind| {
            if (kind.numbers().type == number) break kind;
        } else null;
    }

    /// What the number in the parentheses is.
    pub fn lengthName(kind: Kind) []const u8 {
        return if (kind.isBits()) "length" else "dimensions";
    }

    /// The largest number in the parentheses, or null if there cannot be any.
    pub fn lengthMax(kind: Kind) ?u32 {
        return switch (kind) {
            .vector, .halfvec => vector.dimensions_max,
            .bit, .varbit => bits.length_max,
            .hstore, .macaddr, .macaddr8, .money, .point, .pg_lsn => null,
        };
    }
};

/// Whether bytes of a file are a value.
pub fn isValid(value: []const u8) bool {
    if (value.len < 2) return false;
    return switch (std.enums.fromInt(Kind, value[0]) orelse return false) {
        .vector => (value.len - 1) % 4 == 0,
        .halfvec => (value.len - 1) % 2 == 0,
        .hstore => hstore.isValid(value),
        .bit, .varbit => bits.isValid(value),
        .macaddr, .macaddr8 => mac_address.isValid(value),
        .money => money.isValid(value),
        .point => point.isValid(value),
        .pg_lsn => log_place.isValid(value),
    };
}

/// The value as one of the type. The caller owns it. `length` is that of the type.
pub fn convert(
    gpa: Allocator,
    value: Value,
    kind: Kind,
    length: u32,
    is_explicit: bool,
) Error![]u8 {
    switch (kind) {
        inline .vector, .halfvec => |numbers_kind| {
            const own = comptime numbersOf(numbers_kind);
            switch (value) {
                .text => |text| return vector.read(own, gpa, text, length),
                .array => |elements| {
                    const numbers = try gpa.alloc(f64, elements.len);
                    defer gpa.free(numbers);
                    try readNumbers(elements, numbers);
                    return vector.ofNumbers(own, gpa, numbers, length);
                },
                .extended => |bytes| switch (Kind.ofValue(bytes)) {
                    inline .vector, .halfvec => |other| {
                        const from = comptime numbersOf(other);
                        const From = vector.Of(from);
                        try vector.expectDimensions(length, From.dimensionsOf(bytes));
                        if (other == numbers_kind) return gpa.dupe(u8, bytes);
                        return vector.converted(from, gpa, bytes, own);
                    },
                    else => return error.TypeError,
                },
                else => return error.TypeError,
            }
        },
        .macaddr, .macaddr8 => return mac_address.ofValue(gpa, value, kind),
        .money => return money.ofValue(gpa, value),
        .point => return point.ofValue(gpa, value),
        .pg_lsn => return log_place.ofValue(gpa, value),
        .bit, .varbit => switch (value) {
            .text => |text| {
                const whole = try bits.read(gpa, kind, text);
                defer gpa.free(whole);
                return bits.resized(gpa, whole, kind, length, is_explicit);
            },
            .extended => |bytes| {
                if (!Kind.ofValue(bytes).isBits()) return error.TypeError;
                return bits.resized(gpa, bytes, kind, length, is_explicit);
            },
            .integer => |number| {
                if (kind != .bit or !is_explicit) return error.TypeError;
                return bits.ofInteger(gpa, number, length);
            },
            else => return error.TypeError,
        },
        .hstore => return switch (value) {
            .text => |text| hstore.read(gpa, text),
            .array => |elements| hstore.ofArray(gpa, elements),
            .extended => |bytes| if (Kind.ofValue(bytes) == .hstore)
                gpa.dupe(u8, bytes)
            else
                error.TypeError,
            else => error.TypeError,
        },
    }
}

fn numbersOf(comptime kind: Kind) vector.Kind {
    return @fromBackingInt(@backingInt(kind));
}

fn readNumbers(elements: []const Value, numbers: []f64) Error!void {
    for (elements) |element| if (element == .array) {
        return reason.give(error.InvalidValue, "22000", "array must be 1-D", .{});
    };
    for (elements) |element| if (element == .null_value) {
        return reason.give(error.InvalidValue, "22004", "array must not contain nulls", .{});
    };
    for (numbers, elements) |*number, element| number.* = switch (element) {
        .integer, .real, .numeric => element.toReal().?,
        else => return error.TypeError,
    };
}

/// The elements as numbers of 8 bytes, which show the digits that those of 4 have. The caller owns
/// them. Only a vector has some.
pub fn toNumbers(gpa: Allocator, value: []const u8) error{ OutOfMemory, TypeError }![]Value {
    switch (Kind.ofValue(value)) {
        .hstore, .bit, .varbit, .macaddr, .macaddr8 => return error.TypeError,
        .money, .point, .pg_lsn => return error.TypeError,
        inline .vector, .halfvec => |kind| {
            const Own = vector.Of(comptime numbersOf(kind));
            const numbers = try gpa.alloc(Value, Own.dimensionsOf(value));
            for (numbers, 0..) |*to, i| to.* = .{ .real = cast.ofShortReal(Own.at(value, i)) };
            return numbers;
        },
    }
}

/// The text of a value, for `{f}`.
pub const Text = struct {
    value: []const u8,

    pub fn format(self: Text, out: *Writer) Writer.Error!void {
        switch (Kind.ofValue(self.value)) {
            .hstore => try hstore.write(out, self.value),
            .bit, .varbit => try bits.write(out, self.value),
            .macaddr, .macaddr8 => try mac_address.write(out, self.value),
            .money => try money.write(out, self.value),
            .point => try point.write(out, self.value),
            .pg_lsn => try log_place.write(out, self.value),
            inline .vector, .halfvec => |kind| {
                try vector.write(comptime numbersOf(kind), out, self.value);
            },
        }
    }
};

/// The caller owns it.
pub fn format(gpa: Allocator, value: []const u8) Allocator.Error![]u8 {
    var out: Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    const text: Text = .{ .value = value };
    text.format(&out.writer) catch return error.OutOfMemory;
    return out.toOwnedSlice();
}

/// Two types cannot be compared, so that the order of their values is any.
pub fn order(a: []const u8, b: []const u8) Order {
    const kind = Kind.ofValue(a);
    if (kind.isBits() and Kind.ofValue(b).isBits()) return bits.order(a, b);
    if (a[0] != b[0]) return std.math.order(a[0], b[0]);
    return switch (kind) {
        .bit, .varbit => unreachable, // SAFETY: see above.
        .hstore => hstore.order(a, b),
        .macaddr, .macaddr8 => mac_address.order(a, b),
        .money => money.order(a, b),
        .point => point.order(a, b),
        .pg_lsn => log_place.order(a, b),
        inline .vector, .halfvec => |own| vector.order(comptime numbersOf(own), a, b),
    };
}

/// Equal values have the same hash.
pub fn hash(hasher: anytype, value: []const u8) void {
    switch (Kind.ofValue(value)) {
        .hstore, .macaddr, .macaddr8, .money, .pg_lsn => hasher.update(value),
        .point => point.hash(hasher, value),
        .bit, .varbit => bits.hash(hasher, value),
        inline .vector, .halfvec => |kind| vector.hash(comptime numbersOf(kind), hasher, value),
    }
}

/// Bytes for an index whose order is that of the values, also if others stand behind them.
pub fn appendKey(
    gpa: Allocator,
    key: *std.ArrayList(u8),
    value: []const u8,
) Allocator.Error!void {
    switch (Kind.ofValue(value)) {
        .hstore => try hstore.appendKey(gpa, key, value),
        .bit, .varbit => try bits.appendKey(gpa, key, value),
        .macaddr, .macaddr8 => try mac_address.appendKey(gpa, key, value),
        .money => try money.appendKey(gpa, key, value),
        .point => try point.appendKey(gpa, key, value),
        .pg_lsn => try log_place.appendKey(gpa, key, value),
        inline .vector, .halfvec => |kind| {
            try vector.appendKey(comptime numbersOf(kind), gpa, key, value);
        },
    }
}

pub fn writeBinary(out: *Writer, value: []const u8) Writer.Error!void {
    switch (Kind.ofValue(value)) {
        .hstore => try hstore.writeBinary(out, value),
        .bit, .varbit => try bits.writeBinary(out, value),
        .macaddr, .macaddr8 => try mac_address.writeBinary(out, value),
        .money => try money.writeBinary(out, value),
        .point => try point.writeBinary(out, value),
        .pg_lsn => try log_place.writeBinary(out, value),
        inline .vector, .halfvec => |kind| {
            try vector.writeBinary(comptime numbersOf(kind), out, value);
        },
    }
}

/// The caller owns it.
pub fn readBinary(gpa: Allocator, bytes: []const u8, kind: Kind, length: u32) Error![]u8 {
    switch (kind) {
        .hstore => return hstore.readBinary(gpa, bytes),
        .bit, .varbit => return bits.readBinary(gpa, kind, bytes),
        .macaddr, .macaddr8 => return mac_address.readBinary(gpa, kind, bytes),
        .money => return money.readBinary(gpa, bytes),
        .point => return point.readBinary(gpa, bytes),
        .pg_lsn => return log_place.readBinary(gpa, bytes),
        inline .vector, .halfvec => |own| {
            return vector.readBinary(comptime numbersOf(own), gpa, bytes, length);
        },
    }
}

/// How many characters `shortText` needs: a sign, nine digits, a point and an exponent, or up to
/// four zeros.
pub const number_length_max = 24;

/// The fewest digits that give a number of 4 bytes back, as PostgreSQL shows a REAL: `1.5`,
/// `1e-05`, `1e+06`.
pub fn shortText(buffer: *[number_length_max]u8, number: f32) []const u8 {
    var scientific: [number_length_max]u8 = undefined;
    // SAFETY: the length is enough for both.
    const text = std.fmt.bufPrint(&scientific, "{e}", .{number}) catch unreachable;
    const digits, const power = std.mem.cutScalarLast(u8, text, 'e').?;
    // SAFETY: that is how `{e}` ends.
    const exponent = std.fmt.parseInt(i32, power, 10) catch unreachable;
    if (exponent >= -4 and exponent < 6) {
        // SAFETY: see above.
        return std.fmt.bufPrint(buffer, "{d}", .{number}) catch unreachable;
    }
    const sign = if (exponent < 0) "-" else "+";
    const args = .{ digits, sign, @abs(exponent) };
    // SAFETY: see above.
    return std.fmt.bufPrint(buffer, "{s}e{s}{d:0>2}", args) catch unreachable;
}

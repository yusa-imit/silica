//! The types that extensions bring and that silica makes itself: `vector` and `halfvec`. They have
//! one tag in `Value`, in the catalog and in the records of rows, so that a new one is made here
//! and nowhere else.
//!
//! A value is a list of bytes. The first one is the `Kind`, and the rest is up to the type.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const Writer = std.Io.Writer;

const cast = @import("cast.zig");
const reason = @import("reason.zig");
const vector = @import("vector.zig");
const Value = @import("executor.zig").Value;

pub const Error = vector.Error || error{TypeError};

/// The numbers stand in files.
pub const Kind = enum(u8) {
    vector = 1,
    halfvec = 2,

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

    /// Whether there is a CAST from one to the other.
    pub fn becomes(kind: Kind, other: Kind) bool {
        return switch (kind) {
            .vector, .halfvec => other == .vector or other == .halfvec,
        };
    }

    /// The type of operators between the two: a `vector` becomes a `halfvec` beside one.
    pub fn beside(kind: Kind, other: Kind) Kind {
        return if (kind == other) kind else .halfvec;
    }

    /// The type that all vectors among these values get.
    pub fn ofValues(values: []const Value) Kind {
        var result: ?Kind = null;
        for (values) |value| if (value == .extended) {
            const kind = ofValue(value.extended);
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
        const first: u32 = 16_384 + 2 * @as(u32, @backingInt(kind));
        return .{ .type = first, .array = first + 1 };
    }

    pub fn ofNumber(number: u32) ?Kind {
        return for (std.enums.values(Kind)) |kind| {
            if (kind.numbers().type == number) break kind;
        } else null;
    }

    /// The largest number in the parentheses.
    pub fn lengthMax(kind: Kind) u32 {
        return switch (kind) {
            .vector, .halfvec => vector.dimensions_max,
        };
    }
};

/// Whether bytes of a file are a value.
pub fn isValid(value: []const u8) bool {
    if (value.len < 2) return false;
    return switch (std.enums.fromInt(Kind, value[0]) orelse return false) {
        .vector => (value.len - 1) % 4 == 0,
        .halfvec => (value.len - 1) % 2 == 0,
    };
}

/// The value as one of the type. The caller owns it. `length` is that of the type.
pub fn convert(gpa: Allocator, value: Value, kind: Kind, length: u32) Error![]u8 {
    switch (kind) {
        inline .vector, .halfvec => |own| {
            switch (value) {
                .text => |text| return vector.read(own, gpa, text, length),
                .array => |elements| {
                    const numbers = try gpa.alloc(f64, elements.len);
                    defer gpa.free(numbers);
                    try readNumbers(elements, numbers);
                    return vector.ofNumbers(own, gpa, numbers, length);
                },
                .extended => |bytes| switch (Kind.ofValue(bytes)) {
                    inline else => |from| {
                        const From = vector.Of(from);
                        try vector.expectDimensions(length, From.dimensionsOf(bytes));
                        if (from == own) return gpa.dupe(u8, bytes);
                        return vector.converted(from, gpa, bytes, own);
                    },
                },
                else => return error.TypeError,
            }
        },
    }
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
/// them.
pub fn toNumbers(gpa: Allocator, value: []const u8) Allocator.Error![]Value {
    switch (Kind.ofValue(value)) {
        inline .vector, .halfvec => |kind| {
            const Own = vector.Of(kind);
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
            inline else => |kind| try vector.write(kind, out, self.value),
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
    if (a[0] != b[0]) return std.math.order(a[0], b[0]);
    return switch (Kind.ofValue(a)) {
        inline else => |kind| vector.order(kind, a, b),
    };
}

/// Equal values have the same hash.
pub fn hash(hasher: anytype, value: []const u8) void {
    switch (Kind.ofValue(value)) {
        inline else => |kind| vector.hash(kind, hasher, value),
    }
}

/// Bytes for an index whose order is that of the values, also if others stand behind them.
pub fn appendKey(
    gpa: Allocator,
    key: *std.ArrayList(u8),
    value: []const u8,
) Allocator.Error!void {
    switch (Kind.ofValue(value)) {
        inline else => |kind| try vector.appendKey(kind, gpa, key, value),
    }
}

pub fn writeBinary(out: *Writer, value: []const u8) Writer.Error!void {
    switch (Kind.ofValue(value)) {
        inline else => |kind| try vector.writeBinary(kind, out, value),
    }
}

/// The caller owns it.
pub fn readBinary(gpa: Allocator, bytes: []const u8, kind: Kind, length: u32) Error![]u8 {
    switch (kind) {
        inline else => |own| return vector.readBinary(own, gpa, bytes, length),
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

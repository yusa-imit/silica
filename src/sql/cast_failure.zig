//! Why a value does not become one of another type, in the words of PostgreSQL.

const std = @import("std");
const Writer = std.Io.Writer;

const cast = @import("cast.zig");
const Target = cast.Target;
const catalog = @import("catalog.zig");
const TypeModifier = catalog.TypeModifier;
const interrupt = @import("interrupt.zig");
const json = @import("json.zig");
const numeric = @import("numeric.zig");
const extended = @import("extended.zig");
const range = @import("range.zig");
const reason = @import("reason.zig");
const system_types = @import("system_types.zig");
const time_text = @import("time_text.zig");
const Value = @import("executor.zig").Value;

/// Tells the session why the conversion of `value` has failed with `err`. Returns that.
pub fn tell(value: Value, target: Target, err: cast.Error) cast.Error {
    if (value == .citext and err != error.TypeError) return tell(value.plain(), target, err);
    const name: TypeName = .{ .target = target };
    return switch (err) {
        error.OutOfMemory => err,
        error.TypeError => if (value == .text and isAnonymous(target))
            reason.give(err, "0A000", "input of anonymous composite types is not implemented", .{})
        else
            reason.give(err, "42846", "cannot cast type {f} to {f}", .{
                TypeName{ .target = typeOf(value) }, name,
            }),
        error.InvalidSearchText => reason.give(err, "42601", "syntax error in {f}: \"{s}\"", .{
            name, if (value == .text) value.text else "",
        }),
        error.InvalidValue => switch (value) {
            .text => |text| refuseText(err, text, target),
            .jsonb => |document| reason.give(err, "22023", "cannot cast jsonb {s} to type {f}", .{
                switch (json.kindOf(document)) {
                    .number => "numeric",
                    else => |kind| @tagName(kind),
                },
                name,
            }),
            else => err,
        },
        error.ValueOutOfRange => switch (value) {
            .text => |text| refuseLargeText(err, text, target),
            else => refuseLarge(err, value, target),
        },
    };
}

fn isAnonymous(target: Target) bool {
    return target.column_type == .record and target.modifier.composite == null;
}

fn refuseText(err: cast.Error, text: []const u8, target: Target) cast.Error {
    const name: TypeName = .{ .target = target };
    const usual = "invalid input syntax for type {f}: \"{s}\"";
    return switch (target.column_type) {
        .@"enum" => reason.give(err, "22P02", "invalid input value for enum {f}: \"{s}\"", .{
            name, text,
        }),
        .array => refuseArray(err, text),
        .json, .jsonb => reason.give(err, "22P02", "invalid input syntax for type json", .{}),
        .blob => reason.give(err, "22P02", "invalid input syntax for type bytea", .{}),
        // PostgreSQL has short names for these two where a text is wrong.
        .time => reason.give(err, "22007", "invalid input syntax for type time: \"{s}\"", .{text}),
        .timestamp => {
            const short = "invalid input syntax for type timestamp: \"{s}\"";
            return reason.give(err, "22007", short, .{text});
        },
        .date, .timestamptz, .interval => reason.give(err, "22007", usual, .{ name, text }),
        else => reason.give(err, "22P02", usual, .{ name, text }),
    };
}

fn refuseArray(err: cast.Error, text: []const u8) cast.Error {
    const refused = reason.give(err, "22P02", "malformed array literal: \"{s}\"", .{text});
    const inner = std.mem.trim(u8, text, " \t\r\n");
    if (inner.len == 0 or inner[0] != cast.array_start) {
        const format = "Array value must start with \"{c}\" or dimension information.";
        reason.explain(format, .{cast.array_start});
    } else if (std.mem.findScalar(u8, inner, cast.array_end) == null) {
        reason.explain("Unexpected end of input.", .{});
    }
    return refused;
}

fn refuseLargeText(err: cast.Error, text: []const u8, target: Target) cast.Error {
    const name: TypeName = .{ .target = target };
    return switch (target.column_type) {
        .integer => reason.give(err, "22003", "value \"{s}\" is out of range for type {f}", .{
            text, name,
        }),
        .real => reason.give(err, "22003", "\"{s}\" is out of range for type {f}", .{ text, name }),
        .interval => reason.give(err, "22015", "interval field value out of range: \"{s}\"", .{
            text,
        }),
        .date, .time, .timestamp, .timestamptz => {
            if (target.column_type != .time and time_text.isTooFar(text)) {
                const kind = if (target.column_type == .date) "date" else "timestamp";
                return reason.give(err, "22008", "{s} out of range: \"{s}\"", .{ kind, text });
            }
            const format = "date/time field value out of range: \"{s}\"";
            const refused = reason.give(err, "22008", format, .{text});
            if (time_text.hasWrongOrder(text)) {
                reason.suggest("Perhaps you need a different \"datestyle\" setting.", .{});
            }
            return refused;
        },
        else => refuseLarge(err, .{ .text = text }, target),
    };
}

/// What a number that is not finite is called in an error. Null for the others. Of a REAL, no
/// error speaks that way.
fn infiniteName(value: Value) ?[]const u8 {
    const number = switch (value) {
        .numeric => |number| number,
        .text => |text| cast.infiniteOf(std.mem.trim(u8, text, " \t\r\n")) orelse return null,
        else => return null,
    };
    if (number.isFinite()) return null;
    return if (number.kind == .nan) "NaN" else "infinity";
}

fn refuseLarge(err: cast.Error, value: Value, target: Target) cast.Error {
    const name: TypeName = .{ .target = target };
    const modifier = target.modifier;
    switch (target.column_type) {
        .integer => {
            if (infiniteName(value)) |word| {
                return reason.give(err, "0A000", "cannot convert {s} to {f}", .{ word, name });
            }
            return reason.give(err, "22003", "{f} out of range", .{name});
        },
        .real => {
            if (value != .numeric) {
                return reason.give(err, "22003", "value out of range: overflow", .{});
            }
            const db = interrupt.current() orelse return err;
            const text = numeric.format(db.allocator, value.numeric) catch return err;
            defer db.allocator.free(text);
            return refuseLargeText(err, text, target);
        },
        .numeric => {
            if (modifier.precision == 0) {
                return reason.give(err, "22003", "value overflows numeric format", .{});
            }
            const refused = reason.give(err, "22003", "numeric field overflow", .{});
            if (infiniteName(value) != null) {
                const why = "A field with precision {d}, scale {d} cannot hold an infinite value.";
                reason.explain(why, .{ modifier.precision, modifier.scale });
                return refused;
            }
            const format = "A field with precision {d}, scale {d} must round to an absolute " ++
                "value less than {s}{d}.";
            const digits = @as(i32, modifier.precision) - modifier.scale;
            const base = if (digits == 0) "" else "10^";
            const power = if (digits == 0) 1 else digits;
            reason.explain(format, .{ modifier.precision, modifier.scale, base, power });
            return refused;
        },
        .text => {
            if (target.isCode()) return reason.give(err, "22003", "{f} out of range", .{name});
            const too_long = "value too long for type {f}({d})";
            return reason.give(err, "22001", too_long, .{ name, modifier.length });
        },
        .date, .timestamp, .timestamptz => {
            if (value == .date) {
                return reason.give(err, "22008", "date out of range for timestamp", .{});
            }
            return reason.give(err, "22008", "timestamp out of range", .{});
        },
        .interval => return reason.give(err, "22008", "interval out of range", .{}),
        else => return err,
    }
}

pub const wrong_column_text = "column \"{s}\" is of type {f} but expression is of type {f}";
pub const wrong_column_hint = "You will need to rewrite or cast the expression.";
pub const missing_operator_text = "operator does not exist: {f} {s} {f}";
pub const missing_operator_hint = "No operator matches the given name and argument types. " ++
    "You might need to add explicit type casts.";

/// Tells the session that there is no operator for the types of two values. Returns `err`.
pub fn missingOperator(err: anytype, left: Value, sign: []const u8, right: Value) @TypeOf(err) {
    const refused = reason.give(err, "42883", missing_operator_text, .{
        TypeName{ .target = typeOf(left) }, sign, TypeName{ .target = typeOf(right) },
    });
    reason.suggest(missing_operator_hint, .{});
    return refused;
}

/// As `missingOperator`, of an operator in front of its only value.
pub fn missingPrefix(err: anytype, sign: []const u8, value: Value) @TypeOf(err) {
    const format = "operator does not exist: {s} {f}";
    const name: TypeName = .{ .target = typeOf(value) };
    const refused = reason.give(err, "42883", format, .{ sign, name });
    reason.suggest("No operator matches the given name and argument type. " ++
        "You might need to add an explicit type cast.", .{});
    return refused;
}

/// Tells the session that `value[1]` is only for arrays. Returns `err`.
pub fn noSubscripts(err: anytype, value: Value) @TypeOf(err) {
    const format = "cannot subscript type {f} because it does not support subscripting";
    return reason.give(err, "42804", format, .{TypeName{ .target = typeOf(value) }});
}

/// The type of a value, as a statement would have it. A number is an INTEGER where it can be one,
/// because the value does not say.
pub fn typeOf(value: Value) Target {
    var target: Target = .ofValue(value);
    var number = value;
    while (number == .array and number.array.len > 0) number = number.array[0];
    if (range.isValue(number)) {
        if (range.kindOf(number)) |kind| target.modifier.precision = @backingInt(kind);
    }
    if (number == .extended) {
        target.modifier.precision = @backingInt(extended.Kind.ofValue(number.extended));
    }
    if (number != .integer) return target;
    if (std.math.cast(i32, number.integer) != null) target.modifier.precision = 4;
    return target;
}

/// Writes the name of a type without its limits: `character varying`, `integer[]`.
pub const TypeName = struct {
    target: Target,
    /// Whether to write the 3 of VARCHAR(3) too.
    has_limits: bool = false,

    pub fn format(self: TypeName, writer: *Writer) Writer.Error!void {
        if (self.target.modifier.enumeration) |enumeration| {
            try writer.writeAll(enumeration.name);
            if (self.target.column_type == .array) try writer.writeAll("[]");
            return;
        }
        if (self.target.modifier.composite) |composite| {
            try writer.writeAll(composite.name);
            if (self.target.column_type == .array) try writer.writeAll("[]");
            return;
        }
        if (self.target.nameInExtension()) |name| {
            try writer.writeAll(name);
            return if (self.target.column_type == .array) writer.writeAll("[]");
        }
        const is_list = self.target.column_type == .array;
        // The texts in a list become TEXT if nothing else is known.
        if (is_list and self.target.modifier.element == .untyped) return writer.writeAll("text[]");
        if (self.target.column_type == .range and self.target.rangeKind() == null) {
            return writer.writeAll("anyrange");
        }
        if (self.target.column_type == .multirange and self.target.rangeKind() == null) {
            return writer.writeAll("anymultirange");
        }
        const number = system_types.numberOf(self.target) orelse system_types.unknown;
        const limits = if (self.has_limits) system_types.limitsOf(self.target) else null;
        _ = try system_types.write(writer, number, limits);
    }
};

//! A value with a new one in a part of it: `UPDATE ... SET home.city = 'x'`, `SET list[2] = 5` and
//! `SET homes[1].tags[2] = 'x'`, and the same behind `:=` in PL/pgSQL.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const array_part = @import("array_part.zig");
const cast = @import("cast.zig");
const cast_failure = @import("cast_failure.zig");
const TypeName = cast_failure.TypeName;
const Target = cast.Target;
const hstore = @import("hstore.zig");
const json_part = @import("json_part.zig");
const reason = @import("reason.zig");
const Record = @import("record.zig").Record;
const Value = @import("executor.zig").Value;

pub const Error = json_part.Error;

/// What leads from a value to one inside it.
pub const Step = union(enum) {
    field: Field,
    /// An element of an array or, as the last step, a slice of it.
    elements: []const array_part.Place,
    /// The keys and places in a JSONB. There is no step behind them.
    keys: []const Value,
    /// The key in an `hstore`. There is none behind it either.
    key: []const u8,

    pub const Field = struct {
        name: []const u8,
        /// Those of all fields, as a `Record` has them, for a row that is NULL so far.
        names: []const u8,
    };
};

/// A copy of `whole` with `new` where the steps lead to. The caller owns it.
pub fn set(gpa: Allocator, whole: Value, steps: []const Step, new: Value) Error!Value {
    if (steps.len == 0) return new.dupe(gpa);
    const rest = steps[1..];
    switch (steps[0]) {
        .field => |*field| return .{ .record = try setField(gpa, whole, field, rest, new) },
        .elements => |places| {
            const elements: []const Value = switch (whole) {
                .null_value => &.{},
                .array => |elements| elements,
                else => return cast_failure.noSubscripts(@as(Error, error.TypeError), whole),
            };
            if (rest.len == 0) {
                return .{ .array = try array_part.set(gpa, elements, places, new) };
            }
            assert(!array_part.hasSlice(places));
            const old = try array_part.get(gpa, elements, places);
            defer old.free(gpa);
            const own = try set(gpa, old, rest, new);
            defer own.free(gpa);
            return .{ .array = try array_part.set(gpa, elements, places, own) };
        },
        .keys => |keys| {
            assert(rest.len == 0);
            return json_part.set(gpa, whole, keys, new);
        },
        .key => |key| {
            assert(rest.len == 0);
            const old: ?[]const u8 = switch (whole) {
                .null_value => null,
                .extended => |bytes| bytes,
                else => return error.TypeError,
            };
            const pair: hstore.Pair = .{ .key = key, .value = try hstore.textOf(new) };
            return .{ .extended = try hstore.with(gpa, old, pair) };
        },
    }
}

fn setField(
    gpa: Allocator,
    whole: Value,
    field: *const Step.Field,
    rest: []const Step,
    new: Value,
) Error!Record {
    const old: Record = switch (whole) {
        .record => |record| record,
        .null_value => .{ .names = field.names, .values = &.{} },
        else => return error.TypeError,
    };
    var names = old.fieldNames();
    const count = if (whole == .record) old.values.len else std.mem.countScalar(u8, old.names, 0);
    const place = for (0..count) |i| {
        if (std.mem.eql(u8, names.next(), field.name)) break i;
    } else return error.TypeError;
    const before = if (whole == .record) old.values[place] else .null_value;
    const own = try set(gpa, before, rest, new);
    errdefer own.free(gpa);
    const values = try gpa.alloc(Value, count);
    @memset(values, .null_value);
    errdefer (Value{ .array = values }).free(gpa);
    for (values, 0..) |*value, i| {
        if (i != place and i < old.values.len) value.* = try old.values[i].dupe(gpa);
    }
    const own_names = try gpa.dupe(u8, old.names);
    values[place] = own;
    return .{ .names = own_names, .values = values };
}

// ── Types ──

const Refused = error{InvalidValue};

/// Which part of a value the last step leads to, for a message.
pub const Holder = union(enum) {
    column: []const u8,
    field: []const u8,
};

/// The type of the field. `whole` is the row, and not typed if nobody knows its type.
pub fn fieldType(whole: Target, name: []const u8, column: []const u8) Refused!Target {
    if (whole.column_type == .untyped) return whole;
    const refused: Refused = error.InvalidValue;
    const own: TypeName = .{ .target = whole };
    const composite = whole.modifier.composite;
    if (whole.column_type != .record or composite == null) {
        const text = "cannot assign to field \"{s}\" of column \"{s}\" because its type {f} is " ++
            "not a composite type";
        return reason.give(refused, "42804", text, .{ name, column, own });
    }
    const place = composite.?.indexOf(name) orelse {
        const text = "cannot assign to field \"{s}\" of column \"{s}\" because there is no such " ++
            "column in data type {f}";
        return reason.give(refused, "42703", text, .{ name, column, own });
    };
    return composite.?.fields[place].type;
}

/// Refuse a value of the type `own` that cannot go into the part.
pub fn check(holder: Holder, own: Target, wanted: Target) Refused!void {
    // The text of another column can be the text of a number.
    const is_text = own.column_type == .text or own.column_type == .citext;
    if (is_text and wanted.column_type != .jsonb) return;
    if (cast.isAssignable(own, wanted)) return;
    const wanted_name: TypeName = .{ .target = wanted };
    const own_name: TypeName = .{ .target = own };
    const err: Refused = error.InvalidValue;
    const refused: Refused = switch (holder) {
        .column => |name| refused: {
            const text = "subscripted assignment to \"{s}\" requires type {f} but expression is " ++
                "of type {f}";
            break :refused reason.give(err, "42804", text, .{ name, wanted_name, own_name });
        },
        .field => |name| refused: {
            const text = "subfield \"{s}\" is of type {f} but expression is of type {f}";
            break :refused reason.give(err, "42804", text, .{ name, wanted_name, own_name });
        },
    };
    reason.suggest(cast_failure.wrong_column_hint, .{});
    return refused;
}

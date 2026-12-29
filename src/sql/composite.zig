//! The types that `CREATE TYPE ... AS (...)` makes. A value of such a type is a row, whose fields
//! have the names and the types that the type says.
//!
//! A stored value has the names of its fields too, so that whoever reads it does not need the type.
//! ALTER TYPE changes them there.

const std = @import("std");
const Allocator = std.mem.Allocator;

const cast = @import("cast.zig");
const cast_failure = @import("cast_failure.zig");
const TypeName = cast_failure.TypeName;
const Target = cast.Target;
const catalog = @import("catalog.zig");
const TypeModifier = catalog.TypeModifier;
const reason = @import("reason.zig");
const record_mod = @import("record.zig");
const Record = record_mod.Record;
const Value = @import("executor.zig").Value;

pub const Composite = struct {
    name: []const u8,
    fields: []const Field,
    /// The names of the fields as a `Record` has them.
    names: []const u8,
    /// Whether it is the type that the rows of a table have, and not one of CREATE TYPE.
    is_of_table: bool = false,

    pub const Field = struct { name: []const u8, type: Target };

    /// The type of a column or a value of it.
    pub fn target(self: *const Composite) Target {
        return .{ .column_type = .record, .modifier = .{ .composite = self } };
    }

    pub fn hasFields(self: *const Composite, fields: []const Field) bool {
        if (self.fields.len != fields.len) return false;
        return for (self.fields, fields) |*own, *field| {
            if (!std.mem.eql(u8, own.name, field.name)) break false;
            if (!std.meta.eql(own.type, field.type)) break false;
        } else true;
    }

    pub fn indexOf(self: *const Composite, name: []const u8) ?usize {
        for (self.fields, 0..) |*field, i| if (std.mem.eql(u8, field.name, name)) return i;
        return null;
    }
};

/// Whether a value of the type is one of the type with the name, or has one of it inside.
pub fn hasInside(target: Target, name: []const u8) bool {
    if (target.modifier.domain) |domain| if (domain.isOf(name)) return true;
    const modifier = &target.modifier;
    if (modifier.enumeration) |own| return std.mem.eql(u8, own.name, name);
    const own = modifier.composite orelse return false;
    if (std.mem.eql(u8, own.name, name)) return true;
    for (own.fields) |*field| if (hasInside(field.type, name)) return true;
    return false;
}

/// A column of `unnest`, which has one for each field if the elements of an array are rows.
pub const UnnestColumn = struct {
    name: []const u8,
    type: Target,
    /// The array that it is from.
    argument: usize,
    /// Null for the elements themselves.
    field: ?[]const u8 = null,
};

/// The columns of `unnest` without the one of WITH ORDINALITY, or null if no array has rows.
pub fn unnestColumns(
    arena: Allocator,
    arrays: []const Target,
    /// The first ones of the columns get these.
    names: []const []const u8,
) Allocator.Error!?[]const UnnestColumn {
    var columns: std.ArrayList(UnnestColumn) = .empty;
    var has_rows = false;
    for (arrays, 0..) |array, argument| {
        const is_row = array.column_type == .array and array.modifier.element == .record;
        const composite = if (is_row) array.modifier.composite else null;
        const own = composite orelse {
            const is_array = array.column_type == .array;
            try columns.append(arena, .{
                .name = "unnest",
                .type = if (is_array) array.element() else .{ .column_type = .untyped },
                .argument = argument,
            });
            continue;
        };
        has_rows = true;
        for (own.fields) |*field| try columns.append(arena, .{
            .name = field.name,
            .type = field.type,
            .argument = argument,
            .field = field.name,
        });
    }
    if (!has_rows) return null;
    const count = @min(names.len, columns.items.len);
    for (columns.items[0..count], names[0..count]) |*column, name| column.name = name;
    return columns.items;
}

// ── Values ──

/// A value as one of the type. The caller owns it.
pub fn convert(
    gpa: Allocator,
    value: Value,
    composite: *const Composite,
    context: cast.Context,
) cast.Error!Record {
    var texts: std.ArrayList(?[]const u8) = .empty;
    defer {
        for (texts.items) |own| if (own) |text| gpa.free(text);
        texts.deinit(gpa);
    }
    const count = composite.fields.len;
    switch (value) {
        .record => |record| if (record.values.len != count) {
            const failed = refuseRow(composite);
            const amount = if (record.values.len < count) "few" else "many";
            reason.explain("Input has too {s} columns.", .{amount});
            return failed;
        },
        .text => |text| try record_mod.parse(gpa, text, count, &texts),
        else => return error.TypeError,
    }
    const names = try gpa.dupe(u8, composite.names);
    errdefer gpa.free(names);
    const values = try gpa.alloc(Value, count);
    var done: usize = 0;
    errdefer {
        for (values[0..done]) |own| own.free(gpa);
        gpa.free(values);
    }
    for (values, composite.fields, 0..) |*to, *field, i| {
        const from: Value = if (value == .record)
            value.record.values[i]
        else if (texts.items[i]) |text| .{ .text = text } else .null_value;
        to.* = cast.cast(gpa, from, field.type, context) catch |err| {
            if (err != error.TypeError) return err;
            const failed = refuseRow(composite);
            reason.explain("Cannot cast type {f} to {f} in column {d}.", .{
                TypeName{ .target = cast_failure.typeOf(from) },
                TypeName{ .target = field.type },
                i + 1,
            });
            return failed;
        };
        done += 1;
    }
    return .{ .names = names, .values = values };
}

fn refuseRow(composite: *const Composite) cast.Error {
    const name: TypeName = .{ .target = composite.target() };
    return reason.give(error.TypeError, "42846", "cannot cast type record to {f}", .{name});
}

// ── The record of a type ──

/// The first byte of a record, for a change of its format.
const version = 1;

pub const Error = error{ OutOfMemory, InvalidSchemaData };

pub fn write(gpa: Allocator, fields: []const Composite.Field) Allocator.Error![]u8 {
    var record: std.ArrayList(u8) = .empty;
    errdefer record.deinit(gpa);
    try record.append(gpa, version);
    for (fields) |*field| {
        const modifier = &field.type.modifier;
        try writeText(gpa, &record, field.name);
        try record.append(gpa, @backingInt(field.type.column_type));
        try record.appendSlice(gpa, &modifier.toBytes());
        try writeText(gpa, &record, modifier.typeName());
    }
    return record.toOwnedSlice(gpa);
}

fn writeText(gpa: Allocator, record: *std.ArrayList(u8), text: []const u8) Allocator.Error!void {
    // The parser takes no text that is longer.
    std.mem.writeInt(u32, try record.addManyAsArray(gpa, 4), @intCast(text.len), .little);
    try record.appendSlice(gpa, text);
}

/// What a record has for a field.
pub const StoredField = struct {
    name: []const u8,
    /// Without the type that `type_name` is.
    type: Target,
    /// Empty for a type of the system.
    type_name: []const u8,
};

/// Reads the record of a type. `arena` owns the texts.
pub fn read(arena: Allocator, record: []const u8) Error![]const StoredField {
    if (record.len == 0 or record[0] != version) return error.InvalidSchemaData;
    var rest = record[1..];
    var fields: std.ArrayList(StoredField) = .empty;
    while (rest.len > 0) {
        const name = try takeText(arena, &rest);
        if (rest.len < 1 + TypeModifier.size) return error.InvalidSchemaData;
        const column_type = std.enums.fromInt(catalog.ColumnType, rest[0]) orelse
            return error.InvalidSchemaData;
        const modifier: TypeModifier = try .fromBytes(rest[1..]);
        rest = rest[1 + TypeModifier.size ..];
        try fields.append(arena, .{
            .name = name,
            .type = .{ .column_type = column_type, .modifier = modifier },
            .type_name = try takeText(arena, &rest),
        });
    }
    return fields.items;
}

fn takeText(arena: Allocator, rest: *[]const u8) Error![]const u8 {
    if (rest.len < 4) return error.InvalidSchemaData;
    const len = std.mem.readInt(u32, rest.*[0..4], .little);
    if (rest.len - 4 < len) return error.InvalidSchemaData;
    defer rest.* = rest.*[4 + len ..];
    return arena.dupe(u8, rest.*[4..][0..len]);
}

/// The names of the fields as a `Record` has them.
pub fn namesOf(arena: Allocator, fields: []const Composite.Field) Allocator.Error![]const u8 {
    const names = try arena.alloc([]const u8, fields.len);
    for (names, fields) |*name, *field| name.* = field.name;
    return record_mod.joinNames(arena, names);
}

test "a record gives the fields back" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const fields = [_]Composite.Field{
        .{ .name = "street", .type = .{ .column_type = .text } },
        .{ .name = "price", .type = .{
            .column_type = .numeric,
            .modifier = .{ .precision = 10, .scale = 2 },
        } },
        .{ .name = "marks", .type = .{
            .column_type = .array,
            .modifier = .{ .element = .integer, .precision = 4 },
        } },
    };
    const record = try write(gpa, &fields);
    defer gpa.free(record);
    const found = try read(arena.allocator(), record);
    try std.testing.expectEqual(fields.len, found.len);
    for (&fields, found) |*field, *own| {
        try std.testing.expectEqualStrings(field.name, own.name);
        try std.testing.expectEqualDeep(field.type, own.type);
        try std.testing.expectEqualStrings("", own.type_name);
    }
    var whole: usize = 0;
    for (0..record.len) |len| {
        if (read(arena.allocator(), record[0..len])) |_| whole += 1 else |err| {
            try std.testing.expectEqual(error.InvalidSchemaData, err);
        }
    }
    try std.testing.expectEqual(fields.len, whole);
    try std.testing.expectEqual(0, (try read(arena.allocator(), &.{version})).len);
}

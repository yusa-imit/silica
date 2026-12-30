//! What ALTER TYPE does to the values that are stored already: a label of an enum gets another
//! text or place, or a row loses, gains or renames a field.

const std = @import("std");
const Allocator = std.mem.Allocator;

const composite_mod = @import("composite.zig");
const Composite = composite_mod.Composite;
const Enumeration = @import("enumeration.zig").Enumeration;
const Label = @import("enumeration.zig").Label;
const Target = @import("cast.zig").Target;
const Value = @import("executor.zig").Value;

pub const TypeChange = union(enum) {
    /// The labels before and after a change that keeps their number and their order.
    labels: struct { old: *const Enumeration, new: []const Label },
    fields: struct {
        old: *const Composite,
        /// The names after the change, as a `Record` has them.
        names: []const u8,
        /// For each field after the change, which one it was. Null for a new one.
        sources: []const ?u16,
    },

    /// The name of the type that changes.
    pub fn typeName(self: *const TypeChange) []const u8 {
        return switch (self.*) {
            inline else => |*own| own.old.name,
        };
    }

    /// Whether the values differ only in their texts.
    pub fn keepsPlaces(self: *const TypeChange) bool {
        if (self.* != .labels) return false;
        return for (self.labels.old.labels, self.labels.new) |old, new| {
            if (old.place != new.place) break false;
        } else true;
    }

    /// Whether values of a type can have one of the changed type inside.
    pub fn changes(self: *const TypeChange, target: Target) bool {
        return composite_mod.hasInside(target, self.typeName());
    }

    /// A value of the type `target` after the change. It borrows what stays.
    pub fn value(
        self: *const TypeChange,
        arena: Allocator,
        target: Target,
        from: Value,
    ) Allocator.Error!Value {
        switch (from) {
            .@"enum" => |label| {
                const own = target.modifier.enumeration orelse return from;
                if (self.* != .labels or !std.mem.eql(u8, own.name, self.typeName())) return from;
                const index = self.labels.old.indexOf(label.text) orelse return from;
                return .{ .@"enum" = self.labels.new[index] };
            },
            .array => |elements| {
                // The elements of a list of lists have the type, not the lists.
                const inner = if (target.column_type == .array) target.element() else target;
                const values = try arena.alloc(Value, elements.len);
                for (values, elements) |*to, element| {
                    to.* = try self.value(arena, inner, element);
                }
                return .{ .array = values };
            },
            .record => |record| {
                const composite = target.modifier.composite orelse return from;
                if (self.* == .fields and std.mem.eql(u8, composite.name, self.typeName())) {
                    return self.changedRow(arena, record.values);
                }
                const values = try arena.dupe(Value, record.values);
                for (values, composite.fields) |*own, *field| {
                    own.* = try self.value(arena, field.type, own.*);
                }
                return .{ .record = .{ .names = record.names, .values = values } };
            },
            else => return from,
        }
    }

    fn changedRow(
        self: *const TypeChange,
        arena: Allocator,
        old: []const Value,
    ) Allocator.Error!Value {
        const change = &self.fields;
        const values = try arena.alloc(Value, change.sources.len);
        for (values, change.sources) |*to, source| to.* = if (source) |i|
            try self.value(arena, change.old.fields[i].type, old[i])
        else
            .null_value;
        return .{ .record = .{ .names = change.names, .values = values } };
    }
};

//! What a JSONPATH wants of a GIN index on JSONB: the keys on its way, and the values that it asks
//! for with `==`. A document that lacks them cannot fit, and the others are asked again.

const std = @import("std");
const Allocator = std.mem.Allocator;

const gin_index = @import("../storage/gin_index.zig");
const Entries = gin_index.JsonbOpsOpClass;
const Error = gin_index.OpClassError;
const json_path = @import("json_path.zig");
const Path = json_path.Path;
const Step = json_path.Step;
const Wanted = gin_index.Wanted;

/// `document @? path`. Null if each document can fit.
pub fn existing(arena: Allocator, path: Path) Error!?Wanted {
    var collector: Collector = .{ .arena = arena };
    _ = try collector.follow(path.first, .root);
    return collector.all();
}

/// `document @@ path`
pub fn matching(arena: Allocator, path: Path) Error!?Wanted {
    if (path.first.isCondition()) return ofCondition(arena, path.first, .root);
    return existing(arena, path);
}

/// Where in a document an item is.
const Place = union(enum) {
    /// The document, or something in the arrays of it.
    root,
    /// The value of this key, or something in the arrays of it.
    member: []const u8,
    /// Somewhere in the document.
    anywhere,
    /// Computed, or a part of a variable.
    outside,
};

const Collector = struct {
    arena: Allocator,
    parts: std.ArrayList(Wanted) = .empty,

    fn all(self: *const Collector) ?Wanted {
        return switch (self.parts.items.len) {
            0 => null,
            1 => self.parts.items[0],
            else => .{ .all = self.parts.items },
        };
    }

    fn add(self: *Collector, wanted: ?Wanted) Error!void {
        if (wanted) |part| try self.parts.append(self.arena, part);
    }

    /// Adds what a document needs for the chain to lead somewhere. Returns where that is.
    fn follow(self: *Collector, first: *const Step, current: Place) Error!Place {
        var place: Place = switch (first.kind) {
            .root => .root,
            .current => current,
            .arithmetic => |arithmetic| place: {
                _ = try self.follow(arithmetic.sides.left, current);
                _ = try self.follow(arithmetic.sides.right, current);
                break :place .outside;
            },
            .plus, .minus => |operand| place: {
                _ = try self.follow(operand, current);
                break :place .outside;
            },
            else => .outside,
        };
        var step: ?*const Step = first.next;
        while (step) |this| : (step = this.next) {
            if (place == .outside) return .outside;
            switch (this.kind) {
                .member => |name| {
                    try self.add(.{ .element = try Entries.keyEntry(self.arena, name) });
                    place = .{ .member = name };
                },
                .any_member, .any_below => place = .anywhere,
                .any_element, .elements => {},
                .filter => |condition| try self.add(try ofCondition(self.arena, condition, place)),
                else => place = .outside,
            }
        }
        return place;
    }
};

/// What a document needs for the condition to be true.
fn ofCondition(arena: Allocator, condition: *const Step, current: Place) Error!?Wanted {
    switch (condition.kind) {
        .both => |sides| {
            const left = try ofCondition(arena, sides.left, current) orelse
                return ofCondition(arena, sides.right, current);
            const right = try ofCondition(arena, sides.right, current) orelse return left;
            return .{ .all = try arena.dupe(Wanted, &.{ left, right }) };
        },
        .either => |sides| {
            const left = try ofCondition(arena, sides.left, current) orelse return null;
            const right = try ofCondition(arena, sides.right, current) orelse return null;
            return .{ .any = try arena.dupe(Wanted, &.{ left, right }) };
        },
        .not, .is_unknown => return null,
        else => {},
    }
    var collector: Collector = .{ .arena = arena };
    switch (condition.kind) {
        .exists => |inner| _ = try collector.follow(inner, current),
        .starts_with => |sides| _ = try collector.follow(sides.left, current),
        .like_regex => |like| _ = try collector.follow(like.text, current),
        .comparison => |comparison| {
            const left = try collector.follow(comparison.sides.left, current);
            const right = try collector.follow(comparison.sides.right, current);
            if (comparison.operator == .equal) {
                try collector.add(try ofValue(arena, left, comparison.sides.right));
                try collector.add(try ofValue(arena, right, comparison.sides.left));
            }
        },
        else => {},
    }
    return collector.all();
}

/// What a document needs to have the value of a literal at a place.
fn ofValue(arena: Allocator, place: Place, literal: *const Step) Error!?Wanted {
    if (literal.next != null) return null;
    const text = switch (literal.kind) {
        .null => "null",
        .boolean => |boolean| if (boolean) "true" else "false",
        .number, .string => |text| text,
        else => return null,
    };
    const element: Wanted = .{ .element = try Entries.elementEntry(arena, text) };
    const member: Wanted = switch (place) {
        .root => return element,
        .member => |name| .{ .element = try Entries.memberEntry(arena, name, text) },
        .anywhere, .outside => return null,
    };
    return .{ .any = try arena.dupe(Wanted, &.{ member, element }) };
}

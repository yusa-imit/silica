//! The characters that every match of a regular expression has, so that somebody who knows which
//! texts have some characters does not need to look at all of them.

const std = @import("std");
const Allocator = std.mem.Allocator;

const class_mod = @import("class.zig");
const letters = @import("../letters.zig");
const Node = @import("program.zig").Node;

pub const Fixed = union(enum) {
    /// These characters in a row, in small letters.
    text: []const u21,
    all: []const Fixed,
    any: []const Fixed,
};

/// Null if there are matches that have nothing in common. The recursion is as deep as the one of
/// the parser, which has a limit.
pub fn of(arena: Allocator, node: Node) Allocator.Error!?Fixed {
    var reader: Reader = .{ .arena = arena };
    try reader.read(node);
    try reader.endText();
    return switch (reader.parts.items.len) {
        0 => null,
        1 => reader.parts.items[0],
        else => .{ .all = reader.parts.items },
    };
}

const Reader = struct {
    arena: Allocator,
    parts: std.ArrayList(Fixed) = .empty,
    /// The characters in a row before the place that is read.
    text: std.ArrayList(u21) = .empty,

    fn read(self: *Reader, node: Node) Allocator.Error!void {
        switch (node) {
            .class => |class| {
                const character = onlyOne(class) orelse return self.endText();
                try self.text.append(self.arena, character);
            },
            .assertion => {}, // There is nothing between what is before and behind it.
            .group => |group| try self.read(group.child.*),
            .sequence => |nodes| for (nodes) |part| try self.read(part),
            .alternation => |branches| {
                try self.endText();
                const parts = try self.arena.alloc(Fixed, branches.len);
                for (parts, branches) |*part, branch| {
                    part.* = try of(self.arena, branch) orelse return;
                }
                try self.parts.append(self.arena, .{ .any = parts });
            },
            .repeat => |repeat| {
                if (repeat.min == 0) return self.endText();
                const is_once = repeat.max == 1;
                // The first one stands behind what is before, and the last one before the rest.
                if (is_once or repeat.child.* == .class) try self.read(repeat.child.*);
                if (is_once) return;
                try self.endText();
                if (repeat.child.* == .class) return self.read(repeat.child.*);
                try self.parts.append(self.arena, try of(self.arena, repeat.child.*) orelse return);
            },
        }
    }

    fn endText(self: *Reader) Allocator.Error!void {
        if (self.text.items.len == 0) return;
        try self.parts.append(self.arena, .{ .text = try self.text.toOwnedSlice(self.arena) });
    }
};

/// The small letter of a class that has one character, or one letter in several cases.
fn onlyOne(class: *const class_mod.Class) ?u21 {
    var result: ?u21 = null;
    if (class.ascii.count() > cases_max or class.ranges.len > cases_max) return null;
    var bytes = class.ascii.iterator(.{});
    while (bytes.next()) |byte| {
        const character = letters.small(@intCast(byte));
        if (character != result orelse character) return null;
        result = character;
    }
    for (class.ranges) |range| {
        const character = letters.small(range[0]);
        if (range[0] != range[1] or character != result orelse character) return null;
        result = character;
    }
    return result;
}

/// Few letters have more than two, as `ǆ`, `ǅ` and `Ǆ`.
const cases_max = 3;

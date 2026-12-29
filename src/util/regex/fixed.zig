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

/// The character of a class with one, or with both cases of one.
fn onlyOne(class: *const class_mod.Class) ?u21 {
    const first = class.ascii.findFirstSet();
    if (class.ranges.len > 1 or (class.ranges.len == 1 and first != null)) return null;
    if (class.ranges.len == 1) {
        const range = class.ranges[0];
        return if (range[0] == range[1]) letters.small(range[0]) else null;
    }
    const byte: u8 = @intCast(first orelse return null);
    var others = class.ascii;
    others.unset(byte);
    others.unset(std.ascii.toLower(byte));
    return if (others.count() == 0) std.ascii.toLower(byte) else null;
}

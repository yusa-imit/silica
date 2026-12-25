//! Sets of characters: `[a-z]`, `\w`, `.`, and also a single letter.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const letters = @import("../letters.zig");

pub const character_max = 0x10ffff;

const ascii_max = 0x7f;

/// The classes with a name: `[[:alpha:]]`. `\d`, `\s` and `\w` are digit, space and word.
///
/// Digits are 0 to 9 only, and only A to Z are upper case letters. Beyond ASCII, `punct` has all
/// that is no letter, digit, space or control character.
pub const Name = enum {
    alnum,
    alpha,
    ascii,
    blank,
    cntrl,
    digit,
    graph,
    lower,
    print,
    punct,
    space,
    upper,
    word,
    xdigit,

    fn hasAscii(self: Name, byte: u7) bool {
        return switch (self) {
            .alnum => std.ascii.isAlphanumeric(byte),
            .alpha => std.ascii.isAlphabetic(byte),
            .ascii => true,
            .blank => byte == ' ' or byte == '\t',
            .cntrl => std.ascii.isControl(byte),
            .digit => std.ascii.isDigit(byte),
            .graph => std.ascii.isPrint(byte) and byte != ' ',
            .lower => std.ascii.isLower(byte),
            .print => std.ascii.isPrint(byte),
            .punct => std.ascii.isPrint(byte) and byte != ' ' and !std.ascii.isAlphanumeric(byte),
            .space => std.ascii.isWhitespace(byte),
            .upper => std.ascii.isUpper(byte),
            .word => std.ascii.isAlphanumeric(byte) or byte == '_',
            .xdigit => std.ascii.isHex(byte),
        };
    }

    fn addTo(self: Name, builder: *Builder) Allocator.Error!void {
        for (0..ascii_max + 1) |byte| {
            if (self.hasAscii(@intCast(byte))) try builder.add(@intCast(byte), @intCast(byte));
        }
        switch (self) {
            .ascii, .blank, .digit, .lower, .upper, .xdigit => {},
            .alnum, .alpha, .word => try builder.addAll(&letters.ranges),
            .cntrl => try builder.add(control_first, control_last),
            .space => try builder.addAll(&spaces),
            .graph => try builder.addAllBut(&spaces),
            .print => try builder.addAllBut(&line_ends),
            .punct => {
                var others: Builder = .{ .arena = builder.arena };
                try others.addAll(&letters.ranges);
                try others.addAll(&spaces);
                try others.normalize();
                try builder.addAllBut(others.ranges.items);
            },
        }
    }
};

const control_first = 0x80;
const control_last = 0x9f;

/// Without the ones at which no line can break, such as U+00A0.
const spaces = [_][2]u21{
    .{ 0x1680, 0x1680 }, .{ 0x2000, 0x2006 }, .{ 0x2008, 0x200a }, .{ 0x2028, 0x2029 },
    .{ 0x205f, 0x205f }, .{ 0x3000, 0x3000 },
};

const line_ends = [_][2]u21{.{ 0x2028, 0x2029 }};

pub const Class = struct {
    ascii: std.StaticBitSet(ascii_max + 1),
    /// Beyond ASCII. In order, with characters between them that are not in the set.
    ranges: []const [2]u21,

    pub fn contains(self: *const Class, character: u21) bool {
        if (character <= ascii_max) return self.ascii.isSet(character);
        var low: usize = 0;
        var high: usize = self.ranges.len;
        while (low < high) {
            const middle = low + (high - low) / 2;
            if (self.ranges[middle][1] < character) low = middle + 1 else high = middle;
        }
        return low < self.ranges.len and self.ranges[low][0] <= character;
    }

    pub const word: Class = .{
        .ascii = ascii: {
            @setEvalBranchQuota(10_000);
            var ascii: std.StaticBitSet(ascii_max + 1) = .empty;
            for (0..ascii_max + 1) |byte| ascii.setValue(byte, Name.word.hasAscii(@intCast(byte)));
            break :ascii ascii;
        },
        .ranges = &letters.ranges,
    };
};

/// Collects what is in a set.
pub const Builder = struct {
    arena: Allocator,
    ranges: std.ArrayList([2]u21) = .empty,

    pub fn add(self: *Builder, first: u21, last: u21) Allocator.Error!void {
        assert(first <= last);
        try self.ranges.append(self.arena, .{ first, last });
    }

    fn addAll(self: *Builder, ranges: []const [2]u21) Allocator.Error!void {
        try self.ranges.appendSlice(self.arena, ranges);
    }

    /// All characters beyond ASCII but the control characters and `ranges`, which are in order.
    fn addAllBut(self: *Builder, ranges: []const [2]u21) Allocator.Error!void {
        var first: u21 = control_last + 1;
        for (ranges) |range| {
            assert(range[0] >= first);
            if (range[0] > first) try self.add(first, range[0] - 1);
            first = range[1] + 1;
        }
        assert(first <= character_max);
        try self.add(first, character_max);
    }

    pub fn addNamed(self: *Builder, name: Name) Allocator.Error!void {
        try name.addTo(self);
    }

    /// All that is not in the set `name`.
    pub fn addOthers(self: *Builder, name: Name) Allocator.Error!void {
        var named: Builder = .{ .arena = self.arena };
        try name.addTo(&named);
        try named.negate();
        try self.addAll(named.ranges.items);
    }

    /// Adds the other form of each letter from A to Z.
    pub fn ignoreCase(self: *Builder) Allocator.Error!void {
        const count = self.ranges.items.len;
        for (0..count) |index| {
            const first, const last = self.ranges.items[index];
            for ([_][3]u21{ .{ 'A', 'Z', 'a' }, .{ 'a', 'z', 'A' } }) |form| {
                const from = @max(first, form[0]);
                const to = @min(last, form[1]);
                if (from <= to) try self.add(from - form[0] + form[2], to - form[0] + form[2]);
            }
        }
    }

    pub fn remove(self: *Builder, character: u21) Allocator.Error!void {
        try self.negate();
        try self.add(character, character);
        try self.negate();
    }

    pub fn negate(self: *Builder) Allocator.Error!void {
        try self.normalize();
        const ranges = self.ranges.items;
        var others: std.ArrayList([2]u21) = .empty;
        // The next character that is in no range. It can be behind the last one there is.
        var first: u22 = 0;
        for (ranges) |range| {
            if (range[0] > first) {
                try others.append(self.arena, .{ @intCast(first), range[0] - 1 });
            }
            first = @as(u22, range[1]) + 1;
        }
        if (first <= character_max) {
            try others.append(self.arena, .{ @intCast(first), character_max });
        }
        self.ranges = others;
    }

    /// Puts the ranges in order and joins those that touch.
    fn normalize(self: *Builder) Allocator.Error!void {
        std.mem.sort([2]u21, self.ranges.items, {}, isBefore);
        var count: usize = 0;
        for (self.ranges.items) |range| {
            if (count > 0) {
                const before = &self.ranges.items[count - 1];
                if (range[0] <= @as(u22, before[1]) + 1) {
                    before[1] = @max(before[1], range[1]);
                    continue;
                }
            }
            self.ranges.items[count] = range;
            count += 1;
        }
        self.ranges.shrinkRetainingCapacity(count);
    }

    fn isBefore(_: void, a: [2]u21, b: [2]u21) bool {
        return a[0] < b[0];
    }

    pub fn finish(self: *Builder) Allocator.Error!*const Class {
        try self.normalize();
        const class = try self.arena.create(Class);
        class.* = .{ .ascii = .empty, .ranges = &.{} };
        for (self.ranges.items, 0..) |*range, index| {
            if (range[0] <= ascii_max) {
                const last: usize = @min(range[1], ascii_max);
                class.ascii.setRangeValue(.{ .start = range[0], .end = last + 1 }, true);
                if (range[1] <= ascii_max) continue;
                range[0] = ascii_max + 1;
            }
            class.ranges = self.ranges.items[index..];
            break;
        }
        return class;
    }
};

test "negate and remove" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var builder: Builder = .{ .arena = arena.allocator() };
    try builder.add('b', 'y');
    try builder.add('m', 0x100);
    try builder.remove('n');
    const class = try builder.finish();
    for ([_]u21{ 'b', 'm', 'o', 'z', 0x7f, 0x80, 0x100 }) |character| {
        try std.testing.expect(class.contains(character));
    }
    for ([_]u21{ 0, 'a', 'n', 0x101, character_max }) |character| {
        try std.testing.expect(!class.contains(character));
    }
    try builder.negate();
    try builder.negate();
    try builder.addOthers(.ascii);
    try std.testing.expect((try builder.finish()).contains(character_max));
}

test "what beyond ASCII is in the classes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const expected = [_]struct { Name, []const u8 }{
        .{ .alnum, "가é" },
        .{ .punct, "。…\u{a0}" },
        .{ .space, "\u{3000}" },
        .{ .print, "가é。…\u{a0}\u{3000}" },
        .{ .graph, "가é。…\u{a0}" },
        .{ .cntrl, "\u{85}" },
        .{ .digit, "" },
        .{ .word, "가é" },
        .{ .upper, "" },
    };
    for (expected) |case| {
        var builder: Builder = .{ .arena = arena.allocator() };
        try builder.addNamed(case[0]);
        const class = try builder.finish();
        const all = "가é。…\u{a0}\u{85}\u{3000}";
        var characters = std.unicode.Utf8View.initUnchecked(all).iterator();
        while (characters.nextCodepointSlice()) |character| {
            const code = try std.unicode.utf8Decode(character);
            const is_expected = std.mem.indexOf(u8, case[1], character) != null;
            try std.testing.expectEqual(is_expected, class.contains(code));
        }
    }
}

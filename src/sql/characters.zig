//! The characters of a text in UTF-8, so that each has a number and a place in the bytes.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Characters = struct {
    text: []const u8,
    codes: []const u21,
    /// Where each character begins, and at last the length of the text.
    offsets: []const usize,

    /// A byte that is no part of a character is one of its own, which no character is equal to.
    const code_not_utf8 = 0x110000;

    /// Lives as long as the arena and the text.
    pub fn init(arena: Allocator, text: []const u8) Allocator.Error!Characters {
        const codes = try arena.alloc(u21, text.len);
        const offsets = try arena.alloc(usize, text.len + 1);
        var count: usize = 0;
        var at: usize = 0;
        while (at < text.len) : (count += 1) {
            offsets[count] = at;
            const length = lengthAt(text, at);
            codes[count] = if (length == 1 and text[at] > 0x7f)
                @as(u21, code_not_utf8) + text[at]
            else
                std.unicode.utf8Decode(text[at..][0..length]) catch
                    unreachable; // SAFETY: `lengthAt` has checked the bytes.
            at += length;
        }
        offsets[count] = text.len;
        return .{ .text = text, .codes = codes[0..count], .offsets = offsets[0 .. count + 1] };
    }

    pub fn slice(self: Characters, start: usize, end: usize) []const u8 {
        return self.text[self.offsets[start]..self.offsets[end]];
    }
};

/// How many bytes the character that begins there has. 1 if the byte begins none.
pub fn lengthAt(text: []const u8, at: usize) usize {
    const length = std.unicode.utf8ByteSequenceLength(text[at]) catch return 1;
    if (length > text.len - at) return 1;
    return if (std.unicode.utf8ValidateSlice(text[at..][0..length])) length else 1;
}

test Characters {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const characters: Characters = try .init(arena.allocator(), "a가\xff\xea\xb0");
    try std.testing.expectEqualSlices(
        u21,
        &.{ 'a', '가', 0x1100ff, 0x1100ea, 0x1100b0 },
        characters.codes,
    );
    try std.testing.expectEqualStrings("가\xff", characters.slice(1, 3));
    try std.testing.expectEqualStrings("", characters.slice(5, 5));
}

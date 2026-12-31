//! `"char"`, the type of a single byte that the catalogs of PostgreSQL use for their letters, such
//! as `relkind`. A value of it is kept as the text that PostgreSQL shows for the byte: an ASCII
//! character as it is, nothing for a zero, and `\355` for all others. The first byte of a longer
//! text counts, so one of these may be only a part of a character.

const std = @import("std");
const assert = std.debug.assert;

const Database = @import("engine.zig").Database;
const EvalError = @import("executor.zig").EvalError;
const Value = @import("executor.zig").Value;

/// Three octal digits behind a backslash.
pub const text_len_max = 4;

/// The byte that a text stands for.
pub fn byteOf(text: []const u8) u8 {
    if (text.len == 0) return 0;
    if (text.len != text_len_max or text[0] != '\\') return text[0];
    var code: u32 = 0;
    for (text[1..]) |digit| {
        if (digit < '0' or digit > '7') return text[0];
        code = code * 8 + (digit - '0');
    }
    return @truncate(code); // `\400` is a zero, as in PostgreSQL.
}

pub fn textOf(byte: u8, buffer: *[text_len_max]u8) []const u8 {
    if (byte == 0) return "";
    if (std.ascii.isAscii(byte)) {
        buffer[0] = byte;
        return buffer[0..1];
    }
    buffer.* = .{ '\\', '0' + (byte >> 6), '0' + (byte >> 3 & 7), '0' + (byte & 7) };
    assert(byteOf(buffer) == byte);
    return buffer;
}

/// What a cast to INTEGER gives. Those that are no ASCII characters are below zero.
pub fn number(_: *Database, _: std.mem.Allocator, values: []const Value) EvalError!Value {
    if (values[0] != .text) return error.TypeError;
    return .{ .integer = @as(i8, @bitCast(byteOf(values[0].text))) };
}

test "each byte has a text of its own" {
    var buffer: [text_len_max]u8 = undefined; // SAFETY: `textOf` writes what it returns.
    for (0..256) |i| {
        const byte: u8 = @intCast(i);
        const text = textOf(byte, &buffer);
        try std.testing.expect(std.unicode.utf8ValidateSlice(text));
        try std.testing.expectEqual(byte, byteOf(text));
    }
    try std.testing.expectEqualStrings("\\355", textOf(0xed, &buffer));
    try std.testing.expectEqual('A', byteOf("\\101"));
    try std.testing.expectEqual('\\', byteOf("\\181"));
    try std.testing.expectEqual('\\', byteOf("\\1012"));
}

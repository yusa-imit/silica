//! `convert_from`, `convert_to` and `convert`: texts in other encodings. All texts here are UTF-8.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Database = @import("engine.zig").Database;
const EvalError = @import("executor.zig").EvalError;
const refuse = @import("system_function.zig").refuse;
const Value = @import("executor.zig").Value;

pub const Encoding = enum {
    utf8,
    latin1,

    fn named(db: *Database, name: []const u8, comptime role: []const u8) EvalError!Encoding {
        const why = "invalid " ++ role ++ " encoding name \"{s}\"";
        return find(name) orelse refuse(db, "22023", why, .{name});
    }

    pub fn find(name: []const u8) ?Encoding {
        const names = std.StaticStringMapWithEql(Encoding, eqlName).initComptime(.{
            .{ "utf8", .utf8 },
            .{ "unicode", .utf8 },
            .{ "latin1", .latin1 },
            .{ "iso88591", .latin1 },
        });
        var buffer: [16]u8 = undefined; // SAFETY: `lettersOf` gives what it has written.
        return names.get(lettersOf(&buffer, name));
    }

    /// The first bytes that are no character. Null if there are none.
    pub fn wrongPart(encoding: Encoding, bytes: []const u8) ?[]const u8 {
        if (encoding != .utf8) return null;
        var place: usize = 0;
        while (place < bytes.len) {
            const length = std.unicode.utf8ByteSequenceLength(bytes[place]) catch 1;
            const part = bytes[place..@min(bytes.len, place + length)];
            if (!std.unicode.utf8ValidateSlice(part)) return part;
            place += length;
        }
        return null;
    }

    pub const Wrong = struct {
        encoding: Encoding,
        part: []const u8,

        pub fn format(self: Wrong, writer: *std.Io.Writer) std.Io.Writer.Error!void {
            var buffer: [32]u8 = undefined; // SAFETY: `shown` gives what it has written.
            const name = if (self.encoding == .utf8) "UTF8" else "LATIN1";
            const why = "invalid byte sequence for encoding \"{s}\": {s}";
            try writer.print(why, .{ name, shown(&buffer, self.part) });
        }
    };

    /// The letters and digits. Nothing else counts in the name of an encoding.
    fn lettersOf(buffer: *[16]u8, name: []const u8) []const u8 {
        var count: usize = 0;
        for (name) |byte| {
            if (!std.ascii.isAlphanumeric(byte)) continue;
            if (count == buffer.len) return "";
            buffer[count] = byte;
            count += 1;
        }
        return buffer[0..count];
    }

    fn eqlName(a: []const u8, b: []const u8) bool {
        return std.ascii.eqlIgnoreCase(a, b);
    }
};

/// Bytes in an encoding as a text.
pub fn from(db: *Database, gpa: Allocator, arguments: []const Value) EvalError!Value {
    const encoding: Encoding = try .named(db, arguments[1].text, "source");
    return .{ .text = try decoded(db, gpa, arguments[0].blob, encoding) };
}

/// A text as bytes in an encoding.
pub fn to(db: *Database, gpa: Allocator, arguments: []const Value) EvalError!Value {
    const encoding: Encoding = try .named(db, arguments[1].text, "destination");
    return .{ .blob = try encoded(db, gpa, arguments[0].text, encoding) };
}

pub fn convert(db: *Database, gpa: Allocator, arguments: []const Value) EvalError!Value {
    const source: Encoding = try .named(db, arguments[1].text, "source");
    const wanted: Encoding = try .named(db, arguments[2].text, "destination");
    const text = try decoded(db, gpa, arguments[0].blob, source);
    return .{ .blob = try encoded(db, gpa, text, wanted) };
}

fn decoded(
    db: *Database,
    gpa: Allocator,
    bytes: []const u8,
    encoding: Encoding,
) EvalError![]const u8 {
    if (std.mem.findScalar(u8, bytes, 0) != null) return isInvalid(db, encoding, "\x00");
    switch (encoding) {
        .utf8 => {
            if (encoding.wrongPart(bytes)) |part| return isInvalid(db, .utf8, part);
            return bytes;
        },
        .latin1 => {
            var text: std.ArrayList(u8) = .empty;
            for (bytes) |byte| {
                var buffer: [2]u8 = undefined;
                // SAFETY: two bytes are enough for the first 256 characters.
                const length = std.unicode.utf8Encode(byte, &buffer) catch unreachable;
                try text.appendSlice(gpa, buffer[0..length]);
            }
            return text.items;
        },
    }
}

fn encoded(
    db: *Database,
    gpa: Allocator,
    text: []const u8,
    encoding: Encoding,
) EvalError![]const u8 {
    if (encoding == .utf8) return text;
    var bytes: std.ArrayList(u8) = .empty;
    const view = std.unicode.Utf8View.init(text) catch return error.InvalidArgument;
    var characters = view.iterator();
    while (characters.nextCodepointSlice()) |character| {
        // SAFETY: the iterator gives whole characters.
        const number = std.unicode.utf8Decode(character) catch unreachable;
        try bytes.append(gpa, std.math.cast(u8, number) orelse {
            var buffer: [32]u8 = undefined;
            const why = "character with byte sequence {s} in encoding \"UTF8\" has no " ++
                "equivalent in encoding \"LATIN1\"";
            return refuse(db, "22P05", why, .{shown(&buffer, character)});
        });
    }
    return bytes.items;
}

fn isInvalid(db: *Database, encoding: Encoding, part: []const u8) EvalError {
    const wrong: Encoding.Wrong = .{ .encoding = encoding, .part = part };
    return refuse(db, "22021", "{f}", .{wrong});
}

/// `0xea 0xb0`
fn shown(buffer: *[32]u8, bytes: []const u8) []const u8 {
    var writer: std.Io.Writer = .fixed(buffer);
    for (bytes, 0..) |byte, i| {
        const space = if (i > 0) " " else "";
        // SAFETY: a character has at most four bytes, with five letters each.
        writer.print("{s}0x{x:0>2}", .{ space, byte }) catch unreachable;
    }
    return writer.buffered();
}

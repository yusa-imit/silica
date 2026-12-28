//! The text format of COPY, the default of PostgreSQL and the one that pg_dump writes: a line for
//! each row, a tab between two values, `\N` for NULL and a backslash before what has a meaning.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

const csv = @import("csv.zig");
const LineEnd = csv.Reader.LineEnd;

pub const Error = csv.Error;

pub const Format = struct {
    delimiter: u8 = '\t',
    null_text: []const u8 = "\\N",
};

/// Has the same functions as `csv.Reader`.
pub const Reader = struct {
    text: []const u8,
    format: Format,
    /// Whether nothing comes behind `text`.
    is_last: bool = true,
    position: usize = 0,
    line_end: ?LineEnd = null,
    /// The line where the last record began. The first line is 1.
    line: u32 = 0,
    lines_ended: u32 = 0,
    why: []const u8 = "",

    pub fn init(text: []const u8, format: Format) Reader {
        return .{ .text = text, .format = format };
    }

    /// The fields of the next record, or null at the end. A field that is null is NULL.
    ///
    /// After `NeedsMore`, `text` from `position` on has the beginning of the record.
    pub fn next(self: *Reader, arena: Allocator) Error!?[]const ?[]const u8 {
        if (self.position == self.text.len) return null;
        const line = try self.readLine();
        if (std.mem.eql(u8, line, "\\.")) {
            self.position = self.text.len;
            self.is_last = true;
            return null;
        }
        var fields: std.ArrayList(?[]const u8) = .empty;
        var start: usize = 0;
        while (true) {
            const end = self.endOfField(line, start);
            try fields.append(arena, try self.fieldOf(arena, line[start..end]));
            if (end == line.len) return fields.items;
            start = end + 1;
        }
    }

    /// The next line without its end. A backslash at the end of a line takes the next one with it.
    fn readLine(self: *Reader) Error![]const u8 {
        const start = self.position;
        var place = start;
        var line_count: u32 = 1;
        while (std.mem.findAnyPos(u8, self.text, place, "\\\n\r")) |stop| {
            if (self.text[stop] == '\\') {
                if (stop + 1 == self.text.len) break;
                line_count += @intFromBool(self.text[stop + 1] == '\n');
                place = stop + 2;
                continue;
            }
            const has_two = self.text[stop] == '\r' and stop + 1 < self.text.len and
                self.text[stop + 1] == '\n';
            // The other half can still come.
            if (self.text[stop] == '\r' and stop + 1 == self.text.len and !self.is_last) break;
            const line_end: LineEnd = if (has_two)
                .crlf
            else if (self.text[stop] == '\n')
                .lf
            else
                .cr;
            if (self.line_end) |known| if (known != line_end) {
                self.why = if (known.isNewline(line_end))
                    "literal newline found in data"
                else
                    "literal carriage return found in data";
                return error.InvalidCsv;
            };
            self.line_end = line_end;
            self.position = stop + 1 + @as(usize, @intFromBool(has_two));
            self.line = self.lines_ended + 1;
            self.lines_ended += line_count;
            return self.text[start..stop];
        }
        if (!self.is_last) return error.NeedsMore;
        self.position = self.text.len;
        self.line = self.lines_ended + 1;
        self.lines_ended += line_count;
        return self.text[start..];
    }

    fn endOfField(self: *const Reader, line: []const u8, start: usize) usize {
        assert(self.format.delimiter != '\\');
        var place = start;
        while (std.mem.findAnyPos(u8, line, place, &.{ '\\', self.format.delimiter })) |stop| {
            if (line[stop] == self.format.delimiter) return stop;
            place = @min(stop + 2, line.len);
        }
        return line.len;
    }

    /// `\N` is NULL before its backslash is looked at.
    fn fieldOf(self: *const Reader, arena: Allocator, raw: []const u8) Error!?[]const u8 {
        if (std.mem.eql(u8, raw, self.format.null_text)) return null;
        if (std.mem.findScalar(u8, raw, '\\') == null) return raw;
        var text: std.ArrayList(u8) = try .initCapacity(arena, raw.len);
        var i: usize = 0;
        while (i < raw.len) {
            const byte = raw[i];
            i += 1;
            if (byte != '\\' or i == raw.len) {
                text.appendAssumeCapacity(byte);
                continue;
            }
            const code = raw[i];
            i += 1;
            text.appendAssumeCapacity(switch (code) {
                'b' => 8,
                'f' => 12,
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'v' => 11,
                '0'...'7' => numberOf(raw, &i, i - 1, 8, 3),
                'x' => if (i < raw.len and std.ascii.isHex(raw[i]))
                    numberOf(raw, &i, i, 16, 2)
                else
                    'x',
                else => code,
            });
        }
        return text.items;
    }

    /// The byte with a number of up to `count` digits from `start` on. `end` gets the place behind.
    fn numberOf(raw: []const u8, end: *usize, start: usize, base: u8, count: usize) u8 {
        var number: u32 = 0;
        end.* = start;
        while (end.* < raw.len and end.* < start + count) : (end.* += 1) {
            const digit = std.fmt.charToDigit(raw[end.*], base) catch break;
            number = number * base + digit;
        }
        return @truncate(number);
    }
};

/// Null stands for NULL.
pub fn writeField(out: *Writer, format: Format, field: ?[]const u8) Writer.Error!void {
    const text = field orelse return out.writeAll(format.null_text);
    var rest = text;
    const marks = [_]u8{ '\\', '\n', '\r', '\t', 8, 11, 12, format.delimiter };
    while (std.mem.findAny(u8, rest, &marks)) |place| {
        try out.writeAll(rest[0..place]);
        try out.writeByte('\\');
        try out.writeByte(switch (rest[place]) {
            '\n' => 'n',
            '\r' => 'r',
            '\t' => 't',
            8 => 'b',
            11 => 'v',
            12 => 'f',
            else => |byte| byte,
        });
        rest = rest[place + 1 ..];
    }
    try out.writeAll(rest);
}

const testing = std.testing;

/// Compare what `Reader` reads with `expected`: fields in brackets, NULL without. The text comes in
/// two pieces, cut at each of its bytes.
fn expectRecords(expected: []const u8, text: []const u8, format: Format) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    for (0..text.len + 1) |cut| {
        var actual: Writer.Allocating = .init(arena.allocator());
        var reader: Reader = .init(text[0..cut], format);
        reader.is_last = false;
        while (true) {
            const record = reader.next(arena.allocator()) catch |err| switch (err) {
                error.NeedsMore => null,
                else => return err,
            } orelse {
                if (reader.is_last) break;
                reader.text = text;
                reader.is_last = true;
                continue;
            };
            try actual.writer.print("{d}:", .{reader.line});
            for (record) |field| {
                if (field) |value| try actual.writer.print("[{s}]", .{value});
                if (field == null) try actual.writer.writeAll("NULL");
            }
            try actual.writer.writeAll(";");
        }
        try testing.expectEqualStrings(expected, actual.written());
    }
}

test "a reader gives the fields of each line" {
    try expectRecords("", "", .{});
    try expectRecords("1:[a][b];2:[c]NULL;3:[];", "a\tb\nc\t\\N\n\n", .{});
    try expectRecords("1:[a][];2:[b][c];", "a\t\r\nb\tc", .{});
    try expectRecords("1:[a];2:[b];", "a\rb\r", .{});
    try expectRecords("1:[a\nb];3:[c];", "a\\\nb\nc\n", .{});
    try expectRecords("1:[a\tb\\n\n][ABSx];", "a\\tb\\\\n\\n\t\\101\\x42S\\x\n", .{});
    try expectRecords("1:[a|b]NULL[NULL];", "a\\|b|NULL|\\NULL", .{
        .delimiter = '|',
        .null_text = "NULL",
    });
    // Nothing behind the end counts.
    try expectRecords("1:[a];", "a\n\\.\nb\n", .{});
}

test "a reader refuses different ends of lines" {
    try testing.expectError(error.InvalidCsv, expectRecords("", "a\nb\r\n", .{}));
    try testing.expectError(error.InvalidCsv, expectRecords("", "a\r\nb\rc\n", .{}));
}

test "a field comes back as it was" {
    const texts = [_]?[]const u8{ "", null, "\\N", "a\tb\n\r\x08\x0b\x0c\\", "가|나", "\\." };
    for ([_]u8{ '\t', '|', ',' }) |delimiter| {
        const format: Format = .{ .delimiter = delimiter };
        var line: Writer.Allocating = .init(testing.allocator);
        defer line.deinit();
        for (texts, 0..) |text, i| {
            if (i > 0) try line.writer.writeByte(delimiter);
            try writeField(&line.writer, format, text);
        }
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        var reader: Reader = .init(line.written(), format);
        const record = (try reader.next(arena.allocator())).?;
        try testing.expectEqual(texts.len, record.len);
        for (texts, record) |expected, actual| {
            try testing.expectEqual(expected == null, actual == null);
            if (expected) |text| try testing.expectEqualStrings(text, actual.?);
        }
    }
}

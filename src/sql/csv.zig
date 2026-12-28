//! CSV in the way of PostgreSQL. A field without quotes that is the same as the text for NULL is
//! NULL. A field in quotes never is, and it can have delimiters, line breaks and doubled quotes.

const std = @import("std");

const schema = @import("schema.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

pub const Error = error{
    OutOfMemory,
    /// A quote has no end, or the ends of the lines are not all the same. `Reader.why` tells.
    InvalidCsv,
    /// The text ends inside a record, and it is not the last one.
    NeedsMore,
};

pub const Format = struct {
    delimiter: []const u8 = ",",
    null_text: []const u8 = "",
    quote: u8 = '"',
    /// Stands before a quote in quotes, and before itself.
    escape: u8 = '"',
    /// In a file with one column, PostgreSQL takes a line `\.` for the end.
    has_one_column: bool = false,
};

pub const Reader = struct {
    text: []const u8,
    format: Format,
    /// Whether nothing comes behind `text`.
    is_last: bool = true,
    /// For each field: whether the text for NULL is NULL in quotes too.
    force_null: []const bool = &.{},
    /// For each field: whether it is never NULL without them.
    force_not_null: []const bool = &.{},
    position: usize = 0,
    line_end: ?LineEnd = null,
    /// The line where the last record began. The first line is 1.
    line: u32 = 0,
    lines_ended: u32 = 0,
    why: []const u8 = "",

    pub const LineEnd = enum {
        lf,
        crlf,
        cr,

        /// Whether the first byte that is wrong is a newline, if lines have ended with `self`
        /// before, and now comes `other`.
        pub fn isNewline(self: LineEnd, other: LineEnd) bool {
            assert(self != other);
            return other == .lf or self == .cr;
        }
    };

    pub fn init(text: []const u8, format: Format) Reader {
        assert(format.delimiter.len > 0);
        return .{ .text = text, .format = format };
    }

    /// The fields of the next record, or null at the end. A field that is null is NULL.
    ///
    /// After `NeedsMore`, the record can be read again with the rest behind it: `text` from
    /// `position` on has its beginning.
    pub fn next(self: *Reader, arena: Allocator) Error!?[]const ?[]const u8 {
        if (self.position == self.text.len) return null;
        const before = self.*;
        const record = self.readRecord(arena) catch |err| {
            if (err == error.InvalidCsv and self.position == self.text.len and !self.is_last) {
                self.* = before;
                return error.NeedsMore;
            }
            return err;
        };
        // More of the record, or the other half of the line's end, can come.
        if (!self.is_last and self.position == self.text.len and
            self.text[self.position - 1] != '\n')
        {
            self.* = before;
            return error.NeedsMore;
        }
        return record;
    }

    fn readRecord(self: *Reader, arena: Allocator) Error![]const ?[]const u8 {
        self.line = self.lines_ended + 1;
        var fields: std.ArrayList(?[]const u8) = .empty;
        while (true) {
            const field = try self.readField(arena, fields.items.len);
            try fields.append(arena, field.text);
            if (field.is_last) return fields.items;
        }
    }

    const Field = struct { text: ?[]const u8, is_last: bool };

    fn readField(self: *Reader, arena: Allocator, place: usize) Error!Field {
        var field: std.ArrayList(u8) = .empty;
        var has_quotes = false;
        const stops = [_]u8{ self.format.delimiter[0], self.format.quote, '\n', '\r' };
        const is_last = while (self.position < self.text.len) {
            const rest = self.text[self.position..];
            if (std.mem.startsWith(u8, rest, self.format.delimiter)) {
                self.position += self.format.delimiter.len;
                break false;
            }
            if (rest[0] == self.format.quote) {
                has_quotes = true;
                try self.readQuoted(arena, &field);
                continue;
            }
            if (rest[0] == '\n' or rest[0] == '\r') {
                try self.readLineEnd();
                break true;
            }
            const length = std.mem.findAnyPos(u8, rest, 1, &stops) orelse rest.len;
            try field.appendSlice(arena, rest[0..length]);
            self.position += length;
        } else true;
        const can_be_null = if (has_quotes)
            place < self.force_null.len and self.force_null[place]
        else
            place >= self.force_not_null.len or !self.force_not_null[place];
        const is_null = can_be_null and std.mem.eql(u8, field.items, self.format.null_text);
        return .{ .text = if (is_null) null else field.items, .is_last = is_last };
    }

    fn readQuoted(self: *Reader, arena: Allocator, field: *std.ArrayList(u8)) Error!void {
        const quote = self.format.quote;
        const escape = self.format.escape;
        assert(self.text[self.position] == quote);
        self.position += 1;
        const stops = [_]u8{ quote, escape };
        while (std.mem.findAnyPos(u8, self.text, self.position, &stops)) |stop| {
            const part = self.text[self.position..stop];
            try field.appendSlice(arena, part);
            self.lines_ended += @intCast(std.mem.countScalar(u8, part, '\n'));
            self.position = stop + 1;
            const next_byte = if (stop + 1 < self.text.len) self.text[stop + 1] else null;
            const is_escaped = self.text[stop] == escape and
                (next_byte == quote or next_byte == escape);
            if (is_escaped) {
                try field.append(arena, next_byte.?);
                self.position += 1;
                continue;
            }
            if (self.text[stop] == quote) return;
            try field.append(arena, self.text[stop]); // An escape that stands before nothing.
        }
        self.position = self.text.len;
        self.why = "unterminated CSV quoted field";
        return error.InvalidCsv;
    }

    fn readLineEnd(self: *Reader) Error!void {
        const rest = self.text[self.position..];
        const line_end: LineEnd = if (rest[0] == '\n')
            .lf
        else if (std.mem.startsWith(u8, rest, "\r\n"))
            .crlf
        else
            .cr;
        // One that is different is a character of a value that has lost its quotes.
        if (self.line_end) |known| if (known != line_end) {
            const is_newline = known.isNewline(line_end);
            self.why = if (is_newline)
                "unquoted newline found in data"
            else
                "unquoted carriage return found in data";
            return error.InvalidCsv;
        };
        self.line_end = line_end;
        self.position += if (line_end == .crlf) 2 else 1;
        self.lines_ended += 1;
    }
};

/// Write a field, in quotes if it needs them. Null stands for NULL.
pub fn writeField(out: *Writer, format: Format, field: ?[]const u8) Writer.Error!void {
    const text = field orelse return out.writeAll(format.null_text);
    const marks = [_]u8{ format.quote, '\n', '\r' };
    const needs_quotes = std.mem.eql(u8, text, format.null_text) or
        std.mem.findAny(u8, text, &marks) != null or
        std.mem.find(u8, text, format.delimiter) != null or
        (format.has_one_column and std.mem.eql(u8, text, "\\."));
    if (!needs_quotes) return out.writeAll(text);
    try writeQuoted(out, format, text);
}

/// Write a field in quotes.
pub fn writeQuoted(out: *Writer, format: Format, text: []const u8) Writer.Error!void {
    const marks = [_]u8{ format.quote, format.escape };
    try out.writeByte(format.quote);
    var rest = text;
    while (std.mem.findAny(u8, rest, &marks)) |place| {
        try out.writeAll(rest[0..place]);
        try out.writeByte(format.escape);
        try out.writeByte(rest[place]);
        rest = rest[place + 1 ..];
    }
    try out.writeAll(rest);
    try out.writeByte(format.quote);
}

/// The statement that inserts a record, also into a column that is GENERATED ALWAYS AS IDENTITY.
/// The names stand in the catalog as in a statement, so a quote in them is doubled.
pub fn insertStatement(
    arena: Allocator,
    table: schema.Name,
    columns: []const []const u8,
    record: []const ?[]const u8,
) error{OutOfMemory}![]const u8 {
    assert(columns.len == record.len);
    assert(columns.len > 0);
    var sql: std.ArrayList(u8) = .empty;
    try sql.print(arena, "INSERT INTO {f} (", .{table});
    for (columns, 0..) |column, i| {
        try sql.print(arena, "{s}\"{s}\"", .{ if (i > 0) ", " else "", column });
    }
    try sql.appendSlice(arena, ") OVERRIDING SYSTEM VALUE VALUES (");
    for (record, 0..) |field, i| {
        if (i > 0) try sql.appendSlice(arena, ", ");
        // A text becomes a value of the type of the column.
        const text = field orelse {
            try sql.appendSlice(arena, "NULL");
            continue;
        };
        try sql.append(arena, '\'');
        for (text) |byte| {
            if (byte == '\'') try sql.append(arena, '\'');
            try sql.append(arena, byte);
        }
        try sql.append(arena, '\'');
    }
    try sql.append(arena, ')');
    return sql.items;
}

const testing = std.testing;

/// Compare what `Reader` reads with `expected`: fields in brackets, NULL without.
fn expectRecords(expected: []const u8, text: []const u8, format: Format) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var reader: Reader = .init(text, format);
    var actual: Writer.Allocating = .init(arena.allocator());
    while (try reader.next(arena.allocator())) |record| {
        try actual.writer.print("{d}:", .{reader.line});
        for (record) |field| {
            if (field) |value| try actual.writer.print("[{s}]", .{value});
            if (field == null) try actual.writer.writeAll("NULL");
        }
        try actual.writer.writeAll(";");
    }
    try testing.expectEqualStrings(expected, actual.written());
}

fn expectInvalid(text: []const u8) !void {
    try testing.expectError(error.InvalidCsv, expectRecords("", text, .{}));
}

test "a reader gives the fields of each record" {
    try expectRecords("", "", .{});
    try expectRecords("1:[a][b];2:[c]NULL;", "a,b\nc,\n", .{});
    try expectRecords("1:[a][b];2:[c]NULL;", "a,b\r\nc,", .{});
    try expectRecords("1:[a];2:NULL;3:[];4:[b];", "a\r\r\"\"\rb", .{});
    // Blanks belong to the value. Quotes can stand in the middle of a field.
    try expectRecords("1:[ a ][b, \"c\" d][ef];", " a ,\"b, \"\"c\"\" d\",e\"f\"\n", .{});
    try expectRecords("1:[a\nb\r\nc][1];4:[d][2];", "\"a\nb\r\nc\",1\nd,2\n", .{});
    try expectRecords("1:[a|b][c];", "a|b||c", .{ .delimiter = "||" });
    try expectRecords("1:NULL[][NULL];", "NULL,,\"NULL\"", .{ .null_text = "NULL" });
}

test "a reader refuses a quote without an end and different ends of lines" {
    try expectInvalid("\"a");
    try expectInvalid("a,\"b\"\"\n");
    try expectInvalid("a\nb\r\n");
    try expectInvalid("a\r\nb\rc\r\n");
}

test "a field has quotes only where it needs them" {
    const fields = [_]?[]const u8{ "a", null, "", "b,c", "d\"e", "f\ng", "h\r", " ", "\\.", "'" };
    const format: Format = .{ .has_one_column = true };
    var text: Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    for (fields, 0..) |field, i| {
        if (i > 0) try text.writer.writeAll(",");
        try writeField(&text.writer, format, field);
    }
    try testing.expectEqualStrings(
        "a,,\"\",\"b,c\",\"d\"\"e\",\"f\ng\",\"h\r\", ,\"\\.\",'",
        text.written(),
    );

    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var reader: Reader = .init(text.written(), format);
    try testing.expectEqualDeep(&fields, (try reader.next(arena.allocator())).?);
    try testing.expectEqual(null, try reader.next(arena.allocator()));
}

test "an INSERT for a record keeps every byte of its fields" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const sql = try insertStatement(
        arena.allocator(),
        .{ .schema = "app", .own = "my t" },
        &.{ "a", "b\"\"c", "d" },
        &.{ "O'Hara; --", null, "" },
    );
    try testing.expectEqualStrings(
        "INSERT INTO app.\"my t\" (\"a\", \"b\"\"c\", \"d\") OVERRIDING SYSTEM VALUE " ++
            "VALUES ('O''Hara; --', NULL, '')",
        sql,
    );
}

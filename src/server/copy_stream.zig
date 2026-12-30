//! COPY between a client and the database: the messages with its data, and its binary format.
//!
//! References: https://www.postgresql.org/docs/current/protocol-flow.html#PROTOCOL-COPY and
//! https://www.postgresql.org/docs/current/sql-copy.html, "Binary Format".

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const silica = @import("silica");
const AstArena = silica.ast.AstArena;
const Column = silica.typing.Column;
const Database = silica.engine.Database;
const Value = silica.executor.Value;
const value_format = @import("value.zig");
const wire = @import("wire.zig");

const signature = "PGCOPY\n\xff\r\n\x00";
/// Behind the signature, there are flags, and the size of an extension that nobody has used yet.
const header_size = signature.len + 8;
/// Stands in the place of the number of values, behind the last row.
const trailer: i16 = -1;

/// How many bytes of rows in the binary format to collect before they are written.
const piece_size = 8 * 1024 * 1024;

/// A COPY ... FROM STDIN, which gets its data in messages.
pub const Input = struct {
    upload: silica.copy.Upload,
    /// What has come in the binary format and is not written yet.
    pending: std.ArrayList(u8) = .empty,
    has_header: bool = false,
    has_trailer: bool = false,

    /// `self` must stay where it is until `close`.
    pub fn open(self: *Input, db: *Database, sql: []const u8) !void {
        self.* = .{ .upload = undefined };
        try self.upload.open(db, sql);
    }

    /// Takes back what is not finished.
    pub fn close(self: *Input) void {
        self.pending.deinit(self.upload.db.allocator);
        self.upload.close();
    }

    /// Tells the client that it can send the data.
    pub fn writeResponse(self: *const Input, writer: *Writer) Writer.Error!void {
        const columns = self.upload.prepared.columns;
        try writeCopyResponse(writer, .copy_in_response, columns.len, self.isBinary());
    }

    fn isBinary(self: *const Input) bool {
        return self.upload.prepared.stmt.options.format == .binary;
    }

    pub fn give(self: *Input, data: []const u8) !void {
        if (!self.isBinary()) return self.upload.give(data);
        try self.pending.appendSlice(self.upload.db.allocator, data);
        if (self.pending.items.len >= piece_size) try self.writeRows(false);
    }

    /// Returns how many rows are new.
    pub fn finish(self: *Input) !u64 {
        if (!self.isBinary()) return self.upload.finish(&.{});
        try self.writeRows(true);
        return self.upload.load.count;
    }

    fn writeRows(self: *Input, is_last: bool) !void {
        const db = self.upload.db;
        var arena: std.heap.ArenaAllocator = .init(db.allocator);
        defer arena.deinit();
        var decoder: Decoder = .{
            .db = db,
            .columns = self.upload.prepared.columns,
            .bytes = self.pending.items,
        };
        if (!self.has_header) self.has_header = try decoder.skipHeader();
        var rows: std.ArrayList([]const Value) = .empty;
        if (self.has_header) while (!self.has_trailer) {
            const start = decoder.position;
            const line = self.upload.load.count + rows.items.len + 1;
            const row = decoder.next(arena.allocator(), line) catch |err| switch (err) {
                error.EndOfStream => {
                    decoder.position = start;
                    break;
                },
                else => |other| return other,
            };
            try rows.append(arena.allocator(), row orelse {
                self.has_trailer = true;
                break;
            });
        };
        const has_rest = decoder.position < self.pending.items.len;
        if (is_last and !self.has_header) {
            return decoder.refuse("COPY file signature not recognized", .{});
        }
        if (is_last and has_rest and !self.has_trailer) {
            return decoder.refuse("unexpected EOF in COPY data", .{});
        }
        if (self.has_trailer and has_rest) {
            return decoder.refuse("received copy data after EOF marker", .{});
        }
        if (is_last) {
            _ = try self.upload.finish(rows.items);
        } else {
            try self.upload.giveRows(rows.items);
        }
        self.pending.replaceRangeAssumeCapacity(0, decoder.position, "");
    }
};

/// Reads rows in the binary format. `EndOfStream` stands for one that is not all there.
const Decoder = struct {
    db: *Database,
    columns: []const Column,
    bytes: []const u8,
    position: usize = 0,

    fn refuse(self: *Decoder, comptime text: []const u8, args: anytype) anyerror {
        return self.db.failAs("22P04", error.InvalidCsv, "", text, args);
    }

    fn take(self: *Decoder, count: usize) error{EndOfStream}![]const u8 {
        if (self.bytes.len - self.position < count) return error.EndOfStream;
        defer self.position += count;
        return self.bytes[self.position..][0..count];
    }

    fn takeInt(self: *Decoder, comptime T: type) error{EndOfStream}!T {
        const bytes = try self.take(@sizeOf(T));
        return std.mem.readInt(T, bytes[0..@sizeOf(T)], .big);
    }

    /// False if it is not all there.
    fn skipHeader(self: *Decoder) !bool {
        const known = @min(self.bytes.len, signature.len);
        if (!std.mem.eql(u8, self.bytes[0..known], signature[0..known])) {
            return self.refuse("COPY file signature not recognized", .{});
        }
        if (self.bytes.len < header_size) return false;
        self.position = signature.len;
        const flags = self.takeInt(u32) catch unreachable; // SAFETY: the header is there.
        // The other half of them says nothing that changes the meaning.
        if (flags >> 16 != 0) {
            return self.refuse("unrecognized critical flags in COPY file header", .{});
        }
        const extension_size = self.takeInt(u32) catch unreachable; // SAFETY: as above.
        if (extension_size > 1024 * 1024) {
            return self.refuse("invalid COPY file header (wrong length)", .{});
        }
        if (self.bytes.len < header_size + extension_size) {
            self.position = 0;
            return false;
        }
        self.position = header_size + extension_size;
        return true;
    }

    /// Null behind the last row.
    fn next(self: *Decoder, arena: Allocator, line: u64) !?[]const Value {
        const count = try self.takeInt(i16);
        if (count == trailer) return null;
        if (count != self.columns.len) {
            const text = "row field count is {d}, expected {d}";
            return self.refuse(text, .{ count, self.columns.len });
        }
        const values = try arena.alloc(Value, self.columns.len);
        for (values, self.columns) |*value, *column| {
            const size = try self.takeInt(i32);
            if (size == -1) {
                value.* = .null_value;
                continue;
            }
            if (size < 0) return self.refuse("invalid field size", .{});
            const bytes = try self.take(@intCast(size));
            const type_oid = value_format.oidOf(column.type);
            value.* = value_format.decode(arena, bytes, type_oid, .binary) catch |err| {
                self.db.detail = .{};
                const text = "incorrect binary data format in column \"{s}\"";
                if (err == error.OutOfMemory) return err;
                self.db.detail.place("COPY, line {d}, column {s}", .{ line, column.name });
                return self.db.failAs("22P03", error.InvalidValue, "", text, .{column.name});
            };
        }
        return values;
    }
};

/// Runs a COPY ... TO STDOUT and writes the messages with its rows. Returns how many there are.
pub fn writeRows(db: *Database, sql: []const u8, writer: *Writer) !u64 {
    var ast_arena: AstArena = .init(db.allocator);
    defer ast_arena.deinit();
    const arena = ast_arena.allocator();
    const prepared = try db.prepareCopy(&ast_arena, sql);
    const columns = prepared.columns;
    const options = &prepared.stmt.options;
    const is_binary = options.format == .binary;

    db.copied_text = sql;
    defer db.copied_text = null;
    errdefer db.detail.moveBy(prepared.query.start);
    var result = try db.execSQL(prepared.query.sql);
    defer result.close(db.allocator);
    const rows = result.rows orelse return error.UnexpectedRows;
    try writeCopyResponse(writer, .copy_out_response, columns.len, is_binary);

    const names = try arena.alloc([]const u8, columns.len);
    for (names, columns) |*name, *column| name.* = column.name;
    const lines: silica.copy.Lines = .{ .options = options, .names = names };
    var line: Writer.Allocating = .init(db.allocator);
    defer line.deinit();
    if (is_binary) {
        try line.writer.writeAll(signature);
        try line.writer.splatByteAll(0, 8);
    } else {
        try lines.writeHeader(&line.writer);
    }
    if (line.written().len > 0) try writeCopyData(writer, line.written());

    var scratch: std.heap.ArenaAllocator = .init(db.allocator);
    defer scratch.deinit();
    const format: value_format.Format = if (is_binary) .binary else .text;
    const fields = try arena.alloc(?[]const u8, columns.len);
    var count: u64 = 0;
    while (try rows.lend()) |next_row| : (count += 1) {
        var row = next_row;
        defer row.deinit();
        if (row.values.len != columns.len) return error.UnexpectedRows;
        _ = scratch.reset(.retain_capacity);
        line.clearRetainingCapacity();
        for (fields, row.values, columns) |*field, value, *column| {
            field.* = try value_format.encode(scratch.allocator(), value, column.type, format);
        }
        if (is_binary) {
            try writeBinaryRow(&line.writer, fields);
        } else {
            try lines.write(&line.writer, fields);
        }
        try writeCopyData(writer, line.written());
    }
    if (is_binary) try writeCopyData(writer, &std.mem.toBytes(std.mem.nativeToBig(i16, trailer)));
    try writer.writeByte(@backingInt(wire.BackendMessageType.copy_done));
    try writer.writeInt(i32, 4, .big);
    return count;
}

fn writeBinaryRow(writer: *Writer, fields: []const ?[]const u8) Writer.Error!void {
    try writer.writeInt(i16, @intCast(fields.len), .big);
    for (fields) |field| {
        const bytes = field orelse {
            try writer.writeInt(i32, -1, .big);
            continue;
        };
        try writer.writeInt(i32, @intCast(bytes.len), .big);
        try writer.writeAll(bytes);
    }
}

fn writeCopyData(writer: *Writer, data: []const u8) Writer.Error!void {
    assert(data.len > 0);
    try writer.writeByte(@backingInt(wire.BackendMessageType.copy_data));
    try writer.writeInt(i32, @intCast(4 + data.len), .big);
    try writer.writeAll(data);
}

/// CopyInResponse or CopyOutResponse. All columns have the same format.
fn writeCopyResponse(
    writer: *Writer,
    kind: wire.BackendMessageType,
    column_count: usize,
    is_binary: bool,
) Writer.Error!void {
    try writer.writeByte(@backingInt(kind));
    try writer.writeInt(i32, @intCast(4 + 1 + 2 + 2 * column_count), .big);
    try writer.writeByte(@intFromBool(is_binary));
    try writer.writeInt(i16, @intCast(column_count), .big);
    for (0..column_count) |_| try writer.writeInt(i16, @intFromBool(is_binary), .big);
}

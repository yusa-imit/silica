//! A client that speaks the protocol of the server as a driver does, only worse: some of its
//! messages and values are changed by chance. The server may refuse them. Its answers have to be
//! whole messages in the order of the protocol, and a value has to be the same in both formats.

const std = @import("std");
const silica = @import("silica");
const Connection = @import("server").Connection;
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Writer = Io.Writer;

const Format = enum(i16) { text, binary };

const Column = struct { type_oid: i32 };

/// A value in the binary format.
const Sent = struct { type_oid: i32, bytes: []const u8, sql: []const u8 };

/// So many values of the answers go back to the server.
const sent_max = 200;

const Answer = struct { kind: u8, payload: []const u8 };

const types_to_give = [_]i32{ 0, 0, 0, 16, 20, 23, 25, 701, 1043, 1082, 1114, 1184, 1700, 3802 };

pub const Driver = struct {
    /// What lives as long as the driver.
    arena: Allocator,
    random: std.Random,
    db: *silica.Database,
    conn: Connection,
    answers: Writer.Allocating,
    /// What the server has sent, for `finish`.
    sent: std.ArrayList(Sent) = .empty,
    /// The text of the last error.
    refusal: []const u8 = "",
    /// Whether there is a transaction that an error would end.
    is_in_transaction: bool = false,

    pub fn init(arena: Allocator, random: std.Random, db: *silica.Database) Driver {
        return .{
            .arena = arena,
            .random = random,
            .db = db,
            .conn = .{ .allocator = db.allocator, .db = db },
            .answers = .init(arena),
        };
    }

    pub fn deinit(self: *Driver) void {
        self.conn.deinit();
    }

    /// Sends a statement with constants for its parameters.
    pub fn send(self: *Driver, sql: []const u8, constants: []const []const u8) !void {
        if (constants.len == 0 and self.random.boolean()) return self.sendSimple(sql);
        try self.sendExtended(sql, constants);
    }

    fn sendSimple(self: *Driver, sql: []const u8) !void {
        const answers = try self.exchange('Q', &.{ sql, "\x00" });
        if (answers.len == 0) return error.NoAnswer;
        var count: ?usize = null;
        for (answers, 1..) |answer, place| switch (answer.kind) {
            'T' => count = (try readColumns(self.arena, answer.payload)).len,
            'D' => try checkRow(answer.payload, count),
            'C', 'E', 'I' => count = null,
            'N', 'S', 'A' => {},
            'Z' => if (place != answers.len) return error.WrongOrder,
            else => return error.WrongOrder,
        };
        if (answers[answers.len - 1].kind != 'Z') return error.NotReady;
    }

    fn sendExtended(self: *Driver, sql: []const u8, constants: []const []const u8) !void {
        const format: Format = if (self.random.boolean()) .binary else .text;
        defer self.answers.clearRetainingCapacity();
        const row = self.runExtended(sql, constants, format) catch |err| switch (err) {
            error.Refused => null,
            else => return err,
        };
        const ready = try self.exchange('S', &.{});
        if (ready.len == 0 or ready[ready.len - 1].kind != 'Z') return error.NotReady;
        const first = row orelse return;
        if (format == .binary) for (first.columns, first.values) |column, value| {
            const bytes = value orelse continue;
            if (self.sent.items.len == sent_max) break;
            const sent: Sent = .{ .type_oid = column.type_oid, .bytes = bytes, .sql = sql };
            try self.sent.append(self.arena, sent);
        };
    }

    const Row = struct { columns: []const Column, values: []const ?[]const u8 };

    fn runExtended(
        self: *Driver,
        sql: []const u8,
        constants: []const []const u8,
        format: Format,
    ) !?Row {
        const given = try self.arena.alloc(i32, self.random.uintAtMost(usize, constants.len));
        for (given) |*type_oid| {
            type_oid.* = types_to_give[self.random.uintLessThan(usize, types_to_give.len)];
        }
        _ = try self.expect('P', &.{ "\x00", sql, "\x00", try self.numbers(i32, given) }, "1");
        const told = try self.expect('D', &.{"S\x00"}, "tTn");
        const parameters = try readParameters(self.arena, told[0].payload);

        const values = try self.arena.alloc(?[]const u8, parameters.len);
        for (values, 0..) |*value, i| {
            const has_value = i < constants.len and self.random.uintLessThan(u8, 8) > 0;
            value.* = if (has_value) std.mem.trim(u8, constants[i], "'") else null;
        }
        _ = try self.expect('B', &try self.bindParts(&.{.text}, values, format), "2");
        const described = try self.expect('D', &.{"P\x00"}, "Tn");
        const has_rows = described[0].kind == 'T';
        const columns = try readColumns(self.arena, if (has_rows) described[0].payload else "");

        var first: ?Row = null;
        // The driver asks for one row, then for the others.
        for ([_]i32{ 1, 0 }) |rows_max| {
            const answers = try self.expect(
                'E',
                &.{ "\x00", &std.mem.toBytes(std.mem.nativeToBig(i32, rows_max)) },
                "DCIs",
            );
            for (answers) |answer| if (answer.kind == 'D') {
                try checkRow(answer.payload, if (has_rows) columns.len else null);
                if (first != null) continue;
                const own = try readRow(self.arena, answer.payload);
                first = .{ .columns = columns, .values = own };
            };
            if (answers[answers.len - 1].kind != 's') break;
        }
        return first;
    }

    /// Sends the values back, and some tables through COPY. The settings are the usual ones by then.
    pub fn finish(self: *Driver, tables: []const []const u8) !void {
        for (self.sent.items) |*sent| {
            errdefer std.debug.print("the value is from: {s}\n", .{sent.sql});
            try self.checkValue(sent.type_oid, sent.bytes);
        }
        for (tables) |name| try self.copyTable(name);
    }

    /// The bytes that the server has sent for a value come back the same, also through the text
    /// of the value. Bytes that nobody has sent are refused, or they are a value as well.
    fn checkValue(self: *Driver, type_oid: i32, bytes: []const u8) !void {
        errdefer std.debug.print(
            "of the type {d}: {x}\nthe last error: {s}\n",
            .{ type_oid, bytes, self.refusal },
        );
        const text = self.echo(type_oid, bytes, .binary, .text) catch |err| switch (err) {
            error.Refused => return if (isOnlySent(type_oid)) {} else error.OwnValueRefused,
            else => return err,
        };
        errdefer std.debug.print("the text: {s}\n", .{text});
        if (isInexact(text)) return;
        const again = self.echo(type_oid, text, .text, .binary) catch |err| switch (err) {
            error.Refused => return error.OwnTextRefused,
            else => return err,
        };
        if (!hasBlanks(type_oid) and !std.mem.eql(u8, bytes, again)) return error.OtherValue;

        for (0..4) |_| {
            const wrong = try self.damage(bytes);
            errdefer std.debug.print("changed: {x}\n", .{wrong});
            const value = self.echo(type_oid, wrong, .binary, .binary) catch |err| switch (err) {
                error.Refused => continue,
                else => return err,
            };
            const own_text = self.echo(type_oid, wrong, .binary, .text) catch |err| switch (err) {
                error.Refused => return error.OwnValueRefused,
                else => return err,
            };
            if (isInexact(own_text)) continue;
            errdefer std.debug.print("its text: {s}\n", .{own_text});
            const from_text = self.echo(type_oid, own_text, .text, .binary) catch |err| switch (err) {
                error.Refused => return error.OwnTextRefused,
                else => return err,
            };
            const is_same = std.mem.eql(u8, value, from_text);
            if (!is_same and !hasBlanks(type_oid)) return error.OtherValue;
        }
    }

    /// What COPY writes of a table makes the same rows again, in each of its formats. Data that is
    /// changed may be refused.
    pub fn copyTable(self: *Driver, name: []const u8) !void {
        for ([_][]const u8{ "text", "csv", "binary" }) |format| {
            const drop = "DROP TABLE IF EXISTS fuzz_copy";
            self.command("{s}", .{drop}) catch continue;
            const create = "CREATE TABLE fuzz_copy AS SELECT * FROM {s} WITH NO DATA";
            self.command(create, .{name}) catch continue;
            const query = try self.print("(SELECT * FROM {s} LIMIT 100)", .{name});
            const data = self.copyOut(query, format) catch |err| switch (err) {
                error.Refused => continue,
                else => return err,
            };
            errdefer std.debug.print(
                "table {s} as {s}: {x}\nthe last error: {s}\n",
                .{ name, format, data, self.refusal },
            );
            self.copyIn(format, data) catch |err| switch (err) {
                error.Refused => return error.OwnDataRefused,
                else => return err,
            };
            const again = self.copyOut("fuzz_copy", format) catch |err| switch (err) {
                error.Refused => return error.OwnDataRefused,
                else => return err,
            };
            errdefer std.debug.print("then: {x}\n", .{again});
            if (!std.mem.eql(u8, data, again)) return error.OtherData;
            for (0..4) |_| {
                self.copyIn(format, try self.damage(data)) catch |err| switch (err) {
                    error.Refused => {},
                    else => return err,
                };
            }
        }
    }

    fn print(self: *Driver, comptime text: []const u8, args: anytype) ![]const u8 {
        return std.fmt.allocPrint(self.arena, text, args);
    }

    /// Runs a statement that gives no rows.
    fn command(self: *Driver, comptime text: []const u8, args: anytype) !void {
        const sql = try self.print(text, args);
        _ = try self.expect('Q', &.{ sql, "\x00" }, "CSZ");
    }

    fn copyOut(self: *Driver, from: []const u8, format: []const u8) ![]const u8 {
        const sql = try self.print("COPY {s} TO STDOUT (FORMAT {s})\x00", .{ from, format });
        var data: std.ArrayList(u8) = .empty;
        for (try self.expect('Q', &.{sql}, "HdcCSZ")) |answer| {
            if (answer.kind == 'd') try data.appendSlice(self.arena, answer.payload);
        }
        return data.items;
    }

    /// In pieces, which can end anywhere.
    fn copyIn(self: *Driver, format: []const u8, data: []const u8) !void {
        const sql = try self.print("COPY fuzz_copy FROM STDIN (FORMAT {s})\x00", .{format});
        _ = try self.expect('Q', &.{sql}, "G");
        var answers: std.ArrayList(Answer) = .empty;
        var rest = data;
        while (rest.len > 0) {
            const length = self.random.intRangeAtMost(usize, 1, rest.len);
            try answers.appendSlice(self.arena, try self.exchange('d', &.{rest[0..length]}));
            rest = rest[length..];
        }
        try answers.appendSlice(self.arena, try self.exchange('c', &.{}));
        if (answers.items.len == 0 or answers.getLast().kind != 'Z') return error.NotReady;
        for (answers.items) |answer| if (answer.kind == 'E') return self.refuse(answer.payload);
    }

    /// `SELECT $1`, with a value in one format and the answer in another.
    fn echo(
        self: *Driver,
        type_oid: i32,
        bytes: []const u8,
        from: Format,
        to: Format,
    ) ![]const u8 {
        const value = self.runEcho(type_oid, bytes, from, to);
        _ = try self.exchange('S', &.{});
        return value;
    }

    fn runEcho(self: *Driver, type_oid: i32, bytes: []const u8, from: Format, to: Format) ![]u8 {
        const types = try self.numbers(i32, &.{type_oid});
        _ = try self.expect('P', &.{ "\x00SELECT $1\x00", types }, "1");
        _ = try self.expect('B', &try self.bindParts(&.{from}, &.{bytes}, to), "2");
        const answers = try self.expect('E', &.{ "\x00", "\x00\x00\x00\x00" }, "DC");
        if (answers[0].kind != 'D') return error.WrongOrder;
        const values = try readRow(self.arena, answers[0].payload);
        if (values.len != 1) return error.OtherColumns;
        return try self.arena.dupe(u8, values[0] orelse return error.OtherValue);
    }

    fn damage(self: *Driver, bytes: []const u8) ![]const u8 {
        var own: std.ArrayList(u8) = .empty;
        try own.appendSlice(self.arena, bytes);
        for (0..self.random.intRangeAtMost(usize, 1, 3)) |_| {
            const place = self.random.uintAtMost(usize, own.items.len);
            const has_byte = place < own.items.len;
            switch (self.random.uintLessThan(u8, 5)) {
                0 => if (has_byte) {
                    own.items[place] = self.random.int(u8);
                },
                1 => if (has_byte) {
                    own.items[place] ^= @as(u8, 1) << self.random.int(u3);
                },
                2 => if (has_byte) {
                    const edges = [_]u8{ 0, 1, 0x7f, 0x80, 0xff };
                    own.items[place] = edges[self.random.uintLessThan(usize, edges.len)];
                },
                3 => own.shrinkRetainingCapacity(place),
                else => try own.insert(self.arena, place, self.random.int(u8)),
            }
        }
        return own.items;
    }

    // ── Messages ──

    fn bindParts(
        self: *Driver,
        formats: []const Format,
        values: []const ?[]const u8,
        result: Format,
    ) ![4][]const u8 {
        var list: Writer.Allocating = .init(self.arena);
        try list.writer.writeInt(u16, @intCast(values.len), .big);
        for (values) |value| {
            const bytes = value orelse {
                try list.writer.writeInt(i32, -1, .big);
                continue;
            };
            try list.writer.writeInt(i32, @intCast(bytes.len), .big);
            try list.writer.writeAll(bytes);
        }
        const codes = try self.arena.alloc(i16, formats.len);
        for (codes, formats) |*code, format| code.* = @backingInt(format);
        const result_codes = try self.numbers(i16, &.{@backingInt(result)});
        return .{ "\x00\x00", try self.numbers(i16, codes), list.written(), result_codes };
    }

    /// A count and so many numbers.
    fn numbers(self: *Driver, comptime Int: type, list: []const Int) ![]const u8 {
        var bytes: Writer.Allocating = .init(self.arena);
        try bytes.writer.writeInt(u16, @intCast(list.len), .big);
        for (list) |number| try bytes.writer.writeInt(Int, number, .big);
        return bytes.written();
    }

    /// Takes the answers of some kinds, without the notices. `Refused`: it was an error.
    fn expect(
        self: *Driver,
        kind: u8,
        parts: []const []const u8,
        expected: []const u8,
    ) ![]const Answer {
        var answers: std.ArrayList(Answer) = .empty;
        for (try self.exchange(kind, parts)) |answer| switch (answer.kind) {
            'E' => return self.refuse(answer.payload),
            'N' => {},
            else => {
                if (std.mem.findScalar(u8, expected, answer.kind) == null) return error.WrongOrder;
                try answers.append(self.arena, answer);
            },
        };
        if (answers.items.len == 0) return error.NoAnswer;
        return answers.items;
    }

    fn refuse(self: *Driver, payload: []const u8) error{ Refused, NoText } {
        const place = std.mem.find(u8, payload, "\x00M") orelse return error.NoText;
        self.refusal = std.mem.sliceTo(payload[place + 2 ..], 0);
        return error.Refused;
    }

    fn exchange(self: *Driver, kind: u8, parts: []const []const u8) ![]const Answer {
        const payload = try std.mem.concat(self.arena, u8, parts);
        self.answers.clearRetainingCapacity();
        const goes_on = try self.conn.handleMessage(kind, payload, &self.answers.writer);
        if (!goes_on) return error.ConnectionEnded;
        var answers: std.ArrayList(Answer) = .empty;
        var reader: Io.Reader = .fixed(try self.arena.dupe(u8, self.answers.written()));
        while (reader.bufferedLen() > 0) {
            const own_kind = try reader.takeByte();
            const length = try reader.takeInt(u32, .big);
            if (length < 4) return error.WrongLength;
            const own = try reader.take(length - 4);
            try answers.append(self.arena, .{ .kind = own_kind, .payload = own });
            if (own_kind == 'Z') self.is_in_transaction = own[0] != 'I';
        }
        return answers.items;
    }
};

/// Whether it is a CHAR or an array of them. A CHAR(3) comes with blanks, and the type of a
/// parameter does not say how many it has.
fn hasBlanks(type_oid: i32) bool {
    return type_oid == 1042 or type_oid == 1014;
}

/// Whether other bytes can have the same text.
fn isInexact(text: []const u8) bool {
    return std.mem.find(u8, text, "NaN") != null;
}

/// Types whose values the server only sends, as PostgreSQL: a record, void, and unknown.
fn isOnlySent(type_oid: i32) bool {
    return switch (type_oid) {
        2249, 2278, 2287 => true,
        else => false,
    };
}

fn readParameters(arena: Allocator, payload: []const u8) ![]const i32 {
    var reader: Io.Reader = .fixed(payload);
    const types = try arena.alloc(i32, try reader.takeInt(u16, .big));
    for (types) |*type_oid| type_oid.* = try reader.takeInt(i32, .big);
    if (reader.bufferedLen() > 0) return error.WrongLength;
    return types;
}

fn readColumns(arena: Allocator, payload: []const u8) ![]const Column {
    if (payload.len == 0) return &.{};
    var reader: Io.Reader = .fixed(payload);
    const columns = try arena.alloc(Column, try reader.takeInt(u16, .big));
    for (columns) |*column| {
        _ = try reader.takeSentinel(0);
        _ = try reader.take(@sizeOf(i32) + @sizeOf(i16)); // The table and its column
        column.* = .{ .type_oid = try reader.takeInt(i32, .big) };
        _ = try reader.take(@sizeOf(i16) + @sizeOf(i32) + @sizeOf(i16));
    }
    if (reader.bufferedLen() > 0) return error.WrongLength;
    return columns;
}

fn checkRow(payload: []const u8, column_count: ?usize) !void {
    const count = std.mem.readInt(u16, payload[0..2], .big);
    if (count != column_count orelse return error.NoColumns) return error.OtherColumns;
}

fn readRow(arena: Allocator, payload: []const u8) ![]const ?[]const u8 {
    var reader: Io.Reader = .fixed(payload);
    const values = try arena.alloc(?[]const u8, try reader.takeInt(u16, .big));
    for (values) |*value| {
        const length = try reader.takeInt(i32, .big);
        value.* = if (length < 0) null else try reader.take(@intCast(length));
    }
    if (reader.bufferedLen() > 0) return error.WrongLength;
    return values;
}

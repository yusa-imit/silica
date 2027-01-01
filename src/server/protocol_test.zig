//! The extended and the simple protocol, message by message. The answers are those of PostgreSQL 16
//! to the same bytes, but for its type of small integers (int4 there, int8 here), the names of
//! columns without one, and three SQLSTATEs.
//!
//! In a transcript, each line is a message of the client: its type and then its fields.
//!
//!     Q text                    Query
//!     P name~text~types         Parse
//!     B portal~name~formats~values~formats of the result    Bind, #00ff stands for bytes, and
//!                               § is behind each value if one of them has a comma
//!     D S name, D P portal      Describe
//!     E portal~rows             Execute
//!     C S name, C P portal      Close
//!     S                         Sync
//!
//! `=>` stands before the answers since the last one: `T` has the name and the type of each column,
//! and `:b` if it is binary, `D` the values of a row, `E` a SQLSTATE, `C` the tag of a statement,
//! and `S` a setting that has changed. `..` goes on with the line before.

const std = @import("std");
const Writer = std.Io.Writer;
const allocator = std.testing.allocator;
const silica = @import("silica");
const Database = silica.engine.Database;
const Connection = @import("connection.zig").Connection;

fn expectTranscript(transcript: []const u8) !void {
    var db = try Database.open(std.testing.io, allocator, ":memory:", .{});
    defer db.close();
    var client: Client = .{
        .conn = .{ .allocator = allocator, .db = &db },
        .answers = .init(allocator),
    };
    defer client.deinit();

    var line: std.ArrayList(u8) = .empty;
    defer line.deinit(allocator);
    var lines = std.mem.splitScalar(u8, transcript, '\n');
    while (lines.next()) |first| {
        line.clearRetainingCapacity();
        try line.appendSlice(allocator, first);
        while (std.mem.startsWith(u8, lines.peek() orelse "", "..")) {
            try line.appendSlice(allocator, lines.next().?["..".len..]);
        }
        errdefer std.log.err("at the line: {s}", .{line.items});
        if (std.mem.startsWith(u8, line.items, "=> ")) {
            try client.expectAnswers(line.items["=> ".len..]);
        } else {
            try client.send(line.items);
        }
    }
}

const Client = struct {
    conn: Connection,
    answers: Writer.Allocating,
    /// The formats of the columns that the last RowDescription told.
    formats: [columns_max]i16 = @splat(0),
    /// Whether the last CopyInResponse or CopyOutResponse told the binary format.
    copies_binary: bool = false,

    const columns_max = 16;

    fn deinit(self: *Client) void {
        self.answers.deinit();
        self.conn.deinit();
    }

    fn send(self: *Client, line: []const u8) !void {
        var payload: Writer.Allocating = .init(allocator);
        defer payload.deinit();
        const writer = &payload.writer;
        const text = if (line.len > 2) line[2..] else "";
        var fields = std.mem.splitScalar(u8, text, '~');
        switch (line[0]) {
            'Q' => try writeText(writer, text),
            'P' => {
                try writeText(writer, fields.next().?);
                try writeText(writer, fields.next().?);
                try writeNumbers(i32, writer, fields.next().?);
            },
            'B' => {
                try writeText(writer, fields.next().?);
                try writeText(writer, fields.next().?);
                try writeNumbers(i16, writer, fields.next().?);
                try writeValues(writer, fields.next().?);
                try writeNumbers(i16, writer, fields.next().?);
            },
            'D', 'C' => {
                try writer.writeByte(text[0]);
                try writeText(writer, if (text.len > 2) text[2..] else "");
            },
            'E' => {
                try writeText(writer, fields.next().?);
                const rows = fields.next() orelse "0";
                try writer.writeInt(i32, try std.fmt.parseInt(i32, rows, 10), .big);
            },
            'd' => try writeCopyData(writer, text),
            'f' => try writeText(writer, text),
            else => {},
        }
        const goes_on =
            try self.conn.handleMessage(line[0], payload.written(), &self.answers.writer);
        try std.testing.expect(goes_on);
    }

    /// `^` stands for a tab, and `~` for the end of a line.
    fn writeCopyData(writer: *Writer, text: []const u8) !void {
        if (std.mem.cutPrefix(u8, text, "#")) |digits| {
            var buffer: [128]u8 = undefined;
            return writer.writeAll(try std.fmt.hexToBytes(&buffer, digits));
        }
        for (text) |byte| try writer.writeByte(switch (byte) {
            '^' => '\t',
            '~' => '\n',
            else => byte,
        });
    }

    fn writeText(writer: *Writer, text: []const u8) !void {
        try writer.writeAll(text);
        try writer.writeByte(0);
    }

    fn writeNumbers(comptime Int: type, writer: *Writer, text: []const u8) !void {
        const count = if (text.len == 0) 0 else std.mem.countScalar(u8, text, ',') + 1;
        try writer.writeInt(u16, @intCast(count), .big);
        if (count == 0) return;
        var numbers = std.mem.splitScalar(u8, text, ',');
        while (numbers.next()) |number| {
            try writer.writeInt(Int, try std.fmt.parseInt(Int, number, 10), .big);
        }
    }

    fn writeValues(writer: *Writer, text: []const u8) !void {
        const has_commas = std.mem.find(u8, text, "§") != null;
        const mark = if (has_commas) "§" else ",";
        const list = if (has_commas) std.mem.cutSuffix(u8, text, mark) orelse text else text;
        const count = if (list.len == 0) 0 else std.mem.count(u8, list, mark) + 1;
        try writer.writeInt(u16, @intCast(count), .big);
        if (count == 0) return;
        var values = std.mem.splitSequence(u8, list, mark);
        while (values.next()) |value| {
            if (std.mem.eql(u8, value, "NULL")) {
                try writer.writeInt(i32, -1, .big);
                continue;
            }
            var buffer: [32]u8 = undefined;
            const is_hex = std.mem.startsWith(u8, value, "#");
            const bytes = if (is_hex) try std.fmt.hexToBytes(&buffer, value[1..]) else value;
            try writer.writeInt(i32, @intCast(bytes.len), .big);
            try writer.writeAll(bytes);
        }
    }

    /// Takes the messages of the server so far.
    fn expectAnswers(self: *Client, expected: []const u8) !void {
        var actual: Writer.Allocating = .init(allocator);
        defer actual.deinit();
        var reader: std.Io.Reader = .fixed(self.answers.written());
        while (reader.bufferedLen() > 0) {
            if (actual.written().len > 0) try actual.writer.writeAll(" ; ");
            const message_type = try reader.takeByte();
            const length = try reader.takeInt(i32, .big);
            const payload = try reader.take(@intCast(length - 4));
            try self.printMessage(&actual.writer, message_type, payload);
        }
        try std.testing.expectEqualStrings(expected, actual.written());
        self.answers.clearRetainingCapacity();
    }

    fn printMessage(self: *Client, writer: *Writer, message_type: u8, payload: []const u8) !void {
        try writer.writeByte(message_type);
        var reader: std.Io.Reader = .fixed(payload);
        switch (message_type) {
            'Z' => try writer.print(" {s}", .{payload}),
            'C' => try writer.print(" {s}", .{payload[0 .. payload.len - 1]}),
            'S' => {
                const name = try reader.takeSentinel(0);
                try writer.print(" {s}={s}", .{ name, try reader.takeSentinel(0) });
            },
            't' => for (0..try reader.takeInt(u16, .big)) |_| {
                try writer.print(" {d}", .{try reader.takeInt(i32, .big)});
            },
            'T' => for (0..try reader.takeInt(u16, .big)) |i| {
                const name = try reader.takeSentinel(0);
                _ = try reader.take(@sizeOf(i32) + @sizeOf(i16)); // The table and its column
                const type_oid = try reader.takeInt(i32, .big);
                _ = try reader.take(@sizeOf(i16) + @sizeOf(i32)); // Size and modifier of the type
                self.formats[i] = try reader.takeInt(i16, .big);
                const mark = if (self.formats[i] == 1) ":b" else "";
                try writer.print(" {s}:{d}{s}", .{ name, type_oid, mark });
            },
            'D' => for (0..try reader.takeInt(u16, .big)) |i| {
                try writer.writeByte(if (i == 0) ' ' else '|');
                const length = try reader.takeInt(i32, .big);
                if (length == -1) {
                    try writer.writeAll("NULL");
                    continue;
                }
                const bytes = try reader.take(@intCast(length));
                if (self.formats[i] == 1) {
                    try writer.print("x{x}", .{bytes});
                } else {
                    try writer.writeAll(bytes);
                }
            },
            'A' => {
                _ = try reader.takeInt(u32, .big); // The number of the session.
                try writer.print(" {s}", .{try reader.takeSentinel(0)});
                try writer.print("={s}", .{try reader.takeSentinel(0)});
            },
            'G', 'H' => {
                self.copies_binary = try reader.takeByte() == 1;
                const count = try reader.takeInt(u16, .big);
                for (0..count) |_| {
                    const is_binary = try reader.takeInt(i16, .big) == 1;
                    try std.testing.expectEqual(self.copies_binary, is_binary);
                }
                try writer.print(" {d}{s}", .{ count, if (self.copies_binary) ":b" else "" });
            },
            'd' => if (self.copies_binary) try writer.print(" x{x}", .{payload}) else {
                try writer.writeByte(' ');
                for (payload) |byte| try writer.writeByte(switch (byte) {
                    '\t' => '^',
                    '\n' => '~',
                    else => byte,
                });
            },
            'E', 'N' => while (try reader.takeByte() != 'C') {
                _ = try reader.takeSentinel(0);
            } else {
                try writer.print(" {s}", .{try reader.takeSentinel(0)});
                while (true) switch (try reader.takeByte()) {
                    0 => return,
                    'P' => try writer.print(" at {s}", .{try reader.takeSentinel(0)}),
                    'W' => {
                        const context = try reader.takeSentinel(0);
                        const is_parameter = std.mem.find(u8, context, " parameter $") != null;
                        if (is_parameter) try writer.print(" in {s}", .{context});
                    },
                    else => _ = try reader.takeSentinel(0),
                };
            },
            else => try std.testing.expectEqual(0, payload.len),
        }
    }
};

test "values come as text or in binary" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, d DATE, ok BOOLEAN, n
        \\.. NUMERIC(10,2))
        \\=> C CREATE TABLE ; Z I
        \\Q INSERT INTO t VALUES (1, 'a', '2024-02-29', true, 1.5), (2, NULL, NULL, NULL, NULL),
        \\.. (3, '', '1999-12-31', false, -12345.67)
        \\=> C INSERT 0 3 ; Z I
        \\Q SELECT * FROM t ORDER BY id
        \\=> T id:23 name:25 d:1082 ok:16 n:1700 ; D 1|a|2024-02-29|t|1.50 ; D
        \\.. 2|NULL|NULL|NULL|NULL ; D 3||1999-12-31|f|-12345.67 ; C SELECT 3 ; Z I
        \\P ~SELECT * FROM t ORDER BY id~
        \\D S
        \\B ~~~~
        \\D P
        \\E
        \\S
        \\=> 1 ; t ; T id:23 name:25 d:1082 ok:16 n:1700 ; 2 ; T id:23 name:25 d:1082 ok:16
        \\.. n:1700 ; D 1|a|2024-02-29|t|1.50 ; D 2|NULL|NULL|NULL|NULL ; D
        \\.. 3||1999-12-31|f|-12345.67 ; C SELECT 3 ; Z I
        \\P ~SELECT * FROM t WHERE id <> $1 ORDER BY id~20
        \\D S
        \\B ~~1~#0000000000000002~1
        \\D P
        \\E
        \\S
        \\=> 1 ; t 20 ; T id:23 name:25 d:1082 ok:16 n:1700 ; 2 ; T id:23:b name:25:b d:1082:b
        \\.. ok:16:b n:1700:b ; D x00000001|x61|x00002279|x01|x000200000000000200011388 ;
        \\.. D x00000003|x|xffffffff|x00|x0003000140000002000109291a2c ; C SELECT 2 ; Z I
        \\P ~SELECT id, d FROM t WHERE id = $1~
        \\B ~~~1~0,1
        \\D P
        \\E
        \\S
        \\=> 1 ; 2 ; T id:23 d:1082:b ; D 1|x00002279 ; C SELECT 1 ; Z I
    );
}

test "a column has a type also without rows" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER, d DATE)
        \\=> C CREATE TABLE ; Z I
        \\Q SELECT * FROM t
        \\=> T id:23 d:1082 ; C SELECT 0 ; Z I
        \\Q SELECT id AS a, d, count(*) FROM t GROUP BY id, d
        \\=> T a:23 d:1082 count:20 ; C SELECT 0 ; Z I
        \\Q INSERT INTO t VALUES (NULL, NULL), (1, '2024-01-01')
        \\=> C INSERT 0 2 ; Z I
        \\Q SELECT d, id FROM t ORDER BY id DESC
        \\=> T d:1082 id:23 ; D NULL|NULL ; D 2024-01-01|1 ; C SELECT 2 ; Z I
        \\Q SELECT NULL
        \\=> T ?column?:25 ; D NULL ; C SELECT 1 ; Z I
        \\Q SELECT 1 WHERE false
        \\=> T ?column?:23 ; C SELECT 0 ; Z I
    );
}

test "the statement gives the types of its parameters" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, d DATE, r REAL, ok BOOLEAN)
        \\=> C CREATE TABLE ; Z I
        \\P a~INSERT INTO t VALUES ($1, $2, $3, $4, $5)~
        \\D S a
        \\P b~UPDATE t SET name = $1, d = $2 WHERE id = $3 OR r > $4~
        \\D S b
        \\P c~SELECT id FROM t WHERE id IN ($1, $2) AND d BETWEEN $3 AND $4 AND $5 ORDER BY id
        \\.. LIMIT $6 OFFSET $7~
        \\D S c
        \\P d~SELECT id + $1, coalesce(name, $2), CASE WHEN ok THEN d ELSE $3 END FROM t WHERE id
        \\.. = (SELECT max(id) FROM t WHERE name LIKE $4)~
        \\D S d
        \\P e~SELECT CAST($1 AS INTEGER), $2 = ANY (ARRAY[1, 2])~
        \\P f~SELECT id FROM t WHERE id = $1 OR name = $2~21,0
        \\D S f
        \\P g~DELETE FROM t WHERE id = $1 RETURNING name, d~
        \\D S g
        \\S
        \\=> 1 ; t 23 25 1082 701 16 ; n ; 1 ; t 25 1082 23 701 ; n ; 1 ; t 23 23 1082 1082 16 20
        \\.. 20 ; T id:23 ; 1 ; t 23 25 1082 25 ; T ?column?:23 coalesce:25 case:1082 ; 1 ; 1
        \\.. ; t 21 25 ; T id:23 ; 1 ; t 23 ; T name:25 d:1082 ; Z I
    );
}

test "a document that rows are made from is JSON" {
    try expectTranscript(
        \\P a~SELECT * FROM jsonb_to_recordset($1) AS t (id INTEGER, name TEXT)~
        \\D S a
        \\B ~a~~[{"id":7}]~
        \\E
        \\P b~SELECT json_array_elements_text($1)~
        \\D S b
        \\S
        \\=> 1 ; t 3802 ; T id:23 name:25 ; 2 ; D 7|NULL ; C SELECT 1 ; 1 ; t 114 ;
        \\.. T json_array_elements_text:25 ; Z I
    );
}

test "addresses and networks have the bytes of PostgreSQL" {
    try expectTranscript(
        \\P a~SELECT $1::inet AS i, $2::cidr AS n~
        \\D S a
        \\B ~a~~10.0.0.1,2001:db8::/32~1
        \\D P
        \\E
        \\B ~a~1,1~#02180004c0a80105,#03200110ffff0000000000000000000000000000~0
        \\D P
        \\E
        \\S
        \\=> 1 ; t 869 650 ; T i:869 n:650 ; 2 ; T i:869:b n:650:b ;
        \\.. D x022000040a000001|x0320011020010db8000000000000000000000000 ; C SELECT 1 ; 2 ;
        \\.. T i:869 n:650 ; D 192.168.1.5/24|ffff::/32 ; C SELECT 1 ; Z I
        \\B ~a~1,1~#02210004c0a80105,#02000004c0a80105~0
        \\S
        \\=> E 22P03 in unnamed portal parameter $1 ; Z I
        \\B ~a~1,1~#02200004c0a80105,#02000004c0a80105~0
        \\S
        \\=> E 22P03 in unnamed portal parameter $2 ; Z I
        \\P ~SELECT id FROM (VALUES (1, inet '10.0.0.1')) t(id, ip) WHERE ip << $1~
        \\D S
        \\B ~~~10.0.0.0/8~
        \\E
        \\P ~SELECT ip - $1 AS d, ip + $2 AS s FROM (VALUES (inet '10.0.0.9')) t(ip)~
        \\D S
        \\B ~~~10.0.0.1,5~
        \\E
        \\S
        \\=> 1 ; t 869 ; T id:23 ; 2 ; D 1 ; C SELECT 1 ; 1 ; t 869 20 ; T d:20 s:869 ; 2 ;
        \\.. D 8|10.0.0.14 ; C SELECT 1 ; Z I
    );
}

test "a path into JSON has the bytes of PostgreSQL" {
    try expectTranscript(
        \\P a~SELECT jsonb '{"a": [1, 5]}' @? $1 AS e, jsonb '[1]' @@ $2 AS m, $3::jsonpath AS p~
        \\D S a
        \\B ~a~~$.a[*],$ == 1,$ . b ? (@ > 1)~1
        \\D P
        \\E
        \\B ~a~1,1,1~#0124,#0124203d3d2036,#01242e61~0
        \\D P
        \\E
        \\S
        \\=> 1 ; t 4072 4072 4072 ; T e:16 m:16 p:4072 ; 2 ; T e:16:b m:16:b p:4072:b ;
        \\.. D x01|x01|x01242e2262223f2840203e203129 ; C SELECT 1 ; 2 ;
        \\.. T e:16 m:16 p:4072 ; D t|f|$."a" ; C SELECT 1 ; Z I
        \\B ~a~~$,$,$.~
        \\S
        \\=> E 42601 in unnamed portal parameter $3 = '...' ; Z I
        \\P ~SELECT jsonb_path_query_array('{"a": [1, 5]}', $1, $2, $3) AS q~
        \\D S
        \\B ~~~$.a[*] ? (@ > $m),{"m":3},f~
        \\E
        \\S
        \\=> 1 ; t 4072 3802 16 ; T q:3802 ; 2 ; D [5] ; C SELECT 1 ; Z I
        \\Q SELECT ARRAY['$', '$.b']::jsonpath[] AS a
        \\=> T a:4073 ; D {$,"$.\"b\""} ; C SELECT 1 ; Z I
    );
}

test "a text without case is a text for a client" {
    try expectTranscript(
        \\Q CREATE EXTENSION citext
        \\=> C CREATE EXTENSION ; Z I
        \\Q CREATE TABLE t (id INTEGER, mail CITEXT, tags CITEXT[])
        \\=> C CREATE TABLE ; Z I
        \\P ~INSERT INTO t VALUES (1, $1, $2)~
        \\D S
        \\B ~~~Kim@a.b,{X}~
        \\E
        \\S
        \\=> 1 ; t 25 1009 ; n ; 2 ; C INSERT 0 1 ; Z I
        \\P ~SELECT mail, tags FROM t WHERE mail = $1 AND $2 = ANY (tags)~
        \\D S
        \\B ~~~KIM@A.B,x~
        \\E
        \\B ~~~nobody,x~
        \\E
        \\S
        \\=> 1 ; t 25 25 ; T mail:25 tags:1009 ; 2 ; D Kim@a.b|{X} ; C SELECT 1 ; 2 ;
        \\.. C SELECT 0 ; Z I
    );
}

test "text is not taken for a number or for NULL" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER, name TEXT)
        \\=> C CREATE TABLE ; Z I
        \\P ~INSERT INTO t VALUES ($1, $2)~
        \\B ~~~1,007~
        \\E
        \\B ~~~2,null~
        \\E
        \\B ~~~3,NULL~
        \\E
        \\B ~~~4,~
        \\E
        \\B ~~~0005,true~
        \\E
        \\S
        \\=> 1 ; 2 ; C INSERT 0 1 ; 2 ; C INSERT 0 1 ; 2 ; C INSERT 0 1 ; 2 ; C INSERT 0 1 ; 2 ;
        \\.. C INSERT 0 1 ; Z I
        \\Q SELECT id, name, name IS NULL FROM t ORDER BY id
        \\=> T id:23 name:25 ?column?:16 ; D 1|007|f ; D 2|null|f ; D 3|NULL|t ; D 4||f ; D
        \\.. 5|true|f ; C SELECT 5 ; Z I
    );
}

test "an error has the place of the mistake in the text of the client" {
    try expectTranscript(
        \\Q SELECT nme
        \\=> E 42703 at 8 ; Z I
        \\Q SELECT 1; SELECT nme
        \\=> T ?column?:23 ; D 1 ; C SELECT 1 ; E 42703 at 18 ; Z I
        \\Q SELECT '한글', nme
        \\=> E 42703 at 14 ; Z I
        \\Q SELECT 1 FORM t
        \\=> E 42601 at 15 ; Z I
        \\Q SELECT 1/0
        \\=> E 22012 ; Z I
        \\P ~SELECT  nme~
        \\S
        \\=> E 42703 at 9 ; Z I
    );
}

test "an error in a parameter says which one it is" {
    try expectTranscript(
        \\P ~SELECT $1::INTEGER, $2::DATE~
        \\B ~~~1,2024-13-01~
        \\S
        \\=> 1 ; E 22008 in unnamed portal parameter $2 = '...' ; Z I
        \\P s~SELECT $1::INTEGER, $2::UUID~
        \\B p~s~0,1~x,#00~
        \\S
        \\=> 1 ; E 22P02 in portal "p" parameter $1 = '...' ; Z I
        \\B p~s~0,1~1,#00~
        \\S
        \\=> E 22P03 in portal "p" parameter $2 ; Z I
    );
}

test "nothing runs after an error until Sync" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY)
        \\=> C CREATE TABLE ; Z I
        \\P ~INSERT INTO t VALUES ($1)~
        \\B ~~~1~
        \\E
        \\S
        \\=> 1 ; 2 ; C INSERT 0 1 ; Z I
        \\P ~INSERT INTO t VALUES ($1)~
        \\B ~~~x~
        \\E
        \\P ~INSERT INTO t VALUES (5)~
        \\B ~~~~
        \\E
        \\S
        \\=> 1 ; E 22P02 in unnamed portal parameter $1 = '...' ; Z I
        \\P ~SELECT * FROM nothing~
        \\B ~~~~
        \\D P
        \\E
        \\S
        \\=> E 42P01 at 15 ; Z I
        \\P ~INSERT INTO t VALUES ($1)~
        \\B ~~~6,7~
        \\E
        \\S
        \\=> 1 ; E 07001 ; Z I
        \\B ~unknown~~~
        \\S
        \\=> E 26000 ; Z I
        \\E unknown
        \\S
        \\=> E 34000 ; Z I
        \\Q SELECT * FROM t
        \\=> T id:23 ; D 1 ; C SELECT 1 ; Z I
    );
}

test "statements up to Sync are one transaction" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY)
        \\=> C CREATE TABLE ; Z I
        \\P ~INSERT INTO t VALUES ($1)~
        \\B ~~~1~
        \\E
        \\B ~~~2~
        \\E
        \\B ~~~1~
        \\E
        \\B ~~~3~
        \\E
        \\S
        \\=> 1 ; 2 ; C INSERT 0 1 ; 2 ; C INSERT 0 1 ; 2 ; E 23505 ; Z I
        \\Q SELECT * FROM t
        \\=> T id:23 ; C SELECT 0 ; Z I
        \\P ~INSERT INTO t VALUES ($1)~
        \\B ~~~1~
        \\E
        \\B ~~~2~
        \\E
        \\S
        \\=> 1 ; 2 ; C INSERT 0 1 ; 2 ; C INSERT 0 1 ; Z I
        \\Q SELECT * FROM t ORDER BY id
        \\=> T id:23 ; D 1 ; D 2 ; C SELECT 2 ; Z I
        \\P ~INSERT INTO t VALUES ($1)~
        \\B ~~~3~
        \\E
        \\P ~BEGIN~
        \\B ~~~~
        \\E
        \\S
        \\=> 1 ; 2 ; C INSERT 0 1 ; 1 ; 2 ; C BEGIN ; Z T
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\Q SELECT * FROM t ORDER BY id
        \\=> T id:23 ; D 1 ; D 2 ; C SELECT 2 ; Z I
        \\Q BEGIN
        \\=> C BEGIN ; Z T
        \\P ~INSERT INTO t VALUES ($1)~
        \\B ~~~4~
        \\E
        \\S
        \\=> 1 ; 2 ; C INSERT 0 1 ; Z T
        \\Q SELECT count(*) FROM t
        \\=> T count:20 ; D 3 ; C SELECT 1 ; Z T
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\Q SELECT count(*) FROM t
        \\=> T count:20 ; D 2 ; C SELECT 1 ; Z I
    );
}

test "Execute gives as many rows as it is asked for" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY)
        \\=> C CREATE TABLE ; Z I
        \\Q INSERT INTO t VALUES (1), (2), (3), (4), (5)
        \\=> C INSERT 0 5 ; Z I
        \\P s~SELECT id FROM t ORDER BY id~
        \\B p~s~~~
        \\E p~2
        \\E p~2
        \\E p~2
        \\E p~2
        \\S
        \\=> 1 ; 2 ; D 1 ; D 2 ; s ; D 3 ; D 4 ; s ; D 5 ; C SELECT 1 ; C SELECT 0 ; Z I
        \\E p
        \\S
        \\=> E 34000 ; Z I
        \\Q BEGIN
        \\=> C BEGIN ; Z T
        \\B p~s~~~
        \\E p~3
        \\S
        \\=> 2 ; D 1 ; D 2 ; D 3 ; s ; Z T
        \\E p~1
        \\S
        \\=> D 4 ; s ; Z T
        \\E p
        \\S
        \\=> D 5 ; C SELECT 1 ; Z T
        \\Q COMMIT
        \\=> C COMMIT ; Z I
        \\E p
        \\S
        \\=> E 34000 ; Z I
    );
}

test "tags tell how many rows a statement changed" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)
        \\=> C CREATE TABLE ; Z I
        \\Q INSERT INTO t VALUES (1, 1), (2, 2), (3, 3)
        \\=> C INSERT 0 3 ; Z I
        \\Q INSERT INTO t VALUES (1, 9), (4, 4) ON CONFLICT (id) DO NOTHING
        \\=> C INSERT 0 1 ; Z I
        \\Q UPDATE t SET x = 0 WHERE id > 2
        \\=> C UPDATE 2 ; Z I
        \\Q UPDATE t SET x = 0 WHERE id > 9
        \\=> C UPDATE 0 ; Z I
        \\Q DELETE FROM t WHERE id = 1 RETURNING id, x
        \\=> T id:23 x:23 ; D 1|1 ; C DELETE 1 ; Z I
        \\Q SELECT * FROM t
        \\=> T id:23 x:23 ; D 2|2 ; D 3|0 ; D 4|0 ; C SELECT 3 ; Z I
        \\Q MERGE INTO t USING (VALUES (2), (9)) AS s (id) ON t.id = s.id WHEN MATCHED THEN
        \\.. DELETE WHEN NOT MATCHED THEN INSERT (id) VALUES (s.id)
        \\=> C MERGE 2 ; Z I
        \\Q BEGIN
        \\=> C BEGIN ; Z T
        \\Q BEGIN
        \\=> N 25001 ; C BEGIN ; Z T
        \\Q SAVEPOINT a
        \\=> C SAVEPOINT ; Z T
        \\Q ROLLBACK TO SAVEPOINT a
        \\=> C ROLLBACK ; Z T
        \\Q COMMIT
        \\=> C COMMIT ; Z I
        \\Q COMMIT
        \\=> N 25P01 ; C COMMIT ; Z I
        \\Q ROLLBACK
        \\=> N 25P01 ; C ROLLBACK ; Z I
        \\Q SELECT 1; SELECT 'x' AS b
        \\=> T ?column?:23 ; D 1 ; C SELECT 1 ; T b:25 ; D x ; C SELECT 1 ; Z I
        \\Q SELECT 1; SELECT 1 / 0; SELECT 2
        \\=> T ?column?:23 ; D 1 ; C SELECT 1 ; E 22012 ; Z I
        \\Q
        \\=> I ; Z I
        \\P ~~
        \\B ~~~~
        \\D P
        \\E
        \\S
        \\=> 1 ; 2 ; n ; I ; Z I
    );
}

test "the statement behind WITH has the tag" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)
        \\=> C CREATE TABLE ; Z I
        \\Q WITH q (a) AS (VALUES (1), (2)) INSERT INTO t SELECT a, a FROM q
        \\=> C INSERT 0 2 ; Z I
        \\Q WITH q AS (SELECT 2 AS a) UPDATE t SET x = 0 FROM q WHERE id >= a RETURNING id
        \\=> T id:23 ; D 2 ; C UPDATE 1 ; Z I
        \\Q WITH q AS (INSERT INTO t VALUES (3, 3), (4, 4) RETURNING id) SELECT max(id) FROM q
        \\=> T max:23 ; D 4 ; C SELECT 1 ; Z I
        \\Q WITH q AS (DELETE FROM t WHERE id = 4 RETURNING *) SELECT 1 FROM t LIMIT 0 FOR UPDATE
        \\=> T ?column?:23 ; C SELECT 0 ; Z I
        \\Q WITH q AS (SELECT 3 AS a) (SELECT a FROM q) FOR UPDATE
        \\=> T a:23 ; D 3 ; C SELECT 1 ; Z I
        \\Q WITH q AS (SELECT 3 AS a) MERGE INTO t USING q ON a = id WHEN MATCHED THEN DELETE
        \\=> C MERGE 1 ; Z I
        \\P ~WITH q AS (DELETE FROM t WHERE id = $1 RETURNING x) DELETE FROM t USING q RETURNING 1~
        \\B ~~~1~
        \\D P
        \\E
        \\S
        \\=> 1 ; 2 ; T ?column?:23 ; D 1 ; C DELETE 1 ; Z I
        \\Q VALUES (1), (2)
        \\=> T column1:23 ; D 1 ; D 2 ; C SELECT 2 ; Z I
        \\Q TABLE t
        \\=> T id:23 x:23 ; C SELECT 0 ; Z I
    );
}

test "a client gets the rows of RETURNING of a MERGE" {
    try expectTranscript(
        \\Q CREATE TABLE t AS SELECT 1 AS id, 'a' AS x; CREATE TABLE s AS SELECT 1 AS k
        \\=> C SELECT 1 ; C SELECT 1 ; Z I
        \\P ~MERGE INTO t USING s ON id = k WHEN MATCHED THEN DELETE RETURNING merge_action(), *~
        \\B ~~~~
        \\D P
        \\E
        \\S
        \\=> 1 ; 2 ; T merge_action:25 k:23 id:23 x:25 ; D DELETE|1|1|a ; C MERGE 1 ; Z I
    );
}

test "names of statements and portals" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY)
        \\=> C CREATE TABLE ; Z I
        \\P a~SELECT 1~
        \\P a~SELECT 2~
        \\S
        \\=> 1 ; E 42P05 ; Z I
        \\P b~SELECT 2~
        \\C S b
        \\B ~b~~~
        \\S
        \\=> 1 ; 3 ; E 26000 ; Z I
        \\B p~a~~~
        \\B p~a~~~
        \\S
        \\=> 2 ; E 42P03 ; Z I
        \\C P nothing
        \\C S nothing
        \\S
        \\=> 3 ; 3 ; Z I
        \\Q DEALLOCATE a
        \\=> C DEALLOCATE ; Z I
        \\B ~a~~~
        \\S
        \\=> E 26000 ; Z I
        \\P a~SELECT 3 AS x~
        \\B ~a~~~
        \\D P
        \\E
        \\S
        \\=> 1 ; 2 ; T x:23 ; D 3 ; C SELECT 1 ; Z I
        \\Q DEALLOCATE nothing
        \\=> E 26000 ; Z I
        \\Q DEALLOCATE PREPARE ALL
        \\=> C DEALLOCATE ALL ; Z I
        \\P a~SELECT 1; SELECT 2~
        \\S
        \\=> E 42601 at 11 ; Z I
        \\B ~a~~~7
        \\S
        \\=> E 26000 ; Z I
    );
}

test "the last format counts for all columns, and an unknown one for none" {
    try expectTranscript(
        \\P ~SELECT 1 = 1, 'a', $1, CAST('2024-01-01' AS DATE)~25
        \\B ~~0~x~1
        \\D P
        \\E
        \\S
        \\=> 1 ; 2 ; T ?column?:16:b ?column?:25:b ?column?:25:b date:1082:b ; D
        \\.. x01|x61|x78|x0000223e ; C SELECT 1 ; Z I
        \\B ~~~x~0,1
        \\E
        \\S
        \\=> E 08P01 ; Z I
        \\B ~~5~x~
        \\E
        \\S
        \\=> E 08P01 ; Z I
    );
}

test "a portal changes rows only once" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER)
        \\=> C CREATE TABLE ; Z I
        \\P ~INSERT INTO t VALUES ($1)~
        \\B p~~~1~
        \\E p
        \\S
        \\=> 1 ; 2 ; C INSERT 0 1 ; Z I
        \\Q SELECT * FROM t
        \\=> T id:23 ; D 1 ; C SELECT 1 ; Z I
        \\P ~INSERT INTO t VALUES ($1)~
        \\B p~~~2~
        \\E p
        \\E p
        \\S
        \\=> 1 ; 2 ; C INSERT 0 1 ; E 55000 ; Z I
        \\P ~INSERT INTO t VALUES (3), (4) RETURNING id~
        \\B p~~~~
        \\E p~1
        \\E p~2
        \\E p
        \\S
        \\=> 1 ; 2 ; D 3 ; s ; D 4 ; C INSERT 0 1 ; C INSERT 0 0 ; Z I
        \\Q SELECT * FROM t ORDER BY id
        \\=> T id:23 ; D 1 ; D 3 ; D 4 ; C SELECT 3 ; Z I
        \\P ~SELECT 'a'~
        \\B p~~~~
        \\E p~1
        \\E p~1
        \\E p
        \\D P p
        \\S
        \\=> 1 ; 2 ; D a ; s ; C SELECT 0 ; C SELECT 0 ; T ?column?:25 ; Z I
    );
}

test "a transaction that the client begins outlives Sync" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER)
        \\=> C CREATE TABLE ; Z I
        \\P ~BEGIN~
        \\B ~~~~
        \\E
        \\P ~INSERT INTO t VALUES (1)~
        \\B ~~~~
        \\E
        \\S
        \\=> 1 ; 2 ; C BEGIN ; 1 ; 2 ; C INSERT 0 1 ; Z T
        \\Q SELECT * FROM t
        \\=> T id:23 ; D 1 ; C SELECT 1 ; Z T
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\Q SELECT * FROM t
        \\=> T id:23 ; C SELECT 0 ; Z I
        \\P ~INSERT INTO t VALUES (2)~
        \\B ~~~~
        \\E
        \\P ~BEGIN~
        \\B ~~~~
        \\E
        \\S
        \\=> 1 ; 2 ; C INSERT 0 1 ; 1 ; 2 ; C BEGIN ; Z T
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\Q SELECT * FROM t
        \\=> T id:23 ; C SELECT 0 ; Z I
        \\E
        \\S
        \\=> E 34000 ; Z I
        \\D S
        \\D P
        \\S
        \\=> E 26000 ; Z I
    );
}

test "a statement that fails ends what its transaction can do" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY)
        \\=> C CREATE TABLE ; Z I
        \\Q BEGIN
        \\=> C BEGIN ; Z T
        \\Q INSERT INTO t VALUES (1)
        \\=> C INSERT 0 1 ; Z T
        \\Q INSERT INTO t VALUES (1)
        \\=> E 23505 ; Z E
        \\Q INSERT INTO t VALUES (2)
        \\=> E 25P02 ; Z E
        \\Q SELECT * FROM t
        \\=> E 25P02 ; Z E
        \\Q BEGIN
        \\=> E 25P02 ; Z E
        \\Q SAVEPOINT a
        \\=> E 25P02 ; Z E
        \\Q ROLLBACK TO SAVEPOINT a
        \\=> E 3B001 ; Z E
        \\Q COMMIT
        \\=> C ROLLBACK ; Z I
        \\Q SELECT * FROM t
        \\=> T id:23 ; C SELECT 0 ; Z I
        \\Q BEGIN
        \\=> C BEGIN ; Z T
        \\Q SELECT 1 / 0
        \\=> E 22012 ; Z E
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\Q SELECT count(*) FROM t
        \\=> T count:20 ; D 0 ; C SELECT 1 ; Z I
        \\Q BEGIN; INSERT INTO t VALUES (3); SELECT 1 / 0; COMMIT
        \\=> C BEGIN ; C INSERT 0 1 ; E 22012 ; Z E
        \\Q SELECT * FROM t
        \\=> E 25P02 ; Z E
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\Q SELECT count(*) FROM t
        \\=> T count:20 ; D 0 ; C SELECT 1 ; Z I
        \\Q BEGIN; SELECT 1 / 0
        \\=> C BEGIN ; E 22012 ; Z E
        \\Q COMMIT; INSERT INTO t VALUES (9)
        \\=> C ROLLBACK ; C INSERT 0 1 ; Z I
        \\Q DELETE FROM t
        \\=> C DELETE 1 ; Z I
    );
}

test "a savepoint is a way back after an error" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY)
        \\=> C CREATE TABLE ; Z I
        \\Q BEGIN
        \\=> C BEGIN ; Z T
        \\Q INSERT INTO t VALUES (1)
        \\=> C INSERT 0 1 ; Z T
        \\Q SAVEPOINT a
        \\=> C SAVEPOINT ; Z T
        \\Q INSERT INTO t VALUES (2)
        \\=> C INSERT 0 1 ; Z T
        \\Q INSERT INTO t VALUES (1)
        \\=> E 23505 ; Z E
        \\Q SELECT * FROM t
        \\=> E 25P02 ; Z E
        \\Q RELEASE SAVEPOINT a
        \\=> E 25P02 ; Z E
        \\Q ROLLBACK TO SAVEPOINT b
        \\=> E 3B001 ; Z E
        \\Q ROLLBACK TO SAVEPOINT a
        \\=> C ROLLBACK ; Z T
        \\Q SELECT * FROM t
        \\=> T id:23 ; D 1 ; C SELECT 1 ; Z T
        \\Q INSERT INTO t VALUES (3)
        \\=> C INSERT 0 1 ; Z T
        \\Q COMMIT
        \\=> C COMMIT ; Z I
        \\Q SELECT * FROM t ORDER BY id
        \\=> T id:23 ; D 1 ; D 3 ; C SELECT 2 ; Z I
    );
}

test "an error in the extended protocol ends a transaction too" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY)
        \\=> C CREATE TABLE ; Z I
        \\P i~INSERT INTO t VALUES ($1)~
        \\P c~COMMIT~
        \\P s~SELECT * FROM t~
        \\S
        \\=> 1 ; 1 ; 1 ; Z I
        \\Q BEGIN
        \\=> C BEGIN ; Z T
        \\B ~i~~1~
        \\E
        \\B ~i~~1~
        \\E
        \\B ~i~~2~
        \\E
        \\S
        \\=> 2 ; C INSERT 0 1 ; 2 ; E 23505 ; Z E
        \\B ~i~~2~
        \\E
        \\S
        \\=> E 25P02 ; Z E
        \\P ~SELECT 1~
        \\S
        \\=> E 25P02 ; Z E
        \\B ~s~~~
        \\D P
        \\E
        \\S
        \\=> E 25P02 ; Z E
        \\D S i
        \\S
        \\=> t 23 ; n ; Z E
        \\B ~c~~~
        \\E
        \\S
        \\=> 2 ; C ROLLBACK ; Z I
        \\Q SELECT * FROM t
        \\=> T id:23 ; C SELECT 0 ; Z I
        \\Q BEGIN
        \\=> C BEGIN ; Z T
        \\B ~unknown~~~
        \\S
        \\=> E 26000 ; Z E
        \\P ~ROLLBACK~
        \\B ~~~~
        \\E
        \\S
        \\=> 1 ; 2 ; C ROLLBACK ; Z I
        \\Q SELECT * FROM t
        \\=> T id:23 ; C SELECT 0 ; Z I
        \\Q BEGIN
        \\=> C BEGIN ; Z T
        \\B ~i~~7~
        \\E
        \\P ~SAVEPOINT a~
        \\B ~~~~
        \\E
        \\B ~i~~7~
        \\E
        \\S
        \\=> 2 ; C INSERT 0 1 ; 1 ; 2 ; C SAVEPOINT ; 2 ; E 23505 ; Z E
        \\P ~ROLLBACK TO SAVEPOINT a~
        \\B ~~~~
        \\E
        \\B ~i~~8~
        \\E
        \\B ~c~~~
        \\E
        \\S
        \\=> 1 ; 2 ; C ROLLBACK ; 2 ; C INSERT 0 1 ; 2 ; C COMMIT ; Z I
        \\Q SELECT * FROM t ORDER BY id
        \\=> T id:23 ; D 7 ; D 8 ; C SELECT 2 ; Z I
    );
}

test "AND CHAIN begins the next transaction at once" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INT)
        \\=> C CREATE TABLE ; Z I
        \\Q COMMIT AND CHAIN
        \\=> E 25P01 ; Z I
        \\Q BEGIN ISOLATION LEVEL SERIALIZABLE; INSERT INTO t VALUES (1); COMMIT AND CHAIN
        \\=> C BEGIN ; C INSERT 0 1 ; C COMMIT ; Z T
        \\Q INSERT INTO t VALUES (2); SELECT 1 / 0
        \\=> C INSERT 0 1 ; E 22012 ; Z E
        \\Q COMMIT AND CHAIN
        \\=> C ROLLBACK ; Z T
        \\Q SHOW transaction_isolation
        \\=> T transaction_isolation:25 ; D serializable ; C SHOW ; Z T
        \\Q SELECT 1 / 0
        \\=> E 22012 ; Z E
        \\Q ROLLBACK AND CHAIN
        \\=> C ROLLBACK ; Z T
        \\Q INSERT INTO t VALUES (3); SELECT 1 / 0
        \\=> C INSERT 0 1 ; E 22012 ; Z E
        \\P ~COMMIT AND CHAIN~
        \\B ~~~~
        \\E
        \\S
        \\=> 1 ; 2 ; C ROLLBACK ; Z T
        \\Q COMMIT
        \\=> C COMMIT ; Z I
        \\P ~INSERT INTO t VALUES (4)~
        \\B ~~~~
        \\E
        \\P ~COMMIT AND CHAIN~
        \\B ~~~~
        \\E
        \\S
        \\=> 1 ; 2 ; C INSERT 0 1 ; 1 ; 2 ; E 25P01 ; Z I
        \\Q SELECT * FROM t
        \\=> T id:23 ; D 1 ; C SELECT 1 ; Z I
    );
}

test "BEGIN, COMMIT and savepoints among the statements of one message" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INT)
        \\=> C CREATE TABLE ; Z I
        \\Q INSERT INTO t VALUES (1); COMMIT; INSERT INTO t VALUES (2); SELECT 1 / 0
        \\=> C INSERT 0 1 ; N 25P01 ; C COMMIT ; C INSERT 0 1 ; E 22012 ; Z I
        \\Q INSERT INTO t VALUES (3); ROLLBACK; INSERT INTO t VALUES (4)
        \\=> C INSERT 0 1 ; N 25P01 ; C ROLLBACK ; C INSERT 0 1 ; Z I
        \\Q INSERT INTO t VALUES (5); BEGIN READ ONLY; SHOW transaction_read_only
        \\=> C INSERT 0 1 ; C BEGIN ; T transaction_read_only:25 ; D on ; C SHOW ; Z T
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\Q INSERT INTO t VALUES (6); BEGIN; SAVEPOINT a; INSERT INTO t VALUES (7)
        \\=> C INSERT 0 1 ; C BEGIN ; C SAVEPOINT ; C INSERT 0 1 ; Z T
        \\Q ROLLBACK TO a; COMMIT
        \\=> C ROLLBACK ; C COMMIT ; Z I
        \\Q INSERT INTO t VALUES (8); BEGIN ISOLATION LEVEL SERIALIZABLE
        \\=> C INSERT 0 1 ; E 25001 ; Z I
        \\Q INSERT INTO t VALUES (9); SAVEPOINT a
        \\=> C INSERT 0 1 ; E 25P01 ; Z I
        \\Q INSERT INTO t VALUES (10); COMMIT AND CHAIN
        \\=> C INSERT 0 1 ; E 25P01 ; Z I
        \\Q ROLLBACK TO a
        \\=> E 25P01 ; Z I
        \\Q RELEASE a
        \\=> E 25P01 ; Z I
        \\Q SELECT id FROM t ORDER BY id
        \\=> T id:23 ; D 1 ; D 4 ; D 6 ; C SELECT 3 ; Z I
        \\Q BEGIN; ROLLBACK TO b
        \\=> C BEGIN ; E 3B001 ; Z E
        \\Q COMMIT
        \\=> C ROLLBACK ; Z I
    );
}

test "the statements that begin and end a transaction have several names" {
    try expectTranscript(
        \\Q START TRANSACTION ISOLATION LEVEL SERIALIZABLE, READ ONLY
        \\=> C START TRANSACTION ; Z T
        \\Q SHOW transaction_isolation
        \\=> T transaction_isolation:25 ; D serializable ; C SHOW ; Z T
        \\Q SHOW transaction_read_only
        \\=> T transaction_read_only:25 ; D on ; C SHOW ; Z T
        \\Q CREATE TABLE t (id INTEGER)
        \\=> E 25006 ; Z E
        \\Q SHOW transaction_read_only
        \\=> E 25P02 ; Z E
        \\Q ABORT WORK
        \\=> C ROLLBACK ; Z I
        \\Q BEGIN TRANSACTION READ WRITE ISOLATION LEVEL REPEATABLE READ
        \\=> C BEGIN ; Z T
        \\Q END
        \\=> C COMMIT ; Z I
        \\Q BEGIN; END WORK
        \\=> C BEGIN ; C COMMIT ; Z I
        \\Q END
        \\=> N 25P01 ; C COMMIT ; Z I
        \\Q SET TRANSACTION READ ONLY
        \\=> N 25P01 ; C SET ; Z I
        \\P ~START TRANSACTION~
        \\B ~~~~
        \\D P
        \\E
        \\S
        \\=> 1 ; 2 ; n ; C START TRANSACTION ; Z T
        \\P ~SHOW TRANSACTION ISOLATION LEVEL~
        \\D S
        \\B ~~~~
        \\E
        \\S
        \\=> 1 ; t ; T transaction_isolation:25 ; 2 ; D read committed ; C SHOW ; Z T
        \\P ~END TRANSACTION~
        \\B ~~~~
        \\E
        \\S
        \\=> 1 ; 2 ; C COMMIT ; Z I
    );
}

test "a transaction can only read, and says so before its first query" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY)
        \\=> C CREATE TABLE ; Z I
        \\Q INSERT INTO t VALUES (1)
        \\=> C INSERT 0 1 ; Z I
        \\Q BEGIN READ ONLY; INSERT INTO t VALUES (2)
        \\=> C BEGIN ; E 25006 ; Z E
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\Q BEGIN READ ONLY; SELECT id FROM t FOR UPDATE
        \\=> C BEGIN ; E 25006 ; Z E
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\Q BEGIN; SET TRANSACTION READ ONLY, ISOLATION LEVEL REPEATABLE READ; SELECT id FROM t;
        \\.. SHOW transaction_isolation; DELETE FROM t
        \\=> C BEGIN ; C SET ; T id:23 ; D 1 ; C SELECT 1 ; T transaction_isolation:25 ; D
        \\.. repeatable read ; C SHOW ; E 25006 ; Z E
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\Q BEGIN; SELECT id FROM t; SET TRANSACTION READ ONLY; SET TRANSACTION READ WRITE
        \\=> C BEGIN ; T id:23 ; D 1 ; C SELECT 1 ; C SET ; E 25001 ; Z E
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\Q BEGIN; SELECT id FROM t; SET TRANSACTION ISOLATION LEVEL SERIALIZABLE
        \\=> C BEGIN ; T id:23 ; D 1 ; C SELECT 1 ; E 25001 ; Z E
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\P ~BEGIN~
        \\B ~~~~
        \\E
        \\P set~SET TRANSACTION ISOLATION LEVEL SERIALIZABLE~
        \\B ~set~~~
        \\E
        \\P ~SHOW transaction_isolation~
        \\B ~~~~
        \\E
        \\P ~COMMIT~
        \\B ~~~~
        \\E
        \\S
        \\=> 1 ; 2 ; C BEGIN ; 1 ; 2 ; C SET ; 1 ; 2 ; D serializable ; C SHOW ; 1 ; 2 ; C COMMIT
        \\.. ; Z I
        \\Q SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY, ISOLATION LEVEL SERIALIZABLE
        \\=> C SET ; S default_transaction_read_only=on ; Z I
        \\Q SHOW transaction_isolation
        \\=> T transaction_isolation:25 ; D serializable ; C SHOW ; Z I
        \\Q DELETE FROM t
        \\=> E 25006 ; Z I
        \\Q BEGIN READ WRITE; DELETE FROM t; COMMIT
        \\=> C BEGIN ; C DELETE 1 ; C COMMIT ; Z I
        \\Q SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE
        \\=> C SET ; S default_transaction_read_only=off ; Z I
        \\Q INSERT INTO t VALUES (3)
        \\=> C INSERT 0 1 ; Z I
    );
}

test "SET is a part of its transaction" {
    try expectTranscript(
        \\Q SET application_name = 'one'
        \\=> C SET ; S application_name=one ; Z I
        \\Q SHOW application_name
        \\=> T application_name:25 ; D one ; C SHOW ; Z I
        \\Q BEGIN; SET application_name TO two; SET LOCAL lock_timeout = '1500ms'; SHOW
        \\.. lock_timeout
        \\=> C BEGIN ; C SET ; C SET ; T lock_timeout:25 ; D 1500ms ; C SHOW ; S
        \\.. application_name=two ; Z T
        \\Q SHOW application_name
        \\=> T application_name:25 ; D two ; C SHOW ; Z T
        \\Q ROLLBACK
        \\=> C ROLLBACK ; S application_name=one ; Z I
        \\Q SHOW application_name
        \\=> T application_name:25 ; D one ; C SHOW ; Z I
        \\Q BEGIN; SAVEPOINT a; SET application_name = 'three'; ROLLBACK TO a; SHOW
        \\.. application_name; SET LOCAL application_name = 'four'; COMMIT
        \\=> C BEGIN ; C SAVEPOINT ; C SET ; C ROLLBACK ; T application_name:25 ; D one ; C SHOW
        \\.. ; C SET ; C COMMIT ; Z I
        \\Q SHOW application_name
        \\=> T application_name:25 ; D one ; C SHOW ; Z I
        \\Q SET application_name = 'five'; SELECT 1/0
        \\=> C SET ; E 22012 ; Z I
        \\Q SHOW application_name
        \\=> T application_name:25 ; D one ; C SHOW ; Z I
        \\P ~SET application_name = 'six'~
        \\D S
        \\B ~~~~
        \\D P
        \\E
        \\P ~SHOW application_name~
        \\B ~~~~
        \\E
        \\S
        \\=> 1 ; t ; n ; 2 ; n ; C SET ; 1 ; 2 ; D six ; C SHOW ; S application_name=six ; Z I
        \\Q SET LOCAL application_name = 'seven'
        \\=> N 25P01 ; C SET ; Z I
        \\Q SHOW application_name
        \\=> T application_name:25 ; D six ; C SHOW ; Z I
        \\Q SET application_name TO DEFAULT
        \\=> C SET ; S application_name= ; Z I
    );
}

test "the values of settings" {
    try expectTranscript(
        \\Q SET DateStyle = iso, mdy; SHOW datestyle
        \\=> C SET ; T DateStyle:25 ; D ISO, MDY ; C SHOW ; Z I
        \\Q SET NAMES 'utf-8'; SHOW client_encoding
        \\=> C SET ; T client_encoding:25 ; D UTF8 ; C SHOW ; Z I
        \\Q SET TIME ZONE 'gmt'; SHOW TIME ZONE
        \\=> C SET ; T TimeZone:25 ; D GMT ; C SHOW ; S TimeZone=GMT ; Z I
        \\Q SET TIME ZONE INTERVAL '+00:00' HOUR TO MINUTE
        \\=> C SET ; S TimeZone=<+00>-00 ; Z I
        \\Q SET timezone = 'asia/seoul'
        \\=> C SET ; S TimeZone=Asia/Seoul ; Z I
        \\P ~SELECT $1::timestamptz AS at, '2024-01-01'::timestamptz AS day~
        \\B ~~~2024-07-01 12:00:00~
        \\E
        \\S
        \\=> 1 ; 2 ; D 2024-07-01 12:00:00+09|2024-01-01 00:00:00+09 ; C SELECT 1 ; Z I
        \\Q SET timezone = 'Asia/Nowhere'
        \\=> E 22023 ; Z I
        \\Q SET SESSION extra_float_digits = -3; SHOW extra_float_digits
        \\=> C SET ; T extra_float_digits:25 ; D -3 ; C SHOW ; Z I
        \\Q SET lock_timeout = 120000; SHOW lock_timeout
        \\=> C SET ; T lock_timeout:25 ; D 2min ; C SHOW ; Z I
        \\Q SET work_mem = '65536'; SHOW work_mem
        \\=> C SET ; T work_mem:25 ; D 64MB ; C SHOW ; Z I
        \\Q SET standard_conforming_strings = on; SET jit TO false; SHOW jit
        \\=> C SET ; C SET ; T jit:25 ; D off ; C SHOW ; Z I
        \\Q SET nothing = 1
        \\=> E 42704 ; Z I
        \\Q SHOW nothing
        \\=> E 42704 ; Z I
        \\Q RESET nothing
        \\=> E 42704 ; Z I
        \\Q SET lock_timeout = -1
        \\=> E 22023 ; Z I
        \\Q SET jit = maybe
        \\=> E 22023 ; Z I
        \\Q SET client_min_messages TO loud
        \\=> E 22023 ; Z I
        \\Q SET server_version = '1'
        \\=> E 55P02 ; Z I
        \\Q SELECT set_config('application_name', 'x', false), current_setting('application_name')
        \\=> T set_config:25 current_setting:25 ; D x|x ; C SELECT 1 ; S application_name=x ; Z I
        \\Q SELECT current_setting('nothing', true)
        \\=> T current_setting:25 ; D NULL ; C SELECT 1 ; Z I
        \\Q BEGIN; SELECT set_config('application_name', 'y', true); COMMIT; SHOW application_name
        \\=> C BEGIN ; T set_config:25 ; D y ; C SELECT 1 ; C COMMIT ; T application_name:25 ; D
        \\.. x ; C SHOW ; Z I
        \\P ~SELECT set_config($1, $2, $3)~
        \\D S
        \\B ~~~application_name,z,true~
        \\E
        \\S
        \\=> 1 ; t 25 25 16 ; T set_config:25 ; 2 ; D z ; C SELECT 1 ; Z I
    );
}

test "DISCARD ALL forgets all of a session" {
    try expectTranscript(
        \\P s~SELECT 1 AS a~
        \\S
        \\=> 1 ; Z I
        \\Q SET application_name = 'x'
        \\=> C SET ; S application_name=x ; Z I
        \\Q BEGIN; DISCARD ALL
        \\=> C BEGIN ; E 25001 ; Z E
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\Q DISCARD ALL
        \\=> C DISCARD ALL ; S application_name= ; Z I
        \\Q SHOW application_name
        \\=> T application_name:25 ; D  ; C SHOW ; Z I
        \\D S s
        \\S
        \\=> E 26000 ; Z I
        \\P ~DISCARD ALL~
        \\B ~~~~
        \\E
        \\S
        \\=> 1 ; 2 ; C DISCARD ALL ; Z I
    );
}

test "a parameter has the type of its argument" {
    try expectTranscript(
        \\P ~SELECT left($1, $2), make_date($3, $4, $5), regexp_count($6, $7)~
        \\D S 
        \\B ~~~abc,2,2024,2,29,banana,an~
        \\E 
        \\S
        \\=> 1 ; t 25 23 23 23 23 25 25 ; T left:25 make_date:1082 regexp_count:23 ; 2 ; D
        \\.. ab|2024-02-29|2 ; C SELECT 1 ; Z I
    );
}

test "the types of the parameters choose one of several functions" {
    try expectTranscript(
        \\Q CREATE FUNCTION f(integer) RETURNS text LANGUAGE sql AS $$ SELECT 'int' $$
        \\=> C CREATE FUNCTION ; Z I
        \\Q CREATE FUNCTION f(bigint) RETURNS text LANGUAGE sql AS $$ SELECT 'bigint' $$
        \\=> C CREATE FUNCTION ; Z I
        \\Q CREATE FUNCTION f(text) RETURNS text LANGUAGE sql AS $$ SELECT 'text' $$
        \\=> C CREATE FUNCTION ; Z I
        \\Q CREATE FUNCTION f(date) RETURNS text LANGUAGE sql AS $$ SELECT 'date' $$
        \\=> C CREATE FUNCTION ; Z I
        \\Q CREATE FUNCTION f(boolean) RETURNS text LANGUAGE sql AS $$ SELECT 'bool' $$
        \\=> C CREATE FUNCTION ; Z I
        \\Q CREATE FUNCTION f(text, integer, OUT c text, OUT d int) LANGUAGE sql AS 'SELECT $1, $2'
        \\=> C CREATE FUNCTION ; Z I
        \\P a~SELECT f($1), f($2), f($3), f($4), f($5)~23,20,16,1082
        \\D S a
        \\B ~a~~1,2,t,2026-01-01,x~
        \\E 
        \\S
        \\=> 1 ; t 23 20 16 1082 25 ; T f:25 f:25 f:25 f:25 f:25 ; 2 ; D int|bigint|bool|date|text
        \\.. ; C SELECT 1 ; Z I
        \\P b~SELECT q.d, q.c FROM f($1, $2) q WHERE q.d = $3~
        \\D S b
        \\B ~b~~x,4,4~
        \\E 
        \\S
        \\=> 1 ; t 25 23 23 ; T d:23 c:25 ; 2 ; D 4|x ; C SELECT 1 ; Z I
        \\P c~SELECT f($1)~1700
        \\S
        \\=> E 42883 at 8 ; Z I
    );
}

test "a CHAR has spaces at its end for a client" {
    try expectTranscript(
        \\Q CREATE TABLE t (c CHAR(4), v VARCHAR(4), x VARCHAR, a CHAR(2)[], r REAL)
        \\=> C CREATE TABLE ; Z I
        \\Q INSERT INTO t VALUES ('ab', 'ab', 'ab', '{a,bc}', 1.5), ('가', 'b ', 'b ', '{}', 2)
        \\=> C INSERT 0 2 ; Z I
        \\Q SELECT *, max(c) OVER () AS m, c::TEXT AS t, c || '.' AS j, '' AS e FROM t
        \\=> T c:1042 v:1043 x:1043 a:1014 r:701 m:1042 t:25 j:25 e:25 ; D
        \\.. ab  |ab|ab|{"a ",bc}|1.5|가   |ab|ab.| ; D 가   |b |b |{}|2|가   |가|가.| ; C
        \\.. SELECT 2 ; Z I
        \\P ~SELECT c, a FROM t WHERE c = $1 OR v = $2~
        \\D S
        \\B ~~~ab  ,ab  ~1
        \\D P
        \\E
        \\S
        \\=> 1 ; t 1042 1043 ; T c:1042 a:1014 ; 2 ; T c:1042:b a:1014:b ; D
        \\.. x61622020|x0000000100000000000004120000000200000001000000026120000000026263 ; C
        \\.. SELECT 1 ; Z I
    );
}

test "a client gets the values of an enum as texts, and sends them so" {
    try expectTranscript(
        \\Q CREATE TYPE mood AS ENUM ('sad', 'ok'); CREATE TABLE t (id INTEGER, m mood, a mood[])
        \\=> C CREATE TYPE ; C CREATE TABLE ; Z I
        \\P ~INSERT INTO t VALUES ($1, $2, $3)~
        \\D S 
        \\B ~~~1,ok,{sad}~
        \\E 
        \\S
        \\=> 1 ; t 23 25 1009 ; n ; 2 ; C INSERT 0 1 ; Z I
        \\P ~SELECT m, a FROM t WHERE m = $1 OR $2 = ANY (a)~
        \\D S 
        \\B ~~~ok,ok~1
        \\D P
        \\E 
        \\S
        \\=> 1 ; t 25 25 ; T m:25 a:1009 ; 2 ; T m:25:b a:1009:b ; D x6f6b|x000000010000000000000019
        \\..000000010000000100000003736164 ; C SELECT 1 ; Z I
        \\P ~SELECT m FROM t WHERE m = $1~
        \\B ~~~nope~
        \\E 
        \\S
        \\=> 1 ; 2 ; E 22P02 ; Z I
    );
}

test "a client gets the values of a composite type as texts, and sends them so" {
    try expectTranscript(
        \\Q CREATE TYPE home AS (city TEXT); CREATE TABLE t (id INTEGER, h home, a home[])
        \\=> C CREATE TYPE ; C CREATE TABLE ; Z I
        \\P ~INSERT INTO t VALUES ($1, $2, $3)~
        \\D S 
        \\B ~~~1,(Bern),{(Oslo)}~
        \\E 
        \\S
        \\=> 1 ; t 23 25 1009 ; n ; 2 ; C INSERT 0 1 ; Z I
        \\P ~SELECT h, a, (h).city, ROW(id) FROM t WHERE h = $1::home~
        \\D S 
        \\B ~~~(Bern)~1
        \\D P 
        \\E 
        \\S
        \\=> 1 ; t 25 ; T h:25 a:1009 city:25 row:2249 ; 2 ; T h:25:b a:1009:b city:25:b row:2249:b
        \\.. ; D x284265726e29|x0000000100000000000000190000000100000001000000062
        \\..84f736c6f29|x4265726e|x0000000100000014000000080000000000000001 ; C SELECT 1 ; Z I
        \\P ~INSERT INTO t (id, h) SELECT 2, u FROM unnest($1::home[]) AS u RETURNING *~
        \\D S 
        \\B ~~~{(Rome)}~
        \\E 
        \\S
        \\=> 1 ; t 1009 ; T id:23 h:25 a:1009 ; 2 ; D 2|(Rome)|NULL ; C INSERT 0 1 ; Z I
        \\P ~SELECT $1::home~
        \\B ~~~Bern~
        \\E 
        \\S
        \\=> 1 ; 2 ; E 22P02 ; Z I
    );
}

test "a client gets ranges and sends them in both forms" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER, r INT4RANGE, m NUMMULTIRANGE, a DATERANGE[])
        \\=> C CREATE TABLE ; Z I
        \\P ~INSERT INTO t VALUES ($1, $2, $3, $4)~
        \\D S 
        \\B ~~~1§[1,3]§{[1.5,2)}§{"[2024-01-01,2024-01-05)",empty}~
        \\E 
        \\S
        \\=> 1 ; t 23 3904 4532 3913 ; n ; 2 ; C INSERT 0 1 ; Z I
        \\P ~SELECT r, m, a, lower(r) FROM t WHERE r = $1~
        \\D S 
        \\B ~~1~#0200000004000000010000000400000004~1
        \\D P 
        \\E 
        \\S
        \\=> 1 ; t 3904 ; T r:3904 m:4532 a:3913 lower:23 ; 2 ; T r:3904:b m:4532:b a:3913:b lower
        \\..:23:b ; D x0200000004000000010000000400000004|x000000010000001f020000000c0002000000000
        \\..001000113880000000a00010000000000000002|x000000010000000000000f48000000020000000100000
        \\..01102000000040000223e00000004000022420000000101|x00000001 ; C SELECT 1 ; Z I
        \\B ~~1~#0200000004000000010000~
        \\S
        \\=> E 22P03 in unnamed portal parameter $1 ; Z I
        \\P ~SELECT $1::int4multirange, $2::int4range~
        \\B ~~1~#00000001000000110200000004000000010000000400000005§#01~
        \\D P 
        \\E 
        \\S
        \\=> 1 ; 2 ; T int4multirange:4451 int4range:3904 ; D {[1,5)}|empty ; C SELECT 1 ; Z I
    );
}

test "a client sends the data of a COPY" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)
        \\=> C CREATE TABLE ; Z I
        \\Q COPY t FROM STDIN; SELECT count(*) FROM t;
        \\=> G 2
        \\d 1^a~2
        \\=> 
        \\d ^\N~
        \\c
        \\=> C COPY 2 ; T count:20 ; D 2 ; C SELECT 1 ; Z I
        \\Q COPY t (name, id) FROM STDIN (FORMAT csv, HEADER)
        \\d name,id~"a ""b""",3~
        \\d \.~
        \\c
        \\=> G 2 ; C COPY 1 ; Z I
        \\Q SELECT * FROM t
        \\=> T id:23 name:25 ; D 1|a ; D 2|NULL ; D 3|a "b" ; C SELECT 3 ; Z I
    );
}

test "a COPY from a client that fails changes nothing" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY)
        \\=> C CREATE TABLE ; Z I
        \\Q COPY nope FROM STDIN; SELECT 1
        \\=> E 42P01 at 6 ; Z I
        \\Q INSERT INTO t VALUES (7); COPY t FROM STDIN; SELECT 1
        \\d 8~8~
        \\c
        \\=> C INSERT 0 1 ; G 1 ; E 23505 ; Z I
        \\Q COPY t FROM STDIN
        \\d 9~
        \\f no more
        \\=> G 1 ; E 57014 ; Z I
        \\d 9~
        \\c
        \\=> 
        \\Q COPY t FROM STDIN
        \\Q SELECT 1
        \\=> G 1 ; E 08P01 ; Z I
        \\Q SELECT count(*) FROM t
        \\=> T count:20 ; D 0 ; C SELECT 1 ; Z I
        \\Q BEGIN READ ONLY; COPY t FROM STDIN
        \\Q ROLLBACK
        \\=> C BEGIN ; E 25006 ; Z E ; C ROLLBACK ; Z I
        \\Q BEGIN
        \\Q COPY t FROM STDIN
        \\d 1~
        \\c
        \\Q COPY t FROM STDIN
        \\d x~
        \\c
        \\Q COPY t FROM STDIN
        \\Q COMMIT
        \\Q SELECT count(*) FROM t
        \\=> C BEGIN ; Z T ; G 1 ; C COPY 1 ; Z T ; G 1 ; E 22P02 ; Z E ; E 25P02 ; Z E
        \\.. ; C ROLLBACK ; Z I ; T count:20 ; D 0 ; C SELECT 1 ; Z I
    );
}

test "COPY in the extended protocol" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)
        \\=> C CREATE TABLE ; Z I
        \\P ~COPY t FROM STDIN~
        \\D S 
        \\B ~~~~
        \\D P
        \\E 
        \\S
        \\=> 1 ; t ; n ; 2 ; n ; G 2
        \\d 1^a~
        \\H
        \\d 2^b~
        \\c
        \\=> C COPY 2
        \\S
        \\=> Z I
        \\P ~COPY t FROM STDIN~
        \\B ~~~~
        \\E 
        \\d 3^c
        \\c
        \\S
        \\P ~COPY t FROM STDIN~
        \\B ~~~~
        \\E 
        \\d 4^d~1^e
        \\c
        \\P ~SELECT 1~
        \\S
        \\=> 1 ; 2 ; G 2 ; C COPY 1 ; Z I ; 1 ; 2 ; G 2 ; E 23505 ; Z I
        \\P ~COPY (SELECT id, name FROM t ORDER BY id) TO STDOUT CSV HEADER~
        \\B ~~~~
        \\D P
        \\E 
        \\S
        \\=> 1 ; 2 ; n ; H 2 ; d id,name~ ; d 1,a~ ; d 2,b~ ; d 3,c~ ; c ; C COPY 3 ; Z I
    );
}

test "the binary format of COPY" {
    try expectTranscript(
        \\Q CREATE TABLE t (id INTEGER, name TEXT, b BOOLEAN)
        \\=> C CREATE TABLE ; Z I
        \\Q COPY t FROM STDIN (FORMAT binary)
        \\=> G 3:b
        \\d #5047434f50590aff0d0a000000000000
        \\d #0000000003000000040000000700000002616200000001
        \\d #010003ffffffffffffffffffffffffffff
        \\c
        \\=> C COPY 2 ; Z I
        \\Q SELECT * FROM t; COPY t TO STDOUT (FORMAT binary)
        \\=> T id:23 name:25 b:16 ; D 7|ab|t ; D NULL|NULL|NULL ; C SELECT 2 ; H 3:b
        \\.. ; d x5047434f50590aff0d0a000000000000000000
        \\.. ; d x0003000000040000000700000002616200000001
        \\..01 ; d x0003ffffffffffffffffffffffff ; d xffff ; c ; C COPY 2 ; Z I
        \\Q COPY t FROM STDIN (FORMAT binary)
        \\d nothing like it at all~
        \\c
        \\=> G 3:b ; E 22P04 ; Z I
        \\Q COPY t FROM STDIN (FORMAT binary)
        \\d #5047434f50590aff0d0a0000000000000000000003000000040000
        \\c
        \\=> G 3:b ; E 22P04 ; Z I
        \\Q COPY t (id) FROM STDIN (FORMAT binary)
        \\d #5047434f50590aff0d0a0000000000000000000001000000030000ffffff
        \\c
        \\=> G 1:b ; E 22P03 ; Z I
        \\Q COPY t (id) FROM STDIN (FORMAT binary)
        \\d #5047434f50590aff0d0a00000000000000000000020000
        \\c
        \\=> G 1:b ; E 22P04 ; Z I
        \\Q SELECT count(*) FROM t
        \\=> T count:20 ; D 2 ; C SELECT 1 ; Z I
    );
}

test "EXECUTE and the extended protocol know the same statements" {
    try expectTranscript(
        \\Q CREATE TABLE pt (id INT PRIMARY KEY, name TEXT)
        \\=> C CREATE TABLE ; Z I
        \\P a~INSERT INTO pt VALUES ($1, $2) RETURNING id~
        \\S
        \\=> 1 ; Z I
        \\Q EXECUTE a(1, 'one')
        \\=> T id:23 ; D 1 ; C INSERT 0 1 ; Z I
        \\Q EXECUTE a(1, 'one')
        \\=> E 23505 ; Z I
        \\Q EXECUTE A(2, 'two')
        \\=> T id:23 ; D 2 ; C INSERT 0 1 ; Z I
        \\Q EXECUTE a(2)
        \\=> E 42601 ; Z I
        \\P b~UPDATE pt SET name = $1 WHERE id = $2~
        \\S
        \\=> 1 ; Z I
        \\Q EXECUTE b('uno', 1)
        \\=> C UPDATE 1 ; Z I
        \\Q PREPARE c AS DELETE FROM pt WHERE id = $1; EXECUTE c(2)
        \\=> C PREPARE ; C DELETE 1 ; Z I
        \\Q SELECT name, from_sql, custom_plans FROM pg_prepared_statements ORDER BY name
        \\=> T name:25 from_sql:16 custom_plans:20 ; D a|f|3 ; D b|f|1 ; D c|t|1 ; C SELECT 3 ; Z I
        \\D S c
        \\B ~c~~5~
        \\D P
        \\E
        \\S
        \\=> t 23 ; n ; 2 ; n ; C DELETE 0 ; Z I
        \\P d~EXECUTE a(3, 'three')~
        \\D S d
        \\B ~d~~~
        \\D P
        \\E
        \\S
        \\=> 1 ; t ; T id:23 ; 2 ; T id:23 ; D 3 ; C INSERT 0 1 ; Z I
        \\B ~d~~~1
        \\S
        \\=> 2 ; Z I
        \\P c~SELECT 1~
        \\S
        \\=> E 42P05 ; Z I
        \\Q PREPARE a AS SELECT 1
        \\=> E 42P05 ; Z I
        \\C S c
        \\S
        \\=> 3 ; Z I
        \\Q EXECUTE c(1)
        \\=> E 26000 ; Z I
        \\Q DEALLOCATE a
        \\=> C DEALLOCATE ; Z I
        \\B ~a~~5,x~
        \\S
        \\=> E 26000 ; Z I
        \\B ~d~~~
        \\E
        \\S
        \\=> 2 ; E 26000 ; Z I
        \\P ~DEALLOCATE b~
        \\B ~~~~
        \\D P
        \\E
        \\S
        \\=> 1 ; 2 ; n ; C DEALLOCATE ; Z I
        \\Q EXECUTE b('x', 1)
        \\=> E 26000 ; Z I
        \\P f~SELECT 7~
        \\S
        \\=> 1 ; Z I
        \\P ~DEALLOCATE ALL~
        \\B ~~~~
        \\E
        \\S
        \\=> 1 ; 2 ; C DEALLOCATE ALL ; Z I
        \\B ~f~~~
        \\S
        \\=> E 26000 ; Z I
        \\Q EXECUTE f
        \\=> E 26000 ; Z I
        \\P f~SELECT 8~
        \\S
        \\=> 1 ; Z I
        \\Q DISCARD ALL
        \\=> C DISCARD ALL ; Z I
        \\Q EXECUTE f
        \\=> E 26000 ; Z I
        \\B ~f~~~
        \\S
        \\=> E 26000 ; Z I
    );
}

test "EXECUTE has the tag and the rows of its statement" {
    try expectTranscript(
        \\Q PREPARE q AS SELECT * FROM generate_series(1, 3) x; EXECUTE q
        \\=> C PREPARE ; T x:23 ; D 1 ; D 2 ; D 3 ; C SELECT 3 ; Z I
        \\Q PREPARE "Q q" AS VALUES (1, 'a'), (2, 'b'); EXECUTE "Q q"
        \\=> C PREPARE ; T column1:23 column2:25 ; D 1|a ; D 2|b ; C SELECT 2 ; Z I
        \\Q CREATE TEMP TABLE tq AS EXECUTE q
        \\=> C SELECT 3 ; Z I
        \\Q SELECT * FROM tq
        \\=> T x:23 ; D 1 ; D 2 ; D 3 ; C SELECT 3 ; Z I
        \\Q EXECUTE nix
        \\=> E 26000 ; Z I
        \\D S nix
        \\S
        \\=> E 26000 ; Z I
        \\B ~nix~~~
        \\S
        \\=> E 26000 ; Z I
        \\B ~~~~
        \\S
        \\=> E 26000 ; Z I
        \\Q BEGIN
        \\=> C BEGIN ; Z T
        \\Q EXECUTE nix
        \\=> E 26000 ; Z E
        \\Q EXECUTE q
        \\=> E 25P02 ; Z E
        \\Q DEALLOCATE q
        \\=> E 25P02 ; Z E
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\Q EXECUTE q
        \\=> T x:23 ; D 1 ; D 2 ; D 3 ; C SELECT 3 ; Z I
        \\P ~EXECUTE q~
        \\D S
        \\B ~~~~
        \\D P
        \\E ~2
        \\S
        \\=> 1 ; t ; T x:23 ; 2 ; T x:23 ; D 1 ; D 2 ; s ; Z I
        \\P ~PREPARE z AS SELECT 5~
        \\D S
        \\B ~~~~
        \\D P
        \\E
        \\S
        \\=> 1 ; t ; n ; 2 ; n ; C PREPARE ; Z I
        \\Q EXECUTE z
        \\=> T ?column?:23 ; D 5 ; C SELECT 1 ; Z I
        \\P ~EXPLAIN EXECUTE z~
        \\D S
        \\S
        \\=> 1 ; t ; T QUERY PLAN:25 ; Z I
        \\P ~EXPLAIN (FORMAT json) EXECUTE z~
        \\D S
        \\S
        \\=> 1 ; t ; T QUERY PLAN:114 ; Z I
        \\Q EXPLAIN (COSTS off) EXECUTE z
        \\=> T QUERY PLAN:25 ; D Result ; C EXPLAIN ; Z I
        \\P ~CREATE TEMP TABLE tz AS EXECUTE q~
        \\B ~~~~
        \\D P
        \\E
        \\S
        \\=> 1 ; 2 ; n ; C SELECT 3 ; Z I
        \\Q SELECT count(*) FROM tz
        \\=> T count:20 ; D 3 ; C SELECT 1 ; Z I
        \\P nothing~~
        \\S
        \\=> 1 ; Z I
        \\Q DEALLOCATE nothing
        \\=> C DEALLOCATE ; Z I
        \\Q DEALLOCATE nothing
        \\=> E 26000 ; Z I
    );
}

test "a prepared statement whose columns have changed is an error that drivers know" {
    try expectTranscript(
        \\Q CREATE TABLE ch (a INT, b TEXT); INSERT INTO ch VALUES (1, 'x')
        \\=> C CREATE TABLE ; C INSERT 0 1 ; Z I
        \\P s~SELECT a FROM ch~
        \\P all~SELECT * FROM ch WHERE a = $1~
        \\P add~INSERT INTO ch VALUES ($1, $2) RETURNING a~
        \\P count~SELECT count(*) FROM ch~
        \\B ~s~~~
        \\E
        \\S
        \\=> 1 ; 1 ; 1 ; 1 ; 2 ; D 1 ; C SELECT 1 ; Z I
        \\Q ALTER TABLE ch ADD COLUMN c INT
        \\=> C ALTER TABLE ; Z I
        \\B ~s~~~
        \\E
        \\S
        \\=> 2 ; D 1 ; C SELECT 1 ; Z I
        \\B ~all~~1~
        \\E
        \\S
        \\=> 2 ; E 0A000 ; Z I
        \\B ~add~~2,y~
        \\E
        \\S
        \\=> 2 ; D 2 ; C INSERT 0 1 ; Z I
        \\Q ALTER TABLE ch ALTER COLUMN a TYPE BIGINT
        \\=> C ALTER TABLE ; Z I
        \\B ~s~~~
        \\E
        \\S
        \\=> 2 ; E 0A000 ; Z I
        \\B ~add~~3,z~
        \\E
        \\S
        \\=> 2 ; E 0A000 ; Z I
        \\B ~count~~~
        \\E
        \\S
        \\=> 2 ; D 2 ; C SELECT 1 ; Z I
        \\Q ALTER TABLE ch DROP COLUMN c; ALTER TABLE ch ALTER COLUMN a TYPE INT
        \\=> C ALTER TABLE ; C ALTER TABLE ; Z I
        \\B ~s~~~
        \\E
        \\B ~all~~2~
        \\E
        \\S
        \\=> 2 ; D 1 ; D 2 ; C SELECT 2 ; 2 ; D 2|y ; C SELECT 1 ; Z I
        \\Q BEGIN; ALTER TABLE ch RENAME COLUMN a TO z
        \\=> C BEGIN ; C ALTER TABLE ; Z T
        \\B ~all~~2~
        \\E
        \\S
        \\=> 2 ; E 42703 ; Z E
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\B ~all~~2~
        \\E
        \\S
        \\=> 2 ; D 2|y ; C SELECT 1 ; Z I
    );
}

test "a statement that runs again while its tables change" {
    try expectTranscript(
        \\Q CREATE TABLE ag (a INT PRIMARY KEY, b TEXT); INSERT INTO ag VALUES (1, 'x'), (2, 'y')
        \\=> C CREATE TABLE ; C INSERT 0 2 ; Z I
        \\P b~SELECT b FROM ag WHERE a = $1~
        \\P all~SELECT * FROM ag WHERE a >= $1 ORDER BY a~
        \\P add~INSERT INTO ag (a) VALUES ($1)~
        \\P put~UPDATE ag SET b = $2 WHERE a = $1~
        \\B ~b~~1~
        \\E
        \\B ~all~~2~
        \\E
        \\B ~add~~3~
        \\E
        \\B ~put~~3,z~
        \\E
        \\S
        \\=> 1 ; 1 ; 1 ; 1 ; 2 ; D x ; C SELECT 1 ; 2 ; D 2|y ; C SELECT 1 ; 2 ; C INSERT 0 1
        \\.. ; 2 ; C UPDATE 1 ; Z I
        \\B ~b~~2~
        \\E
        \\B ~all~~3~
        \\E
        \\S
        \\=> 2 ; D y ; C SELECT 1 ; 2 ; D 3|z ; C SELECT 1 ; Z I
        \\Q ALTER TABLE ag ADD COLUMN c INT DEFAULT 5
        \\=> C ALTER TABLE ; Z I
        \\B ~b~~2~
        \\E
        \\B ~add~~4~
        \\E
        \\S
        \\=> 2 ; D y ; C SELECT 1 ; 2 ; C INSERT 0 1 ; Z I
        \\B ~all~~3~
        \\E
        \\S
        \\=> 2 ; E 0A000 ; Z I
        \\Q SELECT * FROM ag WHERE a = 4; CREATE TABLE seen (a INT)
        \\=> T a:23 b:25 c:23 ; D 4|NULL|5 ; C SELECT 1 ; C CREATE TABLE ; Z I
        \\Q ALTER TABLE ag DROP COLUMN c
        \\=> C ALTER TABLE ; Z I
        \\B ~all~~3~
        \\E
        \\B ~add~~4~
        \\E
        \\S
        \\=> 2 ; D 3|z ; D 4|NULL ; C SELECT 2 ; 2 ; E 23505 ; Z I
        \\Q ALTER TABLE ag ADD CHECK (a < 10)
        \\=> C ALTER TABLE ; Z I
        \\B ~add~~10~
        \\E
        \\S
        \\=> 2 ; E 23514 ; Z I
        \\Q BEGIN READ ONLY
        \\=> C BEGIN ; Z T
        \\B ~add~~5~
        \\E
        \\S
        \\=> 2 ; E 25006 ; Z E
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\Q DROP TABLE ag
        \\=> C DROP TABLE ; Z I
        \\B ~b~~2~
        \\E
        \\S
        \\=> 2 ; E 42P01 ; Z I
    );
}

test "a statement without parameters runs again" {
    try expectTranscript(
        \\Q CREATE TABLE np (a INT); INSERT INTO np VALUES (1); CREATE SEQUENCE nps
        \\=> C CREATE TABLE ; C INSERT 0 1 ; C CREATE SEQUENCE ; Z I
        \\P s~SELECT count(*) FROM np~
        \\P i~INSERT INTO np VALUES (2)~
        \\P w~WITH d AS (DELETE FROM np WHERE a = 1 RETURNING a) SELECT * FROM d~
        \\P n~SELECT nextval('nps')~
        \\P x~SELECT a INTO np2 FROM np~
        \\P e~EXPLAIN (COSTS off) SELECT 1~
        \\B ~s~~~
        \\E
        \\B ~i~~~
        \\E
        \\B ~s~~~
        \\E
        \\B ~n~~~
        \\E
        \\S
        \\=> 1 ; 1 ; 1 ; 1 ; 1 ; 1 ; 2 ; D 1 ; C SELECT 1 ; 2 ; C INSERT 0 1 ; 2 ; D 2 ; C SELECT 1
        \\.. ; 2 ; D 1 ; C SELECT 1 ; Z I
        \\B ~i~~~
        \\E
        \\B ~s~~~
        \\E
        \\B ~w~~~
        \\E
        \\B ~w~~~
        \\E
        \\B ~n~~~
        \\E
        \\B ~e~~~
        \\E
        \\B ~e~~~
        \\E
        \\S
        \\=> 2 ; C INSERT 0 1 ; 2 ; D 3 ; C SELECT 1 ; 2 ; D 1 ; C SELECT 1 ; 2 ; C SELECT 0 ; 2
        \\.. ; D 2 ; C SELECT 1 ; 2 ; D Result ; C EXPLAIN ; 2 ; D Result ; C EXPLAIN ; Z I
        \\B ~x~~~
        \\E
        \\S
        \\=> 2 ; C SELECT 2 ; Z I
        \\B ~x~~~
        \\E
        \\S
        \\=> 2 ; E 42P07 ; Z I
        \\Q ALTER TABLE np RENAME TO np3; CREATE VIEW np AS SELECT 7 AS a
        \\=> C ALTER TABLE ; C CREATE VIEW ; Z I
        \\B ~s~~~
        \\E
        \\S
        \\=> 2 ; D 1 ; C SELECT 1 ; Z I
    );
}

test "a driver sends the text of a statement each time" {
    try expectTranscript(
        \\Q CREATE TABLE ra (a INT); INSERT INTO ra VALUES (1), (2); CREATE TABLE rb (t TEXT)
        \\=> C CREATE TABLE ; C INSERT 0 2 ; C CREATE TABLE ; Z I
        \\P ~SELECT * FROM ra WHERE a = $1~
        \\D S
        \\B ~~~1~
        \\E
        \\P ~INSERT INTO rb VALUES ($1) RETURNING *~
        \\B ~~~x~
        \\E
        \\P ~SELECT * FROM ra WHERE a = $1~
        \\D S
        \\B ~~~2~
        \\E
        \\P ~INSERT INTO rb VALUES ($1) RETURNING *~
        \\B ~~~y~
        \\E
        \\S
        \\=> 1 ; t 23 ; T a:23 ; 2 ; D 1 ; C SELECT 1 ; 1 ; 2 ; D x ; C INSERT 0 1 ; 1 ; t 23 ; T
        \\.. a:23 ; 2 ; D 2 ; C SELECT 1 ; 1 ; 2 ; D y ; C INSERT 0 1 ; Z I
        \\P ~SELECT * FROM ra WHERE a = $1~20
        \\D S
        \\B ~~~2~
        \\E
        \\S
        \\=> 1 ; t 20 ; T a:23 ; 2 ; D 2 ; C SELECT 1 ; Z I
        \\Q ALTER TABLE ra ADD COLUMN b TEXT DEFAULT 'new'
        \\=> C ALTER TABLE ; Z I
        \\P ~SELECT * FROM ra WHERE a = $1~
        \\D S
        \\B ~~~2~
        \\E
        \\S
        \\=> 1 ; t 23 ; T a:23 b:25 ; 2 ; D 2|new ; C SELECT 1 ; Z I
        \\Q CREATE SCHEMA other; CREATE TABLE other.ra (a TEXT); INSERT INTO other.ra VALUES ('2')
        \\=> C CREATE SCHEMA ; C CREATE TABLE ; C INSERT 0 1 ; Z I
        \\Q SET search_path = other
        \\=> C SET ; Z I
        \\P ~SELECT * FROM ra WHERE a = $1~
        \\D S
        \\B ~~~2~
        \\E
        \\S
        \\=> 1 ; t 25 ; T a:25 ; 2 ; D 2 ; C SELECT 1 ; Z I
        \\Q RESET search_path; DROP TABLE ra
        \\=> C RESET ; C DROP TABLE ; Z I
        \\P ~SELECT * FROM ra WHERE a = $1~
        \\S
        \\=> E 42P01 at 15 ; Z I
        \\Q BEGIN; SELECT 1 / 0
        \\=> C BEGIN ; E 22012 ; Z E
        \\P ~INSERT INTO rb VALUES ($1) RETURNING *~
        \\S
        \\=> E 25P02 ; Z E
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\P ~INSERT INTO rb VALUES ($1) RETURNING *~
        \\B ~~~z~
        \\E
        \\S
        \\=> 1 ; 2 ; D z ; C INSERT 0 1 ; Z I
        \\Q SELECT count(*) FROM rb
        \\=> T count:20 ; D 3 ; C SELECT 1 ; Z I
    );
}

test "nobody counts the BEGIN and the COMMIT that the client has not sent" {
    try expectTranscript(
        \\Q CREATE EXTENSION pg_stat_statements
        \\=> C CREATE EXTENSION ; Z I
        \\P s~SELECT 1 + $1~23
        \\B ~s~~2~
        \\E
        \\S
        \\=> 1 ; 2 ; D 3 ; C SELECT 1 ; Z I
        \\Q SELECT 2; SELECT 3
        \\=> T ?column?:23 ; D 2 ; C SELECT 1 ; T ?column?:23 ; D 3 ; C SELECT 1 ; Z I
        \\Q BEGIN
        \\Q COMMIT
        \\=> C BEGIN ; Z T ; C COMMIT ; Z I
        \\Q SELECT query, calls::int FROM pg_stat_statements WHERE query ~ '^[BC]' ORDER BY 1
        \\=> T query:25 calls:23 ; D BEGIN|1 ; D COMMIT|1 ; D CREATE EXTENSION pg_stat_statements|1
        \\.. ; C SELECT 3 ; Z I
    );
}

test "two portals of one statement" {
    try expectTranscript(
        \\Q CREATE TABLE tw (a INT, b TEXT)
        \\=> C CREATE TABLE ; Z I
        \\Q INSERT INTO tw VALUES (1, 'x'), (2, 'y'), (3, 'z')
        \\=> C INSERT 0 3 ; Z I
        \\P s~SELECT b || $2 FROM tw WHERE a > $1 ORDER BY a~
        \\B one~s~~0,!~
        \\B two~s~~1,?~
        \\E one~1
        \\E two~1
        \\C S s
        \\E one~1
        \\E two~0
        \\E one~0
        \\S
        \\=> 1 ; 2 ; 2 ; D x! ; s ; D y? ; s ; 3 ; D y! ; s ; D z? ; C SELECT 1 ; D z! ; C SELECT 1
        \\.. ; Z I
    );
}

test "the places of rows in the extended protocol" {
    try expectTranscript(
        \\Q CREATE TABLE ht (id INTEGER); INSERT INTO ht VALUES (1), (2), (3)
        \\=> C CREATE TABLE ; C INSERT 0 3 ; Z I
        \\P s~SELECT id, ctid FROM ht WHERE ctid = $1~
        \\D S s
        \\B ~s~1~#000000000002~1
        \\D P
        \\E
        \\S
        \\=> 1 ; t 27 ; T id:23 ctid:27 ; 2 ; T id:23:b ctid:27:b ; D x00000002|x000000000002
        \\.. ; C SELECT 1 ; Z I
        \\B ~s~~x~
        \\S
        \\=> E 22P02 in unnamed portal parameter $1 = '...' ; Z I
        \\P l~SELECT ctid FROM ht WHERE ctid = ANY($1) ORDER BY id~
        \\D S l
        \\B ~l~~{"(0,1)","(0,3)"}§~
        \\E
        \\S
        \\=> 1 ; t 1010 ; T ctid:27 ; 2 ; D (0,1) ; D (0,3) ; C SELECT 2 ; Z I
        \\P d~DELETE FROM ht WHERE id = $1 AND xmin <> $2 RETURNING ctid, xmax~
        \\D S d
        \\B ~d~~1,0~
        \\E
        \\S
        \\=> 1 ; t 23 28 ; T ctid:27 xmax:28 ; 2 ; D (0,1)|0 ; C DELETE 1 ; Z I
        \\P u~UPDATE ht SET id = id + 1 WHERE ctid IN ($1, $2) RETURNING id~
        \\D S u
        \\B ~u~~(0,2)§(9,9)~
        \\E
        \\S
        \\=> 1 ; t 27 27 ; T id:23 ; 2 ; D 3 ; C UPDATE 1 ; Z I
    );
}

test "a client hears itself before the answer to its statement ends" {
    try expectTranscript(
        \\Q LISTEN a
        \\=> C LISTEN ; Z I
        \\Q NOTIFY a, 'x'; SELECT pg_notify('a', 'y'); NOTIFY a, 'x'
        \\=> C NOTIFY ; T pg_notify:25 ; D  ; C SELECT 1 ; C NOTIFY ; A a=x ; A a=y ; Z I
        \\Q NOTIFY a, 'gone'; SELECT 1 / 0
        \\=> C NOTIFY ; E 22012 ; Z I
        \\Q BEGIN
        \\=> C BEGIN ; Z T
        \\Q NOTIFY a
        \\=> C NOTIFY ; Z T
        \\Q COMMIT
        \\=> C COMMIT ; A a= ; Z I
        \\P ~SELECT pg_notify($1, $2)~
        \\B ~~~a§z~
        \\E
        \\P ~UNLISTEN *~
        \\B ~~~~
        \\E
        \\S
        \\=> 1 ; 2 ; D  ; C SELECT 1 ; 1 ; 2 ; C UNLISTEN ; Z I
        \\Q LISTEN b; NOTIFY b, 'own'
        \\=> C LISTEN ; C NOTIFY ; A b=own ; Z I
    );
}

test "a client fetches the rows of a cursor" {
    try expectTranscript(
        \\Q BEGIN; DECLARE c CURSOR FOR SELECT i, 'n' || i AS n FROM generate_series(1, 3) i
        \\=> C BEGIN ; C DECLARE CURSOR ; Z T
        \\Q FETCH 2 FROM c
        \\=> T i:23 n:25 ; D 1|n1 ; D 2|n2 ; C FETCH 2 ; Z T
        \\Q MOVE ALL FROM c; FETCH c
        \\=> C MOVE 1 ; T i:23 n:25 ; C FETCH 0 ; Z T
        \\Q CLOSE c; COMMIT
        \\=> C CLOSE CURSOR ; C COMMIT ; Z I
        \\Q DECLARE c CURSOR FOR SELECT 1
        \\=> E 25P01 ; Z I
        \\Q DECLARE c CURSOR FOR SELECT 1; FETCH c
        \\=> C DECLARE CURSOR ; T ?column?:23 ; D 1 ; C FETCH 1 ; Z I
        \\Q BEGIN; DECLARE b BINARY CURSOR FOR SELECT 7::int8 AS x, 'abc' AS y; FETCH b; COMMIT
        \\=> C BEGIN ; C DECLARE CURSOR ; T x:20:b y:25:b ; D x0000000000000007|x616263
        \\.. ; C FETCH 1 ; C COMMIT ; Z I
    );
}

test "a function gives a client the names of its cursors" {
    try expectTranscript(
        \\Q CREATE FUNCTION open_it(c refcursor) RETURNS refcursor LANGUAGE plpgsql AS $$
        \\.. BEGIN OPEN c FOR SELECT i AS id FROM generate_series(1, 3) i; RETURN c; END $$
        \\=> C CREATE FUNCTION ; Z I
        \\P f~SELECT open_it($1)~
        \\D S f
        \\Q BEGIN
        \\=> 1 ; t 1790 ; T open_it:1790 ; C BEGIN ; Z T
        \\B ~f~~mine~
        \\D P 
        \\E
        \\D P mine
        \\S
        \\Q FETCH ALL FROM mine; COMMIT
        \\=> 2 ; T open_it:1790 ; D mine ; C SELECT 1 ; T id:23 ; Z T
        \\.. ; T id:23 ; D 1 ; D 2 ; D 3 ; C FETCH 3 ; C COMMIT ; Z I
    );
}

test "a driver describes a cursor that it has declared with parameters" {
    try expectTranscript(
        \\Q BEGIN
        \\=> C BEGIN ; Z T
        \\P f~FETCH FORWARD 2 FROM "s 1"~
        \\D S f
        \\P ~DECLARE "s 1" CURSOR FOR SELECT i + $1 AS id FROM generate_series(1, 3) i~20
        \\B ~~~10~
        \\E
        \\D P s 1
        \\S
        \\=> 1 ; t ; n ; 1 ; 2 ; C DECLARE CURSOR ; T id:20 ; Z T
        \\B ~f~~~
        \\D P 
        \\E
        \\B ~f~~~1
        \\D P 
        \\E
        \\S
        \\=> 2 ; T id:20 ; D 11 ; D 12 ; C FETCH 2 ; 2 ; T id:20:b ; D x000000000000000d
        \\.. ; C FETCH 1 ; Z T
        \\C P s 1
        \\B ~f~~~
        \\S
        \\=> 3 ; 2 ; Z T
        \\B ~f~~~
        \\E
        \\S
        \\=> 2 ; E 34000 ; Z E
        \\Q ROLLBACK
        \\=> C ROLLBACK ; Z I
        \\P ~DECLARE x CURSOR WITH HOLD FOR SELECT 1~
        \\B ~~~~
        \\E
        \\S
        \\B x~f~~~
        \\S
        \\Q CLOSE x
        \\=> 1 ; 2 ; C DECLARE CURSOR ; Z I ; E 42P03 ; Z I ; C CLOSE CURSOR ; Z I
    );
}

test "vectors in the binary format" {
    try expectTranscript(
        \\Q CREATE EXTENSION vector; CREATE TABLE t (v vector(2), h halfvec(2))
        \\=> C CREATE EXTENSION ; C CREATE TABLE ; Z I
        \\P s~INSERT INTO t VALUES ($1, $2) RETURNING *~
        \\B ~s~1~#000200003f800000c0200000§#000200003c00c100~1
        \\D P 
        \\E
        \\S
        \\=> 1 ; 2 ; T v:16386:b h:16388:b
        \\.. ; D x000200003f800000c0200000|x000200003c00c100 ; C INSERT 0 1 ; Z I
        \\Q SELECT v, h, v <-> h FROM t
        \\=> T v:16386 h:16388 ?column?:701 ; D [1,-2.5]|[1,-2.5]|0 ; C SELECT 1 ; Z I
        \\B ~s~1~#000100003f800000§#000200003c00c100~1
        \\E
        \\S
        \\=> 2 ; E 22000 ; Z I
        \\B ~s~1~#000200003f8000§#000200003c00c100~1
        \\S
        \\=> E 08P01 in unnamed portal parameter $1 ; Z I
        \\B ~s~1~#000200007fc00000c0200000§#000200003c00c100~1
        \\S
        \\=> E 22000 in unnamed portal parameter $1 ; Z I
    );
}

test "addresses of network cards and amounts of money in the binary format" {
    try expectTranscript(
        \\Q CREATE TABLE t (b MACADDR8, m MONEY)
        \\=> C CREATE TABLE ; Z I
        \\P s~INSERT INTO t VALUES ($1, $2) RETURNING b::MACADDR AS a, m~
        \\B ~s~1~#08002bfffe010203§#ffffffffffffff85~1
        \\D P 
        \\E
        \\S
        \\=> 1 ; 2 ; T a:829:b m:790:b ; D x08002b010203|xffffffffffffff85 ; C INSERT 0 1 ; Z I
        \\Q SELECT b, m FROM t
        \\=> T b:774 m:790 ; D 08:00:2b:ff:fe:01:02:03|-$1.23 ; C SELECT 1 ; Z I
        \\B ~s~1~#08002b0102§#ffffffffffffff85~1
        \\S
        \\=> E 08P01 in unnamed portal parameter $1 ; Z I
        \\B ~s~1~#08002b010203§#ffffffffffffff8500~1
        \\S
        \\=> E 22P03 in unnamed portal parameter $2 ; Z I
    );
}

test "places in the log in the binary format" {
    try expectTranscript(
        \\P s~SELECT $1::pg_lsn AS a~
        \\B ~s~1~#000000160000000a~1
        \\D P 
        \\E
        \\S
        \\=> 1 ; 2 ; T a:3220:b ; D x000000160000000a ; C SELECT 1 ; Z I
        \\B ~s~1~#00000016~1
        \\S
        \\=> E 08P01 in unnamed portal parameter $1 ; Z I
        \\Q SELECT '16/A'::pg_lsn AS a, '16/A'::pg_lsn - '16/0' AS b
        \\=> T a:3220 b:1700 ; D 16/A|10 ; C SELECT 1 ; Z I
    );
}

test "points in the binary format" {
    try expectTranscript(
        \\Q CREATE TABLE t (p POINT)
        \\=> C CREATE TABLE ; Z I
        \\P s~INSERT INTO t VALUES ($1) RETURNING p~
        \\B ~s~1~#3ff8000000000000c000000000000000~1
        \\D P 
        \\E
        \\S
        \\=> 1 ; 2 ; T p:600:b ; D x3ff8000000000000c000000000000000 ; C INSERT 0 1 ; Z I
        \\Q SELECT p, p[1] FROM t
        \\=> T p:600 p:701 ; D (1.5,-2)|-2 ; C SELECT 1 ; Z I
        \\B ~s~1~#3ff8000000000000~1
        \\S
        \\=> E 08P01 in unnamed portal parameter $1 ; Z I
    );
}

test "strings of bits in the binary format" {
    try expectTranscript(
        \\Q CREATE TABLE t (b BIT(4), v BIT VARYING(6))
        \\=> C CREATE TABLE ; Z I
        \\P s~INSERT INTO t VALUES ($1, $2) RETURNING *~
        \\B ~s~1~#00000004a0§#0000000560~1
        \\D P 
        \\E
        \\S
        \\=> 1 ; 2 ; T b:1560:b v:1562:b ; D x00000004a0|x0000000560 ; C INSERT 0 1 ; Z I
        \\Q SELECT b, v, b || v, b::integer FROM t
        \\=> T b:1560 v:1562 ?column?:1562 b:23 ; D 1010|01100|101001100|10 ; C SELECT 1 ; Z I
        \\B ~s~1~#0000000560§#0000000560~1
        \\E
        \\S
        \\=> 2 ; E 22026 ; Z I
        \\B ~s~1~#00000004§#0000000560~1
        \\S
        \\=> E 08P01 in unnamed portal parameter $1 ; Z I
        \\B ~s~1~#ffffffff§#0000000560~1
        \\S
        \\=> E 22P03 in unnamed portal parameter $1 ; Z I
    );
}

test "hstore in the binary format" {
    try expectTranscript(
        \\Q CREATE EXTENSION hstore; CREATE TABLE t (h hstore)
        \\=> C CREATE EXTENSION ; C CREATE TABLE ; Z I
        \\P s~INSERT INTO t VALUES ($1) RETURNING *~
        \\B ~s~1~#0000000200000002626200000000000000016100000000~1
        \\D P 
        \\E
        \\S
        \\=> 1 ; 2 ; T h:16390:b
        \\.. ; D x0000000200000001610000000000000002626200000000 ; C INSERT 0 1 ; Z I
        \\Q SELECT h, h -> 'a' FROM t
        \\=> T h:16390 ?column?:25 ; D "a"=>"", "bb"=>""| ; C SELECT 1 ; Z I
        \\B ~s~1~#0000000100000001610000000562~1
        \\S
        \\=> E 08P01 in unnamed portal parameter $1 ; Z I
        \\B ~s~1~#00000001ffffffff0000000162~1
        \\S
        \\=> E 22004 in unnamed portal parameter $1 ; Z I
    );
}

test "an array of nothing but NULL has a type" {
    try expectTranscript(
        \\Q SELECT ARRAY[NULL], ARRAY[NULL, 1]
        \\=> T array:1009 array:1007 ; D {NULL}|{NULL,1} ; C SELECT 1 ; Z I
        \\P ~SELECT ARRAY[NULL]~
        \\B ~~~~1
        \\D P 
        \\E
        \\S
        \\=> 1 ; 2 ; T array:1009:b
        \\.. ; D x0000000100000001000000190000000100000001ffffffff ; C SELECT 1 ; Z I
    );
}

test "a value has the type that the client gave it, in both formats" {
    // The type of a VARCHAR was TEXT in the answer, a "char" had no binary format, and rows in an
    // array were said to be a text.
    try expectTranscript(
        \\P ~SELECT $1, $2, $3~1043,1042,18
        \\B ~~0,0,1~abc,d,#69~1
        \\D P
        \\E
        \\S
        \\=> 1 ; 2 ; T ?column?:1043:b ?column?:1042:b ?column?:18:b ; D x616263|x64|x69 ; C
        \\.. SELECT 1 ; Z I
        \\P ~SELECT $1, ''::"char"~1002
        \\B ~~1~#0000000100000000000000120000000100000001000000016e~0,1
        \\D P
        \\E
        \\S
        \\=> 1 ; 2 ; T ?column?:1002 char:18:b ; D {n}|x00 ; C SELECT 1 ; Z I
        \\P ~SELECT ARRAY[ROW(1::bigint, 'a')]~
        \\B ~~~~1
        \\D P
        \\E
        \\S
        \\=> 1 ; 2 ; T array:2287:b ; D x000000010000000000
        \\..0008c900000001000000010000001d0000000200000014000000080000000000000001000000190000000161
        \\.. ; C SELECT 1 ; Z I
        \\P ~SELECT to_tsvector('a fox') @@ $1, $1, $2~3615,3614
        \\B ~~1,0~#00000001010000666f7800,'fox':2A~1
        \\D P
        \\E
        \\S
        \\=> 1 ; 2 ; T ?column?:16:b ?column?:3615:b ?column?:3614:b ; D
        \\.. x01|x00000001010000666f7800|x00000001666f78000001c002 ; C SELECT 1 ; Z I
    );
}

test "the types of the parameters decide which procedure a CALL means" {
    try expectTranscript(
        \\Q CREATE PROCEDURE p(anyelement) LANGUAGE sql AS 'SELECT 1'
        \\=> C CREATE PROCEDURE ; Z I
        \\Q CREATE PROCEDURE p(INOUT a INTEGER) LANGUAGE sql AS 'SELECT a + 2'
        \\=> C CREATE PROCEDURE ; Z I
        \\Q CREATE PROCEDURE q(INOUT a INTEGER, b TEXT) LANGUAGE plpgsql AS 'BEGIN a := a + 1; END'
        \\=> C CREATE PROCEDURE ; Z I
        \\Q CREATE PROCEDURE q(INOUT a INTEGER, b DATE) LANGUAGE plpgsql AS 'BEGIN a := a + 100;
        \\.. END'
        \\=> C CREATE PROCEDURE ; Z I
        \\P a~CALL p($1)~25
        \\D S a
        \\B ~a~~5~
        \\E 
        \\S
        \\=> 1 ; t 25 ; n ; 2 ; C CALL ; Z I
        \\P b~CALL p($1)~23
        \\D S b
        \\B ~b~~5~
        \\E 
        \\B ~b~~NULL~
        \\E 
        \\S
        \\=> 1 ; t 23 ; T a:23 ; 2 ; D 7 ; C CALL ; 2 ; D NULL ; C CALL ; Z I
        \\P c~CALL q($1, $2)~23,25
        \\D S c
        \\B ~c~~5,2024-01-02~
        \\E 
        \\B ~c~~5,NULL~
        \\E 
        \\S
        \\=> 1 ; t 23 25 ; T a:23 ; 2 ; D 6 ; C CALL ; 2 ; D 6 ; C CALL ; Z I
        \\P d~CALL q($1, $2)~23,1082
        \\D S d
        \\B ~d~~5,2024-01-02~
        \\E 
        \\B ~d~~5,NULL~
        \\E 
        \\S
        \\=> 1 ; t 23 1082 ; T a:23 ; 2 ; D 105 ; C CALL ; 2 ; D 105 ; C CALL ; Z I
        \\P e~CALL q($1, $2)~
        \\S
        \\=> 1 ; Z I
        \\P f~CALL p($1)~
        \\S
        \\=> E 42725 at 6 ; Z I
    );
}

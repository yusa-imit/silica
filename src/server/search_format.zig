//! The binary formats of TSVECTOR and TSQUERY, which some drivers ask for (Npgsql).
//!
//! Reference: `tsvectorsend` and `tsquerysend` in PostgreSQL's src/backend/utils/adt.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Reader = std.Io.Reader;
const Writer = std.Io.Writer;
const silica = @import("silica");
const Node = silica.search_query.Node;
const Operand = silica.search_query.Operand;
const Query = silica.search_query.Query;
const search_query = silica.search_query;
const search_vector = silica.search_vector;
const Vector = search_vector.Vector;
const Weight = search_vector.Weight;

pub const ReadError = error{ OutOfMemory, InvalidBinaryValue, InvalidEncoding };
pub const WriteError = search_vector.Error || Writer.Error;

const invalid = error.InvalidBinaryValue;

/// The place of a word: its number, and its weight from D to A.
const PackedPlace = packed struct(u16) { number: u14, weight: u2 };

/// The words, each with its places.
pub fn writeVector(arena: Allocator, writer: *Writer, text: []const u8) WriteError!void {
    const vector: Vector = try .parse(arena, text);
    try writer.writeInt(u32, @intCast(vector.words.len), .big);
    for (vector.words) |word| {
        try writeWord(writer, word.text);
        try writer.writeInt(u16, @intCast(word.places.len), .big);
        for (word.places) |place| {
            const own: PackedPlace = .{
                .number = @intCast(place.number),
                .weight = @intCast(@backingInt(place.weight)),
            };
            try writer.writeInt(u16, @bitCast(own), .big);
        }
    }
}

/// The text of a vector.
pub fn readVector(arena: Allocator, bytes: []const u8) ReadError![]const u8 {
    var reader: Reader = .fixed(bytes);
    const count = reader.takeInt(u32, .big) catch return invalid;
    // Each word has its end and the number of its places.
    if (count > bytes.len / 3) return invalid;
    const words = try arena.alloc(search_vector.Word, count);
    for (words) |*word| {
        const text = try readWord(&reader);
        const place_count = reader.takeInt(u16, .big) catch return invalid;
        if (place_count > search_vector.place_count_max) return invalid;
        const places = try arena.alloc(search_vector.Place, place_count);
        for (places, 0..) |*place, i| {
            const own: PackedPlace = @bitCast(reader.takeInt(u16, .big) catch return invalid);
            place.* = .{ .number = own.number, .weight = @fromBackingInt(own.weight) };
            const last = if (i == 0) 0 else places[i - 1].number;
            if (place.number <= last) return invalid;
        }
        word.* = .{ .text = text, .places = places };
    }
    if (reader.bufferedLen() > 0) return invalid;
    const vector: Vector = try .of(arena, words);
    return vector.toText(arena);
}

const Kind = enum(u8) { word = 1, operator = 2 };
const Operator = enum(u8) { not = 1, all = 2, any = 3, phrase = 4 };

/// Each operator comes before what it stands between: first the right side, then the left one.
pub fn writeQuery(arena: Allocator, writer: *Writer, text: []const u8) WriteError!void {
    const query: Query = try .parse(arena, text);
    try writer.writeInt(u32, @intCast(query.size()), .big);
    if (query.root) |root| try writeNode(writer, root);
}

fn writeNode(writer: *Writer, node: Node) Writer.Error!void {
    switch (node) {
        .word => |word| {
            try writer.writeAll(&.{
                @backingInt(Kind.word),
                word.weights.bits.mask,
                @intFromBool(word.is_start),
            });
            try writeWord(writer, word.text);
        },
        .not => |inner| {
            try writeOperator(writer, .not);
            try writeNode(writer, inner.*);
        },
        .all, .any => |parts| try writeList(writer, if (node == .all) .all else .any, parts),
        .phrase => |phrase| {
            var rest = phrase.others;
            while (rest.len > 0) : (rest = rest[0 .. rest.len - 1]) {
                const last = &rest[rest.len - 1];
                try writeOperator(writer, .phrase);
                try writer.writeInt(u16, last.distance, .big);
                try writeNode(writer, last.node);
            }
            try writeNode(writer, phrase.first.*);
        },
        .gone => unreachable, // SAFETY: The text of a query has no such word.
    }
}

/// `a & b & c` is `(a & b) & c`.
fn writeList(writer: *Writer, operator: Operator, parts: []const Node) Writer.Error!void {
    var rest = parts;
    while (rest.len > 1) : (rest = rest[0 .. rest.len - 1]) {
        try writeOperator(writer, operator);
        try writeNode(writer, rest[rest.len - 1]);
    }
    try writeNode(writer, rest[0]);
}

fn writeOperator(writer: *Writer, operator: Operator) Writer.Error!void {
    try writer.writeAll(&.{ @backingInt(Kind.operator), @backingInt(operator) });
}

/// The text of a query.
pub fn readQuery(arena: Allocator, bytes: []const u8) ReadError![]const u8 {
    var parser: QueryReader = .{ .arena = arena, .reader = .fixed(bytes) };
    parser.left = parser.reader.takeInt(u32, .big) catch return invalid;
    const query: Query = .{ .root = if (parser.left == 0) null else try parser.node(0) };
    if (parser.left > 0 or parser.reader.bufferedLen() > 0) return invalid;
    return query.toText(arena);
}

const QueryReader = struct {
    arena: Allocator,
    reader: Reader,
    /// How many words and operators have to come.
    left: u32 = 0,

    fn node(self: *QueryReader, depth: usize) ReadError!Node {
        if (self.left == 0 or depth > search_query.depth_max) return invalid;
        self.left -= 1;
        const kind = std.enums.fromInt(Kind, try self.byte()) orelse return invalid;
        if (kind == .word) return .{ .word = try self.word() };
        const operator = std.enums.fromInt(Operator, try self.byte()) orelse return invalid;
        switch (operator) {
            .not => return .{ .not = try self.kept(try self.node(depth + 1)) },
            .all, .any => {
                const right = try self.node(depth + 1);
                const left_side = try self.node(depth + 1);
                // Without parentheses if it is the same operator again.
                const before: []const Node = if (operator == .all and left_side == .all)
                    left_side.all
                else if (operator == .any and left_side == .any)
                    left_side.any
                else
                    &.{left_side};
                const parts = try std.mem.concat(self.arena, Node, &.{ before, &.{right} });
                return if (operator == .all) .{ .all = parts } else .{ .any = parts };
            },
            .phrase => {
                const distance = self.reader.takeInt(u16, .big) catch return invalid;
                if (distance > search_query.distance_max) return invalid;
                const right = try self.node(depth + 1);
                const left_side = try self.node(depth + 1);
                const Follower = Node.Follower;
                const last: Follower = .{ .distance = distance, .node = right };
                const is_phrase = left_side == .phrase;
                const before: []const Follower = if (is_phrase) left_side.phrase.others else &.{};
                return .{ .phrase = .{
                    .first = if (is_phrase) left_side.phrase.first else try self.kept(left_side),
                    .others = try std.mem.concat(self.arena, Follower, &.{ before, &.{last} }),
                } };
            },
        }
    }

    fn kept(self: *QueryReader, own: Node) ReadError!*const Node {
        const to = try self.arena.create(Node);
        to.* = own;
        return to;
    }

    fn word(self: *QueryReader) ReadError!Operand {
        const weights = try self.byte();
        if (weights > 0xf) return invalid;
        const is_start = try self.byte() != 0;
        return .{
            .text = try readWord(&self.reader),
            .weights = .{ .bits = .{ .mask = @intCast(weights) } },
            .is_start = is_start,
        };
    }

    fn byte(self: *QueryReader) ReadError!u8 {
        return self.reader.takeByte() catch invalid;
    }
};

/// The longest word that a document can have in PostgreSQL.
const word_size_max = 2046;

fn writeWord(writer: *Writer, text: []const u8) Writer.Error!void {
    try writer.writeAll(text);
    try writer.writeByte(0);
}

fn readWord(reader: *Reader) ReadError![]const u8 {
    const text = reader.takeSentinel(0) catch return invalid;
    if (text.len == 0 or text.len > word_size_max) return invalid;
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidEncoding;
    return text;
}

test "the formats of PostgreSQL" {
    // SELECT encode(tsvectorsend('...'), 'hex')
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const Case = struct { []const u8, []const u8 };
    const vectors = [_]Case{
        .{ "", "00000000" },
        .{ "'a' 'cat' 'fat'", "0000000361000000636174000000666174000000" },
        .{
            "'fox':2A,4 'jump':4B 'quick':2C 'the':1",
            "00000004666f78000002c00200046a756d700000018004717569636b00000140027468650000010001",
        },
        .{ "'a''b' 'c':16383", "00000002612762000000630000013fff" },
    };
    const queries = [_]Case{
        .{ "", "00000000" },
        .{ "'fat':AB & 'cat':*", "00000003020201000163617400010c0066617400" },
        .{
            "'a' & 'b' & 'c' | !'d'",
            "0000000802030201010000640002020100006300020201000062000100006100",
        },
        .{
            "'a' <-> 'b' <2> 'c'",
            "000000050204000201000063000204000101000062000100006100",
        },
        .{
            "'a' <-> ( 'b' <2> 'c' )",
            "000000050204000102040002010000630001000062000100006100",
        },
        .{
            "!( 'a' | 'b' ) & 'c'",
            "00000006020201000063000201020301000062000100006100",
        },
        .{ "!!'a'", "00000003020102010100006100" },
        .{ "'it is':*CD <0> 'x'", "00000003020400000100007800010301697420697300" },
    };
    for ([_][]const Case{ &vectors, &queries }, [_]bool{ true, false }) |cases, is_vector| {
        for (cases) |case| {
            const text, const digits = case;
            errdefer std.log.err("{s}", .{text});
            const gpa = arena.allocator();
            var written: Writer.Allocating = .init(gpa);
            const write = if (is_vector) &writeVector else &writeQuery;
            try write(gpa, &written.writer, text);
            try std.testing.expectFmt(digits, "{x}", .{written.written()});
            const read = if (is_vector) &readVector else &readQuery;
            try std.testing.expectEqualStrings(text, try read(gpa, written.written()));
        }
    }
}

//! `hstore`, the type of the extension `hstore`: texts, or NULLs, under keys that are texts too. It
//! is as in PostgreSQL 16.
//!
//! A value is one byte for its type, see `extended.zig`, and the count of its pairs. Behind it
//! stands where each key and each value ends, and then come the keys and the values themselves, a
//! key before its value. The numbers have 4 bytes, the lowest one first, and can stand at any
//! address.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const Writer = std.Io.Writer;
const assert = std.debug.assert;

const json = @import("json.zig");
const Kind = @import("extended.zig").Kind;
const reason = @import("reason.zig");
const Value = @import("executor.zig").Value;

pub const Error = error{ OutOfMemory, InvalidValue };

pub const Pair = struct {
    key: []const u8,
    value: ?[]const u8,

    fn isBefore(_: void, a: Pair, b: Pair) bool {
        return orderOfKeys(a.key, b.key) == .lt;
    }
};

const head_size = 1 + 4;
const pairs_max = std.math.maxInt(u31) / 8;
/// The bit of an end that says that the value is NULL.
const null_bit: u32 = 1 << 31;

/// What a value holds. It lives as long as its bytes.
pub const Pairs = struct {
    count: usize,
    /// Of all keys and values, one behind the other.
    ends: []const u8,
    texts: []const u8,

    pub fn of(value: []const u8) Pairs {
        assert(value[0] == @backingInt(Kind.hstore));
        const count = std.mem.readInt(u32, value[1..head_size], .little);
        const rest = value[head_size..];
        return .{ .count = count, .ends = rest[0 .. 8 * count], .texts = rest[8 * count ..] };
    }

    pub fn at(self: *const Pairs, place: usize) Pair {
        return .{ .key = self.textAt(2 * place).?, .value = self.textAt(2 * place + 1) };
    }

    /// Null is NULL.
    fn textAt(self: *const Pairs, index: usize) ?[]const u8 {
        const end = self.endAt(index);
        const start = if (index == 0) 0 else self.endAt(index - 1) & ~null_bit;
        return if (end & null_bit != 0) null else self.texts[start..end];
    }

    fn endAt(self: *const Pairs, index: usize) u32 {
        return std.mem.readInt(u32, self.ends[4 * index ..][0..4], .little);
    }

    /// The value of a key. Null if there is no such key, or if its value is NULL.
    pub fn valueOf(self: *const Pairs, key: []const u8) ?[]const u8 {
        return self.at(self.find(key) orelse return null).value;
    }

    /// The place of a key, or null if there is none.
    pub fn find(self: *const Pairs, key: []const u8) ?usize {
        var first: usize = 0;
        var last = self.count;
        while (first < last) {
            const middle = first + (last - first) / 2;
            switch (orderOfKeys(self.textAt(2 * middle).?, key)) {
                .eq => return middle,
                .lt => first = middle + 1,
                .gt => last = middle,
            }
        }
        return null;
    }

    pub fn has(self: *const Pairs, key: []const u8) bool {
        return self.find(key) != null;
    }

    /// Whether the pair is one of them.
    pub fn hasPair(self: *const Pairs, pair: Pair) bool {
        const place = self.find(pair.key) orelse return false;
        const own = self.at(place).value orelse return pair.value == null;
        return std.mem.eql(u8, own, pair.value orelse return false);
    }

    /// The caller owns the list, whose texts are those of the value.
    pub fn list(self: *const Pairs, gpa: Allocator) Allocator.Error![]Pair {
        const result = try gpa.alloc(Pair, self.count);
        for (result, 0..) |*pair, i| pair.* = self.at(i);
        return result;
    }
};

/// The shorter one comes first.
fn orderOfKeys(a: []const u8, b: []const u8) Order {
    if (a.len != b.len) return std.math.order(a.len, b.len);
    return std.mem.order(u8, a, b);
}

/// Whether bytes of a file are a value.
pub fn isValid(value: []const u8) bool {
    if (value.len < head_size) return false;
    const count = std.mem.readInt(u32, value[1..head_size], .little);
    if (count > (value.len - head_size) / 8) return false;
    const pairs: Pairs = .of(value);
    var last: usize = 0;
    for (0..2 * pairs.count) |i| {
        const end = pairs.endAt(i);
        const is_null = end & null_bit != 0;
        const place = end & ~null_bit;
        if (place < last or place > pairs.texts.len) return false;
        if (is_null and (i % 2 == 0 or place != last)) return false;
        last = place;
    }
    return last == pairs.texts.len;
}

/// The value with these pairs, which get another order. Of several with the same key, the first one
/// stays. The caller owns it.
pub fn create(gpa: Allocator, pairs: []Pair) Error![]u8 {
    std.mem.sort(Pair, pairs, {}, Pair.isBefore);
    var count: usize = 0;
    var size: usize = 0;
    for (pairs) |pair| {
        if (count > 0 and std.mem.eql(u8, pairs[count - 1].key, pair.key)) continue;
        pairs[count] = pair;
        count += 1;
        size += pair.key.len + if (pair.value) |value| value.len else 0;
    }
    if (count > pairs_max or size >= null_bit) {
        const text = "the pairs of an hstore take more than {d} bytes";
        return reason.give(error.InvalidValue, "54000", text, .{null_bit});
    }
    const result = try gpa.alloc(u8, head_size + 8 * count + size);
    result[0] = @backingInt(Kind.hstore);
    std.mem.writeInt(u32, result[1..head_size], @intCast(count), .little);
    const rest = result[head_size..];
    const ends, const texts = .{ rest[0 .. 8 * count], rest[8 * count ..] };
    var end: u32 = 0;
    for (pairs[0..count], 0..) |pair, i| {
        for ([_]?[]const u8{ pair.key, pair.value }, 0..) |text, part| {
            if (text) |own| {
                @memcpy(texts[end..][0..own.len], own);
                end += @intCast(own.len);
            }
            const mark = if (text == null) end | null_bit else end;
            std.mem.writeInt(u32, ends[4 * (2 * i + part) ..][0..4], mark, .little);
        }
    }
    assert(end == size);
    return result;
}

/// Of the keys and values in an array, one behind the other or in rows of two.
pub fn ofArray(gpa: Allocator, elements: []const Value) (Error || error{TypeError})![]u8 {
    const has_rows = elements.len > 0 and elements[0] == .array;
    if (!has_rows and elements.len % 2 != 0) {
        return refuseArray("array must have even number of elements");
    }
    const count = if (has_rows) elements.len else elements.len / 2;
    const pairs = try gpa.alloc(Pair, count);
    defer gpa.free(pairs);
    for (pairs, 0..) |*pair, i| {
        const both = if (has_rows) elements[i].array else elements[2 * i ..][0..2];
        if (both.len > 0 and both[0] == .array) return refuseDimensions();
        if (both.len != 2) return refuseArray("array must have two columns");
        pair.* = .{
            .key = try textOf(both[0]) orelse return refuseNullKey(),
            .value = try textOf(both[1]),
        };
    }
    return create(gpa, pairs);
}

/// Of keys, and of a value for each of them. Without `values`, all of them are NULL.
pub fn ofArrays(
    gpa: Allocator,
    keys: []const Value,
    values: ?[]const Value,
) (Error || error{TypeError})![]u8 {
    for ([_][]const Value{ keys, values orelse &.{} }) |list| {
        if (list.len > 0 and list[0] == .array) return refuseDimensions();
    }
    if (values) |list| if (list.len != keys.len) {
        return refuseArray("arrays must have same bounds");
    };
    const pairs = try gpa.alloc(Pair, keys.len);
    defer gpa.free(pairs);
    for (pairs, keys, 0..) |*pair, key, i| pair.* = .{
        .key = try textOf(key) orelse return refuseNullKey(),
        .value = if (values) |list| try textOf(list[i]) else null,
    };
    return create(gpa, pairs);
}

/// The value with one more pair, or another value for its key. Null is a NULL, which has no pairs.
/// The caller owns the result.
pub fn with(gpa: Allocator, old: ?[]const u8, pair: Pair) Error![]u8 {
    const count = if (old) |value| Pairs.of(value).count else 0;
    const pairs = try gpa.alloc(Pair, 1 + count);
    defer gpa.free(pairs);
    pairs[0] = pair; // The first one with a key stays.
    for (pairs[1..], 0..) |*to, i| to.* = Pairs.of(old.?).at(i);
    return create(gpa, pairs);
}

/// Null is NULL.
pub fn textOf(value: Value) error{TypeError}!?[]const u8 {
    return switch (value) {
        .null_value => null,
        .text => |text| text,
        else => error.TypeError,
    };
}

pub fn refuseSubscripts() Error {
    const text = "hstore allows only one subscript";
    return reason.give(error.InvalidValue, "0A000", text, .{});
}

fn refuseArray(comptime text: []const u8) Error {
    return reason.give(error.InvalidValue, "2202E", text, .{});
}

pub fn refuseDimensions() Error {
    return refuseArray("wrong number of array subscripts");
}

pub fn refuseNullKey() Error {
    const text = "null value not allowed for hstore key";
    return reason.give(error.InvalidValue, "22004", text, .{});
}

// ── Texts ────────────────────────

/// `"name"=>"Kim", age=>7, "phone"=>NULL`. The caller owns the value.
pub fn read(gpa: Allocator, text: []const u8) Error![]u8 {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var reader: Reader = .{ .arena = arena, .text = text };
    var pairs: std.ArrayList(Pair) = .empty;
    while (try reader.nextWord(.key)) |key| {
        try reader.expect('=');
        if (reader.at() != @as(?u8, '>')) return reader.refuse();
        reader.place += 1;
        const value = try reader.nextWord(.value) orelse return reader.refuseEnd();
        const is_null = !value.is_quoted and std.ascii.eqlIgnoreCase(value.text, "null");
        try pairs.append(arena, .{ .key = key.text, .value = if (is_null) null else value.text });
        reader.skipBlanks();
        if (reader.at() == null) break;
        try reader.expect(',');
    }
    return create(gpa, pairs.items);
}

const Reader = struct {
    arena: Allocator,
    text: []const u8,
    place: usize = 0,

    const Word = struct { text: []const u8, is_quoted: bool };

    fn at(self: *const Reader) ?u8 {
        return if (self.place < self.text.len) self.text[self.place] else null;
    }

    fn skipBlanks(self: *Reader) void {
        while (self.at()) |byte| : (self.place += 1) if (!isBlank(byte)) return;
    }

    fn isBlank(byte: u8) bool {
        return switch (byte) {
            ' ', '\t', '\n', '\r', '\x0b', '\x0c' => true,
            else => false,
        };
    }

    /// The next character that is no blank.
    fn expect(self: *Reader, wanted: u8) Error!void {
        self.skipBlanks();
        if (self.at() != wanted) return self.refuse();
        self.place += 1;
    }

    /// Null if nothing comes any more. A `=` ends a key, and a `,` a value.
    fn nextWord(self: *Reader, what: enum { key, value }) Error!?Word {
        self.skipBlanks();
        const first = self.at() orelse return null;
        if (first == '"') return try self.quotedWord();
        if (first == '=' and what == .key) return self.refuse();
        var word: std.ArrayList(u8) = .empty;
        // PostgreSQL takes any character for the first one of a value, a `,` too.
        while (self.at()) |byte| : (self.place += 1) {
            const is_first = word.items.len == 0;
            const is_end = byte == @as(u8, if (what == .key) '=' else ',');
            if (isBlank(byte) or (is_end and !is_first)) break;
            if (byte == '\\') {
                self.place += 1;
                try word.append(self.arena, self.at() orelse return self.refuseEnd());
            } else try word.append(self.arena, byte);
        }
        return .{ .text = word.items, .is_quoted = false };
    }

    fn quotedWord(self: *Reader) Error!Word {
        self.place += 1;
        var word: std.ArrayList(u8) = .empty;
        while (self.at()) |byte| : (self.place += 1) switch (byte) {
            '"' => {
                self.place += 1;
                return .{ .text = word.items, .is_quoted = true };
            },
            '\\' => {
                self.place += 1;
                try word.append(self.arena, self.at() orelse break);
            },
            else => try word.append(self.arena, byte),
        };
        return self.refuseEnd();
    }

    fn refuse(self: *const Reader) Error {
        const rest = self.text[self.place..];
        if (rest.len == 0) return self.refuseEnd();
        const size = std.unicode.utf8ByteSequenceLength(rest[0]) catch 1;
        const args = .{ rest[0..@min(size, rest.len)], self.place };
        const text = "syntax error in hstore, near \"{s}\" at position {d}";
        return reason.give(error.InvalidValue, "42601", text, args);
    }

    fn refuseEnd(_: *const Reader) Error {
        const text = "syntax error in hstore: unexpected end of string";
        return reason.give(error.InvalidValue, "42601", text, .{});
    }
};

pub fn write(out: *Writer, value: []const u8) Writer.Error!void {
    const pairs: Pairs = .of(value);
    for (0..pairs.count) |i| {
        const pair = pairs.at(i);
        if (i > 0) try out.writeAll(", ");
        try writeQuoted(out, pair.key);
        try out.writeAll("=>");
        if (pair.value) |text| try writeQuoted(out, text) else try out.writeAll("NULL");
    }
}

fn writeQuoted(out: *Writer, text: []const u8) Writer.Error!void {
    try out.writeByte('"');
    for (text) |byte| {
        if (byte == '"' or byte == '\\') try out.writeByte('\\');
        try out.writeByte(byte);
    }
    try out.writeByte('"');
}

// ── JSON ────────────────────────

/// What becomes of the values. `loose` makes numbers and booleans of those that look like them.
pub const JsonValues = enum { texts, loose };

/// `{"name": "Kim", "phone": null}`. The caller owns it.
pub fn toJson(gpa: Allocator, value: []const u8, values: JsonValues) Allocator.Error![]u8 {
    var text: Writer.Allocating = .init(gpa);
    errdefer text.deinit();
    writeJson(&text.writer, value, values) catch return error.OutOfMemory;
    return text.toOwnedSlice();
}

/// As `toJson`.
pub fn writeJson(out: *Writer, value: []const u8, values: JsonValues) Writer.Error!void {
    const pairs: Pairs = .of(value);
    try out.writeByte('{');
    for (0..pairs.count) |i| {
        const pair = pairs.at(i);
        if (i > 0) try out.writeAll(", ");
        try json.writeString(out, pair.key);
        try out.writeAll(": ");
        const own = pair.value orelse {
            try out.writeAll("null");
            continue;
        };
        const plain: ?[]const u8 = if (values == .texts)
            null
        else if (std.mem.eql(u8, own, "t"))
            "true"
        else if (std.mem.eql(u8, own, "f"))
            "false"
        else if (isJsonNumber(own)) own else null;
        if (plain) |text| try out.writeAll(text) else try json.writeString(out, own);
    }
    try out.writeByte('}');
}

/// Whether JSON writes a number like that.
fn isJsonNumber(text: []const u8) bool {
    if (text.len == 0 or !std.ascii.isDigit(text[text.len - 1])) return false;
    if (text[0] != '-' and !std.ascii.isDigit(text[0])) return false;
    json.check(text) catch return false;
    return true;
}

// ── Orders ────────────────────────

/// PostgreSQL says of its order only that there is one. This is the same.
pub fn order(a: []const u8, b: []const u8) Order {
    const left, const right = .{ Pairs.of(a), Pairs.of(b) };
    if (left.count == 0 or right.count == 0) return std.math.order(left.count, right.count);
    const texts = std.mem.order(u8, left.texts, right.texts);
    if (texts != .eq) return texts;
    if (left.count != right.count) return std.math.order(left.count, right.count);
    for (0..2 * left.count) |i| {
        const own, const other = .{ left.endAt(i), right.endAt(i) };
        const ends = std.math.order(own & ~null_bit, other & ~null_bit);
        if (ends != .eq) return ends;
        if (own != other) return std.math.order(own, other);
    }
    return .eq;
}

/// Bytes with the order of the values.
pub fn appendKey(gpa: Allocator, key: *std.ArrayList(u8), value: []const u8) Allocator.Error!void {
    const pairs: Pairs = .of(value);
    try key.append(gpa, @intFromBool(pairs.count > 0));
    if (pairs.count == 0) return;
    for (pairs.texts) |byte| {
        try key.append(gpa, byte);
        if (byte == 0) try key.append(gpa, 0xff); // The end is two zeros.
    }
    try key.appendSlice(gpa, &.{ 0, 0 });
    var number: [4]u8 = undefined;
    std.mem.writeInt(u32, &number, @intCast(pairs.count), .big);
    try key.appendSlice(gpa, &number);
    for (0..2 * pairs.count) |i| {
        const end = pairs.endAt(i);
        // The end counts before the NULL.
        std.mem.writeInt(u32, &number, std.math.rotl(u32, end, 1), .big);
        try key.appendSlice(gpa, &number);
    }
}

// ── The protocol ────────────────────────

pub fn writeBinary(out: *Writer, value: []const u8) Writer.Error!void {
    const pairs: Pairs = .of(value);
    try out.writeInt(u32, @intCast(pairs.count), .big);
    for (0..pairs.count) |i| {
        const pair = pairs.at(i);
        for ([_]?[]const u8{ pair.key, pair.value }) |text| {
            try out.writeInt(i32, if (text) |own| @intCast(own.len) else -1, .big);
            try out.writeAll(text orelse "");
        }
    }
}

/// The caller owns the value.
pub fn readBinary(gpa: Allocator, bytes: []const u8) Error![]u8 {
    var rest = bytes;
    const count = try nextNumber(&rest);
    if (count < 0 or count > pairs_max) {
        const text = "number of pairs ({d}) exceeds the maximum allowed ({d})";
        return reason.give(error.InvalidValue, "54000", text, .{ count, pairs_max });
    }
    if (count > rest.len / 8) return refuseShort();
    const pairs = try gpa.alloc(Pair, @intCast(count));
    defer gpa.free(pairs);
    for (pairs) |*pair| {
        const key = try nextText(&rest) orelse return refuseNullKey();
        pair.* = .{ .key = key, .value = try nextText(&rest) };
    }
    if (rest.len > 0) {
        const text = "incorrect binary data format";
        return reason.give(error.InvalidValue, "22P03", text, .{});
    }
    return create(gpa, pairs);
}

fn nextNumber(rest: *[]const u8) Error!i32 {
    if (rest.len < 4) return refuseShort();
    defer rest.* = rest.*[4..];
    return std.mem.readInt(i32, rest.*[0..4], .big);
}

fn nextText(rest: *[]const u8) Error!?[]const u8 {
    const length = try nextNumber(rest);
    if (length < 0) return null;
    const size: usize = @intCast(length);
    if (size > rest.len) return refuseShort();
    defer rest.* = rest.*[size..];
    return rest.*[0..size];
}

fn refuseShort() Error {
    const text = "insufficient data left in message";
    return reason.give(error.InvalidValue, "08P01", text, .{});
}

// ── Tests ────────────────────────

const testing = std.testing;

test "the bytes of an index have the order of the values" {
    const texts = [_][]const u8{
        "",               "a=>1",         "a=>NULL",
        "a=>\"\"",        "a=>1, b=>2",   "ab=>1",
        "\"a\x00\"=>1",   "a=>\"\x001\"", "b=>NULL",
        "a=>1b, c=>\"\"", "a1b=>c",       "a=>NULL, b=>1",
        "a=>b1",          "a=>\"\xff\"",  "\"\"=>\"\"",
        "\"\"=>NULL",
    };
    for (texts) |left| for (texts) |right| {
        const a = try read(testing.allocator, left);
        defer testing.allocator.free(a);
        const b = try read(testing.allocator, right);
        defer testing.allocator.free(b);
        try testing.expect(isValid(a));
        var keys: [2]std.ArrayList(u8) = .{ .empty, .empty };
        defer for (&keys) |*key| key.deinit(testing.allocator);
        try appendKey(testing.allocator, &keys[0], a);
        try appendKey(testing.allocator, &keys[1], b);
        try testing.expectEqual(order(a, b), std.mem.order(u8, keys[0].items, keys[1].items));
    };
}

test "damaged bytes are no value" {
    const value = try read(testing.allocator, "a=>1, bc=>NULL");
    defer testing.allocator.free(value);
    try testing.expect(isValid(value));
    for (0..value.len) |length| try testing.expect(!isValid(value[0..length]));
    for (head_size..head_size + 16) |place| {
        value[place] ^= 0x40;
        defer value[place] ^= 0x40;
        try testing.expect(!isValid(value));
    }
}

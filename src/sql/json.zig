//! JSON texts, as PostgreSQL reads, orders and writes them.
//!
//! A JSON value keeps the text that a statement gave. A JSONB value has one text for equal
//! documents, but for the zeros at the end of a number: the keys of an object are in order and
//! there once, and only the blanks that PostgreSQL shows are left. So the functions for JSONB can
//! read two texts side by side, without a tree of either.
//!
//! Reference: https://www.postgresql.org/docs/16/datatype-json.html and jsonb_util.c.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const Writer = std.Io.Writer;
const assert = std.debug.assert;

/// How many arrays and objects a value can be in. PostgreSQL has a limit for its stack.
const depth_max = 1000;
/// The digits that a NUMERIC of PostgreSQL can have before and after the point.
const digits_before_max = 131_072;
const digits_after_max = 16_383;

pub const Error = error{
    OutOfMemory,
    /// Not JSON, or a string that no TEXT can hold.
    InvalidValue,
    /// Too many digits, or too many arrays and objects inside each other.
    ValueOutOfRange,
};

/// In the order that PostgreSQL gives to values of different kinds.
pub const Kind = enum { null, string, number, boolean, array, object };

pub fn kindOf(text: []const u8) Kind {
    const start = skipBlanks(text, 0);
    if (start == text.len) return .null; // Not JSON.
    return switch (text[start]) {
        '{' => .object,
        '[' => .array,
        '"' => .string,
        't', 'f' => .boolean,
        'n' => .null,
        else => .number,
    };
}

// ── A text without its tree ──

fn isBlank(byte: u8) bool {
    return byte == ' ' or byte == '\t' or byte == '\n' or byte == '\r';
}

fn skipBlanks(text: []const u8, start: usize) usize {
    var at = start;
    while (at < text.len and isBlank(text[at])) at += 1;
    return at;
}

/// The end of the string that starts here with its quote.
fn endOfString(text: []const u8, start: usize) usize {
    assert(text[start] == '"');
    var at = start + 1;
    while (at < text.len and text[at] != '"') at += if (text[at] == '\\') 2 else 1;
    return @min(at + 1, text.len);
}

/// The end of the value that starts here, in a text that is known to be JSON.
fn endOfValue(text: []const u8, start: usize) usize {
    assert(start < text.len);
    var depth: usize = 0;
    var at = start;
    while (at < text.len) {
        switch (text[at]) {
            '"' => at = endOfString(text, at),
            '{', '[' => {
                depth += 1;
                at += 1;
                continue;
            },
            '}', ']' => {
                if (depth == 0) return at;
                depth -= 1;
                at += 1;
            },
            ',', ':', ' ', '\t', '\n', '\r' => {
                if (depth == 0) return at;
                at += 1;
                continue;
            },
            // A number, true, false or null.
            else => at = std.mem.findAnyPos(u8, text, at, ",:]} \t\r\n") orelse text.len,
        }
        if (depth == 0) return at;
    }
    return at;
}

/// The elements of an array, or the keys and values of an object. Each is a part of the text.
pub const Items = struct {
    text: []const u8,
    at: usize,

    pub fn init(text: []const u8) Items {
        const start = skipBlanks(text, 0);
        assert(start < text.len);
        assert(text[start] == '[' or text[start] == '{');
        return .{ .text = text, .at = start + 1 };
    }

    pub fn next(self: *Items) ?[]const u8 {
        const text = self.text;
        var start = skipBlanks(text, self.at);
        if (start < text.len and (text[start] == ',' or text[start] == ':')) {
            start = skipBlanks(text, start + 1);
        }
        if (start == text.len or text[start] == ']' or text[start] == '}') return null;
        const end = endOfValue(text, start);
        if (end == start) return null; // Not JSON.
        self.at = end;
        return text[start..end];
    }
};

pub const Member = struct { key: []const u8, value: []const u8 };

/// The members of an object. The key is the string with its quotes.
pub const Members = struct {
    items: Items,

    pub fn init(text: []const u8) Members {
        assert(kindOf(text) == .object);
        return .{ .items = .init(text) };
    }

    pub fn next(self: *Members) ?Member {
        const key = self.items.next() orelse return null;
        return .{ .key = key, .value = self.items.next() orelse return null };
    }
};

pub fn count(text: []const u8) usize {
    var items: Items = .init(text);
    var items_count: usize = 0;
    while (items.next() != null) items_count += 1;
    return if (kindOf(text) == .object) items_count / 2 else items_count;
}

/// The value of a key, the last one if the key is there more than once.
pub fn member(object: []const u8, key: []const u8) ?[]const u8 {
    var members: Members = .init(object);
    var found: ?[]const u8 = null;
    while (members.next()) |pair| {
        if (isString(pair.key, key)) found = pair.value;
    }
    return found;
}

/// The element of an array at this place. -1 is the last one.
pub fn element(array: []const u8, index: i64) ?[]const u8 {
    assert(kindOf(array) == .array);
    const place = placeOf(index, if (index < 0) count(array) else 0) orelse return null;
    var items: Items = .init(array);
    for (0..place) |_| _ = items.next() orelse return null;
    return items.next();
}

/// The place for an index that can count from the end. Null if it is before the first element.
pub fn placeOf(index: i64, items_count: usize) ?usize {
    if (index >= 0) return @intCast(index);
    const from_end = @abs(index);
    return if (from_end <= items_count) @intCast(items_count - from_end) else null;
}

// ── Strings ──

/// The bytes that a JSON string stands for, one after the other.
const Bytes = struct {
    /// Between the quotes.
    text: []const u8,
    at: usize = 0,
    /// What is left of a character that an escape stands for.
    pending: [4]u8 = undefined,
    pending_at: usize = 0,
    pending_len: usize = 0,

    fn init(string: []const u8) Bytes {
        assert(string.len >= 2);
        return .{ .text = string[1 .. string.len - 1] };
    }

    /// An error if no TEXT can hold the character.
    fn next(self: *Bytes) error{InvalidValue}!?u8 {
        if (self.pending_at < self.pending_len) {
            defer self.pending_at += 1;
            return self.pending[self.pending_at];
        }
        if (self.at >= self.text.len) return null;
        const byte = self.text[self.at];
        self.at += 1;
        if (byte != '\\') return byte;
        if (self.at >= self.text.len) return error.InvalidValue;
        const escape = self.text[self.at];
        self.at += 1;
        return switch (escape) {
            '"', '\\', '/' => escape,
            'b' => 8,
            'f' => 12,
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'u' => try self.character(),
            else => error.InvalidValue,
        };
    }

    /// The first byte of the character that `\uXXXX`, or two of them, stand for.
    fn character(self: *Bytes) error{InvalidValue}!u8 {
        var code: u21 = try self.unit();
        if (code >= 0xD800 and code < 0xDC00) {
            if (!std.mem.startsWith(u8, self.text[self.at..], "\\u")) return error.InvalidValue;
            self.at += 2;
            const low = try self.unit();
            if (low < 0xDC00 or low > 0xDFFF) return error.InvalidValue;
            code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
        }
        if (code == 0) return error.InvalidValue;
        self.pending_len = std.unicode.utf8Encode(code, &self.pending) catch
            return error.InvalidValue; // The second half of a character without the first.
        self.pending_at = 1;
        return self.pending[0];
    }

    fn unit(self: *Bytes) error{InvalidValue}!u16 {
        if (self.at + 4 > self.text.len) return error.InvalidValue;
        const digits = self.text[self.at..][0..4];
        self.at += 4;
        var value: u16 = 0;
        for (digits) |digit| {
            value = value * 16 + (std.fmt.charToDigit(digit, 16) catch return error.InvalidValue);
        }
        return value;
    }
};

/// The bytes that a JSON string stands for. The caller owns them.
pub fn stringBytes(gpa: Allocator, string: []const u8) Error![]u8 {
    assert(kindOf(string) == .string);
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(gpa);
    var bytes: Bytes = .init(string);
    while (try bytes.next()) |byte| try result.append(gpa, byte);
    return result.toOwnedSlice(gpa);
}

/// Whether a JSON string stands for `expected`.
pub fn isString(string: []const u8, expected: []const u8) bool {
    var bytes: Bytes = .init(string);
    for (expected) |byte| {
        const next = (bytes.next() catch return false) orelse return false;
        if (next != byte) return false;
    }
    return (bytes.next() catch return false) == null;
}

fn orderStrings(a: []const u8, b: []const u8) Order {
    var a_bytes: Bytes = .init(a);
    var b_bytes: Bytes = .init(b);
    while (true) {
        // A JSONB has only strings that a TEXT can hold.
        const a_byte = (a_bytes.next() catch null) orelse {
            const is_end = (b_bytes.next() catch null) == null;
            return if (is_end) .eq else .lt;
        };
        const b_byte = (b_bytes.next() catch null) orelse return .gt;
        if (a_byte != b_byte) return std.math.order(a_byte, b_byte);
    }
}

pub fn writeString(writer: *Writer, bytes: []const u8) Writer.Error!void {
    try writer.writeByte('"');
    for (bytes) |byte| switch (byte) {
        '"', '\\' => try writer.writeAll(&.{ '\\', byte }),
        8 => try writer.writeAll("\\b"),
        12 => try writer.writeAll("\\f"),
        '\n' => try writer.writeAll("\\n"),
        '\r' => try writer.writeAll("\\r"),
        '\t' => try writer.writeAll("\\t"),
        0...7, 11, 14...31 => try writer.print("\\u{x:0>4}", .{byte}),
        else => try writer.writeByte(byte),
    };
    try writer.writeByte('"');
}

// ── Numbers ──

/// A number without an exponent, in its parts.
const Decimal = struct {
    is_negative: bool,
    /// Without zeros at the start.
    whole: []const u8,
    /// Without zeros at the end.
    fraction: []const u8,

    fn init(number: []const u8) Decimal {
        const digits = if (number[0] == '-') number[1..] else number;
        const point = std.mem.findScalar(u8, digits, '.') orelse digits.len;
        const fraction = digits[@min(point + 1, digits.len)..];
        return .{
            .is_negative = number[0] == '-',
            .whole = std.mem.trimStart(u8, digits[0..point], "0"),
            .fraction = std.mem.trimEnd(u8, fraction, "0"),
        };
    }

    fn isZero(self: Decimal) bool {
        return self.whole.len == 0 and self.fraction.len == 0;
    }

    fn order(a: Decimal, b: Decimal) Order {
        if (a.is_negative != b.is_negative) return if (a.is_negative) .lt else .gt;
        const longer = std.math.order(a.whole.len, b.whole.len);
        const whole = if (longer != .eq) longer else std.mem.order(u8, a.whole, b.whole);
        const size = if (whole != .eq) whole else std.mem.order(u8, a.fraction, b.fraction);
        return if (a.is_negative) size.invert() else size;
    }
};

/// A number as a NUMERIC shows it: without an exponent, and with all digits that it was given.
fn writeNumber(writer: *Writer, number: []const u8) (Writer.Error || Error)!void {
    const is_negative = number[0] == '-';
    const digits = if (is_negative) number[1..] else number;
    const mantissa_len = std.mem.findAny(u8, digits, "eE") orelse digits.len;
    const exponent: i64 = if (mantissa_len == digits.len) 0 else exponent: {
        const text = digits[mantissa_len + 1 ..];
        break :exponent std.fmt.parseInt(i32, text, 10) catch return error.ValueOutOfRange;
    };
    const mantissa = digits[0..mantissa_len];
    const point = std.mem.findScalar(u8, mantissa, '.') orelse mantissa.len;
    const whole = mantissa[0..point];
    const fraction = mantissa[@min(point + 1, mantissa.len)..];
    const is_zero = std.mem.findNone(u8, mantissa, "0.") == null;

    // The digit at 0 is the one before the point, those with a negative place are behind it.
    const scale: usize = @intCast(@max(0, @as(i64, @intCast(fraction.len)) - exponent));
    const first = @as(i64, @intCast(whole.len)) - 1 + exponent;
    if (scale > digits_after_max) return error.ValueOutOfRange;
    if (first >= digits_before_max and !is_zero) return error.ValueOutOfRange;
    if (is_negative and !is_zero) try writer.writeByte('-');

    var has_started = false;
    var place: i64 = if (is_zero) 0 else @max(first, 0);
    while (place >= -@as(i64, @intCast(scale))) : (place -= 1) {
        if (place == -1) try writer.writeByte('.');
        const from_start = first - place;
        const digit = if (from_start < 0)
            '0'
        else if (from_start < whole.len)
            whole[@intCast(from_start)]
        else if (from_start - @as(i64, @intCast(whole.len)) < fraction.len)
            fraction[@intCast(from_start - @as(i64, @intCast(whole.len)))]
        else
            '0';
        has_started = has_started or digit != '0' or place <= 0;
        if (has_started) try writer.writeByte(digit);
    }
}

// ── A text and its tree ──

/// A document as a tree, for the functions that change it. An arena owns all of it.
pub const Node = union(Kind) {
    null,
    /// The bytes that the string stands for.
    string: []const u8,
    /// As it was written.
    number: []const u8,
    boolean: bool,
    array: []const Node,
    object: []const Pair,

    pub const Pair = struct { key: []const u8, value: Node };

    pub fn isScalar(self: Node) bool {
        return self != .array and self != .object;
    }
};

const Parser = struct {
    text: []const u8,
    at: usize = 0,
    /// Null if only the syntax counts.
    arena: ?Allocator,

    fn peek(self: *const Parser) u8 {
        return if (self.at < self.text.len) self.text[self.at] else 0;
    }

    fn skip(self: *Parser) void {
        self.at = skipBlanks(self.text, self.at);
    }

    fn take(self: *Parser, byte: u8) bool {
        self.skip();
        if (self.peek() != byte) return false;
        self.at += 1;
        return true;
    }

    fn document(self: *Parser) Error!Node {
        const node = try self.value(0);
        self.skip();
        return if (self.at == self.text.len) node else error.InvalidValue;
    }

    fn value(self: *Parser, depth: usize) Error!Node {
        if (depth > depth_max) return error.ValueOutOfRange;
        self.skip();
        return switch (self.peek()) {
            '{' => .{ .object = try self.pairs(depth) },
            '[' => .{ .array = try self.elements(depth) },
            '"' => .{ .string = try self.string() },
            '-', '0'...'9' => .{ .number = try self.number() },
            't' => if (self.word("true")) .{ .boolean = true } else error.InvalidValue,
            'f' => if (self.word("false")) .{ .boolean = false } else error.InvalidValue,
            'n' => if (self.word("null")) .null else error.InvalidValue,
            else => error.InvalidValue,
        };
    }

    fn word(self: *Parser, expected: []const u8) bool {
        if (!std.mem.startsWith(u8, self.text[self.at..], expected)) return false;
        self.at += expected.len;
        return true;
    }

    fn elements(self: *Parser, depth: usize) Error![]const Node {
        assert(self.take('['));
        var nodes: std.ArrayList(Node) = .empty;
        if (self.take(']')) return &.{};
        while (true) {
            const node = try self.value(depth + 1);
            if (self.arena) |arena| try nodes.append(arena, node);
            if (self.take(']')) return nodes.items;
            if (!self.take(',')) return error.InvalidValue;
        }
    }

    fn pairs(self: *Parser, depth: usize) Error![]const Node.Pair {
        assert(self.take('{'));
        var nodes: std.ArrayList(Node.Pair) = .empty;
        if (self.take('}')) return &.{};
        while (true) {
            self.skip();
            if (self.peek() != '"') return error.InvalidValue;
            const key = try self.string();
            if (!self.take(':')) return error.InvalidValue;
            const node = try self.value(depth + 1);
            if (self.arena) |arena| try nodes.append(arena, .{ .key = key, .value = node });
            if (self.take('}')) return nodes.items;
            if (!self.take(',')) return error.InvalidValue;
        }
    }

    fn string(self: *Parser) Error![]const u8 {
        const start = self.at;
        self.at += 1;
        var has_escape = false;
        while (self.peek() != '"') {
            const byte = self.peek();
            if (byte < ' ') return error.InvalidValue; // Also the end of the text.
            self.at += 1;
            if (byte != '\\') continue;
            has_escape = true;
            const escape = self.peek();
            if (std.mem.findScalar(u8, "\"\\/bfnrtu", escape) == null) return error.InvalidValue;
            const digits_len: usize = if (escape == 'u') 4 else 0;
            self.at += 1;
            for (0..digits_len) |_| {
                if (!std.ascii.isHex(self.peek())) return error.InvalidValue;
                self.at += 1;
            }
        }
        self.at += 1;
        const quoted = self.text[start..self.at];
        const arena = self.arena orelse return quoted;
        return if (has_escape) stringBytes(arena, quoted) else quoted[1 .. quoted.len - 1];
    }

    fn number(self: *Parser) Error![]const u8 {
        const start = self.at;
        if (self.peek() == '-') self.at += 1;
        if (self.peek() == '0') self.at += 1 else try self.digits();
        if (self.peek() == '.') {
            self.at += 1;
            try self.digits();
        }
        if (self.peek() == 'e' or self.peek() == 'E') {
            self.at += 1;
            if (self.peek() == '+' or self.peek() == '-') self.at += 1;
            try self.digits();
        }
        return self.text[start..self.at];
    }

    fn digits(self: *Parser) error{InvalidValue}!void {
        if (!std.ascii.isDigit(self.peek())) return error.InvalidValue;
        while (std.ascii.isDigit(self.peek())) self.at += 1;
    }
};

/// The tree of a text. It has parts of the text, and `arena` owns the rest.
pub fn parse(arena: Allocator, text: []const u8) Error!Node {
    var parser: Parser = .{ .text = text, .arena = arena };
    return parser.document();
}

/// An error if the text is not JSON.
pub fn check(text: []const u8) Error!void {
    var parser: Parser = .{ .text = text, .arena = null };
    _ = try parser.document();
}

/// The blanks that a function of PostgreSQL puts into its JSON.
pub const Style = enum {
    /// `{"a": [1, 2]}` for JSONB. The keys are in order and there once.
    jsonb,
    /// `{"a":[1,2]}`
    compact,
};

pub fn write(arena: Allocator, writer: *Writer, node: Node, style: Style) WriteError!void {
    const comma = if (style == .jsonb) ", " else ",";
    switch (node) {
        .null => try writer.writeAll("null"),
        .string => |bytes| try writeString(writer, bytes),
        .number => |number| if (style == .jsonb) {
            try writeNumber(writer, number);
        } else try writer.writeAll(number),
        .boolean => |is_true| try writer.writeAll(if (is_true) "true" else "false"),
        .array => |items| {
            try writer.writeByte('[');
            for (items, 0..) |item, i| {
                if (i > 0) try writer.writeAll(comma);
                try write(arena, writer, item, style);
            }
            try writer.writeByte(']');
        },
        .object => |pairs| {
            const members = if (style == .jsonb) try inOrder(arena, pairs) else pairs;
            try writer.writeByte('{');
            for (members, 0..) |pair, i| {
                if (i > 0) try writer.writeAll(comma);
                try writeString(writer, pair.key);
                try writer.writeAll(if (style == .jsonb) ": " else ":");
                try write(arena, writer, pair.value, style);
            }
            try writer.writeByte('}');
        },
    }
}

const WriteError = Writer.Error || Error;

/// The members of an object in the order of JSONB: short keys first. Of those with the same key,
/// the last one is left.
fn inOrder(arena: Allocator, pairs: []const Node.Pair) Error![]const Node.Pair {
    const sorted = try arena.dupe(Node.Pair, pairs);
    std.sort.block(Node.Pair, sorted, {}, struct {
        fn lessThan(_: void, a: Node.Pair, b: Node.Pair) bool {
            return orderKeys(a.key, b.key) == .lt;
        }
    }.lessThan);
    var kept: usize = 0;
    for (sorted, 0..) |pair, i| {
        const is_last = i + 1 == sorted.len or !std.mem.eql(u8, pair.key, sorted[i + 1].key);
        if (!is_last) continue;
        sorted[kept] = pair;
        kept += 1;
    }
    return sorted[0..kept];
}

fn orderKeys(a: []const u8, b: []const u8) Order {
    const longer = std.math.order(a.len, b.len);
    return if (longer != .eq) longer else std.mem.order(u8, a, b);
}

/// The text of a tree. The caller owns it.
pub fn print(gpa: Allocator, node: Node, style: Style) Error![]u8 {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    var output: Writer.Allocating = .init(gpa);
    defer output.deinit();
    write(arena_state.allocator(), &output.writer, node, style) catch |err| switch (err) {
        error.WriteFailed => return error.OutOfMemory,
        else => |other| return other,
    };
    return output.toOwnedSlice();
}

/// The text of JSON as JSONB has it. The caller owns it.
pub fn normalized(gpa: Allocator, text: []const u8) Error![]u8 {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    return print(gpa, try parse(arena_state.allocator(), text), .jsonb);
}

// ── The order of JSONB ──

/// The order of two JSONB values, that of PostgreSQL: an object is more than an array, and an
/// array with more elements is more. A single value counts as an array with one element.
pub fn order(a: []const u8, b: []const u8) Order {
    if (std.mem.eql(u8, a, b)) return .eq;
    const a_kind = kindOf(a);
    const b_kind = kindOf(b);
    if (a_kind == .object or b_kind == .object) return orderValues(a, b);
    const a_count = if (a_kind == .array) count(a) else 1;
    const b_count = if (b_kind == .array) count(b) else 1;
    if (a_count != b_count) return std.math.order(a_count, b_count);
    if (a_kind == .array and b_kind != .array) return .gt;
    if (a_kind != .array and b_kind == .array) return .lt;
    return orderValues(a, b);
}

/// The order of two values that are inside others.
fn orderValues(a: []const u8, b: []const u8) Order {
    const kind = kindOf(a);
    if (kind != kindOf(b)) return std.math.order(@backingInt(kind), @backingInt(kindOf(b)));
    switch (kind) {
        .null => return .eq,
        .string => return orderStrings(a, b),
        .number => return Decimal.order(.init(a), .init(b)),
        .boolean => return std.math.order(@intFromBool(a[0] == 't'), @intFromBool(b[0] == 't')),
        .array, .object => {},
    }
    const by_count = std.math.order(count(a), count(b));
    if (by_count != .eq) return by_count;
    // The keys of an object are strings, and come before their values.
    var a_items: Items = .init(a);
    var b_items: Items = .init(b);
    while (a_items.next()) |a_item| {
        const by_item = orderValues(a_item, b_items.next() orelse return .gt);
        if (by_item != .eq) return by_item;
    }
    return .eq;
}

/// Values that are equal have the same hash.
pub fn hash(hasher: *std.hash.Wyhash, text: []const u8) void {
    var at: usize = 0;
    while (at < text.len) {
        const start = at;
        switch (text[at]) {
            '"' => {
                at = endOfString(text, at);
                hasher.update(text[start..at]);
            },
            '-', '0'...'9' => {
                at = endOfValue(text, at);
                const number: Decimal = .init(text[start..at]);
                hasher.update(if (number.is_negative) "-" else "+");
                hasher.update(number.whole);
                hasher.update(".");
                hasher.update(number.fraction);
            },
            else => {
                at += 1;
                hasher.update(text[start..at]);
            },
        }
    }
}

/// Appends bytes whose order is that of the values, and that end by themselves.
pub fn appendKey(gpa: Allocator, key: *std.ArrayList(u8), text: []const u8) Allocator.Error!void {
    const kind = kindOf(text);
    if (kind == .object) return appendValueKey(gpa, key, text);
    try key.append(gpa, @backingInt(Kind.array));
    const items_count = if (kind == .array) count(text) else 1;
    try appendCount(gpa, key, items_count);
    try key.append(gpa, @intFromBool(kind == .array));
    if (kind != .array) return appendValueKey(gpa, key, text);
    var items: Items = .init(text);
    while (items.next()) |item| try appendValueKey(gpa, key, item);
}

fn appendValueKey(
    gpa: Allocator,
    key: *std.ArrayList(u8),
    text: []const u8,
) Allocator.Error!void {
    const kind = kindOf(text);
    try key.append(gpa, @backingInt(kind));
    switch (kind) {
        .null => {},
        .boolean => try key.append(gpa, @intFromBool(text[0] == 't')),
        .number => try appendNumberKey(gpa, key, .init(text)),
        .string => {
            var bytes: Bytes = .init(text);
            while (bytes.next() catch null) |byte| {
                assert(byte != 0); // No JSONB has it.
                try key.append(gpa, byte);
            }
            try key.append(gpa, 0);
        },
        .array, .object => {
            try appendCount(gpa, key, count(text));
            var items: Items = .init(text);
            while (items.next()) |item| try appendValueKey(gpa, key, item);
        },
    }
}

fn appendCount(gpa: Allocator, key: *std.ArrayList(u8), number: usize) Allocator.Error!void {
    std.mem.writeInt(u32, try key.addManyAsArray(gpa, 4), @intCast(number), .big);
}

/// The sign, the place of the first digit before the point, and the digits.
fn appendNumberKey(
    gpa: Allocator,
    key: *std.ArrayList(u8),
    number: Decimal,
) Allocator.Error!void {
    if (number.isZero()) return key.append(gpa, 1);
    try key.append(gpa, if (number.is_negative) 0 else 2);
    const start = key.items.len;
    const zeros = std.mem.findNone(u8, number.fraction, "0") orelse 0;
    const place: i32 = if (number.whole.len > 0)
        @intCast(number.whole.len)
    else
        -@as(i32, @intCast(zeros));
    std.mem.writeInt(u32, try key.addManyAsArray(gpa, 4), @intCast(place + (1 << 30)), .big);
    if (number.whole.len > 0) {
        const has_fraction = number.fraction.len > 0;
        const whole = if (has_fraction) number.whole else std.mem.trimEnd(u8, number.whole, "0");
        try key.appendSlice(gpa, whole);
        try key.appendSlice(gpa, number.fraction);
    } else try key.appendSlice(gpa, number.fraction[zeros..]);
    try key.append(gpa, 0);
    // The larger the digits, the smaller is a negative number.
    if (number.is_negative) for (key.items[start..]) |*byte| {
        byte.* = ~byte.*;
    };
}

// ── What is in a JSONB ──

/// Whether all of `part` is in `whole`, as `@>` says it.
pub fn contains(whole: []const u8, part: []const u8) bool {
    const whole_kind = kindOf(whole);
    const part_kind = kindOf(part);
    if (whole_kind == .array and part_kind != .array and part_kind != .object) {
        return hasElement(whole, part); // An array contains a single value.
    }
    if (whole_kind != part_kind) return false;
    return switch (whole_kind) {
        .array => {
            var items: Items = .init(part);
            while (items.next()) |item| if (!hasElement(whole, item)) return false;
            return true;
        },
        .object => {
            var members: Members = .init(part);
            var others: Members = .init(whole);
            while (members.next()) |pair| {
                // Both have their keys in the same order.
                const value = while (others.next()) |other| {
                    if (orderStrings(other.key, pair.key) == .eq) break other.value;
                } else return false;
                if (!hasPart(value, pair.value)) return false;
            }
            return true;
        },
        else => orderValues(whole, part) == .eq,
    };
}

/// As `contains`, for values inside others. There, an array does not contain a single value.
fn hasPart(whole: []const u8, part: []const u8) bool {
    return kindOf(whole) == kindOf(part) and contains(whole, part);
}

fn hasElement(array: []const u8, wanted: []const u8) bool {
    var items: Items = .init(array);
    return while (items.next()) |item| {
        if (hasPart(item, wanted)) break true;
    } else false;
}

/// Whether the text is a key of the object, a string in the array, or the string itself.
pub fn hasKey(text: []const u8, key: []const u8) bool {
    switch (kindOf(text)) {
        .object => {
            var members: Members = .init(text);
            while (members.next()) |pair| if (isString(pair.key, key)) return true;
            return false;
        },
        .array => {
            var items: Items = .init(text);
            while (items.next()) |item| {
                if (kindOf(item) == .string and isString(item, key)) return true;
            }
            return false;
        },
        .string => return isString(text, key),
        else => return false,
    }
}

// ── Tests ──

const testing = std.testing;

fn expectNormalized(expected: []const u8, text: []const u8) !void {
    errdefer std.log.err("{s}", .{text});
    const actual = try normalized(testing.allocator, text);
    defer testing.allocator.free(actual);
    try testing.expectEqualStrings(expected, actual);
    // The text is one that stays as it is.
    const again = try normalized(testing.allocator, actual);
    defer testing.allocator.free(again);
    try testing.expectEqualStrings(expected, again);
}

test "equal documents have one text" {
    const cases = [_][2][]const u8{
        .{ " {\n\"bb\" :1,\t\"a\":[ ] , \"c\":{ }}\r\n", "{\"a\": [], \"c\": {}, \"bb\": 1}" },
        .{ "{\"a\":1,\"b\":2,\"a\":{\"a\":3}}", "{\"a\": {\"a\": 3}, \"b\": 2}" },
        .{ "\"\\u0041\\/\\u00e9\\ud83d\\ude00\\u0001\"", "\"A/\u{e9}\u{1f600}\\u0001\"" },
        .{ "[1e3,1.50e1,-0.0,12e-4,0e5]", "[1000, 15.0, 0.0, 0.0012, 0]" },
    };
    for (cases) |case| try expectNormalized(case[1], case[0]);
}

test "a text that is no JSON has an error" {
    const wrong = [_][]const u8{
        "",      " ",     "{",     "}",         "[1,]",   "[,1]",          "{\"a\":}",  "{\"a\",1}",
        "{1:2}", "01",    "+1",    ".5",        "1.",     "1e",            "- 1",       "tru",
        "True",  "nulll", "'a'",   "\"a",       "\"\t\"", "\"\\x\"",       "\"\\u12\"", "1 1",
        "[1}",   "NaN",   "[1 2]", "{\"a\" 1}", "\"\\\"", "\xef\xbb\xbf1",
    };
    for (wrong) |text| {
        errdefer std.log.err("{s}", .{text});
        try testing.expectError(error.InvalidValue, check(text));
        try testing.expectError(error.InvalidValue, normalized(testing.allocator, text));
    }
    // A JSON may have it, but no TEXT and so no JSONB.
    try check("\"\\u0000\"");
    try testing.expectError(error.InvalidValue, normalized(testing.allocator, "\"\\u0000\""));
}

test "a document has a limit for its depth and for the digits of a number" {
    const gpa = testing.allocator;
    const deep = try gpa.alloc(u8, 2 * (depth_max + 2));
    defer gpa.free(deep);
    @memset(deep[0 .. depth_max + 2], '[');
    @memset(deep[depth_max + 2 ..], ']');
    try testing.expectError(error.ValueOutOfRange, check(deep));
    try expectNormalized(deep[1 .. deep.len - 1], deep[1 .. deep.len - 1]);

    try testing.expectError(error.ValueOutOfRange, normalized(gpa, "1e131072"));
    try testing.expectError(error.ValueOutOfRange, normalized(gpa, "1e99999999999999999999"));
    try testing.expectError(error.ValueOutOfRange, normalized(gpa, "1e-16384"));
    try check("1e99999999999999999999");
    const large = try normalized(gpa, "-1e131071");
    defer gpa.free(large);
    try testing.expectEqual(1 + 131_072, large.len);
}

/// Different documents, each more than the one before it, and others that are equal to them.
const documents_in_order = [_][]const []const u8{
    &.{"null"},
    &.{"\"\""},
    &.{"\"1\""},
    &.{ "\"a\"", "\"\\u0061\"" },
    &.{"\"ab\""},
    &.{"\"\u{ac00}\""},
    &.{"-1e20"},
    &.{ "-10.5", "-10.50", "-105e-1" },
    &.{ "-10", "-1e1" },
    &.{"-0.02"},
    &.{"-0.010001"},
    &.{ "-0.01", "-1e-2" },
    &.{ "0", "-0", "0.00", "0e7" },
    &.{"0.0099"},
    &.{ "0.01", "0.010" },
    &.{"0.5"},
    &.{ "1", "1.0", "10e-1" },
    &.{"1.000000000000000000000000000001"},
    &.{"2"},
    &.{ "10", "1e1", "10.0" },
    &.{"10.01"},
    &.{ "9007199254740992", "9007199254740992.0" },
    &.{"9007199254740993"},
    &.{"false"},
    &.{"true"},
    &.{ "[null]", "[ null ]" },
    &.{"[\"a\"]"},
    &.{ "[1]", "[1.0]" },
    &.{"[[]]"},
    &.{"[[0, 0]]"},
    &.{"[{}]"},
    &.{"[0, 9]"},
    &.{"[1, 0]"},
    &.{ "[1, [2]]", "[1.0, [2.0]]" },
    &.{"[0, 0, 0]"},
    &.{"{}"},
    &.{"{\"a\": 9}"},
    &.{ "{\"b\": 1}", "{\"b\":0, \"b\":1.0}" },
    &.{"{\"b\": [1]}"},
    &.{ "{\"a\": 1, \"b\": 2}", "{\"b\": 2.0, \"a\": 1}" },
    &.{"{\"a\": 1, \"c\": 0}"},
    &.{"{\"a\": 2, \"b\": 0}"},
    &.{"{\"aa\": 0, \"b\": 1}"},
};

test "the order, the keys and the hashes of JSONB agree" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const Document = struct { place: usize, text: []const u8, key: []const u8, hash: u64 };
    var documents: std.ArrayList(Document) = .empty;
    for (documents_in_order, 0..) |equals, place| for (equals) |given| {
        const text = try normalized(arena, given);
        var key: std.ArrayList(u8) = .empty;
        try appendKey(arena, &key, text);
        var hasher: std.hash.Wyhash = .init(0);
        hash(&hasher, text);
        try documents.append(arena, .{
            .place = place,
            .text = text,
            .key = key.items,
            .hash = hasher.final(),
        });
    };
    for (documents.items) |a| for (documents.items) |b| {
        errdefer std.log.err("{s} and {s}", .{ a.text, b.text });
        const expected = std.math.order(a.place, b.place);
        try testing.expectEqual(expected, order(a.text, b.text));
        try testing.expectEqual(expected, std.mem.order(u8, a.key, b.key));
        try testing.expectEqual(expected == .eq, a.hash == b.hash);
        const is_start = std.mem.startsWith(u8, a.key, b.key);
        try testing.expect(!is_start or expected == .eq); // A key says where it ends.
    };
}

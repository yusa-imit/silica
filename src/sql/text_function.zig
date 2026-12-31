//! The functions for texts and bytes, as PostgreSQL has them. They count characters, not bytes.
//!
//! `upper`, `lower` and `initcap` know the case of all letters, as PostgreSQL does in the locale
//! C.UTF-8, see `letters.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const base64 = std.base64.standard;

const bits_function = @import("bits_function.zig");
const cast = @import("cast.zig");
const characters_mod = @import("characters.zig");
const CharacterEncoding = @import("encoding_function.zig").Encoding;
const function_mod = @import("function.zig");
const numeric = @import("numeric.zig");
const reason = @import("reason.zig");
const regexp_function = @import("regexp_function.zig");
const pattern_mod = @import("pattern.zig");
const range_function = @import("range_function.zig");
const search_function = @import("search_function.zig");
const text_hash = @import("text_hash.zig");
const tokenizer = @import("tokenizer.zig");
const Argument = function_mod.Argument;
const Entry = function_mod.Entry;
const Error = function_mod.Error;
const Function = function_mod.Function;
const letters = @import("../util/letters.zig");
const Value = @import("executor.zig").Value;

/// A longer text is an error, as in PostgreSQL. `repeat('x', 1000000000000)` ends no process.
const bytes_max = 1 << 30;

pub const functions = [_]Entry{
    .{ "array_to_string", Function{
        .arguments = &.{ .array, .text, .text },
        .required = 2,
        .takes_null = true,
        .call = arrayToString,
    } },
    .{ "ascii", fixed(&.{.text}, ascii) },
    .{ "bit_count", withForm(fixed(&.{.bytes}, bitCount), bits_function.count) },
    .{ "bit_length", withForm(fixed(&.{.text_or_bytes}, bitLength), bits_function.length) },
    .{ "btrim", trimmer(trimBoth, std.mem.trim) },
    .{ "char_length", fixed(&.{.text}, length) },
    .{ "character_length", fixed(&.{.text}, length) },
    .{ "chr", fixed(&.{.integer}, chr) },
    .{ "concat", variadic(&.{.any}, concat) },
    .{ "concat_ws", variadic(&.{ .text, .any }, concatWithSeparator) },
    .{ "decode", fixed(&.{ .text, .text }, decode) },
    .{ "encode", fixed(&.{ .bytes, .text }, encode) },
    .{ "format", Function{
        .arguments = &.{ .text, .any },
        .required = 1,
        .is_variadic = true,
        .takes_null = true,
        .call = format,
    } },
    .{ "get_bit", withForm(fixed(&.{ .bytes, .integer }, getBit), bits_function.get) },
    .{ "get_byte", fixed(&.{ .bytes, .integer }, getByte) },
    .{ "hashtext", fixed(&.{.text}, hashText) },
    .{ "hashtextextended", fixed(&.{ .text, .integer }, hashTextExtended) },
    .{ "initcap", fixed(&.{.text}, initcap) },
    .{ "left", fixed(&.{ .text, .integer }, left) },
    .{ "length", .{
        .arguments = &.{.text_or_bytes},
        .required = 1,
        .call = length,
        .others = &.{
            search_function.length,
            fixed(&.{ .bytes, .text }, lengthIn),
            bits_function.length,
        },
    } },
    .{ "lower", withForm(fixed(&.{.text}, lower), range_function.lower) },
    .{ "like_escape", ofBoth(fixed(&.{ .text, .text }, likeEscape), likeEscape) },
    .{ "lpad", optional(&.{ .text, .integer, .text }, 2, padLeft) },
    .{ "ltrim", trimmer(trimStart, std.mem.trimStart) },
    .{ "md5", fixed(&.{.text_or_bytes}, md5) },
    .{ "octet_length", withForm(fixed(&.{.text_or_bytes}, octetLength), bits_function.octets) },
    .{ "overlay", withForm(ofBoth(
        optional(&.{ .text, .text, .integer, .integer }, 3, overlay),
        overlayBytes,
    ), bits_function.overlay) },
    .{ "position", withForm(fixed(&.{ .text, .text }, strpos), bits_function.position) },
    .{ "parse_ident", .{
        .arguments = &.{ .text, .boolean },
        .required = 1,
        .call = parseIdentifier,
    } },
    .{ "pg_size_bytes", fixed(&.{.text}, sizeInBytes) },
    .{ "quote_ident", fixed(&.{.text}, quoteIdentifier) },
    .{ "quote_literal", fixed(&.{.any}, quoteLiteral) },
    .{ "quote_nullable", Function{
        .arguments = &.{.any},
        .required = 1,
        .takes_null = true,
        .call = quoteNullable,
    } },
    .{ "repeat", fixed(&.{ .text, .integer }, repeat) },
    .{ "replace", fixed(&.{ .text, .text, .text }, replace) },
    .{ "reverse", fixed(&.{.text}, reverse) },
    .{ "right", fixed(&.{ .text, .integer }, right) },
    .{ "rpad", optional(&.{ .text, .integer, .text }, 2, padRight) },
    .{ "rtrim", trimmer(trimEnd, std.mem.trimEnd) },
    .{ "set_bit", withForm(fixed(&.{ .bytes, .integer, .integer }, setBit), bits_function.set) },
    .{ "set_byte", fixed(&.{ .bytes, .integer, .integer }, setByte) },
    .{ "sha224", fixed(&.{.bytes}, digestOf(std.crypto.hash.sha2.Sha224)) },
    .{ "sha256", fixed(&.{.bytes}, digestOf(std.crypto.hash.sha2.Sha256)) },
    .{ "sha384", fixed(&.{.bytes}, digestOf(std.crypto.hash.sha2.Sha384)) },
    .{ "sha512", fixed(&.{.bytes}, digestOf(std.crypto.hash.sha2.Sha512)) },
    .{ "similar_escape", Function{
        .arguments = &.{ .text, .text },
        .required = 2,
        .takes_null = true,
        .call = similarEscape,
    } },
    .{ "similar_to_escape", optional(&.{ .text, .text }, 1, similarToEscape) },
    .{ "split_part", fixed(&.{ .text, .text, .integer }, splitPart) },
    .{ "starts_with", fixed(&.{ .text, .text }, startsWith) },
    .{ "string_to_array", Function{
        .arguments = &.{ .text, .text, .text },
        .required = 2,
        .takes_null = true,
        .call = stringToArray,
    } },
    .{ "strpos", fixed(&.{ .text, .text }, strpos) },
    .{ "substr", optional(&.{ .text_or_bytes, .integer, .integer }, 2, substring) },
    .{ "substring", withForm(optional(
        &.{ .text_or_bytes, .place_or_pattern, .count_or_escape },
        2,
        substring,
    ), bits_function.substring) },
    .{ "to_hex", fixed(&.{.integer}, toHex) },
    .{ "translate", fixed(&.{ .text, .text, .text }, translate) },
    .{ "trim", trimmer(trimBoth, std.mem.trim) },
    .{ "unistr", fixed(&.{.text}, unescaped) },
    .{ "upper", withForm(fixed(&.{.text}, upper), range_function.upper) },
};

const Call = fn (Allocator, []const Value) Error!Value;

fn fixed(comptime arguments: []const Argument, comptime call: Call) Function {
    return .{ .arguments = arguments, .required = arguments.len, .call = call };
}

/// A function of texts that takes bytes in their places too.
fn ofBoth(comptime function: Function, comptime of_bytes: Call) Function {
    comptime var arguments: [function.arguments.len]Argument = function.arguments[0..].*;
    for (&arguments) |*argument| if (argument.* == .text) {
        argument.* = .bytes;
    };
    const kept = arguments;
    var result = function;
    result.others = &.{.{
        .arguments = &kept,
        .required = function.required,
        .call = of_bytes,
    }};
    return result;
}

/// The function with a form for values of another type.
fn withForm(comptime function: Function, comptime other: Function) Function {
    var result = function;
    const all = function.others ++ .{other};
    result.others = all;
    return result;
}

/// A trim of texts, and the same one of bytes. For these, the call has to say which go away.
fn trimmer(
    comptime of_texts: Call,
    comptime trim: fn (type, []const u8, []const u8) []const u8,
) Function {
    const of_bytes: Function = .{
        .arguments = &.{ .bytes, .bytes },
        .required = 2,
        .call = struct {
            fn call(gpa: Allocator, arguments: []const Value) Error!Value {
                const kept = trim(u8, arguments[0].blob, arguments[1].blob);
                return .{ .blob = try gpa.dupe(u8, kept) };
            }
        }.call,
    };
    var function = optional(&.{ .text, .text }, 1, of_texts);
    function.others = &.{of_bytes};
    return function;
}

fn optional(
    comptime arguments: []const Argument,
    comptime required: usize,
    comptime call: Call,
) Function {
    return .{ .arguments = arguments, .required = required, .call = call };
}

/// A function that shows values of all types. A NULL is left out and does not make the result NULL.
fn variadic(comptime arguments: []const Argument, comptime call: Call) Function {
    return .{
        .arguments = arguments,
        .required = arguments.len,
        .is_variadic = true,
        .takes_null = true,
        .call = call,
    };
}

// ── Characters ──

/// A byte that is not inside of a character of UTF-8.
fn isStart(byte: u8) bool {
    return byte & 0xc0 != 0x80;
}

fn countCharacters(text: []const u8) usize {
    var count: usize = 0;
    for (text) |byte| count += @intFromBool(isStart(byte));
    return count;
}

/// Where the character with this index begins, or the end of the text.
fn offsetOf(text: []const u8, index: usize) usize {
    if (index >= text.len) return text.len;
    var count: usize = 0;
    for (text, 0..) |byte, at| {
        if (!isStart(byte)) continue;
        if (count == index) return at;
        count += 1;
    }
    return text.len;
}

const Characters = struct {
    text: []const u8,
    at: usize = 0,

    fn next(self: *Characters) ?[]const u8 {
        if (self.at == self.text.len) return null;
        const start = self.at;
        self.at += 1;
        while (self.at < self.text.len and !isStart(self.text[self.at])) self.at += 1;
        return self.text[start..self.at];
    }
};

fn copyOf(gpa: Allocator, text: []const u8) Error!Value {
    return .{ .text = try gpa.dupe(u8, text) };
}

/// Where `i` is in a text with `count` characters: not before the start, and not after the end.
fn clamped(i: i128, count: usize) usize {
    return @intCast(std.math.clamp(i, 0, count));
}

// ── Lengths and parts ──

fn length(_: Allocator, arguments: []const Value) Error!Value {
    return switch (arguments[0]) {
        .text => |text| .{ .integer = @intCast(countCharacters(text)) },
        .blob => |bytes| .{ .integer = @intCast(bytes.len) },
        else => unreachable, // The table lets nothing else through.
    };
}

/// How many characters there are in bytes of an encoding.
fn lengthIn(_: Allocator, arguments: []const Value) Error!Value {
    const bytes = arguments[0].blob;
    const encoding = CharacterEncoding.find(arguments[1].text) orelse {
        const text = "invalid encoding name \"{s}\"";
        const name = arguments[1].text;
        return reason.give(@as(Error, error.InvalidArgument), "22023", text, .{name});
    };
    if (encoding.wrongPart(bytes)) |part| {
        const wrong: CharacterEncoding.Wrong = .{ .encoding = encoding, .part = part };
        return reason.give(@as(Error, error.InvalidArgument), "22021", "{f}", .{wrong});
    }
    const count = if (encoding == .utf8) countCharacters(bytes) else bytes.len;
    return .{ .integer = @intCast(count) };
}

fn octetLength(_: Allocator, arguments: []const Value) Error!Value {
    return .{ .integer = @intCast(bytesOf(arguments[0]).len) };
}

fn bytesOf(value: Value) []const u8 {
    return switch (value) {
        .text => |text| text,
        .blob => |bytes| bytes,
        else => unreachable, // The table lets nothing else through.
    };
}

/// A negative count takes all but so many at the end.
fn left(gpa: Allocator, arguments: []const Value) Error!Value {
    const text = arguments[0].text;
    const count: i128 = arguments[1].integer;
    const total = countCharacters(text);
    const kept = if (count < 0) total + count else count;
    return copyOf(gpa, text[0..offsetOf(text, clamped(kept, total))]);
}

/// A negative count takes all but so many at the start.
fn right(gpa: Allocator, arguments: []const Value) Error!Value {
    const text = arguments[0].text;
    const count: i128 = arguments[1].integer;
    const total = countCharacters(text);
    const skipped = if (count < 0) -count else total - count;
    return copyOf(gpa, text[offsetOf(text, clamped(skipped, total))..]);
}

/// `substring(text, start, count)`. The first character is 1. A start before it counts too:
/// `substring('abc', 0, 2)` is `a`. `substring(text, pattern)` has a regular expression, and
/// `substring(text, pattern, escape)` a pattern of `SIMILAR TO`.
fn substring(gpa: Allocator, arguments: []const Value) Error!Value {
    if (arguments[1] == .text and (arguments.len == 2 or arguments[2] == .text)) {
        if (arguments[0] != .text) return error.InvalidArgument;
        const text, const written = .{ arguments[0].text, arguments[1].text };
        if (arguments.len == 2) return regexp_function.firstGroup(gpa, text, written);
        const expression = try pattern_mod.expressionOf(gpa, written, arguments[2].text);
        defer gpa.free(expression);
        return regexp_function.firstGroup(gpa, text, expression);
    }
    const start: i128 = try countIn(arguments[1]);
    const count: i128 = if (arguments.len == 3) try countIn(arguments[2]) else std.math.maxInt(i64);
    if (count < 0) {
        const text = "negative substring length not allowed";
        return reason.give(error.InvalidArgument, "22011", text, .{});
    }
    const whole = bytesOf(arguments[0]);
    const from = clamped(start - 1, whole.len);
    const to = @max(from, clamped(start - 1 + count, whole.len));
    if (arguments[0] == .blob) return .{ .blob = try gpa.dupe(u8, whole[from..to]) };
    return copyOf(gpa, whole[offsetOf(whole, from)..offsetOf(whole, to)]);
}

/// A whole number, or the one in a text of the statement: `substring('abc', '2', 1)`.
fn countIn(value: Value) Error!i64 {
    if (value == .integer) return value.integer;
    const text = std.mem.trim(u8, value.text, " \t\n\r");
    return std.fmt.parseInt(i64, text, 10) catch {
        const words = "invalid input syntax for type integer: \"{s}\"";
        return reason.give(error.InvalidArgument, "22P02", words, .{value.text});
    };
}

/// `similar_to_escape(pattern, escape)`: the regular expression that means the same as a pattern of
/// `SIMILAR TO`. A dump of PostgreSQL has it in the place of that.
fn similarToEscape(gpa: Allocator, arguments: []const Value) Error!Value {
    const own_escape = if (arguments.len == 2) arguments[1].text else "\\";
    return .{ .text = try pattern_mod.expressionOf(gpa, arguments[0].text, own_escape) };
}

/// The older form of `similar_to_escape`, which takes a NULL as a backslash.
fn similarEscape(gpa: Allocator, arguments: []const Value) Error!Value {
    if (arguments[0] == .null_value) return .null_value;
    const own_escape = if (arguments[1] == .null_value) "\\" else arguments[1].text;
    return .{ .text = try pattern_mod.expressionOf(gpa, arguments[0].text, own_escape) };
}

/// The pattern of LIKE with a backslash in the place of another escape character. An empty one
/// leaves no way to take the meaning of `%` away.
fn likeEscape(gpa: Allocator, arguments: []const Value) Error!Value {
    const is_blob = arguments[0] == .blob;
    const pattern = if (is_blob) arguments[0].blob else arguments[0].text;
    const character = if (is_blob) arguments[1].blob else arguments[1].text;
    const is_one = character.len > 0 and characters_mod.lengthAt(character, 0) == character.len;
    if (character.len > 0 and !is_one) return pattern_mod.wrongEscape();

    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(gpa);
    var at: usize = 0;
    var is_escaped = false;
    while (at < pattern.len) {
        const next = pattern[at..][0..characters_mod.lengthAt(pattern, at)];
        at += next.len;
        if (is_one and !is_escaped and std.mem.eql(u8, next, character)) {
            try result.append(gpa, '\\');
            is_escaped = true;
            continue;
        }
        if (next[0] == '\\' and !is_escaped) try result.append(gpa, '\\');
        try result.appendSlice(gpa, next);
        is_escaped = false;
    }
    const own = try result.toOwnedSlice(gpa);
    return if (is_blob) .{ .blob = own } else .{ .text = own };
}

/// `overlay(text, new, start, count)`: `new` in place of so many characters. Without a count, of as
/// many as it has.
fn overlay(gpa: Allocator, arguments: []const Value) Error!Value {
    const text = arguments[0].text;
    const new = arguments[1].text;
    const start: i128 = arguments[2].integer;
    const count: i128 = if (arguments.len == 4) arguments[3].integer else countCharacters(new);
    if (start < 1) return error.InvalidArgument;
    const before = text[0..offsetOf(text, clamped(start - 1, text.len))];
    const after = text[offsetOf(text, clamped(start - 1 + count, text.len))..];
    return .{ .text = try std.mem.concat(gpa, u8, &.{ before, new, after }) };
}

fn overlayBytes(gpa: Allocator, arguments: []const Value) Error!Value {
    const bytes = arguments[0].blob;
    const new = arguments[1].blob;
    const start: i128 = arguments[2].integer;
    const count: i128 = if (arguments.len == 4) arguments[3].integer else @intCast(new.len);
    if (start < 1) return error.InvalidArgument;
    const before = bytes[0..clamped(start - 1, bytes.len)];
    const after = bytes[clamped(start - 1 + count, bytes.len)..];
    return .{ .blob = try std.mem.concat(gpa, u8, &.{ before, new, after }) };
}

fn strpos(_: Allocator, arguments: []const Value) Error!Value {
    const text = arguments[0].text;
    const at = std.mem.find(u8, text, arguments[1].text) orelse return .{ .integer = 0 };
    return .{ .integer = @intCast(countCharacters(text[0..at]) + 1) };
}

fn startsWith(_: Allocator, arguments: []const Value) Error!Value {
    return .{ .boolean = std.mem.startsWith(u8, arguments[0].text, arguments[1].text) };
}

/// The part with a number, which is 1 for the first one and -1 for the last one. An empty text if
/// there is no such part.
fn splitPart(gpa: Allocator, arguments: []const Value) Error!Value {
    const text = arguments[0].text;
    const separator = arguments[1].text;
    const number = arguments[2].integer;
    if (number == 0) return error.InvalidArgument;
    if (separator.len == 0) return copyOf(gpa, if (number == 1 or number == -1) text else "");
    const total = std.mem.count(u8, text, separator) + 1;
    const index = if (number > 0) @as(i128, number) - 1 else @as(i128, total) + number;
    if (index < 0 or index >= total) return copyOf(gpa, "");
    var parts = std.mem.splitSequence(u8, text, separator);
    for (0..@intCast(index)) |_| _ = parts.next();
    return copyOf(gpa, parts.next().?);
}

// ── Changes ──

fn upper(gpa: Allocator, arguments: []const Value) Error!Value {
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(gpa);
    try letters.appendCapital(gpa, &list, arguments[0].text);
    return .{ .text = try list.toOwnedSlice(gpa) };
}

fn lower(gpa: Allocator, arguments: []const Value) Error!Value {
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(gpa);
    try letters.appendSmall(gpa, &list, arguments[0].text);
    return .{ .text = try list.toOwnedSlice(gpa) };
}

/// The first letter of each word as a capital, and the others small.
fn initcap(gpa: Allocator, arguments: []const Value) Error!Value {
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(gpa);
    var characters: Characters = .{ .text = arguments[0].text };
    var is_in_word = false;
    while (characters.next()) |character| {
        if (is_in_word) {
            try letters.appendSmall(gpa, &list, character);
        } else {
            try letters.appendCapital(gpa, &list, character);
        }
        is_in_word = isInWord(character);
    }
    return .{ .text = try list.toOwnedSlice(gpa) };
}

fn isInWord(character: []const u8) bool {
    if (character.len == 1) return std.ascii.isAlphanumeric(character[0]);
    return letters.isLetterOrDigit(std.unicode.utf8Decode(character) catch return false);
}

fn reverse(gpa: Allocator, arguments: []const Value) Error!Value {
    const text = arguments[0].text;
    const result = try gpa.alloc(u8, text.len);
    var characters: Characters = .{ .text = text };
    while (characters.next()) |character| {
        @memcpy(result[text.len - characters.at ..][0..character.len], character);
    }
    return .{ .text = result };
}

fn repeat(gpa: Allocator, arguments: []const Value) Error!Value {
    const text = arguments[0].text;
    const count: usize = @intCast(@max(0, arguments[1].integer));
    if (text.len == 0 or count == 0) return copyOf(gpa, "");
    if (count > bytes_max / text.len) return error.ValueOutOfRange;
    const result = try gpa.alloc(u8, text.len * count);
    for (0..count) |i| @memcpy(result[i * text.len ..][0..text.len], text);
    return .{ .text = result };
}

fn padLeft(gpa: Allocator, arguments: []const Value) Error!Value {
    return pad(gpa, arguments, .left);
}

fn padRight(gpa: Allocator, arguments: []const Value) Error!Value {
    return pad(gpa, arguments, .right);
}

/// Exactly so many characters: filled at one side, or cut off at the end.
fn pad(gpa: Allocator, arguments: []const Value, side: enum { left, right }) Error!Value {
    const text = arguments[0].text;
    const count: usize = @intCast(@max(0, arguments[1].integer));
    const fill = if (arguments.len == 3) arguments[2].text else " ";
    const total = countCharacters(text);
    if (count <= total) return copyOf(gpa, text[0..offsetOf(text, count)]);
    if (fill.len == 0) return copyOf(gpa, text);

    const missing = count - total;
    const fill_count = countCharacters(fill);
    if (missing / fill_count > bytes_max / fill.len) return error.ValueOutOfRange;
    const rest = fill[0..offsetOf(fill, missing % fill_count)];
    const filling = try gpa.alloc(u8, missing / fill_count * fill.len + rest.len);
    defer gpa.free(filling);
    for (filling, 0..) |*byte, i| byte.* = fill[i % fill.len];
    const parts: [2][]const u8 = if (side == .left) .{ filling, text } else .{ text, filling };
    return .{ .text = try std.mem.concat(gpa, u8, &parts) };
}

fn trimStart(gpa: Allocator, arguments: []const Value) Error!Value {
    return copyOf(gpa, withoutStart(arguments[0].text, trimmedBy(arguments)));
}

fn trimEnd(gpa: Allocator, arguments: []const Value) Error!Value {
    return copyOf(gpa, withoutEnd(arguments[0].text, trimmedBy(arguments)));
}

fn trimBoth(gpa: Allocator, arguments: []const Value) Error!Value {
    const set = trimmedBy(arguments);
    return copyOf(gpa, withoutEnd(withoutStart(arguments[0].text, set), set));
}

/// The characters that a trim takes away.
fn trimmedBy(arguments: []const Value) []const u8 {
    return if (arguments.len == 2) arguments[1].text else " ";
}

fn withoutStart(text: []const u8, set: []const u8) []const u8 {
    var characters: Characters = .{ .text = text };
    var start: usize = 0;
    while (characters.next()) |character| : (start = characters.at) {
        if (std.mem.find(u8, set, character) == null) break;
    }
    return text[start..];
}

fn withoutEnd(text: []const u8, set: []const u8) []const u8 {
    var end = text.len;
    while (end > 0) {
        var start = end - 1;
        while (start > 0 and !isStart(text[start])) start -= 1;
        if (std.mem.find(u8, set, text[start..end]) == null) break;
        end = start;
    }
    return text[0..end];
}

fn replace(gpa: Allocator, arguments: []const Value) Error!Value {
    const text, const old, const new = .{ arguments[0].text, arguments[1].text, arguments[2].text };
    if (old.len == 0) return copyOf(gpa, text);
    const count = std.mem.count(u8, text, old);
    if (new.len > 0 and count > bytes_max / new.len) return error.ValueOutOfRange;
    return .{ .text = try std.mem.replaceOwned(u8, gpa, text, old, new) };
}

/// Each character of `from` becomes the one of `to` at the same place, or goes if there is none.
fn translate(gpa: Allocator, arguments: []const Value) Error!Value {
    const from, const to = .{ arguments[1].text, arguments[2].text };
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(gpa);
    var characters: Characters = .{ .text = arguments[0].text };
    while (characters.next()) |character| {
        const at = std.mem.find(u8, from, character) orelse {
            try result.appendSlice(gpa, character);
            continue;
        };
        const index = countCharacters(from[0..at]);
        try result.appendSlice(gpa, to[offsetOf(to, index)..offsetOf(to, index + 1)]);
    }
    return .{ .text = try result.toOwnedSlice(gpa) };
}

// ── Codes ──

/// The number of the first character in Unicode, and 0 for an empty text.
fn ascii(_: Allocator, arguments: []const Value) Error!Value {
    var characters: Characters = .{ .text = arguments[0].text };
    const first = characters.next() orelse return .{ .integer = 0 };
    return .{ .integer = std.unicode.utf8Decode(first) catch first[0] };
}

fn chr(gpa: Allocator, arguments: []const Value) Error!Value {
    const code = std.math.cast(u21, arguments[0].integer) orelse return error.InvalidArgument;
    var buffer: [4]u8 = undefined;
    const bytes_count = std.unicode.utf8Encode(code, &buffer) catch return error.InvalidArgument;
    if (code == 0) return error.InvalidArgument; // No text of PostgreSQL can have it.
    return copyOf(gpa, buffer[0..bytes_count]);
}

fn toHex(gpa: Allocator, arguments: []const Value) Error!Value {
    const bits: u64 = @bitCast(arguments[0].integer);
    return .{ .text = try std.fmt.allocPrint(gpa, "{x}", .{bits}) };
}

/// Not in the manual of PostgreSQL, but often what an advisory lock gets for a name.
fn hashText(_: Allocator, arguments: []const Value) Error!Value {
    const hash: u32 = @truncate(text_hash.hash(arguments[0].text, 0));
    return .{ .integer = @as(i32, @bitCast(hash)) };
}

fn hashTextExtended(_: Allocator, arguments: []const Value) Error!Value {
    const seed: u64 = @bitCast(arguments[1].integer);
    return .{ .integer = @bitCast(text_hash.hash(arguments[0].text, seed)) };
}

fn md5(gpa: Allocator, arguments: []const Value) Error!Value {
    var digest: [std.crypto.hash.Md5.digest_length]u8 = undefined;
    std.crypto.hash.Md5.hash(bytesOf(arguments[0]), &digest, .{});
    return copyOf(gpa, &std.fmt.bytesToHex(digest, .lower));
}

/// `sha256` and its like.
fn digestOf(comptime Hash: type) fn (Allocator, []const Value) Error!Value {
    return struct {
        fn call(gpa: Allocator, arguments: []const Value) Error!Value {
            var digest: [Hash.digest_length]u8 = undefined;
            Hash.hash(arguments[0].blob, &digest, .{});
            return .{ .blob = try gpa.dupe(u8, &digest) };
        }
    }.call;
}

// ── Bits ──

fn bitLength(_: Allocator, arguments: []const Value) Error!Value {
    return .{ .integer = @intCast(8 * bytesOf(arguments[0]).len) };
}

fn bitCount(_: Allocator, arguments: []const Value) Error!Value {
    var count: i64 = 0;
    for (arguments[0].blob) |byte| count += @popCount(byte);
    return .{ .integer = count };
}

/// The place of a byte, or an error if there is none.
fn placeIn(bytes: []const u8, place: i64) Error!usize {
    return if (place < 0 or place >= bytes.len) error.ValueOutOfRange else @intCast(place);
}

fn getByte(_: Allocator, arguments: []const Value) Error!Value {
    const bytes = arguments[0].blob;
    return .{ .integer = bytes[try placeIn(bytes, arguments[1].integer)] };
}

fn setByte(gpa: Allocator, arguments: []const Value) Error!Value {
    const place = try placeIn(arguments[0].blob, arguments[1].integer);
    const bytes = try gpa.dupe(u8, arguments[0].blob);
    bytes[place] = @truncate(@as(u64, @bitCast(arguments[2].integer)));
    return .{ .blob = bytes };
}

/// The first bit of a byte is the one that counts 1.
fn getBit(_: Allocator, arguments: []const Value) Error!Value {
    const bytes = arguments[0].blob;
    const number = arguments[1].integer;
    const place = try placeIn(bytes, @divFloor(number, 8));
    return .{ .integer = bytes[place] >> @intCast(@mod(number, 8)) & 1 };
}

fn setBit(gpa: Allocator, arguments: []const Value) Error!Value {
    const number = arguments[1].integer;
    const place = try placeIn(arguments[0].blob, @divFloor(number, 8));
    if (arguments[2].integer != 0 and arguments[2].integer != 1) return error.InvalidArgument;
    const bytes = try gpa.dupe(u8, arguments[0].blob);
    const bit = @as(u8, 1) << @intCast(@mod(number, 8));
    if (arguments[2].integer == 1) bytes[place] |= bit else bytes[place] &= ~bit;
    return .{ .blob = bytes };
}

const Encoding = enum { hex, base64, escape };

fn encodingOf(name: []const u8) Error!Encoding {
    inline for (@typeInfo(Encoding).@"enum".field_names) |field_name| {
        if (std.ascii.eqlIgnoreCase(name, field_name)) return @field(Encoding, field_name);
    }
    return error.InvalidArgument;
}

fn encode(gpa: Allocator, arguments: []const Value) Error!Value {
    const bytes = arguments[0].blob;
    if (bytes.len > bytes_max / 4) return error.ValueOutOfRange;
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(gpa);
    switch (try encodingOf(arguments[1].text)) {
        .hex => for (bytes) |byte| try result.print(gpa, "{x:0>2}", .{byte}),
        .base64 => {
            // 57 bytes are the 76 characters of a line.
            var line: [76]u8 = undefined;
            var chunks = std.mem.window(u8, bytes, 57, 57);
            while (chunks.next()) |chunk| {
                if (result.items.len > 0) try result.append(gpa, '\n');
                try result.appendSlice(gpa, base64.Encoder.encode(&line, chunk));
            }
        },
        .escape => for (bytes) |byte| switch (byte) {
            '\\' => try result.appendSlice(gpa, "\\\\"),
            0, 0x80...0xff => try result.print(gpa, "\\{o:0>3}", .{byte}),
            else => try result.append(gpa, byte),
        },
    }
    return .{ .text = try result.toOwnedSlice(gpa) };
}

fn decode(gpa: Allocator, arguments: []const Value) Error!Value {
    const encoding = try encodingOf(arguments[1].text);
    if (encoding == .escape) return decodeEscapes(gpa, arguments[0].text);
    const digits = try gpa.dupe(u8, arguments[0].text);
    defer gpa.free(digits);
    var count: usize = 0;
    for (digits) |digit| {
        if (std.ascii.isWhitespace(digit)) continue;
        digits[count] = digit;
        count += 1;
    }
    if (encoding == .hex) return .{ .blob = try cast.parseHex(gpa, digits[0..count]) };

    const size = base64.Decoder.calcSizeForSlice(digits[0..count]) catch return error.InvalidValue;
    const bytes = try gpa.alloc(u8, size);
    errdefer gpa.free(bytes);
    base64.Decoder.decode(bytes, digits[0..count]) catch return error.InvalidValue;
    return .{ .blob = bytes };
}

/// Two backslashes are one, and a backslash with three octal digits is a byte.
fn decodeEscapes(gpa: Allocator, text: []const u8) Error!Value {
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(gpa);
    var at: usize = 0;
    while (at < text.len) {
        const rest = text[at..];
        if (rest[0] != '\\') {
            try result.append(gpa, rest[0]);
            at += 1;
        } else if (rest.len > 1 and rest[1] == '\\') {
            try result.append(gpa, '\\');
            at += 2;
        } else {
            if (rest.len < 4) return error.InvalidValue;
            const byte = std.fmt.parseInt(u8, rest[1..4], 8) catch return error.InvalidValue;
            try result.append(gpa, byte);
            at += 4;
        }
    }
    return .{ .blob = try result.toOwnedSlice(gpa) };
}

// ── Showing values ──

/// The text that a client gets for a value. A BOOLEAN is `t` or `f` there, and `true` or `false`
/// when it is cast to TEXT.
fn appendShown(gpa: Allocator, out: *std.ArrayList(u8), value: Value) Allocator.Error!void {
    if (value == .boolean) return out.append(gpa, if (value.boolean) 't' else 'f');
    const text = try cast.format(gpa, value);
    defer gpa.free(text);
    try out.appendSlice(gpa, text);
}

fn concat(gpa: Allocator, arguments: []const Value) Error!Value {
    return joinShown(gpa, arguments, "");
}

fn concatWithSeparator(gpa: Allocator, arguments: []const Value) Error!Value {
    if (arguments[0] == .null_value) return .null_value;
    return joinShown(gpa, arguments[1..], arguments[0].text);
}

fn joinShown(gpa: Allocator, values: []const Value, separator: []const u8) Error!Value {
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(gpa);
    var is_first = true;
    for (values) |value| {
        if (value == .null_value) continue;
        if (!is_first) try result.appendSlice(gpa, separator);
        try appendShown(gpa, &result, value);
        is_first = false;
    }
    return .{ .text = try result.toOwnedSlice(gpa) };
}

/// `array_to_string(array, separator, null_text)`. NULLs are left out if they have no text.
fn arrayToString(gpa: Allocator, arguments: []const Value) Error!Value {
    if (arguments[0] == .null_value or arguments[1] == .null_value) return .null_value;
    const has_null_text = arguments.len == 3 and arguments[2] == .text;
    const null_text = if (has_null_text) arguments[2].text else null;
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(gpa);
    var is_first = true;
    try appendElements(gpa, &result, arguments[0].array, arguments[1].text, null_text, &is_first);
    return .{ .text = try result.toOwnedSlice(gpa) };
}

fn appendElements(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    elements: []const Value,
    separator: []const u8,
    null_text: ?[]const u8,
    is_first: *bool,
) Allocator.Error!void {
    for (elements) |element| {
        if (element == .array) {
            try appendElements(gpa, out, element.array, separator, null_text, is_first);
            continue;
        }
        if (element == .null_value and null_text == null) continue;
        if (!is_first.*) try out.appendSlice(gpa, separator);
        is_first.* = false;
        if (element == .null_value) {
            try out.appendSlice(gpa, null_text.?);
        } else {
            try appendShown(gpa, out, element);
        }
    }
}

/// `string_to_array(text, separator, null_text)`. A part that is `null_text` becomes NULL. If the
/// separator is NULL, each character is an element.
fn stringToArray(gpa: Allocator, arguments: []const Value) Error!Value {
    if (arguments[0] == .null_value) return .null_value;
    const text = arguments[0].text;
    const has_null_text = arguments.len == 3 and arguments[2] == .text;
    const null_text = if (has_null_text) arguments[2].text else null;
    var elements: std.ArrayList(Value) = .empty;
    errdefer {
        for (elements.items) |element| element.free(gpa);
        elements.deinit(gpa);
    }
    if (text.len == 0) return .{ .array = try elements.toOwnedSlice(gpa) };
    if (arguments[1] == .null_value) {
        var characters: Characters = .{ .text = text };
        while (characters.next()) |part| try appendPart(gpa, &elements, part, null_text);
    } else if (arguments[1].text.len == 0) {
        try appendPart(gpa, &elements, text, null_text);
    } else {
        var parts = std.mem.splitSequence(u8, text, arguments[1].text);
        while (parts.next()) |part| try appendPart(gpa, &elements, part, null_text);
    }
    return .{ .array = try elements.toOwnedSlice(gpa) };
}

fn appendPart(
    gpa: Allocator,
    elements: *std.ArrayList(Value),
    part: []const u8,
    null_text: ?[]const u8,
) Allocator.Error!void {
    try elements.ensureUnusedCapacity(gpa, 1);
    const is_null = null_text != null and std.mem.eql(u8, part, null_text.?);
    const element: Value = if (is_null) .null_value else .{ .text = try gpa.dupe(u8, part) };
    elements.appendAssumeCapacity(element);
}

// ── Quotes ──

/// The parts of a name with points: `App."Users"` is {app,Users}. What is behind the name is an
/// error, unless the second argument is false.
fn parseIdentifier(gpa: Allocator, arguments: []const Value) Error!Value {
    const is_strict = arguments.len < 2 or arguments[1].boolean;
    var names: std.ArrayList(Value) = .empty;
    errdefer {
        for (names.items) |name| name.free(gpa);
        names.deinit(gpa);
    }
    var rest = std.mem.trimStart(u8, arguments[0].text, &std.ascii.whitespace);
    while (true) {
        try names.ensureUnusedCapacity(gpa, 1);
        names.appendAssumeCapacity(.{ .text = try takeName(gpa, &rest) });
        rest = std.mem.trimStart(u8, rest, &std.ascii.whitespace);
        if (rest.len == 0) break;
        if (rest[0] != '.') {
            if (is_strict) return error.InvalidArgument;
            break;
        }
        rest = std.mem.trimStart(u8, rest[1..], &std.ascii.whitespace);
    }
    return .{ .array = try names.toOwnedSlice(gpa) };
}

/// Takes a name from the start of `rest`. One without quotes gets small letters.
fn takeName(gpa: Allocator, rest: *[]const u8) Error![]u8 {
    var name: std.ArrayList(u8) = .empty;
    errdefer name.deinit(gpa);
    if (rest.len > 0 and rest.*[0] == '"') {
        rest.* = rest.*[1..];
        while (true) {
            const end = std.mem.findScalar(u8, rest.*, '"') orelse return error.InvalidArgument;
            try name.appendSlice(gpa, rest.*[0..end]);
            rest.* = rest.*[end + 1 ..];
            if (rest.len == 0 or rest.*[0] != '"') break;
            try name.append(gpa, '"');
            rest.* = rest.*[1..];
        }
        if (name.items.len == 0) return error.InvalidArgument;
        return name.toOwnedSlice(gpa);
    }
    var end: usize = 0;
    while (end < rest.len) : (end += 1) switch (rest.*[end]) {
        'a'...'z', 'A'...'Z', '_', 0x80...0xff => {},
        '0'...'9', '$' => if (end == 0) return error.InvalidArgument,
        else => break,
    };
    if (end == 0) return error.InvalidArgument;
    const word = rest.*[0..end];
    rest.* = rest.*[end..];
    return std.ascii.allocLowerString(gpa, word);
}

/// `1.5 GB` as a number of bytes, as `pg_size_pretty` writes it.
fn sizeInBytes(gpa: Allocator, arguments: []const Value) Error!Value {
    const text = std.mem.trim(u8, arguments[0].text, &std.ascii.whitespace);
    var end: usize = 0;
    while (end < text.len) : (end += 1) switch (text[end]) {
        '0'...'9', '.' => {},
        '+', '-' => if (end > 0 and text[end - 1] != 'e' and text[end - 1] != 'E') break,
        // `1e3 kB`, but `1 EB` is no size.
        'e', 'E' => {
            const next = text[end + 1 ..];
            const is_exponent = next.len > 0 and
                (std.ascii.isDigit(next[0]) or next[0] == '-' or next[0] == '+');
            if (!is_exponent) break;
        },
        else => break,
    };
    const number = try cast.parseNumeric(gpa, text[0..end]);
    defer number.free(gpa);
    const unit = std.mem.trimStart(u8, text[end..], &std.ascii.whitespace);
    const units = [_][]const u8{ "bytes", "kB", "MB", "GB", "TB", "PB" };
    const exponent: u6 = if (unit.len == 0) 0 else for (units, 0..) |name, i| {
        if (std.ascii.eqlIgnoreCase(name, unit)) break @intCast(i);
    } else return error.InvalidArgument;
    const bytes = try numeric.multiply(gpa, number, .ofInteger(@as(i64, 1) << (10 * exponent)));
    defer bytes.free(gpa);
    return cast.cast(gpa, .{ .numeric = bytes }, .{ .column_type = .integer }, .explicit);
}

/// A text with characters by their numbers in it: `\0041`, `\+000041`, `\u0041` or
/// `\U00000041`. Two backslashes are one.
fn unescaped(gpa: Allocator, arguments: []const Value) Error!Value {
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(gpa);
    var rest = arguments[0].text;
    // The first half of a character that UTF-16 writes in two.
    var high: ?u21 = null;
    while (std.mem.findScalar(u8, rest, '\\')) |start| {
        if (start > 0 and high != null) return error.InvalidArgument;
        try result.appendSlice(gpa, rest[0..start]);
        rest = rest[start + 1 ..];
        if (rest.len == 0) return error.InvalidArgument;
        if (rest[0] == '\\') {
            if (high != null) return error.InvalidArgument;
            try result.append(gpa, '\\');
            rest = rest[1..];
            continue;
        }
        const skipped: usize, const digits_count: usize = switch (rest[0]) {
            '+' => .{ 1, 6 },
            'u' => .{ 1, 4 },
            'U' => .{ 1, 8 },
            else => .{ 0, 4 },
        };
        const end = skipped + digits_count;
        if (rest.len < end) return error.InvalidArgument;
        for (rest[skipped..end]) |digit| {
            if (!std.ascii.isHex(digit)) return error.InvalidArgument;
        }
        const wide = std.fmt.parseInt(u32, rest[skipped..end], 16) catch
            return error.InvalidArgument;
        const code = std.math.cast(u21, wide) orelse return error.InvalidArgument;
        rest = rest[end..];
        const is_low = code >= 0xdc00 and code < 0xe000;
        if (is_low != (high != null) or code == 0) return error.InvalidArgument;
        if (code >= 0xd800 and code < 0xdc00) {
            high = code;
            continue;
        }
        const own = if (high) |first|
            0x10000 + ((first - 0xd800) << 10) + (code - 0xdc00)
        else
            code;
        high = null;
        var buffer: [4]u8 = undefined;
        const width = std.unicode.utf8Encode(own, &buffer) catch return error.InvalidArgument;
        try result.appendSlice(gpa, buffer[0..width]);
    }
    if (high != null) return error.InvalidArgument;
    try result.appendSlice(gpa, rest);
    return .{ .text = try result.toOwnedSlice(gpa) };
}

fn quoteIdentifier(gpa: Allocator, arguments: []const Value) Error!Value {
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(gpa);
    try appendIdentifier(gpa, &result, arguments[0].text);
    return .{ .text = try result.toOwnedSlice(gpa) };
}

/// A name with quotes if it needs some: `a b`, `Name`, `select`.
fn appendIdentifier(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    name: []const u8,
) Allocator.Error!void {
    if (tokenizer.isPlainName(name)) return out.appendSlice(gpa, name);
    try appendQuoted(gpa, out, name, '"');
}

fn appendQuoted(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    text: []const u8,
    quote: u8,
) Allocator.Error!void {
    try out.append(gpa, quote);
    for (text) |byte| {
        if (byte == quote) try out.append(gpa, quote);
        try out.append(gpa, byte);
    }
    try out.append(gpa, quote);
}

fn quoteLiteral(gpa: Allocator, arguments: []const Value) Error!Value {
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(gpa);
    try appendLiteral(gpa, &result, arguments[0]);
    return .{ .text = try result.toOwnedSlice(gpa) };
}

fn quoteNullable(gpa: Allocator, arguments: []const Value) Error!Value {
    return if (arguments[0] == .null_value) copyOf(gpa, "NULL") else quoteLiteral(gpa, arguments);
}

fn appendLiteral(gpa: Allocator, out: *std.ArrayList(u8), value: Value) Allocator.Error!void {
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    try appendShown(gpa, &text, value);
    try appendQuoted(gpa, out, text.items, '\'');
}

// ── format() ──

/// `format(template, values...)` with `%s` for a value, `%I` for a name, `%L` for a literal, and
/// `%%`. There can be the number of the argument, a minus and a width: `%2$-10s`.
fn format(gpa: Allocator, arguments: []const Value) Error!Value {
    if (arguments[0] == .null_value) return .null_value;
    var formatter: Formatter = .{
        .gpa = gpa,
        .template = arguments[0].text,
        .values = arguments[1..],
    };
    errdefer formatter.out.deinit(gpa);
    while (formatter.take()) |byte| {
        if (byte != '%') {
            try formatter.out.append(gpa, byte);
        } else if (formatter.peek() == '%') {
            try formatter.out.append(gpa, formatter.take().?);
        } else {
            try formatter.writeValue();
        }
    }
    return .{ .text = try formatter.out.toOwnedSlice(gpa) };
}

const Formatter = struct {
    gpa: Allocator,
    template: []const u8,
    at: usize = 0,
    values: []const Value,
    /// The argument that comes next, if the template does not name one.
    next_index: usize = 0,
    out: std.ArrayList(u8) = .empty,

    fn peek(self: *const Formatter) ?u8 {
        return if (self.at < self.template.len) self.template[self.at] else null;
    }

    fn take(self: *Formatter) ?u8 {
        const byte = self.peek() orelse return null;
        self.at += 1;
        return byte;
    }

    fn takeNumber(self: *Formatter) Error!?usize {
        const start = self.at;
        while (self.peek()) |byte| : (self.at += 1) if (!std.ascii.isDigit(byte)) break;
        if (self.at == start) return null;
        const digits = self.template[start..self.at];
        const number = std.fmt.parseInt(u31, digits, 10) catch return error.ValueOutOfRange;
        return number;
    }

    /// The argument with a number, which is 1 for the first one after the template.
    fn valueAt(self: *Formatter, number: ?usize) Error!Value {
        const index = if (number) |one| blk: {
            if (one > 0) break :blk one - 1;
            const text = "format specifies argument 0, but arguments are numbered from 1";
            return invalid(text, .{});
        } else self.next_index;
        if (index >= self.values.len) return invalid("too few arguments for format()", .{});
        self.next_index = index + 1;
        return self.values[index];
    }

    fn invalid(comptime text: []const u8, args: anytype) Error {
        return reason.give(error.InvalidArgument, "22023", text, args);
    }

    fn unterminated() Error {
        const err = invalid("unterminated format() type specifier", .{});
        reason.suggest("For a single \"%\" use \"%%\".", .{});
        return err;
    }

    fn writeValue(self: *Formatter) Error!void {
        var position: ?usize = null;
        const start = self.at;
        if (try self.takeNumber()) |number| {
            if (self.peek() == '$') {
                self.at += 1;
                position = number;
            } else self.at = start; // It is the width.
        }
        var is_left = false;
        while (self.peek() == '-') : (self.at += 1) is_left = true;
        var width: i64 = @intCast(try self.takeNumber() orelse 0);
        if (width == 0 and self.peek() == '*') width = try self.takeWidth();
        if (width < 0) is_left = true;

        const kind = self.take() orelse return unterminated();
        if (std.mem.findScalar(u8, "sIL", kind) == null) {
            const len = std.unicode.utf8ByteSequenceLength(kind) catch 1;
            const own = self.template[self.at - 1 ..];
            const text = "unrecognized format() type specifier \"{s}\"";
            const err = invalid(text, .{own[0..@min(len, own.len)]});
            reason.suggest("For a single \"%\" use \"%%\".", .{});
            return err;
        }
        const value = try self.valueAt(position);
        var shown: std.ArrayList(u8) = .empty;
        defer shown.deinit(self.gpa);
        try self.appendAs(&shown, kind, value);
        const count = countCharacters(shown.items);
        const missing = @as(usize, @intCast(@abs(width))) -| count;
        if (missing > bytes_max) return error.ValueOutOfRange;
        if (!is_left) try self.out.appendNTimes(self.gpa, ' ', missing);
        try self.out.appendSlice(self.gpa, shown.items);
        if (is_left) try self.out.appendNTimes(self.gpa, ' ', missing);
    }

    /// `*` or `*2$`: the width is an argument.
    fn takeWidth(self: *Formatter) Error!i64 {
        assert(self.peek() == '*');
        self.at += 1;
        const number = try self.takeNumber();
        if (number != null and self.take() != '$') {
            const text = "width argument position must be ended by \"$\"";
            return invalid(text, .{});
        }
        const value = try self.valueAt(number);
        if (value == .null_value) return 0;
        return if (value == .integer) value.integer else error.TypeError;
    }

    fn appendAs(self: *Formatter, out: *std.ArrayList(u8), kind: u8, value: Value) Error!void {
        switch (kind) {
            's' => if (value != .null_value) try appendShown(self.gpa, out, value),
            'I' => {
                if (value == .null_value) {
                    const text = "null values cannot be formatted as an SQL identifier";
                    return reason.give(error.InvalidArgument, "22004", text, .{});
                }
                var name: std.ArrayList(u8) = .empty;
                defer name.deinit(self.gpa);
                try appendShown(self.gpa, &name, value);
                try appendIdentifier(self.gpa, out, name.items);
            },
            'L' => {
                if (value == .null_value) return out.appendSlice(self.gpa, "NULL");
                try appendLiteral(self.gpa, out, value);
            },
            else => unreachable, // SAFETY: `writeValue` lets no other one come here.
        }
    }
};

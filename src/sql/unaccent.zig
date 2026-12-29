//! The extension `unaccent`: texts without the accents and other marks of their letters.
//!
//! `unaccent.txt` has the characters that change, in the order of their numbers, and behind a blank
//! what PostgreSQL 16 makes of each: `é` becomes `e`, `Æ` becomes `AE`, and an accent that is a
//! character of its own goes.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const Database = @import("engine.zig").Database;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Value = executor.Value;
const extension = @import("extension.zig");
const reason = @import("reason.zig");
const schema = @import("schema.zig");

pub const name = "unaccent";

/// `unaccent([dictionary,] text)`. PostgreSQL has a dictionary of the same name, which is the only
/// one here.
pub fn run(db: *Database, arena: Allocator, values: []const Value) EvalError!Value {
    if (values.len == 1) return .{ .text = try plain(arena, values[0].text) };
    const dictionary = values[0].text;
    if (!try isDictionary(db, arena, dictionary)) {
        const text = "text search dictionary \"{s}\" does not exist";
        return reason.give(error.InvalidArgument, "42704", text, .{dictionary});
    }
    return .{ .text = try plain(arena, values[1].text) };
}

/// Whether it is the name of the extension, which can have its schema.
fn isDictionary(db: *Database, arena: Allocator, dictionary: []const u8) EvalError!bool {
    if (std.ascii.eqlIgnoreCase(dictionary, name)) return true;
    const own = schema.split(dictionary);
    if (!std.ascii.eqlIgnoreCase(own.own, name)) return false;
    const entry = db.catalog.getEntry(arena, .extension, name) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.StorageError;
    return own.isIn(extension.schemaIn(entry orelse return false));
}

/// The text without accents. Bytes that are no UTF-8 stay as they are.
pub fn plain(gpa: Allocator, text: []const u8) Allocator.Error![]const u8 {
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(gpa);
    try result.ensureTotalCapacity(gpa, text.len);
    var at: usize = 0;
    while (at < text.len) {
        const length = std.unicode.utf8ByteSequenceLength(text[at]) catch 1;
        const bytes = text[at..@min(text.len, at + length)];
        at += bytes.len;
        const code = if (length == 1) null else std.unicode.utf8Decode(bytes) catch null;
        const own = if (code) |character| find(character) else null;
        try result.appendSlice(gpa, own orelse bytes);
    }
    return result.toOwnedSlice(gpa);
}

/// What a character beyond ASCII becomes, or null if it stays.
fn find(character: u21) ?[]const u8 {
    assert(character > 0x7f);
    const i = std.sort.binarySearch(Rule, &table, character, order) orelse return null;
    return table[i].text;
}

fn order(wanted: u21, rule: Rule) std.math.Order {
    return std.math.order(wanted, rule.character);
}

const rules = @embedFile("unaccent.txt");

const count = count: {
    @setEvalBranchQuota(4 * rules.len);
    break :count std.mem.countScalar(u8, rules, '\n');
};

const Rule = struct { character: u21, text: []const u8 };

const table: [count]Rule = table: {
    @setEvalBranchQuota(40 * rules.len);
    var all: [count]Rule = undefined;
    var lines = std.mem.splitScalar(u8, rules, '\n');
    for (&all) |*rule| {
        const character, const text = std.mem.cutScalar(u8, lines.next().?, ' ').?;
        // SAFETY: The file is UTF-8.
        const code = std.unicode.utf8Decode(character) catch unreachable;
        rule.* = .{ .character = code, .text = text };
    }
    break :table all;
};

test find {
    try std.testing.expectEqualStrings("e", find('é').?);
    try std.testing.expectEqualStrings("(C)", find('©').?);
    try std.testing.expectEqualStrings("", find('\u{301}').?);
    try std.testing.expectEqualStrings("->", find('￫').?);
    try std.testing.expectEqual(null, find('가'));
    try std.testing.expectEqual(null, find(0x80));
    try std.testing.expectEqual(null, find(0x10ffff));
    for (table[1..], table[0 .. count - 1]) |rule, before| {
        try std.testing.expect(before.character < rule.character);
    }
}

test plain {
    const text = try plain(std.testing.allocator, "Ça \xffa va\xc3 ½ e\u{301}té 서울 Ώ");
    defer std.testing.allocator.free(text);
    try std.testing.expectEqualStrings("Ca \xffa va\xc3 1/2 ete 서울 Ω", text);
}

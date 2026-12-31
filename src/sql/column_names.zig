//! The names of columns in lists and in the texts of expressions, which the catalog keeps as SQL.

const std = @import("std");
const Allocator = std.mem.Allocator;

const isPlainName = @import("tokenizer.zig").isPlainName;
const Token = @import("tokenizer.zig").Token;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const TokenType = @import("tokenizer.zig").TokenType;

/// A name for a text of the catalog, which keeps a quote in a name doubled.
pub fn quoted(gpa: Allocator, name: []const u8) Allocator.Error![]const u8 {
    if (isPlainName(name)) return name;
    return std.mem.concat(gpa, u8, &.{ "\"", name, "\"" });
}

pub fn has(names: []const []const u8, wanted: []const u8) bool {
    for (names) |name| {
        if (std.ascii.eqlIgnoreCase(name, wanted)) return true;
    }
    return false;
}

pub fn renamed(
    gpa: Allocator,
    names: []const []const u8,
    old_name: []const u8,
    new_name: []const u8,
) Allocator.Error![]const []const u8 {
    const result = try gpa.dupe([]const u8, names);
    for (result) |*name| {
        if (std.ascii.eqlIgnoreCase(name.*, old_name)) name.* = new_name;
    }
    return result;
}

/// The names in the text of an expression that stand for a column.
const Places = struct {
    tokenizer: Tokenizer,
    previous: TokenType = .eof,
    following: Token,

    fn init(sql: []const u8) Places {
        var tokenizer: Tokenizer = .init(sql);
        const first = tokenizer.next();
        return .{ .tokenizer = tokenizer, .following = first };
    }

    /// The next place where `column` is named.
    fn next(self: *Places, column: []const u8) ?Token {
        while (self.following.type != .eof) {
            const before = self.previous;
            const token = self.following;
            self.previous = token.type;
            self.following = self.tokenizer.next();
            if (before == .type_cast or before == .kw_as) continue; // The name of a type.
            const text = self.tokenizer.source[token.start..][0..token.len];
            const name = switch (token.type) {
                .string_literal, .blob_literal, .bit_literal => continue,
                .quoted_identifier => text[1 .. text.len - 1],
                else => text,
            };
            switch (self.following.type) {
                // A function, the table of the column, or a type as in `DATE '2024-01-01'`.
                .left_paren, .dot, .string_literal => continue,
                else => {},
            }
            if (std.ascii.eqlIgnoreCase(name, column)) return token;
        }
        return null;
    }
};

pub fn isIn(sql: []const u8, column: []const u8) bool {
    var names: Places = .init(sql);
    return names.next(column) != null;
}

/// The text of an expression without the name of its table before the columns: `a` for `t.a` and
/// for `public.t.a`.
pub fn withoutTable(gpa: Allocator, sql: []const u8, table: []const u8) Allocator.Error![]const u8 {
    if (std.ascii.findIgnoreCase(sql, table) == null) return sql;
    var text: std.ArrayList(u8) = .empty;
    var written: usize = 0;
    var tokenizer: Tokenizer = .init(sql);
    // Where the names before the next dot begin.
    var start: ?usize = null;
    var token = tokenizer.next();
    while (token.type != .eof) {
        const next = tokenizer.next();
        defer token = next;
        const lexeme = token.lexeme(sql);
        if (next.type != .dot) {
            if (token.type != .dot) start = null;
            continue;
        }
        const is_table = if (token.type == .quoted_identifier)
            std.mem.eql(u8, lexeme[1 .. lexeme.len - 1], table)
        else
            std.ascii.eqlIgnoreCase(lexeme, table);
        if (start == null) start = token.start;
        if (!is_table) continue;
        // In `t.t.a`, the first one is gone already.
        if (written <= start.?) try text.appendSlice(gpa, sql[written..start.?]);
        written = next.start + next.len;
    }
    try text.appendSlice(gpa, sql[written..]);
    return text.items;
}

test withoutTable {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_][2][]const u8{
        .{ "t.a > 0", "a > 0" },
        .{ "f(public.t.a, T.b)::text || 't.c'", "f(a, b)::text || 't.c'" },
        .{ "\"t\".\"A\" + t", "\"A\" + t" },
        .{ "\"T\".a = u.t", "\"T\".a = u.t" },
        .{ "a + tt.b", "a + tt.b" },
        .{ "1.5 > t.a", "1.5 > a" },
        .{ "b + t.t.a", "b + a" },
    }) |case| {
        const sql, const expected = case;
        try std.testing.expectEqualStrings(expected, try withoutTable(arena.allocator(), sql, "t"));
    }
}

pub fn renamedInSql(
    gpa: Allocator,
    sql: []const u8,
    old_name: []const u8,
    new_name: []const u8,
) Allocator.Error![]const u8 {
    var text: std.ArrayList(u8) = .empty;
    var names: Places = .init(sql);
    var end: usize = 0;
    const name = try quoted(gpa, new_name);
    while (names.next(old_name)) |token| {
        try text.print(gpa, "{s}{s}", .{ sql[end..token.start], name });
        end = token.start + token.len;
    }
    try text.appendSlice(gpa, sql[end..]);
    return text.items;
}

//! The names of columns in lists and in the texts of expressions, which the catalog keeps as SQL.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Token = @import("tokenizer.zig").Token;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const TokenType = @import("tokenizer.zig").TokenType;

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
                .string_literal, .blob_literal => continue,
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

pub fn renamedInSql(
    gpa: Allocator,
    sql: []const u8,
    old_name: []const u8,
    new_name: []const u8,
) Allocator.Error![]const u8 {
    var text: std.ArrayList(u8) = .empty;
    var names: Places = .init(sql);
    var end: usize = 0;
    while (names.next(old_name)) |token| {
        try text.print(gpa, "{s}\"{s}\"", .{ sql[end..token.start], new_name });
        end = token.start + token.len;
    }
    try text.appendSlice(gpa, sql[end..]);
    return text.items;
}

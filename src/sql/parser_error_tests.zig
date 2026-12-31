//! Statements that end too early or say nothing. `testdata/syntax_error.sql` has the others, with
//! the errors of PostgreSQL.

const std = @import("std");
const ast = @import("ast.zig");
const Parser = @import("parser.zig").Parser;
const testing = std.testing;

fn expectMessage(message: []const u8, sql: []const u8) !void {
    var arena: ast.AstArena = .init(testing.allocator);
    defer arena.deinit();
    var parser: Parser = try .init(testing.allocator, sql, &arena);
    defer parser.deinit();
    try testing.expectError(error.ParseFailed, parser.parseStatement());
    const failure = try parser.failure(arena.allocator());
    try testing.expectEqualStrings("42601", failure.sqlstate);
    try testing.expectStringStartsWith(failure.message, message);
}

test "a text, a name and a comment without an end" {
    try expectMessage("unterminated quoted string", "SELECT 'unclosed string FROM users");
    try expectMessage("unterminated quoted identifier", "SELECT \"unclosed FROM users");
    // The condition would be gone, and all rows with it.
    try expectMessage("unterminated /* comment", "DELETE FROM users /* WHERE id = 1");
}

test "a parenthesis without an end" {
    for ([_][]const u8{
        "INSERT INTO users VALUES (1, 2",
        "SELECT * FROM users WHERE (id = 1 AND name = 'Alice'",
        "SELECT COUNT(* FROM users",
        "SELECT * FROM users WHERE id IN (1, 2, 3",
        "SELECT * FROM (SELECT * FROM users",
        "SELECT * FROM users WHERE id IN (SELECT id FROM orders",
        "SELECT * FROM users WHERE EXISTS (SELECT 1 FROM orders",
    }) |sql| try expectMessage("syntax error at ", sql);
}

test "a word of SQL in the place of a name" {
    // PostgreSQL finds the mistake one word earlier, as no name can be such a word there.
    for ([_][]const u8{
        "UPDATE users SET name = 'Alice', WHERE id = 1",
        "DELETE FROM WHERE id = 1",
        "SELECT CASE WHEN THEN 1 END FROM users",
        "SELECT CASE ELSE 0 END FROM users",
    }) |sql| try expectMessage("syntax error at ", sql);
}

test "a statement without a word" {
    for ([_][]const u8{ "", " \n\t ", ";", ";;;", "-- nothing", "/* nothing */" }) |sql| {
        var arena: ast.AstArena = .init(testing.allocator);
        defer arena.deinit();
        var parser: Parser = try .init(testing.allocator, sql, &arena);
        defer parser.deinit();
        try testing.expectEqual(null, try parser.parseStatement());
    }
}

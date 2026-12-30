//! Checks the code in the documents, which nothing else would notice when it stops working.
//!
//! A block of Zig is a part of one of the examples, whose tests run it. The statements of a block of
//! SQL run in the guide. In the SQL reference they are only parsed, as its tables do not exist.

const std = @import("std");
const silica = @import("silica");

const testing = std.testing;
const readme = @embedFile("README.md");
const guide = @embedFile("GETTING_STARTED.md");
const sql_reference = @embedFile("SQL_REFERENCE.md");
const api_reference = @embedFile("API_REFERENCE.md");
const crash_tests = @embedFile("CRASH_TESTS.md");

test {
    _ = @import("embedded.zig");
    _ = @import("guide.zig");
    _ = @import("api.zig");
}

test "the Zig in the documents is the one of the examples" {
    const examples = @embedFile("embedded.zig") ++ @embedFile("guide.zig") ++ @embedFile("api.zig");
    for ([_][]const u8{ readme, guide, api_reference, crash_tests }) |document| {
        var blocks: Blocks = .{ .rest = document, .language = "zig" };
        var count: usize = 0;
        while (blocks.next()) |code| : (count += 1) {
            errdefer std.log.err("not in the examples:\n{s}", .{code});
            try testing.expect(std.mem.find(u8, examples, code) != null);
        }
        try testing.expect(count > 0);
    }
}

test "the SQL of the guide runs" {
    var db = try silica.Database.open(testing.io, testing.allocator, ":memory:", .{});
    defer db.close();
    var blocks: Blocks = .{ .rest = guide, .language = "sql" };
    var count: usize = 0;
    while (blocks.next()) |sql| {
        var statements: silica.tokenizer.StatementIterator = .init(sql);
        while (statements.next()) |statement| : (count += 1) {
            errdefer std.log.err("{s}", .{statement});
            var result = try db.exec(statement);
            defer result.close(testing.allocator);
            const rows = result.rows orelse continue;
            while (try rows.next()) |next| {
                var row = next;
                row.deinit();
            }
        }
    }
    try testing.expect(count > 10);
}

test "the SQL of the reference can be parsed" {
    var blocks: Blocks = .{ .rest = sql_reference, .language = "sql" };
    var count: usize = 0;
    while (blocks.next()) |sql| {
        var statements: silica.tokenizer.StatementIterator = .init(sql);
        while (statements.next()) |statement| : (count += 1) {
            errdefer std.log.err("{s}", .{statement});
            try expectParsed(statement);
        }
    }
    try testing.expect(count > 100);
}

fn expectParsed(sql: []const u8) !void {
    var arena: silica.ast.AstArena = .init(testing.allocator);
    defer arena.deinit();
    var parser: silica.parser.Parser = try .init(testing.allocator, sql, &arena);
    defer parser.deinit();
    _ = try parser.parseOnlyStatement();
}

/// The blocks of code of a document that name `language` alone in their first line.
const Blocks = struct {
    rest: []const u8,
    language: []const u8,

    const fence = "\n```";

    fn next(self: *Blocks) ?[]const u8 {
        while (true) {
            _, const block = std.mem.cut(u8, self.rest, fence) orelse return null;
            const language, const code = std.mem.cut(u8, block, "\n").?;
            const end = std.mem.find(u8, code, "```").?;
            self.rest = code[end + "```".len ..];
            if (std.mem.eql(u8, language, self.language)) return code[0..end];
        }
    }
};

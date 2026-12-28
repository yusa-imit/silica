//! The names of sequences in texts, such as `nextval('public.numbers')`, also inside of the SQL of
//! a DEFAULT that the catalog keeps.

const std = @import("std");
const Allocator = std.mem.Allocator;

const rewrite = @import("rewrite.zig");
const ast = @import("ast.zig");
const Catalog = @import("catalog.zig").Catalog;
const schema_mod = @import("schema.zig");
const tokenizer_mod = @import("tokenizer.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const Token = tokenizer_mod.Token;

pub const Name = struct {
    /// Null if the text has none.
    schema: ?[]const u8,
    own: []const u8,

    /// As it is in a message.
    pub fn format(self: Name, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        if (self.schema) |schema| try writer.print("{s}.", .{schema});
        try writer.writeAll(self.own);
    }
};

/// Reads a name as in a statement: `Name` is `name`, and `"Name"` stays. Null if it is none.
pub fn parseName(arena: Allocator, text: []const u8) Allocator.Error!?Name {
    var rest = std.mem.trimStart(u8, text, whitespace);
    const first = try parsePart(arena, &rest) orelse return null;
    if (rest.len == 0) return .{ .schema = null, .own = first };
    if (rest[0] != '.') return null;
    rest = std.mem.trimStart(u8, rest[1..], whitespace);
    const second = try parsePart(arena, &rest) orelse return null;
    return if (rest.len == 0) .{ .schema = first, .own = second } else null;
}

const whitespace = " \t\r\n";

/// Takes one name and the blanks behind it.
fn parsePart(arena: Allocator, rest: *[]const u8) Allocator.Error!?[]const u8 {
    const text = rest.*;
    if (text.len > 0 and text[0] == '"') {
        var name: std.ArrayList(u8) = .empty;
        var i: usize = 1;
        while (i < text.len) : (i += 1) {
            if (text[i] == '"') {
                if (i + 1 == text.len or text[i + 1] != '"') break;
                i += 1;
            }
            try name.append(arena, text[i]);
        } else return null;
        rest.* = std.mem.trimStart(u8, text[i + 1 ..], whitespace);
        return if (name.items.len > 0) name.items else null;
    }
    const end = std.mem.findAny(u8, text, "." ++ whitespace) orelse text.len;
    rest.* = std.mem.trimStart(u8, text[end..], whitespace);
    return if (end > 0) try std.ascii.allocLowerString(arena, text[0..end]) else null;
}

/// The name of a sequence for the text of a function, with quotes if it needs some. `full` is the
/// name in the catalog.
pub fn quoted(arena: Allocator, full: []const u8) Allocator.Error![]const u8 {
    if (tokenizer_mod.isPlainName(full)) return full;
    const name = schema_mod.split(full);
    if (!name.isIn(schema_mod.public)) return std.fmt.allocPrint(arena, "{f}", .{name});
    return std.fmt.allocPrint(arena, "\"{s}\"", .{
        try std.mem.replaceOwned(u8, arena, name.own, "\"", "\"\""),
    });
}

/// Whether the statement takes numbers from a sequence or sets one.
pub fn changesSequences(stmt: *const ast.Stmt) bool {
    const Call = struct {
        pub const enters_queries = true;

        pub fn holds(_: @This(), expr: *const ast.Expr) ?bool {
            if (expr.* != .function_call) return null;
            const name = expr.function_call.name;
            for ([_][]const u8{ "nextval", "setval" }) |wanted| {
                if (std.ascii.eqlIgnoreCase(name, wanted)) return true;
            }
            return null;
        }
    };
    return rewrite.any(Call{}, ast.Stmt, stmt.*);
}

/// As `changesSequences`, for the text of a view or a function. It can be true for one that has the
/// word somewhere else.
pub fn mayChangeSequences(sql: []const u8) bool {
    return std.ascii.findIgnoreCase(sql, "nextval") != null or
        std.ascii.findIgnoreCase(sql, "setval") != null;
}

/// Whether the body of a function has a word that a change of rows or of the schema needs. It can
/// be true for one that has the word somewhere else.
pub fn mayChangeRows(body: []const u8) bool {
    return hasWord(body, &.{
        "insert", "update",  "delete", "merge",  "truncate", "execute", "create",
        "alter",  "drop",    "grant",  "revoke", "analyze",  "reindex", "copy",
        "call",   "comment", "vacuum",
    });
}

/// As `mayChangeRows`, for the words that read a table.
pub fn mayReadRows(body: []const u8) bool {
    return hasWord(body, &.{ "from", "table" });
}

fn hasWord(body: []const u8, words: []const []const u8) bool {
    var tokens: Tokenizer = .init(body);
    while (true) {
        const token = tokens.next();
        if (token.type == .eof) return false;
        const word = token.lexeme(body);
        for (words) |wanted| if (std.ascii.eqlIgnoreCase(word, wanted)) return true;
    }
}

/// Whether the first argument of a function is the name of a sequence.
pub fn takesName(function: []const u8) bool {
    for ([_][]const u8{ "nextval", "currval", "setval" }) |name| {
        if (std.ascii.eqlIgnoreCase(function, name)) return true;
    }
    return false;
}

/// Adds the functions that a text can call. Some of them can be other words before a parenthesis.
/// Which schema a function is in depends on the path of the call, so there is one for each.
pub fn addCalls(
    arena: Allocator,
    sql: []const u8,
    /// Those besides `public`.
    schemas: []const Catalog.Entry,
    functions: *std.StringArrayHashMapUnmanaged(void),
) Allocator.Error!void {
    var tokenizer: Tokenizer = .init(sql);
    var before = tokenizer.next();
    while (before.type != .eof) {
        const token = tokenizer.next();
        defer before = token;
        if (token.type != .left_paren) continue;
        const word = before.lexeme(sql);
        const name = if (before.type == .quoted_identifier)
            word[1 .. word.len - 1]
        else
            try std.ascii.allocLowerString(arena, word);
        try functions.put(arena, name, {});
        for (schemas) |schema| {
            const full = try std.mem.concat(arena, u8, &.{ schema.name, ".", name });
            try functions.put(arena, full, {});
        }
    }
}

// ── In a DEFAULT ──

/// The texts in an expression that name a sequence.
const Places = struct {
    tokenizer: Tokenizer,

    /// The next text that is the first argument of a function of sequences.
    fn next(self: *Places) ?Token {
        while (true) {
            const token = self.tokenizer.next();
            if (token.type == .eof or token.type == .invalid) return null;
            const word = token.lexeme(self.tokenizer.source);
            if (!takesName(word)) continue;
            const before = self.tokenizer;
            if (self.tokenizer.next().type == .left_paren) {
                const text = self.tokenizer.next();
                if (text.type == .string_literal) return text;
            }
            self.tokenizer = before;
        }
    }

    fn isName(self: *const Places, token: Token, sequence: []const u8) bool {
        var buffer: [512]u8 = undefined;
        var room: std.heap.FixedBufferAllocator = .init(&buffer);
        // A name that is too long for the room is none.
        const name = self.nameAt(room.allocator(), token) catch return false;
        return std.mem.eql(u8, name orelse return false, sequence);
    }

    /// The name in the catalog of what a text names. Null if the text is no name.
    fn nameAt(self: *const Places, arena: Allocator, token: Token) !?[]const u8 {
        const literal = token.lexeme(self.tokenizer.source);
        const text = try tokenizer_mod.unquoteString(arena, literal);
        const name = try parseName(arena, text) orelse return null;
        const schema = name.schema orelse schema_mod.public;
        if (std.mem.findScalar(u8, schema, '.') != null) return null;
        return try schema_mod.join(arena, schema, name.own);
    }
};

/// Whether the expression takes numbers from the sequence.
pub fn names(sql: []const u8, sequence: []const u8) bool {
    if (sql.len == 0) return false;
    var places: Places = .{ .tokenizer = .init(sql) };
    while (places.next()) |token| if (places.isName(token, sequence)) return true;
    return false;
}

/// The expression with another name for the sequence.
pub fn renamed(
    arena: Allocator,
    sql: []const u8,
    old_name: []const u8,
    new_name: []const u8,
) Allocator.Error![]const u8 {
    var text: std.ArrayList(u8) = .empty;
    var places: Places = .{ .tokenizer = .init(sql) };
    var end: usize = 0;
    while (places.next()) |token| {
        if (!places.isName(token, old_name)) continue;
        const name = try quoted(arena, new_name);
        const literal = try std.mem.replaceOwned(u8, arena, name, "'", "''");
        try text.print(arena, "{s}'{s}'", .{ sql[end..token.start], literal });
        end = token.start + token.len;
    }
    try text.appendSlice(arena, sql[end..]);
    return text.items;
}

/// The expression as PostgreSQL shows it, with `::regclass` behind the names. `context` writes a
/// name of the catalog.
pub fn shown(arena: Allocator, sql: []const u8, context: anytype) ![]const u8 {
    var text: std.Io.Writer.Allocating = .init(arena);
    var places: Places = .{ .tokenizer = .init(sql) };
    var end: usize = 0;
    while (places.next()) |token| {
        const full = try places.nameAt(arena, token) orelse continue;
        var name: std.Io.Writer.Allocating = .init(arena);
        context.writeName(&name.writer, full) catch return error.OutOfMemory;
        const literal = try std.mem.replaceOwned(u8, arena, name.written(), "'", "''");
        text.writer.print("{s}'{s}'", .{ sql[end..token.start], literal }) catch
            return error.OutOfMemory;
        end = token.start + token.len;
        var ahead = places.tokenizer;
        if (ahead.next().type == .type_cast) continue;
        text.writer.writeAll("::regclass") catch return error.OutOfMemory;
    }
    if (end == 0) return sql;
    text.writer.writeAll(sql[end..]) catch return error.OutOfMemory;
    return text.written();
}

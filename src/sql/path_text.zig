//! A text of the catalog for somebody with another `search_path`. In the catalog, a name without a
//! schema is one of `public`. pg_dump reads the texts with an empty path, and loads them with one,
//! so they have to say `public.users` then.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

const ast = @import("ast.zig");
const extension = @import("extension.zig");
const stored_text = @import("stored_text.zig");
const Change = stored_text.Change;
const system_catalog = @import("system_catalog.zig");
const Snapshot = system_catalog.Snapshot;
const system_operators = @import("system_operators.zig");
const system_text = @import("system_text.zig");
const Token = @import("tokenizer.zig").Token;
const Tokenizer = @import("tokenizer.zig").Tokenizer;

pub const Kind = enum { expression, query };

/// `sql` with a schema before each name that a statement of the session would not find without.
pub const Shown = struct {
    snapshot: *const Snapshot,
    sql: []const u8,
    kind: Kind = .expression,

    pub fn format(self: Shown, out: *Writer) Writer.Error!void {
        const db = self.snapshot.db;
        if (db.catalog.path.isPlain()) return out.writeAll(withoutLastComment(self.sql));
        var arena: std.heap.ArenaAllocator = .init(db.allocator);
        defer arena.deinit();
        const text = of(self.snapshot, arena.allocator(), self.sql, self.kind) catch
            return error.WriteFailed;
        return out.writeAll(text);
    }
};

/// What comes behind the text would be in the comment too.
fn withoutLastComment(sql: []const u8) []const u8 {
    if (std.mem.find(u8, sql, "--") == null) return sql;
    var tokens: Tokenizer = .init(sql);
    var end: usize = 0;
    while (true) {
        const token = tokens.next();
        if (token.type == .eof) return sql[0..end];
        end = token.start + token.len;
    }
}

pub fn of(
    snapshot: *const Snapshot,
    arena: Allocator,
    stored: []const u8,
    kind: Kind,
) Allocator.Error![]const u8 {
    const sql = withoutLastComment(stored);
    const own_catalog = &snapshot.db.catalog;
    if (own_catalog.path.isPlain() or sql.len == 0) return sql;
    var tree: ast.AstArena = .init(arena);
    defer tree.deinit();
    const parsed = try stored_text.parse(own_catalog, &tree, &.{
        .sql = sql,
        .is_expression = kind == .expression,
        .owner = .{ .view = "" }, // Nobody asks for it.
    }) orelse return sql;
    var changes: Changes = .{ .snapshot = snapshot, .arena = arena, .sql = sql };
    for (parsed.parts.types.items) |*part| {
        if (extension.ofType(part.text)) |known| {
            try changes.addExtended(.type, part.token, known);
        } else if (snapshot.type_numbers.get(part.text)) |number| {
            if (snapshot.types.getPtr(number)) |found| try changes.add(.type, part.token, found);
        } else if (snapshot.findRelation(part.text)) |found| {
            try changes.add(.relation, part.token, found); // `NULL::users`
        }
    }
    for (parsed.parts.calls.items) |*part| {
        if (extension.ofFunction(part.text)) |known| {
            try changes.addExtended(.function, part.token, known);
        }
        for (snapshot.functions.values()) |*found| {
            if (!std.mem.eql(u8, found.info.name, part.text)) continue;
            try changes.add(.function, part.token, found);
            break;
        }
    }
    for (parsed.parts.tables.items) |*part| {
        const found = snapshot.findRelation(part.name) orelse continue;
        if (parsed.readsTable(part)) try changes.add(.relation, part.token, found);
    }
    if (changes.all.items.len == 0) return sql;
    return stored_text.changed(arena, sql, changes.all.items);
}

const Changes = struct {
    snapshot: *const Snapshot,
    arena: Allocator,
    sql: []const u8,
    all: std.ArrayList(Change) = .empty,

    fn add(
        self: *Changes,
        kind: Snapshot.Kind,
        token: Token,
        found: anytype,
    ) Allocator.Error!void {
        const snapshot = self.snapshot;
        if (snapshot.isVisible(kind, found.schema, found.own)) return;
        if (hasSchema(token.lexeme(self.sql))) return;
        var text: Writer.Allocating = .init(self.arena);
        system_text.writePlaced(&text.writer, snapshot, kind, found) catch
            return error.OutOfMemory;
        try self.all.append(self.arena, .{ .token = token, .text = text.written() });
    }

    /// For what an extension has with the name that the token has.
    fn addExtended(
        self: *Changes,
        kind: Snapshot.Kind,
        token: Token,
        known: *const extension.Extension,
    ) Allocator.Error!void {
        const own_catalog = &self.snapshot.db.catalog;
        const found = extension.schemaNamed(own_catalog, self.arena, known.name) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else {};
        const number = self.snapshot.findSchema(found orelse return) orelse return;
        const own = try std.ascii.allocLowerString(self.arena, token.lexeme(self.sql));
        const placed = .{ .schema = number, .own = own };
        try self.add(kind, token, &placed);
    }
};

/// The name of an operator class for the session. Some are of an extension.
pub fn writeClass(out: *Writer, snapshot: *const Snapshot, name: []const u8) Writer.Error!void {
    const own = for (&system_operators.classes) |*class| {
        if (std.mem.eql(u8, class.name, name)) break class.extension orelse
            return system_text.writeName(out, name);
    } else return system_text.writeName(out, name);
    const db = snapshot.db;
    const found = extension.schemaNamed(&db.catalog, db.allocator, own) catch
        return error.WriteFailed;
    const schema = found orelse return system_text.writeName(out, name);
    defer db.allocator.free(schema);
    const number = snapshot.findSchema(schema) orelse return system_text.writeName(out, name);
    const placed = .{ .schema = number, .own = name };
    try system_text.writePlaced(out, snapshot, .type, &placed);
}

fn hasSchema(written: []const u8) bool {
    var tokens: Tokenizer = .init(written);
    _ = tokens.next();
    return tokens.next().type == .dot;
}

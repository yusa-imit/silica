//! The query of a view with the names of its columns.
//!
//! `CREATE VIEW v (a, b) AS SELECT ...` has the names apart from the query. Who asks for the text
//! of a view gets only the query, so the names have to be in it.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Catalog = @import("catalog.zig").Catalog;
const stored_text = @import("stored_text.zig");
const Change = stored_text.Change;
const tokenizer = @import("tokenizer.zig");
const Token = tokenizer.Token;

/// `sql` itself if its columns have the names already. Otherwise `arena` owns the result.
pub fn named(
    catalog: *Catalog,
    arena: Allocator,
    sql: []const u8,
    names: []const []const u8,
) Allocator.Error![]const u8 {
    if (names.len == 0) return sql;
    var tree: ast.AstArena = .init(arena);
    defer tree.deinit();
    const select = try parse(catalog, &tree, sql) orelse return sql;
    if (hasNames(select, names)) return sql;
    if (canChange(select)) if (try withAliases(arena, sql, select, names)) |text| {
        const again = try parse(catalog, &tree, text);
        if (again) |own| if (hasNames(own, names)) return text;
    };
    return enclosed(arena, sql, names);
}

fn parse(
    catalog: *Catalog,
    tree: *ast.AstArena,
    sql: []const u8,
) Allocator.Error!?*const ast.SelectStmt {
    const parsed = try stored_text.parse(catalog, tree, &.{
        .sql = sql,
        .is_expression = false,
        .owner = .{ .view = "" }, // Nobody asks for it.
    }) orelse return null;
    const stmts = parsed.root.stmts;
    return if (stmts.len == 1 and stmts[0] == .select) &stmts[0].select else null;
}

/// Names can be fewer than the columns of the query.
fn hasNames(select: *const ast.SelectStmt, names: []const []const u8) bool {
    for (select.columns, 0..) |*column, i| {
        if (i == names.len) return true;
        // Nobody knows here what a star of an old view stands for.
        if (column.* != .expr or ast.isRowStar(column.*)) return true;
        const own = column.expr.alias orelse ast.outputName(column.expr.value);
        if (!std.mem.eql(u8, own, names[i])) return false;
    }
    return true;
}

/// Whether nothing in the query can mean one of its columns by the name.
fn canChange(select: *const ast.SelectStmt) bool {
    return select.order_by.len == 0 and select.group_by.len == 0 and
        select.group_by_spec == null and select.distinct_on.len == 0;
}

/// The query with the names behind its columns. Null if the text is not as expected.
fn withAliases(
    arena: Allocator,
    sql: []const u8,
    select: *const ast.SelectStmt,
    names: []const []const u8,
) Allocator.Error!?[]const u8 {
    var tokens: tokenizer.Tokenizer = .init(sql);
    var depth: usize = 0;
    // The queries of a WITH are in parentheses.
    while (true) {
        const token = tokens.next();
        switch (token.type) {
            .eof => return null,
            .left_paren => depth += 1,
            .right_paren => depth -|= 1,
            .kw_select => if (depth == 0) break,
            else => {},
        }
    }
    var changes: std.ArrayList(Change) = .empty;
    for (select.columns, 0..) |*column, i| {
        if (i == names.len) break;
        const last = lastOfColumn(&tokens, i + 1 == select.columns.len) orelse return null;
        const alias = column.expr.alias;
        const own = alias orelse ast.outputName(column.expr.value);
        if (std.mem.eql(u8, own, names[i])) continue;
        var text: std.Io.Writer.Allocating = .init(arena);
        if (alias == null) {
            text.writer.print("{s} AS ", .{last.lexeme(sql)}) catch return error.OutOfMemory;
        }
        tokenizer.writeName(&text.writer, names[i]) catch return error.OutOfMemory;
        try changes.append(arena, .{ .token = last, .text = text.written() });
    }
    return try stored_text.changed(arena, sql, changes.items);
}

/// Reads up to the comma behind a column, or behind the last one up to the next clause.
fn lastOfColumn(tokens: *tokenizer.Tokenizer, is_last: bool) ?Token {
    var depth: usize = 0;
    var last: ?Token = null;
    while (true) {
        const token = tokens.next();
        const is_end = depth == 0 and switch (token.type) {
            .comma => true,
            // `a IS DISTINCT FROM b` goes on.
            .kw_from => last == null or last.?.type != .kw_distinct,
            .kw_where, .kw_having, .kw_union, .kw_intersect, .kw_except => true,
            .kw_limit, .kw_offset, .kw_for, .kw_window, .semicolon => true,
            else => false,
        };
        if (is_end) return if (is_last == (token.type != .comma)) last else null;
        switch (token.type) {
            .eof => return if (is_last) last else null,
            .left_paren, .left_bracket => depth += 1,
            .right_paren, .right_bracket => depth -|= 1,
            else => {},
        }
        last = token;
    }
}

/// `SELECT a, b FROM (query) AS q(a, b)`
fn enclosed(
    arena: Allocator,
    sql: []const u8,
    names: []const []const u8,
) Allocator.Error![]const u8 {
    var list: std.Io.Writer.Allocating = .init(arena);
    for (names, 0..) |name, i| {
        if (i > 0) list.writer.writeAll(", ") catch return error.OutOfMemory;
        tokenizer.writeName(&list.writer, name) catch return error.OutOfMemory;
    }
    // The query can end with a comment.
    const end = if (std.mem.find(u8, sql, "--") != null) "\n" else "";
    const text = "SELECT {s} FROM ({s}{s}) AS q({s})";
    return std.fmt.allocPrint(arena, text, .{ list.written(), sql, end, list.written() });
}

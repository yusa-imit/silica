//! The text of a view, which goes on naming what it has found when it was made.
//!
//! PostgreSQL keeps the query of a view as a tree with the numbers of its tables and columns. The
//! catalog has the text instead. So the text gets the columns that a star stood for, and each name
//! its table where another table of the query could get a column with the same name. If a table or
//! a column is renamed, the texts that name it change too.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Catalog = @import("catalog.zig").Catalog;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const Parser = @import("parser.zig").Parser;
const relation = @import("relation.zig");
const schema = @import("schema.zig");
const stored_text = @import("stored_text.zig");
const tokenizer = @import("tokenizer.zig");
const Token = tokenizer.Token;
const typing = @import("typing.zig");

/// The query of a view as the catalog has it. A view of an earlier version has its whole statement
/// there, from CREATE on.
pub fn queryOf(sql: []const u8, options: ast.ViewOptions) []const u8 {
    var tokens: tokenizer.Tokenizer = .init(sql);
    if (tokens.next().type != .kw_create) return sql;
    var depth: u32 = 0;
    const start = while (true) {
        const token = tokens.next();
        switch (token.type) {
            .eof => return sql,
            .left_paren => depth += 1,
            .right_paren => depth -|= 1,
            .kw_as => if (depth == 0) break token.start + token.len,
            else => {},
        }
    };
    // A comment behind the query is not a part of it, and neither is `WITH CHECK OPTION`.
    var end = start;
    while (true) {
        const token = tokens.next();
        if (token.type == .eof or token.type == .semicolon) break;
        if (token.type == .kw_with and options.check != .none) {
            var ahead = tokens;
            const next = ahead.next().lexeme(sql);
            const is_option = for ([_][]const u8{ "local", "cascaded", "check" }) |word| {
                if (std.ascii.eqlIgnoreCase(next, word)) break true;
            } else false;
            if (is_option) break;
        }
        end = token.start + token.len;
    }
    return std.mem.trimStart(u8, sql[start..end], " \t\r\n");
}

/// A table or a column that gets another name.
pub const Change = struct {
    /// Empty if nothing does.
    table: []const u8 = "",
    /// Null if it is the table itself.
    column: ?[]const u8 = null,
    new_name: []const u8 = "",

    /// Whether `new` is what `old` was before.
    fn isSame(self: *const Change, old: ?typing.Origin, new: ?typing.Origin) bool {
        const before = old orelse return new == null;
        const after = new orelse return false;
        var wanted: typing.Origin = .{ .table = before.table, .column = before.column };
        if (std.mem.eql(u8, before.table, self.table)) if (self.column) |column| {
            if (std.ascii.eqlIgnoreCase(before.column, column)) wanted.column = self.new_name;
        } else {
            wanted.table = self.new_name;
        };
        return isOrigin(after, wanted.table, wanted.column);
    }
};

/// What a query names, and the columns that it gives.
pub const Reading = struct {
    sql: []const u8,
    parsed: stored_text.Parsed,
    uses: *const typing.Uses,
    columns: []const typing.Column,

    /// Null if the query is broken, so that nobody can read the view.
    pub fn of(db: *Database, arena: *ast.AstArena, sql: []const u8) EngineError!?Reading {
        const gpa = arena.allocator();
        const parsed = try stored_text.parse(&db.catalog, arena, &.{
            .sql = sql,
            .is_expression = false,
            .owner = .{ .view = "" }, // Nobody asks for it.
        }) orelse return null;
        const stmts = parsed.root.stmts;
        if (stmts.len != 1 or stmts[0] != .select) return null;
        db.checkStatement(stmts[0]) catch |err|
            return if (err == error.OutOfMemory) EngineError.OutOfMemory else null;
        const uses = try gpa.create(typing.Uses);
        uses.* = .{};
        const columns = typing.usesOf(arena, db.typeSource(), stmts[0], uses) catch |err|
            return if (err == error.OutOfMemory) EngineError.OutOfMemory else null;
        return .{ .sql = sql, .parsed = parsed, .uses = uses, .columns = columns };
    }

    /// Whether this is the query `old` in other words, which can be those of after a change.
    pub fn isLike(self: *const Reading, old: *const Reading, change: *const Change) bool {
        if (self.columns.len != old.columns.len) return false;
        for (self.columns, old.columns) |*own, *that| {
            if (!std.mem.eql(u8, own.name, that.name)) return false;
            if (own.type.column_type != that.type.column_type) return false;
        }
        // The names that have come in the place of a star are between the others.
        var count: usize = 0;
        for (self.uses.names.items) |use| {
            if (count == old.uses.names.items.len) break;
            if (change.isSame(old.uses.names.items[count].origin, use.origin)) count += 1;
        }
        return count == old.uses.names.items.len;
    }

    /// Whether the query names the table or the view.
    pub fn names(self: *const Reading, table: []const u8) bool {
        return for (self.uses.tables.items) |name| {
            if (std.mem.eql(u8, name, table)) break true;
        } else false;
    }

    /// Whether the query names the column, or has it from a star. Also if nobody knows what a name
    /// means that is the same.
    pub fn reads(self: *const Reading, table: []const u8, column: []const u8) bool {
        if (self.hasUnclear(column)) return true;
        for (self.uses.names.items) |use| if (isOrigin(use.origin, table, column)) return true;
        for (self.uses.shared.items) |origin| if (isOrigin(origin, table, column)) return true;
        for (self.uses.stars.items) |star| for (star.columns) |*own| {
            if (isOrigin(own.origin, table, column)) return true;
        };
        return false;
    }

    /// Whether the query gives the column a name by its place, as in `FROM t AS q (a, b)`.
    fn counts(self: *const Reading, table: []const u8, column: []const u8) bool {
        for (self.uses.counted.items) |origin| if (isOrigin(origin, table, column)) return true;
        return false;
    }

    /// Whether the text has the name of a column where `typing` does not look.
    fn hasUnclear(self: *const Reading, column: []const u8) bool {
        for (self.parsed.parts.columns.items) |*part| {
            if (!std.ascii.eqlIgnoreCase(part.text, column)) continue;
            const is_known = for (self.uses.names.items) |use| {
                if (use.name.column_ref.name.ptr == part.text.ptr) break true;
            } else false;
            if (!is_known) return true;
        }
        return false;
    }
};

fn isOrigin(origin: ?typing.Origin, table: []const u8, column: []const u8) bool {
    const own = origin orelse return false;
    return std.mem.eql(u8, own.table, table) and std.ascii.eqlIgnoreCase(own.column, column);
}

/// The text with what replaces some of its tokens or comes behind them.
pub const Edits = struct {
    gpa: Allocator,
    sql: []const u8,
    /// Nothing before it changes.
    start: usize = 0,
    /// By the starts of the tokens.
    all: std.AutoArrayHashMapUnmanaged(usize, Edit) = .empty,

    const Edit = struct { token: Token, text: []const u8, suffix: []const u8 = "" };

    pub fn at(self: *Edits, token: Token) Allocator.Error!*Edit {
        const entry = try self.all.getOrPut(self.gpa, token.start);
        if (!entry.found_existing) {
            entry.value_ptr.* = .{ .token = token, .text = token.lexeme(self.sql) };
        }
        return entry.value_ptr;
    }

    pub fn done(self: *Edits) Allocator.Error![]const u8 {
        if (self.all.count() == 0) return self.sql;
        const changes = try self.gpa.alloc(stored_text.Change, self.all.count());
        for (changes, self.all.values()) |*change, *edit| change.* = .{
            .token = edit.token,
            .text = try std.mem.concat(self.gpa, u8, &.{ edit.text, edit.suffix }),
        };
        return stored_text.changed(self.gpa, self.sql, changes);
    }
};

pub fn written(gpa: Allocator, name: []const u8) Allocator.Error![]const u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    tokenizer.writeName(&out.writer, name) catch return error.OutOfMemory;
    return out.toOwnedSlice();
}

/// The name of a table for a text that the catalog keeps.
pub fn writtenFull(gpa: Allocator, full: []const u8) Allocator.Error![]const u8 {
    const name = schema.split(full);
    if (name.isIn(schema.public)) return written(gpa, name.own);
    return std.fmt.allocPrint(gpa, "{f}", .{name});
}

/// The query of a view with the columns of its stars, and with a table before each name that could
/// mean something else later.
pub fn settled(db: *Database, arena: *ast.AstArena, sql: []const u8) EngineError![]const u8 {
    const reading = try Reading.of(db, arena, sql) orelse return sql;
    const gpa = arena.allocator();
    var edits: Edits = .{ .gpa = gpa, .sql = sql };
    for (reading.uses.stars.items) |*star| {
        const part = for (reading.parsed.parts.stars.items) |*part| {
            const is_it = part.items.ptr == star.items.ptr and part.place == star.place;
            if (is_it) break part;
        } else continue;
        const text = try expanded(gpa, star, part) orelse continue;
        (try edits.at(part.token)).text = text;
    }
    for (reading.uses.naturals.items) |*natural| {
        const part = for (reading.parsed.parts.naturals.items) |*part| {
            if (part.table == natural.table) break part;
        } else continue;
        (try edits.at(part.word)).text = "";
        (try edits.at(part.end)).suffix = try usingText(gpa, natural.columns);
    }
    for (reading.uses.names.items) |use| {
        const prefix = use.prefix orelse continue;
        const part = partOf(&reading, use.name) orelse continue;
        const edit = try edits.at(part.token);
        const name = part.token.lexeme(sql);
        const table = try written(gpa, prefix);
        edit.text = try std.fmt.allocPrint(gpa, "{s}.{s}", .{ table, name });
    }
    if (reading.uses.row_calls.items.len > 0) try writeRowCalls(&reading, &edits);
    const text = try edits.done();
    if (text.ptr == sql.ptr) return sql;
    // To name the same things in other words must change nothing.
    const again = try Reading.of(db, arena, text) orelse return sql;
    return if (again.isLike(&reading, &.{})) text else sql;
}

/// `u.full_name` becomes `full_name(u.*)` and `(home).label` becomes `label(home)`, so that nothing
/// changes once the table or the type gets a column with the name, and so that the view needs the
/// function.
fn writeRowCalls(reading: *const Reading, edits: *Edits) Allocator.Error!void {
    var tokens: std.ArrayList(Token) = .empty;
    var text: tokenizer.Tokenizer = .init(reading.sql);
    while (true) {
        const token = text.next();
        if (token.type == .eof) break;
        try tokens.append(edits.gpa, token);
    }
    for (reading.uses.row_calls.items) |name| {
        const place = for (reading.parsed.parts.columns.items) |*part| {
            if (part.text.ptr != name.ptr) continue;
            const is_it = struct {
                fn compare(start: usize, token: Token) std.math.Order {
                    return std.math.order(start, token.start);
                }
            }.compare;
            const start: usize = part.token.start;
            break std.sort.binarySearch(Token, tokens.items, start, is_it) orelse continue;
        } else continue;
        try writeRowCall(edits, tokens.items[0 .. place + 1]);
    }
}

/// The last of the tokens is the name of the function.
fn writeRowCall(edits: *Edits, tokens: []const Token) Allocator.Error!void {
    if (tokens.len < 3 or tokens[tokens.len - 2].type != .dot) return;
    const name = tokens[tokens.len - 1];
    const row = tokens.len - 3;
    const first, const behind = if (tokens[row].type == .right_paren)
        .{ opening(tokens[0 .. row + 1]) orelse return, "" }
    else if (row > 0 and tokens[row - 1].type == .dot)
        return // A table with its schema before it.
    else
        .{ row, ".*)" };
    const start = try edits.at(tokens[first]);
    const before = if (behind.len > 0) "(" else "";
    const parts = [_][]const u8{ name.lexeme(edits.sql), before, start.text };
    start.text = try std.mem.concat(edits.gpa, u8, &parts);
    (try edits.at(tokens[tokens.len - 2])).text = "";
    (try edits.at(name)).text = behind;
}

/// The place of the parenthesis that the last one closes.
fn opening(tokens: []const Token) ?usize {
    var depth: usize = 0;
    var i = tokens.len;
    while (i > 0) {
        i -= 1;
        if (tokens[i].type == .right_paren) depth += 1;
        if (tokens[i].type == .left_paren) depth -= 1;
        if (depth == 0) return i;
    }
    return null;
}

/// What NATURAL JOIN does by itself.
fn usingText(gpa: Allocator, columns: []const typing.Column) Allocator.Error![]const u8 {
    if (columns.len == 0) return " ON true";
    var text: std.ArrayList(u8) = .empty;
    for (columns, 0..) |*column, i| {
        try text.appendSlice(gpa, if (i == 0) " USING (" else ", ");
        try text.appendSlice(gpa, try written(gpa, column.name));
    }
    try text.append(gpa, ')');
    return text.items;
}

/// Null if the columns have no names that a query can say.
fn expanded(
    gpa: Allocator,
    star: *const typing.Uses.Star,
    part: *const Parser.StarPart,
) Allocator.Error!?[]const u8 {
    if (star.columns.len == 0) return null;
    if (star.row) |row| return try expandedRow(gpa, star, part, row);
    var text: std.ArrayList(u8) = .empty;
    if (part.is_table) try text.appendSlice(gpa, "SELECT ");
    // Of `t.*`, the text has the table and the point already.
    const has_table = star.items[star.place] == .table_all_columns;
    for (star.columns, 0..) |*column, i| {
        for (star.columns[0..i]) |*before| {
            const is_same = std.ascii.eqlIgnoreCase(before.name, column.name) and
                std.mem.eql(u8, before.table, column.table);
            if (is_same) return null;
        }
        if (i > 0) try text.appendSlice(gpa, ", ");
        const is_clear = for (star.columns, 0..) |*other, j| {
            if (i != j and std.ascii.eqlIgnoreCase(other.name, column.name)) break false;
        } else true;
        if (column.sides) |sides| if (!is_clear and !has_table) {
            try writeSides(gpa, &text, sides);
            const name = try written(gpa, column.name);
            if (sides.join == .full) try text.print(gpa, " AS {s}", .{name});
            continue;
        };
        const is_named = typing.isTableName(column.table);
        if (is_named and (has_table or star.needs_prefix) and (i > 0 or !has_table)) {
            try text.appendSlice(gpa, try written(gpa, column.table));
            try text.append(gpa, '.');
        }
        try text.appendSlice(gpa, try written(gpa, column.name));
    }
    if (part.is_table) try text.appendSlice(gpa, " FROM");
    return text.items;
}

/// `(p.home).*`, whose text has all before the star already.
fn expandedRow(
    gpa: Allocator,
    star: *const typing.Uses.Star,
    part: *const Parser.StarPart,
    row: *const ast.Expr,
) Allocator.Error![]const u8 {
    var text: std.ArrayList(u8) = .empty;
    for (star.columns, 0..) |*column, i| {
        if (i > 0) try text.print(gpa, ", {s}", .{part.before});
        try text.appendSlice(gpa, try written(gpa, column.name));
    }
    _ = row;
    return text.items;
}

/// A column that two tables share, for a query where its name alone means others too.
fn writeSides(
    gpa: Allocator,
    text: *std.ArrayList(u8),
    sides: *const typing.Column.Sides,
) Allocator.Error!void {
    const both = [_]*const typing.Column{ &sides.left, &sides.right };
    const wanted = switch (sides.join) {
        .inner, .left, .cross => both[0..1],
        .right => both[1..],
        .full => &both,
    };
    if (wanted.len > 1) try text.appendSlice(gpa, "coalesce(");
    for (wanted, 0..) |column, i| {
        if (i > 0) try text.appendSlice(gpa, ", ");
        if (column.sides) |inner| {
            try writeSides(gpa, text, inner);
            continue;
        }
        const table = try written(gpa, column.table);
        try text.print(gpa, "{s}.{s}", .{ table, try written(gpa, column.name) });
    }
    if (wanted.len > 1) try text.append(gpa, ')');
}

fn partOf(reading: *const Reading, name: *const ast.Expr) ?*const Parser.Part {
    const text = name.column_ref.name;
    return for (reading.parsed.parts.columns.items) |*part| {
        if (part.text.ptr == text.ptr and part.text.len == text.len) break part;
    } else null;
}

/// The texts of the views that name something, for a statement that gives it another name.
pub const Renaming = struct {
    db: *Database,
    arena: *ast.AstArena,
    change: Change,
    texts: std.ArrayList(New) = .empty,

    /// The first of the texts that means the same as before becomes the new one.
    const New = struct { view: relation.View, reading: Reading, sqls: []const []const u8 };

    /// Before the statement does it. `columns` are the names of all columns of the table.
    pub fn ofColumn(
        db: *Database,
        arena: *ast.AstArena,
        table: []const u8,
        old_name: []const u8,
        new_name: []const u8,
        columns: []const []const u8,
    ) EngineError!Renaming {
        const gpa = arena.allocator();
        const change: Change = .{ .table = table, .column = old_name, .new_name = new_name };
        var self: Renaming = .{ .db = db, .arena = arena, .change = change };
        for (try relation.viewsInOrder(db, arena)) |view| {
            if (!view.reads(table)) continue;
            const reading = try readingOf(db, arena, &view) orelse continue;
            if (!reading.reads(table, old_name)) continue;
            const place = for (columns, 0..) |column, i| {
                if (std.mem.eql(u8, column, old_name)) break i;
            } else unreachable; // SAFETY: the statement has found the column.
            var sqls: std.ArrayList([]const u8) = .empty;
            if (!needsNames(&reading, table, old_name)) {
                var edits: Edits = .{ .gpa = gpa, .sql = reading.sql };
                try renameIn(&reading, &edits, .{ .table = table, .column = old_name }, new_name);
                try sqls.append(gpa, try edits.done());
            }
            // The new name can already mean something else there.
            var edits: Edits = .{ .gpa = gpa, .sql = reading.sql };
            try keepNames(&reading, &edits, table, columns[0 .. place + 1]);
            try sqls.append(gpa, try edits.done());
            try self.texts.append(gpa, .{ .view = view, .reading = reading, .sqls = sqls.items });
        }
        return self;
    }

    pub fn renameIn(
        reading: *const Reading,
        edits: *Edits,
        column: typing.Origin,
        new_name: []const u8,
    ) EngineError!void {
        for (reading.uses.names.items) |use| {
            if (!isOrigin(use.origin, column.table, column.column)) continue;
            if (use.origin.?.has_other_name) continue;
            const old = use.name.column_ref.name;
            const part = partOf(reading, use.name) orelse continue;
            (try edits.at(part.token)).text = try written(edits.gpa, new_name);
            // An output that had its name from the column keeps it.
            for (reading.parsed.parts.outputs.items) |*output| {
                if (ast.outputName(output.value).ptr != old.ptr) continue;
                const suffix = .{try written(edits.gpa, old)};
                (try edits.at(output.token)).suffix =
                    try std.fmt.allocPrint(edits.gpa, " AS {s}", suffix);
            }
        }
    }

    /// Whether the name of the column does something that no token of the query shows, as in USING.
    pub fn needsNames(reading: *const Reading, table: []const u8, column: []const u8) bool {
        for (reading.uses.shared.items) |origin| if (isOrigin(origin, table, column)) return true;
        return reading.hasUnclear(column);
    }

    /// Gives the first columns the names that the query knows, as in `FROM t AS t (id, name)`.
    fn keepNames(
        reading: *const Reading,
        edits: *Edits,
        table: []const u8,
        columns: []const []const u8,
    ) EngineError!void {
        const gpa = edits.gpa;
        for (reading.parsed.parts.tables.items) |*part| {
            if (!std.mem.eql(u8, part.name, table) or part.named_count >= columns.len) continue;
            var text: std.ArrayList(u8) = .empty;
            if (!part.hasAlias()) {
                try text.print(gpa, " AS {s}", .{try written(gpa, schema.ownName(table))});
            }
            if (part.named_count == 0) try text.appendSlice(gpa, " (");
            for (columns[part.named_count..], part.named_count..) |column, i| {
                if (i > 0) try text.appendSlice(gpa, ", ");
                try text.appendSlice(gpa, try written(gpa, column));
            }
            try text.append(gpa, ')');
            const edit = try edits.at(part.last);
            if (part.named_count > 0) edit.text = ""; // It is the parenthesis at the end.
            edit.suffix = text.items;
        }
    }

    pub fn ofTable(
        db: *Database,
        arena: *ast.AstArena,
        old_name: []const u8,
        new_name: []const u8,
    ) EngineError!Renaming {
        const gpa = arena.allocator();
        const change: Change = .{ .table = old_name, .new_name = new_name };
        var self: Renaming = .{ .db = db, .arena = arena, .change = change };
        for (try relation.viewsInOrder(db, arena)) |view| {
            if (!view.reads(old_name) and !view.namesRowsOf(old_name)) continue;
            const reading = try readingOf(db, arena, &view) orelse continue;
            var edits: Edits = .{ .gpa = gpa, .sql = reading.sql };
            try renameTables(&reading, &edits, &change);
            const sqls = try gpa.dupe([]const u8, &.{try edits.done()});
            try self.texts.append(gpa, .{ .view = view, .reading = reading, .sqls = sqls });
        }
        return self;
    }

    /// Gives the table its new name where the text reads it or has the type of its rows. The old
    /// name stays as an alias, because other parts of the query can have it.
    pub fn renameTables(
        reading: *const Reading,
        edits: *Edits,
        change: *const Change,
    ) Allocator.Error!void {
        const gpa = edits.gpa;
        const own_name = schema.ownName(change.table);
        const has_other_name = !std.mem.eql(u8, own_name, schema.ownName(change.new_name));
        for (reading.parsed.parts.types.items) |*part| {
            if (!std.mem.eql(u8, part.text, change.table)) continue;
            const edit = try edits.at(part.token);
            edit.text = try writtenFull(gpa, change.new_name);
        }
        for (reading.parsed.parts.tables.items) |*part| {
            if (part.token.start < edits.start) continue;
            const is_it = for (reading.uses.tables.items) |name| {
                if (part.name.ptr == name.ptr) break std.mem.eql(u8, name, change.table);
            } else false;
            if (!is_it) continue;
            const edit = try edits.at(part.token);
            edit.text = try writtenFull(gpa, change.new_name);
            if (part.hasAlias() or !has_other_name) continue;
            const alias = try written(gpa, own_name);
            edit.suffix = try std.mem.concat(gpa, u8, &.{ " AS ", alias });
        }
    }

    /// Once the statement has done it.
    pub fn finish(self: *const Renaming) EngineError!void {
        const db = self.db;
        for (self.texts.items) |*new| {
            const sql = for (new.sqls) |sql| {
                const again = try Reading.of(db, self.arena, sql) orelse continue;
                if (again.isLike(&new.reading, &self.change)) break sql;
            } else {
                const text = "cannot rename \"{s}\" because view \"{s}\" cannot follow it";
                const name = self.change.column orelse schema.ownName(self.change.table);
                const view = schema.ownName(new.view.name);
                return db.refuse("0A000", "", text, .{ name, view });
            };
            try store(db, self.arena, &new.view, sql);
        }
    }
};

fn store(
    db: *Database,
    arena: *ast.AstArena,
    view: *const relation.View,
    sql: []const u8,
) EngineError!void {
    const owner: stored_text.Owner = if (view.kind == .view)
        .{ .view = view.name }
    else
        .{ .materialized_view = view.name };
    stored_text.replace(&db.catalog, arena.allocator(), owner, sql) catch |err|
        return Database.catalogError(err);
}

/// Reads the text of a view with its stars written out. Null if the view is broken.
fn readingOf(
    db: *Database,
    arena: *ast.AstArena,
    view: *const relation.View,
) EngineError!?Reading {
    const sql = try textOf(&db.catalog, arena.allocator(), view);
    return Reading.of(db, arena, try settled(db, arena, sql));
}

/// The query as the catalog has it.
pub fn textOf(
    catalog: *Catalog,
    gpa: Allocator,
    view: *const relation.View,
) EngineError![]const u8 {
    if (view.kind == .view) {
        const info = catalog.getView(view.name) catch |err| return Database.catalogError(err);
        defer info.deinit();
        return gpa.dupe(u8, queryOf(info.sql, info.options));
    }
    const text = catalog.getEntry(gpa, .materialized_view, view.name) catch |err|
        return Database.catalogError(err);
    return text orelse EngineError.StorageError;
}

/// Writes out the stars in the views of an earlier version that read a table, before it gets
/// another column.
pub fn settleReaders(db: *Database, arena: *ast.AstArena, table: []const u8) EngineError!void {
    for (try relation.viewsOf(db, arena)) |*view| {
        if (!view.reads(table)) continue;
        const sql = try textOf(&db.catalog, arena.allocator(), view);
        const text = try settled(db, arena, sql);
        if (text.ptr != sql.ptr) try store(db, arena, view, text);
    }
}

/// The views that read a column of a table, or also those for which it has to be there.
pub fn readersOf(
    db: *Database,
    arena: *ast.AstArena,
    table: []const u8,
    column: []const u8,
    need: enum { its_values, its_place },
) EngineError![]const relation.View {
    var readers: std.ArrayList(relation.View) = .empty;
    for (try relation.viewsOf(db, arena)) |view| {
        if (!view.reads(table)) continue;
        const reading = try readingOf(db, arena, &view) orelse continue;
        const is_needed = reading.reads(table, column) or
            (need == .its_place and reading.counts(table, column));
        if (is_needed) try readers.append(arena.allocator(), view);
    }
    return readers.items;
}

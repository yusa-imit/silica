//! What helps somebody who types statements into the shell: whether a text is complete, which words
//! its end can become, and what of it is not kept.

const std = @import("std");
const Allocator = std.mem.Allocator;
const testing = std.testing;

const sailor = @import("sailor");
const silica = @import("silica");
const Catalog = silica.catalog.Catalog;
const Database = silica.Database;
const StatementIterator = tokenizer.StatementIterator;
const Tokenizer = tokenizer.Tokenizer;
const tokenizer = silica.tokenizer;

/// The one whose names are completed. The editor gives a function only the text, so this is global.
pub var database: ?*Database = null;

/// The lines are rows for COPY, and no statements.
pub var is_data = false;

/// Whether the shell has nothing to wait for behind `text`: it consists of statements that have an
/// end, and of commands that begin with a point, or a backslash for those of psql.
pub fn isComplete(text: []const u8) sailor.repl.Validation {
    var start: usize = 0;
    var place: usize = 0;
    while (place < text.len) {
        const line_start = place;
        const end = std.mem.findScalarPos(u8, text, place, '\n') orelse text.len;
        const line = text[line_start..end];
        place = @min(end + 1, text.len);
        if (start == line_start and isCommand(line)) {
            start = place;
            continue;
        }
        // Only a line with a semicolon can end a statement.
        if (std.mem.findScalar(u8, line, ';') == null) continue;
        var statements: StatementIterator = .init(text[start..end]);
        while (statements.next()) |statement| {
            if (!readsRows(statement)) continue;
            // The next lines are its rows.
            const rest = text[end..];
            const last = std.mem.find(u8, rest, "\n\\.") orelse return .complete;
            place = std.mem.findScalarPos(u8, text, end + last + 1, '\n') orelse return .complete;
            place += 1;
        }
        if (statements.rest().len == 0) start = place;
    }
    var statements: StatementIterator = .init(text[start..]);
    return if (statements.rest().len == 0) .complete else .incomplete;
}

fn isCommand(line: []const u8) bool {
    const own = std.mem.trim(u8, line, " \t\r");
    return own.len > 0 and (own[0] == '.' or own[0] == '\\');
}

fn readsRows(statement: []const u8) bool {
    var tokens: Tokenizer = .init(statement);
    if (tokens.next().type != .kw_copy) return false;
    while (true) {
        const token = tokens.next();
        if (token.type == .eof) return false;
        if (std.ascii.eqlIgnoreCase(token.lexeme(statement), "stdin")) return true;
    }
}

/// Whether the history does not get `text`.
pub fn isForgotten(text: []const u8) bool {
    if (is_data) return true;
    var tokens: Tokenizer = .init(text);
    var is_password = false;
    while (true) {
        const token = tokens.next();
        if (token.type == .eof) return false;
        // `WHERE password = 'x'` has something in between.
        if (is_password and token.type == .string_literal) return true;
        is_password = token.type == .kw_password;
    }
}

/// The words that the end of `text` can become. Nothing if there is no word yet, as all of them at
/// once would help nobody.
pub fn complete(text: []const u8, gpa: Allocator) anyerror![]const []const u8 {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var words: Words = .{ .arena = arena, .begun = "" };
    if (std.mem.startsWith(u8, text, ".")) {
        try words.addForCommand(text);
    } else if (!isInLiteral(text)) {
        try words.addForStatement(text);
    }
    return words.sorted(gpa);
}

/// The commands of the shell.
pub const commands = [_][]const u8{
    ".backup",  ".bail",   ".cd",    ".changes",   ".clear",   ".databases", ".dbinfo",
    ".dump",    ".echo",   ".eqp",   ".exit",      ".headers", ".help",      ".import",
    ".indexes", ".log",    ".mode",  ".nullvalue", ".once",    ".open",      ".output",
    ".print",   ".prompt", ".quit",  ".read",      ".save",    ".schema",    ".separator",
    ".shell",   ".show",   ".stats", ".system",    ".tables",  ".timer",     ".version",
};

const Words = struct {
    arena: Allocator,
    begun: []const u8,
    found: std.StringArrayHashMapUnmanaged(void) = .empty,

    fn addForCommand(self: *Words, text: []const u8) !void {
        const start = std.mem.findScalarLast(u8, text, ' ') orelse {
            self.begun = text;
            for (commands) |command| try self.add(command);
            return;
        };
        self.begun = text[start + 1 ..];
        const db = database orelse return;
        const takes_table = std.mem.startsWith(u8, text, ".schema ") or
            std.mem.startsWith(u8, text, ".indexes ");
        if (takes_table) for (try db.catalog.listTables(self.arena)) |name| try self.add(name);
    }

    fn addForStatement(self: *Words, text: []const u8) !void {
        const start = wordStart(text);
        self.begun = text[start..];
        const before = text[0..start];
        const db = database orelse return self.addSqlWords();
        if (std.mem.endsWith(u8, before, ".")) {
            const owner = before[wordStart(before[0 .. before.len - 1]) .. before.len - 1];
            return self.addParts(db, owner, text);
        }
        if (self.begun.len == 0) return;
        if (self.begun[0] != '"') try self.addSqlWords();
        for (try db.catalog.listEntries(self.arena, .schema)) |entry| try self.addName(entry.name);
        for ([_]Catalog.EntryKind{ .table, .view }) |kind| {
            for (try db.catalog.listEntries(self.arena, kind)) |entry| {
                const name = silica.schema.split(entry.name);
                try self.addName(name.own);
            }
        }
        try self.addColumns(db, text);
    }

    /// What stands behind a name and a point.
    fn addParts(self: *Words, db: *Database, owner: []const u8, text: []const u8) !void {
        const name = std.mem.trim(u8, owner, "\"");
        var is_schema = false;
        for ([_]Catalog.EntryKind{ .table, .view }) |kind| {
            for (try db.catalog.listEntries(self.arena, kind)) |entry| {
                const own = silica.schema.split(entry.name);
                if (!std.ascii.eqlIgnoreCase(own.schema, name)) continue;
                is_schema = true;
                try self.addName(own.own);
            }
        }
        if (is_schema) return;
        for (try db.catalog.listEntries(self.arena, .table)) |entry| {
            if (!std.ascii.eqlIgnoreCase(silica.schema.split(entry.name).own, name)) continue;
            return self.addColumnsOf(db, entry.name);
        }
        // It can be another name that the statement gives a table.
        try self.addColumns(db, text);
    }

    /// The columns of the tables that `text` names, or of all if it names none.
    fn addColumns(self: *Words, db: *Database, text: []const u8) !void {
        const tables = try db.catalog.listEntries(self.arena, .table);
        var is_any_named = false;
        for (tables) |entry| {
            if (!hasWord(text, silica.schema.split(entry.name).own)) continue;
            is_any_named = true;
            try self.addColumnsOf(db, entry.name);
        }
        if (is_any_named) return;
        // To read all of very many tables would make the key slow.
        for (tables[0..@min(tables.len, 500)]) |entry| try self.addColumnsOf(db, entry.name);
    }

    fn addColumnsOf(self: *Words, db: *Database, table: []const u8) !void {
        const info = try db.catalog.getTable(table);
        defer info.deinit(db.catalog.allocator);
        for (info.columns) |column| try self.addName(column.name);
    }

    /// Keywords and functions. The keywords have the letters that the word begins with.
    fn addSqlWords(self: *Words) !void {
        if (self.begun.len == 0) return;
        const is_capital = std.ascii.isUpper(self.begun[0]);
        for (tokenizer.keywords.keys()) |keyword| try self.add(if (is_capital)
            try std.ascii.allocUpperString(self.arena, keyword)
        else
            keyword);
        // They look like functions, and are part of the language.
        for ([_][]const u8{ "coalesce", "greatest", "grouping", "least", "nullif" }) |word|
            try self.add(word);
        var functions = silica.function_list.all();
        while (functions.next()) |function| try self.add(function.name);
    }

    /// The name of an object, in quotes if it needs them. Then it is only for a word with a quote.
    fn addName(self: *Words, name: []const u8) !void {
        var written: std.Io.Writer.Allocating = .init(self.arena);
        if (std.mem.startsWith(u8, self.begun, "\"")) {
            try written.writer.print("\"{s}\"", .{name});
        } else {
            try tokenizer.writeName(&written.writer, name);
        }
        try self.add(written.written());
    }

    fn add(self: *Words, word: []const u8) !void {
        if (!std.ascii.startsWithIgnoreCase(word, self.begun)) return;
        const entry = try self.found.getOrPut(self.arena, word);
        if (!entry.found_existing) entry.key_ptr.* = try self.arena.dupe(u8, word);
    }

    fn sorted(self: *Words, gpa: Allocator) ![]const []const u8 {
        std.mem.sort([]const u8, self.found.keys(), {}, isBefore);
        const words = try gpa.alloc([]const u8, self.found.count());
        errdefer gpa.free(words);
        for (words, self.found.keys(), 0..) |*word, found, count| {
            errdefer for (words[0..count]) |done| gpa.free(done);
            word.* = try gpa.dupe(u8, found);
        }
        return words;
    }

    fn isBefore(_: void, a: []const u8, b: []const u8) bool {
        return std.ascii.lessThanIgnoreCase(a, b);
    }
};

/// Where the name begins that `text` ends with, with its quote.
fn wordStart(text: []const u8) usize {
    var start = text.len;
    while (start > 0 and isOfName(text[start - 1])) start -= 1;
    return if (start > 0 and text[start - 1] == '"') start - 1 else start;
}

fn isOfName(byte: u8) bool {
    return std.ascii.isAlphanumeric(byte) or byte == '_' or byte == '$' or byte >= 0x80;
}

fn hasWord(text: []const u8, word: []const u8) bool {
    var place: usize = 0;
    while (std.ascii.findIgnoreCasePos(text, place, word)) |found| {
        const end = found + word.len;
        const goes_on = (found > 0 and isOfName(text[found - 1])) or
            (end < text.len and isOfName(text[end]));
        if (!goes_on) return true;
        place = found + 1;
    }
    return false;
}

/// Whether a quote before the end of `text` is still open.
fn isInLiteral(text: []const u8) bool {
    return std.mem.countScalar(u8, text, '\'') % 2 == 1;
}

test "a text is complete behind the end of a statement" {
    for ([_][]const u8{
        "",
        "  \n",
        "SELECT 1;",
        "SELECT 1; SELECT 2;",
        "SELECT\n 1;\n",
        "SELECT ';\n';",
        ".tables",
        "SELECT 1;\n.tables\nSELECT 2;",
        "\\d users",
        "-- nothing",
        "COPY t FROM STDIN;",
        "COPY t (a) FROM STDIN WITH (FORMAT csv);\n1;x\n'\n\\.",
        "COPY t FROM STDIN;\n1\n\\.\nSELECT 1;",
        "CREATE FUNCTION f() RETURNS void AS $$ BEGIN\n PERFORM 1;\nEND $$ LANGUAGE plpgsql;",
    }) |text| try testing.expectEqual(.complete, isComplete(text));
    for ([_][]const u8{
        "SELECT 1",
        "SELECT 1; SELECT 2",
        "SELECT ';",
        "SELECT 1\n.5",
        "COPY t FROM STDIN;\n1\n\\.\nSELECT 1",
        "COPY t FROM 'stdin.csv'",
        "CREATE FUNCTION f() RETURNS void AS $$ BEGIN\n PERFORM 1;",
    }) |text| try testing.expectEqual(.incomplete, isComplete(text));
}

test "passwords and rows are not kept" {
    try testing.expect(isForgotten("CREATE ROLE ann LOGIN PASSWORD 'x';"));
    try testing.expect(isForgotten("SELECT 1; alter user ann with encrypted password\n 'x'"));
    try testing.expect(!isForgotten("SELECT password FROM users WHERE password = 'x';"));
    try testing.expect(!isForgotten("SELECT 'password';"));
    is_data = true;
    defer is_data = false;
    try testing.expect(isForgotten("1,2"));
}

fn expectWords(text: []const u8, expected: []const []const u8) !void {
    const words = try complete(text, testing.allocator);
    defer testing.allocator.free(words);
    defer for (words) |word| testing.allocator.free(word);
    try testing.expectEqual(expected.len, words.len);
    for (expected, words) |wanted, word| try testing.expectEqualStrings(wanted, word);
}

test "words are completed" {
    var db: Database = try .open(testing.io, testing.allocator, ":memory:", .{});
    defer db.close();
    for ([_][]const u8{
        "CREATE TABLE customers (id INTEGER, customer_name TEXT, \"Zip Code\" TEXT)",
        "CREATE TABLE orders (id INTEGER, customer_id INTEGER, ordered_at DATE)",
        "CREATE VIEW customer_list AS SELECT * FROM customers",
        "CREATE SCHEMA shop",
        "CREATE TABLE shop.things (id INTEGER, weight REAL)",
    }) |statement| {
        var result = try db.exec(statement);
        result.close(testing.allocator);
    }
    database = &db;
    defer database = null;
    try expectWords("", &.{});
    try expectWords("SELECT ", &.{});
    try expectWords("sele", &.{"select"});
    try expectWords("SELE", &.{"SELECT"});
    try expectWords("SELECT coale", &.{"coalesce"});
    try expectWords("SELECT string_a", &.{"string_agg"});
    const all = [_][]const u8{ "customer_id", "customer_list", "customer_name", "customers" };
    try expectWords("SELECT * FROM cust", &all);
    // Only the columns of the tables that are there.
    const few = [_][]const u8{ "customer_id", "customer_list", "customers" };
    try expectWords("SELECT * FROM orders WHERE cust", &few);
    try expectWords("SELECT * FROM orders o WHERE o.", &.{ "customer_id", "id", "ordered_at" });
    try expectWords("SELECT customers.c", &.{"customer_name"});
    try expectWords("SELECT customers.\"z", &.{"\"Zip Code\""});
    try expectWords("SELECT * FROM shop.", &.{"things"});
    try expectWords("SELECT * FROM shop.things t WHERE t.we", &.{"weight"});
    // What is in a literal is for nobody to know.
    try expectWords("SELECT 'cust", &.{});
    try expectWords("SELECT 'a' AS cust", &all);
    try expectWords(".ta", &.{".tables"});
    try expectWords(".schema ord", &.{"orders"});
    try expectWords(".mode ta", &.{});
}

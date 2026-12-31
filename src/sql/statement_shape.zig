//! What `SELECT * FROM t WHERE id = 1` and `SELECT * FROM t WHERE id = 2` have in common, for
//! `pg_stat_statements`: a number, and a text with `$1` in the place of the constant.
//!
//! PostgreSQL gets them from the parsed statement, and this from its words. The texts are the same.
//! The numbers of two statements also differ if one says `public.t` and the other one `t`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const tokenizer = @import("tokenizer.zig");
const Token = tokenizer.Token;
const Tokenizer = tokenizer.Tokenizer;
const TokenType = tokenizer.TokenType;

/// The number of a statement, which is never 0. Another `path` gives other numbers, since the names
/// can stand for other tables.
pub fn numberOf(statement: []const u8, path: u64) i64 {
    var hash: std.hash.Wyhash = .init(path);
    var walker: Walker = .init(statement);
    while (walker.next()) |piece| {
        hash.update(&.{0});
        const lexeme = statement[piece.start..piece.end];
        switch (piece.kind) {
            .constant, .secret => hash.update("$"),
            .name => addLowered(&hash, lexeme),
            .quoted_name => {
                const own = lexeme[1 .. lexeme.len - 1];
                hash.update(if (tokenizer.isPlainName(own)) own else lexeme);
            },
            .other => hash.update(lexeme),
        }
    }
    const number: i64 = @bitCast(hash.final());
    return if (number == 0) 1 else number;
}

fn addLowered(hash: *std.hash.Wyhash, text: []const u8) void {
    var buffer: [64]u8 = undefined;
    var rest = text;
    while (rest.len > 0) {
        const part = rest[0..@min(rest.len, buffer.len)];
        hash.update(std.ascii.lowerString(&buffer, part));
        rest = rest[part.len..];
    }
}

/// The statement with parameters in the place of its constants. The comments in it stay. The caller
/// owns the result.
pub fn textOf(gpa: Allocator, statement: []const u8) Allocator.Error![]u8 {
    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(gpa);
    var number = countParameters(statement);
    var walker: Walker = .init(statement);
    var place = statement.len - std.mem.trimStart(u8, statement, &std.ascii.whitespace).len;
    while (walker.next()) |piece| {
        if (piece.kind != .constant and piece.kind != .secret) continue;
        try text.appendSlice(gpa, statement[place..piece.start]);
        if (piece.kind == .secret) {
            try text.appendSlice(gpa, "'********'");
        } else {
            number += 1;
            try text.print(gpa, "${d}", .{number});
        }
        place = piece.end;
    }
    const rest = statement[place..@max(place, walker.end)];
    try text.appendSlice(gpa, std.mem.trimEnd(u8, rest, &std.ascii.whitespace));
    return text.toOwnedSlice(gpa);
}

/// The highest number of a parameter that the statement has.
fn countParameters(statement: []const u8) usize {
    var walker: Walker = .init(statement);
    var count: usize = 0;
    while (walker.next()) |piece| {
        const lexeme = statement[piece.start..piece.end];
        if (piece.kind != .other or lexeme.len == 0) continue;
        if (lexeme[0] == '?' and lexeme.len == 1) count += 1;
        if (lexeme[0] != '$') continue;
        count = @max(count, std.fmt.parseInt(u16, lexeme[1..], 10) catch continue);
    }
    return count;
}

const Piece = struct {
    start: usize,
    end: usize,
    kind: Kind,

    const Kind = enum {
        name,
        quoted_name,
        /// Another one gives the same statement.
        constant,
        /// Nobody may read it.
        secret,
        other,
    };
};

/// Goes over the words of a statement and says which ones are constants.
const Walker = struct {
    source: []const u8,
    tokens: Tokenizer,
    part: Part,
    /// The types of the last words, the newest one first.
    before: [2]TokenType = @splat(.eof),
    list: List = .other,
    /// The lists around this one. What is in more parentheses than that is as in `other`.
    outer: [64]List = @splat(.other),
    depth: usize = 0,
    /// Behind `::` or `AS`, as long as there can be the name of a type.
    is_type: bool = false,
    /// Where the statement ends.
    end: usize,

    const Part = enum {
        /// The constants are not a part of what the statement is.
        query,
        /// The beginning of `CREATE TABLE ... AS SELECT ...`.
        before_query,
        /// `CREATE TABLE t (n INTEGER DEFAULT 1)` is another one than with `DEFAULT 2`.
        other,
    };

    const List = enum {
        other,
        /// ORDER BY 1, GROUP BY 1, 2 and DISTINCT ON (1): the numbers of columns.
        columns,
        /// The numbers in `NUMERIC(10, 2)`.
        limits,
    };

    fn init(statement: []const u8) Walker {
        return .{
            .source = statement,
            .tokens = .init(statement),
            .part = partAtStart(statement),
            .end = statement.len,
        };
    }

    fn partAtStart(statement: []const u8) Part {
        var tokens: Tokenizer = .init(statement);
        const first = tokens.next();
        return switch (first.type) {
            .kw_select, .kw_insert, .kw_update, .kw_delete, .kw_merge => .query,
            .kw_with, .kw_values, .kw_table, .left_paren, .kw_explain => .query,
            .identifier => {
                const word = first.lexeme(statement);
                const has_query = std.ascii.eqlIgnoreCase(word, "declare") or
                    std.ascii.eqlIgnoreCase(word, "prepare");
                return if (has_query) .query else .other;
            },
            // `CREATE LOCAL TEMPORARY TABLE`
            .kw_create => for (0..3) |_| switch (tokens.next().type) {
                .kw_table, .kw_materialized => break .before_query,
                else => {},
            } else .other,
            else => .other,
        };
    }

    fn next(self: *Walker) ?Piece {
        const token = self.tokens.next();
        if (token.type == .eof or (token.type == .semicolon and self.peek() == .eof)) {
            if (token.type == .semicolon) self.end = token.start;
            return null;
        }
        const kind = self.kindOf(token);
        var piece: Piece = .{ .start = token.start, .end = token.start + token.len, .kind = kind };
        var last = token.type;
        if (kind == .constant and token.type == .minus) {
            const number = self.tokens.next();
            piece.end = number.start + number.len;
            last = number.type;
        }
        self.moveBehind(last);
        return piece;
    }

    fn peek(self: *const Walker) TokenType {
        var tokens = self.tokens;
        return tokens.next().type;
    }

    fn moveBehind(self: *Walker, token: TokenType) void {
        switch (token) {
            .left_paren => {
                if (self.depth < self.outer.len) self.outer[self.depth] = self.list;
                self.depth += 1;
                self.list = self.listInside();
            },
            .right_paren => {
                self.depth -|= 1;
                self.list = if (self.depth < self.outer.len) self.outer[self.depth] else .other;
            },
            .kw_by => if (self.before[0] == .kw_order or self.before[0] == .kw_group) {
                self.list = .columns;
            },
            .kw_as => if (self.part == .before_query and self.depth == 0) {
                self.part = .query;
            },
            .kw_select => self.list = .other,
            else => {},
        }
        self.is_type = switch (token) {
            .type_cast, .kw_as => true,
            else => self.is_type and isTypeWord(token),
        };
        self.before[1] = self.before[0];
        self.before[0] = token;
    }

    /// What there is behind a parenthesis.
    fn listInside(self: *const Walker) List {
        if (self.before[0] == .kw_on and self.before[1] == .kw_distinct) return .columns;
        const has_name = self.is_type and self.before[0] != .kw_as;
        return if (has_name and self.peek() == .integer_literal) .limits else .other;
    }

    fn kindOf(self: *const Walker, token: Token) Piece.Kind {
        if (self.part == .query and self.isConstant(token.type)) return .constant;
        return switch (token.type) {
            .identifier => .name,
            .quoted_identifier => .quoted_name,
            .string_literal => if (self.before[0] == .kw_password) .secret else .other,
            else => if (token.type.isKeyword()) .name else .other,
        };
    }

    fn isConstant(self: *const Walker, token: TokenType) bool {
        return switch (token) {
            .integer_literal => switch (self.list) {
                .other => true,
                .columns => !self.isColumn(),
                .limits => false,
            },
            .float_literal, .string_literal, .blob_literal, .bit_literal => true,
            .kw_true, .kw_false => !self.isBehindIs(),
            .kw_null => {
                const is_kept = self.isBehindIs() or self.before[0] == .kw_on or
                    (self.before[0] == .kw_from and self.before[1] == .kw_distinct) or
                    self.peek() == .kw_on;
                return !is_kept;
            },
            .minus => {
                const is_number = switch (self.peek()) {
                    .integer_literal, .float_literal => true,
                    else => false,
                };
                return is_number and self.list != .limits and !isOperand(self.before[0]);
            },
            else => false,
        };
    }

    /// `x IS TRUE` and `x IS NOT NULL`
    fn isBehindIs(self: *const Walker) bool {
        const word = if (self.before[0] == .kw_not) self.before[1] else self.before[0];
        return word == .kw_is;
    }

    /// Whether a number stands alone: `ORDER BY 1 DESC` and not `ORDER BY 1 + n`.
    fn isColumn(self: *const Walker) bool {
        const is_first = switch (self.before[0]) {
            .kw_by, .comma, .left_paren => true,
            else => false,
        };
        return is_first and switch (self.peek()) {
            .comma, .right_paren, .semicolon, .eof => true,
            // ASC, HAVING, LIMIT, UNION, FETCH, NULLS and so on.
            else => |token| token == .identifier or token.isKeyword(),
        };
    }
};

fn isTypeWord(token: TokenType) bool {
    return switch (token) {
        .identifier, .quoted_identifier, .dot => true,
        .kw_integer, .kw_int, .kw_real, .kw_text, .kw_blob, .kw_boolean => true,
        .kw_varchar, .kw_date, .kw_time, .kw_timestamp, .kw_interval => true,
        .kw_numeric, .kw_decimal, .kw_uuid, .kw_json, .kw_jsonb => true,
        else => false,
    };
}

/// Whether a minus behind the word takes something away, and is not the sign of a number. Most
/// keywords can be the names of columns.
fn isOperand(token: TokenType) bool {
    return switch (token) {
        .identifier, .quoted_identifier, .placeholder, .numbered_placeholder => true,
        .integer_literal, .float_literal, .string_literal => true,
        .blob_literal, .bit_literal => true,
        .right_paren, .right_bracket => true,
        .kw_select, .kw_distinct, .kw_all, .kw_any, .kw_from, .kw_where, .kw_having => false,
        .kw_and, .kw_or, .kw_not, .kw_in, .kw_is, .kw_like, .kw_ilike, .kw_similar => false,
        .kw_case, .kw_when, .kw_then, .kw_else, .kw_on, .kw_using, .kw_by, .kw_as => false,
        .kw_limit, .kw_offset, .kw_between, .kw_values, .kw_set, .kw_returning => false,
        .kw_default, .kw_for, .kw_array, .kw_rows, .kw_range, .kw_groups => false,
        else => token.isKeyword(),
    };
}

const testing = std.testing;

fn expectText(statement: []const u8, expected: []const u8) !void {
    const text = try textOf(testing.allocator, statement);
    defer testing.allocator.free(text);
    try testing.expectEqualStrings(expected, text);
}

test "the texts are those of PostgreSQL 16" {
    const cases = [_][2][]const u8{
        .{
            "INSERT INTO t VALUES (1, 'a', 2.5), (2, 'b', -3);",
            "INSERT INTO t VALUES ($1, $2, $3), ($4, $5, $6)",
        },
        .{
            "\n SELECT  id FROM t ORDER BY 1, 2 LIMIT 5 OFFSET 1 ; ",
            "SELECT  id FROM t ORDER BY 1, 2 LIMIT $1 OFFSET $2",
        },
        .{
            "SELECT name FROM t WHERE id > $2 GROUP BY 1 HAVING count(*) IN (1, 2) ORDER BY 1 DESC",
            "SELECT name FROM t WHERE id > $2 GROUP BY 1 HAVING count(*) IN ($3, $4) " ++
                "ORDER BY 1 DESC",
        },
        .{ "SELECT DISTINCT ON (1) id FROM t ORDER BY 1", "SELECT DISTINCT ON (1) id FROM t " ++
            "ORDER BY 1" },
        .{ "SELECT 1 UNION SELECT 2 ORDER BY 1", "SELECT $1 UNION SELECT $2 ORDER BY 1" },
        .{
            "SELECT id + 1 FROM t WHERE a IS NULL OR b = 'x' OR n IS NOT DISTINCT FROM NULL",
            "SELECT id + $1 FROM t WHERE a IS NULL OR b = $2 OR n IS NOT DISTINCT FROM NULL",
        },
        .{
            "SELECT true, false, NULL, id IS NOT TRUE FROM (VALUES (true)) v(id)",
            "SELECT $1, $2, $3, id IS NOT TRUE FROM (VALUES ($4)) v(id)",
        },
        .{
            "SELECT -5, 3 - 5, 3 -5, (-5), - id, a[1] - 2, level - 2",
            "SELECT $1, $2 - $3, $4 -$5, ($6), - id, a[$7] - $8, level - $9",
        },
        .{
            "SELECT interval '1 day', 'x'::text, CAST(5 AS numeric(10, 2)), '5'::varchar(10)",
            "SELECT interval $1, $2::text, CAST($3 AS numeric(10, 2)), $4::varchar(10)",
        },
        .{ "SELECT E'a\\n', $$dollar$$, X'ff', 1e5, .5", "SELECT $1, $2, $3, $4, $5" },
        .{
            "/* a */ SELECT \"Name\" FROM q /* b */ WHERE \"Name\" = 1 -- end\n;",
            "/* a */ SELECT \"Name\" FROM q /* b */ WHERE \"Name\" = $1 -- end",
        },
        .{
            "WITH q AS (SELECT 1 AS a) SELECT a FROM q, f(1) LIMIT 1",
            "WITH q AS (SELECT $1 AS a) SELECT a FROM q, f($2) LIMIT $3",
        },
        .{ "EXPLAIN SELECT * FROM t WHERE id = 1", "EXPLAIN SELECT * FROM t WHERE id = $1" },
        .{
            "DECLARE c CURSOR WITH HOLD FOR SELECT * FROM t WHERE id > 1",
            "DECLARE c CURSOR WITH HOLD FOR SELECT * FROM t WHERE id > $1",
        },
        .{
            "CREATE TEMP TABLE u AS SELECT 5 AS x",
            "CREATE TEMP TABLE u AS SELECT $1 AS x",
        },
        .{
            "CREATE TABLE t (n numeric(10, 2) DEFAULT 5, m int GENERATED ALWAYS AS (1) STORED);",
            "CREATE TABLE t (n numeric(10, 2) DEFAULT 5, m int GENERATED ALWAYS AS (1) STORED)",
        },
        .{ "CREATE VIEW v AS SELECT 5", "CREATE VIEW v AS SELECT 5" },
        .{ "SET work_mem = '2MB'", "SET work_mem = '2MB'" },
        .{ "", "" },
    };
    for (cases) |case| try expectText(case[0], case[1]);
}

test "nobody can read a password" {
    // PostgreSQL 16 keeps it.
    try expectText(
        "ALTER ROLE app LOGIN PASSWORD 'secret' VALID UNTIL 'infinity'",
        "ALTER ROLE app LOGIN PASSWORD '********' VALID UNTIL 'infinity'",
    );
}

test "statements that differ only in their constants have one number" {
    const same = [_][2][]const u8{
        .{ "SELECT * FROM t WHERE id = 1", "select *\nfrom T where id=-22 ;" },
        .{ "SELECT \"id\" FROM t", "SELECT id /* a comment */ FROM t" },
        .{ "ALTER ROLE a PASSWORD 'b'", "ALTER ROLE a PASSWORD 'c'" },
    };
    for (same) |pair| try testing.expectEqual(numberOf(pair[0], 1), numberOf(pair[1], 1));
    const different = [_][2][]const u8{
        .{ "SELECT * FROM t WHERE id = 1", "SELECT * FROM t WHERE id = id" },
        .{ "SELECT \"Id\" FROM t", "SELECT id FROM t" },
        .{ "SELECT 1, 2", "SELECT 1" },
        .{ "SELECT a FROM t ORDER BY 1", "SELECT a FROM t ORDER BY 2" },
        .{ "SET x.y = 1", "SET x.y = 2" },
        .{ "SELECT a b", "SELECT ab" },
    };
    for (different) |pair| {
        try testing.expect(numberOf(pair[0], 1) != numberOf(pair[1], 1));
    }
    try testing.expect(numberOf("SELECT 1", 1) != numberOf("SELECT 1", 2));
}

test "each text has an end" {
    var prng: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = prng.random();
    const parts = [_][]const u8{
        "(",    ")",       "-",   "1",             "'a", "'",  " AS ", "::",
        ",",    ";",       "$2",  "ORDER BY ",     "--", "\n", "/*",   "SELECT ",
        "\"",   "NULL ",   "IS ", "CREATE TABLE ", "$$",
        "가",
        "\xff", "numeric",
    };
    for (0..5_000) |_| {
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(testing.allocator);
        for (0..random.uintLessThan(usize, 20)) |_| {
            try text.appendSlice(testing.allocator, parts[random.uintLessThan(usize, parts.len)]);
        }
        _ = numberOf(text.items, 0);
        testing.allocator.free(try textOf(testing.allocator, text.items));
    }
}

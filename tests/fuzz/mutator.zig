//! Makes statements that nobody would write out of ones that somebody did.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Random = std.Random;
const Tokenizer = @import("silica").tokenizer.Tokenizer;

/// Texts of tokens. One space is between two of them.
const Tokens = std.ArrayList([]const u8);

pub const Error = Allocator.Error;

/// A statement with `$1`, `$2` and so on, and the constants that it had there.
pub const Bound = struct { statement: []const u8, constants: []const []const u8 };

pub const Mutator = struct {
    arena: Allocator,
    random: Random,
    /// The statements that the changed ones run between.
    own: []const []const u8,
    /// Those of another file, with other functions and types.
    other: []const []const u8,

    /// The statement with a few changes, or null if it has no part that can change.
    pub fn change(self: *const Mutator, statement: []const u8) Error!?[]const u8 {
        var tokens = try self.split(statement);
        for (0..self.pick(usize, &.{ 1, 1, 1, 2, 2, 3, 5 })) |_| {
            if (tokens.items.len < 3) return null;
            try self.changeOnce(&tokens);
        }
        return try std.mem.join(self.arena, " ", tokens.items);
    }

    /// The statement with parameters in the places of some of its constants. Null without any.
    pub fn bind(self: *const Mutator, statement: []const u8) Error!?Bound {
        const tokens = try self.split(statement);
        var constants: std.ArrayList([]const u8) = .empty;
        for (tokens.items) |*token| {
            const is_constant = std.ascii.isDigit(token.*[0]) or token.*[0] == '\'';
            if (!is_constant or self.random.uintLessThan(u8, 3) == 0) continue;
            try constants.append(self.arena, token.*);
            token.* = try std.fmt.allocPrint(self.arena, "${d}", .{constants.items.len});
        }
        if (constants.items.len == 0) return null;
        return .{
            .statement = try std.mem.join(self.arena, " ", tokens.items),
            .constants = constants.items,
        };
    }

    fn split(self: *const Mutator, statement: []const u8) Error!Tokens {
        var tokens: Tokens = .empty;
        var tokenizer: Tokenizer = .init(statement);
        while (true) {
            const token = tokenizer.next();
            if (token.len == 0 or token.type == .semicolon or token.type == .invalid) break;
            try tokens.append(self.arena, token.lexeme(statement));
        }
        return tokens;
    }

    const Change = enum {
        value,
        name,
        remove,
        repeat,
        insert,
        parentheses,
        operator,
        conversion,
        function,
    };

    fn changeOnce(self: *const Mutator, tokens: *Tokens) Error!void {
        const items = tokens.items;
        const place = self.random.uintLessThan(usize, items.len);
        const length = @min(self.random.intRangeAtMost(usize, 1, 8), items.len - place);
        switch (self.random.enumValue(Change)) {
            .value => if (self.placeOf(items, isValue)) |at| {
                items[at] = self.pick([]const u8, &values);
            },
            .name => if (self.placeOf(items, isName)) |at| {
                const from = try self.split(self.pick([]const u8, self.own));
                if (self.placeOf(from.items, isName)) |found| items[at] = from.items[found];
            },
            .remove => tokens.replaceRangeAssumeCapacity(place, length, &.{}),
            .repeat => {
                const copy = try self.arena.dupe([]const u8, items[place..][0..length]);
                try tokens.insertSlice(self.arena, place, copy);
            },
            .insert => {
                const from = (try self.split(self.pick([]const u8, self.other))).items;
                if (from.len == 0) return;
                const start = self.random.uintLessThan(usize, from.len);
                const part = from[start..@min(start + length, from.len)];
                try tokens.insertSlice(self.arena, place, part);
            },
            .parentheses => try self.changeParentheses(tokens),
            .operator => if (self.placeOf(items, isOperator)) |at| {
                items[at] = self.pick([]const u8, &operators);
            },
            .conversion => if (self.placeOf(items, isEndOfValue)) |at| {
                try tokens.insertSlice(self.arena, at + 1, &.{ "::", self.pick([]const u8, &types) });
            },
            .function => if (self.placeOfCall(items)) |at| {
                const from = try self.split(self.pick([]const u8, self.other));
                if (self.placeOfCall(from.items)) |found| items[at] = from.items[found];
            },
        }
    }

    /// Puts what another statement has in parentheses into those of this one.
    fn changeParentheses(self: *const Mutator, tokens: *Tokens) Error!void {
        const texts = if (self.random.boolean()) self.own else self.other;
        const from = (try self.split(self.pick([]const u8, texts))).items;
        const place = self.placeOf(tokens.items, isOpening) orelse return;
        const other = self.placeOf(from, isOpening) orelse return;
        const end = endOf(tokens.items, place) orelse return;
        const other_end = endOf(from, other) orelse return;
        try tokens.replaceRange(self.arena, place, end - place, from[other..other_end]);
    }

    /// The place behind the parenthesis that closes the one at `start`.
    fn endOf(tokens: []const []const u8, start: usize) ?usize {
        var depth: usize = 0;
        for (tokens[start..], start + 1..) |token, end| {
            if (isOpening(token)) depth += 1;
            if (std.mem.eql(u8, token, ")")) depth -= 1;
            if (depth == 0) return end;
        }
        return null;
    }

    /// One of the places with such a token.
    fn placeOf(
        self: *const Mutator,
        tokens: []const []const u8,
        fits: *const fn ([]const u8) bool,
    ) ?usize {
        var found: ?usize = null;
        var count: usize = 0;
        for (tokens, 0..) |token, i| if (fits(token)) {
            count += 1;
            if (self.random.uintLessThan(usize, count) == 0) found = i;
        };
        return found;
    }

    fn placeOfCall(self: *const Mutator, tokens: []const []const u8) ?usize {
        var found: ?usize = null;
        var count: usize = 0;
        for (tokens, 0..) |token, i| {
            if (i + 1 == tokens.len or !isOpening(tokens[i + 1]) or !isName(token)) continue;
            count += 1;
            if (self.random.uintLessThan(usize, count) == 0) found = i;
        }
        return found;
    }

    fn pick(self: *const Mutator, comptime T: type, from: []const T) T {
        return from[self.random.uintLessThan(usize, from.len)];
    }
};

fn isValue(token: []const u8) bool {
    return std.ascii.isDigit(token[0]) or token[token.len - 1] == '\'';
}

fn isName(token: []const u8) bool {
    if (isValue(token)) return false;
    return std.ascii.isAlphabetic(token[0]) or token[0] == '_' or token[0] == '"';
}

fn isOpening(token: []const u8) bool {
    return std.mem.eql(u8, token, "(");
}

fn isOperator(token: []const u8) bool {
    return for (operators) |operator| {
        if (std.ascii.eqlIgnoreCase(operator, token)) break true;
    } else false;
}

fn isEndOfValue(token: []const u8) bool {
    return isValue(token) or isName(token) or std.mem.eql(u8, token, ")");
}

const values = [_][]const u8{
    "0",                       "-1",                      "1",
    "NULL",                    "2147483647",              "-2147483648",
    "2147483648",              "9223372036854775807",     "(-9223372036854775807-1)",
    "1e308",                   "1e-300",                  "0.5",
    "100",                     "65536",                   "3.7",
    "99999999999999999999999", "''",                      "'NaN'",
    "'infinity'",              "'-infinity'",             "'{}'",
    "'{NULL}'",                "'[]'",                    "'null'",
    "'a'",                     "'%'",                     "'\\'",
    "'1'",                     "'-1'",                    "'2024-02-30'",
    "'0001-01-01 BC'",         "'294276-12-31'",          "'empty'",
    "'(,)'",                   "'[1,2)'",                 "'{1,2,3}'",
    "'{{1,2},{3,4}}'",         "'{\"a\":[1,{\"b\":2}]}'",
    "'한글'",
    "'🙂'",
    "E'\\n'",                  "repeat('y', 70000)",      "array_fill(1, ARRAY[3,3])",
    "ARRAY[]::int[]",          "ARRAY[NULL, 1]",          "row(1, 'a', NULL)",
    "current_date",            "now()",                   "interval '1 mon -1 day'",
    "1::numeric",              "'a'::\"char\"",           "'{1,2}'::int[]",
    "'{\"a\":1}'::jsonb",      "true",                    "'\\x00ff'::bytea",
    "'a b'::tsvector",         "'10.0.0.1/8'::inet",
};

const types = [_][]const u8{
    "int",         "bigint",         "smallint", "text",       "numeric",    "numeric(3,1)",
    "float8",      "real",           "bool",     "date",       "timestamp",  "timestamptz",
    "time",        "interval",       "jsonb",    "json",       "int[]",      "text[]",
    "bytea",       "uuid",           "inet",     "tsvector",   "tsquery",    "int4range",
    "regclass",    "regtype",        "oid",      "name",       "varchar(2)", "char(3)",
    "tstzrange",   "int4multirange", "void",     "anyelement", "record",     "jsonpath",
    "\"char\"",    "numeric[]",      "unknown",  "tid",        "cidr",       "xid",
    "timestamp[]", "refcursor",      "trigger",  "vector(2)",  "hstore",     "citext",
};

const operators = [_][]const u8{
    "+",    "-",     "*",    "/",      "%",   "^",   "||",      "=",       "<>",
    "<",    ">",     "<=",   ">=",     "->",  "->>", "#>",      "#>>",     "@>",
    "<@",   "&&",    "?",    "~",      "!~",  "~*",  "LIKE",    "ILIKE",   "AND",
    "OR",   "@@",    "<->",  "<<",     ">>",  "&",   "|",       "#",       "-|-",
    "IN",   "IS",    "NOT",  "UNION",  "ANY", "ALL", "BETWEEN", "COLLATE", "OVER",
    "FROM", "WHERE", "NULL", "EXISTS", ",",   ".",   "::",      ":",       "=>",
};

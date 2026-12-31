//! SQL tokenizer: splits SQL source text into `Token` values for `parser.zig`.

const std = @import("std");

const cast = @import("cast.zig");
const range_function = @import("range_function.zig");
const trigram_function = @import("trigram_function.zig");
const vector_function = @import("vector_function.zig");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

pub const UnquoteError = error{
    OutOfMemory,
    /// A `\u` or `\U` of an `E'...'` without the digits of a character after it.
    InvalidEscape,
    /// The bytes that the escapes stand for are no UTF-8.
    InvalidText,
};

/// The text that a string literal stands for: `'it''s'`, `E'it\'s'` and `$$it's$$` are `it's`.
/// `literal` is the lexeme of a `string_literal` token. The result borrows from it if it can, and
/// is allocated from `arena` otherwise.
pub fn unquoteString(arena: Allocator, literal: []const u8) UnquoteError![]const u8 {
    assert(literal.len >= 2);
    if (literal[0] == '$') {
        const tag_len = std.mem.findScalarPos(u8, literal, 1, '$').? + 1;
        assert(std.mem.endsWith(u8, literal, literal[0..tag_len]));
        return literal[tag_len .. literal.len - tag_len];
    }
    assert(literal[literal.len - 1] == '\'');
    if (literal[0] != '\'') return unescape(arena, literal[2 .. literal.len - 1]);
    const inner = literal[1 .. literal.len - 1];
    if (std.mem.findScalar(u8, inner, '\'') == null) return inner;
    var text: std.ArrayList(u8) = try .initCapacity(arena, inner.len);
    var at: usize = 0;
    while (std.mem.findScalarPos(u8, inner, at, '\'')) |quote| {
        text.appendSliceAssumeCapacity(inner[at..quote]);
        at = takeQuote(inner, quote, &text);
    }
    text.appendSliceAssumeCapacity(inner[at..]);
    return text.items;
}

/// Goes on behind a quote inside of a literal: it is the first one of two, which are a quote, or
/// the literal ends at it and goes on in a later line.
fn takeQuote(inner: []const u8, quote: usize, text: *std.ArrayList(u8)) usize {
    const next = quote + 1;
    if (continuation(inner[next..])) |len| return next + len;
    assert(inner[next] == '\'');
    text.appendAssumeCapacity('\'');
    return next + 1;
}

/// A literal goes on after its end if nothing but blanks and at least one end of a line come
/// before the next quote, as in the SQL standard: `'a'` and `'b'` in two lines are `'ab'`. `rest`
/// begins behind the first part. Gives where the next part begins, behind its quote.
fn continuation(rest: []const u8) ?usize {
    var has_newline = false;
    var at: usize = 0;
    while (at < rest.len) switch (rest[at]) {
        '\n', '\r' => {
            has_newline = true;
            at += 1;
        },
        ' ', '\t', 0x0b, 0x0c => at += 1,
        '-' => {
            if (!std.mem.startsWith(u8, rest[at..], "--")) return null;
            at = std.mem.findScalarPos(u8, rest, at, '\n') orelse return null;
        },
        '\'' => return if (has_newline) at + 1 else null,
        else => return null,
    };
    return null;
}

/// The text between the quotes of an `E'...'`.
fn unescape(arena: Allocator, inner: []const u8) UnquoteError![]const u8 {
    var text: std.ArrayList(u8) = try .initCapacity(arena, inner.len);
    var at: usize = 0;
    while (at < inner.len) {
        if (inner[at] == '\'') {
            at = takeQuote(inner, at, &text);
        } else if (inner[at] == '\\') {
            at += 1 + try unescapeOne(inner[at + 1 ..], &text);
        } else {
            text.appendAssumeCapacity(inner[at]);
            at += 1;
        }
    }
    const has_zero = std.mem.findScalar(u8, text.items, 0) != null;
    if (has_zero or !std.unicode.utf8ValidateSlice(text.items)) return error.InvalidText;
    return text.items;
}

/// Adds the character of an escape, and returns how much of `rest` it has after the backslash. The
/// character is never longer than its escape.
fn unescapeOne(rest: []const u8, text: *std.ArrayList(u8)) UnquoteError!usize {
    switch (rest[0]) {
        'b' => text.appendAssumeCapacity(0x08),
        'f' => text.appendAssumeCapacity(0x0c),
        'n' => text.appendAssumeCapacity('\n'),
        'r' => text.appendAssumeCapacity('\r'),
        't' => text.appendAssumeCapacity('\t'),
        '0'...'7' => {
            const digits = countDigits(rest[0..@min(3, rest.len)], 8);
            var byte: u16 = 0;
            for (rest[0..digits]) |digit| byte = byte * 8 + digit - '0';
            text.appendAssumeCapacity(@truncate(byte)); // PostgreSQL drops the ninth bit too.
            return digits;
        },
        'x' => {
            const digits = countDigits(rest[1..@min(3, rest.len)], 16);
            const byte = std.fmt.parseInt(u8, rest[1..][0..digits], 16) catch 'x';
            text.appendAssumeCapacity(byte);
            return 1 + digits;
        },
        'u', 'U' => |kind| return unescapeCodepoint(rest, if (kind == 'u') 4 else 8, text),
        else => |same| text.appendAssumeCapacity(same),
    }
    return 1;
}

fn unescapeCodepoint(rest: []const u8, digits: usize, text: *std.ArrayList(u8)) UnquoteError!usize {
    const first = try hexCodepoint(rest[1..], digits);
    var codepoint = first;
    var len = 1 + digits;
    if (std.unicode.utf16IsHighSurrogate(@truncate(first)) and first <= 0xffff) {
        const has_second = rest.len > len + 1 and rest[len] == '\\' and rest[len + 1] == rest[0];
        if (!has_second) return error.InvalidEscape;
        const second = try hexCodepoint(rest[len + 2 ..], digits);
        if (second > 0xffff) return error.InvalidEscape;
        const pair: [2]u16 = .{ @intCast(first), @intCast(second) };
        codepoint = std.unicode.utf16DecodeSurrogatePair(&pair) catch return error.InvalidEscape;
        len += 2 + digits;
    }
    var bytes: [4]u8 = undefined;
    const size = std.unicode.utf8Encode(codepoint, &bytes) catch return error.InvalidEscape;
    text.appendSliceAssumeCapacity(bytes[0..size]);
    return len;
}

fn hexCodepoint(text: []const u8, digits: usize) error{InvalidEscape}!u21 {
    if (text.len < digits or countDigits(text[0..digits], 16) < digits) return error.InvalidEscape;
    return std.fmt.parseInt(u21, text[0..digits], 16) catch error.InvalidEscape;
}

/// How many digits `text` begins with.
fn countDigits(text: []const u8, base: u8) usize {
    for (text, 0..) |byte, i| _ = std.fmt.charToDigit(byte, base) catch return i;
    return text.len;
}

/// The string literal that stands for `text`, the reverse of `unquoteString`.
/// The caller owns the result.
pub fn quoteString(gpa: Allocator, text: []const u8) Allocator.Error![]u8 {
    const quotes = std.mem.countScalar(u8, text, '\'');
    const literal = try gpa.alloc(u8, text.len + quotes + 2);
    literal[0] = '\'';
    literal[literal.len - 1] = '\'';
    const replaced = std.mem.replace(u8, text, "'", "''", literal[1 .. literal.len - 1]);
    assert(replaced == quotes);
    return literal;
}

/// Whether PostgreSQL reads a name without quotes as it is.
pub fn isPlainName(name: []const u8) bool {
    if (name.len == 0 or std.ascii.isDigit(name[0])) return false;
    for (name) |byte| switch (byte) {
        'a'...'z', '0'...'9', '_' => {},
        else => return false,
    };
    // The only word that means something where a table can stand.
    return !isKeyword(name) and !std.mem.eql(u8, name, "only");
}

/// Writes a name as a statement has it, with quotes if it needs them. Names keep a quote doubled,
/// as the statement had it.
pub fn writeName(out: *std.Io.Writer, name: []const u8) std.Io.Writer.Error!void {
    const quote = if (isPlainName(name)) "" else "\"";
    try out.print("{s}{s}{s}", .{ quote, name, quote });
}

/// Whether PostgreSQL reads a name without quotes in other letters.
pub fn hasCapital(name: []const u8) bool {
    for (name) |byte| if (std.ascii.isUpper(byte)) return true;
    return false;
}

/// SQL token types
pub const TokenType = enum {
    // Literals
    integer_literal,
    float_literal,
    string_literal,
    blob_literal,
    bit_literal, // B'0101'

    // Identifiers
    identifier,
    quoted_identifier,

    // Parameters
    placeholder, // ? for prepared statements
    numbered_placeholder, // $1, $2, etc. for PostgreSQL-style numbered params

    // Operators
    plus,
    minus,
    star,
    slash,
    percent,
    equals,
    not_equals, // <> or !=
    less_than,
    greater_than,
    less_than_or_equal,
    greater_than_or_equal,
    concat, // ||
    bitwise_and,
    bitwise_or,
    bitwise_xor, // #
    bitwise_not, // ~, also between two texts
    square_root, // |/
    cube_root, // ||/
    absolute, // @
    regex_match_any_case, // ~*
    regex_no_match, // !~
    regex_no_match_any_case, // !~*
    /// `~~`, `~~*`, `!~~` and `!~~*`, which are LIKE and ILIKE.
    like_operator,
    left_shift, // <<
    right_shift, // >>
    json_extract, // ->
    json_extract_text, // ->>
    json_contains, // @>
    json_contained_by, // <@
    json_any_key_exists, // ?|
    json_all_keys_exist, // ?&
    json_path_extract, // #>
    json_path_extract_text, // #>>
    json_delete_path, // #-
    ts_match, // @@
    type_cast, // ::
    power, // ^
    overlaps, // &&
    followed_by, // <->
    /// One of `trigram_function.signs`.
    trigram_operator, // <%
    vector_operator, // <=>
    network_operator, // <<= and >>=
    /// `^@`
    begins_with,
    /// One that `range_function.signAt` finds.
    range_operator, // -|-
    path_exists, // @?
    fields_from, // #=
    query_not, // !!

    // Punctuation
    left_paren,
    right_paren,
    left_bracket,
    right_bracket,
    comma,
    semicolon,
    dot,

    // Keywords — DDL
    kw_copy,
    kw_create,
    kw_table,
    kw_drop,
    kw_index,
    kw_database,
    kw_alter,
    kw_add,
    kw_column,
    kw_rename,
    kw_to,
    kw_if,
    kw_exists,
    kw_primary,
    kw_key,
    kw_unique,
    kw_not,
    kw_null,
    kw_default,
    kw_check,
    kw_foreign,
    kw_references,
    kw_autoincrement,
    kw_constraint,
    kw_cascade,
    kw_restrict,
    kw_set,
    kw_action,
    kw_no,
    kw_on,
    kw_delete,
    kw_update,
    kw_without,
    kw_rowid,
    kw_strict,
    kw_temp,
    kw_temporary,
    kw_view,
    kw_replace,
    kw_with,
    kw_option,
    kw_admin,
    kw_recursive,
    kw_materialized,
    kw_local,
    kw_cascaded,
    kw_type,
    kw_enum,
    kw_domain,
    kw_function,
    kw_returns,
    kw_return,
    kw_returning,
    kw_language,
    kw_immutable,
    kw_stable,
    kw_volatile,
    kw_setof,
    kw_loop,
    kw_while,
    kw_for,
    kw_exception,
    kw_raise,
    kw_trigger,
    kw_before,
    kw_after,
    kw_instead,
    kw_of,
    kw_each,
    kw_statement,
    kw_old,
    kw_new,
    kw_enable,
    kw_disable,
    kw_truncate,
    kw_role,
    kw_login,
    kw_nologin,
    kw_superuser,
    kw_nosuperuser,
    kw_createdb,
    kw_nocreatedb,
    kw_createrole,
    kw_nocreaterole,
    kw_inherit,
    kw_noinherit,
    kw_password,
    kw_valid,
    kw_until,
    kw_grant,
    kw_revoke,
    kw_privileges,
    kw_policy,
    kw_security,
    kw_level,
    kw_permissive,
    kw_restrictive,
    kw_force,
    kw_using,
    kw_include,

    // Keywords — DML
    kw_select,
    kw_from,
    kw_where,
    kw_insert,
    kw_into,
    kw_values,
    kw_as,
    kw_and,
    kw_or,
    kw_in,
    kw_between,
    kw_is,
    kw_like,
    kw_ilike,
    kw_glob,
    kw_similar,
    kw_order,
    kw_by,
    kw_asc,
    kw_desc,
    kw_limit,
    kw_offset,
    kw_group,
    kw_having,
    kw_distinct,
    kw_rollup,
    kw_cube,
    kw_grouping,
    kw_sets,
    kw_all,
    kw_any,
    kw_union,
    kw_except,
    kw_intersect,
    kw_join,
    kw_inner,
    kw_left,
    kw_right,
    kw_full,
    kw_outer,
    kw_cross,
    kw_natural,
    kw_lateral,
    kw_tablesample,
    kw_case,
    kw_when,
    kw_then,
    kw_else,
    kw_end,
    kw_cast,
    kw_merge,
    kw_matched,
    kw_source,
    kw_target,
    kw_cycle,

    // Keywords — Aggregate functions
    kw_count,
    kw_sum,
    kw_avg,
    kw_min,
    kw_max,

    // Keywords — Window functions
    kw_over,
    kw_partition,
    kw_filter,
    kw_rows,
    kw_range,
    kw_groups,
    kw_within,
    kw_unbounded,
    kw_preceding,
    kw_following,
    kw_current,
    kw_row,
    kw_window,
    kw_row_number,
    kw_rank,
    kw_dense_rank,
    kw_ntile,
    kw_lag,
    kw_lead,
    kw_first_value,
    kw_last_value,
    kw_nth_value,
    kw_percent_rank,
    kw_cume_dist,

    // Keywords — Transaction
    kw_begin,
    kw_commit,
    kw_rollback,
    kw_savepoint,
    kw_release,
    kw_transaction,
    kw_deferred,
    kw_immediate,
    kw_exclusive,
    kw_isolation,
    kw_read,
    kw_committed,
    kw_repeatable,
    kw_serializable,

    // Keywords — Utility
    kw_explain,
    kw_analyze,
    kw_pragma,
    kw_vacuum,
    kw_reindex,
    kw_show,
    kw_reset,
    kw_conflict,
    kw_do,
    kw_nothing,
    kw_excluded,
    kw_exclude,
    kw_others,

    // Keywords — Types
    kw_integer,
    kw_int,
    kw_real,
    kw_text,
    kw_blob,
    kw_boolean,
    kw_varchar,
    kw_date,
    kw_time,
    kw_timestamp,
    kw_interval,
    kw_numeric,
    kw_decimal,
    kw_uuid,
    kw_serial,
    kw_bigserial,
    kw_array,
    kw_json,
    kw_jsonb,
    kw_tsvector,
    kw_tsquery,

    // Keywords — Row locking
    kw_share,
    kw_nowait,
    kw_skip,
    kw_locked,

    // Keywords — Values
    kw_true,
    kw_false,

    // Special
    eof,
    invalid,

    pub fn isKeyword(self: TokenType) bool {
        return @backingInt(self) >= @backingInt(TokenType.kw_copy) and
            @backingInt(self) <= @backingInt(TokenType.kw_false);
    }
};

/// A single token with its location in the source
pub const Token = struct {
    type: TokenType,
    /// Byte offset into the source where this token starts
    start: u32,
    /// Length of this token in bytes
    len: u32,

    pub fn lexeme(self: Token, source: []const u8) []const u8 {
        return source[self.start..][0..self.len];
    }
};

/// Hand-written SQL tokenizer (lexer)
/// Cuts a text into its statements, at the semicolons that are not in a literal, in a quoted name
/// or in a comment.
///
/// `while (statements.next() orelse statements.last()) |statement|` gives every statement of a text
/// that is complete. A reader that gets its text in pieces stops at `rest` and waits for more.
pub const StatementIterator = struct {
    tokenizer: Tokenizer,
    /// Where the text begins that is not in a statement yet.
    start: u32 = 0,

    pub fn init(text: []const u8) StatementIterator {
        return .{ .tokenizer = Tokenizer.init(text) };
    }

    /// The next statement that a semicolon ends, with the semicolon and without the blanks and
    /// comments before it. Null when there is none left; `rest` has what comes after the last one.
    pub fn next(self: *StatementIterator) ?[]const u8 {
        var first: ?u32 = null;
        var routine: RoutineBody = .{};
        while (true) {
            const token = self.tokenizer.next();
            routine.add(token.type);
            switch (token.type) {
                .eof => return null,
                .semicolon => {
                    if (routine.depth > 0) continue;
                    self.start = self.tokenizer.pos;
                    const begin = first orelse continue; // An empty statement.
                    return self.tokenizer.source[begin..self.start];
                },
                else => first = first orelse token.start,
            }
        }
    }

    /// The text after the last statement, when `next` has given null. Empty if it holds only blanks
    /// and comments. Otherwise a statement, a literal or a comment that has no end yet.
    pub fn rest(self: *const StatementIterator) []const u8 {
        const text = self.tokenizer.source[self.start..];
        var tokenizer = Tokenizer.init(text);
        const token = tokenizer.next();
        return if (token.type == .eof) "" else text[token.start..];
    }

    /// The last statement of a complete text, which can come without a semicolon. Null if there is
    /// none, and from the second call on.
    pub fn last(self: *StatementIterator) ?[]const u8 {
        const text = self.rest();
        self.start = @intCast(self.tokenizer.source.len);
        return if (text.len == 0) null else text;
    }
};

/// `CREATE FUNCTION ... BEGIN ATOMIC SELECT 1; SELECT 2; END` is one statement, with semicolons in
/// it. Finds them by the words, as psql does.
const RoutineBody = struct {
    /// How many of the words `CREATE [OR REPLACE] FUNCTION` have come, or null if others did.
    words: ?enum { none, create, @"or", replace, function } = .none,
    /// How many BEGIN and CASE wait for their END.
    depth: u32 = 0,

    fn add(self: *RoutineBody, token: TokenType) void {
        const words = self.words orelse return;
        self.words = switch (words) {
            .none => if (token == .kw_create) .create else null,
            .create => switch (token) {
                .kw_or => .@"or",
                .kw_function => .function,
                else => null,
            },
            .@"or" => if (token == .kw_replace) .replace else null,
            .replace => if (token == .kw_function) .function else null,
            .function => {
                switch (token) {
                    .kw_begin => self.depth += 1,
                    .kw_case => self.depth += @intFromBool(self.depth > 0),
                    .kw_end => self.depth -|= 1,
                    else => {},
                }
                return;
            },
        };
    }
};

pub const Tokenizer = struct {
    source: []const u8,
    pos: u32,

    pub fn init(source: []const u8) Tokenizer {
        return .{
            .source = source,
            .pos = 0,
        };
    }

    pub fn next(self: *Tokenizer) Token {
        if (self.skipWhitespaceAndComments()) |start| {
            return .{ .type = .invalid, .start = start, .len = @intCast(self.pos - start) };
        }

        if (self.pos >= self.source.len) {
            return .{ .type = .eof, .start = self.pos, .len = 0 };
        }

        const start = self.pos;
        const ch = self.source[self.pos];

        // Single-character tokens
        switch (ch) {
            '(' => return self.singleChar(.left_paren),
            ')' => return self.singleChar(.right_paren),
            '[' => return self.singleChar(.left_bracket),
            ']' => return self.singleChar(.right_bracket),
            ',' => return self.singleChar(.comma),
            ';' => return self.singleChar(.semicolon),
            '.' => {
                // Check for .123 float literal
                if (self.pos + 1 < self.source.len and isDigit(self.source[self.pos + 1])) {
                    return self.scanNumber();
                }
                return self.singleChar(.dot);
            },
            '+' => return self.singleChar(.plus),
            '-' => {
                if (self.rangeOperator()) |token| return token;
                self.pos += 1;
                if (self.pos < self.source.len and self.source[self.pos] == '>') {
                    self.pos += 1;
                    if (self.pos < self.source.len and self.source[self.pos] == '>') {
                        self.pos += 1;
                        return .{ .type = .json_extract_text, .start = start, .len = 3 };
                    }
                    return .{ .type = .json_extract, .start = start, .len = 2 };
                }
                return .{ .type = .minus, .start = start, .len = 1 };
            },
            '*' => return self.singleChar(.star),
            '/' => return self.singleChar(.slash),
            '%' => return self.trigramOperator() orelse self.singleChar(.percent),
            '~' => {
                if (std.mem.startsWith(u8, self.source[start..], "~~")) {
                    self.pos += if (std.mem.startsWith(u8, self.source[start..], "~~*")) 3 else 2;
                    return .{ .type = .like_operator, .start = start, .len = self.pos - start };
                }
                if (std.mem.startsWith(u8, self.source[start..], "~*")) {
                    self.pos += 2;
                    return .{ .type = .regex_match_any_case, .start = start, .len = 2 };
                }
                return self.singleChar(.bitwise_not);
            },
            '&' => {
                if (self.rangeOperator()) |token| return token;
                if (!std.mem.startsWith(u8, self.source[start..], "&&")) {
                    return self.singleChar(.bitwise_and);
                }
                self.pos += 2;
                return .{ .type = .overlaps, .start = start, .len = 2 };
            },
            '^' => {
                const begins = std.mem.startsWith(u8, self.source[start..], "^@");
                self.pos += if (begins) 2 else 1;
                const found: TokenType = if (begins) .begins_with else .power;
                return .{ .type = found, .start = start, .len = self.pos - start };
            },
            '=' => {
                self.pos += 1;
                if (self.pos < self.source.len and self.source[self.pos] == '=') {
                    self.pos += 1;
                    return .{ .type = .equals, .start = start, .len = 2 };
                }
                return .{ .type = .equals, .start = start, .len = 1 };
            },
            '!' => {
                self.pos += 1;
                if (self.pos < self.source.len and self.source[self.pos] == '=') {
                    self.pos += 1;
                    return .{ .type = .not_equals, .start = start, .len = 2 };
                }
                if (std.mem.startsWith(u8, self.source[start..], "!~~")) {
                    self.pos += if (std.mem.startsWith(u8, self.source[start..], "!~~*")) 3 else 2;
                    return .{ .type = .like_operator, .start = start, .len = self.pos - start };
                }
                if (std.mem.startsWith(u8, self.source[start..], "!~*")) {
                    self.pos += 2;
                    return .{ .type = .regex_no_match_any_case, .start = start, .len = 3 };
                }
                if (std.mem.startsWith(u8, self.source[start..], "!~")) {
                    self.pos += 1;
                    return .{ .type = .regex_no_match, .start = start, .len = 2 };
                }
                if (std.mem.startsWith(u8, self.source[start..], "!!")) {
                    self.pos += 1;
                    return .{ .type = .query_not, .start = start, .len = 2 };
                }
                return .{ .type = .invalid, .start = start, .len = 1 };
            },
            '<' => {
                if (self.trigramOperator()) |token| return token;
                if (vector_function.signAt(self.source[start..])) |sign| {
                    self.pos += @intCast(sign.len);
                    return .{ .type = .vector_operator, .start = start, .len = 3 };
                }
                self.pos += 1;
                if (std.mem.startsWith(u8, self.source[start..], "<->")) {
                    self.pos += 2;
                    return .{ .type = .followed_by, .start = start, .len = 3 };
                }
                if (self.pos < self.source.len) {
                    switch (self.source[self.pos]) {
                        '=' => {
                            self.pos += 1;
                            return .{ .type = .less_than_or_equal, .start = start, .len = 2 };
                        },
                        '>' => {
                            self.pos += 1;
                            return .{ .type = .not_equals, .start = start, .len = 2 };
                        },
                        '<' => {
                            self.pos += 1;
                            return self.shiftOr(.left_shift, start);
                        },
                        '@' => {
                            self.pos += 1;
                            return .{ .type = .json_contained_by, .start = start, .len = 2 };
                        },
                        else => {},
                    }
                }
                return .{ .type = .less_than, .start = start, .len = 1 };
            },
            '@' => {
                self.pos += 1;
                if (self.pos < self.source.len) {
                    switch (self.source[self.pos]) {
                        '>' => {
                            self.pos += 1;
                            return .{ .type = .json_contains, .start = start, .len = 2 };
                        },
                        '@' => {
                            self.pos += 1;
                            return .{ .type = .ts_match, .start = start, .len = 2 };
                        },
                        '?' => {
                            self.pos += 1;
                            return .{ .type = .path_exists, .start = start, .len = 2 };
                        },
                        else => {},
                    }
                }
                return .{ .type = .absolute, .start = start, .len = 1 };
            },
            '>' => {
                self.pos += 1;
                if (self.pos < self.source.len) {
                    switch (self.source[self.pos]) {
                        '=' => {
                            self.pos += 1;
                            return .{ .type = .greater_than_or_equal, .start = start, .len = 2 };
                        },
                        '>' => {
                            self.pos += 1;
                            return self.shiftOr(.right_shift, start);
                        },
                        else => {},
                    }
                }
                return .{ .type = .greater_than, .start = start, .len = 1 };
            },
            '|' => {
                self.pos += 1;
                const rest = self.source[self.pos..];
                if (std.mem.startsWith(u8, rest, "|/") and !beginsComment(rest[1..])) {
                    self.pos += 2;
                    return .{ .type = .cube_root, .start = start, .len = 3 };
                }
                if (std.mem.startsWith(u8, rest, "|")) {
                    self.pos += 1;
                    return .{ .type = .concat, .start = start, .len = 2 };
                }
                if (std.mem.startsWith(u8, rest, "/") and !beginsComment(rest)) {
                    self.pos += 1;
                    return .{ .type = .square_root, .start = start, .len = 2 };
                }
                return .{ .type = .bitwise_or, .start = start, .len = 1 };
            },
            '?' => {
                self.pos += 1;
                if (self.pos < self.source.len) {
                    switch (self.source[self.pos]) {
                        '|' => {
                            self.pos += 1;
                            return .{ .type = .json_any_key_exists, .start = start, .len = 2 };
                        },
                        '&' => {
                            self.pos += 1;
                            return .{ .type = .json_all_keys_exist, .start = start, .len = 2 };
                        },
                        else => {},
                    }
                }
                // Standalone ? is a bind parameter placeholder for prepared statements
                return .{ .type = .placeholder, .start = start, .len = 1 };
            },
            ':' => {
                if (!std.mem.startsWith(u8, self.source[start..], "::")) {
                    return self.singleChar(.invalid);
                }
                self.pos += 2;
                return .{ .type = .type_cast, .start = start, .len = 2 };
            },
            '$' => {
                if (self.dollarTag()) |tag| return self.scanDollarString(tag);
                self.pos += 1;
                const digit_start = self.pos;
                while (self.pos < self.source.len and isDigit(self.source[self.pos])) {
                    self.pos += 1;
                }
                if (self.pos > digit_start) {
                    // $N where N is one or more digits
                    return .{
                        .type = .numbered_placeholder,
                        .start = start,
                        .len = self.pos - start,
                    };
                }
                // bare $ is invalid
                return .{ .type = .invalid, .start = start, .len = 1 };
            },
            '#' => {
                self.pos += 1;
                if (self.pos < self.source.len) {
                    switch (self.source[self.pos]) {
                        '>' => {
                            self.pos += 1;
                            if (self.pos < self.source.len and self.source[self.pos] == '>') {
                                self.pos += 1;
                                return .{
                                    .type = .json_path_extract_text,
                                    .start = start,
                                    .len = 3,
                                };
                            }
                            return .{ .type = .json_path_extract, .start = start, .len = 2 };
                        },
                        '-' => {
                            self.pos += 1;
                            return .{ .type = .json_delete_path, .start = start, .len = 2 };
                        },
                        '=' => {
                            self.pos += 1;
                            return .{ .type = .fields_from, .start = start, .len = 2 };
                        },
                        else => {},
                    }
                }
                return .{ .type = .bitwise_xor, .start = start, .len = 1 };
            },
            '\'' => return self.scanString(),
            'e', 'E' => if (std.mem.startsWith(u8, self.source[start + 1 ..], "'")) {
                return self.scanEscapeString();
            },
            // The SQL standard has it for texts in a national character set. All are UTF-8 here.
            'n', 'N' => if (std.mem.startsWith(u8, self.source[start + 1 ..], "'")) {
                self.pos += 1;
                return self.scanString();
            },
            '"' => return self.scanQuotedIdentifier(),
            else => {},
        }

        if (isDigit(ch)) {
            const base = cast.baseOf(self.source[self.pos..]) orelse return self.scanNumber();
            return self.scanNumberOf(base);
        }

        // Blob literal: X'...' or x'...'
        if ((ch == 'X' or ch == 'x') and self.pos + 1 < self.source.len and
            self.source[self.pos + 1] == '\'')
        {
            return self.scanBlobLiteral();
        }

        if ((ch == 'B' or ch == 'b') and self.pos + 1 < self.source.len and
            self.source[self.pos + 1] == '\'')
        {
            return self.scanBitLiteral();
        }

        // Identifiers and keywords
        if (isIdentStart(ch)) {
            return self.scanIdentifierOrKeyword();
        }

        // Unknown character
        self.pos += 1;
        return .{ .type = .invalid, .start = start, .len = 1 };
    }

    /// Collect all tokens into a slice (caller owns memory)
    pub fn tokenize(self: *Tokenizer, allocator: std.mem.Allocator) ![]Token {
        var tokens: std.ArrayListUnmanaged(Token) = .empty;
        errdefer tokens.deinit(allocator);

        while (true) {
            const tok = self.next();
            try tokens.append(allocator, tok);
            if (tok.type == .eof) break;
        }

        return tokens.toOwnedSlice(allocator);
    }

    // --- Private scanning methods ---

    fn beginsComment(text: []const u8) bool {
        return std.mem.startsWith(u8, text, "/*");
    }

    fn trigramOperator(self: *Tokenizer) ?Token {
        const start = self.pos;
        const sign = trigram_function.signAt(self.source[start..]) orelse return null;
        self.pos += @intCast(sign.len);
        return .{ .type = .trigram_operator, .start = start, .len = @intCast(sign.len) };
    }

    fn rangeOperator(self: *Tokenizer) ?Token {
        const start = self.pos;
        const sign = range_function.signAt(self.source[start..]) orelse return null;
        self.pos += @intCast(sign.len);
        return .{ .type = .range_operator, .start = start, .len = @intCast(sign.len) };
    }

    /// `<<` or `>>`, or one of them with `=` behind it.
    fn shiftOr(self: *Tokenizer, shift: TokenType, start: u32) Token {
        if (self.pos == self.source.len or self.source[self.pos] != '=') {
            return .{ .type = shift, .start = start, .len = 2 };
        }
        self.pos += 1;
        return .{ .type = .network_operator, .start = start, .len = 3 };
    }

    fn singleChar(self: *Tokenizer, token_type: TokenType) Token {
        const start = self.pos;
        self.pos += 1;
        return .{ .type = token_type, .start = start, .len = 1 };
    }

    /// Gives the start of a block comment that has no end. All that follows would be left out.
    fn skipWhitespaceAndComments(self: *Tokenizer) ?u32 {
        while (self.pos < self.source.len) {
            const ch = self.source[self.pos];
            if (ch == ' ' or ch == '\t' or ch == '\n' or ch == '\r') {
                self.pos += 1;
                continue;
            }
            // Line comment: -- ...
            if (ch == '-' and self.pos + 1 < self.source.len and self.source[self.pos + 1] == '-') {
                self.pos += 2;
                while (self.pos < self.source.len and self.source[self.pos] != '\n') {
                    self.pos += 1;
                }
                continue;
            }
            // Block comment: /* ... */
            if (ch == '/' and self.pos + 1 < self.source.len and self.source[self.pos + 1] == '*') {
                const start = self.pos;
                self.pos += 2;
                var depth: u32 = 1;
                while (self.pos + 1 < self.source.len and depth > 0) {
                    if (self.source[self.pos] == '/' and self.source[self.pos + 1] == '*') {
                        depth += 1;
                        self.pos += 2;
                    } else if (self.source[self.pos] == '*' and self.source[self.pos + 1] == '/') {
                        depth -= 1;
                        self.pos += 2;
                    } else {
                        self.pos += 1;
                    }
                }
                if (depth > 0) {
                    self.pos = @intCast(self.source.len);
                    return start;
                }
                continue;
            }
            break;
        }
        return null;
    }

    fn scanString(self: *Tokenizer) Token {
        const start = self.pos;
        self.pos += 1; // skip opening '

        while (self.pos < self.source.len) {
            if (self.source[self.pos] == '\'') {
                self.pos += 1;
                // Escaped quote: '' → literal '
                if (self.pos < self.source.len and self.source[self.pos] == '\'') {
                    self.pos += 1;
                    continue;
                }
                if (self.goesOn()) continue;
                return .{ .type = .string_literal, .start = start, .len = self.pos - start };
            }
            self.pos += 1;
        }

        // Unterminated string
        return .{ .type = .invalid, .start = start, .len = self.pos - start };
    }

    /// Whether the literal that ended here goes on in a later line. If so, goes to that part.
    fn goesOn(self: *Tokenizer) bool {
        self.pos += @intCast(continuation(self.source[self.pos..]) orelse return false);
        return true;
    }

    /// `E'...'`, where a backslash takes away the meaning of the quote after it.
    fn scanEscapeString(self: *Tokenizer) Token {
        const start = self.pos;
        self.pos += 2; // Skip E'
        while (self.pos < self.source.len) {
            const rest = self.source[self.pos..];
            if (rest[0] == '\\' or std.mem.startsWith(u8, rest, "''")) {
                self.pos += @intCast(@min(2, rest.len));
                continue;
            }
            self.pos += 1;
            if (rest[0] == '\'' and !self.goesOn()) {
                return .{ .type = .string_literal, .start = start, .len = self.pos - start };
            }
        }
        return .{ .type = .invalid, .start = start, .len = self.pos - start };
    }

    /// The `$tag$` or `$$` that stands here, if one does.
    fn dollarTag(self: *const Tokenizer) ?[]const u8 {
        const rest = self.source[self.pos..];
        assert(rest[0] == '$');
        for (rest[1..], 1..) |byte, i| {
            if (byte == '$') return rest[0 .. i + 1];
            const is_name = if (i == 1) isIdentStart(byte) else isIdentStart(byte) or isDigit(byte);
            if (!is_name) return null;
        }
        return null;
    }

    /// `$$...$$`, where each character stands for itself.
    fn scanDollarString(self: *Tokenizer, tag: []const u8) Token {
        const start = self.pos;
        const inner: u32 = @intCast(start + tag.len);
        const end = std.mem.findPos(u8, self.source, inner, tag);
        self.pos = @intCast(if (end) |at| at + tag.len else self.source.len);
        const token_type: TokenType = if (end == null) .invalid else .string_literal;
        return .{ .type = token_type, .start = start, .len = self.pos - start };
    }

    fn scanQuotedIdentifier(self: *Tokenizer) Token {
        const start = self.pos;
        self.pos += 1; // skip opening "

        while (self.pos < self.source.len) {
            if (self.source[self.pos] == '"') {
                self.pos += 1;
                // Escaped quote: "" → literal "
                if (self.pos < self.source.len and self.source[self.pos] == '"') {
                    self.pos += 1;
                    continue;
                }
                return .{ .type = .quoted_identifier, .start = start, .len = self.pos - start };
            }
            self.pos += 1;
        }

        // Unterminated quoted identifier
        return .{ .type = .invalid, .start = start, .len = self.pos - start };
    }

    fn scanNumber(self: *Tokenizer) Token {
        const start = self.pos;
        self.skipDigits(10);
        var is_float = false;
        if (self.pos < self.source.len and self.source[self.pos] == '.') {
            is_float = true;
            self.pos += 1;
            self.skipDigits(10);
        }
        if (self.pos < self.source.len and std.ascii.toLower(self.source[self.pos]) == 'e') {
            is_float = true;
            self.pos += 1;
            const has_sign = self.pos < self.source.len and
                (self.source[self.pos] == '+' or self.source[self.pos] == '-');
            if (has_sign) self.pos += 1;
            if (self.pos >= self.source.len or !isDigit(self.source[self.pos])) {
                return .{ .type = .invalid, .start = start, .len = self.pos - start };
            }
            self.skipDigits(10);
        }
        return self.endNumber(start, if (is_float) .float_literal else .integer_literal);
    }

    /// Skips digits, and a `_` between two of them.
    fn skipDigits(self: *Tokenizer, base: u8) void {
        while (self.pos < self.source.len) : (self.pos += 1) {
            const rest = self.source[self.pos..];
            const is_gap = rest.len > 1 and rest[0] == '_' and self.source[self.pos - 1] != '.';
            const digit = if (is_gap) rest[1] else rest[0];
            _ = std.fmt.charToDigit(digit, base) catch return;
        }
    }

    /// A name right after a number is a mistake, and no alias for the number.
    fn endNumber(self: *Tokenizer, start: u32, token_type: TokenType) Token {
        const is_whole = self.pos >= self.source.len or !isIdentStart(self.source[self.pos]);
        if (!is_whole) _ = self.scanIdentifierOrKeyword();
        const found: TokenType = if (is_whole) token_type else .invalid;
        return .{ .type = found, .start = start, .len = self.pos - start };
    }

    /// `0x1f`, `0o17` or `0b11`.
    fn scanNumberOf(self: *Tokenizer, base: u8) Token {
        const start = self.pos;
        self.pos += 2;
        const digits_start = self.pos;
        self.skipDigits(base);
        const has_digits = self.pos > digits_start;
        const is_whole = self.pos >= self.source.len or !isIdentCont(self.source[self.pos]);
        if (!is_whole) _ = self.scanIdentifierOrKeyword();
        const found: TokenType = if (has_digits and is_whole) .integer_literal else .invalid;
        return .{ .type = found, .start = start, .len = self.pos - start };
    }

    fn scanBlobLiteral(self: *Tokenizer) Token {
        const start = self.pos;
        self.pos += 2; // skip X'

        while (self.pos < self.source.len and self.source[self.pos] != '\'') {
            if (!isHexDigit(self.source[self.pos])) {
                // Invalid character in blob literal
                while (self.pos < self.source.len and self.source[self.pos] != '\'') {
                    self.pos += 1;
                }
                if (self.pos < self.source.len) self.pos += 1;
                return .{ .type = .invalid, .start = start, .len = self.pos - start };
            }
            self.pos += 1;
        }

        if (self.pos >= self.source.len) {
            return .{ .type = .invalid, .start = start, .len = self.pos - start };
        }

        self.pos += 1; // skip closing '
        return .{ .type = .blob_literal, .start = start, .len = self.pos - start };
    }

    /// `B'0101'`. The parser says which character is no digit.
    fn scanBitLiteral(self: *Tokenizer) Token {
        const start = self.pos;
        const rest = self.source[start + 2 ..];
        const length = std.mem.findScalar(u8, rest, '\'');
        self.pos += @intCast(2 + if (length) |found| found + 1 else rest.len);
        const token_type: TokenType = if (length == null) .invalid else .bit_literal;
        return .{ .type = token_type, .start = start, .len = self.pos - start };
    }

    fn scanIdentifierOrKeyword(self: *Tokenizer) Token {
        const start = self.pos;
        self.pos += 1;
        while (self.pos < self.source.len and isIdentCont(self.source[self.pos])) {
            self.pos += 1;
        }
        const len = self.pos - start;
        const text = self.source[start..][0..len];

        const kw = lookupKeyword(text);
        return .{ .type = kw orelse .identifier, .start = start, .len = len };
    }

    // --- Character classification ---

    fn isDigit(ch: u8) bool {
        return ch >= '0' and ch <= '9';
    }

    fn isHexDigit(ch: u8) bool {
        return (ch >= '0' and ch <= '9') or
            (ch >= 'a' and ch <= 'f') or
            (ch >= 'A' and ch <= 'F');
    }

    /// The bytes of a character that is not ASCII are part of a name, as in PostgreSQL.
    fn isIdentStart(ch: u8) bool {
        return std.ascii.isAlphabetic(ch) or ch == '_' or ch >= 0x80;
    }

    fn isIdentCont(ch: u8) bool {
        return isIdentStart(ch) or isDigit(ch) or ch == '$';
    }
};

/// Whether a name has to stand in quotes, because it means something else without them.
pub fn isKeyword(name: []const u8) bool {
    return lookupKeyword(name) != null;
}

/// Case-insensitive keyword lookup
fn lookupKeyword(text: []const u8) ?TokenType {
    // Convert to lowercase for comparison (stack buffer, max keyword length 12)
    var lower: [16]u8 = undefined;
    if (text.len > lower.len) return null;

    for (text, 0..) |ch, i| {
        lower[i] = if (ch >= 'A' and ch <= 'Z') ch + 32 else ch;
    }
    const key = lower[0..text.len];

    const map = std.StaticStringMap(TokenType).initComptime(.{
        // DDL
        .{ "copy", .kw_copy },
        .{ "create", .kw_create },
        .{ "table", .kw_table },
        .{ "drop", .kw_drop },
        .{ "index", .kw_index },
        .{ "database", .kw_database },
        .{ "alter", .kw_alter },
        .{ "add", .kw_add },
        .{ "column", .kw_column },
        .{ "rename", .kw_rename },
        .{ "to", .kw_to },
        .{ "if", .kw_if },
        .{ "exists", .kw_exists },
        .{ "primary", .kw_primary },
        .{ "key", .kw_key },
        .{ "unique", .kw_unique },
        .{ "not", .kw_not },
        .{ "null", .kw_null },
        .{ "default", .kw_default },
        .{ "check", .kw_check },
        .{ "foreign", .kw_foreign },
        .{ "references", .kw_references },
        .{ "autoincrement", .kw_autoincrement },
        .{ "constraint", .kw_constraint },
        .{ "cascade", .kw_cascade },
        .{ "restrict", .kw_restrict },
        .{ "set", .kw_set },
        .{ "action", .kw_action },
        .{ "no", .kw_no },
        .{ "on", .kw_on },
        .{ "delete", .kw_delete },
        .{ "update", .kw_update },
        .{ "without", .kw_without },
        .{ "rowid", .kw_rowid },
        .{ "strict", .kw_strict },
        .{ "temp", .kw_temp },
        .{ "temporary", .kw_temporary },
        .{ "view", .kw_view },
        .{ "replace", .kw_replace },
        .{ "with", .kw_with },
        .{ "option", .kw_option },
        .{ "admin", .kw_admin },
        .{ "recursive", .kw_recursive },
        .{ "materialized", .kw_materialized },
        .{ "local", .kw_local },
        .{ "cascaded", .kw_cascaded },
        .{ "type", .kw_type },
        .{ "enum", .kw_enum },
        .{ "domain", .kw_domain },
        .{ "function", .kw_function },
        .{ "returns", .kw_returns },
        .{ "return", .kw_return },
        .{ "returning", .kw_returning },
        .{ "language", .kw_language },
        .{ "immutable", .kw_immutable },
        .{ "stable", .kw_stable },
        .{ "volatile", .kw_volatile },
        .{ "setof", .kw_setof },
        .{ "loop", .kw_loop },
        .{ "while", .kw_while },
        .{ "for", .kw_for },
        .{ "exception", .kw_exception },
        .{ "raise", .kw_raise },
        .{ "trigger", .kw_trigger },
        .{ "before", .kw_before },
        .{ "after", .kw_after },
        .{ "instead", .kw_instead },
        .{ "of", .kw_of },
        .{ "each", .kw_each },
        .{ "statement", .kw_statement },
        .{ "old", .kw_old },
        .{ "new", .kw_new },
        .{ "enable", .kw_enable },
        .{ "disable", .kw_disable },
        .{ "truncate", .kw_truncate },
        .{ "role", .kw_role },
        .{ "login", .kw_login },
        .{ "nologin", .kw_nologin },
        .{ "superuser", .kw_superuser },
        .{ "nosuperuser", .kw_nosuperuser },
        .{ "createdb", .kw_createdb },
        .{ "nocreatedb", .kw_nocreatedb },
        .{ "createrole", .kw_createrole },
        .{ "nocreaterole", .kw_nocreaterole },
        .{ "inherit", .kw_inherit },
        .{ "noinherit", .kw_noinherit },
        .{ "password", .kw_password },
        .{ "valid", .kw_valid },
        .{ "until", .kw_until },
        .{ "grant", .kw_grant },
        .{ "revoke", .kw_revoke },
        .{ "privileges", .kw_privileges },
        .{ "policy", .kw_policy },
        .{ "security", .kw_security },
        .{ "level", .kw_level },
        .{ "permissive", .kw_permissive },
        .{ "restrictive", .kw_restrictive },
        .{ "force", .kw_force },
        .{ "using", .kw_using },
        .{ "include", .kw_include },
        // DML
        .{ "select", .kw_select },
        .{ "from", .kw_from },
        .{ "where", .kw_where },
        .{ "insert", .kw_insert },
        .{ "into", .kw_into },
        .{ "values", .kw_values },
        .{ "as", .kw_as },
        .{ "and", .kw_and },
        .{ "or", .kw_or },
        .{ "in", .kw_in },
        .{ "between", .kw_between },
        .{ "is", .kw_is },
        .{ "like", .kw_like },
        .{ "ilike", .kw_ilike },
        .{ "glob", .kw_glob },
        .{ "similar", .kw_similar },
        .{ "order", .kw_order },
        .{ "by", .kw_by },
        .{ "asc", .kw_asc },
        .{ "desc", .kw_desc },
        .{ "limit", .kw_limit },
        .{ "offset", .kw_offset },
        .{ "group", .kw_group },
        .{ "having", .kw_having },
        .{ "distinct", .kw_distinct },
        .{ "rollup", .kw_rollup },
        .{ "cube", .kw_cube },
        .{ "grouping", .kw_grouping },
        .{ "sets", .kw_sets },
        .{ "all", .kw_all },
        .{ "any", .kw_any },
        .{ "union", .kw_union },
        .{ "except", .kw_except },
        .{ "intersect", .kw_intersect },
        .{ "join", .kw_join },
        .{ "inner", .kw_inner },
        .{ "left", .kw_left },
        .{ "right", .kw_right },
        .{ "full", .kw_full },
        .{ "outer", .kw_outer },
        .{ "cross", .kw_cross },
        .{ "natural", .kw_natural },
        .{ "lateral", .kw_lateral },
        .{ "tablesample", .kw_tablesample },
        .{ "case", .kw_case },
        .{ "when", .kw_when },
        .{ "then", .kw_then },
        .{ "else", .kw_else },
        .{ "end", .kw_end },
        .{ "cast", .kw_cast },
        .{ "merge", .kw_merge },
        .{ "matched", .kw_matched },
        .{ "source", .kw_source },
        .{ "target", .kw_target },
        .{ "cycle", .kw_cycle },
        // Aggregates
        .{ "count", .kw_count },
        .{ "sum", .kw_sum },
        .{ "avg", .kw_avg },
        .{ "min", .kw_min },
        .{ "max", .kw_max },
        // Window functions
        .{ "over", .kw_over },
        .{ "partition", .kw_partition },
        .{ "filter", .kw_filter },
        .{ "rows", .kw_rows },
        .{ "range", .kw_range },
        .{ "groups", .kw_groups },
        .{ "within", .kw_within },
        .{ "unbounded", .kw_unbounded },
        .{ "preceding", .kw_preceding },
        .{ "following", .kw_following },
        .{ "current", .kw_current },
        .{ "row", .kw_row },
        .{ "window", .kw_window },
        .{ "row_number", .kw_row_number },
        .{ "rank", .kw_rank },
        .{ "dense_rank", .kw_dense_rank },
        .{ "ntile", .kw_ntile },
        .{ "lag", .kw_lag },
        .{ "lead", .kw_lead },
        .{ "first_value", .kw_first_value },
        .{ "last_value", .kw_last_value },
        .{ "nth_value", .kw_nth_value },
        .{ "percent_rank", .kw_percent_rank },
        .{ "cume_dist", .kw_cume_dist },
        // Transaction
        .{ "begin", .kw_begin },
        .{ "commit", .kw_commit },
        .{ "rollback", .kw_rollback },
        .{ "savepoint", .kw_savepoint },
        .{ "release", .kw_release },
        .{ "transaction", .kw_transaction },
        .{ "deferred", .kw_deferred },
        .{ "immediate", .kw_immediate },
        .{ "exclusive", .kw_exclusive },
        .{ "isolation", .kw_isolation },
        .{ "read", .kw_read },
        .{ "committed", .kw_committed },
        .{ "repeatable", .kw_repeatable },
        .{ "serializable", .kw_serializable },
        // Utility
        .{ "explain", .kw_explain },
        .{ "analyze", .kw_analyze },
        .{ "pragma", .kw_pragma },
        .{ "vacuum", .kw_vacuum },
        .{ "reindex", .kw_reindex },
        .{ "show", .kw_show },
        .{ "reset", .kw_reset },
        .{ "conflict", .kw_conflict },
        .{ "do", .kw_do },
        .{ "nothing", .kw_nothing },
        .{ "excluded", .kw_excluded },
        .{ "exclude", .kw_exclude },
        .{ "others", .kw_others },
        // Types
        .{ "integer", .kw_integer },
        .{ "int", .kw_int },
        .{ "real", .kw_real },
        .{ "text", .kw_text },
        .{ "blob", .kw_blob },
        .{ "boolean", .kw_boolean },
        .{ "varchar", .kw_varchar },
        .{ "date", .kw_date },
        .{ "time", .kw_time },
        .{ "timestamp", .kw_timestamp },
        .{ "interval", .kw_interval },
        .{ "numeric", .kw_numeric },
        .{ "decimal", .kw_decimal },
        .{ "uuid", .kw_uuid },
        .{ "serial", .kw_serial },
        .{ "bigserial", .kw_bigserial },
        .{ "array", .kw_array },
        .{ "json", .kw_json },
        .{ "jsonb", .kw_jsonb },
        .{ "tsvector", .kw_tsvector },
        .{ "tsquery", .kw_tsquery },
        // Values
        .{ "share", .kw_share },
        .{ "nowait", .kw_nowait },
        .{ "skip", .kw_skip },
        .{ "locked", .kw_locked },
        .{ "true", .kw_true },
        .{ "false", .kw_false },
    });

    return map.get(key);
}

// ============================================================
// Tests
// ============================================================

fn expectTokens(source: []const u8, expected: []const TokenType) !void {
    var tokenizer = Tokenizer.init(source);
    for (expected) |exp| {
        const tok = tokenizer.next();
        try std.testing.expectEqual(exp, tok.type);
    }
    const eof = tokenizer.next();
    try std.testing.expectEqual(TokenType.eof, eof.type);
}

fn expectSingleToken(
    source: []const u8,
    expected_type: TokenType,
    expected_lexeme: []const u8,
) !void {
    var tokenizer = Tokenizer.init(source);
    const tok = tokenizer.next();
    try std.testing.expectEqual(expected_type, tok.type);
    try std.testing.expectEqualStrings(expected_lexeme, tok.lexeme(source));
    try std.testing.expectEqual(TokenType.eof, tokenizer.next().type);
}

test "empty input" {
    var tokenizer = Tokenizer.init("");
    const tok = tokenizer.next();
    try std.testing.expectEqual(TokenType.eof, tok.type);
}

test "whitespace only" {
    var tokenizer = Tokenizer.init("   \t\n\r  ");
    const tok = tokenizer.next();
    try std.testing.expectEqual(TokenType.eof, tok.type);
}

test "single punctuation" {
    try expectSingleToken("(", .left_paren, "(");
    try expectSingleToken(")", .right_paren, ")");
    try expectSingleToken(",", .comma, ",");
    try expectSingleToken(";", .semicolon, ";");
    try expectSingleToken(".", .dot, ".");
}

test "arithmetic operators" {
    try expectSingleToken("+", .plus, "+");
    try expectSingleToken("-", .minus, "-");
    try expectSingleToken("*", .star, "*");
    try expectSingleToken("/", .slash, "/");
    try expectSingleToken("%", .percent, "%");
}

test "comparison operators" {
    try expectSingleToken("=", .equals, "=");
    try expectSingleToken("==", .equals, "==");
    try expectSingleToken("!=", .not_equals, "!=");
    try expectSingleToken("<>", .not_equals, "<>");
    try expectSingleToken("<", .less_than, "<");
    try expectSingleToken(">", .greater_than, ">");
    try expectSingleToken("<=", .less_than_or_equal, "<=");
    try expectSingleToken(">=", .greater_than_or_equal, ">=");
}

test "bitwise and shift operators" {
    try expectSingleToken("&", .bitwise_and, "&");
    try expectSingleToken("|", .bitwise_or, "|");
    try expectSingleToken("~", .bitwise_not, "~");
    try expectSingleToken("<<", .left_shift, "<<");
    try expectSingleToken(">>", .right_shift, ">>");
    try expectSingleToken("||", .concat, "||");
}

test "integer literals" {
    try expectSingleToken("0", .integer_literal, "0");
    try expectSingleToken("42", .integer_literal, "42");
    try expectSingleToken("1234567890", .integer_literal, "1234567890");
}

test "float literals" {
    try expectSingleToken("3.14", .float_literal, "3.14");
    try expectSingleToken(".5", .float_literal, ".5");
    try expectSingleToken("1.", .float_literal, "1.");
    try expectSingleToken("1e10", .float_literal, "1e10");
    try expectSingleToken("1.5e-3", .float_literal, "1.5e-3");
    try expectSingleToken("2E+4", .float_literal, "2E+4");
}

test "hex integer" {
    try expectSingleToken("0xFF", .integer_literal, "0xFF");
    try expectSingleToken("0x1a2B", .integer_literal, "0x1a2B");
}

test "string literals" {
    try expectSingleToken("'hello'", .string_literal, "'hello'");
    try expectSingleToken("''", .string_literal, "''");
    try expectSingleToken("'it''s'", .string_literal, "'it''s'");
}

test "a string literal and its text" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const cases = [_][2][]const u8{
        .{ "''", "" },
        .{ "'hello'", "hello" },
        .{ "'it''s'", "it's" },
        .{ "''''", "'" },
        .{ "''''''", "''" },
        .{ "'''a'''", "'a'" },
    };
    for (cases) |case| {
        const literal, const text = case;
        try std.testing.expectEqualStrings(text, try unquoteString(arena.allocator(), literal));
        try std.testing.expectEqualStrings(literal, try quoteString(arena.allocator(), text));
    }
}

test "the escapes of a string literal" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const cases = [_]struct { []const u8, UnquoteError![]const u8 }{
        .{ "E''", "" },
        .{ "e'it\\'s it''s'", "it's it's" },
        .{ "E'\\b\\f\\n\\r\\t\\\\\\q'", "\x08\x0c\n\r\t\\q" },
        .{ "E'\\101\\1018\\7'", "AA8\x07" },
        .{ "E'\\x41\\x4\\xz\\x'", "A\x04xzx" },
        .{ "E'\\u0041\\uAC00\\U0001F600\\uD83D\\uDE00'", "A가😀😀" },
        .{ "E'\\xEA\\xB0\\x80'", "가" },
        .{ "E'\\u004'", error.InvalidEscape },
        .{ "E'\\uD83D'", error.InvalidEscape },
        .{ "E'\\uD83Dabcdef'", error.InvalidEscape },
        .{ "E'\\uDE00'", error.InvalidEscape },
        .{ "E'\\U00110000'", error.InvalidEscape },
        .{ "E'\\xEA'", error.InvalidText },
        .{ "E'\\0'", error.InvalidText },
        .{ "'a'\n'b'", "ab" },
        .{ "'it''s'  -- it's\n\t'''one'\r\n ''", "it's'one" },
        .{ "E'\\n'\n'\\t''\\''", "\n\t''" },
        .{ "$$$$", "" },
        .{ "$$it's \\n$$", "it's \\n" },
        .{ "$a$ $$ $a$", " $$ " },
    };
    for (cases) |case| {
        const literal, const expected = case;
        errdefer std.log.err("{s}", .{literal});
        try expectSingleToken(literal, .string_literal, literal);
        const text = unquoteString(arena.allocator(), literal);
        if (expected) |wanted| {
            try std.testing.expectEqualStrings(wanted, try text);
        } else |err| try std.testing.expectError(err, text);
    }
}

fn expectStatements(text: []const u8, expected: []const []const u8, rest: []const u8) !void {
    var statements = StatementIterator.init(text);
    for (expected) |statement| {
        try std.testing.expectEqualStrings(statement, statements.next() orelse "(none)");
    }
    try std.testing.expectEqual(null, statements.next());
    try std.testing.expectEqualStrings(rest, statements.rest());
    if (rest.len > 0) try std.testing.expectEqualStrings(rest, statements.last().?);
    try std.testing.expectEqual(null, statements.last());
    try std.testing.expectEqual(null, statements.next());
}

test "StatementIterator" {
    try expectStatements("", &.{}, "");
    try expectStatements(" ;; -- a;\n ; /* b; */ ", &.{}, "");
    try expectStatements("a; b;c", &.{ "a;", "b;" }, "c");
    try expectStatements("a ';' \";\" x'41;' ; b", &.{"a ';' \";\" x'41;' ;"}, "b");
    try expectStatements("a 'it'';s';", &.{"a 'it'';s';"}, "");
    try expectStatements("-- c;\n a -- d;\n ; -- e", &.{"a -- d;\n ;"}, "");
    // What has no end yet: a reader waits for more text.
    try expectStatements("a; b ';\n", &.{"a;"}, "b ';\n");
    try expectStatements("a; /* b; ", &.{"a;"}, "/* b; ");
}

test "the semicolons in the body of a routine belong to it" {
    const body = "BEGIN ATOMIC SELECT CASE 1 WHEN 1 THEN 2 END; SELECT 3; END;";
    try expectStatements(
        "CREATE FUNCTION f() " ++ body ++ " CREATE or replace FUNCTION g() " ++ body ++ " b; c",
        &.{ "CREATE FUNCTION f() " ++ body, "CREATE or replace FUNCTION g() " ++ body, "b;" },
        "c",
    );
    const open = "CREATE FUNCTION f() BEGIN a; END";
    try expectStatements(open, &.{}, open);
    const table = "CREATE TABLE begin (a);";
    try expectStatements("BEGIN; " ++ table ++ table, &.{ "BEGIN;", table, table }, "");
}

test "the semicolons in a text belong to it" {
    try expectStatements(
        "SELECT E'a\\';b';SELECT $$a;b$$; SELECT $x$;$$;$x$;SELECT $x$a;$y$;",
        &.{ "SELECT E'a\\';b';", "SELECT $$a;b$$;", "SELECT $x$;$$;$x$;" },
        "SELECT $x$a;$y$;",
    );
}

test "names and numbers that end where the next one begins" {
    try expectTokens("a::int[1]", &.{
        .identifier,      .type_cast,     .kw_int, .left_bracket,
        .integer_literal, .right_bracket,
    });
    try expectTokens("a:b", &.{ .identifier, .invalid, .identifier });
    try expectTokens("이름 a$1 $1 $b", &.{
        .identifier, .identifier, .numbered_placeholder, .invalid, .identifier,
    });
    try expectTokens("1_000 1_0.2_5e1_0 0xF_F", &.{
        .integer_literal, .float_literal, .integer_literal,
    });
    for ([_][]const u8{ "1a", "1_", "1__0", "1_000abc", "1.5x", "1._5", "1e5f" }) |text| {
        try expectSingleToken(text, .invalid, text);
    }
    for ([_][]const u8{ "0xg", "0b2", "0o8", "0x" }) |text| {
        try expectSingleToken(text, .invalid, text);
    }
}

test "a comment without an end is not left out" {
    var tokenizer = Tokenizer.init("a /* b");
    try std.testing.expectEqual(TokenType.identifier, tokenizer.next().type);
    try std.testing.expectEqual(TokenType.invalid, tokenizer.next().type);
    try std.testing.expectEqual(TokenType.eof, tokenizer.next().type);
}

test "unterminated string" {
    try expectSingleToken("'hello", .invalid, "'hello");
}

test "blob literals" {
    try expectSingleToken("X'FF'", .blob_literal, "X'FF'");
    try expectSingleToken("x'0123456789abcdef'", .blob_literal, "x'0123456789abcdef'");
    try expectSingleToken("b'0102' ", .bit_literal, "b'0102'");
    try expectSingleToken("B'01", .invalid, "B'01");
}

test "quoted identifiers" {
    try expectSingleToken("\"my column\"", .quoted_identifier, "\"my column\"");
    try expectSingleToken("\"has\"\"quotes\"", .quoted_identifier, "\"has\"\"quotes\"");
}

test "identifiers" {
    try expectSingleToken("foo", .identifier, "foo");
    try expectSingleToken("_bar", .identifier, "_bar");
    try expectSingleToken("table1", .identifier, "table1");
}

test "keywords case insensitive" {
    try expectSingleToken("SELECT", .kw_select, "SELECT");
    try expectSingleToken("select", .kw_select, "select");
    try expectSingleToken("Select", .kw_select, "Select");
    try expectSingleToken("INSERT", .kw_insert, "INSERT");
    try expectSingleToken("CREATE", .kw_create, "CREATE");
    try expectSingleToken("TABLE", .kw_table, "TABLE");
}

test "all DDL keywords" {
    try expectSingleToken("create", .kw_create, "create");
    try expectSingleToken("table", .kw_table, "table");
    try expectSingleToken("drop", .kw_drop, "drop");
    try expectSingleToken("index", .kw_index, "index");
    try expectSingleToken("alter", .kw_alter, "alter");
    try expectSingleToken("primary", .kw_primary, "primary");
    try expectSingleToken("key", .kw_key, "key");
    try expectSingleToken("unique", .kw_unique, "unique");
    try expectSingleToken("not", .kw_not, "not");
    try expectSingleToken("null", .kw_null, "null");
    try expectSingleToken("default", .kw_default, "default");
    try expectSingleToken("foreign", .kw_foreign, "foreign");
    try expectSingleToken("references", .kw_references, "references");
    try expectSingleToken("autoincrement", .kw_autoincrement, "autoincrement");
}

test "all DML keywords" {
    try expectSingleToken("select", .kw_select, "select");
    try expectSingleToken("from", .kw_from, "from");
    try expectSingleToken("where", .kw_where, "where");
    try expectSingleToken("insert", .kw_insert, "insert");
    try expectSingleToken("into", .kw_into, "into");
    try expectSingleToken("values", .kw_values, "values");
    try expectSingleToken("and", .kw_and, "and");
    try expectSingleToken("or", .kw_or, "or");
    try expectSingleToken("order", .kw_order, "order");
    try expectSingleToken("by", .kw_by, "by");
    try expectSingleToken("join", .kw_join, "join");
    try expectSingleToken("inner", .kw_inner, "inner");
    try expectSingleToken("left", .kw_left, "left");
    try expectSingleToken("group", .kw_group, "group");
    try expectSingleToken("having", .kw_having, "having");
    try expectSingleToken("distinct", .kw_distinct, "distinct");
    try expectSingleToken("limit", .kw_limit, "limit");
    try expectSingleToken("offset", .kw_offset, "offset");
}

test "aggregate keywords" {
    try expectSingleToken("count", .kw_count, "count");
    try expectSingleToken("sum", .kw_sum, "sum");
    try expectSingleToken("avg", .kw_avg, "avg");
    try expectSingleToken("min", .kw_min, "min");
    try expectSingleToken("max", .kw_max, "max");
}

test "transaction keywords" {
    try expectSingleToken("begin", .kw_begin, "begin");
    try expectSingleToken("commit", .kw_commit, "commit");
    try expectSingleToken("rollback", .kw_rollback, "rollback");
    try expectSingleToken("savepoint", .kw_savepoint, "savepoint");
    try expectSingleToken("release", .kw_release, "release");
    try expectSingleToken("transaction", .kw_transaction, "transaction");
}

test "type keywords" {
    try expectSingleToken("integer", .kw_integer, "integer");
    try expectSingleToken("int", .kw_int, "int");
    try expectSingleToken("real", .kw_real, "real");
    try expectSingleToken("text", .kw_text, "text");
    try expectSingleToken("blob", .kw_blob, "blob");
    try expectSingleToken("boolean", .kw_boolean, "boolean");
    try expectSingleToken("varchar", .kw_varchar, "varchar");
}

test "value keywords" {
    try expectSingleToken("true", .kw_true, "true");
    try expectSingleToken("false", .kw_false, "false");
}

test "function keywords" {
    try expectSingleToken("function", .kw_function, "function");
    try expectSingleToken("returns", .kw_returns, "returns");
    try expectSingleToken("return", .kw_return, "return");
    try expectSingleToken("returning", .kw_returning, "returning");
    try expectSingleToken("language", .kw_language, "language");
    try expectSingleToken("immutable", .kw_immutable, "immutable");
    try expectSingleToken("stable", .kw_stable, "stable");
    try expectSingleToken("volatile", .kw_volatile, "volatile");
    try expectSingleToken("setof", .kw_setof, "setof");
    try expectSingleToken("loop", .kw_loop, "loop");
    try expectSingleToken("while", .kw_while, "while");
    try expectSingleToken("for", .kw_for, "for");
    try expectSingleToken("exception", .kw_exception, "exception");
    try expectSingleToken("raise", .kw_raise, "raise");
}

test "line comments" {
    try expectTokens("-- this is a comment", &.{});
    try expectTokens("42 -- comment\n 7", &.{ .integer_literal, .integer_literal });
}

test "block comments" {
    try expectTokens("/* comment */", &.{});
    try expectTokens("42 /* comment */ 7", &.{ .integer_literal, .integer_literal });
}

test "nested block comments" {
    try expectTokens("/* outer /* inner */ still comment */", &.{});
}

test "simple SELECT statement" {
    const sql = "SELECT id, name FROM users WHERE age > 18;";
    try expectTokens(sql, &.{
        .kw_select,  .identifier, .comma,      .identifier,   .kw_from,
        .identifier, .kw_where,   .identifier, .greater_than, .integer_literal,
        .semicolon,
    });
}

test "CREATE TABLE statement" {
    const sql = "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL);";
    try expectTokens(sql, &.{
        .kw_create,  .kw_table,   .identifier, .left_paren,  .identifier,
        .kw_integer, .kw_primary, .kw_key,     .comma,       .identifier,
        .kw_text,    .kw_not,     .kw_null,    .right_paren, .semicolon,
    });
}

test "INSERT statement" {
    const sql = "INSERT INTO users (name, age) VALUES ('Alice', 30);";
    try expectTokens(sql, &.{
        .kw_insert,       .kw_into,     .identifier,     .left_paren,
        .identifier,      .comma,       .identifier,     .right_paren,
        .kw_values,       .left_paren,  .string_literal, .comma,
        .integer_literal, .right_paren, .semicolon,
    });
}

test "complex WHERE clause" {
    const sql = "SELECT * FROM t WHERE a >= 1 AND b <= 10 OR c IN (1, 2, 3)";
    try expectTokens(sql, &.{
        .kw_select,             .star,               .kw_from,
        .identifier,            .kw_where,           .identifier,
        .greater_than_or_equal, .integer_literal,    .kw_and,
        .identifier,            .less_than_or_equal, .integer_literal,
        .kw_or,                 .identifier,         .kw_in,
        .left_paren,            .integer_literal,    .comma,
        .integer_literal,       .comma,              .integer_literal,
        .right_paren,
    });
}

test "JOIN query" {
    const sql = "SELECT a.id FROM a INNER JOIN b ON a.id = b.id";
    try expectTokens(sql, &.{
        .kw_select,  .identifier, .dot,        .identifier, .kw_from,
        .identifier, .kw_inner,   .kw_join,    .identifier, .kw_on,
        .identifier, .dot,        .identifier, .equals,     .identifier,
        .dot,        .identifier,
    });
}

test "string concatenation" {
    const sql = "'hello' || ' ' || 'world'";
    try expectTokens(sql, &.{
        .string_literal, .concat, .string_literal, .concat, .string_literal,
    });
}

test "negative number expression" {
    // -5 is tokenized as minus + integer, not a negative literal
    const sql = "-5";
    try expectTokens(sql, &.{ .minus, .integer_literal });
}

test "dot-prefixed float" {
    const sql = "SELECT .5 FROM t";
    try expectTokens(sql, &.{ .kw_select, .float_literal, .kw_from, .identifier });
}

test "tokenize collects all tokens" {
    const sql = "SELECT 1;";
    var tokenizer = Tokenizer.init(sql);
    const tokens = try tokenizer.tokenize(std.testing.allocator);
    defer std.testing.allocator.free(tokens);

    try std.testing.expectEqual(@as(usize, 4), tokens.len);
    try std.testing.expectEqual(TokenType.kw_select, tokens[0].type);
    try std.testing.expectEqual(TokenType.integer_literal, tokens[1].type);
    try std.testing.expectEqual(TokenType.semicolon, tokens[2].type);
    try std.testing.expectEqual(TokenType.eof, tokens[3].type);
}

test "token lexeme" {
    const sql = "SELECT name FROM users";
    var tokenizer = Tokenizer.init(sql);

    const tok1 = tokenizer.next();
    try std.testing.expectEqualStrings("SELECT", tok1.lexeme(sql));

    const tok2 = tokenizer.next();
    try std.testing.expectEqualStrings("name", tok2.lexeme(sql));

    const tok3 = tokenizer.next();
    try std.testing.expectEqualStrings("FROM", tok3.lexeme(sql));

    const tok4 = tokenizer.next();
    try std.testing.expectEqualStrings("users", tok4.lexeme(sql));
}

test "isKeyword" {
    try std.testing.expect(TokenType.kw_select.isKeyword());
    try std.testing.expect(TokenType.kw_false.isKeyword());
    try std.testing.expect(!TokenType.identifier.isKeyword());
    try std.testing.expect(!TokenType.integer_literal.isKeyword());
    try std.testing.expect(!TokenType.eof.isKeyword());
}

test "invalid character" {
    var tokenizer = Tokenizer.init("`");
    const tok = tokenizer.next();
    try std.testing.expectEqual(TokenType.invalid, tok.type);
}

test "EXPLAIN and PRAGMA" {
    try expectSingleToken("explain", .kw_explain, "explain");
    try expectSingleToken("analyze", .kw_analyze, "analyze");
    try expectSingleToken("ANALYZE", .kw_analyze, "ANALYZE");
    try expectSingleToken("pragma", .kw_pragma, "pragma");
    try expectSingleToken("vacuum", .kw_vacuum, "vacuum");
    try expectSingleToken("show", .kw_show, "show");
    try expectSingleToken("SHOW", .kw_show, "SHOW");
    try expectSingleToken("reset", .kw_reset, "reset");
    try expectSingleToken("RESET", .kw_reset, "RESET");
}

test "VIEW and CTE keywords" {
    try expectSingleToken("view", .kw_view, "view");
    try expectSingleToken("VIEW", .kw_view, "VIEW");
    try expectSingleToken("replace", .kw_replace, "replace");
    try expectSingleToken("with", .kw_with, "with");
    try expectSingleToken("WITH", .kw_with, "WITH");
    try expectSingleToken("option", .kw_option, "option");
    try expectSingleToken("recursive", .kw_recursive, "recursive");
    try expectSingleToken("materialized", .kw_materialized, "materialized");
}

test "CASE expression tokens" {
    const sql = "CASE WHEN x = 1 THEN 'one' ELSE 'other' END";
    try expectTokens(sql, &.{
        .kw_case,         .kw_when, .identifier,     .equals,
        .integer_literal, .kw_then, .string_literal, .kw_else,
        .string_literal,  .kw_end,
    });
}

test "multiline SQL" {
    const sql =
        \\SELECT
        \\  id,
        \\  name
        \\FROM
        \\  users
        \\WHERE
        \\  active = 1
    ;
    try expectTokens(sql, &.{
        .kw_select, .identifier,      .comma,    .identifier,
        .kw_from,   .identifier,      .kw_where, .identifier,
        .equals,    .integer_literal,
    });
}

test "consecutive tokens without whitespace" {
    try expectTokens("(1+2)*3", &.{
        .left_paren,  .integer_literal, .plus,            .integer_literal,
        .right_paren, .star,            .integer_literal,
    });
}

test "bang alone is invalid" {
    try expectSingleToken("!", .invalid, "!");
}

test "invalid hex number" {
    // 0x with no digits
    var tokenizer = Tokenizer.init("0x ");
    const tok = tokenizer.next();
    try std.testing.expectEqual(TokenType.invalid, tok.type);
}

test "invalid exponent" {
    // 1e with no digits
    var tokenizer = Tokenizer.init("1e ");
    const tok = tokenizer.next();
    try std.testing.expectEqual(TokenType.invalid, tok.type);
}

test "blob literal with invalid chars" {
    var tokenizer = Tokenizer.init("X'GG'");
    const tok = tokenizer.next();
    try std.testing.expectEqual(TokenType.invalid, tok.type);
}

test "unterminated blob literal" {
    var tokenizer = Tokenizer.init("X'FF");
    const tok = tokenizer.next();
    try std.testing.expectEqual(TokenType.invalid, tok.type);
}

test "unterminated quoted identifier" {
    var tokenizer = Tokenizer.init("\"unclosed");
    const tok = tokenizer.next();
    try std.testing.expectEqual(TokenType.invalid, tok.type);
}

test "BETWEEN expression" {
    const sql = "x BETWEEN 1 AND 10";
    try expectTokens(sql, &.{
        .identifier, .kw_between, .integer_literal, .kw_and, .integer_literal,
    });
}

test "CAST expression" {
    const sql = "CAST(x AS INTEGER)";
    try expectTokens(sql, &.{
        .kw_cast, .left_paren, .identifier, .kw_as, .kw_integer, .right_paren,
    });
}

test "IS NULL / IS NOT NULL" {
    try expectTokens("x IS NULL", &.{ .identifier, .kw_is, .kw_null });
    try expectTokens("x IS NOT NULL", &.{ .identifier, .kw_is, .kw_not, .kw_null });
}

test "GROUP BY HAVING" {
    const sql = "SELECT dept, COUNT(*) FROM emp GROUP BY dept HAVING COUNT(*) > 5";
    try expectTokens(sql, &.{
        .kw_select,   .identifier,   .comma,           .kw_count,
        .left_paren,  .star,         .right_paren,     .kw_from,
        .identifier,  .kw_group,     .kw_by,           .identifier,
        .kw_having,   .kw_count,     .left_paren,      .star,
        .right_paren, .greater_than, .integer_literal,
    });
}

test "UNION ALL" {
    try expectTokens("SELECT 1 UNION ALL SELECT 2", &.{
        .kw_select, .integer_literal, .kw_union, .kw_all,
        .kw_select, .integer_literal,
    });
}

test "ORDER BY ASC DESC" {
    try expectTokens("ORDER BY a ASC, b DESC", &.{
        .kw_order, .kw_by, .identifier, .kw_asc, .comma, .identifier, .kw_desc,
    });
}

test "LIMIT OFFSET" {
    try expectTokens("LIMIT 10 OFFSET 20", &.{
        .kw_limit, .integer_literal, .kw_offset, .integer_literal,
    });
}

test "window function keywords" {
    try expectSingleToken("over", .kw_over, "over");
    try expectSingleToken("OVER", .kw_over, "OVER");
    try expectSingleToken("partition", .kw_partition, "partition");
    try expectSingleToken("rows", .kw_rows, "rows");
    try expectSingleToken("range", .kw_range, "range");
    try expectSingleToken("groups", .kw_groups, "groups");
    try expectSingleToken("unbounded", .kw_unbounded, "unbounded");
    try expectSingleToken("preceding", .kw_preceding, "preceding");
    try expectSingleToken("following", .kw_following, "following");
    try expectSingleToken("current", .kw_current, "current");
    try expectSingleToken("row", .kw_row, "row");
    try expectSingleToken("window", .kw_window, "window");
    try expectSingleToken("row_number", .kw_row_number, "row_number");
    try expectSingleToken("rank", .kw_rank, "rank");
    try expectSingleToken("dense_rank", .kw_dense_rank, "dense_rank");
    try expectSingleToken("ntile", .kw_ntile, "ntile");
    try expectSingleToken("lag", .kw_lag, "lag");
    try expectSingleToken("lead", .kw_lead, "lead");
    try expectSingleToken("first_value", .kw_first_value, "first_value");
    try expectSingleToken("last_value", .kw_last_value, "last_value");
    try expectSingleToken("nth_value", .kw_nth_value, "nth_value");
    try expectSingleToken("percent_rank", .kw_percent_rank, "percent_rank");
    try expectSingleToken("cume_dist", .kw_cume_dist, "cume_dist");
}

test "window function expression tokens" {
    const sql = "ROW_NUMBER() OVER (PARTITION BY dept ORDER BY salary DESC)";
    try expectTokens(sql, &.{
        .kw_row_number, .left_paren,   .right_paren, .kw_over,
        .left_paren,    .kw_partition, .kw_by,       .identifier,
        .kw_order,      .kw_by,        .identifier,  .kw_desc,
        .right_paren,
    });
}

test "window frame specification tokens" {
    const sql = "SUM(x) OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)";
    try expectTokens(sql, &.{
        .kw_sum,       .left_paren,   .identifier, .right_paren,
        .kw_over,      .left_paren,   .kw_rows,    .kw_between,
        .kw_unbounded, .kw_preceding, .kw_and,     .kw_current,
        .kw_row,       .right_paren,
    });
}

test "SERIAL and BIGSERIAL keywords" {
    try expectSingleToken("serial", .kw_serial, "serial");
    try expectSingleToken("bigserial", .kw_bigserial, "bigserial");
    try expectSingleToken("SERIAL", .kw_serial, "SERIAL");
    try expectSingleToken("BIGSERIAL", .kw_bigserial, "BIGSERIAL");
}

test "SERIAL in CREATE TABLE context" {
    const sql = "CREATE TABLE t (id SERIAL, name TEXT)";
    try expectTokens(sql, &.{
        .kw_create,  .kw_table,    .identifier, .left_paren,
        .identifier, .kw_serial,   .comma,      .identifier,
        .kw_text,    .right_paren,
    });
}

test "ARRAY keyword" {
    try expectSingleToken("array", .kw_array, "array");
    try expectSingleToken("ARRAY", .kw_array, "ARRAY");
}

test "array brackets" {
    try expectSingleToken("[", .left_bracket, "[");
    try expectSingleToken("]", .right_bracket, "]");
}

test "ARRAY constructor expression tokens" {
    const sql = "ARRAY[1,2,3]";
    try expectTokens(sql, &.{
        .kw_array,        .left_bracket, .integer_literal, .comma,
        .integer_literal, .comma,        .integer_literal, .right_bracket,
    });
}

test "array subscript expression tokens" {
    const sql = "col[1]";
    try expectTokens(sql, &.{
        .identifier, .left_bracket, .integer_literal, .right_bracket,
    });
}

test "CREATE TABLE with ARRAY column type" {
    const sql = "CREATE TABLE t (tags INTEGER[])";
    try expectTokens(sql, &.{
        .kw_create,   .kw_table,   .identifier,   .left_paren,
        .identifier,  .kw_integer, .left_bracket, .right_bracket,
        .right_paren,
    });
}

test "TYPE and ENUM keywords" {
    try expectSingleToken("type", .kw_type, "type");
    try expectSingleToken("TYPE", .kw_type, "TYPE");
    try expectSingleToken("enum", .kw_enum, "enum");
    try expectSingleToken("ENUM", .kw_enum, "ENUM");
}

test "CREATE TYPE AS ENUM tokens" {
    const sql = "CREATE TYPE mood AS ENUM ('happy', 'sad')";
    try expectTokens(sql, &.{
        .kw_create,      .kw_type,     .identifier,     .kw_as,
        .kw_enum,        .left_paren,  .string_literal, .comma,
        .string_literal, .right_paren,
    });
}

test "JSON and JSONB keywords" {
    try expectSingleToken("json", .kw_json, "json");
    try expectSingleToken("JSON", .kw_json, "JSON");
    try expectSingleToken("jsonb", .kw_jsonb, "jsonb");
    try expectSingleToken("JSONB", .kw_jsonb, "JSONB");
}

test "CREATE TABLE with JSON column type" {
    const sql = "CREATE TABLE t (data JSON, metadata JSONB)";
    try expectTokens(sql, &.{
        .kw_create,  .kw_table,    .identifier, .left_paren,
        .identifier, .kw_json,     .comma,      .identifier,
        .kw_jsonb,   .right_paren,
    });
}

test "JSON navigation operators" {
    // -> operator
    try expectSingleToken("->", .json_extract, "->");
    // ->> operator
    try expectSingleToken("->>", .json_extract_text, "->>");
    // Mixed with identifiers
    const sql = "data -> 'key'";
    try expectTokens(sql, &.{ .identifier, .json_extract, .string_literal });
    const sql2 = "data ->> 'key'";
    try expectTokens(sql2, &.{ .identifier, .json_extract_text, .string_literal });
}

test "JSON containment operators" {
    // @> operator
    try expectSingleToken("@>", .json_contains, "@>");
    // <@ operator
    try expectSingleToken("<@", .json_contained_by, "<@");
    // Mixed with identifiers
    const sql = "data @> '{\"key\":1}'";
    try expectTokens(sql, &.{ .identifier, .json_contains, .string_literal });
    const sql2 = "data <@ '{\"key\":1}'";
    try expectTokens(sql2, &.{ .identifier, .json_contained_by, .string_literal });
}

test "JSON existence operators" {
    // A `?` alone is a .placeholder. The parser knows whether it is a parameter or an operator.
    // ?| operator
    try expectSingleToken("?|", .json_any_key_exists, "?|");
    // ?& operator
    try expectSingleToken("?&", .json_all_keys_exist, "?&");

    const sql2 = "data ?| ARRAY['a','b']";
    try expectTokens(sql2, &.{
        .identifier,
        .json_any_key_exists,
        .kw_array,
        .left_bracket,
        .string_literal,
        .comma,
        .string_literal,
        .right_bracket,
    });
}

test "JSON path operators" {
    // #> operator
    try expectSingleToken("#>", .json_path_extract, "#>");
    // #>> operator
    try expectSingleToken("#>>", .json_path_extract_text, "#>>");
    // #- operator
    try expectSingleToken("#-", .json_delete_path, "#-");
    // Mixed with identifiers
    const sql = "data #> '{a,b}'";
    try expectTokens(sql, &.{ .identifier, .json_path_extract, .string_literal });
    const sql2 = "data #>> '{a,b}'";
    try expectTokens(sql2, &.{ .identifier, .json_path_extract_text, .string_literal });
    const sql3 = "data #- '{a}'";
    try expectTokens(sql3, &.{ .identifier, .json_delete_path, .string_literal });
}

test "full-text search @@ operator" {
    // @@ operator
    try expectSingleToken("@@", .ts_match, "@@");
    // Mixed with identifiers
    const sql = "doc @@ query";
    try expectTokens(sql, &.{ .identifier, .ts_match, .identifier });
    const sql2 = "to_tsvector('text') @@ to_tsquery('search')";
    try expectTokens(sql2, &.{
        .identifier,
        .left_paren,
        .string_literal,
        .right_paren,
        .ts_match,
        .identifier,
        .left_paren,
        .string_literal,
        .right_paren,
    });
}

test "JSON operators in SELECT queries" {
    const sql = "SELECT data -> 'name' FROM users WHERE data @> '{\"age\":30}'";
    try expectTokens(sql, &.{
        .kw_select,
        .identifier,
        .json_extract,
        .string_literal,
        .kw_from,
        .identifier,
        .kw_where,
        .identifier,
        .json_contains,
        .string_literal,
    });
}

test "TRIGGER keyword" {
    try expectSingleToken("trigger", .kw_trigger, "trigger");
}

test "CREATE TRIGGER keywords" {
    const sql = "CREATE TRIGGER audit_log AFTER INSERT ON users FOR EACH ROW";
    try expectTokens(sql, &.{
        .kw_create,
        .kw_trigger,
        .identifier, // audit_log
        .kw_after,
        .kw_insert,
        .kw_on,
        .identifier, // users
        .kw_for,
        .kw_each,
        .kw_row,
    });
}

test "BEFORE/AFTER/INSTEAD OF timing keywords" {
    try expectSingleToken("before", .kw_before, "before");
    try expectSingleToken("after", .kw_after, "after");
    try expectSingleToken("instead", .kw_instead, "instead");
    try expectSingleToken("of", .kw_of, "of");
}

test "OLD and NEW keywords" {
    try expectSingleToken("old", .kw_old, "old");
    try expectSingleToken("new", .kw_new, "new");
}

test "ENABLE and DISABLE keywords" {
    try expectSingleToken("enable", .kw_enable, "enable");
    try expectSingleToken("disable", .kw_disable, "disable");
}

test "TRUNCATE keyword" {
    try expectSingleToken("truncate", .kw_truncate, "truncate");
}

test "DROP TRIGGER keywords" {
    const sql = "DROP TRIGGER IF EXISTS audit_log";
    try expectTokens(sql, &.{
        .kw_drop,
        .kw_trigger,
        .kw_if,
        .kw_exists,
        .identifier, // audit_log
    });
}

test "ROLE keyword" {
    try expectSingleToken("role", .kw_role, "role");
}

test "CREATE ROLE keywords" {
    const sql = "CREATE ROLE manager LOGIN PASSWORD";
    try expectTokens(sql, &.{
        .kw_create,
        .kw_role,
        .identifier, // manager
        .kw_login,
        .kw_password,
    });
}

test "GRANT keyword" {
    try expectSingleToken("grant", .kw_grant, "grant");
}

test "REVOKE keyword" {
    try expectSingleToken("revoke", .kw_revoke, "revoke");
}

test "GRANT REVOKE keywords" {
    const sql = "GRANT ALL PRIVILEGES ON users TO alice";
    try expectTokens(sql, &.{
        .kw_grant,
        .kw_all,
        .kw_privileges,
        .kw_on,
        .identifier, // users
        .kw_to,
        .identifier, // alice
    });
}

test "LOGIN/NOLOGIN keywords" {
    const sql = "LOGIN NOLOGIN";
    try expectTokens(sql, &.{
        .kw_login,
        .kw_nologin,
    });
}

test "SUPERUSER/NOSUPERUSER keywords" {
    const sql = "SUPERUSER NOSUPERUSER";
    try expectTokens(sql, &.{
        .kw_superuser,
        .kw_nosuperuser,
    });
}

test "CREATEDB/NOCREATEDB keywords" {
    const sql = "CREATEDB NOCREATEDB";
    try expectTokens(sql, &.{
        .kw_createdb,
        .kw_nocreatedb,
    });
}

test "CREATEROLE/NOCREATEROLE keywords" {
    const sql = "CREATEROLE NOCREATEROLE";
    try expectTokens(sql, &.{
        .kw_createrole,
        .kw_nocreaterole,
    });
}

test "INHERIT/NOINHERIT keywords" {
    const sql = "INHERIT NOINHERIT";
    try expectTokens(sql, &.{
        .kw_inherit,
        .kw_noinherit,
    });
}

test "VALID UNTIL keywords" {
    const sql = "VALID UNTIL '2025-12-31'";
    try expectTokens(sql, &.{
        .kw_valid,
        .kw_until,
        .string_literal, // '2025-12-31'
    });
}

test "DROP ROLE keywords" {
    const sql = "DROP ROLE IF EXISTS my_role";
    try expectTokens(sql, &.{
        .kw_drop,
        .kw_role,
        .kw_if,
        .kw_exists,
        .identifier, // my_role
    });
}

test "ALTER ROLE keywords" {
    const sql = "ALTER ROLE user1 WITH LOGIN";
    try expectTokens(sql, &.{
        .kw_alter,
        .kw_role,
        .identifier, // user1
        .kw_with,
        .kw_login,
    });
}

test "ADMIN keyword" {
    try expectSingleToken("admin", .kw_admin, "admin");
}

test "RLS keywords" {
    try expectSingleToken("policy", .kw_policy, "policy");
    try expectSingleToken("security", .kw_security, "security");
    try expectSingleToken("level", .kw_level, "level");
    try expectSingleToken("permissive", .kw_permissive, "permissive");
    try expectSingleToken("restrictive", .kw_restrictive, "restrictive");
    try expectSingleToken("force", .kw_force, "force");
    try expectSingleToken("using", .kw_using, "using");
}

test "CREATE POLICY keywords" {
    const sql = "CREATE POLICY policy1 ON table1 USING (user_id = current_user)";
    try expectTokens(sql, &.{
        .kw_create,
        .kw_policy,
        .identifier, // policy1
        .kw_on,
        .identifier, // table1
        .kw_using,
        .left_paren,
        .identifier, // user_id
        .equals,
        .identifier, // current_user
        .right_paren,
    });
}

test "ALTER TABLE ENABLE ROW LEVEL SECURITY keywords" {
    const sql = "ALTER TABLE users ENABLE ROW LEVEL SECURITY";
    try expectTokens(sql, &.{
        .kw_alter,
        .kw_table,
        .identifier, // users
        .kw_enable,
        .kw_row,
        .kw_level,
        .kw_security,
    });
}

test "window frame EXCLUDE keywords" {
    try expectSingleToken("exclude", .kw_exclude, "exclude");
    try expectSingleToken("others", .kw_others, "others");
}

test "CYCLE keyword for recursive CTE" {
    try expectSingleToken("cycle", .kw_cycle, "cycle");
    try expectSingleToken("CYCLE", .kw_cycle, "CYCLE");
}

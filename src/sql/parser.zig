//! SQL parser: turns the token stream from `tokenizer.zig` into `ast.zig` nodes and
//! reports syntax problems as `ParseError` values.

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const tokenizer = @import("tokenizer.zig");
const Token = tokenizer.Token;
const TokenType = tokenizer.TokenType;
const StoredFunction = @import("stored_function.zig").StoredFunction;
const rewrite = @import("rewrite.zig");
const Tokenizer = tokenizer.Tokenizer;
const alter_function = @import("alter_function.zig");
const argument_names = @import("argument_names.zig");
const ast = @import("ast.zig");
const Catalog = @import("catalog.zig").Catalog;
const channel = @import("channel.zig");
const CopyFormat = ast.CopyFormat;
const ObjectType = @import("catalog.zig").ObjectType;
const withoutTable = @import("column_names.zig").withoutTable;
const Enumeration = @import("enumeration.zig").Enumeration;
const cursor = @import("cursor.zig");
const default_privilege = @import("default_privilege.zig");
const privilege = @import("privilege.zig");
const extended = @import("extended.zig");
const extension = @import("extension.zig");
const trigram_function = @import("trigram_function.zig");
const vector_function = @import("vector_function.zig");
const grant = @import("grant.zig");
const group_parser = @import("group_parser.zig");
const keyword = @import("keyword.zig");
const maintenance = @import("maintenance.zig");
const json_constructor = @import("json_constructor.zig");
const json_fields = @import("json_fields.zig");
const json_path_function = @import("json_path_function.zig");
const network_function = @import("network_function.zig");
const range_function = @import("range_function.zig");
const range_mod = @import("range.zig");
const named_statement = @import("named_statement.zig");
const own_aggregate = @import("own_aggregate.zig");
const own_function = @import("own_function.zig");
const spread_function = @import("spread_function.zig");
const polymorphic = @import("polymorphic.zig");
const plpgsql = @import("plpgsql.zig");
const policy_mod = @import("policy.zig");
const role = @import("role.zig");
const schema_mod = @import("schema.zig");
const sequence_text = @import("sequence_text.zig");
const set_function = @import("set_function.zig");
const partition_syntax = @import("partition_syntax.zig");
const pattern_list = @import("pattern_list.zig");
const storage_option = @import("storage_option.zig");
const stored_setting = @import("stored_setting.zig");
const calendar = @import("calendar.zig");
const cast = @import("cast.zig");
const interval_text = @import("interval_text.zig");
const range_only = @import("catalog.zig").TypeModifier.range_only;
const system_catalog = @import("system_catalog.zig");
const temporary = @import("temporary.zig");
const time_zone = @import("time_zone.zig");
const transition_mod = @import("transition.zig");
const failure_mod = @import("failure.zig");
const Failure = failure_mod.Failure;

/// Parser error information.
pub const ParseError = struct {
    message: []const u8,
    token: Token,
    sqlstate: *const [5:0]u8 = syntax_error,
    hint: []const u8 = "",
    detail: []const u8 = "",
};

const syntax_error = "42601";
const not_supported = "0A000";
const no_such_type = "42704";
const no_such_schema = "3F000";
const too_complex = "54001";

/// The schema of all tables, functions and types that somebody has made. There is no other.
const public_schema = schema_mod.public;
/// The schema of the types and functions that are there from the start.
const own_schema = schema_mod.own;

/// How many levels of expressions and queries a statement can have. Each one takes a part of the
/// stack while the statement is read, checked and run, and a debug build takes more of it.
pub const depth_max = if (builtin.mode == .debug) 400 else 1000;

/// How many queries UNION, INTERSECT and EXCEPT can put together, how many tables a FROM can join,
/// and how many queries a WITH can have.
pub const parts_max = 1000;

/// Recursive descent SQL parser.
/// Produces a typed AST from a token stream. Uses arena allocation for all AST nodes.
pub const Parser = struct {
    /// The statement with its names as PostgreSQL reads them: in small letters, without quotes.
    source: []const u8,
    /// `source`, if that is not `written`.
    folded: ?[]u8,
    /// The statement as somebody wrote it. It is as long as `source`.
    written: []const u8,
    tokens: []const Token,
    pos: u32,
    arena: *ast.AstArena,
    /// Allocator for parser infrastructure (token list, error list).
    infra_alloc: Allocator,
    errors: std.ArrayListUnmanaged(ParseError),
    /// Counter for bind parameters (? placeholders) in current statement.
    bind_param_index: u32,
    /// Flag indicating whether this statement uses numbered params ($N).
    uses_numbered_params: bool,
    /// The levels around the part that is being read.
    depth: u32 = 0,
    /// The levels of what `parseExpr` has read of the expression so far.
    height: u32 = 0,
    /// The tables of the FROM that is being read.
    tables_count: u32 = 0,
    /// Where each `(` of the tokens is closed, once something has asked for that.
    closing: []const u32 = &.{},
    /// How many queries in FROM have no name of their own.
    unnamed_count: u32 = 0,
    /// Within the name of a sequence, as in `nextval('s'::regclass)`.
    takes_regclass: bool = false,
    /// Has the types that CREATE TYPE has made. Without it, each name could be one.
    catalog: ?*Catalog = null,
    /// The table of a statement that has expressions about its rows, for the catalog.
    row_table: []const u8 = "",
    /// Whether the statement names a type or a parameter that only a catalog knows.
    names_own_type: bool = false,
    /// Gets the places of what ALTER TYPE renames.
    parts: ?*Parts = null,
    /// Where names without a schema are. A text of the catalog has all names of other schemas than
    /// `public` with theirs.
    path: schema_mod.Path = .{},
    /// Whom CURRENT_USER and SESSION_USER mean.
    user: privilege.User = .{},
    /// The WITH queries that the FROM of the part that is being read can name.
    with_names: std.ArrayListUnmanaged([]const u8) = .empty,
    /// Of the trigger that the text is a part of.
    transition: ?ast.TransitionNames = null,
    /// The names that `path` has found somewhere else than in `public`, by the start of their
    /// token.
    found_names: std.AutoHashMapUnmanaged(u32, []const u8) = .empty,
    /// Whether a new name is the one of something temporary.
    makes_temporary: bool = false,
    /// Whether the next SELECT can have an INTO.
    takes_into: bool = false,
    /// The query that comes can be a SELECT without columns.
    takes_no_columns: bool = false,
    /// The table that it names.
    into: ?[]const u8 = null,
    /// Whether the statement has named a temporary table, view or sequence.
    names_temporary: bool = false,
    /// The name of a sequence with its schema, in place of the text at `start`.
    placed_text: ?struct { start: u32, text: []const u8 } = null,

    /// Where a text has the names of types that CREATE TYPE has made, its string literals, and the
    /// names of tables and columns. The parser can read a part of the text twice.
    pub const Parts = struct {
        gpa: Allocator,
        types: std.ArrayList(Part) = .empty,
        literals: std.ArrayList(Part) = .empty,
        /// The names of columns in expressions, without the table before them.
        columns: std.ArrayList(Part) = .empty,
        tables: std.ArrayList(TablePart) = .empty,
        stars: std.ArrayList(StarPart) = .empty,
        outputs: std.ArrayList(OutputPart) = .empty,
        naturals: std.ArrayList(NaturalPart) = .empty,
        /// The names of the functions that expressions and FROM call.
        calls: std.ArrayList(Part) = .empty,
        /// The names of the functions of FROM without an alias, by the last tokens of the calls.
        bare_calls: std.ArrayList(Part) = .empty,
    };

    /// A table in FROM.
    pub const TablePart = struct {
        /// The name in `ast.TableRef`, which has the same slice.
        name: []const u8,
        /// The name, with the schema before it.
        token: Token,
        /// Where the alias ends, with the names that it gives to the columns. The same as `token`
        /// if there is none.
        last: Token,
        /// How many of the columns the alias gives another name.
        named_count: usize,

        pub fn hasAlias(self: *const TablePart) bool {
            return self.last.start != self.token.start;
        }
    };

    /// The star of `*`, `t.*`, or TABLE itself in `TABLE t`.
    pub const StarPart = struct {
        /// The list of the query, and which of its items it is.
        items: []const ast.ResultColumn,
        place: usize,
        token: Token,
        is_table: bool = false,
        /// What stands before the star.
        before: []const u8 = "",
    };

    /// NATURAL JOIN.
    pub const NaturalPart = struct {
        /// The table behind it, and its last token.
        table: *const ast.TableRef,
        end: Token,
        /// NATURAL, up to the next word.
        word: Token,
    };

    /// A column of a query without AS, by the last token of its expression.
    pub const OutputPart = struct { value: *const ast.Expr, token: Token };

    pub const Part = struct {
        /// The name, or what the literal stands for. An expression has the same slice.
        text: []const u8,
        token: Token,
    };

    pub const Error = error{
        ParseFailed,
        OutOfMemory,
    };

    /// Initialize a parser. `infra_alloc` is used for parser-internal data;
    /// all AST nodes are allocated in the arena.
    pub fn init(infra_alloc: Allocator, source: []const u8, arena: *ast.AstArena) Error!Parser {
        var tok = Tokenizer.init(source);
        var token_list = std.ArrayListUnmanaged(Token).empty;
        var folded: ?[]u8 = null;
        while (true) {
            const t = tok.next();
            token_list.append(infra_alloc, t) catch return error.OutOfMemory;
            if (t.type == .right_paren) unwrapOperator(&token_list, source);
            if (t.type == .eof) break;
            if (t.type != .identifier and !t.type.isKeyword()) continue;
            const text = t.lexeme(source);
            if (!tokenizer.hasCapital(text)) continue;
            const copy = folded orelse try arena.allocator().dupe(u8, source);
            _ = std.ascii.lowerString(copy[t.start..], text);
            folded = copy;
        }

        return .{
            .source = folded orelse source,
            .folded = folded,
            .written = source,
            .tokens = token_list.toOwnedSlice(infra_alloc) catch return error.OutOfMemory,
            .pos = 0,
            .arena = arena,
            .infra_alloc = infra_alloc,
            .errors = .empty,
            .bind_param_index = 0,
            .uses_numbered_params = false,
        };
    }

    /// `OPERATOR(pg_catalog.~)` is `~`. The last token closes the parentheses, if it is one.
    fn unwrapOperator(tokens: *std.ArrayList(Token), source: []const u8) void {
        const count = tokens.items.len;
        for ([_]usize{ 4, 6 }) |length| {
            if (count < length) return;
            const call = tokens.items[count - length ..];
            if (call[0].type != .identifier or call[1].type != .left_paren) continue;
            if (!std.ascii.eqlIgnoreCase(call[0].lexeme(source), "operator")) continue;
            if (length == 6 and call[3].type != .dot) continue;
            call[0] = call[length - 2];
            tokens.shrinkRetainingCapacity(count - length + 1);
            return;
        }
    }

    /// Take back that names were read in small letters, for those that `names.hasName` knows as
    /// they are written. All names that the parser has given or gives are parts of `source`.
    pub fn restoreNames(self: *Parser, names: anytype) !void {
        const folded = self.folded orelse return;
        for (self.tokens) |token| {
            if (token.type != .identifier and !token.type.isKeyword()) continue;
            const name = token.lexeme(self.written);
            if (!tokenizer.hasCapital(name) or !try names.hasName(name)) continue;
            @memcpy(folded[token.start..][0..name.len], name);
        }
    }

    pub fn deinit(self: *Parser) void {
        self.with_names.deinit(self.infra_alloc);
        self.found_names.deinit(self.infra_alloc);
        self.infra_alloc.free(self.tokens);
        self.errors.deinit(self.infra_alloc);
    }

    /// Arena allocator for AST nodes.
    pub fn alloc(self: *Parser) Allocator {
        return self.arena.allocator();
    }

    /// As `sourceSince`, for an expression about a row that the catalog keeps. It has the columns
    /// without the table, which can get another name.
    fn rowExpressionSince(self: *Parser, start: usize) Error![]const u8 {
        const sql = try self.sourceSince(start);
        return withoutTable(self.alloc(), sql, schema_mod.ownName(self.row_table));
    }

    /// The text of the statement from `start` up to the next token, for the catalog. A name that
    /// `path` has found gets its schema, so that the text means the same with another path.
    pub fn sourceSince(self: *Parser, start: usize) Error![]const u8 {
        const end = self.peek().start;
        if (self.found_names.count() == 0) return trimmed(self.written[start..end]);
        var text: std.ArrayListUnmanaged(u8) = .empty;
        var copied = start;
        for (self.tokens) |token| {
            if (token.start < start) continue;
            if (token.start >= end) break;
            const name = self.found_names.get(token.start) orelse continue;
            try text.appendSlice(self.alloc(), self.written[copied..token.start]);
            try text.appendSlice(self.alloc(), name);
            copied = token.start + token.len;
        }
        try text.appendSlice(self.alloc(), self.written[copied..end]);
        return trimmed(text.items);
    }

    /// The statement, for a definition that the catalog keeps as a whole.
    pub fn wholeText(self: *Parser) Error![]const u8 {
        assert(self.check(.eof));
        return self.sourceSince(0);
    }

    fn trimmed(text: []const u8) []const u8 {
        return std.mem.trim(u8, text, " \t\n\r");
    }

    /// Begin a part of the statement one level below. The caller takes that back from `depth`.
    pub fn enter(self: *Parser) Error!void {
        self.depth += 1;
        try self.checkDepth();
    }

    /// Put a level on top of what `parseExpr` has read, as `+ 1` does in `a * b + 1`.
    fn addLevels(self: *Parser, count: u32) Error!void {
        self.height += count;
        try self.checkDepth();
    }

    fn checkDepth(self: *Parser) Error!void {
        if (self.depth + self.height <= depth_max) return;
        const text = "the statement is nested deeper than {d} levels";
        return self.refuse(self.peek(), too_complex, text, .{depth_max});
    }

    // ── Token helpers ────────────────────────

    pub fn peek(self: *const Parser) Token {
        if (self.pos < self.tokens.len) return self.tokens[self.pos];
        return .{ .type = .eof, .start = @intCast(self.source.len), .len = 0 };
    }

    pub fn advance(self: *Parser) Token {
        const t = self.peek();
        if (self.pos < self.tokens.len) self.pos += 1;
        return t;
    }

    pub fn check(self: *const Parser, tt: TokenType) bool {
        return self.peek().type == tt;
    }

    /// Look ahead by `offset` tokens from current position.
    pub fn checkAhead(self: *const Parser, tt: TokenType, offset: u32) bool {
        const idx = self.pos + offset;
        if (idx < self.tokens.len) return self.tokens[idx].type == tt;
        return tt == .eof;
    }

    pub fn peekAhead(self: *const Parser, offset: u32) Token {
        const last: Token = .{ .type = .eof, .start = @intCast(self.source.len), .len = 0 };
        const place = self.pos + offset;
        return if (place < self.tokens.len) self.tokens[place] else last;
    }

    /// What is wrong with a number. `0x` alone has no digits.
    fn badNumber(near: []const u8) []const u8 {
        const base = cast.baseOf(near);
        const has_no_digits = near.len == 2 or (near.len == 3 and near[2] == '_');
        if (base == null or !has_no_digits) return "trailing junk after numeric literal";
        return switch (base.?) {
            16 => "invalid hexadecimal integer",
            8 => "invalid octal integer",
            else => "invalid binary integer",
        };
    }

    pub fn match(self: *Parser, tt: TokenType) bool {
        if (self.check(tt)) {
            _ = self.advance();
            return true;
        }
        return false;
    }

    pub fn expect(self: *Parser, tt: TokenType) Error!Token {
        if (self.check(tt)) return self.advance();
        try self.addError(self.peek(), expectedTokenMsg(tt));
        return error.ParseFailed;
    }

    pub fn lexeme(self: *const Parser, t: Token) []const u8 {
        return t.lexeme(self.source);
    }

    /// The text that a string literal token stands for. It lives as long as the source and the
    /// arena of the AST.
    pub fn stringText(self: *Parser, t: Token) Error![]const u8 {
        std.debug.assert(t.type == .string_literal);
        const text = tokenizer.unquoteString(self.alloc(), self.lexeme(t)) catch |err|
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.InvalidEscape => self.refuse(t, "22025", "invalid Unicode escape", .{}),
                error.InvalidText => {
                    const why = "invalid byte sequence for encoding \"UTF8\"";
                    return self.refuse(t, "22021", why, .{});
                },
            };
        if (self.parts) |parts| {
            try parts.literals.append(parts.gpa, .{ .text = text, .token = t });
        }
        return text;
    }

    pub fn addError(self: *Parser, t: Token, msg: []const u8) Error!void {
        self.errors.append(
            self.infra_alloc,
            .{ .message = msg, .token = t },
        ) catch return error.OutOfMemory;
    }

    /// Give up at the next token.
    pub fn failWith(self: *Parser, message: []const u8) Error {
        self.addError(self.peek(), message) catch |err| return err;
        return error.ParseFailed;
    }

    /// Give up at a token that is right in PostgreSQL, or at a name that nothing has.
    pub fn refuse(
        self: *Parser,
        token: Token,
        sqlstate: *const [5:0]u8,
        comptime format: []const u8,
        args: anytype,
    ) Error {
        const message = std.fmt.allocPrint(self.alloc(), format, args) catch
            return error.OutOfMemory;
        const mistake: ParseError = .{ .message = message, .token = token, .sqlstate = sqlstate };
        self.errors.append(self.infra_alloc, mistake) catch return error.OutOfMemory;
        return error.ParseFailed;
    }

    /// Says more about the mistake that `refuse` has just noted.
    pub fn explain(
        self: *Parser,
        comptime format: []const u8,
        args: anytype,
    ) Allocator.Error!void {
        const last = &self.errors.items[self.errors.items.len - 1];
        last.detail = try std.fmt.allocPrint(self.alloc(), format, args);
    }

    /// What to tell the user after `ParseFailed`. `gpa` owns the message.
    pub fn failure(self: *const Parser, gpa: Allocator) Allocator.Error!Failure {
        // The errors before the last one are from readings of the text that were given up.
        const last = self.errors.last() orelse
            ParseError{ .message = "", .token = self.peek() };
        const position = @min(last.token.start, self.source.len);
        const is_syntax = last.message.len == 0 or
            std.mem.startsWith(u8, last.message, expected_text);
        if (!is_syntax) return .{
            .sqlstate = last.sqlstate,
            .message = try gpa.dupe(u8, last.message),
            .position = position,
            .hint = last.hint,
            .detail = last.detail,
        };

        if (last.token.type == .eof) return .{
            .sqlstate = "42601",
            .message = try std.fmt.allocPrint(gpa, "syntax error at end of input{s}{s}", .{
                if (last.message.len > 0) ": " else "",
                last.message,
            }),
            .position = position,
        };
        const near = failure_mod.shortened(last.token.lexeme(self.written));
        const mistake: []const u8 = if (last.token.type != .invalid)
            "syntax error"
        else switch (near[0]) {
            '\'', 'e', 'E' => "unterminated quoted string",
            '$' => if (last.token.len > 1) "unterminated dollar-quoted string" else "syntax error",
            '0'...'9', '.' => badNumber(near),
            '"' => "unterminated quoted identifier",
            '/' => "unterminated /* comment",
            else => "syntax error",
        };
        const wanted = if (last.token.type == .invalid) "" else last.message;
        return .{
            .sqlstate = "42601",
            .message = try std.fmt.allocPrint(gpa, "{s} at or near \"{s}\"{s}{s}", .{
                mistake,
                near,
                if (wanted.len > 0) ": " else "",
                wanted,
            }),
            .position = position,
        };
    }

    const expected_text = "expected ";

    fn expectedTokenMsg(tt: TokenType) []const u8 {
        return switch (tt) {
            .left_paren => "expected '('",
            .right_paren => "expected ')'",
            .left_bracket => "expected '['",
            .right_bracket => "expected ']'",
            .comma => "expected ','",
            .semicolon => "expected ';'",
            .equals => "expected '='",
            .identifier => "expected identifier",
            .integer_literal => "expected integer",
            .string_literal => "expected a text in single quotes",
            else => expected_words.get(tt),
        };
    }

    /// For each keyword, such as "expected 'FROM'".
    const expected_words = words: {
        @setEvalBranchQuota(100_000);
        var messages: std.EnumArray(TokenType, []const u8) = .initFill("");
        for (std.enums.values(TokenType)) |tt| {
            const name = @tagName(tt);
            if (name.len < 4 or name[0] != 'k' or name[1] != 'w' or name[2] != '_') continue;
            var word: [name.len - 3]u8 = undefined;
            for (&word, name[3..]) |*upper, letter| upper.* = std.ascii.toUpper(letter);
            const whole = word;
            messages.set(tt, expected_text ++ "'" ++ whole ++ "'");
        }
        break :words messages;
    };

    /// Expect an identifier or a keyword used as an identifier.
    /// The name that a token stands for, without its quotes.
    pub fn nameOf(self: *const Parser, token: Token) []const u8 {
        const text = self.lexeme(token);
        return if (token.type == .quoted_identifier) text[1 .. text.len - 1] else text;
    }

    pub fn expectIdentifier(self: *Parser) Error![]const u8 {
        const token = self.peek();
        if (!isName(token)) {
            try self.addError(token, "expected identifier");
            return error.ParseFailed;
        }
        _ = self.advance();
        return self.nameOf(token);
    }

    /// Keywords are names as well, such as `name` and `key`.
    pub fn isName(token: Token) bool {
        return token.type == .identifier or token.type == .quoted_identifier or
            token.type.isKeyword();
    }

    /// The name of a table, a view or a sequence that the statement uses, as the catalog has it.
    pub fn expectRelation(self: *Parser) Error![]const u8 {
        return self.expectRelationOf(.relation);
    }

    pub fn expectRelationOf(self: *Parser, kind: schema_mod.Kind) Error![]const u8 {
        const full = try self.readRelationOf(kind);
        if (temporary.isName(full)) self.names_temporary = true;
        return full;
    }

    fn readRelationOf(self: *Parser, kind: schema_mod.Kind) Error![]const u8 {
        const token = self.peek();
        const schema = try self.takeSchema() orelse return self.expectFound(kind);
        const name = try self.expectIdentifier();
        try self.refuseStandard(token, schema);
        try temporary.checkOwner(self, token, schema);
        if (!std.mem.eql(u8, schema, own_schema)) return self.join(schema, name);
        const text = "relation \"{s}.{s}\" does not exist";
        return self.refuse(token, "42P01", text, .{ schema, name });
    }

    /// A name that has no schema.
    fn expectFound(self: *Parser, kind: schema_mod.Kind) Error![]const u8 {
        const token = self.peek();
        return self.find(kind, token, try self.expectIdentifier());
    }

    /// The name in the catalog of what stands without a schema at `token`.
    fn find(self: *Parser, kind: schema_mod.Kind, token: Token, name: []const u8) Error![]const u8 {
        const full = try schema_mod.find(self, kind, name);
        if (full.ptr != name.ptr) try self.noteFound(token, full);
        return full;
    }

    /// `token` has no schema, and names `full`. A text that the catalog keeps has to say so.
    fn noteFound(self: *Parser, token: Token, full: []const u8) Error!void {
        const place = schema_mod.split(full);
        if (self.catalog == null or place.isIn(schema_mod.public)) return;
        const text = try std.fmt.allocPrint(self.alloc(), "{f}", .{place});
        try self.found_names.put(self.infra_alloc, token.start, text);
    }

    fn join(self: *Parser, schema: []const u8, name: []const u8) Error![]const u8 {
        if (std.mem.findScalar(u8, schema, '.') != null) {
            const text = "schema \"{s}\" does not exist";
            return self.refuse(self.peek(), no_such_schema, text, .{schema});
        }
        return schema_mod.joined(self, schema, name);
    }

    /// A new name for something, which stays in its schema.
    pub fn expectNameBeside(self: *Parser, full: []const u8) Error![]const u8 {
        return schema_mod.beside(self.alloc(), full, try self.expectIdentifier());
    }

    /// The name of something new.
    pub fn expectNewName(self: *Parser) Error![]const u8 {
        const token = self.peek();
        const given = try self.takeSchema();
        const name = try self.expectIdentifier();
        const is_temporary = self.makes_temporary and self.path.is_of_session;
        const own = if (is_temporary) try temporary.schemaFor(self) else null;
        const schema = given orelse own orelse try schema_mod.first(self) orelse {
            const text = "no schema has been selected to create in";
            return self.refuse(token, no_such_schema, text, .{});
        };
        const full = try self.nameIn(token, schema, name);
        if (self.catalog != null and own != null and !temporary.isName(full)) {
            const text = "cannot create temporary relation in non-temporary schema";
            return self.refuse(token, "42P16", text, .{});
        }
        if (given == null) try self.noteFound(token, full);
        return full;
    }

    fn hasSchema(self: *Parser, name: []const u8) Error!bool {
        for ([_][]const u8{ own_schema, system_catalog.standard_schema }) |of_system| {
            if (std.mem.eql(u8, name, of_system)) return true;
        }
        return schema_mod.isThere(self, name);
    }

    /// Behind SET SCHEMA, the new name of something. Null if the statement goes on with other
    /// words.
    pub fn matchNewSchema(self: *Parser, full: []const u8) Error!?[]const u8 {
        const start = self.pos;
        if (!self.match(.kw_set) or !self.matchWord("schema")) {
            self.pos = start;
            return null;
        }
        const token = self.peek();
        return try self.nameIn(token, try self.expectIdentifier(), schema_mod.ownName(full));
    }

    /// A name in the catalog that the schema can get.
    fn nameIn(
        self: *Parser,
        token: Token,
        given: []const u8,
        name: []const u8,
    ) Error![]const u8 {
        const is_temporary = std.mem.eql(u8, given, temporary.alias);
        const schema = if (is_temporary) try temporary.schemaFor(self) else given;
        if (std.mem.eql(u8, schema, own_schema)) {
            const text = "permission denied: \"{s}\" is a schema of the system";
            return self.refuse(token, "42501", text, .{schema});
        }
        try self.refuseStandard(token, schema);
        // The one of the session gets made when something comes into it.
        const is_own = is_temporary or std.mem.eql(u8, schema, try temporary.schemaFor(self));
        if (!is_own) try temporary.checkOwner(self, token, schema);
        if (!is_own and !try schema_mod.isThere(self, schema)) {
            return self.refuse(token, no_such_schema, "schema \"{s}\" does not exist", .{schema});
        }
        return self.join(schema, name);
    }

    const Readable = struct {
        name: []const u8,
        /// The name as the statement has it, without `ONLY`.
        token: Token,
        alias: ?[]const u8 = null,
        is_only: bool = false,
    };

    /// All from a token to the one before the next.
    fn spanFrom(self: *const Parser, start: Token) Token {
        const end = self.tokens[self.pos - 1];
        var token = start;
        token.len = end.start + end.len - start.start;
        return token;
    }

    /// A table that a query reads. It can be one of the system.
    fn expectReadable(self: *Parser) Error!Readable {
        const start = self.peek();
        const has_schema = isName(start) and self.checkAhead(.dot, 1);
        const is_standard = has_schema and
            std.mem.eql(u8, self.nameOf(start), system_catalog.standard_schema);
        const is_own = has_schema and std.mem.eql(u8, self.nameOf(start), own_schema);
        if (!is_standard and !is_own) {
            if (!has_schema and isName(start) and self.namesWithQuery(self.nameOf(start))) {
                return .{ .name = try self.expectIdentifier(), .token = start };
            }
            const has_only = self.checkWord("only") and !self.checkAhead(.dot, 1);
            self.pos += @intFromBool(has_only);
            if (try self.transitionTable()) |name| {
                const alias = try self.expectIdentifier();
                return .{ .name = name, .token = start, .alias = alias };
            }
            self.pos -= @intFromBool(has_only);
            return self.expectTarget();
        }
        self.pos += 2;
        const name = try self.expectIdentifier();
        const full = if (is_own)
            name
        else
            try std.fmt.allocPrint(self.alloc(), system_catalog.standard_schema ++ ".{s}", .{name});
        if (!system_catalog.has(full)) {
            const text = "relation \"{s}.{s}\" does not exist";
            return self.refuse(start, "42P01", text, .{ self.nameOf(start), name });
        }
        return .{
            .name = full,
            .token = self.spanFrom(start),
            .alias = if (is_own) null else name,
        };
    }

    /// A query calls the columns of a table in another schema by the name of the table alone.
    fn aliasOf(full: []const u8) ?[]const u8 {
        const name = schema_mod.ownName(full);
        return if (name.len < full.len) name else null;
    }

    /// The next name if the trigger that runs has given it to a table, as the catalog has it.
    fn transitionTable(self: *Parser) Error!?[]const u8 {
        const names = &(self.transition orelse return null);
        const token = self.peek();
        if (!isName(token) or self.checkAhead(.dot, 1)) return null;
        return transition_mod.fullName(self.alloc(), names, self.nameOf(token));
    }

    /// Refuse to change such a table.
    fn checkChanged(self: *Parser) Error!void {
        if (try self.transitionTable() == null) return;
        const text = "relation \"{s}\" cannot be the target of a modifying statement";
        return self.refuse(self.peek(), not_supported, text, .{self.nameOf(self.peek())});
    }

    /// A table that a statement reads or changes, maybe behind `ONLY`.
    fn expectTarget(self: *Parser) Error!Readable {
        const named = try self.expectMaybeOnly();
        return .{
            .name = named.name,
            .token = named.token,
            .alias = aliasOf(named.name),
            .is_only = named.is_only,
        };
    }

    fn namesWithQuery(self: *const Parser, name: []const u8) bool {
        for (self.with_names.items) |own| if (std.mem.eql(u8, own, name)) return true;
        return false;
    }

    /// The name of a type or a function that the statement uses, as the catalog has it. The system
    /// has only their own names.
    pub fn expectName(self: *Parser, kind: schema_mod.Kind) Error![]const u8 {
        const token = self.peek();
        const schema = try self.takeSchema() orelse return self.expectFound(kind);
        const name = try self.expectIdentifier();
        if (std.mem.eql(u8, schema, own_schema)) return name;
        try self.refuseStandard(token, schema);
        return self.join(schema, name);
    }

    /// The name of a function that is called.
    fn expectCalled(self: *Parser) Error![]const u8 {
        const start = self.peek();
        const name = try self.expectName(.function);
        const parts = self.parts orelse return name;
        const last = self.tokens[self.pos - 1];
        var whole = last;
        whole.start = start.start; // The schema and the point are a part of the name.
        whole.len = last.start + last.len - start.start;
        try parts.calls.append(parts.gpa, .{ .text = name, .token = whole });
        return name;
    }

    fn refuseStandard(self: *Parser, token: Token, schema: []const u8) Error!void {
        if (!std.mem.eql(u8, schema, system_catalog.standard_schema)) return;
        const text = "permission denied: \"{s}\" is a schema of the system";
        return self.refuse(token, "42501", text, .{schema});
    }

    /// Takes a name and the point behind it, if both come.
    fn takeSchema(self: *Parser) Error!?[]const u8 {
        const token = self.peek();
        if (!isName(token) or !self.checkAhead(.dot, 1)) return null;
        self.pos += 2;
        const name = self.nameOf(token);
        if (!std.mem.eql(u8, name, temporary.alias)) return name;
        const own = try temporary.madeSchema(self) orelse return name;
        // Another session must not take it for its own one.
        try self.found_names.put(self.infra_alloc, token.start, own);
        return own;
    }

    // ── Public API ─────────────────────────

    /// Go back to the start of the text, to parse it once more.
    pub fn rewind(self: *Parser) void {
        self.pos = 0;
        self.with_names.clearRetainingCapacity();
        self.unnamed_count = 0;
        self.errors.clearRetainingCapacity();
    }

    /// Parse a text that holds one statement. A second statement is an error: the caller runs one,
    /// and the other would be lost without a word. Returns null if there is no statement.
    pub fn parseOnlyStatement(self: *Parser) Error!?ast.Stmt {
        const stmt = try self.parseStatement() orelse return null;
        while (self.match(.semicolon)) {}
        if (self.check(.eof)) return stmt;
        try self.addError(self.peek(), "expected one statement");
        return error.ParseFailed;
    }

    /// Parse the next statement, up to its semicolon or the end of the text. Returns null if there
    /// is no statement left.
    pub fn parseStatement(self: *Parser) Error!?ast.Stmt {
        try self.enter();
        defer self.depth -= 1;
        while (self.match(.semicolon)) {}

        if (self.check(.eof)) return null;

        // Reset bind parameter counter for each statement
        self.bind_param_index = 0;
        self.uses_numbered_params = false;

        const t = self.peek();
        const stmt: ast.Stmt = switch (t.type) {
            .kw_select, .kw_values, .kw_table, .left_paren => try self.parseQuery(),
            .kw_with => try self.parseAfterWith(),
            .kw_insert => .{ .insert = try self.parseInsert() },
            .kw_update => .{ .update = try self.parseUpdate() },
            .kw_delete => .{ .delete = try self.parseDelete() },
            .kw_merge => .{ .merge = try self.parseMerge() },
            .kw_create => try self.parseCreate(),
            .kw_drop => try self.parseDrop(),
            .kw_alter => try self.parseAlter(),
            .kw_begin => .{ .transaction = try self.parseBegin() },
            .kw_commit => .{ .transaction = try self.parseCommit() },
            .kw_rollback => .{ .transaction = try self.parseRollback() },
            .kw_savepoint => .{ .transaction = try self.parseSavepoint() },
            .kw_release => .{ .transaction = try self.parseRelease() },
            .kw_explain => .{ .explain = try self.parseExplain() },
            .kw_analyze => .{ .analyze = try maintenance.parseAnalyze(self) },
            .kw_vacuum => .{ .vacuum = try maintenance.parseVacuum(self) },
            .kw_reindex => .{ .reindex = try maintenance.parseReindex(self) },
            .kw_grant, .kw_revoke => try grant.parse(self),
            .kw_set => try self.parseSet(),
            .kw_show => .{ .show = try self.parseShow() },
            .kw_reset => .{ .reset = try self.parseReset() },
            .kw_copy => .{ .copy = try self.parseCreateCopy() },
            .kw_truncate => .{ .truncate = try self.parseTruncate() },
            .kw_do => .{ .do_block = try self.parseDo() },
            else => try self.parseOtherWords(),
        };

        // Text that is left over is a mistake in the statement. `DELETE FROM t WEHRE id = 1` must
        // not delete every row.
        if (self.match(.semicolon) or self.check(.eof)) return stmt;
        try self.addError(self.peek(), "expected ';' or the end of the statement");
        return error.ParseFailed;
    }

    /// `WITH ...` and the statement behind it. This is the only place where the queries of WITH can
    /// change tables.
    fn parseAfterWith(self: *Parser) Error!ast.Stmt {
        const start = self.advance();
        const with_count = self.with_names.items.len;
        defer self.with_names.shrinkRetainingCapacity(with_count);
        const with = try self.parseWith(true);
        if (self.check(.kw_merge)) {
            var merge = try self.parseMerge();
            merge.with = with;
            return .{ .merge = merge };
        }
        if (try self.parseChange(with)) |change| return change;
        self.takes_into = true;
        defer self.takes_into = false;
        self.takes_no_columns = self.check(.kw_select);
        self.into = null;
        return self.withInto(try self.parseSelectAfter(start, with));
    }

    /// An INSERT, an UPDATE or a DELETE that can read the queries of `with`, or null if another
    /// statement comes.
    fn parseChange(self: *Parser, with: ast.With) Error!?ast.Stmt {
        switch (self.peek().type) {
            .kw_insert => {
                var insert = try self.parseInsert();
                insert.with = with;
                return .{ .insert = insert };
            },
            .kw_update => {
                var update = try self.parseUpdate();
                update.with = with;
                return .{ .update = update };
            },
            .kw_delete => {
                var delete = try self.parseDelete();
                delete.with = with;
                return .{ .delete = delete };
            },
            else => return null,
        }
    }

    /// The statements that begin with a word that is a name everywhere else.
    /// `DO $$ ... $$`, with LANGUAGE before or behind the text.
    fn parseDo(self: *Parser) Error![]const u8 {
        _ = try self.expect(.kw_do);
        var text: ?[]const u8 = null;
        while (true) {
            const token = self.peek();
            if (self.matchWord("language")) {
                const language = self.peek();
                const name = if (self.match(.string_literal))
                    try self.stringText(language)
                else
                    try self.expectIdentifier();
                if (std.ascii.eqlIgnoreCase(name, "plpgsql")) continue;
                const is_known = for ([_][]const u8{ "sql", "c", "internal" }) |known| {
                    if (std.ascii.eqlIgnoreCase(name, known)) break true;
                } else false;
                if (!is_known) {
                    const refused = "language \"{s}\" does not exist";
                    return self.refuse(language, "42704", refused, .{name});
                }
                const why = "language \"{s}\" does not support inline code execution";
                return self.refuse(language, "0A000", why, .{name});
            }
            if (text != null) return text.?;
            _ = try self.expect(.string_literal);
            text = try self.stringText(token);
        }
    }

    fn parseOtherWords(self: *Parser) Error!ast.Stmt {
        const t = self.peek();
        if (self.matchWord("START")) {
            _ = try self.expect(.kw_transaction);
            const characteristics = try self.parseCharacteristics();
            return .{ .transaction = .{ .begin = .{ .characteristics = characteristics } } };
        }
        if (self.checkWord("END")) return .{ .transaction = try self.parseCommit() };
        if (self.checkWord("ABORT")) return .{ .transaction = try self.parseRollback() };
        if (self.matchWord("DISCARD")) {
            if (self.match(.kw_all)) return .{ .discard = .all };
            if (self.match(.kw_temp) or self.match(.kw_temporary)) {
                return .{ .discard = .temporary };
            }
            if (self.matchWord("plans")) return .{ .discard = .plans };
            if (self.matchWord("sequences")) return .{ .discard = .sequences };
            try self.addError(self.peek(), "expected ALL, PLANS, SEQUENCES or TEMP");
            return error.ParseFailed;
        }
        if (self.matchWord("COMMENT")) return self.parseComment();
        if (self.matchWord("REFRESH")) return .{ .refresh = try self.parseRefresh() };
        if (self.matchWord("CLUSTER")) return .{ .cluster = try maintenance.parseCluster(self) };
        if (self.matchWord("LOCK")) return .{ .lock = try maintenance.parseLock(self) };
        if (self.matchWord("CALL")) return .{ .call = try own_function.parseCall(self) };
        if (try named_statement.parse(self)) |stmt| return stmt;
        if (try channel.parse(self)) |stmt| return .{ .channel = stmt };
        if (try cursor.parse(self)) |stmt| return stmt;
        if (self.matchWords(&.{ "reassign", "owned", "by" })) {
            const roles = try role.parseNames(self, role.parseName);
            _ = try self.expect(.kw_to);
            return .{ .owned = .{ .roles = roles, .new_role = try role.parseName(self) } };
        }
        try self.addError(t, "expected statement");
        return error.ParseFailed;
    }

    /// Between the elements of a list in parentheses. After a comma, another one has to come.
    pub fn matchComma(self: *Parser) Error!bool {
        if (!self.match(.comma)) return false;
        if (!self.check(.right_paren)) return true;
        try self.addError(self.peek(), "expected something after ','");
        return error.ParseFailed;
    }

    /// Whether the next token is this word, as a keyword or as a name.
    pub fn checkWord(self: *const Parser, word: []const u8) bool {
        const t = self.peek();
        if (t.type != .identifier and !t.type.isKeyword()) return false;
        return std.ascii.eqlIgnoreCase(self.lexeme(t), word);
    }

    pub fn matchWord(self: *Parser, word: []const u8) bool {
        if (!self.checkWord(word)) return false;
        _ = self.advance();
        return true;
    }

    pub fn expectWord(self: *Parser, comptime word: []const u8) Error!void {
        if (self.matchWord(word)) return;
        try self.addError(self.peek(), "expected " ++ word);
        return error.ParseFailed;
    }

    // ── SELECT ──────────────────────────

    /// Whether what begins at a token is a query. `(SELECT 1) UNION (SELECT 2)` is one, and
    /// `(SELECT 1) + 1` is an expression.
    fn isQueryAt(self: *Parser, first: usize) Error!bool {
        var place = first;
        while (self.tokens[place].type == .left_paren) place += 1;
        const is_query = switch (self.tokens[place].type) {
            .kw_select, .kw_with => true,
            .kw_values => self.tokens[place + 1].type == .left_paren,
            .kw_table => self.tokens[place + 1].type != .right_paren,
            else => false,
        };
        if (!is_query) return false;
        while (place > first) {
            place -= 1;
            const next = self.tokens[@min(try self.closingOf(place) + 1, self.tokens.len - 1)];
            switch (next.type) {
                .right_paren, .kw_order, .kw_limit, .kw_offset, .kw_for => {},
                .kw_union, .kw_intersect, .kw_except => {},
                else => if (!std.ascii.eqlIgnoreCase(self.lexeme(next), "fetch")) return false,
            }
        }
        return true;
    }

    /// The place of the `)` for the `(` at a place, or the last token if there is none.
    fn closingOf(self: *Parser, place: usize) Error!usize {
        if (self.closing.len == 0) {
            const last: u32 = @intCast(self.tokens.len - 1);
            const closing = try self.alloc().alloc(u32, self.tokens.len);
            @memset(closing, last);
            var open: std.ArrayList(u32) = .empty;
            for (self.tokens, 0..) |token, i| switch (token.type) {
                .left_paren => try open.append(self.alloc(), @intCast(i)),
                .right_paren => closing[open.pop() orelse continue] = @intCast(i),
                else => {},
            };
            self.closing = closing;
        }
        assert(self.tokens[place].type == .left_paren);
        return self.closing[place];
    }

    /// Whether a query comes, also one in parentheses.
    fn peekIsQuery(self: *Parser) Error!bool {
        const place: usize = self.pos;
        return self.isQueryAt(if (self.check(.left_paren)) place + 1 else place);
    }

    /// A query with all that belongs to it: `[WITH ...] SELECT ... [UNION ...] [ORDER BY ...]`.
    pub fn parseSelect(self: *Parser) Error!ast.SelectStmt {
        try self.enter();
        defer self.depth -= 1;
        const start = self.peek();
        const with_count = self.with_names.items.len;
        defer self.with_names.shrinkRetainingCapacity(with_count);
        const with: ast.With = if (self.match(.kw_with)) try self.parseWith(false) else .{};
        return self.parseSelectAfter(start, with);
    }

    /// A query that is a statement.
    fn parseQuery(self: *Parser) Error!ast.Stmt {
        self.takes_into = true;
        defer self.takes_into = false;
        self.takes_no_columns = self.check(.kw_select);
        self.into = null;
        return self.withInto(try self.parseSelect());
    }

    /// `SELECT ... INTO name` is another CREATE TABLE name AS SELECT.
    fn withInto(self: *Parser, select: ast.SelectStmt) Error!ast.Stmt {
        const name = self.into orelse return .{ .select = select };
        const query = try self.arena.create(ast.SelectStmt, select);
        if (select.columns.len == 0) try self.refuseNoColumns();
        return .{ .create_table = .{ .name = name, .as_select = query } };
    }

    /// Behind INTO.
    fn parseInto(self: *Parser) Error![]const u8 {
        self.makes_temporary = self.matchTemporary();
        defer self.makes_temporary = false;
        if (!self.makes_temporary) _ = self.matchWord("unlogged");
        _ = self.match(.kw_table);
        return self.expectNewName();
    }

    /// The rest of a query that begins at `start` with `with`.
    pub fn parseSelectAfter(self: *Parser, start: Token, with: ast.With) Error!ast.SelectStmt {
        const is_in_parentheses = self.check(.left_paren);
        var stmt = try self.parseQueryPart();
        if (self.peekIsSetOpKeyword()) {
            if (stmt.columns.len == 0) try self.refuseNoColumns();
            stmt = try self.asPart(stmt);
            stmt.set_operation = try self.parseSetOperations();
        }
        if (with.queries.len > 0) {
            // Two WITH of one query: `WITH a AS (...) (WITH b AS (...) SELECT ...)`.
            if (stmt.with.queries.len > 0) stmt = try self.asRows(stmt);
            stmt.with = with;
        }

        // ORDER BY and LIMIT belong to the whole query. After a query in parentheses, they are its
        // own too, so it can have each of them once.
        if (is_in_parentheses and stmt.order_by.len > 0 and self.check(.kw_order)) {
            return self.refuse(start, syntax_error, "a query can have one ORDER BY", .{});
        }
        if (self.match(.kw_order)) {
            _ = try self.expect(.kw_by);
            stmt.order_by = try self.parseOrderByItems();
        }
        try self.parseSelectLimit(&stmt);
        try self.parseLockingClauses(&stmt);
        return stmt;
    }

    /// The queries after WITH.
    pub fn parseWith(self: *Parser, takes_changes: bool) Error!ast.With {
        const is_recursive = self.match(.kw_recursive);
        var ctes: std.ArrayList(ast.CteDefinition) = .empty;
        while (true) {
            try self.checkParts(ctes.items.len, "a WITH can have {d} queries at most");
            const definition = try self.parseCteDefinition(takes_changes, is_recursive);
            try ctes.append(self.alloc(), definition);
            if (!self.match(.comma)) break;
        }
        return .{ .queries = ctes.items, .is_recursive = is_recursive };
    }

    /// One query of a set operation, or a whole one: `SELECT ...` up to its ORDER BY, `VALUES ...`,
    /// `TABLE name`, or a query in parentheses.
    fn parseQueryPart(self: *Parser) Error!ast.SelectStmt {
        if (self.match(.left_paren)) {
            const stmt = try self.parseSelect();
            _ = try self.expect(.right_paren);
            return stmt;
        }
        if (self.match(.kw_values)) return self.rowsOf(try self.arena.create(ast.TableRef, .{
            .values_table = .{ .rows = try self.parseRows(), .alias = values_name },
        }));
        if (self.match(.kw_table)) {
            const word = self.tokens[self.pos - 1];
            const is_in_schema = self.checkAhead(.dot, 1);
            const table = try self.expectReadable();
            try self.noteTable(table.name, table.token, &.{});
            const ref = try self.arena.create(ast.TableRef, .{ .table_name = .{
                .is_in_schema = is_in_schema,
                .is_only = table.is_only,
                .name = table.name,
                .alias = table.alias,
            } });
            const stmt = try self.rowsOf(ref);
            if (self.parts) |parts| {
                const star: StarPart =
                    .{ .items = stmt.columns, .place = 0, .token = word, .is_table = true };
                try parts.stars.append(parts.gpa, star);
            }
            return stmt;
        }
        return self.parseSelectBody(.{});
    }

    /// The name that PostgreSQL gives the rows of a VALUES that has none.
    const values_name = "*VALUES*";

    fn rowsOf(self: *Parser, table: *const ast.TableRef) Error!ast.SelectStmt {
        const columns = try self.arena.dupeSlice(ast.ResultColumn, &.{.all_columns});
        return .{ .columns = columns, .from = table };
    }

    /// `SELECT * FROM (stmt)`, for a place where a query cannot have clauses of its own.
    fn asRows(self: *Parser, stmt: ast.SelectStmt) Error!ast.SelectStmt {
        return self.rowsOf(try self.arena.create(ast.TableRef, .{ .subquery = .{
            .select = try self.arena.create(ast.SelectStmt, stmt),
            .alias = try self.unnamed(),
        } }));
    }

    /// `stmt` as one of the queries that UNION, INTERSECT or EXCEPT puts together.
    fn asPart(self: *Parser, stmt: ast.SelectStmt) Error!ast.SelectStmt {
        const is_plain = stmt.with.queries.len == 0 and stmt.set_operation == null and
            stmt.order_by.len == 0 and stmt.limit == null and stmt.offset == null and
            stmt.locking_clauses.len == 0;
        return if (is_plain) stmt else self.asRows(stmt);
    }

    /// Whether the name is one of `unnamed`, which no statement can say.
    pub fn isUnnamed(name: []const u8) bool {
        return std.mem.startsWith(u8, name, "unnamed_subquery");
    }

    /// A name for a query in FROM that has none. The first one is as in PostgreSQL.
    fn unnamed(self: *Parser) Error![]const u8 {
        self.unnamed_count += 1;
        const text = "unnamed_subquery";
        if (self.unnamed_count == 1) return text;
        return std.fmt.allocPrint(self.alloc(), text ++ "_{d}", .{self.unnamed_count - 1});
    }

    /// `(a, b), (c, d)`, after VALUES.
    fn parseRows(self: *Parser) Error![]const []const *const ast.Expr {
        const a = self.alloc();
        var rows: std.ArrayList([]const *const ast.Expr) = .empty;
        while (true) {
            _ = try self.expect(.left_paren);
            var row: std.ArrayList(*const ast.Expr) = .empty;
            while (!self.check(.right_paren)) {
                try row.append(a, try self.parseExpr(0));
                if (!try self.matchComma()) break;
            }
            _ = try self.expect(.right_paren);
            try rows.append(a, row.items);
            if (!self.match(.comma)) return rows.items;
        }
    }

    /// FOR UPDATE, FOR SHARE and the like, and a LIMIT behind them.
    fn parseLockingClauses(self: *Parser, stmt: *ast.SelectStmt) Error!void {
        const a = self.alloc();
        // Parse FOR UPDATE / FOR SHARE / FOR NO KEY UPDATE / FOR KEY SHARE
        var locking_clauses = std.ArrayListUnmanaged(ast.LockingClause).empty;
        while (self.peek().type == .kw_for) {
            _ = self.advance(); // consume FOR
            const strength: ast.LockStrength = blk: {
                if (self.match(.kw_update)) break :blk .update;
                if (self.match(.kw_share)) break :blk .share;
                if (self.peek().type == .kw_no) {
                    _ = self.advance(); // consume NO
                    _ = try self.expect(.kw_key);
                    _ = try self.expect(.kw_update);
                    break :blk .no_key_update;
                }
                if (self.peek().type == .kw_key) {
                    _ = self.advance(); // consume KEY
                    if (self.match(.kw_share)) break :blk .key_share;
                    return error.ParseFailed;
                }
                return error.ParseFailed;
            };
            // Optional OF table1, table2, ...
            var tables = std.ArrayListUnmanaged([]const u8).empty;
            if (self.match(.kw_of)) {
                while (true) {
                    const tbl = try self.expectIdentifier();
                    tables.append(a, tbl) catch return error.OutOfMemory;
                    if (!self.match(.comma)) break;
                }
            }
            // Optional NOWAIT or SKIP LOCKED
            const wait_policy: ast.LockWaitPolicy = blk: {
                if (self.match(.kw_nowait)) break :blk .nowait;
                if (self.match(.kw_skip)) {
                    _ = try self.expect(.kw_locked);
                    break :blk .skip_locked;
                }
                break :blk .wait;
            };
            locking_clauses.append(a, .{
                .strength = strength,
                .tables = tables.toOwnedSlice(a) catch return error.OutOfMemory,
                .wait_policy = wait_policy,
            }) catch return error.OutOfMemory;
        }
        if (locking_clauses.items.len > 0) {
            stmt.locking_clauses = locking_clauses.toOwnedSlice(a) catch return error.OutOfMemory;
            // PostgreSQL takes the limit after the lock too: FOR UPDATE SKIP LOCKED LIMIT 1.
            try self.parseSelectLimit(stmt);
        }
    }

    /// UNION [ALL], INTERSECT and EXCEPT with the queries behind them, in the order of the text.
    fn parseSetOperations(self: *Parser) Error!?*const ast.SetOperation {
        const a = self.alloc();
        const Side = struct { op: ast.SetOpType, query: *ast.SelectStmt };
        var sides = std.ArrayListUnmanaged(Side).empty;
        while (self.peekIsSetOpKeyword()) {
            const text = "{d} queries at most can be put together with UNION, INTERSECT and EXCEPT";
            try self.checkParts(sides.items.len + 1, text);
            const op = try self.parseSetOpKeyword();
            const query = try a.create(ast.SelectStmt);
            query.* = try self.asPart(try self.parseQueryPart());
            try sides.append(a, .{ .op = op, .query = query });
        }
        // Each query has the operation that follows it.
        var next: ?*const ast.SetOperation = null;
        while (sides.pop()) |side| {
            side.query.set_operation = next;
            next = try self.arena.create(
                ast.SetOperation,
                .{ .op = side.op, .right = side.query },
            );
        }
        return next;
    }

    /// The items behind ORDER BY: `x DESC NULLS LAST, y`.
    pub fn parseOrderByItems(self: *Parser) Error![]const ast.OrderByItem {
        const a = self.alloc();
        var items = std.ArrayListUnmanaged(ast.OrderByItem).empty;
        while (true) {
            var item: ast.OrderByItem = .{ .expr = try self.parseExpr(0) };
            if (self.match(.kw_using)) {
                item.direction = try self.parseOrderOperator();
            } else if (self.match(.kw_desc)) {
                item.direction = .desc;
            } else {
                _ = self.match(.kw_asc);
            }
            item.nulls = try self.parseNullsOrder();
            try items.append(a, item);
            if (!self.match(.comma)) return items.toOwnedSlice(a);
        }
    }

    /// `<` or `>`, behind USING.
    fn parseOrderOperator(self: *Parser) Error!ast.OrderDirection {
        const operator = self.advance();
        if (operator.type == .less_than) return .asc;
        if (operator.type == .greater_than) return .desc;
        const text = "operator {s} is not a valid ordering operator";
        const err = self.refuse(operator, "42809", text, .{self.lexeme(operator)});
        self.errors.items[self.errors.items.len - 1].hint =
            "Ordering operators must be \"<\" or \">\" members of btree operator families.";
        return err;
    }

    fn parseNullsOrder(self: *Parser) Error!?ast.NullsOrder {
        if (!self.matchWord("nulls")) return null;
        if (self.matchWord("first")) return .first;
        if (self.matchWord("last")) return .last;
        try self.addError(self.peek(), "expected FIRST or LAST");
        return error.ParseFailed;
    }

    /// `LIMIT 10, 5` of MySQL and SQLite. The first number is the one of OFFSET.
    fn refuseLimitPair(self: *Parser) Error {
        self.errors.append(self.infra_alloc, .{
            .message = "LIMIT #,# syntax is not supported",
            .token = self.peek(),
            .hint = "Use separate LIMIT and OFFSET clauses.",
        }) catch return error.OutOfMemory;
        return error.ParseFailed;
    }

    /// Parse LIMIT n, OFFSET n and FETCH FIRST n ROWS, each at most once, in any order.
    fn parseSelectLimit(self: *Parser, stmt: *ast.SelectStmt) Error!void {
        while (true) {
            if (stmt.limit == null and self.match(.kw_limit)) {
                // ALL is no limit, like NULL.
                stmt.limit = if (self.match(.kw_all))
                    try self.arena.create(ast.Expr, .null_literal)
                else
                    try self.parseExpr(0);
                if (self.check(.comma)) return self.refuseLimitPair();
            } else if (stmt.offset == null and self.match(.kw_offset)) {
                stmt.offset = try self.parseExpr(0);
                if (!self.match(.kw_row)) _ = self.match(.kw_rows);
            } else if (stmt.limit == null and self.matchWord("fetch")) {
                if (!self.matchWord("first")) _ = self.matchWord("next");
                const says_one = self.check(.kw_row) or self.check(.kw_rows);
                stmt.limit = if (says_one)
                    try self.arena.create(ast.Expr, .{ .integer_literal = 1 })
                else
                    try self.parseExpr(0);
                if (!self.match(.kw_row)) _ = self.match(.kw_rows);
                if (self.match(.kw_with)) {
                    if (!self.matchWord("ties")) return error.ParseFailed;
                    stmt.with_ties = true;
                } else {
                    _ = self.matchWord("only");
                }
            } else if (self.check(.kw_limit) or self.check(.kw_offset) or self.checkWord("fetch")) {
                const text = "a query can have one LIMIT and one OFFSET";
                return self.refuse(self.peek(), syntax_error, text, .{});
            } else {
                return;
            }
        }
    }

    /// Parse the body of a SELECT (without CTEs, ORDER BY, LIMIT).
    fn parseSelectBody(self: *Parser, base: ast.SelectStmt) Error!ast.SelectStmt {
        var stmt = base;
        const a = self.alloc();
        const takes_into = self.takes_into;
        self.takes_into = false;
        const takes_no_columns = self.takes_no_columns;
        self.takes_no_columns = false;

        _ = try self.expect(.kw_select);

        if (self.match(.kw_distinct)) {
            // Check for DISTINCT ON (expr, ...)
            if (self.match(.kw_on)) {
                _ = try self.expect(.left_paren);
                var exprs = std.ArrayListUnmanaged(*const ast.Expr).empty;
                while (true) {
                    exprs.append(a, try self.parseExpr(0)) catch return error.OutOfMemory;
                    if (!self.match(.comma)) break;
                }
                _ = try self.expect(.right_paren);
                stmt.distinct = true;
                stmt.distinct_on = exprs.toOwnedSlice(a) catch return error.OutOfMemory;
            } else {
                stmt.distinct = true;
            }
        } else {
            _ = self.match(.kw_all);
        }

        if (!self.endsBeforeColumns()) {
            stmt.columns = try self.parseResultColumns();
        } else if (stmt.distinct) {
            return self.failWith("expected something to select");
        } else if (!takes_no_columns) {
            try self.refuseNoColumns();
        }
        if (self.check(.kw_into)) {
            if (!takes_into) {
                const text = "SELECT ... INTO is not allowed here";
                return self.refuse(self.peek(), syntax_error, text, .{});
            }
            _ = self.advance();
            self.into = try self.parseInto();
        }

        if (self.match(.kw_from)) {
            const from = try self.parseTables();
            stmt.from = from.first;
            stmt.joins = from.joins;
        }

        if (self.match(.kw_where)) {
            stmt.where = try self.parseExpr(0);
        }

        if (self.match(.kw_group)) {
            _ = try self.expect(.kw_by);

            const groups = try group_parser.parse(self);
            stmt.group_by = groups.keys;
            stmt.grouping_sets = groups.sets;
        }

        // HAVING without GROUP BY is about the one group of all rows.
        if (self.match(.kw_having)) stmt.having = try self.parseExpr(0);

        // Parse optional WINDOW clause: WINDOW name AS (...), ...
        if (self.match(.kw_window)) {
            var defs = std.ArrayListUnmanaged(ast.WindowDef).empty;
            while (true) {
                const name = try self.expectIdentifier();
                _ = try self.expect(.kw_as);
                var definition = try self.parseWindow();
                definition.name = name;
                try defs.append(a, definition);
                if (!self.match(.comma)) break;
            }
            stmt.window_defs = defs.toOwnedSlice(a) catch return error.OutOfMemory;
        }

        return stmt;
    }

    /// Check if the next token is a set operation keyword.
    fn peekIsSetOpKeyword(self: *Parser) bool {
        const t = self.peek().type;
        return t == .kw_union or t == .kw_intersect or t == .kw_except;
    }

    /// Consume and return the set operation type.
    fn parseSetOpKeyword(self: *Parser) Error!ast.SetOpType {
        const word = self.advance().type;
        const has_all = self.match(.kw_all);
        if (!has_all) _ = self.match(.kw_distinct);
        return switch (word) {
            .kw_union => if (has_all) .union_all else .@"union",
            .kw_intersect => if (has_all) .intersect_all else .intersect,
            .kw_except => if (has_all) .except_all else .except,
            else => unreachable, // `peekIsSetOpKeyword` has seen it.
        };
    }

    /// Parse a single CTE definition: name [(col1, col2, ...)] AS (SELECT ...)
    fn parseCteDefinition(
        self: *Parser,
        takes_changes: bool,
        is_recursive: bool,
    ) Error!ast.CteDefinition {
        const a = self.alloc();
        const name = try self.expectIdentifier();
        if (is_recursive) try self.with_names.append(self.infra_alloc, name);

        // Optional column aliases come before AS: name(col1, col2) AS (SELECT ...)
        // If next token is '(' it must be column aliases (AS hasn't appeared yet)
        var col_names = std.ArrayListUnmanaged([]const u8).empty;
        if (self.check(.left_paren)) {
            _ = self.advance(); // (
            while (true) {
                col_names.append(a, try self.expectIdentifier()) catch return error.OutOfMemory;
                if (!self.match(.comma)) break;
            }
            _ = try self.expect(.right_paren);
        }

        _ = try self.expect(.kw_as);
        const is_materialized: ?bool = if (self.match(.kw_not)) no: {
            try self.expectWord("MATERIALIZED");
            break :no false;
        } else if (self.matchWord("MATERIALIZED")) true else null;
        _ = try self.expect(.left_paren);
        const body = try self.parseCteBody(takes_changes);
        _ = try self.expect(.right_paren);
        if (!is_recursive) try self.with_names.append(self.infra_alloc, name);

        const cycle = if (self.match(.kw_cycle)) try self.parseCycleClause() else null;

        return .{
            .name = name,
            .body = body,
            .is_materialized = is_materialized,
            .column_names = if (col_names.items.len > 0)
                col_names.toOwnedSlice(a) catch return error.OutOfMemory
            else
                &.{},
            .cycle = cycle,
        };
    }

    fn parseCteBody(self: *Parser, takes_changes: bool) Error!ast.CteDefinition.Body {
        try self.enter();
        defer self.depth -= 1;
        const with_count = self.with_names.items.len;
        defer self.with_names.shrinkRetainingCapacity(with_count);
        const start = self.peek();
        const with: ast.With = if (self.match(.kw_with)) try self.parseWith(false) else .{};
        const word = self.peek();
        if (word.type == .kw_merge) {
            return self.refuse(word, "0A000", "MERGE not supported in WITH query", .{});
        }
        if (try self.parseChange(with)) |change| {
            if (takes_changes) return .{ .change = try self.arena.create(ast.Stmt, change) };
            const text = "WITH clause containing a data-modifying statement " ++
                "must be at the top level";
            return self.refuse(word, "0A000", text, .{});
        }
        const select = try self.parseSelectAfter(start, with);
        return .{ .select = try self.arena.create(ast.SelectStmt, select) };
    }

    /// column [, ...] SET mark [TO value DEFAULT value] [USING path], after CYCLE.
    fn parseCycleClause(self: *Parser) Error!ast.CycleClause {
        const a = self.alloc();
        var columns: std.ArrayList([]const u8) = .empty;
        while (true) {
            try columns.append(a, try self.expectIdentifier());
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.kw_set);
        const mark = try self.expectIdentifier();
        const has_values = self.match(.kw_to);
        const repeated = if (has_values)
            try self.parseExpr(0)
        else
            try self.arena.create(ast.Expr, .{ .boolean_literal = true });
        if (has_values) _ = try self.expect(.kw_default);
        const not_repeated = if (has_values)
            try self.parseExpr(0)
        else
            try self.arena.create(ast.Expr, .{ .boolean_literal = false });
        return .{
            .columns = columns.items,
            .cycle_column = mark,
            .cycle_value = repeated,
            .no_cycle_value = not_repeated,
            .path_column = if (self.match(.kw_using)) try self.expectIdentifier() else null,
        };
    }

    fn parseResultColumns(self: *Parser) Error![]const ast.ResultColumn {
        const a = self.alloc();
        var cols = std.ArrayListUnmanaged(ast.ResultColumn).empty;
        const stars_start = if (self.parts) |parts| parts.stars.items.len else 0;
        while (true) {
            const start = self.peek();
            const column = try self.parseResultColumn();
            try self.noteOutput(start, &column, cols.items.len);
            const is_added = ast.isRowStar(column) and
                try own_function.addFields(self, &cols, column.expr.value.field.row);
            if (!is_added) try cols.append(a, column);
            if (!self.match(.comma)) break;
            // `SELECT a, FROM t` would name a column "from".
            if (self.endsBeforeColumns()) return self.failWith("expected something to select");
        }
        const items = cols.toOwnedSlice(a) catch return error.OutOfMemory;
        // Those of queries inside of this list have theirs already.
        if (self.parts) |parts| for (parts.stars.items[stars_start..]) |*star| {
            if (star.items.len == 0) star.items = items;
        };
        return items;
    }

    /// `column` ends before the next token, and gets the place in its list.
    fn noteOutput(
        self: *Parser,
        start: Token,
        column: *const ast.ResultColumn,
        place: usize,
    ) Error!void {
        const parts = self.parts orelse return;
        const token = self.tokens[self.pos - 1];
        if (column.* != .expr or ast.isRowStar(column.*)) return parts.stars.append(parts.gpa, .{
            .items = &.{},
            .place = place,
            .token = token,
            .before = self.source[start.start..token.start],
        });
        switch (column.*) {
            .all_columns, .table_all_columns => unreachable,
            .expr => |*own| if (own.alias == null) {
                try parts.outputs.append(parts.gpa, .{ .value = own.value, .token = token });
            },
        }
    }

    /// `start` is the first token of the name.
    fn noteTable(
        self: *Parser,
        name: []const u8,
        token: Token,
        alias: *const TableAlias,
    ) Error!void {
        const parts = self.parts orelse return;
        const last = self.tokens[self.pos - 1];
        try parts.tables.append(parts.gpa, .{
            .name = name,
            .token = token,
            .last = if (last.start + last.len != token.start + token.len) last else token,
            .named_count = alias.column_names.len,
        });
    }

    fn parseResultColumn(self: *Parser) Error!ast.ResultColumn {
        if (self.match(.star)) return .all_columns;

        // table.*, or public.table.*
        const has_schema = self.checkAhead(.dot, 1) and self.checkAhead(.dot, 3);
        const star_at: u32 = if (has_schema) 4 else 2;
        const is_name = self.check(.identifier) or self.check(.quoted_identifier);
        if (is_name and self.checkAhead(.dot, star_at - 1) and self.checkAhead(.star, star_at)) {
            const start = self.pos;
            if (has_schema) _ = try self.takeSchema();
            const name = try self.expectIdentifier();
            self.pos += 2;
            // In `u.* IS NULL`, it is the row.
            const has_operator = self.currentPrecedence() > 0 or self.check(.type_cast);
            if (!has_operator) return .{ .table_all_columns = name };
            self.pos = start;
        }

        const expr = try self.parseExpr(0);
        // `NEW.*`, whose name is a keyword, and `(t).*`.
        if (expr.* == .column_ref and std.mem.eql(u8, expr.column_ref.name, "*")) {
            if (expr.column_ref.prefix) |name| return .{ .table_all_columns = name };
        }
        var alias: ?[]const u8 = null;
        if (self.match(.kw_as) or self.isLabel()) alias = try self.expectIdentifier();
        return .{ .expr = .{ .value = expr, .alias = alias } };
    }

    /// Whether the next word is the name of a column, though it has no AS.
    fn isLabel(self: *const Parser) bool {
        const token = self.peek();
        return isName(token) and !keyword.needs_as.contains(token.type) and !self.isFetch();
    }

    /// Whether the next word is the name of a table in the query, though it has no AS.
    fn isAlias(self: *const Parser) bool {
        const token = self.peek();
        return isName(token) and !keyword.goes_on.contains(token.type) and !self.isFetch();
    }

    /// The planner counts on columns, and other queries have no use for a SELECT without them.
    fn refuseNoColumns(self: *Parser) Error!void {
        const text = "only EXISTS and a whole statement can have a SELECT without columns";
        return self.refuse(self.peek(), not_supported, text, .{});
    }

    /// `FETCH FIRST 1 ROW ONLY`
    fn isFetch(self: *const Parser) bool {
        return self.check(.identifier) and self.checkWord("fetch");
    }

    /// Whether the list of SELECT is empty: `EXISTS (SELECT FROM users)`.
    fn endsBeforeColumns(self: *const Parser) bool {
        return self.isFetch() or switch (self.peek().type) {
            .kw_from, .kw_where, .kw_group, .kw_having, .kw_window, .kw_order => true,
            .kw_limit, .kw_offset, .kw_for, .kw_union, .kw_intersect, .kw_except => true,
            .kw_into, .right_paren, .semicolon, .eof => true,
            else => false,
        };
    }

    /// The tables of FROM. A JOIN binds tighter than a comma.
    fn parseTables(self: *Parser) Error!ast.JoinedTables {
        // Those of a query around this one do not count.
        const tables_count = self.tables_count;
        self.tables_count = 0;
        defer self.tables_count = tables_count;
        const first = try self.parseJoinedTables();
        if (!self.check(.comma)) return first;
        var joins: std.ArrayList(ast.JoinClause) = .fromOwnedSlice(@constCast(first.joins));
        while (self.match(.comma)) {
            const next = try self.parseJoinedTables();
            const table = if (next.joins.len == 0)
                next.first
            else
                try self.arena.create(ast.TableRef, .{ .joined = next });
            try joins.append(self.alloc(), .{ .join_type = .cross, .table = table });
        }
        return .{ .first = first.first, .joins = joins.items };
    }

    /// A table and what is joined to it.
    fn parseJoinedTables(self: *Parser) Error!ast.JoinedTables {
        const first = try self.parseTableRef();
        var joins: std.ArrayList(ast.JoinClause) = .empty;
        while (self.peekIsJoinKeyword()) try joins.append(self.alloc(), try self.parseJoin(false));
        return .{ .first = first, .joins = joins.items };
    }

    const TableAlias = struct {
        name: ?[]const u8 = null,
        column_names: []const []const u8 = &.{},
        /// Those of a function that does not say which it gives: `AS t (id INTEGER, name TEXT)`.
        columns: []const ast.FunctionParam = &.{},
    };

    /// `[AS] name [(column, ...)]`, or nothing.
    fn parseTableAlias(self: *Parser) Error!TableAlias {
        const start = self.peek();
        const alias = try self.parseFunctionAlias();
        if (alias.columns.len == 0) return alias;
        return self.refuse(start, "42601", own_function.no_columns_text, .{});
    }

    /// As `parseTableAlias`. The columns can have types.
    fn parseFunctionAlias(self: *Parser) Error!TableAlias {
        if (!self.match(.kw_as) and !self.isAlias()) return .{};
        const name = if (self.check(.left_paren)) null else try self.expectIdentifier();
        if (!self.match(.left_paren)) return .{ .name = name };
        var column_names: std.ArrayList([]const u8) = .empty;
        var columns: std.ArrayList(ast.FunctionParam) = .empty;
        while (true) {
            const column = try self.expectIdentifier();
            const has_type = !self.check(.comma) and !self.check(.right_paren);
            if (has_type or columns.items.len > 0 or name == null) {
                const own = try self.parseTypeOfColumn() orelse try self.parseTypeName() orelse
                    return self.noType("expected data type for column");
                try columns.append(self.alloc(), .{ .name = column, .type = own });
            } else try column_names.append(self.alloc(), column);
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_paren);
        return .{ .name = name, .column_names = column_names.items, .columns = columns.items };
    }

    /// Refuse one more part after `count` of them.
    fn checkParts(self: *Parser, count: usize, comptime text: []const u8) Error!void {
        if (count >= parts_max) return self.refuse(self.peek(), too_complex, text, .{parts_max});
    }

    /// The rows of a query that is nothing but VALUES.
    fn rowsOfValues(stmt: *const ast.SelectStmt) ?[]const []const *const ast.Expr {
        const from = stmt.from orelse return null;
        if (from.* != .values_table or stmt.columns[0] != .all_columns) return null;
        const has_more = stmt.columns.len > 1 or stmt.joins.len > 0 or stmt.where != null or
            stmt.distinct or stmt.group_by.len > 0 or stmt.grouping_sets != null or
            stmt.having != null or stmt.order_by.len > 0 or stmt.limit != null or
            stmt.offset != null or stmt.with.queries.len > 0 or stmt.set_operation != null or
            stmt.window_defs.len > 0;
        return if (has_more or stmt.locking_clauses.len > 0) null else from.values_table.rows;
    }

    /// The table that a function in FROM is. One that gives a value has one row.
    fn functionTable(
        self: *Parser,
        start: Token,
        own: *const own_function.Called,
        given: set_function.Call,
        given_alias: TableAlias,
        with_ordinality: bool,
    ) Error!*const ast.TableRef {
        var alias = given_alias;
        if (alias.name == null) alias.name = aliasOf(given.name);
        var written = given;
        if (own.function == null) {
            written.name = try extension.nameInParser(self, given.name);
            const is_other = written.name.ptr != given.name.ptr;
            if (is_other and alias.name == null) alias.name = given.name;
        }
        const of_statement = if (set_function.find(written.name)) |found|
            found.needs_columns
        else
            false;
        if (with_ordinality and alias.columns.len > 0) {
            const text = "WITH ORDINALITY cannot be used with a column definition list";
            return self.refuse(start, "42601", text, .{});
        }
        if (of_statement and alias.columns.len == 0) {
            return self.refuse(start, "42601", own_function.needs_columns_text, .{});
        }
        const columns = if (of_statement)
            alias.columns
        else
            try own_function.columnsOf(
                self,
                start,
                written.name,
                own.function,
                alias.name,
                alias.columns,
            );
        if (columns.len > 0) return self.arena.create(ast.TableRef, .{ .table_function = .{
            .name = written.name,
            .args = written.args,
            .alias = alias.name,
            .with_ordinality = with_ordinality,
            .column_names = alias.column_names,
            .columns = columns,
            .overload = own.overload,
        } });
        const call = try set_function.standardCall(self.alloc(), written);
        const is_standard = call.name.ptr == written.name.ptr;
        if (set_function.find(call.name) != null) {
            return self.arena.create(ast.TableRef, .{ .table_function = .{
                .name = call.name,
                .args = call.args,
                .alias = alias.name orelse if (is_standard) null else written.name,
                .with_ordinality = with_ordinality,
                .column_names = alias.column_names,
            } });
        }
        if (json_fields.Function.find(call.name) != null) {
            // The columns are the fields of the row, as `unnest` has them.
            const row = try self.alloc().dupe(*const ast.Expr, &.{
                try self.callOf(call.name, call.args),
            });
            const list = try self.arena.create(ast.Expr, .{ .array_constructor = row });
            return self.arena.create(ast.TableRef, .{ .table_function = .{
                .name = "unnest",
                .args = try self.alloc().dupe(*const ast.Expr, &.{list}),
                .alias = alias.name orelse call.name,
                .with_ordinality = with_ordinality,
                .column_names = alias.column_names,
            } });
        }
        const table = alias.name orelse call.name;
        const names = try self.alloc().dupe([]const u8, &.{ table, "ordinality" });
        const given_count = @min(alias.column_names.len, names.len);
        @memcpy(names[0..given_count], alias.column_names[0..given_count]);
        const value: ast.Expr = .{ .function_call = .{
            .name = call.name,
            .args = call.args,
            .overload = own.overload,
        } };
        const values = try self.alloc().dupe(*const ast.Expr, &.{
            try self.arena.create(ast.Expr, value),
            try self.arena.create(ast.Expr, .{ .integer_literal = 1 }),
        });
        const width: usize = if (with_ordinality) 2 else 1;
        return self.arena.create(ast.TableRef, .{ .values_table = .{
            .rows = try self.alloc().dupe([]const *const ast.Expr, &.{values[0..width]}),
            .alias = table,
            .column_names = names[0..width],
            .is_lateral = true,
        } });
    }

    fn parseTableRef(self: *Parser) Error!*const ast.TableRef {
        try self.enter();
        defer self.depth -= 1;
        try self.checkParts(self.tables_count, "a query can join {d} tables at most");
        self.tables_count += 1;
        // Check for LATERAL keyword
        const is_lateral = self.match(.kw_lateral);

        if (self.match(.left_paren)) {
            if (try self.isQueryAt(self.pos)) {
                const stmt = try self.parseSelect();
                _ = try self.expect(.right_paren);
                const alias = try self.parseTableAlias();
                const name = alias.name orelse try self.unnamed();
                const ref: ast.TableRef = if (rowsOfValues(&stmt)) |rows| .{ .values_table = .{
                    .rows = rows,
                    .alias = name,
                    .column_names = alias.column_names,
                    .is_lateral = is_lateral,
                } } else .{ .subquery = .{
                    .select = try self.arena.create(ast.SelectStmt, stmt),
                    .alias = name,
                    .column_names = alias.column_names,
                    .is_lateral = is_lateral,
                } };
                const table = try self.arena.create(ast.TableRef, ref);
                if (!self.match(.kw_match_recognize)) return table;
                return self.parseMatchRecognize(table);
            }
            const first = self.peek();
            const joined = try self.parseJoinedTables();
            if (joined.joins.len == 0 and joined.first.* != .joined) {
                try self.addError(first, "expected SELECT, VALUES or a JOIN in the parentheses");
                return error.ParseFailed;
            }
            _ = try self.expect(.right_paren);
            const alias = try self.parseTableAlias();
            const name = alias.name orelse
                return self.arena.create(ast.TableRef, .{ .joined = joined });
            // The names of its tables end here, as in a query.
            var stmt: ast.SelectStmt = .{ .columns = &.{.all_columns} };
            stmt.from = joined.first;
            stmt.joins = joined.joins;
            return self.arena.create(ast.TableRef, .{ .subquery = .{
                .select = try self.arena.create(ast.SelectStmt, stmt),
                .alias = name,
                .column_names = alias.column_names,
            } });
        }

        const start = self.peek();
        const is_in_schema = self.checkAhead(.dot, 1);
        const is_only = self.checkWord("only") and !is_in_schema;
        const is_function = !is_only and
            self.checkAhead(.left_paren, if (is_in_schema) 3 else 1);
        const table: Readable = if (is_function)
            .{ .name = try self.expectCalled(), .token = start }
        else
            try self.expectReadable();

        // Check for function call: name(...)
        if (self.match(.left_paren)) {
            var args = std.ArrayListUnmanaged(*const ast.Expr).empty;
            const is_spread = try self.parseArguments(start, table.name, &args);
            _ = try self.expect(.right_paren);
            const own = try own_function.findCalled(self, start, table.name, &args, is_spread);

            // Check for WITH ORDINALITY before the alias
            var with_ordinality = false;
            if (self.check(.kw_with)) {
                // Peek ahead: WITH followed by identifier "ordinality"
                const saved_pos = self.pos;
                _ = self.advance(); // consume kw_with
                if (self.peek().type == .identifier and
                    std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "ordinality"))
                {
                    _ = self.advance(); // consume "ordinality"
                    with_ordinality = true;
                } else {
                    // Not WITH ORDINALITY — backtrack
                    self.pos = saved_pos;
                }
            }

            const last = self.tokens[self.pos - 1];
            const alias = try self.parseFunctionAlias();
            if (self.parts) |parts| if (alias.name == null) {
                try parts.bare_calls.append(parts.gpa, .{ .text = table.name, .token = last });
            };
            const func_ref = try self.functionTable(
                start,
                &own,
                .{ .name = table.name, .args = args.items },
                alias,
                with_ordinality,
            );

            // Check for MATCH_RECOGNIZE
            if (self.check(.kw_match_recognize)) {
                _ = self.advance(); // consume kw_match_recognize
                return self.parseMatchRecognize(func_ref);
            }

            return func_ref;
        }

        const alias = try self.parseTableAlias();
        try self.noteTable(table.name, table.token, &alias);

        var tablesample: ?ast.TableSample = null;
        if (self.check(.kw_tablesample) and transition_mod.isOne(table.name)) {
            const text = "TABLESAMPLE clause can only be applied to tables and materialized views";
            return self.refuse(table.token, not_supported, text, .{});
        }
        if (self.match(.kw_tablesample)) {
            tablesample = try self.parseTableSample();
        }

        const table_ref = self.arena.create(ast.TableRef, .{
            .table_name = .{
                .name = table.name,
                .is_in_schema = is_in_schema,
                .is_only = table.is_only,
                .alias = alias.name orelse table.alias,
                .tablesample = tablesample,
            },
        }) catch return error.OutOfMemory;
        if (alias.column_names.len > 0) {
            return self.arena.create(ast.TableRef, .{ .subquery = .{
                .select = try self.arena.create(ast.SelectStmt, try self.rowsOf(table_ref)),
                .alias = alias.name.?,
                .column_names = alias.column_names,
                .is_table = true,
            } });
        }

        // Check for MATCH_RECOGNIZE
        if (self.check(.kw_match_recognize)) {
            _ = self.advance(); // consume kw_match_recognize
            return self.parseMatchRecognize(table_ref);
        }

        return table_ref;
    }

    fn parseTableSample(self: *Parser) Error!ast.TableSample {
        // Parse: method_name ( percent ) [REPEATABLE ( seed )]
        const method_name = try self.expectIdentifier();
        const method: ast.SampleMethod = blk: {
            if (std.ascii.eqlIgnoreCase(method_name, "bernoulli")) break :blk .bernoulli;
            if (std.ascii.eqlIgnoreCase(method_name, "system")) break :blk .system;
            try self.addError(
                self.peek(),
                "unknown TABLESAMPLE method; expected BERNOULLI or SYSTEM",
            );
            return error.ParseFailed;
        };
        _ = try self.expect(.left_paren);
        const pct_expr = try self.parseExpr(0);
        _ = try self.expect(.right_paren);
        const percent: f64 = switch (pct_expr.*) {
            .integer_literal => |n| @as(f64, @floatFromInt(n)),
            .float_literal => |f| f,
            .numeric_literal => |text| std.fmt.parseFloat(f64, text) catch 0,
            else => {
                try self.addError(self.peek(), "TABLESAMPLE percentage must be a numeric literal");
                return error.ParseFailed;
            },
        };
        if (percent < 0.0 or percent > 100.0) {
            try self.addError(self.peek(), "TABLESAMPLE percentage must be between 0 and 100");
            return error.ParseFailed;
        }
        var seed: ?i64 = null;
        if (self.check(.kw_repeatable)) {
            _ = self.advance();
            _ = try self.expect(.left_paren);
            const seed_expr = try self.parseExpr(0);
            _ = try self.expect(.right_paren);
            seed = switch (seed_expr.*) {
                .integer_literal => |n| n,
                else => {
                    try self.addError(self.peek(), "REPEATABLE seed must be an integer literal");
                    return error.ParseFailed;
                },
            };
        }
        return .{ .method = method, .percent = percent, .seed = seed };
    }

    /// Parse MATCH_RECOGNIZE clause: (PARTITION BY ... ORDER BY ... MEASURES ... PATTERN ... DEFINE
    /// ...)
    fn parseMatchRecognize(self: *Parser, source: *const ast.TableRef) Error!*const ast.TableRef {
        const a = self.alloc();
        _ = try self.expect(.left_paren);

        // Parse PARTITION BY (optional)
        var partition_by = std.ArrayListUnmanaged(*const ast.Expr).empty;
        if (self.match(.kw_partition)) {
            _ = try self.expect(.kw_by);
            while (true) {
                partition_by.append(a, try self.parseExpr(0)) catch return error.OutOfMemory;
                if (!self.match(.comma)) break;
            }
        }

        // Parse ORDER BY, MEASURES, ALL/ONE ROWS PER MATCH, AFTER MATCH SKIP in flexible order.
        // These clauses can appear in any order before PATTERN.
        var order_by = std.ArrayListUnmanaged(ast.OrderByItem).empty;
        var measures = std.ArrayListUnmanaged(ast.MeasureItem).empty;
        var rows_per_match: ast.RowsPerMatch = .one_row;
        var after_match_skip: ast.AfterMatchSkip = .past_last_row;

        // Parse optional clauses until we reach PATTERN
        while (!(self.peek().type == .identifier and std.ascii.eqlIgnoreCase(
            self.lexeme(self.peek()),
            "pattern",
        ))) {
            if (self.match(.kw_order)) {
                _ = try self.expect(.kw_by);
                while (true) {
                    const expr = try self.parseExpr(0);
                    var dir: ast.OrderDirection = .asc;
                    if (self.match(.kw_desc)) {
                        dir = .desc;
                    } else {
                        _ = self.match(.kw_asc);
                    }

                    var nulls: ?ast.NullsOrder = null;
                    if (self.peek().type == .identifier and
                        std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "nulls"))
                    {
                        _ = self.advance();
                        if (self.peek().type == .identifier) {
                            const kw = self.lexeme(self.peek());
                            if (std.ascii.eqlIgnoreCase(kw, "first")) {
                                _ = self.advance();
                                nulls = .first;
                            } else if (std.ascii.eqlIgnoreCase(kw, "last")) {
                                _ = self.advance();
                                nulls = .last;
                            }
                        }
                    }

                    order_by.append(
                        a,
                        .{ .expr = expr, .direction = dir, .nulls = nulls },
                    ) catch return error.OutOfMemory;
                    if (!self.match(.comma)) break;
                }
            } else if (self.peek().type == .identifier and
                std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "measures"))
            {
                _ = self.advance(); // consume "measures"
                while (true) {
                    // Optionally consume RUNNING or FINAL keyword (soft keywords)
                    var semantics: ast.MeasureSemantics = .running; // default
                    if (self.peek().type == .identifier) {
                        const lex = self.lexeme(self.peek());
                        if (std.ascii.eqlIgnoreCase(lex, "running")) {
                            _ = self.advance();
                            semantics = .running;
                        } else if (std.ascii.eqlIgnoreCase(lex, "final")) {
                            _ = self.advance();
                            semantics = .final;
                        }
                    }
                    const expr = try self.parseExpr(0);
                    _ = try self.expect(.kw_as);
                    const alias = try self.expectIdentifier();
                    measures.append(
                        a,
                        .{ .expr = expr, .alias = alias, .semantics = semantics },
                    ) catch return error.OutOfMemory;
                    if (!self.match(.comma)) break;
                }
            } else if (self.match(.kw_all)) {
                _ = try self.expect(.kw_rows);
                rows_per_match = .all_rows;
                if (self.peek().type == .identifier and
                    std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "per"))
                {
                    _ = self.advance();
                    if (self.peek().type == .identifier and
                        std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "match"))
                    {
                        _ = self.advance();
                    }
                }
            } else if (self.peek().type == .identifier and
                std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "one"))
            {
                _ = self.advance();
                _ = try self.expect(.kw_row);
                rows_per_match = .one_row;
                if (self.peek().type == .identifier and
                    std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "per"))
                {
                    _ = self.advance();
                    if (self.peek().type == .identifier and
                        std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "match"))
                    {
                        _ = self.advance();
                    }
                }
            } else if (self.match(.kw_after)) {
                if (self.peek().type == .identifier and
                    std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "match"))
                {
                    _ = self.advance();
                }
                _ = try self.expect(.kw_skip);
                if (self.peek().type == .identifier and
                    std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "past"))
                {
                    _ = self.advance();
                    if (self.peek().type == .identifier and
                        std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "last"))
                    {
                        _ = self.advance();
                    }
                    _ = try self.expect(.kw_row);
                    after_match_skip = .past_last_row;
                } else if (self.match(.kw_to)) {
                    if (self.peek().type == .identifier and
                        std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "next"))
                    {
                        _ = self.advance();
                    }
                    _ = try self.expect(.kw_row);
                    after_match_skip = .to_next_row;
                } else {
                    try self.addError(
                        self.peek(),
                        "expected PAST LAST ROW or TO NEXT ROW after AFTER MATCH SKIP",
                    );
                    return error.ParseFailed;
                }
            } else {
                try self.addError(
                    self.peek(),
                    "expected ORDER BY, MEASURES, ALL/ONE ROWS PER MATCH, AFTER MATCH SKIP, " ++
                        "or PATTERN in MATCH_RECOGNIZE",
                );
                return error.ParseFailed;
            }
        }

        // Parse PATTERN (required)
        if (!(self.peek().type == .identifier and std.ascii.eqlIgnoreCase(
            self.lexeme(self.peek()),
            "pattern",
        ))) {
            try self.addError(self.peek(), "expected PATTERN clause in MATCH_RECOGNIZE");
            return error.ParseFailed;
        }
        _ = self.advance(); // consume "pattern"

        _ = try self.expect(.left_paren);
        const pattern = try self.parsePatternExpr();
        _ = try self.expect(.right_paren);

        // Parse DEFINE (optional)
        var define = std.ArrayListUnmanaged(ast.DefineItem).empty;
        if (self.peek().type == .identifier and
            std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "define"))
        {
            _ = self.advance(); // consume "define"
            while (true) {
                const variable = try self.expectIdentifier();
                _ = try self.expect(.kw_as);
                const condition = try self.parseExpr(0);
                define.append(
                    a,
                    .{ .variable = variable, .condition = condition },
                ) catch return error.OutOfMemory;
                if (!self.match(.comma)) break;
            }
        }

        _ = try self.expect(.right_paren);

        // Parse optional AS alias
        var alias: ?[]const u8 = null;
        if (self.match(.kw_as)) {
            alias = try self.expectIdentifier();
        }

        // Create the MATCH_RECOGNIZE TableRef
        const spec = ast.MatchRecognizeSpec{
            .partition_by = partition_by.toOwnedSlice(a) catch return error.OutOfMemory,
            .order_by = order_by.toOwnedSlice(a) catch return error.OutOfMemory,
            .measures = measures.toOwnedSlice(a) catch return error.OutOfMemory,
            .rows_per_match = rows_per_match,
            .after_match_skip = after_match_skip,
            .pattern = pattern,
            .define = define.toOwnedSlice(a) catch return error.OutOfMemory,
        };

        return self.arena.create(ast.TableRef, .{
            .match_recognize = .{ .source = source, .spec = spec, .alias = alias },
        }) catch return error.OutOfMemory;
    }

    /// Parse pattern expression with correct precedence:
    /// alternation (|) < concatenation (juxtaposition) < quantifier (+, *, ?) < grouping ()
    fn parsePatternExpr(self: *Parser) Error!*const ast.PatternNode {
        return self.parsePatternAlternation();
    }

    /// Parse alternation (lowest precedence): A | B | C
    fn parsePatternAlternation(self: *Parser) Error!*const ast.PatternNode {
        const a = self.alloc();
        var nodes = std.ArrayListUnmanaged(*const ast.PatternNode).empty;

        nodes.append(a, try self.parsePatternConcatenation()) catch return error.OutOfMemory;

        while (self.match(.bitwise_or)) {
            nodes.append(a, try self.parsePatternConcatenation()) catch return error.OutOfMemory;
        }

        if (nodes.items.len == 1) {
            return nodes.items[0];
        }

        return self.arena.create(ast.PatternNode, .{
            .alternation = nodes.toOwnedSlice(a) catch return error.OutOfMemory,
        }) catch return error.OutOfMemory;
    }

    /// Parse concatenation (middle precedence): A B C
    fn parsePatternConcatenation(self: *Parser) Error!*const ast.PatternNode {
        const a = self.alloc();
        var nodes = std.ArrayListUnmanaged(*const ast.PatternNode).empty;

        // Keep parsing quantified nodes until we hit a closing paren or bitwise_or
        while (!self.check(.right_paren) and !self.check(.bitwise_or)) {
            nodes.append(a, try self.parsePatternQuantified()) catch return error.OutOfMemory;
        }

        if (nodes.items.len == 0) {
            try self.addError(self.peek(), "expected pattern element");
            return error.ParseFailed;
        }

        if (nodes.items.len == 1) {
            return nodes.items[0];
        }

        return self.arena.create(ast.PatternNode, .{
            .concat = nodes.toOwnedSlice(a) catch return error.OutOfMemory,
        }) catch return error.OutOfMemory;
    }

    /// Parse quantified pattern (higher precedence): A+ B* C?
    fn parsePatternQuantified(self: *Parser) Error!*const ast.PatternNode {
        const node = try self.parsePatternPrimary();

        if (self.match(.plus)) {
            return self.arena.create(ast.PatternNode, .{
                .quantified = .{ .node = node, .quantifier = .one_or_more },
            }) catch return error.OutOfMemory;
        } else if (self.match(.star)) {
            return self.arena.create(ast.PatternNode, .{
                .quantified = .{ .node = node, .quantifier = .zero_or_more },
            }) catch return error.OutOfMemory;
        } else if (self.match(.placeholder)) {
            return self.arena.create(ast.PatternNode, .{
                .quantified = .{ .node = node, .quantifier = .zero_or_one },
            }) catch return error.OutOfMemory;
        }

        return node;
    }

    /// Parse primary pattern: identifier or grouped expression
    fn parsePatternPrimary(self: *Parser) Error!*const ast.PatternNode {
        if (self.match(.left_paren)) {
            try self.enter();
            defer self.depth -= 1;
            const inner = try self.parsePatternExpr();
            _ = try self.expect(.right_paren);
            return self.arena.create(ast.PatternNode, .{
                .group = inner,
            }) catch return error.OutOfMemory;
        }

        if (self.check(.identifier)) {
            const name = try self.expectIdentifier();
            return self.arena.create(ast.PatternNode, .{
                .variable = name,
            }) catch return error.OutOfMemory;
        }

        try self.addError(self.peek(), "expected pattern variable or group");
        return error.ParseFailed;
    }

    fn peekIsClauseKeyword(self: *const Parser) bool {
        const t = self.peek().type;
        return t == .kw_where or t == .kw_order or t == .kw_group or
            t == .kw_having or t == .kw_limit or t == .kw_join or
            t == .kw_inner or t == .kw_left or t == .kw_right or
            t == .kw_full or t == .kw_cross or t == .kw_natural or
            t == .kw_lateral or t == .kw_on or t == .kw_set or
            t == .kw_tablesample;
    }

    fn peekIsJoinKeyword(self: *const Parser) bool {
        const t = self.peek().type;
        return t == .kw_join or t == .kw_inner or t == .kw_left or
            t == .kw_right or t == .kw_full or t == .kw_cross or t == .kw_natural;
    }

    /// In a join that is inside of another one, ON behind CROSS JOIN belongs to the outer one.
    fn parseJoin(self: *Parser, is_inner: bool) Error!ast.JoinClause {
        var join_type: ast.JoinType = .inner;
        var word = self.peek();
        const is_natural = self.match(.kw_natural);
        word.len = self.peek().start - word.start;

        if (self.match(.kw_inner)) {
            join_type = .inner;
        } else if (self.match(.kw_left)) {
            _ = self.match(.kw_outer);
            join_type = .left;
        } else if (self.match(.kw_right)) {
            _ = self.match(.kw_outer);
            join_type = .right;
        } else if (self.match(.kw_full)) {
            _ = self.match(.kw_outer);
            join_type = .full;
        } else if (!is_natural and self.match(.kw_cross)) {
            join_type = .cross;
        }

        _ = try self.expect(.kw_join);

        const has_condition = !is_natural and join_type != .cross;
        const table = if (has_condition) try self.parseJoined() else try self.parseTableRef();
        var on_condition: ?*const ast.Expr = null;
        var using: ?ast.Using = null;
        if (is_natural) {
            using = .{ .columns = null };
            if (self.parts) |parts| {
                const end = self.tokens[self.pos - 1];
                try parts.naturals.append(parts.gpa, .{ .table = table, .end = end, .word = word });
            }
        } else if ((has_condition or !is_inner) and self.match(.kw_on)) {
            on_condition = try self.parseExpr(0);
        } else if (has_condition) {
            if (!self.match(.kw_using)) {
                const text = "expected 'ON' and a condition, or 'USING', after the table of a JOIN";
                try self.addError(self.peek(), text);
                return error.ParseFailed;
            }
            using = try self.parseUsing();
        }

        return .{
            .join_type = join_type,
            .table = table,
            .on_condition = on_condition,
            .using = using,
        };
    }

    /// The right side of a join with a condition. Joins before that condition belong to the right
    /// side: `a JOIN b JOIN c ON x ON y` is `a JOIN (b JOIN c ON x) ON y`.
    fn parseJoined(self: *Parser) Error!*const ast.TableRef {
        const first = try self.parseTableRef();
        if (!self.peekIsJoinKeyword()) return first;
        try self.enter();
        defer self.depth -= 1;
        var joins: std.ArrayList(ast.JoinClause) = .empty;
        while (self.peekIsJoinKeyword()) try joins.append(self.alloc(), try self.parseJoin(true));
        const joined: ast.JoinedTables = .{ .first = first, .joins = joins.items };
        return self.arena.create(ast.TableRef, .{ .joined = joined });
    }

    /// `(column, ...) [AS alias]`
    fn parseUsing(self: *Parser) Error!ast.Using {
        _ = try self.expect(.left_paren);
        var columns: std.ArrayList([]const u8) = .empty;
        while (true) {
            try columns.append(self.alloc(), try self.expectIdentifier());
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_paren);
        const alias = if (self.match(.kw_as)) try self.expectIdentifier() else null;
        return .{ .columns = columns.items, .alias = alias };
    }

    // ── INSERT ──────────────────────────

    fn parseInsert(self: *Parser) Error!ast.InsertStmt {
        const a = self.alloc();
        _ = try self.expect(.kw_insert);
        _ = try self.expect(.kw_into);

        try self.checkChanged();
        const table = try self.expectRelation();
        const alias = if (self.match(.kw_as)) try self.expectIdentifier() else aliasOf(table);

        const has_columns = self.check(.left_paren) and !try self.peekIsQuery();
        const parts = if (has_columns) try self.parseInsertedColumns() else null;
        var columns = if (parts) |own| own.columns else null;
        const overriding = try self.parseOverriding();
        var rows = std.ArrayListUnmanaged([]const *const ast.Expr).empty;
        var query: ?*const ast.SelectStmt = null;
        // VALUES can have DEFAULT here, so it is no query.
        if (!self.check(.kw_values) and try self.peekIsQuery()) {
            query = try self.arena.create(ast.SelectStmt, try self.parseSelect());
            if (parts) |own| query = try self.insertedQuery(&own, query.?);
        } else if (columns == null and self.match(.kw_default)) {
            // One row without any value of its own.
            _ = try self.expect(.kw_values);
            columns = &.{};
            try rows.append(a, &.{});
        } else {
            _ = try self.expect(.kw_values);
            while (true) {
                const start = self.peek();
                const row = try self.parseInsertRow();
                try rows.append(a, if (parts) |own|
                    try self.insertedRow(start, &own, row)
                else
                    row);
                if (!self.match(.comma)) break;
            }
        }

        var on_conflict: ?*const ast.OnConflictClause = null;
        if (self.match(.kw_on)) {
            _ = try self.expect(.kw_conflict);

            var conflict_target: ?ast.ConflictTarget = null;
            if (self.match(.left_paren)) {
                const items = try self.parseIndexItems();
                const has_condition = self.match(.kw_where);
                conflict_target = .{ .index = .{
                    .items = items,
                    .condition = if (has_condition) try self.parseExpr(0) else null,
                } };
            } else if (self.match(.kw_on)) {
                _ = try self.expect(.kw_constraint);
                conflict_target = .{ .constraint = try self.expectIdentifier() };
            }

            _ = try self.expect(.kw_do);

            var action: ast.OnConflictAction = .nothing;
            var assignments: []const ast.Assignment = &.{};
            var condition: ?*const ast.Expr = null;

            if (self.match(.kw_nothing)) {
                action = .nothing;
            } else {
                _ = try self.expect(.kw_update);
                _ = try self.expect(.kw_set);

                action = .update;
                assignments = try self.parseAssignments(alias orelse table);
                if (self.match(.kw_where)) condition = try self.parseExpr(0);
            }

            const oc = try a.create(ast.OnConflictClause);
            oc.* = .{
                .conflict_target = conflict_target,
                .action = action,
                .assignments = assignments,
                .where = condition,
            };
            on_conflict = oc;
        }

        var returning: ?[]const ast.ResultColumn = null;
        if (self.match(.kw_returning)) {
            returning = try self.parseResultColumns();
        }

        return .{
            .table = table,
            .alias = alias,
            .columns = columns,
            .overriding = overriding,
            .values = rows.toOwnedSlice(a) catch return error.OutOfMemory,
            .query = query,
            .on_conflict = on_conflict,
            .returning = returning,
        };
    }

    /// What gets the values of a new row.
    const Inserted = struct {
        columns: []const []const u8,
        /// `home.city` or `list[1]` among the columns. Empty if there is nothing like that.
        parts: []const Assigned,
    };

    fn parseInsertedColumns(self: *Parser) Error!Inserted {
        _ = try self.expect(.left_paren);
        var parts: std.ArrayList(Assigned) = .empty;
        var columns: std.ArrayList([]const u8) = .empty;
        var has_parts = false;
        while (true) {
            const part = try self.parseAssigned(null);
            const is_there = part.steps.len > 0 and for (parts.items) |*other| {
                if (other.steps.len > 0 and std.mem.eql(u8, other.column, part.column)) break true;
            } else false;
            if (part.steps.len > 0) has_parts = true;
            try parts.append(self.alloc(), part);
            if (!is_there) try columns.append(self.alloc(), part.column);
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_paren);
        return .{ .columns = columns.items, .parts = if (has_parts) parts.items else &.{} };
    }

    /// The values of the columns, where one can be made of several.
    fn insertedRow(
        self: *Parser,
        start: Token,
        to: *const Inserted,
        row: []const *const ast.Expr,
    ) Error![]const *const ast.Expr {
        if (to.parts.len == 0) return row;
        if (row.len != to.parts.len) {
            const text = "INSERT has more {s} than {s}";
            const has_more = row.len > to.parts.len;
            return self.refuse(start, syntax_error, text, .{
                if (has_more) "expressions" else "target columns",
                if (has_more) "target columns" else "expressions",
            });
        }
        var assignments: std.ArrayList(ast.Assignment) = .empty;
        for (to.parts, row) |part, value| try self.assign(&assignments, part, value);
        const values = try self.alloc().alloc(*const ast.Expr, assignments.items.len);
        for (values, assignments.items) |*value, *assignment| value.* = assignment.value;
        return values;
    }

    /// `SELECT q.a, (NULL with q.b in its field) FROM (query) AS q (a, b)`
    fn insertedQuery(
        self: *Parser,
        to: *const Inserted,
        query: *const ast.SelectStmt,
    ) Error!*const ast.SelectStmt {
        if (to.parts.len == 0) return query;
        const name = try self.unnamed();
        const names = try self.alloc().alloc([]const u8, to.parts.len);
        var assignments: std.ArrayList(ast.Assignment) = .empty;
        for (names, to.parts) |*column, part| {
            column.* = try self.unnamed();
            const value: ast.Expr = .{ .column_ref = .{ .prefix = name, .name = column.* } };
            try self.assign(&assignments, part, try self.arena.create(ast.Expr, value));
        }
        const items = try self.alloc().alloc(ast.ResultColumn, assignments.items.len);
        for (items, assignments.items) |*item, *assignment| {
            item.* = .{ .expr = .{ .value = assignment.value, .alias = assignment.column } };
        }
        return self.arena.create(ast.SelectStmt, .{
            .columns = items,
            .from = try self.arena.create(ast.TableRef, .{ .subquery = .{
                .select = query,
                .alias = name,
                .column_names = names,
                .names_all = true,
            } }),
        });
    }

    /// `(a, b)`, or null if there is no parenthesis.
    pub fn parseColumnNames(self: *Parser) Error!?[]const []const u8 {
        if (!self.match(.left_paren)) return null;
        var names: std.ArrayList([]const u8) = .empty;
        while (true) {
            try names.append(self.alloc(), try self.expectIdentifier());
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_paren);
        return names.items;
    }

    fn parseOverriding(self: *Parser) Error!ast.Overriding {
        if (!self.matchWord("overriding")) return .nothing;
        const is_user = self.matchWord("user");
        if (!is_user) try self.expectWord("system");
        try self.expectWord("value");
        return if (is_user) .user_value else .system_value;
    }

    fn parseInsertRow(self: *Parser) Error![]const *const ast.Expr {
        const a = self.alloc();
        _ = try self.expect(.left_paren);
        var values: std.ArrayList(*const ast.Expr) = .empty;
        while (true) {
            try values.append(a, try self.parseNewValue());
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_paren);
        return values.toOwnedSlice(a);
    }

    /// The value that INSERT or UPDATE gives to a column: an expression, or DEFAULT.
    fn parseNewValue(self: *Parser) Error!*const ast.Expr {
        if (!self.match(.kw_default)) return self.parseExpr(0);
        const expr = try self.alloc().create(ast.Expr);
        expr.* = .column_default;
        return expr;
    }

    // ── UPDATE ──────────────────────────

    fn parseUpdate(self: *Parser) Error!ast.UpdateStmt {
        _ = try self.expect(.kw_update);
        try self.checkChanged();
        const table = try self.expectTarget();
        const alias = try self.parseTargetAlias() orelse table.alias;
        _ = try self.expect(.kw_set);

        const assignments = try self.parseAssignments(alias orelse table.name);
        const from = if (self.match(.kw_from)) try self.parseTables() else null;

        var where: ?*const ast.Expr = null;
        if (self.match(.kw_where)) {
            where = try self.parseChangeCondition(table.name, alias);
        }

        var returning: ?[]const ast.ResultColumn = null;
        if (self.match(.kw_returning)) {
            returning = try self.parseResultColumns();
        }

        return .{
            .table = table.name,
            .is_only = table.is_only,
            .alias = alias,
            .assignments = assignments,
            .from = from,
            .where = where,
            .returning = returning,
        };
    }

    /// Another name for the table that UPDATE, DELETE or MERGE changes. AS can be left out.
    fn parseTargetAlias(self: *Parser) Error!?[]const u8 {
        const is_name = self.isAlias() and !self.check(.kw_set);
        return if (self.match(.kw_as) or is_name) try self.expectIdentifier() else null;
    }

    /// `a = 1, b = DEFAULT, c[2] = 3, (d, e) = (4, 5)`, behind SET. The table has the name `target`
    /// in the statement.
    fn parseAssignments(self: *Parser, target: []const u8) Error![]const ast.Assignment {
        var assignments: std.ArrayList(ast.Assignment) = .empty;
        while (true) {
            if (self.check(.left_paren)) {
                try self.parseRowAssignment(target, &assignments);
            } else {
                const place = try self.parseAssigned(target);
                _ = try self.expect(.equals);
                try self.assign(&assignments, place, try self.parseNewValue());
            }
            if (!self.match(.comma)) return assignments.items;
        }
    }

    /// What gets a value: a column, or a part of the array or the row in it.
    const Assigned = struct {
        column: []const u8,
        /// The value of the column so far.
        whole: *const ast.Expr,
        steps: []const ast.PartStep,
        token: Token,
    };

    /// `target` is null for a new row, which has no values so far.
    fn parseAssigned(self: *Parser, target: ?[]const u8) Error!Assigned {
        const token = self.peek();
        const column = try self.expectIdentifier();
        const whole: ast.Expr = if (target) |table|
            .{ .column_ref = .{ .prefix = table, .name = column } }
        else
            .null_literal;
        var steps: std.ArrayList(ast.PartStep) = .empty;
        while (true) {
            if (self.match(.dot)) {
                const name = try self.expectIdentifier();
                try steps.append(self.alloc(), .{ .field = .{ .name = name } });
            } else if (self.check(.left_bracket)) {
                const places = try self.parseArrayPlaces();
                try steps.append(self.alloc(), .{ .elements = places });
            } else break;
        }
        return .{
            .column = column,
            .whole = try self.arena.create(ast.Expr, whole),
            .steps = steps.items,
            .token = token,
        };
    }

    /// For `c[2] = 3`, the column gets the whole array with this change, and with the ones before.
    fn assign(
        self: *Parser,
        assignments: *std.ArrayList(ast.Assignment),
        place: Assigned,
        value: *const ast.Expr,
    ) Error!void {
        if (place.steps.len == 0) {
            return assignments.append(self.alloc(), .{ .column = place.column, .value = value });
        }
        if (value.* == .column_default) {
            const is_field = place.steps[0] == .field;
            return self.refuse(place.token, "0A000", "cannot set {s} to DEFAULT", .{
                if (is_field) "a subfield" else "an array element",
            });
        }
        const before: ?*ast.Assignment = for (assignments.items) |*other| {
            const is_part = other.value.* == .part_change;
            if (is_part and std.mem.eql(u8, other.column, place.column)) break other;
        } else null;
        const change = try self.arena.create(ast.Expr, .{ .part_change = .{
            .whole = if (before) |other| other.value else place.whole,
            .steps = place.steps,
            .value = value,
        } });
        if (before) |other| {
            other.value = change;
        } else try assignments.append(self.alloc(), .{ .column = place.column, .value = change });
    }

    /// `(a, b) = (1, 2)`, `(a, b) = ROW(1, 2)` or `(a, b) = (SELECT ...)`.
    fn parseRowAssignment(
        self: *Parser,
        target: []const u8,
        assignments: *std.ArrayList(ast.Assignment),
    ) Error!void {
        _ = try self.expect(.left_paren);
        var places: std.ArrayList(Assigned) = .empty;
        while (true) {
            try places.append(self.alloc(), try self.parseAssigned(target));
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_paren);
        _ = try self.expect(.equals);
        const start = self.peek();
        if (start.type == .left_paren and try self.isQueryAt(self.pos + 1)) {
            _ = self.advance();
            const query = try self.parseSelect();
            _ = try self.expect(.right_paren);
            return self.assignQuery(assignments, places.items, query);
        }

        const is_named = self.match(.kw_row);
        const values = if (is_named or self.check(.left_paren)) try self.parseInsertRow() else &.{};
        // One value in parentheses is that value, and no row.
        if (!is_named and values.len < 2) {
            const text = "source for a multiple-column UPDATE item must be a sub-SELECT or " ++
                "ROW() expression";
            return self.refuse(start, "0A000", text, .{});
        }
        if (values.len != places.items.len) {
            const text = "number of columns does not match number of values";
            return self.refuse(start, syntax_error, text, .{});
        }
        for (places.items, values) |place, value| try self.assign(assignments, place, value);
    }

    /// Each column gets a query of its own for its place in the row of `query`.
    fn assignQuery(
        self: *Parser,
        assignments: *std.ArrayList(ast.Assignment),
        places: []const Assigned,
        query: ast.SelectStmt,
    ) Error!void {
        const name = try self.unnamed();
        const columns = try self.alloc().alloc([]const u8, places.len);
        for (columns, places) |*column, place| {
            // Two parts of a value need names of their own.
            column.* = if (place.steps.len > 0) try self.unnamed() else place.column;
        }
        const row = try self.arena.create(ast.TableRef, .{ .subquery = .{
            .select = try self.arena.create(ast.SelectStmt, query),
            .alias = name,
            .column_names = columns,
            .names_all = true,
        } });
        for (columns, places) |column, place| {
            const value = try self.arena.create(ast.Expr, .{
                .column_ref = .{ .name = column, .prefix = name },
            });
            const outputs = [_]ast.ResultColumn{.{ .expr = .{ .value = value } }};
            const select = try self.arena.create(ast.SelectStmt, .{
                .columns = try self.arena.dupeSlice(ast.ResultColumn, &outputs),
                .from = row,
            });
            const scalar = try self.arena.create(ast.Expr, .{ .subquery = select });
            try self.assign(assignments, place, scalar);
        }
    }

    // ── DELETE ──────────────────────────

    /// Behind WHERE, in UPDATE and DELETE.
    fn parseChangeCondition(
        self: *Parser,
        table: []const u8,
        alias: ?[]const u8,
    ) Error!*const ast.Expr {
        if (!self.matchWords(&.{ "CURRENT", "OF" })) return self.parseExpr(0);
        return cursor.conditionOf(self, table, alias);
    }

    fn parseDelete(self: *Parser) Error!ast.DeleteStmt {
        _ = try self.expect(.kw_delete);
        _ = try self.expect(.kw_from);
        try self.checkChanged();
        const table = try self.expectTarget();
        const alias = try self.parseTargetAlias() orelse table.alias;
        const using = if (self.match(.kw_using)) try self.parseTables() else null;

        var where: ?*const ast.Expr = null;
        if (self.match(.kw_where)) {
            where = try self.parseChangeCondition(table.name, alias);
        }

        var returning: ?[]const ast.ResultColumn = null;
        if (self.match(.kw_returning)) {
            returning = try self.parseResultColumns();
        }

        return .{
            .table = table.name,
            .is_only = table.is_only,
            .alias = alias,
            .using = using,
            .where = where,
            .returning = returning,
        };
    }

    // ── MERGE ──────────────────────────

    fn parseMerge(self: *Parser) Error!ast.MergeStmt {
        _ = try self.expect(.kw_merge);
        _ = try self.expect(.kw_into);
        try self.checkChanged();
        const target = try self.expectTarget();
        const target_alias = try self.parseTargetAlias() orelse target.alias;

        _ = try self.expect(.kw_using);
        const tables = try self.parseJoinedTables();
        const source = if (tables.joins.len == 0)
            tables.first
        else
            try self.arena.create(ast.TableRef, .{ .joined = tables });
        _ = try self.expect(.kw_on);
        const on = try self.parseExpr(0);

        var clauses: std.ArrayList(ast.MergeWhenClause) = .empty;
        while (self.check(.kw_when)) {
            const clause = try self.parseMergeWhen(target_alias orelse target.name);
            for (clauses.items) |before| {
                if (before.condition != clause.condition or before.extra_cond != null) continue;
                const text = "a WHEN clause before this one takes all of its rows";
                try self.addError(self.peek(), text);
                return error.ParseFailed;
            }
            try clauses.append(self.alloc(), clause);
        }
        if (clauses.items.len == 0) {
            try self.addError(self.peek(), "MERGE must have at least one WHEN clause");
            return error.ParseFailed;
        }
        return .{
            .target = target.name,
            .is_only = target.is_only,
            .target_alias = target_alias,
            .source = source,
            .on = on,
            .when_clauses = clauses.items,
        };
    }

    fn parseMergeWhen(self: *Parser, target: []const u8) Error!ast.MergeWhenClause {
        _ = try self.expect(.kw_when);
        const is_matched = !self.match(.kw_not);
        _ = try self.expect(.kw_matched);
        var condition: ast.MergeMatchCondition = if (is_matched) .matched else .not_matched;
        if (!is_matched and self.match(.kw_by)) {
            if (self.match(.kw_source)) {
                condition = .not_matched_source;
            } else {
                _ = try self.expect(.kw_target);
            }
        }
        const extra = if (self.match(.kw_and)) try self.parseExpr(0) else null;
        _ = try self.expect(.kw_then);
        const action = try self.parseMergeAction(target);
        const is_allowed = switch (action) {
            .nothing => true,
            .insert => condition == .not_matched,
            .update, .delete => condition != .not_matched,
        };
        if (!is_allowed) {
            const text = if (condition == .not_matched)
                "WHEN NOT MATCHED takes INSERT or DO NOTHING"
            else
                "INSERT needs WHEN NOT MATCHED";
            try self.addError(self.peek(), text);
            return error.ParseFailed;
        }
        return .{ .condition = condition, .extra_cond = extra, .action = action };
    }

    fn parseMergeAction(self: *Parser, target: []const u8) Error!ast.MergeAction {
        if (self.match(.kw_delete)) return .delete;
        if (self.match(.kw_do)) {
            _ = try self.expect(.kw_nothing);
            return .nothing;
        }
        if (self.match(.kw_update)) {
            _ = try self.expect(.kw_set);
            return .{ .update = .{ .assignments = try self.parseAssignments(target) } };
        }
        if (!self.match(.kw_insert)) {
            const text = "expected UPDATE, DELETE, INSERT or DO NOTHING after THEN";
            try self.addError(self.peek(), text);
            return error.ParseFailed;
        }
        const parts = if (self.check(.left_paren)) try self.parseInsertedColumns() else null;
        if (parts == null and self.match(.kw_default)) {
            _ = try self.expect(.kw_values);
            return .{ .insert = .{ .columns = &.{}, .values = &.{} } };
        }
        const overriding = try self.parseOverriding();
        _ = try self.expect(.kw_values);
        const start = self.peek();
        const row = try self.parseInsertRow();
        return .{ .insert = .{
            .columns = if (parts) |own| own.columns else null,
            .overriding = overriding,
            .values = if (parts) |own| try self.insertedRow(start, &own, row) else row,
        } };
    }

    // ── CREATE ──────────────────────────

    fn parseCreate(self: *Parser) Error!ast.Stmt {
        _ = try self.expect(.kw_create);

        // CREATE OR REPLACE (VIEW, FUNCTION, or TRIGGER)
        if (self.check(.kw_or)) {
            // Peek ahead to determine if it's VIEW, FUNCTION, or TRIGGER
            if (self.checkAhead(.kw_view, 2)) {
                return .{ .create_view = try self.parseCreateView(true) };
            }
            if (self.checkAhead(.kw_replace, 1)) {
                const start = self.pos;
                self.pos += 2;
                if (self.matchTemporary()) {
                    self.makes_temporary = true;
                    defer self.makes_temporary = false;
                    var view = try self.parseCreateView(false);
                    view.or_replace = true;
                    return .{ .create_view = view };
                }
                self.pos = start;
            }
            if (self.checkAhead(.kw_function, 2) or self.wordsAhead(&.{"procedure"}, 2)) {
                return .{ .create_function = try self.parseCreateFunction(true) };
            }
            if (self.wordsAhead(&.{"aggregate"}, 2)) {
                self.pos += 3;
                return .{ .create_function = try own_aggregate.parse(self, true) };
            }
            if (self.checkAhead(.kw_trigger, 2) or self.checkAhead(.kw_constraint, 2)) {
                return .{ .create_trigger = try self.parseCreateTrigger(true) };
            }
            if (self.checkAhead(.kw_role, 2)) {
                self.pos += 3; // OR REPLACE ROLE
                return .{ .create_role = try role.parseCreate(self, .role, true) };
            }
            try self.addError(
                self.peek(),
                "expected VIEW, FUNCTION, TRIGGER, or ROLE after CREATE OR REPLACE",
            );
            return error.ParseFailed;
        }
        if (self.check(.kw_view)) {
            return .{ .create_view = try self.parseCreateView(false) };
        }
        if (self.check(.kw_function) or self.checkWord("procedure")) {
            return .{ .create_function = try self.parseCreateFunction(false) };
        }
        if (self.matchWord("aggregate")) {
            return .{ .create_function = try own_aggregate.parse(self, false) };
        }
        if (self.match(.kw_unique)) {
            return .{ .create_index = try self.parseCreateIndex(true) };
        }
        if (self.check(.kw_index)) {
            return .{ .create_index = try self.parseCreateIndex(false) };
        }
        if (self.check(.kw_table)) {
            return .{ .create_table = try self.parseCreateTable() };
        }
        if (self.matchTemporary()) return self.parseTemporary();
        if (self.match(.kw_materialized)) {
            return .{ .create_table = try self.parseMaterializedView() };
        }
        if (self.matchWord("unlogged")) {
            // Its rows are as safe as those of any other table.
            if (self.check(.kw_table)) return .{ .create_table = try self.parseCreateTable() };
            if (self.matchWord("sequence")) return self.parseCreateSequence();
            try self.addError(self.peek(), "expected TABLE or SEQUENCE after UNLOGGED");
            return error.ParseFailed;
        }
        if (self.check(.kw_type)) {
            return .{ .create_type = try self.parseCreateType() };
        }
        if (self.check(.kw_domain)) {
            return .{ .create_domain = try self.parseCreateDomain() };
        }
        if (self.check(.kw_trigger) or self.check(.kw_constraint)) {
            return .{ .create_trigger = try self.parseCreateTrigger(false) };
        }
        if (role.matchKind(self)) |word| {
            return .{ .create_role = try role.parseCreate(self, word, false) };
        }
        if (self.check(.kw_policy)) {
            return .{ .create_policy = try self.parseCreatePolicy() };
        }
        if (self.matchWord("schema")) return .{ .schema = try schema_mod.parseCreate(self) };
        if (self.matchWord("sequence")) return self.parseCreateSequence();
        if (self.matchWord("database")) return self.failDatabase(.create);
        if (self.matchWord("extension")) return .{ .extension = try extension.parseCreate(self) };

        try self.addError(
            self.peek(),
            "expected TABLE, VIEW, INDEX, SEQUENCE, TYPE, DOMAIN, FUNCTION, TRIGGER, ROLE, " ++
                "SCHEMA, EXTENSION or POLICY after CREATE",
        );
        return error.ParseFailed;
    }

    /// Behind CREATE MATERIALIZED.
    fn parseMaterializedView(self: *Parser) Error!ast.CreateTableStmt {
        _ = try self.expect(.kw_view);
        const if_not_exists = try self.matchIfNotExists();
        const name = try self.expectNewName();
        const names = if (self.check(.left_paren)) try self.parseNameList() else &.{};
        try storage_option.parseOfTable(self);
        try storage_option.parseTablespace(self);
        _ = try self.expect(.kw_as);
        self.names_temporary = false;
        const start = self.peek();
        const query = try self.arena.create(ast.SelectStmt, try self.parseSelect());
        if (self.names_temporary and self.path.is_of_session) {
            const text = "materialized views must not use temporary tables or views";
            return self.refuse(start, not_supported, text, .{});
        }
        const text = try self.sourceSince(start.start);
        return .{
            .name = name,
            .if_not_exists = if_not_exists,
            .as_select = query,
            .column_names = names,
            .has_data = try self.parseWithData(),
            .view_text = text,
        };
    }

    /// Behind REFRESH.
    fn parseRefresh(self: *Parser) Error!ast.RefreshStmt {
        _ = try self.expect(.kw_materialized);
        _ = try self.expect(.kw_view);
        const is_concurrent = self.matchWord("concurrently");
        const name = try self.expectRelation();
        const start = self.peek();
        const has_data = try self.parseWithData();
        if (is_concurrent and !has_data) {
            const text = "CONCURRENTLY and WITH NO DATA options cannot be used together";
            return self.refuse(start, syntax_error, text, .{});
        }
        return .{ .name = name, .is_concurrent = is_concurrent, .has_data = has_data };
    }

    fn matchTemporary(self: *Parser) bool {
        const start = self.pos;
        if (!self.matchWord("global")) _ = self.match(.kw_local);
        if (self.match(.kw_temp) or self.match(.kw_temporary)) return true;
        self.pos = start;
        return false;
    }

    /// Behind CREATE TEMP.
    fn parseTemporary(self: *Parser) Error!ast.Stmt {
        self.makes_temporary = true;
        defer self.makes_temporary = false;
        if (self.check(.kw_table)) return .{ .create_table = try self.parseCreateTable() };
        if (self.check(.kw_view)) return .{ .create_view = try self.parseCreateView(false) };
        if (self.matchWord("sequence")) return self.parseCreateSequence();
        try self.addError(self.peek(), "expected TABLE, VIEW or SEQUENCE after TEMPORARY");
        return error.ParseFailed;
    }

    /// What comes behind the name in CREATE TABLE AS, or null if there is no query. Then the parser
    /// is still behind the name.
    fn parseTableAs(self: *Parser) Error!?ast.CreateTableStmt {
        const start = self.pos;
        const names = if (self.isNameListAhead()) try self.parseNameList() else &.{};
        try storage_option.parseOfTable(self);
        const on_commit = try temporary.parseOnCommit(self);
        try storage_option.parseTablespace(self);
        if (!self.match(.kw_as)) {
            self.pos = start;
            return null;
        }
        const execute = if (self.matchWord("EXECUTE"))
            try named_statement.parseExecute(self)
        else
            null;
        const query = if (execute != null)
            null
        else
            try self.arena.create(ast.SelectStmt, try self.parseSelect());
        return .{
            .name = "",
            .as_select = query,
            .as_execute = execute,
            .column_names = names,
            .has_data = try self.parseWithData(),
            .on_commit = on_commit,
        };
    }

    /// Whether names in parentheses come, and not the columns of CREATE TABLE.
    fn isNameListAhead(self: *const Parser) bool {
        if (!self.check(.left_paren)) return false;
        var end: u32 = 2;
        while (self.checkAhead(.comma, end)) end += 2;
        return self.checkAhead(.right_paren, end);
    }

    /// `WITH DATA` or `WITH NO DATA` behind a query.
    fn parseWithData(self: *Parser) Error!bool {
        if (!self.match(.kw_with)) return true;
        const has_data = !self.match(.kw_no);
        if (self.matchWord("data")) return has_data;
        try self.addError(self.peek(), "expected DATA");
        return error.ParseFailed;
    }

    fn parseCreateTable(self: *Parser) Error!ast.CreateTableStmt {
        const a = self.alloc();
        _ = try self.expect(.kw_table);

        const if_not_exists = try self.matchIfNotExists();

        const name = try self.expectNewName();
        self.row_table = name;

        if (try self.parseTableAs()) |found| {
            var create = found;
            create.if_not_exists = if_not_exists;
            create.name = name;
            return create;
        }
        if (self.match(.kw_partition)) {
            var create = try partition_syntax.parseOf(self);
            create.if_not_exists = if_not_exists;
            create.name = name;
            return create;
        }

        // Regular CREATE TABLE with column definitions
        _ = try self.expect(.left_paren);

        var columns = std.ArrayListUnmanaged(ast.ColumnDef).empty;
        var table_constraints = std.ArrayListUnmanaged(ast.TableConstraint).empty;
        var likes: std.ArrayList(ast.LikeClause) = .empty;

        while (!self.check(.right_paren) and !self.check(.eof)) {
            if (self.peekIsTableConstraint()) {
                var constraint = try self.parseTableConstraint();
                constraint.flags.is_not_valid = false; // No row is older.
                try table_constraints.append(a, constraint);
            } else if (self.match(.kw_like)) {
                try likes.append(a, try self.parseLike(columns.items.len));
            } else {
                columns.append(a, try self.parseColumnDef()) catch return error.OutOfMemory;
            }
            if (!try self.matchComma()) break;
        }

        _ = try self.expect(.right_paren);
        const partition_by = try partition_syntax.parseBy(self);
        try storage_option.parseOfTable(self);

        var without_rowid = false;
        var strict = false;
        while (self.check(.kw_without) or self.check(.kw_strict)) {
            if (self.match(.kw_without)) {
                _ = try self.expect(.kw_rowid);
                without_rowid = true;
            } else if (self.match(.kw_strict)) {
                strict = true;
            }
            _ = self.match(.comma);
        }
        const on_commit = try temporary.parseOnCommit(self);
        try storage_option.parseTablespace(self);

        return .{
            .if_not_exists = if_not_exists,
            .name = name,
            .columns = columns.toOwnedSlice(a) catch return error.OutOfMemory,
            .table_constraints = table_constraints.toOwnedSlice(a) catch return error.OutOfMemory,
            .without_rowid = without_rowid,
            .strict = strict,
            .likes = likes.items,
            .as_select = null,
            .on_commit = on_commit,
            .partition_by = partition_by,
        };
    }

    fn parseLike(self: *Parser, place: usize) Error!ast.LikeClause {
        var like: ast.LikeClause = .{ .table = try self.expectRelation(), .place = place };
        while (true) {
            const is_included = self.matchWord("including");
            if (!is_included and !self.matchWord("excluding")) return like;
            if (self.match(.kw_all)) {
                like.including = if (is_included) .{
                    .comments = true,
                    .constraints = true,
                    .defaults = true,
                    .generated = true,
                    .identity = true,
                    .indexes = true,
                } else .{};
                continue;
            }
            const token = self.peek();
            // These say how PostgreSQL stores the rows and looks for them.
            const has_no_meaning = self.matchWord("compression") or
                self.matchWord("statistics") or self.matchWord("storage");
            if (has_no_meaning) continue;
            inline for (@typeInfo(ast.LikeClause.Including).@"struct".field_names) |name| {
                if (self.matchWord(name)) {
                    @field(like.including, name) = is_included;
                    break;
                }
            } else {
                try self.addError(token, "expected ALL, COMMENTS, CONSTRAINTS, DEFAULTS, " ++
                    "GENERATED, IDENTITY or INDEXES");
                return error.ParseFailed;
            }
        }
    }

    fn parseColumnDef(self: *Parser) Error!ast.ColumnDef {
        const name = try self.expectIdentifier();

        const start = self.peek();
        const type_name = try self.parseTypeName();
        if (type_name) |*found| try self.checkStoredType(start, found);
        try storage_option.parseOfColumn(self);
        // A column can do without a type, but not with a name that is none.
        const has_name = self.check(.identifier) or self.check(.quoted_identifier);
        if (type_name == null and has_name and !self.checkWord("generated")) {
            return self.noType("");
        }
        return self.parseColumnRest(name, type_name);
    }

    /// What comes behind the type of a column.
    pub fn parseColumnRest(
        self: *Parser,
        name: []const u8,
        type_name: ?ast.TypeName,
    ) Error!ast.ColumnDef {
        const a = self.alloc();
        var constraints: std.ArrayList(ast.ColumnConstraint) = .empty;
        var generated: Generated = .{};
        while (true) {
            if (self.peekIsColumnConstraint()) {
                try constraints.append(a, try self.parseColumnConstraint() orelse continue);
            } else if (self.checkWord("generated")) {
                try self.parseGenerated(name, &generated);
            } else if (self.matchWord("collate")) {
                try self.parseCollation();
            } else break;
        }

        return .{
            .name = name,
            .data_type = if (type_name) |found| found.data_type else null,
            .modifier = if (type_name) |found| found.modifier else .{},
            .constraints = constraints.items,
            .generated_expr_sql = generated.expr_sql,
            .identity = generated.identity,
        };
    }

    /// What the parts of a column say that begin with GENERATED.
    const Generated = struct {
        expr_sql: ?[]const u8 = null,
        identity: ?ast.IdentityColumn = null,
    };

    /// `GENERATED ALWAYS AS (expression) STORED`, or an identity. PostgreSQL 18 also has VIRTUAL,
    /// and takes it where the word is missing. The rows keep the value of such a column too.
    fn parseGenerated(self: *Parser, column: []const u8, generated: *Generated) Error!void {
        const token = self.advance();
        // Silica also takes a computed column without ALWAYS.
        const kind: ast.Identity =
            if (self.checkWord("as")) .always else try self.parseIdentityKind();
        _ = try self.expect(.kw_as);
        if (self.matchWord("identity")) {
            if (generated.identity != null) {
                const text = "multiple identity specifications for column \"{s}\"";
                return self.refuse(token, "42601", text, .{column});
            }
            generated.identity = .{ .kind = kind, .options = try self.parseIdentityOptions() };
        } else {
            if (generated.expr_sql != null) {
                const text = "multiple generation clauses specified for column \"{s}\"";
                return self.refuse(token, "42601", text, .{column});
            }
            if (kind != .always) {
                const text = "for a generated column, GENERATED ALWAYS must be specified";
                return self.refuse(token, "42601", text, .{});
            }
            _ = try self.expect(.left_paren);
            const start = self.peek().start;
            _ = try self.parseExpr(0);
            generated.expr_sql = try self.rowExpressionSince(start);
            _ = try self.expect(.right_paren);
            if (!self.matchWord("stored")) _ = self.matchWord("virtual");
        }
        if (generated.identity == null or generated.expr_sql == null) return;
        const text = "both identity and generation expression specified for column \"{s}\"";
        return self.refuse(token, "42601", text, .{column});
    }

    /// `ALWAYS` or `BY DEFAULT`
    fn parseIdentityKind(self: *Parser) Error!ast.Identity {
        if (self.matchWord("always")) return .always;
        if (self.match(.kw_by)) {
            _ = try self.expect(.kw_default);
            return .by_default;
        }
        try self.addError(self.peek(), "expected ALWAYS or BY DEFAULT after GENERATED");
        return error.ParseFailed;
    }

    /// The options in parentheses behind IDENTITY, if there are any.
    fn parseIdentityOptions(self: *Parser) Error!ast.SequenceOptions {
        if (!self.match(.left_paren)) return .{};
        const options = try self.parseSequenceOptions(.column);
        _ = try self.expect(.right_paren);
        return options;
    }

    /// A type, such as `INTEGER`, `VARCHAR(20)`, `NUMERIC(10, 2)` or `TEXT[]`. Null if there is
    /// none.
    /// Null if there is no such type, and then the parser is still before it.
    pub fn parseTypeName(self: *Parser) Error!?ast.TypeName {
        const before = self.pos;
        const schema = try self.takeSchema();
        const start = self.peek();
        if (self.takes_regclass and self.matchWord("regclass")) return .{ .data_type = .type_text };
        var modifier: ast.TypeModifier = .{};
        const is_own = if (schema) |own| !std.mem.eql(u8, own, own_schema) else false;
        const of_system = if (is_own)
            null
        else
            self.matchDataType() orelse self.matchSystemType(&modifier);
        var data_type = of_system orelse try self.matchOwnType(schema, &modifier) orelse {
            self.pos = before;
            return null;
        };
        const is_domain = modifier.domain != null;
        if (data_type == .type_array and !is_domain) {
            return .{ .data_type = .type_array, .modifier = modifier };
        }

        const is_unknown = data_type == .type_enum and self.catalog == null;
        if (self.check(.left_paren) and (is_unknown or data_type == .type_extended)) {
            const length = try self.parseExtendedLength(modifier.precision);
            modifier.length = length;
        } else if (self.check(.left_paren)) {
            if (data_type == .type_enum or data_type == .type_composite or is_domain) {
                const text = "type modifier is not allowed for type \"{s}\"";
                return self.refuse(start, syntax_error, text, .{self.nameOf(start)});
            }
            if (std.ascii.eqlIgnoreCase(self.lexeme(start), "float")) {
                data_type = try self.parseFloatPrecision(start);
            } else {
                modifier = try self.parseTypeModifier(data_type);
            }
        } else if (data_type == .type_interval and !is_domain) {
            if (try self.parseIntervalRange()) |range| modifier = range;
        } else if (data_type == .type_char and !is_domain) {
            const has_no_length = std.mem.eql(u8, self.nameOf(start), "bpchar");
            modifier.length = if (has_no_length) 0 else 1;
        }
        if (start.type == .kw_time or start.type == .kw_timestamp) {
            data_type = try self.parseTimeZone(start, data_type);
        }
        const has_word = self.match(.kw_array);
        const has_brackets = try self.matchDimensions();
        if (!has_word and !has_brackets) return .{ .data_type = data_type, .modifier = modifier };
        if (is_domain) {
            const text = "arrays of the domain \"{s}\" are not supported yet";
            return self.refuse(start, not_supported, text, .{self.nameOf(start)});
        }
        modifier.element = data_type;
        return .{ .data_type = .type_array, .modifier = modifier };
    }

    /// `[]`, `[3]` or `[][]` behind a type. As in PostgreSQL, all arrays of a type have the same
    /// type, whatever stands there.
    fn matchDimensions(self: *Parser) Error!bool {
        if (!self.check(.left_bracket)) return false;
        while (self.match(.left_bracket)) {
            _ = self.match(.integer_literal);
            _ = try self.expect(.right_bracket);
        }
        return true;
    }

    /// What can stand after `TIME(3)` and `TIMESTAMP(3)`.
    fn parseTimeZone(self: *Parser, start: Token, data_type: ast.DataType) Error!ast.DataType {
        if (self.matchWords(&.{ "without", "time", "zone" })) return data_type;
        if (!self.matchWords(&.{ "with", "time", "zone" })) return data_type;
        if (data_type == .type_timestamp) return .type_timestamptz;
        return self.refuse(start, not_supported, "TIME WITH TIME ZONE is not supported", .{});
    }

    /// A text that is the name of a type, and nothing else.
    pub fn parseOnlyType(self: *Parser) Error!ast.TypeName {
        const found = try self.parseTypeName();
        if (found == null or !self.check(.eof)) return error.ParseFailed;
        return found.?;
    }

    /// The names that PostgreSQL has for the same types.
    const other_type_names = std.StaticStringMapWithEql(
        ast.DataType,
        std.static_string_map.eqlAsciiIgnoreCase,
    ).initComptime(.{
        .{ "bigint", .type_bigint },
        .{ "smallint", .type_smallint },
        .{ "int2", .type_smallint },
        .{ "int4", .type_integer },
        .{ "int8", .type_bigint },
        .{ "float", .type_double },
        .{ "float8", .type_double },
        .{ "float4", .type_real },
        .{ "char", .type_char },
        .{ "character", .type_char },
        .{ "nchar", .type_char },
        .{ "bpchar", .type_char },
        .{ "dec", .type_decimal },
        .{ "serial4", .type_serial },
        .{ "smallserial", .type_smallserial },
        .{ "serial2", .type_smallserial },
        .{ "serial8", .type_bigserial },
        .{ "bool", .type_boolean },
        .{ "bytea", .type_blob },
        .{ "timestamptz", .type_timestamptz },
        .{ "inet", .type_inet },
        .{ "cidr", .type_cidr },
        .{ "jsonpath", .type_jsonpath },
        .{ "refcursor", .type_refcursor },
    });

    /// The types of the columns of the system tables.
    fn matchSystemType(self: *Parser, modifier: *ast.TypeModifier) ?ast.DataType {
        const token = self.peek();
        const is_quoted = token.type == .quoted_identifier;
        if (!is_quoted and token.type != .identifier) return null;
        const name = self.nameOf(token);
        const is_code = is_quoted and std.mem.eql(u8, name, "char");
        const data_type: ast.DataType = if (is_code)
            .type_code
        else if (std.mem.eql(u8, name, "regconfig") or std.mem.eql(u8, name, "regdictionary"))
            .type_text // The functions of full-text search take the name.
        else if (systemTypeNamed(name, modifier)) |found|
            found
        else if (arrayNamed(name, modifier)) |element| array: {
            modifier.element = element;
            break :array .type_array;
        } else return null;
        _ = self.advance();
        return data_type;
    }

    fn systemTypeNamed(name: []const u8, modifier: *ast.TypeModifier) ?ast.DataType {
        if (std.mem.eql(u8, name, "name")) return .type_name;
        if (range_mod.Kind.find(name)) |found| {
            modifier.precision = @backingInt(found[0]);
            return if (found[1] == .range) .type_range else .type_multirange;
        }
        const object = std.meta.stringToEnum(ObjectType, name) orelse return null;
        modifier.precision = @backingInt(object);
        return .type_object;
    }

    /// The type of the elements. PostgreSQL's own name of an array type is `_int4` for INTEGER[].
    fn arrayNamed(name: []const u8, modifier: *ast.TypeModifier) ?ast.DataType {
        const element = std.mem.cutPrefix(u8, name, "_") orelse return null;
        if (std.mem.eql(u8, element, "char")) return .type_code;
        const data_type = quoted_types.get(element) orelse
            return systemTypeNamed(element, modifier);
        return switch (data_type) {
            .type_smallserial, .type_serial, .type_bigserial => null, // No types of their own.
            else => data_type,
        };
    }

    /// The types that can also be written as a function, such as `date(at)`.
    const cast_functions = std.StaticStringMapWithEql(
        ast.DataType,
        std.static_string_map.eqlAsciiIgnoreCase,
    ).initComptime(plain_types);

    /// The types that can be written in quotes, such as `"int4"`. PostgreSQL knows the others by
    /// words of its grammar, so there is no type `"integer"`.
    const quoted_types = std.StaticStringMap(ast.DataType).initComptime(plain_types ++ .{
        .{ "varchar", .type_varchar },
        .{ "numeric", .type_numeric },
        .{ "time", .type_time },
        .{ "timestamp", .type_timestamp },
        .{ "interval", .type_interval },
        .{ "smallserial", .type_smallserial },
        .{ "serial", .type_serial },
        .{ "bigserial", .type_bigserial },
    });

    const plain_types = .{
        .{ "date", .type_date },
        .{ "timestamptz", .type_timestamptz },
        .{ "text", .type_text },
        .{ "int2", .type_smallint },
        .{ "int4", .type_integer },
        .{ "int8", .type_bigint },
        .{ "float4", .type_real },
        .{ "float8", .type_double },
        .{ "bpchar", .type_char },
        .{ "bool", .type_boolean },
        .{ "bytea", .type_blob },
        .{ "uuid", .type_uuid },
        .{ "inet", .type_inet },
        .{ "cidr", .type_cidr },
        .{ "json", .type_json },
        .{ "jsonb", .type_jsonb },
        .{ "jsonpath", .type_jsonpath },
        .{ "tsvector", .type_tsvector },
        .{ "tsquery", .type_tsquery },
    };

    /// Types of PostgreSQL that are not there.
    const missing_types = std.StaticStringMapWithEql(
        void,
        std.static_string_map.eqlAsciiIgnoreCase,
    ).initComptime(blk: {
        const names = "timetz money bit varbit xml xid pg_lsn regoperator " ++
            "macaddr macaddr8 point line lseg box path polygon circle void record";
        var words = std.mem.tokenizeScalar(u8, names, ' ');
        var pairs: []const struct { []const u8 } = &.{};
        while (words.next()) |word| pairs = pairs ++ .{.{word}};
        break :blk pairs;
    });

    /// What to say where a type has to come and none does.
    pub fn expectTypeName(self: *Parser) Error!ast.TypeName {
        return try self.parseTypeName() orelse self.noType("expected a type");
    }

    pub fn noType(self: *Parser, expected: []const u8) Error {
        const token = self.peek();
        if (token.type != .identifier and token.type != .quoted_identifier) {
            try self.addError(token, expected);
            return error.ParseFailed;
        }
        const schema = try self.takeSchema();
        const name = self.nameOf(self.peek());
        if (missing_types.has(name)) {
            return self.refuse(token, not_supported, "type {s} is not supported", .{name});
        }
        const own = schema orelse
            return self.refuse(token, no_such_type, "type \"{s}\" does not exist", .{name});
        if (!try self.hasSchema(own)) {
            return self.refuse(token, no_such_schema, "schema \"{s}\" does not exist", .{own});
        }
        return self.refuse(token, no_such_type, "type \"{s}.{s}\" does not exist", .{ own, name });
    }

    fn matchDataType(self: *Parser) ?ast.DataType {
        if (dataTypeOf(self.peek().type)) |data_type| {
            _ = self.advance();
            return data_type;
        }
        if (self.longTypeName()) |long| {
            self.pos += @intCast(long.words.len);
            return long.data_type;
        }
        const token = self.peek();
        const data_type = switch (token.type) {
            .identifier => other_type_names.get(self.lexeme(token)),
            .quoted_identifier => quoted_types.get(self.nameOf(token)),
            else => null,
        } orelse return null;
        _ = self.advance();
        return data_type;
    }

    const LongTypeName = struct { words: []const []const u8, data_type: ast.DataType };

    /// The names of more than one word. One that begins another comes after it.
    const long_type_names = [_]LongTypeName{
        .{ .words = &.{ "double", "precision" }, .data_type = .type_double },
        .{ .words = &.{ "character", "varying" }, .data_type = .type_varchar },
        .{ .words = &.{ "char", "varying" }, .data_type = .type_varchar },
        .{ .words = &.{ "nchar", "varying" }, .data_type = .type_varchar },
        .{ .words = &.{ "national", "character", "varying" }, .data_type = .type_varchar },
        .{ .words = &.{ "national", "char", "varying" }, .data_type = .type_varchar },
        .{ .words = &.{ "national", "character" }, .data_type = .type_char },
        .{ .words = &.{ "national", "char" }, .data_type = .type_char },
    };

    fn longTypeName(self: *const Parser) ?LongTypeName {
        return for (long_type_names) |name| {
            if (self.wordsAhead(name.words, 0)) break name;
        } else null;
    }

    /// Takes the name of a type that CREATE TYPE or CREATE DOMAIN has made. For a domain, the
    /// answer is the type of its values. Null if there is no name.
    fn matchOwnType(
        self: *Parser,
        schema: ?[]const u8,
        modifier: *ast.TypeModifier,
    ) Error!?ast.DataType {
        const token = self.peek();
        if (!isName(token) or never_types.contains(token.type)) return null;
        const own = self.nameOf(token);
        const is_quoted = token.type == .quoted_identifier;
        if (!is_quoted and (missing_types.has(own) or std.mem.eql(u8, own, "generated"))) {
            return null;
        }
        self.names_own_type = true;
        var name = if (schema) |given|
            try self.join(given, own)
        else
            try self.find(.type, token, own);
        var data_type: ast.DataType = .type_enum;
        if (self.catalog) |catalog| {
            const found = findOwnType(catalog, name) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidSchemaData => {
                    return self.refuse(token, "XX001", "type \"{s}\" is damaged", .{name});
                },
                error.StorageError => {
                    return self.refuse(token, "58030", "cannot read type \"{s}\"", .{name});
                },
            } orelse found: {
                if (schema == null) name = try self.find(.relation, token, own);
                const row = catalog.findRowType(name) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    // Whoever reads the table says what is wrong with it.
                    else => return null,
                };
                const composite = row orelse return null;
                break :found ast.TypeName{
                    .data_type = .type_composite,
                    .modifier = .{ .composite = composite },
                };
            };
            data_type = found.data_type;
            modifier.* = found.modifier;
        }
        if (self.parts) |parts| {
            // The schema and the point are a part of the name.
            var whole = token;
            if (schema != null) whole.start = self.tokens[self.pos - 2].start;
            whole.len = token.start + token.len - whole.start;
            const is_of_extension = data_type == .type_citext or data_type == .type_extended;
            const text = if (is_of_extension) own else name;
            try parts.types.append(parts.gpa, .{ .text = text, .token = whole });
        }
        _ = self.advance();
        return data_type;
    }

    const OwnTypeError = error{ OutOfMemory, InvalidSchemaData, StorageError };

    fn findOwnType(catalog: *Catalog, name: []const u8) OwnTypeError!?ast.TypeName {
        const found = catalog.findEnumeration(name) catch |err| return ownTypeError(err);
        if (found) |enumeration| {
            return .{ .data_type = .type_enum, .modifier = .{ .enumeration = enumeration } };
        }
        const row = catalog.findComposite(name) catch |err| return ownTypeError(err);
        if (row) |composite| {
            return .{ .data_type = .type_composite, .modifier = .{ .composite = composite } };
        }
        const own = catalog.findDomain(name) catch |err| return ownTypeError(err);
        const domain = own orelse {
            return extension.findType(catalog, name) catch |err| ownTypeError(err);
        };
        // Of a type of the catalog, only one of a damaged record has no name in SQL.
        var type_name = domain.base.toAst() orelse return error.InvalidSchemaData;
        type_name.modifier.domain = domain;
        return type_name;
    }

    fn ownTypeError(err: anyerror) OwnTypeError {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.InvalidSchemaData => error.InvalidSchemaData,
            else => error.StorageError,
        };
    }

    /// The words that PostgreSQL does not take as the name of a type without quotes.
    const never_types: std.EnumSet(TokenType) = .initMany(&.{
        .kw_all,     .kw_analyze,  .kw_and,     .kw_any,        .kw_array,     .kw_as,
        .kw_asc,     .kw_case,     .kw_cast,    .kw_check,      .kw_column,    .kw_constraint,
        .kw_create,  .kw_default,  .kw_desc,    .kw_distinct,   .kw_do,        .kw_else,
        .kw_end,     .kw_except,   .kw_false,   .kw_for,        .kw_foreign,   .kw_from,
        .kw_grant,   .kw_group,    .kw_having,  .kw_in,         .kw_intersect, .kw_into,
        .kw_lateral, .kw_limit,    .kw_not,     .kw_null,       .kw_offset,    .kw_on,
        .kw_or,      .kw_order,    .kw_primary, .kw_references, .kw_returning, .kw_select,
        .kw_table,   .kw_then,     .kw_to,      .kw_true,       .kw_union,     .kw_unique,
        .kw_using,   .kw_when,     .kw_where,   .kw_window,     .kw_with,      .kw_between,
        .kw_exists,  .kw_grouping, .kw_row,     .kw_setof,      .kw_values,    .kw_autoincrement,
    });

    /// Takes words that are no keywords, if all of them come.
    pub fn matchWords(self: *Parser, words: []const []const u8) bool {
        if (!self.wordsAhead(words, 0)) return false;
        self.pos += @intCast(words.len);
        return true;
    }

    pub fn wordsAhead(self: *const Parser, words: []const []const u8, offset: u32) bool {
        const rest = self.tokens[@min(self.pos + offset, self.tokens.len)..];
        if (rest.len < words.len) return false;
        for (words, rest[0..words.len]) |word, token| {
            if (!std.ascii.eqlIgnoreCase(self.lexeme(token), word)) return false;
        }
        return true;
    }

    /// Whether a type and a text come, such as `DATE '2024-01-01'`.
    fn typedTextAhead(self: *const Parser) bool {
        const first = self.peek();
        const is_name = isName(first) and !never_types.contains(first.type);
        if (is_name and self.checkAhead(.string_literal, 1)) return true;
        const long = self.longTypeName();
        const has_other_name = first.type == .identifier and
            other_type_names.has(self.lexeme(first));
        const data_type = dataTypeOf(first.type);
        if (data_type == null and long == null and !has_other_name) return false;
        if (data_type == .type_array) return false;

        var at: u32 = if (long) |name| @intCast(name.words.len) else 1;
        if (self.checkAhead(.left_paren, at)) {
            at += 1;
            while (self.checkAhead(.integer_literal, at) or self.checkAhead(.comma, at)) at += 1;
            if (!self.checkAhead(.right_paren, at)) return false;
            at += 1;
        }
        const has_zone = self.wordsAhead(&.{ "with", "time", "zone" }, at) or
            self.wordsAhead(&.{ "without", "time", "zone" }, at);
        if (has_zone) at += 3;
        return self.checkAhead(.string_literal, at);
    }

    /// `DATE '2024-01-01'` is `CAST('2024-01-01' AS DATE)`.
    fn parseTypedText(self: *Parser) Error!*const ast.Expr {
        const name = self.peek();
        var target = try self.parseTypeName() orelse {
            const text = "type \"{s}\" does not exist";
            return self.refuse(name, no_such_type, text, .{self.nameOf(name)});
        };
        // `CHAR 'abc'` is not cut, unlike 'abc'::CHAR.
        const has_length = self.tokens[self.pos - 1].type == .right_paren;
        if (target.data_type == .type_char and !has_length) target.modifier.length = 0;
        const token = try self.expect(.string_literal);
        const text = try self.stringText(token);
        if (target.data_type == .type_interval and target.modifier.precision == 0) {
            if (try self.parseIntervalRange()) |range| target.modifier = range;
        }
        const literal = try self.arena.create(ast.Expr, .{ .string_literal = text });
        return self.castTo(literal, target);
    }

    /// Which units an INTERVAL can have: `YEAR TO MONTH`, `DAY`, or `SECOND(3)`. Null if it does
    /// not say so.
    fn parseIntervalRange(self: *Parser) Error!?ast.TypeModifier {
        const first = self.matchIntervalUnit() orelse return null;
        var next = self.peek();
        var last: ?interval_text.Unit = first;
        if (first != .month and first != .second and self.match(.kw_to)) {
            next = self.peek();
            last = self.matchIntervalUnit();
            if (last == first) last = null;
        }
        const range = interval_text.Range.of(first, last orelse .millisecond) orelse {
            try self.addError(next, "expected a smaller unit of the same kind");
            return error.ParseFailed;
        };
        const has_digits = last == .second and self.check(.left_paren);
        var modifier: ast.TypeModifier = if (has_digits)
            try self.parseTypeModifier(.type_interval)
        else
            .{ .precision = range_only };
        modifier.length = @as(u16, @bitCast(range));
        return modifier;
    }

    fn matchIntervalUnit(self: *Parser) ?interval_text.Unit {
        const units = [_]interval_text.Unit{ .year, .month, .day, .hour, .minute, .second };
        return for (units) |unit| {
            if (self.matchWords(&.{@tagName(unit)})) break unit;
        } else null;
    }

    pub fn castTo(
        self: *Parser,
        expr: *const ast.Expr,
        target: ast.TypeName,
    ) Error!*const ast.Expr {
        return self.arena.create(ast.Expr, .{ .cast = .{
            .expr = expr,
            .target_type = target.data_type,
            .modifier = target.modifier,
        } });
    }

    fn dataTypeOf(token_type: TokenType) ?ast.DataType {
        return switch (token_type) {
            .kw_array => .type_array,
            .kw_integer => .type_integer,
            .kw_int => .type_integer,
            .kw_real => .type_real,
            .kw_text => .type_text,
            .kw_blob => .type_blob,
            .kw_boolean => .type_boolean,
            .kw_varchar => .type_varchar,
            .kw_date => .type_date,
            .kw_time => .type_time,
            .kw_timestamp => .type_timestamp,
            .kw_interval => .type_interval,
            .kw_numeric => .type_numeric,
            .kw_decimal => .type_decimal,
            .kw_uuid => .type_uuid,
            .kw_serial => .type_serial,
            .kw_bigserial => .type_bigserial,
            .kw_json => .type_json,
            .kw_jsonb => .type_jsonb,
            .kw_tsvector => .type_tsvector,
            .kw_tsquery => .type_tsquery,
            else => null,
        };
    }

    /// The numbers in parentheses after a type. A type that has none gives an error, so that
    /// nobody relies on a limit that is not there.
    fn parseTypeModifier(self: *Parser, data_type: ast.DataType) Error!ast.TypeModifier {
        const start = self.advance();
        std.debug.assert(start.type == .left_paren);
        if (data_type == .type_numeric or data_type == .type_decimal) {
            return self.parseDecimalPlaces(start);
        }
        const first = try self.parseTypeNumber();
        const second = if (self.match(.comma)) try self.parseTypeNumber() else null;
        _ = try self.expect(.right_paren);

        switch (data_type) {
            .type_varchar, .type_char => {
                const has_length = second == null and first >= 1;
                if (has_length and first <= length_max) return .{ .length = first };
                if (second == null) {
                    const text = "the length of a type has to be 1 to 10485760";
                    return self.refuse(start, "22023", text, .{});
                }
                try self.addError(start, "expected one number, the length");
            },
            .type_time, .type_timestamp, .type_timestamptz, .type_interval => {
                if (second == null) return ofSeconds(first);
                try self.addError(start, "expected the number of digits of the seconds");
            },
            else => try self.addError(start, "this type has no length or precision"),
        }
        return error.ParseFailed;
    }

    /// `(3)` behind a type of an extension. Without a catalog, `precision` does not say which it
    /// is, and whether it can have this is found out later.
    fn parseExtendedLength(self: *Parser, precision: u16) Error!u32 {
        const start = try self.expect(.left_paren);
        var length: ?u32 = null;
        var count: usize = 0;
        while (true) : (count += 1) {
            const token = self.advance();
            const is_number = token.type == .integer_literal;
            if (!is_number and token.type != .string_literal and !isName(token)) {
                self.pos -= 1;
                _ = try self.expect(.integer_literal);
            }
            length = if (is_number) cast.parseWhole(u32, self.lexeme(token)) catch null else null;
            if (!is_number and self.catalog != null) {
                const text = "invalid input syntax for type integer: \"{s}\"";
                const written = if (token.type == .string_literal)
                    try self.stringText(token)
                else
                    self.nameOf(token);
                return self.refuse(token, "22P02", text, .{written});
            }
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_paren);
        const kind = extended.Kind.of(precision) orelse return 0;
        const max = kind.lengthMax() orelse {
            const text = "type modifier is not allowed for type \"{t}\"";
            return self.refuse(start, "42601", text, .{kind});
        };
        if (count > 0) return self.refuse(start, "22023", "invalid type modifier", .{});
        const found = length orelse std.math.maxInt(u32);
        if (found == 0) {
            const text = "dimensions for type {t} must be at least 1";
            return self.refuse(start, "22023", text, .{kind});
        }
        if (found > max) {
            const text = "dimensions for type {t} cannot exceed {d}";
            return self.refuse(start, "22023", text, .{ kind, max });
        }
        return found;
    }

    /// The rest of `NUMERIC(precision, scale)`.
    fn parseDecimalPlaces(self: *Parser, start: Token) Error!ast.TypeModifier {
        const precision = try self.parseTypeNumber();
        const has_scale = self.match(.comma);
        const is_negative = has_scale and self.match(.minus);
        const digits: i64 = if (has_scale) try self.parseTypeNumber() else 0;
        const scale = if (is_negative) -digits else digits;
        _ = try self.expect(.right_paren);
        if (precision < 1 or precision > 1000) {
            const text = "NUMERIC precision {d} must be between 1 and 1000";
            return self.refuse(start, "22023", text, .{precision});
        }
        if (digits > 1000) {
            const text = "NUMERIC scale {d} must be between -1000 and 1000";
            return self.refuse(start, "22023", text, .{scale});
        }
        return .{ .precision = @intCast(precision), .scale = @intCast(scale) };
    }

    /// `TIME(digits)` and its like. As in PostgreSQL, there can be more digits than a second has.
    fn ofSeconds(digits: u32) ast.TypeModifier {
        const kept: u8 = @intCast(@min(digits, cast.second_digits_max));
        return .{ .precision = 2 + kept, .scale = @intCast(kept) };
    }

    /// What PostgreSQL allows for `VARCHAR(length)` and `CHAR(length)`.
    const length_max = 10_485_760;

    /// The bits of `FLOAT(24)`. A type has at least so many.
    fn parseFloatPrecision(self: *Parser, start: Token) Error!ast.DataType {
        _ = try self.expect(.left_paren);
        const bits = try self.parseTypeNumber();
        _ = try self.expect(.right_paren);
        if (bits < 1 or bits > 53) {
            const text = "FLOAT needs a precision of 1 to 53 bits";
            return self.refuse(start, "22023", text, .{});
        }
        return if (bits <= 24) .type_real else .type_double;
    }

    pub fn parseTypeNumber(self: *Parser) Error!u32 {
        const token = try self.expect(.integer_literal);
        return cast.parseWhole(u32, self.lexeme(token)) catch {
            try self.addError(token, "number out of range");
            return error.ParseFailed;
        };
    }

    fn peekIsColumnConstraint(self: *const Parser) bool {
        const t = self.peek().type;
        return t == .kw_primary or t == .kw_not or t == .kw_unique or t == .kw_null or
            t == .kw_default or t == .kw_check or t == .kw_references or
            t == .kw_constraint;
    }

    /// Null for `NULL`, which says that the column is as any other.
    fn parseColumnConstraint(self: *Parser) Error!?ast.ColumnConstraint {
        const name = if (self.match(.kw_constraint)) try self.expectIdentifier() else null;
        if (self.match(.kw_null)) return null;
        const rule = try self.parseColumnRule();
        const kind: ConstraintKind = switch (rule) {
            .not_null, .default => return .{ .name = name, .rule = rule },
            .primary_key, .unique => .key,
            .check => .check,
            .foreign_key => .foreign_key,
        };
        return .{ .name = name, .rule = rule, .flags = try self.parseConstraintFlags(kind, false) };
    }

    fn parseColumnRule(self: *Parser) Error!ast.ColumnRule {
        if (self.match(.kw_primary)) {
            _ = try self.expect(.kw_key);
            var autoincrement = false;
            _ = self.match(.kw_asc);
            _ = self.match(.kw_desc);
            if (self.match(.kw_autoincrement)) {
                autoincrement = true;
            }
            try storage_option.parseOfKey(self);
            return .{ .primary_key = .{ .autoincrement = autoincrement } };
        }

        if (self.match(.kw_not)) {
            _ = try self.expect(.kw_null);
            return .not_null;
        }

        if (self.match(.kw_unique)) {
            const are_nulls_equal = self.matchNullsDistinct();
            try storage_option.parseOfKey(self);
            return .{ .unique = .{ .are_nulls_equal = are_nulls_equal } };
        }

        if (self.match(.kw_default)) {
            // Without AND, OR, NOT and the like, as in PostgreSQL: NOT NULL can follow.
            const start = self.peek().start;
            const expr = try self.parseExpr(precedence.comparison);
            return .{ .default = .{ .expr = expr, .sql = try self.sourceSince(start) } };
        }

        if (self.match(.kw_check)) return .{ .check = try self.parseCheck() };

        if (self.match(.kw_references)) return .{ .foreign_key = try self.parseReferences() };

        try self.addError(self.peek(), "expected column constraint");
        return error.ParseFailed;
    }

    fn parseCheck(self: *Parser) Error!ast.Check {
        _ = try self.expect(.left_paren);
        const start = self.peek().start;
        const expr = try self.parseExpr(0);
        const sql = try self.rowExpressionSince(start);
        _ = try self.expect(.right_paren);
        return .{ .expr = expr, .sql = sql };
    }

    /// What follows FOREIGN.
    fn parseForeignKey(self: *Parser) Error!ast.ForeignKey {
        _ = try self.expect(.kw_key);
        const columns = try self.parseKeyColumns();
        _ = try self.expect(.kw_references);
        return .{ .columns = columns, .references = try self.parseReferences() };
    }

    fn parseReferences(self: *Parser) Error!ast.References {
        var references: ast.References = .{ .table = try self.expectRelation() };
        references.columns = try self.parseColumnNames() orelse &.{};
        if (self.matchWord("match")) {
            const token = self.peek();
            if (self.matchWord("partial")) {
                return self.refuse(token, not_supported, "MATCH PARTIAL not yet implemented", .{});
            }
            references.is_full = self.match(.kw_full);
            if (!references.is_full) try self.expectWord("simple");
        }
        var has_on_delete = false;
        var has_on_update = false;
        while (self.match(.kw_on)) {
            if (!has_on_delete and self.match(.kw_delete)) {
                has_on_delete = true;
                references.on_delete = try self.parseForeignKeyAction();
                const clears =
                    references.on_delete == .set_null or references.on_delete == .set_default;
                if (clears) references.cleared_columns = try self.parseColumnNames() orelse &.{};
            } else if (!has_on_update and self.match(.kw_update)) {
                has_on_update = true;
                references.on_update = try self.parseForeignKeyAction();
                const what: []const u8 = switch (references.on_update) {
                    .set_null => "SET NULL",
                    .set_default => "SET DEFAULT",
                    else => continue,
                };
                if (self.check(.left_paren)) {
                    const text = "a column list with {s} is only supported for ON DELETE actions";
                    return self.refuse(self.peek(), not_supported, text, .{what});
                }
            } else {
                try self.addError(self.peek(), "expected DELETE or UPDATE after ON");
                return error.ParseFailed;
            }
        }
        return references;
    }

    const ConstraintKind = enum { key, check, foreign_key, exclusion, trigger };

    /// `[NOT] DEFERRABLE`, `INITIALLY DEFERRED`, `INITIALLY IMMEDIATE` and `NOT VALID`, in any
    /// order.
    fn parseConstraintFlags(
        self: *Parser,
        kind: ConstraintKind,
        takes_not_valid: bool,
    ) Error!ast.ConstraintFlags {
        const first = self.peek();
        var is_deferrable: ?bool = null;
        var is_deferred: ?bool = null;
        var is_not_valid = false;
        while (true) {
            const word = self.peek();
            if (takes_not_valid and self.matchWords(&.{ "not", "valid" })) {
                is_not_valid = true;
            } else if (self.matchWords(&.{ "not", "deferrable" })) {
                is_deferrable = try self.sayOnce(word, is_deferrable, false);
            } else if (self.matchWord("deferrable")) {
                is_deferrable = try self.sayOnce(word, is_deferrable, true);
            } else if (self.matchWords(&.{ "initially", "deferred" })) {
                is_deferred = try self.sayOnce(word, is_deferred, true);
            } else if (self.matchWords(&.{ "initially", "immediate" })) {
                is_deferred = try self.sayOnce(word, is_deferred, false);
            } else break;
        }
        if (is_deferred == true and is_deferrable == false) {
            const text = "constraint declared INITIALLY DEFERRED must be DEFERRABLE";
            return self.refuse(first, "42601", text, .{});
        }
        if (is_deferred == true) is_deferrable = true;
        if (is_deferrable == true and kind == .check) {
            const text = "CHECK constraints cannot be marked DEFERRABLE";
            return self.refuse(first, not_supported, text, .{});
        }
        if (is_not_valid and kind == .key) {
            const text = "a PRIMARY KEY or a UNIQUE cannot be NOT VALID";
            return self.refuse(first, not_supported, text, .{});
        }
        if (is_not_valid and kind == .exclusion) {
            const text = "EXCLUDE constraints cannot be marked NOT VALID";
            return self.refuse(first, not_supported, text, .{});
        }
        if (is_not_valid and kind == .trigger) {
            const text = "TRIGGER constraints cannot be marked NOT VALID";
            return self.refuse(first, not_supported, text, .{});
        }
        return .{
            .is_deferrable = is_deferrable orelse false,
            .is_deferred = is_deferred orelse false,
            .is_not_valid = is_not_valid,
        };
    }

    fn sayOnce(self: *Parser, word: Token, before: ?bool, now: bool) Error!bool {
        if (before orelse now == now) return now;
        try self.addError(word, "a constraint cannot be DEFERRABLE and NOT DEFERRABLE, or " ++
            "DEFERRED and IMMEDIATE");
        return error.ParseFailed;
    }

    /// Like `parseColumnNames`, but the names have to be there.
    fn parseKeyColumns(self: *Parser) Error![]const []const u8 {
        if (try self.parseColumnNames()) |names| return names;
        try self.addError(self.peek(), "expected '('");
        return error.ParseFailed;
    }

    fn parseForeignKeyAction(self: *Parser) Error!ast.ForeignKeyAction {
        if (self.match(.kw_cascade)) return .cascade;
        if (self.match(.kw_restrict)) return .restrict;
        if (self.match(.kw_set)) {
            if (self.match(.kw_null)) return .set_null;
            if (self.match(.kw_default)) return .set_default;
            try self.addError(self.peek(), "expected NULL or DEFAULT after SET");
            return error.ParseFailed;
        }
        if (self.match(.kw_no)) {
            _ = try self.expect(.kw_action);
            return .no_action;
        }
        try self.addError(self.peek(), "expected foreign key action");
        return error.ParseFailed;
    }

    pub fn peekIsTableConstraint(self: *const Parser) bool {
        return switch (self.peek().type) {
            .kw_constraint, .kw_primary, .kw_unique, .kw_check, .kw_foreign => true,
            // Without one of these behind it, it is the name of a column.
            .kw_exclude => self.peekAhead(1).type == .kw_using or
                self.peekAhead(1).type == .left_paren,
            else => false,
        };
    }

    pub fn parseTableConstraint(self: *Parser) Error!ast.TableConstraint {
        const name = if (self.match(.kw_constraint)) try self.expectIdentifier() else null;
        const rule = try self.parseTableRule();
        const kind: ConstraintKind = switch (rule) {
            .primary_key, .unique => .key,
            .check => .check,
            .foreign_key => .foreign_key,
            .exclusion => .exclusion,
        };
        return .{ .name = name, .rule = rule, .flags = try self.parseConstraintFlags(kind, true) };
    }

    fn parseTableRule(self: *Parser) Error!ast.TableRule {
        if (self.match(.kw_primary)) {
            _ = try self.expect(.kw_key);
            return .{ .primary_key = try self.parseKey(false) };
        }

        if (self.match(.kw_unique)) {
            const are_nulls_equal = self.matchNullsDistinct();
            return .{ .unique = try self.parseKey(are_nulls_equal) };
        }

        if (self.match(.kw_check)) return .{ .check = try self.parseCheck() };

        if (self.match(.kw_foreign)) return .{ .foreign_key = try self.parseForeignKey() };

        if (self.match(.kw_exclude)) return .{ .exclusion = try self.parseExclusion() };

        try self.addError(self.peek(), "expected table constraint");
        return error.ParseFailed;
    }

    fn parseKey(self: *Parser, are_nulls_equal: bool) Error!ast.Key {
        const columns = try self.parseKeyColumns();
        const included = try self.parseIncluded();
        try storage_option.parseOfKey(self);
        return .{
            .columns = columns,
            .index = .{ .included_columns = included, .are_nulls_equal = are_nulls_equal },
        };
    }

    fn parseExclusion(self: *Parser) Error!ast.Exclusion {
        const method = try self.parseIndexMethod();
        _ = try self.expect(.left_paren);
        var items: std.ArrayList(ast.IndexItem) = .empty;
        var signs: std.ArrayList([]const u8) = .empty;
        while (true) {
            try items.append(self.alloc(), try self.parseIndexItem());
            _ = try self.expect(.kw_with);
            const sign = self.advance();
            // Its two signs stand for the same.
            const text = if (sign.type == .not_equals) "<>" else self.lexeme(sign);
            try signs.append(self.alloc(), text);
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_paren);
        const included = try self.parseIncluded();
        try storage_option.parseOfKey(self);
        const condition = if (self.match(.kw_where)) try self.parseCheck() else null;
        return .{ .signs = signs.items, .index = .{
            .name = "",
            .table = self.row_table,
            .columns = items.items,
            .included_columns = included,
            .index_type = method,
            .condition = condition,
        } };
    }

    fn parseCreateIndex(self: *Parser, unique: bool) Error!ast.CreateIndexStmt {
        _ = try self.expect(.kw_index);

        // Check for CONCURRENTLY keyword (parsed as identifier)
        var concurrently = false;
        if (self.check(.identifier)) {
            const peek_lexeme = self.lexeme(self.peek());
            if (std.ascii.eqlIgnoreCase(peek_lexeme, "concurrently")) {
                _ = self.advance();
                concurrently = true;
            }
        }

        const if_not_exists = try self.matchIfNotExists();

        const has_name = if_not_exists or !self.check(.kw_on);
        const name = if (has_name) try self.expectIdentifier() else "";
        _ = try self.expect(.kw_on);
        const named = try self.expectMaybeOnly();
        const table = named.name;
        self.row_table = table;
        // PostgreSQL has it here. Behind the columns, it is Silica's own.
        const index_type = try self.parseIndexMethod();
        _ = try self.expect(.left_paren);
        const items = try self.parseIndexItems();
        const included = try self.parseIncluded();
        const method = index_type orelse try self.parseIndexMethod();
        const are_nulls_equal = self.matchNullsDistinct();
        if (self.match(.kw_with)) _ = try storage_option.parseList(self, .ofIndex(method));
        try storage_option.parseTablespace(self);
        return .{
            .if_not_exists = if_not_exists,
            .unique = unique,
            .concurrently = concurrently,
            .name = if (has_name) try schema_mod.beside(self.alloc(), table, name) else "",
            .table = table,
            .is_only = named.is_only,
            .columns = items,
            .included_columns = included,
            .are_nulls_equal = are_nulls_equal,
            .index_type = method,
            .condition = if (self.match(.kw_where)) try self.parseIndexCondition() else null,
        };
    }

    /// The columns of an index, up to the parenthesis that ends them.
    pub fn parseIndexItems(self: *Parser) Error![]const ast.IndexItem {
        var items: std.ArrayList(ast.IndexItem) = .empty;
        while (true) {
            try items.append(self.alloc(), try self.parseIndexItem());
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_paren);
        return items.items;
    }

    /// A column, a call of a function, or any expression in parentheses.
    fn parseIndexItem(self: *Parser) Error!ast.IndexItem {
        const first = self.peek();
        var item = if (self.match(.left_paren)) item: {
            const start = self.peek().start;
            const expr = try self.parseExpr(0);
            const inner = try self.rowExpressionSince(start);
            _ = try self.expect(.right_paren);
            const is_call = ast.IndexItem.isCall(expr);
            break :item ast.IndexItem{
                .expr = expr,
                .sql = if (is_call) inner else try self.rowExpressionSince(first.start),
            };
        } else item: {
            const expr = try self.parsePrimary();
            const last = self.tokens[self.pos - 1];
            if (expr.* != .column_ref and last.type != .right_paren) {
                try self.addError(first, "an index has columns, functions and (expressions)");
                return error.ParseFailed;
            }
            const sql = try self.rowExpressionSince(first.start);
            break :item ast.IndexItem{ .expr = expr, .sql = sql };
        };
        if (self.matchWord("collate")) try self.parseCollation();
        const next = self.peek();
        if (next.type == .identifier and !std.mem.eql(u8, self.lexeme(next), "nulls")) {
            _ = try self.takeSchema();
            item.class = try self.expectIdentifier();
        }
        if (self.match(.kw_desc)) item.direction = .desc else _ = self.match(.kw_asc);
        item.nulls = try self.parseNullsOrder();
        return item;
    }

    /// The columns of INCLUDE, if it is there.
    fn parseIncluded(self: *Parser) Error![]const []const u8 {
        if (!self.match(.kw_include)) return &.{};
        return self.parseKeyColumns();
    }

    /// Whether NULLS NOT DISTINCT is next. NULLS DISTINCT says what is so without it.
    fn matchNullsDistinct(self: *Parser) bool {
        if (self.matchWords(&.{ "nulls", "distinct" })) return false;
        return self.matchWords(&.{ "nulls", "not", "distinct" });
    }

    fn parseIndexCondition(self: *Parser) Error!ast.Check {
        const start = self.peek().start;
        const expr = try self.parseExpr(0);
        return .{ .expr = expr, .sql = try self.rowExpressionSince(start) };
    }

    fn parseIndexMethod(self: *Parser) Error!?[]const u8 {
        return if (self.match(.kw_using)) try self.expectIdentifier() else null;
    }

    // ── DROP ───────────────────────────

    fn parseDrop(self: *Parser) Error!ast.Stmt {
        _ = try self.expect(.kw_drop);
        if (self.match(.kw_table)) return .{ .drop_table = try self.parseDropped(.relation) };
        if (self.match(.kw_view)) return .{ .drop_view = try self.parseDropped(.relation) };
        if (self.match(.kw_materialized)) {
            _ = try self.expect(.kw_view);
            return .{ .drop_materialized_view = try self.parseDropped(.relation) };
        }
        if (self.match(.kw_index)) {
            _ = self.matchWord("concurrently"); // Nobody else changes anything at the same time.
            return .{ .drop_index = try self.parseDropped(.index) };
        }
        if (self.match(.kw_type)) return .{ .drop_type = try self.parseDropped(.type) };
        if (self.check(.kw_domain)) return .{ .drop_domain = try self.parseDropDomain() };
        if (self.match(.kw_function)) return self.parseDropFunction(.function);
        if (self.matchWord("procedure")) return self.parseDropFunction(.procedure);
        if (self.matchWord("aggregate")) return self.parseDropFunction(.aggregate);
        if (self.matchWord("routine")) return self.parseDropFunction(.routine);
        if (self.check(.kw_trigger)) return .{ .drop_trigger = try self.parseDropTrigger() };
        if (role.matchKind(self) != null) return .{ .drop_role = try role.parseDrop(self) };
        if (self.matchWords(&.{ "owned", "by" })) {
            const roles = try role.parseNames(self, role.parseName);
            return .{ .owned = .{ .roles = roles, .cascade = self.matchCascade() } };
        }
        if (self.check(.kw_policy)) return .{ .drop_policy = try self.parseDropPolicy() };
        if (self.matchWord("sequence")) return self.parseDropSequence();
        if (self.matchWord("extension")) {
            return .{ .extension = .{ .drop = try self.parseDropped(.other) } };
        }
        if (self.matchWord("schema")) {
            return .{ .schema = .{ .drop = try self.parseDropped(.other) } };
        }
        if (self.matchWord("database")) return self.failDatabase(.drop);
        try self.addError(
            self.peek(),
            "expected TABLE, VIEW, INDEX, SEQUENCE, TYPE, DOMAIN, FUNCTION, TRIGGER, ROLE, " ++
                "SCHEMA, EXTENSION or POLICY after DROP",
        );
        return error.ParseFailed;
    }

    /// Behind CREATE DATABASE or DROP DATABASE. A file has one database from the start.
    fn failDatabase(self: *Parser, what: enum { create, drop }) Error {
        if (what == .drop) _ = try self.matchIfExists();
        const token = self.peek();
        const name = try self.expectIdentifier();
        const is_own = std.mem.eql(u8, name, privilege.own_name);
        return switch (what) {
            .create => if (is_own)
                self.refuse(token, "42P04", "database \"{s}\" already exists", .{name})
            else
                self.refuse(token, "0A000", "a file has only one database", .{}),
            .drop => if (is_own)
                self.refuse(token, "55006", "cannot drop the currently open database", .{})
            else
                self.refuse(token, "3D000", "database \"{s}\" does not exist", .{name}),
        };
    }

    fn parseTruncate(self: *Parser) Error!ast.TruncateStmt {
        _ = try self.expect(.kw_truncate);
        _ = self.match(.kw_table); // optional TABLE keyword
        var names: std.ArrayList([]const u8) = .empty;
        var only_names: std.ArrayList([]const u8) = .empty;
        while (true) {
            const table = try self.expectMaybeOnly();
            try names.append(self.alloc(), table.name);
            if (table.is_only) try only_names.append(self.alloc(), table.name);
            if (!self.match(.comma)) break;
        }
        const restarts = self.matchWords(&.{ "restart", "identity" });
        if (!restarts) _ = self.matchWords(&.{ "continue", "identity" });
        return .{
            .names = names.items,
            .only_names = only_names.items,
            .restarts_identity = restarts,
            .cascade = self.matchCascade(),
        };
    }

    /// The name of a table, maybe behind `ONLY`. That leaves out the tables that inherit from it,
    /// and none does here.
    pub fn expectMaybeOnly(self: *Parser) Error!Named {
        const is_only = self.checkWord("only") and !self.checkAhead(.dot, 1);
        if (is_only) _ = self.advance();
        const has_parentheses = is_only and self.match(.left_paren);
        const start = self.peek();
        const name = try self.expectRelation();
        const token = self.spanFrom(start);
        if (has_parentheses) _ = try self.expect(.right_paren);
        if (!is_only) _ = self.match(.star);
        return .{ .name = name, .token = token, .is_only = is_only };
    }

    const Named = struct { name: []const u8, token: Token, is_only: bool };

    /// `CASCADE` or `RESTRICT`, which is the same as nothing.
    fn matchCascade(self: *Parser) bool {
        if (self.match(.kw_cascade)) return true;
        _ = self.match(.kw_restrict);
        return false;
    }

    fn parseDropped(self: *Parser, kind: enum { relation, index, type, other }) Error!ast.DropStmt {
        const if_exists = try self.matchIfExists();
        var names: std.ArrayList([]const u8) = .empty;
        while (true) {
            try names.append(self.alloc(), switch (kind) {
                .relation => try self.expectRelation(),
                .index => try self.expectRelationOf(.index),
                .type => try self.expectName(.type),
                .other => try self.expectIdentifier(),
            });
            if (!self.match(.comma)) break;
        }
        return .{
            .names = names.items,
            .if_exists = if_exists,
            .cascade = self.matchCascade(),
        };
    }

    // ── ALTER ──────────────────────────

    fn parseAlter(self: *Parser) Error!ast.Stmt {
        _ = try self.expect(.kw_alter);
        if (self.check(.kw_trigger)) return .{ .alter_trigger = try self.parseAlterTrigger() };
        if (role.matchKind(self) != null) return role.parseAlter(self);
        if (self.matchWords(&.{ "default", "privileges" })) {
            return .{ .default_privileges = try default_privilege.parse(self) };
        }
        if (self.match(.kw_table)) return self.parseAlterTable(.table);
        if (self.match(.kw_materialized)) {
            _ = try self.expect(.kw_view);
            return self.parseAlterTable(.materialized_view);
        }
        if (self.matchWord("sequence")) return self.parseAlterSequence();
        if (self.match(.kw_index)) return self.parseAlterIndex();
        if (self.match(.kw_view)) return self.parseAlterTable(.view);
        if (self.match(.kw_function)) return self.parseAlterFunction(.function);
        if (self.matchWord("procedure")) return self.parseAlterFunction(.procedure);
        if (self.matchWord("aggregate")) return self.parseAlterFunction(.aggregate);
        if (self.matchWord("routine")) return self.parseAlterFunction(.routine);
        if (self.match(.kw_type)) return self.parseAlterType();
        if (self.match(.kw_domain)) return self.parseAlterDomain();
        if (self.matchWord("schema")) return self.parseAlterSchema();
        if (self.matchWord("database")) return self.parseAlterDatabase();
        if (self.matchWord("extension")) return .{ .extension = try extension.parseAlter(self) };
        if (self.match(.kw_policy)) return .{ .alter_policy = try policy_mod.parseAlter(self) };
        const text = "expected TABLE, INDEX, SEQUENCE, VIEW, TRIGGER, FUNCTION, TYPE, DOMAIN, " ++
            "SCHEMA, EXTENSION, POLICY or ROLE after ALTER";
        try self.addError(self.peek(), text);
        return error.ParseFailed;
    }

    fn parseAlterIndex(self: *Parser) Error!ast.Stmt {
        const if_exists = try self.matchIfExists();
        const name = try self.expectRelationOf(.index);
        if (self.matchOwner()) {
            return .{ .alter_owner = .{
                .kind = .index,
                .name = name,
                .if_exists = if_exists,
                .owner = try role.parseName(self),
            } };
        }
        if (try storage_option.parseAction(self, .index) != null) {
            return .{ .alter_index = .{ .name = name, .if_exists = if_exists } };
        }
        if (self.matchWords(&.{ "attach", "partition" })) {
            const part = try self.expectRelationOf(.index);
            return .{ .alter_index = .{ .name = name, .if_exists = if_exists, .part = part } };
        }
        _ = try self.expect(.kw_rename);
        _ = try self.expect(.kw_to);
        const new_name = try self.expectNameBeside(name);
        return .{ .alter_index = .{ .name = name, .if_exists = if_exists, .new_name = new_name } };
    }

    fn parseAlterSchema(self: *Parser) Error!ast.Stmt {
        const start = self.pos;
        const name = try self.expectIdentifier();
        if (!self.match(.kw_rename)) {
            self.pos = start;
            return self.parseNewOwner(.schema);
        }
        _ = try self.expect(.kw_to);
        const new_name = try self.expectIdentifier();
        return .{ .schema = .{ .rename = .{ .old_name = name, .new_name = new_name } } };
    }

    fn parseAlterDatabase(self: *Parser) Error!ast.Stmt {
        const start = self.pos;
        const name = try self.expectIdentifier();
        if (try stored_setting.parseChange(self)) |change| return .{ .stored_setting = .{
            .role = null,
            .database = name,
            .alters_database = true,
            .change = change,
        } };
        self.pos = start;
        return self.parseNewOwner(.database);
    }

    fn parseAlterFunction(self: *Parser, kind: ast.RoutineKind) Error!ast.Stmt {
        const start = self.pos;
        const if_exists = try self.matchIfExists();
        const name = try self.expectName(.routine);
        const parameters = try self.parseParametersOf(kind);
        if (if_exists or self.checkWord("owner")) {
            self.pos = start;
            return self.parseNewOwner(switch (kind) {
                inline else => |own| @field(ast.AlterOwnerStmt.Kind, @tagName(own)),
            });
        }
        return .{ .alter_function = .{
            .kind = kind,
            .name = name,
            .parameters = parameters,
            .action = try alter_function.parseAction(self, kind, name),
        } };
    }

    /// The only thing that can change about most objects is their owner.
    fn parseNewOwner(self: *Parser, kind: ast.AlterOwnerStmt.Kind) Error!ast.Stmt {
        const if_exists = try self.matchIfExists();
        const name = switch (kind) {
            .schema, .database => try self.expectIdentifier(),
            .function, .procedure, .aggregate, .routine => try self.expectName(.routine),
            .type, .domain => try self.expectName(.type),
            .table, .view, .materialized_view, .index, .sequence => try self.expectRelation(),
        };
        const parameters = switch (kind) {
            .function, .procedure, .routine => try self.parseNamedParameters(),
            .aggregate => try self.parseParametersOf(.aggregate),
            else => null,
        };
        if (!self.matchOwner()) {
            try self.addError(self.peek(), "expected OWNER TO");
            return error.ParseFailed;
        }
        return .{ .alter_owner = .{
            .kind = kind,
            .name = name,
            .parameters = parameters,
            .if_exists = if_exists,
            .owner = try role.parseName(self),
        } };
    }

    fn parseAlterType(self: *Parser) Error!ast.Stmt {
        const start = self.pos;
        const name = try self.expectName(.type);
        if (self.matchOwner()) {
            self.pos = start;
            return self.parseNewOwner(.type);
        }
        return .{ .alter_type = .{ .name = name, .action = try self.parseTypeAction(name) } };
    }

    fn parseTypeAction(self: *Parser, name: []const u8) Error!ast.AlterTypeStmt.Action {
        if (try self.matchNewSchema(name)) |new_name| return .{ .move_to = new_name };
        const starts_change = self.check(.kw_add) or self.check(.kw_drop) or self.check(.kw_alter);
        if (starts_change and self.wordsAhead(&.{"attribute"}, 1)) {
            return .{ .change_fields = try self.parseFieldChanges() };
        }
        if (self.match(.kw_add)) {
            try self.expectWord("value");
            const if_not_exists = try self.matchIfNotExists();
            const label = try self.expectLabel();
            const is_before = self.match(.kw_before);
            const has_place = is_before or self.match(.kw_after);
            return .{ .add_value = .{
                .label = label,
                .if_not_exists = if_not_exists,
                .beside = if (has_place)
                    .{ .label = try self.expectLabel(), .is_before = is_before }
                else
                    null,
            } };
        }
        _ = try self.expect(.kw_rename);
        if (self.match(.kw_to)) return .{ .rename = try self.expectNameBeside(name) };
        if (self.matchWord("attribute")) {
            const old_name = try self.expectIdentifier();
            _ = try self.expect(.kw_to);
            const new_name = try self.expectIdentifier();
            _ = self.matchCascade();
            return .{ .rename_field = .{ .old_name = old_name, .new_name = new_name } };
        }
        try self.expectWord("value");
        const old_label = try self.expectLabel();
        _ = try self.expect(.kw_to);
        return .{ .rename_value = .{
            .old_name = old_label,
            .new_name = try self.expectLabel(),
        } };
    }

    /// ADD, DROP and ALTER ATTRIBUTE of a composite type.
    fn parseFieldChanges(self: *Parser) Error![]const ast.AlterTypeStmt.FieldChange {
        var changes: std.ArrayList(ast.AlterTypeStmt.FieldChange) = .empty;
        while (true) {
            const verb = self.advance().type;
            try self.expectWord("attribute");
            const change: ast.AlterTypeStmt.FieldChange = switch (verb) {
                .kw_add => .{ .add = try self.parseNamedType() },
                .kw_drop => .{ .drop = .{
                    .if_exists = try self.matchIfExists(),
                    .name = try self.expectIdentifier(),
                    .cascade = self.matchCascade(),
                } },
                .kw_alter => retype: {
                    const name = try self.expectIdentifier();
                    if (self.match(.kw_set)) try self.expectWord("data");
                    _ = try self.expect(.kw_type);
                    const type_name = try self.parseTypeOfValues("expected the new type");
                    break :retype .{ .retype = .{ .name = name, .type = type_name } };
                },
                else => {
                    try self.addError(self.peek(), "expected ADD, DROP or ALTER ATTRIBUTE");
                    return error.ParseFailed;
                },
            };
            if (verb != .kw_drop) _ = self.matchCascade();
            try changes.append(self.alloc(), change);
            if (!self.match(.comma)) return changes.items;
        }
    }

    fn expectLabel(self: *Parser) Error![]const u8 {
        return self.stringText(try self.expect(.string_literal));
    }

    fn matchOwner(self: *Parser) bool {
        return self.matchWords(&.{ "owner", "to" });
    }

    /// From one parenthesis to the one that closes it.
    fn skipParentheses(self: *Parser) Error!void {
        _ = try self.expect(.left_paren);
        var depth: usize = 1;
        while (depth > 0) switch (self.advance().type) {
            .left_paren => depth += 1,
            .right_paren => depth -= 1,
            .eof => {
                try self.addError(self.peek(), "a parenthesis is not closed");
                return error.ParseFailed;
            },
            else => {},
        };
    }

    fn parseComment(self: *Parser) Error!ast.Stmt {
        const kinds = std.enums.values(ast.CommentStmt.Kind);
        _ = try self.expect(.kw_on);
        const token = self.advance();
        const word = self.lexeme(token);
        const is_materialized = token.type == .kw_materialized;
        if (is_materialized) _ = try self.expect(.kw_view);
        const kind = if (is_materialized) .materialized_view else for (kinds) |kind| {
            if (std.ascii.eqlIgnoreCase(@tagName(kind), word)) break kind;
        } else {
            const text = "COMMENT ON {s} is not supported yet";
            return self.refuse(token, not_supported, text, .{word});
        };
        var comment: ast.CommentStmt = .{ .kind = kind, .name = "", .text = null };
        switch (kind) {
            .column => {
                const owner = try self.parseColumnPlace();
                comment.name = owner.table;
                comment.column = owner.column;
            },
            .index => comment.name = try self.expectRelationOf(.index),
            .table, .view, .materialized_view, .sequence => {
                comment.name = try self.expectRelation();
            },
            .function, .procedure, .routine => {
                comment.name = try self.expectName(.routine);
                comment.parameters = try self.parseNamedParameters();
            },
            .aggregate => {
                comment.name = try self.expectName(.routine);
                comment.parameters = try self.parseParametersOf(.aggregate);
            },
            .type, .domain => comment.name = try self.expectName(.type),
            .extension, .schema => comment.name = try self.expectIdentifier(),
            .constraint, .trigger, .policy, .domain_constraint => {
                comment.name = try self.expectIdentifier();
                _ = try self.expect(.kw_on);
                if (kind == .constraint and self.match(.kw_domain)) {
                    comment.kind = .domain_constraint;
                    comment.owner = try self.expectName(.type);
                } else comment.owner = try self.expectRelation();
            },
        }
        _ = try self.expect(.kw_is);
        if (!self.match(.kw_null)) {
            const literal = try self.expect(.string_literal);
            comment.text = try self.stringText(literal);
        }
        return .{ .comment = comment };
    }

    // ── SEQUENCE ─────────────────────────

    fn parseCreateSequence(self: *Parser) Error!ast.Stmt {
        const if_not_exists = try self.matchIfNotExists();
        const name = try self.expectNewName();
        const options = try self.parseSequenceOptions(.create);
        return .{ .create_sequence = .{
            .name = name,
            .if_not_exists = if_not_exists,
            .options = options,
        } };
    }

    fn parseAlterSequence(self: *Parser) Error!ast.Stmt {
        const if_exists = try self.matchIfExists();
        const name = try self.expectRelation();
        if (self.match(.kw_rename)) {
            _ = try self.expect(.kw_to);
            return .{ .alter_sequence = .{
                .name = name,
                .if_exists = if_exists,
                .change = .{ .rename_to = try self.expectNameBeside(name) },
            } };
        }
        if (self.matchOwner()) {
            return .{ .alter_owner = .{
                .kind = .sequence,
                .name = name,
                .if_exists = if_exists,
                .owner = try role.parseName(self),
            } };
        }
        if (try self.matchNewSchema(name)) |new_name| {
            const change: @FieldType(ast.AlterSequenceStmt, "change") = .{ .move_to = new_name };
            return .{ .alter_sequence = .{
                .name = name,
                .if_exists = if_exists,
                .change = change,
            } };
        }
        const token = self.peek();
        const options = try self.parseSequenceOptions(.alter);
        if (std.meta.eql(options, .{})) {
            const text = "expected RENAME TO, SET SCHEMA or an option of the sequence";
            try self.addError(token, text);
            return error.ParseFailed;
        }
        return .{ .alter_sequence = .{
            .name = name,
            .if_exists = if_exists,
            .change = .{ .options = options },
        } };
    }

    fn parseDropSequence(self: *Parser) Error!ast.Stmt {
        const if_exists = try self.matchIfExists();
        var names: std.ArrayList([]const u8) = .empty;
        while (true) {
            try names.append(self.alloc(), try self.expectRelation());
            if (!self.match(.comma)) break;
        }
        return .{ .drop_sequence = .{
            .names = names.items,
            .if_exists = if_exists,
            .cascade = self.matchCascade(),
        } };
    }

    /// Where the options of a sequence stand.
    const SequencePlace = enum { create, alter, column };

    fn parseSequenceOptions(self: *Parser, place: SequencePlace) Error!ast.SequenceOptions {
        var options: ast.SequenceOptions = .{};
        while (try self.parseSequenceOption(place, &options)) {}
        return options;
    }

    /// False if no option comes.
    fn parseSequenceOption(
        self: *Parser,
        place: SequencePlace,
        options: *ast.SequenceOptions,
    ) Error!bool {
        const token = self.peek();
        if (self.match(.kw_as)) {
            try self.setOption(token, &options.type, try self.parseSequenceType());
        } else if (self.matchWord("increment")) {
            _ = self.match(.kw_by);
            try self.setOption(token, &options.increment, try self.parseBigint());
        } else if (self.matchWord("minvalue")) {
            try self.setOption(token, &options.min, .{ .value = try self.parseBigint() });
        } else if (self.matchWord("maxvalue")) {
            try self.setOption(token, &options.max, .{ .value = try self.parseBigint() });
        } else if (self.matchWords(&.{ "no", "minvalue" })) {
            try self.setOption(token, &options.min, .none);
        } else if (self.matchWords(&.{ "no", "maxvalue" })) {
            try self.setOption(token, &options.max, .none);
        } else if (self.matchWords(&.{ "no", "cycle" })) {
            try self.setOption(token, &options.cycles, false);
        } else if (self.matchWord("cycle")) {
            try self.setOption(token, &options.cycles, true);
        } else if (self.matchWord("start")) {
            _ = self.match(.kw_with);
            try self.setOption(token, &options.start, try self.parseBigint());
        } else if (self.matchWord("cache")) {
            try self.setOption(token, &options.cache, try self.parseBigint());
        } else if (self.matchWords(&.{ "owned", "by" })) {
            try self.setOption(token, &options.owner, try self.parseSequenceOwner());
        } else if (place != .create and self.matchWord("restart")) {
            try self.setOption(token, &options.restart, try self.parseRestart());
        } else if (place == .column and self.matchWords(&.{ "sequence", "name" })) {
            try self.setOption(token, &options.name, try self.expectNewName());
        } else return false;
        return true;
    }

    fn setOption(
        self: *Parser,
        token: Token,
        option: anytype,
        value: @TypeOf(option.*.?),
    ) Error!void {
        if (option.* != null) {
            return self.refuse(token, "42601", "conflicting or redundant options", .{});
        }
        option.* = value;
    }

    fn parseSequenceType(self: *Parser) Error!ast.SequenceType {
        _ = try self.takeSchema();
        const names = std.StaticStringMapWithEql(
            ast.SequenceType,
            std.static_string_map.eqlAsciiIgnoreCase,
        ).initComptime(.{
            .{ "smallint", .smallint }, .{ "int2", .smallint },
            .{ "integer", .integer },   .{ "int", .integer },
            .{ "int4", .integer },      .{ "bigint", .bigint },
            .{ "int8", .bigint },
        });
        const token = self.peek();
        if (names.get(self.lexeme(token))) |found| {
            _ = self.advance();
            return found;
        }
        _ = try self.expectTypeName();
        return self.refuse(token, "22023", sequence_type_text, .{});
    }

    const sequence_type_text = "sequence type must be smallint, integer, or bigint";

    /// A whole number with a sign or without one.
    fn parseBigint(self: *Parser) Error!i64 {
        const token = self.peek();
        const is_negative = self.match(.minus);
        if (!is_negative) _ = self.match(.plus);
        const number = try self.expect(.integer_literal);
        const sign = if (is_negative) "-" else "";
        const digits = try std.mem.concat(self.alloc(), u8, &.{ sign, self.lexeme(number) });
        return cast.parseWhole(i64, digits) catch {
            const text = "value \"{s}\" is out of range for type bigint";
            return self.refuse(token, "22003", text, .{digits});
        };
    }

    fn parseRestart(self: *Parser) Error!ast.SequenceOptions.Restart {
        const has_number = self.match(.kw_with) or self.check(.integer_literal) or
            self.check(.minus) or self.check(.plus);
        return if (has_number) .{ .at = try self.parseBigint() } else .at_start;
    }

    /// `table.column`, or NONE.
    fn parseSequenceOwner(self: *Parser) Error!ast.SequenceOptions.Owner {
        const token = self.peek();
        if (!self.checkAhead(.dot, 1)) {
            if (self.matchWord("none")) return .none;
            const text = "invalid OWNED BY option, it takes table.column or NONE";
            return self.refuse(token, "42601", text, .{});
        }
        return .{ .column = try self.parseColumnPlace() };
    }

    /// `table.column` or `schema.table.column`.
    fn parseColumnPlace(self: *Parser) Error!ast.SequenceOwner {
        const has_schema = self.checkAhead(.dot, 1) and self.checkAhead(.dot, 3);
        const table = if (has_schema)
            try self.expectRelation()
        else
            try self.expectFound(.relation);
        _ = try self.expect(.dot);
        return .{ .table = table, .column = try self.expectIdentifier() };
    }

    fn parseAlterTrigger(self: *Parser) Error!ast.AlterTriggerStmt {
        _ = try self.expect(.kw_trigger);

        const name = try self.expectIdentifier();

        // Optional ON table_name (some SQL dialects require it, some don't)
        var table_name: ?[]const u8 = null;
        if (self.match(.kw_on)) {
            table_name = try self.expectRelation();
        }

        const change: @FieldType(ast.AlterTriggerStmt, "change") = if (self.match(.kw_enable))
            .enable
        else if (self.match(.kw_disable))
            .disable
        else if (table_name != null and self.match(.kw_rename)) renamed: {
            _ = try self.expect(.kw_to);
            break :renamed .{ .rename = try self.expectIdentifier() };
        } else {
            try self.addError(self.peek(), "expected ENABLE, DISABLE or RENAME");
            return error.ParseFailed;
        };
        return .{ .name = name, .table_name = table_name, .change = change };
    }

    // ── CREATE ROLE / DROP ROLE / ALTER ROLE ────────────────

    // ── CREATE POLICY / DROP POLICY / ALTER TABLE RLS ───────────

    fn parseCreatePolicy(self: *Parser) Error!ast.CreatePolicyStmt {
        _ = try self.expect(.kw_policy);

        const policy_name = try self.expectIdentifier();

        _ = try self.expect(.kw_on);
        const table_name = try self.expectRelation();

        // Optional AS {PERMISSIVE | RESTRICTIVE}
        var policy_type: ast.PolicyType = .permissive;
        if (self.match(.kw_as)) {
            if (self.match(.kw_permissive)) {
                policy_type = .permissive;
            } else if (self.match(.kw_restrictive)) {
                policy_type = .restrictive;
            } else {
                try self.addError(self.peek(), "expected PERMISSIVE or RESTRICTIVE after AS");
                return error.ParseFailed;
            }
        }

        // Optional FOR {ALL | SELECT | INSERT | UPDATE | DELETE}
        var command: ast.PolicyCommand = .all;
        if (self.match(.kw_for)) {
            if (self.match(.kw_all)) {
                command = .all;
            } else if (self.match(.kw_select)) {
                command = .select;
            } else if (self.match(.kw_insert)) {
                command = .insert;
            } else if (self.match(.kw_update)) {
                command = .update;
            } else if (self.match(.kw_delete)) {
                command = .delete;
            } else {
                try self.addError(
                    self.peek(),
                    "expected ALL, SELECT, INSERT, UPDATE, or DELETE after FOR",
                );
                return error.ParseFailed;
            }
        }

        var stmt: ast.CreatePolicyStmt = .{
            .policy_name = policy_name,
            .table_name = table_name,
            .policy_type = policy_type,
            .command = command,
        };
        try policy_mod.parseParts(self, &stmt);
        return stmt;
    }

    fn parseDropPolicy(self: *Parser) Error!ast.DropPolicyStmt {
        _ = try self.expect(.kw_policy);

        var if_exists = false;
        if (self.match(.kw_if)) {
            _ = try self.expect(.kw_exists);
            if_exists = true;
        }

        const policy_name = try self.expectIdentifier();

        _ = try self.expect(.kw_on);
        const table_name = try self.expectRelation();

        return .{
            .policy_name = policy_name,
            .table_name = table_name,
            .if_exists = if_exists,
        };
    }

    /// Behind ALTER TABLE or ALTER MATERIALIZED VIEW.
    const AlteredKind = @FieldType(ast.AlterTableStmt, "kind");

    fn parseAlterTable(self: *Parser, kind: AlteredKind) Error!ast.Stmt {
        const if_exists = try self.matchIfExists();
        const named = try self.expectMaybeOnly();
        const table_name = named.name;
        self.row_table = table_name;
        var actions: std.ArrayList(ast.AlterTableAction) = .empty;
        if (self.match(.kw_rename)) {
            try actions.append(self.alloc(), try self.parseRename(table_name));
        } else if (try partition_syntax.parseAction(self)) |action| {
            try actions.append(self.alloc(), action);
        } else while (true) {
            try actions.append(self.alloc(), try self.parseAlterTableAction(kind, table_name));
            if (!self.match(.comma)) break;
        }
        // That can be a view or a sequence.
        if (actions.items.len == 1 and actions.items[0] == .owner) {
            return .{ .alter_owner = .{
                .kind = switch (kind) {
                    inline else => |own| @field(ast.AlterOwnerStmt.Kind, @tagName(own)),
                },
                .name = table_name,
                .if_exists = if_exists,
                .owner = actions.items[0].owner,
            } };
        }
        return .{ .alter_table = .{
            .table_name = table_name,
            .is_only = named.is_only,
            .kind = kind,
            .if_exists = if_exists,
            .actions = actions.items,
        } };
    }

    /// Something can have the name `if`.
    pub fn matchIfNotExists(self: *Parser) Error!bool {
        const is_name = !self.checkAhead(.kw_not, 1) and !self.checkAhead(.kw_exists, 1);
        if (is_name or !self.match(.kw_if)) return false;
        _ = try self.expect(.kw_not);
        _ = try self.expect(.kw_exists);
        return true;
    }

    pub fn matchIfExists(self: *Parser) Error!bool {
        if (!self.checkAhead(.kw_exists, 1) or !self.match(.kw_if)) return false;
        _ = try self.expect(.kw_exists);
        return true;
    }

    /// PostgreSQL takes no other action beside this one.
    fn parseRename(self: *Parser, table: []const u8) Error!ast.AlterTableAction {
        if (self.match(.kw_to)) return .{ .rename_to = try self.expectNameBeside(table) };
        const is_constraint = self.match(.kw_constraint);
        if (!is_constraint) _ = self.match(.kw_column);
        const old_name = try self.expectIdentifier();
        _ = try self.expect(.kw_to);
        const names: ast.NewName = .{
            .old_name = old_name,
            .new_name = try self.expectIdentifier(),
        };
        return if (is_constraint) .{ .rename_constraint = names } else .{ .rename_column = names };
    }

    fn parseAlterTableAction(
        self: *Parser,
        kind: AlteredKind,
        table: []const u8,
    ) Error!ast.AlterTableAction {
        if (self.match(.kw_add)) return self.parseAddToTable();
        if (self.match(.kw_drop)) return self.parseDropFromTable();
        if (self.match(.kw_alter)) return self.parseAlterColumn();
        if (self.matchWord("validate")) {
            _ = try self.expect(.kw_constraint);
            return .{ .validate_constraint = try self.expectIdentifier() };
        }
        if (self.matchOwner()) return .{ .owner = try role.parseName(self) };
        if (try self.matchNewSchema(table)) |name| return .{ .set_schema = name };
        const storage: storage_option.Kind = if (kind == .view) .view else .table;
        if (try storage_option.parseAction(self, storage)) |action| return action;
        if (self.check(.kw_enable) or self.check(.kw_disable)) {
            if (try self.parseTriggerSwitch()) |change| return .{ .trigger = change };
        }
        const token = self.peek();
        const change: ast.RowSecurity = if (self.match(.kw_enable))
            .enable
        else if (self.match(.kw_disable))
            .disable
        else if (self.match(.kw_force))
            .force
        else if (self.match(.kw_no)) no: {
            _ = try self.expect(.kw_force);
            break :no .no_force;
        } else {
            try self.addError(token, "expected ADD, DROP, ALTER, RENAME, SET, RESET, VALIDATE, " ++
                "ENABLE, DISABLE, FORCE or NO FORCE after ALTER TABLE");
            return error.ParseFailed;
        };
        _ = try self.expect(.kw_row);
        _ = try self.expect(.kw_level);
        _ = try self.expect(.kw_security);
        return .{ .row_security = change };
    }

    /// `ENABLE TRIGGER name`, `DISABLE TRIGGER ALL` and their like. Null if it is something else.
    fn parseTriggerSwitch(self: *Parser) Error!?ast.TriggerSwitch {
        const is_enabled = self.check(.kw_enable);
        if (is_enabled and self.wordsAhead(&.{ "replica", "trigger" }, 1)) {
            const text = "ENABLE REPLICA TRIGGER is not supported";
            return self.refuse(self.peek(), "0A000", text, .{});
        }
        const is_always = is_enabled and self.wordsAhead(&.{ "always", "trigger" }, 1);
        if (!is_always and !self.checkAhead(.kw_trigger, 1)) return null;
        for (0..if (is_always) 3 else 2) |_| _ = self.advance();
        const is_all = !is_always and (self.match(.kw_all) or self.matchWord("user"));
        const name = if (is_all) null else try self.expectIdentifier();
        return .{ .name = name, .is_enabled = is_enabled };
    }

    fn parseAddToTable(self: *Parser) Error!ast.AlterTableAction {
        if (self.peekIsTableConstraint()) {
            if (try self.parseKeyOfIndex()) |key| return .{ .add_key = key };
            return .{ .add_constraint = try self.parseTableConstraint() };
        }
        _ = self.match(.kw_column);
        const if_not_exists = try self.matchIfNotExists();
        return .{ .add_column = .{
            .col_def = try self.parseColumnDef(),
            .if_not_exists = if_not_exists,
        } };
    }

    /// `[CONSTRAINT name] UNIQUE USING INDEX index`. Null if it is another constraint.
    fn parseKeyOfIndex(self: *Parser) Error!?ast.KeyOfIndex {
        const start = self.pos;
        const name = if (self.match(.kw_constraint)) try self.expectIdentifier() else null;
        const is_primary = self.matchWords(&.{ "primary", "key" });
        if (is_primary or self.match(.kw_unique)) {
            if (self.matchWords(&.{ "using", "index" })) return .{
                .name = name,
                .index = try self.expectIdentifier(),
                .is_primary = is_primary,
                .flags = try self.parseConstraintFlags(.key, false),
            };
        }
        self.pos = start;
        return null;
    }

    fn parseDropFromTable(self: *Parser) Error!ast.AlterTableAction {
        const is_constraint = self.match(.kw_constraint);
        if (!is_constraint) _ = self.match(.kw_column);
        const if_exists = try self.matchIfExists();
        const name = try self.expectIdentifier();
        const cascade = self.match(.kw_cascade);
        if (!cascade) _ = self.match(.kw_restrict);
        const dropped: ast.DroppedPart = .{
            .name = name,
            .if_exists = if_exists,
            .cascade = cascade,
        };
        return if (is_constraint) .{ .drop_constraint = dropped } else .{ .drop_column = dropped };
    }

    fn parseAlterColumn(self: *Parser) Error!ast.AlterTableAction {
        if (self.match(.kw_constraint)) return .{ .alter_constraint = .{
            .name = try self.expectIdentifier(),
            .flags = try self.parseConstraintFlags(.foreign_key, false),
        } };
        _ = self.match(.kw_column);
        const name = try self.expectIdentifier();
        return .{ .alter_column = .{
            .col_name = name,
            .action = try self.parseAlterColumnAction(),
        } };
    }

    fn parseAlterColumnAction(self: *Parser) Error!ast.AlterColumnAction {
        const token = self.peek();
        if (self.match(.kw_type)) return .{ .set_type = try self.parseNewType() };
        if (try storage_option.parseColumnAction(self)) return .no_change;
        if (self.checkWord("restart")) return self.parseSetIdentity();
        if (self.match(.kw_add)) {
            try self.expectWord("generated");
            const kind = try self.parseIdentityKind();
            _ = try self.expect(.kw_as);
            try self.expectWord("identity");
            const options = try self.parseIdentityOptions();
            return .{ .add_identity = .{ .kind = kind, .options = options } };
        }
        if (self.match(.kw_set)) {
            if (self.match(.kw_default)) {
                const start = self.peek().start;
                const expr = try self.parseExpr(0);
                return .{ .set_default = .{ .expr = expr, .sql = try self.sourceSince(start) } };
            }
            if (self.match(.kw_not)) {
                _ = try self.expect(.kw_null);
                return .set_not_null;
            }
            if (self.matchWord("data")) {
                _ = try self.expect(.kw_type);
                return .{ .set_type = try self.parseNewType() };
            }
            self.pos -= 1;
            return self.parseSetIdentity();
        } else if (self.match(.kw_drop)) {
            if (self.match(.kw_default)) return .drop_default;
            if (self.matchWord("identity")) {
                return .{ .drop_identity = .{ .if_exists = try self.matchIfExists() } };
            }
            if (self.matchWord("expression")) {
                return .{ .drop_expression = .{ .if_exists = try self.matchIfExists() } };
            }
            if (self.match(.kw_not)) {
                _ = try self.expect(.kw_null);
                return .drop_not_null;
            }
        }
        try self.addError(token, "expected TYPE, SET DATA TYPE, SET DEFAULT, DROP DEFAULT, " ++
            "SET NOT NULL, DROP NOT NULL, ADD GENERATED, SET GENERATED, DROP IDENTITY, " ++
            "DROP EXPRESSION or RESTART after the name of the column");
        return error.ParseFailed;
    }

    /// Any number of `SET GENERATED ...`, `SET` with an option of a sequence, and `RESTART`.
    fn parseSetIdentity(self: *Parser) Error!ast.AlterColumnAction {
        var kind: ?ast.Identity = null;
        var options: ast.SequenceOptions = .{};
        while (true) {
            const token = self.peek();
            if (self.matchWord("restart")) {
                try self.setOption(token, &options.restart, try self.parseRestart());
            } else if (self.match(.kw_set)) {
                if (self.matchWord("generated")) {
                    try self.setOption(token, &kind, try self.parseIdentityKind());
                } else if (!try self.parseSequenceOption(.column, &options)) {
                    try self.addError(self.peek(), "expected DEFAULT, NOT NULL, DATA TYPE, " ++
                        "GENERATED or an option of a sequence after SET");
                    return error.ParseFailed;
                }
            } else break;
        }
        return .{ .set_identity = .{ .kind = kind, .options = options } };
    }

    fn parseNewType(self: *Parser) Error!ast.NewType {
        const first = self.peek();
        const type_name = try self.expectTypeName();
        try self.checkStoredType(first, &type_name);
        if (self.matchWord("collate")) try self.parseCollation();
        if (!self.match(.kw_using)) return .{ .type_name = type_name };
        const start = self.peek().start;
        const expr = try self.parseExpr(0);
        return .{
            .type_name = type_name,
            .using = .{ .expr = expr, .sql = try self.sourceSince(start) },
        };
    }

    // ── CREATE VIEW / DROP VIEW ────────────────────

    fn parseCreateView(self: *Parser, or_kw_seen: bool) Error!ast.CreateViewStmt {
        const a = self.alloc();
        var or_replace = false;

        if (or_kw_seen) {
            // CREATE OR REPLACE VIEW
            _ = try self.expect(.kw_or);
            _ = try self.expect(.kw_replace);
            or_replace = true;
        }

        _ = try self.expect(.kw_view);

        const if_not_exists = try self.matchIfNotExists();

        const start = self.peek();
        const has_schema = self.checkAhead(.dot, 1);
        var name = try self.expectNewName();

        // Optional column list: CREATE VIEW v (col1, col2) AS ...
        var column_names = std.ArrayListUnmanaged([]const u8).empty;
        if (self.match(.left_paren)) {
            while (!self.check(.right_paren) and !self.check(.eof)) {
                const col = try self.expectIdentifier();
                column_names.append(a, col) catch return error.OutOfMemory;
                if (!try self.matchComma()) break;
            }
            _ = try self.expect(.right_paren);
        }

        var options: ast.ViewOptions = .{};
        if (self.match(.kw_with)) {
            const listed = try storage_option.parseList(self, .view);
            listed.applyTo(&options);
        }
        _ = try self.expect(.kw_as);

        self.names_temporary = false;
        const select = try self.parseSelect();
        const becomes_temporary = self.path.is_of_session and self.names_temporary and
            !temporary.isName(name);
        if (becomes_temporary and has_schema) {
            const text = "cannot create temporary relation in non-temporary schema";
            return self.refuse(start, "42P16", text, .{});
        }
        if (becomes_temporary) {
            const own_name = schema_mod.ownName(name);
            name = try self.join(try temporary.schemaFor(self), own_name);
        }

        // Optional: WITH [LOCAL | CASCADED] CHECK OPTION
        if (self.check(.kw_with)) {
            // Peek ahead to distinguish WITH CHECK OPTION from other WITH clauses
            if (self.checkAhead(.kw_check, 1) or
                self.checkAhead(.kw_local, 1) or
                self.checkAhead(.kw_cascaded, 1))
            {
                _ = self.advance(); // consume WITH
                if (self.match(.kw_local)) {
                    options.check = .local;
                } else if (self.match(.kw_cascaded)) {
                    options.check = .cascaded;
                } else {
                    // WITH CHECK OPTION (default is CASCADED per SQL standard)
                    options.check = .cascaded;
                }
                _ = try self.expect(.kw_check);
                _ = try self.expect(.kw_option);
            }
        }

        return .{
            .name = name,
            .select = select,
            .or_replace = or_replace,
            .if_not_exists = if_not_exists,
            .column_names = column_names.toOwnedSlice(a) catch return error.OutOfMemory,
            .options = options,
            .becomes_temporary = becomes_temporary,
        };
    }

    // ── CREATE TYPE / DROP TYPE ────────────────────

    fn parseCreateType(self: *Parser) Error!ast.CreateTypeStmt {
        const a = self.alloc();
        _ = try self.expect(.kw_type);
        const name = try self.expectNewName();
        _ = try self.expect(.kw_as);
        if (self.match(.left_paren)) return .{ .name = name, .fields = try self.parseFields() };
        _ = try self.expect(.kw_enum);
        _ = try self.expect(.left_paren);

        var values = std.ArrayListUnmanaged([]const u8).empty;

        while (!self.check(.right_paren) or values.items.len > 0) {
            const tok = self.peek();
            if (tok.type != .string_literal) {
                try self.addError(tok, "expected string literal for enum value");
                return error.ParseFailed;
            }
            _ = self.advance();
            try values.append(a, try self.stringText(tok));
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_paren);

        return .{ .name = name, .values = values.toOwnedSlice(a) catch return error.OutOfMemory };
    }

    /// The fields of a composite type. It can have none.
    fn parseFields(self: *Parser) Error![]const ast.NamedType {
        var fields: std.ArrayList(ast.NamedType) = .empty;
        while (!self.check(.right_paren) or fields.items.len > 0) {
            const start = self.peek();
            const field = try self.parseNamedType();
            for (fields.items) |*other| if (std.mem.eql(u8, other.name, field.name)) {
                const text = "column \"{s}\" specified more than once";
                return self.refuse(start, "42701", text, .{field.name});
            };
            try fields.append(self.alloc(), field);
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_paren);
        return fields.items;
    }

    fn parseNamedType(self: *Parser) Error!ast.NamedType {
        const name = try self.expectIdentifier();
        const type_name = try self.parseTypeOfValues("expected the type of the field");
        return .{ .name = name, .type = type_name };
    }

    /// A type that values can have. SERIAL is only one for the column of a table.
    fn parseTypeOfValues(self: *Parser, missing: []const u8) Error!ast.TypeName {
        const start = self.peek();
        const found = try self.parseTypeName() orelse return self.noType(missing);
        switch (found.data_type) {
            .type_serial, .type_bigserial, .type_smallserial => {
                const text = "type \"{s}\" does not exist";
                return self.refuse(start, "42704", text, .{self.nameOf(start)});
            },
            else => {},
        }
        try self.checkStoredType(start, &found);
        if (self.matchWord("collate")) try self.parseCollation();
        return found;
    }

    /// A stored row of a table would have to follow what ALTER TABLE does to that table.
    fn checkStoredType(self: *Parser, start: Token, found: *const ast.TypeName) Error!void {
        const composite = found.modifier.composite orelse return;
        if (!composite.is_of_table) return;
        const text = "columns with rows of table \"{s}\" are not supported yet";
        return self.refuse(start, not_supported, text, .{schema_mod.ownName(composite.name)});
    }

    // ── CREATE DOMAIN / ALTER DOMAIN ──

    fn parseCreateDomain(self: *Parser) Error!ast.CreateDomainStmt {
        _ = try self.expect(.kw_domain);
        const name = try self.expectNewName();
        _ = self.match(.kw_as);
        const base = try self.parseTypeOfValues("expected the type of the domain");
        return .{
            .name = name,
            .base = base,
            .constraints = try self.parseDomainConstraints(),
        };
    }

    fn parseDomainConstraints(self: *Parser) Error![]const ast.ColumnConstraint {
        var constraints: std.ArrayList(ast.ColumnConstraint) = .empty;
        var takes_null: ?bool = null;
        var has_default = false;
        while (self.peekIsColumnConstraint()) {
            const start = self.peek();
            const constraint = try self.parseColumnConstraint() orelse {
                try self.checkNullOnce(start, takes_null, true);
                takes_null = true;
                continue;
            };
            try self.checkDomainRule(start, constraint.rule);
            switch (constraint.rule) {
                .not_null => {
                    try self.checkNullOnce(start, takes_null, false);
                    takes_null = false;
                },
                .default => {
                    if (has_default) {
                        const text = "multiple default expressions";
                        return self.refuse(start, syntax_error, text, .{});
                    }
                    has_default = true;
                },
                else => {},
            }
            try constraints.append(self.alloc(), constraint);
        }
        return constraints.items;
    }

    fn checkNullOnce(self: *Parser, start: Token, before: ?bool, now: bool) Error!void {
        if (before orelse now == now) return;
        const text = "conflicting NULL/NOT NULL constraints";
        return self.refuse(start, syntax_error, text, .{});
    }

    fn checkDomainRule(self: *Parser, start: Token, rule: ast.ColumnRule) Error!void {
        const kind = switch (rule) {
            .not_null, .default, .check => return,
            .primary_key => "primary key",
            .unique => "unique",
            .foreign_key => "foreign key",
        };
        const text = "{s} constraints not possible for domains";
        return self.refuse(start, syntax_error, text, .{kind});
    }

    fn parseAlterDomain(self: *Parser) Error!ast.Stmt {
        const start = self.pos;
        const if_exists = try self.matchIfExists();
        const name = try self.expectName(.type);
        if (if_exists or self.matchOwner()) {
            self.pos = start;
            return self.parseNewOwner(.domain);
        }
        return .{ .alter_domain = .{ .name = name, .action = try self.parseDomainAction(name) } };
    }

    fn parseDomainAction(self: *Parser, name: []const u8) Error!ast.AlterDomainStmt.Action {
        if (try self.matchNewSchema(name)) |new_name| return .{ .move_to = new_name };
        const start = self.peek();
        if (self.match(.kw_set)) {
            if (!self.check(.kw_default) and !self.check(.kw_not)) {
                return self.failWith("expected DEFAULT or NOT NULL after SET");
            }
            const rule = try self.parseColumnRule();
            if (rule == .default) return .{ .set_default = rule.default };
            return .{ .set_not_null = true };
        }
        if (self.match(.kw_add)) {
            const constraint = try self.parseNewDomainConstraint();
            try self.checkDomainRule(start, constraint.rule);
            return .{ .add_constraint = constraint };
        }
        if (self.match(.kw_drop)) {
            if (self.match(.kw_default)) return .{ .set_default = null };
            if (self.match(.kw_not)) {
                _ = try self.expect(.kw_null);
                return .{ .set_not_null = false };
            }
            _ = try self.expect(.kw_constraint);
            const if_exists = try self.matchIfExists();
            const constraint = try self.expectIdentifier();
            const cascade = self.matchCascade();
            const dropped: ast.DroppedPart = .{
                .name = constraint,
                .if_exists = if_exists,
                .cascade = cascade,
            };
            return .{ .drop_constraint = dropped };
        }
        if (self.matchWord("validate")) {
            _ = try self.expect(.kw_constraint);
            return .{ .validate_constraint = try self.expectIdentifier() };
        }
        if (!self.match(.kw_rename)) {
            return self.failWith("expected SET, DROP, ADD, VALIDATE, RENAME or OWNER");
        }
        if (self.match(.kw_to)) return .{ .rename = try self.expectNameBeside(name) };
        _ = try self.expect(.kw_constraint);
        const old_name = try self.expectIdentifier();
        _ = try self.expect(.kw_to);
        const names: ast.NewName = .{
            .old_name = old_name,
            .new_name = try self.expectIdentifier(),
        };
        return .{ .rename_constraint = names };
    }

    fn parseNewDomainConstraint(self: *Parser) Error!ast.ColumnConstraint {
        const name = if (self.match(.kw_constraint)) try self.expectIdentifier() else null;
        if (self.check(.kw_default)) return self.failWith("expected CHECK or NOT NULL");
        const rule = try self.parseColumnRule();
        const flags = if (rule == .check) try self.parseConstraintFlags(.check, true) else no: {
            break :no ast.ConstraintFlags{};
        };
        return .{ .name = name, .rule = rule, .flags = flags };
    }

    fn parseDropDomain(self: *Parser) Error!ast.DropStmt {
        _ = try self.expect(.kw_domain);
        return self.parseDropped(.type);
    }

    // ── CREATE FUNCTION / DROP FUNCTION ──────────────────

    fn parseCreateFunction(self: *Parser, is_replacing: bool) Error!ast.CreateFunctionStmt {
        if (is_replacing) {
            _ = try self.expect(.kw_or);
            _ = try self.expect(.kw_replace);
        }
        const is_procedure = self.matchWord("procedure");
        if (!is_procedure) _ = try self.expect(.kw_function);
        const name = try self.expectNewName();
        const written = try self.parseFunctionParameters();
        const start = self.peek();
        const returns, const parameters = if (is_procedure)
            .{ try self.returnOfProcedure(start, written), written }
        else if (self.match(.kw_returns))
            try self.parseFunctionReturn(written)
        else
            .{ try self.returnOfOutputs(start, written), written };
        var options: FunctionOptions = .{};
        while (true) {
            const option = self.peek();
            if (!try self.parseFunctionOption(&options)) break;
            if (is_procedure and (options.volatility != null or options.is_strict != null)) {
                const text = "invalid attribute in procedure definition";
                return self.refuse(option, "42P13", text, .{});
            }
        }
        // Other than in PostgreSQL, SQL is the language of a function that names none.
        const language = options.language orelse "sql";
        const body = options.body orelse
            return self.refuse(start, "42P13", "no function body specified", .{});
        return .{
            .name = name,
            .parameters = parameters,
            .returns = returns,
            .language = language,
            .body = body,
            .volatility = options.volatility orelse .vol,
            .is_strict = options.is_strict orelse false,
            .search_path = options.search_path,
            .is_definer = options.is_definer orelse false,
            .or_replace = is_replacing,
            .is_procedure = is_procedure,
        };
    }

    /// CALL gives a row if there is a parameter with OUT, also if it is only one.
    fn returnOfProcedure(
        self: *Parser,
        start: Token,
        parameters: []const ast.FunctionParam,
    ) Error!ast.FunctionReturn {
        var has_outputs = false;
        var has_default = false;
        for (parameters, 1..) |*parameter, number| {
            if (parameter.mode == .variadic and number < parameters.len) {
                const text = "VARIADIC parameter must be the last parameter";
                return self.refuse(start, "42P13", text, .{});
            }
            if (parameter.default_sql.len > 0) has_default = true;
            if (!parameter.mode.isOutput()) continue;
            has_outputs = true;
            if (!has_default or parameter.default_sql.len > 0) continue;
            const text = "procedure OUT parameters cannot appear after one with a default value";
            return self.refuse(start, "42P13", text, .{});
        }
        return .{ .kind = if (has_outputs) .record else .nothing };
    }

    /// `(a INTEGER, IN TEXT, c NUMERIC(8, 2) DEFAULT 1.5, OUT d TEXT)`
    fn parseFunctionParameters(self: *Parser) Error![]const ast.FunctionParam {
        _ = try self.expect(.left_paren);
        var parameters: std.ArrayList(ast.FunctionParam) = .empty;
        if (self.match(.right_paren)) return &.{};
        var last_input: ?ast.FunctionParam = null;
        while (true) {
            const start = self.peek();
            var parameter = try self.parseFunctionParameter();
            const has_default = self.match(.kw_default) or self.match(.equals);
            const default_start = self.peek().start;
            if (has_default) {
                _ = try self.parseExpr(0);
                parameter.default_sql = try self.sourceSince(default_start);
            }
            if (parameter.mode.isInput()) {
                try self.checkInput(start, &parameter, last_input);
                last_input = parameter;
            } else if (has_default) {
                const text = "only input parameters can have default values";
                return self.refuse(start, "42P13", text, .{});
            }
            try parameters.append(self.alloc(), parameter);
            if (!try self.matchComma()) break;
        }
        _ = try self.expect(.right_paren);
        return parameters.items;
    }

    /// Refuse a parameter that cannot be behind the one before it.
    fn checkInput(
        self: *Parser,
        start: Token,
        parameter: *const ast.FunctionParam,
        before: ?ast.FunctionParam,
    ) Error!void {
        const target: cast.Target = .fromAst(parameter.type.data_type, parameter.type.modifier);
        const kind = polymorphic.Kind.of(target);
        const is_array = target.column_type == .array or kind != null and kind.?.isArray();
        if (parameter.mode == .variadic and !is_array) {
            return self.refuse(start, "42P13", "VARIADIC parameter must be an array", .{});
        }
        const last = before orelse return;
        if (last.mode == .variadic) {
            const text = "VARIADIC parameter must be the last input parameter";
            return self.refuse(start, "42P13", text, .{});
        }
        if (last.default_sql.len == 0 or parameter.default_sql.len > 0) return;
        const text = "input parameters after one with a default value must also have defaults";
        return self.refuse(start, "42P13", text, .{});
    }

    fn matchParameterMode(self: *Parser) ?ast.ParameterMode {
        if (self.match(.kw_in)) return if (self.matchWord("out")) .inout else .in;
        inline for (.{ .out, .inout, .variadic }) |mode| {
            if (self.peek().type != .quoted_identifier and self.matchWord(@tagName(mode))) {
                return mode;
            }
        }
        return null;
    }

    /// A name with a type, or only a type. IN, OUT or their like stands before it or in it.
    pub fn parseFunctionParameter(self: *Parser) Error!ast.FunctionParam {
        const first_mode = self.matchParameterMode();
        const token = self.peek();
        const next: TokenType = if (self.pos + 1 < self.tokens.len)
            self.tokens[self.pos + 1].type
        else
            .eof;
        const has_name = isName(token) and switch (next) {
            .comma, .right_paren, .left_paren, .left_bracket, .dot => false,
            .equals, .kw_default, .kw_array, .kw_order, .eof => false,
            // DOUBLE PRECISION, CHARACTER VARYING, TIMESTAMP WITH TIME ZONE
            else => !self.beginsLongType(),
        };
        const name = if (has_name) try self.expectIdentifier() else "";
        const mode = first_mode orelse self.matchParameterMode() orelse .in;
        const type_name = try self.parseParameterType() orelse
            return self.noType("expected data type for parameter");
        return .{ .name = name, .type = type_name, .mode = mode };
    }

    /// The type of a parameter or of a result. It has no limits, as in PostgreSQL: `VARCHAR(3)` is
    /// any VARCHAR.
    pub fn parseParameterType(self: *Parser) Error!?ast.TypeName {
        if (try self.matchPolymorphic()) |own| return own;
        var own = try self.parseTypeOfColumn() orelse try self.parseTypeName() orelse return null;
        switch (own.modifier.element orelse own.data_type) {
            .type_varchar, .type_char, .type_numeric, .type_decimal => {},
            .type_time, .type_timestamp, .type_timestamptz, .type_interval => {},
            else => return own, // The precision says which type it is.
        }
        own.modifier.length = 0;
        own.modifier.precision = 0;
        own.modifier.scale = 0;
        return own;
    }

    /// `anyelement` and its like.
    fn matchPolymorphic(self: *Parser) Error!?ast.TypeName {
        const before = self.pos;
        const schema = try self.takeSchema();
        const is_of_system = if (schema) |own| std.mem.eql(u8, own, own_schema) else true;
        if (is_of_system and isName(self.peek())) {
            if (polymorphic.Kind.named(self.nameOf(self.peek()))) |kind| {
                _ = self.advance();
                const precision = @backingInt(kind);
                return .{ .data_type = .type_polymorphic, .modifier = .{ .precision = precision } };
            }
        }
        self.pos = before;
        return null;
    }

    /// `table.column%TYPE`, or null if something else comes.
    fn parseTypeOfColumn(self: *Parser) Error!?ast.TypeName {
        const token = self.peek();
        // A schema can stand before them.
        const has_schema = self.checkAhead(.dot, 1) and self.checkAhead(.dot, 3);
        const end: u32 = if (has_schema) 5 else 3;
        const is_meant = isName(token) and self.checkAhead(.dot, 1) and
            self.checkAhead(.percent, end);
        if (!is_meant) return null;
        const table_name = if (has_schema)
            try self.expectRelation()
        else
            try self.expectFound(.relation);
        _ = try self.expect(.dot);
        const column = try self.expectIdentifier();
        _ = try self.expect(.percent);
        try self.expectWord("type");
        const catalog = self.catalog orelse return .{ .data_type = .type_text };
        const table = catalog.getTable(table_name) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const text = "relation \"{s}\" does not exist";
            return self.refuse(token, "42P01", text, .{table_name});
        };
        defer table.deinit(catalog.allocator);
        const place = table.columnIndex(column) orelse {
            const text = "column \"{s}\" of relation \"{s}\" does not exist";
            return self.refuse(token, "42703", text, .{ column, schema_mod.ownName(table_name) });
        };
        const target: cast.Target = .ofColumn(&table.columns[place]);
        return target.toAst();
    }

    /// Whether the next two words are a part of one type.
    fn beginsLongType(self: *Parser) bool {
        const pairs = [_][2][]const u8{
            .{ "double", "precision" },   .{ "character", "varying" }, .{ "char", "varying" },
            .{ "national", "character" }, .{ "national", "char" },     .{ "timestamp", "with" },
            .{ "timestamp", "without" },  .{ "time", "with" },         .{ "time", "without" },
            .{ "bit", "varying" },
        };
        const second = self.tokens[self.pos + 1];
        return for (pairs) |pair| {
            if (!std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), pair[0])) continue;
            if (std.ascii.eqlIgnoreCase(self.lexeme(second), pair[1])) break true;
        } else false;
    }

    const Returned = struct { ast.FunctionReturn, []const ast.FunctionParam };

    /// What stands behind RETURNS, and the parameters with the columns of TABLE.
    fn parseFunctionReturn(
        self: *Parser,
        parameters: []const ast.FunctionParam,
    ) Error!Returned {
        const start = self.peek();
        if (self.match(.kw_table)) return self.parseReturnedTable(start, parameters);
        const is_set = self.match(.kw_setof);
        const kind: ast.FunctionReturn.Kind = if (self.match(.kw_trigger))
            .trigger
        else if (self.matchWord("void"))
            .nothing
        else if (self.matchWord("record"))
            .record
        else if (try self.parseParameterType()) |own|
            // The rows of a composite type are like those of a table.
            if (own.data_type == .type_composite)
                .{ .row = own.modifier.composite.?.name }
            else
                .{ .value = own }
        else
            .{ .row = try self.parseRowType() orelse
                return self.noType("expected return type after RETURNS") };
        const returns: ast.FunctionReturn = .{ .is_set = is_set, .kind = kind };
        if (is_set and (kind == .trigger or kind == .nothing)) {
            const text = "a function cannot return a set of {s}";
            const name = if (kind == .trigger) "trigger" else "void";
            return self.refuse(start, not_supported, text, .{name});
        }
        const wanted = kindOfOutputs(parameters) orelse return .{ returns, parameters };
        const is_same = switch (wanted) {
            .value => |own| kind == .value and std.meta.eql(kind.value, own),
            .row => |own| kind == .row and std.mem.eql(u8, kind.row, own),
            else => kind == .record,
        };
        if (is_same) return .{ .{ .is_set = is_set, .kind = wanted }, parameters };
        const name = switch (wanted) {
            .value => |own| try plpgsql.typeNameAlone(
                self.alloc(),
                .fromAst(own.data_type, own.modifier),
            ),
            .row => |own| own,
            else => "record",
        };
        const text = "function result type must be {s} because of OUT parameters";
        return self.refuse(start, "42P13", text, .{name});
    }

    /// `TABLE (id INTEGER, name TEXT)`, which are more OUT parameters.
    fn parseReturnedTable(
        self: *Parser,
        start: Token,
        parameters: []const ast.FunctionParam,
    ) Error!Returned {
        for (parameters) |*parameter| if (parameter.mode.isOutput()) {
            const text = "OUT and INOUT arguments aren't allowed in TABLE functions";
            return self.refuse(start, "42601", text, .{});
        };
        var all: std.ArrayList(ast.FunctionParam) = .empty;
        try all.appendSlice(self.alloc(), parameters);
        _ = try self.expect(.left_paren);
        while (true) {
            const name = try self.expectIdentifier();
            const type_name = try self.parseParameterType() orelse
                return self.noType("expected data type for column");
            try all.append(self.alloc(), .{ .name = name, .type = type_name, .mode = .table });
            if (!try self.matchComma()) break;
        }
        _ = try self.expect(.right_paren);
        // SAFETY: the loop has added one.
        const kind = kindOfOutputs(all.items).?;
        return .{ .{ .is_set = true, .kind = kind }, all.items };
    }

    /// What a function with these parameters gives, if they say it.
    fn kindOfOutputs(parameters: []const ast.FunctionParam) ?ast.FunctionReturn.Kind {
        var only: ?ast.TypeName = null;
        for (parameters) |*parameter| {
            if (!parameter.mode.isOutput()) continue;
            if (only != null) return .record;
            only = parameter.type;
        }
        const own = only orelse return null;
        // As RETURNS with this type. The function can give the fields in a row, or the row as one.
        if (own.data_type == .type_composite) return .{ .row = own.modifier.composite.?.name };
        return .{ .value = own };
    }

    fn returnOfOutputs(
        self: *Parser,
        start: Token,
        parameters: []const ast.FunctionParam,
    ) Error!ast.FunctionReturn {
        if (kindOfOutputs(parameters)) |kind| return .{ .kind = kind };
        return self.refuse(start, "42P13", "function result type must be specified", .{});
    }

    /// The name of a table, whose rows a function gives.
    pub fn parseRowType(self: *Parser) Error!?[]const u8 {
        const catalog = self.catalog orelse return null;
        if (!isName(self.peek())) return null;
        const start = self.pos;
        const name = self.expectName(.type) catch |err|
            if (err == error.OutOfMemory) return err else "";
        const is_table = catalog.tableExists(name) catch |err|
            if (err == error.OutOfMemory) return error.OutOfMemory else false;
        if (is_table) return name;
        self.pos = start;
        return null;
    }

    pub const FunctionOptions = struct {
        language: ?[]const u8 = null,
        body: ?[]const u8 = null,
        volatility: ?ast.FunctionVolatility = null,
        is_strict: ?bool = null,
        search_path: ?[]const u8 = null,
        is_definer: ?bool = null,
    };

    /// One of what can stand behind RETURNS in any order. Returns whether there was one.
    pub fn parseFunctionOption(self: *Parser, options: *FunctionOptions) Error!bool {
        const start = self.peek();
        if (self.match(.kw_language)) {
            const name = if (self.check(.string_literal))
                try self.stringText(self.advance())
            else
                try self.expectIdentifier();
            try self.setOption(start, &options.language, name);
        } else if (self.match(.kw_as)) {
            const body = try self.stringText(try self.expect(.string_literal));
            try self.setOption(start, &options.body, body);
        } else if (self.match(.kw_return)) {
            const body_start = self.peek().start;
            _ = try self.parseExpr(0);
            const parts = [_][]const u8{ "SELECT ", try self.sourceSince(body_start) };
            const body = try std.mem.concat(self.alloc(), u8, &parts);
            try self.setOption(start, &options.body, body);
            if (options.language == null) options.language = "sql";
        } else if (self.matchWords(&.{ "begin", "atomic" })) {
            try self.setOption(start, &options.body, try self.parseAtomicBody());
            if (options.language == null) options.language = "sql";
        } else if (self.match(.kw_immutable)) {
            try self.setOption(start, &options.volatility, .immutable);
        } else if (self.match(.kw_stable)) {
            try self.setOption(start, &options.volatility, .stable);
        } else if (self.match(.kw_volatile)) {
            try self.setOption(start, &options.volatility, .vol);
        } else if (self.matchWord("strict") or
            self.matchWords(&.{ "returns", "null", "on", "null", "input" }))
        {
            try self.setOption(start, &options.is_strict, true);
        } else if (self.matchWords(&.{ "called", "on", "null", "input" })) {
            try self.setOption(start, &options.is_strict, false);
        } else if (self.match(.kw_set)) {
            const name = try self.expectIdentifier();
            if (!std.mem.eql(u8, name, "search_path")) {
                const text = "SET {s} of a function is not supported yet";
                return self.refuse(start, not_supported, text, .{name});
            }
            if (!self.match(.kw_to)) _ = try self.expect(.equals);
            const path = try self.parseNameValues();
            if (path) |text| try self.setOption(start, &options.search_path, text);
        } else if (self.checkWord("security") or self.checkWord("external")) {
            _ = self.matchWord("external");
            if (!self.matchWord("security")) return self.failWith("expected SECURITY");
            const is_definer = self.matchWord("definer");
            if (!is_definer and !self.matchWord("invoker"))
                return self.failWith("expected INVOKER or DEFINER");
            try self.setOption(start, &options.is_definer, is_definer);
        } else return self.parseFunctionHint();
        return true;
    }

    /// The statements between BEGIN ATOMIC and END.
    fn parseAtomicBody(self: *Parser) Error![]const u8 {
        const start = self.peek().start;
        while (!self.check(.kw_end)) {
            _ = try self.parseStatement() orelse return self.failWith("expected END");
        }
        const text = try self.sourceSince(start);
        _ = self.advance();
        return text;
    }

    /// What a function says about how it runs, and which changes nothing here.
    fn parseFunctionHint(self: *Parser) Error!bool {
        if (self.matchWord("cost") or self.matchWord("rows")) {
            _ = try self.parseExpr(0);
        } else if (self.matchWord("parallel")) {
            const is_known = self.matchWord("safe") or self.matchWord("unsafe") or
                self.matchWord("restricted");
            if (!is_known) return self.failWith("expected SAFE, UNSAFE or RESTRICTED");
        } else if (self.matchWord("leakproof") or self.matchWords(&.{ "not", "leakproof" })) {
            // Nothing asks for it.
        } else return false;
        return true;
    }

    fn parseDropFunction(self: *Parser, kind: ast.RoutineKind) Error!ast.Stmt {
        const if_exists = self.match(.kw_if);
        if (if_exists) _ = try self.expect(.kw_exists);
        var functions: std.ArrayList(ast.DropFunctionStmt.Named) = .empty;
        while (true) {
            const name = try self.expectName(.routine);
            const parameters = try self.parseParametersOf(kind);
            const own: ast.DropFunctionStmt.Named = .{ .name = name, .parameters = parameters };
            try functions.append(self.alloc(), own);
            if (!try self.matchComma()) break;
        }
        const is_cascade = self.match(.kw_cascade);
        if (!is_cascade) _ = self.match(.kw_restrict);
        return .{ .drop_function = .{
            .kind = kind,
            .functions = functions.items,
            .if_exists = if_exists,
            .is_cascade = is_cascade,
        } };
    }

    /// As `parseNamedParameters`, for one that can be an aggregate. That always has them.
    fn parseParametersOf(self: *Parser, kind: ast.RoutineKind) Error!?[]const ast.FunctionParam {
        if (kind == .aggregate) return try own_aggregate.parseSignature(self);
        return self.parseNamedParameters();
    }

    /// The parameters that say which function a statement means, or null if it has none.
    pub fn parseNamedParameters(self: *Parser) Error!?[]const ast.FunctionParam {
        if (!self.match(.left_paren)) return null;
        var list: std.ArrayList(ast.FunctionParam) = .empty;
        while (!self.check(.right_paren)) {
            try list.append(self.alloc(), try self.parseFunctionParameter());
            if (!try self.matchComma()) break;
        }
        _ = try self.expect(.right_paren);
        return list.items;
    }

    fn parseStringLiteral(self: *Parser) Error![]const u8 {
        const t = self.advance();
        if (t.type != .string_literal) {
            try self.addError(t, "expected string literal");
            return error.ParseFailed;
        }
        return self.lexeme(t);
    }

    // ── CREATE TRIGGER / DROP TRIGGER ──────────────────

    fn parseCreateTrigger(self: *Parser, is_replacing: bool) Error!ast.CreateTriggerStmt {
        if (is_replacing) {
            _ = try self.expect(.kw_or);
            _ = try self.expect(.kw_replace);
        }
        const is_constraint = self.match(.kw_constraint);
        if (is_constraint and is_replacing) {
            const text = "CREATE OR REPLACE CONSTRAINT TRIGGER is not supported";
            return self.refuse(self.peek(), not_supported, text, .{});
        }
        _ = try self.expect(.kw_trigger);
        const name = try self.expectIdentifier();
        const timing: ast.TriggerTiming = if (is_constraint) after: {
            _ = try self.expect(.kw_after);
            break :after .after;
        } else if (self.match(.kw_before))
            .before
        else if (self.match(.kw_after))
            .after
        else if (self.match(.kw_instead)) instead: {
            _ = try self.expect(.kw_of);
            break :instead .instead_of;
        } else return self.failWith("expected BEFORE, AFTER, or INSTEAD OF");

        var update_columns: std.ArrayList([]const u8) = .empty;
        const events = try self.parseTriggerEvents(&update_columns);
        _ = try self.expect(.kw_on);
        const table_name = try self.expectRelation();
        const constraint = if (is_constraint) try self.parseTriggerConstraint() else null;
        const transition: ast.TransitionNames =
            if (is_constraint) .{} else try self.parseReferencing();

        // As in PostgreSQL, STATEMENT is the default.
        var level: ast.TriggerLevel = .statement;
        if (is_constraint) {
            _ = try self.expect(.kw_for);
            _ = self.match(.kw_each);
            _ = try self.expect(.kw_row);
            level = .row;
        } else if (self.match(.kw_for)) {
            _ = self.match(.kw_each);
            if (self.match(.kw_row)) {
                level = .row;
            } else if (!self.match(.kw_statement)) {
                return self.failWith("expected ROW or STATEMENT after FOR EACH");
            }
        }

        var when_condition: ?*const ast.Expr = null;
        var when_condition_sql: ?[]const u8 = null;
        if (self.match(.kw_when)) {
            _ = try self.expect(.left_paren);
            const start = self.peek().start;
            when_condition = try self.parseExpr(0);
            when_condition_sql = try self.sourceSince(start);
            _ = try self.expect(.right_paren);
        }
        return .{
            .name = name,
            .table_name = table_name,
            .timing = timing,
            .events = events,
            .update_columns = update_columns.items,
            .transition = transition,
            .level = level,
            .constraint = constraint,
            .when_condition = when_condition,
            .when_condition_sql = when_condition_sql,
            .action = try self.parseTriggerAction(),
            .or_replace = is_replacing,
        };
    }

    /// What only `CREATE CONSTRAINT TRIGGER` has behind the table: `FROM` and when it runs.
    fn parseTriggerConstraint(self: *Parser) Error!ast.TriggerConstraint {
        const from = if (self.match(.kw_from)) try self.expectRelation() else "";
        return .{ .from = from, .flags = try self.parseConstraintFlags(.trigger, true) };
    }

    /// `REFERENCING OLD TABLE AS a NEW TABLE AS b`, in any order.
    fn parseReferencing(self: *Parser) Error!ast.TransitionNames {
        var names: ast.TransitionNames = .{};
        if (!self.matchWord("referencing")) return names;
        while (true) {
            const start = self.peek();
            const is_new = self.checkWord("new");
            if (!is_new and !self.checkWord("old")) {
                if (!names.isEmpty()) break;
                return self.failWith("expected OLD TABLE or NEW TABLE");
            }
            _ = self.advance();
            if (!self.match(.kw_table)) {
                if (!self.match(.kw_row)) return self.failWith("expected TABLE");
                const text = "ROW variable naming in the REFERENCING clause is not supported";
                try self.errors.append(self.infra_alloc, .{
                    .message = text,
                    .token = start,
                    .sqlstate = not_supported,
                    .hint = "Use OLD TABLE or NEW TABLE for naming transition tables.",
                });
                return error.ParseFailed;
            }
            _ = self.match(.kw_as);
            const name = try self.expectIdentifier();
            const own = if (is_new) &names.new else &names.old;
            if (own.len > 0) {
                const word = if (is_new) "NEW" else "OLD";
                const text = "{s} TABLE cannot be specified multiple times";
                return self.refuse(start, "42P17", text, .{word});
            }
            own.* = name;
        }
        return names;
    }

    /// `INSERT OR UPDATE OF a, b OR DELETE`
    fn parseTriggerEvents(
        self: *Parser,
        update_columns: *std.ArrayList([]const u8),
    ) Error!std.EnumSet(ast.TriggerEvent) {
        var events: std.EnumSet(ast.TriggerEvent) = .empty;
        while (true) {
            const token = self.peek();
            const event: ast.TriggerEvent = switch (token.type) {
                .kw_insert => .insert,
                .kw_update => .update,
                .kw_delete => .delete,
                .kw_truncate => .truncate,
                else => return self.failWith("expected INSERT, UPDATE, DELETE, or TRUNCATE"),
            };
            _ = self.advance();
            if (events.contains(event)) {
                const text = "duplicate trigger events specified";
                return self.refuse(token, syntax_error, text, .{});
            }
            events.insert(event);
            if (event == .update and self.match(.kw_of)) while (true) {
                try update_columns.append(self.alloc(), try self.expectIdentifier());
                if (!self.match(.comma)) break;
            };
            if (!self.match(.kw_or)) return events;
        }
    }

    fn parseTriggerAction(self: *Parser) Error!ast.TriggerAction {
        if (self.match(.kw_as)) {
            return .{ .statements = try self.stringText(try self.expect(.string_literal)) };
        }
        if (!self.matchWord("execute")) return self.failWith("expected EXECUTE FUNCTION or AS");
        if (!self.match(.kw_function) and !self.matchWord("procedure")) {
            return self.failWith("expected FUNCTION or PROCEDURE");
        }
        const name = try self.expectName(.routine);
        _ = try self.expect(.left_paren);
        var arguments: std.ArrayList([]const u8) = .empty;
        while (!self.check(.right_paren)) {
            // As in PostgreSQL, each argument is a text, also a number or a name.
            const token = self.advance();
            const text = switch (token.type) {
                .string_literal => try self.stringText(token),
                .integer_literal, .float_literal => self.lexeme(token),
                else => if (isName(token)) self.nameOf(token) else {
                    self.pos -= 1;
                    return self.failWith("expected a text in single quotes");
                },
            };
            try arguments.append(self.alloc(), text);
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_paren);
        return .{ .function = .{ .name = name, .arguments = arguments.items } };
    }

    fn parseDropTrigger(self: *Parser) Error!ast.DropTriggerStmt {
        _ = try self.expect(.kw_trigger);

        var if_exists = false;
        if (self.match(.kw_if)) {
            _ = try self.expect(.kw_exists);
            if_exists = true;
        }

        const name = try self.expectIdentifier();

        // Optional ON table_name (some SQL dialects require it, some don't)
        var table_name: ?[]const u8 = null;
        if (self.match(.kw_on)) {
            table_name = try self.expectRelation();
        }
        _ = self.matchCascade(); // Nothing depends on a trigger.

        return .{
            .name = name,
            .table_name = table_name,
            .if_exists = if_exists,
        };
    }

    // ── Transaction ────────────────────────

    fn parseBegin(self: *Parser) Error!ast.TransactionStmt {
        _ = try self.expect(.kw_begin);
        var mode: ast.TransactionMode = .deferred;
        if (self.match(.kw_deferred)) {
            mode = .deferred;
        } else if (self.match(.kw_immediate)) {
            mode = .immediate;
        } else if (self.match(.kw_exclusive)) {
            mode = .exclusive;
        }
        self.skipTransactionWord();
        const characteristics = try self.parseCharacteristics();
        return .{ .begin = .{ .mode = mode, .characteristics = characteristics } };
    }

    fn skipTransactionWord(self: *Parser) void {
        if (!self.match(.kw_transaction)) _ = self.matchWord("WORK");
    }

    /// Any number of: ISOLATION LEVEL ..., READ ONLY, READ WRITE, [NOT] DEFERRABLE. A comma can
    /// stand between two of them.
    fn parseCharacteristics(self: *Parser) Error!ast.TransactionCharacteristics {
        var result: ast.TransactionCharacteristics = .{};
        while (true) {
            if (self.match(.kw_isolation)) {
                _ = try self.expect(.kw_level);
                result.isolation_level = try self.parseIsolationLevel();
            } else if (self.match(.kw_read)) {
                result.is_read_only = self.matchWord("ONLY");
                if (!result.is_read_only.?) try self.expectWord("WRITE");
            } else if (self.match(.kw_not)) {
                try self.expectWord("DEFERRABLE");
                result.is_deferrable = false;
            } else {
                if (!self.matchWord("DEFERRABLE")) return result;
                // Nothing waits when a transaction begins. Only SHOW tells of it.
                result.is_deferrable = true;
            }
            if (self.match(.comma) and (self.check(.semicolon) or self.check(.eof))) {
                try self.addError(self.peek(), "expected ISOLATION LEVEL, READ or DEFERRABLE");
                return error.ParseFailed;
            }
        }
    }

    fn parseIsolationLevel(self: *Parser) Error!ast.IsolationLevel {
        if (self.match(.kw_serializable)) return .serializable;
        if (self.match(.kw_repeatable)) {
            _ = try self.expect(.kw_read);
            return .repeatable_read;
        }
        // READ UNCOMMITTED is READ COMMITTED, as in PostgreSQL.
        if (self.match(.kw_read) and (self.match(.kw_committed) or self.matchWord("UNCOMMITTED"))) {
            return .read_committed;
        }
        try self.addError(
            self.peek(),
            "Expected READ COMMITTED, REPEATABLE READ, or SERIALIZABLE",
        );
        return error.ParseFailed;
    }

    fn parseCommit(self: *Parser) Error!ast.TransactionStmt {
        _ = self.advance();
        self.skipTransactionWord();
        return .{ .commit = .{ .is_chained = try self.parseChain() } };
    }

    /// AND [NO] CHAIN
    pub fn parseChain(self: *Parser) Error!bool {
        if (!self.match(.kw_and)) return false;
        const is_chained = !self.matchWord("NO");
        try self.expectWord("CHAIN");
        return is_chained;
    }

    fn parseRollback(self: *Parser) Error!ast.TransactionStmt {
        _ = self.advance();
        self.skipTransactionWord();
        if (self.match(.kw_to)) {
            _ = self.match(.kw_savepoint);
            return .{ .rollback = .{ .savepoint = try self.expectIdentifier() } };
        }
        return .{ .rollback = .{ .is_chained = try self.parseChain() } };
    }

    fn parseSavepoint(self: *Parser) Error!ast.TransactionStmt {
        _ = try self.expect(.kw_savepoint);
        return .{ .savepoint = try self.expectIdentifier() };
    }

    fn parseRelease(self: *Parser) Error!ast.TransactionStmt {
        _ = try self.expect(.kw_release);
        _ = self.match(.kw_savepoint);
        return .{ .release = try self.expectIdentifier() };
    }

    // ── EXPLAIN ──────────────────────────

    fn parseExplain(self: *Parser) Error!ast.ExplainStmt {
        _ = try self.expect(.kw_explain);
        const options = try maintenance.parseExplained(self);
        const start = self.peek();
        const inner = try self.parseStatement() orelse {
            try self.addError(self.peek(), "expected statement after EXPLAIN");
            return error.ParseFailed;
        };
        switch (inner) {
            .call => return self.refuse(start, "42601", "CALL has no plan to explain", .{}),
            .prepare, .deallocate, .channel, .fetch, .close_cursor => {
                try self.addError(start, "expected a statement that has a plan");
                return error.ParseFailed;
            },
            else => {},
        }
        // The end of the statement inside is the end of this one.
        if (self.tokens[self.pos - 1].type == .semicolon) self.pos -= 1;
        const stmt_ptr = self.arena.create(ast.Stmt, inner) catch return error.OutOfMemory;
        return .{ .stmt = stmt_ptr, .options = options };
    }

    // ── Configuration statements ────────────────────

    /// SET [SESSION | LOCAL] name {= | TO} value, and the forms of it that have words of their own.
    pub fn parseSet(self: *Parser) Error!ast.Stmt {
        _ = try self.expect(.kw_set);
        if (self.match(.kw_transaction)) {
            return .{ .transaction = .{ .set = try self.parseCharacteristics() } };
        }
        if (self.matchWord("CONSTRAINTS")) {
            return .{ .transaction = .{ .set_constraints = try self.parseSetConstraints() } };
        }
        const is_local = self.match(.kw_local);
        if (try role.parseSetting(self, is_local)) |set| return .{ .set = set };
        if (!is_local and self.matchWord("SESSION") and self.matchWord("CHARACTERISTICS")) {
            _ = try self.expect(.kw_as);
            _ = try self.expect(.kw_transaction);
            return .{ .transaction = .{ .set_session = try self.parseCharacteristics() } };
        }
        if (self.matchWord("NAMES")) return .{ .set = .{
            .parameter = "client_encoding",
            .value = try self.parseSettingValue(),
            .is_local = is_local,
        } };
        if (self.checkWord("schema") and self.checkAhead(.string_literal, 1)) {
            _ = self.advance();
            const value = try self.parseNameValues();
            return .{ .set = .{
                .parameter = "search_path",
                .value = value,
                .is_local = is_local,
            } };
        }
        const is_time_zone = self.checkWord("TIME") and !self.checkAhead(.kw_to, 1) and
            !self.checkAhead(.equals, 1);
        if (is_time_zone) {
            _ = self.advance();
            try self.expectWord("ZONE");
            return .{ .set = .{
                .parameter = "TimeZone",
                .value = if (self.match(.kw_local))
                    null
                else if (self.matchWord("INTERVAL"))
                    try self.parseZoneOffset()
                else
                    try self.parseSettingValue(),
                .is_local = is_local,
            } };
        }
        const parameter = try self.parseDottedName();
        if (!self.match(.equals) and !self.match(.kw_to)) {
            try self.addError(self.peek(), "expected '=' or 'TO' after parameter name");
            return error.ParseFailed;
        }
        const start = self.pos;
        const has_names = std.ascii.eqlIgnoreCase(parameter, "search_path");
        const value = if (has_names) try self.parseNameValues() else try self.parseSettingValue();
        if (std.mem.findScalar(u8, parameter, '.') != null) {
            for (self.tokens[start..self.pos]) |token| {
                if (token.type != .comma) continue;
                const text = "SET {s} takes only one argument";
                return self.refuse(token, "22023", text, .{parameter});
            }
        }
        return .{ .set = .{ .parameter = parameter, .value = value, .is_local = is_local } };
    }

    /// The name of a zone that is given as `INTERVAL '-08:00' HOUR TO MINUTE`.
    fn parseZoneOffset(self: *Parser) Error![]const u8 {
        const token = try self.expect(.string_literal);
        const text = try self.stringText(token);
        if (self.matchWord("HOUR") and self.match(.kw_to)) try self.expectWord("MINUTE");
        const interval = (cast.cast(
            self.alloc(),
            .{ .text = text },
            .{ .column_type = .interval },
            .explicit,
        ) catch return self.refuse(token, "22007", "invalid text for an interval", .{})).interval;
        const seconds = @divTrunc(interval.micros, calendar.micros_per_second);
        const is_offset = interval.months == 0 and interval.days == 0 and
            @abs(seconds) <= time_zone.offset_s_max;
        if (!is_offset) return self.refuse(token, "22023", "this is no time zone", .{});
        return time_zone.nameOfOffset(self.alloc(), @intCast(seconds));
    }

    fn parseSetConstraints(self: *Parser) Error!ast.SetConstraints {
        var names: std.ArrayList([]const u8) = .empty;
        const is_all = self.match(.kw_all);
        while (!is_all) {
            _ = try self.takeSchema();
            try names.append(self.alloc(), try self.expectIdentifier());
            if (!self.match(.comma)) break;
        }
        const is_deferred = self.matchWord("deferred");
        if (!is_deferred and !self.matchWord("immediate")) {
            try self.addError(self.peek(), "expected DEFERRED or IMMEDIATE");
            return error.ParseFailed;
        }
        return .{ .names = if (is_all) null else names.items, .is_deferred = is_deferred };
    }

    /// The value of a setting that has a list of names, with the quotes that they need. Null for
    /// DEFAULT.
    fn parseNameValues(self: *Parser) Error!?[]const u8 {
        if (self.match(.kw_default)) return null;
        var text: std.Io.Writer.Allocating = .init(self.alloc());
        while (true) {
            const name = if (self.check(.string_literal))
                try self.stringText(self.advance())
            else
                try self.expectIdentifier();
            tokenizer.writeName(&text.writer, name) catch return error.OutOfMemory;
            if (!self.match(.comma)) return text.written();
            text.writer.writeAll(", ") catch return error.OutOfMemory;
        }
    }

    /// One value or a list of them, as one text. Null for DEFAULT.
    fn parseSettingValue(self: *Parser) Error!?[]const u8 {
        if (self.match(.kw_default)) return null;
        var values: std.ArrayList(u8) = .empty;
        while (true) {
            const sign = self.peek();
            const has_sign = self.match(.minus) or self.match(.plus);
            if (has_sign and sign.type == .minus) try values.append(self.alloc(), '-');
            const t = self.peek();
            const is_number = t.type == .integer_literal or t.type == .float_literal;
            if (has_sign and !is_number) {
                try self.addError(t, "expected a number");
                return error.ParseFailed;
            }
            const text = switch (t.type) {
                .string_literal => try self.stringText(t),
                .integer_literal, .float_literal => self.lexeme(t),
                .quoted_identifier => self.nameOf(t),
                else => if (isName(t) and t.type != .kw_null) t.lexeme(self.written) else {
                    try self.addError(t, "expected value after '=' or 'TO'");
                    return error.ParseFailed;
                },
            };
            _ = self.advance();
            try values.appendSlice(self.alloc(), text);
            if (!self.match(.comma)) return values.items;
            try values.appendSlice(self.alloc(), ", ");
        }
    }

    /// The name of a setting after SHOW or RESET. Some have two or three words.
    pub fn parseSettingName(self: *Parser, comptime message: []const u8) Error![]const u8 {
        const t = self.peek();
        if (self.match(.kw_transaction)) {
            _ = try self.expect(.kw_isolation);
            _ = try self.expect(.kw_level);
            return "transaction_isolation";
        }
        if (self.matchWord("TIME")) {
            try self.expectWord("ZONE");
            return "TimeZone";
        }
        if (self.matchWords(&.{ "session", "authorization" })) return "session_authorization";
        const is_word = t.type == .identifier or t.type == .quoted_identifier or
            t.type.isKeyword();
        if (is_word) return self.parseDottedName();
        try self.addError(t, message);
        return error.ParseFailed;
    }

    /// A setting of an application has a dot in its name, as in `app.user_id`.
    fn parseDottedName(self: *Parser) Error![]const u8 {
        var name = try self.expectIdentifier();
        while (self.match(.dot)) {
            const part = try self.expectIdentifier();
            name = try std.mem.join(self.alloc(), ".", &.{ name, part });
        }
        return name;
    }

    fn parseShow(self: *Parser) Error!ast.ShowStmt {
        _ = self.advance(); // consume SHOW keyword

        // Check for SHOW ALL
        if (self.match(.kw_all)) {
            return .{ .parameter = null };
        }

        return .{ .parameter = try self.parseSettingName(
            "expected parameter name or 'ALL' after SHOW",
        ) };
    }

    pub fn parseReset(self: *Parser) Error!ast.ResetStmt {
        _ = self.advance(); // consume RESET keyword

        // Check for RESET ALL
        if (self.match(.kw_all)) {
            return .{ .parameter = null };
        }

        return .{ .parameter = try self.parseSettingName(
            "expected parameter name or 'ALL' after RESET",
        ) };
    }

    fn parseCreateCopy(self: *Parser) Error!ast.CopyStmt {
        _ = try self.expect(.kw_copy);
        var reader: CopyReader = .{ .parser = self };
        if (self.wordsAhead(&.{"binary"}, 0) and self.tokens[self.pos + 1].type != .kw_from) {
            _ = self.advance();
            reader.options.format = .binary;
            reader.given.insert(.format);
        }
        const source: ast.CopySource = if (self.match(.left_paren)) blk: {
            const start = self.peek().start;
            const select = try self.arena.create(ast.SelectStmt, try self.parseSelect());
            const sql = try self.sourceSince(start);
            _ = try self.expect(.right_paren);
            break :blk .{ .query = .{ .select = select, .sql = sql, .start = start } };
        } else .{ .table = .{
            .name = try self.expectRelation(),
            .columns = if (self.check(.left_paren)) try self.parseNameList() else &.{},
        } };

        const token = self.peek();
        const direction: ast.CopyDirection = if (self.match(.kw_from))
            .from
        else if (self.match(.kw_to))
            .to
        else {
            try self.addError(token, "expected FROM or TO after what COPY copies");
            return error.ParseFailed;
        };
        if (direction == .from and source == .query) {
            try self.addError(token, "expected TO after a query in COPY");
            return error.ParseFailed;
        }
        const path = try self.parseCopyPlace();
        // PostgreSQL has its own format as the default for files too, and this database CSV.
        if (path == null and !reader.given.contains(.format)) reader.options.format = .text;
        try reader.read(direction);
        const where_sql = if (direction == .from and self.match(.kw_where)) where: {
            const start = self.peek().start;
            _ = try self.parseExpr(0);
            break :where try self.sourceSince(start);
        } else null;
        return .{
            .source = source,
            .direction = direction,
            .path = path,
            .options = reader.options,
            .where_sql = where_sql,
        };
    }

    /// The path of the file, or null if the client has the data.
    fn parseCopyPlace(self: *Parser) Error!?[]const u8 {
        if (self.matchWord("stdin") or self.matchWord("stdout")) return null;
        if (self.checkWord("program")) {
            const text = "COPY with a PROGRAM is not supported";
            return self.refuse(self.peek(), not_supported, text, .{});
        }
        return try self.stringText(try self.expect(.string_literal));
    }

    /// The options of COPY: a list in parentheses, or the older form without them.
    const CopyReader = struct {
        parser: *Parser,
        options: ast.CopyOptions = .{},
        given: std.EnumSet(Option) = .empty,

        const Option = enum {
            format,
            freeze,
            delimiter,
            null,
            header,
            quote,
            escape,
            force_quote,
            force_not_null,
            force_null,
            encoding,
        };

        fn read(self: *CopyReader, direction: ast.CopyDirection) Error!void {
            const parser = self.parser;
            const start = parser.peek();
            const has_with = parser.match(.kw_with);
            if (parser.match(.left_paren)) {
                while (true) {
                    try self.readOption();
                    if (!parser.match(.comma)) break;
                }
                _ = try parser.expect(.right_paren);
            } else {
                const first = parser.pos;
                while (try self.readOldOption()) {}
                if (has_with and parser.pos == first) _ = try parser.expect(.left_paren);
            }
            const is_text = self.options.format == .text;
            if (is_text and !self.given.contains(.delimiter)) self.options.delimiter = '\t';
            if (is_text and !self.given.contains(.null)) self.options.null_text = "\\N";
            if (!self.given.contains(.escape)) self.options.escape = self.options.quote;
            try self.check(start, direction);
        }

        /// `name value` in a list.
        fn readOption(self: *CopyReader) Error!void {
            const parser = self.parser;
            const token = parser.advance();
            var buffer: [32]u8 = undefined;
            const text = parser.lexeme(token);
            const name = if (text.len <= buffer.len) std.ascii.lowerString(&buffer, text) else text;
            const option = std.meta.stringToEnum(Option, name) orelse
                return parser.refuse(token, "42601", "option \"{s}\" not recognized", .{text});
            try self.give(token, option);
            switch (option) {
                .format => try self.readFormat(),
                .freeze => _ = try self.readFlag(token),
                .delimiter => self.options.delimiter = try self.readByte("delimiter"),
                .null => self.options.null_text = try self.readText(),
                .header => self.options.header = try self.readHeader(token),
                .quote => self.options.quote = try self.readByte("quote"),
                .escape => self.options.escape = try self.readByte("escape"),
                .force_quote => self.options.force_quote = try self.readColumns(),
                .force_not_null => self.options.force_not_null = try self.readColumns(),
                .force_null => self.options.force_null = try self.readColumns(),
                .encoding => try self.readEncoding(),
            }
        }

        /// As in `COPY t FROM STDIN WITH CSV HEADER DELIMITER AS ';'`. False at the end.
        fn readOldOption(self: *CopyReader) Error!bool {
            const parser = self.parser;
            const token = parser.peek();
            const old_names = .{ .{ "csv", CopyFormat.csv }, .{ "binary", CopyFormat.binary } };
            inline for (old_names) |pair| if (parser.matchWord(pair[0])) {
                try self.give(token, .format);
                self.options.format = pair[1];
                return true;
            };
            const kinds = [_]struct { []const []const u8, Option }{
                .{ &.{"freeze"}, .freeze },
                .{ &.{"delimiter"}, .delimiter },
                .{ &.{ "using", "delimiters" }, .delimiter },
                .{ &.{"delimiters"}, .delimiter },
                .{ &.{"null"}, .null },
                .{ &.{"header"}, .header },
                .{ &.{"quote"}, .quote },
                .{ &.{"escape"}, .escape },
                .{ &.{ "force", "quote" }, .force_quote },
                .{ &.{ "force", "not", "null" }, .force_not_null },
                .{ &.{ "force", "null" }, .force_null },
                .{ &.{"encoding"}, .encoding },
            };
            const option = for (kinds) |kind| {
                if (parser.matchWords(kind[0])) break kind[1];
            } else return false;
            try self.give(token, option);
            _ = parser.match(.kw_as);
            switch (option) {
                .format => unreachable, // SAFETY: `kinds` does not have it.
                .freeze => {},
                .delimiter => self.options.delimiter = try self.readByte("delimiter"),
                .null => self.options.null_text = try self.readText(),
                .header => self.options.header = .skip,
                .quote => self.options.quote = try self.readByte("quote"),
                .escape => self.options.escape = try self.readByte("escape"),
                .force_quote => self.options.force_quote = try self.readOldColumns(),
                .force_not_null => self.options.force_not_null = try self.readOldColumns(),
                .force_null => self.options.force_null = try self.readOldColumns(),
                .encoding => try self.readEncoding(),
            }
            return true;
        }

        fn give(self: *CopyReader, token: Token, option: Option) Error!void {
            if (self.given.contains(option)) {
                return self.parser.refuse(token, "42601", "conflicting or redundant options", .{});
            }
            self.given.insert(option);
        }

        fn readText(self: *CopyReader) Error![]const u8 {
            return self.parser.stringText(try self.parser.expect(.string_literal));
        }

        /// A character of one byte.
        fn readByte(self: *CopyReader, comptime name: []const u8) Error!u8 {
            const token = self.parser.peek();
            const text = try self.readText();
            if (text.len == 1) return text[0];
            const why = "COPY " ++ name ++ " must be a single one-byte character";
            return self.parser.refuse(token, not_supported, why, .{});
        }

        fn readFormat(self: *CopyReader) Error!void {
            const parser = self.parser;
            const token = parser.peek();
            const is_string = token.type == .string_literal;
            const text = if (is_string) try self.readText() else parser.lexeme(parser.advance());
            self.options.format = for (std.enums.values(CopyFormat)) |format| {
                if (std.ascii.eqlIgnoreCase(@tagName(format), text)) break format;
            } else {
                const why = "COPY format \"{s}\" not recognized";
                return parser.refuse(token, "22023", why, .{text});
            };
        }

        fn readEncoding(self: *CopyReader) Error!void {
            const token = self.parser.peek();
            const text = try self.readText();
            for ([_][]const u8{ "UTF8", "UTF-8", "SQL_ASCII" }) |known| {
                if (std.ascii.eqlIgnoreCase(text, known)) return;
            }
            const why = "encoding \"{s}\" is not supported, texts are UTF8";
            return self.parser.refuse(token, not_supported, why, .{text});
        }

        /// The value of an option that is on or off. Without one, it is on.
        fn readFlag(self: *CopyReader, option: Token) Error!bool {
            const parser = self.parser;
            const token = parser.peek();
            if (token.type == .comma or token.type == .right_paren) return true;
            _ = parser.advance();
            const text = std.mem.trim(u8, parser.lexeme(token), "'");
            for ([_][]const u8{ "true", "on", "1" }) |yes| {
                if (std.ascii.eqlIgnoreCase(text, yes)) return true;
            }
            for ([_][]const u8{ "false", "off", "0" }) |no| {
                if (std.ascii.eqlIgnoreCase(text, no)) return false;
            }
            const name = parser.lexeme(option);
            const is_header = std.ascii.eqlIgnoreCase(name, "header");
            const other = if (is_header) " or \"match\"" else "";
            const why = "{s} requires a Boolean value{s}";
            return parser.refuse(token, "42601", why, .{ name, other });
        }

        fn readHeader(self: *CopyReader, option: Token) Error!ast.CopyOptions.Header {
            if (self.parser.matchWord("match")) return .match;
            return if (try self.readFlag(option)) .skip else .none;
        }

        /// `*` or names in parentheses.
        fn readColumns(self: *CopyReader) Error!ast.CopyOptions.Columns {
            if (self.parser.match(.star)) return .{ .has_all = true };
            return .{ .names = try self.parser.parseNameList() };
        }

        fn readOldColumns(self: *CopyReader) Error!ast.CopyOptions.Columns {
            const parser = self.parser;
            if (parser.match(.star)) return .{ .has_all = true };
            var names: std.ArrayList([]const u8) = .empty;
            while (true) {
                try names.append(parser.alloc(), try parser.expectIdentifier());
                if (!parser.match(.comma)) return .{ .names = names.items };
            }
        }

        /// Refuses options that do not fit together.
        fn check(self: *CopyReader, token: Token, direction: ast.CopyDirection) Error!void {
            const options = &self.options;
            const given = &self.given;
            const is_csv = options.format == .csv;
            const is_binary = options.format == .binary;
            const is_from = direction == .from;
            const has = std.mem.findScalar;
            const null_text = options.null_text;
            // They have a meaning behind a backslash.
            const kept = "\\.abcdefghijklmnopqrstuvwxyz0123456789";
            const rules = [_]struct { bool, *const [5:0]u8, []const u8 }{
                .{
                    is_binary and given.contains(.delimiter),
                    "42601",
                    "cannot specify DELIMITER in BINARY mode",
                },
                .{
                    is_binary and given.contains(.null),
                    "42601",
                    "cannot specify NULL in BINARY mode",
                },
                .{
                    is_binary and options.header != .none,
                    not_supported,
                    "cannot specify HEADER in BINARY mode",
                },
                .{
                    !is_csv and given.contains(.quote),
                    not_supported,
                    "COPY QUOTE requires CSV mode",
                },
                .{
                    !is_csv and given.contains(.escape),
                    not_supported,
                    "COPY ESCAPE requires CSV mode",
                },
                .{
                    given.contains(.force_quote) and (!is_csv or is_from),
                    not_supported,
                    "COPY FORCE_QUOTE is only there for COPY TO in CSV mode",
                },
                .{
                    given.contains(.force_not_null) and (!is_csv or !is_from),
                    not_supported,
                    "COPY FORCE_NOT_NULL is only there for COPY FROM in CSV mode",
                },
                .{
                    given.contains(.force_null) and (!is_csv or !is_from),
                    not_supported,
                    "COPY FORCE_NULL is only there for COPY FROM in CSV mode",
                },
                .{
                    options.header == .match and !is_from,
                    "22023",
                    "cannot use \"match\" with HEADER in COPY TO",
                },
                .{
                    options.delimiter == '\n' or options.delimiter == '\r',
                    "22023",
                    "COPY delimiter cannot be newline or carriage return",
                },
                .{
                    options.format == .text and has(u8, kept, options.delimiter) != null,
                    "22023",
                    "COPY delimiter cannot be a small letter, a digit, a dot or a backslash",
                },
                .{
                    std.mem.findAny(u8, null_text, "\r\n") != null,
                    "22023",
                    "COPY null representation cannot use newline or carriage return",
                },
                .{
                    !is_binary and has(u8, null_text, options.delimiter) != null,
                    "22023",
                    "COPY delimiter character must not appear in the NULL specification",
                },
                .{
                    is_csv and has(u8, null_text, options.quote) != null,
                    "22023",
                    "CSV quote character must not appear in the NULL specification",
                },
                .{
                    is_csv and options.quote == options.delimiter,
                    "22023",
                    "COPY delimiter and quote must be different",
                },
            };
            for (rules) |rule| {
                if (rule[0]) return self.parser.refuse(token, rule[1], "{s}", .{rule[2]});
            }
        }
    };

    /// Names in parentheses.
    fn parseNameList(self: *Parser) Error![]const []const u8 {
        const arena = self.alloc();
        _ = try self.expect(.left_paren);
        var names: std.ArrayList([]const u8) = .empty;
        while (true) {
            try names.append(arena, try self.expectIdentifier());
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_paren);
        return names.items;
    }

    // ── Expression parser (Pratt / precedence climbing) ──────────

    /// Whether a field of the value can be named without parentheses around it: `(home).at.lat`,
    /// `homes[1].city` and `$1.city`.
    fn canHaveField(value: *const ast.Expr) bool {
        return switch (value.*) {
            .field, .array_subscript, .bind_parameter => true,
            .column_ref => |name| name.is_field,
            else => false,
        };
    }

    /// A value with what binds closer than any operator: `value[index]` and `value::type`.
    fn parsePostfix(self: *Parser) Error!*const ast.Expr {
        var value = if (self.typedTextAhead())
            try self.parseTypedText()
        else
            try self.parsePrimary();
        while (true) {
            if (self.check(.left_bracket)) {
                value = try self.arena.create(ast.Expr, .{ .array_subscript = .{
                    .array = value,
                    .places = try self.parseArrayPlaces(),
                } });
                try self.addLevels(1);
            } else if (self.check(.dot) and canHaveField(value)) {
                value = try self.parseField(value);
                try self.addLevels(1);
            } else if (self.match(.type_cast)) {
                const target = try self.parseTypeName() orelse
                    return self.noType("expected a type after ::");
                value = try self.castTo(value, target);
                try self.addLevels(1);
            } else if (self.matchWord("collate")) {
                try self.parseCollation();
            } else return value;
        }
    }

    /// All that comes of `[1]`, `[1][2]` or `[2:3]`.
    fn parseArrayPlaces(self: *Parser) Error![]const ast.ArrayPlace {
        var places: std.ArrayList(ast.ArrayPlace) = .empty;
        while (self.match(.left_bracket)) {
            const first = if (self.checkColon()) null else try self.parseExpr(0);
            const is_slice = self.matchColon();
            const last = if (!is_slice)
                first
            else if (self.check(.right_bracket)) null else try self.parseExpr(0);
            _ = try self.expect(.right_bracket);
            try places.append(self.alloc(), .{
                .first = if (is_slice) first else null,
                .last = last,
                .is_slice = is_slice,
            });
        }
        return places.items;
    }

    /// The `:` of a slice is no token of SQL otherwise.
    pub fn checkColon(self: *const Parser) bool {
        const token = self.peek();
        return token.type == .invalid and std.mem.eql(u8, self.lexeme(token), ":");
    }

    pub fn matchColon(self: *Parser) bool {
        if (!self.checkColon()) return false;
        _ = self.advance();
        return true;
    }

    /// The name after COLLATE. All texts have the order of their bytes, and no other.
    fn parseCollation(self: *Parser) Error!void {
        _ = try self.takeSchema();
        const token = self.peek();
        if (self.match(.kw_default)) return;
        const name = try self.expectIdentifier();
        for ([_][]const u8{ "C", "POSIX", "ucs_basic", "default" }) |known| {
            if (std.mem.eql(u8, name, known)) return;
        }
        const text = "collation \"{s}\" is not supported, texts have the order of \"C\"";
        return self.refuse(token, not_supported, text, .{name});
    }

    /// An expression with the operators that bind as `min_prec` does or tighter.
    pub fn parseExpr(self: *Parser, min_prec: u8) Error!*const ast.Expr {
        try self.enter();
        defer self.depth -= 1;
        const height_before = self.height;
        self.height = 0;
        const expr = try self.parseOperators(min_prec);
        self.height = @max(height_before, self.height + 1);
        return expr;
    }

    fn parseOperators(self: *Parser, min_prec: u8) Error!*const ast.Expr {
        var left = try self.parsePostfix();

        while (true) : (try self.addLevels(1)) {
            const prec = self.currentPrecedence();
            if (prec < min_prec) break;

            if (self.check(.kw_is)) {
                left = try self.parseIsExpr(left);
                continue;
            }
            if (self.peekNullTest()) |negated| {
                _ = self.advance();
                const is_null: ast.Expr = .{ .is_null = .{ .expr = left, .negated = negated } };
                left = try self.arena.create(ast.Expr, is_null);
                continue;
            }
            if (self.check(.kw_not) and self.peekNot()) {
                left = try self.parseNotInfix(left);
                continue;
            }
            if (self.check(.kw_between)) {
                left = try self.parseBetweenExpr(left, false);
                continue;
            }
            if (self.check(.kw_in)) {
                left = try self.parseInExpr(left, false);
                continue;
            }
            const is_similar = self.check(.kw_similar) and self.checkAhead(.kw_to, 1);
            if (self.check(.kw_like) or self.check(.kw_ilike) or is_similar) {
                left = try self.parseLikeExpr(left, false);
                continue;
            }
            if (self.check(.like_operator)) {
                left = try self.parseLikeOperator(left);
                continue;
            }
            if (isRegexOperator(self.peek().type)) {
                left = try self.parseRegexExpr(left);
                continue;
            }
            if (self.peekOverlaps()) {
                left = try self.parseOverlaps(left);
                continue;
            }

            const function: ?[]const u8 = switch (self.peek().type) {
                .power => "power",
                .overlaps => "arrayoverlap",
                .followed_by => "tsquery_phrase",
                .trigram_operator => trigram_function.functionOf(self.lexeme(self.peek())),
                .vector_operator => vector_function.functionOf(self.lexeme(self.peek())),
                .network_operator => network_function.nameOf(self.lexeme(self.peek())),
                .range_operator => range_function.functionOf(self.lexeme(self.peek())),
                .path_exists => json_path_function.exists_operator,
                .fields_from => try extension.nameInParser(self, "populate_record"),
                .begins_with => "starts_with",
                else => null,
            };
            if (function) |name| {
                _ = self.advance();
                const args = [_]*const ast.Expr{ left, try self.parseExpr(prec + 1) };
                left = try self.arena.create(ast.Expr, .{ .function_call = .{
                    .name = name,
                    .args = try self.arena.dupeSlice(*const ast.Expr, &args),
                    .is_operator = true,
                } });
                continue;
            }

            if (self.matchWords(&at_time_zone)) {
                const args = [_]*const ast.Expr{ try self.parseExpr(prec + 1), left };
                left = try self.arena.create(ast.Expr, .{ .function_call = .{
                    .name = "timezone",
                    .args = try self.arena.dupeSlice(*const ast.Expr, &args),
                } });
                continue;
            }

            const op = self.currentBinaryOp() orelse break;
            _ = self.advance();

            if (op == .@"and" or op == .@"or") {
                left = try self.parseTerms(left, op, prec);
                continue;
            }
            if (self.matchQuantifier()) |quantifier| {
                left = try self.parseQuantified(left, op, quantifier);
                continue;
            }

            const right = try self.parseExpr(prec + 1);
            left = self.arena.create(ast.Expr, .{ .binary_op = .{
                .op = op,
                .left = left,
                .right = right,
            } }) catch return error.OutOfMemory;
        }

        return left;
    }

    /// The rest of `a AND b AND c` or `a OR b OR c`. Programs write lists of thousands of terms in
    /// this way, so many of them become a low tree, and not one with a level for each term. That
    /// tree has the same answer, and looks at the terms in the same order.
    fn parseTerms(
        self: *Parser,
        first: *const ast.Expr,
        op: ast.BinaryOp,
        prec: u8,
    ) Error!*const ast.Expr {
        var terms: std.ArrayList(*const ast.Expr) = .empty;
        try terms.append(self.alloc(), first);
        while (true) {
            try terms.append(self.alloc(), try self.parseExpr(prec + 1));
            if (self.currentBinaryOp() != op) break;
            _ = self.advance();
        }
        const count: u32 = @intCast(terms.items.len);
        try self.addLevels(@min(count, few_terms + std.math.log2_int(u32, count)));
        return self.joinTerms(terms.items, op);
    }

    const few_terms = 8;

    fn joinTerms(
        self: *Parser,
        terms: []const *const ast.Expr,
        op: ast.BinaryOp,
    ) Error!*const ast.Expr {
        if (terms.len == 1) return terms[0];
        const middle = if (terms.len <= few_terms) terms.len - 1 else terms.len / 2;
        return self.arena.create(ast.Expr, .{ .binary_op = .{
            .op = op,
            .left = try self.joinTerms(terms[0..middle], op),
            .right = try self.joinTerms(terms[middle..], op),
        } });
    }

    /// The rest of `value op ANY (array or query)` and `value op ALL (array or query)`.
    fn parseQuantified(
        self: *Parser,
        value: *const ast.Expr,
        op: ast.BinaryOp,
        quantifier: pattern_list.Quantifier,
    ) Error!*const ast.Expr {
        const is_any = quantifier == .any;
        const operand = try self.parseList();
        if (!op.isCondition()) {
            const text = "op ANY/ALL (array) requires operator to yield boolean";
            return self.refuse(self.peek(), "42809", text, .{});
        }
        if (operand.* != .subquery) return self.quantified(is_any, value, op, operand);
        // `= ANY` is IN, and `<> ALL` is NOT IN.
        if (op == @as(ast.BinaryOp, if (is_any) .equal else .not_equal)) {
            return self.arena.create(ast.Expr, .{ .in_list = .{
                .expr = value,
                .list = try self.arena.dupeSlice(*const ast.Expr, &.{operand}),
                .negated = !is_any,
            } });
        }
        const array = try self.arena.create(ast.Expr, .{ .array_subquery = operand.subquery });
        return self.quantified(is_any, value, op, array);
    }

    /// The word ANY, SOME or ALL behind an operator, or null. SOME is ANY.
    fn matchQuantifier(self: *Parser) ?pattern_list.Quantifier {
        if (!self.checkAhead(.left_paren, 1)) return null;
        if (self.match(.kw_any) or self.matchWord("some")) return .any;
        return if (self.match(.kw_all)) .all else null;
    }

    /// The parentheses behind ANY.
    fn parseList(self: *Parser) Error!*const ast.Expr {
        var operand = try self.parsePrimary();
        while (operand.* == .paren) operand = operand.paren;
        return operand;
    }

    /// The rest of `text LIKE ANY (patterns)`, or null if there is only one pattern.
    fn parsePatterns(
        self: *Parser,
        text: *const ast.Expr,
        sign: pattern_list.Sign,
    ) Error!?*const ast.Expr {
        const quantifier = self.matchQuantifier() orelse return null;
        const list = try self.parseList();
        const patterns = if (list.* != .subquery)
            list
        else
            try self.arena.create(ast.Expr, .{ .array_subquery = list.subquery });
        return try self.arena.create(ast.Expr, .{ .function_call = .{
            .name = pattern_list.nameOf(sign, quantifier),
            .args = try self.arena.dupeSlice(*const ast.Expr, &.{ text, patterns }),
            .is_operator = true,
        } });
    }

    fn quantified(
        self: *Parser,
        is_any: bool,
        value: *const ast.Expr,
        op: ast.BinaryOp,
        array: *const ast.Expr,
    ) Error!*const ast.Expr {
        if (is_any) {
            return self.arena.create(ast.Expr, .{
                .any = .{ .expr = value, .op = op, .array = array },
            });
        }
        return self.arena.create(ast.Expr, .{
            .all = .{ .expr = value, .op = op, .array = array },
        });
    }

    /// The digits of a number without the `_` that can stand between them.
    fn withoutGaps(self: *Parser, number: []const u8) Error![]const u8 {
        if (std.mem.findScalar(u8, number, '_') == null) return number;
        return std.mem.replaceOwned(u8, self.alloc(), number, "_", "");
    }

    /// A number is an INTEGER or a NUMERIC. If it is too large for these, the statement fails when
    /// it reads the literal.
    fn numberLiteral(self: *Parser, written: []const u8) Error!ast.Expr {
        if (cast.parseWhole(i64, written)) |integer| {
            return .{ .integer_literal = integer };
        } else |_| {}
        const text = if (cast.parseWhole(i128, written)) |integer|
            try std.fmt.allocPrint(self.alloc(), "{d}", .{integer})
        else |_|
            try self.withoutGaps(written);
        return .{ .numeric_literal = text };
    }

    /// A text that is the whole argument of `nextval` and the like is a name, which means the same
    /// sequence with every path.
    fn placeSequence(self: *Parser) Error!void {
        const token = self.peek();
        const is_whole = token.type == .string_literal and
            (self.checkAhead(.comma, 1) or self.checkAhead(.right_paren, 1) or
                self.checkAhead(.type_cast, 1));
        if (!is_whole) return;
        const has_other_path = if (self.catalog) |catalog| !catalog.path.isPlain() else false;
        if (self.path.isPlain() and !has_other_path) return;
        const text = try self.stringText(token);
        const name = try sequence_text.parseName(self.alloc(), text) orelse return;
        const is_temporary = if (name.schema) |given|
            std.mem.eql(u8, given, temporary.alias)
        else
            false;
        if (name.schema != null and !is_temporary) return;
        const full = if (is_temporary)
            try self.join(try temporary.madeSchema(self) orelse return, name.own)
        else
            try schema_mod.findPlace(self, name.own) orelse return;
        const placed = try std.fmt.allocPrint(self.alloc(), "{f}", .{schema_mod.split(full)});
        self.placed_text = .{ .start = token.start, .text = placed };
        // A definition of the catalog finds this one without the schema.
        if (full.len == name.own.len) return;
        const literal = try std.mem.replaceOwned(u8, self.alloc(), placed, "'", "''");
        const written = try std.fmt.allocPrint(self.alloc(), "'{s}'", .{literal});
        try self.found_names.put(self.infra_alloc, token.start, written);
    }

    fn placedText(self: *Parser, token: Token) Error![]const u8 {
        if (self.placed_text) |placed| if (placed.start == token.start) return placed.text;
        return self.stringText(token);
    }

    fn parsePrimary(self: *Parser) Error!*const ast.Expr {
        const t = self.peek();

        switch (t.type) {
            .integer_literal, .float_literal => {
                _ = self.advance();
                const literal = try self.numberLiteral(self.lexeme(t));
                return self.arena.create(ast.Expr, literal) catch return error.OutOfMemory;
            },
            .string_literal => {
                _ = self.advance();
                return self.arena.create(
                    ast.Expr,
                    .{ .string_literal = try self.placedText(t) },
                ) catch return error.OutOfMemory;
            },
            .blob_literal => {
                _ = self.advance();
                const text = self.lexeme(t); // X'digits'
                const bytes = cast.parseHex(self.alloc(), text[2 .. text.len - 1]) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    try self.addError(t, "expected two hexadecimal digits for each byte");
                    return error.ParseFailed;
                };
                const literal: ast.Expr = .{ .blob_literal = bytes };
                return self.arena.create(ast.Expr, literal) catch return error.OutOfMemory;
            },
            .kw_true => {
                _ = self.advance();
                return self.arena.create(
                    ast.Expr,
                    .{ .boolean_literal = true },
                ) catch return error.OutOfMemory;
            },
            .kw_false => {
                _ = self.advance();
                return self.arena.create(
                    ast.Expr,
                    .{ .boolean_literal = false },
                ) catch return error.OutOfMemory;
            },
            .kw_null => {
                _ = self.advance();
                return self.arena.create(ast.Expr, .null_literal) catch return error.OutOfMemory;
            },
            .placeholder => {
                // Bind parameter placeholder: ?
                if (self.uses_numbered_params) {
                    try self.addError(self.peek(), "cannot mix ? and $N parameter styles");
                    return error.ParseFailed;
                }
                _ = self.advance();
                const idx = self.bind_param_index;
                self.bind_param_index += 1;
                return self.arena.create(
                    ast.Expr,
                    .{ .bind_parameter = idx },
                ) catch return error.OutOfMemory;
            },
            .numbered_placeholder => {
                // PostgreSQL-style numbered parameter: $1, $2, etc.
                if (self.bind_param_index > 0) {
                    try self.addError(self.peek(), "cannot mix ? and $N parameter styles");
                    return error.ParseFailed;
                }
                const token = self.peek();
                const lex_str = token.lexeme(self.source);
                std.debug.assert(lex_str.len >= 2 and lex_str[0] == '$');
                const n = std.fmt.parseInt(u32, lex_str[1..], 10) catch {
                    try self.addError(token, "invalid parameter number");
                    return error.ParseFailed;
                };
                if (n == 0) {
                    try self.addError(token, "parameter numbering starts at $1");
                    return error.ParseFailed;
                }
                self.uses_numbered_params = true;
                const idx = n - 1; // 0-based internally
                _ = self.advance();
                return self.arena.create(
                    ast.Expr,
                    .{ .bind_parameter = idx },
                ) catch return error.OutOfMemory;
            },
            .minus => {
                _ = self.advance();
                const operand = try self.parseExpr(precedence.sign);
                return self.arena.create(ast.Expr, .{ .unary_op = .{
                    .op = .negate,
                    .operand = operand,
                } }) catch return error.OutOfMemory;
            },
            .plus => {
                // Unary plus — just skip it
                _ = self.advance();
                return self.parseExpr(precedence.sign);
            },
            .kw_not => {
                _ = self.advance();
                const operand = try self.parseExpr(precedence.not);
                if (operand.* == .exists) {
                    return self.arena.create(ast.Expr, .{ .exists = .{
                        .subquery = operand.exists.subquery,
                        .negated = !operand.exists.negated,
                    } }) catch return error.OutOfMemory;
                }
                return self.arena.create(ast.Expr, .{ .unary_op = .{
                    .op = .not,
                    .operand = operand,
                } }) catch return error.OutOfMemory;
            },
            .bitwise_not => {
                _ = self.advance();
                const operand = try self.parseExpr(precedence.other + 1);
                return self.arena.create(ast.Expr, .{ .unary_op = .{
                    .op = .bitwise_not,
                    .operand = operand,
                } }) catch return error.OutOfMemory;
            },
            .query_not, .square_root, .cube_root, .absolute => {
                const operator = self.advance().type;
                const args = [_]*const ast.Expr{try self.parseExpr(precedence.other + 1)};
                return self.arena.create(ast.Expr, .{ .function_call = .{
                    .name = switch (operator) {
                        .query_not => "tsquery_not",
                        .square_root => "sqrt",
                        .cube_root => "cbrt",
                        else => "abs",
                    },
                    .args = try self.arena.dupeSlice(*const ast.Expr, &args),
                    .is_operator = true,
                } }) catch return error.OutOfMemory;
            },
            .kw_exists => {
                if (!self.checkAhead(.left_paren, 1)) return self.parseColumnRef();
                _ = self.advance(); // consume EXISTS
                _ = try self.expect(.left_paren);
                self.takes_no_columns = self.check(.kw_select);
                const sel = try self.parseSelect();
                _ = try self.expect(.right_paren);
                const sel_ptr = self.arena.create(
                    ast.SelectStmt,
                    sel,
                ) catch return error.OutOfMemory;
                return self.arena.create(ast.Expr, .{ .exists = .{
                    .subquery = sel_ptr,
                    .negated = false,
                } }) catch return error.OutOfMemory;
            },
            .left_paren => {
                _ = self.advance();
                if (try self.isQueryAt(self.pos)) {
                    const sel = try self.parseSelect();
                    _ = try self.expect(.right_paren);
                    const sel_ptr = self.arena.create(
                        ast.SelectStmt,
                        sel,
                    ) catch return error.OutOfMemory;
                    const query = try self.arena.create(ast.Expr, .{ .subquery = sel_ptr });
                    return if (self.check(.dot)) self.parseField(query) else query;
                }
                const inner = try self.parseExpr(0);
                // (e1, e2, ...) → row_constructor; (e) → paren
                if (self.match(.comma)) {
                    const a = self.alloc();
                    var elems = std.ArrayListUnmanaged(*const ast.Expr).empty;
                    elems.append(a, inner) catch return error.OutOfMemory;
                    while (true) {
                        elems.append(a, try self.parseExpr(0)) catch return error.OutOfMemory;
                        if (!self.match(.comma)) break;
                    }
                    _ = try self.expect(.right_paren);
                    const slice = elems.toOwnedSlice(a) catch return error.OutOfMemory;
                    return self.arena.create(
                        ast.Expr,
                        .{ .row_constructor = slice },
                    ) catch return error.OutOfMemory;
                }
                _ = try self.expect(.right_paren);
                if (self.check(.dot)) return self.parseField(inner);
                return self.arena.create(
                    ast.Expr,
                    .{ .paren = inner },
                ) catch return error.OutOfMemory;
            },
            .kw_row => {
                if (!self.checkAhead(.left_paren, 1)) return self.parseColumnRef();
                _ = self.advance();
                _ = try self.expect(.left_paren);
                const a = self.alloc();
                var elems = std.ArrayListUnmanaged(*const ast.Expr).empty;
                if (!self.check(.right_paren)) {
                    while (true) {
                        elems.append(a, try self.parseExpr(0)) catch return error.OutOfMemory;
                        if (!self.match(.comma)) break;
                    }
                }
                _ = try self.expect(.right_paren);
                const slice = elems.toOwnedSlice(a) catch return error.OutOfMemory;
                return self.arena.create(
                    ast.Expr,
                    .{ .row_constructor = slice },
                ) catch return error.OutOfMemory;
            },
            .kw_array => return self.parseArrayConstructor(),
            .kw_case => return self.parseCaseExpr(),
            .kw_cast => return self.parseCastExpr(),
            .identifier, .quoted_identifier => {
                if (self.checkAhead(.left_paren, 1)) return self.parseFunctionCall();
                if (self.checkAhead(.dot, 1) and self.checkAhead(.left_paren, 3)) {
                    return self.parseFunctionCall();
                }
                return self.parseColumnRef();
            },
            .star => {
                _ = self.advance();
                return self.arena.create(
                    ast.Expr,
                    .{ .column_ref = .{ .name = "*" } },
                ) catch return error.OutOfMemory;
            },
            else => {
                // Allow SQL keywords to be used as column names / identifiers
                // (e.g., "temp", "name", "type", "key", "value" are common column names
                // that happen to be SQL keywords).
                if (t.type.isKeyword()) {
                    if (self.pos + 1 < self.tokens.len and
                        self.tokens[self.pos + 1].type == .left_paren)
                    {
                        return self.parseFunctionCall();
                    }
                    return self.parseColumnRef();
                }
                try self.addError(t, "expected expression");
                return error.ParseFailed;
            },
        }
    }

    /// `(t).column` and `(t).*`, for any row.
    fn parseField(self: *Parser, row: *const ast.Expr) Error!*const ast.Expr {
        const inner = rewrite.bare(row);
        const start = self.advance();
        const name = try self.expectMember();
        try self.noteColumn(name);
        if (inner.* == .column_ref and inner.column_ref.prefix == null) {
            return self.arena.create(ast.Expr, .{ .column_ref = .{
                .prefix = inner.column_ref.name,
                .name = name,
                .is_field = true,
            } });
        }
        try own_function.checkField(self, start, inner, name);
        return self.arena.create(ast.Expr, .{ .field = .{ .row = inner, .name = name } });
    }

    fn parseColumnRef(self: *Parser) Error!*const ast.Expr {
        const token = self.advance();
        var column: ast.Name = .{ .name = self.nameOf(token) };
        if (self.match(.dot)) {
            column = .{ .prefix = column.name, .name = try self.expectMember() };
            // The table can have its schema before it.
            if (self.match(.dot)) {
                column = .{ .prefix = column.name, .name = try self.expectMember() };
            }
        } else if (token.type == .identifier) {
            if (functionWithoutParens(column.name)) |function| {
                const call: ast.Expr = .{ .function_call = .{ .name = function, .args = &.{} } };
                return self.arena.create(ast.Expr, call);
            }
        }
        try self.noteColumn(column.name);
        return self.arena.create(ast.Expr, .{ .column_ref = column });
    }

    /// The name has just been read.
    fn noteColumn(self: *Parser, name: []const u8) Error!void {
        const parts = self.parts orelse return;
        const token = self.tokens[self.pos - 1];
        try parts.columns.append(parts.gpa, .{ .text = name, .token = token });
    }

    /// What comes behind the point in `table.column` and `table.*`.
    fn expectMember(self: *Parser) Error![]const u8 {
        return if (self.match(.star)) "*" else self.expectIdentifier();
    }

    /// The function that a name stands for, for those that the SQL standard writes without `()`.
    fn functionWithoutParens(name: []const u8) ?[]const u8 {
        const functions = [_]struct { name: []const u8, function: []const u8 }{
            .{ .name = "current_date", .function = "current_date" },
            .{ .name = "current_time", .function = "current_time" },
            .{ .name = "current_timestamp", .function = "current_timestamp" },
            .{ .name = "localtime", .function = "current_time" },
            .{ .name = "localtimestamp", .function = "localtimestamp" },
            .{ .name = "current_role", .function = "current_role" },
            .{ .name = "current_user", .function = "current_user" },
            .{ .name = "session_user", .function = "session_user" },
            .{ .name = "system_user", .function = "system_user" },
            .{ .name = "current_schema", .function = "current_schema" },
            .{ .name = "current_catalog", .function = "current_catalog" },
        };
        for (functions) |entry| {
            if (std.ascii.eqlIgnoreCase(entry.name, name)) return entry.function;
        }
        return null;
    }

    /// The type of the functions of the clock that can have a number of digits.
    fn clockType(name: []const u8) ?ast.DataType {
        const functions = [_]struct { []const u8, ast.DataType }{
            .{ "current_time", .type_time },
            .{ "current_timestamp", .type_timestamptz },
            .{ "localtime", .type_time },
            .{ "localtimestamp", .type_timestamp },
        };
        for (functions) |entry| if (std.ascii.eqlIgnoreCase(entry[0], name)) return entry[1];
        return null;
    }

    /// The rest of `CURRENT_TIMESTAMP(3)`, as `CAST(CURRENT_TIMESTAMP AS TIMESTAMPTZ(3))`.
    fn parseClockDigits(
        self: *Parser,
        name: []const u8,
        data_type: ast.DataType,
    ) Error!*const ast.Expr {
        const digits = try self.parseTypeNumber();
        _ = try self.expect(.right_paren);
        const call = try self.arena.create(ast.Expr, .{ .function_call = .{
            .name = functionWithoutParens(name).?,
            .args = &.{},
        } });
        return self.arena.create(ast.Expr, .{ .cast = .{
            .expr = call,
            .target_type = data_type,
            .modifier = ofSeconds(digits),
        } });
    }

    /// The first part of `EXTRACT(YEAR FROM time)`, as a text.
    fn parseExtractField(self: *Parser) Error!*const ast.Expr {
        const token = self.advance();
        _ = try self.expect(.kw_from);
        const text = self.lexeme(token);
        const field = if (token.type == .string_literal) try self.stringText(token) else text;
        return self.arena.create(ast.Expr, .{ .string_literal = field }) catch
            return error.OutOfMemory;
    }

    fn parseFunctionCall(self: *Parser) Error!*const ast.Expr {
        const a = self.alloc();
        const start = self.peek();
        // Not a name but words of the language, so no schema has them.
        if (json_constructor.Constructor.find(self.lexeme(start))) |constructor| {
            _ = self.advance();
            _ = try self.expect(.left_paren);
            return json_constructor.parse(self, start, constructor);
        }
        const name = try self.expectCalled();
        const is_quoted = self.tokens[self.pos - 1].type == .quoted_identifier;
        if (!is_quoted and quantifiers.has(name)) {
            const text = "ANY and ALL are not supported behind this operator";
            return self.refuse(start, "0A000", text, .{});
        }
        _ = try self.expect(.left_paren);
        if (self.check(.integer_literal)) if (clockType(name)) |data_type| {
            return self.parseClockDigits(name, data_type);
        };
        if (std.ascii.eqlIgnoreCase(name, "position")) {
            return self.parsePosition(name, is_quoted);
        }
        if (text_forms.has(name)) return self.parseTextForm();
        if (std.ascii.eqlIgnoreCase(name, "trim")) return self.parseTrim();

        var distinct = false;
        var args = std.ArrayListUnmanaged(*const ast.Expr).empty;

        var agg_order_by: []const ast.OrderByItem = &.{};
        var is_spread = false;
        const has_star = self.check(.star);

        if (self.match(.star)) {
            const star_expr = self.arena.create(
                ast.Expr,
                .{ .column_ref = .{ .name = "*" } },
            ) catch return error.OutOfMemory;
            args.append(a, star_expr) catch return error.OutOfMemory;
        } else if (!self.check(.right_paren)) {
            if (std.ascii.eqlIgnoreCase(name, "extract") and self.checkAhead(.kw_from, 1)) {
                args.append(a, try self.parseExtractField()) catch return error.OutOfMemory;
            }
            if (self.match(.kw_distinct)) {
                distinct = true;
            } else {
                _ = self.match(.kw_all); // What an aggregate does anyway.
            }
            const outer_takes_regclass = self.takes_regclass;
            defer self.takes_regclass = outer_takes_regclass;
            self.takes_regclass = sequence_text.takesName(name);
            while (true) : (self.takes_regclass = false) {
                if (self.matchWord("variadic")) is_spread = true;
                if (self.takes_regclass) try self.placeSequence();
                if (try self.parseNamedArgument(name, &args)) {
                    if (self.match(.comma)) continue else break;
                }
                args.append(a, try self.parseExpr(0)) catch return error.OutOfMemory;
                if (try self.matchArgumentWord(name, &args)) continue;
                // After each arg: check for inline aggregate ORDER BY
                // e.g. string_agg(col, ',' ORDER BY col) or array_agg(col ORDER BY col)
                if (self.check(.kw_order) and self.checkAhead(.kw_by, 1)) {
                    _ = self.advance(); // consume ORDER
                    _ = self.advance(); // consume BY
                    agg_order_by = try self.parseOrderByItems();
                    break; // ORDER BY terminates the arg list
                }
                if (!self.match(.comma)) break;
            }
            try self.fillAbsent(start, name, args.items);
        }

        _ = try self.expect(.right_paren);
        if (self.check(.kw_within)) {
            const wrong: ?[]const u8 = if (agg_order_by.len > 0)
                "multiple ORDER BY clauses"
            else if (distinct) "DISTINCT" else if (is_spread) "VARIADIC" else null;
            if (wrong) |what| {
                const text = "cannot use {s} with WITHIN GROUP";
                return self.refuse(start, "42601", text, .{what});
            }
        }
        const own = try self.findCalled(start, name, &args, has_star, is_spread);
        if (own.function == null and is_spread and self.catalog != null) {
            const spread = spread_function.nameOf(name) orelse {
                const text = "function {s} does not take VARIADIC";
                return self.refuse(start, "42883", text, .{name});
            };
            return self.arena.create(ast.Expr, .{
                .function_call = .{ .name = spread, .args = args.items, .written = name },
            });
        }
        // Only the catalog has the functions of the user. The statement is read again with it.
        if (is_spread and self.catalog == null) self.names_own_type = true;

        // Check for WITHIN GROUP clause — converts to ordered-set aggregate
        if (self.match(.kw_within)) {
            _ = try self.expect(.kw_group);
            _ = try self.expect(.left_paren);
            _ = try self.expect(.kw_order);
            _ = try self.expect(.kw_by);
            const order_by = try self.parseOrderByItems();
            _ = try self.expect(.right_paren);
            const filter = try self.parseFilter();
            if (self.check(.kw_over)) {
                const text = "OVER is not supported for ordered-set aggregate {s}";
                return self.refuse(start, "0A000", text, .{name});
            }
            return self.arena.create(ast.Expr, .{ .ordered_set_agg = .{
                .name = name,
                .args = args.toOwnedSlice(a) catch return error.OutOfMemory,
                .order_by = order_by,
                .filter_clause = filter,
            } }) catch return error.OutOfMemory;
        }

        const filter_clause = try self.parseFilter();

        const call_args = args.toOwnedSlice(a) catch return error.OutOfMemory;
        // Check for OVER clause — converts to window function
        if (self.check(.kw_over)) {
            if (agg_order_by.len > 0) {
                const text = "aggregate ORDER BY is not implemented for window functions";
                return self.refuse(start, "0A000", text, .{});
            }
            // Its name can be the one of a window function with other arguments.
            const is_other = own.isAggregate() and !own.function.?.takesCount(call_args.len);
            return self.arena.create(ast.Expr, .{
                .window_function = try self.parseWindowSpec(.{
                    .name = name,
                    .is_own_aggregate = own.isAggregate() and !is_other,
                    .overload = if (is_other) .only else own.overload,
                    .args = call_args,
                    .distinct = distinct,
                    .filter_clause = filter_clause,
                }),
            }) catch return error.OutOfMemory;
        }

        const is_plain = !distinct and filter_clause == null and agg_order_by.len == 0;
        if (call_args.len == 1 and is_plain) if (cast_functions.get(name)) |data_type| {
            return self.arena.create(ast.Expr, .{ .cast = .{
                .expr = call_args[0],
                .target_type = data_type,
                .function = name,
            } });
        };
        const is_text = call_args.len == 1 and call_args[0].* == .string_literal;
        if (is_text and is_plain) if (range_mod.Kind.find(name)) |found| {
            const is_range = found[1] == .range;
            return self.arena.create(ast.Expr, .{ .cast = .{
                .expr = call_args[0],
                .target_type = if (is_range) .type_range else .type_multirange,
                .modifier = .{ .precision = @backingInt(found[0]) },
            } });
        };
        const call = try set_function.standardCall(a, .{
            .name = if (own.function == null) try extension.nameInParser(self, name) else name,
            .args = call_args,
        });
        return self.arena.create(ast.Expr, .{ .function_call = .{
            .name = call.name,
            .is_set = own.isSet(),
            .is_own_aggregate = own.isAggregate(),
            .overload = own.overload,
            .written = if (call.name.ptr == name.ptr) null else name,
            .args = call.args,
            .distinct = distinct,
            .filter_clause = filter_clause,
            .order_by = agg_order_by,
        } }) catch return error.OutOfMemory;
    }

    /// As `own_function.findCalled`. The star of a call stands for no arguments if the function is
    /// an aggregate, and only an aggregate without any has to have it.
    fn findCalled(
        self: *Parser,
        start: Token,
        name: []const u8,
        args: *std.ArrayListUnmanaged(*const ast.Expr),
        has_star: bool,
        is_spread: bool,
    ) Error!own_function.Called {
        var none: std.ArrayListUnmanaged(*const ast.Expr) = .empty;
        const given = if (has_star) &none else args;
        const own = try own_function.findCalled(self, start, name, given, is_spread);
        if (!own.isAggregate()) return own;
        if (has_star) args.clearRetainingCapacity();
        if (has_star or args.items.len > 0 or own.function.?.parameters.len > 0) return own;
        const text = "{s}(*) must be used to call a parameterless aggregate function";
        return self.refuse(start, "42809", text, .{schema_mod.ownName(name)});
    }

    /// `days => 3` in `make_interval(days => 3)`, at the place that it has without the name. Those
    /// before it that are not there are `absent_argument`. Returns false if no name comes.
    fn parseNamedArgument(
        self: *Parser,
        function: []const u8,
        args: *std.ArrayList(*const ast.Expr),
    ) Error!bool {
        const token = self.peek();
        const length = self.namedArgumentSign() orelse return false;
        const name = try self.expectIdentifier();
        for (0..length) |_| _ = self.advance();
        if (self.catalog == null and argument_names.find(function) == null) {
            // Only the catalog has the names. The statement is read again with it.
            self.names_own_type = true;
            try args.append(self.alloc(), try self.parseExpr(0));
            return true;
        }
        const place = try self.parameterPlace(function, name) orelse {
            const text = "function {s} has no argument \"{s}\"";
            return self.refuse(token, "42883", text, .{ function, name });
        };
        while (args.items.len <= place) try args.append(self.alloc(), &absent_argument);
        if (args.items[place] != &absent_argument) {
            const text = "argument name \"{s}\" used more than once";
            return self.refuse(token, "42601", text, .{name});
        }
        args.items[place] = try self.parseExpr(0);
        return true;
    }

    /// Stands for an argument that a call with names leaves out.
    const absent_argument: ast.Expr = .column_default;

    /// How many tokens `=>` or `:=` has behind the name that comes. Null if it is not there.
    fn namedArgumentSign(self: *Parser) ?usize {
        if (!isName(self.peek())) return null;
        if (self.checkAhead(.equals, 1)) return if (self.checkAhead(.greater_than, 2)) 2 else null;
        if (!self.checkAhead(.invalid, 1)) return null;
        const sign = self.lexeme(self.tokens[self.pos + 1]);
        if (std.mem.eql(u8, sign, ":=")) return 1; // In PL/pgSQL.
        return if (std.mem.eql(u8, sign, ":") and self.checkAhead(.equals, 2)) 2 else null;
    }

    fn parameterPlace(self: *Parser, function: []const u8, name: []const u8) Error!?usize {
        if (argument_names.find(function)) |parameters| {
            return for (parameters, 0..) |parameter, i| {
                if (std.ascii.eqlIgnoreCase(parameter.name, name)) break i;
            } else null;
        }
        // Those of other functions with the name have to stand in the same place.
        for (try own_function.findAll(self, function)) |own| {
            for (own.arguments(), 0..) |*parameter, i| {
                if (std.ascii.eqlIgnoreCase(parameter.name, name)) return i;
            }
        }
        return null;
    }

    /// The arguments of a call that takes nothing but values, up to the parenthesis behind them.
    /// Returns whether the last one is the array of a VARIADIC parameter.
    pub fn parseArguments(
        self: *Parser,
        start: Token,
        function: []const u8,
        args: *std.ArrayListUnmanaged(*const ast.Expr),
    ) Error!bool {
        var is_spread = false;
        if (self.check(.right_paren)) return is_spread;
        while (true) {
            if (self.matchWord("variadic")) is_spread = true;
            if (!try self.parseNamedArgument(function, args)) {
                try args.append(self.alloc(), try self.parseExpr(0));
            }
            if (!self.match(.comma)) break;
        }
        try self.fillAbsent(start, function, args.items);
        return is_spread;
    }

    /// Gives the arguments that a call with names has left out what they are without a value.
    fn fillAbsent(
        self: *Parser,
        token: Token,
        function: []const u8,
        args: []*const ast.Expr,
    ) Error!void {
        for (args, 0..) |*arg, i| {
            if (arg.* != &absent_argument) continue;
            const text = "function {s} needs a value for \"{s}\"";
            if (argument_names.find(function)) |parameters| {
                arg.* = parameters[i].default orelse
                    return self.refuse(token, "42883", text, .{ function, parameters[i].name });
                continue;
            }
            // Only one with names gets here.
            const parameter = for (try own_function.findAll(self, function)) |own| {
                if (i < own.arguments().len) break &own.arguments()[i];
            } else return self.refuse(token, "42883", text, .{ function, "" });
            if (parameter.default_sql.len == 0) {
                return self.refuse(token, "42883", text, .{ function, parameter.name });
            }
            var stored: Parser = try .init(self.alloc(), parameter.default_sql, self.arena);
            stored.catalog = self.catalog;
            arg.* = stored.parseExpr(0) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return self.refuse(token, "XX000", "the DEFAULT of a parameter is broken", .{});
            };
        }
    }

    /// `FILTER (WHERE condition)` after a call of an aggregate, if it is there.
    pub fn parseFilter(self: *Parser) Error!?*const ast.Expr {
        if (!self.match(.kw_filter)) return null;
        _ = try self.expect(.left_paren);
        _ = try self.expect(.kw_where);
        const condition = try self.parseExpr(0);
        _ = try self.expect(.right_paren);
        return condition;
    }

    /// Takes a word that the SQL standard has in the place of a comma: `substring(x FROM 2 FOR 3)`
    /// is `substring(x, 2, 3)`, and `overlay(x PLACING y FROM 2 FOR 3)` is `overlay(x, y, 2, 3)`.
    fn matchArgumentWord(
        self: *Parser,
        function: []const u8,
        args: *std.ArrayListUnmanaged(*const ast.Expr),
    ) Error!bool {
        if (std.ascii.eqlIgnoreCase(function, "substring")) switch (args.items.len) {
            1 => {
                if (self.match(.kw_from)) return true;
                if (self.match(.kw_similar)) {
                    try args.append(self.alloc(), try self.parseExpr(0));
                    try self.expectWord("escape");
                    return true;
                }
                if (!self.match(.kw_for)) return false;
                const one = try self.arena.create(ast.Expr, .{ .integer_literal = 1 });
                try args.append(self.alloc(), one);
                return true;
            },
            2 => return self.match(.kw_for),
            else => return false,
        };
        if (std.ascii.eqlIgnoreCase(function, "overlay")) return switch (args.items.len) {
            1 => self.matchWord("placing"),
            2 => self.match(.kw_from),
            3 => self.match(.kw_for),
            else => false,
        };
        return false;
    }

    /// The words that no function has as its name. Where an operator can stand before one of them,
    /// `matchQuantifier` has taken it.
    const quantifiers = std.StaticStringMapWithEql(
        void,
        std.static_string_map.eqlAsciiIgnoreCase,
    ).initComptime(.{ .{"all"}, .{"any"}, .{"some"} });

    /// The old functions of PostgreSQL that give the text of a value, or a text as it is.
    const text_forms = std.StaticStringMap(void).initComptime(.{
        .{"int2vectorout"}, .{"oidvectorout"}, .{"textin"}, .{"textout"},
    });

    fn parseTextForm(self: *Parser) Error!*const ast.Expr {
        const value = try self.parseExpr(0);
        _ = try self.expect(.right_paren);
        return self.arena.create(ast.Expr, .{ .cast = .{
            .expr = value,
            .target_type = .type_text,
        } });
    }

    /// The rest of `position(part IN text)`, or of `"position"(text, part)`, where the name is one
    /// of a function and not a word of the language.
    fn parsePosition(self: *Parser, name: []const u8, is_quoted: bool) Error!*const ast.Expr {
        const part = try self.parseExpr(precedence.membership + 1);
        if (is_quoted and self.match(.comma)) {
            const other = try self.parseExpr(0);
            _ = try self.expect(.right_paren);
            return self.callOf(name, &.{ part, other });
        }
        _ = try self.expect(.kw_in);
        const text = try self.parseExpr(0);
        _ = try self.expect(.right_paren);
        return self.callOf(name, &.{ text, part });
    }

    /// The rest of `trim(BOTH characters FROM text)`, where all but the text can be missing, or of
    /// `trim(text, characters)`.
    fn parseTrim(self: *Parser) Error!*const ast.Expr {
        const name = if (self.matchWord("leading"))
            "ltrim"
        else if (self.matchWord("trailing"))
            "rtrim"
        else name: {
            _ = self.matchWord("both");
            break :name "btrim";
        };
        const first = if (self.check(.kw_from)) null else try self.parseExpr(0);
        if (self.match(.kw_from)) {
            const text = try self.parseExpr(0);
            _ = try self.expect(.right_paren);
            return if (first) |characters|
                self.callOf(name, &.{ text, characters })
            else
                self.callOf(name, &.{text});
        }
        const characters = if (self.match(.comma)) try self.parseExpr(0) else null;
        _ = try self.expect(.right_paren);
        return if (characters) |second|
            self.callOf(name, &.{ first.?, second })
        else
            self.callOf(name, &.{first.?});
    }

    fn callOf(
        self: *Parser,
        name: []const u8,
        args: []const *const ast.Expr,
    ) Error!*const ast.Expr {
        return self.arena.create(ast.Expr, .{ .function_call = .{
            .name = name,
            .args = try self.arena.dupeSlice(*const ast.Expr, args),
        } });
    }

    /// Parse OVER (...) or OVER window_name after a function call.
    pub fn parseWindowSpec(
        self: *Parser,
        base: ast.WindowFunctionExpr,
    ) Error!ast.WindowFunctionExpr {
        var call = base;
        _ = try self.expect(.kw_over);

        // OVER window_name — named window reference
        if (self.check(.identifier)) {
            call.window_name = try self.expectIdentifier();
            return call;
        }

        const window = try self.parseWindow();
        call.base = window.base;
        call.partition_by = window.partition_by;
        call.order_by = window.order_by;
        call.frame = window.frame;
        return call;
    }

    /// `([window] [PARTITION BY ...] [ORDER BY ...] [frame])`. It has no name yet.
    fn parseWindow(self: *Parser) Error!ast.WindowDef {
        var window: ast.WindowDef = .{ .name = "" };
        _ = try self.expect(.left_paren);
        if (self.check(.identifier)) window.base = try self.expectIdentifier();
        if (self.match(.kw_partition)) {
            _ = try self.expect(.kw_by);
            var keys: std.ArrayList(*const ast.Expr) = .empty;
            while (true) {
                try keys.append(self.alloc(), try self.parseExpr(0));
                if (!self.match(.comma)) break;
            }
            window.partition_by = try keys.toOwnedSlice(self.alloc());
        }
        if (self.match(.kw_order)) {
            _ = try self.expect(.kw_by);
            window.order_by = try self.parseOrderByItems();
        }
        if (self.check(.kw_rows) or self.check(.kw_range) or self.check(.kw_groups)) {
            window.frame = try self.parseFrameSpec();
        }
        _ = try self.expect(.right_paren);
        return window;
    }

    /// Parse ROWS/RANGE/GROUPS BETWEEN ... AND ... frame specification.
    fn parseFrameSpec(self: *Parser) Error!*const ast.WindowFrameSpec {
        // Parse frame mode
        const mode: ast.WindowFrameMode = if (self.match(.kw_rows))
            .rows
        else if (self.match(.kw_range))
            .range
        else if (self.match(.kw_groups))
            .groups
        else {
            try self.addError(self.peek(), "expected ROWS, RANGE, or GROUPS");
            return error.ParseFailed;
        };

        var start: ast.WindowFrameBound = undefined;
        var end: ast.WindowFrameBound = .current_row;

        const token = self.peek();
        if (self.match(.kw_between)) {
            start = try self.parseFrameBound();
            _ = try self.expect(.kw_and);
            end = try self.parseFrameBound();
        } else {
            start = try self.parseFrameBound();
        }
        if (backwards(start, end)) |text| {
            const alone = "frame starting from following row cannot end with current row";
            const is_alone = start == .expr_following and token.type != .kw_between;
            return self.refuse(token, "42P20", "{s}", .{if (is_alone) alone else text});
        }

        // Optional EXCLUDE clause (SQL:2011)
        const exclusion: ast.FrameExclusion = if (self.match(.kw_exclude)) blk: {
            if (self.match(.kw_current)) {
                _ = try self.expect(.kw_row);
                break :blk .current_row;
            } else if (self.match(.kw_group)) {
                break :blk .group;
            } else if (self.check(.identifier) and
                std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "ties"))
            {
                _ = self.advance();
                break :blk .ties;
            } else if (self.match(.kw_no)) {
                _ = try self.expect(.kw_others);
                break :blk .no_others;
            } else {
                try self.addError(
                    self.peek(),
                    "expected CURRENT ROW, GROUP, TIES, or NO OTHERS after EXCLUDE",
                );
                return error.ParseFailed;
            }
        } else .no_others;

        return self.arena.create(ast.WindowFrameSpec, .{
            .mode = mode,
            .start = start,
            .end = end,
            .exclusion = exclusion,
        }) catch return error.OutOfMemory;
    }

    /// Why there is no frame with these two edges, if its end is always before its start.
    fn backwards(start: ast.WindowFrameBound, end: ast.WindowFrameBound) ?[]const u8 {
        if (start == .unbounded_following) return "frame start cannot be UNBOUNDED FOLLOWING";
        if (end == .unbounded_preceding) return "frame end cannot be UNBOUNDED PRECEDING";
        const has_preceding = end == .expr_preceding;
        return switch (start) {
            .current_row => if (has_preceding)
                "frame starting from current row cannot have preceding rows"
            else
                null,
            .expr_following => if (has_preceding or end == .current_row)
                "frame starting from following row cannot have preceding rows"
            else
                null,
            else => null,
        };
    }

    /// Parse a single frame bound: UNBOUNDED PRECEDING/FOLLOWING, CURRENT ROW, or <expr>
    /// PRECEDING/FOLLOWING.
    fn parseFrameBound(self: *Parser) Error!ast.WindowFrameBound {
        if (self.match(.kw_unbounded)) {
            if (self.match(.kw_preceding)) return .unbounded_preceding;
            if (self.match(.kw_following)) return .unbounded_following;
            try self.addError(self.peek(), "expected PRECEDING or FOLLOWING after UNBOUNDED");
            return error.ParseFailed;
        }

        if (self.match(.kw_current)) {
            _ = try self.expect(.kw_row);
            return .current_row;
        }

        // <expr> PRECEDING or <expr> FOLLOWING
        const expr = try self.parseExpr(0);
        if (self.match(.kw_preceding)) return .{ .expr_preceding = expr };
        if (self.match(.kw_following)) return .{ .expr_following = expr };

        try self.addError(self.peek(), "expected PRECEDING or FOLLOWING");
        return error.ParseFailed;
    }

    fn parseCaseExpr(self: *Parser) Error!*const ast.Expr {
        const a = self.alloc();
        _ = try self.expect(.kw_case);

        var operand: ?*const ast.Expr = null;
        if (!self.check(.kw_when)) {
            operand = try self.parseExpr(0);
        }

        var when_clauses = std.ArrayListUnmanaged(ast.WhenClause).empty;
        while (self.match(.kw_when)) {
            const condition = try self.parseExpr(0);
            _ = try self.expect(.kw_then);
            const result = try self.parseExpr(0);
            when_clauses.append(
                a,
                .{ .condition = condition, .result = result },
            ) catch return error.OutOfMemory;
        }

        var else_expr: ?*const ast.Expr = null;
        if (self.match(.kw_else)) {
            else_expr = try self.parseExpr(0);
        }

        _ = try self.expect(.kw_end);

        return self.arena.create(ast.Expr, .{ .case_expr = .{
            .operand = operand,
            .when_clauses = when_clauses.toOwnedSlice(a) catch return error.OutOfMemory,
            .else_expr = else_expr,
        } }) catch return error.OutOfMemory;
    }

    fn parseArrayConstructor(self: *Parser) Error!*const ast.Expr {
        _ = try self.expect(.kw_array);
        if (self.match(.left_paren)) {
            const query = try self.arena.create(ast.SelectStmt, try self.parseSelect());
            _ = try self.expect(.right_paren);
            return self.arena.create(ast.Expr, .{ .array_subquery = query });
        }
        return self.parseArrayList();
    }

    /// `[1, 2]`, or `[[1, 2], [3, 4]]` with lists alone.
    fn parseArrayList(self: *Parser) Error!*const ast.Expr {
        try self.enter();
        defer self.depth -= 1;
        _ = try self.expect(.left_bracket);
        const has_lists = self.check(.left_bracket);
        var elements: std.ArrayList(*const ast.Expr) = .empty;
        while (!self.check(.right_bracket)) {
            const element = if (has_lists) try self.parseArrayList() else try self.parseExpr(0);
            try elements.append(self.alloc(), element);
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_bracket);
        return self.arena.create(ast.Expr, .{ .array_constructor = elements.items });
    }

    fn parseCastExpr(self: *Parser) Error!*const ast.Expr {
        _ = try self.expect(.kw_cast);
        _ = try self.expect(.left_paren);
        const expr = try self.parseExpr(0);
        _ = try self.expect(.kw_as);
        const target = try self.parseTypeName() orelse
            return self.noType("expected type name in CAST");
        _ = try self.expect(.right_paren);
        return self.castTo(expr, target);
    }

    fn parseIsExpr(self: *Parser, left: *const ast.Expr) Error!*const ast.Expr {
        _ = try self.expect(.kw_is);
        const negated = self.match(.kw_not);
        // IS [NOT] DISTINCT FROM expr
        if (self.match(.kw_distinct)) {
            _ = try self.expect(.kw_from);
            const right = try self.parseExpr(precedence.is + 1);
            return self.arena.create(ast.Expr, .{ .is_distinct_from = .{
                .left = left,
                .right = right,
                .negated = negated,
            } }) catch return error.OutOfMemory;
        }
        // IS [NOT] JSON [VALUE|OBJECT|ARRAY|SCALAR]  (SQL:2016)
        if (self.match(.kw_json)) {
            const json_type = self.parseJsonTypeCheck();
            return self.arena.create(ast.Expr, .{ .is_json = .{
                .expr = left,
                .has_unique_keys = try json_constructor.parseUniqueKeys(self) orelse false,
                .negated = negated,
                .json_type = json_type,
            } }) catch return error.OutOfMemory;
        }
        if (self.check(.kw_true) or self.check(.kw_false)) return self.parseIsTruth(left, negated);
        if (self.check(.identifier) and
            std.ascii.eqlIgnoreCase(self.lexeme(self.peek()), "unknown"))
        {
            _ = self.advance();
            // NOT refuses all but a truth value, and is NULL for the same ones.
            const truth = self.arena.create(ast.Expr, .{ .unary_op = .{
                .op = .not,
                .operand = left,
            } }) catch return error.OutOfMemory;
            return self.arena.create(ast.Expr, .{ .is_null = .{
                .expr = truth,
                .negated = negated,
            } }) catch return error.OutOfMemory;
        }
        // IS [NOT] NULL (original behavior)
        _ = try self.expect(.kw_null);
        return self.arena.create(ast.Expr, .{ .is_null = .{
            .expr = left,
            .negated = negated,
        } }) catch return error.OutOfMemory;
    }

    /// `left IS [NOT] TRUE` is `left IS [NOT] DISTINCT FROM TRUE` with the other sign.
    fn parseIsTruth(
        self: *Parser,
        left: *const ast.Expr,
        negated: bool,
    ) Error!*const ast.Expr {
        const truth = self.arena.create(ast.Expr, .{
            .boolean_literal = self.advance().type == .kw_true,
        }) catch return error.OutOfMemory;
        return self.arena.create(ast.Expr, .{ .is_distinct_from = .{
            .left = left,
            .right = truth,
            .negated = !negated,
        } }) catch return error.OutOfMemory;
    }

    /// Parse the optional shape qualifier after `IS [NOT] JSON`.
    /// VALUE/OBJECT/SCALAR are soft keywords (plain identifiers); ARRAY is
    /// already a reserved keyword. Defaults to `.value` (accept any JSON).
    fn parseJsonTypeCheck(self: *Parser) ast.JsonTypeCheck {
        if (self.check(.kw_array)) {
            _ = self.advance();
            return .array;
        }
        if (self.check(.identifier)) {
            const text = self.lexeme(self.peek());
            if (std.ascii.eqlIgnoreCase(text, "object")) {
                _ = self.advance();
                return .object;
            }
            if (std.ascii.eqlIgnoreCase(text, "scalar")) {
                _ = self.advance();
                return .scalar;
            }
            if (std.ascii.eqlIgnoreCase(text, "value")) {
                _ = self.advance();
                return .value;
            }
        }
        return .value;
    }

    fn peekNot(self: *const Parser) bool {
        if (self.pos + 1 >= self.tokens.len) return false;
        const next = self.tokens[self.pos + 1].type;
        return next == .kw_between or next == .kw_in or next == .kw_like or
            next == .kw_ilike or next == .kw_similar;
    }

    fn parseNotInfix(self: *Parser, left: *const ast.Expr) Error!*const ast.Expr {
        _ = try self.expect(.kw_not);
        if (self.check(.kw_between)) return self.parseBetweenExpr(left, true);
        if (self.check(.kw_in)) return self.parseInExpr(left, true);
        const is_like = self.check(.kw_like) or self.check(.kw_ilike) or self.check(.kw_similar);
        if (is_like) return self.parseLikeExpr(left, true);
        try self.addError(
            self.peek(),
            "expected BETWEEN, IN, LIKE, ILIKE, or SIMILAR TO after NOT",
        );
        return error.ParseFailed;
    }

    fn parseBetweenExpr(self: *Parser, expr: *const ast.Expr, negated: bool) Error!*const ast.Expr {
        _ = try self.expect(.kw_between);
        const is_symmetric = self.matchWord("symmetric");
        const low = try self.parseExpr(precedence.membership + 1);
        _ = try self.expect(.kw_and);
        const high = try self.parseExpr(precedence.membership + 1);
        const between = try self.arena.create(ast.Expr, .{ .between = .{
            .expr = expr,
            .low = low,
            .high = high,
            .negated = negated,
        } });
        if (!is_symmetric) return between;
        const turned = try self.arena.create(ast.Expr, .{ .between = .{
            .expr = expr,
            .low = high,
            .high = low,
            .negated = negated,
        } });
        return self.arena.create(ast.Expr, .{ .binary_op = .{
            .op = if (negated) .@"and" else .@"or",
            .left = between,
            .right = turned,
        } });
    }

    fn parseInExpr(self: *Parser, expr: *const ast.Expr, negated: bool) Error!*const ast.Expr {
        const a = self.alloc();
        _ = try self.expect(.kw_in);
        _ = try self.expect(.left_paren);

        // IN (SELECT ...) — subquery in list
        if (try self.isQueryAt(self.pos)) {
            const sel = try self.parseSelect();
            _ = try self.expect(.right_paren);
            const sel_ptr = try self.arena.create(ast.SelectStmt, sel);
            const subq_expr = try self.arena.create(ast.Expr, .{ .subquery = sel_ptr });
            const list_slice = try self.arena.dupeSlice(
                *const ast.Expr,
                &[_]*const ast.Expr{subq_expr},
            );
            return self.arena.create(ast.Expr, .{ .in_list = .{
                .expr = expr,
                .list = list_slice,
                .negated = negated,
            } }) catch return error.OutOfMemory;
        }

        var list = std.ArrayListUnmanaged(*const ast.Expr).empty;
        while (true) {
            list.append(a, try self.parseExpr(0)) catch return error.OutOfMemory;
            if (!self.match(.comma)) break;
        }
        _ = try self.expect(.right_paren);

        return self.arena.create(ast.Expr, .{ .in_list = .{
            .expr = expr,
            .list = list.toOwnedSlice(a) catch return error.OutOfMemory,
            .negated = negated,
        } }) catch return error.OutOfMemory;
    }

    /// The rest of `value LIKE pattern ESCAPE '!'`, or of one with ILIKE or SIMILAR TO.
    fn parseLikeExpr(self: *Parser, expr: *const ast.Expr, negated: bool) Error!*const ast.Expr {
        const kind = self.advance().type;
        if (kind == .kw_similar) _ = try self.expect(.kw_to) else {
            const sign: pattern_list.Sign = .ofLike(kind == .kw_ilike, negated);
            if (try self.parsePatterns(expr, sign)) |call| return call;
        }
        var pattern = try self.parseExpr(precedence.membership + 1);
        if (self.matchWord("escape")) {
            const args = [_]*const ast.Expr{
                pattern,
                try self.parseExpr(precedence.membership + 1),
            };
            pattern = try self.arena.create(ast.Expr, .{ .function_call = .{
                .name = "like_escape",
                .args = try self.arena.dupeSlice(*const ast.Expr, &args),
                .is_operator = true,
            } });
        }
        return self.arena.create(ast.Expr, .{ .like = .{
            .expr = expr,
            .pattern = pattern,
            .negated = negated,
            .ilike = kind == .kw_ilike,
            .similar = kind == .kw_similar,
        } });
    }

    /// `a ~~ b` is `a LIKE b`, but binds like the other operators.
    fn parseLikeOperator(self: *Parser, text: *const ast.Expr) Error!*const ast.Expr {
        const sign = std.meta.stringToEnum(pattern_list.Sign, self.lexeme(self.advance())).?;
        if (try self.parsePatterns(text, sign)) |call| return call;
        return self.arena.create(ast.Expr, .{ .like = .{
            .expr = text,
            .pattern = try self.parseExpr(precedence.other + 1),
            .negated = sign.isNegated(),
            .ilike = sign.ignoresCase(),
        } });
    }

    fn isRegexOperator(token: TokenType) bool {
        return switch (token) {
            .bitwise_not, .regex_match_any_case, .regex_no_match, .regex_no_match_any_case => true,
            else => false,
        };
    }

    /// `a ~* b` is `regexp_like(a, b, 'i')`, and `!~` is the opposite of `~`.
    fn parseRegexExpr(self: *Parser, text: *const ast.Expr) Error!*const ast.Expr {
        const sign = std.meta.stringToEnum(pattern_list.Sign, self.lexeme(self.peek())).?;
        const operator = self.advance().type;
        if (try self.parsePatterns(text, sign)) |call| return call;
        const pattern = try self.parseExpr(precedence.other + 1);
        const flags = try self.arena.create(ast.Expr, .{ .string_literal = "i" });
        const is_any_case = operator == .regex_match_any_case or
            operator == .regex_no_match_any_case;
        const arguments = [_]*const ast.Expr{ text, pattern, flags };
        const call = try self.arena.create(ast.Expr, .{ .function_call = .{
            .name = "regexp_like",
            .args = try self.arena.dupeSlice(
                *const ast.Expr,
                arguments[0..if (is_any_case) 3 else 2],
            ),
            .is_operator = true,
        } });
        if (operator == .bitwise_not or operator == .regex_match_any_case) return call;
        return self.arena.create(ast.Expr, .{ .unary_op = .{ .op = .not, .operand = call } });
    }

    // ── Operator precedence ──────────────────────

    /// Which of two operators takes the operand between them: the one with the higher number. The
    /// order is the one of PostgreSQL.
    const precedence = struct {
        const @"or" = 1;
        const @"and" = 2;
        const not = 3;
        const is = 4;
        const comparison = 5;
        /// BETWEEN, IN, LIKE, ILIKE and SIMILAR TO.
        const membership = 6;
        /// All that have no line of their own here, such as `||`, `&` and `->`.
        const other = 7;
        const sum = 8;
        const product = 9;
        const power = 10;
        /// `AT TIME ZONE`
        const zone = 11;
        /// `-` in front of its operand.
        const sign = 12;
    };

    fn currentPrecedence(self: *const Parser) u8 {
        return switch (self.peek().type) {
            .kw_or => precedence.@"or",
            .kw_and => precedence.@"and",
            .kw_is => precedence.is,
            .equals,
            .not_equals,
            .less_than,
            .greater_than,
            .less_than_or_equal,
            .greater_than_or_equal,
            => precedence.comparison,
            .kw_not => if (self.peekNot()) precedence.membership else 0,
            .kw_between,
            .kw_in,
            .kw_like,
            .kw_ilike,
            .kw_glob,
            .kw_similar,
            => precedence.membership,
            .concat, .bitwise_and, .bitwise_or, .bitwise_xor => precedence.other,
            .left_shift, .right_shift => precedence.other,
            .bitwise_not,
            .regex_match_any_case,
            .regex_no_match,
            .regex_no_match_any_case,
            .like_operator,
            => precedence.other,
            .json_extract, .json_extract_text => precedence.other,
            // A parameter cannot follow a value, so `?` there is the operator for a key.
            .placeholder => precedence.other,
            .json_contains, .json_contained_by => precedence.other,
            .json_any_key_exists, .json_all_keys_exist => precedence.other,
            .json_path_extract, .json_path_extract_text, .json_delete_path => precedence.other,
            .ts_match => precedence.other,
            .plus, .minus => precedence.sum,
            .star, .slash, .percent => precedence.product,
            .overlaps, .followed_by => precedence.other,
            .trigram_operator, .network_operator, .vector_operator => precedence.other,
            .range_operator, .path_exists, .fields_from, .begins_with => precedence.other,
            .power => precedence.power,
            else => if (self.wordsAhead(&at_time_zone, 0))
                precedence.zone
            else if (self.peekOverlaps())
                precedence.membership
            else if (self.peekNullTest() != null)
                precedence.is
            else
                0,
        };
    }

    /// `ISNULL` and `NOTNULL`, which PostgreSQL has for `IS NULL` and `IS NOT NULL`. Gives whether
    /// it is the one with NOT.
    fn peekNullTest(self: *const Parser) ?bool {
        if (self.checkWord("isnull")) return false;
        return if (self.checkWord("notnull")) true else null;
    }

    const at_time_zone = [_][]const u8{ "at", "time", "zone" };

    /// Whether `OVERLAPS (` comes, which is behind a row of two values.
    fn peekOverlaps(self: *const Parser) bool {
        return self.checkWord("overlaps") and self.checkAhead(.left_paren, 1);
    }

    /// `(a, b) OVERLAPS (c, d)`
    fn parseOverlaps(self: *Parser, left: *const ast.Expr) Error!*const ast.Expr {
        const start = self.advance();
        const right = try self.parseExpr(precedence.membership + 1);
        var args: [4]*const ast.Expr = undefined;
        for ([_]*const ast.Expr{ left, right }, [_]*[2]*const ast.Expr{
            args[0..2],
            args[2..4],
        }, [_][]const u8{ "left", "right" }) |row, places, side| {
            if (row.* != .row_constructor or row.row_constructor.len != 2) {
                const text = "wrong number of parameters on {s} side of OVERLAPS expression";
                return self.refuse(start, "42601", text, .{side});
            }
            places.* = row.row_constructor[0..2].*;
        }
        return self.callOf("overlaps", try self.arena.dupeSlice(*const ast.Expr, &args));
    }

    fn currentBinaryOp(self: *const Parser) ?ast.BinaryOp {
        return switch (self.peek().type) {
            .plus => .add,
            .minus => .subtract,
            .star => .multiply,
            .slash => .divide,
            .percent => .modulo,
            .equals => .equal,
            .not_equals => .not_equal,
            .less_than => .less_than,
            .greater_than => .greater_than,
            .less_than_or_equal => .less_than_or_equal,
            .greater_than_or_equal => .greater_than_or_equal,
            .kw_and => .@"and",
            .kw_or => .@"or",
            .concat => .concat,
            .bitwise_and => .bitwise_and,
            .bitwise_or => .bitwise_or,
            .bitwise_xor => .bitwise_xor,
            .left_shift => .left_shift,
            .right_shift => .right_shift,
            // JSON operators
            .json_extract => .json_extract,
            .json_extract_text => .json_extract_text,
            .json_contains => .json_contains,
            .json_contained_by => .json_contained_by,
            .placeholder => .json_key_exists,
            .json_any_key_exists => .json_any_key_exists,
            .json_all_keys_exist => .json_all_keys_exist,
            .json_path_extract => .json_path_extract,
            .json_path_extract_text => .json_path_extract_text,
            .json_delete_path => .json_delete_path,
            // Full-text search
            .ts_match => .ts_match,
            else => null,
        };
    }
};

// ═══════════════════════════════
// Tests
// ═══════════════════════════════

const TestParseResult = struct {
    stmt: ast.Stmt,
    arena: ast.AstArena,
    parser: Parser,

    pub fn deinit(self: *TestParseResult) void {
        self.parser.deinit();
        self.arena.deinit();
    }
};

fn testParseWithArena(sql: []const u8) !TestParseResult {
    var ast_arena = ast.AstArena.init(std.testing.allocator);
    errdefer ast_arena.deinit();

    var p = try Parser.init(std.testing.allocator, sql, &ast_arena);
    errdefer p.deinit();

    const stmt = try p.parseStatement() orelse return error.ParseFailed;
    return .{ .stmt = stmt, .arena = ast_arena, .parser = p };
}

// ── SELECT tests ─────────────────────────

test "parse simple SELECT *" {
    var r = try testParseWithArena("SELECT * FROM users");
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 1), sel.columns.len);
    try std.testing.expect(sel.columns[0] == .all_columns);
    try std.testing.expectEqualStrings("users", sel.from.?.table_name.name);
}

test "parse SELECT with columns" {
    var r = try testParseWithArena("SELECT id, name, email FROM users");
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 3), sel.columns.len);
    const first = sel.columns[0].expr.value.column_ref;
    try std.testing.expectEqualStrings("id", first.name);
}

test "parse SELECT with alias" {
    var r = try testParseWithArena("SELECT id AS user_id FROM users");
    defer r.deinit();
    try std.testing.expectEqualStrings("user_id", r.stmt.select.columns[0].expr.alias.?);
}

test "parse SELECT DISTINCT" {
    var r = try testParseWithArena("SELECT DISTINCT name FROM users");
    defer r.deinit();
    try std.testing.expect(r.stmt.select.distinct);
    try std.testing.expectEqual(@as(usize, 0), r.stmt.select.distinct_on.len);
}

test "parse SELECT DISTINCT ON single column" {
    var r = try testParseWithArena(
        "SELECT DISTINCT ON (category) category, name, price FROM products",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt.select.distinct);
    try std.testing.expectEqual(@as(usize, 1), r.stmt.select.distinct_on.len);
    try std.testing.expectEqualStrings("category", r.stmt.select.distinct_on[0].column_ref.name);
    try std.testing.expectEqual(@as(usize, 3), r.stmt.select.columns.len);
}

test "parse SELECT DISTINCT ON multiple columns" {
    var r = try testParseWithArena(
        "SELECT DISTINCT ON (dept, role) * FROM employees ORDER BY dept, role, salary DESC",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt.select.distinct);
    try std.testing.expectEqual(@as(usize, 2), r.stmt.select.distinct_on.len);
    try std.testing.expectEqualStrings("dept", r.stmt.select.distinct_on[0].column_ref.name);
    try std.testing.expectEqualStrings("role", r.stmt.select.distinct_on[1].column_ref.name);
    try std.testing.expectEqual(@as(usize, 3), r.stmt.select.order_by.len);
}

test "parse SELECT with WHERE" {
    var r = try testParseWithArena("SELECT * FROM users WHERE id = 1");
    defer r.deinit();
    const w = r.stmt.select.where.?.binary_op;
    try std.testing.expectEqual(ast.BinaryOp.equal, w.op);
}

test "parse SELECT with ORDER BY" {
    var r = try testParseWithArena("SELECT * FROM users ORDER BY name ASC, id DESC");
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 2), sel.order_by.len);
    try std.testing.expectEqual(ast.OrderDirection.asc, sel.order_by[0].direction);
    try std.testing.expectEqual(ast.OrderDirection.desc, sel.order_by[1].direction);
}

test "parse SELECT with LIMIT and OFFSET" {
    var r = try testParseWithArena("SELECT * FROM users LIMIT 10 OFFSET 20");
    defer r.deinit();
    try std.testing.expectEqual(@as(i64, 10), r.stmt.select.limit.?.integer_literal);
    try std.testing.expectEqual(@as(i64, 20), r.stmt.select.offset.?.integer_literal);
}

test "parse SELECT with GROUP BY and HAVING" {
    var r = try testParseWithArena(
        "SELECT department, COUNT(*) FROM employees GROUP BY department HAVING COUNT(*) > 5",
    );
    defer r.deinit();
    try std.testing.expectEqual(@as(usize, 1), r.stmt.select.group_by.len);
    try std.testing.expect(r.stmt.select.having != null);
}

test "parse SELECT with JOIN" {
    var r = try testParseWithArena(
        "SELECT * FROM users INNER JOIN orders ON users.id = orders.user_id",
    );
    defer r.deinit();
    try std.testing.expectEqual(@as(usize, 1), r.stmt.select.joins.len);
    try std.testing.expectEqual(ast.JoinType.inner, r.stmt.select.joins[0].join_type);
    try std.testing.expect(r.stmt.select.joins[0].on_condition != null);
}

test "parse SELECT with LEFT JOIN" {
    var r = try testParseWithArena("SELECT * FROM a LEFT JOIN b ON a.id = b.a_id");
    defer r.deinit();
    try std.testing.expectEqual(ast.JoinType.left, r.stmt.select.joins[0].join_type);
}

test "parse SELECT with table alias" {
    var r = try testParseWithArena("SELECT u.name FROM users u");
    defer r.deinit();
    try std.testing.expectEqualStrings("u", r.stmt.select.from.?.table_name.alias.?);
}

test "parse SELECT with subquery in FROM" {
    var r = try testParseWithArena("SELECT * FROM (SELECT id FROM t) sub");
    defer r.deinit();
    try std.testing.expect(r.stmt.select.from.?.* == .subquery);
    try std.testing.expectEqualStrings("sub", r.stmt.select.from.?.subquery.alias);
}

test "parse SELECT table.*" {
    var r = try testParseWithArena("SELECT t.* FROM t");
    defer r.deinit();
    try std.testing.expect(r.stmt.select.columns[0] == .table_all_columns);
    try std.testing.expectEqualStrings("t", r.stmt.select.columns[0].table_all_columns);
}

// ── INSERT tests ─────────────────────────

test "parse INSERT with columns" {
    var r = try testParseWithArena("INSERT INTO users (id, name) VALUES (1, 'Alice')");
    defer r.deinit();
    const ins = r.stmt.insert;
    try std.testing.expectEqualStrings("users", ins.table);
    try std.testing.expectEqual(@as(usize, 2), ins.columns.?.len);
    try std.testing.expectEqual(@as(usize, 1), ins.values.len);
    try std.testing.expectEqual(@as(usize, 2), ins.values[0].len);
}

test "parse INSERT without columns" {
    var r = try testParseWithArena("INSERT INTO users VALUES (1, 'Bob', 'bob@example.com')");
    defer r.deinit();
    try std.testing.expect(r.stmt.insert.columns == null);
    try std.testing.expectEqual(@as(usize, 3), r.stmt.insert.values[0].len);
}

test "parse INSERT multiple rows" {
    var r = try testParseWithArena("INSERT INTO t (a) VALUES (1), (2), (3)");
    defer r.deinit();
    try std.testing.expectEqual(@as(usize, 3), r.stmt.insert.values.len);
}

// ── UPDATE tests ─────────────────────────

test "parse UPDATE" {
    var r = try testParseWithArena("UPDATE users SET name = 'Charlie' WHERE id = 1");
    defer r.deinit();
    const upd = r.stmt.update;
    try std.testing.expectEqualStrings("users", upd.table);
    try std.testing.expectEqual(@as(usize, 1), upd.assignments.len);
    try std.testing.expect(upd.where != null);
}

test "parse UPDATE multiple assignments" {
    var r = try testParseWithArena("UPDATE t SET a = 1, b = 2, c = 3");
    defer r.deinit();
    try std.testing.expectEqual(@as(usize, 3), r.stmt.update.assignments.len);
}

// ── DELETE tests ─────────────────────────

test "parse DELETE" {
    var r = try testParseWithArena("DELETE FROM users WHERE id = 1");
    defer r.deinit();
    try std.testing.expectEqualStrings("users", r.stmt.delete.table);
    try std.testing.expect(r.stmt.delete.where != null);
}

test "parse DELETE without WHERE" {
    var r = try testParseWithArena("DELETE FROM users");
    defer r.deinit();
    try std.testing.expect(r.stmt.delete.where == null);
}

// ── CREATE TABLE tests ───────────────────────

test "parse CREATE TABLE" {
    var r = try testParseWithArena(
        \\CREATE TABLE users (
        \\  id INTEGER PRIMARY KEY AUTOINCREMENT,
        \\  name TEXT NOT NULL,
        \\  email TEXT UNIQUE
        \\)
    );
    defer r.deinit();
    const ct = r.stmt.create_table;
    try std.testing.expectEqualStrings("users", ct.name);
    try std.testing.expectEqual(@as(usize, 3), ct.columns.len);
    try std.testing.expect(!ct.if_not_exists);
    try std.testing.expectEqualStrings("id", ct.columns[0].name);
    try std.testing.expectEqual(ast.DataType.type_integer, ct.columns[0].data_type.?);
    try std.testing.expect(ct.columns[0].constraints[0].rule.primary_key.autoincrement);
    try std.testing.expect(ct.columns[1].constraints[0].rule == .not_null);
}

test "parse CREATE TABLE IF NOT EXISTS" {
    var r = try testParseWithArena("CREATE TABLE IF NOT EXISTS t (id INTEGER)");
    defer r.deinit();
    try std.testing.expect(r.stmt.create_table.if_not_exists);
}

test "parse CREATE TABLE with table constraints" {
    var r = try testParseWithArena(
        \\CREATE TABLE t (
        \\  a INTEGER,
        \\  b INTEGER,
        \\  PRIMARY KEY (a, b)
        \\)
    );
    defer r.deinit();
    const ct = r.stmt.create_table;
    try std.testing.expectEqual(@as(usize, 2), ct.columns.len);
    try std.testing.expectEqual(@as(usize, 1), ct.table_constraints.len);
    try std.testing.expectEqual(2, ct.table_constraints[0].rule.primary_key.columns.len);
}

test "parse CREATE TABLE WITHOUT ROWID" {
    var r = try testParseWithArena("CREATE TABLE t (id INTEGER PRIMARY KEY) WITHOUT ROWID");
    defer r.deinit();
    try std.testing.expect(r.stmt.create_table.without_rowid);
}

test "parse CREATE TABLE STRICT" {
    var r = try testParseWithArena("CREATE TABLE t (id INTEGER PRIMARY KEY) STRICT");
    defer r.deinit();
    try std.testing.expect(r.stmt.create_table.strict);
}

test "parse CREATE TABLE with DEFAULT" {
    var r = try testParseWithArena("CREATE TABLE t (x INTEGER DEFAULT 0)");
    defer r.deinit();
    try std.testing.expect(r.stmt.create_table.columns[0].constraints[0].rule == .default);
}

test "parse CREATE TABLE with FOREIGN KEY" {
    var r = try testParseWithArena(
        \\CREATE TABLE orders (
        \\  id INTEGER PRIMARY KEY,
        \\  user_id INTEGER REFERENCES users(id) ON DELETE CASCADE
        \\)
    );
    defer r.deinit();
    const ct = r.stmt.create_table;
    const fk = ct.columns[1].constraints[0].rule.foreign_key;
    try std.testing.expectEqualStrings("users", fk.table);
    try std.testing.expectEqualStrings("id", fk.columns[0]);
    try std.testing.expectEqual(ast.ForeignKeyAction.cascade, fk.on_delete);
    try std.testing.expectEqual(ast.ForeignKeyAction.no_action, fk.on_update);
}

// ── DROP tests ──────────────────────────

test "parse DROP TABLE" {
    var r = try testParseWithArena("DROP TABLE users");
    defer r.deinit();
    try std.testing.expectEqualStrings("users", r.stmt.drop_table.names[0]);
    try std.testing.expect(!r.stmt.drop_table.if_exists);
}

test "parse DROP TABLE IF EXISTS" {
    var r = try testParseWithArena("DROP TABLE IF EXISTS users");
    defer r.deinit();
    try std.testing.expect(r.stmt.drop_table.if_exists);
}

test "parse DROP INDEX" {
    var r = try testParseWithArena("DROP INDEX idx_name");
    defer r.deinit();
    try std.testing.expectEqualStrings("idx_name", r.stmt.drop_index.names[0]);
}

// ── CREATE INDEX tests ───────────────────────

test "parse CREATE INDEX" {
    var r = try testParseWithArena("CREATE INDEX idx_email ON users (email)");
    defer r.deinit();
    const ci = r.stmt.create_index;
    try std.testing.expectEqualStrings("idx_email", ci.name);
    try std.testing.expectEqualStrings("users", ci.table);
    try std.testing.expect(!ci.unique);
}

test "parse CREATE UNIQUE INDEX" {
    var r = try testParseWithArena("CREATE UNIQUE INDEX idx_u ON t (a, b DESC)");
    defer r.deinit();
    const ci = r.stmt.create_index;
    try std.testing.expect(ci.unique);
    try std.testing.expectEqual(@as(usize, 2), ci.columns.len);
    try std.testing.expectEqual(ast.OrderDirection.desc, ci.columns[1].direction);
}

test "parse CREATE INDEX with INCLUDE clause" {
    var r = try testParseWithArena(
        "CREATE INDEX idx_name ON users (name) INCLUDE (email, created_at)",
    );
    defer r.deinit();
    const ci = r.stmt.create_index;
    try std.testing.expectEqualStrings("idx_name", ci.name);
    try std.testing.expectEqualStrings("users", ci.table);
    try std.testing.expectEqual(@as(usize, 1), ci.columns.len);
    try std.testing.expectEqual(@as(usize, 2), ci.included_columns.len);
    try std.testing.expectEqualStrings("email", ci.included_columns[0]);
    try std.testing.expectEqualStrings("created_at", ci.included_columns[1]);
}

test "parse CREATE UNIQUE INDEX with INCLUDE clause" {
    var r = try testParseWithArena(
        "CREATE UNIQUE INDEX idx_user_email ON users (email) INCLUDE (name)",
    );
    defer r.deinit();
    const ci = r.stmt.create_index;
    try std.testing.expect(ci.unique);
    try std.testing.expectEqual(@as(usize, 1), ci.columns.len);
    try std.testing.expectEqual(@as(usize, 1), ci.included_columns.len);
    try std.testing.expectEqualStrings("name", ci.included_columns[0]);
}

test "parse CREATE INDEX INCLUDE with multiple columns" {
    var r = try testParseWithArena(
        "CREATE INDEX idx_composite ON orders (user_id, created_at DESC) INCLUDE (total, " ++
            "status, notes)",
    );
    defer r.deinit();
    const ci = r.stmt.create_index;
    try std.testing.expectEqual(@as(usize, 2), ci.columns.len);
    try std.testing.expectEqual(@as(usize, 3), ci.included_columns.len);
    try std.testing.expectEqualStrings("total", ci.included_columns[0]);
    try std.testing.expectEqualStrings("status", ci.included_columns[1]);
    try std.testing.expectEqualStrings("notes", ci.included_columns[2]);
}

test "parse CREATE INDEX with empty INCLUDE should fail" {
    const r = testParseWithArena("CREATE INDEX idx_bad ON users (name) INCLUDE ()");
    try std.testing.expectError(error.ParseFailed, r);
}

test "a column of an index can stand in INCLUDE too" {
    var r = try testParseWithArena("CREATE INDEX idx_dup ON users (name) INCLUDE (name, email)");
    defer r.deinit();
    const create = r.stmt.create_index;
    try std.testing.expectEqual(1, create.columns.len);
    try std.testing.expectEqual(2, create.included_columns.len);
}

// ── CREATE INDEX CONCURRENTLY tests ───────────────────

test "parse CREATE INDEX CONCURRENTLY" {
    var r = try testParseWithArena("CREATE INDEX CONCURRENTLY idx_email ON users (email)");
    defer r.deinit();
    const ci = r.stmt.create_index;
    try std.testing.expectEqualStrings("idx_email", ci.name);
    try std.testing.expectEqualStrings("users", ci.table);
    try std.testing.expect(!ci.unique);
    try std.testing.expect(ci.concurrently);
}

test "parse CREATE UNIQUE INDEX CONCURRENTLY" {
    var r = try testParseWithArena("CREATE UNIQUE INDEX CONCURRENTLY idx_u ON t (a)");
    defer r.deinit();
    const ci = r.stmt.create_index;
    try std.testing.expect(ci.unique);
    try std.testing.expect(ci.concurrently);
}

test "parse CREATE INDEX CONCURRENTLY with multiple columns" {
    var r = try testParseWithArena(
        "CREATE INDEX CONCURRENTLY idx_composite ON orders (user_id, created_at DESC)",
    );
    defer r.deinit();
    const ci = r.stmt.create_index;
    try std.testing.expect(ci.concurrently);
    try std.testing.expectEqual(@as(usize, 2), ci.columns.len);
}

test "parse CREATE INDEX CONCURRENTLY IF NOT EXISTS" {
    var r = try testParseWithArena("CREATE INDEX CONCURRENTLY IF NOT EXISTS idx ON t (col)");
    defer r.deinit();
    const ci = r.stmt.create_index;
    try std.testing.expect(ci.concurrently);
    try std.testing.expect(ci.if_not_exists);
}

test "parse CREATE INDEX CONCURRENTLY with USING clause" {
    var r = try testParseWithArena(
        "CREATE INDEX CONCURRENTLY idx_hash ON users (email) USING hash",
    );
    defer r.deinit();
    const ci = r.stmt.create_index;
    try std.testing.expect(ci.concurrently);
    try std.testing.expectEqualStrings("hash", ci.index_type.?);
}

test "parse CREATE INDEX CONCURRENTLY with INCLUDE clause" {
    var r = try testParseWithArena(
        "CREATE INDEX CONCURRENTLY idx_name ON users (name) INCLUDE (email)",
    );
    defer r.deinit();
    const ci = r.stmt.create_index;
    try std.testing.expect(ci.concurrently);
    try std.testing.expectEqual(@as(usize, 1), ci.columns.len);
    try std.testing.expectEqual(@as(usize, 1), ci.included_columns.len);
}

test "parse CREATE UNIQUE INDEX CONCURRENTLY with INCLUDE and USING" {
    var r = try testParseWithArena(
        "CREATE UNIQUE INDEX CONCURRENTLY idx_u ON users (email) INCLUDE (name) USING btree",
    );
    defer r.deinit();
    const ci = r.stmt.create_index;
    try std.testing.expect(ci.unique);
    try std.testing.expect(ci.concurrently);
    try std.testing.expectEqualStrings("btree", ci.index_type.?);
    try std.testing.expectEqual(@as(usize, 1), ci.included_columns.len);
}

test "parse CREATE INDEX without CONCURRENTLY flag is false" {
    var r = try testParseWithArena("CREATE INDEX idx_email ON users (email)");
    defer r.deinit();
    const ci = r.stmt.create_index;
    try std.testing.expect(!ci.concurrently);
}

test "parse CREATE INDEX CONCURRENTLY with btree type" {
    var r = try testParseWithArena("CREATE INDEX CONCURRENTLY idx_btree ON t (col) USING btree");
    defer r.deinit();
    const ci = r.stmt.create_index;
    try std.testing.expect(ci.concurrently);
    try std.testing.expectEqualStrings("btree", ci.index_type.?);
}

// ── Transaction tests ────────────────────────

test "parse BEGIN" {
    var r = try testParseWithArena("BEGIN");
    defer r.deinit();
    try std.testing.expectEqual(ast.TransactionMode.deferred, r.stmt.transaction.begin.mode);
}

test "parse BEGIN IMMEDIATE" {
    var r = try testParseWithArena("BEGIN IMMEDIATE TRANSACTION");
    defer r.deinit();
    try std.testing.expectEqual(ast.TransactionMode.immediate, r.stmt.transaction.begin.mode);
}

test "parse COMMIT" {
    var r = try testParseWithArena("COMMIT");
    defer r.deinit();
    try std.testing.expect(r.stmt.transaction == .commit);
}

test "parse ROLLBACK" {
    var r = try testParseWithArena("ROLLBACK");
    defer r.deinit();
    try std.testing.expect(r.stmt.transaction.rollback.savepoint == null);
}

test "parse ROLLBACK TO SAVEPOINT" {
    var r = try testParseWithArena("ROLLBACK TO SAVEPOINT sp1");
    defer r.deinit();
    try std.testing.expectEqualStrings("sp1", r.stmt.transaction.rollback.savepoint.?);
}

test "parse SAVEPOINT" {
    var r = try testParseWithArena("SAVEPOINT sp1");
    defer r.deinit();
    try std.testing.expectEqualStrings("sp1", r.stmt.transaction.savepoint);
}

test "parse RELEASE" {
    var r = try testParseWithArena("RELEASE SAVEPOINT sp1");
    defer r.deinit();
    try std.testing.expectEqualStrings("sp1", r.stmt.transaction.release);
}

// ── Expression tests ────────────────────────

test "parse arithmetic precedence" {
    var r = try testParseWithArena("SELECT 1 + 2 * 3");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    const add = expr.binary_op;
    try std.testing.expectEqual(ast.BinaryOp.add, add.op);
    try std.testing.expectEqual(@as(i64, 1), add.left.integer_literal);
    try std.testing.expectEqual(ast.BinaryOp.multiply, add.right.binary_op.op);
}

test "parse comparison with AND/OR precedence" {
    var r = try testParseWithArena("SELECT * FROM t WHERE a = 1 OR b = 2 AND c = 3");
    defer r.deinit();
    // AND > OR, so: a = 1 OR (b = 2 AND c = 3)
    try std.testing.expectEqual(ast.BinaryOp.@"or", r.stmt.select.where.?.binary_op.op);
}

test "parse BETWEEN" {
    var r = try testParseWithArena("SELECT * FROM t WHERE x BETWEEN 1 AND 10");
    defer r.deinit();
    try std.testing.expect(r.stmt.select.where.?.* == .between);
    try std.testing.expect(!r.stmt.select.where.?.between.negated);
}

test "parse NOT BETWEEN" {
    var r = try testParseWithArena("SELECT * FROM t WHERE x NOT BETWEEN 1 AND 10");
    defer r.deinit();
    try std.testing.expect(r.stmt.select.where.?.between.negated);
}

test "parse IN list" {
    var r = try testParseWithArena("SELECT * FROM t WHERE id IN (1, 2, 3)");
    defer r.deinit();
    const w = r.stmt.select.where.?;
    try std.testing.expect(w.* == .in_list);
    try std.testing.expectEqual(@as(usize, 3), w.in_list.list.len);
}

test "parse IS NULL" {
    var r = try testParseWithArena("SELECT * FROM t WHERE x IS NULL");
    defer r.deinit();
    try std.testing.expect(r.stmt.select.where.?.* == .is_null);
    try std.testing.expect(!r.stmt.select.where.?.is_null.negated);
}

test "parse IS NOT NULL" {
    var r = try testParseWithArena("SELECT * FROM t WHERE x IS NOT NULL");
    defer r.deinit();
    try std.testing.expect(r.stmt.select.where.?.is_null.negated);
}

test "parse LIKE" {
    var r = try testParseWithArena("SELECT * FROM t WHERE name LIKE '%alice%'");
    defer r.deinit();
    try std.testing.expect(r.stmt.select.where.?.* == .like);
    try std.testing.expectEqualStrings(
        "%alice%",
        r.stmt.select.where.?.like.pattern.string_literal,
    );
}

test "parse NOT LIKE" {
    var r = try testParseWithArena("SELECT * FROM t WHERE name NOT LIKE 'test%'");
    defer r.deinit();
    try std.testing.expect(r.stmt.select.where.?.like.negated);
}

test "parse CASE expression" {
    var r = try testParseWithArena(
        "SELECT CASE WHEN x > 0 THEN 'positive' ELSE 'negative' END FROM t",
    );
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .case_expr);
    try std.testing.expectEqual(@as(usize, 1), expr.case_expr.when_clauses.len);
    try std.testing.expect(expr.case_expr.else_expr != null);
}

test "parse CAST" {
    var r = try testParseWithArena("SELECT CAST(x AS INTEGER) FROM t");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .cast);
    try std.testing.expectEqual(ast.DataType.type_integer, expr.cast.target_type);
}

test "parse function call COUNT(*)" {
    var r = try testParseWithArena("SELECT COUNT(*) FROM t");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .function_call);
    try std.testing.expectEqualStrings("count", expr.function_call.name);
}

test "parse COUNT DISTINCT" {
    var r = try testParseWithArena("SELECT COUNT(DISTINCT name) FROM t");
    defer r.deinit();
    try std.testing.expect(r.stmt.select.columns[0].expr.value.function_call.distinct);
}

test "parse negative number" {
    var r = try testParseWithArena("SELECT -42");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expectEqual(ast.UnaryOp.negate, expr.unary_op.op);
    try std.testing.expectEqual(@as(i64, 42), expr.unary_op.operand.integer_literal);
}

test "parse string literal" {
    var r = try testParseWithArena("SELECT 'hello world'");
    defer r.deinit();
    try std.testing.expectEqualStrings(
        "hello world",
        r.stmt.select.columns[0].expr.value.string_literal,
    );
}

test "parse boolean literals" {
    var r = try testParseWithArena("SELECT TRUE, FALSE");
    defer r.deinit();
    try std.testing.expect(r.stmt.select.columns[0].expr.value.boolean_literal);
    try std.testing.expect(!r.stmt.select.columns[1].expr.value.boolean_literal);
}

test "parse NULL literal" {
    var r = try testParseWithArena("SELECT NULL");
    defer r.deinit();
    try std.testing.expect(r.stmt.select.columns[0].expr.value.* == .null_literal);
}

test "parse parenthesized expression" {
    var r = try testParseWithArena("SELECT (1 + 2) * 3");
    defer r.deinit();
    const mul = r.stmt.select.columns[0].expr.value.binary_op;
    try std.testing.expectEqual(ast.BinaryOp.multiply, mul.op);
    try std.testing.expect(mul.left.* == .paren);
}

test "parse qualified column reference" {
    var r = try testParseWithArena("SELECT t.id FROM t");
    defer r.deinit();
    const col = r.stmt.select.columns[0].expr.value.column_ref;
    try std.testing.expectEqualStrings("id", col.name);
    try std.testing.expectEqualStrings("t", col.prefix.?);
}

test "parse EXPLAIN" {
    var r = try testParseWithArena("EXPLAIN SELECT * FROM t");
    defer r.deinit();
    try std.testing.expect(r.stmt == .explain);
    try std.testing.expect(r.stmt.explain.stmt.* == .select);
    try std.testing.expect(!r.stmt.explain.options.analyze);
}

test "parse EXPLAIN ANALYZE" {
    var r = try testParseWithArena("EXPLAIN ANALYZE SELECT * FROM t");
    defer r.deinit();
    try std.testing.expect(r.stmt == .explain);
    try std.testing.expect(r.stmt.explain.stmt.* == .select);
    try std.testing.expect(r.stmt.explain.options.analyze);
}

test "parse EXPLAIN ANALYZE INSERT" {
    var r = try testParseWithArena("EXPLAIN ANALYZE INSERT INTO users (name) VALUES ('Alice')");
    defer r.deinit();
    try std.testing.expect(r.stmt == .explain);
    try std.testing.expect(r.stmt.explain.stmt.* == .insert);
    try std.testing.expect(r.stmt.explain.options.analyze);
}

test "parse multiple statements" {
    var ast_arena = ast.AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();
    var p = try Parser.init(std.testing.allocator, "SELECT 1; SELECT 2;", &ast_arena);
    defer p.deinit();

    try std.testing.expect((try p.parseStatement()) != null);
    try std.testing.expect((try p.parseStatement()) != null);
    try std.testing.expect((try p.parseStatement()) == null);
}

test "parse error on invalid input" {
    var ast_arena = ast.AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();
    var p = try Parser.init(std.testing.allocator, "FOOBAR", &ast_arena);
    defer p.deinit();

    const result = p.parseStatement();
    try std.testing.expect(result == error.ParseFailed);
    try std.testing.expect(p.errors.items.len > 0);
}

test "parse NOT IN" {
    var r = try testParseWithArena("SELECT * FROM t WHERE x NOT IN (1, 2)");
    defer r.deinit();
    try std.testing.expect(r.stmt.select.where.?.in_list.negated);
}

test "parse multiple JOINs" {
    var r = try testParseWithArena(
        "SELECT * FROM a JOIN b ON a.id = b.a_id LEFT JOIN c ON b.id = c.b_id",
    );
    defer r.deinit();
    try std.testing.expectEqual(@as(usize, 2), r.stmt.select.joins.len);
    try std.testing.expectEqual(ast.JoinType.inner, r.stmt.select.joins[0].join_type);
    try std.testing.expectEqual(ast.JoinType.left, r.stmt.select.joins[1].join_type);
}

test "parse nested function calls" {
    var r = try testParseWithArena("SELECT MAX(ABS(x)) FROM t");
    defer r.deinit();
    const outer = r.stmt.select.columns[0].expr.value.function_call;
    try std.testing.expectEqualStrings("max", outer.name);
    const inner = outer.args[0].function_call;
    try std.testing.expectEqualStrings("abs", inner.name);
}

// ── Stabilization: Parser Error & Edge Case Tests ──────────────

test "parse error on empty string" {
    var ast_arena = ast.AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();
    var p = try Parser.init(std.testing.allocator, "", &ast_arena);
    defer p.deinit();
    const result = try p.parseStatement();
    try std.testing.expect(result == null);
}

test "parse error on just semicolons" {
    var ast_arena = ast.AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();
    var p = try Parser.init(std.testing.allocator, ";;;", &ast_arena);
    defer p.deinit();
    // Should return null (no statement to parse) or succeed silently
    const result = try p.parseStatement();
    try std.testing.expect(result == null);
}

test "parse error on incomplete SELECT" {
    var ast_arena = ast.AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();
    var p = try Parser.init(std.testing.allocator, "SELECT 1 FROM", &ast_arena);
    defer p.deinit();
    const result = p.parseStatement();
    try std.testing.expect(result == error.ParseFailed);
    try std.testing.expect(p.errors.items.len > 0);
}

test "parse error on incomplete INSERT" {
    var ast_arena = ast.AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();
    var p = try Parser.init(std.testing.allocator, "INSERT INTO", &ast_arena);
    defer p.deinit();
    const result = p.parseStatement();
    try std.testing.expect(result == error.ParseFailed);
    try std.testing.expect(p.errors.items.len > 0);
}

test "parse error on incomplete CREATE TABLE" {
    var ast_arena = ast.AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();
    var p = try Parser.init(std.testing.allocator, "CREATE TABLE", &ast_arena);
    defer p.deinit();
    const result = p.parseStatement();
    try std.testing.expect(result == error.ParseFailed);
}

test "parse error on missing closing parenthesis" {
    var ast_arena = ast.AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();
    var p = try Parser.init(std.testing.allocator, "SELECT (1 + 2", &ast_arena);
    defer p.deinit();
    const result = p.parseStatement();
    try std.testing.expect(result == error.ParseFailed);
}

test "parse deeply nested parentheses" {
    var r = try testParseWithArena("SELECT ((((1 + 2)))) FROM t");
    defer r.deinit();
    try std.testing.expectEqual(@as(usize, 1), r.stmt.select.columns.len);
}

test "parse SELECT with all clause types combined" {
    var r = try testParseWithArena(
        "SELECT DISTINCT a, COUNT(b) FROM t1 INNER JOIN t2 ON t1.id = t2.fk WHERE a > 5 " ++
            "GROUP BY a HAVING COUNT(b) > 1 ORDER BY a DESC LIMIT 10 OFFSET 20",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expect(sel.distinct);
    try std.testing.expect(sel.where != null);
    try std.testing.expect(sel.group_by.len > 0);
    try std.testing.expect(sel.having != null);
    try std.testing.expect(sel.order_by.len > 0);
    try std.testing.expect(sel.limit != null);
    try std.testing.expect(sel.offset != null);
    try std.testing.expectEqual(@as(usize, 1), sel.joins.len);
}

test "parse keyword as table alias" {
    // Common pattern: using a keyword as an alias
    var r = try testParseWithArena("SELECT t.name FROM users t");
    defer r.deinit();
    try std.testing.expect(r.stmt.select.from.?.table_name.alias != null);
    try std.testing.expectEqualStrings("t", r.stmt.select.from.?.table_name.alias.?);
}

test "parse multiple column aliases" {
    var r = try testParseWithArena("SELECT a AS x, b AS y, c AS z FROM t");
    defer r.deinit();
    const cols = r.stmt.select.columns;
    try std.testing.expectEqual(@as(usize, 3), cols.len);
    try std.testing.expectEqualStrings("x", cols[0].expr.alias.?);
    try std.testing.expectEqualStrings("y", cols[1].expr.alias.?);
    try std.testing.expectEqualStrings("z", cols[2].expr.alias.?);
}

test "parse CREATE TABLE with multiple constraints" {
    var r = try testParseWithArena(
        "CREATE TABLE orders (id INTEGER PRIMARY KEY NOT NULL, customer_id INTEGER NOT NULL, " ++
            "amount REAL DEFAULT 0.0, status TEXT DEFAULT 'pending')",
    );
    defer r.deinit();
    const create = r.stmt.create_table;
    try std.testing.expectEqual(@as(usize, 4), create.columns.len);
    try std.testing.expectEqualStrings("orders", create.name);
}

test "parse INSERT with many rows" {
    var r = try testParseWithArena(
        "INSERT INTO t VALUES (1, 'a'), (2, 'b'), (3, 'c'), (4, 'd')",
    );
    defer r.deinit();
    try std.testing.expectEqual(@as(usize, 4), r.stmt.insert.values.len);
}

test "parse UPDATE with multiple SET assignments" {
    var r = try testParseWithArena(
        "UPDATE users SET name = 'Alice', age = 30, active = TRUE WHERE id = 1",
    );
    defer r.deinit();
    try std.testing.expectEqual(@as(usize, 3), r.stmt.update.assignments.len);
    try std.testing.expect(r.stmt.update.where != null);
}

test "parse complex WHERE with mixed operators" {
    var r = try testParseWithArena(
        "SELECT * FROM t WHERE (a > 1 AND b < 10) OR (c = 'x' AND d IS NOT NULL)",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt.select.where != null);
    // The top-level expression should be an OR
    try std.testing.expect(r.stmt.select.where.?.binary_op.op == .@"or");
}

// ── CTE (WITH ... AS) tests ──────────────────────

test "parse simple CTE" {
    var r = try testParseWithArena(
        "WITH cte AS (SELECT 1) SELECT * FROM cte",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 1), sel.with.queries.len);
    try std.testing.expectEqualStrings("cte", sel.with.queries[0].name);
    try std.testing.expect(!sel.with.is_recursive);
    try std.testing.expectEqual(@as(usize, 0), sel.with.queries[0].column_names.len);
    // Main query references CTE
    try std.testing.expectEqualStrings("cte", sel.from.?.table_name.name);
}

test "parse CTE with column aliases" {
    var r = try testParseWithArena(
        "WITH cte(x, y) AS (SELECT 1, 2) SELECT x, y FROM cte",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 1), sel.with.queries.len);
    try std.testing.expectEqualStrings("cte", sel.with.queries[0].name);
    try std.testing.expectEqual(@as(usize, 2), sel.with.queries[0].column_names.len);
    try std.testing.expectEqualStrings("x", sel.with.queries[0].column_names[0]);
    try std.testing.expectEqualStrings("y", sel.with.queries[0].column_names[1]);
}

test "parse multiple CTEs" {
    var r = try testParseWithArena(
        "WITH a AS (SELECT 1), b AS (SELECT 2) SELECT * FROM a, b",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 2), sel.with.queries.len);
    try std.testing.expectEqualStrings("a", sel.with.queries[0].name);
    try std.testing.expectEqualStrings("b", sel.with.queries[1].name);
    try std.testing.expect(!sel.with.is_recursive);
}

test "parse WITH RECURSIVE flag" {
    // RECURSIVE flag is parsed even without actual recursion (UNION ALL support is separate)
    var r = try testParseWithArena(
        "WITH RECURSIVE cnt(x) AS (SELECT 1) SELECT x FROM cnt",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expect(sel.with.is_recursive);
    try std.testing.expectEqual(@as(usize, 1), sel.with.queries.len);
    try std.testing.expectEqualStrings("cnt", sel.with.queries[0].name);
    try std.testing.expectEqual(@as(usize, 1), sel.with.queries[0].column_names.len);
    try std.testing.expectEqualStrings("x", sel.with.queries[0].column_names[0]);
}

test "parse CTE without FROM" {
    var r = try testParseWithArena(
        "WITH vals AS (SELECT 42) SELECT * FROM vals",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 1), sel.with.queries.len);
    // CTE inner select has no FROM
    try std.testing.expect(sel.with.queries[0].body.select.from == null);
}

// ── Set operation tests ───────────────────────

test "parse UNION" {
    var r = try testParseWithArena(
        "SELECT id FROM users UNION SELECT id FROM orders",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expectEqualStrings("users", sel.from.?.table_name.name);
    try std.testing.expect(sel.set_operation != null);
    try std.testing.expectEqual(ast.SetOpType.@"union", sel.set_operation.?.op);
    try std.testing.expectEqualStrings("orders", sel.set_operation.?.right.from.?.table_name.name);
}

test "parse UNION ALL" {
    var r = try testParseWithArena(
        "SELECT id FROM t1 UNION ALL SELECT id FROM t2",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expect(sel.set_operation != null);
    try std.testing.expectEqual(ast.SetOpType.union_all, sel.set_operation.?.op);
}

test "parse INTERSECT" {
    var r = try testParseWithArena(
        "SELECT id FROM t1 INTERSECT SELECT id FROM t2",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expect(sel.set_operation != null);
    try std.testing.expectEqual(ast.SetOpType.intersect, sel.set_operation.?.op);
}

test "parse EXCEPT" {
    var r = try testParseWithArena(
        "SELECT id FROM t1 EXCEPT SELECT id FROM t2",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expect(sel.set_operation != null);
    try std.testing.expectEqual(ast.SetOpType.except, sel.set_operation.?.op);
}

test "parse chained set operations" {
    var r = try testParseWithArena(
        "SELECT id FROM t1 UNION SELECT id FROM t2 INTERSECT SELECT id FROM t3",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    // First op: UNION
    try std.testing.expect(sel.set_operation != null);
    try std.testing.expectEqual(ast.SetOpType.@"union", sel.set_operation.?.op);
    // The right side of UNION has an INTERSECT chain
    const right = sel.set_operation.?.right;
    try std.testing.expect(right.set_operation != null);
    try std.testing.expectEqual(ast.SetOpType.intersect, right.set_operation.?.op);
    try std.testing.expectEqualStrings("t3", right.set_operation.?.right.from.?.table_name.name);
}

test "parse LIMIT, OFFSET, FETCH and FOR UPDATE in every order" {
    const texts = [_][]const u8{
        "SELECT * FROM t LIMIT 2 OFFSET 3 FOR UPDATE SKIP LOCKED",
        "SELECT * FROM t OFFSET 3 LIMIT 2 FOR UPDATE SKIP LOCKED",
        "SELECT * FROM t OFFSET 3 ROWS FETCH FIRST 2 ROWS ONLY FOR UPDATE SKIP LOCKED",
        "SELECT * FROM t FOR UPDATE SKIP LOCKED LIMIT 2 OFFSET 3;",
        "SELECT * FROM t OFFSET 3 FOR UPDATE SKIP LOCKED FETCH NEXT 2 ROW ONLY",
    };
    for (texts) |text| {
        var r = try testParseWithArena(text);
        defer r.deinit();
        const select = r.stmt.select;
        try std.testing.expectEqual(2, select.limit.?.integer_literal);
        try std.testing.expectEqual(3, select.offset.?.integer_literal);
        try std.testing.expectEqual(1, select.locking_clauses.len);
    }
}

test "parse set operation with ORDER BY and LIMIT" {
    var r = try testParseWithArena(
        "SELECT id FROM t1 UNION ALL SELECT id FROM t2 ORDER BY id LIMIT 10",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expect(sel.set_operation != null);
    try std.testing.expectEqual(ast.SetOpType.union_all, sel.set_operation.?.op);
    // ORDER BY and LIMIT belong to the outer (left) statement
    try std.testing.expectEqual(@as(usize, 1), sel.order_by.len);
    try std.testing.expect(sel.limit != null);
}

test "parse set operation with WHERE on both sides" {
    var r = try testParseWithArena(
        "SELECT id FROM t1 WHERE id > 5 UNION SELECT id FROM t2 WHERE id < 10",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expect(sel.where != null);
    try std.testing.expect(sel.set_operation != null);
    try std.testing.expect(sel.set_operation.?.right.where != null);
}

test "parse set operation with CTE" {
    var r = try testParseWithArena(
        "WITH cte AS (SELECT 1) SELECT * FROM cte UNION SELECT * FROM cte",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 1), sel.with.queries.len);
    try std.testing.expect(sel.set_operation != null);
}

// ── CREATE VIEW / DROP VIEW tests ────────────────────

test "parse CREATE VIEW" {
    var r = try testParseWithArena("CREATE VIEW user_names AS SELECT id, name FROM users");
    defer r.deinit();
    const cv = r.stmt.create_view;
    try std.testing.expectEqualStrings("user_names", cv.name);
    try std.testing.expect(!cv.or_replace);
    try std.testing.expect(!cv.if_not_exists);
    try std.testing.expectEqual(@as(usize, 0), cv.column_names.len);
    try std.testing.expectEqual(@as(usize, 2), cv.select.columns.len);
}

test "parse CREATE OR REPLACE VIEW" {
    var r = try testParseWithArena("CREATE OR REPLACE VIEW v AS SELECT 1");
    defer r.deinit();
    const cv = r.stmt.create_view;
    try std.testing.expectEqualStrings("v", cv.name);
    try std.testing.expect(cv.or_replace);
    try std.testing.expect(!cv.if_not_exists);
}

test "parse CREATE VIEW IF NOT EXISTS" {
    var r = try testParseWithArena("CREATE VIEW IF NOT EXISTS v AS SELECT 1");
    defer r.deinit();
    const cv = r.stmt.create_view;
    try std.testing.expectEqualStrings("v", cv.name);
    try std.testing.expect(!cv.or_replace);
    try std.testing.expect(cv.if_not_exists);
}

test "parse CREATE VIEW with column aliases" {
    var r = try testParseWithArena("CREATE VIEW v (a, b, c) AS SELECT x, y, z FROM t");
    defer r.deinit();
    const cv = r.stmt.create_view;
    try std.testing.expectEqualStrings("v", cv.name);
    try std.testing.expectEqual(@as(usize, 3), cv.column_names.len);
    try std.testing.expectEqualStrings("a", cv.column_names[0]);
    try std.testing.expectEqualStrings("b", cv.column_names[1]);
    try std.testing.expectEqualStrings("c", cv.column_names[2]);
    try std.testing.expectEqual(@as(usize, 3), cv.select.columns.len);
}

test "parse CREATE VIEW with complex SELECT" {
    var r = try testParseWithArena(
        "CREATE VIEW active_users AS SELECT id, name FROM users WHERE active = 1 ORDER BY name",
    );
    defer r.deinit();
    const cv = r.stmt.create_view;
    try std.testing.expectEqualStrings("active_users", cv.name);
    try std.testing.expect(cv.select.where != null);
    try std.testing.expectEqual(@as(usize, 1), cv.select.order_by.len);
}

test "parse DROP VIEW" {
    var r = try testParseWithArena("DROP VIEW my_view");
    defer r.deinit();
    const dv = r.stmt.drop_view;
    try std.testing.expectEqualStrings("my_view", dv.names[0]);
    try std.testing.expect(!dv.if_exists);
}

test "parse DROP VIEW IF EXISTS" {
    var r = try testParseWithArena("DROP VIEW IF EXISTS my_view");
    defer r.deinit();
    const dv = r.stmt.drop_view;
    try std.testing.expectEqualStrings("my_view", dv.names[0]);
    try std.testing.expect(dv.if_exists);
}

test "parse CREATE VIEW WITH CHECK OPTION (default cascaded)" {
    var r = try testParseWithArena(
        "CREATE VIEW v AS SELECT * FROM t WHERE x > 0 WITH CHECK OPTION",
    );
    defer r.deinit();
    const cv = r.stmt.create_view;
    try std.testing.expectEqualStrings("v", cv.name);
    try std.testing.expectEqual(ast.CheckOption.cascaded, cv.options.check);
    try std.testing.expect(cv.select.where != null);
}

test "parse CREATE VIEW WITH LOCAL CHECK OPTION" {
    var r = try testParseWithArena("CREATE VIEW v AS SELECT id FROM t WITH LOCAL CHECK OPTION");
    defer r.deinit();
    const cv = r.stmt.create_view;
    try std.testing.expectEqual(ast.CheckOption.local, cv.options.check);
}

test "parse CREATE VIEW WITH CASCADED CHECK OPTION" {
    var r = try testParseWithArena("CREATE VIEW v AS SELECT id FROM t WITH CASCADED CHECK OPTION");
    defer r.deinit();
    const cv = r.stmt.create_view;
    try std.testing.expectEqual(ast.CheckOption.cascaded, cv.options.check);
}

test "parse CREATE VIEW without CHECK OPTION" {
    var r = try testParseWithArena("CREATE VIEW v AS SELECT * FROM t");
    defer r.deinit();
    const cv = r.stmt.create_view;
    try std.testing.expectEqual(ast.CheckOption.none, cv.options.check);
}

// ── Window Function tests ──────────────────────

test "parse ROW_NUMBER() OVER (PARTITION BY dept ORDER BY salary DESC)" {
    var r = try testParseWithArena(
        "SELECT ROW_NUMBER() OVER (PARTITION BY dept ORDER BY salary DESC) FROM emp",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 1), sel.columns.len);
    const col_expr = sel.columns[0].expr.value;
    const wf = col_expr.window_function;
    try std.testing.expectEqualStrings("row_number", wf.name);
    try std.testing.expectEqual(@as(usize, 0), wf.args.len);
    try std.testing.expectEqual(@as(usize, 1), wf.partition_by.len);
    try std.testing.expectEqual(@as(usize, 1), wf.order_by.len);
    try std.testing.expectEqual(ast.OrderDirection.desc, wf.order_by[0].direction);
    try std.testing.expect(wf.frame == null);
}

test "parse SUM(x) OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)" {
    var r = try testParseWithArena(
        "SELECT SUM(x) OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) FROM t",
    );
    defer r.deinit();
    const wf = r.stmt.select.columns[0].expr.value.window_function;
    try std.testing.expectEqualStrings("sum", wf.name);
    try std.testing.expectEqual(@as(usize, 1), wf.args.len);
    try std.testing.expect(wf.frame != null);
    try std.testing.expectEqual(ast.WindowFrameMode.rows, wf.frame.?.mode);
    try std.testing.expectEqual(ast.WindowFrameBound.unbounded_preceding, wf.frame.?.start);
    try std.testing.expectEqual(ast.WindowFrameBound.current_row, wf.frame.?.end);
}

test "parse RANK() OVER (ORDER BY score)" {
    var r = try testParseWithArena("SELECT RANK() OVER (ORDER BY score) FROM t");
    defer r.deinit();
    const wf = r.stmt.select.columns[0].expr.value.window_function;
    try std.testing.expectEqualStrings("rank", wf.name);
    try std.testing.expectEqual(@as(usize, 0), wf.partition_by.len);
    try std.testing.expectEqual(@as(usize, 1), wf.order_by.len);
}

test "parse LAG(salary, 1) OVER (PARTITION BY dept ORDER BY id)" {
    var r = try testParseWithArena(
        "SELECT LAG(salary, 1) OVER (PARTITION BY dept ORDER BY id) FROM emp",
    );
    defer r.deinit();
    const wf = r.stmt.select.columns[0].expr.value.window_function;
    try std.testing.expectEqualStrings("lag", wf.name);
    try std.testing.expectEqual(@as(usize, 2), wf.args.len);
    try std.testing.expectEqual(@as(usize, 1), wf.partition_by.len);
}

test "parse ROWS BETWEEN N PRECEDING AND N FOLLOWING" {
    var r = try testParseWithArena(
        "SELECT AVG(val) OVER (ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING) FROM t",
    );
    defer r.deinit();
    const wf = r.stmt.select.columns[0].expr.value.window_function;
    const frame = wf.frame.?;
    try std.testing.expectEqual(ast.WindowFrameMode.rows, frame.mode);
    switch (frame.start) {
        .expr_preceding => |e| try std.testing.expectEqual(@as(i64, 2), e.integer_literal),
        else => return error.ParseFailed,
    }
    switch (frame.end) {
        .expr_following => |e| try std.testing.expectEqual(@as(i64, 2), e.integer_literal),
        else => return error.ParseFailed,
    }
}

test "parse RANGE UNBOUNDED PRECEDING (short form)" {
    var r = try testParseWithArena(
        "SELECT SUM(x) OVER (ORDER BY id RANGE UNBOUNDED PRECEDING) FROM t",
    );
    defer r.deinit();
    const wf = r.stmt.select.columns[0].expr.value.window_function;
    const frame = wf.frame.?;
    try std.testing.expectEqual(ast.WindowFrameMode.range, frame.mode);
    try std.testing.expectEqual(ast.WindowFrameBound.unbounded_preceding, frame.start);
    try std.testing.expectEqual(ast.WindowFrameBound.current_row, frame.end);
}

test "parse DENSE_RANK with empty OVER()" {
    var r = try testParseWithArena("SELECT DENSE_RANK() OVER () FROM t");
    defer r.deinit();
    const wf = r.stmt.select.columns[0].expr.value.window_function;
    try std.testing.expectEqualStrings("dense_rank", wf.name);
    try std.testing.expectEqual(@as(usize, 0), wf.partition_by.len);
    try std.testing.expectEqual(@as(usize, 0), wf.order_by.len);
    try std.testing.expect(wf.frame == null);
}

test "parse aggregate as window function: COUNT(*) OVER ()" {
    var r = try testParseWithArena("SELECT COUNT(*) OVER () FROM t");
    defer r.deinit();
    const wf = r.stmt.select.columns[0].expr.value.window_function;
    try std.testing.expectEqualStrings("count", wf.name);
    try std.testing.expectEqual(@as(usize, 1), wf.args.len);
}

test "parse multiple window functions in SELECT" {
    var r = try testParseWithArena(
        "SELECT ROW_NUMBER() OVER (ORDER BY id), RANK() OVER (ORDER BY score) FROM t",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 2), sel.columns.len);
    const wf1 = sel.columns[0].expr.value.window_function;
    const wf2 = sel.columns[1].expr.value.window_function;
    try std.testing.expectEqualStrings("row_number", wf1.name);
    try std.testing.expectEqualStrings("rank", wf2.name);
}

test "parse GROUPS frame mode" {
    var r = try testParseWithArena(
        "SELECT SUM(x) OVER (ORDER BY id GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING) FROM t",
    );
    defer r.deinit();
    const frame = r.stmt.select.columns[0].expr.value.window_function.frame.?;
    try std.testing.expectEqual(ast.WindowFrameMode.groups, frame.mode);
}

test "parse WINDOW clause with named window definition" {
    var r = try testParseWithArena(
        "SELECT ROW_NUMBER() OVER w FROM t WINDOW w AS (PARTITION BY dept ORDER BY salary DESC)",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    // Check window function references named window
    const wf = sel.columns[0].expr.value.window_function;
    try std.testing.expectEqualStrings("row_number", wf.name);
    try std.testing.expectEqualStrings("w", wf.window_name.?);
    try std.testing.expectEqual(@as(usize, 0), wf.partition_by.len);
    // Check window definition
    try std.testing.expectEqual(@as(usize, 1), sel.window_defs.len);
    try std.testing.expectEqualStrings("w", sel.window_defs[0].name);
    try std.testing.expectEqual(@as(usize, 1), sel.window_defs[0].partition_by.len);
    try std.testing.expectEqual(@as(usize, 1), sel.window_defs[0].order_by.len);
    try std.testing.expectEqual(ast.OrderDirection.desc, sel.window_defs[0].order_by[0].direction);
}

test "parse WINDOW clause with multiple named windows" {
    var r = try testParseWithArena(
        "SELECT ROW_NUMBER() OVER w1, SUM(x) OVER w2 FROM t WINDOW w1 AS (ORDER BY id), w2 " ++
            "AS (PARTITION BY dept)",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    // Two window functions referencing different named windows
    try std.testing.expectEqualStrings(
        "w1",
        sel.columns[0].expr.value.window_function.window_name.?,
    );
    try std.testing.expectEqualStrings(
        "w2",
        sel.columns[1].expr.value.window_function.window_name.?,
    );
    // Two window definitions
    try std.testing.expectEqual(@as(usize, 2), sel.window_defs.len);
    try std.testing.expectEqualStrings("w1", sel.window_defs[0].name);
    try std.testing.expectEqualStrings("w2", sel.window_defs[1].name);
}

test "parse WINDOW clause with frame spec" {
    var r = try testParseWithArena(
        "SELECT SUM(x) OVER w FROM t WINDOW w AS (ORDER BY id ROWS BETWEEN UNBOUNDED " ++
            "PRECEDING AND CURRENT ROW)",
    );
    defer r.deinit();
    const def = r.stmt.select.window_defs[0];
    try std.testing.expect(def.frame != null);
    try std.testing.expectEqual(ast.WindowFrameMode.rows, def.frame.?.mode);
    try std.testing.expectEqual(ast.WindowFrameBound.unbounded_preceding, def.frame.?.start);
    try std.testing.expectEqual(ast.WindowFrameBound.current_row, def.frame.?.end);
}

test "parse CREATE TABLE with SERIAL column" {
    var r = try testParseWithArena("CREATE TABLE t (id SERIAL, name TEXT)");
    defer r.deinit();
    const ct = r.stmt.create_table;
    try std.testing.expectEqual(@as(usize, 2), ct.columns.len);
    try std.testing.expectEqual(ast.DataType.type_serial, ct.columns[0].data_type.?);
    try std.testing.expectEqual(ast.DataType.type_text, ct.columns[1].data_type.?);
}

test "parse CREATE TABLE with BIGSERIAL column" {
    var r = try testParseWithArena("CREATE TABLE t (id BIGSERIAL, payload TEXT)");
    defer r.deinit();
    const ct = r.stmt.create_table;
    try std.testing.expectEqual(@as(usize, 2), ct.columns.len);
    try std.testing.expectEqual(ast.DataType.type_bigserial, ct.columns[0].data_type.?);
}

test "parse CAST to SERIAL" {
    var r = try testParseWithArena("SELECT CAST(x AS SERIAL) FROM t");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .cast);
    try std.testing.expectEqual(ast.DataType.type_serial, expr.cast.target_type);
}

test "parse ARRAY[1, 2, 3] constructor" {
    var r = try testParseWithArena("SELECT ARRAY[1, 2, 3] FROM t");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .array_constructor);
    const elements = expr.array_constructor;
    try std.testing.expectEqual(@as(usize, 3), elements.len);
    try std.testing.expectEqual(@as(i64, 1), elements[0].integer_literal);
    try std.testing.expectEqual(@as(i64, 2), elements[1].integer_literal);
    try std.testing.expectEqual(@as(i64, 3), elements[2].integer_literal);
}

test "parse array subscript col[1]" {
    var r = try testParseWithArena("SELECT col[1] FROM t");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .array_subscript);
    const sub = expr.array_subscript;
    try std.testing.expect(sub.array.* == .column_ref);
    try std.testing.expectEqualStrings("col", sub.array.column_ref.name);
    try std.testing.expect(sub.places[0].last.?.* == .integer_literal);
    try std.testing.expectEqual(@as(i64, 1), sub.places[0].last.?.integer_literal);
}

test "parse CREATE TABLE with INTEGER[] array column" {
    var r = try testParseWithArena("CREATE TABLE t (tags INTEGER[])");
    defer r.deinit();
    const ct = r.stmt.create_table;
    try std.testing.expectEqual(@as(usize, 1), ct.columns.len);
    try std.testing.expectEqual(ast.DataType.type_array, ct.columns[0].data_type.?);
}

test "parse CREATE TABLE with INTEGER ARRAY column" {
    var r = try testParseWithArena("CREATE TABLE t (tags INTEGER ARRAY)");
    defer r.deinit();
    const ct = r.stmt.create_table;
    try std.testing.expectEqual(@as(usize, 1), ct.columns.len);
    try std.testing.expectEqual(ast.DataType.type_array, ct.columns[0].data_type.?);
}

test "parse nested array constructor ARRAY[ARRAY[1,2], ARRAY[3,4]]" {
    var r = try testParseWithArena("SELECT ARRAY[ARRAY[1,2], ARRAY[3,4]] FROM t");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .array_constructor);
    const elements = expr.array_constructor;
    try std.testing.expectEqual(@as(usize, 2), elements.len);
    try std.testing.expect(elements[0].* == .array_constructor);
    try std.testing.expect(elements[1].* == .array_constructor);
}

test "parse array subscript with expression index col[id + 1]" {
    var r = try testParseWithArena("SELECT col[id + 1] FROM t");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .array_subscript);
    const sub = expr.array_subscript;
    try std.testing.expect(sub.places[0].last.?.* == .binary_op);
}

test "parse CAST to ARRAY" {
    var r = try testParseWithArena("SELECT CAST(x AS ARRAY) FROM t");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .cast);
    try std.testing.expectEqual(ast.DataType.type_array, expr.cast.target_type);
}

test "parse ANY with array" {
    var r = try testParseWithArena("SELECT 5 = ANY(ARRAY[1, 2, 5]) FROM t");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .any);
    const any_expr = expr.any;
    try std.testing.expect(any_expr.expr.* == .integer_literal);
    try std.testing.expectEqual(@as(i64, 5), any_expr.expr.integer_literal);
    try std.testing.expectEqual(ast.BinaryOp.equal, any_expr.op);
    try std.testing.expect(any_expr.array.* == .array_constructor);
}

test "parse ALL with array" {
    var r = try testParseWithArena("SELECT x > ALL(ARRAY[1, 2, 3]) FROM t");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .all);
    const all_expr = expr.all;
    try std.testing.expect(all_expr.expr.* == .column_ref);
    try std.testing.expectEqual(ast.BinaryOp.greater_than, all_expr.op);
    try std.testing.expect(all_expr.array.* == .array_constructor);
}

test "parse ANY with column array" {
    var r = try testParseWithArena("SELECT 'foo' = ANY(tags) FROM t");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .any);
    const any_expr = expr.any;
    try std.testing.expect(any_expr.expr.* == .string_literal);
    try std.testing.expectEqualStrings("foo", any_expr.expr.string_literal);
    try std.testing.expect(any_expr.array.* == .column_ref);
    try std.testing.expectEqualStrings("tags", any_expr.array.column_ref.name);
}

// ── ENUM type tests ────────────────────────

test "parse CREATE TYPE AS ENUM" {
    var r = try testParseWithArena("CREATE TYPE mood AS ENUM ('happy', 'sad', 'neutral')");
    defer r.deinit();
    const ct = r.stmt.create_type;
    try std.testing.expectEqualStrings("mood", ct.name);
    try std.testing.expectEqual(@as(usize, 3), ct.values.len);
    try std.testing.expectEqualStrings("happy", ct.values[0]);
    try std.testing.expectEqualStrings("sad", ct.values[1]);
    try std.testing.expectEqualStrings("neutral", ct.values[2]);
}

test "parse CREATE TYPE with single enum value" {
    var r = try testParseWithArena("CREATE TYPE status AS ENUM ('active')");
    defer r.deinit();
    const ct = r.stmt.create_type;
    try std.testing.expectEqualStrings("status", ct.name);
    try std.testing.expectEqual(@as(usize, 1), ct.values.len);
    try std.testing.expectEqualStrings("active", ct.values[0]);
}

test "parse DROP TYPE" {
    var r = try testParseWithArena("DROP TYPE mood");
    defer r.deinit();
    const dt = r.stmt.drop_type;
    try std.testing.expectEqualStrings("mood", dt.names[0]);
    try std.testing.expect(!dt.if_exists);
}

test "parse DROP TYPE IF EXISTS" {
    var r = try testParseWithArena("DROP TYPE IF EXISTS mood");
    defer r.deinit();
    const dt = r.stmt.drop_type;
    try std.testing.expectEqualStrings("mood", dt.names[0]);
    try std.testing.expect(dt.if_exists);
}

// ── JSON type tests ────────────────────────

test "parse CREATE TABLE with JSON column" {
    var r = try testParseWithArena("CREATE TABLE t (data JSON)");
    defer r.deinit();
    const ct = r.stmt.create_table;
    try std.testing.expectEqual(@as(usize, 1), ct.columns.len);
    try std.testing.expectEqual(ast.DataType.type_json, ct.columns[0].data_type.?);
}

test "parse CREATE TABLE with JSONB column" {
    var r = try testParseWithArena("CREATE TABLE t (metadata JSONB)");
    defer r.deinit();
    const ct = r.stmt.create_table;
    try std.testing.expectEqual(@as(usize, 1), ct.columns.len);
    try std.testing.expectEqual(ast.DataType.type_jsonb, ct.columns[0].data_type.?);
}

test "parse CAST to JSON" {
    var r = try testParseWithArena("SELECT CAST('{}' AS JSON) FROM t");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .cast);
    try std.testing.expectEqual(ast.DataType.type_json, expr.cast.target_type);
}

test "parse CAST to JSONB" {
    var r = try testParseWithArena("SELECT CAST('[1,2,3]' AS JSONB) FROM t");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .cast);
    try std.testing.expectEqual(ast.DataType.type_jsonb, expr.cast.target_type);
}

test "parse JSON extract operator (->)" {
    var r = try testParseWithArena("SELECT data -> 'name' FROM users");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .binary_op);
    try std.testing.expectEqual(ast.BinaryOp.json_extract, expr.binary_op.op);
}

test "parse JSON extract text operator (->>)" {
    var r = try testParseWithArena("SELECT data ->> 'name' FROM users");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .binary_op);
    try std.testing.expectEqual(ast.BinaryOp.json_extract_text, expr.binary_op.op);
}

test "parse JSON contains operator (@>)" {
    var r = try testParseWithArena("SELECT * FROM users WHERE data @> '{\"age\":30}'");
    defer r.deinit();
    const where_expr = r.stmt.select.where.?;
    try std.testing.expect(where_expr.* == .binary_op);
    try std.testing.expectEqual(ast.BinaryOp.json_contains, where_expr.binary_op.op);
}

test "parse JSON contained by operator (<@)" {
    var r = try testParseWithArena("SELECT * FROM users WHERE '{\"a\":1}' <@ data");
    defer r.deinit();
    const where_expr = r.stmt.select.where.?;
    try std.testing.expect(where_expr.* == .binary_op);
    try std.testing.expectEqual(ast.BinaryOp.json_contained_by, where_expr.binary_op.op);
}

test "parse JSON key exists operator (?), also beside parameters" {
    const sql = "SELECT * FROM users WHERE id = ? AND data ? 'name' AND data ? ?";
    var r = try testParseWithArena(sql);
    defer r.deinit();
    const last = r.stmt.select.where.?.binary_op;
    try std.testing.expectEqual(ast.BinaryOp.json_key_exists, last.right.binary_op.op);
    try std.testing.expectEqual(1, last.right.binary_op.right.bind_parameter);
    const others = last.left.binary_op;
    try std.testing.expectEqual(0, others.left.binary_op.right.bind_parameter);
    try std.testing.expectEqual(ast.BinaryOp.json_key_exists, others.right.binary_op.op);
    try std.testing.expectEqualStrings("name", others.right.binary_op.right.string_literal);
}

test "parse JSON any key exists operator (?|)" {
    var r = try testParseWithArena("SELECT * FROM users WHERE data ?| ARRAY['a','b']");
    defer r.deinit();
    const where_expr = r.stmt.select.where.?;
    try std.testing.expect(where_expr.* == .binary_op);
    try std.testing.expectEqual(ast.BinaryOp.json_any_key_exists, where_expr.binary_op.op);
}

test "parse JSON all keys exist operator (?&)" {
    var r = try testParseWithArena("SELECT * FROM users WHERE data ?& ARRAY['a','b']");
    defer r.deinit();
    const where_expr = r.stmt.select.where.?;
    try std.testing.expect(where_expr.* == .binary_op);
    try std.testing.expectEqual(ast.BinaryOp.json_all_keys_exist, where_expr.binary_op.op);
}

test "parse JSON path extract operator (#>)" {
    var r = try testParseWithArena("SELECT data #> '{a,b}' FROM users");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .binary_op);
    try std.testing.expectEqual(ast.BinaryOp.json_path_extract, expr.binary_op.op);
}

test "parse JSON path extract text operator (#>>)" {
    var r = try testParseWithArena("SELECT data #>> '{a,b}' FROM users");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .binary_op);
    try std.testing.expectEqual(ast.BinaryOp.json_path_extract_text, expr.binary_op.op);
}

test "parse JSON delete path operator (#-)" {
    var r = try testParseWithArena("SELECT data #- '{a}' FROM users");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    try std.testing.expect(expr.* == .binary_op);
    try std.testing.expectEqual(ast.BinaryOp.json_delete_path, expr.binary_op.op);
}

test "parse chained JSON operators" {
    var r = try testParseWithArena("SELECT data -> 'user' ->> 'name' FROM users");
    defer r.deinit();
    const expr = r.stmt.select.columns[0].expr.value;
    // Should parse as: (data -> 'user') ->> 'name'
    try std.testing.expect(expr.* == .binary_op);
    try std.testing.expectEqual(ast.BinaryOp.json_extract_text, expr.binary_op.op);
    try std.testing.expect(expr.binary_op.left.* == .binary_op);
    try std.testing.expectEqual(ast.BinaryOp.json_extract, expr.binary_op.left.binary_op.op);
}

// ── CREATE FUNCTION / DROP FUNCTION tests ─────────────────

test "parse CREATE FUNCTION" {
    var r = try testParseWithArena(
        "CREATE FUNCTION add(a INTEGER, b NUMERIC(6, 2) DEFAULT 1 + 1, TEXT = 'x') " ++
            "RETURNS NUMERIC(6, 2) LANGUAGE plpgsql AS 'body'",
    );
    defer r.deinit();
    const function = r.stmt.create_function;
    try std.testing.expectEqualStrings("add", function.name);
    try std.testing.expectEqualStrings("plpgsql", function.language);
    try std.testing.expectEqualStrings("body", function.body);
    try std.testing.expectEqual(ast.FunctionVolatility.vol, function.volatility);
    try std.testing.expect(!function.or_replace and !function.is_strict);
    const types = [_]ast.DataType{ .type_integer, .type_numeric, .type_text };
    const names = [_][]const u8{ "a", "b", "" };
    const defaults = [_][]const u8{ "", "1 + 1", "'x'" };
    try std.testing.expectEqual(types.len, function.parameters.len);
    for (function.parameters, types, names, defaults) |parameter, data_type, name, default| {
        try std.testing.expectEqual(data_type, parameter.type.data_type);
        try std.testing.expectEqualStrings(name, parameter.name);
        try std.testing.expectEqualStrings(default, parameter.default_sql);
    }
    try std.testing.expectEqual(function.parameters[1].type, function.returns.kind.value);
}

test "parse what CREATE FUNCTION returns" {
    var arena: ast.AstArena = .init(std.testing.allocator);
    defer arena.deinit();
    const Kind = std.meta.Tag(ast.FunctionReturn.Kind);
    for ([_]struct { []const u8, bool, Kind, usize }{
        .{ "f() RETURNS TIMESTAMP", false, .value, 0 },
        .{ "f() RETURNS SETOF INTEGER", true, .value, 0 },
        .{ "f() RETURNS SETOF record", true, .record, 0 },
        .{ "f() RETURNS TABLE(id INTEGER, name TEXT)", true, .record, 2 },
        .{ "f() RETURNS TABLE(id INTEGER)", true, .value, 1 },
        .{ "f() RETURNS void", false, .nothing, 0 },
        .{ "f() RETURNS TRIGGER", false, .trigger, 0 },
        .{ "f(OUT a INTEGER, b TEXT)", false, .value, 2 },
        .{ "f(OUT a INTEGER, INOUT b TEXT)", false, .record, 2 },
        .{ "f(OUT a INTEGER, OUT b TEXT) RETURNS SETOF record", true, .record, 2 },
        .{ "f(VARIADIC a INTEGER[]) RETURNS INTEGER", false, .value, 1 },
    }) |case| {
        const create = "CREATE FUNCTION {s} LANGUAGE sql AS 'SELECT 1'";
        const sql = try std.fmt.allocPrint(arena.allocator(), create, .{case[0]});
        errdefer std.debug.print("{s}\n", .{sql});
        var p: Parser = try .init(std.testing.allocator, sql, &arena);
        defer p.deinit();
        const function = (try p.parseStatement()).?.create_function;
        try std.testing.expectEqual(case[1], function.returns.is_set);
        try std.testing.expectEqual(case[2], std.meta.activeTag(function.returns.kind));
        try std.testing.expectEqual(case[3], function.parameters.len);
    }
}

test "the body of a function can stand in the statement itself" {
    var arena: ast.AstArena = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_][2][]const u8{
        .{ "BEGIN ATOMIC SELECT 1; END", "SELECT 1;" },
        .{
            "LANGUAGE sql BEGIN ATOMIC SELECT CASE WHEN true THEN 1 END; VALUES (2); END;",
            "SELECT CASE WHEN true THEN 1 END; VALUES (2);",
        },
        .{ "begin atomic end", "" },
        .{ "RETURN 1 + 2", "SELECT 1 + 2" },
    }) |case| {
        const create = "CREATE FUNCTION f() RETURNS INTEGER {s}";
        const sql = try std.fmt.allocPrint(arena.allocator(), create, .{case[0]});
        var p: Parser = try .init(std.testing.allocator, sql, &arena);
        defer p.deinit();
        const function = (try p.parseOnlyStatement()).?.create_function;
        try std.testing.expectEqualStrings("sql", function.language);
        try std.testing.expectEqualStrings(case[1], function.body);
    }
}

test "the options of CREATE FUNCTION can be in any order" {
    var arena: ast.AstArena = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_]struct { []const u8, ast.FunctionVolatility, bool }{
        .{ "AS 'SELECT 1' LANGUAGE sql", .vol, false },
        .{ "IMMUTABLE LANGUAGE sql STRICT AS 'SELECT 1'", .immutable, true },
        .{ "STRICT AS 'SELECT 1' STABLE LANGUAGE 'sql'", .stable, true },
        .{ "AS 'SELECT 1' RETURNS NULL ON NULL INPUT VOLATILE LANGUAGE SQL", .vol, true },
        .{ "CALLED ON NULL INPUT COST 100 PARALLEL SAFE LANGUAGE sql AS 'SELECT 1'", .vol, false },
    }) |case| {
        const create = "CREATE OR REPLACE FUNCTION f(x INTEGER) RETURNS INTEGER {s}";
        const sql = try std.fmt.allocPrint(arena.allocator(), create, .{case[0]});
        errdefer std.log.err("{s}", .{sql});
        var p: Parser = try .init(std.testing.allocator, sql, &arena);
        defer p.deinit();
        const function = (try p.parseStatement()).?.create_function;
        try std.testing.expect(function.or_replace);
        try std.testing.expectEqualStrings("sql", function.language);
        try std.testing.expectEqualStrings("SELECT 1", function.body);
        try std.testing.expectEqual(case[1], function.volatility);
        try std.testing.expectEqual(case[2], function.is_strict);
    }
}

test "parse DROP FUNCTION" {
    var arena: ast.AstArena = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_]struct { []const u8, ?[]const ast.DataType, bool, bool }{
        .{ "DROP FUNCTION add", null, false, false },
        .{ "DROP FUNCTION IF EXISTS add", null, true, false },
        .{ "DROP FUNCTION add()", &.{}, false, false },
        .{ "DROP FUNCTION add(INTEGER, TEXT)", &.{ .type_integer, .type_text }, false, false },
        .{ "DROP FUNCTION IF EXISTS add(a TEXT) CASCADE", &.{.type_text}, true, true },
        .{ "DROP FUNCTION add RESTRICT", null, false, false },
    }) |case| {
        errdefer std.log.err("{s}", .{case[0]});
        var p: Parser = try .init(std.testing.allocator, case[0], &arena);
        defer p.deinit();
        const stmt = (try p.parseStatement()).?.drop_function;
        const function = stmt.functions[0];
        try std.testing.expectEqualStrings("add", function.name);
        try std.testing.expectEqual(case[1] == null, function.parameters == null);
        if (case[1]) |types| for (types, function.parameters.?) |data_type, parameter| {
            try std.testing.expectEqual(data_type, parameter.type.data_type);
        };
        try std.testing.expectEqual(case[2], stmt.if_exists);
        try std.testing.expectEqual(case[3], stmt.is_cascade);
    }
}

test "parse CREATE TRIGGER" {
    var arena: ast.AstArena = .init(std.testing.allocator);
    defer arena.deinit();
    const Events = std.EnumSet(ast.TriggerEvent);
    for ([_]struct { []const u8, ast.TriggerTiming, Events, ast.TriggerLevel }{
        .{ "AFTER INSERT ON t FOR EACH ROW", .after, .initOne(.insert), .row },
        .{ "INSTEAD OF INSERT ON t FOR EACH ROW", .instead_of, .initOne(.insert), .row },
        .{ "AFTER DELETE ON t FOR EACH STATEMENT", .after, .initOne(.delete), .statement },
        .{ "AFTER TRUNCATE ON t FOR STATEMENT", .after, .initOne(.truncate), .statement },
        .{
            "BEFORE INSERT OR DELETE OR UPDATE ON t FOR ROW",
            .before,
            .initMany(&.{ .insert, .update, .delete }),
            .row,
        },
    }) |case| for ([_][]const u8{ "AS 'SELECT 1'", "EXECUTE FUNCTION f()" }) |action| {
        const create = "CREATE TRIGGER x {s} {s}";
        const sql = try std.fmt.allocPrint(arena.allocator(), create, .{ case[0], action });
        errdefer std.log.err("{s}", .{sql});
        var p: Parser = try .init(std.testing.allocator, sql, &arena);
        defer p.deinit();
        const trigger = (try p.parseStatement()).?.create_trigger;
        try std.testing.expectEqualStrings("x", trigger.name);
        try std.testing.expectEqualStrings("t", trigger.table_name);
        try std.testing.expectEqual(case[1], trigger.timing);
        try std.testing.expect(case[2].eql(trigger.events));
        try std.testing.expectEqual(case[3], trigger.level);
        try std.testing.expect(!trigger.or_replace);
        try std.testing.expectEqual(null, trigger.when_condition);
    };
}

test "parse the columns, the condition and the arguments of CREATE TRIGGER" {
    var r = try testParseWithArena(
        "CREATE OR REPLACE TRIGGER x BEFORE UPDATE OF a, b OR INSERT ON t FOR EACH ROW " ++
            "WHEN (NEW.a < 0) EXECUTE PROCEDURE f('it''s', 2, word)",
    );
    defer r.deinit();
    const trigger = r.stmt.create_trigger;
    try std.testing.expect(trigger.or_replace);
    try std.testing.expect(trigger.events.eql(.initMany(&.{ .insert, .update })));
    try std.testing.expectEqual(2, trigger.update_columns.len);
    try std.testing.expectEqualStrings("a", trigger.update_columns[0]);
    try std.testing.expectEqualStrings("b", trigger.update_columns[1]);
    try std.testing.expectEqualStrings("NEW.a < 0", trigger.when_condition_sql.?);
    const function = trigger.action.function;
    try std.testing.expectEqualStrings("f", function.name);
    try std.testing.expectEqual(3, function.arguments.len);
    for (function.arguments, [_][]const u8{ "it's", "2", "word" }) |argument, expected| {
        try std.testing.expectEqualStrings(expected, argument);
    }
}

test "parse DROP TRIGGER" {
    var arena: ast.AstArena = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_]struct { []const u8, ?[]const u8, bool }{
        .{ "DROP TRIGGER x", null, false },
        .{ "DROP TRIGGER IF EXISTS x ON t", "t", true },
        .{ "DROP TRIGGER x ON t CASCADE", "t", false },
    }) |case| {
        var p: Parser = try .init(std.testing.allocator, case[0], &arena);
        defer p.deinit();
        const trigger = (try p.parseStatement()).?.drop_trigger;
        try std.testing.expectEqualStrings("x", trigger.name);
        try std.testing.expectEqualDeep(case[1], trigger.table_name);
        try std.testing.expectEqual(case[2], trigger.if_exists);
    }
}

test "parse ALTER TRIGGER ENABLE" {
    var r = try testParseWithArena("ALTER TRIGGER check_constraint ENABLE");
    defer r.deinit();
    try std.testing.expect(r.stmt == .alter_trigger);
    const trig = r.stmt.alter_trigger;
    try std.testing.expectEqualStrings("check_constraint", trig.name);
    try std.testing.expect(trig.change == .enable);
    try std.testing.expect(trig.table_name == null);
}

test "parse ALTER TRIGGER DISABLE" {
    var r = try testParseWithArena("ALTER TRIGGER audit_log DISABLE");
    defer r.deinit();
    try std.testing.expect(r.stmt == .alter_trigger);
    const trig = r.stmt.alter_trigger;
    try std.testing.expectEqualStrings("audit_log", trig.name);
    try std.testing.expect(trig.change == .disable);
    try std.testing.expect(trig.table_name == null);
}

test "parse ALTER TRIGGER ENABLE with table name" {
    var r = try testParseWithArena("ALTER TRIGGER check_constraint ON orders ENABLE");
    defer r.deinit();
    try std.testing.expect(r.stmt == .alter_trigger);
    const trig = r.stmt.alter_trigger;
    try std.testing.expectEqualStrings("check_constraint", trig.name);
    try std.testing.expectEqualStrings("orders", trig.table_name.?);
    try std.testing.expect(trig.change == .enable);
}

test "parse ALTER TRIGGER DISABLE with table name" {
    var r = try testParseWithArena("ALTER TRIGGER audit_log ON users DISABLE");
    defer r.deinit();
    try std.testing.expect(r.stmt == .alter_trigger);
    const trig = r.stmt.alter_trigger;
    try std.testing.expectEqualStrings("audit_log", trig.name);
    try std.testing.expectEqualStrings("users", trig.table_name.?);
    try std.testing.expect(trig.change == .disable);
}

// ── Row-Level Security Tests ─────────────────────

test "parse CREATE POLICY simple" {
    var r = try testParseWithArena("CREATE POLICY policy1 ON users");
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expectEqualStrings("policy1", policy.policy_name);
    try std.testing.expectEqualStrings("users", policy.table_name);
    try std.testing.expectEqual(ast.PolicyType.permissive, policy.policy_type);
    try std.testing.expectEqual(ast.PolicyCommand.all, policy.command);
    try std.testing.expect(policy.using_expr == null);
    try std.testing.expect(policy.with_check_expr == null);
}

test "parse CREATE POLICY with AS PERMISSIVE" {
    var r = try testParseWithArena("CREATE POLICY p1 ON t1 AS PERMISSIVE");
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expectEqual(ast.PolicyType.permissive, policy.policy_type);
}

test "parse CREATE POLICY with AS RESTRICTIVE" {
    var r = try testParseWithArena("CREATE POLICY p1 ON t1 AS RESTRICTIVE");
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expectEqual(ast.PolicyType.restrictive, policy.policy_type);
}

test "parse CREATE POLICY FOR SELECT" {
    var r = try testParseWithArena("CREATE POLICY p1 ON t1 FOR SELECT");
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expectEqual(ast.PolicyCommand.select, policy.command);
}

test "parse CREATE POLICY FOR INSERT" {
    var r = try testParseWithArena("CREATE POLICY p1 ON t1 FOR INSERT");
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expectEqual(ast.PolicyCommand.insert, policy.command);
}

test "parse CREATE POLICY FOR UPDATE" {
    var r = try testParseWithArena("CREATE POLICY p1 ON t1 FOR UPDATE");
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expectEqual(ast.PolicyCommand.update, policy.command);
}

test "parse CREATE POLICY FOR DELETE" {
    var r = try testParseWithArena("CREATE POLICY p1 ON t1 FOR DELETE");
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expectEqual(ast.PolicyCommand.delete, policy.command);
}

test "parse CREATE POLICY with USING" {
    var r = try testParseWithArena("CREATE POLICY p1 ON t1 USING (user_id = 123)");
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expect(policy.using_expr != null);
    try std.testing.expect(policy.with_check_expr == null);
}

test "parse CREATE POLICY with WITH CHECK" {
    var r = try testParseWithArena("CREATE POLICY p1 ON t1 WITH CHECK (status = 'active')");
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expect(policy.using_expr == null);
    try std.testing.expect(policy.with_check_expr != null);
}

test "parse CREATE POLICY with USING and WITH CHECK" {
    var r = try testParseWithArena(
        "CREATE POLICY p1 ON t1 USING (user_id = 1) WITH CHECK (role = 'admin')",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expect(policy.using_expr != null);
    try std.testing.expect(policy.with_check_expr != null);
}

test "parse CREATE POLICY full syntax" {
    var r = try testParseWithArena(
        "CREATE POLICY admin_policy ON documents AS RESTRICTIVE FOR SELECT USING (owner_id = " ++
            "current_user_id())",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expectEqualStrings("admin_policy", policy.policy_name);
    try std.testing.expectEqualStrings("documents", policy.table_name);
    try std.testing.expectEqual(ast.PolicyType.restrictive, policy.policy_type);
    try std.testing.expectEqual(ast.PolicyCommand.select, policy.command);
    try std.testing.expect(policy.using_expr != null);
}

test "parse DROP POLICY simple" {
    var r = try testParseWithArena("DROP POLICY policy1 ON users");
    defer r.deinit();
    try std.testing.expect(r.stmt == .drop_policy);
    const drop = r.stmt.drop_policy;
    try std.testing.expectEqualStrings("policy1", drop.policy_name);
    try std.testing.expectEqualStrings("users", drop.table_name);
    try std.testing.expect(!drop.if_exists);
}

test "parse DROP POLICY IF EXISTS" {
    var r = try testParseWithArena("DROP POLICY IF EXISTS old_policy ON accounts");
    defer r.deinit();
    try std.testing.expect(r.stmt == .drop_policy);
    const drop = r.stmt.drop_policy;
    try std.testing.expectEqualStrings("old_policy", drop.policy_name);
    try std.testing.expectEqualStrings("accounts", drop.table_name);
    try std.testing.expect(drop.if_exists);
}

test "parse ALTER TABLE ... ROW LEVEL SECURITY" {
    for ([_]struct { []const u8, ast.RowSecurity }{
        .{ "ENABLE", .enable },
        .{ "DISABLE", .disable },
        .{ "FORCE", .force },
        .{ "NO FORCE", .no_force },
    }) |case| {
        const words, const wanted = case;
        var buffer: [80]u8 = undefined;
        const format = "ALTER TABLE users {s} ROW LEVEL SECURITY";
        var r = try testParseWithArena(try std.fmt.bufPrint(&buffer, format, .{words}));
        defer r.deinit();
        const alter = r.stmt.alter_table;
        try std.testing.expectEqualStrings("users", alter.table_name);
        try std.testing.expectEqual(1, alter.actions.len);
        try std.testing.expectEqual(wanted, alter.actions[0].row_security);
    }
}

// ── RLS Parser Edge Cases ──────────────────────

test "parse CREATE POLICY with complex USING expression" {
    var r = try testParseWithArena(
        "CREATE POLICY complex ON t USING (a > 10 AND b < 20 OR c = 'value')",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expectEqualStrings("complex", policy.policy_name);
    try std.testing.expectEqualStrings("t", policy.table_name);
    try std.testing.expect(policy.using_expr != null);
}

test "parse CREATE POLICY with nested function calls in WITH CHECK" {
    var r = try testParseWithArena(
        "CREATE POLICY func_check ON t WITH CHECK (validate(user_id, get_role()))",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expect(policy.with_check_expr != null);
}

test "parse CREATE POLICY with all clauses combined" {
    var r = try testParseWithArena(
        "CREATE POLICY full ON t AS PERMISSIVE FOR UPDATE USING (owner = me()) WITH CHECK " ++
            "(status IN ('active', 'pending'))",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expectEqualStrings("full", policy.policy_name);
    try std.testing.expectEqual(ast.PolicyType.permissive, policy.policy_type);
    try std.testing.expectEqual(ast.PolicyCommand.update, policy.command);
    try std.testing.expect(policy.using_expr != null);
    try std.testing.expect(policy.with_check_expr != null);
}

test "parse CREATE POLICY minimal (only name and table)" {
    var r = try testParseWithArena("CREATE POLICY minimal ON users");
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expectEqualStrings("minimal", policy.policy_name);
    try std.testing.expectEqualStrings("users", policy.table_name);
    try std.testing.expectEqual(ast.PolicyType.permissive, policy.policy_type);
    try std.testing.expectEqual(ast.PolicyCommand.all, policy.command);
    try std.testing.expect(policy.using_expr == null);
    try std.testing.expect(policy.with_check_expr == null);
}

test "parse CREATE POLICY with quoted identifiers" {
    var r = try testParseWithArena("CREATE POLICY \"my-policy\" ON \"user-table\"");
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expectEqualStrings("my-policy", policy.policy_name);
    try std.testing.expectEqualStrings("user-table", policy.table_name);
}

test "parse DROP POLICY with quoted identifiers" {
    var r = try testParseWithArena("DROP POLICY \"old-policy\" ON \"legacy-table\"");
    defer r.deinit();
    try std.testing.expect(r.stmt == .drop_policy);
    const drop = r.stmt.drop_policy;
    try std.testing.expectEqualStrings("old-policy", drop.policy_name);
    try std.testing.expectEqualStrings("legacy-table", drop.table_name);
}

test "parse ALTER TABLE with quoted table name" {
    var r = try testParseWithArena("ALTER TABLE \"my-table\" ENABLE ROW LEVEL SECURITY");
    defer r.deinit();
    const alter = r.stmt.alter_table;
    try std.testing.expectEqualStrings("my-table", alter.table_name);
    try std.testing.expectEqual(1, alter.actions.len);
    try std.testing.expectEqual(.enable, alter.actions[0].row_security);
}

test "parse CREATE POLICY FOR INSERT with WITH CHECK (no USING)" {
    // INSERT policies typically only have WITH CHECK, not USING
    var r = try testParseWithArena("CREATE POLICY ins ON t FOR INSERT WITH CHECK (dept = 'sales')");
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expectEqual(ast.PolicyCommand.insert, policy.command);
    try std.testing.expect(policy.using_expr == null);
    try std.testing.expect(policy.with_check_expr != null);
}

test "parse CREATE POLICY with subquery in USING" {
    // DISABLED: Parser does not yet support IN (SELECT ...) syntax
    // Only IN (value_list) is currently implemented. Subquery support in IN expressions
    // requires adding a new AST node type (in_subquery) and updating parseInExpr().
    // See: src/sql/ast.zig (no in_subquery node), src/sql/parser.zig:2900 (parseInExpr)
    return error.SkipZigTest;

    // var r = try testParseWithArena("CREATE POLICY sub ON t USING (user_id IN (SELECT id FROM
    // allowed))");
    // defer r.deinit();
    // try std.testing.expect(r.stmt == .create_policy);
    // const policy = r.stmt.create_policy;
    // try std.testing.expect(policy.using_expr != null);
}

test "parse CREATE POLICY with boolean literal in WITH CHECK" {
    var r = try testParseWithArena("CREATE POLICY always ON t WITH CHECK (true)");
    defer r.deinit();
    try std.testing.expect(r.stmt == .create_policy);
    const policy = r.stmt.create_policy;
    try std.testing.expect(policy.with_check_expr != null);
}

test "parse ANALYZE with table name" {
    var r = try testParseWithArena("ANALYZE users");
    defer r.deinit();
    try std.testing.expect(r.stmt == .analyze);
    const analyze = r.stmt.analyze;
    try std.testing.expectEqualStrings("users", analyze.tables[0].name);
}

test "parse ANALYZE without table (all tables)" {
    var r = try testParseWithArena("ANALYZE");
    defer r.deinit();
    try std.testing.expect(r.stmt == .analyze);
    const analyze = r.stmt.analyze;
    try std.testing.expectEqual(0, analyze.tables.len);
}

test "parse ANALYZE case insensitive" {
    var r = try testParseWithArena("analyze products");
    defer r.deinit();
    try std.testing.expect(r.stmt == .analyze);
    try std.testing.expectEqualStrings("products", r.stmt.analyze.tables[0].name);
}

test "parse REINDEX INDEX" {
    var r = try testParseWithArena("REINDEX INDEX idx_users_email");
    defer r.deinit();
    try std.testing.expect(r.stmt == .reindex);
    const reindex = r.stmt.reindex;
    try std.testing.expect(reindex == .index);
    try std.testing.expectEqualStrings("idx_users_email", reindex.index);
}

test "parse REINDEX TABLE" {
    var r = try testParseWithArena("REINDEX TABLE users");
    defer r.deinit();
    try std.testing.expect(r.stmt == .reindex);
    const reindex = r.stmt.reindex;
    try std.testing.expect(reindex == .table);
    try std.testing.expectEqualStrings("users", reindex.table);
}

test "parse REINDEX DATABASE" {
    var r = try testParseWithArena("REINDEX DATABASE");
    defer r.deinit();
    try std.testing.expect(r.stmt == .reindex);
    const reindex = r.stmt.reindex;
    try std.testing.expect(reindex == .database);
}

test "parse REINDEX case insensitive" {
    var r = try testParseWithArena("reindex index idx_test");
    defer r.deinit();
    try std.testing.expect(r.stmt == .reindex);
    try std.testing.expectEqualStrings("idx_test", r.stmt.reindex.index);
}

test "parse REINDEX missing target should fail" {
    const result = testParseWithArena("REINDEX");
    try std.testing.expectError(error.ParseFailed, result);
}

test "parse REINDEX INDEX without name should fail" {
    const result = testParseWithArena("REINDEX INDEX");
    try std.testing.expectError(error.ParseFailed, result);
}

test "parse REINDEX TABLE without name should fail" {
    const result = testParseWithArena("REINDEX TABLE");
    try std.testing.expectError(error.ParseFailed, result);
}

test "parse EXISTS subquery in WHERE" {
    var r = try testParseWithArena(
        "SELECT * FROM users WHERE EXISTS (SELECT 1 FROM orders WHERE orders.user_id = users.id)",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expect(select_stmt.where != null);
    try std.testing.expect(select_stmt.where.?.* == .exists);
    try std.testing.expect(!select_stmt.where.?.exists.negated);
    // Verify subquery is properly parsed
    try std.testing.expect(select_stmt.where.?.exists.subquery.columns.len == 1);
}

test "parse NOT EXISTS subquery in WHERE" {
    var r = try testParseWithArena(
        "SELECT * FROM users WHERE NOT EXISTS (SELECT 1 FROM orders WHERE orders.user_id = " ++
            "users.id)",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expect(select_stmt.where != null);
    try std.testing.expect(select_stmt.where.?.* == .exists);
    try std.testing.expect(select_stmt.where.?.exists.negated);
}

test "parse EXISTS with complex subquery" {
    var r = try testParseWithArena(
        "SELECT name FROM products WHERE EXISTS (SELECT * FROM reviews WHERE " ++
            "reviews.product_id = products.id AND rating > 4)",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expect(select_stmt.where != null);
    try std.testing.expect(select_stmt.where.?.* == .exists);
    try std.testing.expect(!select_stmt.where.?.exists.negated);
}

test "parse EXISTS in SELECT list" {
    var r = try testParseWithArena(
        "SELECT id, EXISTS (SELECT 1 FROM orders WHERE user_id = users.id) AS has_orders " ++
            "FROM users",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expect(select_stmt.columns.len == 2);
    try std.testing.expect(select_stmt.columns[1] == .expr);
    try std.testing.expect(select_stmt.columns[1].expr.value.* == .exists);
    try std.testing.expectEqualStrings("has_orders", select_stmt.columns[1].expr.alias.?);
}

test "parse multiple EXISTS in WHERE with AND" {
    var r = try testParseWithArena(
        "SELECT * FROM users WHERE EXISTS (SELECT 1 FROM orders) AND NOT EXISTS (SELECT 1 " ++
            "FROM reviews)",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expect(select_stmt.where != null);
    try std.testing.expect(select_stmt.where.?.* == .binary_op);
}

// ── pg_stat_activity (monitoring views) tests ────────────────

test "parse SELECT * FROM pg_stat_activity" {
    var r = try testParseWithArena("SELECT * FROM pg_stat_activity");
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expect(select_stmt.from != null);
    try std.testing.expectEqualStrings("pg_stat_activity", select_stmt.from.?.table_name.name);
    try std.testing.expectEqual(@as(usize, 1), select_stmt.columns.len);
    try std.testing.expect(select_stmt.columns[0] == .all_columns);
}

test "parse SELECT specific columns FROM pg_stat_activity" {
    var r = try testParseWithArena("SELECT pid, usename, query FROM pg_stat_activity");
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 3), select_stmt.columns.len);
    try std.testing.expectEqualStrings("pid", select_stmt.columns[0].expr.value.column_ref.name);
    try std.testing.expectEqualStrings(
        "usename",
        select_stmt.columns[1].expr.value.column_ref.name,
    );
    try std.testing.expectEqualStrings("query", select_stmt.columns[2].expr.value.column_ref.name);
}

test "parse SELECT FROM pg_stat_activity with WHERE state = 'active'" {
    var r = try testParseWithArena("SELECT * FROM pg_stat_activity WHERE state = 'active'");
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expect(select_stmt.where != null);
    try std.testing.expectEqualStrings("pg_stat_activity", select_stmt.from.?.table_name.name);
    // WHERE clause is binary_op (state = 'active')
    try std.testing.expect(select_stmt.where.?.* == .binary_op);
}

test "parse SELECT FROM pg_stat_activity with WHERE usename = 'postgres'" {
    var r = try testParseWithArena(
        "SELECT pid, query FROM pg_stat_activity WHERE usename = 'postgres'",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 2), select_stmt.columns.len);
    try std.testing.expect(select_stmt.where != null);
    try std.testing.expect(select_stmt.where.?.* == .binary_op);
}

test "parse SELECT FROM pg_stat_activity with complex WHERE" {
    var r = try testParseWithArena(
        "SELECT * FROM pg_stat_activity WHERE state = 'active' AND query IS NOT NULL",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expect(select_stmt.where != null);
    try std.testing.expect(select_stmt.where.?.* == .binary_op);
}

test "parse SELECT FROM pg_stat_activity ORDER BY query_start" {
    var r = try testParseWithArena("SELECT * FROM pg_stat_activity ORDER BY query_start DESC");
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 1), select_stmt.order_by.len);
}

test "parse SELECT FROM pg_stat_activity with LIMIT" {
    var r = try testParseWithArena("SELECT * FROM pg_stat_activity LIMIT 10");
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expect(select_stmt.limit != null);
}

test "parse SELECT pid AS connection_id FROM pg_stat_activity" {
    var r = try testParseWithArena(
        "SELECT pid AS connection_id, state AS status FROM pg_stat_activity",
    );
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 2), select_stmt.columns.len);
    try std.testing.expectEqualStrings("connection_id", select_stmt.columns[0].expr.alias.?);
    try std.testing.expectEqualStrings("status", select_stmt.columns[1].expr.alias.?);
}

// ── pg_locks (lock monitoring view) tests ─────────────────

test "parse SELECT * FROM pg_locks" {
    var r = try testParseWithArena("SELECT * FROM pg_locks");
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expect(select_stmt.from != null);
    try std.testing.expectEqualStrings("pg_locks", select_stmt.from.?.table_name.name);
    try std.testing.expectEqual(@as(usize, 1), select_stmt.columns.len);
    try std.testing.expect(select_stmt.columns[0] == .all_columns);
}

test "parse SELECT specific columns FROM pg_locks" {
    var r = try testParseWithArena("SELECT locktype, mode, pid FROM pg_locks");
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 3), select_stmt.columns.len);
    try std.testing.expectEqualStrings(
        "locktype",
        select_stmt.columns[0].expr.value.column_ref.name,
    );
    try std.testing.expectEqualStrings("mode", select_stmt.columns[1].expr.value.column_ref.name);
    try std.testing.expectEqualStrings("pid", select_stmt.columns[2].expr.value.column_ref.name);
}

test "parse SELECT FROM pg_locks with WHERE locktype = 'relation'" {
    var r = try testParseWithArena("SELECT * FROM pg_locks WHERE locktype = 'relation'");
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expect(select_stmt.where != null);
    try std.testing.expectEqualStrings("pg_locks", select_stmt.from.?.table_name.name);
    try std.testing.expect(select_stmt.where.?.* == .binary_op);
}

test "parse SELECT FROM pg_locks ORDER BY pid" {
    var r = try testParseWithArena("SELECT * FROM pg_locks ORDER BY pid");
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 1), select_stmt.order_by.len);
}

test "parse SELECT FROM pg_locks with LIMIT" {
    var r = try testParseWithArena("SELECT * FROM pg_locks LIMIT 5");
    defer r.deinit();
    try std.testing.expect(r.stmt == .select);
    const select_stmt = r.stmt.select;
    try std.testing.expect(select_stmt.limit != null);
}

// ── Configuration System Parser Tests ──────────────────

test "parse SET with equals syntax" {
    var r = try testParseWithArena("SET work_mem = '4MB'");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("work_mem", s.parameter);
            try std.testing.expectEqualStrings("4MB", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET with TO syntax" {
    var r = try testParseWithArena("SET search_path TO public");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("search_path", s.parameter);
            try std.testing.expectEqualStrings("public", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET integer parameter" {
    var r = try testParseWithArena("SET max_connections = 100");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("max_connections", s.parameter);
            try std.testing.expectEqualStrings("100", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET with quoted value" {
    var r = try testParseWithArena("SET application_name = 'my_app'");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("application_name", s.parameter);
            try std.testing.expectEqualStrings("my_app", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SHOW single parameter" {
    var r = try testParseWithArena("SHOW work_mem");
    defer r.deinit();

    switch (r.stmt) {
        .show => |s| {
            try std.testing.expect(s.parameter != null);
            try std.testing.expectEqualStrings("work_mem", s.parameter.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SHOW ALL" {
    var r = try testParseWithArena("SHOW ALL");
    defer r.deinit();

    switch (r.stmt) {
        .show => |s| {
            try std.testing.expect(s.parameter == null);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse RESET single parameter" {
    var r = try testParseWithArena("RESET work_mem");
    defer r.deinit();

    switch (r.stmt) {
        .reset => |s| {
            try std.testing.expect(s.parameter != null);
            try std.testing.expectEqualStrings("work_mem", s.parameter.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse RESET ALL" {
    var r = try testParseWithArena("RESET ALL");
    defer r.deinit();

    switch (r.stmt) {
        .reset => |s| {
            try std.testing.expect(s.parameter == null);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET without value fails" {
    const source = "SET work_mem";
    var ast_arena = ast.AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();
    var parser = try Parser.init(std.testing.allocator, source, &ast_arena);
    defer parser.deinit();

    const result = parser.parseStatement();
    try std.testing.expectError(error.ParseFailed, result);
}

test "parse SHOW without parameter fails" {
    const source = "SHOW";
    var ast_arena = ast.AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();
    var parser = try Parser.init(std.testing.allocator, source, &ast_arena);
    defer parser.deinit();

    const result = parser.parseStatement();
    try std.testing.expectError(error.ParseFailed, result);
}

test "parse RESET without parameter fails" {
    const source = "RESET";
    var ast_arena = ast.AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();
    var parser = try Parser.init(std.testing.allocator, source, &ast_arena);
    defer parser.deinit();

    const result = parser.parseStatement();
    try std.testing.expectError(error.ParseFailed, result);
}

// ── Extended SET/SHOW/RESET Parser Tests ─────────────────

test "parse SET with size value (4MB)" {
    var r = try testParseWithArena("SET work_mem = '4MB'");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("work_mem", s.parameter);
            try std.testing.expectEqualStrings("4MB", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET with size value (1GB)" {
    var r = try testParseWithArena("SET shared_buffers = '1GB'");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("shared_buffers", s.parameter);
            try std.testing.expectEqualStrings("1GB", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET max_connections to integer" {
    var r = try testParseWithArena("SET max_connections = 200");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("max_connections", s.parameter);
            try std.testing.expectEqualStrings("200", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET application_name to string" {
    var r = try testParseWithArena("SET application_name = 'test'");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("application_name", s.parameter);
            try std.testing.expectEqualStrings("test", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET search_path to identifier" {
    var r = try testParseWithArena("SET search_path = public");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("search_path", s.parameter);
            try std.testing.expectEqualStrings("public", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "a quoted value of SET search_path is one name" {
    var r = try testParseWithArena("SET search_path = 'public, private'");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("search_path", s.parameter);
            try std.testing.expectEqualStrings("\"public, private\"", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET with unquoted comma-separated value" {
    var r = try testParseWithArena("SET search_path TO public");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("search_path", s.parameter);
            try std.testing.expectEqualStrings("public", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET parameter with zero integer value" {
    var r = try testParseWithArena("SET statement_timeout = 0");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("statement_timeout", s.parameter);
            try std.testing.expectEqualStrings("0", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET parameter with large integer value" {
    var r = try testParseWithArena("SET effective_cache_size = 2147483647");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("effective_cache_size", s.parameter);
            try std.testing.expectEqualStrings("2147483647", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET with empty string value" {
    var r = try testParseWithArena("SET datestyle = ''");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("datestyle", s.parameter);
            try std.testing.expectEqualStrings("", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SHOW work_mem" {
    var r = try testParseWithArena("SHOW work_mem");
    defer r.deinit();

    switch (r.stmt) {
        .show => |s| {
            try std.testing.expect(s.parameter != null);
            try std.testing.expectEqualStrings("work_mem", s.parameter.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SHOW max_connections" {
    var r = try testParseWithArena("SHOW max_connections");
    defer r.deinit();

    switch (r.stmt) {
        .show => |s| {
            try std.testing.expect(s.parameter != null);
            try std.testing.expectEqualStrings("max_connections", s.parameter.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SHOW search_path" {
    var r = try testParseWithArena("SHOW search_path");
    defer r.deinit();

    switch (r.stmt) {
        .show => |s| {
            try std.testing.expect(s.parameter != null);
            try std.testing.expectEqualStrings("search_path", s.parameter.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SHOW application_name" {
    var r = try testParseWithArena("SHOW application_name");
    defer r.deinit();

    switch (r.stmt) {
        .show => |s| {
            try std.testing.expect(s.parameter != null);
            try std.testing.expectEqualStrings("application_name", s.parameter.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SHOW ALL returns null parameter" {
    var r = try testParseWithArena("SHOW ALL");
    defer r.deinit();

    switch (r.stmt) {
        .show => |s| {
            try std.testing.expect(s.parameter == null);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse RESET work_mem" {
    var r = try testParseWithArena("RESET work_mem");
    defer r.deinit();

    switch (r.stmt) {
        .reset => |s| {
            try std.testing.expect(s.parameter != null);
            try std.testing.expectEqualStrings("work_mem", s.parameter.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse RESET max_connections" {
    var r = try testParseWithArena("RESET max_connections");
    defer r.deinit();

    switch (r.stmt) {
        .reset => |s| {
            try std.testing.expect(s.parameter != null);
            try std.testing.expectEqualStrings("max_connections", s.parameter.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse RESET search_path" {
    var r = try testParseWithArena("RESET search_path");
    defer r.deinit();

    switch (r.stmt) {
        .reset => |s| {
            try std.testing.expect(s.parameter != null);
            try std.testing.expectEqualStrings("search_path", s.parameter.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse RESET application_name" {
    var r = try testParseWithArena("RESET application_name");
    defer r.deinit();

    switch (r.stmt) {
        .reset => |s| {
            try std.testing.expect(s.parameter != null);
            try std.testing.expectEqualStrings("application_name", s.parameter.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse RESET ALL returns null parameter" {
    var r = try testParseWithArena("RESET ALL");
    defer r.deinit();

    switch (r.stmt) {
        .reset => |s| {
            try std.testing.expect(s.parameter == null);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET statement with TO keyword" {
    var r = try testParseWithArena("SET max_connections TO 500");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("max_connections", s.parameter);
            try std.testing.expectEqualStrings("500", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET statement with TO and string value" {
    var r = try testParseWithArena("SET application_name TO 'myapp'");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("application_name", s.parameter);
            try std.testing.expectEqualStrings("myapp", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET with numeric string parameter (numeric identifier)" {
    var r = try testParseWithArena("SET lc_time = 'C'");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("lc_time", s.parameter);
            try std.testing.expectEqualStrings("C", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "SET parameter name is correctly stored" {
    var r = try testParseWithArena("SET enable_seqscan = off");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("enable_seqscan", s.parameter);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "SHOW parameter name is correctly stored" {
    var r = try testParseWithArena("SHOW idle_in_transaction_session_timeout");
    defer r.deinit();

    switch (r.stmt) {
        .show => |s| {
            try std.testing.expect(s.parameter != null);
            try std.testing.expectEqualStrings(
                "idle_in_transaction_session_timeout",
                s.parameter.?,
            );
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "RESET parameter name is correctly stored" {
    var r = try testParseWithArena("RESET idle_in_transaction_session_timeout");
    defer r.deinit();

    switch (r.stmt) {
        .reset => |s| {
            try std.testing.expect(s.parameter != null);
            try std.testing.expectEqualStrings(
                "idle_in_transaction_session_timeout",
                s.parameter.?,
            );
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET with single-quoted numeric string" {
    var r = try testParseWithArena("SET random_page_cost = '4.0'");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("random_page_cost", s.parameter);
            try std.testing.expectEqualStrings("4.0", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "parse SET with identifier value containing underscore" {
    var r = try testParseWithArena("SET log_statement = 'all'");
    defer r.deinit();

    switch (r.stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("log_statement", s.parameter);
            try std.testing.expectEqualStrings("all", s.value.?);
        },
        else => return error.TestUnexpectedStmtType,
    }
}

test "SHOW returns correct statement type" {
    var r = try testParseWithArena("SHOW timezone");
    defer r.deinit();

    try std.testing.expect(r.stmt == .show);
}

test "SET returns correct statement type" {
    var r = try testParseWithArena("SET timezone = 'UTC'");
    defer r.deinit();

    try std.testing.expect(r.stmt == .set);
}

test "RESET returns correct statement type" {
    var r = try testParseWithArena("RESET timezone");
    defer r.deinit();

    try std.testing.expect(r.stmt == .reset);
}

test "bind parameter in WHERE clause" {
    var r = try testParseWithArena("SELECT * FROM test WHERE id = ?");
    defer r.deinit();

    // Verify it's a SELECT statement
    try std.testing.expect(r.stmt == .select);

    // Verify WHERE clause exists
    const sel = r.stmt.select;
    try std.testing.expect(sel.where != null);

    // Verify WHERE clause is a binary op (id = ?)
    const where = sel.where.?;
    try std.testing.expect(where.* == .binary_op);

    // Right side should be bind_parameter with index 0
    const right = where.binary_op.right;
    try std.testing.expect(right.* == .bind_parameter);
    try std.testing.expectEqual(@as(u32, 0), right.bind_parameter);
}

test "multiple bind parameters in INSERT" {
    var r = try testParseWithArena("INSERT INTO test (a, b, c) VALUES (?, ?, ?)");
    defer r.deinit();

    // Verify it's an INSERT statement
    try std.testing.expect(r.stmt == .insert);

    // Verify values are bind parameters with indices 0, 1, 2
    const ins = r.stmt.insert;
    try std.testing.expectEqual(@as(usize, 1), ins.values.len); // One row
    try std.testing.expectEqual(@as(usize, 3), ins.values[0].len); // Three columns

    for (ins.values[0], 0..) |expr, i| {
        try std.testing.expect(expr.* == .bind_parameter);
        try std.testing.expectEqual(@as(u32, @intCast(i)), expr.bind_parameter);
    }
}

test "bind parameters reset between statements" {
    // Parse first statement with 2 params
    var r1 = try testParseWithArena("SELECT * FROM t WHERE a = ? AND b = ?");
    defer r1.deinit();

    const sel1 = r1.stmt.select;
    const where1 = sel1.where.?;
    // Left side of AND: a = ? (param index 0)
    const left1 = where1.binary_op.left.binary_op.right;
    try std.testing.expectEqual(@as(u32, 0), left1.bind_parameter);
    // Right side of AND: b = ? (param index 1)
    const right1 = where1.binary_op.right.binary_op.right;
    try std.testing.expectEqual(@as(u32, 1), right1.bind_parameter);

    // Parse second statement - indices should reset to 0
    var r2 = try testParseWithArena("INSERT INTO t (x) VALUES (?)");
    defer r2.deinit();

    const ins = r2.stmt.insert;
    try std.testing.expectEqual(@as(u32, 0), ins.values[0][0].bind_parameter);
}

test "parse EXCLUDE CURRENT ROW in window frame" {
    var r = try testParseWithArena(
        "SELECT SUM(x) OVER (ORDER BY x ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW " ++
            "EXCLUDE CURRENT ROW) FROM t",
    );
    defer r.deinit();
    const wf = r.stmt.select.columns[0].expr.value.window_function;
    try std.testing.expect(wf.frame != null);
    try std.testing.expectEqual(ast.FrameExclusion.current_row, wf.frame.?.exclusion);
}

test "parse EXCLUDE GROUP in window frame" {
    var r = try testParseWithArena(
        "SELECT SUM(x) OVER (ORDER BY x ROWS UNBOUNDED PRECEDING EXCLUDE GROUP) FROM t",
    );
    defer r.deinit();
    const wf = r.stmt.select.columns[0].expr.value.window_function;
    try std.testing.expect(wf.frame != null);
    try std.testing.expectEqual(ast.FrameExclusion.group, wf.frame.?.exclusion);
}

test "parse EXCLUDE TIES in window frame" {
    var r = try testParseWithArena(
        "SELECT SUM(x) OVER (ORDER BY x ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW " ++
            "EXCLUDE TIES) FROM t",
    );
    defer r.deinit();
    const wf = r.stmt.select.columns[0].expr.value.window_function;
    try std.testing.expect(wf.frame != null);
    try std.testing.expectEqual(ast.FrameExclusion.ties, wf.frame.?.exclusion);
}

test "parse EXCLUDE NO OTHERS in window frame" {
    var r = try testParseWithArena(
        "SELECT SUM(x) OVER (ORDER BY x ROWS UNBOUNDED PRECEDING EXCLUDE NO OTHERS) FROM t",
    );
    defer r.deinit();
    const wf = r.stmt.select.columns[0].expr.value.window_function;
    try std.testing.expect(wf.frame != null);
    try std.testing.expectEqual(ast.FrameExclusion.no_others, wf.frame.?.exclusion);
}

test "parse window frame without EXCLUDE defaults to no_others" {
    var r = try testParseWithArena("SELECT SUM(x) OVER (ROWS UNBOUNDED PRECEDING) FROM t");
    defer r.deinit();
    const wf = r.stmt.select.columns[0].expr.value.window_function;
    try std.testing.expect(wf.frame != null);
    try std.testing.expectEqual(ast.FrameExclusion.no_others, wf.frame.?.exclusion);
}

// ── ROW constructor tests ──────────────────────

test "parser: row constructor (a, b) = (1, 2) parses to binary_op with row_constructor" {
    var r = try testParseWithArena("SELECT * FROM t WHERE (a, b) = (1, 2)");
    defer r.deinit();

    // Verify it's a SELECT statement
    try std.testing.expect(r.stmt == .select);

    // Verify WHERE clause exists
    const sel = r.stmt.select;
    try std.testing.expect(sel.where != null);

    // Verify WHERE clause is a binary op
    const where = sel.where.?;
    try std.testing.expect(where.* == .binary_op);
    try std.testing.expectEqual(ast.BinaryOp.equal, where.binary_op.op);

    // Left side should be row_constructor
    const left = where.binary_op.left;
    try std.testing.expect(left.* == .row_constructor);
    const left_rows = left.row_constructor;
    try std.testing.expectEqual(@as(usize, 2), left_rows.len);
    try std.testing.expect(left_rows[0].* == .column_ref);
    try std.testing.expect(left_rows[1].* == .column_ref);

    // Right side should be row_constructor
    const right = where.binary_op.right;
    try std.testing.expect(right.* == .row_constructor);
    const right_rows = right.row_constructor;
    try std.testing.expectEqual(@as(usize, 2), right_rows.len);
    try std.testing.expect(right_rows[0].* == .integer_literal);
    try std.testing.expectEqual(@as(i64, 1), right_rows[0].integer_literal);
    try std.testing.expect(right_rows[1].* == .integer_literal);
    try std.testing.expectEqual(@as(i64, 2), right_rows[1].integer_literal);
}

test "parser: ROW(a, b) = ROW(1, 2) parses correctly" {
    var r = try testParseWithArena("SELECT * FROM t WHERE ROW(a, b) = ROW(1, 2)");
    defer r.deinit();

    // Verify it's a SELECT statement
    try std.testing.expect(r.stmt == .select);

    // Verify WHERE clause exists
    const sel = r.stmt.select;
    try std.testing.expect(sel.where != null);

    // Verify WHERE clause is a binary op
    const where = sel.where.?;
    try std.testing.expect(where.* == .binary_op);
    try std.testing.expectEqual(ast.BinaryOp.equal, where.binary_op.op);

    // Left side should be row_constructor
    const left = where.binary_op.left;
    try std.testing.expect(left.* == .row_constructor);
    const left_rows = left.row_constructor;
    try std.testing.expectEqual(@as(usize, 2), left_rows.len);

    // Right side should be row_constructor
    const right = where.binary_op.right;
    try std.testing.expect(right.* == .row_constructor);
    const right_rows = right.row_constructor;
    try std.testing.expectEqual(@as(usize, 2), right_rows.len);
}

test "parser: (a, b) IN ((1, 2), (3, 4)) parses to in_list with row_constructor" {
    var r = try testParseWithArena("SELECT * FROM t WHERE (a, b) IN ((1, 2), (3, 4))");
    defer r.deinit();

    // Verify it's a SELECT statement
    try std.testing.expect(r.stmt == .select);

    // Verify WHERE clause exists
    const sel = r.stmt.select;
    try std.testing.expect(sel.where != null);

    // Verify WHERE clause is an in_list
    const where = sel.where.?;
    try std.testing.expect(where.* == .in_list);

    const il = where.in_list;
    // expr should be row_constructor
    try std.testing.expect(il.expr.* == .row_constructor);
    const expr_rows = il.expr.row_constructor;
    try std.testing.expectEqual(@as(usize, 2), expr_rows.len);

    // list should have 2 row constructors
    try std.testing.expectEqual(@as(usize, 2), il.list.len);
    try std.testing.expect(il.list[0].* == .row_constructor);
    try std.testing.expect(il.list[1].* == .row_constructor);

    const list0 = il.list[0].row_constructor;
    try std.testing.expectEqual(@as(usize, 2), list0.len);
    try std.testing.expectEqual(@as(i64, 1), list0[0].integer_literal);
    try std.testing.expectEqual(@as(i64, 2), list0[1].integer_literal);

    const list1 = il.list[1].row_constructor;
    try std.testing.expectEqual(@as(usize, 2), list1.len);
    try std.testing.expectEqual(@as(i64, 3), list1[0].integer_literal);
    try std.testing.expectEqual(@as(i64, 4), list1[1].integer_literal);
}

test "parser: single-elem (a) = (1) parses as paren not row_constructor" {
    var r = try testParseWithArena("SELECT * FROM t WHERE (a) = (1)");
    defer r.deinit();

    // Verify it's a SELECT statement
    try std.testing.expect(r.stmt == .select);

    // Verify WHERE clause exists
    const sel = r.stmt.select;
    try std.testing.expect(sel.where != null);

    // Verify WHERE clause is a binary op
    const where = sel.where.?;
    try std.testing.expect(where.* == .binary_op);

    // Single-element parens should be .paren, not .row_constructor
    const left = where.binary_op.left;
    try std.testing.expect(left.* == .paren);
    try std.testing.expect(left.paren.* == .column_ref);

    const right = where.binary_op.right;
    try std.testing.expect(right.* == .paren);
    try std.testing.expect(right.paren.* == .integer_literal);
}

test "parse CYCLE clause on recursive CTE" {
    var r = try testParseWithArena(
        "WITH RECURSIVE t(id) AS (SELECT 1 UNION ALL SELECT id+1 FROM t WHERE id<5)" ++
            " CYCLE id SET is_cycle TO 1 DEFAULT 0 SELECT * FROM t",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 1), sel.with.queries.len);
    const cte = sel.with.queries[0];
    try std.testing.expect(cte.cycle != null);
    const cy = cte.cycle.?;
    try std.testing.expectEqual(@as(usize, 1), cy.columns.len);
    try std.testing.expectEqualStrings("id", cy.columns[0]);
    try std.testing.expectEqualStrings("is_cycle", cy.cycle_column);
    try std.testing.expect(cy.cycle_value.* == .integer_literal);
    try std.testing.expectEqual(@as(i64, 1), cy.cycle_value.integer_literal);
    try std.testing.expect(cy.no_cycle_value.* == .integer_literal);
    try std.testing.expectEqual(@as(i64, 0), cy.no_cycle_value.integer_literal);
}

test "parse CYCLE clause with text TO/DEFAULT values" {
    var r = try testParseWithArena(
        "WITH RECURSIVE t(id) AS (SELECT 1 UNION ALL SELECT id+1 FROM t WHERE id<3)" ++
            " CYCLE id SET status TO 'Y' DEFAULT 'N' SELECT * FROM t",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 1), sel.with.queries.len);
    const cy = sel.with.queries[0].cycle.?;
    try std.testing.expectEqualStrings("status", cy.cycle_column);
    // Values are string literals parsed as text
    try std.testing.expect(cy.cycle_value.* == .string_literal);
    try std.testing.expect(cy.no_cycle_value.* == .string_literal);
}

test "parse CYCLE clause without CYCLE (no cycle field)" {
    var r = try testParseWithArena(
        "WITH RECURSIVE cnt(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM cnt WHERE n<5)" ++
            " SELECT * FROM cnt",
    );
    defer r.deinit();
    const sel = r.stmt.select;
    try std.testing.expectEqual(@as(usize, 1), sel.with.queries.len);
    try std.testing.expect(sel.with.queries[0].cycle == null);
}

// ── MATCH_RECOGNIZE tests (SQL:2016 row pattern matching) ────────────

test "MATCH_RECOGNIZE: full clause parses into TableRef.match_recognize" {
    var r = try testParseWithArena(
        "SELECT * FROM t MATCH_RECOGNIZE (" ++
            "PARTITION BY p " ++
            "ORDER BY o " ++
            "MEASURES m AS alias1 " ++
            "ONE ROW PER MATCH " ++
            "AFTER MATCH SKIP PAST LAST ROW " ++
            "PATTERN (A B+ C?) " ++
            "DEFINE B AS cond1, C AS cond2" ++
            ") AS mr",
    );
    defer r.deinit();

    const sel = r.stmt.select;
    try std.testing.expect(sel.from != null);
    try std.testing.expect(sel.from.?.* == .match_recognize);

    const mr = sel.from.?.match_recognize;
    try std.testing.expectEqualStrings("mr", mr.alias.?);
    try std.testing.expectEqualStrings("t", mr.source.table_name.name);

    const spec = mr.spec;
    try std.testing.expectEqual(@as(usize, 1), spec.partition_by.len);
    try std.testing.expectEqual(@as(usize, 1), spec.order_by.len);
    try std.testing.expectEqual(@as(usize, 1), spec.measures.len);
    try std.testing.expectEqualStrings("alias1", spec.measures[0].alias);
    try std.testing.expectEqual(ast.RowsPerMatch.one_row, spec.rows_per_match);
    try std.testing.expectEqual(ast.AfterMatchSkip.past_last_row, spec.after_match_skip);
    try std.testing.expectEqual(@as(usize, 2), spec.define.len);
    try std.testing.expectEqualStrings("b", spec.define[0].variable);
    try std.testing.expectEqualStrings("c", spec.define[1].variable);
}

test "MATCH_RECOGNIZE: PATTERN with precedence (A (B | C)+ D?) parses correct nesting" {
    var r = try testParseWithArena(
        "SELECT * FROM t MATCH_RECOGNIZE (" ++
            "ORDER BY o " ++
            "PATTERN (A (B | C)+ D?) " ++
            "DEFINE B AS b_cond, C AS c_cond, D AS d_cond" ++
            ")",
    );
    defer r.deinit();

    const mr = r.stmt.select.from.?.match_recognize;
    const pattern = mr.spec.pattern;

    // Top level should be concat: [A, quantified(group(alternation(B,C)), +), quantified(D, ?)]
    try std.testing.expect(pattern.* == .concat);
    const concat_nodes = pattern.concat;
    try std.testing.expectEqual(@as(usize, 3), concat_nodes.len);

    // First node: A (variable)
    try std.testing.expect(concat_nodes[0].* == .variable);
    try std.testing.expectEqualStrings("a", concat_nodes[0].variable);

    // Second node: (B | C)+ (quantified group wrapping alternation)
    try std.testing.expect(concat_nodes[1].* == .quantified);
    const node_b_or_c = concat_nodes[1].quantified;
    try std.testing.expectEqual(ast.PatternQuantifier.one_or_more, node_b_or_c.quantifier);
    try std.testing.expect(node_b_or_c.node.* == .group);

    const group_alternation = node_b_or_c.node.group;
    try std.testing.expect(group_alternation.* == .alternation);
    const alt_nodes = group_alternation.alternation;
    try std.testing.expectEqual(@as(usize, 2), alt_nodes.len);
    try std.testing.expect(alt_nodes[0].* == .variable);
    try std.testing.expectEqualStrings("b", alt_nodes[0].variable);
    try std.testing.expect(alt_nodes[1].* == .variable);
    try std.testing.expectEqualStrings("c", alt_nodes[1].variable);

    // Third node: D? (quantified variable)
    try std.testing.expect(concat_nodes[2].* == .quantified);
    const node_d = concat_nodes[2].quantified;
    try std.testing.expectEqual(ast.PatternQuantifier.zero_or_one, node_d.quantifier);
    try std.testing.expect(node_d.node.* == .variable);
    try std.testing.expectEqualStrings("d", node_d.node.variable);
}

test "MATCH_RECOGNIZE: missing PATTERN clause returns parse error" {
    const result = testParseWithArena(
        "SELECT * FROM t MATCH_RECOGNIZE (" ++
            "ORDER BY o " ++
            "MEASURES m AS m1 " ++
            "DEFINE A AS a_cond" ++
            ")",
    );

    // Expect parse to fail because PATTERN is required
    try std.testing.expectError(error.ParseFailed, result);
}

test "MATCH_RECOGNIZE: ALL ROWS PER MATCH variant parses" {
    var r = try testParseWithArena(
        "SELECT * FROM t MATCH_RECOGNIZE (" ++
            "ORDER BY o " ++
            "ALL ROWS PER MATCH " ++
            "PATTERN (A+) " ++
            "DEFINE A AS a_cond" ++
            ")",
    );
    defer r.deinit();

    const spec = r.stmt.select.from.?.match_recognize.spec;
    try std.testing.expectEqual(ast.RowsPerMatch.all_rows, spec.rows_per_match);
}

test "MATCH_RECOGNIZE: AFTER MATCH SKIP TO NEXT ROW variant parses" {
    var r = try testParseWithArena(
        "SELECT * FROM t MATCH_RECOGNIZE (" ++
            "ORDER BY o " ++
            "AFTER MATCH SKIP TO NEXT ROW " ++
            "PATTERN (A+) " ++
            "DEFINE A AS a_cond" ++
            ")",
    );
    defer r.deinit();

    const spec = r.stmt.select.from.?.match_recognize.spec;
    try std.testing.expectEqual(ast.AfterMatchSkip.to_next_row, spec.after_match_skip);
}

test "MATCH_RECOGNIZE MEASURES: RUNNING keyword sets semantics to running" {
    var r = try testParseWithArena(
        "SELECT * FROM t MATCH_RECOGNIZE (" ++
            "ORDER BY o " ++
            "MEASURES RUNNING LAST(C.price) AS running_last " ++
            "PATTERN (A B+ C+) " ++
            "DEFINE B AS b_cond, C AS c_cond" ++
            ")",
    );
    defer r.deinit();

    const spec = r.stmt.select.from.?.match_recognize.spec;
    try std.testing.expectEqual(@as(usize, 1), spec.measures.len);
    try std.testing.expectEqualStrings("running_last", spec.measures[0].alias);
    try std.testing.expectEqual(ast.MeasureSemantics.running, spec.measures[0].semantics);
}

test "MATCH_RECOGNIZE MEASURES: FINAL keyword sets semantics to final" {
    var r = try testParseWithArena(
        "SELECT * FROM t MATCH_RECOGNIZE (" ++
            "ORDER BY o " ++
            "MEASURES FINAL LAST(C.price) AS final_last " ++
            "PATTERN (A B+ C+) " ++
            "DEFINE B AS b_cond, C AS c_cond" ++
            ")",
    );
    defer r.deinit();

    const spec = r.stmt.select.from.?.match_recognize.spec;
    try std.testing.expectEqual(@as(usize, 1), spec.measures.len);
    try std.testing.expectEqualStrings("final_last", spec.measures[0].alias);
    try std.testing.expectEqual(ast.MeasureSemantics.final, spec.measures[0].semantics);
}

test "MATCH_RECOGNIZE MEASURES: no keyword defaults to running semantics" {
    var r = try testParseWithArena(
        "SELECT * FROM t MATCH_RECOGNIZE (" ++
            "ORDER BY o " ++
            "MEASURES LAST(C.price) AS default_last " ++
            "PATTERN (A B+ C+) " ++
            "DEFINE B AS b_cond, C AS c_cond" ++
            ")",
    );
    defer r.deinit();

    const spec = r.stmt.select.from.?.match_recognize.spec;
    try std.testing.expectEqual(@as(usize, 1), spec.measures.len);
    try std.testing.expectEqualStrings("default_last", spec.measures[0].alias);
    try std.testing.expectEqual(ast.MeasureSemantics.running, spec.measures[0].semantics);
}

test "MATCH_RECOGNIZE MEASURES: multiple items with mixed semantics parse correctly" {
    var r = try testParseWithArena(
        "SELECT * FROM t MATCH_RECOGNIZE (" ++
            "ORDER BY o " ++
            "MEASURES " ++
            "  FINAL LAST(C.price) AS final_last, " ++
            "  RUNNING LAST(B.price) AS running_last, " ++
            "  LAST(A.price) AS default_last " ++
            "PATTERN (A B+ C+) " ++
            "DEFINE B AS b_cond, C AS c_cond" ++
            ")",
    );
    defer r.deinit();

    const spec = r.stmt.select.from.?.match_recognize.spec;
    try std.testing.expectEqual(@as(usize, 3), spec.measures.len);

    // First measure: FINAL
    try std.testing.expectEqualStrings("final_last", spec.measures[0].alias);
    try std.testing.expectEqual(ast.MeasureSemantics.final, spec.measures[0].semantics);

    // Second measure: RUNNING
    try std.testing.expectEqualStrings("running_last", spec.measures[1].alias);
    try std.testing.expectEqual(ast.MeasureSemantics.running, spec.measures[1].semantics);

    // Third measure: default (RUNNING)
    try std.testing.expectEqualStrings("default_last", spec.measures[2].alias);
    try std.testing.expectEqual(ast.MeasureSemantics.running, spec.measures[2].semantics);
}

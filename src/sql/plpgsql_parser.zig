//! Reads the body of a function in PL/pgSQL. The SQL in it goes through the parser of statements,
//! which stands on the same tokens.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const condition_names = @import("condition_names.zig");
const parser_mod = @import("parser.zig");
const Parser = parser_mod.Parser;
const schema = @import("schema.zig");
const tokenizer = @import("tokenizer.zig");
const Token = tokenizer.Token;
const Tokenizer = tokenizer.Tokenizer;
const Conflict = @import("typing.zig").Variables.Conflict;
const tree = @import("plpgsql_tree.zig");
const Place = tree.Place;
const Scope = tree.Scope;
const Sql = tree.Sql;
const Statement = tree.Statement;

pub const Error = Parser.Error;

/// A body, and what its caller gives it.
pub const Source = struct {
    text: []const u8,
    /// The name of the function, which can stand before those of the parameters.
    name: []const u8,
    /// The variables that are there when the body begins.
    given: []const tree.Variable,
    /// How many of these are parameters. They come first.
    parameter_count: usize = 0,
    returns: Returns,

    pub const Returns = struct {
        /// Any number of rows, and not one.
        is_set: bool = false,
        is_procedure: bool = false,
        value: enum {
            /// RETURN has it.
            one,
            /// The OUT parameters have it.
            outputs,
            nothing,
        },
    };
};

pub const Reader = struct {
    /// Stands on the tokens of the body.
    sql: Parser,
    /// Those of `sql`, to be changed.
    tokens: []Token,
    arena: Allocator,
    variables: std.ArrayList(tree.Variable) = .empty,
    scope: *Scope,
    returns: Source.Returns,
    sql_count: u32 = 0,
    /// The levels of blocks around the place that is read.
    depth: u32 = 0,

    /// `arena` owns all that this makes.
    pub fn init(arena: *ast.AstArena, source: *const Source) Error!Reader {
        const gpa = arena.allocator();
        var sql: Parser = try .init(gpa, try gpa.dupe(u8, source.text), arena);
        const tokens = try readTokens(gpa, sql.written);
        sql.tokens = tokens;
        const scope = try gpa.create(Scope);
        const label = schema.ownName(source.name);
        scope.* = .{ .label = label, .kind = .function, .outer = null };
        var reader: Reader = .{
            .sql = sql,
            .tokens = tokens,
            .arena = gpa,
            .scope = scope,
            .returns = source.returns,
        };
        for (source.given) |variable| {
            const place = try reader.addVariable(variable);
            if (variable.name.len > 0) try scope.add(gpa, variable.name, place);
        }
        return reader;
    }

    /// The tokens of SQL, but `:=` and `..` are one each.
    fn readTokens(arena: Allocator, text: []const u8) Error![]Token {
        var words: Tokenizer = .init(text);
        var tokens: std.ArrayList(Token) = .empty;
        while (true) {
            var token = words.next();
            const rest = text[token.start..];
            if (std.mem.startsWith(u8, rest, ":=")) {
                token = .{ .type = .invalid, .start = token.start, .len = 2 };
                words.pos = token.start + 2;
            } else if (rest.len > 0 and (rest[0] == '.' or std.ascii.isDigit(rest[0]))) {
                // `1..10` begins with the number `1.` for SQL.
                const end = @min(rest.len, token.len + 1);
                if (std.mem.find(u8, rest[0..end], "..")) |length| {
                    if (length > 0) try tokens.append(arena, .{
                        .type = .integer_literal,
                        .start = token.start,
                        .len = @intCast(length),
                    });
                    const start: u32 = @intCast(token.start + length);
                    token = .{ .type = .invalid, .start = start, .len = 2 };
                    words.pos = start + 2;
                }
            }
            try tokens.append(arena, token);
            if (token.type == .eof) return tokens.items;
        }
    }

    pub fn parse(self: *Reader) Error!tree.Body {
        var conflict: Conflict = .refused;
        while (self.sql.lexeme(self.sql.peek()).len > 0 and
            self.sql.written[self.sql.peek().start] == '#')
        {
            _ = self.sql.advance();
            if (try self.readOption()) |own| conflict = own;
        }
        const label = try self.readLabel();
        const block = try self.readBlock(label);
        _ = self.sql.match(.semicolon);
        if (!self.sql.check(.eof)) return self.sql.failWith("expected the end of the body");
        return .{
            .variables = self.variables.items,
            .main = .{ .line = block.line, .action = .{ .block = block } },
            .source = self.sql.source,
            .sql_count = self.sql_count,
            .conflict = conflict,
        };
    }

    /// `variable_conflict use_column` and its like, which stand behind a `#`.
    fn readOption(self: *Reader) Error!?Conflict {
        const sql = &self.sql;
        if (sql.matchWord("print_strict_params")) {
            const is_whole = sql.match(.kw_on) or sql.matchWord("off");
            if (!is_whole) return sql.failWith("expected ON or OFF");
            return null;
        }
        try sql.expectWord("variable_conflict");
        if (sql.matchWord("use_variable")) return .variable;
        if (sql.matchWord("use_column")) return .column;
        try sql.expectWord("error");
        return .refused;
    }

    /// The body of a function in SQL, which has nothing but statements.
    pub fn parseSql(self: *Reader) Error!tree.Body {
        const sql = &self.sql;
        var statements: std.ArrayList(Statement) = .empty;
        while (true) {
            while (sql.match(.semicolon)) {}
            const start = sql.peek();
            if (start.type == .eof) break;
            const first = sql.pos;
            _ = try sql.parseStatement();
            const has_end = self.tokens[sql.pos - 1].type == .semicolon;
            const end = sql.pos - @intFromBool(has_end);
            const own = try self.addSql(.statement, first, end);
            const line = 1 + std.mem.countScalar(u8, sql.written[0..start.start], '\n');
            try statements.append(self.arena, .{
                .line = @intCast(line),
                .action = .{ .run = .{ .sql = own, .into = null } },
            });
        }
        return .{
            .variables = self.variables.items,
            .main = .{ .line = 1, .action = .{ .block = .{
                .line = 1,
                .variables = &.{},
                .statements = statements.items,
                .handlers = null,
            } } },
            .source = sql.source,
            .sql_count = self.sql_count,
            // As in PostgreSQL, where a parameter has the last word.
            .conflict = .column,
        };
    }

    // ── Names ──

    fn addVariable(self: *Reader, variable: tree.Variable) Error!u32 {
        try self.variables.append(self.arena, variable);
        return @intCast(self.variables.items.len - 1);
    }

    /// Begins the names of a block. The caller puts the ones around it back.
    fn openScope(self: *Reader, kind: Scope.Kind, label: []const u8) Error!*Scope {
        const outer = self.scope;
        const scope = try self.arena.create(Scope);
        scope.* = .{ .label = label, .kind = kind, .outer = outer };
        self.scope = scope;
        return outer;
    }

    /// `<<label>>`, or an empty text if there is none.
    fn readLabel(self: *Reader) Error![]const u8 {
        if (!self.sql.match(.left_shift)) return "";
        const label = try self.sql.expectIdentifier();
        _ = try self.sql.expect(.right_shift);
        return label;
    }

    /// The label can stand behind END once more.
    fn endLabel(self: *Reader, label: []const u8) Error!void {
        const token = self.sql.peek();
        if (!Parser.isName(token)) return;
        const name = try self.sql.expectIdentifier();
        if (std.ascii.eqlIgnoreCase(name, label) and label.len > 0) return;
        const text = "end label \"{s}\" differs from the label of the block";
        return self.sql.refuse(token, "42601", text, .{name});
    }

    fn isAt(self: *const Reader, text: []const u8) bool {
        const token = self.sql.peek();
        return token.type == .invalid and std.mem.eql(u8, self.sql.lexeme(token), text);
    }

    fn takeText(self: *Reader, text: []const u8) bool {
        if (!self.isAt(text)) return false;
        _ = self.sql.advance();
        return true;
    }

    /// `:=` or `=`
    fn takeAssignment(self: *Reader) bool {
        return self.takeText(":=") or self.sql.match(.equals);
    }

    fn endStatement(self: *Reader) Error!void {
        _ = try self.sql.expect(.semicolon);
    }

    fn enter(self: *Reader) Error!void {
        self.depth += 1;
        if (self.depth <= parser_mod.depth_max) return;
        const text = "the body is nested deeper than {d} levels";
        return self.sql.refuse(self.sql.peek(), "54001", text, .{parser_mod.depth_max});
    }

    // ── Blocks ──

    fn readBlock(self: *Reader, label: []const u8) Error!tree.Block {
        try self.enter();
        defer self.depth -= 1;
        const outer = try self.openScope(.block, label);
        defer self.scope = outer;
        var variables: std.ArrayList(u32) = .empty;
        while (self.sql.matchWord("declare")) {
            while (!self.sql.checkWord("begin") and !self.sql.checkWord("declare")) {
                try variables.append(self.arena, try self.readDeclaration() orelse continue);
            }
        }
        const line = self.lineHere();
        try self.sql.expectWord("begin");
        const statements = try self.readStatements();
        const handlers = if (self.sql.matchWord("exception")) try self.readHandlers() else null;
        try self.sql.expectWord("end");
        try self.endLabel(label);
        return .{
            .line = line,
            .variables = variables.items,
            .statements = statements,
            .handlers = handlers,
        };
    }

    /// Returns the place of a new variable, or null for another name of one.
    fn readDeclaration(self: *Reader) Error!?u32 {
        const sql = &self.sql;
        const token = sql.peek();
        const name = try sql.expectIdentifier();
        for (self.scope.names.items) |*own| if (std.ascii.eqlIgnoreCase(own.name, name)) {
            return sql.refuse(token, "42601", "duplicate declaration at or near \"{s}\"", .{name});
        };
        if (sql.matchWords(&.{ "alias", "for" })) {
            const other = sql.peek();
            const place = if (sql.match(.numbered_placeholder)) place: {
                const number = std.fmt.parseInt(u32, sql.lexeme(other)[1..], 10) catch 0;
                break :place if (number > 0) number - 1 else null;
            } else self.scope.find("", try sql.expectIdentifier());
            if (place == null or place.? >= self.variables.items.len) {
                const text = "variable \"{s}\" does not exist";
                return sql.refuse(other, "42704", text, .{sql.nameOf(other)});
            }
            try self.endStatement();
            try self.scope.add(self.arena, name, place.?);
            return null;
        }
        if (try self.readCursorKind()) |kind| return try self.declareCursor(name, kind);
        const is_constant = sql.matchWord("constant");
        const own_type = try self.readVariableType();
        const is_not_null = sql.matchWords(&.{ "not", "null" });
        const has_value = sql.matchWord("default") or self.takeAssignment();
        const initial = if (has_value) try self.readFirstValue() else null;
        if (is_not_null and initial == null) {
            const text = "variable \"{s}\" must have a default value, since it's declared NOT NULL";
            return sql.refuse(token, "22004", text, .{name});
        }
        try self.endStatement();
        const place = try self.addVariable(.{
            .name = name,
            .type = own_type,
            .is_constant = is_constant,
            .is_not_null = is_not_null,
            .initial = initial,
        });
        try self.scope.add(self.arena, name, place);
        return place;
    }

    /// It can read the variables before it, but not itself: `DECLARE total int := total + 1` has
    /// the `total` of the block around it.
    fn readFirstValue(self: *Reader) Error!*Sql {
        const own = self.scope;
        defer self.scope = own;
        self.scope = try self.scopeUntilNow();
        return self.readExpression();
    }

    /// The names that there are, without those that come later in the block.
    fn scopeUntilNow(self: *Reader) Error!*Scope {
        const scope = try self.arena.create(Scope);
        scope.* = self.scope.*;
        scope.names = .empty;
        try scope.names.appendSlice(self.arena, self.scope.names.items);
        return scope;
    }

    fn readVariableType(self: *Reader) Error!tree.VariableType {
        const sql = &self.sql;
        const start = sql.pos;
        const token = sql.peek();
        if (sql.matchWord("record")) return .record;
        // `name%TYPE`, `table.column%TYPE`, `public.table.column%TYPE` and `table%ROWTYPE`
        var names: std.ArrayList([]const u8) = .empty;
        while (Parser.isName(sql.peek())) {
            try names.append(self.arena, sql.nameOf(sql.advance()));
            if (!sql.match(.dot)) break;
        }
        if (names.items.len > 0 and sql.match(.percent)) {
            const path = names.items;
            const is_row = sql.matchWord("rowtype");
            if (!is_row) try sql.expectWord("type");
            if (!is_row and path.len == 1) if (self.scope.find("", path[0])) |variable| {
                return self.variables.items[variable].type;
            };
            const table_parts = if (is_row) path else path[0 .. path.len - 1];
            const table: ?[]const u8 = switch (table_parts.len) {
                1 => try schema.find(sql, .relation, table_parts[0]),
                2 => try schema.joined(sql, table_parts[0], table_parts[1]),
                else => null,
            };
            if (table) |own| {
                if (is_row) return .{ .row = own };
                return .{ .column = .{ .table = own, .name = path[path.len - 1] } };
            }
            const text = "variable \"{s}\" does not exist";
            return sql.refuse(token, "42704", text, .{sql.nameOf(token)});
        }
        sql.pos = start;
        const found = try sql.parseTypeName() orelse {
            if (try sql.parseRowType()) |table| return .{ .row = table };
            const text = "type \"{s}\" does not exist";
            return sql.refuse(token, "42704", text, .{sql.nameOf(token)});
        };
        return .{ .plain = .fromAst(found.data_type, found.modifier) };
    }

    fn readHandlers(self: *Reader) Error!tree.Handlers {
        const outer = try self.openScope(.block, "");
        defer self.scope = outer;
        const text: tree.VariableType = .{ .plain = .{ .column_type = .text } };
        const state = try self.addVariable(.{ .name = "sqlstate", .type = text });
        const message = try self.addVariable(.{ .name = "sqlerrm", .type = text });
        try self.scope.add(self.arena, "sqlstate", state);
        try self.scope.add(self.arena, "sqlerrm", message);
        var items: std.ArrayList(tree.Handler) = .empty;
        while (self.sql.matchWord("when")) {
            var codes: std.ArrayList(?[5]u8) = .empty;
            while (true) {
                try self.readCondition(&codes);
                if (!self.sql.matchWord("or")) break;
            }
            try self.sql.expectWord("then");
            const statements = try self.readStatements();
            try items.append(self.arena, .{ .codes = codes.items, .statements = statements });
        }
        if (items.items.len == 0) return self.sql.failWith("expected WHEN");
        return .{ .state = state, .message = message, .items = items.items };
    }

    /// `unique_violation`, `SQLSTATE '23505'` or `OTHERS`
    fn readCondition(self: *Reader, codes: *std.ArrayList(?[5]u8)) Error!void {
        if (self.sql.matchWord("others")) return codes.append(self.arena, null);
        if (self.sql.matchWord("sqlstate")) return codes.append(self.arena, try self.readCode());
        const token = self.sql.peek();
        const name = try self.sql.expectIdentifier();
        const count = codes.items.len;
        for (&condition_names.conditions) |*condition| {
            if (!std.mem.eql(u8, condition.name, name)) continue;
            try codes.append(self.arena, condition.code.*);
        }
        if (codes.items.len > count) return;
        const text = "unrecognized exception condition \"{s}\"";
        return self.sql.refuse(token, "42704", text, .{name});
    }

    fn readCode(self: *Reader) Error![5]u8 {
        const token = try self.sql.expect(.string_literal);
        const text = try self.sql.stringText(token);
        if (condition_names.isCode(text)) return text[0..5].*;
        return self.sql.refuse(token, "42601", "invalid SQLSTATE code", .{});
    }

    // ── SQL ──

    fn addSql(self: *Reader, kind: Sql.Kind, first: u32, end: u32) Error!*Sql {
        const start = self.tokens[first].start;
        const text_end = self.tokens[end].start;
        const sql = try self.arena.create(Sql);
        sql.* = .{
            .scope = self.scope,
            .kind = kind,
            .tokens = try self.arena.dupe(Token, self.tokens[first..end]),
            .text = std.mem.trim(u8, self.sql.written[start..text_end], " \t\r\n"),
            .number = self.sql_count,
        };
        self.sql_count += 1;
        return sql;
    }

    fn readExpression(self: *Reader) Error!*Sql {
        const first = self.sql.pos;
        _ = try self.sql.parseExpr(0);
        switch (self.sql.peek().type) {
            .kw_from, .kw_where, .kw_order, .kw_limit => {},
            else => return self.addSql(.expression, first, self.sql.pos),
        }
        // There is a token before each expression, and it is done with.
        const before = &self.tokens[first - 1];
        const outer = before.type;
        defer before.type = outer;
        before.type = .kw_select;
        self.sql.pos = first - 1;
        _ = try self.sql.parseSelect();
        return self.addSql(.query, first - 1, self.sql.pos);
    }

    /// Any number of expressions with commas between them.
    fn readExpressions(self: *Reader) Error![]const *Sql {
        var list: std.ArrayList(*Sql) = .empty;
        while (true) {
            try list.append(self.arena, try self.readExpression());
            if (!self.sql.match(.comma)) return list.items;
        }
    }

    /// A statement and its semicolon. `into` gets what stands behind INTO, if it can have that.
    fn readSql(self: *Reader, into: ?*?tree.Into) Error!*Sql {
        const first = self.sql.pos;
        var start = first;
        if (into) |found| if (self.findInto()) |place| {
            self.sql.pos = place + 1;
            const is_strict = self.sql.matchWord("strict");
            found.* = .{ .places = try self.readPlaces(), .is_strict = is_strict };
            // The rest of the statement moves together.
            start = first + (self.sql.pos - place);
            std.mem.copyBackwards(
                Token,
                self.tokens[start..self.sql.pos],
                self.tokens[first..place],
            );
        };
        self.sql.pos = start;
        _ = try self.sql.parseStatement();
        const is_whole = self.tokens[self.sql.pos - 1].type == .semicolon;
        if (!is_whole) return self.sql.failWith("expected ';'");
        const sql = try self.addSql(.statement, start, self.sql.pos - 1);
        return sql;
    }

    /// The INTO of a statement that says where its row goes, and not the one behind INSERT.
    fn findInto(self: *const Reader) ?u32 {
        var level: usize = 0;
        for (self.tokens[self.sql.pos..], self.sql.pos..) |token, i| switch (token.type) {
            .left_paren, .left_bracket => level += 1,
            .right_paren, .right_bracket => level -|= 1,
            .semicolon, .eof => return null,
            .kw_into => {
                if (level > 0 or i == self.sql.pos) continue;
                const before = self.tokens[i - 1].type;
                if (before != .kw_insert and before != .kw_merge) return @intCast(i);
            },
            else => {},
        };
        return null;
    }

    /// A query that ends with LOOP.
    fn readLoopQuery(self: *Reader) Error!tree.Query {
        if (self.sql.matchWord("execute")) {
            const query = try self.readDynamic();
            try self.sql.expectWord("loop");
            return .{ .dynamic = query };
        }
        const end = self.findWord("loop") orelse return self.sql.failWith("expected LOOP");
        self.tokens[end].type = .semicolon;
        return .{ .plain = try self.readSql(null) };
    }

    fn findWord(self: *const Reader, word: []const u8) ?usize {
        var level: usize = 0;
        for (self.tokens[self.sql.pos..], self.sql.pos..) |token, i| switch (token.type) {
            .left_paren => level += 1,
            .right_paren => level -|= 1,
            .semicolon, .eof => return null,
            .quoted_identifier, .string_literal => {},
            else => {
                if (level > 0) continue;
                if (std.ascii.eqlIgnoreCase(self.sql.lexeme(token), word)) return i;
            },
        };
        return null;
    }

    // ── Places ──

    fn readPlaces(self: *Reader) Error![]const Place {
        var places: std.ArrayList(Place) = .empty;
        while (true) {
            try places.append(self.arena, try self.readPlace());
            if (!self.sql.match(.comma)) return places.items;
        }
    }

    /// `name`, `label.name`, `record.field` or `label.record.field`, with `[1]` or `.field` behind
    /// it.
    fn readPlace(self: *Reader) Error!Place {
        const sql = &self.sql;
        const token = sql.peek();
        const first = try sql.expectIdentifier();
        var place: Place = undefined;
        if (self.scope.find("", first)) |variable| {
            place = .{ .variable = variable };
        } else if (sql.match(.dot)) {
            const name = try sql.expectIdentifier();
            const variable = self.scope.find(first, name) orelse return self.unknown(token);
            place = .{ .variable = variable };
        } else return self.unknown(token);
        place.steps = try self.readSteps();
        const variable = &self.variables.items[place.variable];
        if (!variable.is_constant) return place;
        const text = "variable \"{s}\" is declared CONSTANT";
        return sql.refuse(token, "22005", text, .{variable.name});
    }

    fn readSteps(self: *Reader) Error![]const tree.Step {
        var steps: std.ArrayList(tree.Step) = .empty;
        while (true) {
            if (self.sql.match(.dot)) {
                try steps.append(self.arena, .{ .field = try self.sql.expectIdentifier() });
                continue;
            }
            const subscripts = try self.readSubscripts();
            if (subscripts.len == 0) return steps.items;
            try steps.append(self.arena, .{ .subscripts = subscripts });
        }
    }

    fn readSubscripts(self: *Reader) Error![]const tree.Subscript {
        const sql = &self.sql;
        var subscripts: std.ArrayList(tree.Subscript) = .empty;
        while (sql.match(.left_bracket)) {
            const first = if (sql.checkColon()) null else try self.readExpression();
            const is_slice = sql.matchColon();
            const last = if (!is_slice)
                first
            else if (sql.check(.right_bracket)) null else try self.readExpression();
            _ = try sql.expect(.right_bracket);
            try subscripts.append(self.arena, .{
                .first = if (is_slice) first else null,
                .last = last,
                .is_slice = is_slice,
            });
        }
        return subscripts.items;
    }

    fn unknown(self: *Reader, token: Token) Error {
        const text = "\"{s}\" is not a known variable";
        return self.sql.refuse(token, "42601", text, .{self.sql.nameOf(token)});
    }

    /// Whether `name[1].field :=` or its like comes.
    fn isAssignment(self: *const Reader) bool {
        var i = self.sql.pos;
        if (!Parser.isName(self.tokens[i])) return false;
        i += 1;
        var level: usize = 0;
        while (true) : (i += 1) switch (self.tokens[i].type) {
            .left_bracket => level += 1,
            .right_bracket => level -|= 1,
            .eof, .semicolon => return false,
            .invalid => if (level == 0) {
                return std.mem.eql(u8, self.sql.lexeme(self.tokens[i]), ":=");
            },
            .equals => if (level == 0) return true,
            .dot => i += @intFromBool(level == 0),
            else => if (level == 0) return false,
        };
    }

    // ── Statements ──

    fn readStatements(self: *Reader) Error![]const Statement {
        try self.enter();
        defer self.depth -= 1;
        var statements: std.ArrayList(Statement) = .empty;
        while (!self.isAtEnd()) {
            if (self.sql.check(.eof)) return self.sql.failWith("expected END");
            try statements.append(self.arena, try self.readStatement());
        }
        return statements.items;
    }

    fn isAtEnd(self: *const Reader) bool {
        for ([_][]const u8{ "end", "exception", "else", "elsif", "elseif", "when" }) |word| {
            if (self.sql.checkWord(word)) return true;
        }
        return false;
    }

    fn readStatement(self: *Reader) Error!Statement {
        const line = self.lineHere();
        const label = try self.readLabel();
        const action = try self.readAction(label);
        return .{
            .line = if (action == .block) action.block.line else line,
            .label = label,
            .action = action,
        };
    }

    /// The line of the next token.
    fn lineHere(self: *Reader) u32 {
        const start = self.sql.peek().start;
        return @intCast(1 + std.mem.countScalar(u8, self.sql.written[0..start], '\n'));
    }

    const Read = *const fn (*Reader) Error!tree.Action;

    const readers = [_]struct { []const u8, Read }{
        .{ "if", readIf },           .{ "case", readCase },
        .{ "exit", readExit },       .{ "continue", readContinue },
        .{ "return", readReturn },   .{ "raise", readRaise },
        .{ "perform", readPerform }, .{ "execute", readExecute },
        .{ "get", readDiagnostics }, .{ "assert", readAssert },
        .{ "null", readNothing },    .{ "open", readOpen },
        .{ "fetch", readFetch },     .{ "move", readMove },
        .{ "close", readClose },     .{ "call", readCall },
        .{ "commit", readCommit },   .{ "rollback", readRollback },
    };

    fn readAction(self: *Reader, label: []const u8) Error!tree.Action {
        const sql = &self.sql;
        if (self.isAssignment()) {
            const place = try self.readPlace();
            _ = self.takeAssignment();
            const value = try self.readExpression();
            // The value is what SELECT gives, so it can have a name there. Nothing uses it.
            if (sql.match(.kw_as)) _ = try sql.expectIdentifier();
            try self.endStatement();
            return .{ .assign = .{ .place = place, .value = value } };
        }
        if (sql.checkWord("declare") or sql.checkWord("begin")) {
            const block = try self.readBlock(label);
            try self.endStatement();
            return .{ .block = block };
        }
        for ([_][]const u8{ "loop", "while", "for", "foreach" }) |word| {
            if (sql.checkWord(word)) return .{ .loop = try self.readLoop(label) };
        }
        for (readers) |reader| {
            const word, const read = reader;
            if (sql.matchWord(word)) return read(self);
        }
        var into: ?tree.Into = null;
        const can_have_into = switch (sql.peek().type) {
            .kw_select, .kw_with, .kw_values, .kw_table => true,
            .kw_insert, .kw_update, .kw_delete, .kw_merge => true,
            .kw_explain, .kw_show => true,
            else => false,
        };
        if (can_have_into) {
            const statement = try self.readSql(&into);
            return .{ .run = .{ .sql = statement, .into = into } };
        }
        return .{ .run = .{ .sql = try self.readOther(), .into = null } };
    }

    /// A statement such as CREATE TABLE. It is parsed when it runs, because it can name what the
    /// ones before it make.
    fn readOther(self: *Reader) Error!*Sql {
        const first = self.sql.pos;
        if (!Parser.isName(self.sql.peek())) return self.sql.failWith("expected a statement");
        while (!self.sql.check(.semicolon)) {
            if (self.sql.check(.eof)) return self.sql.failWith("expected ';'");
            _ = self.sql.advance();
        }
        const statement = try self.addSql(.statement, first, self.sql.pos);
        try self.endStatement();
        return statement;
    }

    fn readIf(self: *Reader) Error!tree.Action {
        var branches: std.ArrayList(tree.Branch) = .empty;
        while (true) {
            const condition = try self.readExpression();
            try self.sql.expectWord("then");
            const statements = try self.readStatements();
            try branches.append(self.arena, .{ .condition = condition, .statements = statements });
            if (!self.sql.matchWord("elsif") and !self.sql.matchWord("elseif")) break;
        }
        const otherwise = if (self.sql.matchWord("else")) try self.readStatements() else &.{};
        try self.sql.expectWord("end");
        try self.sql.expectWord("if");
        try self.endStatement();
        return .{ .choose = .{
            .is_case = false,
            .branches = branches.items,
            .otherwise = otherwise,
        } };
    }

    /// `CASE x WHEN 1, 2 THEN` is `IF x IN (1, 2) THEN`.
    fn readCase(self: *Reader) Error!tree.Action {
        const operand_start = self.sql.pos;
        const has_operand = !self.sql.checkWord("when");
        if (has_operand) _ = try self.readExpression();
        const operand = self.tokens[operand_start..self.sql.pos];
        var branches: std.ArrayList(tree.Branch) = .empty;
        while (self.sql.matchWord("when")) {
            const first = self.sql.pos;
            const values = try self.readExpressions();
            const condition = values[0];
            if (has_operand) {
                const own = self.tokens[first..self.sql.pos];
                condition.tokens = try self.membership(operand, own);
            } else if (values.len > 1) return self.sql.failWith("expected THEN");
            try self.sql.expectWord("then");
            const statements = try self.readStatements();
            try branches.append(self.arena, .{ .condition = condition, .statements = statements });
        }
        if (branches.items.len == 0) return self.sql.failWith("expected WHEN");
        const otherwise = if (self.sql.matchWord("else")) try self.readStatements() else null;
        try self.sql.expectWord("end");
        try self.sql.expectWord("case");
        try self.endStatement();
        return .{ .choose = .{
            .is_case = true,
            .branches = branches.items,
            .otherwise = otherwise,
        } };
    }

    /// The tokens of `(operand) IN (values)`.
    fn membership(
        self: *Reader,
        operand: []const Token,
        values: []const Token,
    ) Allocator.Error![]const Token {
        const start = operand[0].start;
        const open = [_]Token{.{ .type = .left_paren, .start = start, .len = 0 }};
        const close = [_]Token{.{ .type = .right_paren, .start = start, .len = 0 }};
        const in = [_]Token{.{ .type = .kw_in, .start = start, .len = 0 }};
        const parts = [_][]const Token{ &open, operand, &close, &in, &open, values, &close };
        return std.mem.concat(self.arena, Token, &parts);
    }

    fn readExit(self: *Reader) Error!tree.Action {
        return self.readLeave(false);
    }

    fn readContinue(self: *Reader) Error!tree.Action {
        return self.readLeave(true);
    }

    fn readLeave(self: *Reader, is_continue: bool) Error!tree.Action {
        const start = self.sql.peek();
        const has_label = Parser.isName(start) and !self.sql.checkWord("when");
        const label = if (has_label) try self.sql.expectIdentifier() else "";
        try self.checkLabel(start, is_continue, label);
        const condition = if (self.sql.matchWord("when")) try self.readExpression() else null;
        try self.endStatement();
        return .{ .leave = .{
            .is_continue = is_continue,
            .label = label,
            .condition = condition,
        } };
    }

    /// EXIT and CONTINUE need a loop around them, or the block or the loop with the label.
    fn checkLabel(
        self: *Reader,
        token: Token,
        is_continue: bool,
        label: []const u8,
    ) Error!void {
        const word = if (is_continue) "CONTINUE" else "EXIT";
        var next: ?*const Scope = self.scope;
        while (next) |scope| : (next = scope.outer) {
            if (label.len == 0) {
                if (scope.kind == .loop) return;
                continue;
            }
            const is_meant = scope.kind != .function and
                std.ascii.eqlIgnoreCase(scope.label, label);
            if (!is_meant) continue;
            if (!is_continue or scope.kind == .loop) return;
            const text = "block label \"{s}\" cannot be used in CONTINUE";
            return self.sql.refuse(token, "42601", text, .{label});
        }
        if (label.len == 0) {
            const text = "{s} cannot be used outside a loop";
            const more = if (is_continue) "" else ", unless it has a label";
            return self.sql.refuse(token, "42601", text ++ "{s}", .{ word, more });
        }
        const text = "there is no label \"{s}\" attached to any block or loop enclosing this " ++
            "statement";
        return self.sql.refuse(token, "42601", text, .{label});
    }

    fn readReturn(self: *Reader) Error!tree.Action {
        const start = self.sql.peek();
        const returns = self.returns;
        if (self.sql.matchWord("next")) {
            if (!returns.is_set) {
                const text = "cannot use RETURN NEXT in a non-SETOF function";
                return self.sql.refuse(start, "42804", text, .{});
            }
            if (returns.value == .outputs) {
                if (self.sql.match(.semicolon)) return .{ .give_next = null };
                const text = "RETURN NEXT cannot have a parameter in function with OUT parameters";
                return self.sql.refuse(start, "42804", text, .{});
            }
            const value = try self.readExpression();
            try self.endStatement();
            return .{ .give_next = value };
        }
        if (self.sql.matchWord("query")) {
            if (!returns.is_set) {
                const text = "cannot use RETURN QUERY in a non-SETOF function";
                return self.sql.refuse(start, "42804", text, .{});
            }
            if (!self.sql.matchWord("execute")) {
                return .{ .give_query = .{ .plain = try self.readSql(null) } };
            }
            const query = try self.readDynamic();
            try self.endStatement();
            return .{ .give_query = .{ .dynamic = query } };
        }
        const has_no_value = returns.is_set or returns.value != .one;
        if (self.sql.match(.semicolon)) {
            if (has_no_value) return .{ .give = null };
            const text = "missing expression at or near \";\"";
            return self.sql.refuse(start, "42601", text, .{});
        }
        if (has_no_value) {
            if (returns.is_procedure) {
                const text = "RETURN cannot have a parameter in a procedure";
                return self.sql.refuse(start, "42601", text, .{});
            }
            const kind: []const u8 = if (returns.is_set)
                "returning set"
            else if (returns.value == .nothing)
                "returning void"
            else
                "with OUT parameters";
            const text = "RETURN cannot have a parameter in function {s}";
            return self.sql.refuse(start, "42804", text, .{kind});
        }
        const value = try self.readExpression();
        try self.endStatement();
        return .{ .give = value };
    }

    fn readPerform(self: *Reader) Error!tree.Action {
        // The rest is a query without its first word.
        self.sql.pos -= 1;
        self.tokens[self.sql.pos].type = .kw_select;
        return .{ .perform = try self.readSql(null) };
    }

    fn readDynamic(self: *Reader) Error!tree.Dynamic {
        const text = try self.readExpression();
        const has_arguments = self.sql.matchWord("using");
        const arguments = if (has_arguments) try self.readExpressions() else &.{};
        return .{ .text = text, .arguments = arguments };
    }

    fn readExecute(self: *Reader) Error!tree.Action {
        const text = try self.readExpression();
        var into: ?tree.Into = null;
        var arguments: []const *Sql = &.{};
        while (!self.sql.check(.semicolon)) {
            if (into == null and self.sql.match(.kw_into)) {
                const is_strict = self.sql.matchWord("strict");
                into = .{ .places = try self.readPlaces(), .is_strict = is_strict };
            } else if (arguments.len == 0 and self.sql.matchWord("using")) {
                arguments = try self.readExpressions();
            } else return self.sql.failWith("expected ';'");
        }
        try self.endStatement();
        const query: tree.Dynamic = .{ .text = text, .arguments = arguments };
        return .{ .execute = .{ .query = query, .into = into } };
    }

    fn readDiagnostics(self: *Reader) Error!tree.Action {
        const is_stacked = self.sql.matchWord("stacked");
        if (!is_stacked) _ = self.sql.matchWord("current");
        try self.sql.expectWord("diagnostics");
        var items: std.ArrayList(tree.Diagnosis) = .empty;
        while (true) {
            const place = try self.readPlace();
            if (!self.takeAssignment()) return self.sql.failWith("expected '='");
            const token = self.sql.peek();
            const name = try self.sql.expectIdentifier();
            var buffer: [32]u8 = undefined;
            const lower = std.ascii.lowerString(buffer[0..@min(name.len, buffer.len)], name[0..@min(
                name.len,
                buffer.len,
            )]);
            const item = std.meta.stringToEnum(tree.Diagnosis.Item, lower);
            const is_own = item == .row_count;
            if (item == null or is_own == is_stacked) {
                const text = "diagnostics item {s} is not allowed or not supported here";
                return self.sql.refuse(token, "42601", text, .{name});
            }
            try items.append(self.arena, .{ .place = place, .item = item.? });
            if (!self.sql.match(.comma)) break;
        }
        try self.endStatement();
        return .{ .diagnose = .{ .items = items.items, .is_stacked = is_stacked } };
    }

    fn readAssert(self: *Reader) Error!tree.Action {
        const condition = try self.readExpression();
        const message = if (self.sql.match(.comma)) try self.readExpression() else null;
        try self.endStatement();
        return .{ .assert = .{ .condition = condition, .message = message } };
    }

    fn readNothing(self: *Reader) Error!tree.Action {
        try self.endStatement();
        return .nothing;
    }

    fn readCall(self: *Reader) Error!tree.Action {
        self.sql.pos -= 1;
        return .{ .call = try self.readSql(null) };
    }

    fn readCommit(self: *Reader) Error!tree.Action {
        return self.readFinish(true);
    }

    fn readRollback(self: *Reader) Error!tree.Action {
        return self.readFinish(false);
    }

    fn readFinish(self: *Reader, is_commit: bool) Error!tree.Action {
        const is_chained = try self.sql.parseChain();
        try self.endStatement();
        return .{ .finish = .{ .is_commit = is_commit, .is_chained = is_chained } };
    }

    // ── Loops ──

    fn readLoop(self: *Reader, label: []const u8) Error!tree.Loop {
        const sql = &self.sql;
        const outer = try self.openScope(.loop, label);
        defer self.scope = outer;
        const kind: tree.Loop.Kind = if (sql.matchWord("loop"))
            .endless
        else if (sql.matchWord("while")) kind: {
            const condition = try self.readExpression();
            try sql.expectWord("loop");
            break :kind .{ .@"while" = condition };
        } else if (sql.matchWord("foreach"))
            try self.readElements()
        else kind: {
            _ = sql.advance(); // FOR
            break :kind try self.readFor();
        };
        const statements = try self.readStatements();
        try sql.expectWord("end");
        try sql.expectWord("loop");
        try self.endLabel(label);
        try self.endStatement();
        return .{ .kind = kind, .statements = statements };
    }

    fn readElements(self: *Reader) Error!tree.Loop.Kind {
        const places = try self.readPlaces();
        const has_slice = self.sql.matchWord("slice");
        const slice = if (has_slice) try self.sql.parseTypeNumber() else 0;
        try self.sql.expectWord("in");
        try self.sql.expectWord("array");
        const array = try self.readExpression();
        try self.sql.expectWord("loop");
        return .{ .elements = .{ .places = places, .array = array, .slice = slice } };
    }

    fn readFor(self: *Reader) Error!tree.Loop.Kind {
        const sql = &self.sql;
        const start = sql.pos;
        const end = self.findWord("loop") orelse return sql.failWith("expected LOOP");
        const has_numbers = for (self.tokens[start..end]) |token| {
            if (token.type == .invalid and std.mem.eql(u8, sql.lexeme(token), "..")) break true;
        } else false;
        if (try self.readCursorLoop(end)) |cursor_loop| return cursor_loop;
        if (!has_numbers) {
            const places = try self.readPlaces();
            try sql.expectWord("in");
            return .{ .rows = .{ .places = places, .query = try self.readLoopQuery() } };
        }
        const name = try sql.expectIdentifier();
        try sql.expectWord("in");
        const is_reverse = sql.matchWord("reverse");
        const from = try self.readExpression();
        if (!self.takeText("..")) return sql.failWith("expected '..'");
        const to = try self.readExpression();
        const step = if (sql.matchWord("by")) try self.readExpression() else null;
        try sql.expectWord("loop");
        // The limits cannot read the variable.
        const variable = try self.addVariable(.{
            .name = name,
            .type = .{ .plain = .fromAst(.type_integer, .{}) },
        });
        try self.scope.add(self.arena, name, variable);
        return .{ .numbers = .{
            .variable = variable,
            .from = from,
            .to = to,
            .step = step,
            .is_reverse = is_reverse,
        } };
    }

    // ── Cursors ──

    const CursorKind = struct { is_scroll: ?bool };

    /// What stands between the name of a cursor and its parameters, or null if the variable is
    /// another one.
    fn readCursorKind(self: *Reader) Error!?CursorKind {
        const sql = &self.sql;
        if (sql.matchWord("cursor")) return .{ .is_scroll = null };
        if (sql.matchWords(&.{ "scroll", "cursor" })) return .{ .is_scroll = true };
        if (sql.matchWords(&.{ "no", "scroll", "cursor" })) return .{ .is_scroll = false };
        return null;
    }

    /// `[(name type, ...)] FOR query;`
    fn declareCursor(self: *Reader, name: []const u8, kind: CursorKind) Error!u32 {
        const sql = &self.sql;
        const around = try self.scopeUntilNow();
        const outer = try self.openScope(.block, name);
        self.scope.outer = around;
        var parameters: std.ArrayList(u32) = .empty;
        if (sql.match(.left_paren)) while (true) {
            const own_name = try sql.expectIdentifier();
            const own_type = try self.readVariableType();
            const place = try self.addVariable(.{ .name = own_name, .type = own_type });
            try self.scope.add(self.arena, own_name, place);
            try parameters.append(self.arena, place);
            if (sql.match(.comma)) continue;
            _ = try sql.expect(.right_paren);
            break;
        };
        if (!sql.match(.kw_for) and !sql.match(.kw_is)) return sql.failWith("expected FOR");
        const cursor = try self.arena.create(tree.Cursor);
        cursor.* = .{
            .parameters = parameters.items,
            .query = try self.readSql(null),
            .is_scroll = kind.is_scroll,
        };
        self.scope = outer;
        const place = try self.addVariable(.{
            .name = name,
            .type = .{ .plain = cursor_type },
            .cursor = cursor,
        });
        try self.scope.add(self.arena, name, place);
        return place;
    }

    const cursor_type: cast.Target = .fromAst(.type_refcursor, .{});

    /// `name`, `label.name` or `$1`
    fn readCursor(self: *Reader) Error!u32 {
        const sql = &self.sql;
        const token = sql.peek();
        const place = if (sql.match(.numbered_placeholder)) place: {
            const number = std.fmt.parseInt(u32, sql.lexeme(token)[1..], 10) catch 0;
            if (number > 0 and number <= self.variables.items.len) break :place number - 1;
            return self.unknown(token);
        } else place: {
            const first = try sql.expectIdentifier();
            if (self.scope.find("", first)) |variable| break :place variable;
            if (!sql.match(.dot)) return self.unknown(token);
            const name = try sql.expectIdentifier();
            break :place self.scope.find(first, name) orelse return self.unknown(token);
        };
        const variable = &self.variables.items[place];
        if (variable.type == .record or variable.type == .row or
            sql.check(.dot) or sql.check(.left_bracket))
        {
            return sql.refuse(token, "42804", "cursor variable must be a simple variable", .{});
        }
        if (isCursor(variable)) return place;
        const text = "variable \"{s}\" must be of type cursor or refcursor";
        return sql.refuse(token, "42804", text, .{variable.name});
    }

    fn isCursor(variable: *const tree.Variable) bool {
        return variable.type == .plain and std.meta.eql(variable.type.plain, cursor_type);
    }

    /// Behind the name of a cursor with a query of its own: `(1, name := 'a')`.
    fn readArguments(self: *Reader, place: u32) Error![]const *Sql {
        const sql = &self.sql;
        const name = self.variables.items[place].name;
        const parameters = self.variables.items[place].cursor.?.parameters;
        const start = sql.peek();
        if (parameters.len == 0) {
            if (!sql.check(.left_paren)) return &.{};
            return sql.refuse(start, "42601", "cursor \"{s}\" has no arguments", .{name});
        }
        if (!sql.match(.left_paren)) {
            return sql.refuse(start, "42601", "cursor \"{s}\" has arguments", .{name});
        }
        const arguments = try self.arena.alloc(?*Sql, parameters.len);
        @memset(arguments, null);
        for (0..parameters.len) |i| {
            const token = sql.peek();
            const own = try self.parameterNamed(place) orelse i;
            if (arguments[own] != null) {
                const text = "value for parameter \"{s}\" of cursor \"{s}\" " ++
                    "specified more than once";
                const parameter = self.variables.items[parameters[own]].name;
                return sql.refuse(token, "42601", text, .{ parameter, name });
            }
            arguments[own] = try self.readExpression();
            const end = sql.peek();
            const is_last = i + 1 == parameters.len;
            if (end.type == .right_paren and !is_last) {
                const text = "not enough arguments for cursor \"{s}\"";
                return sql.refuse(end, "42601", text, .{name});
            }
            if (end.type == .comma and is_last) {
                const text = "too many arguments for cursor \"{s}\"";
                return sql.refuse(end, "42601", text, .{name});
            }
            _ = try sql.expect(if (is_last) .right_paren else .comma);
        }
        const list = try self.arena.alloc(*Sql, parameters.len);
        for (list, arguments) |*to, argument| to.* = argument.?; // Each has got one.
        return list;
    }

    /// The parameter that `name :=` before a value names, or null if there is no name.
    fn parameterNamed(self: *Reader, place: u32) Error!?usize {
        const sql = &self.sql;
        const token = sql.peek();
        if (!Parser.isName(token)) return null;
        const next = self.tokens[sql.pos + 1];
        if (next.type != .invalid or !std.mem.eql(u8, sql.lexeme(next), ":=")) return null;
        const name = try sql.expectIdentifier();
        _ = self.takeText(":=");
        const variables = self.variables.items;
        for (variables[place].cursor.?.parameters, 0..) |parameter, i| {
            if (std.ascii.eqlIgnoreCase(variables[parameter].name, name)) return i;
        }
        const text = "cursor \"{s}\" has no argument named \"{s}\"";
        return sql.refuse(token, "42601", text, .{ variables[place].name, name });
    }

    fn readOpen(self: *Reader) Error!tree.Action {
        const sql = &self.sql;
        const place = try self.readCursor();
        if (self.variables.items[place].cursor != null) {
            const arguments = try self.readArguments(place);
            try self.endStatement();
            return .{ .open = .{ .variable = place, .query = .{ .declared = arguments } } };
        }
        const is_scroll: ?bool = if (sql.matchWord("scroll"))
            true
        else if (sql.matchWords(&.{ "no", "scroll" })) false else null;
        if (!sql.match(.kw_for)) return sql.failWith("expected FOR");
        const query: tree.Query = if (sql.matchWord("execute")) query: {
            const dynamic = try self.readDynamic();
            try self.endStatement();
            break :query .{ .dynamic = dynamic };
        } else .{ .plain = try self.readSql(null) };
        const given: @FieldType(@FieldType(tree.Open, "query"), "given") = .{
            .query = query,
            .is_scroll = is_scroll,
        };
        return .{ .open = .{ .variable = place, .query = .{ .given = given } } };
    }

    fn readFetch(self: *Reader) Error!tree.Action {
        const sql = &self.sql;
        const start = sql.peek();
        var fetch = try self.readStep();
        if (fetch.step == .to_end or fetch.step == .to_start or
            (fetch.step == .by and fetch.count != null))
        {
            const text = "FETCH statement cannot return multiple rows";
            return sql.refuse(start, "0A000", text, .{});
        }
        fetch.variable = try self.readCursor();
        _ = try sql.expect(.kw_into);
        fetch.places = try self.readPlaces();
        try self.endStatement();
        return .{ .fetch = fetch };
    }

    fn readMove(self: *Reader) Error!tree.Action {
        var fetch = try self.readStep();
        fetch.is_move = true;
        fetch.variable = try self.readCursor();
        try self.endStatement();
        return .{ .fetch = fetch };
    }

    fn readClose(self: *Reader) Error!tree.Action {
        const place = try self.readCursor();
        try self.endStatement();
        return .{ .close = place };
    }

    /// What stands before the name of the cursor.
    fn readStep(self: *Reader) Error!tree.Fetch {
        const sql = &self.sql;
        var fetch: tree.Fetch = .{ .variable = undefined, .step = .{ .by = 1 }, .is_move = false };
        if (self.isAtCursor()) return fetch;
        if (sql.matchWord("next")) {
            // As without a word.
        } else if (sql.matchWord("prior")) {
            fetch.step = .{ .by = -1 };
        } else if (sql.matchWord("first")) {
            fetch.step = .{ .to = 1 };
        } else if (sql.matchWord("last")) {
            fetch.step = .{ .to = -1 };
        } else if (sql.matchWord("absolute")) {
            fetch.step = .{ .to = 1 };
            fetch.count = try self.readCount();
        } else if (sql.matchWord("relative")) {
            fetch.step = .{ .past = 1 };
            fetch.count = try self.readCount();
        } else if (sql.matchWord("all")) {
            fetch.step = .to_end;
        } else if (sql.matchWord("forward")) {
            if (sql.matchWord("all")) {
                fetch.step = .to_end;
            } else if (!isAtFrom(sql)) fetch.count = try self.readCount();
        } else if (sql.matchWord("backward")) {
            fetch.step = .{ .by = -1 };
            if (sql.matchWord("all")) {
                fetch.step = .to_start;
            } else if (!isAtFrom(sql)) fetch.count = try self.readCount();
        } else if (!isAtFrom(sql)) fetch.count = try self.readCount();
        if (!sql.match(.kw_from) and !sql.match(.kw_in)) return sql.failWith("expected FROM or IN");
        return fetch;
    }

    fn isAtFrom(sql: *const Parser) bool {
        return sql.check(.kw_from) or sql.check(.kw_in);
    }

    /// Whether the name of a cursor comes, and no word about where it goes.
    fn isAtCursor(self: *const Reader) bool {
        const sql = &self.sql;
        const token = sql.peek();
        if (token.type == .numbered_placeholder) return true;
        if (!Parser.isName(token)) return false;
        const next = self.tokens[sql.pos + 1].type;
        if (next == .kw_into or next == .semicolon) return true;
        return next == .dot and self.scope.find("", sql.nameOf(token)) == null;
    }

    /// A number in front of FROM or IN.
    fn readCount(self: *Reader) Error!*Sql {
        const first = self.sql.pos;
        var level: usize = 0;
        const end = for (self.tokens[first..], first..) |*token, i| switch (token.type) {
            .left_paren => level += 1,
            .right_paren => level -|= 1,
            .semicolon, .eof => return self.sql.failWith("expected FROM or IN"),
            .kw_from, .kw_in => if (level == 0) break i,
            else => {},
        } else unreachable; // SAFETY: the last token is `.eof`.
        // `count IN name` would be an expression as a whole.
        const outer = self.tokens[end].type;
        self.tokens[end].type = .semicolon;
        defer self.tokens[end].type = outer;
        const count = try self.readExpression();
        if (self.sql.pos != end) return self.sql.failWith("expected FROM or IN");
        return count;
    }

    /// Whether a cursor stands at a place, and at most its arguments behind it.
    fn isCursorAt(self: *const Reader, place: usize) bool {
        const token = self.tokens[place];
        if (!Parser.isName(token)) return false;
        const variable = self.scope.find("", self.sql.nameOf(token)) orelse return false;
        if (!isCursor(&self.variables.items[variable])) return false;
        const next = self.tokens[place + 1];
        if (next.type == .left_paren) return true;
        return std.ascii.eqlIgnoreCase(self.sql.lexeme(next), "loop");
    }

    /// Behind FOR. `end` is the place of LOOP. Null if no cursor stands behind IN.
    fn readCursorLoop(self: *Reader, end: usize) Error!?tree.Loop.Kind {
        const sql = &self.sql;
        const start = sql.pos;
        const in = self.findWord("in") orelse return null;
        if (in >= end or !self.isCursorAt(in + 1)) return null;
        sql.pos = @intCast(in + 1);
        const token = sql.peek();
        const name = sql.nameOf(self.tokens[start]);
        if (in != start + 1) {
            const text = "cursor FOR loop must have only one target variable";
            return sql.refuse(self.tokens[start], "42601", text, .{});
        }
        const place = try self.readCursor();
        if (self.variables.items[place].cursor == null) {
            const text = "cursor FOR loop must use a bound cursor variable";
            return sql.refuse(token, "42601", text, .{});
        }
        const arguments = try self.readArguments(place);
        try sql.expectWord("loop");
        // The arguments cannot read it.
        const record = try self.addVariable(.{ .name = name, .type = .record });
        try self.scope.add(self.arena, name, record);
        return .{ .cursor = .{ .variable = place, .arguments = arguments, .record = record } };
    }

    // ── RAISE ──

    fn readRaise(self: *Reader) Error!tree.Action {
        const sql = &self.sql;
        var raise: tree.Raise = .{ .level = .exception };
        const is_alone = sql.check(.semicolon);
        for (std.enums.values(tree.Raise.Level)) |level| {
            if (!sql.matchWord(@tagName(level))) continue;
            raise.level = level;
            break;
        }
        const token = sql.peek();
        if (sql.check(.string_literal)) {
            _ = sql.advance();
            raise.format = try sql.stringText(token);
            if (sql.match(.comma)) raise.arguments = try self.readExpressions();
            try self.checkFormat(token, &raise);
        } else if (sql.matchWord("sqlstate")) {
            raise.code = try self.readCode();
        } else if (is_alone) {
            raise.is_again = true;
        } else if (!sql.checkWord("using")) {
            var codes: std.ArrayList(?[5]u8) = .empty;
            try self.readCondition(&codes);
            raise.code = codes.items[0];
            raise.condition = sql.nameOf(token);
        }
        if (sql.matchWord("using")) raise.options = try self.readRaiseOptions();
        try self.endStatement();
        return .{ .raise = raise };
    }

    fn checkFormat(self: *Reader, token: Token, raise: *const tree.Raise) Error!void {
        const format = raise.format.?;
        var count: usize = 0;
        var i: usize = 0;
        while (i < format.len) : (i += 1) {
            if (format[i] != '%') continue;
            if (i + 1 < format.len and format[i + 1] == '%') i += 1 else count += 1;
        }
        if (count == raise.arguments.len) return;
        const which = if (count > raise.arguments.len) "few" else "many";
        return self.sql.refuse(token, "42601", "too {s} parameters specified for RAISE", .{which});
    }

    fn readRaiseOptions(self: *Reader) Error![]const tree.Raise.Option {
        var options: std.ArrayList(tree.Raise.Option) = .empty;
        while (true) {
            const kind = for (std.enums.values(tree.Raise.Kind)) |kind| {
                if (self.sql.matchWord(@tagName(kind))) break kind;
            } else return self.sql.failWith("expected MESSAGE, DETAIL, HINT or ERRCODE");
            if (!self.takeAssignment()) return self.sql.failWith("expected '='");
            const value = try self.readExpression();
            try options.append(self.arena, .{ .kind = kind, .value = value });
            if (!self.sql.match(.comma)) return options.items;
        }
    }
};

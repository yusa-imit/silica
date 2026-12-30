//! The statements that a session has given a name, with PREPARE or in the extended protocol.
//! EXECUTE puts one of them in its own place, with the values of its arguments.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const cast_failure = @import("cast_failure.zig");
const domain_type = @import("domain_type.zig");
const engine = @import("engine.zig");
const failure = @import("failure.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const Parser = @import("parser.zig").Parser;
const placesAsTexts = @import("hidden_column.zig").placesAsTexts;
const rewrite = @import("rewrite.zig");
const sequence_text = @import("sequence_text.zig");
const tokenizer = @import("tokenizer.zig");
const typing = @import("typing.zig");
const Column = typing.Column;
const TableInfo = @import("catalog.zig").TableInfo;
const Target = cast.Target;
const Value = @import("executor.zig").Value;

// ── The statements of a session ──

pub const Named = struct {
    /// Owns everything else.
    arena: std.heap.ArenaAllocator,
    name: []const u8,
    /// What the client has sent.
    text: []const u8,
    /// The statement itself, which is the end of `text`.
    query: []const u8,
    /// Whether PREPARE has made it, and not the extended protocol.
    is_sql: bool,
    parameters: []const Target,
    /// Null if the statement gives no rows.
    columns: ?[]const Column,
    /// In microseconds since 1970.
    prepared_at: i64,
    /// How many EXECUTE have run it.
    use_count: u64 = 0,

    fn destroy(self: *Named, gpa: Allocator) void {
        self.arena.deinit();
        gpa.destroy(self);
    }
};

/// What a statement with a name is made of. `Store.add` copies it.
pub const Definition = struct {
    name: []const u8,
    text: []const u8,
    query: []const u8,
    is_sql: bool,
    parameters: []const Target,
    columns: ?[]const Column,
    prepared_at: i64,
};

pub const Store = struct {
    statements: std.StringArrayHashMapUnmanaged(*Named) = .empty,

    pub fn deinit(self: *Store, gpa: Allocator) void {
        self.clear(gpa);
        self.statements.deinit(gpa);
    }

    pub fn get(self: *const Store, name: []const u8) ?*Named {
        return self.statements.get(name);
    }

    /// There must be none with the name.
    pub fn add(
        self: *Store,
        gpa: Allocator,
        definition: *const Definition,
    ) error{OutOfMemory}!void {
        assert(self.get(definition.name) == null);
        const named = try gpa.create(Named);
        errdefer gpa.destroy(named);
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const own = arena.allocator();
        const text = try own.dupe(u8, definition.text);
        assert(std.mem.endsWith(u8, text, definition.query));
        const parameters = try own.dupe(Target, definition.parameters);
        const columns = try copyOf(own, definition.columns);
        const name = try own.dupe(u8, definition.name);
        named.* = .{
            .arena = arena,
            .name = name,
            .text = text,
            .query = text[text.len - definition.query.len ..],
            .is_sql = definition.is_sql,
            .parameters = parameters,
            .columns = columns,
            .prepared_at = definition.prepared_at,
        };
        try self.statements.put(gpa, name, named);
    }

    /// Returns whether there was one with the name.
    pub fn remove(self: *Store, gpa: Allocator, name: []const u8) bool {
        const removed = self.statements.fetchOrderedRemove(name) orelse return false;
        removed.value.destroy(gpa);
        return true;
    }

    pub fn clear(self: *Store, gpa: Allocator) void {
        for (self.statements.values()) |named| named.destroy(gpa);
        self.statements.clearRetainingCapacity();
    }
};

fn copyOf(arena: Allocator, columns: ?[]const Column) error{OutOfMemory}!?[]const Column {
    const copy = try arena.dupe(Column, columns orelse return null);
    for (copy) |*column| {
        column.name = try arena.dupe(u8, column.name);
        column.table = "";
    }
    return copy;
}

pub fn exists(db: *Database, name: []const u8) EngineError {
    const text = "prepared statement \"{s}\" already exists";
    return db.failAs("42P05", error.AnalysisError, "", text, .{name});
}

pub fn isMissing(db: *Database, name: []const u8) EngineError {
    if (name.len == 0) {
        const text = "unnamed prepared statement does not exist";
        return db.failAs("26000", error.AnalysisError, "", text, .{});
    }
    const text = "prepared statement \"{s}\" does not exist";
    return db.failAs("26000", error.AnalysisError, "", text, .{name});
}

/// For a statement whose columns are not those any more that the client knows.
pub fn hasChanged(db: *Database) EngineError {
    return db.refuse("0A000", "", changed_text, .{});
}

/// Drivers look for these words, and prepare the statement again.
pub const changed_text = "cached plan must not change result type";

// ── What the statements say ──

/// Null if none of the three statements comes.
pub fn parse(parser: *Parser) Parser.Error!?ast.Stmt {
    if (parser.matchWord("PREPARE")) return .{ .prepare = try parsePrepare(parser) };
    if (parser.matchWord("EXECUTE")) return .{ .execute = try parseExecute(parser) };
    if (parser.matchWord("DEALLOCATE")) return .{ .deallocate = try parseDeallocate(parser) };
    return null;
}

/// Behind PREPARE.
fn parsePrepare(parser: *Parser) Parser.Error!ast.PrepareStmt {
    const start = parser.peek();
    if (parser.match(.kw_transaction)) {
        return parser.refuse(start, "55000", "prepared transactions are disabled", .{});
    }
    const name = try parser.expectIdentifier();
    var types: std.ArrayList(?ast.TypeName) = .empty;
    if (parser.match(.left_paren)) {
        while (true) {
            const wanted = if (parser.matchWord("unknown")) null else try parser.expectTypeName();
            try types.append(parser.arena.allocator(), wanted);
            if (!parser.match(.comma)) break;
        }
        _ = try parser.expect(.right_paren);
    }
    _ = try parser.expect(.kw_as);
    const first = parser.peek();
    const stmt = try parser.parseStatement() orelse return expectedStatement(parser, first);
    switch (stmt) {
        .select, .insert, .update, .delete, .merge => {},
        else => return expectedStatement(parser, first),
    }
    return .{
        .name = name,
        .types = types.items,
        .stmt = try parser.arena.create(ast.Stmt, stmt),
        .query = std.mem.trimEnd(u8, parser.written[first.start..parser.peek().start], " \t\r\n;"),
    };
}

fn expectedStatement(parser: *Parser, token: tokenizer.Token) Parser.Error {
    const text = "expected SELECT, VALUES, INSERT, UPDATE, DELETE or MERGE after AS";
    return parser.refuse(token, "42601", text, .{});
}

/// Behind EXECUTE.
pub fn parseExecute(parser: *Parser) Parser.Error!ast.ExecuteStmt {
    const name = try parser.expectIdentifier();
    if (!parser.match(.left_paren)) return .{ .name = name };
    var arguments: std.ArrayList(*const ast.Expr) = .empty;
    while (true) {
        try arguments.append(parser.arena.allocator(), try parser.parseExpr(0));
        if (!parser.match(.comma)) break;
    }
    _ = try parser.expect(.right_paren);
    return .{ .name = name, .arguments = arguments.items };
}

/// Behind DEALLOCATE.
fn parseDeallocate(parser: *Parser) Parser.Error!ast.DeallocateStmt {
    // A statement can have this word as its name.
    if (parser.matchWord("prepare") and (parser.check(.eof) or parser.check(.semicolon))) {
        return .{ .name = "prepare" };
    }
    if (parser.match(.kw_all)) return .{ .name = null };
    return .{ .name = try parser.expectIdentifier() };
}

/// The text of the statement that an EXECUTE runs. Null if `sql` is none, or if the session has no
/// such statement. It lives as long as the statement has its name.
pub fn queryOf(db: *const Database, sql: []const u8) ?[]const u8 {
    return (executedIn(db, sql) orelse return null).query;
}

fn executedIn(db: *const Database, sql: []const u8) ?*const Named {
    var buffer: [64]u8 = undefined;
    var tokens: tokenizer.Tokenizer = .init(sql);
    if (!std.ascii.eqlIgnoreCase(tokens.next().lexeme(sql), "EXECUTE")) return null;
    const token = tokens.next();
    const written = token.lexeme(sql);
    const name = if (token.type == .quoted_identifier)
        written[1 .. written.len - 1]
    else if (written.len <= buffer.len)
        std.ascii.lowerString(&buffer, written)
    else
        written;
    return db.named.get(name);
}

/// What `pg_stat_statements` counts for a statement: the PREPARE for an EXECUTE, and nothing for
/// PREPARE and DEALLOCATE.
pub fn countedText(db: *const Database, sql: []const u8) ?[]const u8 {
    var tokens: tokenizer.Tokenizer = .init(sql);
    const first = tokens.next();
    if (first.type != .identifier) return if (first.type == .eof) null else sql;
    const word = first.lexeme(sql);
    if (std.ascii.eqlIgnoreCase(word, "PREPARE")) return null;
    if (std.ascii.eqlIgnoreCase(word, "DEALLOCATE")) return null;
    const named = executedIn(db, sql) orelse return sql;
    return named.text;
}

/// The EXECUTE that a statement is, or that it has in it.
pub fn executeIn(stmt: *const ast.Stmt) ?*const ast.ExecuteStmt {
    return switch (stmt.*) {
        .execute => |*execute| execute,
        .explain => |*explain| executeIn(explain.stmt),
        .create_table => |*create| if (create.as_execute) |*execute| execute else null,
        else => null,
    };
}

// ── PREPARE and DEALLOCATE ──

/// Runs PREPARE. `text` is all of it.
pub fn prepare(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.PrepareStmt,
    text: []const u8,
) EngineError!void {
    const gpa = arena.allocator();
    try db.checkStatement(stmt.stmt.*);
    const given = try gpa.alloc(Target, stmt.types.len);
    for (given, stmt.types) |*to, from| to.* = targetOf(from);
    const description = try db.describeStatement(arena, stmt.stmt.*, given, .all);
    const parameters = try gpa.dupe(Target, description.parameters);
    for (parameters, 0..) |*parameter, i| {
        if (parameter.modifier.domain == null) parameter.* = typing.withoutLength(parameter.*);
        if (parameter.column_type != .untyped) continue;
        if (!rewrite.any(Place{ .index = i }, ast.Stmt, stmt.stmt.*)) {
            const why = "could not determine data type of parameter ${d}";
            return db.failAs("42P18", error.AnalysisError, "", why, .{i + 1});
        }
        parameter.* = .{ .column_type = .text };
    }
    if (db.named.get(stmt.name) != null) return exists(db, stmt.name);
    // Now all parameters have a type, and so do the columns that are one of them.
    const settled = try db.describeStatement(arena, stmt.stmt.*, parameters, .all);
    // The text can go on behind the statement.
    const end = failure.positionOf(text, stmt.query).? + stmt.query.len;
    try db.named.add(db.allocator, &.{
        .name = stmt.name,
        .text = text[0..end],
        .query = stmt.query,
        .is_sql = true,
        .parameters = parameters,
        .columns = settled.columns,
        .prepared_at = std.Io.Clock.real.now(db.io).toMicroseconds(),
    });
}

fn targetOf(given: ?ast.TypeName) Target {
    const wanted = given orelse return .{ .column_type = .untyped };
    return .fromAst(wanted.data_type, wanted.modifier);
}

/// Finds a parameter by its number.
const Place = struct {
    index: usize,

    pub const enters_queries = true;

    pub fn holds(self: Place, expr: *const ast.Expr) ?bool {
        return if (expr.* == .bind_parameter and expr.bind_parameter == self.index) true else null;
    }
};

/// Runs DEALLOCATE.
pub fn deallocate(
    db: *Database,
    stmt: *const ast.DeallocateStmt,
) EngineError!engine.QueryResult {
    const name = stmt.name orelse {
        db.named.clear(db.allocator);
        return .{ .message = "DEALLOCATE ALL" };
    };
    if (!db.named.remove(db.allocator, name)) return isMissing(db, name);
    return .{ .message = "DEALLOCATE" };
}

/// What an EXECUTE takes and gives.
pub fn describe(
    db: *Database,
    arena: *ast.AstArena,
    execute: *const ast.ExecuteStmt,
) EngineError!typing.Description {
    const named = db.named.get(execute.name) orelse return isMissing(db, execute.name);
    return .{
        .columns = try copyOf(arena.allocator(), named.columns),
        .parameters = &.{},
    };
}

// ── EXECUTE ──

/// An EXECUTE on its way to the statement that it runs.
pub const Execution = struct {
    named: *Named,
    arena: *ast.AstArena,
    /// Reads the text of the statement with the name.
    parser: Parser,
    stmt: ast.Stmt,

    /// Null if `outer` has no EXECUTE. `arena` owns the result.
    pub fn open(
        db: *Database,
        arena: *ast.AstArena,
        outer: *const ast.Stmt,
    ) EngineError!?Execution {
        const execute = executeIn(outer) orelse return null;
        const named = db.named.get(execute.name) orelse return isMissing(db, execute.name);
        const gpa = arena.allocator();
        // The rows of the result can live longer than the name.
        const text = try gpa.dupe(u8, named.query);
        var parser = Parser.init(gpa, text, arena) catch return error.OutOfMemory;
        parser.path = db.catalog.path;
        const stmt = try read(db, &parser);
        if (executeIn(&stmt) != null) {
            return db.refuse("0A000", "", "EXECUTE cannot run another EXECUTE", .{});
        }
        return .{ .named = named, .arena = arena, .parser = parser, .stmt = stmt };
    }

    /// The statement that has the name, or the one around the EXECUTE, whichever needs more.
    pub fn accessTo(self: *const Execution, outer: *const ast.Stmt) *const ast.Stmt {
        if (sequence_text.changesSequences(outer)) return outer;
        return if (outer.* == .execute) &self.stmt else outer;
    }

    /// The statement with the name in the place of the EXECUTE. The caller has given the statement
    /// its pages.
    pub fn resolve(self: *Execution, db: *Database, outer: ast.Stmt) EngineError!ast.Stmt {
        const gpa = self.arena.allocator();
        try db.restoreNames(&self.parser);
        if (self.parser.names_own_type) {
            self.parser.rewind();
            self.stmt = try read(db, &self.parser);
        }
        try self.checkColumns(db);
        const values = try self.readArguments(db, executeIn(&outer).?.arguments);
        var arguments: Arguments = .{ .arena = gpa, .values = values };
        const inner = try rewrite.map(gpa, &arguments, ast.Stmt, self.stmt);
        const result = try self.put(db, outer, inner);
        self.named.use_count += 1;
        return result;
    }

    /// Reads the text, which is not the one that the client has sent now.
    fn read(db: *Database, parser: *Parser) EngineError!ast.Stmt {
        const outer = db.statement;
        defer db.statement = outer;
        errdefer db.detail.position = null;
        return db.parseText(parser);
    }

    /// The client knows the columns since PREPARE.
    fn checkColumns(self: *Execution, db: *Database) EngineError!void {
        const known = self.named.columns;
        try db.checkStatement(self.stmt);
        const parameters = self.named.parameters;
        const description = try db.describeStatement(self.arena, self.stmt, parameters, .all);
        const is_same = if (description.columns) |columns|
            known != null and hasSameColumns(columns, known.?)
        else
            known == null;
        if (!is_same) return hasChanged(db);
    }

    fn readArguments(
        self: *Execution,
        db: *Database,
        arguments: []const *const ast.Expr,
    ) EngineError![]const *const ast.Expr {
        const parameters = self.named.parameters;
        if (arguments.len != parameters.len) {
            const text = "wrong number of parameters for prepared statement \"{s}\"";
            const refused = db.refuse("42601", "", text, .{self.named.name});
            const detail = "Expected {d} parameters but got {d}.";
            db.detail.explain(detail, .{ parameters.len, arguments.len });
            return refused;
        }
        const values = try self.arena.allocator().alloc(*const ast.Expr, arguments.len);
        for (values, arguments, parameters, 1..) |*value, argument, target, number| {
            value.* = try self.valueOf(db, argument, target, number);
        }
        return values;
    }

    /// The value of an argument as an expression of the type.
    fn valueOf(
        self: *Execution,
        db: *Database,
        argument: *const ast.Expr,
        target: Target,
        number: usize,
    ) EngineError!*const ast.Expr {
        const arena = self.arena;
        const gpa = arena.allocator();
        if (rewrite.any(Misplaced{ .kind = .query }, *const ast.Expr, argument)) {
            return db.refuse("0A000", "", "cannot use subquery in EXECUTE parameter", .{});
        }
        if (rewrite.any(Misplaced{ .kind = .window }, *const ast.Expr, argument)) {
            const text = "window functions are not allowed in EXECUTE parameters";
            return db.refuse("42P20", "", text, .{});
        }
        const own = typing.typeIn(arena, db.typeSource(), argument, &no_table) catch |err|
            return db.typingError(err);
        if (!cast.isAssignable(own, target)) {
            const text = "parameter ${d} of type {f} cannot be coerced to the expected type {f}";
            const names: [2]cast_failure.TypeName = .{ .{ .target = own }, .{ .target = target } };
            const refused = db.refuse("42804", "", text, .{ number, names[0], names[1] });
            db.detail.suggest(cast_failure.wrong_column_hint, .{});
            return refused;
        }
        const wanted = target.toAst() orelse return db.refuse("0A000", "", no_type_text, .{number});
        const converted = try self.as(argument, wanted);
        const typed = typing.shareTypesIn(arena, db.typeSource(), converted, &.{}) catch |err|
            return db.typingError(err);
        const value = db.valueOf(gpa, typed, &Database.no_columns) catch |err| {
            const literal = rewrite.bare(argument);
            if (literal.* == .string_literal) db.pointAt(err, literal.string_literal);
            return err;
        };
        if (target.modifier.domain) |domain| try domain_type.check(db, gpa, domain, value);
        const bound = try placesAsTexts(gpa, value, target);
        return self.as(try arena.create(ast.Expr, try cast.toExpr(gpa, bound)), wanted);
    }

    const no_type_text = "parameter ${d} has a type that EXECUTE cannot give";

    fn as(
        self: *Execution,
        value: *const ast.Expr,
        wanted: ast.TypeName,
    ) error{OutOfMemory}!*const ast.Expr {
        return self.arena.create(ast.Expr, .{ .cast = .{
            .expr = value,
            .target_type = wanted.data_type,
            .modifier = wanted.modifier,
        } });
    }

    fn put(
        self: *Execution,
        db: *Database,
        outer: ast.Stmt,
        inner: ast.Stmt,
    ) EngineError!ast.Stmt {
        switch (outer) {
            .execute => return inner,
            .explain => |explain| {
                var own = explain;
                own.stmt = try self.arena.create(ast.Stmt, try self.put(db, explain.stmt.*, inner));
                return .{ .explain = own };
            },
            .create_table => |create| {
                if (inner != .select) {
                    return db.refuse("42809", "", "prepared statement is not a SELECT", .{});
                }
                var own = create;
                own.as_execute = null;
                own.as_select = try self.arena.create(ast.SelectStmt, inner.select);
                return .{ .create_table = own };
            },
            else => unreachable, // SAFETY: `executeIn` finds an EXECUTE in no other statement.
        }
    }
};

const no_table: TableInfo = .{ .name = "", .columns = &.{}, .constraints = &.{} };

/// Finds what cannot stand in an argument.
const Misplaced = struct {
    kind: enum { query, window },

    pub const enters_queries = true;

    pub fn holds(self: Misplaced, expr: *const ast.Expr) ?bool {
        return if (self.kind == .window and expr.* == .window_function) true else null;
    }

    pub fn holdsForQuery(self: Misplaced, _: *const ast.SelectStmt) bool {
        return self.kind == .query;
    }
};

/// Puts expressions in the places of the parameters.
const Arguments = struct {
    arena: Allocator,
    values: []const *const ast.Expr,

    pub const Error = error{OutOfMemory};
    pub const enters_queries = true;

    pub fn expr(self: *Arguments, from: *const ast.Expr) Error!*const ast.Expr {
        if (from.* != .bind_parameter) return rewrite.children(self.arena, self, from);
        return self.values[from.bind_parameter];
    }

    /// A column has the name that it had with the parameter.
    pub fn resultColumn(
        _: *Arguments,
        from: ast.ResultColumn,
        copy: ast.ResultColumn,
    ) Error!ast.ResultColumn {
        if (from != .expr or from.expr.alias != null) return copy;
        const name = ast.outputName(from.expr.value);
        if (std.mem.eql(u8, name, ast.outputName(copy.expr.value))) return copy;
        var result = copy;
        result.expr.alias = name;
        return result;
    }
};

fn hasSameColumns(columns: []const Column, known: []const Column) bool {
    if (columns.len != known.len) return false;
    return for (columns, known) |*column, *before| {
        if (!std.mem.eql(u8, column.name, before.name)) break false;
        if (!isSameType(column.type, before.type)) break false;
    } else true;
}

/// An enum that has got another label is still the same.
fn isSameType(a: Target, b: Target) bool {
    if (a.isOtherEnum(b)) return false;
    var types: [2]Target = .{ a, b };
    for (&types) |*target| {
        target.modifier.enumeration = null;
        target.modifier.domain = null;
    }
    return std.meta.eql(types[0], types[1]);
}

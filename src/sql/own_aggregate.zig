//! CREATE AGGREGATE: an aggregate that calls functions which are already there.
//!
//! SFUNC gets the state so far and the arguments of a row, and gives the next state. STYPE is the
//! type of the state, and INITCOND the first one. FINALFUNC makes the result of the last one.
//! `aggregate_step.zig` runs them.
//!
//! In the catalog an aggregate is a function, see `StoredFunction.Aggregate`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const access = @import("access.zig");
const ast = @import("ast.zig");
const Definition = ast.AggregateDefinition;
const call_failure = @import("call_failure.zig");
const cast = @import("cast.zig");
const Target = cast.Target;
const cast_failure = @import("cast_failure.zig");
const domain_type = @import("domain_type.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const extension = @import("extension.zig");
const function_mod = @import("function.zig");
const notice = @import("notice.zig");
const overload = @import("overload.zig");
const own_function = @import("own_function.zig");
const Parser = @import("parser.zig").Parser;
const planner = @import("planner.zig");
const polymorphic = @import("polymorphic.zig");
const schema = @import("schema.zig");
const set_function = @import("set_function.zig");
const stored_function = @import("stored_function.zig");
const Parameter = stored_function.Parameter;
const StoredFunction = stored_function.StoredFunction;
const system_function = @import("system_function.zig");
const system_types = @import("system_types.zig");
const Token = @import("tokenizer.zig").Token;
const typing = @import("typing.zig");

// ── The statement ────────────────────

/// Behind `CREATE AGGREGATE`.
pub fn parse(parser: *Parser, or_replace: bool) Parser.Error!ast.CreateFunctionStmt {
    const name = try parser.expectNewName();
    var definition: Definition = .{};
    // The older way to write it has the type of the only argument among the others.
    const is_old = parser.check(.left_paren) and parser.checkAhead(.equals, 2);
    const parameters = if (is_old) old: {
        const start = parser.peek();
        break :old try parseOptions(parser, &definition) orelse
            return parser.refuse(start, "42P13", "aggregate input type must be specified", .{});
    } else new: {
        const own = try parseSignature(parser);
        const start = parser.peek();
        if (try parseOptions(parser, &definition) != null) {
            const text = "basetype is redundant with aggregate input type specification";
            return parser.refuse(start, "42P13", text, .{});
        }
        break :new own;
    };
    const own = try parser.alloc().create(Definition);
    own.* = definition;
    return .{
        .name = name,
        .parameters = parameters,
        .returns = .{ .kind = .nothing },
        .language = language,
        .body = body,
        .volatility = .immutable,
        .or_replace = or_replace,
        .aggregate = own,
    };
}

/// Those of each aggregate in PostgreSQL.
const language = "internal";
const body = "aggregate_dummy";

/// The arguments of an aggregate, where `(*)` stands for none.
pub fn parseSignature(parser: *Parser) Parser.Error![]const ast.FunctionParam {
    _ = try parser.expect(.left_paren);
    var parameters: std.ArrayList(ast.FunctionParam) = .empty;
    if (parser.match(.star)) {
        _ = try parser.expect(.right_paren);
        return &.{};
    }
    while (true) {
        const start = parser.peek();
        if (parser.check(.kw_order)) {
            const text = "ordered-set aggregates of a user are not supported yet";
            return parser.refuse(start, "0A000", text, .{});
        }
        const parameter = try parser.parseFunctionParameter();
        if (parameter.mode.isOutput()) {
            const text = "aggregates cannot have output arguments";
            return parser.refuse(start, "0A000", text, .{});
        }
        const is_behind_list = parameters.items.len > 0 and
            parameters.items[parameters.items.len - 1].mode == .variadic;
        if (is_behind_list) {
            const text = "VARIADIC parameter must be the last input parameter";
            return parser.refuse(start, "42P13", text, .{});
        }
        try parameters.append(parser.alloc(), parameter);
        if (parser.check(.kw_order)) continue;
        if (!try parser.matchComma()) break;
    }
    _ = try parser.expect(.right_paren);
    return parameters.items;
}

const Key = enum {
    sfunc,
    sfunc1,
    stype,
    stype1,
    finalfunc,
    finalfunc_extra,
    finalfunc_modify,
    initcond,
    initcond1,
    basetype,
    hypothetical,
    // The rest is for a server that computes one aggregate in several processes, or that can take
    // values out of a state. It changes no result.
    combinefunc,
    serialfunc,
    deserialfunc,
    sspace,
    parallel,
    sortop,
    msfunc,
    minvfunc,
    mstype,
    msspace,
    mfinalfunc,
    mfinalfunc_extra,
    mfinalfunc_modify,
    minitcond,
};

/// `(SFUNC = ..., STYPE = ...)`. Returns the arguments of BASETYPE, or null if that is not there.
fn parseOptions(
    parser: *Parser,
    definition: *Definition,
) Parser.Error!?[]const ast.FunctionParam {
    const arena = parser.alloc();
    _ = try parser.expect(.left_paren);
    var base: ?[]const ast.FunctionParam = null;
    var others: std.ArrayList(Definition.Option) = .empty;
    var unknown: std.ArrayList([]const u8) = .empty;
    while (true) {
        const start = parser.peek();
        const name = parser.nameOf(parser.advance());
        const has_value = parser.match(.equals);
        const value = parser.peek();
        const key = std.meta.stringToEnum(Key, name) orelse {
            try unknown.append(arena, name);
            if (has_value) try skipValue(parser);
            if (!try parser.matchComma()) break;
            continue;
        };
        const needs_value = switch (key) {
            .finalfunc_extra, .mfinalfunc_extra, .hypothetical => false,
            else => true,
        };
        if (needs_value and !has_value) {
            return parser.refuse(start, "42601", "{s} requires a parameter", .{name});
        }
        switch (key) {
            .sfunc, .sfunc1 => definition.step = try parseFunctionName(parser),
            .finalfunc => definition.final = try parseFunctionName(parser),
            .stype, .stype1 => definition.state = try parseType(parser),
            .basetype => base = try parseBase(parser),
            .initcond, .initcond1 => definition.initial = try parseText(parser),
            .finalfunc_extra => definition.has_extra = try parseFlag(parser, has_value),
            .finalfunc_modify => definition.final_changes = try parseChanges(parser, name),
            .hypothetical => if (try parseFlag(parser, has_value)) {
                const text = "hypothetical-set aggregates of a user are not supported yet";
                return parser.refuse(start, "0A000", text, .{});
            },
            .combinefunc, .serialfunc, .deserialfunc, .msfunc, .minvfunc, .mfinalfunc => {
                try skipFunction(parser);
            },
            .mstype => _ = try parseType(parser),
            .mfinalfunc_extra => _ = try parseFlag(parser, has_value),
            .mfinalfunc_modify => _ = try parseChanges(parser, name),
            .parallel => try skipParallel(parser),
            .sspace, .msspace, .minitcond, .sortop => try skipValue(parser),
        }
        if (@backingInt(key) >= @backingInt(Key.combinefunc)) {
            const text = if (has_value) try parser.sourceSince(value.start) else "";
            try others.append(arena, .{ .name = name, .value = text });
        }
        if (!try parser.matchComma()) break;
    }
    _ = try parser.expect(.right_paren);
    definition.others = others.items;
    definition.unknown = unknown.items;
    return base;
}

/// The name of a function, which can also stand in quotes.
fn parseFunctionName(parser: *Parser) Parser.Error![]const u8 {
    if (!parser.check(.string_literal)) return parser.expectName(.function);
    return schema.find(parser, .function, try parser.stringText(parser.advance()));
}

/// One that Silica never calls.
fn skipFunction(parser: *Parser) Parser.Error!void {
    const token = parser.peek();
    const name = try parseFunctionName(parser);
    if (own_function.isBuiltin(name) or parser.catalog == null) return;
    if ((try own_function.findAll(parser, name)).len > 0) return;
    return parser.refuse(token, "42883", "function {s} does not exist", .{schema.asked(name)});
}

fn skipParallel(parser: *Parser) Parser.Error!void {
    const token = parser.peek();
    const word = try parseText(parser);
    for ([_][]const u8{ "safe", "restricted", "unsafe" }) |known| {
        if (std.mem.eql(u8, word, known)) return;
    }
    const text = "parameter \"parallel\" must be SAFE, RESTRICTED, or UNSAFE";
    return parser.refuse(token, "42601", text, .{});
}

fn parseType(parser: *Parser) Parser.Error!ast.TypeName {
    if (!parser.check(.string_literal)) return parseTypeAlone(parser);
    const text = try parser.stringText(parser.advance());
    var inner: Parser = try .init(parser.alloc(), text, parser.arena);
    inner.catalog = parser.catalog;
    inner.path = parser.path;
    defer parser.names_own_type = parser.names_own_type or inner.names_own_type;
    return parseTypeAlone(&inner) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => {
            const token = parser.tokens[parser.pos - 1];
            return parser.refuse(token, "42704", "type \"{s}\" does not exist", .{text});
        },
    };
}

fn parseTypeAlone(parser: *Parser) Parser.Error!ast.TypeName {
    const start = parser.peek();
    if (parser.checkWord("internal")) {
        const text = "aggregates with a state of the type internal are not supported";
        return parser.refuse(start, "0A000", text, .{});
    }
    return try parser.parseParameterType() orelse parser.noType("expected data type");
}

/// BASETYPE, where "ANY" stands for no argument.
fn parseBase(parser: *Parser) Parser.Error![]const ast.FunctionParam {
    const token = parser.peek();
    const word = if (token.type == .string_literal)
        try parser.stringText(token)
    else
        parser.lexeme(token);
    if (std.ascii.eqlIgnoreCase(word, "any")) {
        _ = parser.advance();
        return &.{};
    }
    const own = try parseType(parser);
    return parser.alloc().dupe(ast.FunctionParam, &.{.{ .name = "", .type = own }});
}

/// A text, a number or a word.
fn parseText(parser: *Parser) Parser.Error![]const u8 {
    const token = parser.peek();
    if (token.type == .string_literal) return parser.stringText(parser.advance());
    if (Parser.isName(parser.peek())) return parser.nameOf(parser.advance());
    _ = parser.match(.minus) or parser.match(.plus);
    switch (parser.peek().type) {
        .integer_literal, .float_literal, .kw_true, .kw_false => _ = parser.advance(),
        else => return parser.failWith("expected a value"),
    }
    return parser.sourceSince(token.start);
}

fn parseFlag(parser: *Parser, has_value: bool) Parser.Error!bool {
    if (!has_value) return true;
    const token = parser.peek();
    const word = try parseText(parser);
    for ([_][]const u8{ "true", "on", "1" }) |known| {
        if (std.ascii.eqlIgnoreCase(word, known)) return true;
    }
    for ([_][]const u8{ "false", "off", "0" }) |known| {
        if (std.ascii.eqlIgnoreCase(word, known)) return false;
    }
    return parser.refuse(token, "42601", "expected a Boolean value", .{});
}

fn parseChanges(parser: *Parser, name: []const u8) Parser.Error!Definition.FinalChanges {
    const token = parser.peek();
    const word = try parseText(parser);
    return for (std.enums.values(Definition.FinalChanges)) |changes| {
        if (std.mem.eql(u8, changes.word(), word)) break changes;
    } else {
        const text = "parameter \"{s}\" must be READ_ONLY, SHAREABLE, or READ_WRITE";
        return parser.refuse(token, "42601", text, .{name});
    };
}

/// A value up to the comma or the parenthesis behind it.
fn skipValue(parser: *Parser) Parser.Error!void {
    var depth: usize = 0;
    while (true) {
        switch (parser.peek().type) {
            .left_paren => depth += 1,
            .right_paren => {
                if (depth == 0) return;
                depth -= 1;
            },
            .comma => if (depth == 0) return,
            .eof => return parser.failWith("expected ')'"),
            else => {},
        }
        _ = parser.advance();
    }
}

// ── What it makes ────────────────────

/// The function that a CREATE AGGREGATE makes.
pub fn define(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateFunctionStmt,
) EngineError!*const StoredFunction {
    const gpa = arena.allocator();
    const definition = stmt.aggregate.?;
    for (definition.unknown) |name| {
        try notice.warn(db, "42601", "aggregate attribute \"{s}\" not recognized", .{name});
    }
    const state: Target = if (definition.state) |own|
        .fromAst(own.data_type, own.modifier)
    else
        return db.refuse("42P13", "", "aggregate stype must be specified", .{});
    const step_name = definition.step orelse
        return db.refuse("42P13", "", "aggregate sfunc must be specified", .{});
    const function: *StoredFunction = try stored_function.ofStatement(gpa, stmt, &.{});
    const initial = definition.initial;
    if (initial) |text| if (polymorphic.Kind.of(state) == null) {
        const value = valueOf(db, gpa, text, state) catch |err| return engine.evalError(err);
        if (state.modifier.domain) |domain| try domain_type.check(db, gpa, domain, value);
    };
    if (polymorphic.Kind.of(state)) |kind| if (!polymorphic.isTold(function, kind)) {
        const failed = db.refuse("42P13", "", "cannot determine transition data type", .{});
        db.detail.explain("{f}", .{polymorphic.Unknown{ .kind = kind }});
        return failed;
    };

    const parameters = function.parameters;
    const given = try gpa.alloc(Target, parameters.len + 1);
    given[0] = state;
    for (given[1..], parameters) |*to, *parameter| to.* = parameter.type;
    const finder: Finder = .{ .db = db, .arena = arena };
    const step = try finder.find(step_name, given);
    try finder.checkResult("transition", step_name, step.result, state);
    const takes_first = parameters.len > 0 and isLike(parameters[0].type, state);
    if (step.is_strict and initial == null and !takes_first) {
        const text = "must not omit initial value when transition function is strict and " ++
            "transition type is not compatible with input type";
        return db.refuse("42P13", "", text, .{});
    }
    const final: ?Finder.Found = if (definition.final) |name| final: {
        const found = try finder.find(name, if (definition.has_extra) given else given[0..1]);
        if (!definition.has_extra or !found.is_strict) break :final found;
        const text = "final function with extra arguments must not be declared STRICT";
        return db.refuse("42P13", "", text, .{});
    } else null;
    function.aggregate = .{
        .step = step.name,
        .state = state,
        .final = if (final) |own| own.name else "",
        .initial = initial,
        .has_extra = definition.has_extra,
        .final_changes = definition.final_changes,
        .others = definition.others,
    };
    function.result = .{ .kind = .{ .value = if (final) |own| own.result else state } };
    return function;
}

/// The value of an INITCOND.
fn valueOf(
    db: *Database,
    arena: Allocator,
    text: []const u8,
    state: Target,
) executor.EvalError!executor.Value {
    const queries: *const executor.SubqueryEvaluator = try .of(&db.catalog);
    return queries.convert(arena, .{ .text = text }, state);
}

/// Whether a value of one type is one of the other as it is.
fn isLike(from: Target, to: Target) bool {
    const kind = polymorphic.Kind.of(from);
    if (kind != null or polymorphic.Kind.of(to) != null) return kind == polymorphic.Kind.of(to);
    if (overload.isSame(from, to)) {
        return to.modifier.domain == null or overload.haveSameDomain(from, to);
    }
    return isText(from) and isText(to);
}

fn isText(target: Target) bool {
    const number = system_types.numberOf(target) orelse return false;
    return number == system_types.text or number == system_types.varchar;
}

/// Finds the functions that an aggregate calls. As in PostgreSQL, they have to take the types of
/// the aggregate as they are.
const Finder = struct {
    db: *Database,
    arena: *ast.AstArena,

    const Found = struct {
        /// The one in the catalog.
        name: []const u8,
        /// `anyelement` and its like if the arguments of a call tell it.
        result: Target,
        is_strict: bool,
    };

    fn find(self: *const Finder, name: []const u8, given: []const Target) EngineError!Found {
        const db = self.db;
        const of_extension = extension.findFunction(&db.catalog, name) catch |err|
            return Database.catalogError(err);
        if (of_extension != null or own_function.isBuiltin(name)) {
            return self.findBuiltin(name, given, of_extension);
        }
        const gpa = self.arena.allocator();
        const functions = overload.all(&db.catalog, gpa, name) catch |err|
            return Database.catalogError(err);
        var found: ?*const StoredFunction = null;
        for (functions) |function| {
            if (function.aggregate != null or !try self.takes(function, given)) continue;
            // One without `anyelement` comes first.
            if (found == null or !polymorphic.has(function)) found = function;
        }
        const function = found orelse return self.refuse(name, functions, given);
        if (function.result.is_set) return self.refuseSet(name, given);
        try access.checkExecute(db, function);
        return .{
            .name = function.name,
            .result = try self.resultOf(function, given),
            .is_strict = function.is_strict,
        };
    }

    fn takes(
        self: *const Finder,
        function: *const StoredFunction,
        given: []const Target,
    ) Allocator.Error!bool {
        const parameters = function.parameters;
        if (function.is_procedure or parameters.len != given.len) return false;
        const gpa = self.arena.allocator();
        const types = try polymorphic.settle(gpa, parameters, given) orelse return false;
        for (parameters, given) |*parameter, own| {
            const wanted = polymorphic.Kind.of(parameter.type) orelse {
                if (!isLike(own, parameter.type)) return false;
                continue;
            };
            if (polymorphic.Kind.of(own)) |kind| {
                if (kind != wanted) return false;
                continue;
            }
            // `anyelement` of the aggregate cannot be the element of an array of INTEGER.
            if (hasOpen(given, wanted)) return false;
            if (!isLike(own, types.of(parameter.type) orelse return false)) return false;
        }
        return true;
    }

    /// Whether the aggregate leaves the types of this family to its calls.
    fn hasOpen(given: []const Target, wanted: polymorphic.Kind) bool {
        return for (given) |own| {
            const kind = polymorphic.Kind.of(own) orelse continue;
            if (kind.isCompatible() == wanted.isCompatible()) break true;
        } else false;
    }

    fn resultOf(
        self: *const Finder,
        function: *const StoredFunction,
        given: []const Target,
    ) EngineError!Target {
        const own = switch (function.result.kind) {
            .value => |target| target,
            .row => |name| {
                const own = &self.db.catalog;
                const named = own.findComposite(name) catch |err|
                    return Database.catalogError(err);
                const composite = named orelse own.findRowType(name) catch |err|
                    return Database.catalogError(err);
                return if (composite) |row| row.target() else .{ .column_type = .record };
            },
            .record => return .{ .column_type = .record },
            .nothing, .trigger => return .{ .column_type = .untyped },
        };
        const kind = polymorphic.Kind.of(own) orelse return own;
        if (hasOpen(given, kind)) return own;
        const gpa = self.arena.allocator();
        // SAFETY: `takes` has settled them.
        const types = (try polymorphic.settle(gpa, function.parameters, given)).?;
        return types.of(own) orelse own;
    }

    /// The function takes other types than the ones of the aggregate, or there is none.
    fn refuse(
        self: *const Finder,
        name: []const u8,
        functions: []const *const StoredFunction,
        given: []const Target,
    ) EngineError {
        const db = self.db;
        const gpa = self.arena.allocator();
        const is_open = for (given) |own| {
            if (polymorphic.Kind.of(own) != null) break true;
        } else false;
        const choice: overload.Choice =
            if (is_open) .none else try overload.choose(gpa, functions, given);
        const has_count = choice == .one and choice.one.parameters.len == given.len;
        if (!has_count or choice.one.aggregate != null) {
            const wrong: call_failure.Call = .{ .name = schema.asked(name), .types = given };
            return db.refuse("42883", name, "function {f} does not exist", .{wrong});
        }
        const function = choice.one;
        const types = (try polymorphic.settle(gpa, function.parameters, given)).?; // SAFETY: Fits.
        const wanted = try gpa.alloc(Target, given.len);
        for (wanted, function.parameters) |*to, *parameter| {
            to.* = types.of(parameter.type) orelse parameter.type;
        }
        return self.refuseCoercion(name, wanted);
    }

    fn refuseCoercion(
        self: *const Finder,
        name: []const u8,
        wanted: []const Target,
    ) EngineError {
        const wrong: call_failure.Call = .{ .name = schema.asked(name), .types = wanted };
        const text = "function {f} requires run-time type coercion";
        return self.db.refuse("42804", name, text, .{wrong});
    }

    fn refuseSet(self: *const Finder, name: []const u8, given: []const Target) EngineError {
        const wrong: call_failure.Call = .{ .name = schema.asked(name), .types = given };
        return self.db.refuse("42804", name, "function {f} returns a set", .{wrong});
    }

    fn checkResult(
        self: *const Finder,
        kind: []const u8,
        name: []const u8,
        result: Target,
        state: Target,
    ) EngineError!void {
        if (isLike(result, state)) return;
        const text = "return type of {s} function {s} is not {f}";
        const wanted: cast_failure.TypeName = .{ .target = state };
        return self.db.refuse("42804", "", text, .{ kind, schema.asked(name), wanted });
    }

    // ── Functions of Silica ──

    fn findBuiltin(
        self: *const Finder,
        name: []const u8,
        given: []const Target,
        of_extension: ?*const system_function.Function,
    ) EngineError!Found {
        if (set_function.find(name) != null) return self.refuseSet(name, given);
        const has_count = if (of_extension) |function|
            function.takesCount(given.len)
        else
            executor.takesArguments(name, given.len) orelse false;
        if (planner.aggFuncFromName(name) != null or !has_count) {
            return self.refuse(name, &.{}, given);
        }
        if (of_extension orelse system_function.find(name)) |function| {
            for (given, function.arguments[0..given.len]) |own, wanted| {
                if (own.column_type == .extended or isLike(own, wanted)) continue;
                if (polymorphic.Kind.of(own) != null) break;
                if (!overload.becomes(own, wanted)) return self.refuse(name, &.{}, given);
                return self.refuseCoercion(name, function.arguments[0..given.len]);
            }
        }
        const first = try self.exampleOf(given, integer);
        const result = try self.typeOfCall(name, given, first);
        const is_strict = if (of_extension orelse system_function.find(name)) |function|
            function.is_strict
        else if (function_mod.find(name)) |function|
            !function.takes_null
        else
            false;
        var found: Found = .{ .name = name, .result = result, .is_strict = is_strict };
        const is_open = for (given) |own| {
            if (polymorphic.Kind.of(own) != null) break true;
        } else false;
        if (!is_open) return found;
        // What changes with another type for `anyelement` is `anyelement` or an array of it.
        const second = try self.exampleOf(given, text_type);
        const other = try self.typeOfCall(name, given, second);
        if (overload.isSame(result, other)) return found;
        found.result = for (given) |own| {
            const kind = polymorphic.Kind.of(own) orelse continue;
            const element: polymorphic.Kind = if (kind.isCompatible()) .compatible else .element;
            const list: polymorphic.Kind = if (kind.isCompatible()) .compatible_array else .array;
            break if (result.column_type == .array) list.asTarget() else element.asTarget();
        } else unreachable; // SAFETY: `is_open`.
        return found;
    }

    const integer: Target = .{ .column_type = .integer, .modifier = .{ .precision = 4 } };
    const text_type: Target = .{ .column_type = .text };

    fn exampleOf(
        self: *const Finder,
        given: []const Target,
        element: Target,
    ) EngineError![]const Target {
        const types: polymorphic.Types = .{ .element = element, .compatible = element };
        const own = try self.arena.allocator().dupe(Target, given);
        for (own) |*target| target.* = types.of(target.*) orelse
            polymorphic.Types.example.of(target.*) orelse target.*;
        return own;
    }

    /// What a function of Silica gives for these types.
    fn typeOfCall(
        self: *const Finder,
        name: []const u8,
        given: []const Target,
        types: []const Target,
    ) EngineError!Target {
        const db = self.db;
        const gpa = self.arena.allocator();
        const args = try gpa.alloc(*const ast.Expr, types.len);
        const columns = try gpa.alloc(typing.Column, types.len);
        for (args, columns, types, 0..) |*arg, *column, own, i| {
            const own_name = try std.fmt.allocPrint(gpa, "a{d}", .{i});
            column.* = .{ .name = own_name, .type = own };
            arg.* = try self.arena.create(ast.Expr, .{ .column_ref = .{ .name = own_name } });
        }
        const call = try self.arena.create(ast.Expr, .{
            .function_call = .{ .name = name, .args = args },
        });
        const result = typing.typeWith(self.arena, db.typeSource(), call, columns) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return self.refuse(name, &.{}, given);
        };
        return result;
    }
};

/// The aggregates that call the function with this name in the catalog.
pub fn callersOf(
    db: *Database,
    arena: Allocator,
    name: []const u8,
) EngineError![]const *const StoredFunction {
    var callers: std.ArrayList(*const StoredFunction) = .empty;
    const entries = db.catalog.listEntries(arena, .function) catch |err|
        return Database.catalogError(err);
    for (entries) |entry| {
        const function = db.catalog.getFunction(entry.name) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => continue, // A damaged one says nothing of what it calls.
        };
        const own = function.aggregate orelse continue;
        if (own.calls(name)) try callers.append(arena, function);
    }
    return callers.items;
}

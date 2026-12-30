//! `JSON_OBJECT('id': 1)`, `JSON_ARRAY(1, 2)`, `JSON_OBJECTAGG` and `JSON_ARRAYAGG` of the SQL
//! standard. Each becomes a call of a function that does the same, such as `json_build_object`.
//! Without RETURNING, `typing.zig` makes the result a JSONB if one of the arguments is one.

const std = @import("std");

const ast = @import("ast.zig");
const Expr = ast.Expr;
const Parser = @import("parser.zig").Parser;
const expression_text = @import("expression_text.zig");
const Printer = expression_text.Printer;
const Error = Parser.Error;
const Token = @import("tokenizer.zig").Token;

pub const Constructor = enum {
    json_object,
    json_array,
    json_objectagg,
    json_arrayagg,

    pub fn find(name: []const u8) ?Constructor {
        inline for (@typeInfo(Constructor).@"enum".field_names) |own_name| {
            if (std.ascii.eqlIgnoreCase(name, own_name)) return @field(Constructor, own_name);
        }
        return null;
    }

    pub fn isObject(self: Constructor) bool {
        return self == .json_object or self == .json_objectagg;
    }
};

/// What stands behind the values.
const Rules = struct {
    is_strict: bool,
    has_unique_keys: bool = false,
    returning: ?ast.TypeName = null,

    fn prefix(self: *const Rules) []const u8 {
        const is_binary = if (self.returning) |target| target.data_type == .type_jsonb else false;
        return if (is_binary) "jsonb" else "json";
    }
};

/// The expression whose name and `(` the parser has just read.
pub fn parse(parser: *Parser, start: Token, constructor: Constructor) Error!*const Expr {
    return switch (constructor) {
        .json_object => parseObject(parser),
        .json_array => parseArray(parser),
        .json_objectagg => parseObjectAggregate(parser, start),
        .json_arrayagg => parseArrayAggregate(parser, start),
    };
}

fn parseObject(parser: *Parser) Error!*const Expr {
    var pairs: std.ArrayList(*const Expr) = .empty;
    const gpa = parser.arena.allocator();
    if (!isBehindValues(parser)) {
        const first = try parser.parseExpr(0);
        // `json_object('{key, value}')` is an older function with the same name.
        if (!matchValueSign(parser)) return parseTexts(parser, first);
        try pairs.appendSlice(gpa, &.{ first, try parseValue(parser) });
        while (parser.match(.comma)) {
            const key = try parser.parseExpr(0);
            try expectValueSign(parser);
            try pairs.appendSlice(gpa, &.{ key, try parseValue(parser) });
        }
    }
    const rules = try parseRules(parser, .json_object);
    return makerCall(parser, .json_object, "object", pairs.items, &rules);
}

fn parseTexts(parser: *Parser, first: *const Expr) Error!*const Expr {
    var args: std.ArrayList(*const Expr) = .empty;
    try args.append(parser.arena.allocator(), first);
    while (parser.match(.comma)) {
        try args.append(parser.arena.allocator(), try parser.parseExpr(0));
    }
    _ = try parser.expect(.right_paren);
    return parser.arena.create(Expr, .{ .function_call = .{
        .name = "json_object",
        .args = args.items,
    } });
}

fn parseArray(parser: *Parser) Error!*const Expr {
    var values: std.ArrayList(*const Expr) = .empty;
    const gpa = parser.arena.allocator();
    if (parser.check(.kw_select) or parser.check(.kw_with) or parser.check(.kw_values)) {
        const query = try parser.arena.create(ast.SelectStmt, try parser.parseSelect());
        try values.append(gpa, try parser.arena.create(Expr, .{ .array_subquery = query }));
        const rules = try parseRules(parser, .json_array);
        return makerCall(parser, .json_array, "array rows", values.items, &rules);
    }
    if (!isBehindValues(parser)) while (true) {
        try values.append(gpa, try parseValue(parser));
        if (!parser.match(.comma)) break;
    };
    const rules = try parseRules(parser, .json_array);
    return makerCall(parser, .json_array, "array", values.items, &rules);
}

fn parseObjectAggregate(parser: *Parser, start: Token) Error!*const Expr {
    const key = try parser.parseExpr(0);
    try expectValueSign(parser);
    const args = [_]*const Expr{ key, try parseValue(parser) };
    const rules = try parseRules(parser, .json_objectagg);
    return aggregateCall(parser, start, .json_objectagg, &args, &.{}, &rules);
}

fn parseArrayAggregate(parser: *Parser, start: Token) Error!*const Expr {
    const args = [_]*const Expr{try parseValue(parser)};
    var order: []const ast.OrderByItem = &.{};
    if (parser.match(.kw_order)) {
        _ = try parser.expect(.kw_by);
        order = try parser.parseOrderByItems();
    }
    const rules = try parseRules(parser, .json_arrayagg);
    return aggregateCall(parser, start, .json_arrayagg, &args, order, &rules);
}

fn isBehindValues(parser: *const Parser) bool {
    return parser.check(.right_paren) or parser.check(.kw_returning);
}

fn matchValueSign(parser: *Parser) bool {
    return parser.matchColon() or parser.matchWord("value");
}

fn expectValueSign(parser: *Parser) Error!void {
    if (matchValueSign(parser)) return;
    try parser.addError(parser.peek(), "expected VALUE or ':' behind the key");
    return error.ParseFailed;
}

/// `value [FORMAT JSON]`
fn parseValue(parser: *Parser) Error!*const Expr {
    const value = try parser.parseExpr(0);
    if (!try matchFormat(parser)) return value;
    return parser.castTo(value, .{ .data_type = .type_json });
}

fn matchFormat(parser: *Parser) Error!bool {
    if (!parser.checkWord("format") or !parser.checkAhead(.kw_json, 1)) return false;
    _ = parser.advance();
    _ = parser.advance();
    if (parser.matchWord("encoding") and !parser.matchWord("utf8")) {
        return parser.refuse(parser.peek(), "0A000", "a JSON text can only be in UTF8", .{});
    }
    return true;
}

/// The rest up to the `)`, which the standard has in this order.
fn parseRules(parser: *Parser, constructor: Constructor) Error!Rules {
    var rules: Rules = .{ .is_strict = !constructor.isObject() };
    const is_absent = parser.checkWord("absent");
    if ((is_absent or parser.check(.kw_null)) and parser.checkAhead(.kw_on, 1)) {
        _ = parser.advance();
        _ = parser.advance();
        _ = try parser.expect(.kw_null);
        rules.is_strict = is_absent;
    }
    if (constructor.isObject()) {
        rules.has_unique_keys = try parseUniqueKeys(parser) orelse false;
    }
    if (parser.match(.kw_returning)) {
        rules.returning = try parser.parseTypeName() orelse
            return parser.noType("expected a type behind RETURNING");
        _ = try matchFormat(parser);
    }
    _ = try parser.expect(.right_paren);
    return rules;
}

/// `WITH UNIQUE [KEYS]` or `WITHOUT UNIQUE [KEYS]`. Null if none of them is next.
pub fn parseUniqueKeys(parser: *Parser) Error!?bool {
    const is_with = parser.check(.kw_with);
    if (!is_with and !parser.check(.kw_without)) return null;
    if (!parser.checkAhead(.kw_unique, 1)) return null;
    _ = parser.advance();
    _ = parser.advance();
    _ = parser.matchWord("keys");
    return is_with;
}

/// A call of `json_build_object` or `json_build_array`. Behind their names stand the rules that no
/// function of PostgreSQL has.
fn makerCall(
    parser: *Parser,
    constructor: Constructor,
    what: []const u8,
    args: []const *const Expr,
    rules: *const Rules,
) Error!*const Expr {
    const name = try std.fmt.allocPrint(parser.arena.allocator(), "{s}_build_{s}{s}{s}", .{
        rules.prefix(),
        what,
        if (rules.has_unique_keys) " unique" else "",
        if (rules.is_strict) " strict" else "",
    });
    return returned(parser, .{ .function_call = .{
        .name = name,
        .args = args,
        .written = @tagName(constructor),
        .is_open_json = rules.returning == null,
    } }, rules);
}

/// A call of `json_agg`, `jsonb_object_agg_unique_strict` and those between.
fn aggregateCall(
    parser: *Parser,
    start: Token,
    constructor: Constructor,
    given: []const *const Expr,
    order: []const ast.OrderByItem,
    rules: *const Rules,
) Error!*const Expr {
    const gpa = parser.arena.allocator();
    const name = try std.fmt.allocPrint(gpa, "{s}{s}{s}{s}", .{
        rules.prefix(),
        if (constructor.isObject()) "_object_agg" else "_agg",
        if (rules.has_unique_keys) "_unique" else "",
        if (rules.is_strict) "_strict" else "",
    });
    const args = try gpa.dupe(*const Expr, given);
    const filter = try parser.parseFilter();
    if (!parser.check(.kw_over)) return returned(parser, .{ .function_call = .{
        .name = name,
        .args = args,
        .order_by = order,
        .filter_clause = filter,
        .written = @tagName(constructor),
        .is_open_json = rules.returning == null,
    } }, rules);
    if (order.len > 0) {
        const text = "aggregate ORDER BY is not implemented for window functions";
        return parser.refuse(start, "0A000", text, .{});
    }
    return returned(parser, .{ .window_function = try parser.parseWindowSpec(.{
        .name = name,
        .args = args,
        .filter_clause = filter,
        .written = @tagName(constructor),
        .is_open_json = rules.returning == null,
    }) }, rules);
}

/// With the type behind RETURNING.
fn returned(parser: *Parser, call: Expr, rules: *const Rules) Error!*const Expr {
    const document = try parser.arena.create(Expr, call);
    const target = rules.returning orelse return document;
    switch (target.data_type) {
        .type_json, .type_jsonb => return document,
        .type_blob => {
            const text = try parser.castTo(document, .{ .data_type = .type_text });
            const encoding = try parser.arena.create(Expr, .{ .string_literal = "UTF8" });
            return parser.arena.create(Expr, .{ .function_call = .{
                .name = "convert_to",
                .args = try parser.arena.allocator().dupe(*const Expr, &.{ text, encoding }),
                .written = call.function_call.written,
            } });
        },
        else => return parser.castTo(document, target),
    }
}

/// The call of a function whose result is a JSON, with the one that gives a JSONB.
pub fn withBinary(arena: std.mem.Allocator, call: *const Expr) std.mem.Allocator.Error!*const Expr {
    const own = try arena.create(Expr);
    own.* = call.*;
    const name = if (own.* == .window_function)
        &own.window_function.name
    else
        &own.function_call.name;
    name.* = try std.mem.concat(arena, u8, &.{ "jsonb", name.*["json".len..] });
    return own;
}

/// Writes a call as PostgreSQL shows it: `JSON_ARRAY(a, b NULL ON NULL RETURNING jsonb)`. False if
/// the call has another form in the statement.
pub fn write(printer: *const Printer, expr: *const Expr) expression_text.Error!bool {
    const name, const written, const args = switch (expr.*) {
        inline .function_call, .window_function => |*call| .{ call.name, call.written, call.args },
        else => return false,
    };
    const constructor = Constructor.find(written orelse return false) orelse return false;
    const out = printer.out;
    for (@tagName(constructor)) |letter| try out.writeByte(std.ascii.toUpper(letter));
    try out.writeAll("(");
    for (args, 0..) |arg, i| {
        const sign: []const u8 = if (constructor.isObject() and i % 2 == 1) " : " else ", ";
        if (i > 0) try out.writeAll(sign);
        try printer.write(arg);
    }
    if (expr.* == .function_call and expr.function_call.order_by.len > 0) {
        try out.writeAll(" ORDER BY ");
        try printer.order(expr.function_call.order_by);
    }
    const is_strict = std.mem.endsWith(u8, name, "strict");
    if (is_strict and constructor.isObject()) try out.writeAll(" ABSENT ON NULL");
    if (!is_strict and !constructor.isObject()) try out.writeAll(" NULL ON NULL");
    if (std.mem.find(u8, name, "unique") != null) try out.writeAll(" WITH UNIQUE KEYS");
    const is_binary = std.mem.startsWith(u8, name, "jsonb");
    try out.writeAll(if (is_binary) " RETURNING jsonb)" else " RETURNING json)");
    return true;
}

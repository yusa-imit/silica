//! Goes through expressions and plans by the types of their fields, so that no place is forgotten
//! when a node gets a new one.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ast = @import("ast.zig");
const Composite = @import("composite.zig").Composite;
const Domain = @import("domain.zig").Domain;
const Enumeration = @import("enumeration.zig").Enumeration;
const Expr = ast.Expr;
const Function = @import("system_function.zig").Function;

/// Types that somebody has made have no expressions of the statement.
fn isOwnType(comptime T: type) bool {
    return T == *const Enumeration or T == *const Domain or T == *const Composite or
        T == *const Function;
}

/// A copy of `value` in `arena` with the answer of `mapper` in the place of every expression.
///
/// `mapper` is a pointer to a type with `Error` and `expr`, which gets the outermost expressions
/// and calls `children` for those inside them. `enters_queries` tells whether the expressions of
/// queries inside expressions belong to it. With `setOperation`, it gets the set operations too,
/// after the queries inside them. With `resultColumns`, it can give the whole list behind SELECT
/// or RETURNING, or null to be asked about the expressions, and with `rowOfValues` each row behind
/// VALUES. With `tableRef`, it has the last word on each table in FROM, with `innerQuery` on each
/// query inside something else, and with `text` on each text.
pub fn map(
    arena: Allocator,
    mapper: anytype,
    comptime T: type,
    value: T,
) @TypeOf(mapper.*).Error!T {
    if (T == *const Expr) return mapper.expr(value);
    switch (@typeInfo(T)) {
        .pointer => |pointer| {
            if (comptime isOwnType(T)) return value;
            if (T == []const u8) {
                if (@hasDecl(@TypeOf(mapper.*), "text")) return mapper.text(value);
                return value;
            }
            if (T == *const ast.SelectStmt and !@TypeOf(mapper.*).enters_queries) return value;
            if (pointer.size == .one) {
                const copy = try arena.create(pointer.child);
                copy.* = try map(arena, mapper, pointer.child, value.*);
                const is_set = pointer.child == ast.SetOperation;
                if (is_set and @hasDecl(@TypeOf(mapper.*), "setOperation")) {
                    try mapper.setOperation(value, copy);
                }
                if (T == *const ast.TableRef and @hasDecl(@TypeOf(mapper.*), "tableRef")) {
                    return mapper.tableRef(value, copy);
                }
                if (T == *const ast.SelectStmt and @hasDecl(@TypeOf(mapper.*), "innerQuery")) {
                    return mapper.innerQuery(value, copy);
                }
                return copy;
            }
            if (T == []const ast.ResultColumn and @hasDecl(@TypeOf(mapper.*), "resultColumns")) {
                if (try mapper.resultColumns(value)) |own| return own;
            }
            const copy = try arena.alloc(pointer.child, value.len);
            const has_rows = T == []const []const *const Expr and
                @hasDecl(@TypeOf(mapper.*), "rowOfValues");
            for (copy, value) |*to, from| {
                if (has_rows) if (try mapper.rowOfValues(from)) |own| {
                    to.* = own;
                    continue;
                };
                to.* = try map(arena, mapper, pointer.child, from);
            }
            return copy;
        },
        .optional => |optional| {
            return try map(arena, mapper, optional.child, value orelse return null);
        },
        .@"struct" => |info| {
            var copy = value;
            inline for (info.field_names, info.field_types) |name, Field| {
                @field(copy, name) = try map(arena, mapper, Field, @field(value, name));
            }
            return copy;
        },
        .@"union" => switch (value) {
            inline else => |payload, tag| {
                const copy = try map(arena, mapper, @TypeOf(payload), payload);
                const both = @unionInit(T, @tagName(tag), copy);
                const has_own = T == ast.ResultColumn and
                    @hasDecl(@TypeOf(mapper.*), "resultColumn");
                return if (has_own) mapper.resultColumn(value, both) else both;
            },
        },
        .void, .bool, .int, .float, .@"enum" => return value,
        else => @compileError("no expression can be in " ++ @typeName(T)),
    }
}

/// A copy of a part of a statement that shares nothing with it but the types that somebody has
/// made. The catalog has those.
pub fn copyOf(arena: Allocator, comptime T: type, value: T) Allocator.Error!T {
    var copy: Copy = .{ .arena = arena };
    return map(arena, &copy, T, value);
}

const Copy = struct {
    arena: Allocator,

    pub const Error = Allocator.Error;
    pub const enters_queries = true;

    pub fn expr(self: *Copy, from: *const Expr) Error!*const Expr {
        return children(self.arena, self, from);
    }

    pub fn text(self: *Copy, from: []const u8) Error![]const u8 {
        return self.arena.dupe(u8, from);
    }
};

/// A copy of an expression with the answers of `mapper` for the expressions inside it.
pub fn children(
    arena: Allocator,
    mapper: anytype,
    expr: *const Expr,
) @TypeOf(mapper.*).Error!*const Expr {
    const copy = try arena.create(Expr);
    copy.* = try map(arena, mapper, Expr, expr.*);
    return copy;
}

/// Whether something holds for one of the expressions in `value`. `context.holds` gives null to
/// be asked about the expressions inside. `enters_queries` is as for `map`. With `holdsFor`, the
/// context is asked about the types of all other nodes too, and `holdsForTable` is as `holds` for
/// the tables of queries. `holdsForLock` has the answer for the FOR UPDATE of queries, and
/// `holdsForQuery` the one for a query inside something else.
pub fn any(context: anytype, comptime T: type, value: T) bool {
    if (T == *const Expr) return context.holds(value) orelse any(context, Expr, value.*);
    if (T == *const ast.SelectStmt) {
        if (!@TypeOf(context).enters_queries) return false;
        if (@hasDecl(@TypeOf(context), "holdsForQuery")) return context.holdsForQuery(value);
    }
    if (@hasDecl(@TypeOf(context), "holdsFor") and context.holdsFor(T)) return true;
    if (T == ast.LockingClause and @hasDecl(@TypeOf(context), "holdsForLock")) {
        return context.holdsForLock(value);
    }
    if (T == *const ast.TableRef and @hasDecl(@TypeOf(context), "holdsForTable")) {
        if (context.holdsForTable(value)) |holds| return holds;
    }
    switch (@typeInfo(T)) {
        .pointer => |pointer| {
            if (comptime (T == []const u8 or isOwnType(T))) return false;
            if (pointer.size == .one) return any(context, pointer.child, value.*);
            for (value) |item| if (any(context, pointer.child, item)) return true;
            return false;
        },
        .optional => |optional| {
            return any(context, optional.child, value orelse return false);
        },
        .@"struct" => |info| {
            inline for (info.field_names, info.field_types) |name, Field| {
                if (any(context, Field, @field(value, name))) return true;
            }
            return false;
        },
        .@"union" => switch (value) {
            inline else => |payload| return any(context, @TypeOf(payload), payload),
        },
        else => return false,
    }
}

/// Whether two expressions, or parts of them, are the same. `context` has the last word on two
/// expressions: `context.same(a, b)` can call this for what is inside them. Names of functions
/// are the same in any case. Queries are the same if they are written in the same way: `x` in one
/// can be another column than `x` around it.
pub fn equal(context: anytype, comptime T: type, a: T, b: T) bool {
    if (T == *const Expr) return context.same(a, b);
    if (T == *const ast.SelectStmt and @TypeOf(context) != AsWritten) {
        return a == b or equal(AsWritten{}, ast.SelectStmt, a.*, b.*);
    }
    switch (@typeInfo(T)) {
        .pointer => |pointer| {
            if (T == []const u8) return std.mem.eql(u8, a, b);
            if (comptime isOwnType(T)) return a == b;
            if (pointer.size == .one) return equal(context, pointer.child, a.*, b.*);
            if (a.len != b.len) return false;
            for (a, b) |x, y| if (!equal(context, pointer.child, x, y)) return false;
            return true;
        },
        .optional => |optional| {
            if (a == null or b == null) return a == null and b == null;
            return equal(context, optional.child, a.?, b.?);
        },
        .@"struct" => |info| {
            inline for (info.field_names, info.field_types) |name, Field| {
                // `date(at)` is the same as `at::date`.
                if (comptime std.mem.eql(u8, name, "function")) continue;
                const x = @field(a, name);
                const y = @field(b, name);
                const is_name = comptime Field == []const u8 and std.mem.eql(u8, name, "name");
                if (is_name) {
                    if (!std.ascii.eqlIgnoreCase(x, y)) return false;
                } else if (!equal(context, Field, x, y)) return false;
            }
            return true;
        },
        .@"union" => {
            if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
            switch (a) {
                inline else => |x, tag| {
                    return equal(context, @TypeOf(x), x, @field(b, @tagName(tag)));
                },
            }
        },
        else => return a == b,
    }
}

/// For `equal`: without another name for the same column.
pub const AsWritten = struct {
    pub fn same(self: AsWritten, a: *const Expr, b: *const Expr) bool {
        return a == b or equal(self, Expr, a.*, b.*);
    }
};

/// For `equal`: parentheses change nothing.
pub const WithoutParentheses = struct {
    pub fn same(self: WithoutParentheses, a: *const Expr, b: *const Expr) bool {
        return a == b or equal(self, Expr, bare(a).*, bare(b).*);
    }
};

/// An expression without the parentheses around it.
pub fn bare(expr: *const Expr) *const Expr {
    var inner = expr;
    while (inner.* == .paren) inner = inner.paren;
    return inner;
}

// ── Tests ────────────────────────────

const testing = std.testing;

/// Puts 7 in the place of every parameter.
const Seven = struct {
    arena: Allocator,

    const Error = Allocator.Error;
    const enters_queries = true;

    fn expr(self: *Seven, from: *const Expr) Error!*const Expr {
        if (from.* != .bind_parameter) return children(self.arena, self, from);
        const seven = try self.arena.create(Expr);
        seven.* = .{ .integer_literal = 7 };
        return seven;
    }
};

/// The first name in an expression, or the text of a literal. It says where a statement has the
/// expression, see `failure.positionOf`.
pub fn nameIn(expr: *const Expr) ?[]const u8 {
    return switch (expr.*) {
        .column_ref => |name| name.prefix orelse name.name,
        .string_literal => |text| text,
        .function_call => |call| call.name,
        .ordered_set_agg => |call| call.name,
        .window_function => |call| call.name,
        .paren => |inner| nameIn(inner),
        .cast => |conversion| nameIn(conversion.expr),
        .unary_op => |operation| nameIn(operation.operand),
        .binary_op => |operation| nameIn(operation.left) orelse nameIn(operation.right),
        .array_subscript => |subscript| nameIn(subscript.array),
        else => null,
    };
}

test "map reaches the expressions in every clause of a query" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const parameter: Expr = .{ .bind_parameter = 0 };
    const seven: Expr = .{ .integer_literal = 7 };
    var from: [2]ast.SelectStmt = undefined;
    for (&from, [_]*const Expr{ &parameter, &seven }) |*query, value| {
        const inner = try arena.create(ast.SelectStmt);
        inner.* = .{ .columns = try arena.dupe(ast.ResultColumn, &.{.{ .expr = .{
            .value = value,
        } }}) };
        const subquery = try arena.create(Expr);
        subquery.* = .{ .subquery = inner };
        query.* = .{
            .columns = try arena.dupe(ast.ResultColumn, &.{
                .all_columns,
                .{ .expr = .{ .value = subquery, .alias = "x" } },
            }),
            .where = value,
            .group_by = try arena.dupe(*const Expr, &.{value}),
            .order_by = try arena.dupe(ast.OrderByItem, &.{.{ .expr = value }}),
            .limit = value,
        };
    }
    var mapper: Seven = .{ .arena = arena };
    const result = try map(arena, &mapper, ast.SelectStmt, from[0]);

    const inner = result.columns[1].expr.value.subquery;
    try testing.expectEqual(7, inner.columns[0].expr.value.integer_literal);
    try testing.expectEqual(7, result.where.?.integer_literal);
    try testing.expectEqual(7, result.group_by[0].integer_literal);
    try testing.expectEqual(7, result.order_by[0].expr.integer_literal);
    try testing.expectEqual(7, result.limit.?.integer_literal);
    try testing.expectEqual(null, result.having);
    try testing.expectEqualStrings("x", result.columns[1].expr.alias.?);
}

test equal {
    const one: Expr = .{ .integer_literal = 1 };
    const two: Expr = .{ .integer_literal = 2 };
    const in_parens: Expr = .{ .paren = &one };
    const cases = [_]struct { Expr, Expr, bool }{
        .{ one, one, true },
        .{ one, two, false },
        .{ one, in_parens, true },
        .{ .{ .string_literal = "a" }, .{ .string_literal = "A" }, false },
        .{
            .{ .function_call = .{ .name = "abs", .args = &.{&one} } },
            .{ .function_call = .{ .name = "ABS", .args = &.{&in_parens} } },
            true,
        },
        .{
            .{ .function_call = .{ .name = "sum", .args = &.{&one} } },
            .{ .function_call = .{ .name = "sum", .args = &.{&one}, .distinct = true } },
            false,
        },
        .{
            .{ .function_call = .{ .name = "sum", .args = &.{&one} } },
            .{ .function_call = .{ .name = "sum", .args = &.{ &one, &one } } },
            false,
        },
    };
    const plain: WithoutParentheses = .{};
    for (cases) |case| try testing.expectEqual(case[2], plain.same(&case[0], &case[1]));
}

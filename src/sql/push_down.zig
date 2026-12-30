//! Lets joins decide as early as they can which rows they need.
//!
//! `FROM a, b WHERE a.id = b.id AND a.x = 1` would make every pair of rows first. The condition is
//! a list of parts with AND between them. A part that reads one table goes to its rows, where an
//! index can help. A part that reads several goes to the ON of the first join that has them all,
//! where equal columns make a hash join. The parts of ON go down in the same way.
//!
//! Joins that keep no rows without a partner can be made in any order. Each table comes as soon as
//! an equality ties it to those before it: `FROM a, b, c WHERE a.id = c.a AND b.id = c.b` joins `c`
//! before `b`. The columns stay in the order of FROM, see `arrange.zig`.
//!
//! Only parts that cannot fail move. `x <> 0 AND 1 / x > 2` must not divide by the zeros that the
//! part before it leaves out, and a part that moves is decided for rows that the others leave out.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const BitSet = std.DynamicBitSetUnmanaged;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const planner = @import("planner.zig");
const ColumnRef = planner.ColumnRef;
const PlanNode = planner.PlanNode;
const rewrite = @import("rewrite.zig");

pub const Parts = std.ArrayList(*const Expr);

/// The rows of a join for which `condition` is true. Null stands for all of them.
pub fn filterJoin(
    arena: *ast.AstArena,
    join: *const PlanNode,
    condition: ?*const Expr,
) Allocator.Error!*const PlanNode {
    assert(join.* == .join);
    var parts: Parts = .empty;
    if (condition) |whole| try splitParts(arena.allocator(), whole, &parts);
    return place(arena, join, parts.items);
}

/// The rows of `node` for which all of `parts` are true.
fn place(
    arena: *ast.AstArena,
    node: *const PlanNode,
    parts: []const *const Expr,
) Allocator.Error!*const PlanNode {
    if (node.* != .join) return filter(arena, node, parts);
    if (!isProduct(node)) return placeInSides(arena, node, parts);
    var product: Product = .{ .arena = arena };
    try product.read(node);
    return product.join(parts);
}

/// Whether it is a join of pairs and nothing else, whose sides do not read each other. One with
/// USING keeps its order: a name without a table means the column that comes first.
fn isProduct(node: *const PlanNode) bool {
    if (node.* != .join or node.join.is_lateral or node.join.using != null) return false;
    return node.join.join_type == .inner or node.join.join_type == .cross;
}

/// For an outer join, or one with a LATERAL side, which has to stay as it is.
fn placeInSides(
    arena: *ast.AstArena,
    node: *const PlanNode,
    parts: []const *const Expr,
) Allocator.Error!*const PlanNode {
    const gpa = arena.allocator();
    var join = node.join;
    const keeps_left = join.join_type == .left or join.join_type == .full;
    const keeps_right = join.join_type == .right or join.join_type == .full;
    const reader: Reader = try .init(gpa, &.{ join.left, join.right });
    var left: Parts = .empty;
    var right: Parts = .empty;
    var above: Parts = .empty;
    for (parts) |part| {
        // A side has NULLs where the join keeps a row of the other one, whatever its rows are.
        const side = try reader.onlyInput(part);
        const can_move = if (side == 0) !keeps_right else !keeps_left and !join.is_lateral;
        const to = if (side == null or !can_move) &above else if (side == 0) &left else &right;
        try to.append(gpa, part);
    }
    var on: Parts = .empty;
    if (join.on_condition) |condition| try splitParts(gpa, condition, &on);
    var on_kept: ?*const Expr = null;
    for (on.items) |part| {
        // The rows that the join keeps are there also if ON is false for them.
        const side = if (join.is_lateral) null else try reader.onlyInput(part);
        if (side == 0 and !keeps_left) {
            try left.append(gpa, part);
        } else if (side == 1 and !keeps_right) {
            try right.append(gpa, part);
        } else on_kept = try both(arena, on_kept, part);
    }
    join.left = try place(arena, join.left, left.items);
    join.right = try place(arena, join.right, right.items);
    // Without a condition, all pairs are partners.
    if (on_kept == null and on.items.len > 0) on_kept = try arena.create(Expr, .{
        .boolean_literal = true,
    });
    join.on_condition = on_kept;
    return filter(arena, try arena.create(PlanNode, .{ .join = join }), above.items);
}

/// Joins whose order does not matter, as a list of what they read.
const Product = struct {
    arena: *ast.AstArena,
    inputs: std.ArrayList(*const PlanNode) = .empty,
    conditions: std.ArrayList(Condition) = .empty,

    /// A part of the ON of a join, which reads the inputs from `first` up to `end`.
    const Condition = struct { part: *const Expr, first: usize, end: usize };

    /// A part that waits until all inputs that it reads are joined.
    const Waiting = struct {
        part: *const Expr,
        needs: BitSet,
        /// The two inputs, if it is an equality of a value of one and a value of another one.
        tie: ?[2]usize,
    };

    fn read(self: *Product, node: *const PlanNode) Allocator.Error!void {
        const gpa = self.arena.allocator();
        if (!isProduct(node)) return self.inputs.append(gpa, node);
        const first = self.inputs.items.len;
        try self.read(node.join.left);
        try self.read(node.join.right);
        var parts: Parts = .empty;
        if (node.join.on_condition) |condition| try splitParts(gpa, condition, &parts);
        for (parts.items) |part| {
            const end = self.inputs.items.len;
            try self.conditions.append(gpa, .{ .part = part, .first = first, .end = end });
        }
    }

    /// The rows of all these joins for which `parts` are true.
    fn join(self: *Product, parts: []const *const Expr) Allocator.Error!*const PlanNode {
        const gpa = self.arena.allocator();
        const inputs = self.inputs.items;
        const reader: Reader = try .init(gpa, inputs);
        const below = try gpa.alloc(Parts, inputs.len);
        @memset(below, .empty);
        var above: Parts = .empty;
        var waiting: std.ArrayList(Waiting) = .empty;
        for (self.conditions.items) |condition| {
            const part = condition.part;
            var needs = try reader.inputsOf(part) orelse try BitSet.initEmpty(gpa, inputs.len);
            if (needs.count() == 1) {
                try below[needs.findFirstSet().?].append(gpa, part);
                continue;
            }
            // One that must not move is for the join that it was written for.
            const all: std.bit_set.Range = .{ .start = condition.first, .end = condition.end };
            if (needs.count() == 0) needs.setRangeValue(all, true);
            const tie = try reader.tieOf(part);
            try waiting.append(gpa, .{ .part = part, .needs = needs, .tie = tie });
        }
        for (parts) |part| {
            const needs = try reader.inputsOf(part) orelse try BitSet.initEmpty(gpa, inputs.len);
            const tie = try reader.tieOf(part);
            switch (needs.count()) {
                0 => try above.append(gpa, part),
                1 => try below[needs.findFirstSet().?].append(gpa, part),
                else => try waiting.append(gpa, .{ .part = part, .needs = needs, .tie = tie }),
            }
        }
        const node = try self.joinInputs(below, &waiting);
        assert(waiting.items.len == 0);
        return filter(self.arena, node, above.items);
    }

    fn joinInputs(
        self: *Product,
        below: []const Parts,
        waiting: *std.ArrayList(Waiting),
    ) Allocator.Error!*const PlanNode {
        const inputs = self.inputs.items;
        var joined: BitSet = try .initEmpty(self.arena.allocator(), inputs.len);
        joined.set(0);
        const order = try self.arena.allocator().alloc(usize, inputs.len);
        order[0] = 0;
        var node = try place(self.arena, inputs[0], below[0].items);
        for (order[1..]) |*place_in_from| {
            const next = nextInput(&joined, waiting.items);
            joined.set(next);
            place_in_from.* = next;
            var on: ?*const Expr = null;
            var i: usize = 0;
            while (i < waiting.items.len) {
                if (waiting.items[i].needs.subsetOf(joined)) {
                    on = try both(self.arena, on, waiting.orderedRemove(i).part);
                } else i += 1;
            }
            node = try self.arena.create(PlanNode, .{ .join = .{
                .left = node,
                .right = try place(self.arena, inputs[next], below[next].items),
                .join_type = if (on == null) .cross else .inner,
                .on_condition = on,
            } });
        }
        if (std.sort.isSorted(usize, order, {}, std.sort.asc(usize))) return node;
        return self.arena.create(PlanNode, .{ .arrange = .{ .input = node, .order = order } });
    }

    /// The first input that an equality ties to those that are joined, or else the first one left.
    fn nextInput(joined: *const BitSet, waiting: []const Waiting) usize {
        var found: ?usize = null;
        for (waiting) |*part| {
            const tie = part.tie orelse continue;
            if (joined.isSet(tie[0]) == joined.isSet(tie[1])) continue;
            const input = if (joined.isSet(tie[0])) tie[1] else tie[0];
            found = @min(found orelse input, input);
        }
        return found orelse for (0..joined.capacity()) |input| {
            if (!joined.isSet(input)) break input;
        } else unreachable; // SAFETY: the caller asks once for each input after the first.
    }
};

/// Whether an expression has a value for every row, so that it can be decided earlier than the
/// conditions around it.
pub fn isSafe(expr: *const Expr) bool {
    const reader: Reader = .{ .arena = .failing, .columns = &.{} };
    var inputs: BitSet = .{}; // Without columns, nothing sets a bit.
    return reader.add(&inputs, expr);
}

/// Finds out which of several inputs an expression reads.
const Reader = struct {
    arena: Allocator,
    /// The columns of each input.
    columns: []const []const ColumnRef,

    fn init(arena: Allocator, inputs: []const *const PlanNode) Allocator.Error!Reader {
        const columns = try arena.alloc([]const ColumnRef, inputs.len);
        for (columns, inputs) |*of_input, input| {
            of_input.* = try planner.planColumns(arena, input);
        }
        return .{ .arena = arena, .columns = columns };
    }

    /// Null if the part reads several, or none, or must not move.
    fn onlyInput(self: *const Reader, part: *const Expr) Allocator.Error!?usize {
        const inputs = try self.inputsOf(part) orelse return null;
        return if (inputs.count() == 1) inputs.findFirstSet() else null;
    }

    /// Null if the part must not move.
    fn inputsOf(self: *const Reader, part: *const Expr) Allocator.Error!?BitSet {
        var inputs: BitSet = try .initEmpty(self.arena, self.columns.len);
        return if (self.add(&inputs, part)) inputs else null;
    }

    /// Returns false for an expression that can fail, or that reads something else than columns.
    fn add(self: *const Reader, inputs: *BitSet, expr: *const Expr) bool {
        switch (expr.*) {
            .integer_literal,
            .float_literal,
            .numeric_literal,
            .string_literal,
            .blob_literal,
            .boolean_literal,
            .null_literal,
            .bind_parameter,
            => return true,
            .column_ref => |name| {
                // One of a query around this one has the same value for all rows.
                if (self.inputOf(name)) |input| inputs.set(input);
                return true;
            },
            .paren => |inner| return self.add(inputs, inner),
            // If a constant does not fit the type, that is an error for every row.
            .cast => |cast| {
                const is_safe = switch (cast.target_type) {
                    .type_text, .type_varchar, .type_citext => cast.modifier.domain == null,
                    else => false,
                };
                return isConstant(cast.expr) or is_safe and self.add(inputs, cast.expr);
            },
            .function_call => |call| {
                if (isConstant(expr)) return true;
                return safe_functions.has(call.name) and self.addAll(inputs, call.args);
            },
            .unary_op => |unary| return switch (unary.op) {
                .not => self.add(inputs, unary.operand),
                .negate => isConstant(unary.operand),
                .bitwise_not => false,
            },
            .binary_op => |binary| {
                const is_safe = isComparison(binary.op) or
                    binary.op == .@"and" or binary.op == .@"or";
                if (!is_safe) return isConstant(expr);
                return self.addAll(inputs, &.{ binary.left, binary.right });
            },
            inline .any, .all => |list| {
                return isComparison(list.op) and self.addAll(inputs, &.{ list.expr, list.array });
            },
            .array_constructor => |items| return self.addAll(inputs, items),
            .between => |b| return self.addAll(inputs, &.{ b.expr, b.low, b.high }),
            .in_list => |in| return self.add(inputs, in.expr) and self.addAll(inputs, in.list),
            .is_null => |is| return self.add(inputs, is.expr),
            .is_distinct_from => |is| return self.addAll(inputs, &.{ is.left, is.right }),
            .like => |like| return !like.similar and isPlainPattern(like.pattern) and
                self.add(inputs, like.expr),
            else => return false,
        }
    }

    fn addAll(self: *const Reader, inputs: *BitSet, exprs: []const *const Expr) bool {
        for (exprs) |expr| if (!self.add(inputs, expr)) return false;
        return true;
    }

    /// Null for a column that no input has: it belongs to a query around this one.
    fn inputOf(self: *const Reader, name: ast.Name) ?usize {
        for (self.columns, 0..) |columns, input| for (columns) |column| {
            if (!std.ascii.eqlIgnoreCase(column.column, name.name)) continue;
            if (std.mem.eql(u8, name.prefix orelse return input, column.table)) return input;
        };
        return null;
    }

    fn tieOf(self: *const Reader, part: *const Expr) Allocator.Error!?[2]usize {
        if (part.* != .binary_op or part.binary_op.op != .equal) return null;
        const left = try self.onlyInput(part.binary_op.left) orelse return null;
        const right = try self.onlyInput(part.binary_op.right) orelse return null;
        return .{ left, right };
    }
};

/// Functions that have a result for all texts.
const safe_functions = std.StaticStringMap(void).initComptime(.{
    .{"lower"}, .{"upper"}, .{"trim"},   .{"btrim"},  .{"ltrim"},
    .{"rtrim"}, .{"md5"},   .{"length"}, .{"concat"}, .{"coalesce"},
});

/// Functions that have the same result for all rows of a statement if their arguments do.
const steady_functions = std.StaticStringMapWithEql(
    void,
    std.static_string_map.eqlAsciiIgnoreCase,
).initComptime(.{
    .{"now"},              .{"current_timestamp"}, .{"localtimestamp"}, .{"transaction_timestamp"},
    .{"current_date"},     .{"current_time"},      .{"localtime"},      .{"statement_timestamp"},
    .{"date_trunc"},       .{"make_interval"},     .{"make_date"},      .{"current_setting"},
    .{"current_user"},     .{"session_user"},      .{"current_schema"}, .{"to_timestamp"},
    .{"make_timestamptz"}, .{"timezone"},
});

fn isComparison(op: ast.BinaryOp) bool {
    return switch (op) {
        .equal,
        .not_equal,
        .less_than,
        .greater_than,
        .less_than_or_equal,
        .greater_than_or_equal,
        => true,
        else => false,
    };
}

/// Whether an expression is the same for all rows. If it has no value, that is an error for each.
pub fn isConstant(expr: *const Expr) bool {
    return switch (rewrite.bare(expr).*) {
        .integer_literal,
        .float_literal,
        .numeric_literal,
        .string_literal,
        .boolean_literal,
        .null_literal,
        .bind_parameter,
        => true,
        .cast => |cast| isConstant(cast.expr),
        .unary_op => |unary| isConstant(unary.operand),
        .binary_op => |binary| isConstant(binary.left) and isConstant(binary.right),
        .is_null => |is| isConstant(is.expr),
        .function_call => |call| for (call.args) |arg| {
            if (!isConstant(arg)) break false;
        } else steady_functions.has(call.name),
        else => false,
    };
}

/// A pattern can be an error only if it ends with a backslash.
fn isPlainPattern(expr: *const Expr) bool {
    const pattern = rewrite.bare(expr);
    if (pattern.* != .string_literal) return false;
    return std.mem.findScalar(u8, pattern.string_literal, '\\') == null;
}

/// The expressions that all have to be true for `condition` to be true, in their order.
pub fn splitParts(gpa: Allocator, condition: *const Expr, parts: *Parts) Allocator.Error!void {
    // A list of thousands of parts is a tree that is as deep on its left side.
    var last: Parts = .empty;
    var next = rewrite.bare(condition);
    while (next.* == .binary_op and next.binary_op.op == .@"and") {
        try last.append(gpa, next.binary_op.right);
        next = rewrite.bare(next.binary_op.left);
    }
    try parts.append(gpa, next);
    while (last.pop()) |right| {
        const expr = rewrite.bare(right);
        if (expr.* == .binary_op and expr.binary_op.op == .@"and") {
            try splitParts(gpa, expr, parts);
        } else try parts.append(gpa, expr);
    }
}

pub fn filter(
    arena: *ast.AstArena,
    node: *const PlanNode,
    parts: []const *const Expr,
) Allocator.Error!*const PlanNode {
    if (parts.len == 0) return node;
    // With one condition, an index can serve all of it.
    const has_filter = node.* == .filter;
    var predicate: ?*const Expr = if (has_filter) node.filter.predicate else null;
    for (parts) |part| predicate = try both(arena, predicate, part);
    return arena.create(PlanNode, .{ .filter = .{
        .input = if (has_filter) node.filter.input else node,
        .predicate = predicate.?,
    } });
}

fn both(
    arena: *ast.AstArena,
    left: ?*const Expr,
    right: *const Expr,
) Allocator.Error!*const Expr {
    const first = left orelse return right;
    return arena.create(Expr, .{ .binary_op = .{ .left = first, .op = .@"and", .right = right } });
}

// ── Tests ────────────────────────────

const testing = std.testing;

/// What FROM and WHERE become: `[...]` is a filter, and `*` a join without a condition.
fn expectJoins(sql: []const u8, expected: []const u8) !void {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = @import("analyzer.zig").MemorySchema.init(testing.allocator);
    defer schema.deinit();
    schema.addTable("users", &.{
        .{ .name = "id", .column_type = .integer, .flags = .{ .not_null = true } },
        .{ .name = "age", .column_type = .integer, .flags = .{} },
    });
    schema.addTable("items", &.{
        .{ .name = "code", .column_type = .integer, .flags = .{ .not_null = true } },
        .{ .name = "label", .column_type = .text, .flags = .{} },
    });
    schema.addTable("orders", &.{
        .{ .name = "number", .column_type = .integer, .flags = .{ .not_null = true } },
        .{ .name = "user_id", .column_type = .integer, .flags = .{} },
        .{ .name = "item_code", .column_type = .integer, .flags = .{} },
        .{ .name = "amount", .column_type = .integer, .flags = .{} },
    });
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    try text.writer.print("SELECT 1 FROM {s}", .{sql});
    var parser = try @import("parser.zig").Parser.init(testing.allocator, text.written(), &arena);
    defer parser.deinit();
    const stmt = (try parser.parseStatement()).?;
    var plan = planner.Planner.init(&arena, schema.provider());
    const logical = try plan.plan(stmt);
    var optimizer: @import("optimizer.zig").Optimizer = .init(&arena);
    const optimized = try optimizer.optimize(logical);
    var joins: std.Io.Writer.Allocating = .init(testing.allocator);
    defer joins.deinit();
    try writeNode(&joins.writer, optimized.root.project.input);
    try testing.expectEqualStrings(expected, joins.written());
}

fn writeNode(writer: *std.Io.Writer, node: *const PlanNode) !void {
    switch (node.*) {
        .scan => |scan| try writer.writeAll(scan.alias orelse scan.table),
        .arrange => |arrange| try writeNode(writer, arrange.input),
        .shared_columns => |shared| try writeNode(writer, shared.input),
        .subquery_scan => |query| try writer.writeAll(query.alias),
        .filter => |f| {
            try writeNode(writer, f.input);
            try writer.writeAll("[");
            try writeExpr(writer, f.predicate);
            try writer.writeAll("]");
        },
        .join => |join| {
            try writer.writeAll("(");
            try writeNode(writer, join.left);
            const is_product = isProduct(node);
            if (is_product) try writer.writeAll(if (join.on_condition == null) " * " else " + ");
            if (!is_product) try writer.print(" {t} ", .{join.join_type});
            try writeNode(writer, join.right);
            if (join.on_condition) |condition| {
                try writer.writeAll(" on ");
                try writeExpr(writer, condition);
            }
            try writer.writeAll(")");
        },
        else => try writer.writeAll("?"),
    }
}

fn writeExpr(writer: *std.Io.Writer, expr: *const Expr) !void {
    switch (expr.*) {
        .column_ref => |name| {
            if (name.prefix) |prefix| try writer.print("{s}.", .{prefix});
            try writer.writeAll(name.name);
        },
        .integer_literal => |number| try writer.print("{d}", .{number}),
        .boolean_literal => |value| try writer.print("{}", .{value}),
        .string_literal => |string| try writer.print("'{s}'", .{string}),
        .function_call => |call| try writer.print("{s}()", .{call.name}),
        .is_null => |is| {
            try writeExpr(writer, is.expr);
            try writer.writeAll(" is null");
        },
        .like => |like| {
            try writeExpr(writer, like.expr);
            try writer.writeAll(" like ");
            try writeExpr(writer, like.pattern);
        },
        .binary_op => |binary| {
            try writeExpr(writer, binary.left);
            try writer.writeAll(switch (binary.op) {
                .equal => " = ",
                .greater_than => " > ",
                .divide => " / ",
                .@"and" => " and ",
                .@"or" => " or ",
                else => " ? ",
            });
            try writeExpr(writer, binary.right);
        },
        else => try writer.writeAll("?"),
    }
}

test "each part of WHERE goes to the first join or table that has all that it reads" {
    try expectJoins(
        "users u, orders o WHERE u.id = o.user_id AND u.age = 30 AND amount > 5",
        "(u[u.age = 30] + o[amount > 5] on u.id = o.user_id)",
    );
    try expectJoins(
        "users u, orders o, items i WHERE o.item_code = i.code AND i.label LIKE 'a%' " ++
            "AND (o.user_id = u.id AND (o.amount > u.age OR o.amount IS NULL))",
        "((u + o on o.user_id = u.id and o.amount > u.age or o.amount is null) + " ++
            "i[i.label like 'a%'] on o.item_code = i.code)",
    );
    try expectJoins(
        "users u JOIN orders o ON u.id = o.user_id AND o.amount > 5 AND u.age = 1 " ++
            "WHERE o.number = 2",
        "(u[u.age = 1] + o[o.amount > 5 and o.number = 2] on u.id = o.user_id)",
    );
}

test "a table that nothing ties to those before it waits" {
    try expectJoins(
        "users u, items i, orders o WHERE u.id = o.user_id AND i.code = o.item_code",
        "((u + o on u.id = o.user_id) + i on i.code = o.item_code)",
    );
    try expectJoins(
        "users u, items i, orders o WHERE u.id = o.user_id",
        "((u + o on u.id = o.user_id) * i)",
    );
    try expectJoins("users u, items i, orders o", "((u * i) * o)");
    // An outer join is one of the tables, and stays as it is.
    try expectJoins(
        "users u, items i LEFT JOIN orders o ON i.code = o.item_code WHERE u.id = i.code",
        "((u + i on u.id = i.code) left o on i.code = o.item_code)",
    );
    try expectJoins(
        "items i LEFT JOIN orders o ON i.code = o.item_code, items j, users u " ++
            "WHERE u.id = i.code AND j.code = u.id",
        "(((i left o on i.code = o.item_code) + u on u.id = i.code) + j on j.code = u.id)",
    );
}

test "no part goes where it would change which rows an outer join keeps" {
    try expectJoins(
        "users u LEFT JOIN orders o ON u.id = o.user_id AND o.amount > 5 AND u.age = 1 " ++
            "WHERE u.id = 7 AND o.number IS NULL",
        "(u[u.id = 7] left o[o.amount > 5] on u.id = o.user_id and u.age = 1)[o.number is null]",
    );
    try expectJoins(
        "users u RIGHT JOIN orders o ON u.id = o.user_id AND o.amount > 5 AND u.age = 1 " ++
            "WHERE u.id = 7 AND o.number = 3",
        "(u[u.age = 1] right o[o.number = 3] on u.id = o.user_id and o.amount > 5)[u.id = 7]",
    );
    try expectJoins(
        "users u FULL JOIN orders o ON u.id = o.user_id AND o.amount > 5 WHERE u.id = 7",
        "(u full o on u.id = o.user_id and o.amount > 5)[u.id = 7]",
    );
    try expectJoins(
        "users u LEFT JOIN orders o ON o.amount > 5",
        "(u left o[o.amount > 5] on true)",
    );
}

test "a part that can fail is decided last" {
    try expectJoins(
        "users u, orders o WHERE 1 / u.age > 0 AND u.age > 0 AND u.id = o.user_id",
        "(u[u.age > 0] + o on u.id = o.user_id)[1 / u.age > 0]",
    );
    try expectJoins(
        "users u, orders o WHERE random() > u.age AND u.id = o.user_id AND other.x = 1",
        "(u + o on u.id = o.user_id)[random() > u.age and other.x = 1]",
    );
    // One of ON stays with its join, so that the next join does not get all pairs.
    try expectJoins(
        "users u JOIN orders o ON abs(u.id) = o.user_id JOIN items i ON o.item_code = i.code",
        "((u + o on abs() = o.user_id) + i on o.item_code = i.code)",
    );
}

test "a query that reads the row before it stays behind it" {
    try expectJoins(
        "users u, LATERAL (SELECT u.age + 1 AS next) l, orders o " ++
            "WHERE u.id = 1 AND l.next = 3 AND o.amount = l.next",
        "((u[u.id = 1] cross l)[l.next = 3] + o on o.amount = l.next)",
    );
}

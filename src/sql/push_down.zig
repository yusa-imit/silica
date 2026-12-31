//! Lets joins decide as early as they can which rows they need.
//!
//! `FROM a, b WHERE a.id = b.id AND a.x = 1` would make every pair of rows first. The condition is
//! a list of parts with AND between them. A part that reads one table goes to its rows, where an
//! index can help. A part that reads several goes to the ON of the first join that has them all,
//! where equal columns make a hash join. The parts of ON go down in the same way.
//!
//! Joins that keep no rows without a partner can be made in any order. Each table comes as soon as
//! an equality ties it to those before it: `FROM a, b, c WHERE a.id = c.a AND b.id = c.b` joins `c`
//! before `b`. If another order has far fewer rows to look at, as `join_order.zig` finds out from
//! the sizes of the tables, that one is taken. The columns stay in the order of FROM, see
//! `arrange.zig`.
//!
//! Only parts that cannot fail move. `x <> 0 AND 1 / x > 2` must not divide by the zeros that the
//! part before it leaves out, and a part that moves is decided for rows that the others leave out.
//! The exception is an equality that ties two inputs, such as `a.id = b.id + 1`, if a join has no
//! other condition and all parts before this one have been decided for its rows already.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const BitSet = std.DynamicBitSetUnmanaged;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const common_part = @import("common_part.zig");
const join_graph = @import("join_graph.zig");
const join_order = @import("join_order.zig");
const planner = @import("planner.zig");
const ColumnRef = planner.ColumnRef;
const PlanNode = planner.PlanNode;
const EngineError = @import("engine.zig").EngineError;
const rewrite = @import("rewrite.zig");
const row_guess = @import("row_guess.zig");

pub const Parts = std.ArrayList(*const Expr);

/// What helps to choose between the orders of joins.
pub const Guide = struct {
    guesser: *row_guess.Guesser,
    goal: Goal = .{},
};

/// What a query wants of the rows of its FROM.
pub const Goal = struct {
    /// Whether it may take only the first of them.
    is_limited: bool = false,
    /// Their order. Empty if any will do, or if nobody can tell.
    order_by: []const ast.OrderByItem = &.{},
};

/// The rows of a join for which `condition` is true. Null stands for all of them. Without a guide,
/// the tables stay in the order of FROM as far as they can.
pub fn filterJoin(
    arena: *ast.AstArena,
    join: *const PlanNode,
    condition: ?*const Expr,
    guide: ?*const Guide,
) Allocator.Error!*const PlanNode {
    assert(join.* == .join);
    var parts: Parts = .empty;
    if (condition) |whole| try splitParts(arena.allocator(), whole, &parts);
    return place(arena, join, parts.items, guide);
}

/// The rows of `node` for which all of `parts` are true.
fn place(
    arena: *ast.AstArena,
    node: *const PlanNode,
    parts: []const *const Expr,
    guide: ?*const Guide,
) Allocator.Error!*const PlanNode {
    if (node.* != .join) return filter(arena, node, parts);
    if (!isProduct(node)) return placeInSides(arena, node, parts, guide);
    var product: Product = .{ .arena = arena, .guide = guide };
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
    guide: ?*const Guide,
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
    join.left = try place(arena, join.left, left.items, guide);
    const own: ?Guide = if (guide) |around| .{ .guesser = around.guesser } else null;
    join.right = try place(arena, join.right, right.items, if (own) |*all| all else null);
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
    guide: ?*const Guide,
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
        /// Its place in WHERE, counted from 1. That of a part of ON is 0.
        place_in_where: usize,
    };

    /// A part of WHERE that is decided behind the joins, unless a join needs its equality.
    const Late = struct { part: *const Expr, tie: ?[2]usize, place_in_where: usize };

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
        var late: std.ArrayList(Late) = .empty;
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
            try addToInputs(&reader, part, &needs, below);
            const tie = try reader.tieOf(part);
            try waiting.append(gpa, .{
                .part = part,
                .needs = needs,
                .tie = tie,
                .place_in_where = 0,
            });
        }
        for (parts, 1..) |part, place_in_where| {
            const needs = try reader.inputsOf(part) orelse try BitSet.initEmpty(gpa, inputs.len);
            switch (needs.count()) {
                0 => {
                    try addToInputs(&reader, part, &try .initFull(gpa, inputs.len), below);
                    try late.append(gpa, .{
                        .part = part,
                        .tie = try reader.withFailing().tieOf(part),
                        .place_in_where = place_in_where,
                    });
                },
                1 => try below[needs.findFirstSet().?].append(gpa, part),
                else => {
                    try addToInputs(&reader, part, &needs, below);
                    try waiting.append(gpa, .{
                        .part = part,
                        .needs = needs,
                        .tie = try reader.tieOf(part),
                        .place_in_where = place_in_where,
                    });
                },
            }
        }
        const node = try self.joinFaster(&reader, below, waiting.items) orelse node: {
            const node = try self.joinInputs(below, &waiting, &late);
            assert(waiting.items.len == 0);
            break :node node;
        };
        var above: Parts = .empty;
        for (late.items) |*own| try above.append(gpa, own.part);
        return filter(self.arena, node, above.items);
    }

    /// Leaves out the rows of each input that an OR of several inputs is true for with no others.
    fn addToInputs(
        reader: *const Reader,
        part: *const Expr,
        needs: *const BitSet,
        below: []Parts,
    ) Allocator.Error!void {
        if (!common_part.isOr(part)) return;
        var inputs = needs.iterator(.{});
        while (inputs.next()) |input| {
            const chosen: OfInput = .{ .reader = reader, .input = input };
            const about = try common_part.about(reader.arena, part, chosen) orelse continue;
            try below[input].append(reader.arena, about);
        }
    }

    const OfInput = struct {
        reader: *const Reader,
        input: usize,

        pub fn has(self: OfInput, part: *const Expr) Allocator.Error!bool {
            return try self.reader.onlyInput(part) == self.input;
        }
    };

    fn joinInputs(
        self: *Product,
        below: []const Parts,
        waiting: *std.ArrayList(Waiting),
        late: *std.ArrayList(Late),
    ) Allocator.Error!*const PlanNode {
        const inputs = self.inputs.items;
        var joined: BitSet = try .initEmpty(self.arena.allocator(), inputs.len);
        joined.set(0);
        const order = try self.arena.allocator().alloc(usize, inputs.len);
        order[0] = 0;
        var node = try place(self.arena, inputs[0], below[0].items, self.guide);
        for (order[1..]) |*place_in_from| {
            var on: ?*const Expr = null;
            const next = tiedInput(&joined, waiting.items) orelse
                if (lateInput(&joined, waiting.items, late.items)) |input| tied: {
                    on = late.orderedRemove(0).part;
                    break :tied input;
                } else firstLeft(&joined);
            joined.set(next);
            place_in_from.* = next;
            var i: usize = 0;
            while (i < waiting.items.len) {
                if (waiting.items[i].needs.subsetOf(joined)) {
                    on = try both(self.arena, on, waiting.orderedRemove(i).part);
                } else i += 1;
            }
            node = try self.arena.create(PlanNode, .{ .join = .{
                .left = node,
                .right = try place(self.arena, inputs[next], below[next].items, self.guide),
                .join_type = if (on == null) .cross else .inner,
                .on_condition = on,
            } });
        }
        return self.arrange(node, order);
    }

    /// Gives the columns the order of FROM.
    fn arrange(
        self: *Product,
        node: *const PlanNode,
        order: []const usize,
    ) Allocator.Error!*const PlanNode {
        if (std.sort.isSorted(usize, order, {}, std.sort.asc(usize))) return node;
        return self.arena.create(PlanNode, .{ .arrange = .{ .input = node, .order = order } });
    }

    /// The joins in another order than that of `joinInputs`. Null if that one is about as good, or
    /// if nobody can tell.
    fn joinFaster(
        self: *Product,
        reader: *const Reader,
        below: []const Parts,
        waiting: []const Waiting,
    ) Allocator.Error!?*const PlanNode {
        const guide = self.guide orelse return null;
        const count = self.inputs.items.len;
        // Two tables are joined from either side, see `index_join.sideToFind`.
        if (count < 3 or count > join_order.table_count_max) return null;
        const guesser = guide.guesser;
        const scratch = guesser.arena.allocator();
        const parts = try scratch.alloc(join_graph.Part, waiting.len);
        for (parts, waiting) |*part, *own| part.* = .{
            .expr = own.part,
            .inputs = setOf(&own.needs),
            .is_tie = own.tie != null,
        };
        const found = self.choose(guesser, reader, below, parts) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return null; // The statement runs into it again, and says what it is.
        };
        const choice = found orelse return null;
        const order = try self.arena.allocator().dupe(usize, choice.order);
        return try self.joinInOrder(order, below, parts, &choice);
    }

    fn choose(
        self: *const Product,
        guesser: *row_guess.Guesser,
        reader: *const Reader,
        below: []const Parts,
        parts: []const join_graph.Part,
    ) EngineError!?join_graph.Choice {
        const goal = &self.guide.?.goal;
        // The first rows of a join are there long before the others.
        if (goal.is_limited and goal.order_by.len == 0) return null;
        const scratch = guesser.arena.allocator();
        const rows = try scratch.alloc(row_guess.Rows, below.len);
        for (rows, self.inputs.items, below) |*own, input, *conditions| {
            // A statement that changes a table takes the first match for each of its rows.
            if (input.* == .scan and input.scan.command != null) return null;
            own.* = try guesser.rowsOf(input, conditions.items) orelse return null;
        }
        if (goal.is_limited) {
            // They are also there in the order of an index, if its table comes first.
            const item = rewrite.bare(goal.order_by[0].expr);
            if (item.* == .column_ref) {
                if (join_graph.placeOf(reader.columns, item.column_ref)) |found| {
                    const input, const column = found;
                    const name = reader.columns[input][column].column;
                    if (try guesser.foundOf(&rows[input], name) != null) return null;
                }
            }
        }
        const graph: join_graph.Graph = .{
            .arena = scratch,
            .guesser = guesser,
            .columns = reader.columns,
            .rows = rows,
            .parts = parts,
        };
        return graph.choose(try writtenOrder(scratch, below.len, parts));
    }

    /// The order of `joinInputs`.
    fn writtenOrder(
        arena: Allocator,
        count: usize,
        parts: []const join_graph.Part,
    ) Allocator.Error![]const usize {
        const order = try arena.alloc(usize, count);
        order[0] = 0;
        var joined = join_order.bit(0);
        for (order[1..]) |*next| {
            var tied: ?usize = null;
            for (parts) |*part| {
                const rest = part.inputs & ~joined;
                if (!part.is_tie or @popCount(rest) != 1) continue;
                const input = @ctz(rest);
                tied = @min(tied orelse input, input);
            }
            next.* = tied orelse @ctz(~joined);
            joined |= join_order.bit(next.*);
        }
        return order;
    }

    fn joinInOrder(
        self: *Product,
        order: []const usize,
        below: []const Parts,
        parts: []const join_graph.Part,
        choice: *const join_graph.Choice,
    ) Allocator.Error!*const PlanNode {
        const inputs = self.inputs.items;
        var joined = join_order.bit(order[0]);
        var node = try place(self.arena, inputs[order[0]], below[order[0]].items, self.guide);
        for (order[1..]) |next| {
            var on: ?*const Expr = null;
            for (choice.equals) |*equal| {
                const own = equal.memberOf(next) orelse continue;
                // The others are equal to this one already.
                const other = equal.memberIn(joined) orelse continue;
                on = try both(self.arena, on, try self.arena.create(Expr, .{ .binary_op = .{
                    .left = other.expr,
                    .op = .equal,
                    .right = own.expr,
                } }));
            }
            const before = joined;
            joined |= join_order.bit(next);
            for (parts, choice.is_equal) |*part, is_equal| {
                if (is_equal or part.inputs & ~joined != 0) continue;
                const is_new = part.inputs & ~before != 0;
                if (is_new) on = try both(self.arena, on, part.expr);
            }
            node = try self.arena.create(PlanNode, .{ .join = .{
                .left = node,
                .right = try place(self.arena, inputs[next], below[next].items, self.guide),
                .join_type = if (on == null) .cross else .inner,
                .on_condition = on,
            } });
        }
        return self.arrange(node, order);
    }

    fn setOf(inputs: *const BitSet) join_order.Set {
        var set: join_order.Set = 0;
        var own = inputs.iterator(.{});
        while (own.next()) |input| set |= join_order.bit(input);
        return set;
    }

    /// The first input that an equality ties to those that are joined.
    fn tiedInput(joined: *const BitSet, waiting: []const Waiting) ?usize {
        var found: ?usize = null;
        for (waiting) |*part| {
            const input = newInput(joined, part.tie) orelse continue;
            found = @min(found orelse input, input);
        }
        return found;
    }

    /// The input that the first of the late parts ties to those that are joined, if all parts
    /// before it are decided.
    fn lateInput(joined: *const BitSet, waiting: []const Waiting, late: []const Late) ?usize {
        if (late.len == 0) return null;
        for (waiting) |*part| if (part.place_in_where < late[0].place_in_where) return null;
        return newInput(joined, late[0].tie);
    }

    fn newInput(joined: *const BitSet, tie: ?[2]usize) ?usize {
        const inputs = tie orelse return null;
        if (joined.isSet(inputs[0]) == joined.isSet(inputs[1])) return null;
        return if (joined.isSet(inputs[0])) inputs[1] else inputs[0];
    }

    fn firstLeft(joined: *const BitSet) usize {
        return for (0..joined.capacity()) |input| {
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
    /// Whether an expression may fail for some rows, if it is the same each time.
    takes_failing: bool = false,

    fn init(arena: Allocator, inputs: []const *const PlanNode) Allocator.Error!Reader {
        const columns = try arena.alloc([]const ColumnRef, inputs.len);
        for (columns, inputs) |*of_input, input| {
            of_input.* = try planner.planColumns(arena, input);
        }
        return .{ .arena = arena, .columns = columns };
    }

    fn withFailing(self: Reader) Reader {
        return .{ .arena = self.arena, .columns = self.columns, .takes_failing = true };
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
            .extended_literal,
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
                    else => self.takes_failing,
                };
                return isConstant(cast.expr) or is_safe and self.add(inputs, cast.expr);
            },
            .function_call => |call| {
                if (isConstant(expr)) return true;
                const is_taken = safe_functions.has(call.name) or
                    self.takes_failing and failing_functions.has(call.name);
                return is_taken and self.addAll(inputs, call.args);
            },
            .unary_op => |unary| return switch (unary.op) {
                .not => self.add(inputs, unary.operand),
                .negate, .bitwise_not => isConstant(unary.operand) or
                    self.takes_failing and self.add(inputs, unary.operand),
            },
            .binary_op => |binary| {
                const is_safe = isComparison(binary.op) or
                    binary.op == .@"and" or binary.op == .@"or" or self.takes_failing;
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

/// Functions that have the same result each time for the same arguments, if they have one.
const failing_functions = std.StaticStringMap(void).initComptime(.{
    .{"abs"},        .{"date"},   .{"date_trunc"}, .{"date_part"}, .{"left"}, .{"right"},
    .{"split_part"}, .{"substr"}, .{"substring"},  .{"replace"},   .{"mod"},  .{"div"},
    .{"floor"},      .{"ceil"},   .{"round"},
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
        .extended_literal,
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

/// The expressions that all have to be true for `condition` to be true, in their order. What all
/// sides of an OR have is such a part. `arena` keeps the rest of the OR then.
pub fn splitParts(arena: Allocator, condition: *const Expr, parts: *Parts) Allocator.Error!void {
    // A list of thousands of parts is a tree that is as deep on its left side.
    var last: Parts = .empty;
    var next = rewrite.bare(condition);
    while (next.* == .binary_op and next.binary_op.op == .@"and") {
        try last.append(arena, next.binary_op.right);
        next = rewrite.bare(next.binary_op.left);
    }
    try addPart(arena, next, parts);
    while (last.pop()) |right| {
        const expr = rewrite.bare(right);
        if (expr.* == .binary_op and expr.binary_op.op == .@"and") {
            try splitParts(arena, expr, parts);
        } else try addPart(arena, expr, parts);
    }
}

fn addPart(arena: Allocator, part: *const Expr, parts: *Parts) Allocator.Error!void {
    if (common_part.isOr(part)) {
        if (try common_part.takeOut(arena, part)) |same| return splitParts(arena, same, parts);
    }
    try parts.append(arena, part);
}

/// The same condition with what all sides of an OR have outside of it, where it can find rows.
pub fn simplify(arena: *ast.AstArena, condition: *const Expr) Allocator.Error!*const Expr {
    var parts: Parts = .empty;
    try splitParts(arena.allocator(), condition, &parts);
    var whole: ?*const Expr = null;
    for (parts.items) |part| whole = try both(arena, whole, part);
    return whole.?;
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
        .paren => |inner| try writeExpr(writer, inner),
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
                .less_than => " < ",
                .add => " + ",
                .subtract => " - ",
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

test "an equality that can fail ties two inputs if nothing before it is left" {
    try expectJoins(
        "users u, orders o WHERE u.age = 3 AND o.user_id = u.id + 1 AND o.amount < u.age",
        "(u[u.age = 3] + o on o.user_id = u.id + 1 and o.amount < u.age)",
    );
    try expectJoins(
        "users u, orders o, items i WHERE o.user_id = u.id + 1 AND i.code = o.number / 2",
        "((u + o on o.user_id = u.id + 1) + i on i.code = o.number / 2)",
    );
    // The join has an equality already, or a part before it can leave out a row that fails.
    try expectJoins(
        "users u, orders o WHERE u.id = o.user_id AND o.number = 10 / u.age",
        "(u + o on u.id = o.user_id)[o.number = 10 / u.age]",
    );
    try expectJoins(
        "users u, orders o WHERE u.age < o.amount AND o.number = 10 / u.age",
        "(u + o on u.age < o.amount)[o.number = 10 / u.age]",
    );
    try expectJoins(
        "users u, orders o WHERE 1 / u.age > 0 AND o.user_id = u.id + 1",
        "(u * o)[1 / u.age > 0 and o.user_id = u.id + 1]",
    );
    try expectJoins(
        "users u, orders o WHERE o.user_id = u.id + u.age - o.number AND o.user_id = random()",
        "(u * o)[o.user_id = u.id + u.age - o.number and o.user_id = random()]",
    );
}

test "what all sides of an OR have ties the inputs" {
    try expectJoins(
        "users u, orders o WHERE (u.id = o.user_id AND u.age = 1 AND o.amount > 5) " ++
            "OR (u.id = o.user_id AND u.age = 2) OR (u.age = 3 AND (u.id = o.user_id))",
        "(u[u.age = 1 or u.age = 2 or u.age = 3] + o " ++
            "on u.id = o.user_id and u.age = 1 and o.amount > 5 or u.age = 2 or u.age = 3)",
    );
    // A side that has nothing else.
    try expectJoins(
        "users u, orders o WHERE (u.id = o.user_id AND u.age = 1) OR u.id = o.user_id",
        "(u + o on u.id = o.user_id)",
    );
    // The condition of ON, and one inside of another one.
    try expectJoins(
        "users u JOIN orders o ON (u.id = o.user_id AND u.age = 1) " ++
            "OR (u.id = o.user_id AND (o.number = 2 AND u.age = 2 OR o.number = 2 AND u.age = 3))",
        "(u[u.age = 1 or u.age = 2 or u.age = 3] + o " ++
            "on u.id = o.user_id and u.age = 1 or o.number = 2 and u.age = 2 or u.age = 3)",
    );
    // An outer join keeps its rows.
    try expectJoins(
        "users u LEFT JOIN orders o ON (u.id = o.user_id AND u.age = 1) " ++
            "OR (u.id = o.user_id AND o.amount > 5)",
        "(u left o on u.id = o.user_id and u.age = 1 or o.amount > 5)",
    );
    // One that can fail stays where it is.
    try expectJoins(
        "users u WHERE (u.age > 0 AND 1 / u.age > 0) OR (u.id = 3 AND 1 / u.age > 0)",
        "u[u.age > 0 and 1 / u.age > 0 or u.id = 3 and 1 / u.age > 0]",
    );
}

test "an OR of several inputs tells which rows of each can be needed" {
    try expectJoins(
        "users u, orders o WHERE u.id = o.user_id " ++
            "AND ((u.age = 1 AND o.amount > 5) OR (u.age = 2 AND o.amount < 3))",
        "(u[u.age = 1 or u.age = 2] + o[o.amount > 5 or o.amount < 3] " ++
            "on u.id = o.user_id and u.age = 1 and o.amount > 5 or u.age = 2 and o.amount < 3)",
    );
    // The second side takes all rows of orders.
    try expectJoins(
        "users u, orders o WHERE (u.age = 1 AND o.amount > 5) OR (u.age = 2 AND u.id > 7)",
        "(u[u.age = 1 or u.age = 2 and u.id > 7] + o " ++
            "on u.age = 1 and o.amount > 5 or u.age = 2 and u.id > 7)",
    );
    try expectJoins(
        "users u, orders o WHERE (u.age = 1 AND 1 / o.amount > 5) " ++
            "OR (u.age = 2 AND u.id = o.number)",
        "(u[u.age = 1 or u.age = 2] * o)" ++
            "[u.age = 1 and 1 / o.amount > 5 or u.age = 2 and u.id = o.number]",
    );
}

test "a query that reads the row before it stays behind it" {
    try expectJoins(
        "users u, LATERAL (SELECT u.age + 1 AS next) l, orders o " ++
            "WHERE u.id = 1 AND l.next = 3 AND o.amount = l.next",
        "((u[u.id = 1] cross l)[l.next = 3] + o on o.amount = l.next)",
    );
}

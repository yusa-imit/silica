//! Plans one SELECT: what the names and numbers in its clauses mean, what is computed before what,
//! and which columns can still be read after GROUP BY.
//!
//! An aggregate, a window function, a group key and a sort key are each computed in one place of
//! the plan. The value travels with the row in a slot: a column with a name that no statement can
//! have. The clauses that come later read the slot.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const ast = @import("ast.zig");
const Expr = ast.Expr;
const planner_mod = @import("planner.zig");
const Planner = planner_mod.Planner;
const PlanError = planner_mod.PlanError;
const PlanNode = planner_mod.PlanNode;
const ColumnRef = planner_mod.ColumnRef;
const rewrite = @import("rewrite.zig");
const set_function = @import("set_function.zig");
const using = @import("using.zig");
const window_name = @import("window_name.zig");

/// The first byte of the names of slots. `SELECT *` leaves these columns out.
pub const slot_mark = 0;
const place_mark = "\x00#";
/// The column with the key of a row that UPDATE or DELETE changes.
pub const row_key = "\x00row";

/// 2 to the power of this many grouping sets are the most that CUBE can have, as in PostgreSQL.
const cube_keys_max = 12;

/// Whether a column of a row is a slot, and not a column of a table.
pub fn isSlot(column: []const u8) bool {
    return column.len > 0 and column[0] == slot_mark;
}

/// The name of the column at a place of the row, where the name of the column is not enough.
pub fn placeName(arena: Allocator, place: usize) Allocator.Error!ast.Name {
    return .{ .name = try std.fmt.allocPrint(arena, place_mark ++ "{d}", .{place}) };
}

/// The place that a name from `placeName` stands for.
pub fn placeOfName(name: ast.Name) ?usize {
    if (!std.mem.startsWith(u8, name.name, place_mark)) return null;
    // SAFETY: `placeName` alone writes names with this mark, and it writes a number behind it.
    return std.fmt.parseInt(usize, name.name[place_mark.len..], 10) catch unreachable;
}

/// A column of the result.
const Output = struct {
    expr: *const Expr,
    alias: ?[]const u8,

    fn name(self: Output) []const u8 {
        return self.alias orelse ast.outputName(self.expr);
    }
};

/// Something that GROUP BY groups by.
const Key = struct {
    expr: *const Expr,
    /// What computes it, which reads the slots of functions that give sets.
    value: *const Expr,
    /// The column that has the value in the row of a group. Null for a column of a table, which
    /// keeps its name.
    slot: ?*const Expr,
};

const AggregateCall = struct {
    source: *const Expr,
    slot: *const Expr,
    call: PlanNode.AggregateExpr,
};

const WindowCall = struct {
    source: *const Expr,
    slot: *const Expr,
};

/// A call of a function that gives a set of rows, see `set_function.zig`.
const SetCall = struct {
    source: *const Expr,
    slot: *const Expr,
    /// More than the depth of the calls in its arguments, which come first.
    depth: usize,
};

const SetCalls = std.ArrayListUnmanaged(SetCall);

const SortKey = struct {
    /// What the statement says, to compare it with the other clauses.
    source: *const Expr,
    item: ast.OrderByItem,
    /// The column that keeps the value for a later clause.
    slot: ?*const Expr = null,
};

/// What comes after the groups, in terms of the rows that it reads.
const Clauses = struct {
    outputs: []const *const Expr,
    having: ?*const Expr,
    sort_keys: []const SortKey,
    distinct_on: []const *const Expr,
};

/// Plan a query, without its WITH queries. `recursive` is the WITH query that the query is, if it
/// can read its own rows.
pub fn planQuery(
    planner: *Planner,
    stmt: *const ast.SelectStmt,
    recursive: ?*const ast.CteDefinition,
) PlanError!*const PlanNode {
    if (stmt.set_operation == null) return SelectPlan.plan(planner, stmt, true);
    if (stmt.distinct and stmt.distinct_on.len > 0) {
        const text = "DISTINCT ON in a set operation is not supported";
        return planner.refuse("0A000", rewrite.nameIn(stmt.distinct_on[0]), text, .{});
    }

    const arena = planner.arena.allocator();
    var sides = std.ArrayListUnmanaged(*const PlanNode).empty;
    var operations = std.ArrayListUnmanaged(ast.SetOpType).empty;
    try sides.append(arena, try SelectPlan.plan(planner, stmt, false));
    if (recursive) |cte| {
        var inner = cte.*;
        inner.cycle = null; // Its columns are there once the recursion is over.
        try planner.addCte(&inner, sides.items[0]);
    }
    var next = stmt.set_operation;
    while (next) |operation| : (next = operation.right.set_operation) {
        try operations.append(arena, operation.op);
        try sides.append(arena, try SelectPlan.plan(planner, operation.right, false));
    }

    // INTERSECT comes before the others, which go from left to right.
    const types = stmt.set_operation.?.types;
    try combineSides(planner, &sides, &operations, types, true);
    try combineSides(planner, &sides, &operations, types, false);
    assert(sides.items.len == 1);
    return orderSetOperation(planner, stmt, sides.items[0]);
}

fn combineSides(
    planner: *Planner,
    sides: *std.ArrayListUnmanaged(*const PlanNode),
    operations: *std.ArrayListUnmanaged(ast.SetOpType),
    types: []const ?ast.TypeName,
    only_intersect: bool,
) PlanError!void {
    assert(sides.items.len == operations.items.len + 1);
    var i: usize = 0;
    while (i < operations.items.len) {
        if (only_intersect and !operations.items[i].isIntersect()) {
            i += 1;
            continue;
        }
        sides.items[i] = try planner.createNode(.{ .set_op = .{
            .op = operations.orderedRemove(i),
            .left = sides.items[i],
            .right = sides.orderedRemove(i + 1),
            .types = types,
        } });
    }
}

/// ORDER BY and LIMIT of a set operation. Its rows have nothing but the columns of the result.
fn orderSetOperation(
    planner: *Planner,
    stmt: *const ast.SelectStmt,
    rows: *const PlanNode,
) PlanError!*const PlanNode {
    const arena = planner.arena.allocator();
    if (stmt.with_ties and stmt.order_by.len == 0) return refuseTies(planner);
    const columns = try planner_mod.planColumns(arena, rows);
    const items = try arena.dupe(ast.OrderByItem, stmt.order_by);
    for (items) |*item| {
        const place = try placeInResult(planner, columns, rewrite.bare(item.expr));
        item.expr = try planner.arena.create(Expr, .{ .column_ref = try placeName(arena, place) });
    }

    var node = rows;
    if (items.len > 0) {
        node = try planner.createNode(.{ .sort = .{ .input = node, .order_by = items } });
    }
    if (stmt.limit == null and stmt.offset == null) return node;
    return planner.createNode(.{ .limit = .{
        .input = node,
        .limit_expr = stmt.limit,
        .offset_expr = stmt.offset,
        .with_ties = stmt.with_ties,
        .order_by = if (stmt.with_ties) items else &.{},
    } });
}

fn refuseTies(planner: *Planner) PlanError {
    return planner.refuse("42601", null, "WITH TIES needs an ORDER BY", .{});
}

fn placeInResult(
    planner: *Planner,
    columns: []const ColumnRef,
    expr: *const Expr,
) PlanError!usize {
    if (expr.* == .integer_literal) {
        return placeOfNumber(planner, .order_by, expr.integer_literal, columns.len);
    }
    if (expr.* != .column_ref or expr.column_ref.prefix != null) {
        const text = "ORDER BY of a set operation needs a column of the result";
        return planner.refuse("0A000", rewrite.nameIn(expr), text, .{});
    }
    const name = expr.column_ref.name;
    var found: ?usize = null;
    for (columns, 0..) |column, i| {
        if (!std.ascii.eqlIgnoreCase(column.column, name)) continue;
        if (found != null) return refuseAmbiguous(planner, name);
        found = i;
    }
    return found orelse
        planner.refuse("42703", name, "column \"{s}\" does not exist", .{name});
}

fn refuseAmbiguous(planner: *Planner, name: []const u8) PlanError {
    const text = "more than one column of the result has the name \"{s}\"";
    return planner.refuse("42702", name, text, .{name});
}

/// A clause whose items can stand for a column of the result.
const Clause = enum {
    group_by,
    order_by,

    fn text(self: Clause) []const u8 {
        return if (self == .group_by) "GROUP BY" else "ORDER BY";
    }
};

/// The column that a number in ORDER BY or GROUP BY stands for.
fn placeOfNumber(
    planner: *Planner,
    clause: Clause,
    number: i64,
    columns_len: usize,
) PlanError!usize {
    if (number >= 1 and number <= columns_len) return @intCast(number - 1);
    const text = "{s} position {d} is not in the SELECT list, which ends at {d}";
    return planner.refuse("42P10", null, text, .{ clause.text(), number, columns_len });
}

/// The tables of FROM, or of a part of it.
pub fn planJoins(planner: *Planner, tables: ast.JoinedTables) PlanError!*const PlanNode {
    var node = try planner.planTableRef(tables.first);
    for (tables.joins) |join| node = try planJoin(planner, node, join, 0);
    return node;
}

/// The table that a statement changes, for a query. It is no WITH query.
pub fn targetRef(table: []const u8, alias: ?[]const u8) ast.TableRef {
    return .{ .table_name = .{ .name = table, .is_in_schema = true, .alias = alias } };
}

/// The rows of a table that a statement changes, together with those of the tables beside it.
pub fn planBeside(
    planner: *Planner,
    target: planner_mod.LogicalPlan.Target,
    command: ast.PolicyCommand,
    beside: ast.JoinedTables,
) PlanError!*const PlanNode {
    const first = try planTargetScan(planner, target, command);
    return planJoin(planner, first, .{
        .join_type = .cross,
        .table = if (beside.joins.len == 0)
            beside.first
        else
            try planner.arena.create(ast.TableRef, .{ .joined = beside }),
    }, 0);
}

/// The rows of the target of a MERGE with their partners in the source, and those of the source
/// without one if a clause is for them.
pub fn planMerged(planner: *Planner, stmt: *const ast.MergeStmt) PlanError!*const PlanNode {
    const target: planner_mod.LogicalPlan.Target =
        .{ .table = stmt.target, .alias = stmt.target_alias, .is_joined = true };
    const keeps_source = for (stmt.when_clauses) |*clause| {
        if (clause.condition == .not_matched) break true;
    } else false;
    return planJoin(planner, try planTargetScan(planner, target, .select), .{
        .join_type = if (keeps_source) .right else .inner,
        .table = stmt.source,
        .on_condition = stmt.on,
    }, 0);
}

/// The columns of the target with the hidden ones, if the statement names them, and the key.
fn planTargetScan(
    planner: *Planner,
    target: planner_mod.LogicalPlan.Target,
    command: ast.PolicyCommand,
) PlanError!*const PlanNode {
    const table = targetRef(target.table, target.alias);
    var scan = (try planner.planTableRef(&table)).scan;
    const key = [_]ColumnRef{.{
        .table = target.table,
        .column = row_key,
        .col_type = .blob,
        .is_hidden = true,
    }};
    const gpa = planner.arena.allocator();
    scan.columns = try std.mem.concat(gpa, ColumnRef, &.{ scan.columns, &key });
    scan.command = command;
    return planner.createNode(.{ .scan = scan });
}

/// `items` with columns in the place of each `*`. `rows` is what the statement reads.
pub fn expandStars(
    planner: *Planner,
    rows: *const PlanNode,
    items: []const ast.ResultColumn,
) PlanError![]const ast.ResultColumn {
    const arena = planner.arena.allocator();
    const self: SelectPlan = .{
        .planner = planner,
        .arena = arena,
        .stmt = &.{ .columns = items },
        .is_whole = true,
        .input = try planner_mod.planColumns(arena, rows),
        .stars = try using.starPlaces(arena, rows),
        .origins = try using.originPlaces(arena, rows),
    };
    const outputs = try self.expandOutputs();
    const result = try arena.alloc(ast.ResultColumn, outputs.len);
    for (result, outputs) |*to, output| {
        to.* = .{ .expr = .{ .value = output.expr, .alias = output.alias } };
    }
    return result;
}

/// `start` is the place in the rows of `left` where the left side of the JOIN begins. The tables
/// before that stand before a comma.
fn planJoin(
    planner: *Planner,
    left: *const PlanNode,
    join: ast.JoinClause,
    start: usize,
) PlanError!*const PlanNode {
    if (join.on_condition) |condition| try refuseCalls(planner, condition, "ON");
    const is_product = join.join_type == .cross and join.on_condition == null;
    if (is_product and join.table.* == .joined and !keepsRight(join.table.joined.joins)) {
        // `a, b JOIN c` has the rows of `a, b` joined to `c`. That way, each table has all tables
        // before it on its left, where a LATERAL one reads them.
        const inner = join.table.joined;
        const width = (try planner_mod.planColumns(planner.arena.allocator(), left)).len;
        const first: ast.JoinClause = .{ .join_type = .cross, .table = inner.first };
        var node = try planJoin(planner, left, first, start);
        for (inner.joins) |next| node = try planJoin(planner, node, next, width);
        return node;
    }
    const plan: PlanNode.Join = .{
        .left = left,
        .right = try planner.planTableRef(join.table),
        .join_type = join.join_type,
        .on_condition = join.on_condition,
        // A row of the right side without a partner has no row to read.
        .is_lateral = isLateral(join.table) and !keepsRight(&.{join}),
    };
    if (join.using) |shared| return using.planJoin(planner, plan, shared, start);
    return planner.createNode(.{ .join = plan });
}

/// Whether a table can read the tables before it. A function does that without the word LATERAL.
fn isLateral(table: *const ast.TableRef) bool {
    return switch (table.*) {
        .subquery => |query| query.is_lateral,
        .values_table => |values| values.is_lateral,
        .table_function => |call| rewrite.any(HasColumn{}, []const *const ast.Expr, call.args),
        else => false,
    };
}

const HasColumn = struct {
    pub const enters_queries = true;

    pub fn holds(_: HasColumn, expr: *const ast.Expr) ?bool {
        return if (expr.* == .column_ref) true else null;
    }
};

/// As `HasColumn`, but not those that belong to a query in the expression.
const HasOwnColumn = struct {
    pub const enters_queries = false;

    pub fn holds(_: HasOwnColumn, expr: *const ast.Expr) ?bool {
        return if (expr.* == .column_ref) true else null;
    }
};

/// Whether a join gives rows of its right side that have no partner on the left.
fn keepsRight(joins: []const ast.JoinClause) bool {
    for (joins) |join| if (join.join_type == .right or join.join_type == .full) return true;
    return false;
}

const SelectPlan = struct {
    planner: *Planner,
    arena: Allocator,
    stmt: *const ast.SelectStmt,
    /// Whether ORDER BY and LIMIT belong to this SELECT, and not to a set operation.
    is_whole: bool,
    /// The columns of the rows that WHERE lets through.
    input: []const ColumnRef,
    /// The places of those that `*` gives, in its order.
    stars: []const usize,
    /// For each of `input` the place of the one that it is a copy of. Most are their own.
    origins: []const usize,
    /// The SELECT list with columns in the place of `*`.
    outputs: []const Output = &.{},
    is_grouped: bool = false,
    keys: std.ArrayListUnmanaged(Key) = .empty,
    grouping_sets: ?[]const []const usize = null,
    aggregates: std.ArrayListUnmanaged(AggregateCall) = .empty,
    windows: std.ArrayListUnmanaged(WindowCall) = .empty,
    /// The sets that make the rows for GROUP BY.
    key_sets: SetCalls = .empty,
    /// The ones that make rows of the result.
    sets: SetCalls = .empty,
    /// Whether ORDER BY or DISTINCT ON read the sets. Otherwise only their rows are unfolded.
    has_early_sets: bool = false,

    fn plan(
        planner: *Planner,
        stmt: *const ast.SelectStmt,
        is_whole: bool,
    ) PlanError!*const PlanNode {
        const arena = planner.arena.allocator();
        const from = try planFrom(planner, stmt);
        var self: SelectPlan = .{
            .planner = planner,
            .arena = arena,
            .stmt = stmt,
            .is_whole = is_whole,
            .input = try planner_mod.planColumns(arena, from),
            .stars = try using.starPlaces(arena, from),
            .origins = try using.originPlaces(arena, from),
        };
        if (is_whole and stmt.with_ties and stmt.order_by.len == 0) return refuseTies(planner);
        if (stmt.where) |condition| try refuseCalls(planner, condition, "WHERE");

        self.outputs = try self.expandOutputs();
        self.is_grouped = self.hasGroups();
        try self.resolveKeys();
        const clauses = try self.resolveClauses();
        return self.build(from, clauses);
    }

    /// FROM, JOIN and WHERE.
    fn planFrom(planner: *Planner, stmt: *const ast.SelectStmt) PlanError!*const PlanNode {
        const node = if (stmt.from) |from|
            try planJoins(planner, .{ .first = from, .joins = stmt.joins })
        else
            try planner.createNode(.{ .empty = .{ .description = "dual" } });
        const condition = stmt.where orelse return node;
        return planner.createNode(.{ .filter = .{ .input = node, .predicate = condition } });
    }

    // ── Names ───────────────────────

    /// The columns that an item of the SELECT list takes from FROM. Null for an expression.
    fn starTable(item: ast.ResultColumn) ?ast.Name {
        return switch (item) {
            .all_columns => .{ .name = "*" },
            .table_all_columns => |table| .{ .name = "*", .prefix = table },
            .expr => null,
        };
    }

    fn starTakes(star: ast.Name, column: ColumnRef) bool {
        if (column.is_hidden or isSlot(column.column)) return false;
        return std.mem.eql(u8, star.prefix orelse return true, column.table);
    }

    fn expandOutputs(self: *const SelectPlan) PlanError![]const Output {
        var outputs = std.ArrayListUnmanaged(Output).empty;
        for (self.stmt.columns) |item| {
            const star = starTable(item) orelse {
                try outputs.append(self.arena, .{
                    .expr = item.expr.value,
                    .alias = item.expr.alias,
                });
                continue;
            };
            for (try self.placesOfStar(star)) |place| try outputs.append(self.arena, .{
                .expr = try self.columnAt(place),
                .alias = self.input[place].column,
            });
        }
        return outputs.items;
    }

    fn placesOfStar(self: *const SelectPlan, star: ast.Name) PlanError![]const usize {
        var places: std.ArrayList(usize) = .empty;
        if (star.prefix == null) {
            for (self.stars) |place| {
                if (starTakes(star, self.input[place])) try places.append(self.arena, place);
            }
        } else for (self.input, 0..) |column, place| {
            if (starTakes(star, column)) try places.append(self.arena, place);
        }
        return places.items;
    }

    fn columnAt(self: *const SelectPlan, place: usize) PlanError!*const Expr {
        const column = self.input[place];
        const table: ?[]const u8 = if (column.table.len > 0) column.table else null;
        const by_name: ast.Name = .{ .name = column.column, .prefix = table };
        for (self.input, 0..) |other, i| {
            if (i == place or !isNamed(other, by_name)) continue;
            // A query in FROM can give two columns the same name.
            return self.newExpr(.{ .column_ref = try placeName(self.arena, place) });
        }
        return self.newExpr(.{ .column_ref = by_name });
    }

    fn isNamed(column: ColumnRef, name: ast.Name) bool {
        if (!std.ascii.eqlIgnoreCase(column.column, name.name)) return false;
        return std.mem.eql(u8, name.prefix orelse return true, column.table);
    }

    /// The place of a column in the rows of FROM. Null if it belongs to a query around this one.
    fn placeOf(self: *const SelectPlan, name: ast.Name) ?usize {
        if (placeOfName(name)) |place| return place;
        for (self.input, 0..) |column, i| if (isNamed(column, name)) return i;
        return null;
    }

    /// The same place for the columns that JOIN ... USING makes one.
    fn originOf(self: *const SelectPlan, name: ast.Name) ?usize {
        return self.origins[self.placeOf(name) orelse return null];
    }

    /// Whether two expressions mean the same: `x` and `(a.x)` do.
    pub fn same(self: *const SelectPlan, a: *const Expr, b: *const Expr) bool {
        const x = rewrite.bare(a);
        const y = rewrite.bare(b);
        if (x == y) return true;
        if (x.* == .column_ref and y.* == .column_ref) {
            const place = self.originOf(x.column_ref);
            const other = self.originOf(y.column_ref);
            if (place != null or other != null) return std.meta.eql(place, other);
        }
        return rewrite.equal(self, Expr, x.*, y.*);
    }

    /// What an item of ORDER BY, GROUP BY or DISTINCT ON stands for. A number is a column of the
    /// result. A name is a column of the result too, but for GROUP BY one of FROM comes first.
    fn resolveItem(
        self: *const SelectPlan,
        item: *const Expr,
        clause: Clause,
    ) PlanError!*const Expr {
        const expr = rewrite.bare(item);
        switch (expr.*) {
            .integer_literal => |number| {
                const count = self.outputs.len;
                return self.outputs[try placeOfNumber(self.planner, clause, number, count)].expr;
            },
            .float_literal,
            .numeric_literal,
            .string_literal,
            .blob_literal,
            .boolean_literal,
            .null_literal,
            => return self.refuseConstant(clause),
            .unary_op => |operation| {
                // -1 is a number and no place.
                const operand = rewrite.bare(operation.operand).*;
                if (operation.op == .negate and operand == .integer_literal) {
                    return self.refuseConstant(clause);
                }
                return expr;
            },
            .column_ref => |name| {
                if (name.prefix != null) return expr;
                if (clause == .group_by and self.placeOf(name) != null) return expr;
                return try self.findOutput(name.name) orelse expr;
            },
            else => return expr,
        }
    }

    fn refuseConstant(self: *const SelectPlan, clause: Clause) PlanError {
        const text = "a constant in {s} has to be the number of a column";
        return self.planner.refuse("42601", null, text, .{clause.text()});
    }

    fn findOutput(self: *const SelectPlan, name: []const u8) PlanError!?*const Expr {
        var found: ?*const Expr = null;
        for (self.outputs) |output| {
            if (!std.ascii.eqlIgnoreCase(output.name(), name)) continue;
            if (found) |expr| if (!self.same(expr, output.expr)) {
                return refuseAmbiguous(self.planner, name);
            };
            found = output.expr;
        }
        return found;
    }

    // ── Groups ───────────────────────

    fn hasGroups(self: *const SelectPlan) bool {
        const stmt = self.stmt;
        if (stmt.group_by.len > 0 or stmt.group_by_spec != null) return true;
        if (stmt.having != null) return true;
        for (self.outputs) |output| if (contains(.aggregate, output.expr)) return true;
        for (stmt.distinct_on) |expr| if (contains(.aggregate, expr)) return true;
        if (!self.is_whole) return false;
        for (stmt.order_by) |item| if (contains(.aggregate, item.expr)) return true;
        return false;
    }

    fn resolveKeys(self: *SelectPlan) PlanError!void {
        const spec = self.stmt.group_by_spec orelse {
            for (self.stmt.group_by) |item| _ = try self.addKey(item);
            return;
        };
        var sets = std.ArrayListUnmanaged([]const usize).empty;
        switch (spec.*) {
            .regular => |items| try sets.append(self.arena, try self.addKeys(items)),
            .rollup => |items| {
                const keys = try self.addKeys(items);
                for (0..keys.len + 1) |left_out| {
                    try sets.append(self.arena, keys[0 .. keys.len - left_out]);
                }
            },
            .cube => |items| {
                const keys = try self.addKeys(items);
                if (keys.len > cube_keys_max) {
                    const text = "CUBE has room for {d} columns, not {d}";
                    return self.planner.refuse("54011", null, text, .{ cube_keys_max, keys.len });
                }
                var mask = @as(u32, 1) << @intCast(keys.len);
                while (mask > 0) {
                    mask -= 1;
                    var set = std.ArrayListUnmanaged(usize).empty;
                    for (keys, 0..) |key, i| {
                        if (mask >> @intCast(i) & 1 == 1) try set.append(self.arena, key);
                    }
                    try sets.append(self.arena, set.items);
                }
            },
            .grouping_sets => |list| for (list) |items| {
                try sets.append(self.arena, try self.addKeys(items));
            },
        }
        self.grouping_sets = sets.items;
    }

    fn addKeys(self: *SelectPlan, items: []const *const Expr) PlanError![]const usize {
        const places = try self.arena.alloc(usize, items.len);
        for (places, items) |*place, item| place.* = try self.addKey(item);
        return places;
    }

    fn addKey(self: *SelectPlan, item: *const Expr) PlanError!usize {
        const expr = try self.resolveItem(item, .group_by);
        try refuseCalls(self.planner, expr, "GROUP BY");
        return self.findKey(expr) orelse
            self.appendKey(expr, try self.takeSets(&self.key_sets, expr));
    }

    fn appendKey(self: *SelectPlan, expr: *const Expr, value: *const Expr) PlanError!usize {
        const place = self.keys.items.len;
        const is_column = expr.* == .column_ref and placeOfName(expr.column_ref) == null and
            self.placeOf(expr.column_ref) != null;
        try self.keys.append(self.arena, .{
            .expr = expr,
            .value = value,
            .slot = if (is_column) null else try self.newSlot("key", place),
        });
        return place;
    }

    fn findKey(self: *const SelectPlan, expr: *const Expr) ?usize {
        for (self.keys.items, 0..) |key, i| if (self.same(key.expr, expr)) return i;
        return null;
    }

    /// A column that is no key can be read if the primary key of its table is one: all rows of a
    /// group have the same value then.
    fn dependsOnKey(self: *const SelectPlan, place: usize) bool {
        if (self.grouping_sets != null) return false;
        const table = self.input[self.origins[place]].table;
        for (self.keys.items) |key| {
            if (key.expr.* != .column_ref) continue;
            const column = self.input[self.originOf(key.expr.column_ref) orelse continue];
            if (column.is_key and std.mem.eql(u8, column.table, table)) return true;
        }
        return false;
    }

    // ── Aggregates ─────────────────────

    fn addAggregate(self: *SelectPlan, source: *const Expr) PlanError!*const Expr {
        assert(self.is_grouped);
        for (self.aggregates.items) |aggregate| {
            if (self.same(aggregate.source, source)) return aggregate.slot;
        }
        const slot = try self.newSlot("agg", self.aggregates.items.len);
        const call = switch (source.*) {
            .function_call => |call| try self.aggregateCall(call, slot.column_ref.name),
            .ordered_set_agg => |call| try self.orderedSetCall(call, slot.column_ref.name),
            else => unreachable, // The caller has only these two.
        };
        const place = "the arguments of an aggregate function";
        for (call.args) |arg| try refuseCalls(self.planner, arg, place);
        for (call.order_by) |item| try refuseCalls(self.planner, item.expr, place);
        if (call.filter) |condition| try refuseCalls(self.planner, condition, "FILTER");
        if (!self.readsInput(source)) {
            const text = "an aggregate function over the rows of an outer query is not supported";
            return self.planner.refuse("0A000", rewrite.nameIn(source), text, .{});
        }
        try self.aggregates.append(
            self.arena,
            .{ .source = source, .slot = slot, .call = call },
        );
        return slot;
    }

    fn aggregateCall(
        self: *SelectPlan,
        call: @FieldType(Expr, "function_call"),
        name: []const u8,
    ) PlanError!PlanNode.AggregateExpr {
        const func = planner_mod.aggFuncFromName(call.name).?;
        if (func == .grouping) return self.groupingCall(call, name);
        if (call.args.len == 1 and isStar(call.args[0])) {
            // count(t.*) leaves out the rows that a LEFT JOIN has filled with NULL.
            const is_plain = !call.distinct and call.order_by.len == 0;
            if (func != .count or call.args[0].column_ref.prefix != null or !is_plain) {
                return self.refuseStar(call.name);
            }
            return .{ .func = .count_star, .alias = name, .filter = call.filter_clause };
        }
        try self.checkWidth(call.name, call.args.len, func.argsLen());
        for (call.args) |arg| if (isStar(arg)) return self.refuseStar(call.name);
        if (call.distinct) for (call.order_by) |item| {
            for (call.args) |arg| {
                if (self.same(arg, item.expr)) break;
            } else {
                const text = "ORDER BY of {s} with DISTINCT can only have its argument";
                const part = rewrite.nameIn(item.expr);
                return self.planner.refuse("42P10", part, text, .{call.name});
            }
        };
        return .{
            .func = func,
            .args = call.args,
            .distinct = call.distinct,
            .order_by = call.order_by,
            .filter = call.filter_clause,
            .alias = name,
        };
    }

    fn refuseStar(self: *const SelectPlan, name: []const u8) PlanError {
        const text = "{s} cannot have *, only count(*) can";
        return self.planner.refuse("42883", name, text, .{name});
    }

    /// Null for `wanted` stands for a function that needs another way to be called.
    fn checkWidth(
        self: *const SelectPlan,
        name: []const u8,
        count: usize,
        wanted: ?usize,
    ) PlanError!void {
        const width = wanted orelse {
            const text = "{s} needs WITHIN GROUP (ORDER BY ...)";
            return self.planner.refuse("42883", name, text, .{name});
        };
        if (count == width) return;
        const text = "function {s} does not take {d} arguments";
        return self.planner.refuse("42883", name, text, .{ name, count });
    }

    fn groupingCall(
        self: *SelectPlan,
        call: @FieldType(Expr, "function_call"),
        name: []const u8,
    ) PlanError!PlanNode.AggregateExpr {
        // The bits of the answer have to fit.
        if (call.args.len == 0 or call.args.len > 31) {
            const text = "GROUPING takes 1 to 31 arguments, not {d}";
            return self.planner.refuse("54023", call.name, text, .{call.args.len});
        }
        if (call.distinct or call.filter_clause != null) {
            const text = "GROUPING has no DISTINCT and no FILTER";
            return self.planner.refuse("42601", call.name, text, .{});
        }
        const keys = try self.arena.alloc(usize, call.args.len);
        for (keys, call.args) |*key, arg| key.* = self.findKey(arg) orelse {
            const text = "an argument of GROUPING has to be one of GROUP BY";
            return self.planner.refuse("42803", rewrite.nameIn(arg) orelse call.name, text, .{});
        };
        return .{ .func = .grouping, .keys = keys, .alias = name };
    }

    fn orderedSetCall(
        self: *const SelectPlan,
        call: @FieldType(Expr, "ordered_set_agg"),
        name: []const u8,
    ) PlanError!PlanNode.AggregateExpr {
        const func = planner_mod.aggFuncFromName(call.name);
        const width: usize = switch (func orelse .count) {
            .mode => 0,
            .percentile_cont, .percentile_disc => 1,
            else => {
                const text = "{s} is no function for WITHIN GROUP";
                return self.planner.refuse("42809", call.name, text, .{call.name});
            },
        };
        try self.checkWidth(call.name, call.args.len, width);
        if (call.order_by.len != 1) {
            const text = "WITHIN GROUP takes 1 expression, not {d}";
            return self.planner.refuse("42883", call.name, text, .{call.order_by.len});
        }
        return .{
            .func = func.?,
            .args = call.args,
            .order_by = call.order_by,
            .alias = name,
            .filter = call.filter_clause,
        };
    }

    /// False if all columns in the call belong to a query around this one. Then the aggregate
    /// goes over the rows of that query, which its plan does not know.
    fn readsInput(self: *const SelectPlan, call: *const Expr) bool {
        const Columns = struct {
            select: *const SelectPlan,
            is_input: bool,

            pub const enters_queries = false;

            pub fn holds(context: @This(), expr: *const Expr) ?bool {
                if (expr.* != .column_ref or isStar(expr)) return null;
                return (context.select.placeOf(expr.column_ref) != null) == context.is_input;
            }
        };
        const others: Columns = .{ .select = self, .is_input = false };
        const own: Columns = .{ .select = self, .is_input = true };
        if (!rewrite.any(others, *const Expr, call)) return true;
        return rewrite.any(own, *const Expr, call);
    }

    // ── Sets ────────────────────────

    /// Puts slots in the place of the functions that give sets.
    const SetReader = struct {
        select: *SelectPlan,
        calls: *SetCalls,

        pub const Error = PlanError;
        pub const enters_queries = false;

        pub fn expr(self: *SetReader, from: *const Expr) Error!*const Expr {
            const inner = try rewrite.children(self.select.arena, self, from);
            if (inner.* != .function_call) return inner;
            if (!set_function.isSet(&inner.function_call)) return inner;
            return self.select.addSet(self.calls, inner);
        }
    };

    fn takeSets(self: *SelectPlan, calls: *SetCalls, expr: *const Expr) PlanError!*const Expr {
        if (!contains(.set, expr)) return expr;
        var reader: SetReader = .{ .select = self, .calls = calls };
        return reader.expr(expr);
    }

    fn addSet(self: *SelectPlan, calls: *SetCalls, source: *const Expr) PlanError!*const Expr {
        var depth: usize = 0;
        for (calls.items) |call| {
            if (self.same(call.source, source)) return call.slot;
            const reads_it: SlotSearch = .{ .name = call.slot.column_ref.name };
            if (rewrite.any(reads_it, *const Expr, source)) depth = @max(depth, call.depth + 1);
        }
        if (self.stmt.locking_clauses.len > 0) {
            const text = "FOR UPDATE is not allowed with a function that gives a set of rows";
            return self.planner.refuse("0A000", source.function_call.name, text, .{});
        }
        const kind = if (calls == &self.sets) "set" else "keyset";
        const slot = try self.newSlot(kind, calls.items.len);
        try calls.append(self.arena, .{ .source = source, .slot = slot, .depth = depth });
        return slot;
    }

    const SlotSearch = struct {
        name: []const u8,

        pub const enters_queries = false;

        pub fn holds(self: SlotSearch, expr: *const Expr) ?bool {
            if (expr.* != .column_ref) return null;
            return std.mem.eql(u8, expr.column_ref.name, self.name);
        }
    };

    /// The rows of `input`, with one for each row of the sets.
    fn unfold(
        self: *SelectPlan,
        input: *const PlanNode,
        sets: []const SetCall,
        lends_rows: bool,
    ) PlanError!*const PlanNode {
        var node = input;
        var done_count: usize = 0;
        var depth: usize = 0;
        while (done_count < sets.len) : (depth += 1) {
            var calls: std.ArrayListUnmanaged(PlanNode.TableFunctionScan) = .empty;
            var names: std.ArrayListUnmanaged([]const u8) = .empty;
            for (sets) |set| {
                if (set.depth != depth) continue;
                const call = set.source.function_call;
                try calls.append(self.arena, .{
                    .function_name = if (call.is_set)
                        call.name
                    else
                        try std.ascii.allocLowerString(self.arena, call.name),
                    .args = call.args,
                });
                try names.append(self.arena, set.slot.column_ref.name);
            }
            done_count += calls.items.len;
            node = try self.planner.createNode(.{ .unfold = .{
                .input = node,
                .calls = calls.items,
                .names = names.items,
                .lends_rows = lends_rows,
            } });
        }
        return node;
    }

    // ── Clauses after GROUP BY ─────────────────

    /// Writes an expression in terms of the rows after GROUP BY.
    const Reader = struct {
        select: *SelectPlan,
        clause: enum { having, in_window, others },

        pub const Error = PlanError;
        pub const enters_queries = false;

        pub fn expr(self: *Reader, from: *const Expr) Error!*const Expr {
            const select = self.select;
            if (select.findKey(from)) |key| {
                return select.keys.items[key].slot orelse select.keys.items[key].expr;
            }
            switch (from.*) {
                .function_call => |call| if (planner_mod.aggFuncFromName(call.name) != null) {
                    return select.addAggregate(from);
                },
                .ordered_set_agg => return select.addAggregate(from),
                .window_function => |call| {
                    if (self.clause != .others) {
                        const place = if (self.clause == .having) "HAVING" else "a window function";
                        return refuseWindow(select.planner, call.name, place);
                    }
                    return select.addWindow(call);
                },
                .column_ref => |name| return select.readColumn(name, from),
                else => {},
            }
            return rewrite.children(select.arena, self, from);
        }
    };

    fn read(self: *SelectPlan, expr: *const Expr) PlanError!*const Expr {
        if (!self.is_grouped and !contains(.window, expr)) return expr;
        var reader: Reader = .{ .select = self, .clause = .others };
        return reader.expr(expr);
    }

    /// A column that is no key of the groups.
    fn readColumn(self: *SelectPlan, name: ast.Name, from: *const Expr) PlanError!*const Expr {
        if (!self.is_grouped) return from;
        const place = self.placeOf(name) orelse return from;
        if (!self.dependsOnKey(place)) return self.noKey(name);
        const key = self.keys.items[try self.appendKey(from, from)];
        return key.slot orelse from;
    }

    fn noKey(self: *const SelectPlan, name: ast.Name) PlanError {
        const text = "column \"{s}{s}{s}\" has to be in GROUP BY or in an aggregate function";
        const args = .{ name.prefix orelse "", if (name.prefix != null) "." else "", name.name };
        return self.planner.refuse("42803", name.prefix orelse name.name, text, args);
    }

    fn addWindow(self: *SelectPlan, call: ast.WindowFunctionExpr) PlanError!*const Expr {
        const merged = try self.withNamedWindow(call);
        try self.checkWindowCall(merged);
        var reader: Reader = .{ .select = self, .clause = .in_window };
        const own = try rewrite.map(self.arena, &reader, ast.WindowFunctionExpr, merged);
        const source = try self.newExpr(.{ .window_function = own });
        for (self.windows.items) |window| {
            if (self.same(window.source, source)) return window.slot;
        }
        const slot = try self.newSlot("win", self.windows.items.len);
        try self.windows.append(self.arena, .{ .source = source, .slot = slot });
        return slot;
    }

    fn withNamedWindow(
        self: *SelectPlan,
        call: ast.WindowFunctionExpr,
    ) PlanError!ast.WindowFunctionExpr {
        const found, const problem = window_name.ofCall(self.stmt.window_defs, &call);
        if (problem) |err| return self.refuseName(err, found.name);
        var merged = call;
        merged.window_name = null;
        merged.base = null;
        merged.partition_by = found.window.partition_by;
        merged.order_by = found.window.order_by;
        merged.frame = found.window.frame;
        try self.checkFrame(&found.window);
        return merged;
    }

    fn refuseName(self: *SelectPlan, err: window_name.Error, name: []const u8) PlanError {
        const planner = self.planner;
        return switch (err) {
            error.UnknownWindow => {
                return planner.refuse("42704", name, "window \"{s}\" does not exist", .{name});
            },
            error.OverridesPartition => {
                const text = "cannot override PARTITION BY clause of window \"{s}\"";
                return planner.refuse("42P20", name, text, .{name});
            },
            error.OverridesOrder => {
                const text = "cannot override ORDER BY clause of window \"{s}\"";
                return planner.refuse("42P20", name, text, .{name});
            },
            error.CopiesFrame, error.ReplacesFrame => {
                const text = "cannot copy window \"{s}\" because it has a frame clause";
                const refused = planner.refuse("42P20", name, text, .{name});
                if (err == error.CopiesFrame) if (planner.mistake) |*mistake| {
                    mistake.hint = "Omit the parentheses in this OVER clause.";
                };
                return refused;
            },
        };
    }

    /// A frame needs an order for all that is not a number of rows, and no edge depends on the row.
    fn checkFrame(self: *SelectPlan, window: *const ast.WindowDef) PlanError!void {
        const frame = window.frame orelse return;
        if (frame.mode == .groups and window.order_by.len == 0) {
            const text = "GROUPS mode requires an ORDER BY clause";
            return self.planner.refuse("42P20", null, text, .{});
        }
        for ([_]ast.WindowFrameBound{ frame.start, frame.end }) |bound| {
            const offset = bound.offset() orelse continue;
            if (frame.mode == .range and window.order_by.len != 1) {
                const text = "RANGE with offset PRECEDING/FOLLOWING requires exactly one " ++
                    "ORDER BY column";
                return self.planner.refuse("42P20", null, text, .{});
            }
            if (!rewrite.any(HasOwnColumn{}, *const Expr, offset)) continue;
            const text = "argument of {s} must not contain variables";
            return self.planner.refuse("42P10", rewrite.nameIn(offset), text, .{
                switch (frame.mode) {
                    .rows => "ROWS",
                    .range => "RANGE",
                    .groups => "GROUPS",
                },
            });
        }
    }

    fn checkWindowCall(self: *const SelectPlan, call: ast.WindowFunctionExpr) PlanError!void {
        if (call.distinct) {
            const text = "DISTINCT in a window function is not supported";
            return self.planner.refuse("0A000", call.name, text, .{});
        }
        const func = planner_mod.aggFuncFromName(call.name) orelse {
            const own = planner_mod.WindowFunc.fromName(call.name) orelse {
                const text = "{s} is neither a window function nor an aggregate function";
                return self.planner.refuse("42809", call.name, text, .{call.name});
            };
            const args = own.argsLen();
            if (call.args.len < args.min or call.args.len > args.max) {
                const text = "function {s} does not take {d} arguments";
                const count = call.args.len;
                return self.planner.refuse("42883", call.name, text, .{ call.name, count });
            }
            if (call.filter_clause == null) return;
            const text = "FILTER is only for aggregate functions, and {s} is none";
            return self.planner.refuse("0A000", call.name, text, .{call.name});
        };
        if (call.args.len == 1 and isStar(call.args[0])) {
            if (func == .count and call.args[0].column_ref.prefix == null) return;
            return self.refuseStar(call.name);
        }
        try self.checkWidth(call.name, call.args.len, func.argsLen());
    }

    fn resolveClauses(self: *SelectPlan) PlanError!Clauses {
        const stmt = self.stmt;
        const outputs = try self.arena.alloc(*const Expr, self.outputs.len);
        for (outputs, self.outputs) |*to, output| to.* = try self.read(output.expr);

        var having: ?*const Expr = null;
        if (stmt.having) |condition| {
            var reader: Reader = .{ .select = self, .clause = .having };
            having = try reader.expr(condition);
        }

        const distinct_on = try self.arena.alloc(*const Expr, stmt.distinct_on.len);
        for (distinct_on, stmt.distinct_on) |*to, item| {
            to.* = try self.resolveItem(item, .order_by);
        }
        const sort_keys = try self.resolveSortKeys(distinct_on);
        try self.checkDistinct(distinct_on, sort_keys);

        // The rows are sorted after a plain DISTINCT, see `buildSortedDistinct`.
        if (!stmt.distinct or distinct_on.len > 0) for (outputs, self.outputs) |*to, output| {
            to.* = sortedValue(self, sort_keys, output.expr) orelse to.*;
        };
        for (distinct_on) |*to| {
            to.* = sortedValue(self, sort_keys, to.*) orelse
                try self.takeSets(&self.sets, try self.read(to.*));
        }
        // Without ORDER BY, DISTINCT ON goes over the unfolded rows too, as in PostgreSQL.
        if (self.sets.items.len > 0) self.has_early_sets = true;
        for (outputs) |*to| to.* = try self.takeSets(&self.sets, to.*);
        if (distinct_on.len > 0 and sort_keys.len == 0) self.has_early_sets = true;
        return .{
            .outputs = outputs,
            .having = having,
            .sort_keys = sort_keys,
            .distinct_on = distinct_on,
        };
    }

    fn resolveSortKeys(
        self: *SelectPlan,
        distinct_on: []const *const Expr,
    ) PlanError![]const SortKey {
        if (!self.is_whole) return &.{};
        const keys = try self.arena.alloc(SortKey, self.stmt.order_by.len);
        for (keys, self.stmt.order_by, 0..) |*key, item, i| {
            const source = try self.resolveItem(item.expr, .order_by);
            var own = item;
            own.expr = try self.takeSets(&self.sets, try self.read(source));
            key.* = .{ .source = source, .item = own };
            if (own.expr.* == .column_ref) continue;
            const is_read_later = self.stmt.with_ties or self.isOutput(source) or
                self.isIn(distinct_on, source);
            if (is_read_later) key.slot = try self.newSlot("sort", i);
        }
        return keys;
    }

    fn isOutput(self: *const SelectPlan, expr: *const Expr) bool {
        for (self.outputs) |output| if (self.same(output.expr, expr)) return true;
        return false;
    }

    fn isIn(self: *const SelectPlan, exprs: []const *const Expr, expr: *const Expr) bool {
        for (exprs) |other| if (self.same(other, expr)) return true;
        return false;
    }

    /// The slot with the value of an expression that ORDER BY has computed.
    fn sortedValue(
        self: *const SelectPlan,
        keys: []const SortKey,
        expr: *const Expr,
    ) ?*const Expr {
        for (keys) |key| {
            const slot = key.slot orelse continue;
            if (self.same(key.source, expr)) return slot;
        }
        return null;
    }

    /// Duplicates are gone after DISTINCT, so ORDER BY can only read what tells rows apart.
    fn checkDistinct(
        self: *const SelectPlan,
        distinct_on: []const *const Expr,
        keys: []const SortKey,
    ) PlanError!void {
        if (!self.stmt.distinct) return;
        if (distinct_on.len == 0) {
            for (keys) |key| if (!self.isOutput(key.source)) {
                const text = "ORDER BY of SELECT DISTINCT can only have what is in the SELECT list";
                return self.planner.refuse("42P10", rewrite.nameIn(key.source), text, .{});
            };
            return;
        }
        // The first row of each group is the one that stays, so the groups have to come first.
        const leading = for (keys, 0..) |key, i| {
            if (!self.isIn(distinct_on, key.source)) break i;
        } else return;
        for (distinct_on) |expr| {
            for (keys[0..leading]) |key| {
                if (self.same(key.source, expr)) break;
            } else {
                const text = "ORDER BY has to begin with the expressions of DISTINCT ON";
                return self.planner.refuse("42P10", rewrite.nameIn(expr), text, .{});
            }
        }
    }

    // ── Nodes ───────────────────────

    fn build(self: *SelectPlan, from: *const PlanNode, clauses: Clauses) PlanError!*const PlanNode {
        const stmt = self.stmt;
        const planner = self.planner;
        var node = from;
        if (self.is_grouped) {
            node = try self.unfold(node, self.key_sets.items, false);
            node = try self.buildAggregate(node);
        }
        if (clauses.having) |condition| {
            node = try planner.createNode(.{ .filter = .{
                .input = node,
                .predicate = condition,
            } });
        }
        if (self.windows.items.len > 0) node = try self.buildWindow(node);
        const is_plain_distinct = stmt.distinct and stmt.distinct_on.len == 0;
        if (is_plain_distinct and clauses.sort_keys.len > 0) {
            node = try self.unfold(node, self.sets.items, true);
            return self.buildSortedDistinct(node, clauses);
        }
        if (self.has_early_sets) node = try self.unfold(node, self.sets.items, false);
        if (clauses.sort_keys.len > 0) node = try self.buildSort(node, clauses.sort_keys);
        if (stmt.distinct_on.len > 0) {
            node = try planner.createNode(.{ .distinct = .{
                .input = node,
                .on_exprs = clauses.distinct_on,
            } });
        }
        const has_ties = self.is_whole and stmt.with_ties;
        if (!self.has_early_sets) node = try self.unfold(node, self.sets.items, !has_ties);
        if (has_ties) {
            const items = try self.arena.alloc(ast.OrderByItem, clauses.sort_keys.len);
            for (items, clauses.sort_keys) |*item, key| {
                item.* = key.item;
                item.expr = key.slot orelse key.item.expr;
            }
            node = try self.buildTies(node, items);
        }

        node = try self.buildProject(node, clauses.outputs);
        if (is_plain_distinct) {
            node = try planner.createNode(.{ .distinct = .{ .input = node } });
        }
        if (!self.is_whole or has_ties) return node;
        return self.buildLimit(node);
    }

    /// The sorted rows of a plain DISTINCT. ORDER BY reads nothing but the SELECT list, so only the
    /// rows that DISTINCT leaves have to wait for it.
    fn buildSortedDistinct(
        self: *SelectPlan,
        input: *const PlanNode,
        clauses: Clauses,
    ) PlanError!*const PlanNode {
        const planner = self.planner;
        const items = try self.arena.alloc(ast.OrderByItem, clauses.sort_keys.len);
        for (items, clauses.sort_keys) |*item, key| {
            const place = for (self.outputs, 0..) |output, i| {
                if (self.same(output.expr, key.source)) break i;
            } else unreachable; // SAFETY: `checkDistinct` refuses other keys.
            item.* = key.item;
            item.expr = try self.newExpr(.{ .column_ref = try placeName(self.arena, place) });
        }
        const rows = try self.buildProject(input, clauses.outputs);
        const distinct = try planner.createNode(.{ .distinct = .{ .input = rows } });
        const node = try planner.createNode(.{ .sort = .{
            .input = distinct,
            .order_by = items,
        } });
        return if (self.stmt.with_ties) self.buildTies(node, items) else self.buildLimit(node);
    }

    fn buildLimit(self: *SelectPlan, node: *const PlanNode) PlanError!*const PlanNode {
        const stmt = self.stmt;
        if (stmt.limit == null and stmt.offset == null) return node;
        return self.planner.createNode(.{ .limit = .{
            .input = node,
            .limit_expr = stmt.limit,
            .offset_expr = stmt.offset,
        } });
    }

    fn buildAggregate(self: *SelectPlan, input: *const PlanNode) PlanError!*const PlanNode {
        const group_by = try self.arena.alloc(*const Expr, self.keys.items.len);
        const names = try self.arena.alloc(?[]const u8, self.keys.items.len);
        for (group_by, names, self.keys.items) |*expr, *name, key| {
            expr.* = key.value;
            name.* = if (key.slot) |slot| slot.column_ref.name else null;
        }
        const calls = try self.arena.alloc(PlanNode.AggregateExpr, self.aggregates.items.len);
        for (calls, self.aggregates.items) |*call, aggregate| call.* = aggregate.call;
        return self.planner.createNode(.{ .aggregate = .{
            .input = input,
            .group_by = group_by,
            .group_names = names,
            .aggregates = calls,
            .grouping_sets = self.grouping_sets,
        } });
    }

    fn buildWindow(self: *SelectPlan, input: *const PlanNode) PlanError!*const PlanNode {
        const funcs = try self.arena.alloc(*const Expr, self.windows.items.len);
        const names = try self.arena.alloc([]const u8, self.windows.items.len);
        for (funcs, names, self.windows.items) |*func, *name, window| {
            func.* = window.source;
            name.* = window.slot.column_ref.name;
        }
        return self.planner.createNode(.{ .window = .{
            .input = input,
            .funcs = funcs,
            .names = names,
        } });
    }

    fn buildSort(
        self: *SelectPlan,
        input: *const PlanNode,
        keys: []const SortKey,
    ) PlanError!*const PlanNode {
        const items = try self.arena.alloc(ast.OrderByItem, keys.len);
        const names = try self.arena.alloc(?[]const u8, keys.len);
        for (items, names, keys) |*item, *name, key| {
            item.* = key.item;
            name.* = if (key.slot) |slot| slot.column_ref.name else null;
        }
        return self.planner.createNode(.{ .sort = .{
            .input = input,
            .order_by = items,
            .kept_as = names,
        } });
    }

    fn buildTies(
        self: *SelectPlan,
        input: *const PlanNode,
        items: []const ast.OrderByItem,
    ) PlanError!*const PlanNode {
        return self.planner.createNode(.{ .limit = .{
            .input = input,
            .limit_expr = self.stmt.limit,
            .offset_expr = self.stmt.offset,
            .with_ties = true,
            .order_by = items,
        } });
    }

    fn buildProject(
        self: *SelectPlan,
        input: *const PlanNode,
        values: []const *const Expr,
    ) PlanError!*const PlanNode {
        assert(values.len == self.outputs.len);
        var columns = std.ArrayListUnmanaged(PlanNode.ProjectColumn).empty;
        var next: usize = 0;
        for (self.stmt.columns) |item| {
            const star_or_null = starTable(item);
            const width = if (star_or_null) |star| (try self.placesOfStar(star)).len else 1;
            defer next += width;
            // With USING, `*` is not the row as it is.
            const is_row = !self.is_grouped and self.stars.len == self.input.len;
            if (is_row) if (star_or_null) |star| {
                const expr = try self.newExpr(.{ .column_ref = star });
                try columns.append(self.arena, .{ .expr = expr });
                continue;
            };
            for (self.outputs[next..][0..width], values[next..][0..width]) |output, value| {
                try columns.append(self.arena, .{
                    .expr = output.expr,
                    .alias = output.alias,
                    .value = if (value == output.expr) null else value,
                });
            }
        }
        assert(next == self.outputs.len);
        return self.planner.createNode(.{ .project = .{
            .input = input,
            .columns = columns.items,
        } });
    }

    // ── Helpers ──────────────────────────

    fn newExpr(self: *const SelectPlan, value: Expr) PlanError!*const Expr {
        return self.planner.arena.create(Expr, value);
    }

    fn newSlot(self: *SelectPlan, kind: []const u8, number: usize) PlanError!*const Expr {
        const name = try std.fmt.allocPrint(self.arena, "\x00{s}{d}", .{ kind, number });
        assert(isSlot(name));
        return self.newExpr(.{ .column_ref = .{ .name = name } });
    }
};

pub fn isStar(expr: *const Expr) bool {
    return expr.* == .column_ref and std.mem.eql(u8, expr.column_ref.name, "*");
}

const one: Expr = .{ .integer_literal = 1 };
const one_column = [_]ast.ResultColumn{.{ .expr = .{ .value = &one } }};

/// A query that has rows whenever `stmt` has them, for EXISTS. It leaves out the SELECT list if
/// that says nothing about it, so an error in the list is no error of EXISTS.
pub fn withoutOutputs(stmt: ast.SelectStmt) ast.SelectStmt {
    if (stmt.set_operation != null or stmt.group_by_spec != null or stmt.having != null or
        stmt.limit != null or stmt.offset != null) return stmt;
    for (stmt.columns) |column| {
        if (column != .expr) continue;
        const value = column.expr.value;
        if (contains(.aggregate, value) or contains(.set, value)) return stmt;
    }
    var query = stmt;
    query.columns = &one_column;
    query.group_by = &.{};
    query.distinct = false;
    query.distinct_on = &.{};
    query.order_by = &.{};
    return query;
}

pub const Call = enum { aggregate, window, set };

/// Whether an expression has an aggregate, a window function or one that gives a set of rows, of
/// its own query, in it.
pub fn contains(call: Call, expr: *const Expr) bool {
    const Calls = struct {
        call: Call,

        pub const enters_queries = false;

        pub fn holds(context: @This(), inner: *const Expr) ?bool {
            const is_call = switch (inner.*) {
                .function_call => |*function| switch (context.call) {
                    .aggregate => planner_mod.aggFuncFromName(function.name) != null,
                    .set => set_function.isSet(function),
                    .window => false,
                },
                .ordered_set_agg => context.call == .aggregate,
                .window_function => context.call == .window,
                else => false,
            };
            return if (is_call) true else null;
        }
    };
    return rewrite.any(Calls{ .call = call }, *const Expr, expr);
}

/// WHERE, ON, GROUP BY and the arguments of aggregates have neither.
fn refuseCalls(planner: *Planner, expr: *const Expr, place: []const u8) PlanError!void {
    if (contains(.window, expr)) return refuseWindow(planner, rewrite.nameIn(expr), place);
    if (!contains(.aggregate, expr)) return;
    const text = "an aggregate function cannot be in {s}";
    return planner.refuse("42803", rewrite.nameIn(expr), text, .{place});
}

fn refuseWindow(planner: *Planner, part: ?[]const u8, place: []const u8) PlanError {
    return planner.refuse("42P20", part, "a window function cannot be in {s}", .{place});
}

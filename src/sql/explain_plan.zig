//! What the operators of a query tell EXPLAIN about themselves.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const TableInfo = @import("catalog.zig").TableInfo;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const OperatorChain = engine.OperatorChain;
const WriteTarget = Database.WriteTarget;
const executor = @import("executor.zig");
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const explain = @import("explain.zig");
const Explanation = explain.Explanation;
const Kind = explain.Kind;
const Node = explain.Node;
const Estimate = @import("explain_guess.zig").Estimate;
const guess = @import("explain_guess.zig");
const index_lookup = @import("index_lookup.zig");
const index_search = @import("index_search.zig");
const join_key = @import("join_key.zig");
const list_search = @import("list_search.zig");
const CommonTable = @import("with_query.zig").CommonTable;
const LogicalPlan = @import("planner.zig").LogicalPlan;
const PlanNode = @import("planner.zig").PlanNode;
const rewrite = @import("rewrite.zig");
const schema = @import("schema.zig");
const ChangedRow = @import("trigger.zig").ChangedRow;

// ── Scans ──

/// How a scan finds its rows.
pub const Way = union(enum) {
    all,
    /// The columns of an index are enough.
    index_only: []const u8,
    index: Lookup,
    /// An index gives them about in the order of `expr`.
    nearest: struct {
        condition: *const index_lookup.Condition,
        index: []const u8,
        expr: *const Expr,
    },
    /// The condition names their places.
    places: *const index_lookup.Condition,
    /// Indexes of lists say which rows can have what the condition wants.
    lists: struct { condition: *const index_lookup.Condition, index: []const u8, count: usize },
    /// Several indexes do, each for a part of the condition. A row needs all of them, or any.
    bitmaps: Bitmaps,

    pub const Lookup = struct {
        condition: *const index_lookup.Condition,
        search: *const index_search.Search,
        is_backward: bool = false,
        /// Nobody needs the table.
        is_only: bool = false,
    };

    pub const Bitmaps = struct { is_any: bool, predicate: *const Expr, parts: []const Bitmap };

    pub const Bitmap = struct { index: []const u8, condition: *const Expr };
};

/// A scan of a table of the database.
pub fn scanTable(
    self: *Explanation,
    rows: RowIterator,
    scan: PlanNode.Scan,
    table: *const TableInfo,
    way: Way,
) EngineError!RowIterator {
    const kind: Kind = switch (way) {
        .all => if (scan.tablesample == null) .seq_scan else .sample_scan,
        .index_only => .index_only_scan,
        .index => |found| if (found.is_only) .index_only_scan else .index_scan,
        .nearest => .index_scan,
        .places => .tid_scan,
        .lists, .bitmaps => .bitmap_heap_scan,
    };
    if (!self.isNew()) return self.again(rows, kind);
    const arena = self.arena;
    const alias = try arena.dupe(u8, schema.ownName(scan.name()));
    var node = try nodeOf(self, kind, scan.table, alias);
    if (scan.number > 0) node.shown_alias = try shownAlias(self, scan);
    const all: Estimate = .ofTable(try self.db.guessRowCount(table), guess.widthOfAll(table));
    node.estimate = all;
    if (self.options.verbose) {
        const names = try arena.alloc([]const u8, table.columns.len);
        for (names, table.columns) |*name, *column| name.* = column.name;
        try self.giveColumns(&node, names);
    }
    switch (way) {
        .all => if (scan.tablesample) |sample| {
            node.estimate.rows = @max(1, @round(all.rows * sample.percent / 100));
            try addSample(self, &node, sample);
        },
        .index_only => |index| node.index = try arena.dupe(u8, index),
        .index => |*found| {
            node.estimate = all.throughIndex(found.search.row_count);
            try addSearch(self, &node, found);
        },
        .nearest => |*found| {
            node.index = try arena.dupe(u8, found.index);
            const text = try self.textOf(found.expr, &node);
            try node.properties.append(arena, .{ .label = "Order By", .value = .{ .text = text } });
            try splitRest(arena, &node, found.condition, found.condition.parts);
        },
        .places => |condition| {
            node.estimate = all.throughIndex(1);
            try addParts(self, &node, condition, "TID Cond", index_search.namesPlaces);
        },
        .lists => |found| {
            node.estimate = all.throughIndex(@floatFromInt(found.count));
            const place = node.properties.items.len; // VERBOSE has put the columns first.
            try addParts(self, &node, found.condition, "Recheck Cond", list_search.isUsed);
            const text = node.properties.items[place].value.text;
            const below = try self.put(0, .{
                .kind = .bitmap_index_scan,
                .index = try arena.dupe(u8, found.index),
                .estimate = .ofIndex(@floatFromInt(found.count)),
            });
            try self.addText(below, "Index Cond", text);
            return self.add(rows, 1, node);
        },
        .bitmaps => |*found| {
            const count: f64 = if (found.is_any) @floatFromInt(found.parts.len) else 1;
            node.estimate = all.throughIndex(count);
            try addBitmaps(self, &node, found);
            return self.add(rows, 1, node);
        },
    }
    return self.add(rows, 0, node);
}

/// `ev_1` for the first of several partitions of `ev`.
fn shownAlias(self: *Explanation, scan: PlanNode.Scan) Allocator.Error![]const u8 {
    const alias = schema.ownName(scan.name());
    if (scan.number == 0) return self.arena.dupe(u8, alias);
    return std.fmt.allocPrint(self.arena, "{s}_{d}", .{ alias, scan.number });
}

/// `system ('10'::real) REPEATABLE ('5'::double precision)`
fn addSample(self: *Explanation, node: *Node, sample: ast.TableSample) Allocator.Error!void {
    const arena = self.arena;
    const name = @tagName(sample.method);
    const percent = try std.fmt.allocPrint(arena, "'{d}'::real", .{sample.percent});
    const seed = if (sample.seed) |number|
        try std.fmt.allocPrint(arena, "'{d}'::double precision", .{number})
    else
        null;
    if (self.options.format != .text) {
        const values = try arena.dupe([]const u8, &.{percent});
        try node.properties.append(arena, .{
            .label = "Sampling Method",
            .value = .{ .text = name },
        });
        try addList(self, node, "Sampling Parameters", values);
        if (seed) |text| try node.properties.append(arena, .{
            .label = "Repeatable Seed",
            .value = .{ .text = text },
        });
        return;
    }
    const start = try std.fmt.allocPrint(arena, "{s} ({s})", .{ name, percent });
    const text = if (seed) |number|
        try std.fmt.allocPrint(arena, "{s} REPEATABLE ({s})", .{ start, number })
    else
        start;
    try node.properties.append(arena, .{ .label = "Sampling", .value = .{ .text = text } });
}

/// What an index looks for, and what is left for the rows that it finds.
fn addSearch(self: *Explanation, node: *Node, found: *const Way.Lookup) EngineError!void {
    const arena = self.arena;
    node.index = try arena.dupe(u8, found.search.index.index_name);
    node.is_backward = found.is_backward;
    const uses = try index_search.usesOf(found.condition, found.search);
    var texts: std.ArrayList([]const u8) = .empty;
    var rest: std.ArrayList(*const Expr) = .empty;
    for (found.condition.parts, uses.parts) |part, column| {
        if (column == null) try rest.append(arena, part);
    }
    for (0..found.search.index.columnCount()) |i| {
        for (found.condition.parts, uses.parts) |part, column| {
            if (column == i) try texts.append(arena, try self.searchText(part, node));
        }
    }
    for (uses.listed) |listed| {
        try texts.append(arena, try listedText(self, listed, node.alias.?));
    }
    try splitRest(self.arena, node, found.condition, rest.items);
    if (texts.items.len == 0) return;
    const text = try Explanation.joined(arena, texts.items);
    try node.properties.append(arena, .{ .label = "Index Cond", .value = .{ .text = text } });
}

/// The scans of the indexes that say together where the rows are.
fn addBitmaps(self: *Explanation, node: *Node, found: *const Way.Bitmaps) EngineError!void {
    const arena = self.arena;
    const texts = try arena.alloc([]const u8, found.parts.len);
    for (found.parts, texts) |*part, *text| {
        text.* = try self.textOf(part.condition, node);
        const below = try self.put(0, .{
            .kind = .bitmap_index_scan,
            .index = try arena.dupe(u8, part.index),
            .estimate = .ofIndex(1),
        });
        try self.addText(below, "Index Cond", text.*);
    }
    const recheck = if (found.is_any)
        try self.textOf(found.predicate, node)
    else
        try Explanation.joined(arena, texts);
    try node.properties.append(arena, .{ .label = "Recheck Cond", .value = .{ .text = recheck } });
    node.rest = if (found.is_any) &.{} else try restOf(arena, found.predicate, found.parts);
    _ = try self.put(texts.len, .{ .kind = if (found.is_any) .bitmap_or else .bitmap_and });
}

/// What a condition has beside the parts that indexes look for.
fn restOf(
    arena: Allocator,
    predicate: *const Expr,
    parts: []const Way.Bitmap,
) Allocator.Error![]const *const Expr {
    const expr = rewrite.bare(predicate);
    if (expr.* == .binary_op and expr.binary_op.op == .@"and") return std.mem.concat(
        arena,
        *const Expr,
        &.{
            try restOf(arena, expr.binary_op.left, parts),
            try restOf(arena, expr.binary_op.right, parts),
        },
    );
    for (parts) |*part| if (rewrite.bare(part.condition) == expr) return &.{};
    return arena.dupe(*const Expr, &.{expr});
}

/// Splits a condition into the parts that find the rows and the rest.
fn addParts(
    self: *Explanation,
    node: *Node,
    condition: *const index_lookup.Condition,
    label: []const u8,
    isUsed: *const fn (*const index_lookup.Condition, *const Expr) EngineError!bool,
) EngineError!void {
    const arena = self.arena;
    var used: std.ArrayList(*const Expr) = .empty;
    var rest: std.ArrayList(*const Expr) = .empty;
    for (condition.parts) |part| {
        try (if (try isUsed(condition, part)) &used else &rest).append(arena, part);
    }
    const text = if (used.items.len == 0) "" else try self.conjunction(used.items, node);
    try node.properties.append(arena, .{ .label = label, .value = .{ .text = text } });
    try splitRest(self.arena, node, condition, rest.items);
}

/// The rules of the table are asked before the condition of the statement. `rest` has the parts of
/// both that no index needs, in their order.
fn splitRest(
    arena: Allocator,
    node: *Node,
    condition: *const index_lookup.Condition,
    rest: []const *const Expr,
) Allocator.Error!void {
    const rules = condition.ruleParts();
    const start = for (rest, 0..) |part, i| {
        if (std.mem.findScalar(*const Expr, rules, part) != null) break i;
    } else rest.len;
    node.rest = rest[0..start];
    if (rules.len == 0) return;
    // The condition does not live as long as the node.
    var unnamer: index_lookup.Unnamer = .{ .arena = arena };
    const kept = try arena.alloc(*const Expr, rest.len - start);
    for (kept, rest[start..]) |*to, part| to.* = try unnamer.expr(part);
    node.rule_rest = kept;
}

fn listedText(
    self: *Explanation,
    listed: index_search.Uses.Listed,
    alias: []const u8,
) Allocator.Error![]const u8 {
    const arena = self.arena;
    const other = switch (listed.other) {
        .column => |name| if (std.mem.findScalarLast(u8, name, '.')) |place| try std.fmt.allocPrint(
            arena,
            "{s}.{s}",
            .{ schema.ownName(name[0..place]), name[place + 1 ..] },
        ) else name,
        .computed => |expr| try self.textOf(expr, null),
    };
    const table = if (self.options.verbose) alias else "";
    const point = if (self.options.verbose) "." else "";
    return std.fmt.allocPrint(arena, "({s}{s}{s} = {s})", .{ table, point, listed.name, other });
}

fn nodeOf(
    self: *Explanation,
    kind: Kind,
    relation: []const u8,
    alias: []const u8,
) Allocator.Error!Node {
    const place = schema.split(relation);
    return .{
        .kind = kind,
        .relation = try self.arena.dupe(u8, place.own),
        .schema = try self.arena.dupe(u8, place.schema),
        .alias = alias,
    };
}

/// The rows of the last `count` operators, which read the partitions of a table.
pub fn describeAppend(
    self: *Explanation,
    rows: RowIterator,
    count: usize,
) EngineError!RowIterator {
    if (count == 1) return rows;
    if (count > 1) return self.add(rows, count, .{ .kind = .append });
    const never = try self.arena.dupe([]const u8, &.{"false"});
    return self.add(rows, 0, .{ .kind = .result, .filters = .fromOwnedSlice(never) });
}

/// The same in the order of `items`.
pub fn describeMerge(
    self: *Explanation,
    rows: RowIterator,
    count: usize,
    items: []const ast.OrderByItem,
) EngineError!RowIterator {
    if (count < 2 or !self.isNew()) {
        if (count < 2) return describeAppend(self, rows, count);
        return self.again(rows, .merge_append);
    }
    var node: Node = .{ .kind = .merge_append };
    const keys = try self.arena.alloc([]const u8, items.len);
    for (keys, items) |*text, *item| text.* = try sortText(self, item);
    try addList(self, &node, "Sort Key", keys);
    return self.add(rows, count, node);
}

/// The rows of a WITH query, or those of a system table.
pub fn scanOther(
    self: *Explanation,
    rows: RowIterator,
    scan: PlanNode.Scan,
    kind: Kind,
) EngineError!RowIterator {
    if (!self.isNew()) return self.again(rows, kind);
    const alias = try self.arena.dupe(u8, schema.ownName(scan.name()));
    var node = try nodeOf(self, kind, scan.table, alias);
    if (kind == .cte_scan) {
        var place = self.common.items.len;
        while (place > 0) {
            place -= 1;
            const common = &self.common.items[place];
            const name = std.mem.cutPrefix(u8, common.title, "CTE ") orelse continue;
            if (!std.mem.eql(u8, name, node.relation.?)) continue;
            const query = common.root().?.estimate;
            node.estimate = .ofTable(query.rows, query.width);
            break;
        }
    }
    return self.add(rows, 0, node);
}

/// The rows that a statement changes, and those that it has to look at. As
/// `Database.indexedRowKeys`.
pub fn scanTarget(
    self: *Explanation,
    rows: RowIterator,
    scan: PlanNode.Scan,
    table: *const TableInfo,
    wanted: *const Database.WantedRows,
) EngineError!RowIterator {
    if (!self.isNew()) return self.again(rows, null);
    if (scan.root != null) try self.targets.append(self.arena, .{
        .relation = try self.arena.dupe(u8, schema.ownName(scan.table)),
        .schema = try self.arena.dupe(u8, schema.split(scan.table).schema),
        .alias = try shownAlias(self, scan),
    });
    var arena: ast.AstArena = .init(self.db.allocator);
    defer arena.deinit();
    const db = self.db;
    var parts = try wanted.read(db, &arena, table);
    if (!wanted.isAll()) switch (try db.wayTo(&parts)) {
        .all => {},
        .places => return scanTable(self, rows, scan, table, .{ .places = &parts }),
        .search => |*search| return scanTable(self, rows, scan, table, .{ .index = .{
            .condition = &parts,
            .search = search,
        } }),
    };
    return scanTable(self, rows, scan, table, .all);
}

// ── Changes ──

/// Gives no rows, for the operators that give theirs in another way.
const NoRows = struct {
    var one: NoRows = .{};

    pub fn next(_: *NoRows) executor.ExecError!?Row {
        return null;
    }

    pub fn close(_: *NoRows) void {}

    pub fn columns(_: *NoRows, _: Allocator) Allocator.Error![]const []const u8 {
        return &.{};
    }
};

pub const TargetWatches = struct { scanned: explain.Watch, kept: explain.Watch };

/// The scan of an UPDATE or a DELETE without other tables.
pub fn target(
    self: *Explanation,
    own: *const WriteTarget,
    plan: *const PlanNode,
    wanted: *const Database.WantedRows,
    /// See `PlanNode.Scan.number`.
    number: usize,
) EngineError!TargetWatches {
    const predicate = if (plan.* == .filter) plan.filter.predicate else null;
    var scan = if (plan.* == .filter) plan.filter.input.scan else plan.scan;
    if (own.leaf != null) {
        scan.alias = scan.name();
        scan.root = scan.table;
    }
    scan.number = @intCast(number);
    scan.table = own.table.name;
    if (predicate) |expr| try self.meet(expr);
    const rows: RowIterator = .from(&NoRows.one);
    _ = try scanTarget(self, rows, scan, &own.table, wanted);
    const node = self.top().?;
    for (own.conditions) |policy| _ = try self.filterByPolicy(rows, policy);
    if (predicate) |expr| _ = try self.filter(rows, expr);
    const stages = node.stages.items;
    // One step does all of them.
    const last = &stages[stages.len - 1].counts;
    node.stages.items.len = @min(stages.len, 2);
    if (stages.len > 1) node.stages.items[1] = stages[stages.len - 1];
    return .{
        .scanned = self.watch(if (stages.len > 1) &stages[0].counts else try unseen(self)),
        .kept = self.watch(last),
    };
}

/// Takes down that a statement reads several partitions, one after another.
pub fn appendTargets(self: *Explanation, count: usize) EngineError!?explain.Watch {
    _ = try describeAppend(self, .from(&NoRows.one), count);
    if (count == 1) return null;
    return self.watch(&self.top().?.stages.items[0].counts);
}

fn unseen(self: *Explanation) Allocator.Error!*explain.Counts {
    const counts = try self.arena.create(explain.Counts);
    counts.* = .{};
    return counts;
}

/// WHEN NOT MATCHED BY SOURCE reads the target once more, behind the join.
pub fn restOfTarget(
    self: *Explanation,
    own: *const WriteTarget,
    stmt: *const ast.MergeStmt,
) EngineError!explain.Watch {
    const scan: PlanNode.Scan = .{ .table = own.table.name, .alias = stmt.target_alias };
    _ = try scanTable(self, .from(&NoRows.one), scan, &own.table, .all);
    const counts = &self.top().?.stages.items[0].counts;
    _ = try self.put(2, .{ .kind = .append });
    return self.watch(counts);
}

/// The rows of INSERT ... VALUES.
pub fn givenRows(
    self: *Explanation,
    rows: []const []const *const Expr,
) EngineError!void {
    const node: Node = if (rows.len == 1)
        .{ .kind = .result, .estimate = .{ .rows = 1, .width = 4, .total = 0.01 } }
    else
        .{ .kind = .values_scan, .estimate = .ofValues(rows) };
    _ = try self.add(.from(&NoRows.one), 0, node);
    const counts = &self.top().?.stages.items[0].counts;
    counts.* = .{ .loops = 1, .rows = rows.len };
    for (rows) |values| for (values) |value| try self.meetHere(value);
}

/// A statement that changes a table, or a part of one in WITH. The last operator gives its rows.
pub fn change(
    self: *Explanation,
    plan: *const LogicalPlan,
    own: *const WriteTarget,
    done: []const ChangedRow,
    counts: explain.Counts,
) EngineError!void {
    const arena = self.arena;
    const alias = switch (plan.plan_type) {
        .merge => plan.merge.?.target_alias,
        .insert => null,
        else => plan.target.?.alias,
    };
    const name = schema.ownName(alias orelse own.table.name);
    var node = try nodeOf(self, .modify_table, own.table.name, try arena.dupe(u8, name));
    node.operation = switch (plan.plan_type) {
        .insert => "Insert",
        .update => "Update",
        .delete => "Delete",
        else => "Merge",
    };
    node.targets = try self.targets.toOwnedSlice(arena);
    for (plan.returning orelse &.{}) |*column| if (column.* == .expr) {
        _ = try self.textOf(column.expr.value, null); // Its queries belong to this node.
    };
    if (plan.plan_type == .insert) if (plan.root.values.on_conflict) |clause| {
        const does_update = clause.action == .update;
        try node.properties.append(arena, .{
            .label = "Conflict Resolution",
            .value = .{ .text = if (does_update) "UPDATE" else "NOTHING" },
        });
        const arbiters = try arbitersOf(self, &own.table, clause);
        if (arbiters.len > 0) try addList(self, &node, "Conflict Arbiter Indexes", arbiters);
        if (clause.where) |where| try node.properties.append(arena, .{
            .label = "Conflict Filter",
            .value = .{ .text = try self.conflictText(where, name) },
        });
        if (!self.isDry()) {
            var inserted_count: u64 = 0;
            for (done) |row| inserted_count += @intFromBool(row.old == null);
            const given = self.top().?.counts().?.rows;
            try node.properties.appendSlice(arena, &.{
                .{ .label = "Tuples Inserted", .value = .{ .count = inserted_count } },
                .{ .label = "Conflicting Tuples", .value = .{ .count = given - inserted_count } },
            });
        }
    };
    _ = try self.add(.from(&NoRows.one), 1, node);
    self.top().?.stages.items[0].counts = counts;
}

/// The indexes that say what a conflict is. None if any of them can.
fn arbitersOf(
    self: *Explanation,
    table: *const TableInfo,
    clause: *const ast.OnConflictClause,
) EngineError![]const []const u8 {
    const wanted = clause.conflict_target orelse return &.{};
    var arena: ast.AstArena = .init(self.db.allocator);
    defer arena.deinit();
    var names: std.ArrayList([]const u8) = .empty;
    for (table.indexes) |*index| {
        if (!try self.db.isTarget(&arena, table, index, wanted)) continue;
        try names.append(self.arena, try self.arena.dupe(u8, index.index_name));
    }
    return names.items;
}

// ── The others ──

/// An operator of a plan above its inputs. Scans, joins and conditions tell more themselves.
pub fn describe(
    self: *Explanation,
    plan: *const PlanNode,
    rows: RowIterator,
    ops: *const OperatorChain,
) EngineError!RowIterator {
    const kind = kindOf(plan, ops) orelse return rows;
    if (!self.isNew()) return self.again(rows, kind);
    var node: Node = .{ .kind = kind };
    const input_count: usize = switch (kind) {
        .function_scan, .values_scan, .result => 0,
        .append, .set_op => 2,
        else => 1, // Also UNION, of the node that has both of its queries.
    };
    if (plan.* == .set_op) {
        // The first query gives the names to the others.
        self.outputs = self.open.items[self.open.items.len - 2].outputs;
        if (plan.set_op.op == .@"union") _ = try self.put(2, .{ .kind = .append });
    }
    try addProperties(self, &node, plan, ops);
    return self.add(rows, input_count, node);
}

/// What an operator is called, or null if it is nothing to tell.
fn kindOf(plan: *const PlanNode, ops: *const OperatorChain) ?Kind {
    return switch (plan.*) {
        .scan, .filter, .project, .join, .arrange, .shared_columns => null,
        .table_function_scan => .function_scan,
        .values_table_scan, .values => .values_scan,
        .subquery_scan => .subquery_scan,
        .limit => .limit,
        .sort => |sort| sorted: {
            const order = ops.sort.?.sorted_by orelse break :sorted .sort;
            // An index has given the rows in this order.
            if (order.item_count == sort.order_by.len) return null;
            break :sorted .incremental_sort;
        },
        .aggregate => |aggregate| if (aggregate.grouping_sets != null)
            .grouping_sets
        else if (aggregate.group_by.len == 0)
            .aggregate
        else if (ops.aggregate.?.sorted_places.len > 0) .group_aggregate else .hash_aggregate,
        .set_op => |set| if (set.op == .union_all)
            .append
        else if (set.op == .@"union") .hash_aggregate else .set_op,
        .distinct => |distinct| if (distinct.on_exprs.len > 0 or ops.groups_order != null)
            .unique
        else
            .hash_aggregate,
        .window => .window_agg,
        .unfold => .project_set,
        .empty => .result,
    };
}

fn addProperties(
    self: *Explanation,
    node: *Node,
    plan: *const PlanNode,
    ops: *const OperatorChain,
) EngineError!void {
    const arena = self.arena;
    switch (plan.*) {
        .table_function_scan => |*function| try describeFunction(self, node, function),
        .values_table_scan => |values| node.estimate = .ofValues(values.rows),
        .values => |values| node.estimate = .ofValues(values.rows),
        .subquery_scan => |scan| {
            const alias = if (scan.view == null) scan.alias else schema.ownName(scan.alias);
            node.alias = try arena.dupe(u8, alias);
        },
        .limit => |limit| node.estimate.rows = countOf(limit.limit_expr),
        .sort => |sort| {
            const keys = try arena.alloc([]const u8, sort.order_by.len);
            for (keys, sort.order_by) |*text, *item| text.* = try sortText(self, item);
            for (sort.kept_as, 0..) |name, i| {
                if (name) |slot| try self.nameSlot(slot, sort.order_by[i].expr);
            }
            try addList(self, node, "Sort Key", keys);
            if (node.kind == .incremental_sort) {
                const count = ops.sort.?.sorted_by.?.item_count;
                try addList(self, node, "Presorted Key", keys[0..count]);
            }
        },
        .aggregate => |*aggregate| try describeGroups(self, node, aggregate),
        .window => |window| for (window.funcs, window.names) |call, name| {
            try self.nameSlot(name, call);
        },
        .unfold => |unfold| for (unfold.calls, unfold.names) |*call, name| {
            try self.setSlot(name, try callText(self, call));
        },
        .set_op => |set| switch (set.op) {
            .@"union" => if (self.outputs.len > 0) {
                try addList(self, node, "Group Key", self.outputs);
            },
            .union_all => {},
            else => node.operation = switch (set.op) {
                .intersect => "Intersect",
                .intersect_all => "Intersect All",
                .except => "Except",
                else => "Except All",
            },
        },
        .distinct => |distinct| if (distinct.input.* == .project and
            node.kind == .hash_aggregate)
        {
            const columns = distinct.input.project.columns;
            const keys = try arena.alloc([]const u8, columns.len);
            for (keys, columns) |*key, *column| key.* = try keyText(self, column.expr);
            try addList(self, node, "Group Key", keys);
        },
        .empty => node.estimate = .{ .rows = 1, .width = 4, .total = 0.01 },
        else => {},
    }
}

fn describeFunction(
    self: *Explanation,
    node: *Node,
    function: *const PlanNode.TableFunctionScan,
) EngineError!void {
    const arena = self.arena;
    const name = schema.split(function.function_name);
    const is_own = if (self.db.catalog.getFunction(function.function_name)) |_| true else |_| false;
    node.relation = try arena.dupe(u8, name.own);
    node.schema = if (is_own) try arena.dupe(u8, name.schema) else "pg_catalog";
    node.alias = try arena.dupe(u8, function.alias orelse name.own);
    node.estimate = .{ .rows = 100, .width = 32, .total = 1 };
    if (!self.options.verbose) return;
    try giveFunctionColumns(self, node, function);
    try node.properties.append(arena, .{
        .label = "Function Call",
        .value = .{ .text = try callText(self, function) },
    });
}

fn giveFunctionColumns(
    self: *Explanation,
    node: *Node,
    function: *const PlanNode.TableFunctionScan,
) Allocator.Error!void {
    var names: std.ArrayList([]const u8) = .empty;
    try names.appendSlice(self.arena, function.column_names);
    if (names.items.len == 0) {
        for (function.columns) |*column| try names.append(self.arena, column.name);
    }
    if (names.items.len == 0) try names.append(self.arena, node.alias.?);
    if (function.with_ordinality and function.column_names.len < 2) {
        try names.append(self.arena, "ordinality");
    }
    try self.giveColumns(node, names.items);
}

fn describeGroups(
    self: *Explanation,
    node: *Node,
    aggregate: *const PlanNode.Aggregate,
) Allocator.Error!void {
    const arena = self.arena;
    const keys = try arena.alloc([]const u8, aggregate.group_by.len);
    for (keys, aggregate.group_by) |*key, expr| key.* = try keyText(self, expr);
    if (aggregate.grouping_sets) |sets| {
        for (sets) |places| {
            const own = try arena.alloc([]const u8, @max(1, places.len));
            own[0] = "()";
            for (own[0..places.len], places) |*key, place| key.* = keys[place];
            try addList(self, node, if (places.len == 0) "Group Key" else "Hash Key", own);
        }
    } else if (keys.len > 0) try addList(self, node, "Group Key", keys);
    node.estimate.width = @intCast(8 * (keys.len + aggregate.aggregates.len));
    for (aggregate.group_names, 0..) |name, i| {
        if (name) |slot| try self.nameSlot(slot, aggregate.group_by[i]);
    }
    for (aggregate.aggregates) |*call| {
        const alias = call.alias orelse continue;
        try self.setSlot(alias, try aggregateText(self, call));
    }
}

/// `sum(DISTINCT x) FILTER (WHERE y)`
fn aggregateText(
    self: *Explanation,
    call: *const PlanNode.AggregateExpr,
) Allocator.Error![]const u8 {
    var out: std.Io.Writer.Allocating = .init(self.arena);
    writeAggregate(self, &out.writer, call) catch return error.OutOfMemory;
    return out.written();
}

fn writeAggregate(
    self: *Explanation,
    out: *std.Io.Writer,
    call: *const PlanNode.AggregateExpr,
) std.Io.Writer.Error!void {
    const printer = self.printer(out, self.columnsAbove(null));
    if (call.func == .count_star) {
        try out.writeAll("count(*)");
    } else {
        try out.print("{t}({s}", .{ call.func, if (call.distinct) "DISTINCT " else "" });
        try printer.items(call.args);
        if (call.order_by.len > 0) {
            try out.writeAll(" ORDER BY ");
            try printer.order(call.order_by);
        }
        try out.writeAll(")");
    }
    const filter = call.filter orelse return;
    try out.writeAll(" FILTER (WHERE ");
    try printer.write(filter);
    try out.writeAll(")");
}

fn callText(
    self: *Explanation,
    call: *const PlanNode.TableFunctionScan,
) Allocator.Error![]const u8 {
    var out: std.Io.Writer.Allocating = .init(self.arena);
    const writer = &out.writer;
    writer.print("{s}(", .{schema.ownName(call.function_name)}) catch return error.OutOfMemory;
    self.printer(writer, self.columnsAbove(null)).items(call.args) catch return error.OutOfMemory;
    writer.writeAll(")") catch return error.OutOfMemory;
    return out.written();
}

fn keyText(self: *Explanation, expr: *const Expr) Allocator.Error![]const u8 {
    var out: std.Io.Writer.Allocating = .init(self.arena);
    const columns = self.columnsAbove(tableOf(self));
    self.printer(&out.writer, columns).write(expr) catch return error.OutOfMemory;
    return out.written();
}

pub fn sortText(self: *Explanation, item: *const ast.OrderByItem) Allocator.Error![]const u8 {
    var out: std.Io.Writer.Allocating = .init(self.arena);
    const columns = self.columnsAbove(tableOf(self));
    self.printer(&out.writer, columns).sortKey(item) catch return error.OutOfMemory;
    return out.written();
}

/// The table that all rows are from that the next operator gets.
fn tableOf(self: *const Explanation) ?[]const u8 {
    var node = self.top() orelse return null;
    while (true) {
        if (node.alias) |alias| return alias;
        if (node.kind.isJoin() or node.children.items.len != 1) return null;
        node = node.children.items[0].root() orelse return null;
    }
}

fn addList(
    self: *Explanation,
    node: *Node,
    label: []const u8,
    items: []const []const u8,
) Allocator.Error!void {
    try node.properties.append(self.arena, .{ .label = label, .value = .{ .list = items } });
}

fn countOf(limit: ?*const Expr) f64 {
    const expr = rewrite.bare(limit orelse return 0);
    return if (expr.* == .integer_literal) @floatFromInt(@max(1, expr.integer_literal)) else 0;
}

// ── Joins ──

/// A join of the last two operators. `keys` are the values that have to be equal.
pub fn join(
    self: *Explanation,
    rows: RowIterator,
    plan: *const PlanNode.Join,
    has_key: bool,
    found: ?*explain.Found,
) EngineError!RowIterator {
    const kind: Kind = if (has_key) .hash_join else .nested_loop;
    if (!self.isNew()) return self.again(rows, kind);
    var node: Node = .{
        .kind = kind,
        .has_key = has_key,
        .join_type = plan.join_type,
        .found = found,
    };
    if (plan.on_condition) |condition| {
        var equal: std.ArrayList(*const Expr) = .empty;
        var others: std.ArrayList(*const Expr) = .empty;
        try splitKeys(self.arena, condition, has_key, &equal, &others);
        const lists = [_]struct { []const u8, []const *const Expr }{
            .{ "Hash Cond", equal.items },
            .{ "Join Filter", others.items },
        };
        for (lists) |list| if (list[1].len > 0) try node.properties.append(self.arena, .{
            .label = list[0],
            .value = .{ .text = try self.conjunction(list[1], null) },
        });
    }
    return self.add(rows, 2, node);
}

fn splitKeys(
    arena: Allocator,
    condition: *const Expr,
    has_key: bool,
    equal: *std.ArrayList(*const Expr),
    others: *std.ArrayList(*const Expr),
) Allocator.Error!void {
    const expr = rewrite.bare(condition);
    if (expr.* == .binary_op and expr.binary_op.op == .@"and") {
        try splitKeys(arena, expr.binary_op.left, has_key, equal, others);
        return splitKeys(arena, expr.binary_op.right, has_key, equal, others);
    }
    if (expr.* == .boolean_literal and expr.boolean_literal) return;
    const is_equality = has_key and expr.* == .binary_op and expr.binary_op.op == .equal;
    try (if (is_equality) equal else others).append(arena, expr);
}

pub const Described = struct {
    rows: RowIterator,
    /// What is made for each row or each run. Null if nothing is known of it.
    part: ?*explain.Part,
};

/// The right side of a LATERAL join is made for each row of the left side.
pub fn lateral(
    self: *Explanation,
    rows: RowIterator,
    plan: *const PlanNode.Join,
    ops: *const OperatorChain,
) EngineError!Described {
    if (!self.isNew()) return again(self, rows, .nested_loop);
    var node: Node = .{ .kind = .nested_loop, .join_type = plan.join_type };
    if (plan.on_condition) |condition| {
        const text = try self.textOf(condition, null);
        if (!std.mem.eql(u8, text, "true")) try node.properties.append(self.arena, .{
            .label = "Join Filter",
            .value = .{ .text = text },
        });
    }
    return addWithPart(self, rows, node, .{ .plan = plan.right, .around = ops });
}

/// The last part of a recursion runs again and again. `working` has the rows that it reads of the
/// query itself.
pub fn recursion(
    self: *Explanation,
    rows: RowIterator,
    operation: *const PlanNode.SetOp,
    ops: *const OperatorChain,
    working: *const CommonTable,
) EngineError!Described {
    if (!self.isNew()) return again(self, rows, .recursive_union);
    const source: explain.Source = .{ .plan = operation.right, .around = ops, .own = working };
    return addWithPart(self, rows, .{ .kind = .recursive_union }, source);
}

fn addWithPart(
    self: *Explanation,
    rows: RowIterator,
    node: Node,
    source: explain.Source,
) Allocator.Error!Described {
    const part = try self.arena.create(explain.Part);
    part.* = .{};
    try self.expect(part, .{ .node = source });
    const result = try self.add(rows, 1, node);
    try self.top().?.children.append(self.arena, .{
        .plan = .{ .part = part },
        .relationship = .inner,
    });
    self.top().?.part = part;
    return .{ .rows = result, .part = part };
}

fn again(self: *Explanation, rows: RowIterator, kind: Kind) Allocator.Error!Described {
    const nodes = self.part.nodes.items;
    const node = if (self.next_node < nodes.len) nodes[self.next_node] else null;
    const part = if (node) |own| own.part else null;
    return .{ .rows = try self.again(rows, kind), .part = part };
}

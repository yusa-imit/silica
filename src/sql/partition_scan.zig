//! Reads a partitioned table: the rows of its partitions, one partition after another. Those that
//! can have no row for the condition of the statement are left out, and each of the others uses its
//! own indexes. The plan has one scan of the table. The operators of the partitions are made here,
//! once the values of the condition are known.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const TableInfo = @import("catalog.zig").TableInfo;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const OperatorChain = engine.OperatorChain;
const executor = @import("executor.zig");
const ExecError = executor.ExecError;
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const SortOp = executor.SortOp;
const Value = executor.Value;
const explain_plan = @import("explain_plan.zig");
const Hint = @import("index_join.zig").Hint;
const Condition = @import("index_lookup.zig").Condition;
const index_search = @import("index_search.zig");
const partition = @import("partition.zig");
const Partition = partition.Partition;
const partition_bound = @import("partition_bound.zig");
const partition_hash = @import("partition_hash.zig");
const PlanNode = @import("planner.zig").PlanNode;
const policy = @import("policy.zig");
const rewrite = @import("rewrite.zig");
const sort_key = @import("sort_key.zig");
const table_index = @import("table_index.zig");
const Span = table_index.Span;
const value_key = @import("value_key.zig");

// ── Which partitions ──

/// The names of the partitions that have rows themselves and can have some that a condition wants,
/// in the order of what they take. The arena of the condition owns the result.
pub fn choose(condition: *const Condition) EngineError![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    try addChosen(condition, &names);
    return names.items;
}

fn addChosen(condition: *const Condition, names: *std.ArrayList([]const u8)) EngineError!void {
    const db = condition.db;
    const arena = condition.arena.allocator();
    for (condition.parts) |part| if (db.isNever(part)) return;
    const partitions = partition.list(&db.catalog, arena, condition.table.name) catch |err|
        return Database.catalogError(err);
    const wanted = try arena.alloc(bool, partitions.len);
    @memset(wanted, true);
    if (condition.table.partitioning.?.strategy == .hash)
        try chooseByHash(condition, partitions, wanted)
    else
        try chooseBySpan(condition, partitions, wanted);
    for (partitions, wanted) |*own, is_wanted| {
        if (!is_wanted) continue;
        if (!own.is_divided) {
            try names.append(arena, own.name);
            continue;
        }
        const table = try db.openTable(own.name);
        defer table.deinit(db.allocator);
        // It has the same columns at the same places.
        var inner = condition.*;
        inner.table = &table;
        try addChosen(&inner, names);
    }
}

fn chooseBySpan(
    condition: *const Condition,
    partitions: []const Partition,
    wanted: []bool,
) EngineError!void {
    const arena = condition.arena.allocator();
    const partitioning = &condition.table.partitioning.?;
    const spans = try index_search.spansOfKey(condition, partitioning) orelse return;
    var others: std.ArrayList(Span) = .empty;
    for (partitions, wanted) |*own, *is_wanted| {
        if (own.bound == .default) continue;
        const taken = own.bound.keys.spans;
        is_wanted.* = partition_bound.overlap(spans, taken);
        try others.appendSlice(arena, taken);
    }
    if (partitions.len == 0) return;
    const last = partitions.len - 1;
    if (partitions[last].bound != .default) return;
    if (partitioning.strategy == .range and try canHaveNull(condition, spans)) return;
    wanted[last] = !covers(table_index.joinSpans(others.items), spans);
}

/// Whether a row with a NULL in its key can be in some spans. No range takes such a row.
fn canHaveNull(condition: *const Condition, spans: []const Span) Allocator.Error!bool {
    const table = condition.table;
    const key = &table.partitioning.?.key;
    const has_null = for (0..key.columnCount()) |i| {
        const part = key.partAt(i);
        if (part != .column or !table.columns[part.column].flags.not_null) break true;
    } else false;
    if (!has_null) return false;
    if (key.columnCount() > 1) return true;
    const null_key = try value_key.ofRow(condition.arena.allocator(), &.{.null_value});
    return for (spans) |span| {
        if (span.has(null_key)) break true;
    } else false;
}

/// Whether each of `spans` is in one of `others`. Both have the order of their keys, and there is
/// a gap between any two of `others`.
fn covers(others: []const Span, spans: []const Span) bool {
    var i: usize = 0;
    return for (spans) |span| {
        while (i < others.len) : (i += 1) {
            const high = others[i].high orelse break;
            if (std.mem.order(u8, high, span.low) == .gt) break;
        }
        if (i == others.len) break false;
        if (std.mem.order(u8, others[i].low, span.low) == .gt) break false;
        const other_high = others[i].high orelse continue;
        const high = span.high orelse break false;
        if (std.mem.order(u8, high, other_high) == .gt) break false;
    } else true;
}

/// A hash says nothing before all of its values are known.
fn chooseByHash(
    condition: *const Condition,
    partitions: []const Partition,
    wanted: []bool,
) EngineError!void {
    const row_count_max = 1000;
    const arena = condition.arena.allocator();
    const partitioning = &condition.table.partitioning.?;
    const lists = try arena.alloc([]const Value, partitioning.key.columnCount());
    var row_count: usize = 1;
    for (lists, 0..) |*list, place| {
        list.* = try index_search.valuesOfKey(condition, partitioning, place) orelse return;
        row_count *|= list.len;
        if (row_count > row_count_max) return;
    }
    @memset(wanted, false);
    const values = try arena.alloc(Value, lists.len);
    for (0..row_count) |number| {
        var rest = number;
        for (values, lists) |*value, list| {
            value.* = list[rest % list.len];
            rest /= list.len;
        }
        const hash = try partition_hash.ofRow(arena, values);
        for (partitions, wanted) |*own, *is_wanted| {
            if (hash % own.bound.hash.modulus == own.bound.hash.remainder) is_wanted.* = true;
        }
    }
}

// ── The scan of a statement ──

/// The partitions that a scan of a partitioned table reads.
const Choice = struct {
    leaves: []const Leaf,
    /// Whether the values of a join have left some out.
    uses_hint: bool = false,

    const Leaf = struct {
        name: []const u8,
        /// Whether it can have rows for the values that are known now. EXPLAIN shows it anyway,
        /// because it can have some for others.
        is_read: bool = true,
    };
};

const Asked = struct {
    scan: PlanNode.Scan,
    predicate: ?*const Expr,
    ops: *const OperatorChain,

    fn choice(self: *const Asked, db: *Database, arena: *ast.AstArena) EngineError!Choice {
        const table = try db.openTable(self.scan.table);
        defer table.deinit(db.allocator);
        var condition = try self.read(db, arena, &table, .search);
        const listed = condition.listed;
        condition.runs_lists = condition.hasLists();
        if (condition.runs_lists) condition.row_count = try db.guessRowCount(&table);
        const names = try choose(&condition);
        condition.listed = &.{};
        const own_names = if (listed.len > 0) try choose(&condition) else names;
        const explanation = db.explanation;
        const shown = if (explanation != null) shown: {
            const certain = try self.read(db, arena, &table, .certain);
            break :shown try choose(&certain);
        } else names;
        const leaves = try arena.allocator().alloc(Choice.Leaf, shown.len);
        const reads_all = explanation != null and explanation.?.isDry();
        var count: usize = 0;
        for (leaves, shown) |*leaf, name| {
            // Both lists have the same order.
            const is_read = count < names.len and std.mem.eql(u8, names[count], name);
            leaf.* = .{ .name = name, .is_read = is_read or reads_all };
            count += @intFromBool(is_read);
        }
        assert(count == names.len or reads_all);
        return .{ .leaves = leaves, .uses_hint = names.len < own_names.len };
    }

    fn read(
        self: *const Asked,
        db: *Database,
        arena: *ast.AstArena,
        table: *const TableInfo,
        use: Condition.Use,
    ) EngineError!Condition {
        const name = self.scan.name();
        var own: Condition =
            try .readFor(db, arena, table, name, self.predicate, self.ops.outer_row, use);
        if (try policy.holdsFor(db, self.scan.table)) {
            const rule = try policy.condition(db, arena, self.scan.table, .select, .existing);
            try own.addRules(&.{rule.?}, null);
        }
        if (use == .search) {
            own.listed = try Hint.columnsOf(self.ops.hint, arena.allocator(), table, name);
        }
        return own;
    }
};

/// The scan of one partition for that of the table.
fn leafScan(scan: PlanNode.Scan, name: []const u8, number: u32) PlanNode.Scan {
    var own = scan;
    own.table = name;
    own.alias = scan.name();
    own.is_partitioned = false;
    own.root = scan.table;
    own.number = number;
    return own;
}

fn nodeOf(
    arena: *ast.AstArena,
    scan: PlanNode.Scan,
    predicate: ?*const Expr,
) Allocator.Error!*const PlanNode {
    const own = try arena.create(PlanNode, .{ .scan = scan });
    const expr = predicate orelse return own;
    return arena.create(PlanNode, .{ .filter = .{ .input = own, .predicate = expr } });
}

/// The rows of a partitioned table that a condition is true for.
pub fn open(
    db: *Database,
    scan: PlanNode.Scan,
    predicate: ?*const Expr,
    ops: *OperatorChain,
) EngineError!RowIterator {
    assert(scan.is_partitioned and ops.append == null);
    const op: *AppendOp = try .create(db, scan);
    ops.append = op;
    errdefer op.close();
    const arena = &op.arena;
    const asked: Asked = .{ .scan = scan, .predicate = predicate, .ops = ops };
    const choice = try asked.choice(db, arena);
    var use: HintUse = .{ .hint = ops.hint };
    for (choice.leaves, 1..) |leaf, i| {
        const is_alone = choice.leaves.len == 1 and scan.command == null;
        const number: u32 = if (is_alone) 0 else @intCast(i);
        const own = leafScan(scan, leaf.name, number);
        const below = try db.childChain(ops);
        below.hint = ops.hint;
        use.begin();
        const node = try nodeOf(arena, own, predicate);
        const rows = try db.buildIterator(node, below);
        errdefer rows.close();
        if (leaf.is_read) {
            try use.end(db, leaf.name);
            try op.inputs.append(arena.allocator(), rows);
        } else rows.close();
    }
    use.settle(choice.uses_hint);
    const explanation = db.explanation orelse return op.iterator();
    return explain_plan.describeAppend(explanation, op.iterator(), choice.leaves.len);
}

/// Adds up what the partitions tell the join around them about the values that it looks for.
const HintUse = struct {
    hint: ?*Hint,
    is_used: bool = false,
    row_count: f64 = 0,

    fn begin(self: *const HintUse) void {
        const hint = self.hint orelse return;
        hint.is_used = false;
        hint.row_count = 0;
    }

    fn end(self: *HintUse, db: *Database, leaf: []const u8) EngineError!void {
        const hint = self.hint orelse return;
        if (hint.is_used) {
            self.is_used = true;
            self.row_count += hint.row_count;
            return;
        }
        // All of its rows are read.
        const table = try db.openTable(leaf);
        defer table.deinit(db.allocator);
        self.row_count += try db.guessRowCount(&table);
    }

    fn settle(self: *const HintUse, is_chosen: bool) void {
        const hint = self.hint orelse return;
        hint.is_used = self.is_used or is_chosen;
        hint.row_count = self.row_count;
    }
};

pub const Ordered = struct {
    rows: RowIterator,
    /// How many of the first items the rows have the order of. The others can be about the tables
    /// that they are joined with.
    item_count: usize,
};

/// The rows of a partitioned table in the order of `items`, if the partitions have indexes for it.
/// As `Database.buildOrderedRows`.
pub fn openOrdered(
    db: *Database,
    scan: PlanNode.Scan,
    predicate: ?*const Expr,
    items: []const ast.OrderByItem,
    row_goal: u64,
    wanted: index_search.Wanted,
    ops: *OperatorChain,
) EngineError!?Ordered {
    const op: *MergeOp = try .create(db, scan);
    ops.merge = op;
    errdefer op.close();
    const arena = &op.arena;
    const asked: Asked = .{ .scan = scan, .predicate = predicate, .ops = ops };
    const own_items = items[0 .. try orderedCount(db, &asked, items, wanted) orelse return null];
    op.items = own_items;
    const choice = try asked.choice(db, arena);
    for (choice.leaves, 1..) |leaf, i| {
        const number: u32 = if (choice.leaves.len == 1) 0 else @intCast(i);
        const node = try nodeOf(arena, leafScan(scan, leaf.name, number), predicate);
        const below = try db.childChain(ops);
        const rows = try openSorted(db, arena, node, own_items, row_goal, wanted, below);
        errdefer rows.close();
        if (leaf.is_read) try op.inputs.append(arena.allocator(), rows) else rows.close();
    }
    const count = choice.leaves.len;
    const rows = if (db.explanation) |explanation|
        try explain_plan.describeMerge(explanation, op.iterator(), count, own_items)
    else
        op.iterator();
    return .{ .rows = rows, .item_count = own_items.len };
}

/// How many of the first items read nothing but the table, or null if no index has their order.
fn orderedCount(
    db: *Database,
    asked: *const Asked,
    items: []const ast.OrderByItem,
    wanted: index_search.Wanted,
) EngineError!?usize {
    var arena: ast.AstArena = .init(db.allocator);
    defer arena.deinit();
    const table = try db.openTable(asked.scan.table);
    defer table.deinit(db.allocator);
    const condition = try asked.read(db, &arena, &table, .search);
    const count = for (items, 0..) |*item, i| {
        if (rewrite.any(ReadsOther{ .condition = &condition }, *const Expr, item.expr)) break i;
    } else items.len;
    return if (try index_search.hasOrder(&condition, items[0..count], wanted)) count else null;
}

/// Finds a column that is not one of the table.
const ReadsOther = struct {
    condition: *const Condition,

    pub const enters_queries = true;

    pub fn holds(self: ReadsOther, expr: *const Expr) ?bool {
        if (expr.* != .column_ref) return null;
        return self.condition.placeOf(expr) == null;
    }
};

/// The rows of one partition in the order of `items`. All of them: `row_goal` is only a guess if the
/// rows are for a join or for groups, and then more are needed at times.
fn openSorted(
    db: *Database,
    arena: *ast.AstArena,
    node: *const PlanNode,
    items: []const ast.OrderByItem,
    row_goal: u64,
    wanted: index_search.Wanted,
    ops: *OperatorChain,
) EngineError!RowIterator {
    const ordered = try db.buildOrderedRows(node, items, row_goal, wanted, ops);
    const input = if (ordered) |own| own.rows else rows: {
        if (wanted == .all) break :rows try db.buildIterator(node, ops);
        const has_value = try arena.create(Expr, .{
            .is_null = .{ .expr = items[0].expr, .negated = true },
        });
        const filter: PlanNode = .{ .filter = .{ .input = node, .predicate = has_value } };
        break :rows try db.buildIterator(try arena.create(PlanNode, filter), ops);
    };
    const op = db.allocator.create(SortOp) catch |err| {
        input.close();
        return err;
    };
    op.* = .init(db.io, db.allocator, input, items);
    op.catalog = &db.catalog;
    if (ordered) |own| op.sorted_by = own.sorted_by;
    ops.sort = op;
    const explanation = db.explanation orelse return op.iterator();
    const sort: PlanNode = .{ .sort = .{ .input = node, .order_by = items } };
    return explain_plan.describe(explanation, &sort, op.iterator(), ops);
}

/// As `Database.guessScannedCount`, for all partitions that the scan would read.
pub fn guessScannedCount(
    db: *Database,
    scan: PlanNode.Scan,
    predicate: ?*const Expr,
    ops: *const OperatorChain,
) EngineError!f64 {
    var arena: ast.AstArena = .init(db.allocator);
    defer arena.deinit();
    const asked: Asked = .{ .scan = scan, .predicate = predicate, .ops = ops };
    const choice = try asked.choice(db, &arena);
    var count: f64 = 0;
    for (choice.leaves) |leaf| {
        const own = leafScan(scan, leaf.name, 0);
        count += try db.guessScannedCount(own, predicate, ops);
    }
    return count;
}

// ── Operators ──

/// Gives the rows of its inputs, one input after another.
pub const AppendOp = struct {
    /// Has the plan of the inputs.
    arena: ast.AstArena,
    /// The columns, also if there is no input.
    names: []const []const u8,
    inputs: std.ArrayList(RowIterator) = .empty,
    place: usize = 0,

    /// `destroy` comes after the operators of the inputs are gone.
    fn create(db: *Database, scan: PlanNode.Scan) EngineError!*AppendOp {
        const op = try db.allocator.create(AppendOp);
        op.* = .{ .arena = .init(db.allocator), .names = &.{} };
        errdefer op.destroy(db.allocator);
        op.names = try namesOf(db, op.arena.allocator(), scan);
        return op;
    }

    pub fn destroy(self: *AppendOp, gpa: Allocator) void {
        self.arena.deinit();
        gpa.destroy(self);
    }

    fn iterator(self: *AppendOp) RowIterator {
        return .from(self);
    }

    pub fn next(self: *AppendOp) ExecError!?Row {
        while (self.place < self.inputs.items.len) : (self.place += 1) {
            if (try self.inputs.items[self.place].next()) |row| return row;
        }
        return null;
    }

    pub fn lend(self: *AppendOp) ExecError!?Row {
        while (self.place < self.inputs.items.len) : (self.place += 1) {
            if (try self.inputs.items[self.place].lend()) |row| return row;
        }
        return null;
    }

    pub fn close(self: *AppendOp) void {
        for (self.inputs.items) |input| input.close();
        self.inputs.clearRetainingCapacity();
    }

    pub fn columns(self: *AppendOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return gpa.dupe([]const u8, self.names);
    }
};

/// Gives the rows of its inputs in the order of ORDER BY, which each of them has already.
pub const MergeOp = struct {
    db: *Database,
    /// Has the plan of the inputs.
    arena: ast.AstArena,
    names: []const []const u8,
    items: []const ast.OrderByItem = &.{},
    inputs: std.ArrayList(RowIterator) = .empty,
    /// The next row of each input that has one, the first one last.
    heads: std.ArrayList(Head) = .empty,
    is_started: bool = false,

    const Head = struct { input: usize, row: Row, keys: []Value };

    fn create(
        db: *Database,
        scan: PlanNode.Scan,
    ) EngineError!*MergeOp {
        const op = try db.allocator.create(MergeOp);
        op.* = .{ .db = db, .arena = .init(db.allocator), .names = &.{} };
        errdefer op.destroy(db.allocator);
        op.names = try namesOf(db, op.arena.allocator(), scan);
        return op;
    }

    pub fn destroy(self: *MergeOp, gpa: Allocator) void {
        self.arena.deinit();
        gpa.destroy(self);
    }

    fn iterator(self: *MergeOp) RowIterator {
        return .from(self);
    }

    pub fn next(self: *MergeOp) ExecError!?Row {
        if (!self.is_started) {
            self.is_started = true;
            try self.heads.ensureTotalCapacity(self.arena.allocator(), self.inputs.items.len);
            for (0..self.inputs.items.len) |input| try self.read(input);
        }
        const head = self.heads.pop() orelse return null;
        sort_key.freeValues(self.db.allocator, head.keys);
        var row = head.row;
        errdefer row.deinit();
        try self.read(head.input);
        return row;
    }

    fn read(self: *MergeOp, input: usize) ExecError!void {
        var row = try self.inputs.items[input].next() orelse return;
        errdefer row.deinit();
        const evaluator: sort_key.Evaluator = .{
            .io = self.db.io,
            .gpa = self.db.allocator,
            .catalog = &self.db.catalog,
        };
        const head: Head =
            .{ .input = input, .row = row, .keys = try evaluator.evalKeys(self.items, &row) };
        var low: usize = 0;
        var high = self.heads.items.len;
        while (low < high) {
            const middle = low + (high - low) / 2;
            if (self.comesBefore(&head, &self.heads.items[middle])) {
                low = middle + 1;
            } else high = middle;
        }
        self.heads.insertAssumeCapacity(low, head);
    }

    fn comesBefore(self: *const MergeOp, a: *const Head, b: *const Head) bool {
        return switch (sort_key.compareAll(self.items, a.keys, b.keys)) {
            .lt => true,
            .gt => false,
            .eq => a.input < b.input,
        };
    }

    pub fn close(self: *MergeOp) void {
        for (self.heads.items) |*head| {
            sort_key.freeValues(self.db.allocator, head.keys);
            head.row.deinit();
        }
        self.heads.clearRetainingCapacity();
        for (self.inputs.items) |input| input.close();
        self.inputs.clearRetainingCapacity();
    }

    pub fn columns(self: *MergeOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return gpa.dupe([]const u8, self.names);
    }
};

fn namesOf(
    db: *Database,
    arena: Allocator,
    scan: PlanNode.Scan,
) EngineError![]const []const u8 {
    if (scan.command != null) {
        const names = try arena.alloc([]const u8, scan.columns.len);
        for (names, scan.columns) |*name, column| {
            name.* = try executor.qualifiedName(arena, scan.name(), column.column);
        }
        return names;
    }
    const table = try db.openTable(scan.table);
    defer table.deinit(db.allocator);
    return db.scannedNames(arena, scan, table.columns);
}

test "whether spans are in others" {
    const others = [_]Span{ .{ .low = "b", .high = "d" }, .{ .low = "f", .high = null } };
    for ([_]struct { Span, bool }{
        .{ .{ .low = "b", .high = "c" }, true },
        .{ .{ .low = "b", .high = "d" }, true },
        .{ .{ .low = "a", .high = "c" }, false },
        .{ .{ .low = "c", .high = "e" }, false },
        .{ .{ .low = "d", .high = "e" }, false },
        .{ .{ .low = "g", .high = null }, true },
        .{ .{ .low = "c", .high = null }, false },
    }) |case| {
        const span, const is_covered = case;
        try std.testing.expectEqual(is_covered, covers(&others, &.{span}));
    }
    try std.testing.expect(covers(&.{}, &.{}));
    try std.testing.expect(covers(&others, &.{
        .{ .low = "b", .high = "c" },
        .{ .low = "c\x01", .high = "d" },
        .{ .low = "x", .high = "y" },
    }));
}

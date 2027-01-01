//! Answers a query inside an expression for many rows at once.
//!
//! `(SELECT count(*) FROM comments WHERE post_id = posts.id)` runs for each post. After some posts,
//! it is faster to count the comments of all of them in one go, and then to look up each post. The
//! same holds for EXISTS and for a query that takes a value out of a row.
//!
//! Nobody knows how many rows there will be. So a query runs row by row until this has taken about
//! as long as to read its tables once: what comes then never takes much more than twice the time
//! that the better way would have taken from the start.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const CommonTable = @import("with_query.zig").CommonTable;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const explain = @import("explain.zig");
const Rest = @import("group_rest.zig").Rest;
const EvalError = executor.EvalError;
const planner = @import("planner.zig");
const push_down = @import("push_down.zig");
const query_once = @import("query_once.zig");
const rewrite = @import("rewrite.zig");
const Row = executor.Row;
const row_store = @import("row_store.zig");
const select_plan = @import("select_plan.zig");
const Value = executor.Value;
const with_inline = @import("with_inline.zig");

/// What the expression around the query wants of it.
pub const Kind = enum { exists, value };

/// How many rows of a scan one run costs that finds its rows through an index.
const indexed_cost = 50;
/// What the runs have to cost before anybody thinks about another way.
const cost_min = 1000;
/// With more memory than this for the answers, the rows go on one by one.
const memory_max = 64 << 20;
/// How many rows of groups nobody minds.
const looked_min = 10_000;

/// What is known of a query, from one row to the next.
pub const State = struct {
    /// What its runs have cost so far, in rows of a scan.
    cost: f64 = 0,
    /// How many of them have read a whole table.
    scan_count: f64 = 0,
    /// `Database.index_scan_count` before the last run.
    index_scan_count: u64 = 0,
    way: union(enum) { open, row_by_row, planned: *Groups, ready: *Groups } = .open,

    pub fn deinit(self: *State) void {
        switch (self.way) {
            .open, .row_by_row => {},
            .planned, .ready => |groups| groups.destroy(),
        }
        self.* = undefined;
    }

    fn giveUp(self: *State) void {
        self.deinit();
        self.* = .{ .way = .row_by_row };
    }
};

/// The answer of `query` for `row`, or null if it has to run. `entry` owns it.
pub fn find(
    db: *Database,
    entry: *query_once.Entry,
    query: *const ast.SelectStmt,
    kind: Kind,
    row: *const Row,
) EvalError!?Value {
    const state = &entry.grouped;
    if (state.way == .row_by_row) return null;
    if (state.way != .ready and !try prepare(db, entry, query, kind, row)) {
        state.index_scan_count = db.index_scan_count;
        return null;
    }
    const groups = state.way.ready;
    const found = try groups.find(db, row);
    if (state.scan_count == 0 and groups.isSlow()) {
        state.giveUp();
        return null;
    }
    return switch (found) {
        .value => |value| value,
        .none => groups.without_rows,
        // Another comparison than the usual one, or an error that belongs to the row.
        .unknown => unknown: {
            state.giveUp();
            break :unknown null;
        },
    };
}

/// Takes down what the run for a row has cost, and its answer.
pub fn note(db: *const Database, state: *State, value: Value) Allocator.Error!void {
    switch (state.way) {
        .row_by_row => {},
        .open, .planned => if (db.index_scan_count > state.index_scan_count) {
            state.cost += indexed_cost;
        } else {
            state.scan_count += 1;
        },
        // `find` had none, so the row has no others in its group.
        .ready => |groups| if (groups.without_rows == null) {
            groups.without_rows = try value.dupe(groups.arena.allocator());
        },
    }
}

/// Values that an index can look for, instead of an EXISTS for each row.
pub const List = struct {
    /// Gives the values, and the others with which the query compares.
    query: *const ast.SelectStmt,
    /// What is equal to one of them if EXISTS is true.
    column: *const Expr,
    groups: *Groups,
    /// Which of the values of a group are meant.
    place: usize,

    /// Null if the rows go on one by one. `arena` owns the result.
    pub fn values(
        self: *const List,
        db: *Database,
        arena: Allocator,
        run: *query_once.Run,
        /// The query as the statement has it.
        query: *const ast.SelectStmt,
    ) EvalError!?[]const Value {
        const state = &run.entry.grouped;
        if (state.way == .planned) {
            // `run.row` would take note of what the query reads, and `fill` has to.
            const row = run.row.outer.?; // SAFETY: `Run.start` has set it
            if (!try fill(db, state, row, .{ .query = query, .form = .list })) return null;
            // It has a condition for that.
            run.entry.reads_row = true;
        }
        const groups = self.groups.groups.items;
        const result = try arena.alloc(Value, groups.len);
        for (result, groups) |*value, *group| value.* = group.key[self.place];
        return result;
    }
};

/// The list of an EXISTS that is true for no other values of the expression that `side` means. Null
/// if there is none, or if it costs more than to ask for each of about `row_count` rows.
pub fn listFor(
    db: *Database,
    run: *query_once.Run,
    query: *const ast.SelectStmt,
    row: *const Row,
    side: anytype,
    row_count: f64,
) EvalError!?List {
    if (run.results == null or row_count * indexed_cost < cost_min) return null;
    const state = &run.entry.grouped;
    if (state.way == .open) try plan(db, state, query, .exists, row);
    const groups = switch (state.way) {
        .open, .row_by_row => return null,
        .planned, .ready => |own| own,
    };
    if (state.way == .planned and row_count * indexed_cost < groups.cost) return null;
    const place = for (groups.outer, 0..) |expr, i| {
        if (side.is(expr)) break i;
    } else return null;
    return .{
        .query = &groups.query,
        .column = groups.outer[place],
        .groups = groups,
        .place = place,
    };
}

/// Makes the query for all rows, or lets them go on one by one if there is none.
fn plan(
    db: *Database,
    state: *State,
    query: *const ast.SelectStmt,
    kind: Kind,
    row: *const Row,
) EvalError!void {
    assert(state.way == .open);
    state.way = .row_by_row;
    const detail = db.detail;
    defer db.detail = detail;
    const groups = Groups.create(db, query, kind, row) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => null,
    };
    if (groups) |own| state.way = .{ .planned = own };
}

/// Computes all answers. False if they cannot be looked up.
fn fill(db: *Database, state: *State, row: *const Row, way: explain.Way) EvalError!bool {
    const groups = state.way.planned;
    const detail = db.detail;
    defer db.detail = detail;
    const is_ready = groups.fill(db, row, way) catch |err| switch (err) {
        error.OutOfMemory, error.Stopped => return err,
        else => false,
    };
    if (is_ready) state.way = .{ .ready = groups } else state.giveUp();
    return is_ready;
}

/// Whether the answers are ready.
fn prepare(
    db: *Database,
    entry: *query_once.Entry,
    query: *const ast.SelectStmt,
    kind: Kind,
    row: *const Row,
) EvalError!bool {
    const state = &entry.grouped;
    if (state.cost < cost_min and state.scan_count == 0) return false;
    if (state.way == .open) try plan(db, state, query, kind, row);
    if (state.way == .row_by_row) return false;
    if (state.cost < state.way.planned.cost * (1 - state.scan_count)) return false;
    // EXPLAIN shows the query as it runs for one row.
    const scope = db.explainPart(null);
    defer db.leavePart(&scope);
    return fill(db, state, row, .{ .query = query });
}

/// The answers of a query for all rows that can come, by what these have in the conditions
/// `inner = outer`.
const Groups = struct {
    gpa: Allocator,
    arena: ast.AstArena,
    /// The values of the row that the query compares with.
    outer: []const *const Expr,
    /// Gives the values that they are compared with, and then the answer.
    query: ast.SelectStmt,
    kind: Kind,
    /// How many rows of a scan it costs to compute all answers.
    cost: f64 = 0,
    /// By the hashes of their keys.
    places: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    groups: std.ArrayList(Group) = .empty,
    /// The one of the last row that was added.
    last: u32 = 0,
    /// The answer for a row whose values are nowhere in the tables, once it is known.
    without_rows: ?Value = null,
    /// The other conditions of an EXISTS that read the row around it.
    rest: ?Rest = null,
    /// How many rows have asked, and how many rows of groups `rest` has looked at for them.
    find_count: f64 = 0,
    looked_count: f64 = 0,
    lists: row_store.ValueLists = .{},
    /// How many rows were added.
    row_count: usize = 0,

    const Group = struct {
        key: []const Value,
        /// Null if there are several, which is an error for a row that asks for them.
        value: ?Value,
        /// The last of its rows in `rest`.
        last_row: ?u32 = null,
    };

    const Found = union(enum) { value: Value, none, unknown };

    /// Adding up the memory takes as long as adding some rows.
    const rows_per_look = 64;
    /// So many values of a key are looked up without a copy of them.
    const quick_max = 4;

    /// Null if the query is none that this is for.
    fn create(
        db: *Database,
        query: *const ast.SelectStmt,
        kind: Kind,
        row: *const Row,
    ) !?*Groups {
        const self = try db.allocator.create(Groups);
        self.* = .{
            .gpa = db.allocator,
            .arena = .init(db.allocator),
            .outer = &.{},
            .query = query.*,
            .kind = kind,
        };
        errdefer self.destroy();
        const is_grouped = try self.regroup(db, row.commonTables());
        // A name that the query has and nobody here knows is an error now.
        const key = if (is_grouped) try self.keyOf(db, row) else null;
        if (key) |values| {
            freeAll(self.gpa, values);
            const own = try db.planSubquery(self.query, row.commonTables());
            defer own.release();
            const ops: engine.OperatorChain = .{ .outer_row = row };
            self.cost = try costOf(db, own.logical.root, &ops);
            return self;
        }
        self.destroy();
        return null;
    }

    /// Whether an index that finds the rows for all conditions may well be faster: the groups have
    /// many rows for which the others are not true.
    fn isSlow(self: *const Groups) bool {
        return self.looked_count > indexed_cost * self.find_count + looked_min;
    }

    fn destroy(self: *Groups) void {
        if (self.rest) |*rest| rest.deinit();
        self.places.deinit(self.gpa);
        self.groups.deinit(self.gpa);
        self.arena.deinit();
        self.gpa.destroy(self);
    }

    /// Makes the query for all rows out of the one for a row. False if there is none.
    fn regroup(self: *Groups, db: *Database, common: ?*const CommonTable) !bool {
        const query = &self.query;
        if (query.with.queries.len > 0 or query.set_operation != null or
            query.locking_clauses.len > 0 or query.grouping_sets != null or
            query.group_by.len > 0 or query.having != null or query.offset != null or
            query.distinct or query.with_ties or query.from == null) return false;
        if (with_inline.canChange(query)) return false;
        const inner = try self.cutWhere(db, common) orelse return false;

        const arena = self.arena.allocator();
        var columns: std.ArrayList(ast.ResultColumn) = .empty;
        for (inner) |expr| try columns.append(arena, .{ .expr = .{ .value = expr } });
        if (self.rest) |*rest| {
            for (rest.inner) |expr| try columns.append(arena, .{ .expr = .{ .value = expr } });
        }
        if (self.kind == .exists) {
            for (query.columns) |column| if (column == .expr) {
                // Such a query has another number of rows than its tables.
                if (select_plan.contains(.aggregate, column.expr.value)) return false;
                if (select_plan.contains(.set, column.expr.value)) return false;
            };
            if (query.limit) |limit| if (!select_plan.isOneOrMore(limit)) return false;
            query.order_by = &.{};
            query.limit = null;
            self.without_rows = .{ .boolean = false };
        } else {
            if (query.columns.len != 1 or query.columns[0] != .expr) return false;
            const output = query.columns[0].expr.value;
            if (select_plan.contains(.window, output)) return false;
            if (select_plan.contains(.set, output)) return false;
            try columns.append(arena, .{ .expr = .{ .value = output } });
            if (select_plan.contains(.aggregate, output)) {
                if (query.limit != null) return false;
                query.group_by = inner;
                query.order_by = &.{};
            } else {
                self.without_rows = .null_value;
                if (!try self.takeFirst(inner)) return false;
            }
        }
        query.columns = columns.items;
        return true;
    }

    /// Lets `ORDER BY ... LIMIT 1` hold for each group. False if the query has another LIMIT.
    fn takeFirst(self: *Groups, inner: []const *const Expr) Allocator.Error!bool {
        const query = &self.query;
        const limit = query.limit orelse {
            query.order_by = &.{};
            return true;
        };
        if (rewrite.bare(limit).* != .integer_literal) return false;
        if (rewrite.bare(limit).integer_literal != 1) return false;
        const arena = self.arena.allocator();
        for (query.order_by) |*item| {
            // The number of an output, or its name.
            const expr = rewrite.bare(item.expr);
            if (expr.* == .integer_literal) return false;
            if (expr.* == .column_ref and expr.column_ref.prefix == null) return false;
        }
        const items = try arena.alloc(ast.OrderByItem, inner.len + query.order_by.len);
        for (items[0..inner.len], inner) |*item, expr| item.* = .{ .expr = expr };
        @memcpy(items[inner.len..], query.order_by);
        query.order_by = items;
        query.distinct = true;
        query.distinct_on = inner;
        query.limit = null;
        return true;
    }

    /// Takes the conditions that read the row around the query out of WHERE: `inner = outer`, and
    /// for EXISTS the others too. Null if there are none of the first kind.
    fn cutWhere(
        self: *Groups,
        db: *Database,
        common: ?*const CommonTable,
    ) !?[]const *const Expr {
        const arena = self.arena.allocator();
        const columns = try db.columnsOfFrom(&self.arena, &self.query, common);
        var parts: push_down.Parts = .empty;
        try push_down.splitParts(arena, self.query.where orelse return null, &parts);
        var inner: std.ArrayList(*const Expr) = .empty;
        var outer: std.ArrayList(*const Expr) = .empty;
        var others: std.ArrayList(*const Expr) = .empty;
        var rest: ?*const Expr = null;
        for (parts.items) |part| {
            if (tieOf(columns, part)) |tie| {
                try inner.append(arena, tie[0]);
                try outer.append(arena, tie[1]);
                continue;
            }
            const reads: Reads = .of(columns, part);
            if (reads.outer) {
                if (self.kind != .exists or reads.has_query or reads.has_field) return null;
                try others.append(arena, part);
                continue;
            }
            rest = if (rest) |before| try self.arena.create(Expr, .{ .binary_op = .{
                .left = before,
                .op = .@"and",
                .right = part,
            } }) else part;
        }
        if (inner.items.len == 0) return null;
        if (others.items.len > 0) {
            const named: InnerColumns = .{ .columns = columns };
            self.rest = try .create(self.gpa, arena, others.items, named);
        }
        self.query.where = rest;
        self.outer = outer.items;
        return inner.items;
    }

    /// The values that the query compares its own with for `row`. The caller frees them.
    fn keyOf(self: *const Groups, db: *Database, row: *const Row) EvalError![]Value {
        const values = try self.gpa.alloc(Value, self.outer.len);
        var count: usize = 0;
        errdefer {
            for (values[0..count]) |value| value.free(self.gpa);
            self.gpa.free(values);
        }
        for (values, self.outer) |*value, expr| {
            value.* = try executor.evalExpr(db.io, self.gpa, expr, row, &db.catalog);
            count += 1;
        }
        return values;
    }

    /// Runs the query for all rows. False if the answers cannot be looked up.
    fn fill(self: *Groups, db: *Database, row: *const Row, way: explain.Way) !bool {
        assert(row.is_read == null);
        var reads_row = false;
        const around: Row = .{
            .columns = &.{},
            .values = &.{},
            .allocator = Allocator.failing,
            .outer = row,
            .is_read = &reads_row,
        };
        var rows: Database.Subquery = try .open(db, way, self.query, &around, null);
        defer rows.close();
        while (try rows.lend()) |next_row| {
            var own = next_row;
            defer own.deinit();
            if (reads_row or !try self.add(own.values)) return false;
            self.row_count += 1;
            if (self.row_count % rows_per_look > 0) continue;
            if (self.arena.arena.queryCapacity() > memory_max) return false;
        }
        return !reads_row;
    }

    /// Takes a row of the query for all rows. False if the values of its key cannot be told apart
    /// by their hashes.
    fn add(self: *Groups, values: []const Value) Allocator.Error!bool {
        const key = values[0..self.outer.len];
        const others = values[self.outer.len..];
        // Nothing is equal to a NULL.
        for (key) |value| if (value == .null_value) return true;
        const count = self.groups.items.len;
        if (!try self.findGroup(key)) return false;
        const group = &self.groups.items[self.last];
        const arena = self.arena.allocator();
        switch (self.kind) {
            .exists => if (self.rest) |*rest| {
                group.last_row = try rest.add(arena, others, group.last_row);
            },
            .value => group.value = if (self.groups.items.len == count)
                null
            else
                try others[0].dupe(arena),
        }
        return true;
    }

    /// Lets `last` be the group of a key, a new one if there is none. False if the values cannot be
    /// told apart by their hashes.
    fn findGroup(self: *Groups, key: []const Value) Allocator.Error!bool {
        const groups = &self.groups;
        // An index gives the rows of a group one after the other.
        if (groups.items.len > 0 and isEqual(groups.items[self.last].key, key)) return true;
        for (key) |value| if (!query_once.isSimple(value)) return false;
        const found = try self.places.getOrPut(self.gpa, hashOf(key));
        if (found.found_existing) {
            self.last = found.value_ptr.*;
            return isEqual(groups.items[self.last].key, key);
        }
        self.last = @intCast(groups.items.len);
        found.value_ptr.* = self.last;
        const arena = self.arena.allocator();
        const own_key = try self.lists.take(arena, key.len);
        for (own_key, key) |*to, from| to.* = try from.dupe(arena);
        try groups.append(self.gpa, .{ .key = own_key, .value = .{ .boolean = true } });
        return true;
    }

    fn find(self: *Groups, db: *Database, row: *const Row) EvalError!Found {
        self.find_count += 1;
        var buffer: [quick_max]Value = undefined; // SAFETY: `quickKey` writes what it gives
        if (self.quickKey(row, &buffer)) |key| {
            const place = self.places.get(hashOf(key)) orelse return .none;
            const group = &self.groups.items[place];
            return if (isEqual(group.key, key)) self.answerOf(group, db, row) else .none;
        }
        const key = try self.keyOf(db, row);
        defer freeAll(self.gpa, key);
        for (key) |value| if (value == .null_value) return .none;
        if (self.groups.items.len == 0) return .none;
        const first = self.groups.items[0].key;
        for (key, first, self.outer) |*value, other, expr| {
            const operand: executor.Operand = .{ .value = value.*, .expr = expr };
            // It has the error for a value of another type.
            _ = executor.compareOperands(self.gpa, .equal, .{ .value = other }, operand) catch
                return .unknown;
            const own = try operand.valueBeside(self.gpa, other);
            value.free(self.gpa);
            value.* = own;
            if (!query_once.isSimple(own)) return .unknown;
        }
        const place = self.places.get(hashOf(key)) orelse return .none;
        const group = &self.groups.items[place];
        for (group.key, key) |own, other| {
            const is_equal = try executor.compareOperands(
                self.gpa,
                .equal,
                .{ .value = own },
                .{ .value = other },
            );
            if (is_equal != true) return .none;
        }
        return self.answerOf(group, db, row);
    }

    /// The key of a row if it is made of columns whose values have the types of the keys, and need
    /// no conversion. The row has its values.
    fn quickKey(self: *const Groups, row: *const Row, buffer: *[quick_max]Value) ?[]const Value {
        if (self.outer.len > quick_max or self.groups.items.len == 0) return null;
        const key = buffer[0..self.outer.len];
        for (key, self.outer, self.groups.items[0].key) |*value, expr, other| {
            value.* = executor.lentValue(row, expr) orelse return null;
            switch (value.*) {
                .integer, .text, .uuid => {},
                else => return null,
            }
            if (std.meta.activeTag(value.*) != std.meta.activeTag(other)) return null;
        }
        return key;
    }

    fn isEqual(key: []const Value, other: []const Value) bool {
        return for (key, other) |own, value| {
            if (!own.eql(value)) break false;
        } else true;
    }

    fn answerOf(
        self: *Groups,
        group: *const Group,
        db: *Database,
        row: *const Row,
    ) EvalError!Found {
        const rest = if (self.rest) |*own| own else {
            const value = group.value orelse return error.CardinalityViolation;
            return .{ .value = value };
        };
        const last = group.last_row orelse return .none;
        const detail = db.detail;
        const answer = rest.find(db, row, last) catch |err| switch (err) {
            error.OutOfMemory, error.Stopped, error.StackTooDeep => return err,
            else => {
                db.detail = detail;
                return .unknown;
            },
        };
        const found = answer orelse return .unknown;
        self.looked_count += @floatFromInt(found.row_count);
        return if (found.is_true) .{ .value = .{ .boolean = true } } else .none;
    }

    fn hashOf(key: []const Value) u64 {
        var hasher: std.hash.Wyhash = .init(0);
        for (key) |value| executor.hashValue(&hasher, value);
        return hasher.final();
    }

    fn freeAll(gpa: Allocator, values: []Value) void {
        for (values) |value| value.free(gpa);
        gpa.free(values);
    }
};

/// About how many rows of a scan it costs to read the tables of a query.
fn costOf(
    db: *Database,
    node: *const planner.PlanNode,
    ops: *const engine.OperatorChain,
) EngineError!f64 {
    switch (node.*) {
        .scan => |scan| return costOfScan(db, scan, null, ops),
        .filter => |filter| {
            if (filter.input.* != .scan) return costOf(db, filter.input, ops);
            return costOfScan(db, filter.input.scan, filter.predicate, ops);
        },
        inline .join, .set_op => |pair| {
            return try costOf(db, pair.left, ops) + try costOf(db, pair.right, ops);
        },
        inline else => |above| {
            return if (@hasField(@TypeOf(above), "input")) costOf(db, above.input, ops) else 0;
        },
    }
}

fn costOfScan(
    db: *Database,
    scan: planner.PlanNode.Scan,
    condition: ?*const Expr,
    ops: *const engine.OperatorChain,
) EngineError!f64 {
    if (scan.is_cte) return 0; // Its rows are in memory.
    return db.guessScannedCount(scan, condition, ops);
}

/// The two sides of `inner = outer`, in this order. Null for another condition.
fn tieOf(columns: []const planner.ColumnRef, part: *const Expr) ?[2]*const Expr {
    if (part.* != .binary_op or part.binary_op.op != .equal) return null;
    const left = part.binary_op.left;
    const right = part.binary_op.right;
    const of_left: Reads = .of(columns, left);
    const of_right: Reads = .of(columns, right);
    if (of_left.isOnly(.inner) and of_right.isOnly(.outer)) return .{ left, right };
    if (of_left.isOnly(.outer) and of_right.isOnly(.inner)) return .{ right, left };
    return null;
}

/// The columns of the tables that a query reads.
const InnerColumns = struct {
    columns: []const planner.ColumnRef,

    pub fn isInner(self: InnerColumns, name: ast.Name) bool {
        return for (self.columns) |column| {
            if (!std.ascii.eqlIgnoreCase(column.column, name.name)) continue;
            if (std.mem.eql(u8, name.prefix orelse break true, column.table)) break true;
        } else false;
    }
};

/// Whose columns an expression names. It does not look into the queries inside it.
const Reads = struct {
    inner: bool = false,
    outer: bool = false,
    has_query: bool = false,
    /// Whether it has a field of a row, which has a name like that of a column.
    has_field: bool = false,

    fn of(columns: []const planner.ColumnRef, expr: *const Expr) Reads {
        var result: Reads = .{};
        const reader: Reader = .{ .columns = columns, .result = &result };
        _ = rewrite.any(reader, *const Expr, expr);
        return result;
    }

    fn isOnly(self: Reads, side: enum { inner, outer }) bool {
        if (self.has_query) return false;
        return self.inner == (side == .inner) and self.outer == (side == .outer);
    }

    const Reader = struct {
        columns: []const planner.ColumnRef,
        result: *Reads,

        pub const enters_queries = true;

        pub fn holds(self: Reader, expr: *const Expr) ?bool {
            if (expr.* != .column_ref) return null;
            const name = expr.column_ref;
            const own: InnerColumns = .{ .columns = self.columns };
            if (own.isInner(name)) self.result.inner = true else self.result.outer = true;
            if (name.is_field) self.result.has_field = true;
            return false;
        }

        pub fn holdsForQuery(self: Reader, _: *const ast.SelectStmt) bool {
            self.result.has_query = true;
            return false;
        }
    };
};

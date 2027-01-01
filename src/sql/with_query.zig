//! WITH queries: their rows, and the rules for those that read themselves.
//!
//! The rows are made when something asks for them, and kept: every place that names the query reads
//! the same rows, and a LIMIT ends a recursion that has no end by itself.
//!
//! A recursion goes as in PostgreSQL. First come the rows of the part that does not name the query.
//! Then the last part runs again and again, and each time the name stands for the rows that the run
//! before gave. It is over when a run gives no rows. With UNION, a row that was there before does
//! not count.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const engine = @import("engine.zig");
const executor = @import("executor.zig");
const explain = @import("explain.zig");
const explain_plan = @import("explain_plan.zig");
const planner = @import("planner.zig");
const rewrite = @import("rewrite.zig");
const SharedNames = @import("row_names.zig").SharedNames;
const select_plan = @import("select_plan.zig");
const value_key = @import("value_key.zig");

const Database = engine.Database;
const EngineError = engine.EngineError;
const ExecError = executor.ExecError;
const Row = executor.Row;
const RowIterator = executor.RowIterator;
const Value = executor.Value;
const OperatorChain = engine.OperatorChain;

// ── Rules ──

/// Whether a query of WITH RECURSIVE names itself. If not, it is a query like all others.
pub fn readsItself(cte: *const ast.CteDefinition) bool {
    return references(cte.name, ast.CteDefinition.Body, cte.body) > 0;
}

/// What is wrong with a query that names itself, or null. These are the rules of PostgreSQL. The
/// answer to a query that breaks one would hang on the order in which the rows come.
pub fn mistake(cte: *const ast.CteDefinition) ?[]const u8 {
    const stmt = switch (cte.body) {
        .select => |select| select,
        .change => return "a query that reads itself cannot change a table",
    };
    const last = lastOperation(stmt) orelse return needs_union;
    if (last.op != .@"union" and last.op != .union_all) return needs_union;
    if (stmt.order_by.len > 0 or stmt.limit != null or stmt.offset != null or
        stmt.locking_clauses.len > 0)
    {
        return "ORDER BY, LIMIT and FOR UPDATE have no place in a query that reads itself";
    }
    const all = references(cte.name, *const ast.SelectStmt, stmt);
    const in_last = references(cte.name, *const ast.SelectStmt, last.right);
    if (all > in_last) return "a query can read itself only after its last UNION";
    if (in_last > 1) return "a query can read itself only once";
    return mistakeOfStep(cte, last.right);
}

const needs_union = "a query that reads itself has the form SELECT ... UNION [ALL] SELECT ...";

/// `step` has one reference to the query.
fn mistakeOfStep(cte: *const ast.CteDefinition, step: *const ast.SelectStmt) ?[]const u8 {
    for (step.columns) |column| {
        if (column != .expr) continue;
        if (select_plan.contains(.aggregate, column.expr.value)) return no_aggregates;
        if (!cte.trail.isEmpty() and select_plan.contains(.window, column.expr.value)) {
            return no_groups_on_trail;
        }
    }
    if (step.having != null) return no_aggregates;
    const has_groups = step.group_by.len > 0 or step.grouping_sets != null or step.distinct;
    if (!cte.trail.isEmpty() and has_groups) return no_groups_on_trail;

    const from = step.from orelse return outside_from;
    return mistakeOfTables(cte, .{ .first = from, .joins = step.joins });
}

/// As `mistakeOfStep`, for its FROM or a part of it.
fn mistakeOfTables(cte: *const ast.CteDefinition, tables: ast.JoinedTables) ?[]const u8 {
    var is_found = isIn(cte, tables.first);
    if (is_found) if (mistakeOfPlace(cte, tables.first)) |text| return text;
    for (tables.joins) |join| {
        const is_here = isIn(cte, join.table);
        if (is_here) if (mistakeOfPlace(cte, join.table)) |text| return text;
        switch (join.join_type) {
            .full => if (is_found or is_here) return no_outer_join,
            .left => if (is_here) return no_outer_join,
            .right => if (is_found) return no_outer_join,
            else => {},
        }
        is_found = is_found or is_here;
    }
    return if (is_found) null else outside_from;
}

const outside_from = "a query cannot read itself inside an expression";
const no_aggregates = "a query that reads itself cannot have an aggregate over its own rows";
const no_outer_join = "a query cannot read itself on the side of an outer join that can be NULL";
const no_groups_on_trail =
    "SEARCH and CYCLE do not go with DISTINCT, GROUP BY and window functions";

fn isIn(cte: *const ast.CteDefinition, table: *const ast.TableRef) bool {
    return references(cte.name, *const ast.TableRef, table) > 0;
}

fn mistakeOfPlace(cte: *const ast.CteDefinition, table: *const ast.TableRef) ?[]const u8 {
    return switch (table.*) {
        .subquery => |query| if (query.select.set_operation == null)
            mistakeOfStep(cte, query.select)
        else
            needs_union,
        .joined => |tables| mistakeOfTables(cte, tables),
        else => null,
    };
}

/// How many times something names a table.
pub fn references(name: []const u8, comptime T: type, value: T) usize {
    const Context = struct {
        name: []const u8,
        count: *usize,

        pub const enters_queries = true;

        pub fn holds(_: @This(), _: *const ast.Expr) ?bool {
            return null;
        }

        pub fn holdsForTable(context: @This(), table: *const ast.TableRef) ?bool {
            if (table.* != .table_name) return null;
            if (table.table_name.is_in_schema) return null;
            context.count.* += @intFromBool(std.mem.eql(u8, table.table_name.name, context.name));
            return null;
        }
    };
    var count: usize = 0;
    _ = rewrite.any(Context{ .name = name, .count = &count }, T, value);
    return count;
}

/// Whether a query reads the table or view `name`, and not a query of a WITH that has its name.
pub fn readsTable(stmt: *const ast.SelectStmt, name: []const u8) bool {
    const reads: Reads = .{ .name = name };
    return reads.holdsForQuery(stmt);
}

/// As `readsTable`, for the one place in a query or an expression whose name is this very slice.
pub fn isTable(comptime T: type, value: T, name: []const u8) bool {
    return rewrite.any(Reads{ .name = name, .is_place = true }, T, value);
}

const Reads = struct {
    name: []const u8,
    is_place: bool = false,

    pub const enters_queries = true;

    pub fn holds(_: Reads, _: *const ast.Expr) ?bool {
        return null;
    }

    pub fn holdsForTable(self: Reads, table: *const ast.TableRef) ?bool {
        if (table.* != .table_name) return null;
        const name = table.table_name.name;
        if (self.is_place) return if (name.ptr == self.name.ptr) true else null;
        return if (std.mem.eql(u8, name, self.name)) true else null;
    }

    pub fn holdsForQuery(self: Reads, query: *const ast.SelectStmt) bool {
        for (query.with.queries) |*cte| {
            if (!std.mem.eql(u8, cte.name, self.name)) continue;
            if (query.with.is_recursive) return false;
            break;
        }
        for (query.with.queries) |*cte| {
            if (rewrite.any(self, ast.CteDefinition.Body, cte.body)) return true;
            // Those behind it and the query itself mean this one.
            if (std.mem.eql(u8, cte.name, self.name)) return false;
        }
        var rest = query.*;
        rest.with = .{};
        return rewrite.any(self, ast.SelectStmt, rest);
    }
};

/// The places of the queries among `before` that change a table and give rows that `part` needs, or
/// that another query needs which it reads.
pub fn changesRead(
    arena: Allocator,
    before: []const ast.CteDefinition,
    comptime T: type,
    part: T,
) Allocator.Error![]const usize {
    const has_changes = for (before) |cte| {
        if (cte.body == .change) break true;
    } else false;
    if (!has_changes) return &.{};

    const is_read = try arena.alloc(bool, before.len);
    var count: usize = 0;
    var i = before.len;
    while (i > 0) {
        i -= 1;
        const name = before[i].name;
        is_read[i] = references(name, T, part) > 0;
        for (before[i + 1 ..], is_read[i + 1 ..]) |*later, is_later_read| {
            if (!is_later_read or is_read[i]) continue;
            is_read[i] = references(name, ast.CteDefinition.Body, later.body) > 0;
        }
        count += @intFromBool(is_read[i] and before[i].body == .change);
    }
    const places = try arena.alloc(usize, count);
    count = 0;
    for (before, is_read, 0..) |cte, is_one_read, place| {
        if (!is_one_read or cte.body != .change) continue;
        places[count] = place;
        count += 1;
    }
    return places;
}

fn lastOperation(stmt: *const ast.SelectStmt) ?*const ast.SetOperation {
    var last = stmt.set_operation orelse return null;
    while (last.right.set_operation) |next| last = next;
    return last;
}

/// The part of a query that reads itself that comes before its last UNION. It gives the columns
/// their types.
pub fn withoutStep(arena: Allocator, stmt: *const ast.SelectStmt) Allocator.Error!ast.SelectStmt {
    var copy = stmt.*;
    const operation = stmt.set_operation.?;
    if (operation.right.set_operation == null) {
        copy.set_operation = null;
        return copy;
    }
    const right = try arena.create(ast.SelectStmt);
    right.* = try withoutStep(arena, operation.right);
    const shorter = try arena.create(ast.SetOperation);
    shorter.* = operation.*;
    shorter.right = right;
    copy.set_operation = shorter;
    return copy;
}

// ── Rows ──

/// The rows of a WITH query for all places that name it.
pub const CommonTable = struct {
    gpa: Allocator,
    name: []const u8,
    /// Without the name of the table.
    columns: []const []const u8,
    types: []const planner.ValueType,
    rows: std.ArrayList([]Value) = .empty,
    /// Gives the rows that are not there yet. Null once it has no more.
    source: ?RowIterator,
    /// Whether it has the rows of the last run of a recursion.
    is_working: bool = false,
    /// The queries that the same places can name if this one has another name.
    outer: ?*const CommonTable,
    /// Is around the rows of the queries that can read this table. It has no columns. That way, the
    /// queries inside their expressions find it too.
    scope: Row,

    /// A table without rows. `given` has the names of the columns, unless WITH renames them. `ops`
    /// is the chain of the query that has the WITH.
    pub fn create(
        gpa: Allocator,
        cte: planner.CtePlan,
        given: []const []const u8,
        ops: *const OperatorChain,
    ) EngineError!*CommonTable {
        if (cte.column_names.len > given.len) return EngineError.ExecutionError;
        const names = try gpa.alloc([]const u8, given.len);
        defer gpa.free(names);
        for (names, given, 0..) |*name, column, i| {
            const is_named = i < cte.column_names.len;
            name.* = if (is_named) cte.column_names[i] else executor.bareName(column);
        }
        const types = try gpa.alloc(planner.ValueType, given.len);
        errdefer gpa.free(types);
        @memset(types, .null_type);
        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const planned = try planner.planColumns(arena_state.allocator(), cte.plan);
        for (types, 0..) |*to, i| if (i < planned.len) {
            to.* = planned[i].col_type;
        };
        const self = try gpa.create(CommonTable);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .name = cte.name,
            .columns = try dupeNames(gpa, names),
            .types = types,
            .source = null,
            .outer = ops.common,
            .scope = .{
                .columns = &.{},
                .values = &.{},
                .allocator = gpa,
                .outer = ops.outer_row,
                .common = self,
            },
        };
        return self;
    }

    /// Gives the table its rows, which now belong to it.
    pub fn give(self: *CommonTable, rows: []const []Value) Allocator.Error!void {
        assert(self.source == null and self.rows.items.len == 0);
        errdefer {
            for (rows) |values| freeValues(self.gpa, values);
            self.gpa.free(rows);
        }
        try self.rows.appendSlice(self.gpa, rows);
        self.gpa.free(rows);
    }

    pub fn destroy(self: *CommonTable) void {
        self.closeSource();
        self.clear();
        self.rows.deinit(self.gpa);
        for (self.columns) |name| self.gpa.free(name);
        self.gpa.free(self.columns);
        self.gpa.free(self.types);
        self.gpa.destroy(self);
    }

    pub fn closeSource(self: *CommonTable) void {
        if (self.source) |source| source.close();
        self.source = null;
    }

    fn clear(self: *CommonTable) void {
        for (self.rows.items) |values| freeValues(self.gpa, values);
        self.rows.clearRetainingCapacity();
    }

    pub fn find(first: ?*const CommonTable, name: []const u8) ?*CommonTable {
        var next = first;
        while (next) |table| : (next = table.outer) {
            if (std.mem.eql(u8, table.name, name)) return @constCast(table);
        }
        return null;
    }

    /// The row with this number, or null if there are not so many. The table keeps the row.
    fn row(self: *CommonTable, index: usize) ExecError!?[]const Value {
        while (index >= self.rows.items.len) {
            const source = self.source orelse return null;
            var next = try source.next() orelse {
                self.closeSource();
                return null;
            };
            defer next.deinit();
            try self.rows.ensureUnusedCapacity(self.gpa, 1);
            self.rows.appendAssumeCapacity(try dupeValues(self.gpa, next.values));
        }
        return self.rows.items[index];
    }
};

/// Reads a `CommonTable` from its first row on.
pub const CommonScanOp = struct {
    table: *CommonTable,
    /// With the name that the table has in the query.
    names: []const []const u8,
    index: usize = 0,

    pub fn create(table: *CommonTable, alias: []const u8) Allocator.Error!*CommonScanOp {
        const gpa = table.gpa;
        const names = try gpa.alloc([]const u8, table.columns.len);
        var count: usize = 0;
        errdefer {
            for (names[0..count]) |name| gpa.free(name);
            gpa.free(names);
        }
        for (names, table.columns) |*name, column| {
            name.* = try executor.qualifiedName(gpa, alias, column);
            count += 1;
        }
        const self = try gpa.create(CommonScanOp);
        self.* = .{ .table = table, .names = names };
        return self;
    }

    pub fn destroy(self: *CommonScanOp, gpa: Allocator) void {
        for (self.names) |name| gpa.free(name);
        gpa.free(self.names);
        gpa.destroy(self);
    }

    pub fn next(self: *CommonScanOp) ExecError!?Row {
        const gpa = self.table.gpa;
        const kept = try self.table.row(self.index) orelse return null;
        self.index += 1;
        const values = try dupeValues(gpa, kept);
        errdefer freeValues(gpa, values);
        const names = try self.columns(gpa);
        return .{ .columns = names, .values = values, .allocator = gpa };
    }

    pub fn close(self: *CommonScanOp) void {
        _ = self; // The table stays for others, and the chain frees this.
    }

    pub fn columns(self: *CommonScanOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return gpa.dupe([]const u8, self.names);
    }

    pub fn iterator(self: *CommonScanOp) RowIterator {
        return RowIterator.from(self);
    }
};

/// Starts to read the rows of a query that reads itself. `chain` is that of the statement around
/// it. The answer frees itself when it is closed.
pub fn openRecursion(
    db: *Database,
    chain: *OperatorChain,
    cte: planner.CtePlan,
) EngineError!RowIterator {
    assert(cte.recursive);
    const operation = switch (cte.plan.*) {
        .set_op => |operation| operation,
        else => return EngineError.PlanError,
    };
    assert(operation.op == .@"union" or operation.op == .union_all);

    const op = try db.allocator.create(RecursionOp);
    errdefer db.allocator.destroy(op);
    const part = try db.openPart(operation.left, chain, null);
    errdefer part.close();
    const columns = try part.rows.columns(db.allocator);
    defer db.allocator.free(columns);
    const working: *CommonTable = try .create(db.allocator, cte, columns, chain);
    errdefer working.destroy();
    working.is_working = true;
    op.* = .{
        .db = db,
        .chain = chain,
        .operation = operation,
        .working = working,
        .names = working.columns,
        .part = part,
    };
    if (!cte.trail.isEmpty()) {
        op.trail = try .init(db, &cte.trail, working.columns);
        op.names = op.trail.?.names;
    }
    const rows: RowIterator = .from(op);
    const explanation = db.explanation orelse return rows;
    const described = try explain_plan.recursion(explanation, rows, &operation, chain, working);
    op.step_part = described.part;
    return described.rows;
}

const RecursionOp = struct {
    db: *Database,
    chain: *OperatorChain,
    operation: planner.PlanNode.SetOp,
    /// What the name of the query stands for while the last part runs.
    working: *CommonTable,
    names: []const []const u8,
    /// The part that runs, first the one before UNION. Null between two runs.
    part: ?Database.Part,
    /// What EXPLAIN knows of the last part.
    step_part: ?*explain.Part = null,
    /// The rows that the next runs read, from `found_next` on.
    found: std.ArrayList([]Value) = .empty,
    found_next: usize = 0,
    row_count: usize = 0,
    /// The keys of all rows, for UNION.
    seen: std.StringHashMapUnmanaged(void) = .empty,
    trail: ?Trail = null,

    pub fn next(self: *RecursionOp) ExecError!?Row {
        while (self.part != null or try self.runAgain()) {
            var row = try self.part.?.rows.next() orelse {
                self.closePart();
                continue;
            };
            errdefer row.deinit();
            try executor.giveTypes(&row, self.operation.types);
            const own_count = row.values.len;
            const step = if (self.trail) |*trail| try trail.add(&row) else null;
            if (self.operation.op == .@"union" and !try self.isNew(&row)) {
                row.deinit();
                continue;
            }
            self.row_count += 1;
            if (self.row_count > self.db.recursion_rows_max) return error.RecursionTooLong;
            if (step == null or !step.?.is_repeated) {
                try self.keep(row.values[0..own_count], step);
            }
            return row;
        }
        return null;
    }

    /// Lets the last part run with the rows that are new. False if there are none.
    fn runAgain(self: *RecursionOp) ExecError!bool {
        assert(self.part == null);
        self.working.clear();
        if (self.found_next == self.found.items.len) return false;
        if (self.trail) |*trail| {
            // One row at a time, to know from which row the new ones come.
            try self.working.rows.ensureUnusedCapacity(self.db.allocator, 1);
            self.working.rows.appendAssumeCapacity(self.found.items[self.found_next]);
            trail.current = trail.steps.items[self.found_next];
            self.found_next += 1;
        } else {
            std.mem.swap(std.ArrayList([]Value), &self.working.rows, &self.found);
        }
        const scope = self.db.explainPart(self.step_part);
        defer self.db.leavePart(&scope);
        self.part = self.db.openPart(self.operation.right, self.chain, self.working) catch |err|
            return Database.subqueryError(err);
        return true;
    }

    fn isNew(self: *RecursionOp, row: *const Row) Allocator.Error!bool {
        const gpa = self.db.allocator;
        const key = try value_key.ofRow(gpa, row.values);
        errdefer gpa.free(key);
        const entry = try self.seen.getOrPut(gpa, key);
        if (entry.found_existing) gpa.free(key);
        return !entry.found_existing;
    }

    fn keep(self: *RecursionOp, values: []const Value, step: ?*const Step) Allocator.Error!void {
        const gpa = self.db.allocator;
        try self.found.ensureUnusedCapacity(gpa, 1);
        if (self.trail) |*trail| try trail.steps.append(gpa, step.?);
        self.found.appendAssumeCapacity(try dupeValues(gpa, values));
    }

    fn closePart(self: *RecursionOp) void {
        if (self.part) |part| part.close();
        self.part = null;
    }

    pub fn close(self: *RecursionOp) void {
        const gpa = self.db.allocator;
        self.closePart();
        for (self.found.items[self.found_next..]) |values| freeValues(gpa, values);
        self.found.deinit(gpa);
        var keys = self.seen.keyIterator();
        while (keys.next()) |key| gpa.free(key.*);
        self.seen.deinit(gpa);
        if (self.trail) |*trail| trail.deinit(gpa);
        self.working.destroy();
        gpa.destroy(self);
    }

    pub fn columns(self: *RecursionOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return gpa.dupe([]const u8, self.names);
    }
};

/// A row on the way from a row of the first part to the one that is read now.
const Step = struct {
    before: ?*const Step,
    /// 0 for a row of the first part.
    depth: i64,
    /// The columns that SEARCH names, and those that CYCLE names.
    search: []const Value,
    cycle: []const Value,
    /// The key of `cycle`, to compare it.
    key: []const u8,
    is_repeated: bool,
};

/// What SEARCH and CYCLE show of the way to a row. CYCLE marks a row that comes again on its own
/// way, and the recursion does not go on from there.
const Trail = struct {
    /// Owns the steps, and what is below.
    arena: std.heap.ArenaAllocator,
    names: []const []const u8,
    /// The numbers of the columns that the two name.
    search: []const usize = &.{},
    cycle: []const usize = &.{},
    /// The names of the fields of their rows, as `Record` has them.
    search_fields: []const u8 = "",
    cycle_fields: []const u8 = "",
    added: []const ast.Trail.Column,
    repeated: Value = .null_value,
    not_repeated: Value = .null_value,
    /// The steps of the rows in `RecursionOp.found`.
    steps: std.ArrayList(*const Step) = .empty,
    current: ?*const Step = null,
    shared_names: SharedNames = .{},

    fn init(
        db: *Database,
        clauses: *const ast.Trail,
        own: []const []const u8,
    ) EngineError!Trail {
        var arena: std.heap.ArenaAllocator = .init(db.allocator);
        errdefer arena.deinit();
        const gpa = arena.allocator();
        const added = clauses.columns(try gpa.create([3]ast.Trail.Column));
        var names: std.ArrayList([]const u8) = .empty;
        try names.appendSlice(gpa, own);
        for (added) |column| try names.append(gpa, column.name);
        var trail: Trail = .{ .arena = arena, .names = names.items, .added = added };
        if (clauses.search) |search| {
            trail.search = try numbersOf(gpa, search.columns, own);
            const first: []const []const u8 = if (search.is_breadth_first) &.{"*DEPTH*"} else &.{};
            trail.search_fields = try fieldsOf(gpa, &.{ first, search.columns });
        }
        if (clauses.cycle) |cycle| {
            trail.cycle = try numbersOf(gpa, cycle.columns, own);
            trail.cycle_fields = try fieldsOf(gpa, &.{cycle.columns});
            trail.repeated = try db.constant(gpa, cycle.cycle_value);
            trail.not_repeated = try db.constant(gpa, cycle.no_cycle_value);
        }
        trail.arena = arena;
        return trail;
    }

    fn numbersOf(
        gpa: Allocator,
        columns: []const []const u8,
        own: []const []const u8,
    ) EngineError![]const usize {
        const numbers = try gpa.alloc(usize, columns.len);
        for (numbers, columns) |*number, column| {
            number.* = for (own, 0..) |name, i| {
                if (std.ascii.eqlIgnoreCase(name, column)) break i;
            } else return EngineError.ColumnNotFound;
        }
        return numbers;
    }

    fn fieldsOf(
        gpa: Allocator,
        lists: []const []const []const u8,
    ) Allocator.Error![]const u8 {
        var text: std.ArrayList(u8) = .empty;
        for (lists) |names| for (names) |name| {
            try text.appendSlice(gpa, name);
            try text.append(gpa, 0);
        };
        return text.items;
    }

    fn deinit(self: *Trail, gpa: Allocator) void {
        self.shared_names.close();
        self.steps.deinit(gpa);
        self.arena.deinit();
    }

    /// Gives a row the columns of the two clauses.
    fn add(self: *Trail, row: *Row) ExecError!*const Step {
        const gpa = row.allocator;
        const step = try self.stepOf(row.values);
        var values: [3]Value = @splat(.null_value);
        errdefer for (values) |value| value.free(gpa);
        for (values[0..self.added.len], self.added, 0..) |*value, column, i| {
            value.* = switch (column.kind) {
                .rows => if (i == 0)
                    try rowsTo(gpa, step, .search, self.search_fields)
                else
                    try rowsTo(gpa, step, .cycle, self.cycle_fields),
                .depth => try placeOf(gpa, step, self.search_fields),
                .mark => try (if (step.is_repeated) self.repeated else self.not_repeated).dupe(gpa),
            };
        }
        const count = row.values.len;
        row.rename(try self.shared_names.of(gpa, self.names));
        row.values = try gpa.realloc(row.values, self.names.len);
        @memcpy(row.values[count..], values[0..self.added.len]);
        return step;
    }

    fn stepOf(self: *Trail, values: []const Value) ExecError!*const Step {
        const gpa = self.arena.allocator();
        const step = try gpa.create(Step);
        step.* = .{
            .before = self.current,
            .depth = if (self.current) |before| before.depth + 1 else 0,
            .search = try named(gpa, self.search, values),
            .cycle = try named(gpa, self.cycle, values),
            .key = "",
            .is_repeated = false,
        };
        if (self.cycle.len == 0) return step;
        step.key = try value_key.ofRow(gpa, step.cycle);
        var before = step.before;
        step.is_repeated = while (before) |own| : (before = own.before) {
            if (std.mem.eql(u8, own.key, step.key)) break true;
        } else false;
        return step;
    }
};

fn named(
    gpa: Allocator,
    numbers: []const usize,
    values: []const Value,
) Allocator.Error![]const Value {
    const result = try gpa.alloc(Value, numbers.len);
    for (result, numbers) |*to, number| to.* = try values[number].dupe(gpa);
    return result;
}

/// The rows from the first one to `last`, as an array.
fn rowsTo(
    gpa: Allocator,
    last: *const Step,
    comptime clause: enum { search, cycle },
    fields: []const u8,
) Allocator.Error!Value {
    const rows = try gpa.alloc(Value, @intCast(last.depth + 1));
    @memset(rows, .null_value);
    errdefer freeValues(gpa, rows);
    var next: ?*const Step = last;
    while (next) |step| : (next = step.before) {
        const row: Value = .{ .record = .{
            .names = fields,
            .values = @field(step, @tagName(clause)),
        } };
        rows[@intCast(step.depth)] = try row.dupe(gpa);
    }
    return .{ .array = rows };
}

/// The depth of a row with the columns of SEARCH BREADTH FIRST behind it.
fn placeOf(gpa: Allocator, step: *const Step, fields: []const u8) Allocator.Error!Value {
    const values = try gpa.alloc(Value, 1 + step.search.len);
    @memset(values, .null_value);
    errdefer freeValues(gpa, values);
    values[0] = .{ .integer = step.depth };
    for (values[1..], step.search) |*to, value| to.* = try value.dupe(gpa);
    return .{ .record = .{ .names = try gpa.dupe(u8, fields), .values = values } };
}

pub fn dupeValues(gpa: Allocator, values: []const Value) Allocator.Error![]Value {
    const copy = try gpa.alloc(Value, values.len);
    @memset(copy, .null_value);
    errdefer freeValues(gpa, copy);
    for (copy, values) |*to, value| to.* = try value.dupe(gpa);
    return copy;
}

fn freeValues(gpa: Allocator, values: []const Value) void {
    for (values) |value| value.free(gpa);
    gpa.free(values);
}

fn dupeNames(gpa: Allocator, names: []const []const u8) Allocator.Error![]const []const u8 {
    const copy = try gpa.alloc([]const u8, names.len);
    var count: usize = 0;
    errdefer {
        for (copy[0..count]) |name| gpa.free(name);
        gpa.free(copy);
    }
    for (copy, names) |*to, name| {
        to.* = try gpa.dupe(u8, name);
        count += 1;
    }
    return copy;
}

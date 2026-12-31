//! Answers `x IN (SELECT y FROM t WHERE c)` for a few rows without all rows of the query. An index
//! on `y` finds whether `t` has a row with `y = x` for which `c` is true.
//!
//! Nobody knows for how many rows somebody will ask. So it goes on in this way until it has taken
//! about as long as to read all rows of the query. These come then, once for all rows that are
//! left.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const Way = @import("explain.zig").Way;
const engine = @import("engine.zig");
const Database = engine.Database;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Row = executor.Row;
const Truth = executor.Truth;
const Value = executor.Value;
const planner = @import("planner.zig");
const push_into = @import("push_into.zig");
const query_once = @import("query_once.zig");
const rewrite = @import("rewrite.zig");
const with_inline = @import("with_inline.zig");

/// How many rows of a scan it costs to look for one value, without the rows that have it.
const probe_cost = 50;
/// A query that has to read fewer rows than this gives all of them.
const list_cost_min = 1000;
/// Stands for `x` in the queries. No column of a statement has this name.
pub const needle_name = push_into.outer_mark ++ "x";

/// What is known of a query behind IN, from one row to the next.
pub const State = struct {
    way: enum { open, probes, list } = .open,
    /// It lives as long as the rows around the query, whose answers are kept by its queries.
    probes: ?*Probes = null,

    pub fn deinit(self: *State) void {
        if (self.probes) |probes| probes.destroy();
        self.* = undefined;
    }
};

/// `needle IN (query)`, or null if the rows of the query have to come first.
pub fn contains(
    db: *Database,
    run: *query_once.Run,
    query: *const ast.SelectStmt,
    needle: executor.Operand,
) EvalError!?Truth {
    if (needle.width() != null) return null;
    const probes = try probesOf(db, run, query, needle.expr) orelse return null;
    var values = [_]Value{needle.value};
    const row: Row = .{
        .columns = &.{needle_name},
        .values = &values,
        .allocator = Allocator.failing,
        .outer = run.row.outer,
    };
    return try probes.contains(db, query, &row);
}

/// Whether it is faster to look for each of so many values than to read all rows of the query.
pub fn isFaster(
    db: *Database,
    run: *query_once.Run,
    query: *const ast.SelectStmt,
    value_count: f64,
) EvalError!bool {
    if (value_count * probe_cost >= std.math.floatMax(f32)) return false;
    const probes = try probesOf(db, run, query, null) orelse return false;
    return probes.cost + value_count * probe_cost < probes.list_cost;
}

/// What EXPLAIN shows of a query that does not have to give all of its rows.
pub const Shown = struct {
    /// Looks for one value.
    query: ast.SelectStmt,
    /// What stands for the value.
    needle: []const u8 = "",
};

/// The query that looks for one value, or null if the rows of `query` come first. It lives as long
/// as the arena.
pub fn shownOf(
    db: *Database,
    arena: Allocator,
    query: *const ast.SelectStmt,
    needle: *const Expr,
) Allocator.Error!?ast.SelectStmt {
    const row: Row = .{ .columns = &.{}, .values = &.{}, .allocator = arena };
    const detail = db.detail;
    defer db.detail = detail;
    const probes = Probes.create(db, arena, query, needle, &row, null) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
    return if (probes) |own| own.equal else null;
}

fn probesOf(
    db: *Database,
    run: *query_once.Run,
    query: *const ast.SelectStmt,
    needle: ?*const Expr,
) EvalError!?*Probes {
    if (run.results == null) return null;
    const state = &run.entry.probed;
    if (state.way == .open) {
        state.way = .list;
        const gpa = db.allocator;
        // An error of the query comes with its rows.
        const detail = db.detail;
        defer db.detail = detail;
        const row = &run.row;
        state.probes = Probes.create(db, gpa, query, needle, row, run) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Stopped => return error.Stopped,
            else => return null,
        };
        if (state.probes != null) state.way = .probes;
    }
    if (state.way == .list) return null;
    const probes = state.probes.?;
    if (probes.cost < probes.list_cost) return probes;
    state.way = .list;
    return null;
}

const Probes = struct {
    gpa: Allocator,
    arena: ast.AstArena,
    /// Finds a row with `y = x`.
    equal: ast.SelectStmt,
    /// Finds a row where `y` is NULL. Null if there can be none.
    unknown: ?ast.SelectStmt,
    /// Finds any row.
    any: ast.SelectStmt,
    /// How many rows of a scan all rows of the query cost, and what the searches have cost so far.
    list_cost: f64,
    cost: f64 = 0,

    /// Null if the query is none that this is for.
    fn create(
        db: *Database,
        gpa: Allocator,
        query: *const ast.SelectStmt,
        needle: ?*const Expr,
        /// What the query has around it.
        row: *const Row,
        run: ?*query_once.Run,
    ) !?*Probes {
        const output = outputOf(query) orelse return null;
        if (with_inline.canChange(query)) return null;
        const plan = try db.planOnce(query.*, row.commonTables(), run);
        defer plan.release();
        const source = Source.of(plan.logical.root) orelse return null;
        // A view can have other columns with these names.
        if (!std.mem.eql(u8, source.scan.table, query.from.?.table_name.name)) return null;
        const can_be_null = try source.canBeNull(db, output.column_ref) orelse return null;
        const list_cost = try source.cost(db, row);
        if (list_cost < list_cost_min) return null;

        const self = try gpa.create(Probes);
        self.* = .{
            .gpa = gpa,
            .arena = .init(gpa),
            .equal = query.*,
            .unknown = if (can_be_null) query.* else null,
            .any = query.*,
            .list_cost = list_cost,
        };
        errdefer self.destroy();
        const name: Expr = .{ .column_ref = .{ .name = needle_name } };
        // A text of the statement takes the type of what it is compared with.
        const is_text = if (needle) |expr| rewrite.bare(expr).* == .string_literal else false;
        try self.restrict(&self.equal, .{ .binary_op = .{
            .left = output,
            .op = .equal,
            .right = if (is_text) needle.? else try self.arena.create(Expr, name),
        } });
        if (self.unknown) |*unknown| {
            try self.restrict(unknown, .{ .is_null = .{ .expr = output, .negated = false } });
        }
        return self;
    }

    fn destroy(self: *Probes) void {
        self.arena.deinit();
        self.gpa.destroy(self);
    }

    fn restrict(self: *Probes, query: *ast.SelectStmt, condition: Expr) Allocator.Error!void {
        const own = try self.arena.create(Expr, condition);
        const before = query.where orelse {
            query.where = own;
            return;
        };
        query.where = try self.arena.create(Expr, .{ .binary_op = .{
            .left = before,
            .op = .@"and",
            .right = own,
        } });
    }

    fn contains(
        self: *Probes,
        db: *Database,
        query: *const ast.SelectStmt,
        row: *const Row,
    ) EvalError!Truth {
        if (row.values[0] == .null_value) {
            return if (try self.ask(db, &self.any, null, row)) null else false;
        }
        if (try self.ask(db, &self.equal, query, row)) return true;
        const unknown = if (self.unknown) |*own| own else return false;
        return if (try self.ask(db, unknown, null, row)) null else false;
    }

    fn ask(
        self: *Probes,
        db: *Database,
        query: *const ast.SelectStmt,
        /// The query of the statement for which EXPLAIN shows this one.
        shown: ?*const ast.SelectStmt,
        row: *const Row,
    ) EvalError!bool {
        const run_count = db.subquery_count;
        const search_count = db.index_scan_count;
        const entry_count = db.index_entry_count;
        const way: Way = if (shown) |own|
            .{ .query = own, .form = .probe }
        else
            .{ .query = query };
        const is_there = try db.hasRow(query, way, row);
        if (db.subquery_count == run_count) return is_there; // It has been known before.
        const found_count: f64 = @floatFromInt(db.index_entry_count - entry_count);
        self.cost += if (db.index_scan_count > search_count)
            probe_cost + found_count * Database.index_cost
        else
            self.list_cost;
        return is_there;
    }
};

/// The one column that a query gives, if a condition on it holds for its rows as well as for those
/// of its table.
fn outputOf(query: *const ast.SelectStmt) ?*const Expr {
    if (query.with.queries.len > 0 or query.set_operation != null or
        query.locking_clauses.len > 0 or query.grouping_sets != null or
        query.group_by.len > 0 or query.having != null or query.limit != null or
        query.offset != null or query.distinct_on.len > 0) return null;
    const from = query.from orelse return null;
    if (from.* != .table_name or query.joins.len > 0) return null;
    if (query.columns.len != 1 or query.columns[0] != .expr) return null;
    const output = rewrite.bare(query.columns[0].expr.value);
    return if (output.* == .column_ref) output else null;
}

/// The table that a query reads, and which of its rows.
const Source = struct {
    scan: planner.PlanNode.Scan,
    condition: ?*const Expr,

    fn of(root: *const planner.PlanNode) ?Source {
        var node = root;
        var condition: ?*const Expr = null;
        while (true) switch (node.*) {
            .project => |project| node = project.input,
            .sort => |sort| node = sort.input,
            .distinct => |distinct| node = distinct.input,
            .filter => |filter| {
                if (condition != null) return null;
                condition = filter.predicate;
                node = filter.input;
            },
            .scan => {
                const scan = Database.indexableScan(node) orelse return null;
                if (scan.is_partitioned) return null;
                return .{ .scan = scan, .condition = condition };
            },
            else => return null,
        };
    }

    /// Whether a column can be NULL, or null if no index finds its values.
    fn canBeNull(self: *const Source, db: *Database, name: ast.Name) !?bool {
        if (name.prefix) |prefix| if (!std.mem.eql(u8, prefix, self.scan.name())) return null;
        const held = db.holdTable(self.scan.table) catch return null;
        defer held.release();
        const table = &held.table;
        const place = table.columnIndex(name.name) orelse return null;
        for (table.indexes) |*index| {
            if (index.state != .valid or !index.isPlain()) continue;
            if (index.entries() != .rows or index.columnAt(0) != place) continue;
            return !table.columns[place].flags.not_null;
        }
        return null;
    }

    /// How many rows of a scan it costs to find the rows.
    fn cost(self: *const Source, db: *Database, row: *const Row) !f64 {
        const ops: engine.OperatorChain = .{ .outer_row = row };
        return db.guessScannedCount(self.scan, self.condition, &ops);
    }
};

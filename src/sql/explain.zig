//! EXPLAIN: what a statement does to get its rows, in the words of PostgreSQL.
//!
//! Which index a scan uses comes out only when the operators of a query are made. So EXPLAIN makes
//! them, and each one tells the `Explanation` of the session what it is. The operators below it
//! have done that before, and become its children. ANALYZE runs them too, with a `Tracer` around
//! each one that counts its rows.
//!
//! Some operators are made again for each row of others, such as those of a query in an
//! expression. They are taken down once, as a `Part`, and later their rows count for the same
//! nodes.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const Database = @import("engine.zig").Database;
const OperatorChain = @import("engine.zig").OperatorChain;
const executor = @import("executor.zig");
const RowIterator = executor.RowIterator;
const Estimate = @import("explain_guess.zig").Estimate;
const outer_query = @import("outer_query.zig");
const planner = @import("planner.zig");
const PlanNode = planner.PlanNode;
const Printer = @import("expression_text.zig").Printer;
const grouped_query = @import("grouped_query.zig");
const probed_query = @import("probed_query.zig");
const select_plan = @import("select_plan.zig");
const CommonTable = @import("with_query.zig").CommonTable;

pub const Options = ast.ExplainStmt.Options;

pub const Kind = enum {
    seq_scan,
    sample_scan,
    index_scan,
    index_only_scan,
    bitmap_heap_scan,
    bitmap_index_scan,
    bitmap_and,
    bitmap_or,
    tid_scan,
    function_scan,
    values_scan,
    cte_scan,
    work_table_scan,
    subquery_scan,
    result,
    nested_loop,
    hash_join,
    sort,
    incremental_sort,
    aggregate,
    hash_aggregate,
    group_aggregate,
    grouping_sets,
    unique,
    limit,
    append,
    merge_append,
    recursive_union,
    set_op,
    window_agg,
    project_set,
    lock_rows,
    modify_table,

    pub fn isJoin(self: Kind) bool {
        return self == .nested_loop or self == .hash_join;
    }
};

/// What one operator has done, in all times that it was made.
pub const Counts = struct {
    loops: u64 = 0,
    rows: u64 = 0,
    /// Until the first row, and until the end.
    first_ns: u64 = 0,
    total_ns: u64 = 0,
};

/// What stands on an operator, and is a part of its node: a condition, or what computes columns.
const Stage = struct {
    counts: Counts = .{},
    is_filter: bool,
};

pub const Property = struct {
    label: []const u8,
    value: union(enum) { text: []const u8, list: []const []const u8, count: u64 },
};

/// How a child belongs to its parent.
pub const Relationship = enum { outer, inner, member, subquery, init_plan, sub_plan };

pub const Child = struct {
    plan: union(enum) {
        node: *Node,
        /// Its root is known once somebody has made its operators.
        part: *const Part,
    },
    relationship: Relationship,
    /// `CTE w` or `SubPlan 1`.
    title: []const u8 = "",

    pub fn root(self: *const Child) ?*Node {
        return switch (self.plan) {
            .node => |node| node,
            .part => |part| part.root,
        };
    }
};

pub const Target = struct { relation: []const u8, schema: []const u8, alias: []const u8 };

pub const Node = struct {
    kind: Kind,
    /// "Insert", or the word behind `HashSetOp`.
    operation: []const u8 = "",
    relation: ?[]const u8 = null,
    schema: []const u8 = "",
    alias: ?[]const u8 = null,
    /// The alias of one of several partitions, as in `ev_2024 ev_1`.
    shown_alias: ?[]const u8 = null,
    /// The partitions that a statement changes, if it names the table that they belong to.
    targets: []const Target = &.{},
    index: ?[]const u8 = null,
    is_backward: bool = false,
    join_type: ?ast.JoinType = null,
    /// Whether a join has values that have to be equal.
    has_key: bool = false,
    properties: std.ArrayList(Property) = .empty,
    /// The conditions that each row has to fulfil.
    filters: std.ArrayList([]const u8) = .empty,
    children: std.ArrayList(Child) = .empty,
    /// The columns that the query computes for its rows, if it does.
    outputs: []const []const u8 = &.{},
    estimate: Estimate = .{},
    /// The operator itself, and then what stands on it.
    stages: std.ArrayList(*Stage) = .empty,
    /// What the condition on this node has beside the one that finds its rows. Null for all of it.
    rest: ?[]const *const Expr = null,
    /// The same for the policies of the table.
    rule_rest: ?[]const *const Expr = null,
    /// The part of the plan that is made again for each row of the first child.
    part: ?*Part = null,
    /// How a join finds the rows of one of its sides by their values. It can still read the whole
    /// side in the place of that.
    found: ?*Found = null,
    /// How many rows that an index has found were read from the table.
    fetch_count: u64 = 0,

    /// How many rows the conditions have left out.
    pub fn removedCount(self: *const Node) u64 {
        var count: u64 = 0;
        for (self.stages.items, 0..) |stage, i| {
            if (stage.is_filter) count += self.stages.items[i - 1].counts.rows - stage.counts.rows;
        }
        return count;
    }

    /// What the node has done with all that stands on it. Null if nothing counts its rows.
    pub fn counts(self: *const Node) ?*const Counts {
        const stages = self.stages.items;
        return if (stages.len == 0) null else &stages[stages.len - 1].counts;
    }
};

pub const Found = struct {
    side: executor.JoinOp.Side,
    part: Part = .{},
    /// Whether it seems faster than to read the whole side.
    is_planned: bool = false,

    /// Whether the plan has this and not the whole side.
    pub fn isUsed(self: *const Found, is_dry: bool, whole: ?*const Node) bool {
        const node = self.part.root orelse return false;
        if (is_dry) return self.is_planned;
        const own = node.counts() orelse return false;
        if (own.loops == 0) return false;
        // With more rows than it seemed, the join has given up on that.
        const other = (whole orelse return true).counts() orelse return true;
        return other.loops == 0;
    }
};

/// The operators of a part of the plan, in the order in which they are made each time.
pub const Part = struct {
    nodes: std.ArrayList(*Node) = .empty,
    root: ?*Node = null,
    is_known: bool = false,
};

pub const SubPlan = struct {
    part: Part = .{},
    number: usize,
    /// Whether it reads nothing of the row that its expression is for.
    is_alone: bool,
    /// Whether a node has it as its child.
    is_attached: bool = false,
    /// How the plan shows it.
    form: Way.Form = .whole,
    probe: ?*probed_query.Shown = null,
    list: ?grouped_query.List = null,
};

/// A part that has to be made if nobody else does it.
const Pending = struct { part: *Part, from: From };

const From = union(enum) { query: *const ast.SelectStmt, node: Source };

/// How a query of the statement runs.
pub const Way = struct {
    /// As the statement has it.
    query: *const ast.SelectStmt,
    form: Form = .whole,

    pub const Form = enum {
        whole,
        /// IN looks for one value. See `probed_query.zig`.
        probe,
        /// An index looks for the values that EXISTS wants. See `grouped_query.zig`.
        list,
    };
};

pub const Source = struct {
    plan: *const PlanNode,
    around: *const OperatorChain,
    /// The rows of a WITH query that the part reads of itself.
    own: ?*const CommonTable = null,
};

/// Looks at the clock while an operator works.
pub const Watch = struct {
    counts: *Counts,
    db: *Database,
    is_timed: bool,
    is_started: bool = false,
    has_row: bool = false,
    start: i96 = 0,

    pub fn begin(self: *Watch) void {
        if (!self.is_started) self.counts.loops += 1;
        self.is_started = true;
        self.start = self.now();
    }

    pub fn end(self: *Watch, has_row: bool) void {
        const elapsed: u64 = @intCast(@max(0, self.now() - self.start));
        self.counts.total_ns += elapsed;
        if (!self.has_row) self.counts.first_ns += elapsed;
        self.has_row = self.has_row or has_row;
        self.counts.rows += @intFromBool(has_row);
    }

    fn now(self: *const Watch) i96 {
        if (!self.is_timed) return 0;
        return std.Io.Clock.awake.now(self.db.io).nanoseconds;
    }
};

/// Counts the rows of an operator.
const Tracer = struct {
    inner: RowIterator,
    watch: Watch,

    pub fn next(self: *Tracer) executor.ExecError!?executor.Row {
        self.watch.begin();
        const row = try self.inner.next();
        self.watch.end(row != null);
        return row;
    }

    /// See `RowIterator.skip`.
    pub fn skip(self: *Tracer, count_max: u64) executor.ExecError!u64 {
        self.watch.begin();
        const count = try self.inner.skip(count_max);
        self.watch.end(count > 0);
        self.watch.counts.rows += count -| 1; // It has counted one.
        return count;
    }

    pub fn close(self: *Tracer) void {
        self.inner.close();
    }

    pub fn columns(self: *Tracer, gpa: Allocator) Allocator.Error![]const []const u8 {
        return self.inner.columns(gpa);
    }
};

pub const Explanation = struct {
    db: *Database,
    arena: Allocator,
    options: Options,
    /// Whether the statement has more than one table, so that columns need theirs before them.
    shows_tables: bool = false,
    /// The part that operators belong to now, and how much of a known one was made again.
    part: *Part,
    next_node: usize = 0,
    next_stage: usize = 0,
    /// The nodes that are the child of no other one yet.
    open: std.ArrayList(*Node) = .empty,
    /// The WITH queries that wait for the query around them.
    common: std.ArrayList(Child) = .empty,
    /// What the last list of columns has, for those that are named by their place.
    outputs: []const []const u8 = &.{},
    /// What the columns stand for that the plan has made.
    slots: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// The queries in expressions, by the address that the statement has them at.
    sub_plans: std.AutoArrayHashMapUnmanaged(*const ast.SelectStmt, *SubPlan) = .empty,
    sub_plan_count: usize = 0,
    /// Those that the last expressions had, and that the next node gets.
    mentioned: std.ArrayList(*SubPlan) = .empty,
    pending: std.ArrayList(Pending) = .empty,
    /// Of the statement that is described next.
    targets: std.ArrayList(Target) = .empty,
    /// What the policies ask of the rows of a scan. Each of their queries is one here, also if the
    /// scan is made again.
    policies: std.StringHashMapUnmanaged(*const Expr) = .empty,
    /// Whether operators are only made to see what they are.
    is_looking: bool = false,

    pub fn create(
        db: *Database,
        arena: Allocator,
        options: Options,
    ) Allocator.Error!*Explanation {
        const self = try arena.create(Explanation);
        const part = try arena.create(Part);
        part.* = .{};
        self.* = .{ .db = db, .arena = arena, .options = options, .part = part };
        return self;
    }

    /// Whether nobody will ask the operators for rows.
    pub fn isDry(self: *const Explanation) bool {
        return self.is_looking or !self.options.analyze;
    }

    // ── Nodes ──

    /// Whether the operators are made for the first time. If not, nobody has to describe them.
    pub fn isNew(self: *const Explanation) bool {
        return !self.part.is_known;
    }

    /// Takes down an operator that has the last `input_count` ones below it, and gives its rows.
    pub fn add(
        self: *Explanation,
        rows: RowIterator,
        input_count: usize,
        node: Node,
    ) Allocator.Error!RowIterator {
        if (!self.isNew()) return self.again(rows, node.kind);
        const own = try self.put(input_count, node);
        return self.traceInto(rows, &(try self.addStage(own, false)).counts);
    }

    /// As `add`, for an operator that gives no rows.
    pub fn put(self: *Explanation, input_count: usize, node: Node) Allocator.Error!*Node {
        assert(self.isNew());
        const own = try self.arena.create(Node);
        own.* = node;
        const inputs = self.open.items[self.open.items.len - input_count ..];
        for (inputs, 0..) |input, i| try own.children.append(self.arena, .{
            .plan = .{ .node = input },
            .relationship = switch (node.kind) {
                .append, .merge_append, .set_op, .bitmap_and, .bitmap_or => .member,
                .subquery_scan => .subquery,
                else => if (i == 0) .outer else .inner,
            },
        });
        self.open.shrinkRetainingCapacity(self.open.items.len - input_count);
        try self.open.append(self.arena, own);
        try self.part.nodes.append(self.arena, own);
        own.estimate = .of(own, node.estimate);
        switch (node.kind) {
            .bitmap_index_scan, .bitmap_and, .bitmap_or => {},
            else => try self.attach(own),
        }
        self.next_stage = 0;
        return own;
    }

    /// Lets the rows of an operator count for the node that it had the first time. `kind` is null
    /// if the operator can have another one now.
    pub fn again(self: *Explanation, rows: RowIterator, kind: ?Kind) Allocator.Error!RowIterator {
        const nodes = self.part.nodes.items;
        const place = self.next_node;
        self.next_node += 1;
        self.next_stage = 1;
        if (place >= nodes.len) return rows;
        if (kind) |own| if (nodes[place].kind != own) return rows;
        if (nodes[place].stages.items.len == 0) return rows;
        return self.traceInto(rows, &nodes[place].stages.items[0].counts);
    }

    fn addStage(self: *Explanation, node: *Node, is_filter: bool) Allocator.Error!*Stage {
        assert(!is_filter or node.stages.items.len > 0);
        const own = try self.arena.create(Stage);
        own.* = .{ .is_filter = is_filter };
        try node.stages.append(self.arena, own);
        return own;
    }

    pub fn traceInto(
        self: *Explanation,
        rows: RowIterator,
        counts: *Counts,
    ) Allocator.Error!RowIterator {
        if (self.isDry()) return rows;
        const tracer = try self.arena.create(Tracer);
        tracer.* = .{ .inner = rows, .watch = self.watch(counts) };
        return RowIterator.from(tracer);
    }

    pub fn watch(self: *const Explanation, counts: *Counts) Watch {
        return .{ .counts = counts, .db = self.db, .is_timed = self.options.isTimed() };
    }

    /// The node that was taken down last.
    pub fn top(self: *const Explanation) ?*Node {
        const nodes = self.open.items;
        return if (!self.isNew() or nodes.len == 0) null else nodes[nodes.len - 1];
    }

    /// The node of the last operator, also of one that was there before.
    pub fn last(self: *const Explanation) ?*Node {
        if (self.isNew()) return self.top();
        const nodes = self.part.nodes.items;
        return if (self.next_node > nodes.len) null else nodes[self.next_node - 1];
    }

    /// Something on the last operator that leaves rows out, or only reads them.
    fn stage(self: *Explanation, rows: RowIterator, is_filter: bool) Allocator.Error!RowIterator {
        if (self.isNew()) {
            const node = self.top() orelse return rows;
            return self.traceInto(rows, &(try self.addStage(node, is_filter)).counts);
        }
        const place = self.next_stage;
        self.next_stage += 1;
        const nodes = self.part.nodes.items;
        if (self.next_node == 0 or self.next_node > nodes.len) return rows;
        const stages = nodes[self.next_node - 1].stages.items;
        return if (place < stages.len) self.traceInto(rows, &stages[place].counts) else rows;
    }

    /// Takes down a condition on the rows of the last operator.
    pub fn filter(
        self: *Explanation,
        rows: RowIterator,
        condition: *const Expr,
    ) Allocator.Error!RowIterator {
        if (self.top()) |node| {
            const asked: []const *const Expr = node.rest orelse &.{condition};
            node.rest = null;
            try self.addFilters(node, asked);
        }
        return self.stage(rows, true);
    }

    /// As `filter`, for the condition of the policies of the table. That of the statement comes
    /// later.
    pub fn filterByPolicy(
        self: *Explanation,
        rows: RowIterator,
        condition: *const Expr,
    ) Allocator.Error!RowIterator {
        if (self.top()) |node| {
            try self.addFilters(node, node.rule_rest orelse &.{condition});
            if (node.rule_rest != null) node.rule_rest = &.{};
        }
        return self.stage(rows, true);
    }

    fn addFilters(
        self: *Explanation,
        node: *Node,
        conditions: []const *const Expr,
    ) Allocator.Error!void {
        for (conditions) |condition| {
            try node.filters.append(self.arena, try self.textOf(condition, node));
        }
        node.estimate.filterBy(conditions);
        try self.attach(node);
    }

    /// Gets to know the queries in an expression that the last operator computes.
    pub fn meetHere(self: *Explanation, expr: *const Expr) Allocator.Error!void {
        const node = self.top() orelse return;
        _ = try self.textOf(expr, null);
        try self.attach(node);
    }

    /// Gets to know the queries in an expression whose operator comes much later.
    pub fn expectQueries(self: *Explanation, expr: *const Expr) Allocator.Error!void {
        const count = self.mentioned.items.len;
        _ = try self.textOf(expr, null);
        self.mentioned.shrinkRetainingCapacity(count);
    }

    /// Gets to know the queries in a condition. An index can need their answers before there is an
    /// operator for the condition.
    pub fn meet(self: *Explanation, condition: *const Expr) Allocator.Error!void {
        if (self.isNew()) try self.expectQueries(condition);
    }

    /// Takes down what a query computes for the rows of the last operator.
    pub fn project(
        self: *Explanation,
        rows: RowIterator,
        columns: []const PlanNode.ProjectColumn,
    ) Allocator.Error!RowIterator {
        if (self.top()) |node| {
            const texts = try self.arena.alloc([]const u8, columns.len);
            for (texts, columns) |*text, *column| {
                text.* = try self.write(column.value orelse column.expr, self.columnsFor(node));
                if (column.alias) |alias| try self.nameSlot(alias, column.expr);
            }
            const is_known = for (texts) |text| {
                if (std.mem.endsWith(u8, text, "*") and text[0] != '(') break false;
            } else true;
            if (is_known) {
                try self.giveOutputs(node, texts);
            } else if (texts.len == 1 and std.mem.eql(u8, texts[0], "*")) {
                try self.giveOutputs(node, try self.outputsOf(node));
            }
            self.outputs = node.outputs;
            try self.attach(node);
        }
        return self.stage(rows, false);
    }

    fn columnsFor(self: *const Explanation, node: *const Node) Printer.Columns {
        return .{
            .table = node.alias,
            .shown = node.shown_alias,
            .shows = if (self.shows_tables) .all else .none,
        };
    }

    /// The columns of the rows of a node. Empty if they are not known.
    fn outputsOf(self: *Explanation, node: *const Node) Allocator.Error![]const []const u8 {
        if (node.outputs.len > 0) return node.outputs;
        var all: std.ArrayList([]const u8) = .empty;
        for (node.children.items) |*child| {
            if (child.relationship != .outer and child.relationship != .inner) continue;
            const some = try self.outputsOf(child.root() orelse return &.{});
            if (some.len == 0) return &.{};
            try all.appendSlice(self.arena, some);
            if (!node.kind.isJoin()) break;
        }
        return all.items;
    }

    /// The columns that a node computes, in place of those that it reads.
    fn giveOutputs(
        self: *Explanation,
        node: *Node,
        texts: []const []const u8,
    ) Allocator.Error!void {
        node.outputs = texts;
        if (!self.options.verbose or texts.len == 0) return;
        const property: Property = .{ .label = "Output", .value = .{ .list = texts } };
        const properties = node.properties.items;
        if (properties.len > 0 and std.mem.eql(u8, properties[0].label, "Output")) {
            properties[0] = property;
        } else try node.properties.insert(self.arena, 0, property);
    }

    /// Takes down which columns the rows of a scan have.
    pub fn giveColumns(
        self: *Explanation,
        node: *Node,
        names: []const []const u8,
    ) Allocator.Error!void {
        const texts = try self.arena.alloc([]const u8, names.len);
        for (texts, names) |*text, name| {
            const column: Expr = .{ .column_ref = .{ .name = name } };
            text.* = try self.write(&column, self.columnsFor(node));
        }
        try self.giveOutputs(node, texts);
    }

    /// Where the plan is now, to come back to it.
    pub const Mark = struct {
        next_node: usize,
        next_stage: usize,
        open_count: usize,
        node_count: usize,
    };

    pub fn mark(self: *const Explanation) Mark {
        return .{
            .next_node = self.next_node,
            .next_stage = self.next_stage,
            .open_count = self.open.items.len,
            .node_count = self.part.nodes.items.len,
        };
    }

    /// Forgets the operators since `place`, which nobody will ask for rows.
    pub fn goBack(self: *Explanation, place: Mark) void {
        self.next_node = place.next_node;
        self.next_stage = place.next_stage;
        if (!self.isNew()) return;
        self.open.shrinkRetainingCapacity(place.open_count);
        self.part.nodes.shrinkRetainingCapacity(place.node_count);
    }

    // ── Parts ──

    pub const Around = struct {
        part: *Part,
        next_node: usize,
        next_stage: usize,
        open: std.ArrayList(*Node),
        common: std.ArrayList(Child),
        mentioned: std.ArrayList(*SubPlan),
    };

    /// What comes now belongs to another part of the plan, until `leave`.
    pub fn enter(self: *Explanation, part: *Part) Around {
        const around: Around = .{
            .part = self.part,
            .next_node = self.next_node,
            .next_stage = self.next_stage,
            .open = self.open,
            .common = self.common,
            .mentioned = self.mentioned,
        };
        self.part = part;
        self.next_node = 0;
        self.next_stage = 0;
        self.open = .empty;
        self.common = .empty;
        self.mentioned = .empty;
        return around;
    }

    pub fn leave(self: *Explanation, around: *const Around) void {
        if (self.top()) |node| {
            // Without the memory for that, the statement fails soon.
            self.giveCommon(0) catch {};
            self.part.root = node;
            self.part.is_known = true;
        }
        self.part = around.part;
        self.next_node = around.next_node;
        self.next_stage = around.next_stage;
        self.open = around.open;
        self.common = around.common;
        self.mentioned = around.mentioned;
    }

    /// Has a part made by `lookAtRest`, if no operator has a use for it before.
    pub fn expect(self: *Explanation, part: *Part, from: From) Allocator.Error!void {
        try self.pending.append(self.arena, .{ .part = part, .from = from });
    }

    /// What waits for its operators, and the queries that are known, up to now.
    pub const Since = struct { pending_count: usize = 0, query_count: usize = 0 };

    pub fn now(self: *const Explanation) Since {
        const query_count = self.sub_plans.count();
        return .{ .pending_count = self.pending.items.len, .query_count = query_count };
    }

    /// Makes the operators of the parts since then that nobody has asked for rows, and forgets the
    /// queries. What they come from does not have to live any longer.
    pub fn lookAtRest(self: *Explanation, since: Since) void {
        self.lookAtPending(since.pending_count);
        self.sub_plans.shrinkRetainingCapacity(since.query_count);
    }

    /// As `lookAtRest`, for parts whose queries are still to be shown.
    pub fn lookAtPending(self: *Explanation, count: usize) void {
        if (self.pending.items.len <= count) return;
        const was_looking = self.is_looking;
        self.is_looking = true;
        defer self.is_looking = was_looking;
        while (self.pending.items.len > count) {
            const next = self.pending.pop().?;
            if (next.part.is_known) continue;
            const db = self.db;
            // What cannot be made is not shown.
            switch (next.from) {
                .query => |query| {
                    const known = self.sub_plans.get(query).?;
                    const own = switch (known.form) {
                        .whole => query,
                        .probe => &known.probe.?.query,
                        .list => known.list.?.query,
                    };
                    db.lookAtQuery(own, .{ .query = query, .form = known.form }) catch {};
                },
                .node => |*own| {
                    const around = self.enter(next.part);
                    defer self.leave(&around);
                    db.lookAtNode(own.plan, own.around, own.own) catch {};
                },
            }
        }
    }

    /// The part of a query in an expression. Null for one that no node has mentioned, such as one
    /// in the body of a function, and for another way than the one that is shown.
    pub fn partOf(self: *Explanation, way: Way) ?*Part {
        const known = self.sub_plans.get(way.query) orelse return null;
        // What it does first is better than a guess, as long as no node tells of it.
        if (!known.part.is_known and !known.is_attached) {
            known.form = if (way.form == .probe and known.probe == null) .whole else way.form;
        }
        if (way.form != known.form) return null;
        if (way.form == .probe) {
            self.setSlot(probed_query.needle_name, known.probe.?.needle) catch return null;
        }
        return &known.part;
    }

    /// An index looks for the values of a list, instead of what `query` does for each row.
    pub fn showList(
        self: *Explanation,
        query: *const ast.SelectStmt,
        list: grouped_query.List,
    ) void {
        const known = self.sub_plans.get(query) orelse return;
        known.list = list;
        if (!known.part.is_known and !known.is_attached) known.form = .list;
    }

    /// Gives a node the queries that its expressions have mentioned.
    pub fn attach(self: *Explanation, node: *Node) Allocator.Error!void {
        for (self.mentioned.items) |sub_plan| {
            if (sub_plan.is_attached) continue;
            sub_plan.is_attached = true;
            const format = std.fmt.allocPrint;
            const number = sub_plan.number;
            // The last operator of the query gets those that do not need its rows.
            const children = if (sub_plan.is_alone) &self.common else &node.children;
            try children.append(self.arena, .{
                .plan = .{ .part = &sub_plan.part },
                .relationship = if (sub_plan.is_alone) .init_plan else .sub_plan,
                .title = if (sub_plan.is_alone)
                    try format(self.arena, "InitPlan {d} (returns ${d})", .{ number, number - 1 })
                else
                    try format(self.arena, "SubPlan {d}", .{number}),
            });
        }
        self.mentioned.clearRetainingCapacity();
    }

    /// Makes the last operator the plan of a WITH query of the query that comes.
    pub fn keepCommon(self: *Explanation, name: []const u8) Allocator.Error!void {
        const node = self.top() orelse return;
        self.open.items.len -= 1;
        try self.common.append(self.arena, .{
            .plan = .{ .node = node },
            .relationship = .init_plan,
            .title = try std.fmt.allocPrint(self.arena, "CTE {s}", .{name}),
        });
    }

    /// Gives the last operator what runs once for the query: its WITH queries, and those in its
    /// expressions. The first `count` ones that wait belong to a query around it.
    pub fn giveCommon(self: *Explanation, count: usize) Allocator.Error!void {
        const node = self.top() orelse return;
        try node.children.insertSlice(self.arena, 0, self.common.items[count..]);
        self.common.shrinkRetainingCapacity(count);
    }

    // ── Texts ──

    pub fn addText(
        self: *Explanation,
        node: *Node,
        label: []const u8,
        text: []const u8,
    ) Allocator.Error!void {
        try node.properties.append(self.arena, .{ .label = label, .value = .{ .text = text } });
    }

    /// Without a table of its own, a column belongs to `table`.
    pub fn textOf(
        self: *Explanation,
        expr: *const Expr,
        /// Whose condition it is, or null for something above the scans.
        node: ?*const Node,
    ) Allocator.Error![]const u8 {
        return self.write(expr, if (node) |own| self.columnsOf(own) else self.columnsAbove(null));
    }

    /// The condition of DO UPDATE names the table, as `excluded` is there too.
    pub fn conflictText(
        self: *Explanation,
        expr: *const Expr,
        table: []const u8,
    ) Allocator.Error![]const u8 {
        return self.write(expr, .{ .table = table, .shows = .all });
    }

    fn write(
        self: *Explanation,
        expr: *const Expr,
        columns: Printer.Columns,
    ) Allocator.Error![]const u8 {
        var out: std.Io.Writer.Allocating = .init(self.arena);
        self.printer(&out.writer, columns).write(expr) catch return error.OutOfMemory;
        return out.written();
    }

    /// A scan shows the tables of the columns that are not its own.
    fn columnsOf(self: *const Explanation, node: *const Node) Printer.Columns {
        return switch (node.kind) {
            .seq_scan,
            .sample_scan,
            .index_scan,
            .index_only_scan,
            .tid_scan,
            .bitmap_heap_scan,
            .function_scan,
            .values_scan,
            .cte_scan,
            .work_table_scan,
            => .{
                .table = node.alias,
                .shown = node.shown_alias,
                .shows = if (self.options.verbose) .all else .others,
            },
            .subquery_scan => .{ .table = node.alias, .shows = .all },
            else => self.columnsAbove(node.alias),
        };
    }

    /// For an operator that is not a scan. `table` has the columns that are written without one.
    pub fn columnsAbove(self: *const Explanation, table: ?[]const u8) Printer.Columns {
        const shows_all = self.shows_tables or self.options.verbose;
        return .{ .table = table, .shows = if (shows_all) .all else .none };
    }

    /// As `textOf`, for what an index looks for. It gets the rows of a query as a list.
    pub fn searchText(
        self: *Explanation,
        expr: *const Expr,
        node: *const Node,
    ) Allocator.Error![]const u8 {
        const known, const column = switch (expr.*) {
            .in_list => |in| of_list: {
                const is_query = in.list.len == 1 and in.list[0].* == .subquery;
                if (!is_query) return self.textOf(expr, node);
                const use: Printer.QueryUse = .{ .list = .{ .expr = in.expr, .table = null } };
                const known = self.mention(in.list[0].subquery, use) catch
                    return error.OutOfMemory;
                known.form = .whole;
                break :of_list .{ known, in.expr };
            },
            .exists => |exists| of_exists: {
                const known = self.mention(exists.subquery, .value) catch
                    return error.OutOfMemory;
                const list = known.list orelse return self.textOf(expr, node);
                known.form = .list;
                break :of_exists .{ known, list.column };
            },
            else => return self.textOf(expr, node),
        };
        const args = .{ try self.textOf(column, node), known.number };
        return std.fmt.allocPrint(self.arena, "({s} = ANY (SubPlan {d}))", args);
    }

    pub fn printer(
        self: *Explanation,
        out: *std.Io.Writer,
        columns: Printer.Columns,
    ) Printer {
        return .{ .out = out, .columns = columns, .context = .{
            .ptr = self,
            .slotText = slotText,
            .queryText = queryText,
        } };
    }

    /// `((a = 1) AND (b = 2))`, or the only one.
    pub fn conjunction(
        self: *Explanation,
        conditions: []const *const Expr,
        node: ?*const Node,
    ) Allocator.Error![]const u8 {
        const texts = try self.arena.alloc([]const u8, conditions.len);
        for (texts, conditions) |*text, condition| text.* = try self.textOf(condition, node);
        return joined(self.arena, texts);
    }

    pub fn joined(arena: Allocator, texts: []const []const u8) Allocator.Error![]const u8 {
        if (texts.len == 1) return texts[0];
        const middle = try std.mem.join(arena, " AND ", texts);
        return std.fmt.allocPrint(arena, "({s})", .{middle});
    }

    /// Takes down what a column stands for, if the plan has made it.
    pub fn nameSlot(self: *Explanation, name: []const u8, expr: *const Expr) Allocator.Error!void {
        if (!select_plan.isSlot(name)) return;
        try self.setSlot(name, try self.textOf(expr, null));
    }

    pub fn setSlot(self: *Explanation, name: []const u8, text: []const u8) Allocator.Error!void {
        try self.slots.put(self.arena, try self.arena.dupe(u8, name), text);
    }

    fn slotText(ptr: *anyopaque, name: []const u8) ?[]const u8 {
        const self: *Explanation = @ptrCast(@alignCast(ptr));
        if (select_plan.placeOfName(.{ .name = name })) |place| {
            return if (place < self.outputs.len) self.outputs[place] else null;
        }
        return self.slots.get(name);
    }

    fn queryText(
        ptr: *anyopaque,
        out: *std.Io.Writer,
        query: *const ast.SelectStmt,
        use: Printer.QueryUse,
    ) std.Io.Writer.Error!void {
        const self: *Explanation = @ptrCast(@alignCast(ptr));
        const sub_plan = self.mention(query, use) catch return error.WriteFailed;
        const number = sub_plan.number;
        if (sub_plan.is_alone) return out.print("${d}", .{number - 1});
        const is_hashed = use == .list and sub_plan.form == .whole and
            !try self.readsOuter(query);
        try out.print("({s}SubPlan {d})", .{ if (is_hashed) "hashed " else "", number });
    }

    fn readsOuter(self: *Explanation, query: *const ast.SelectStmt) std.Io.Writer.Error!bool {
        return outer_query.readsOuter(self.db, query) catch error.WriteFailed;
    }

    fn mention(
        self: *Explanation,
        query: *const ast.SelectStmt,
        use: Printer.QueryUse,
    ) !*SubPlan {
        const found = try self.sub_plans.getOrPut(self.arena, query);
        if (!found.found_existing) {
            errdefer _ = self.sub_plans.pop();
            const own = try self.arena.create(SubPlan);
            self.sub_plan_count += 1;
            own.* = .{
                .number = self.sub_plan_count,
                // The rows of a list are kept in a table with their hashes, and not as a value.
                .is_alone = use == .value and !try self.readsOuter(query),
            };
            if (use == .list) own.probe = try self.probeOf(query, use.list.expr);
            if (own.probe != null) own.form = .probe;
            found.value_ptr.* = own;
            try self.expect(&own.part, .{ .query = query });
        }
        if (use == .list) if (found.value_ptr.*.probe) |probe| {
            const columns: Printer.Columns = .{ .table = use.list.table, .shows = .all };
            probe.needle = try self.write(use.list.expr, columns);
        };
        try self.mentioned.append(self.arena, found.value_ptr.*);
        return found.value_ptr.*;
    }

    fn probeOf(
        self: *Explanation,
        query: *const ast.SelectStmt,
        needle: *const Expr,
    ) !?*probed_query.Shown {
        const own = try probed_query.shownOf(self.db, self.arena, query, needle) orelse
            return null;
        const result = try self.arena.create(probed_query.Shown);
        result.* = .{ .query = own };
        return result;
    }
};

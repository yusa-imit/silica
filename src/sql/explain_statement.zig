//! Runs EXPLAIN, and writes what `explain.zig` has found out: a line for each operator, or a
//! document in JSON, YAML or XML. The words and the numbers have the places that they have in
//! PostgreSQL, so that programs that read its plans can read these.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

const ast = @import("ast.zig");
const change = @import("change.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const Value = executor.Value;
const explain = @import("explain.zig");
const Child = explain.Child;
const Explanation = explain.Explanation;
const Node = explain.Node;
const Property = explain.Property;
const Report = @import("explain_format.zig").Report;
const planner = @import("planner.zig");
const rewrite = @import("rewrite.zig");
const tokenizer = @import("tokenizer.zig");

pub const column_name = "QUERY PLAN";

pub fn execute(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.ExplainStmt,
) EngineError!engine.QueryResult {
    const gpa = arena.allocator();
    const start = std.Io.Clock.awake.now(db.io);
    var inner = stmt.stmt.*;
    if (inner.ownQuery()) |query| {
        if (stmt.options.analyze and inner == .create_table) {
            const text = "EXPLAIN ANALYZE does not make a table";
            return db.refuse("0A000", "", text, .{});
        }
        inner = .{ .select = query.* };
    }
    switch (inner) {
        .select, .insert, .update, .delete, .merge => {},
        else => return db.refuse("42601", "", "the statement has no plan", .{}),
    }
    const plan = try db.planOf(arena, inner, &.{}, .all);
    if (stmt.options.analyze and plan.needsWriting()) try db.checkHasWriting();
    const own: *Explanation = try .create(db, gpa, stmt.options);
    own.shows_tables = countTables(&inner) > 1;
    var times: Times = .{ .planning_ns = nanosecondsSince(db, start) };
    db.explanation = own;
    defer db.explanation = null;
    if (stmt.options.analyze) try db.advanceStatement();
    const running = std.Io.Clock.awake.now(db.io);
    if (plan.plan_type != .select_query or plan.hasChanges()) {
        if (stmt.options.analyze) try db.checkWriteAllowed();
        var result = try change.run(db, arena, &plan);
        result.close(db.allocator);
        own.lookAtRest(.{});
    } else try readRows(db, own, &plan);
    times.execution_ns = nanosecondsSince(db, running);

    var out: Writer.Allocating = .init(gpa);
    write(own, &out.writer, times) catch return error.OutOfMemory;
    return resultOf(db, stmt.options.format, out.written());
}

const Times = struct { planning_ns: u64, execution_ns: u64 = 0 };

fn nanosecondsSince(db: *Database, start: std.Io.Timestamp) u64 {
    const now = std.Io.Clock.awake.now(db.io);
    return @intCast(@max(0, now.nanoseconds - start.nanoseconds));
}

fn readRows(
    db: *Database,
    own: *Explanation,
    plan: *const planner.LogicalPlan,
) EngineError!void {
    const ops = try db.allocator.create(engine.OperatorChain);
    ops.* = .{ .locking_clauses = plan.locking_clauses };
    defer ops.deinit(db.allocator);
    var rows = try db.openQuery(plan.*, ops);
    if (plan.locking_clauses.len > 0) rows = try own.add(rows, 1, .{ .kind = .lock_rows });
    defer rows.close();
    while (!own.isDry()) {
        var row = (rows.next() catch |err| return engine.rowError(err)) orelse break;
        row.deinit();
    }
    own.lookAtRest(.{});
}

/// How many tables, queries and functions the statement has behind FROM, with the one that it
/// changes.
fn countTables(stmt: *const ast.Stmt) usize {
    const Counter = struct {
        count: *usize,

        pub const enters_queries = true;

        pub fn holds(_: @This(), _: *const ast.Expr) ?bool {
            return null;
        }

        pub fn holdsForTable(self: @This(), table: *const ast.TableRef) ?bool {
            self.count.* += @intFromBool(table.* != .joined);
            return null;
        }
    };
    var count: usize = @intFromBool(stmt.* != .select);
    _ = rewrite.any(Counter{ .count = &count }, ast.Stmt, stmt.*);
    return count;
}

/// A row for each line, or one row with the whole document.
fn resultOf(
    db: *Database,
    format: ast.ExplainStmt.Format,
    text: []const u8,
) EngineError!engine.QueryResult {
    var table: Database.OwnedTable = try .init(db.allocator, &.{column_name});
    errdefer table.deinit();
    if (format == .text) {
        var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, text, "\n"), '\n');
        while (lines.next()) |line| try table.appendValues(&.{.{ .text = line }});
    } else {
        const document: Value = if (format == .json) .{ .json = text } else .{ .text = text };
        try table.appendValues(&.{document});
    }
    return table.toResult("EXPLAIN");
}

// ── The plan as a text ──

fn write(own: *Explanation, out: *Writer, times: Times) Writer.Error!void {
    var report: Report = .{ .out = out, .format = own.options.format };
    const tree: Tree = .{ .own = own, .report = &report };
    try report.begin();
    try report.open("Query", null, .object);
    if (own.top()) |root| try tree.writeNode(root, null, null);
    if (own.options.hasSummary()) {
        try report.decimal("Planning Time", milliseconds(times.planning_ns), 3, "ms");
    }
    if (own.options.analyze) {
        if (own.options.format != .text) {
            try report.open("Triggers", "Triggers", .list);
            try report.close("Triggers", .list);
        }
        if (own.options.hasSummary()) {
            try report.decimal("Execution Time", milliseconds(times.execution_ns), 3, "ms");
        }
    }
    try report.close("Query", .object);
    try report.end();
}

fn milliseconds(nanoseconds: u64) f64 {
    return @as(f64, @floatFromInt(nanoseconds)) / 1e6;
}

const Tree = struct {
    own: *Explanation,
    report: *Report,

    fn isText(self: *const Tree) bool {
        return self.report.format == .text;
    }

    fn writeNode(
        self: *const Tree,
        node: *const Node,
        child: ?*const Child,
        /// The sides of a join change their places if the right one finds the rows of the left one.
        relationship: ?explain.Relationship,
    ) Writer.Error!void {
        const report = self.report;
        const label: ?[]const u8 = if (child == null) "Plan" else null;
        try report.open("Plan", label, .object);
        const indent = report.indent;
        if (self.isText()) {
            try self.writeHead(node, child);
        } else try self.writeNames(node, child, relationship);
        try self.writeNumbers(node);
        try self.writeTargets(node);
        try self.writeProperties(node);
        try self.writeChildren(node);
        report.indent = indent;
        try report.close("Plan", .object);
    }

    /// `Update on ev_2024 ev_1` for each partition.
    fn writeTargets(self: *const Tree, node: *const Node) Writer.Error!void {
        if (node.targets.len == 0) return;
        const report = self.report;
        const shows_schema = self.own.options.verbose;
        if (!self.isText()) try report.open("Target Tables", "Target Tables", .list);
        for (node.targets) |*target| {
            if (!self.isText()) {
                try report.open("Target Table", null, .object);
                try report.text("Relation Name", target.relation);
                if (shows_schema) try report.text("Schema", target.schema);
                try report.text("Alias", target.alias);
                try report.close("Target Table", .object);
                continue;
            }
            const out = report.out;
            try report.writeSpaces(0);
            try out.print("{s} on ", .{node.operation});
            if (shows_schema) {
                try tokenizer.writeName(out, target.schema);
                try out.writeAll(".");
            }
            try tokenizer.writeName(out, target.relation);
            if (!std.mem.eql(u8, target.relation, target.alias)) {
                try out.writeAll(" ");
                try tokenizer.writeName(out, target.alias);
            }
            try out.writeAll("\n");
        }
        if (!self.isText()) try report.close("Target Tables", .list);
    }

    /// `->  Index Scan Backward using t_pkey on t u`
    fn writeHead(self: *const Tree, node: *const Node, child: ?*const Child) Writer.Error!void {
        const out = self.report.out;
        const report = self.report;
        if (child) |own| {
            if (own.title.len > 0) {
                try report.writeSpaces(0);
                try out.print("{s}\n", .{own.title});
                report.indent += 1;
            }
            try report.writeSpaces(0);
            try out.writeAll("->  ");
            report.indent += 2;
        }
        report.indent += 1;
        const kind = self.kindOf(node);
        switch (kind) {
            .hash_join, .merge_join, .nested_loop => {
                const words: []const u8 = switch (self.joinTypeOf(node)) {
                    .left => " Left Join",
                    .right => " Right Join",
                    .full => " Full Join",
                    .inner, .cross => if (kind == .nested_loop) "" else " Join",
                };
                try out.print("{s}{s}", .{ switch (kind) {
                    .hash_join => "Hash",
                    .merge_join => "Merge",
                    else => "Nested Loop",
                }, words });
            },
            .hash_aggregate => try out.writeAll("HashAggregate"),
            .grouping_sets => try out.writeAll(strategyOf(node).name),
            .set_op => try out.print("HashSetOp {s}", .{node.operation}),
            .modify_table => try out.writeAll(node.operation),
            else => try out.writeAll(nameOf(kind)),
        }
        if (node.is_backward) try out.writeAll(" Backward");
        if (node.index) |index| {
            const word = if (kind == .bitmap_index_scan) " on " else " using ";
            try out.writeAll(word);
            try tokenizer.writeName(out, index);
        }
        if (kind == .values_scan) try out.writeAll(" on \"*VALUES*\"");
        if (node.relation) |relation| {
            try out.writeAll(" on ");
            if (self.own.options.verbose and hasSchema(node) and node.schema.len > 0) {
                try tokenizer.writeName(out, node.schema);
                try out.writeAll(".");
            }
            try tokenizer.writeName(out, relation);
            const alias = node.shown_alias orelse node.alias orelse relation;
            if (!std.mem.eql(u8, alias, relation)) {
                try out.writeAll(" ");
                try tokenizer.writeName(out, alias);
            }
        } else if (kind == .subquery_scan) {
            try out.writeAll(" on ");
            try tokenizer.writeName(out, node.alias.?);
        }
    }

    fn writeNames(
        self: *const Tree,
        node: *const Node,
        child: ?*const Child,
        relationship: ?explain.Relationship,
    ) Writer.Error!void {
        const report = self.report;
        const kind = self.kindOf(node);
        try report.text("Node Type", nameOf(kind));
        const strategy: ?[]const u8 = switch (kind) {
            .aggregate => "Plain",
            .hash_aggregate, .set_op => "Hashed",
            .grouping_sets => strategyOf(node).word,
            else => null,
        };
        if (strategy) |word| try report.text("Strategy", word);
        if (strategy != null and kind != .set_op) try report.text("Partial Mode", "Simple");
        if (kind == .modify_table) try report.text("Operation", node.operation);
        if (relationship) |own| try report.text("Parent Relationship", switch (own) {
            .outer => "Outer",
            .inner => "Inner",
            .member => "Member",
            .subquery => "Subquery",
            .init_plan => "InitPlan",
            .sub_plan => "SubPlan",
        });
        if (child) |own| if (own.title.len > 0) try report.text("Subplan Name", own.title);
        try report.boolean("Parallel Aware", false);
        try report.boolean("Async Capable", false);
        if (kind == .index_scan or kind == .index_only_scan) {
            try report.text("Scan Direction", if (node.is_backward) "Backward" else "Forward");
        }
        if (node.index) |index| try report.text("Index Name", index);
        if (node.relation) |relation| {
            try report.text(switch (kind) {
                .cte_scan, .work_table_scan => "CTE Name",
                .function_scan => "Function Name",
                else => "Relation Name",
            }, relation);
            const shows_schema = self.own.options.verbose and hasSchema(node);
            if (shows_schema) try report.text("Schema", node.schema);
        }
        const alias = if (kind == .values_scan)
            "*VALUES*"
        else
            node.shown_alias orelse node.alias;
        if (alias) |name| try report.text("Alias", name);
        if (kind.isJoin()) try report.text("Join Type", switch (self.joinTypeOf(node)) {
            .left => "Left",
            .right => "Right",
            .full => "Full",
            .inner, .cross => "Inner",
        });
        if (kind == .set_op) try report.text("Command", node.operation);
    }

    /// `  (cost=0.00..1.03 rows=3 width=36) (actual time=0.007..0.008 rows=3 loops=1)`
    fn writeNumbers(self: *const Tree, node: *const Node) Writer.Error!void {
        const report = self.report;
        const options = &self.own.options;
        const guess = &node.estimate;
        if (self.isText()) {
            const out = report.out;
            if (options.costs) try out.print("  (cost={d:.2}..{d:.2} rows={d:.0} width={d})", .{
                guess.startup,
                guess.total,
                guess.rows,
                guess.width,
            });
            if (options.analyze) if (node.counts()) |counts| {
                if (counts.loops == 0) {
                    try out.writeAll(" (never executed)");
                } else {
                    const own: PerLoop = .of(counts);
                    try out.writeAll(" (actual ");
                    if (options.isTimed()) try out.print("time={d:.3}..{d:.3} ", .{
                        own.first,
                        own.total,
                    });
                    try out.print("rows={d:.0} loops={d})", .{ own.rows, counts.loops });
                }
            };
            return out.writeAll("\n");
        }
        if (options.costs) {
            try report.decimal("Startup Cost", guess.startup, 2, "");
            try report.decimal("Total Cost", guess.total, 2, "");
            try report.decimal("Plan Rows", guess.rows, 0, "");
            try report.number("Plan Width", guess.width, "");
        }
        if (!options.analyze) return;
        const none: explain.Counts = .{};
        const counts = node.counts() orelse &none;
        const own: PerLoop = .of(counts);
        if (options.isTimed()) {
            try report.decimal("Actual Startup Time", own.first, 3, "");
            try report.decimal("Actual Total Time", own.total, 3, "");
        }
        try report.decimal("Actual Rows", own.rows, 0, "");
        try report.number("Actual Loops", counts.loops, "");
    }

    fn writeProperties(self: *const Tree, node: *const Node) Writer.Error!void {
        const report = self.report;
        const found = self.usedOf(node);
        for (node.properties.items) |*property| {
            // The index looks for them, and the node below says so.
            if (found != null and std.mem.eql(u8, property.label, "Hash Cond")) continue;
            switch (property.value) {
                .text => |text| try report.text(property.label, text),
                .list => |items| try report.list(property.label, items),
                .count => |count| try report.number(property.label, count, ""),
            }
        }
        const has_filter = node.filters.items.len > 0;
        if (has_filter) {
            const text = Explanation.joined(self.own.arena, node.filters.items) catch
                return error.WriteFailed;
            try report.text(if (node.kind == .result) "One-Time Filter" else "Filter", text);
        }
        if (!self.own.options.analyze or node.stages.items.len == 0 or node.kind == .result) return;
        try self.writeRemoved(node);
        if (node.kind != .index_only_scan) return;
        try report.decimal("Heap Fetches", @floatFromInt(node.fetch_count), 0, "");
    }

    fn writeRemoved(self: *const Tree, node: *const Node) Writer.Error!void {
        const has_filter = node.filters.items.len > 0;
        const loops = @max(1, node.stages.items[0].counts.loops);
        const count: f64 = @floatFromInt(node.removedCount());
        const removed = count / @as(f64, @floatFromInt(loops));
        if (removed == 0 and (self.isText() or !has_filter)) return;
        const words = if (has_filter) "Filter" else "Index Recheck";
        var buffer: [64]u8 = undefined;
        // SAFETY: there is room for both.
        const label = std.fmt.bufPrint(&buffer, "Rows Removed by {s}", .{words}) catch unreachable;
        try self.report.decimal(label, removed, 0, "");
    }

    /// First come the queries that run once, then what the rows are from, and at last the queries
    /// that run for each row.
    fn writeChildren(self: *const Tree, node: *const Node) Writer.Error!void {
        const children = node.children.items;
        const has_any = for (children) |*child| {
            if (child.root() != null) break true;
        } else false;
        if (!has_any) return;
        const report = self.report;
        try report.open("Plans", "Plans", .list);
        const found = self.usedOf(node);
        for (0..3) |step| for (children, 0..) |_, i| {
            const own = &children[
                if (found != null and found.?.side == .left and i < 2 and
                    children.len > 1 and step == 1) 1 - i else i
            ];
            const own_step: usize = switch (own.relationship) {
                .init_plan => 0,
                .sub_plan => 2,
                else => 1,
            };
            if (own_step != step) continue;
            const root = self.rootOf(node, own) orelse continue;
            const indent = report.indent;
            const relationship: explain.Relationship = if (found == null or step != 1)
                own.relationship
            else if (isFoundSide(found.?, own)) .inner else .outer;
            try self.writeNode(root, own, relationship);
            report.indent = indent;
        };
        try report.close("Plans", .list);
    }

    fn isFoundSide(found: *const explain.Found, child: *const Child) bool {
        return (child.relationship == .outer) == (found.side == .left);
    }

    fn rootOf(self: *const Tree, node: *const Node, child: *const Child) ?*const Node {
        if (self.usedOf(node)) |found| {
            const is_side = child.relationship == .outer or child.relationship == .inner;
            if (is_side and isFoundSide(found, child)) return found.part.root;
        }
        return child.root();
    }

    /// How the node finds the rows of one of its sides, if it does so.
    fn usedOf(self: *const Tree, node: *const Node) ?*const explain.Found {
        const found = node.found orelse return null;
        const whole = node.children.items[if (found.side == .left) 0 else 1].root();
        return if (found.isUsed(self.own.isDry(), whole)) found else null;
    }

    fn kindOf(self: *const Tree, node: *const Node) explain.Kind {
        return if (self.usedOf(node) != null) .nested_loop else node.kind;
    }

    fn joinTypeOf(self: *const Tree, node: *const Node) ast.JoinType {
        const own = node.join_type orelse .inner;
        const found = self.usedOf(node) orelse return own;
        return if (found.side == .left and own == .right) .left else own;
    }
};

/// PostgreSQL shows what one run of an operator does, in milliseconds.
const PerLoop = struct {
    first: f64,
    total: f64,
    rows: f64,

    fn of(counts: *const explain.Counts) PerLoop {
        const loops: f64 = @floatFromInt(@max(1, counts.loops));
        return .{
            .first = milliseconds(counts.first_ns) / loops,
            .total = milliseconds(counts.total_ns) / loops,
            .rows = @as(f64, @floatFromInt(counts.rows)) / loops,
        };
    }
};

fn hasSchema(node: *const Node) bool {
    return switch (node.kind) {
        .cte_scan, .work_table_scan, .subquery_scan => false,
        else => true,
    };
}

/// Whether one of the sets of GROUPING SETS is empty.
fn strategyOf(node: *const Node) struct { name: []const u8, word: []const u8 } {
    for (node.properties.items) |*property| if (std.mem.eql(u8, property.label, "Group Key")) {
        return .{ .name = "MixedAggregate", .word = "Mixed" };
    };
    return .{ .name = "HashAggregate", .word = "Hashed" };
}

/// "Node Type" in JSON.
fn nameOf(kind: explain.Kind) []const u8 {
    return switch (kind) {
        .seq_scan => "Seq Scan",
        .sample_scan => "Sample Scan",
        .index_scan => "Index Scan",
        .index_only_scan => "Index Only Scan",
        .bitmap_heap_scan => "Bitmap Heap Scan",
        .bitmap_index_scan => "Bitmap Index Scan",
        .bitmap_and => "BitmapAnd",
        .bitmap_or => "BitmapOr",
        .tid_scan => "Tid Scan",
        .function_scan => "Function Scan",
        .values_scan => "Values Scan",
        .cte_scan => "CTE Scan",
        .work_table_scan => "WorkTable Scan",
        .subquery_scan => "Subquery Scan",
        .result => "Result",
        .nested_loop => "Nested Loop",
        .hash_join => "Hash Join",
        .merge_join => "Merge Join",
        .sort => "Sort",
        .incremental_sort => "Incremental Sort",
        .aggregate, .hash_aggregate, .grouping_sets => "Aggregate",
        .unique => "Unique",
        .limit => "Limit",
        .append => "Append",
        .merge_append => "Merge Append",
        .recursive_union => "Recursive Union",
        .set_op => "SetOp",
        .window_agg => "WindowAgg",
        .project_set => "ProjectSet",
        .lock_rows => "LockRows",
        .modify_table => "ModifyTable",
        .match_recognize => "Match Recognize",
    };
}

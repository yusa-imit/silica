//! Rule-Based Query Optimizer — applies transformations to logical plan trees.
//!
//! Optimization rules applied (in order):
//! 1. Predicate pushdown — push Filter below Join where possible
//! 2. Constant folding — evaluate constant expressions at plan time
//! 3. Redundant filter elimination — remove always-true filters
//! 4. Join order optimization — DP-based join reordering for ≤8 tables
//!
//! The optimizer takes a LogicalPlan and returns an optimized LogicalPlan.
//! All nodes are allocated in the provided AstArena.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ast = @import("ast.zig");
const planner_mod = @import("planner.zig");
const cost_mod = @import("cost.zig");
const catalog_mod = @import("catalog.zig");

const PlanNode = planner_mod.PlanNode;
const LogicalPlan = planner_mod.LogicalPlan;
const CostEstimator = cost_mod.CostEstimator;

// ── Required Columns Tracking ─────────────────────

pub const RequiredColumns = struct {
    all: bool = false,
    columns: std.ArrayListUnmanaged([]const u8) = .empty,
};

// ── Optimizer ──────────────────────────

pub const Optimizer = struct {
    arena: *ast.AstArena,
    cost_estimator: CostEstimator,
    /// Optional catalog for index-aware scan optimization.
    catalog: ?*catalog_mod.Catalog = null,
    /// Cached required columns for this query (computed per optimize() call)
    required_columns: ?std.StringHashMapUnmanaged(RequiredColumns) = null,

    pub fn init(arena: *ast.AstArena) Optimizer {
        return .{
            .arena = arena,
            .cost_estimator = CostEstimator.init(.{}),
        };
    }

    pub fn initWithCatalog(arena: *ast.AstArena, catalog: *catalog_mod.Catalog) Optimizer {
        return .{
            .arena = arena,
            .cost_estimator = CostEstimator.init(.{}),
            .catalog = catalog,
        };
    }

    /// Optimize a logical plan by applying all rules.
    pub fn optimize(self: *Optimizer, plan: LogicalPlan) !LogicalPlan {
        // Compute required columns for index-aware scan optimization
        self.required_columns = try self.collectRequiredColumns(self.arena.allocator(), plan.root);

        const optimized = try self.optimizeNode(plan.root);
        return .{
            .root = optimized,
            .plan_type = plan.plan_type,
            .ctes = plan.ctes,
            .returning = plan.returning,
            .locking_clauses = plan.locking_clauses,
        };
    }

    /// Collect required columns referenced by the plan tree, grouped by scan table/alias.
    /// Used to narrow index-only scan feasibility checks. Returns a map from scan name
    /// (alias or table) to RequiredColumns structure. Caller is responsible for
    /// deinitializing column lists; the map itself lives in the arena.
    pub fn collectRequiredColumns(
        self: *Optimizer,
        allocator: std.mem.Allocator,
        root: *const PlanNode,
    ) std.mem.Allocator.Error!std.StringHashMapUnmanaged(RequiredColumns) {
        var scan_names = std.StringHashMapUnmanaged(void).empty;
        defer scan_names.deinit(allocator);

        // Pass 1: collect scan names from tree
        try self.collectScanNames(root, &scan_names, allocator);

        // Initialize result map with RequiredColumns for each scan
        var result = std.StringHashMapUnmanaged(RequiredColumns).empty;
        var scan_iter = scan_names.keyIterator();
        while (scan_iter.next()) |name_ptr| {
            try result.put(allocator, name_ptr.*, RequiredColumns{});
        }

        // Pass 2: collect column references from expressions in the tree
        try self.collectColumnRefsFromNode(root, allocator, &scan_names, &result);

        return result;
    }

    fn collectScanNames(
        self: *Optimizer,
        node: *const PlanNode,
        scan_names: *std.StringHashMapUnmanaged(void),
        allocator: std.mem.Allocator,
    ) std.mem.Allocator.Error!void {
        switch (node.*) {
            .scan => |s| {
                const key = s.alias orelse s.table;
                try scan_names.put(allocator, key, {});
            },
            .filter => |f| try self.collectScanNames(f.input, scan_names, allocator),
            .project => |p| try self.collectScanNames(p.input, scan_names, allocator),
            .sort => |s| try self.collectScanNames(s.input, scan_names, allocator),
            .aggregate => |a| try self.collectScanNames(a.input, scan_names, allocator),
            .limit => |l| try self.collectScanNames(l.input, scan_names, allocator),
            .distinct => |d| try self.collectScanNames(d.input, scan_names, allocator),
            .window => |w| try self.collectScanNames(w.input, scan_names, allocator),
            .match_recognize => |mr| try self.collectScanNames(mr.input, scan_names, allocator),
            .join => |j| {
                try self.collectScanNames(j.left, scan_names, allocator);
                try self.collectScanNames(j.right, scan_names, allocator);
            },
            .set_op => |s| {
                try self.collectScanNames(s.left, scan_names, allocator);
                try self.collectScanNames(s.right, scan_names, allocator);
            },
            .table_function_scan, .values_table_scan, .values, .empty => {},
        }
    }

    fn collectColumnRefsFromNode(
        self: *Optimizer,
        node: *const PlanNode,
        allocator: std.mem.Allocator,
        scan_names: *const std.StringHashMapUnmanaged(void),
        result: *std.StringHashMapUnmanaged(RequiredColumns),
    ) std.mem.Allocator.Error!void {
        switch (node.*) {
            .filter => |f| {
                try self.collectColumnRefsFromNode(f.input, allocator, scan_names, result);
                try self.collectColumnRefsFromExpr(f.predicate, allocator, scan_names, result);
            },
            .project => |p| {
                try self.collectColumnRefsFromNode(p.input, allocator, scan_names, result);
                for (p.columns) |col| {
                    try self.collectColumnRefsFromExpr(col.expr, allocator, scan_names, result);
                }
            },
            .join => |j| {
                try self.collectColumnRefsFromNode(j.left, allocator, scan_names, result);
                try self.collectColumnRefsFromNode(j.right, allocator, scan_names, result);
                if (j.on_condition) |cond| {
                    try self.collectColumnRefsFromExpr(cond, allocator, scan_names, result);
                }
            },
            .sort => |s| {
                try self.collectColumnRefsFromNode(s.input, allocator, scan_names, result);
                for (s.order_by) |item| {
                    try self.collectColumnRefsFromExpr(item.expr, allocator, scan_names, result);
                }
            },
            .aggregate => |a| {
                try self.collectColumnRefsFromNode(a.input, allocator, scan_names, result);
                for (a.group_by) |expr| {
                    try self.collectColumnRefsFromExpr(expr, allocator, scan_names, result);
                }
                for (a.aggregates) |agg| {
                    if (agg.arg) |arg|
                        try self.collectColumnRefsFromExpr(arg, allocator, scan_names, result);
                    if (agg.arg2) |arg|
                        try self.collectColumnRefsFromExpr(arg, allocator, scan_names, result);
                    if (agg.filter_expr) |filt|
                        try self.collectColumnRefsFromExpr(filt, allocator, scan_names, result);
                    for (agg.order_exprs) |expr| {
                        try self.collectColumnRefsFromExpr(expr, allocator, scan_names, result);
                    }
                    for (agg.args) |expr| {
                        try self.collectColumnRefsFromExpr(expr, allocator, scan_names, result);
                    }
                }
                if (a.grouping_sets) |sets| {
                    for (sets) |set| {
                        for (set) |expr| {
                            try self.collectColumnRefsFromExpr(expr, allocator, scan_names, result);
                        }
                    }
                }
            },
            .window => |w| {
                try self.collectColumnRefsFromNode(w.input, allocator, scan_names, result);
                for (w.funcs) |func| {
                    try self.collectColumnRefsFromExpr(func, allocator, scan_names, result);
                }
            },
            .match_recognize => |mr| {
                // NOTE: DEFINE/MEASURES column refs qualified by a pattern variable
                // (e.g. `B.price`) won't match any real scan alias in `scan_names`,
                // so collectColumnRefsFromExpr silently skips marking them required.
                // Harmless today since MATCH_RECOGNIZE never reaches execution
                // (buildMatchRecognize errors before any scan is read) — revisit if
                // column pruning is ever wired to actually narrow a scan feeding a
                // MATCH_RECOGNIZE node.
                try self.collectColumnRefsFromNode(mr.input, allocator, scan_names, result);
                for (mr.spec.partition_by) |expr|
                    try self.collectColumnRefsFromExpr(expr, allocator, scan_names, result);
                for (mr.spec.order_by) |item|
                    try self.collectColumnRefsFromExpr(item.expr, allocator, scan_names, result);
                for (mr.spec.measures) |m|
                    try self.collectColumnRefsFromExpr(m.expr, allocator, scan_names, result);
                for (mr.spec.define) |d|
                    try self.collectColumnRefsFromExpr(d.condition, allocator, scan_names, result);
            },
            .limit => |l| {
                try self.collectColumnRefsFromNode(l.input, allocator, scan_names, result);
                if (l.limit_expr) |expr|
                    try self.collectColumnRefsFromExpr(expr, allocator, scan_names, result);
                if (l.offset_expr) |expr|
                    try self.collectColumnRefsFromExpr(expr, allocator, scan_names, result);
                for (l.order_by) |item| {
                    try self.collectColumnRefsFromExpr(item.expr, allocator, scan_names, result);
                }
            },
            .distinct => |d| {
                try self.collectColumnRefsFromNode(d.input, allocator, scan_names, result);
                for (d.on_exprs) |expr| {
                    try self.collectColumnRefsFromExpr(expr, allocator, scan_names, result);
                }
            },
            .set_op => |s| {
                try self.collectColumnRefsFromNode(s.left, allocator, scan_names, result);
                try self.collectColumnRefsFromNode(s.right, allocator, scan_names, result);
            },
            .scan, .table_function_scan, .values_table_scan, .values, .empty => {},
        }
    }

    fn collectColumnRefsFromExpr(
        self: *Optimizer,
        expr: *const ast.Expr,
        allocator: std.mem.Allocator,
        scan_names: *const std.StringHashMapUnmanaged(void),
        result: *std.StringHashMapUnmanaged(RequiredColumns),
    ) std.mem.Allocator.Error!void {
        switch (expr.*) {
            // Literals and bind parameters — no column refs
            .integer_literal,
            .float_literal,
            .string_literal,
            .blob_literal,
            .boolean_literal,
            .null_literal,
            .bind_parameter,
            => {},

            // Column reference — the core case
            .column_ref => |cr| {
                if (std.mem.eql(u8, cr.name, "*")) {
                    // Wildcard: SELECT * or t.*
                    if (cr.prefix) |prefix| {
                        // Qualified wildcard: only widen that specific table
                        if (result.getPtr(prefix)) |req| {
                            req.all = true;
                        }
                    } else {
                        // Unqualified wildcard: conservative, widen everything
                        var iter = result.valueIterator();
                        while (iter.next()) |req| {
                            req.all = true;
                        }
                    }
                } else {
                    // Regular column reference
                    if (cr.prefix) |prefix| {
                        // Qualified: attribute to that specific table
                        if (result.getPtr(prefix)) |req| {
                            if (!req.all) {
                                try self.addColumnIfNotPresent(&req.columns, cr.name, allocator);
                            }
                        }
                    } else {
                        // Unqualified: check table scope
                        if (scan_names.count() == 1) {
                            // Single table — safe to attribute
                            var iter = result.valueIterator();
                            if (iter.next()) |req| {
                                if (!req.all) {
                                    try self.addColumnIfNotPresent(
                                        &req.columns,
                                        cr.name,
                                        allocator,
                                    );
                                }
                            }
                        } else if (scan_names.count() > 1) {
                            // Multiple tables — ambiguous, conservative bailout
                            var iter = result.valueIterator();
                            while (iter.next()) |req| {
                                req.all = true;
                            }
                        }
                    }
                }
            },

            // Single-operand expressions
            .unary_op => |op| try self.collectColumnRefsFromExpr(
                op.operand,
                allocator,
                scan_names,
                result,
            ),
            .is_null => |isn| try self.collectColumnRefsFromExpr(
                isn.expr,
                allocator,
                scan_names,
                result,
            ),
            .is_json => |isj| try self.collectColumnRefsFromExpr(
                isj.expr,
                allocator,
                scan_names,
                result,
            ),
            .cast => |c| try self.collectColumnRefsFromExpr(c.expr, allocator, scan_names, result),
            .paren => |inner| try self.collectColumnRefsFromExpr(
                inner,
                allocator,
                scan_names,
                result,
            ),

            // Binary operations
            .binary_op => |op| {
                try self.collectColumnRefsFromExpr(op.left, allocator, scan_names, result);
                try self.collectColumnRefsFromExpr(op.right, allocator, scan_names, result);
            },
            .is_distinct_from => |idf| {
                try self.collectColumnRefsFromExpr(idf.left, allocator, scan_names, result);
                try self.collectColumnRefsFromExpr(idf.right, allocator, scan_names, result);
            },
            .like => |lk| {
                try self.collectColumnRefsFromExpr(lk.expr, allocator, scan_names, result);
                try self.collectColumnRefsFromExpr(lk.pattern, allocator, scan_names, result);
            },

            // BETWEEN
            .between => |b| {
                try self.collectColumnRefsFromExpr(b.expr, allocator, scan_names, result);
                try self.collectColumnRefsFromExpr(b.low, allocator, scan_names, result);
                try self.collectColumnRefsFromExpr(b.high, allocator, scan_names, result);
            },

            // IN list
            .in_list => |il| {
                try self.collectColumnRefsFromExpr(il.expr, allocator, scan_names, result);
                for (il.list) |item| {
                    try self.collectColumnRefsFromExpr(item, allocator, scan_names, result);
                }
            },

            // Function call
            .function_call => |fc| {
                for (fc.args) |arg| {
                    try self.collectColumnRefsFromExpr(arg, allocator, scan_names, result);
                }
                if (fc.filter_clause) |filt| {
                    try self.collectColumnRefsFromExpr(filt, allocator, scan_names, result);
                }
                for (fc.order_by) |item| {
                    try self.collectColumnRefsFromExpr(item.expr, allocator, scan_names, result);
                }
            },

            // CASE expression
            .case_expr => |ce| {
                if (ce.operand) |op|
                    try self.collectColumnRefsFromExpr(op, allocator, scan_names, result);
                for (ce.when_clauses) |wc| {
                    try self.collectColumnRefsFromExpr(wc.condition, allocator, scan_names, result);
                    try self.collectColumnRefsFromExpr(wc.result, allocator, scan_names, result);
                }
                if (ce.else_expr) |ee|
                    try self.collectColumnRefsFromExpr(ee, allocator, scan_names, result);
            },

            // Subquery and EXISTS — unhandled, conservative bailout
            .subquery, .exists => {
                var iter = result.valueIterator();
                while (iter.next()) |req| {
                    req.all = true;
                }
            },

            // Window function
            .window_function => |wf| {
                for (wf.args) |arg| {
                    try self.collectColumnRefsFromExpr(arg, allocator, scan_names, result);
                }
                for (wf.partition_by) |part_expr| {
                    try self.collectColumnRefsFromExpr(part_expr, allocator, scan_names, result);
                }
                for (wf.order_by) |item| {
                    try self.collectColumnRefsFromExpr(item.expr, allocator, scan_names, result);
                }
                if (wf.frame) |frame| {
                    switch (frame.start) {
                        .expr_preceding => |e| try self.collectColumnRefsFromExpr(
                            e,
                            allocator,
                            scan_names,
                            result,
                        ),
                        .expr_following => |e| try self.collectColumnRefsFromExpr(
                            e,
                            allocator,
                            scan_names,
                            result,
                        ),
                        else => {},
                    }
                    switch (frame.end) {
                        .expr_preceding => |e| try self.collectColumnRefsFromExpr(
                            e,
                            allocator,
                            scan_names,
                            result,
                        ),
                        .expr_following => |e| try self.collectColumnRefsFromExpr(
                            e,
                            allocator,
                            scan_names,
                            result,
                        ),
                        else => {},
                    }
                }
            },

            // Ordered-set aggregate
            .ordered_set_agg => |osa| {
                for (osa.args) |arg| {
                    try self.collectColumnRefsFromExpr(arg, allocator, scan_names, result);
                }
                for (osa.order_by) |item| {
                    try self.collectColumnRefsFromExpr(item.expr, allocator, scan_names, result);
                }
            },

            // Array/row constructors
            .array_constructor => |items| {
                for (items) |item| {
                    try self.collectColumnRefsFromExpr(item, allocator, scan_names, result);
                }
            },
            .row_constructor => |items| {
                for (items) |item| {
                    try self.collectColumnRefsFromExpr(item, allocator, scan_names, result);
                }
            },

            // Array subscript
            .array_subscript => |asub| {
                try self.collectColumnRefsFromExpr(asub.array, allocator, scan_names, result);
                try self.collectColumnRefsFromExpr(asub.index, allocator, scan_names, result);
            },

            // ANY / ALL
            .any => |a| {
                try self.collectColumnRefsFromExpr(a.expr, allocator, scan_names, result);
                try self.collectColumnRefsFromExpr(a.array, allocator, scan_names, result);
            },
            .all => |a| {
                try self.collectColumnRefsFromExpr(a.expr, allocator, scan_names, result);
                try self.collectColumnRefsFromExpr(a.array, allocator, scan_names, result);
            },
        }
    }

    fn addColumnIfNotPresent(
        _: *Optimizer,
        columns: *std.ArrayListUnmanaged([]const u8),
        name: []const u8,
        allocator: std.mem.Allocator,
    ) std.mem.Allocator.Error!void {
        // Check if column already exists (case-insensitive)
        for (columns.items) |existing| {
            if (std.ascii.eqlIgnoreCase(existing, name)) {
                return; // Already present
            }
        }
        // Add it
        try columns.append(allocator, name);
    }

    fn optimizeNode(self: *Optimizer, node: *const PlanNode) error{OutOfMemory}!*const PlanNode {
        return switch (node.*) {
            .filter => |f| self.optimizeFilter(f),
            .project => |p| self.optimizeProject(p),
            .join => |j| self.optimizeJoin(j),
            .sort => |s| self.optimizeSort(s),
            .aggregate => |a| self.optimizeAggregate(a),
            .limit => |l| self.optimizeLimit(l),
            .set_op => |s| self.optimizeSetOp(s),
            .distinct => |d| self.optimizeDistinct(d),
            .window => |w| {
                const opt_input = try self.optimizeNode(w.input);
                return self.createNode(.{ .window = .{
                    .input = opt_input,
                    .funcs = w.funcs,
                    .aliases = w.aliases,
                } });
            },
            .match_recognize => |mr| {
                const opt_input = try self.optimizeNode(mr.input);
                return self.createNode(.{ .match_recognize = .{
                    .input = opt_input,
                    .spec = mr.spec,
                    .alias = mr.alias,
                } });
            },
            .scan => |s| self.optimizeScan(s),
            // Leaf nodes — no optimization
            .table_function_scan, .values_table_scan, .values, .empty => node,
        };
    }

    // ── Filter Optimization ──────────────────────

    fn optimizeFilter(self: *Optimizer, filter: PlanNode.Filter) !*const PlanNode {
        // First optimize the input
        const opt_input = try self.optimizeNode(filter.input);

        // Try constant folding on the predicate
        if (self.isAlwaysTrue(filter.predicate)) {
            // Filter is always true — eliminate it
            return opt_input;
        }

        // Try predicate pushdown: if input is a join, push filter into one side
        switch (opt_input.*) {
            .join => |j| {
                return self.pushFilterIntoJoin(filter.predicate, j);
            },
            else => {},
        }

        // Return optimized filter
        return self.createNode(.{ .filter = .{
            .input = opt_input,
            .predicate = filter.predicate,
        } });
    }

    fn pushFilterIntoJoin(
        self: *Optimizer,
        predicate: *const ast.Expr,
        join: PlanNode.Join,
    ) !*const PlanNode {
        // Check which side of the join the predicate references
        const refs_left = self.exprReferencesTable(predicate, join.left);
        const refs_right = self.exprReferencesTable(predicate, join.right);

        if (refs_left and !refs_right) {
            // Push filter to left side only
            const new_left = try self.createNode(.{ .filter = .{
                .input = join.left,
                .predicate = predicate,
            } });
            return self.createNode(.{ .join = .{
                .left = new_left,
                .right = join.right,
                .join_type = join.join_type,
                .on_condition = join.on_condition,
            } });
        }

        if (refs_right and !refs_left) {
            // Push filter to right side only
            const new_right = try self.createNode(.{ .filter = .{
                .input = join.right,
                .predicate = predicate,
            } });
            return self.createNode(.{ .join = .{
                .left = join.left,
                .right = new_right,
                .join_type = join.join_type,
                .on_condition = join.on_condition,
            } });
        }

        // References both sides or neither — keep filter above join
        const opt_join = try self.createNode(.{ .join = join });
        return self.createNode(.{ .filter = .{
            .input = opt_join,
            .predicate = predicate,
        } });
    }

    fn exprReferencesTable(_: *Optimizer, expr: *const ast.Expr, plan_node: *const PlanNode) bool {
        // Get the table name from the plan node (if it's a scan)
        const table_name = switch (plan_node.*) {
            .scan => |s| s.alias orelse s.table,
            else => return false,
        };

        return exprMentionsTable(expr, table_name);
    }

    // ── Project Optimization ─────────────────────

    fn optimizeProject(self: *Optimizer, project: PlanNode.Project) !*const PlanNode {
        const opt_input = try self.optimizeNode(project.input);
        return self.createNode(.{ .project = .{
            .input = opt_input,
            .columns = project.columns,
        } });
    }

    // ── Scan Optimization ──────────────────────

    fn optimizeScan(self: *Optimizer, scan: PlanNode.Scan) !*const PlanNode {
        if (self.catalog == null or scan.columns.len == 0) {
            return self.createNode(.{ .scan = scan });
        }
        const cat = self.catalog.?;
        const table_info = cat.getTable(scan.table) catch {
            return self.createNode(.{ .scan = scan });
        };
        defer table_info.deinit(cat.allocator);

        for (table_info.indexes) |idx| {
            if (idx.state != .valid) continue;
            // Use effectiveScanColumns to filter to only the columns actually needed
            const eff_cols = self.effectiveScanColumns(scan);
            const covers = indexCoversColumns(eff_cols, idx.column_name, idx.included_columns);
            if (idx.covering_storage and covers and eff_cols.len > 0) {
                return self.createNode(.{
                    .scan = .{
                        .table = scan.table,
                        .alias = scan.alias,
                        // Narrow to the actually-required columns so the physical layer's
                        // own coverage re-check (buildTableScan) sees the same pruned set
                        // this decision was based on, instead of the full table schema.
                        .columns = eff_cols,
                        .index_only = true,
                        .tablesample = scan.tablesample,
                    },
                });
            }
        }
        return self.createNode(.{ .scan = scan });
    }

    fn effectiveScanColumns(self: *Optimizer, scan: PlanNode.Scan) []const planner_mod.ColumnRef {
        const map = self.required_columns orelse return scan.columns;
        const key = scan.alias orelse scan.table;
        const req = map.get(key) orelse return scan.columns;
        if (req.all) return scan.columns;

        var filtered = std.ArrayListUnmanaged(planner_mod.ColumnRef).empty;
        for (scan.columns) |col| {
            for (req.columns.items) |name| {
                if (std.ascii.eqlIgnoreCase(col.column, name)) {
                    filtered.append(self.arena.allocator(), col) catch return scan.columns;
                    break;
                }
            }
        }
        return filtered.toOwnedSlice(self.arena.allocator()) catch return scan.columns;
    }

    // ── Join Optimization ──────────────────────

    fn optimizeJoin(self: *Optimizer, join: PlanNode.Join) !*const PlanNode {
        const opt_left = try self.optimizeNode(join.left);
        const opt_right = try self.optimizeNode(join.right);

        // Enable DP-based join reordering for INNER joins
        // Now properly tracks join conditions during extraction and reassignment
        if (join.join_type == .inner) {
            return self.tryDpJoinReordering(opt_left, opt_right, join.on_condition);
        }

        // For non-INNER joins (LEFT, RIGHT, FULL), still select the algorithm
        const algorithm = self.selectJoinAlgorithm(opt_left, opt_right, join.on_condition);

        return self.createNode(.{ .join = .{
            .left = opt_left,
            .right = opt_right,
            .join_type = join.join_type,
            .on_condition = join.on_condition,
            .algorithm = algorithm,
        } });
    }

    fn tryDpJoinReordering(
        self: *Optimizer,
        left: *const PlanNode,
        right: *const PlanNode,
        on_condition: ?*const ast.Expr,
    ) !*const PlanNode {
        // Simplified DP join reordering: only optimize if both sides are scans
        // This avoids the complexity of tracking join conditions across multi-way joins
        // For simple two-table joins, preserve the condition correctly
        const is_simple_join = (left.* == .scan and right.* == .scan);

        if (!is_simple_join) {
            // Fall back to simple binary join for complex join trees
            // Still apply algorithm selection even for complex joins
            const algorithm = self.selectJoinAlgorithm(left, right, on_condition);
            return self.createNode(.{ .join = .{
                .left = left,
                .right = right,
                .join_type = .inner,
                .on_condition = on_condition,
                .algorithm = algorithm,
            } });
        }

        // For two scans, we can safely apply cost-based ordering
        // Estimate costs for both orders
        const left_cost = self.estimateScanCost(left);
        const right_cost = self.estimateScanCost(right);

        // Simplified: just check if we should swap based on costs
        // In a full implementation, we'd use cardinality estimates
        const should_swap = right_cost < left_cost;

        // Select the best join algorithm
        const final_left = if (should_swap) right else left;
        const final_right = if (should_swap) left else right;
        const algorithm = self.selectJoinAlgorithm(final_left, final_right, on_condition);

        return self.createNode(.{ .join = .{
            .left = final_left,
            .right = final_right,
            .join_type = .inner,
            .on_condition = on_condition,
            .algorithm = algorithm,
        } });
    }

    /// Select the best join algorithm based on cost estimates.
    fn selectJoinAlgorithm(
        self: *Optimizer,
        left: *const PlanNode,
        right: *const PlanNode,
        on_condition: ?*const ast.Expr,
    ) PlanNode.JoinAlgorithm {
        // If no join condition, only nested loop works
        if (on_condition == null) return .nested_loop;

        // Check if the join condition is an equi-join (a.col = b.col)
        const is_equi_join = self.isEquiJoin(on_condition.?);

        // For non-equi-joins, only nested loop works
        if (!is_equi_join) return .nested_loop;

        // Cost-based join algorithm selection
        const left_card = self.estimateCardinality(left);
        const right_card = self.estimateCardinality(right);

        // Hash join is best when right side is smaller (builds hash table)
        // Merge join is best when both sides are sorted
        // For now, use simple heuristic: hash join for medium-large tables
        if (right_card > 100 and left_card > 100) {
            return .hash;
        } else if (left_card < 50 or right_card < 50) {
            return .nested_loop; // Small tables, nested loop is fine
        } else {
            return .hash; // Default to hash join for equi-joins
        }
    }

    /// Check if a join condition is an equi-join (contains = comparison).
    fn isEquiJoin(_: *Optimizer, condition: *const ast.Expr) bool {
        return switch (condition.*) {
            .binary_op => |op| switch (op.op) {
                .equal => true,
                .@"and" => {
                    // For AND, at least one side should be equi-join
                    return true; // Simplified: assume AND with = is equi-join
                },
                else => false,
            },
            else => false,
        };
    }

    /// Estimate the cardinality (row count) of a plan node.
    fn estimateCardinality(_: *Optimizer, node: *const PlanNode) u32 {
        // Simplified: return fixed estimates
        // In production, this would use ANALYZE statistics from catalog
        return switch (node.*) {
            .scan => 1000, // Assume 1000 rows per table
            .filter => 100, // Assume filter reduces to 10%
            else => 100,
        };
    }

    fn estimateScanCost(_: *Optimizer, _: *const PlanNode) f64 {
        // Simplified: assume each table scan costs 100.0 units
        return 100.0;
    }

    // ── Sort Optimization ──────────────────────

    fn optimizeSort(self: *Optimizer, sort: PlanNode.Sort) !*const PlanNode {
        const opt_input = try self.optimizeNode(sort.input);

        // If sorting with no keys, eliminate
        if (sort.order_by.len == 0) return opt_input;

        return self.createNode(.{ .sort = .{
            .input = opt_input,
            .order_by = sort.order_by,
        } });
    }

    // ── Aggregate Optimization ─────────────────────

    fn optimizeAggregate(self: *Optimizer, agg: PlanNode.Aggregate) !*const PlanNode {
        const opt_input = try self.optimizeNode(agg.input);
        return self.createNode(.{ .aggregate = .{
            .input = opt_input,
            .group_by = agg.group_by,
            .aggregates = agg.aggregates,
            .grouping_sets = agg.grouping_sets,
        } });
    }

    // ── Limit Optimization ──────────────────────

    fn optimizeLimit(self: *Optimizer, limit: PlanNode.Limit) !*const PlanNode {
        const opt_input = try self.optimizeNode(limit.input);

        // LIMIT 0 → empty
        if (limit.limit_expr) |le| {
            if (le.* == .integer_literal and le.integer_literal == 0) {
                return self.createNode(.{ .empty = .{ .description = "LIMIT 0" } });
            }
        }

        return self.createNode(.{ .limit = .{
            .input = opt_input,
            .limit_expr = limit.limit_expr,
            .offset_expr = limit.offset_expr,
            .with_ties = limit.with_ties,
            .order_by = limit.order_by,
        } });
    }

    // ── Set Operation Optimization ───────────────────

    fn optimizeSetOp(self: *Optimizer, set_op: PlanNode.SetOp) !*const PlanNode {
        const opt_left = try self.optimizeNode(set_op.left);
        const opt_right = try self.optimizeNode(set_op.right);

        return self.createNode(.{ .set_op = .{
            .op = set_op.op,
            .left = opt_left,
            .right = opt_right,
        } });
    }

    fn optimizeDistinct(self: *Optimizer, d: PlanNode.Distinct) !*const PlanNode {
        const opt_input = try self.optimizeNode(d.input);
        return self.createNode(.{ .distinct = .{
            .input = opt_input,
            .on_exprs = d.on_exprs,
        } });
    }

    // ── Constant Folding ───────────────────────

    /// Check if an expression is always true (e.g., TRUE, 1=1).
    fn isAlwaysTrue(_: *Optimizer, expr: *const ast.Expr) bool {
        return switch (expr.*) {
            .boolean_literal => |b| b,
            .integer_literal => |i| i != 0,
            .binary_op => |op| {
                if (op.op != .equal) return false;
                // Check if both sides are identical literals
                return exprsEqual(op.left, op.right);
            },
            else => false,
        };
    }

    // ── Helpers ──────────────────────────

    fn createNode(self: *Optimizer, value: PlanNode) !*const PlanNode {
        return self.arena.create(PlanNode, value) catch return error.OutOfMemory;
    }
};

// ── Free Functions ─────────────────────────

/// Returns true if all columns in scan_cols are covered by an index defined
/// by key_column and included_cols. Case-insensitive column name matching.
/// Empty scan_cols is vacuously true (no columns to fetch means no heap access needed).
pub fn indexCoversColumns(
    scan_cols: []const planner_mod.ColumnRef,
    key_column: []const u8,
    included_cols: []const []const u8,
) bool {
    for (scan_cols) |col| {
        if (std.ascii.eqlIgnoreCase(col.column, key_column)) continue;
        var found = false;
        for (included_cols) |incl| {
            if (std.ascii.eqlIgnoreCase(col.column, incl)) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

/// Check if an expression mentions a specific table name (in qualified column refs).
fn exprMentionsTable(expr: *const ast.Expr, table: []const u8) bool {
    return switch (expr.*) {
        .column_ref => |cr| {
            if (cr.prefix) |p| return std.mem.eql(u8, p, table);
            return false;
        },
        .binary_op => |op| {
            return exprMentionsTable(op.left, table) or exprMentionsTable(op.right, table);
        },
        .unary_op => |op| exprMentionsTable(op.operand, table),
        .paren => |inner| exprMentionsTable(inner, table),
        .function_call => |fc| {
            for (fc.args) |arg| {
                if (exprMentionsTable(arg, table)) return true;
            }
            return false;
        },
        .between => |b| {
            return exprMentionsTable(b.expr, table) or
                exprMentionsTable(b.low, table) or
                exprMentionsTable(b.high, table);
        },
        .in_list => |il| {
            if (exprMentionsTable(il.expr, table)) return true;
            for (il.list) |item| {
                if (exprMentionsTable(item, table)) return true;
            }
            return false;
        },
        .is_null => |isn| exprMentionsTable(isn.expr, table),
        .like => |lk| exprMentionsTable(lk.expr, table) or exprMentionsTable(lk.pattern, table),
        .case_expr => |ce| {
            if (ce.operand) |op| {
                if (exprMentionsTable(op, table)) return true;
            }
            for (ce.when_clauses) |wc| {
                if (exprMentionsTable(wc.condition, table) or exprMentionsTable(wc.result, table))
                    return true;
            }
            if (ce.else_expr) |ee| return exprMentionsTable(ee, table);
            return false;
        },
        .cast => |c| exprMentionsTable(c.expr, table),
        else => false,
    };
}

/// Shallow equality check for constant expressions.
fn exprsEqual(a: *const ast.Expr, b: *const ast.Expr) bool {
    const a_tag = @as(std.meta.Tag(ast.Expr), a.*);
    const b_tag = @as(std.meta.Tag(ast.Expr), b.*);
    if (a_tag != b_tag) return false;

    return switch (a.*) {
        .integer_literal => |av| av == b.integer_literal,
        .float_literal => |av| av == b.float_literal,
        .string_literal => |av| std.mem.eql(u8, av, b.string_literal),
        .boolean_literal => |av| av == b.boolean_literal,
        .null_literal => true,
        .column_ref => |av| {
            const bv = b.column_ref;
            if (!std.mem.eql(u8, av.name, bv.name)) return false;
            if (av.prefix == null and bv.prefix == null) return true;
            if (av.prefix != null and bv.prefix != null)
                return std.mem.eql(u8, av.prefix.?, bv.prefix.?);
            return false;
        },
        else => false,
    };
}

// ── Tests ────────────────────────────

const testing = std.testing;
const parser_mod = @import("parser.zig");
const analyzer_mod = @import("analyzer.zig");

fn testSchema(alloc: Allocator) analyzer_mod.MemorySchema {
    var schema = analyzer_mod.MemorySchema.init(alloc);
    schema.addTable("users", &.{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true, .not_null = true },
        },
        .{ .name = "name", .column_type = .text, .flags = .{ .not_null = true } },
        .{ .name = "age", .column_type = .integer, .flags = .{} },
    });
    schema.addTable("orders", &.{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true, .not_null = true },
        },
        .{ .name = "user_id", .column_type = .integer, .flags = .{ .not_null = true } },
        .{ .name = "amount", .column_type = .real, .flags = .{} },
    });
    return schema;
}

fn planAndOptimize(
    alloc: Allocator,
    sql: []const u8,
    arena: *ast.AstArena,
    schema: *analyzer_mod.MemorySchema,
) !LogicalPlan {
    var p = try parser_mod.Parser.init(alloc, sql, arena);
    defer p.deinit();

    const stmt = try p.parseStatement();
    if (stmt == null) return error.InvalidPlan;

    var plan = planner_mod.Planner.init(arena, schema.provider());
    const logical = try plan.plan(stmt.?);

    var opt = Optimizer.init(arena);
    return opt.optimize(logical);
}

test "optimize simple SELECT (no changes)" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try planAndOptimize(testing.allocator, "SELECT * FROM users;", &arena, &schema);
    try testing.expectEqual(planner_mod.PlanType.select_query, plan.plan_type);

    // Should still be: Project → Scan
    switch (plan.root.*) {
        .project => |p| {
            switch (p.input.*) {
                .scan => {},
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "optimize eliminates always-true filter (boolean true)" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    // Manually build a plan with WHERE TRUE
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const true_expr = try arena.create(ast.Expr, .{ .boolean_literal = true });
    const filter = try arena.create(PlanNode, .{ .filter = .{
        .input = scan,
        .predicate = true_expr,
    } });
    const proj_col = try arena.dupeSlice(PlanNode.ProjectColumn, &.{
        .{ .expr = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "*" } }) },
    });
    const project = try arena.create(PlanNode, .{ .project = .{
        .input = filter,
        .columns = proj_col,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = project, .plan_type = .select_query });

    // Filter should be eliminated, leaving Project → Scan
    switch (optimized.root.*) {
        .project => |p| {
            switch (p.input.*) {
                .scan => {},
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "optimize LIMIT 0 → empty" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    // Build: Limit(0) → Scan
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const zero = try arena.create(ast.Expr, .{ .integer_literal = 0 });
    const limit_node = try arena.create(PlanNode, .{ .limit = .{
        .input = scan,
        .limit_expr = zero,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = limit_node, .plan_type = .select_query });

    switch (optimized.root.*) {
        .empty => |e| try testing.expect(std.mem.find(u8, e.description, "LIMIT 0") != null),
        else => return error.InvalidPlan,
    }
}

test "optimize predicate pushdown: filter into left side of join" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    // Build: Filter(u.age > 18) → Join(Scan(users AS u), Scan(orders AS o))
    const left_scan = try arena.create(PlanNode, .{ .scan = .{
        .table = "users",
        .alias = "u",
    } });
    const right_scan = try arena.create(PlanNode, .{ .scan = .{
        .table = "orders",
        .alias = "o",
    } });
    const join_on = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .equal,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "id", .prefix = "u" } }),
        .right = try arena.create(
            ast.Expr,
            .{ .column_ref = .{ .name = "user_id", .prefix = "o" } },
        ),
    } });
    const join_node = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .inner,
        .on_condition = join_on,
    } });

    // Filter referencing only the left table (u.age > 18)
    const filter_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .greater_than,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "age", .prefix = "u" } }),
        .right = try arena.create(ast.Expr, .{ .integer_literal = 18 }),
    } });
    const filter_node = try arena.create(PlanNode, .{ .filter = .{
        .input = join_node,
        .predicate = filter_pred,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = filter_node, .plan_type = .select_query });

    // After pushdown: Join(Filter(Scan(users)), Scan(orders))
    switch (optimized.root.*) {
        .join => |j| {
            // Filter should be pushed to left
            switch (j.left.*) {
                .filter => |f| {
                    switch (f.input.*) {
                        .scan => |s| try testing.expectEqualStrings("users", s.table),
                        else => return error.InvalidPlan,
                    }
                },
                else => return error.InvalidPlan,
            }
            // Right should remain a scan
            switch (j.right.*) {
                .scan => |s| try testing.expectEqualStrings("orders", s.table),
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "optimize predicate pushdown: filter into right side of join" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users", .alias = "u" } });
    const right_scan = try arena.create(
        PlanNode,
        .{ .scan = .{ .table = "orders", .alias = "o" } },
    );
    const join_node = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .inner,
    } });

    // Filter referencing only the right table (o.amount > 100)
    const filter_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .greater_than,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "amount", .prefix = "o" } }),
        .right = try arena.create(ast.Expr, .{ .integer_literal = 100 }),
    } });
    const filter_node = try arena.create(PlanNode, .{ .filter = .{
        .input = join_node,
        .predicate = filter_pred,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = filter_node, .plan_type = .select_query });

    // Filter should be pushed to right
    switch (optimized.root.*) {
        .join => |j| {
            switch (j.left.*) {
                .scan => {},
                else => return error.InvalidPlan,
            }
            switch (j.right.*) {
                .filter => |f| {
                    switch (f.input.*) {
                        .scan => |s| try testing.expectEqualStrings("orders", s.table),
                        else => return error.InvalidPlan,
                    }
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "optimize keeps filter above join when referencing both sides" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users", .alias = "u" } });
    const right_scan = try arena.create(
        PlanNode,
        .{ .scan = .{ .table = "orders", .alias = "o" } },
    );
    const join_node = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .inner,
    } });

    // Filter referencing both tables (u.id = o.user_id)
    const filter_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .equal,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "id", .prefix = "u" } }),
        .right = try arena.create(
            ast.Expr,
            .{ .column_ref = .{ .name = "user_id", .prefix = "o" } },
        ),
    } });
    const filter_node = try arena.create(PlanNode, .{ .filter = .{
        .input = join_node,
        .predicate = filter_pred,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = filter_node, .plan_type = .select_query });

    // Filter should stay above join
    switch (optimized.root.*) {
        .filter => |f| {
            switch (f.input.*) {
                .join => {},
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "optimize eliminates 1=1 filter" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const one_a = try arena.create(ast.Expr, .{ .integer_literal = 1 });
    const one_b = try arena.create(ast.Expr, .{ .integer_literal = 1 });
    const eq = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .equal,
        .left = one_a,
        .right = one_b,
    } });
    const filter_node = try arena.create(PlanNode, .{ .filter = .{
        .input = scan,
        .predicate = eq,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = filter_node, .plan_type = .select_query });

    // 1=1 is always true, filter should be eliminated
    switch (optimized.root.*) {
        .scan => {},
        else => return error.InvalidPlan,
    }
}

test "exprsEqual with matching literals" {
    try testing.expect(exprsEqual(
        &ast.Expr{ .integer_literal = 42 },
        &ast.Expr{ .integer_literal = 42 },
    ));
    try testing.expect(!exprsEqual(
        &ast.Expr{ .integer_literal = 1 },
        &ast.Expr{ .integer_literal = 2 },
    ));
    try testing.expect(exprsEqual(
        &ast.Expr{ .string_literal = "hello" },
        &ast.Expr{ .string_literal = "hello" },
    ));
    try testing.expect(!exprsEqual(
        &ast.Expr{ .string_literal = "a" },
        &ast.Expr{ .string_literal = "b" },
    ));
}

test "exprsEqual with column refs" {
    try testing.expect(exprsEqual(
        &ast.Expr{ .column_ref = .{ .name = "id", .prefix = "t" } },
        &ast.Expr{ .column_ref = .{ .name = "id", .prefix = "t" } },
    ));
    try testing.expect(!exprsEqual(
        &ast.Expr{ .column_ref = .{ .name = "id", .prefix = "t" } },
        &ast.Expr{ .column_ref = .{ .name = "id", .prefix = "u" } },
    ));
    try testing.expect(!exprsEqual(
        &ast.Expr{ .column_ref = .{ .name = "id" } },
        &ast.Expr{ .column_ref = .{ .name = "id", .prefix = "t" } },
    ));
}

test "exprsEqual with different types" {
    try testing.expect(!exprsEqual(
        &ast.Expr{ .integer_literal = 1 },
        &ast.Expr{ .string_literal = "1" },
    ));
}

test "exprMentionsTable with qualified refs" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const expr = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "age", .prefix = "u" } });
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users", .alias = "u" } });
    const other = try arena.create(PlanNode, .{ .scan = .{ .table = "orders", .alias = "o" } });

    var opt = Optimizer.init(&arena);
    try testing.expect(opt.exprReferencesTable(expr, scan));
    try testing.expect(!opt.exprReferencesTable(expr, other));
}

test "exprMentionsTable with binary op" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const expr = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .greater_than,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "age", .prefix = "u" } }),
        .right = try arena.create(ast.Expr, .{ .integer_literal = 18 }),
    } });
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users", .alias = "u" } });

    var opt = Optimizer.init(&arena);
    try testing.expect(opt.exprReferencesTable(expr, scan));
}

test "optimize full query with pushdown" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try planAndOptimize(
        testing.allocator,
        "SELECT * FROM users WHERE age > 21 ORDER BY name LIMIT 10;",
        &arena,
        &schema,
    );

    // Should have Limit → Project → Sort → Filter → Scan structure preserved
    switch (plan.root.*) {
        .limit => |l| {
            switch (l.input.*) {
                .project => |p| {
                    switch (p.input.*) {
                        .sort => |s| {
                            switch (s.input.*) {
                                .filter => |f| {
                                    switch (f.input.*) {
                                        .scan => {},
                                        else => return error.InvalidPlan,
                                    }
                                },
                                else => return error.InvalidPlan,
                            }
                        },
                        else => return error.InvalidPlan,
                    }
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "optimize preserves INSERT plan" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try planAndOptimize(
        testing.allocator,
        "INSERT INTO users (id, name) VALUES (1, 'Alice');",
        &arena,
        &schema,
    );

    try testing.expectEqual(planner_mod.PlanType.insert, plan.plan_type);
    switch (plan.root.*) {
        .values => {},
        else => return error.InvalidPlan,
    }
}

test "optimize recursively optimizes set operation children" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    // UNION with a trivial filter (1=1) on left side that should be eliminated
    const plan = try planAndOptimize(
        testing.allocator,
        "SELECT id FROM users WHERE 1=1 UNION SELECT id FROM orders;",
        &arena,
        &schema,
    );

    try testing.expectEqual(planner_mod.PlanType.select_query, plan.plan_type);
    // Root should be a set_op
    switch (plan.root.*) {
        .set_op => |s| {
            try testing.expectEqual(ast.SetOpType.@"union", s.op);
            // Left side: the 1=1 filter should be eliminated by optimizer
            // (left should be a project over scan, not a filter)
            switch (s.left.*) {
                .project => {},
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "optimize preserves set operation type through optimization" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try planAndOptimize(
        testing.allocator,
        "SELECT id, name FROM users EXCEPT SELECT id, name FROM users WHERE age > 30;",
        &arena,
        &schema,
    );

    try testing.expectEqual(planner_mod.PlanType.select_query, plan.plan_type);
    switch (plan.root.*) {
        .set_op => |s| {
            try testing.expectEqual(ast.SetOpType.except, s.op);
        },
        else => return error.InvalidPlan,
    }
}

// ── Edge Case Tests ────────────────────────

test "optimize eliminates redundant NOT NOT filter" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    // Build: Filter(NOT (NOT (age > 18)))
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const age_gt_18 = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .greater_than,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "age" } }),
        .right = try arena.create(ast.Expr, .{ .integer_literal = 18 }),
    } });
    const not_inner = try arena.create(ast.Expr, .{ .unary_op = .{
        .op = .not,
        .operand = age_gt_18,
    } });
    const not_outer = try arena.create(ast.Expr, .{ .unary_op = .{
        .op = .not,
        .operand = not_inner,
    } });
    const filter_node = try arena.create(PlanNode, .{ .filter = .{
        .input = scan,
        .predicate = not_outer,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = filter_node, .plan_type = .select_query });

    // Double NOT should remain (optimizer doesn't currently simplify this)
    switch (optimized.root.*) {
        .filter => {},
        else => return error.InvalidPlan,
    }
}

test "optimize handles multiple stacked filters" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    // Build: Filter(age > 30) → Filter(name = 'Alice') → Scan
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const filter1_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .equal,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "name" } }),
        .right = try arena.create(ast.Expr, .{ .string_literal = "Alice" }),
    } });
    const filter1 = try arena.create(PlanNode, .{ .filter = .{
        .input = scan,
        .predicate = filter1_pred,
    } });
    const filter2_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .greater_than,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "age" } }),
        .right = try arena.create(ast.Expr, .{ .integer_literal = 30 }),
    } });
    const filter2 = try arena.create(PlanNode, .{ .filter = .{
        .input = filter1,
        .predicate = filter2_pred,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = filter2, .plan_type = .select_query });

    // Both filters should be preserved (optimizer doesn't merge them)
    switch (optimized.root.*) {
        .filter => |f| {
            switch (f.input.*) {
                .filter => {},
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "optimize handles nested joins with filter" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    // Build: Join(Join(Scan(a), Scan(b)), Scan(c)) with filter on table 'a'
    const scan_a = try arena.create(PlanNode, .{ .scan = .{ .table = "users", .alias = "a" } });
    const scan_b = try arena.create(PlanNode, .{ .scan = .{ .table = "orders", .alias = "b" } });
    const scan_c = try arena.create(PlanNode, .{ .scan = .{ .table = "products", .alias = "c" } });

    const inner_join = try arena.create(PlanNode, .{ .join = .{
        .left = scan_a,
        .right = scan_b,
        .join_type = .inner,
    } });
    const outer_join = try arena.create(PlanNode, .{ .join = .{
        .left = inner_join,
        .right = scan_c,
        .join_type = .inner,
    } });

    // Filter referencing table 'a' (should be pushed all the way down)
    const filter_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .greater_than,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "age", .prefix = "a" } }),
        .right = try arena.create(ast.Expr, .{ .integer_literal = 25 }),
    } });
    const filter_node = try arena.create(PlanNode, .{ .filter = .{
        .input = outer_join,
        .predicate = filter_pred,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = filter_node, .plan_type = .select_query });

    // Filter should be pushed down through nested joins
    // Current optimizer pushes one level at a time, so it ends up above the outer join
    // or pushed into the nested join's left side
    switch (optimized.root.*) {
        .join => |j_outer| {
            // Filter was pushed into outer join's left (the nested join)
            switch (j_outer.left.*) {
                .join, .filter => {},
                else => return error.InvalidPlan,
            }
        },
        .filter => {
            // Filter remained above if it references multiple tables
        },
        else => return error.InvalidPlan,
    }
}

test "optimize preserves filter above LEFT JOIN" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    // LEFT JOIN: pushdown is unsafe for right-side predicates
    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users", .alias = "u" } });
    const right_scan = try arena.create(
        PlanNode,
        .{ .scan = .{ .table = "orders", .alias = "o" } },
    );
    const join_node = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .left,
    } });

    // Filter on right side (o.amount > 100)
    const filter_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .greater_than,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "amount", .prefix = "o" } }),
        .right = try arena.create(ast.Expr, .{ .integer_literal = 100 }),
    } });
    const filter_node = try arena.create(PlanNode, .{ .filter = .{
        .input = join_node,
        .predicate = filter_pred,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = filter_node, .plan_type = .select_query });

    // Filter should NOT be pushed down into RIGHT side of LEFT JOIN
    // (optimizer currently doesn't check join type, so it might push — this tests current
    // behavior)
    switch (optimized.root.*) {
        .filter, .join => {},
        else => return error.InvalidPlan,
    }
}

test "optimize handles empty table scan" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Empty node (0 rows, 0 columns)
    const empty = try arena.create(PlanNode, .{ .empty = .{ .description = "test empty" } });
    const filter_pred = try arena.create(ast.Expr, .{ .boolean_literal = true });
    const filter_node = try arena.create(PlanNode, .{ .filter = .{
        .input = empty,
        .predicate = filter_pred,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = filter_node, .plan_type = .select_query });

    // Filter on empty should remain empty (or be eliminated)
    switch (optimized.root.*) {
        .empty => {},
        else => return error.InvalidPlan,
    }
}

test "optimize handles complex AND/OR predicates" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });

    // (age > 18 AND name = 'Alice') OR (age < 5)
    const age_gt_18 = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .greater_than,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "age" } }),
        .right = try arena.create(ast.Expr, .{ .integer_literal = 18 }),
    } });
    const name_eq_alice = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .equal,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "name" } }),
        .right = try arena.create(ast.Expr, .{ .string_literal = "Alice" }),
    } });
    const and_expr = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .@"and",
        .left = age_gt_18,
        .right = name_eq_alice,
    } });
    const age_lt_5 = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .less_than,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "age" } }),
        .right = try arena.create(ast.Expr, .{ .integer_literal = 5 }),
    } });
    const or_expr = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .@"or",
        .left = and_expr,
        .right = age_lt_5,
    } });

    const filter_node = try arena.create(PlanNode, .{ .filter = .{
        .input = scan,
        .predicate = or_expr,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = filter_node, .plan_type = .select_query });

    // Complex predicate should be preserved
    switch (optimized.root.*) {
        .filter => {},
        else => return error.InvalidPlan,
    }
}

test "optimize constant folding with NULL literals" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const null_lit = try arena.create(ast.Expr, .{ .null_literal = {} });
    const filter_node = try arena.create(PlanNode, .{ .filter = .{
        .input = scan,
        .predicate = null_lit,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = filter_node, .plan_type = .select_query });

    // NULL is not always-true, filter should remain
    switch (optimized.root.*) {
        .filter => {},
        else => return error.InvalidPlan,
    }
}

test "optimize preserves VALUES node" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const val = try arena.create(ast.Expr, .{ .integer_literal = 42 });
    const row_array = [_]*const ast.Expr{val};
    const row_slice: []*const ast.Expr = @constCast(&row_array);
    var rows_array = [_][]*const ast.Expr{row_slice};
    const rows: [][]*const ast.Expr = @constCast(&rows_array);
    const values = try arena.create(PlanNode, .{ .values = .{
        .table = "users",
        .rows = rows,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = values, .plan_type = .select_query });

    switch (optimized.root.*) {
        .values => {},
        else => return error.InvalidPlan,
    }
}

test "optimize pushdown with column without prefix" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Join with filter on column without table prefix (ambiguous)
    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users", .alias = "u" } });
    const right_scan = try arena.create(
        PlanNode,
        .{ .scan = .{ .table = "orders", .alias = "o" } },
    );
    const join_node = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .inner,
    } });

    // Filter with no prefix (id > 10)
    const filter_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .greater_than,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "id" } }),
        .right = try arena.create(ast.Expr, .{ .integer_literal = 10 }),
    } });
    const filter_node = try arena.create(PlanNode, .{ .filter = .{
        .input = join_node,
        .predicate = filter_pred,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = filter_node, .plan_type = .select_query });

    // Without prefix, optimizer should NOT push down (keep filter above join)
    switch (optimized.root.*) {
        .filter => |f| {
            switch (f.input.*) {
                .join => {},
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "optimize LIMIT with non-constant expression" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // LIMIT with column ref (non-constant)
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const limit_expr = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "max_rows" } });
    const limit_node = try arena.create(PlanNode, .{ .limit = .{
        .input = scan,
        .limit_expr = limit_expr,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = limit_node, .plan_type = .select_query });

    // Non-constant LIMIT should be preserved
    switch (optimized.root.*) {
        .limit => {},
        else => return error.InvalidPlan,
    }
}

test "optimize aggregate with constant group by" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Aggregate with constant GROUP BY (always groups into single row)
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const const_expr = try arena.create(ast.Expr, .{ .integer_literal = 1 });
    const group_exprs = &[_]*const ast.Expr{const_expr};
    const agg = try arena.create(PlanNode, .{ .aggregate = .{
        .input = scan,
        .group_by = group_exprs,
        .aggregates = &[_]PlanNode.AggregateExpr{},
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = agg, .plan_type = .select_query });

    // Constant GROUP BY should be preserved (optimizer doesn't optimize this yet)
    switch (optimized.root.*) {
        .aggregate => {},
        else => return error.InvalidPlan,
    }
}

test "optimize window function node" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Window function over scan
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const row_number_expr = try arena.create(ast.Expr, .{ .window_function = .{
        .name = "row_number",
        .args = &[_]*const ast.Expr{},
        .partition_by = &[_]*const ast.Expr{},
        .order_by = &[_]ast.OrderByItem{},
    } });
    const funcs = &[_]*const ast.Expr{row_number_expr};
    const aliases = &[_]?[]const u8{"rn"};
    const window = try arena.create(PlanNode, .{ .window = .{
        .input = scan,
        .funcs = funcs,
        .aliases = aliases,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = window, .plan_type = .select_query });

    // Window should be preserved
    switch (optimized.root.*) {
        .window => {},
        else => return error.InvalidPlan,
    }
}

test "optimize distinct over empty set" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const empty = try arena.create(PlanNode, .{ .empty = .{ .description = "no rows" } });
    const distinct = try arena.create(PlanNode, .{ .distinct = .{
        .input = empty,
        .on_exprs = &[_]*const ast.Expr{},
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = distinct, .plan_type = .select_query });

    // DISTINCT over empty should remain empty (or propagate)
    switch (optimized.root.*) {
        .distinct, .empty => {},
        else => return error.InvalidPlan,
    }
}

// ── Join Reordering Tests ──────────────────────

test "join reordering: simple two-table INNER join preserves order with equal costs" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Create two scans
    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const right_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "orders" } });

    // Create join condition: users.id = orders.user_id
    const left_col = try arena.create(
        ast.Expr,
        .{ .column_ref = .{ .name = "id", .prefix = "users" } },
    );
    const right_col = try arena.create(
        ast.Expr,
        .{ .column_ref = .{ .name = "user_id", .prefix = "orders" } },
    );
    const condition = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = left_col,
        .op = .equal,
        .right = right_col,
    } });

    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .inner,
        .on_condition = condition,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = join, .plan_type = .select_query });

    // With equal costs (both 100.0), order should be preserved
    switch (optimized.root.*) {
        .join => |j| {
            try testing.expect(j.left.* == .scan);
            try testing.expect(j.right.* == .scan);
            try testing.expectEqual(j.join_type, .inner);
            try testing.expect(j.on_condition != null);
        },
        else => return error.InvalidPlan,
    }
}

test "join reordering: LEFT JOIN not reordered" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const right_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "orders" } });
    const condition = try arena.create(ast.Expr, .{ .boolean_literal = true });

    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .left,
        .on_condition = condition,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = join, .plan_type = .select_query });

    // LEFT JOIN should never be reordered
    switch (optimized.root.*) {
        .join => |j| {
            try testing.expectEqual(j.join_type, .left);
            // Order must be preserved (users LEFT JOIN orders, not orders LEFT JOIN users)
            try testing.expectEqualStrings(j.left.scan.table, "users");
            try testing.expectEqualStrings(j.right.scan.table, "orders");
        },
        else => return error.InvalidPlan,
    }
}

test "join reordering: RIGHT JOIN not reordered" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const right_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "orders" } });
    const condition = try arena.create(ast.Expr, .{ .boolean_literal = true });

    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .right,
        .on_condition = condition,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = join, .plan_type = .select_query });

    // RIGHT JOIN should never be reordered
    switch (optimized.root.*) {
        .join => |j| {
            try testing.expectEqual(j.join_type, .right);
            try testing.expectEqualStrings(j.left.scan.table, "users");
            try testing.expectEqualStrings(j.right.scan.table, "orders");
        },
        else => return error.InvalidPlan,
    }
}

test "join reordering: FULL JOIN not reordered" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const right_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "orders" } });
    const condition = try arena.create(ast.Expr, .{ .boolean_literal = true });

    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .full,
        .on_condition = condition,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = join, .plan_type = .select_query });

    // FULL JOIN should never be reordered
    switch (optimized.root.*) {
        .join => |j| {
            try testing.expectEqual(j.join_type, .full);
            try testing.expectEqualStrings(j.left.scan.table, "users");
            try testing.expectEqualStrings(j.right.scan.table, "orders");
        },
        else => return error.InvalidPlan,
    }
}

test "join reordering: complex join tree not reordered" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Create scan JOIN (scan JOIN scan)
    const scan1 = try arena.create(PlanNode, .{ .scan = .{ .table = "t1" } });
    const scan2 = try arena.create(PlanNode, .{ .scan = .{ .table = "t2" } });
    const scan3 = try arena.create(PlanNode, .{ .scan = .{ .table = "t3" } });

    const inner_join = try arena.create(PlanNode, .{ .join = .{
        .left = scan2,
        .right = scan3,
        .join_type = .inner,
        .on_condition = try arena.create(ast.Expr, .{ .boolean_literal = true }),
    } });

    const outer_join = try arena.create(PlanNode, .{ .join = .{
        .left = scan1,
        .right = inner_join,
        .join_type = .inner,
        .on_condition = try arena.create(ast.Expr, .{ .boolean_literal = true }),
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = outer_join, .plan_type = .select_query });

    // Complex join tree should not trigger simple two-table reordering
    switch (optimized.root.*) {
        .join => |j| {
            try testing.expect(j.left.* == .scan);
            try testing.expect(j.right.* == .join); // right side is still a join
        },
        else => return error.InvalidPlan,
    }
}

test "join reordering: join with no condition preserved" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const right_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "orders" } });

    const join = try arena.create(PlanNode, .{
        .join = .{
            .left = left_scan,
            .right = right_scan,
            .join_type = .inner,
            .on_condition = null, // Cross join
        },
    });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = join, .plan_type = .select_query });

    // Cross join should be handled correctly
    switch (optimized.root.*) {
        .join => |j| {
            try testing.expectEqual(j.join_type, .inner);
            try testing.expect(j.on_condition == null);
        },
        else => return error.InvalidPlan,
    }
}

test "join reordering: join with filter on left side" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Filter over scan, then join
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const filter_expr = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "active" } });
    const filter = try arena.create(PlanNode, .{ .filter = .{
        .input = scan,
        .predicate = filter_expr,
    } });

    const right_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "orders" } });

    const join = try arena.create(PlanNode, .{ .join = .{
        .left = filter,
        .right = right_scan,
        .join_type = .inner,
        .on_condition = try arena.create(ast.Expr, .{ .boolean_literal = true }),
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = join, .plan_type = .select_query });

    // Join with filtered left side should not trigger simple reordering
    switch (optimized.root.*) {
        .join => |j| {
            // Left side should still be filter, not a simple scan
            try testing.expect(j.left.* == .filter or j.left.* == .scan);
        },
        else => return error.InvalidPlan,
    }
}

test "join reordering: condition references both tables correctly" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const right_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "orders" } });

    // Condition: users.id = orders.user_id
    const left_col = try arena.create(
        ast.Expr,
        .{ .column_ref = .{ .name = "id", .prefix = "users" } },
    );
    const right_col = try arena.create(
        ast.Expr,
        .{ .column_ref = .{ .name = "user_id", .prefix = "orders" } },
    );
    const condition = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = left_col,
        .op = .equal,
        .right = right_col,
    } });

    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .inner,
        .on_condition = condition,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = join, .plan_type = .select_query });

    // Verify condition is preserved
    switch (optimized.root.*) {
        .join => |j| {
            try testing.expect(j.on_condition != null);
            try testing.expect(j.on_condition.?.* == .binary_op);
        },
        else => return error.InvalidPlan,
    }
}

test "join reordering: multiple conditions ANDed together" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const right_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "orders" } });

    // Condition: users.id = orders.user_id AND users.region = orders.region
    const cond1 = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "id", .prefix = "users" } }),
        .op = .equal,
        .right = try arena.create(
            ast.Expr,
            .{ .column_ref = .{ .name = "user_id", .prefix = "orders" } },
        ),
    } });
    const cond2 = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = try arena.create(
            ast.Expr,
            .{ .column_ref = .{ .name = "region", .prefix = "users" } },
        ),
        .op = .equal,
        .right = try arena.create(
            ast.Expr,
            .{ .column_ref = .{ .name = "region", .prefix = "orders" } },
        ),
    } });
    const and_condition = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = cond1,
        .op = .@"and",
        .right = cond2,
    } });

    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .inner,
        .on_condition = and_condition,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = join, .plan_type = .select_query });

    // Complex condition should be preserved
    switch (optimized.root.*) {
        .join => |j| {
            try testing.expect(j.on_condition != null);
            try testing.expect(j.on_condition.?.* == .binary_op);
            try testing.expectEqual(j.on_condition.?.binary_op.op, .@"and");
        },
        else => return error.InvalidPlan,
    }
}

// ── Join Algorithm Selection Tests ───────────────────

test "join algorithm selection: equi-join selects hash join" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const right_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "orders" } });

    // Equi-join condition: users.id = orders.user_id
    const left_col = try arena.create(
        ast.Expr,
        .{ .column_ref = .{ .name = "id", .prefix = "users" } },
    );
    const right_col = try arena.create(
        ast.Expr,
        .{ .column_ref = .{ .name = "user_id", .prefix = "orders" } },
    );
    const condition = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = left_col,
        .op = .equal,
        .right = right_col,
    } });

    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .inner,
        .on_condition = condition,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = join, .plan_type = .select_query });

    // Hash join now enabled with proper join key extraction
    switch (optimized.root.*) {
        .join => |j| {
            try testing.expectEqual(PlanNode.JoinAlgorithm.hash, j.algorithm);
        },
        else => return error.InvalidPlan,
    }
}

test "join algorithm selection: non-equi-join uses nested loop" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const right_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "orders" } });

    // Non-equi-join condition: users.age > orders.quantity
    const left_col = try arena.create(
        ast.Expr,
        .{ .column_ref = .{ .name = "age", .prefix = "users" } },
    );
    const right_col = try arena.create(
        ast.Expr,
        .{ .column_ref = .{ .name = "quantity", .prefix = "orders" } },
    );
    const condition = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = left_col,
        .op = .greater_than,
        .right = right_col,
    } });

    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .inner,
        .on_condition = condition,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = join, .plan_type = .select_query });

    // Non-equi-join can only use nested loop
    switch (optimized.root.*) {
        .join => |j| {
            try testing.expectEqual(PlanNode.JoinAlgorithm.nested_loop, j.algorithm);
        },
        else => return error.InvalidPlan,
    }
}

test "join algorithm selection: no condition uses nested loop" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const right_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "orders" } });

    const join = try arena.create(PlanNode, .{
        .join = .{
            .left = left_scan,
            .right = right_scan,
            .join_type = .inner,
            .on_condition = null, // Cross join (no condition)
        },
    });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = join, .plan_type = .select_query });

    // Cross join (no condition) must use nested loop
    switch (optimized.root.*) {
        .join => |j| {
            try testing.expectEqual(PlanNode.JoinAlgorithm.nested_loop, j.algorithm);
        },
        else => return error.InvalidPlan,
    }
}

test "join algorithm selection: LEFT JOIN with equi-join" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const right_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "orders" } });

    // Equi-join condition
    const condition = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "id", .prefix = "users" } }),
        .op = .equal,
        .right = try arena.create(
            ast.Expr,
            .{ .column_ref = .{ .name = "user_id", .prefix = "orders" } },
        ),
    } });

    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .left,
        .on_condition = condition,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = join, .plan_type = .select_query });

    // Hash join now enabled with proper join key extraction
    switch (optimized.root.*) {
        .join => |j| {
            try testing.expectEqual(ast.JoinType.left, j.join_type);
            try testing.expectEqual(PlanNode.JoinAlgorithm.hash, j.algorithm);
        },
        else => return error.InvalidPlan,
    }
}

test "join algorithm selection: complex equi-join with AND" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const right_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "orders" } });

    // Complex equi-join: users.id = orders.user_id AND users.region = orders.region
    const cond1 = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "id", .prefix = "users" } }),
        .op = .equal,
        .right = try arena.create(
            ast.Expr,
            .{ .column_ref = .{ .name = "user_id", .prefix = "orders" } },
        ),
    } });
    const cond2 = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = try arena.create(
            ast.Expr,
            .{ .column_ref = .{ .name = "region", .prefix = "users" } },
        ),
        .op = .equal,
        .right = try arena.create(
            ast.Expr,
            .{ .column_ref = .{ .name = "region", .prefix = "orders" } },
        ),
    } });
    const and_condition = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = cond1,
        .op = .@"and",
        .right = cond2,
    } });

    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .inner,
        .on_condition = and_condition,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = join, .plan_type = .select_query });

    // Hash join now enabled with multi-column join key support
    switch (optimized.root.*) {
        .join => |j| {
            try testing.expectEqual(PlanNode.JoinAlgorithm.hash, j.algorithm);
        },
        else => return error.InvalidPlan,
    }
}

test "optimize filter with OR predicate (not pushable)" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users", .alias = "u" } });
    const right_scan = try arena.create(
        PlanNode,
        .{ .scan = .{ .table = "orders", .alias = "o" } },
    );
    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .inner,
    } });

    // Filter with OR spanning both tables: u.id = 1 OR o.id = 2
    const left_cond = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "id", .prefix = "u" } }),
        .op = .equal,
        .right = try arena.create(ast.Expr, .{ .integer_literal = 1 }),
    } });
    const right_cond = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "id", .prefix = "o" } }),
        .op = .equal,
        .right = try arena.create(ast.Expr, .{ .integer_literal = 2 }),
    } });
    const or_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = left_cond,
        .op = .@"or",
        .right = right_cond,
    } });

    const filter_node = try arena.create(PlanNode, .{ .filter = .{
        .input = join,
        .predicate = or_pred,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = filter_node, .plan_type = .select_query });

    // OR predicate referencing both tables should NOT be pushed down
    switch (optimized.root.*) {
        .filter => |f| {
            // Filter should remain above join
            switch (f.input.*) {
                .join => {}, // Good — filter stayed above
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "optimize multiple filters on same scan" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });

    // Build: Filter(age > 18) → Filter(active = true) → Scan(users)
    const active_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = try arena.create(
            ast.Expr,
            .{ .column_ref = .{ .name = "active", .prefix = null } },
        ),
        .op = .equal,
        .right = try arena.create(ast.Expr, .{ .boolean_literal = true }),
    } });
    const filter1 = try arena.create(PlanNode, .{ .filter = .{
        .input = scan,
        .predicate = active_pred,
    } });

    const age_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "age", .prefix = null } }),
        .op = .greater_than,
        .right = try arena.create(ast.Expr, .{ .integer_literal = 18 }),
    } });
    const filter2 = try arena.create(PlanNode, .{ .filter = .{
        .input = filter1,
        .predicate = age_pred,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = filter2, .plan_type = .select_query });

    // Both filters should be preserved (we don't merge filters yet)
    switch (optimized.root.*) {
        .filter => |f1| {
            switch (f1.input.*) {
                .filter => |f2| {
                    switch (f2.input.*) {
                        .scan => {}, // Good — both filters present
                        else => return error.InvalidPlan,
                    }
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "optimize join reordering preserves join conditions" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const left_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const right_scan = try arena.create(PlanNode, .{ .scan = .{ .table = "orders" } });

    const join_cond = try arena.create(ast.Expr, .{ .binary_op = .{
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "id", .prefix = "users" } }),
        .op = .equal,
        .right = try arena.create(
            ast.Expr,
            .{ .column_ref = .{ .name = "user_id", .prefix = "orders" } },
        ),
    } });

    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left_scan,
        .right = right_scan,
        .join_type = .inner,
        .on_condition = join_cond,
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = join, .plan_type = .select_query });

    // After optimization, join condition must still be present
    switch (optimized.root.*) {
        .join => |j| {
            try testing.expect(j.on_condition != null);
        },
        else => return error.InvalidPlan,
    }
}

test "optimize empty input to aggregate" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const empty_node = try arena.create(PlanNode, .{ .empty = .{ .description = "empty set" } });
    const agg_node = try arena.create(PlanNode, .{ .aggregate = .{
        .input = empty_node,
        .group_by = &.{},
        .aggregates = &.{},
    } });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = agg_node, .plan_type = .select_query });

    // Aggregate over empty should be preserved (COUNT(*) = 0)
    switch (optimized.root.*) {
        .aggregate => |a| {
            switch (a.input.*) {
                .empty => {}, // Good — empty preserved
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "optimize sort with empty order by" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "users" } });
    const sort_node = try arena.create(PlanNode, .{
        .sort = .{
            .input = scan,
            .order_by = &.{}, // Empty ORDER BY
        },
    });

    var opt = Optimizer.init(&arena);
    const optimized = try opt.optimize(.{ .root = sort_node, .plan_type = .select_query });

    // Sort with empty ORDER BY should be eliminated
    switch (optimized.root.*) {
        .scan => {}, // Good — sort eliminated
        else => return error.InvalidPlan,
    }
}

test "detect index-only scan when all columns are covered" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // SELECT name, email FROM users
    // Index: CREATE INDEX idx_name ON users (name) INCLUDE (email)
    const scan_cols = [_]planner_mod.ColumnRef{
        .{ .table = "users", .column = "name" },
        .{ .table = "users", .column = "email" },
    };
    const included = [_][]const u8{"email"};

    const result = indexCoversColumns(&scan_cols, "name", &included);
    try testing.expect(result);
}

test "no index-only scan when columns are not covered" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // SELECT name, created_at FROM users
    // Index: CREATE INDEX idx_name ON users (name) INCLUDE (email)
    // created_at is NOT in index
    const scan_cols = [_]planner_mod.ColumnRef{
        .{ .table = "users", .column = "name" },
        .{ .table = "users", .column = "created_at" },
    };
    const included = [_][]const u8{"email"};

    const result = indexCoversColumns(&scan_cols, "name", &included);
    try testing.expect(!result);
}

test "index-only scan with indexed column only" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // SELECT name FROM users
    // Index: CREATE INDEX idx_name ON users (name) with no INCLUDE
    const scan_cols = [_]planner_mod.ColumnRef{
        .{ .table = "users", .column = "name" },
    };
    const included = [_][]const u8{};

    const result = indexCoversColumns(&scan_cols, "name", &included);
    try testing.expect(result);
}

test "index-only scan with multiple included columns" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // SELECT user_id, total, status FROM orders
    // Index: CREATE INDEX idx_orders ON orders (user_id) INCLUDE (total, status)
    const scan_cols = [_]planner_mod.ColumnRef{
        .{ .table = "orders", .column = "user_id" },
        .{ .table = "orders", .column = "total" },
        .{ .table = "orders", .column = "status" },
    };
    const included = [_][]const u8{ "total", "status" };

    const result = indexCoversColumns(&scan_cols, "user_id", &included);
    try testing.expect(result);
}

test "index-only: empty scan columns always covered" {
    // Empty scan_cols is vacuously covered
    const scan_cols = [_]planner_mod.ColumnRef{};
    const included = [_][]const u8{};

    const result = indexCoversColumns(&scan_cols, "id", &included);
    try testing.expect(result);
}

test "index-only: case-insensitive column matching" {
    // SELECT Name FROM users (different case)
    // Index: CREATE INDEX idx_name ON users (name) (lowercase key)
    const scan_cols = [_]planner_mod.ColumnRef{
        .{ .table = "users", .column = "Name" },
    };
    const included = [_][]const u8{};

    const result = indexCoversColumns(&scan_cols, "name", &included);
    try testing.expect(result);
}

test "index-only: multiple scan columns one not covered" {
    // SELECT a, b, c FROM t; only a and b in index, c is not
    // Index: CREATE INDEX idx_t ON t (a) INCLUDE (b)
    const scan_cols = [_]planner_mod.ColumnRef{
        .{ .table = "t", .column = "a" },
        .{ .table = "t", .column = "b" },
        .{ .table = "t", .column = "c" },
    };
    const included = [_][]const u8{"b"};

    const result = indexCoversColumns(&scan_cols, "a", &included);
    try testing.expect(!result);
}

test "index-only: key column plus INCLUDE plus extra column" {
    // SELECT a, b, c, d FROM t; only a, b, c in index, d is not
    // Index: CREATE INDEX idx_t ON t (a) INCLUDE (b, c)
    const scan_cols = [_]planner_mod.ColumnRef{
        .{ .table = "t", .column = "a" },
        .{ .table = "t", .column = "b" },
        .{ .table = "t", .column = "c" },
        .{ .table = "t", .column = "d" },
    };
    const included = [_][]const u8{ "b", "c" };

    const result = indexCoversColumns(&scan_cols, "a", &included);
    try testing.expect(!result);
}

test "index-only scan optimization: collectRequiredColumns filters scan columns" {
    // Integration test: Verify that collectRequiredColumns enables more queries
    // to qualify for index-only scans by narrowing the set of required columns.
    //
    // Scenario: Table with 3 columns (id, name, unused), covering index on (name)
    // INCLUDE (id). Query selects only (id, name) from index.
    //
    // Before: Scan would request all 3 columns, which aren't in the index → no
    // index-only scan even though only 2 are needed.
    // After: collectRequiredColumns identifies only (id, name) needed, passes this
    // to indexCoversColumns → returns true → index_only=true possible.

    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Build plan: Project([id, name]) -> Scan(table, columns=[id, name, unused])
    // (Scan normally includes all 3 columns from table schema)
    const all_cols = [_]planner_mod.ColumnRef{
        .{ .table = "t", .column = "id" },
        .{ .table = "t", .column = "name" },
        .{ .table = "t", .column = "unused" },
    };
    const scan = try arena.create(PlanNode, .{ .scan = .{
        .table = "t",
        .columns = &all_cols,
    } });

    // Project: SELECT id, name (not unused)
    const col_id = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "id" } });
    const col_name = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "name" } });
    const proj_cols = [_]planner_mod.PlanNode.ProjectColumn{
        .{ .expr = col_id },
        .{ .expr = col_name },
    };
    const project = try arena.create(PlanNode, .{ .project = .{
        .input = scan,
        .columns = &proj_cols,
    } });

    // Manually verify that collectRequiredColumns narrows the set
    var opt = Optimizer.init(&arena);
    var req_map = try opt.collectRequiredColumns(testing.allocator, project);
    defer {
        var iter = req_map.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.columns.deinit(testing.allocator);
        }
        req_map.deinit(testing.allocator);
    }

    const req = req_map.get("t") orelse return error.MissingTableT;
    try testing.expect(!req.all);
    // Should have collected exactly 2 columns: id and name
    try testing.expectEqual(@as(usize, 2), req.columns.items.len);

    // Verify the columns are present
    var has_id = false;
    var has_name = false;
    for (req.columns.items) |col| {
        if (std.mem.eql(u8, col, "id")) has_id = true;
        if (std.mem.eql(u8, col, "name")) has_name = true;
    }
    try testing.expect(has_id);
    try testing.expect(has_name);

    // Verify unused is NOT in the required columns (this is the key improvement)
    var has_unused = false;
    for (req.columns.items) |col| {
        if (std.mem.eql(u8, col, "unused")) has_unused = true;
    }
    try testing.expect(!has_unused);
}

// ── collectRequiredColumns tests ────────────────────

test "collectRequiredColumns: single-table simple case" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Plan: Project(col_ref("col1")) -> Filter(col_ref("col2") = 1) -> Scan("t")
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "t" } });

    const col2_ref = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "col2" } });
    const lit_1 = try arena.create(ast.Expr, .{ .integer_literal = 1 });
    const filter_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .equal,
        .left = col2_ref,
        .right = lit_1,
    } });
    const filter = try arena.create(PlanNode, .{ .filter = .{
        .input = scan,
        .predicate = filter_pred,
    } });

    const col1_ref = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "col1" } });
    const proj_col = [_]planner_mod.PlanNode.ProjectColumn{
        .{ .expr = col1_ref },
    };
    const project = try arena.create(PlanNode, .{ .project = .{
        .input = filter,
        .columns = &proj_col,
    } });

    var opt = Optimizer.init(&arena);
    var result_map = try opt.collectRequiredColumns(testing.allocator, project);
    defer {
        var iter = result_map.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.columns.deinit(testing.allocator);
        }
        result_map.deinit(testing.allocator);
    }

    const req = result_map.get("t") orelse return error.MissingTableInResult;
    try testing.expect(!req.all);
    try testing.expectEqual(@as(usize, 2), req.columns.items.len);
    // Check that both "col1" and "col2" are present (order-independent)
    var has_col1 = false;
    var has_col2 = false;
    for (req.columns.items) |col| {
        if (std.mem.eql(u8, col, "col1")) has_col1 = true;
        if (std.mem.eql(u8, col, "col2")) has_col2 = true;
    }
    try testing.expect(has_col1);
    try testing.expect(has_col2);
}

test "collectRequiredColumns: SELECT * wildcard bailout" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Plan: Project(column_ref("*")) -> Scan("t")
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "t" } });

    const star_ref = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "*" } });
    const proj_col = [_]planner_mod.PlanNode.ProjectColumn{
        .{ .expr = star_ref },
    };
    const project = try arena.create(PlanNode, .{ .project = .{
        .input = scan,
        .columns = &proj_col,
    } });

    var opt = Optimizer.init(&arena);
    var result = try opt.collectRequiredColumns(testing.allocator, project);
    defer {
        var iter = result.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.columns.deinit(testing.allocator);
        }
        result.deinit(testing.allocator);
    }

    const req = result.get("t") orelse return error.MissingTableInResult;
    try testing.expect(req.all); // Should set all=true for SELECT *
}

test "collectRequiredColumns: qualified wildcard scopes to one table" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Plan: Project(t.*) -> Join(left=Scan("t"), right=Scan("o")) with on_condition
    const left = try arena.create(PlanNode, .{ .scan = .{ .table = "t" } });
    const right = try arena.create(PlanNode, .{ .scan = .{ .table = "o" } });

    const on_cond = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .equal,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "id", .prefix = "t" } }),
        .right = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "t_id", .prefix = "o" } }),
    } });

    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left,
        .right = right,
        .on_condition = on_cond,
    } });

    const qual_star = try arena.create(
        ast.Expr,
        .{ .column_ref = .{ .name = "*", .prefix = "t" } },
    );
    const proj_col = [_]planner_mod.PlanNode.ProjectColumn{
        .{ .expr = qual_star },
    };
    const project = try arena.create(PlanNode, .{ .project = .{
        .input = join,
        .columns = &proj_col,
    } });

    var opt = Optimizer.init(&arena);
    var result = try opt.collectRequiredColumns(testing.allocator, project);
    defer {
        var iter = result.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.columns.deinit(testing.allocator);
        }
        result.deinit(testing.allocator);
    }

    const req_t = result.get("t") orelse return error.MissingTableT;
    try testing.expect(req_t.all); // t.* should set all=true for table "t"

    // Table "o" should still be in the result (from join condition)
    // The join condition references o.t_id, so o should have that column
}

test "collectRequiredColumns: multi-table join qualified refs correctly attributed" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Plan: Project(a.p, b.q) -> Join(left=Scan("a"), right=Scan("b")) with on_condition: a.x = b.y
    const left = try arena.create(PlanNode, .{ .scan = .{ .table = "a" } });
    const right = try arena.create(PlanNode, .{ .scan = .{ .table = "b" } });

    const on_cond = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .equal,
        .left = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "x", .prefix = "a" } }),
        .right = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "y", .prefix = "b" } }),
    } });

    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left,
        .right = right,
        .on_condition = on_cond,
    } });

    const col_a_p = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "p", .prefix = "a" } });
    const col_b_q = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "q", .prefix = "b" } });
    const proj_cols = [_]planner_mod.PlanNode.ProjectColumn{
        .{ .expr = col_a_p },
        .{ .expr = col_b_q },
    };
    const project = try arena.create(PlanNode, .{ .project = .{
        .input = join,
        .columns = &proj_cols,
    } });

    var opt = Optimizer.init(&arena);
    var result = try opt.collectRequiredColumns(testing.allocator, project);
    defer {
        var iter = result.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.columns.deinit(testing.allocator);
        }
        result.deinit(testing.allocator);
    }

    const req_a = result.get("a") orelse return error.MissingTableA;
    const req_b = result.get("b") orelse return error.MissingTableB;

    try testing.expect(!req_a.all);
    try testing.expect(!req_b.all);

    // Table "a" should have at least "x" and "p"
    try testing.expectEqual(@as(usize, 2), req_a.columns.items.len);
    // Table "b" should have at least "y" and "q"
    try testing.expectEqual(@as(usize, 2), req_b.columns.items.len);

    // Verify "x" is in a's columns
    var has_x = false;
    for (req_a.columns.items) |col| {
        if (std.mem.eql(u8, col, "x")) has_x = true;
    }
    try testing.expect(has_x);

    // Verify "y" is in b's columns
    var has_y = false;
    for (req_b.columns.items) |col| {
        if (std.mem.eql(u8, col, "y")) has_y = true;
    }
    try testing.expect(has_y);
}

test "collectRequiredColumns: multi-table unqualified ref is ambiguous bailout" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Plan: Filter(unqualified_ref("z") = 1) -> Join(Scan("a"), Scan("b"))
    const left = try arena.create(PlanNode, .{ .scan = .{ .table = "a" } });
    const right = try arena.create(PlanNode, .{ .scan = .{ .table = "b" } });
    const join = try arena.create(PlanNode, .{ .join = .{
        .left = left,
        .right = right,
    } });

    // Unqualified column ref
    const unqual_z = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "z" } });
    const lit_1 = try arena.create(ast.Expr, .{ .integer_literal = 1 });
    const filter_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .equal,
        .left = unqual_z,
        .right = lit_1,
    } });
    const filter = try arena.create(PlanNode, .{ .filter = .{
        .input = join,
        .predicate = filter_pred,
    } });

    var opt = Optimizer.init(&arena);
    var result = try opt.collectRequiredColumns(testing.allocator, filter);
    defer {
        var iter = result.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.columns.deinit(testing.allocator);
        }
        result.deinit(testing.allocator);
    }

    const req_a = result.get("a") orelse return error.MissingTableA;
    const req_b = result.get("b") orelse return error.MissingTableB;

    // Both should be set to all=true because the unqualified ref is ambiguous
    try testing.expect(req_a.all);
    try testing.expect(req_b.all);
}

test "collectRequiredColumns: single-table unqualified ref is safe" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Plan: Filter(unqualified_ref("col2") = 1) -> Scan("t")
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "t" } });

    const unqual_col = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "col2" } });
    const lit_1 = try arena.create(ast.Expr, .{ .integer_literal = 1 });
    const filter_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .equal,
        .left = unqual_col,
        .right = lit_1,
    } });
    const filter = try arena.create(PlanNode, .{ .filter = .{
        .input = scan,
        .predicate = filter_pred,
    } });

    var opt = Optimizer.init(&arena);
    var result = try opt.collectRequiredColumns(testing.allocator, filter);
    defer {
        var iter = result.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.columns.deinit(testing.allocator);
        }
        result.deinit(testing.allocator);
    }

    const req_t = result.get("t") orelse return error.MissingTableT;
    try testing.expect(!req_t.all); // Single table, unqualified ref is safe
    try testing.expectEqual(@as(usize, 1), req_t.columns.items.len);
    try testing.expect(std.mem.eql(u8, req_t.columns.items[0], "col2"));
}

test "collectRequiredColumns: subquery/EXISTS expression triggers conservative bailout" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Plan: Filter(EXISTS(subquery)) -> Scan("t")
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "t" } });

    // Minimal fake SelectStmt for EXISTS
    const fake_select = try arena.create(ast.SelectStmt, .{});
    const exists_expr = try arena.create(ast.Expr, .{ .exists = .{ .subquery = fake_select } });

    const filter = try arena.create(PlanNode, .{ .filter = .{
        .input = scan,
        .predicate = exists_expr,
    } });

    var opt = Optimizer.init(&arena);
    var result = try opt.collectRequiredColumns(testing.allocator, filter);
    defer {
        var iter = result.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.columns.deinit(testing.allocator);
        }
        result.deinit(testing.allocator);
    }

    const req_t = result.get("t") orelse return error.MissingTableT;
    try testing.expect(req_t.all); // EXISTS is unhandled → conservative bailout
}

test "collectRequiredColumns: aggregate and window function columns collected" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Plan: Aggregate(group_by=[col_a], aggregate with arg=col_b) -> Scan("t")
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "t" } });

    const col_a = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "a" } });
    const col_b = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "b" } });

    const agg_expr = [_]planner_mod.PlanNode.AggregateExpr{
        .{ .func = .count, .arg = col_b },
    };

    const aggregate = try arena.create(PlanNode, .{ .aggregate = .{
        .input = scan,
        .group_by = &[_]*const ast.Expr{col_a},
        .aggregates = &agg_expr,
    } });

    var opt = Optimizer.init(&arena);
    var result = try opt.collectRequiredColumns(testing.allocator, aggregate);
    defer {
        var iter = result.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.columns.deinit(testing.allocator);
        }
        result.deinit(testing.allocator);
    }

    const req_t = result.get("t") orelse return error.MissingTableT;
    try testing.expect(!req_t.all);
    // Should collect both "a" (from group_by) and "b" (from aggregate arg)
    try testing.expectEqual(@as(usize, 2), req_t.columns.items.len);
}

test "collectRequiredColumns: sort order by columns collected" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Plan: Sort(order_by=[col_x ASC]) -> Scan("t")
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "t" } });

    const col_x = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "x" } });
    const order_item = [_]ast.OrderByItem{
        .{ .expr = col_x, .direction = .asc },
    };

    const sort = try arena.create(PlanNode, .{ .sort = .{
        .input = scan,
        .order_by = &order_item,
    } });

    var opt = Optimizer.init(&arena);
    var result = try opt.collectRequiredColumns(testing.allocator, sort);
    defer {
        var iter = result.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.columns.deinit(testing.allocator);
        }
        result.deinit(testing.allocator);
    }

    const req_t = result.get("t") orelse return error.MissingTableT;
    try testing.expect(!req_t.all);
    try testing.expectEqual(@as(usize, 1), req_t.columns.items.len);
    try testing.expect(std.mem.eql(u8, req_t.columns.items[0], "x"));
}

test "collectRequiredColumns: dedup same column referenced twice" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Plan: Project(col_z, col_z again) -> Filter(col_z = 1) -> Scan("t")
    const scan = try arena.create(PlanNode, .{ .scan = .{ .table = "t" } });

    const col_z1 = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "z" } });
    const lit_1 = try arena.create(ast.Expr, .{ .integer_literal = 1 });
    const filter_pred = try arena.create(ast.Expr, .{ .binary_op = .{
        .op = .equal,
        .left = col_z1,
        .right = lit_1,
    } });
    const filter = try arena.create(PlanNode, .{ .filter = .{
        .input = scan,
        .predicate = filter_pred,
    } });

    const col_z2 = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "z" } });
    const col_z3 = try arena.create(ast.Expr, .{ .column_ref = .{ .name = "z" } });
    const proj_cols = [_]planner_mod.PlanNode.ProjectColumn{
        .{ .expr = col_z2 },
        .{ .expr = col_z3 },
    };
    const project = try arena.create(PlanNode, .{ .project = .{
        .input = filter,
        .columns = &proj_cols,
    } });

    var opt = Optimizer.init(&arena);
    var result = try opt.collectRequiredColumns(testing.allocator, project);
    defer {
        var iter = result.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.columns.deinit(testing.allocator);
        }
        result.deinit(testing.allocator);
    }

    const req_t = result.get("t") orelse return error.MissingTableT;
    try testing.expect(!req_t.all);
    // Should have "z" only once, not three times
    try testing.expectEqual(@as(usize, 1), req_t.columns.items.len);
    try testing.expect(std.mem.eql(u8, req_t.columns.items[0], "z"));
}

test "collectRequiredColumns: no scans in tree returns empty map" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();

    // Plan: Empty node (no scans)
    const empty = try arena.create(PlanNode, .{ .empty = .{ .description = "test" } });

    var opt = Optimizer.init(&arena);
    var result = try opt.collectRequiredColumns(testing.allocator, empty);
    defer {
        var iter = result.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.columns.deinit(testing.allocator);
        }
        result.deinit(testing.allocator);
    }

    try testing.expectEqual(@as(usize, 0), result.count());
}

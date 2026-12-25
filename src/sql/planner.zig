//! Query Planner — translates validated AST into a logical plan (relational algebra tree).
//!
//! The planner converts SQL statements into a tree of logical operators:
//!   SELECT → Project(Filter(Scan(...)))
//!   WHERE  → Filter node wrapping a Scan
//!   JOIN   → Join node combining two child plans
//!   ORDER BY → Sort node
//!   GROUP BY → Aggregate node
//!   LIMIT/OFFSET → Limit node
//!
//! The output is a LogicalPlan tree that can be fed to the optimizer and executor.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ast = @import("ast.zig");
const catalog_mod = @import("catalog.zig");
const analyzer_mod = @import("analyzer.zig");

const ColumnInfo = catalog_mod.ColumnInfo;
const ColumnType = catalog_mod.ColumnType;
const TableInfo = catalog_mod.TableInfo;
const SchemaProvider = analyzer_mod.SchemaProvider;

// ── Value Type ──────────────────────────

/// Runtime value types in the query engine.
pub const ValueType = enum {
    integer,
    real,
    text,
    blob,
    boolean,
    date,
    time,
    timestamp,
    interval,
    numeric,
    uuid,
    array,
    json,
    jsonb,
    tsvector,
    tsquery,
    null_type,

    pub fn fromColumnType(ct: ColumnType) ValueType {
        return switch (ct) {
            .integer => .integer,
            .real => .real,
            .text => .text,
            .blob => .blob,
            .boolean => .boolean,
            .date => .date,
            .time => .time,
            .timestamp => .timestamp,
            .interval => .interval,
            .numeric => .numeric,
            .uuid => .uuid,
            .array => .array,
            .json => .json,
            .jsonb => .jsonb,
            .tsvector => .tsvector,
            .tsquery => .tsquery,
            .untyped => .text, // default untyped to text
        };
    }

    pub fn toColumnType(self: ValueType) ColumnType {
        return switch (self) {
            .integer => .integer,
            .real => .real,
            .text => .text,
            .blob => .blob,
            .boolean => .boolean,
            .date => .date,
            .time => .time,
            .timestamp => .timestamp,
            .interval => .interval,
            .numeric => .numeric,
            .uuid => .uuid,
            .array => .array,
            .json => .json,
            .jsonb => .jsonb,
            .tsvector => .tsvector,
            .tsquery => .tsquery,
            .null_type => .untyped,
        };
    }
};

// ── Column Reference ────────────────────────

/// A resolved column reference in the logical plan.
pub const ColumnRef = struct {
    table: []const u8,
    column: []const u8,
    /// `.null_type` if only the values tell.
    col_type: ValueType = .null_type,
};

// ── Aggregate Function ───────────────────────

pub const AggFunc = enum {
    count,
    sum,
    avg,
    min,
    max,
    count_star,
    json_agg,
    array_agg,
    string_agg,
    bool_and,
    bool_or,
    bit_and,
    bit_or,
    var_pop,
    var_samp,
    variance,
    stddev_pop,
    stddev_samp,
    stddev,
    every,
    corr,
    covar_pop,
    covar_samp,
    regr_slope,
    regr_intercept,
    regr_r2,
    regr_count,
    regr_avgx,
    regr_avgy,
    regr_sxx,
    regr_syy,
    regr_sxy,
    percentile_cont,
    percentile_disc,
    mode,
    grouping,
    json_object_agg,
};

// ── Logical Plan Node ────────────────────────

/// A node in the logical plan tree (relational algebra operator).
pub const PlanNode = union(enum) {
    /// Table scan — read all rows from a table.
    scan: Scan,
    /// Table function scan — generate rows from a table-valued function (e.g., unnest).
    table_function_scan: TableFunctionScan,
    /// Values table scan — emit rows from an inline VALUES expression in FROM clause.
    values_table_scan: ValuesTableScan,
    /// Filter — apply a predicate (WHERE clause).
    filter: Filter,
    /// Project — select/compute output columns.
    project: Project,
    /// Subquery scan — the rows of a subquery in FROM, under its alias.
    subquery_scan: SubqueryScan,
    /// Join — combine rows from two inputs.
    join: Join,
    /// Sort — order rows by specified columns.
    sort: Sort,
    /// Aggregate — group and aggregate rows.
    aggregate: Aggregate,
    /// Limit — restrict output row count.
    limit: Limit,
    /// Values — literal row set (for INSERT VALUES).
    values: Values,
    /// Set operation — UNION, UNION ALL, INTERSECT, EXCEPT.
    set_op: SetOp,
    /// Distinct — eliminate duplicate rows (SELECT DISTINCT / DISTINCT ON).
    distinct: Distinct,
    /// Window — compute window functions over the input rows.
    window: Window,
    /// MATCH_RECOGNIZE — SQL:2016 row pattern matching over the input rows.
    /// Execution not yet implemented (see .claude/memory/architecture.md
    /// "MATCH_RECOGNIZE — Architect Design"); planning and EXPLAIN work.
    match_recognize: MatchRecognize,
    /// Empty — produces no rows (e.g., for DDL results).
    empty: Empty,

    pub const SetOp = struct {
        op: ast.SetOpType,
        left: *const PlanNode,
        right: *const PlanNode,
    };

    pub const Scan = struct {
        table: []const u8,
        alias: ?[]const u8 = null,
        columns: []const ColumnRef = &.{},
        /// Index-only scan flag: if true, all required columns are in the index, no heap fetch
        /// needed
        index_only: bool = false,
        /// TABLESAMPLE clause (null = no sampling).
        tablesample: ?ast.TableSample = null,
    };

    pub const TableFunctionScan = struct {
        function_name: []const u8,
        args: []const *const ast.Expr,
        alias: ?[]const u8 = null,
        is_lateral: bool = false,
        with_ordinality: bool = false,
        column_names: []const []const u8 = &.{},
    };

    pub const ValuesTableScan = struct {
        rows: []const []const *const ast.Expr,
        alias: []const u8,
        column_names: []const []const u8 = &.{},
    };

    pub const Filter = struct {
        input: *const PlanNode,
        predicate: *const ast.Expr,
    };

    pub const Project = struct {
        input: *const PlanNode,
        columns: []const ProjectColumn,
    };

    pub const SubqueryScan = struct {
        input: *const PlanNode,
        alias: []const u8,
    };

    pub const ProjectColumn = struct {
        expr: *const ast.Expr,
        alias: ?[]const u8 = null,
    };

    pub const JoinAlgorithm = enum {
        /// Nested loop join — O(n*m) complexity, works for any join condition
        nested_loop,
        /// Hash join — O(n+m) complexity, requires equi-join condition
        hash,
        /// Merge join — O(n+m) complexity, requires sorted inputs on join keys
        merge,
    };

    pub const Join = struct {
        left: *const PlanNode,
        right: *const PlanNode,
        join_type: ast.JoinType = .inner,
        on_condition: ?*const ast.Expr = null,
        /// Join algorithm chosen by optimizer (default: nested_loop)
        algorithm: JoinAlgorithm = .nested_loop,
    };

    pub const Sort = struct {
        input: *const PlanNode,
        order_by: []const ast.OrderByItem,
    };

    pub const Aggregate = struct {
        input: *const PlanNode,
        group_by: []const *const ast.Expr,
        aggregates: []const AggregateExpr = &.{},
        grouping_sets: ?[]const []const *const ast.Expr = null,
    };

    pub const AggregateExpr = struct {
        func: AggFunc,
        arg: ?*const ast.Expr = null,
        arg2: ?*const ast.Expr = null,
        alias: ?[]const u8 = null,
        distinct: bool = false,
        separator: ?*const ast.Expr = null,
        /// For ordered-set aggregates: expressions to sort by
        order_exprs: []const *const ast.Expr = &.{},
        /// For ordered-set aggregates: sort directions (asc/desc)
        order_dirs: []const ast.OrderDirection = &.{},
        /// For FILTER clause: expressions to filter aggregate rows
        filter_expr: ?*const ast.Expr = null,
        /// For GROUPING(): multi-argument column list
        args: []const *const ast.Expr = &.{},
    };

    pub const Limit = struct {
        input: *const PlanNode,
        limit_expr: ?*const ast.Expr = null,
        offset_expr: ?*const ast.Expr = null,
        with_ties: bool = false,
        order_by: []const ast.OrderByItem = &.{},
    };

    pub const Distinct = struct {
        input: *const PlanNode,
        /// For DISTINCT ON: the expressions to compare for uniqueness.
        /// Empty slice means plain DISTINCT (compare all columns).
        on_exprs: []const *const ast.Expr = &.{},
    };

    pub const Window = struct {
        input: *const PlanNode,
        /// Window function expressions from SELECT columns.
        /// Each entry is a pointer to a window_function Expr node.
        funcs: []const *const ast.Expr,
        /// Aliases for each window function (from SELECT AS clause).
        aliases: []const ?[]const u8,
    };

    pub const MatchRecognize = struct {
        input: *const PlanNode,
        spec: ast.MatchRecognizeSpec,
        alias: ?[]const u8 = null,
    };

    pub const Values = struct {
        table: []const u8,
        columns: ?[]const []const u8 = null,
        rows: []const []const *const ast.Expr,
        on_conflict: ?*const ast.OnConflictClause = null,
        returning: ?[]const ast.ResultColumn = null,
    };

    pub const Empty = struct {
        /// What kind of DDL/DML this represents (for display).
        description: []const u8 = "",
    };
};

// ── Logical Plan ─────────────────────────

/// A planned CTE: name + its logical plan + optional explicit column names.
pub const CtePlan = struct {
    name: []const u8,
    plan: *const PlanNode,
    column_names: []const []const u8 = &.{},
    /// True if this CTE is recursive (WITH RECURSIVE and self-referencing).
    recursive: bool = false,
    /// Optional CYCLE clause for cycle detection (SQL:1999).
    cycle: ?ast.CycleClause = null,
};

/// The complete logical plan for a SQL statement.
pub const LogicalPlan = struct {
    root: *const PlanNode,
    plan_type: PlanType,
    /// Planned CTEs (in definition order; each may reference earlier ones).
    ctes: []const CtePlan = &.{},
    /// RETURNING clause for DML statements (INSERT/UPDATE/DELETE)
    returning: ?[]const ast.ResultColumn = null,
    /// Row-level locking clauses (FOR UPDATE / FOR SHARE ...)
    locking_clauses: []const ast.LockingClause = &.{},
};

// ── Output Schema (for wire protocol Describe) ───────────────

/// A field in the output schema of a query result.
pub const OutputField = struct {
    /// Column name or alias
    name: []const u8,
    /// PostgreSQL type OID (23 = INT4, 25 = TEXT, 20 = INT8, 16 = BOOL, 1700 = NUMERIC, etc.)
    type_oid: i32,
};

/// The schema of columns that a query will return.
pub const OutputSchema = struct {
    /// True if the query returns result rows, false for DDL/DML without RETURNING
    returns_rows: bool,
    /// Field metadata for each output column (empty if returns_rows = false)
    fields: []const OutputField,
};

/// Convert a ColumnType to its PostgreSQL wire protocol OID.
fn columnTypeToOid(ct: ColumnType) i32 {
    return switch (ct) {
        .integer => 23, // INT4
        .real => 701, // FLOAT8
        .text => 25, // TEXT
        .blob => 17, // BYTEA
        .boolean => 16, // BOOL
        .date => 1082, // DATE
        .time => 1083, // TIME
        .timestamp => 1114, // TIMESTAMP
        .interval => 1186, // INTERVAL
        .numeric => 1700, // NUMERIC
        .uuid => 2950, // UUID
        .array => 2277, // ANYARRAY
        .json => 114, // JSON
        .jsonb => 3802, // JSONB
        .tsvector => 3614, // TSVECTOR
        .tsquery => 3615, // TSQUERY
        .untyped => 25, // default to TEXT
    };
}

/// Resolve the type of an expression within a query context.
/// `default_table` is the table to search for unqualified column references
/// (typically the underlying scan table of the enclosing plan node).
/// Returns the OID for the expression's type, or 25 (TEXT) if unable to determine.
fn resolveExprType(
    expr: *const ast.Expr,
    schema: analyzer_mod.SchemaProvider,
    allocator: Allocator,
    default_table: ?[]const u8,
) i32 {
    switch (expr.*) {
        .integer_literal => return 20, // INT8
        .float_literal => return 701, // FLOAT8
        .string_literal => return 25, // TEXT
        .boolean_literal => return 16, // BOOL
        .null_literal => return 25, // default to TEXT for NULL
        .blob_literal => return 17, // BYTEA
        .column_ref => |col_ref| {
            // Look up column type from schema: use the explicit table prefix if
            // present, otherwise fall back to the enclosing scan's table.
            const table_name = col_ref.prefix orelse default_table orelse return 25;
            if (schema.getTable(allocator, table_name)) |table| {
                for (table.columns) |col| {
                    if (std.mem.eql(u8, col.name, col_ref.name)) {
                        return columnTypeToOid(col.column_type);
                    }
                }
            }
            return 25; // default to TEXT
        },
        .cast => |cast| {
            // Return the target type of the cast
            const target_type = catalog_mod.columnTypeFromAst(cast.target_type);
            return columnTypeToOid(target_type);
        },
        .function_call => |func| {
            return resolveFunctionCallType(func, schema, allocator, default_table);
        },
        .unary_op => |op| {
            // Unary operations typically preserve or coerce the argument type
            return resolveExprType(op.operand, schema, allocator, default_table);
        },
        .binary_op => |op| {
            // Binary operations: for most ops (especially arithmetic), use the left operand type
            // More sophisticated type coercion would go here
            return resolveExprType(op.left, schema, allocator, default_table);
        },
        else => {
            // For all other expression types, default to TEXT
            return 25;
        },
    }
}

/// Resolve the result type OID of a function call by name: aggregates and
/// text functions map to fixed OIDs, MIN/MAX follow their first argument, and
/// unknown functions default to TEXT.
fn resolveFunctionCallType(
    func: @FieldType(ast.Expr, "function_call"),
    schema: analyzer_mod.SchemaProvider,
    allocator: Allocator,
    default_table: ?[]const u8,
) i32 {
    // Simple heuristic: check if it's an aggregate function
    if (std.mem.eql(u8, func.name, "COUNT") or std.mem.eql(u8, func.name, "count") or
        std.mem.eql(u8, func.name, "Count"))
    {
        return 20; // INT8 (bigint)
    } else if (std.mem.eql(u8, func.name, "SUM") or std.mem.eql(u8, func.name, "sum") or
        std.mem.eql(u8, func.name, "Sum") or
        std.mem.eql(u8, func.name, "AVG") or std.mem.eql(u8, func.name, "avg") or
        std.mem.eql(u8, func.name, "Avg"))
    {
        return 1700; // NUMERIC
    } else if (std.mem.eql(u8, func.name, "MIN") or std.mem.eql(u8, func.name, "min") or
        std.mem.eql(u8, func.name, "Min") or
        std.mem.eql(u8, func.name, "MAX") or std.mem.eql(u8, func.name, "max") or
        std.mem.eql(u8, func.name, "Max"))
    {
        // MIN/MAX return the argument type if available
        if (func.args.len > 0) {
            return resolveExprType(func.args[0], schema, allocator, default_table);
        }
        return 25; // default to TEXT
    } else if (std.mem.eql(u8, func.name, "UPPER") or std.mem.eql(u8, func.name, "upper") or
        std.mem.eql(u8, func.name, "LOWER") or std.mem.eql(u8, func.name, "lower") or
        std.mem.eql(u8, func.name, "SUBSTR") or std.mem.eql(u8, func.name, "substr") or
        std.mem.eql(u8, func.name, "LENGTH") or std.mem.eql(u8, func.name, "length"))
    {
        return 25; // TEXT functions return TEXT
    }
    // Default to TEXT for unknown functions
    return 25; // TEXT
}

/// Walk down single-input plan nodes to find the table name of the underlying scan,
/// for expanding an unqualified SELECT * when the Project node doesn't carry a table name.
fn findScanTable(node: *const PlanNode) ?[]const u8 {
    return switch (node.*) {
        .scan => |s| s.table,
        .filter => |f| findScanTable(f.input),
        .sort => |s| findScanTable(s.input),
        .limit => |l| findScanTable(l.input),
        .distinct => |d| findScanTable(d.input),
        .aggregate => |a| findScanTable(a.input),
        .window => |w| findScanTable(w.input),
        .match_recognize => |mr| findScanTable(mr.input),
        else => null,
    };
}

/// Append one output field per column of `table_name` (nothing if the table is unknown).
fn appendTableFields(
    fields: *std.ArrayListUnmanaged(OutputField),
    schema: analyzer_mod.SchemaProvider,
    allocator: Allocator,
    table_name: []const u8,
) !void {
    const len_before = fields.items.len;
    if (schema.getTable(allocator, table_name)) |table| {
        for (table.columns) |col| {
            try fields.append(allocator, OutputField{
                .name = col.name,
                .type_oid = columnTypeToOid(col.column_type),
            });
        }
        std.debug.assert(fields.items.len == len_before + table.columns.len);
    } else {
        std.debug.assert(fields.items.len == len_before);
    }
}

/// Helper function to derive schema from a plan node recursively.
/// Assumes plan metadata has already been checked.
fn deriveOutputSchemaFromNode(
    node: *const PlanNode,
    schema: analyzer_mod.SchemaProvider,
    allocator: Allocator,
) !OutputSchema {
    switch (node.*) {
        .project => |proj| {
            // SELECT statement with explicit columns
            var fields = std.ArrayListUnmanaged(OutputField).empty;
            const default_table = findScanTable(proj.input);

            for (proj.columns) |col| {
                if (col.expr.* == .column_ref and std.mem.eql(u8, col.expr.column_ref.name, "*")) {
                    // SELECT * or SELECT t.* — expand to the underlying table's columns
                    const table_name = col.expr.column_ref.prefix orelse default_table;
                    if (table_name) |tname| {
                        if (schema.getTable(allocator, tname)) |table| {
                            for (table.columns) |tcol| {
                                try fields.append(allocator, OutputField{
                                    .name = tcol.name,
                                    .type_oid = columnTypeToOid(tcol.column_type),
                                });
                            }
                        }
                    }
                    continue;
                }

                const col_type = resolveExprType(col.expr, schema, allocator, default_table);
                try fields.append(allocator, OutputField{
                    .name = col.alias orelse ast.outputName(col.expr),
                    .type_oid = col_type,
                });
            }

            return OutputSchema{
                .returns_rows = true,
                .fields = try fields.toOwnedSlice(allocator),
            };
        },
        .aggregate => |agg| {
            // GROUP BY or aggregate functions
            var fields = try allocator.alloc(OutputField, agg.aggregates.len);

            const default_table = findScanTable(agg.input);
            for (agg.aggregates, 0..) |agg_expr, i| {
                const col_type = switch (agg_expr.func) {
                    .count, .count_star => 20, // INT8
                    .sum, .avg => 1700, // NUMERIC
                    .min, .max => if (agg_expr.arg) |arg| resolveExprType(
                        arg,
                        schema,
                        allocator,
                        default_table,
                    ) else 25,
                    else => 25, // default to TEXT for other aggregates
                };

                const field_name = if (agg_expr.alias) |alias|
                    alias
                else switch (agg_expr.func) {
                    .count, .count_star => "count",
                    .sum => "sum",
                    .avg => "avg",
                    .min => "min",
                    .max => "max",
                    else => "?aggregate?",
                };

                fields[i] = OutputField{
                    .name = field_name,
                    .type_oid = col_type,
                };
            }

            return OutputSchema{
                .returns_rows = true,
                .fields = fields,
            };
        },
        .values => |vals| {
            // INSERT ... VALUES
            // Check if there's a RETURNING clause
            if (vals.returning) |ret| {
                var fields = std.ArrayListUnmanaged(OutputField).empty;

                for (ret) |result_col| {
                    switch (result_col) {
                        .expr => |expr_item| {
                            const col_type = resolveExprType(
                                expr_item.value,
                                schema,
                                allocator,
                                vals.table,
                            );
                            const field_name = if (expr_item.alias) |alias|
                                alias
                            else switch (expr_item.value.*) {
                                .column_ref => |col_ref| col_ref.name,
                                else => "?column?",
                            };
                            try fields.append(allocator, OutputField{
                                .name = field_name,
                                .type_oid = col_type,
                            });
                        },
                        // SELECT * - expand to all table columns
                        .all_columns => {
                            try appendTableFields(&fields, schema, allocator, vals.table);
                        },
                        // SELECT t.* - expand specific table's columns
                        .table_all_columns => |table_name| {
                            try appendTableFields(&fields, schema, allocator, table_name);
                        },
                    }
                }

                return OutputSchema{
                    .returns_rows = true,
                    .fields = try fields.toOwnedSlice(allocator),
                };
            } else {
                // No RETURNING clause
                return OutputSchema{
                    .returns_rows = false,
                    .fields = &.{},
                };
            }
        },
        .empty => {
            // DDL or DML without RETURNING
            return OutputSchema{
                .returns_rows = false,
                .fields = &.{},
            };
        },
        .scan => |scan| {
            // Bare scan without projection should expand all columns
            if (schema.getTable(allocator, scan.table)) |table| {
                var fields = try allocator.alloc(OutputField, table.columns.len);

                for (table.columns, 0..) |col, i| {
                    fields[i] = OutputField{
                        .name = col.name,
                        .type_oid = columnTypeToOid(col.column_type),
                    };
                }

                return OutputSchema{
                    .returns_rows = true,
                    .fields = fields,
                };
            }
            return OutputSchema{
                .returns_rows = true,
                .fields = &.{},
            };
        },
        // For other plan types (filter, sort, limit, etc.), recurse into child
        .filter => |f| return deriveOutputSchemaFromNode(f.input, schema, allocator),
        .sort => |s| return deriveOutputSchemaFromNode(s.input, schema, allocator),
        .limit => |l| return deriveOutputSchemaFromNode(l.input, schema, allocator),
        .distinct => |d| return deriveOutputSchemaFromNode(d.input, schema, allocator),
        .subquery_scan => |s| return deriveOutputSchemaFromNode(s.input, schema, allocator),
        .join => {
            // JOIN should have been wrapped in a Project node
            // If not, return empty schema
            return OutputSchema{
                .returns_rows = true,
                .fields = &.{},
            };
        },
        else => {
            return OutputSchema{
                .returns_rows = false,
                .fields = &.{},
            };
        },
    }
}

/// Public interface for deriving output schema from a complete LogicalPlan.
/// Handles plan-level metadata (RETURNING clause, plan type) and delegates to helper.
pub fn deriveOutputSchema(
    plan: *const LogicalPlan,
    schema: analyzer_mod.SchemaProvider,
    allocator: Allocator,
) !OutputSchema {
    // For DDL or DML without RETURNING, return false immediately
    switch (plan.plan_type) {
        .insert, .update, .delete => {
            if (plan.returning == null) {
                return OutputSchema{
                    .returns_rows = false,
                    .fields = &.{},
                };
            }
            // If there IS a RETURNING clause, process it via the plan tree
        },
        .create_table,
        .drop_table,
        .truncate_table,
        .create_index,
        .drop_index,
        .transaction,
        .explain,
        => {
            return OutputSchema{
                .returns_rows = false,
                .fields = &.{},
            };
        },
        .select_query => {
            // SELECT queries always return rows (schema comes from the plan tree)
        },
    }

    // Now process the plan tree to derive columns
    return deriveOutputSchemaFromNode(plan.root, schema, allocator);
}

pub const PlanType = enum {
    select_query,
    insert,
    update,
    delete,
    create_table,
    drop_table,
    truncate_table,
    create_index,
    drop_index,
    transaction,
    explain,
};

// ── Planner ───────────────────────────

pub const PlanError = error{
    OutOfMemory,
    UnsupportedStatement,
    InvalidPlan,
};

/// Translates a validated AST into a logical plan tree.
pub const Planner = struct {
    arena: *ast.AstArena,
    schema: SchemaProvider,
    /// CTE names currently in scope (for planTableRef to recognize CTE references).
    cte_names: std.StringHashMapUnmanaged(void) = .empty,

    pub fn init(arena: *ast.AstArena, schema: SchemaProvider) Planner {
        return .{
            .arena = arena,
            .schema = schema,
        };
    }

    /// Plan a top-level SQL statement.
    pub fn plan(self: *Planner, stmt: ast.Stmt) PlanError!LogicalPlan {
        return switch (stmt) {
            .select => |s| self.planSelect(s),
            .insert => |s| self.planInsert(s),
            .update => |s| self.planUpdate(s),
            .delete => |s| self.planDelete(s),
            .merge => self.planTransaction(), // handled early in engine
            .create_table => |s| self.planCreateTable(s),
            .drop_table => |s| self.planDropTable(s),
            .create_index => |s| self.planCreateIndex(s),
            .drop_index => |s| self.planDropIndex(s),
            .transaction => self.planTransaction(),
            // handled early in engine, should never reach planner
            .vacuum => self.planTransaction(),
            // Placeholder: config commands return empty plan
            .set, .show, .reset => self.planTransaction(),
            .analyze => self.planTransaction(), // Milestone 20A: ANALYZE command
            .create_view => self.planTransaction(), // handled early in engine
            .drop_view => self.planTransaction(), // handled early in engine
            .create_type => self.planTransaction(), // handled early in engine
            .drop_type => self.planTransaction(), // handled early in engine
            .create_domain => self.planTransaction(), // handled early in engine
            .drop_domain => self.planTransaction(), // handled early in engine
            .create_function => self.planTransaction(), // handled early in engine
            .drop_function => self.planTransaction(), // handled early in engine
            .create_trigger => self.planTransaction(), // handled early in engine
            .drop_trigger => self.planTransaction(), // handled early in engine
            .alter_trigger => self.planTransaction(), // handled early in engine
            .create_role => self.planTransaction(), // handled early in engine
            .drop_role => self.planTransaction(), // handled early in engine
            .alter_role => self.planTransaction(), // handled early in engine
            .grant => self.planTransaction(), // handled early in engine
            .revoke => self.planTransaction(), // handled early in engine
            .grant_role => self.planTransaction(), // handled early in engine
            .revoke_role => self.planTransaction(), // handled early in engine
            .create_policy => self.planTransaction(), // handled early in engine
            .drop_policy => self.planTransaction(), // handled early in engine
            .alter_table_rls => self.planTransaction(), // handled early in engine
            .alter_table => self.planTransaction(), // handled early in engine
            .reindex => self.planTransaction(), // handled early in engine
            .explain => |s| self.planExplain(s),
            .copy => self.planTransaction(), // handled early in engine
            .truncate => self.planTransaction(), // handled early in engine
        };
    }

    // ── SELECT planning ───────────────────────

    fn planSelect(self: *Planner, stmt: ast.SelectStmt) PlanError!LogicalPlan {
        // Build up the plan bottom-up:
        // CTEs → SelectBody → [SetOp(body, right_body)] → Sort → Limit

        // 0. Plan CTEs (in definition order)
        const alloc = self.arena.allocator();
        var cte_plans = std.ArrayListUnmanaged(CtePlan).empty;
        for (stmt.ctes) |cte| {
            // For recursive CTEs, register name BEFORE planning so self-reference resolves
            if (stmt.recursive) {
                self.cte_names.put(alloc, cte.name, {}) catch return error.OutOfMemory;
            }
            // Plan each CTE's inner SELECT
            const cte_inner = try self.planSelect(cte.select.*);
            // A CTE is recursive if WITH RECURSIVE is set and the inner
            // SELECT has a UNION ALL set operation (anchor UNION ALL recursive).
            const is_recursive = stmt.recursive and cte.select.set_operation != null;
            cte_plans.append(alloc, .{
                .name = cte.name,
                .plan = cte_inner.root,
                .column_names = cte.column_names,
                .recursive = is_recursive,
                .cycle = cte.cycle,
            }) catch return error.OutOfMemory;
            // Register CTE name so later CTEs and the main query recognize it
            if (!stmt.recursive) {
                self.cte_names.put(alloc, cte.name, {}) catch return error.OutOfMemory;
            }
        }

        // 1. Plan the left SELECT body (without Project — see below)
        var node = try self.planSelectBody(&stmt);

        // 2. Handle set operations (UNION, INTERSECT, EXCEPT)
        if (stmt.set_operation) |set_op| {
            // For set ops, both sides need Project before the set op to match column counts
            const left_proj_cols = try self.buildProjectColumns(stmt.columns);
            node = try self.createNode(.{ .project = .{
                .input = node,
                .columns = left_proj_cols,
            } });
            const right_node = try self.planSetOpRight(set_op.right);
            node = try self.createNode(.{ .set_op = .{
                .op = set_op.op,
                .left = node,
                .right = right_node,
            } });
        }

        // 3. ORDER BY → Sort (before Project so it can reference non-selected columns)
        if (stmt.order_by.len > 0) {
            node = try self.createNode(.{ .sort = .{
                .input = node,
                .order_by = stmt.order_by,
            } });
        }

        // 3.4. DISTINCT ON — before Project, because its expressions read the tables and not the
        // SELECT list.
        const is_distinct_on = stmt.distinct_on.len > 0 and stmt.set_operation == null;
        if (stmt.distinct and is_distinct_on) {
            node = try self.createNode(.{ .distinct = .{
                .input = node,
                .on_exprs = stmt.distinct_on,
            } });
        }

        // 3.5. WITH TIES Limit — must come BEFORE Project so ORDER BY key columns are still
        // accessible when the tie-boundary comparison runs inside LimitOp.
        if (stmt.with_ties) {
            node = try self.createNode(.{ .limit = .{
                .input = node,
                .limit_expr = stmt.limit,
                .offset_expr = stmt.offset,
                .with_ties = true,
                .order_by = stmt.order_by,
            } });
        }

        // 3.6. Project — applied after Sort (and after WITH TIES Limit if present)
        // (for set ops, Project was already applied above before the set op)
        if (stmt.set_operation == null) {
            const proj_cols = try self.buildProjectColumns(stmt.columns);
            node = try self.createNode(.{ .project = .{
                .input = node,
                .columns = proj_cols,
            } });
        }

        // 4. DISTINCT → Distinct (after project, before limit)
        if (stmt.distinct and !is_distinct_on) {
            node = try self.createNode(.{ .distinct = .{
                .input = node,
                .on_exprs = stmt.distinct_on,
            } });
        }

        // 4. Regular LIMIT/OFFSET (no WITH TIES — that was handled above before Project)
        if ((stmt.limit != null or stmt.offset != null) and !stmt.with_ties) {
            node = try self.createNode(.{ .limit = .{
                .input = node,
                .limit_expr = stmt.limit,
                .offset_expr = stmt.offset,
            } });
        }

        return .{
            .root = node,
            .plan_type = .select_query,
            .ctes = if (cte_plans.items.len > 0)
                cte_plans.toOwnedSlice(alloc) catch return error.OutOfMemory
            else
                &.{},
            .locking_clauses = stmt.locking_clauses,
        };
    }

    /// Plan the body of a SELECT statement (FROM, JOINs, WHERE, GROUP BY, HAVING, Project).
    fn planSelectBody(self: *Planner, stmt: *const ast.SelectStmt) PlanError!*const PlanNode {
        // 1. FROM clause → base scan or joins
        var node: *const PlanNode = if (stmt.from) |from|
            try self.planTableRef(from)
        else
            try self.createNode(.{ .empty = .{ .description = "dual" } });

        // 2. JOINs
        for (stmt.joins) |join_clause| {
            const right = try self.planTableRef(join_clause.table);
            node = try self.createNode(.{ .join = .{
                .left = node,
                .right = right,
                .join_type = join_clause.join_type,
                .on_condition = join_clause.on_condition,
            } });
        }

        // 3. WHERE → Filter
        if (stmt.where) |where_expr| {
            node = try self.createNode(.{ .filter = .{
                .input = node,
                .predicate = where_expr,
            } });
        }

        // 4. GROUP BY → Aggregate
        const aggs = try self.extractAggregates(stmt.columns);
        if (stmt.group_by.len > 0 or aggs.len > 0 or stmt.group_by_spec != null) {
            const alloc = self.arena.allocator();
            var gs_plan: ?[]const []const *const ast.Expr = null;
            var effective_group_by = stmt.group_by;

            if (stmt.group_by_spec) |spec| {
                const expanded = try expandGroupBySpec(alloc, spec);
                gs_plan = expanded.sets;
                effective_group_by = expanded.all_cols;
            }

            node = try self.createNode(.{ .aggregate = .{
                .input = node,
                .group_by = effective_group_by,
                .aggregates = aggs,
                .grouping_sets = gs_plan,
            } });
        }

        // 5. HAVING → Filter on aggregated result
        if (stmt.having) |having_expr| {
            node = try self.createNode(.{ .filter = .{
                .input = node,
                .predicate = having_expr,
            } });
        }

        // 6. Window functions → Window node (before project)
        const win_result = try self.extractWindowFunctions(stmt.columns, stmt.window_defs);
        if (win_result.funcs.len > 0) {
            node = try self.createNode(.{ .window = .{
                .input = node,
                .funcs = win_result.funcs,
                .aliases = win_result.aliases,
            } });
        }

        // Note: Project is NOT added here — it's added in planSelect/planSetOpRight
        // after Sort, so ORDER BY can reference columns not in the SELECT list.

        return node;
    }

    /// Plan the right side of a set operation, recursively handling chained set ops.
    fn planSetOpRight(self: *Planner, stmt: *const ast.SelectStmt) PlanError!*const PlanNode {
        var node = try self.planSelectBody(stmt);

        // Add Project for set op branches (column count must match across sides)
        const proj_cols = try self.buildProjectColumns(stmt.columns);
        node = try self.createNode(.{ .project = .{
            .input = node,
            .columns = proj_cols,
        } });

        // Handle chained set operations on the right side
        if (stmt.set_operation) |set_op| {
            const right_node = try self.planSetOpRight(set_op.right);
            node = try self.createNode(.{ .set_op = .{
                .op = set_op.op,
                .left = node,
                .right = right_node,
            } });
        }

        return node;
    }

    fn planTableRef(self: *Planner, ref: *const ast.TableRef) PlanError!*const PlanNode {
        return switch (ref.*) {
            .table_name => |tn| {
                var columns: []const ColumnRef = &.{};
                const alloc = self.arena.allocator();

                // Check CTE scope first — CTE columns are resolved at execution time
                if (self.cte_names.contains(tn.name)) {
                    return self.createNode(.{
                        .scan = .{
                            .table = tn.name,
                            .alias = tn.alias,
                            .columns = &.{}, // columns resolved at execution time
                            .tablesample = tn.tablesample,
                        },
                    });
                }

                // Check for system tables (pg_stat_activity, pg_locks)
                if (std.mem.eql(u8, tn.name, "pg_stat_activity")) {
                    // Define pg_stat_activity column schema
                    var cols = std.ArrayListUnmanaged(ColumnRef).empty;
                    cols.append(
                        alloc,
                        .{ .table = "pg_stat_activity", .column = "pid", .col_type = .integer },
                    ) catch return error.OutOfMemory;
                    cols.append(
                        alloc,
                        .{ .table = "pg_stat_activity", .column = "usename", .col_type = .text },
                    ) catch return error.OutOfMemory;
                    cols.append(
                        alloc,
                        .{
                            .table = "pg_stat_activity",
                            .column = "application_name",
                            .col_type = .text,
                        },
                    ) catch return error.OutOfMemory;
                    cols.append(
                        alloc,
                        .{
                            .table = "pg_stat_activity",
                            .column = "client_addr",
                            .col_type = .text,
                        },
                    ) catch return error.OutOfMemory;
                    cols.append(
                        alloc,
                        .{ .table = "pg_stat_activity", .column = "query", .col_type = .text },
                    ) catch return error.OutOfMemory;
                    cols.append(
                        alloc,
                        .{ .table = "pg_stat_activity", .column = "state", .col_type = .text },
                    ) catch return error.OutOfMemory;
                    cols.append(
                        alloc,
                        .{
                            .table = "pg_stat_activity",
                            .column = "query_start",
                            .col_type = .timestamp,
                        },
                    ) catch return error.OutOfMemory;
                    cols.append(
                        alloc,
                        .{
                            .table = "pg_stat_activity",
                            .column = "state_change",
                            .col_type = .timestamp,
                        },
                    ) catch return error.OutOfMemory;
                    columns = cols.toOwnedSlice(alloc) catch return error.OutOfMemory;

                    return self.createNode(.{ .scan = .{
                        .table = tn.name,
                        .alias = tn.alias,
                        .columns = columns,
                        .tablesample = tn.tablesample,
                    } });
                }

                if (std.mem.eql(u8, tn.name, "pg_locks")) {
                    // Define pg_locks column schema
                    var cols = std.ArrayListUnmanaged(ColumnRef).empty;
                    cols.append(
                        alloc,
                        .{ .table = "pg_locks", .column = "locktype", .col_type = .text },
                    ) catch return error.OutOfMemory;
                    cols.append(
                        alloc,
                        .{ .table = "pg_locks", .column = "mode", .col_type = .text },
                    ) catch return error.OutOfMemory;
                    cols.append(
                        alloc,
                        .{ .table = "pg_locks", .column = "pid", .col_type = .integer },
                    ) catch return error.OutOfMemory;
                    cols.append(
                        alloc,
                        .{ .table = "pg_locks", .column = "relation", .col_type = .integer },
                    ) catch return error.OutOfMemory;
                    cols.append(
                        alloc,
                        .{ .table = "pg_locks", .column = "tuple", .col_type = .integer },
                    ) catch return error.OutOfMemory;
                    cols.append(
                        alloc,
                        .{ .table = "pg_locks", .column = "granted", .col_type = .boolean },
                    ) catch return error.OutOfMemory;
                    columns = cols.toOwnedSlice(alloc) catch return error.OutOfMemory;

                    return self.createNode(.{ .scan = .{
                        .table = tn.name,
                        .alias = tn.alias,
                        .columns = columns,
                        .tablesample = tn.tablesample,
                    } });
                }

                // Resolve column metadata from schema
                if (self.schema.getTable(alloc, tn.name)) |info| {
                    var cols = std.ArrayListUnmanaged(ColumnRef).empty;
                    for (info.columns) |col| {
                        cols.append(alloc, .{
                            .table = tn.name,
                            .column = col.name,
                            .col_type = ValueType.fromColumnType(col.column_type),
                        }) catch return error.OutOfMemory;
                    }
                    columns = cols.toOwnedSlice(alloc) catch return error.OutOfMemory;
                }

                return self.createNode(.{ .scan = .{
                    .table = tn.name,
                    .alias = tn.alias,
                    .columns = columns,
                    .tablesample = tn.tablesample,
                } });
            },
            .subquery => |sq| {
                // Plan the subquery as a nested SELECT
                const sub_plan = try self.planSelect(sq.select.*);
                const input = sub_plan.root;
                return self.createNode(.{
                    .subquery_scan = .{ .input = input, .alias = sq.alias },
                });
            },
            .table_function => |tf| {
                // Table function call — create a special scan node for table-valued functions
                // For now, we'll use a scan node with table name as the function name
                // and store the args for executor to process
                return self.createNode(.{ .table_function_scan = .{
                    .function_name = tf.name,
                    .args = tf.args,
                    .alias = tf.alias,
                    .is_lateral = tf.is_lateral,
                    .with_ordinality = tf.with_ordinality,
                    .column_names = tf.column_names,
                } });
            },
            .values_table => |vt| {
                return self.createNode(.{ .values_table_scan = .{
                    .rows = vt.rows,
                    .alias = vt.alias,
                    .column_names = vt.column_names,
                } });
            },
            .match_recognize => |mr| {
                const sub_plan = try self.planTableRef(mr.source);
                return self.createNode(.{ .match_recognize = .{
                    .input = sub_plan,
                    .spec = mr.spec,
                    .alias = mr.alias,
                } });
            },
        };
    }

    fn buildProjectColumns(
        self: *Planner,
        columns: []const ast.ResultColumn,
    ) PlanError![]const PlanNode.ProjectColumn {
        const alloc = self.arena.allocator();
        var result = std.ArrayListUnmanaged(PlanNode.ProjectColumn).empty;

        for (columns) |col| {
            switch (col) {
                .all_columns => {
                    // SELECT * — will be expanded during execution
                    const star = self.arena.create(
                        ast.Expr,
                        .{ .column_ref = .{ .name = "*" } },
                    ) catch
                        return error.OutOfMemory;
                    result.append(alloc, .{ .expr = star }) catch return error.OutOfMemory;
                },
                .table_all_columns => |table| {
                    // t.* — will be expanded during execution
                    const star = self.arena.create(ast.Expr, .{
                        .column_ref = .{ .name = "*", .prefix = table },
                    }) catch return error.OutOfMemory;
                    result.append(alloc, .{ .expr = star }) catch return error.OutOfMemory;
                },
                .expr => |e| {
                    result.append(alloc, .{
                        .expr = e.value,
                        .alias = e.alias,
                    }) catch return error.OutOfMemory;
                },
            }
        }

        return result.toOwnedSlice(alloc) catch return error.OutOfMemory;
    }

    fn extractAggregates(
        self: *Planner,
        columns: []const ast.ResultColumn,
    ) PlanError![]const PlanNode.AggregateExpr {
        const alloc = self.arena.allocator();
        var aggs = std.ArrayListUnmanaged(PlanNode.AggregateExpr).empty;

        for (columns) |col| {
            switch (col) {
                .expr => |e| {
                    if (self.isAggregateExpr(e.value)) {
                        const agg = self.exprToAggregate(e.value, e.alias);
                        if (agg) |a| {
                            aggs.append(alloc, a) catch return error.OutOfMemory;
                        }
                    }
                },
                else => {},
            }
        }

        return aggs.toOwnedSlice(alloc) catch return error.OutOfMemory;
    }

    const WindowExtractResult = struct {
        funcs: []const *const ast.Expr,
        aliases: []const ?[]const u8,
    };

    fn extractWindowFunctions(
        self: *Planner,
        columns: []const ast.ResultColumn,
        window_defs: []const ast.WindowDef,
    ) PlanError!WindowExtractResult {
        const alloc = self.arena.allocator();
        var funcs = std.ArrayListUnmanaged(*const ast.Expr).empty;
        var aliases = std.ArrayListUnmanaged(?[]const u8).empty;

        for (columns) |col| {
            switch (col) {
                .expr => |e| {
                    if (e.value.* == .window_function) {
                        const resolved = try self.resolveWindowRef(e.value, window_defs);
                        funcs.append(alloc, resolved) catch return error.OutOfMemory;
                        aliases.append(alloc, e.alias) catch return error.OutOfMemory;
                    }
                },
                else => {},
            }
        }

        return .{
            .funcs = funcs.toOwnedSlice(alloc) catch return error.OutOfMemory,
            .aliases = aliases.toOwnedSlice(alloc) catch return error.OutOfMemory,
        };
    }

    /// Resolve a window function expression that references a named window definition.
    /// If the expression has a window_name, merge the named definition's spec into it.
    fn resolveWindowRef(
        self: *Planner,
        expr: *const ast.Expr,
        window_defs: []const ast.WindowDef,
    ) PlanError!*const ast.Expr {
        const wf = expr.window_function;
        const win_name = wf.window_name orelse return expr;

        // Look up the named window definition
        for (window_defs) |def| {
            if (std.mem.eql(u8, def.name, win_name)) {
                // Create a new expression with the named definition's spec merged in.
                // Inline spec (if any) overrides the named definition.
                return self.arena.create(ast.Expr, .{ .window_function = .{
                    .name = wf.name,
                    .args = wf.args,
                    .distinct = wf.distinct,
                    .partition_by = if (wf.partition_by.len > 0)
                        wf.partition_by
                    else
                        def.partition_by,
                    .order_by = if (wf.order_by.len > 0) wf.order_by else def.order_by,
                    .frame = if (wf.frame != null) wf.frame else def.frame,
                    .window_name = null,
                } }) catch return error.OutOfMemory;
            }
        }

        // Named window not found — return as-is (analyzer should catch this)
        return expr;
    }

    fn isAggregateExpr(_: *Planner, expr: *const ast.Expr) bool {
        return switch (expr.*) {
            .function_call => |fc| isAggregateName(fc.name),
            .ordered_set_agg => true,
            else => false,
        };
    }

    fn exprToAggregate(
        self: *Planner,
        expr: *const ast.Expr,
        alias: ?[]const u8,
    ) ?PlanNode.AggregateExpr {
        return switch (expr.*) {
            .function_call => |fc| {
                var func = aggFuncFromName(fc.name) orelse return null;
                // Distinguish COUNT(*) from COUNT(expr)
                if (func == .count and fc.args.len > 0 and
                    fc.args[0].* == .column_ref and
                    std.mem.eql(u8, fc.args[0].column_ref.name, "*"))
                {
                    func = .count_star;
                }
                // For two-argument aggregates (regression functions, json_object_agg), populate
                // arg2
                const is_two_arg_agg = func == .corr or func == .covar_pop or func == .covar_samp or
                    func == .regr_slope or func == .regr_intercept or func == .regr_r2 or
                    func == .regr_count or func == .regr_avgx or func == .regr_avgy or
                    func == .regr_sxx or func == .regr_syy or func == .regr_sxy or
                    func == .json_object_agg;

                // For GROUPING(): store all args
                if (func == .grouping) {
                    return .{
                        .func = func,
                        .args = fc.args,
                        .alias = alias,
                    };
                }

                // Thread inline ORDER BY (e.g. string_agg(col, ',' ORDER BY col)) into plan
                const a = self.arena.allocator();
                var fc_order_exprs = std.ArrayListUnmanaged(*const ast.Expr).empty;
                var fc_order_dirs = std.ArrayListUnmanaged(ast.OrderDirection).empty;
                for (fc.order_by) |item| {
                    fc_order_exprs.append(a, item.expr) catch return null;
                    fc_order_dirs.append(a, item.direction) catch return null;
                }

                return .{
                    .func = func,
                    .arg = if (func == .count_star)
                        null
                    else if (fc.args.len > 0)
                        fc.args[0]
                    else
                        null,
                    .arg2 = if (is_two_arg_agg and fc.args.len > 1) fc.args[1] else null,
                    .alias = alias,
                    .distinct = fc.distinct,
                    .separator = if (func == .string_agg and fc.args.len > 1) fc.args[1] else null,
                    .filter_expr = fc.filter_clause,
                    .order_exprs = fc_order_exprs.toOwnedSlice(a) catch return null,
                    .order_dirs = fc_order_dirs.toOwnedSlice(a) catch return null,
                };
            },
            .ordered_set_agg => |osa| {
                const func: AggFunc = blk: {
                    if (std.ascii.eqlIgnoreCase(osa.name, "percentile_cont"))
                        break :blk .percentile_cont;
                    if (std.ascii.eqlIgnoreCase(osa.name, "percentile_disc"))
                        break :blk .percentile_disc;
                    if (std.ascii.eqlIgnoreCase(osa.name, "mode")) break :blk .mode;
                    return null;
                };
                // Collect order_by expressions and directions
                const a = self.arena.allocator();
                var order_exprs = std.ArrayListUnmanaged(*const ast.Expr).empty;
                var order_dirs = std.ArrayListUnmanaged(ast.OrderDirection).empty;
                for (osa.order_by) |item| {
                    order_exprs.append(a, item.expr) catch return null;
                    order_dirs.append(a, item.direction) catch return null;
                }
                return .{
                    .func = func,
                    .arg = if (osa.args.len > 0) osa.args[0] else null,
                    .alias = alias,
                    .order_exprs = order_exprs.toOwnedSlice(a) catch return null,
                    .order_dirs = order_dirs.toOwnedSlice(a) catch return null,
                };
            },
            else => null,
        };
    }

    // ── INSERT planning ───────────────────────

    fn planInsert(self: *Planner, stmt: ast.InsertStmt) PlanError!LogicalPlan {
        const node = try self.createNode(.{ .values = .{
            .table = stmt.table,
            .columns = stmt.columns,
            .rows = stmt.values,
            .on_conflict = stmt.on_conflict,
            .returning = stmt.returning,
        } });
        return .{ .root = node, .plan_type = .insert, .returning = stmt.returning };
    }

    // ── UPDATE planning ───────────────────────

    fn planUpdate(self: *Planner, stmt: ast.UpdateStmt) PlanError!LogicalPlan {
        // UPDATE → Scan → Filter(WHERE) → Project(assignments)
        var node: *const PlanNode = try self.createNode(.{ .scan = .{
            .table = stmt.table,
        } });

        if (stmt.where) |where_expr| {
            node = try self.createNode(.{ .filter = .{
                .input = node,
                .predicate = where_expr,
            } });
        }

        // Wrap assignments as project columns
        const alloc = self.arena.allocator();
        var proj_cols = std.ArrayListUnmanaged(PlanNode.ProjectColumn).empty;
        for (stmt.assignments) |assignment| {
            proj_cols.append(alloc, .{
                .expr = assignment.value,
                .alias = assignment.column,
            }) catch return error.OutOfMemory;
        }

        node = try self.createNode(.{ .project = .{
            .input = node,
            .columns = proj_cols.toOwnedSlice(alloc) catch return error.OutOfMemory,
        } });

        return .{ .root = node, .plan_type = .update, .returning = stmt.returning };
    }

    // ── DELETE planning ───────────────────────

    fn planDelete(self: *Planner, stmt: ast.DeleteStmt) PlanError!LogicalPlan {
        // DELETE → Scan → Filter(WHERE)
        var node: *const PlanNode = try self.createNode(.{ .scan = .{
            .table = stmt.table,
        } });

        if (stmt.where) |where_expr| {
            node = try self.createNode(.{ .filter = .{
                .input = node,
                .predicate = where_expr,
            } });
        }

        return .{ .root = node, .plan_type = .delete, .returning = stmt.returning };
    }

    // ── DDL planning (pass-through) ───────────────────

    fn planCreateTable(self: *Planner, stmt: ast.CreateTableStmt) PlanError!LogicalPlan {
        const desc = std.fmt.allocPrint(
            self.arena.allocator(),
            "CREATE TABLE {s}",
            .{stmt.name},
        ) catch
            return error.OutOfMemory;
        const node = try self.createNode(.{ .empty = .{ .description = desc } });
        return .{ .root = node, .plan_type = .create_table };
    }

    fn planDropTable(self: *Planner, stmt: ast.DropTableStmt) PlanError!LogicalPlan {
        const desc = std.fmt.allocPrint(
            self.arena.allocator(),
            "DROP TABLE {s}",
            .{stmt.name},
        ) catch
            return error.OutOfMemory;
        const node = try self.createNode(.{ .empty = .{ .description = desc } });
        return .{ .root = node, .plan_type = .drop_table };
    }

    fn planCreateIndex(self: *Planner, stmt: ast.CreateIndexStmt) PlanError!LogicalPlan {
        const desc = std.fmt.allocPrint(
            self.arena.allocator(),
            "CREATE INDEX {s} ON {s}",
            .{ stmt.name, stmt.table },
        ) catch
            return error.OutOfMemory;
        const node = try self.createNode(.{ .empty = .{ .description = desc } });
        return .{ .root = node, .plan_type = .create_index };
    }

    fn planDropIndex(self: *Planner, stmt: ast.DropIndexStmt) PlanError!LogicalPlan {
        const desc = std.fmt.allocPrint(
            self.arena.allocator(),
            "DROP INDEX {s}",
            .{stmt.name},
        ) catch
            return error.OutOfMemory;
        const node = try self.createNode(.{ .empty = .{ .description = desc } });
        return .{ .root = node, .plan_type = .drop_index };
    }

    fn planTransaction(self: *Planner) PlanError!LogicalPlan {
        const node = try self.createNode(.{ .empty = .{ .description = "TRANSACTION" } });
        return .{ .root = node, .plan_type = .transaction };
    }

    fn planExplain(self: *Planner, stmt: ast.ExplainStmt) PlanError!LogicalPlan {
        const inner = try self.plan(stmt.stmt.*);
        _ = inner;
        const node = try self.createNode(.{ .empty = .{ .description = "EXPLAIN" } });
        return .{ .root = node, .plan_type = .explain };
    }

    // ── Helper ──────────────────────────

    fn createNode(self: *Planner, value: PlanNode) PlanError!*const PlanNode {
        return self.arena.create(PlanNode, value) catch return error.OutOfMemory;
    }
};

// ── Aggregate Function Helpers ─────────────────────

fn isAggregateName(name: []const u8) bool {
    return aggFuncFromName(name) != null;
}

fn aggFuncFromName(name: []const u8) ?AggFunc {
    var buf: [16]u8 = undefined;
    const len = @min(name.len, buf.len);
    for (name[0..len], 0..) |c, i| {
        buf[i] = std.ascii.toLower(c);
    }
    const lower = buf[0..len];

    if (std.mem.eql(u8, lower, "count")) return .count;
    if (std.mem.eql(u8, lower, "sum")) return .sum;
    if (std.mem.eql(u8, lower, "avg")) return .avg;
    if (std.mem.eql(u8, lower, "min")) return .min;
    if (std.mem.eql(u8, lower, "max")) return .max;
    if (std.mem.eql(u8, lower, "json_agg")) return .json_agg;
    if (std.mem.eql(u8, lower, "json_arrayagg")) return .json_agg;
    if (std.mem.eql(u8, lower, "array_agg")) return .array_agg;
    if (std.mem.eql(u8, lower, "string_agg")) return .string_agg;
    if (std.mem.eql(u8, lower, "bool_and")) return .bool_and;
    if (std.mem.eql(u8, lower, "bool_or")) return .bool_or;
    if (std.mem.eql(u8, lower, "bit_and")) return .bit_and;
    if (std.mem.eql(u8, lower, "bit_or")) return .bit_or;
    if (std.mem.eql(u8, lower, "var_pop")) return .var_pop;
    if (std.mem.eql(u8, lower, "var_samp")) return .var_samp;
    if (std.mem.eql(u8, lower, "variance")) return .variance;
    if (std.mem.eql(u8, lower, "stddev_pop")) return .stddev_pop;
    if (std.mem.eql(u8, lower, "stddev_samp")) return .stddev_samp;
    if (std.mem.eql(u8, lower, "stddev")) return .stddev;
    if (std.mem.eql(u8, lower, "every")) return .every;
    if (std.mem.eql(u8, lower, "corr")) return .corr;
    if (std.mem.eql(u8, lower, "covar_pop")) return .covar_pop;
    if (std.mem.eql(u8, lower, "covar_samp")) return .covar_samp;
    if (std.mem.eql(u8, lower, "regr_slope")) return .regr_slope;
    if (std.mem.eql(u8, lower, "regr_intercept")) return .regr_intercept;
    if (std.mem.eql(u8, lower, "regr_r2")) return .regr_r2;
    if (std.mem.eql(u8, lower, "regr_count")) return .regr_count;
    if (std.mem.eql(u8, lower, "regr_avgx")) return .regr_avgx;
    if (std.mem.eql(u8, lower, "regr_avgy")) return .regr_avgy;
    if (std.mem.eql(u8, lower, "regr_sxx")) return .regr_sxx;
    if (std.mem.eql(u8, lower, "regr_syy")) return .regr_syy;
    if (std.mem.eql(u8, lower, "regr_sxy")) return .regr_sxy;
    if (std.mem.eql(u8, lower, "percentile_cont")) return .percentile_cont;
    if (std.mem.eql(u8, lower, "percentile_disc")) return .percentile_disc;
    if (std.mem.eql(u8, lower, "mode")) return .mode;
    if (std.mem.eql(u8, lower, "grouping")) return .grouping;
    if (std.mem.eql(u8, lower, "json_object_agg") or
        std.mem.eql(u8, lower, "json_objectagg") or
        std.mem.eql(u8, lower, "jsonb_object_agg")) return .json_object_agg;
    return null;
}

// ── Plan Display (for EXPLAIN) ─────────────────────

/// Display name of a set operation in EXPLAIN output.
fn setOpDisplayName(op: ast.SetOpType) []const u8 {
    const name = switch (op) {
        .@"union" => "Union",
        .union_all => "Union All",
        .intersect => "Intersect",
        .except => "Except",
    };
    std.debug.assert(name.len > 0);
    std.debug.assert(name[0] >= 'A' and name[0] <= 'Z');
    return name;
}

/// Format a logical plan as indented text (for EXPLAIN output).
pub fn formatPlan(node: *const PlanNode, writer: anytype, depth: usize) !void {
    for (0..depth) |_| try writer.writeAll("  ");
    try formatPlanHeader(node, writer);
    switch (node.*) {
        .scan, .table_function_scan, .values_table_scan, .values, .empty => {},
        .filter => |f| try formatPlan(f.input, writer, depth + 1),
        .project => |p| try formatPlan(p.input, writer, depth + 1),
        .subquery_scan => |s| try formatPlan(s.input, writer, depth + 1),
        .join => |j| {
            try formatPlan(j.left, writer, depth + 1);
            try formatPlan(j.right, writer, depth + 1);
        },
        .sort => |s| try formatPlan(s.input, writer, depth + 1),
        .aggregate => |a| try formatPlan(a.input, writer, depth + 1),
        .limit => |l| try formatPlan(l.input, writer, depth + 1),
        .set_op => |s| {
            try formatPlan(s.left, writer, depth + 1);
            try formatPlan(s.right, writer, depth + 1);
        },
        .distinct => |d| try formatPlan(d.input, writer, depth + 1),
        .window => |w| try formatPlan(w.input, writer, depth + 1),
        .match_recognize => |mr| try formatPlan(mr.input, writer, depth + 1),
    }
}

/// Write the one-line EXPLAIN description of `node` (no indentation, no children).
fn formatPlanHeader(node: *const PlanNode, writer: anytype) !void {
    switch (node.*) {
        .scan => |s| {
            // Step 6: Distinguish index-only scan from regular scan for testing/visibility
            if (s.index_only) {
                try writer.print("Index Only Scan: {s}", .{s.table});
            } else {
                try writer.print("Scan: {s}", .{s.table});
            }
            if (s.alias) |a| try writer.print(" AS {s}", .{a});
            try writer.writeAll("\n");
        },
        .table_function_scan => |tfs| {
            try writer.print("TableFunction: {s}({d} args)", .{ tfs.function_name, tfs.args.len });
            if (tfs.alias) |a| try writer.print(" AS {s}", .{a});
            try writer.writeAll("\n");
        },
        .values_table_scan => |vts| {
            try writer.print("ValuesTable: {s} ({d} rows)\n", .{ vts.alias, vts.rows.len });
        },
        .filter => try writer.writeAll("Filter\n"),
        .project => |p| try writer.print("Project ({d} columns)\n", .{p.columns.len}),
        .subquery_scan => |s| try writer.print("Subquery Scan: {s}\n", .{s.alias}),
        .join => |j| try writer.print("Join ({s})\n", .{@tagName(j.join_type)}),
        .sort => |s| try writer.print("Sort ({d} keys)\n", .{s.order_by.len}),
        .aggregate => |a| {
            try writer.print(
                "Aggregate ({d} groups, {d} aggs)\n",
                .{ a.group_by.len, a.aggregates.len },
            );
        },
        .limit => |l| {
            try writer.writeAll("Limit");
            if (l.offset_expr != null) try writer.writeAll("+Offset");
            try writer.writeAll("\n");
        },
        .set_op => |s| try writer.print("SetOp: {s}\n", .{setOpDisplayName(s.op)}),
        .distinct => |d| {
            if (d.on_exprs.len > 0) {
                try writer.print("Distinct On ({d} exprs)\n", .{d.on_exprs.len});
            } else {
                try writer.writeAll("Distinct\n");
            }
        },
        .window => |w| try writer.print("Window ({d} funcs)\n", .{w.funcs.len}),
        .match_recognize => |mr| {
            try writer.print(
                "MatchRecognize (rows_per_match={s}, skip={s})\n",
                .{ @tagName(mr.spec.rows_per_match), @tagName(mr.spec.after_match_skip) },
            );
        },
        .values => |v| try writer.print("Values: {s} ({d} rows)\n", .{ v.table, v.rows.len }),
        .empty => |e| try writer.print("Empty: {s}\n", .{e.description}),
    }
}

// ── Tests ────────────────────────────

const testing = std.testing;
const parser_mod = @import("parser.zig");

/// Test helper: create a MemorySchema with a "users" table.
fn testSchema(alloc: Allocator) analyzer_mod.MemorySchema {
    var schema = analyzer_mod.MemorySchema.init(alloc);
    schema.addTable("users", &.{
        .{
            .name = "id",
            .column_type = .integer,
            .flags = .{ .primary_key = true, .not_null = true },
        },
        .{ .name = "name", .column_type = .text, .flags = .{ .not_null = true } },
        .{ .name = "email", .column_type = .text, .flags = .{} },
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

/// Helper: parse SQL and plan it.
fn parseAndPlan(
    alloc: Allocator,
    sql: []const u8,
    arena: *ast.AstArena,
    schema: *analyzer_mod.MemorySchema,
) !LogicalPlan {
    var p = try parser_mod.Parser.init(alloc, sql, arena);
    defer p.deinit();

    const stmt = try p.parseStatement();
    if (stmt == null) return error.InvalidPlan;

    var planner = Planner.init(arena, schema.provider());
    return planner.plan(stmt.?);
}

/// Structural equality for AST expressions (column refs and simple literals).
fn astExprsEq(a: *const ast.Expr, b: *const ast.Expr) bool {
    if (a == b) return true;
    if (std.meta.activeTag(a.*) != std.meta.activeTag(b.*)) return false;
    switch (a.*) {
        .column_ref => |na| {
            const nb = b.column_ref;
            if (!std.mem.eql(u8, na.name, nb.name)) return false;
            if ((na.prefix == null) != (nb.prefix == null)) return false;
            if (na.prefix) |pa| return std.mem.eql(u8, pa, nb.prefix.?);
            return true;
        },
        .integer_literal => |n| return n == b.integer_literal,
        else => return false,
    }
}

/// Expand a GroupBySpec (ROLLUP/CUBE/GROUPING SETS) into:
/// - all_cols: the ordered union of all group-by column expressions
/// - sets: the list of concrete grouping sets
fn expandGroupBySpec(alloc: std.mem.Allocator, spec: *const ast.GroupBySpec) !struct {
    all_cols: []const *const ast.Expr,
    sets: []const []const *const ast.Expr,
} {
    switch (spec.*) {
        .regular => |cols| {
            var sets = std.ArrayListUnmanaged([]const *const ast.Expr).empty;
            try sets.append(alloc, cols);
            return .{
                .all_cols = cols,
                .sets = try sets.toOwnedSlice(alloc),
            };
        },
        .rollup => |cols| {
            // ROLLUP(c1,...,cn) → n+1 sets: (c1..cn), (c1..cn-1), ..., (c1), ()
            var sets = std.ArrayListUnmanaged([]const *const ast.Expr).empty;
            var i: usize = cols.len + 1;
            while (i > 0) {
                i -= 1;
                try sets.append(alloc, cols[0..i]);
            }
            return .{
                .all_cols = cols,
                .sets = try sets.toOwnedSlice(alloc),
            };
        },
        .cube => |cols| {
            // CUBE(c1,...,cn) → 2^n sets (all subsets), largest first
            const n = cols.len;
            const num_sets: usize = @as(usize, 1) << @as(u6, @intCast(n));
            var sets = std.ArrayListUnmanaged([]const *const ast.Expr).empty;
            var m: usize = num_sets;
            while (m > 0) : (m -= 1) {
                const cur_mask = m - 1;
                var subset = std.ArrayListUnmanaged(*const ast.Expr).empty;
                for (cols, 0..) |col, j| {
                    const shift = @as(u6, @intCast(j));
                    if ((cur_mask >> shift) & 1 == 1) {
                        try subset.append(alloc, col);
                    }
                }
                try sets.append(alloc, try subset.toOwnedSlice(alloc));
            }
            return .{
                .all_cols = cols,
                .sets = try sets.toOwnedSlice(alloc),
            };
        },
        .grouping_sets => |gsets| {
            // Deduplicate columns across all sets using structural equality
            var all_cols_list = std.ArrayListUnmanaged(*const ast.Expr).empty;
            for (gsets) |gset| {
                for (gset) |col| {
                    var found = false;
                    for (all_cols_list.items) |existing| {
                        if (astExprsEq(existing, col)) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) try all_cols_list.append(alloc, col);
                }
            }
            return .{
                .all_cols = try all_cols_list.toOwnedSlice(alloc),
                .sets = gsets,
            };
        },
    }
}

test "plan simple SELECT" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(testing.allocator, "SELECT * FROM users;", &arena, &schema);
    try testing.expectEqual(PlanType.select_query, plan.plan_type);

    // Should be: Project → Scan
    switch (plan.root.*) {
        .project => |p| {
            try testing.expect(p.columns.len >= 1);
            switch (p.input.*) {
                .scan => |s| try testing.expectEqualStrings("users", s.table),
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "plan SELECT with WHERE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT id, name FROM users WHERE age > 18;",
        &arena,
        &schema,
    );

    // Should be: Project → Filter → Scan
    switch (plan.root.*) {
        .project => |p| {
            try testing.expectEqual(@as(usize, 2), p.columns.len);
            switch (p.input.*) {
                .filter => |f| {
                    switch (f.input.*) {
                        .scan => |s| try testing.expectEqualStrings("users", s.table),
                        else => return error.InvalidPlan,
                    }
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "plan SELECT with ORDER BY" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT * FROM users ORDER BY name ASC;",
        &arena,
        &schema,
    );

    // Should be: Project → Sort → Scan (Sort before Project so ORDER BY can access all columns)
    switch (plan.root.*) {
        .project => |p| {
            switch (p.input.*) {
                .sort => |s| {
                    try testing.expectEqual(@as(usize, 1), s.order_by.len);
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "plan SELECT with LIMIT" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT * FROM users LIMIT 10;",
        &arena,
        &schema,
    );

    // Should be: Limit → Project → Scan
    switch (plan.root.*) {
        .limit => |l| {
            try testing.expect(l.limit_expr != null);
            try testing.expect(l.offset_expr == null);
        },
        else => return error.InvalidPlan,
    }
}

test "plan SELECT with LIMIT and OFFSET" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT * FROM users LIMIT 10 OFFSET 5;",
        &arena,
        &schema,
    );

    switch (plan.root.*) {
        .limit => |l| {
            try testing.expect(l.limit_expr != null);
            try testing.expect(l.offset_expr != null);
        },
        else => return error.InvalidPlan,
    }
}

test "plan SELECT with JOIN" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT u.name, o.amount FROM users u JOIN orders o ON u.id = o.user_id;",
        &arena,
        &schema,
    );

    // Should be: Project → Join → (Scan, Scan)
    switch (plan.root.*) {
        .project => |p| {
            try testing.expectEqual(@as(usize, 2), p.columns.len);
            switch (p.input.*) {
                .join => |j| {
                    try testing.expectEqual(ast.JoinType.inner, j.join_type);
                    try testing.expect(j.on_condition != null);
                    switch (j.left.*) {
                        .scan => |s| try testing.expectEqualStrings("users", s.table),
                        else => return error.InvalidPlan,
                    }
                    switch (j.right.*) {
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

test "plan SELECT with GROUP BY" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT name, COUNT(id) FROM users GROUP BY name;",
        &arena,
        &schema,
    );

    // Should be: Project → Aggregate → Scan
    switch (plan.root.*) {
        .project => |proj| {
            switch (proj.input.*) {
                .aggregate => |a| {
                    try testing.expectEqual(@as(usize, 1), a.group_by.len);
                    try testing.expectEqual(@as(usize, 1), a.aggregates.len);
                    try testing.expectEqual(AggFunc.count, a.aggregates[0].func);
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "plan SELECT with WHERE, ORDER BY, LIMIT" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT id, name FROM users WHERE age > 21 ORDER BY name LIMIT 5;",
        &arena,
        &schema,
    );

    // Should be: Limit → Project → Sort → Filter → Scan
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

test "plan INSERT" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "INSERT INTO users (id, name) VALUES (1, 'Alice');",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.insert, plan.plan_type);
    switch (plan.root.*) {
        .values => |v| {
            try testing.expectEqualStrings("users", v.table);
            try testing.expectEqual(@as(usize, 2), v.columns.?.len);
            try testing.expectEqual(@as(usize, 1), v.rows.len);
        },
        else => return error.InvalidPlan,
    }
}

test "plan UPDATE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "UPDATE users SET name = 'Bob' WHERE id = 1;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.update, plan.plan_type);
    // Should be: Project → Filter → Scan
    switch (plan.root.*) {
        .project => |p| {
            try testing.expectEqual(@as(usize, 1), p.columns.len);
            try testing.expectEqualStrings("name", p.columns[0].alias.?);
            switch (p.input.*) {
                .filter => |f| {
                    switch (f.input.*) {
                        .scan => |s| try testing.expectEqualStrings("users", s.table),
                        else => return error.InvalidPlan,
                    }
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "plan DELETE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "DELETE FROM users WHERE id = 1;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.delete, plan.plan_type);
    // Should be: Filter → Scan
    switch (plan.root.*) {
        .filter => |f| {
            switch (f.input.*) {
                .scan => |s| try testing.expectEqualStrings("users", s.table),
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "plan DELETE without WHERE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(testing.allocator, "DELETE FROM users;", &arena, &schema);

    try testing.expectEqual(PlanType.delete, plan.plan_type);
    switch (plan.root.*) {
        .scan => |s| try testing.expectEqualStrings("users", s.table),
        else => return error.InvalidPlan,
    }
}

test "plan CREATE TABLE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT);",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.create_table, plan.plan_type);
    switch (plan.root.*) {
        .empty => |e| try testing.expect(std.mem.find(u8, e.description, "products") != null),
        else => return error.InvalidPlan,
    }
}

test "plan DROP TABLE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(testing.allocator, "DROP TABLE users;", &arena, &schema);

    try testing.expectEqual(PlanType.drop_table, plan.plan_type);
    switch (plan.root.*) {
        .empty => |e| try testing.expect(std.mem.find(u8, e.description, "users") != null),
        else => return error.InvalidPlan,
    }
}

test "plan CREATE INDEX" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE INDEX idx_name ON users (name);",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.create_index, plan.plan_type);
    switch (plan.root.*) {
        .empty => |e| {
            try testing.expect(std.mem.find(u8, e.description, "idx_name") != null);
            try testing.expect(std.mem.find(u8, e.description, "users") != null);
        },
        else => return error.InvalidPlan,
    }
}

test "plan DROP INDEX" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(testing.allocator, "DROP INDEX idx_name;", &arena, &schema);
    try testing.expectEqual(PlanType.drop_index, plan.plan_type);
}

test "plan BEGIN" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(testing.allocator, "BEGIN;", &arena, &schema);
    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan COMMIT" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(testing.allocator, "COMMIT;", &arena, &schema);
    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan LEFT JOIN" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT * FROM users LEFT JOIN orders ON users.id = orders.user_id;",
        &arena,
        &schema,
    );

    switch (plan.root.*) {
        .project => |p| {
            switch (p.input.*) {
                .join => |j| try testing.expectEqual(ast.JoinType.left, j.join_type),
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "formatPlan simple select" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(testing.allocator, "SELECT * FROM users;", &arena, &schema);

    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try formatPlan(plan.root, &w, 0);
    const output = w.buffered();
    try testing.expect(std.mem.find(u8, output, "Project") != null);
    try testing.expect(std.mem.find(u8, output, "Scan: users") != null);
}

test "formatPlanHeader describes one node without children or indentation" {
    const scan: PlanNode = .{ .scan = .{ .table = "t", .alias = "x", .index_only = true } };
    const filter: PlanNode = .{ .filter = .{ .input = &scan, .predicate = undefined } };
    const empty: PlanNode = .{ .empty = .{ .description = "none" } };

    var buf: [128]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try formatPlanHeader(&scan, &w);
    try testing.expectEqualStrings("Index Only Scan: t AS x\n", w.buffered());

    // A filter prints only its own line; the child scan is formatPlan's job.
    w = .fixed(&buf);
    try formatPlanHeader(&filter, &w);
    try testing.expectEqualStrings("Filter\n", w.buffered());

    w = .fixed(&buf);
    try formatPlanHeader(&empty, &w);
    try testing.expectEqualStrings("Empty: none\n", w.buffered());

    // formatPlan indents the child by two spaces per depth level.
    w = .fixed(&buf);
    try formatPlan(&filter, &w, 1);
    try testing.expectEqualStrings("  Filter\n    Index Only Scan: t AS x\n", w.buffered());
}

test "formatPlan with filter and sort" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT name FROM users WHERE age > 18 ORDER BY name;",
        &arena,
        &schema,
    );

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try formatPlan(plan.root, &w, 0);
    const output = w.buffered();
    try testing.expect(std.mem.find(u8, output, "Sort") != null);
    try testing.expect(std.mem.find(u8, output, "Filter") != null);
    try testing.expect(std.mem.find(u8, output, "Scan") != null);
}

test "plan SELECT with aggregate functions" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT name, SUM(age), AVG(age) FROM users GROUP BY name;",
        &arena,
        &schema,
    );

    switch (plan.root.*) {
        .project => |proj| {
            switch (proj.input.*) {
                .aggregate => |a| {
                    try testing.expectEqual(@as(usize, 1), a.group_by.len);
                    try testing.expectEqual(@as(usize, 2), a.aggregates.len);
                    try testing.expectEqual(AggFunc.sum, a.aggregates[0].func);
                    try testing.expectEqual(AggFunc.avg, a.aggregates[1].func);
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "plan SELECT without FROM" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(testing.allocator, "SELECT 1 + 2;", &arena, &schema);

    switch (plan.root.*) {
        .project => |p| {
            try testing.expectEqual(@as(usize, 1), p.columns.len);
            switch (p.input.*) {
                .empty => {},
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "plan SELECT with HAVING" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT name, COUNT(id) FROM users GROUP BY name HAVING COUNT(id) > 1;",
        &arena,
        &schema,
    );

    // Should be: Project → Filter(HAVING) → Aggregate → Scan
    switch (plan.root.*) {
        .project => |proj| {
            switch (proj.input.*) {
                .filter => |f| {
                    switch (f.input.*) {
                        .aggregate => {},
                        else => return error.InvalidPlan,
                    }
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "plan INSERT with multiple rows" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "INSERT INTO users (id, name) VALUES (1, 'Alice'), (2, 'Bob');",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.insert, plan.plan_type);
    switch (plan.root.*) {
        .values => |v| {
            try testing.expectEqual(@as(usize, 2), v.rows.len);
        },
        else => return error.InvalidPlan,
    }
}

test "plan UPDATE without WHERE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "UPDATE users SET name = 'X';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.update, plan.plan_type);
    // Should be: Project → Scan (no filter)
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

test "ValueType.fromColumnType" {
    try testing.expectEqual(ValueType.integer, ValueType.fromColumnType(.integer));
    try testing.expectEqual(ValueType.real, ValueType.fromColumnType(.real));
    try testing.expectEqual(ValueType.text, ValueType.fromColumnType(.text));
    try testing.expectEqual(ValueType.blob, ValueType.fromColumnType(.blob));
    try testing.expectEqual(ValueType.boolean, ValueType.fromColumnType(.boolean));
    try testing.expectEqual(ValueType.text, ValueType.fromColumnType(.untyped));
}

test "ValueType.toColumnType" {
    try testing.expectEqual(ColumnType.integer, ValueType.integer.toColumnType());
    try testing.expectEqual(ColumnType.real, ValueType.real.toColumnType());
    try testing.expectEqual(ColumnType.text, ValueType.text.toColumnType());
    try testing.expectEqual(ColumnType.blob, ValueType.blob.toColumnType());
    try testing.expectEqual(ColumnType.boolean, ValueType.boolean.toColumnType());
    try testing.expectEqual(ColumnType.untyped, ValueType.null_type.toColumnType());
}

test "ValueType fromColumnType and toColumnType roundtrip" {
    // integer -> ValueType.integer -> ColumnType.integer
    try testing.expectEqual(ColumnType.integer, ValueType.fromColumnType(.integer).toColumnType());
    try testing.expectEqual(ColumnType.real, ValueType.fromColumnType(.real).toColumnType());
    try testing.expectEqual(ColumnType.text, ValueType.fromColumnType(.text).toColumnType());
    try testing.expectEqual(ColumnType.blob, ValueType.fromColumnType(.blob).toColumnType());
    try testing.expectEqual(ColumnType.boolean, ValueType.fromColumnType(.boolean).toColumnType());
    // untyped -> text -> text (not a round-trip back to untyped, by design)
    try testing.expectEqual(ColumnType.text, ValueType.fromColumnType(.untyped).toColumnType());
}

test "aggFuncFromName" {
    try testing.expectEqual(AggFunc.count, aggFuncFromName("COUNT").?);
    try testing.expectEqual(AggFunc.sum, aggFuncFromName("SUM").?);
    try testing.expectEqual(AggFunc.avg, aggFuncFromName("avg").?);
    try testing.expectEqual(AggFunc.min, aggFuncFromName("Min").?);
    try testing.expectEqual(AggFunc.max, aggFuncFromName("MAX").?);
    try testing.expectEqual(AggFunc.json_agg, aggFuncFromName("json_agg").?);
    try testing.expectEqual(AggFunc.array_agg, aggFuncFromName("ARRAY_AGG").?);
    try testing.expect(aggFuncFromName("unknown") == null);
}

test "aggFuncFromName SQL:2016 JSON_ARRAYAGG alias" {
    try testing.expectEqual(AggFunc.json_agg, aggFuncFromName("json_arrayagg").?);
    try testing.expectEqual(AggFunc.json_agg, aggFuncFromName("JSON_ARRAYAGG").?);
    try testing.expectEqual(AggFunc.json_agg, aggFuncFromName("Json_Arrayagg").?);
}

test "aggFuncFromName SQL:2016 JSON_OBJECTAGG alias" {
    try testing.expectEqual(AggFunc.json_object_agg, aggFuncFromName("json_objectagg").?);
    try testing.expectEqual(AggFunc.json_object_agg, aggFuncFromName("JSON_OBJECTAGG").?);
    try testing.expectEqual(AggFunc.json_object_agg, aggFuncFromName("Json_Objectagg").?);
}

test "Scan with schema columns" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(testing.allocator, "SELECT * FROM users;", &arena, &schema);

    switch (plan.root.*) {
        .project => |p| {
            switch (p.input.*) {
                .scan => |s| {
                    try testing.expectEqual(@as(usize, 4), s.columns.len);
                    try testing.expectEqualStrings("id", s.columns[0].column);
                    try testing.expectEqualStrings("name", s.columns[1].column);
                    try testing.expectEqual(ValueType.integer, s.columns[0].col_type);
                    try testing.expectEqual(ValueType.text, s.columns[1].col_type);
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

// ── CTE Planning Tests ───────────────────────

test "plan simple CTE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "WITH cte AS (SELECT 1) SELECT * FROM cte;",
        &arena,
        &schema,
    );

    // Plan should have one CTE
    try testing.expectEqual(@as(usize, 1), plan.ctes.len);
    try testing.expectEqualStrings("cte", plan.ctes[0].name);

    // Main query scans the CTE (no schema columns — resolved at execution)
    switch (plan.root.*) {
        .project => |p| {
            switch (p.input.*) {
                .scan => |s| {
                    try testing.expectEqualStrings("cte", s.table);
                    try testing.expectEqual(@as(usize, 0), s.columns.len);
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "plan multiple CTEs" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "WITH a AS (SELECT 1), b AS (SELECT 2) SELECT * FROM a;",
        &arena,
        &schema,
    );

    try testing.expectEqual(@as(usize, 2), plan.ctes.len);
    try testing.expectEqualStrings("a", plan.ctes[0].name);
    try testing.expectEqualStrings("b", plan.ctes[1].name);
}

test "plan CTE with column aliases" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "WITH cte(x, y) AS (SELECT 1, 2) SELECT * FROM cte;",
        &arena,
        &schema,
    );

    try testing.expectEqual(@as(usize, 1), plan.ctes.len);
    try testing.expectEqual(@as(usize, 2), plan.ctes[0].column_names.len);
    try testing.expectEqualStrings("x", plan.ctes[0].column_names[0]);
    try testing.expectEqualStrings("y", plan.ctes[0].column_names[1]);
}

test "plan CTE referencing real table" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "WITH active_users AS (SELECT id, name FROM users) SELECT * FROM active_users;",
        &arena,
        &schema,
    );

    try testing.expectEqual(@as(usize, 1), plan.ctes.len);
    try testing.expectEqualStrings("active_users", plan.ctes[0].name);

    // CTE inner plan should scan the real table
    switch (plan.ctes[0].plan.*) {
        .project => |p| {
            switch (p.input.*) {
                .scan => |s| try testing.expectEqualStrings("users", s.table),
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

// ── Set Operation Planning Tests ────────────────────

test "plan UNION" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT id FROM users UNION SELECT id FROM orders;",
        &arena,
        &schema,
    );

    // Root should be SetOp(union, Project(Scan(users)), Project(Scan(orders)))
    switch (plan.root.*) {
        .set_op => |s| {
            try testing.expectEqual(ast.SetOpType.@"union", s.op);
            switch (s.left.*) {
                .project => |p| {
                    switch (p.input.*) {
                        .scan => |sc| try testing.expectEqualStrings("users", sc.table),
                        else => return error.InvalidPlan,
                    }
                },
                else => return error.InvalidPlan,
            }
            switch (s.right.*) {
                .project => |p| {
                    switch (p.input.*) {
                        .scan => |sc| try testing.expectEqualStrings("orders", sc.table),
                        else => return error.InvalidPlan,
                    }
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "plan UNION ALL" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT id FROM users UNION ALL SELECT id FROM orders;",
        &arena,
        &schema,
    );

    switch (plan.root.*) {
        .set_op => |s| try testing.expectEqual(ast.SetOpType.union_all, s.op),
        else => return error.InvalidPlan,
    }
}

test "plan INTERSECT" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT id FROM users INTERSECT SELECT id FROM orders;",
        &arena,
        &schema,
    );

    switch (plan.root.*) {
        .set_op => |s| try testing.expectEqual(ast.SetOpType.intersect, s.op),
        else => return error.InvalidPlan,
    }
}

test "plan EXCEPT" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT id FROM users EXCEPT SELECT id FROM orders;",
        &arena,
        &schema,
    );

    switch (plan.root.*) {
        .set_op => |s| try testing.expectEqual(ast.SetOpType.except, s.op),
        else => return error.InvalidPlan,
    }
}

test "plan UNION with ORDER BY and LIMIT" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT id FROM users UNION SELECT id FROM orders ORDER BY id LIMIT 5;",
        &arena,
        &schema,
    );

    // Should be: Limit → Sort → SetOp(union, ...)
    switch (plan.root.*) {
        .limit => |l| {
            switch (l.input.*) {
                .sort => |s| {
                    switch (s.input.*) {
                        .set_op => |so| try testing.expectEqual(ast.SetOpType.@"union", so.op),
                        else => return error.InvalidPlan,
                    }
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "plan chained set operations" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT id FROM users UNION SELECT id FROM orders EXCEPT SELECT id FROM users;",
        &arena,
        &schema,
    );

    // Root: SetOp(union, left, SetOp(except, ...))
    switch (plan.root.*) {
        .set_op => |s| {
            try testing.expectEqual(ast.SetOpType.@"union", s.op);
            switch (s.right.*) {
                .set_op => |inner| {
                    try testing.expectEqual(ast.SetOpType.except, inner.op);
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "formatPlan set operation" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT id FROM users UNION ALL SELECT id FROM orders;",
        &arena,
        &schema,
    );

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try formatPlan(plan.root, &w, 0);
    const output = w.buffered();
    try testing.expect(std.mem.find(u8, output, "SetOp: Union All") != null);
    try testing.expect(std.mem.find(u8, output, "Scan: users") != null);
    try testing.expect(std.mem.find(u8, output, "Scan: orders") != null);
}

test "plan SELECT DISTINCT" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT DISTINCT name FROM users;",
        &arena,
        &schema,
    );

    // Should be: Distinct → Project → Scan
    switch (plan.root.*) {
        .distinct => |d| {
            try testing.expectEqual(@as(usize, 0), d.on_exprs.len);
            switch (d.input.*) {
                .project => |p| {
                    try testing.expectEqual(@as(usize, 1), p.columns.len);
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "plan SELECT DISTINCT with ORDER BY" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT DISTINCT name, age FROM users ORDER BY name;",
        &arena,
        &schema,
    );

    // Should be: Distinct → Project → Sort → Scan
    switch (plan.root.*) {
        .distinct => |d| {
            try testing.expectEqual(@as(usize, 0), d.on_exprs.len);
            switch (d.input.*) {
                .project => |p| {
                    switch (p.input.*) {
                        .sort => |s| {
                            try testing.expectEqual(@as(usize, 1), s.order_by.len);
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

test "plan SELECT DISTINCT ON" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT DISTINCT ON (name) name, age FROM users ORDER BY name, age;",
        &arena,
        &schema,
    );

    // The expressions of DISTINCT ON read the tables, so it comes before Project.
    const distinct = plan.root.project.input.distinct;
    try testing.expectEqual(@as(usize, 1), distinct.on_exprs.len);
    try testing.expect(distinct.input.* == .sort);
}

test "plan DISTINCT with LIMIT" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT DISTINCT name FROM users LIMIT 5;",
        &arena,
        &schema,
    );

    // Should be: Limit → Distinct → Project → Scan
    switch (plan.root.*) {
        .limit => |l| {
            switch (l.input.*) {
                .distinct => |d| {
                    try testing.expectEqual(@as(usize, 0), d.on_exprs.len);
                },
                else => return error.InvalidPlan,
            }
        },
        else => return error.InvalidPlan,
    }
}

test "formatPlan distinct" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT DISTINCT name FROM users;",
        &arena,
        &schema,
    );

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try formatPlan(plan.root, &w, 0);
    const output = w.buffered();
    try testing.expect(std.mem.find(u8, output, "Distinct\n") != null);
}

test "formatPlan distinct on" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT DISTINCT ON (name) name, age FROM users ORDER BY name;",
        &arena,
        &schema,
    );

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try formatPlan(plan.root, &w, 0);
    const output = w.buffered();
    try testing.expect(std.mem.find(u8, output, "Distinct On (1 exprs)") != null);
}

test "plan recursive CTE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 5) " ++
            "SELECT * FROM cnt;",
        &arena,
        &schema,
    );

    // Should have one CTE marked as recursive
    try testing.expectEqual(@as(usize, 1), plan.ctes.len);
    try testing.expectEqualStrings("cnt", plan.ctes[0].name);
    try testing.expect(plan.ctes[0].recursive);
    try testing.expectEqual(@as(usize, 1), plan.ctes[0].column_names.len);
    try testing.expectEqualStrings("x", plan.ctes[0].column_names[0]);

    // Plan root should be a set_op (UNION ALL) with anchor and recursive parts
    switch (plan.ctes[0].plan.*) {
        .set_op => |s| {
            try testing.expectEqual(ast.SetOpType.union_all, s.op);
        },
        else => return error.InvalidPlan,
    }
}

test "plan non-recursive CTE with WITH RECURSIVE keyword" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    // WITH RECURSIVE without UNION ALL — CTE is not actually recursive
    const plan = try parseAndPlan(
        testing.allocator,
        "WITH RECURSIVE cte AS (SELECT 1) SELECT * FROM cte;",
        &arena,
        &schema,
    );

    try testing.expectEqual(@as(usize, 1), plan.ctes.len);
    try testing.expect(!plan.ctes[0].recursive); // No set_operation → not recursive
}

// ── Stored Function Planning Tests ───────────────────

test "plan CREATE FUNCTION scalar" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE FUNCTION add(x INTEGER, y INTEGER) RETURNS INTEGER LANGUAGE sfl AS 'RETURN x " ++
            "+ y;';",
        &arena,
        &schema,
    );

    // CREATE FUNCTION is a DDL statement handled in engine, returns transaction plan
    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE FUNCTION with OR REPLACE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE OR REPLACE FUNCTION add(x INTEGER) RETURNS INTEGER LANGUAGE sfl AS 'RETURN x;';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE FUNCTION table return" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE FUNCTION get_users() RETURNS TABLE (id INTEGER, name TEXT) LANGUAGE sfl AS " ++
            "'SELECT 1, ''test'';';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE FUNCTION setof return" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE FUNCTION generate_series(start INTEGER, stop INTEGER) RETURNS SETOF INTEGER " ++
            "LANGUAGE sfl AS 'RETURN start;';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE FUNCTION with volatility IMMUTABLE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE FUNCTION pi() RETURNS REAL LANGUAGE sfl IMMUTABLE AS 'RETURN 3.14159;';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE FUNCTION with volatility STABLE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE FUNCTION current_user() RETURNS TEXT LANGUAGE sfl STABLE AS 'RETURN ''admin'';';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE FUNCTION with volatility VOLATILE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE FUNCTION random() RETURNS REAL LANGUAGE sfl VOLATILE AS 'RETURN 0.5;';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan DROP FUNCTION simple" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(testing.allocator, "DROP FUNCTION add;", &arena, &schema);

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan DROP FUNCTION with parameter types" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "DROP FUNCTION add(INTEGER, INTEGER);",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan DROP FUNCTION IF EXISTS" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "DROP FUNCTION IF EXISTS nonexistent;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

// ── Milestone 14F: Trigger Planner Tests ─────────────────

test "plan CREATE TRIGGER BEFORE INSERT" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE TRIGGER audit_insert BEFORE INSERT ON users FOR EACH ROW AS 'INSERT INTO " ++
            "audit VALUES (NEW.id)';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE TRIGGER AFTER UPDATE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE TRIGGER update_timestamp AFTER UPDATE ON products FOR EACH ROW AS 'UPDATE " ++
            "products SET modified_at = NOW() WHERE id = NEW.id';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE TRIGGER BEFORE DELETE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE TRIGGER archive_user BEFORE DELETE ON users FOR EACH ROW AS 'INSERT INTO " ++
            "archived_users SELECT * FROM users WHERE id = OLD.id';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE TRIGGER with UPDATE OF columns" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE TRIGGER price_change AFTER UPDATE OF price, discount ON products FOR EACH " ++
            "ROW AS 'INSERT INTO price_history VALUES (OLD.price, NEW.price)';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE TRIGGER with WHEN clause" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE TRIGGER high_salary_alert AFTER INSERT ON employees FOR EACH ROW WHEN " ++
            "(NEW.salary > 100000) AS 'INSERT INTO alerts VALUES (NEW.id)';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE TRIGGER statement-level" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE TRIGGER check_batch AFTER INSERT ON orders FOR EACH STATEMENT AS 'SELECT " ++
            "validate_batch()';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE TRIGGER INSTEAD OF (for views)" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE TRIGGER view_insert INSTEAD OF INSERT ON user_view FOR EACH ROW AS 'INSERT " ++
            "INTO users VALUES (NEW.id, NEW.name)';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE TRIGGER TRUNCATE event" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE TRIGGER log_truncate AFTER TRUNCATE ON sensitive_data FOR EACH STATEMENT AS " ++
            "'INSERT INTO security_log VALUES (NOW())';",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan DROP TRIGGER simple" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "DROP TRIGGER audit_insert ON users;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan DROP TRIGGER IF EXISTS" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "DROP TRIGGER IF EXISTS nonexistent ON users;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan ALTER TRIGGER ENABLE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "ALTER TRIGGER audit_insert ON users ENABLE;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan ALTER TRIGGER DISABLE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "ALTER TRIGGER update_timestamp ON products DISABLE;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan GRANT SELECT" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "GRANT SELECT ON TABLE users TO alice;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan GRANT multiple privileges" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "GRANT SELECT, INSERT, UPDATE ON TABLE products TO bob;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan GRANT ALL PRIVILEGES" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "GRANT ALL PRIVILEGES ON TABLE admin_data TO superuser;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan GRANT with WITH GRANT OPTION" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "GRANT DELETE ON TABLE logs TO manager WITH GRANT OPTION;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan REVOKE SELECT" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "REVOKE SELECT ON TABLE users FROM alice;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan REVOKE multiple privileges" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "REVOKE INSERT, UPDATE, DELETE ON TABLE restricted FROM user1;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan REVOKE ALL PRIVILEGES" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "REVOKE ALL PRIVILEGES ON TABLE sensitive FROM guest;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE POLICY basic SELECT" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE POLICY view_policy ON users FOR SELECT USING (id = current_user_id());",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE POLICY PERMISSIVE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE POLICY allow_read ON data AS PERMISSIVE FOR SELECT USING (public = true);",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE POLICY RESTRICTIVE" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE POLICY block_sensitive ON logs AS RESTRICTIVE FOR ALL USING (level != 'DEBUG');",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE POLICY INSERT with WITH CHECK" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE POLICY insert_check ON posts FOR INSERT WITH CHECK (author_id = " ++
            "current_user_id());",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE POLICY UPDATE with both clauses" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE POLICY update_own ON comments FOR UPDATE USING (user_id = current_user()) " ++
            "WITH CHECK (user_id = current_user());",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan CREATE POLICY ALL command" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "CREATE POLICY all_access ON public_table FOR ALL USING (true);",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan DROP POLICY simple" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "DROP POLICY old_policy ON users;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan DROP POLICY IF EXISTS" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "DROP POLICY IF EXISTS maybe_policy ON accounts;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan ALTER TABLE ENABLE RLS" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "ALTER TABLE sensitive_data ENABLE ROW LEVEL SECURITY;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan ALTER TABLE DISABLE RLS" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "ALTER TABLE public_data DISABLE ROW LEVEL SECURITY;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan ALTER TABLE FORCE RLS" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "ALTER TABLE admin_logs FORCE ROW LEVEL SECURITY;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

test "plan ALTER TABLE NO FORCE RLS" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "ALTER TABLE normal_table NO FORCE ROW LEVEL SECURITY;",
        &arena,
        &schema,
    );

    try testing.expectEqual(PlanType.transaction, plan.plan_type);
}

// ── OutputSchema Derivation Tests ────────────────────

test "deriveOutputSchema - SELECT with simple columns" {
    const allocator = testing.allocator;

    // Parse and plan "SELECT id, name FROM users"
    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();
    var schema = testSchema(allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(allocator, "SELECT id, name FROM users", &arena, &schema);

    // Derive output schema from the plan
    const output_schema = try deriveOutputSchema(&plan, schema.provider(), allocator);
    defer allocator.free(output_schema.fields);

    // SELECT should return rows
    try testing.expect(output_schema.returns_rows);

    // Should have 2 fields: id and name
    try testing.expectEqual(@as(usize, 2), output_schema.fields.len);

    // First field: "id" with integer type OID (23)
    try testing.expectEqualStrings("id", output_schema.fields[0].name);
    try testing.expectEqual(@as(i32, 23), output_schema.fields[0].type_oid);

    // Second field: "name" with text type OID (25)
    try testing.expectEqualStrings("name", output_schema.fields[1].name);
    try testing.expectEqual(@as(i32, 25), output_schema.fields[1].type_oid);
}

test "deriveOutputSchema - SELECT with COUNT aggregate" {
    const allocator = testing.allocator;

    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();
    var schema = testSchema(allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(allocator, "SELECT COUNT(*) FROM users", &arena, &schema);

    const output_schema = try deriveOutputSchema(&plan, schema.provider(), allocator);
    defer allocator.free(output_schema.fields);

    // Aggregate returns rows
    try testing.expect(output_schema.returns_rows);

    // Should have 1 field for COUNT
    try testing.expectEqual(@as(usize, 1), output_schema.fields.len);

    // COUNT(*) returns bigint (OID 20)
    try testing.expectEqual(@as(i32, 20), output_schema.fields[0].type_oid);
}

test "deriveOutputSchema - INSERT without RETURNING" {
    const allocator = testing.allocator;

    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();
    var schema = testSchema(allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        allocator,
        "INSERT INTO users VALUES (1, 'test')",
        &arena,
        &schema,
    );

    const output_schema = try deriveOutputSchema(&plan, schema.provider(), allocator);
    defer allocator.free(output_schema.fields);

    // INSERT without RETURNING does not return rows
    try testing.expect(!output_schema.returns_rows);

    // No output columns
    try testing.expectEqual(@as(usize, 0), output_schema.fields.len);
}

test "deriveOutputSchema - INSERT with RETURNING" {
    const allocator = testing.allocator;

    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();
    var schema = testSchema(allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        allocator,
        "INSERT INTO users VALUES (1, 'test') RETURNING id",
        &arena,
        &schema,
    );

    const output_schema = try deriveOutputSchema(&plan, schema.provider(), allocator);
    defer allocator.free(output_schema.fields);

    // INSERT with RETURNING returns rows
    try testing.expect(output_schema.returns_rows);

    // Should have 1 field for RETURNING id
    try testing.expectEqual(@as(usize, 1), output_schema.fields.len);
    try testing.expectEqualStrings("id", output_schema.fields[0].name);
    try testing.expectEqual(@as(i32, 23), output_schema.fields[0].type_oid); // INTEGER
}

test "deriveOutputSchema - UPDATE without RETURNING" {
    const allocator = testing.allocator;

    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();
    var schema = testSchema(allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        allocator,
        "UPDATE users SET name = 'updated' WHERE id = 1",
        &arena,
        &schema,
    );

    const output_schema = try deriveOutputSchema(&plan, schema.provider(), allocator);
    defer allocator.free(output_schema.fields);

    // UPDATE without RETURNING does not return rows
    try testing.expect(!output_schema.returns_rows);
}

test "deriveOutputSchema - DELETE without RETURNING" {
    const allocator = testing.allocator;

    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();
    var schema = testSchema(allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(allocator, "DELETE FROM users WHERE id = 1", &arena, &schema);

    const output_schema = try deriveOutputSchema(&plan, schema.provider(), allocator);
    defer allocator.free(output_schema.fields);

    // DELETE without RETURNING does not return rows
    try testing.expect(!output_schema.returns_rows);
}

test "deriveOutputSchema - CREATE TABLE (DDL)" {
    const allocator = testing.allocator;

    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();
    var schema = testSchema(allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        allocator,
        "CREATE TABLE new_table (id INTEGER, name TEXT)",
        &arena,
        &schema,
    );

    const output_schema = try deriveOutputSchema(&plan, schema.provider(), allocator);
    defer allocator.free(output_schema.fields);

    // DDL does not return rows
    try testing.expect(!output_schema.returns_rows);
}

test "deriveOutputSchema - SELECT with function call in projection" {
    const allocator = testing.allocator;

    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();
    var schema = testSchema(allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(allocator, "SELECT UPPER(name) FROM users", &arena, &schema);

    const output_schema = try deriveOutputSchema(&plan, schema.provider(), allocator);
    defer allocator.free(output_schema.fields);

    // SELECT returns rows
    try testing.expect(output_schema.returns_rows);

    // Should have 1 field
    try testing.expectEqual(@as(usize, 1), output_schema.fields.len);

    // UPPER() returns text (OID 25)
    try testing.expectEqual(@as(i32, 25), output_schema.fields[0].type_oid);
}

test "deriveOutputSchema - SELECT with column alias" {
    const allocator = testing.allocator;

    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();
    var schema = testSchema(allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        allocator,
        "SELECT id AS user_id, name AS full_name FROM users",
        &arena,
        &schema,
    );

    const output_schema = try deriveOutputSchema(&plan, schema.provider(), allocator);
    defer allocator.free(output_schema.fields);

    // SELECT returns rows
    try testing.expect(output_schema.returns_rows);

    // Should have 2 fields with aliases
    try testing.expectEqual(@as(usize, 2), output_schema.fields.len);
    try testing.expectEqualStrings("user_id", output_schema.fields[0].name);
    try testing.expectEqualStrings("full_name", output_schema.fields[1].name);
}

test "deriveOutputSchema - SELECT with SUM aggregate" {
    const allocator = testing.allocator;

    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();
    var schema = testSchema(allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(allocator, "SELECT SUM(id) FROM users", &arena, &schema);

    const output_schema = try deriveOutputSchema(&plan, schema.provider(), allocator);
    defer allocator.free(output_schema.fields);

    // Aggregate returns rows
    try testing.expect(output_schema.returns_rows);

    // Should have 1 field for SUM (numeric type OID 1700)
    try testing.expectEqual(@as(usize, 1), output_schema.fields.len);
    try testing.expectEqual(@as(i32, 1700), output_schema.fields[0].type_oid);
}

test "deriveOutputSchema - SELECT with MIN/MAX aggregates" {
    const allocator = testing.allocator;

    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();
    var schema = testSchema(allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(allocator, "SELECT MIN(id), MAX(id) FROM users", &arena, &schema);

    const output_schema = try deriveOutputSchema(&plan, schema.provider(), allocator);
    defer allocator.free(output_schema.fields);

    // Aggregates return rows
    try testing.expect(output_schema.returns_rows);

    // Should have 2 fields
    try testing.expectEqual(@as(usize, 2), output_schema.fields.len);

    // MIN/MAX preserve argument type (integer OID 23)
    try testing.expectEqual(@as(i32, 23), output_schema.fields[0].type_oid);
    try testing.expectEqual(@as(i32, 23), output_schema.fields[1].type_oid);
}

test "deriveOutputSchema - SELECT * from table" {
    const allocator = testing.allocator;

    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();
    var schema = testSchema(allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(allocator, "SELECT * FROM users", &arena, &schema);

    const output_schema = try deriveOutputSchema(&plan, schema.provider(), allocator);
    defer allocator.free(output_schema.fields);

    // SELECT * returns rows
    try testing.expect(output_schema.returns_rows);

    // Should expand to all columns in users table (id, name, email, age)
    try testing.expectEqual(@as(usize, 4), output_schema.fields.len);
    try testing.expectEqualStrings("id", output_schema.fields[0].name);
    try testing.expectEqualStrings("name", output_schema.fields[1].name);
    try testing.expectEqualStrings("email", output_schema.fields[2].name);
    try testing.expectEqualStrings("age", output_schema.fields[3].name);
}

// ── MATCH_RECOGNIZE Phase 3 Tests (planTableRef + formatPlan) ──────────

test "planTableRef: MATCH_RECOGNIZE produces PlanNode.match_recognize wrapping planned source" {
    const allocator = testing.allocator;
    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();
    var schema = testSchema(allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        allocator,
        "SELECT * FROM orders MATCH_RECOGNIZE (ORDER BY id PATTERN (A+) DEFINE A AS A.amount " ++
            "> 0) AS mr;",
        &arena,
        &schema,
    );

    // planSelect always wraps the FROM body in a Project node (step 3.6 of
    // planSelect), so the match_recognize node sits one level below root.
    try testing.expect(plan.root.* == .project);
    try testing.expect(plan.root.project.input.* == .match_recognize);

    // The input should be a scan of the "orders" table
    const mr = plan.root.project.input.match_recognize;
    try testing.expect(mr.input.* == .scan);
    try testing.expectEqualStrings("orders", mr.input.scan.table);
}

test "planTableRef: MATCH_RECOGNIZE preserves alias in plan node" {
    const allocator = testing.allocator;
    var arena = ast.AstArena.init(allocator);
    defer arena.deinit();
    var schema = testSchema(allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        allocator,
        "SELECT * FROM orders MATCH_RECOGNIZE (ORDER BY id PATTERN (A+) DEFINE A AS A.amount " ++
            "> 0) AS my_mr;",
        &arena,
        &schema,
    );

    try testing.expect(plan.root.* == .project);
    try testing.expect(plan.root.project.input.* == .match_recognize);
    const mr = plan.root.project.input.match_recognize;
    try testing.expect(mr.alias != null);
    try testing.expectEqualStrings("my_mr", mr.alias.?);
}

test "formatPlan: MATCH_RECOGNIZE node outputs MatchRecognize text" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT * FROM orders MATCH_RECOGNIZE (ORDER BY id PATTERN (A+) DEFINE A AS A.amount " ++
            "> 0) AS mr;",
        &arena,
        &schema,
    );

    // Collect formatPlan output in a fixed buffer
    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);

    try formatPlan(plan.root, &w, 0);
    const output = w.buffered();

    // Verify output contains "MatchRecognize"
    try testing.expect(std.mem.find(u8, output, "MatchRecognize") != null);
    // Verify nested Scan line appears
    try testing.expect(std.mem.find(u8, output, "Scan: orders") != null);
}

test "formatPlan: MATCH_RECOGNIZE indents nested scan correctly" {
    var arena = ast.AstArena.init(testing.allocator);
    defer arena.deinit();
    var schema = testSchema(testing.allocator);
    defer schema.deinit();

    const plan = try parseAndPlan(
        testing.allocator,
        "SELECT * FROM orders MATCH_RECOGNIZE (ORDER BY id PATTERN (A+) DEFINE A AS A.amount > 0);",
        &arena,
        &schema,
    );

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);

    try formatPlan(plan.root, &w, 1);
    const output = w.buffered();

    // Output should start with 2 spaces (depth=1, 2 spaces per level)
    try testing.expect(output.len >= 2);
    try testing.expect(output[0] == ' ');
    try testing.expect(output[1] == ' ');
}

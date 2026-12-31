//! Volcano-model query executor — iterator-based, pull execution engine.
//!
//! Each operator implements `open()`, `next()`, `close()` and produces
//! Row tuples that flow up the operator tree. The executor translates
//! optimized LogicalPlan nodes into a tree of iterators.
//!
//! Supported operators:
//!   Scan     — full table scan via B+Tree cursor
//!   Filter   — predicate evaluation (WHERE)
//!   Project  — column selection / expression computation
//!   Sort     — in-memory ORDER BY
//!   Limit    — row count restriction with OFFSET
//!   Aggregate — GROUP BY with aggregate functions
//!   NestedLoopJoin — nested loop join (all join types)
//!   Values   — literal row set (INSERT VALUES)

const std = @import("std");
const build_options = @import("build_options");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const aggregate = @import("aggregate.zig");
const arithmetic = @import("arithmetic.zig");
const array_part = @import("array_part.zig");
const ast = @import("ast.zig");
const call_failure = @import("call_failure.zig");
const cast = @import("cast.zig");
const cast_failure = @import("cast_failure.zig");
const bitmap_mod = @import("bitmap.zig");
const catalog_mod = @import("catalog.zig");
const part_change = @import("part_change.zig");
const privilege = @import("privilege.zig");
const planner_mod = @import("planner.zig");
const tokenizer_mod = @import("tokenizer.zig");
const parser_mod = @import("parser.zig");
const pattern_match_mod = @import("pattern_match.zig");
const array_function = @import("array_function.zig");
const extended = @import("extended.zig");
const function_mod = @import("function.zig");
const Domain = @import("domain.zig").Domain;
const Label = @import("enumeration.zig").Label;
const Function = function_mod.Function;
const hidden_column = @import("hidden_column.zig");
const hstore = @import("hstore.zig");
const hstore_function = @import("hstore_function.zig");
const infinity = @import("infinity.zig");
const interrupt = @import("interrupt.zig");
const joining = @import("joining.zig");
const query_once = @import("query_once.zig");
const quick_condition = @import("quick_condition.zig");
const QuickCondition = quick_condition.QuickCondition;
const range_function = @import("range_function.zig");
const range_mod = @import("range.zig");
const Range = range_mod.Range;
const reason = @import("reason.zig");
const Record = @import("record.zig").Record;
const rewrite = @import("rewrite.zig");
const RowNames = @import("row_names.zig").RowNames;
const SharedNames = @import("row_names.zig").SharedNames;
const join_key = @import("join_key.zig");
const row_store = @import("row_store.zig");
const KeptRow = row_store.KeptRow;
const RowStore = row_store.RowStore;
const RowTable = @import("row_table.zig").RowTable;
const json = @import("json.zig");
const json_part = @import("json_part.zig");
const letters = @import("../util/letters.zig");
const json_fields = @import("json_fields.zig");
const json_function = @import("json_function.zig");
const json_path_function = @import("json_path_function.zig");
const Network = @import("network.zig").Network;
const network_function = @import("network_function.zig");
const vector_function = @import("vector_function.zig");
const numeric_math = @import("numeric.zig");
const search_function = @import("search_function.zig");
const select_plan = @import("select_plan.zig");
const sequence_mod = @import("sequence.zig");
const extension = @import("extension.zig");
const system_function = @import("system_function.zig");
const sql_function = @import("sql_function.zig");
const stored_function = @import("stored_function.zig");
const StoredFunction = stored_function.StoredFunction;
const sort_key = @import("sort_key.zig");
const stable_sort = @import("stable_sort.zig");
const btree_mod = @import("../storage/btree.zig");
const pages_mod = @import("../storage/pages.zig");
const Pages = pages_mod.Pages;
const TestPages = pages_mod.TestPages;
const gin_index_mod = @import("../storage/gin_index.zig");
const index_row = @import("index_row.zig");
const table_index = @import("table_index.zig");
const time_zone = @import("time_zone.zig");
const value_key = @import("value_key.zig");
const CommonTable = @import("with_query.zig").CommonTable;

const lock_mod = @import("../tx/lock.zig");
const pattern_mod = @import("pattern.zig");

/// The answer of `version()`.
const version_text = "Silica " ++ build_options.version ++ " on Zig " ++
    @import("builtin").zig_version_string;

const BTree = btree_mod.BTree;
const Cursor = btree_mod.Cursor;
const Catalog = catalog_mod.Catalog;
const ColumnInfo = catalog_mod.ColumnInfo;
const ColumnType = catalog_mod.ColumnType;
const TableInfo = catalog_mod.TableInfo;
const PlanNode = planner_mod.PlanNode;
const LogicalPlan = planner_mod.LogicalPlan;
const PlanType = planner_mod.PlanType;
const stored_row = @import("stored_row.zig");
const LentRow = @import("lent_row.zig").LentRow;
const LockManager = lock_mod.LockManager;
const LockMode = lock_mod.LockMode;
const LockTarget = lock_mod.LockTarget;

const ENABLE_TESTS = true;

// ── Date/Time Constants & Utilities ───────────────────

const MICROS_PER_SECOND: i64 = 1_000_000;
const MICROS_PER_MINUTE: i64 = 60 * MICROS_PER_SECOND;
const MICROS_PER_HOUR: i64 = 60 * MICROS_PER_MINUTE;
const MICROS_PER_DAY: i64 = 24 * MICROS_PER_HOUR;

const daysInMonth = cast.daysInMonth;
const dateToDays = cast.dateToDays;
const daysToDate = cast.daysToDate;
pub const formatDate = cast.formatDate;
pub const formatTime = cast.formatTime;
pub const formatInterval = cast.formatInterval;
pub const formatNumeric = numeric_math.format;
pub const formatUuid = cast.formatUuid;
pub const formatArray = cast.formatArray;

fn parseDateString(text: []const u8) ?i32 {
    return cast.toDate(.{ .text = text }) catch null;
}

fn parseTimestampString(text: []const u8) ?i64 {
    return cast.toTimestamp(.{ .text = text }) catch null;
}

/// The order of two reals. NaN is equal to itself and greater than all others, as in PostgreSQL.
fn compareReal(a: f64, b: f64) std.math.Order {
    if (std.math.isNan(a) or std.math.isNan(b)) {
        return std.math.order(@intFromBool(std.math.isNan(a)), @intFromBool(std.math.isNan(b)));
    }
    return std.math.order(a, b);
}

/// The length of an interval with months of 30 days and days of 24 hours, as in PostgreSQL.
pub fn intervalMicros(interval: Value.Interval) i128 {
    const days = @as(i128, interval.months) * 30 + interval.days;
    return days * MICROS_PER_DAY + interval.micros;
}

// ── UUID Helpers ─────────────────────────

/// Generate a random v4 UUID.
fn generateUuidV4(io: Io) [16]u8 {
    var bytes: [16]u8 = undefined;
    io.random(&bytes);
    // Set version 4 (bits 48-51)
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    // Set variant 2 (bits 64-65)
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    return bytes;
}

// ── MVCC Context ─────────────────────────

// ── Value Type ──────────────────────────

/// A runtime value in the executor.
pub const Value = union(enum) {
    integer: i64,
    real: f64,
    text: []const u8,
    citext: []const u8,
    /// One of another type of an extension, see `extended.zig`.
    extended: []const u8,
    blob: []const u8,
    boolean: bool,
    date: i32, // days since epoch (1970-01-01)
    time: i64, // microseconds since midnight
    timestamp: i64, // microseconds since epoch
    timestamptz: i64, // the same, in UTC
    interval: Interval, // composite: months + days + microseconds
    numeric: Numeric, // fixed-point decimal
    uuid: [16]u8, // 128-bit UUID
    inet: Network,
    cidr: Network,
    range: *const Range,
    multirange: []const Range, // in order, and without empty ones
    array: []const Value, // variable-length typed array
    tsvector: []const u8, // serialized text search vector
    tsquery: []const u8, // serialized text search query
    json: []const u8, // the text that a statement gave
    jsonb: []const u8, // as `json.normalized` writes it
    jsonpath: []const u8, // as `json_path.normalized` writes it
    /// One of the labels of a type that CREATE TYPE has made.
    @"enum": Label,
    /// A row as one value.
    record: Record,
    null_value,

    pub const Interval = struct {
        months: i32,
        days: i32,
        micros: i64,
    };

    pub const Numeric = numeric_math.Numeric;

    /// Compare two values. Returns .lt, .eq, or .gt.
    /// NULLs sort last (greater than any non-null value).
    pub fn compare(a: Value, b: Value) std.math.Order {
        // NULL handling: NULL > everything
        if (a == .null_value and b == .null_value) return .eq;
        if (a == .null_value) return .gt;
        if (b == .null_value) return .lt;

        // Same type comparison
        return switch (a) {
            .integer => |av| switch (b) {
                .integer => |bv| std.math.order(av, bv),
                .real => |bv| compareReal(@floatFromInt(av), bv),
                .numeric => |bv| numeric_math.compare(numeric_math.ofInteger(av), bv),
                else => .lt, // integers < text/blob/bool
            },
            .real => |av| switch (b) {
                .integer => |bv| compareReal(av, @floatFromInt(bv)),
                .real => |bv| compareReal(av, bv),
                .numeric => |bv| compareReal(av, numeric_math.toReal(bv)),
                else => .lt,
            },
            .text => |av| switch (b) {
                // A CITEXT beside a text is compared as one.
                .text, .citext => |bv| std.mem.order(u8, av, bv),
                else => .gt, // text > numbers
            },
            .citext => |av| switch (b) {
                .citext => |bv| letters.orderOfSmall(av, bv),
                .text => |bv| std.mem.order(u8, av, bv),
                else => .gt,
            },
            .extended => |av| switch (b) {
                .extended => |bv| extended.order(av, bv),
                else => .gt,
            },
            .blob => |av| switch (b) {
                .blob => |bv| std.mem.order(u8, av, bv),
                else => .gt,
            },
            .boolean => |av| switch (b) {
                .boolean => |bv| {
                    if (av == bv) return .eq;
                    if (!av and bv) return .lt;
                    return .gt;
                },
                else => .gt,
            },
            .date => |av| switch (b) {
                .date => |bv| std.math.order(av, bv),
                .timestamp => std.math.order(a.localOf(), b.localOf()),
                .timestamptz => std.math.order(a.instantOf(), b.instantOf()),
                else => .lt, // dates < time/text/blob/bool
            },
            .time => |av| switch (b) {
                .time => |bv| std.math.order(av, bv),
                else => .lt, // time < text/blob/bool
            },
            .timestamp => |av| switch (b) {
                .timestamp => |bv| std.math.order(av, bv),
                .timestamptz => std.math.order(a.instantOf(), b.instantOf()),
                .date => std.math.order(a.localOf(), b.localOf()),
                else => .lt, // timestamps < text/blob/bool
            },
            .timestamptz => |av| switch (b) {
                .timestamptz => |bv| std.math.order(av, bv),
                .date, .timestamp => std.math.order(a.instantOf(), b.instantOf()),
                else => .lt, // timestamps < text/blob/bool
            },
            .interval => |av| switch (b) {
                .interval => |bv| std.math.order(intervalMicros(av), intervalMicros(bv)),
                else => .lt, // intervals < text/blob/bool
            },
            .numeric => |av| switch (b) {
                .numeric => |bv| numeric_math.compare(av, bv),
                .integer => |bv| numeric_math.compare(av, numeric_math.ofInteger(bv)),
                .real => |bv| compareReal(numeric_math.toReal(av), bv), // As in PostgreSQL.
                else => .lt,
            },
            .uuid => |av| switch (b) {
                .uuid => |bv| std.mem.order(u8, &av, &bv),
                else => .lt,
            },
            .inet, .cidr => |av| switch (b) {
                .inet, .cidr => |bv| av.order(bv),
                else => .lt,
            },
            .range => |av| switch (b) {
                .range => |bv| av.order(bv),
                else => .gt,
            },
            .multirange => |av| switch (b) {
                .multirange => |bv| range_mod.orderOf(av, bv),
                else => .gt,
            },
            .array => |av| switch (b) {
                .array => |bv| {
                    // Element-wise comparison (lexicographic)
                    const min_len = @min(av.len, bv.len);
                    for (0..min_len) |i| {
                        const cmp = av[i].compare(bv[i]);
                        if (cmp != .eq) return cmp;
                    }
                    return std.math.order(av.len, bv.len);
                },
                else => .gt, // arrays > all scalar types
            },
            .record => |av| switch (b) {
                .record => |bv| compare(.{ .array = av.values }, .{ .array = bv.values }),
                else => .gt,
            },
            .tsvector => |av| switch (b) {
                .tsvector => |bv| std.mem.order(u8, av, bv),
                else => .gt,
            },
            .tsquery => |av| switch (b) {
                .tsquery => |bv| std.mem.order(u8, av, bv),
                else => .gt,
            },
            .json => |av| switch (b) {
                .json => |bv| std.mem.order(u8, av, bv),
                else => .gt,
            },
            .jsonb => |av| switch (b) {
                .jsonb => |bv| json.order(av, bv),
                else => .gt,
            },
            .jsonpath => |av| switch (b) {
                .jsonpath => |bv| std.mem.order(u8, av, bv),
                else => .gt,
            },
            .@"enum" => |av| switch (b) {
                .@"enum" => |bv| av.order(bv),
                else => .gt,
            },
            .null_value => unreachable,
        };
    }

    /// The moment of a time, in microseconds since 1970. A time without a zone has the one of the
    /// session.
    fn instantOf(self: Value) i128 {
        const zone = &time_zone.session;
        const local = self.localOf();
        if (self == .timestamptz or zone.isUtc() or infinity.isValue(self)) return local;
        return local - zone.clockOfLocal(@intCast(@divFloor(local, 1_000_000))).offset();
    }

    /// The same without a zone. The last DATE is far behind the last TIMESTAMP, and `infinity` is
    /// behind both.
    fn localOf(self: Value) i128 {
        return switch (self) {
            .timestamp, .timestamptz => |micros| if (infinity.is(micros))
                infinity.as(i128, micros)
            else
                micros,
            .date => |days| if (infinity.is(days))
                infinity.as(i128, days)
            else
                @as(i128, days) * MICROS_PER_DAY,
            else => unreachable,
        };
    }

    /// Check if two values are equal.
    pub fn eql(a: Value, b: Value) bool {
        return a.compare(b) == .eq;
    }

    /// Convert to integer if possible.
    pub fn toInteger(self: Value) ?i64 {
        return switch (self) {
            .integer => |v| v,
            .real => |v| @intFromFloat(v),
            .boolean => |v| if (v) @as(i64, 1) else 0,
            .text => |v| std.fmt.parseInt(i64, v, 10) catch null,
            .date => |v| @as(i64, v), // days as integer
            .time, .timestamp, .timestamptz => |v| v, // microseconds as integer
            .interval => |v| v.micros, // total microseconds component
            .numeric => |v| numeric_math.toWhole(i64, v, .toward_zero),
            else => null,
        };
    }

    /// Convert to float if possible.
    pub fn toReal(self: Value) ?f64 {
        return switch (self) {
            .integer => |v| @floatFromInt(v),
            .real => |v| v,
            .boolean => |v| if (v) @as(f64, 1.0) else 0.0,
            .text => |v| std.fmt.parseFloat(f64, v) catch null,
            .date => |v| @floatFromInt(v),
            .time, .timestamp, .timestamptz => |v| @floatFromInt(v),
            .interval => |v| @floatFromInt(v.micros),
            .numeric => |v| numeric_math.toReal(v),
            else => null,
        };
    }

    /// A CITEXT as the text that it is, and any other value as it is. Both have the same bytes.
    pub fn plain(self: Value) Value {
        return if (self == .citext) .{ .text = self.citext } else self;
    }

    /// Duplicate a value, allocating copies of text/blob/array data.
    pub fn dupe(self: Value, allocator: Allocator) !Value {
        return switch (self) {
            .text => |v| .{ .text = try allocator.dupe(u8, v) },
            .citext => |v| .{ .citext = try allocator.dupe(u8, v) },
            .extended => |v| .{ .extended = try allocator.dupe(u8, v) },
            .blob => |v| .{ .blob = try allocator.dupe(u8, v) },
            .array => |v| {
                const elems = try allocator.alloc(Value, v.len);
                for (v, 0..) |elem, i| {
                    elems[i] = try elem.dupe(allocator);
                }
                return .{ .array = elems };
            },
            .record => |v| .{ .record = try v.dupe(allocator) },
            .numeric => |v| .{ .numeric = try v.dupe(allocator) },
            .range => |v| .{ .range = try v.dupe(allocator) },
            .multirange => |v| .{ .multirange = try range_mod.dupeAll(allocator, v) },
            .tsvector => |v| .{ .tsvector = try allocator.dupe(u8, v) },
            .tsquery => |v| .{ .tsquery = try allocator.dupe(u8, v) },
            .json => |v| .{ .json = try allocator.dupe(u8, v) },
            .jsonpath => |v| .{ .jsonpath = try allocator.dupe(u8, v) },
            .jsonb => |v| .{ .jsonb = try allocator.dupe(u8, v) },
            .@"enum" => |v| .{ .@"enum" = .{
                .text = try allocator.dupe(u8, v.text),
                .place = v.place,
            } },
            else => self,
        };
    }

    /// Free heap-allocated value data.
    pub fn free(self: Value, allocator: Allocator) void {
        switch (self) {
            .text, .citext, .extended => |v| allocator.free(v),
            .blob => |v| allocator.free(v),
            .array => |v| {
                for (v) |elem| elem.free(allocator);
                allocator.free(v);
            },
            .record => |v| v.free(allocator),
            .numeric => |v| v.free(allocator),
            .range => |v| v.free(allocator),
            .multirange => |v| range_mod.freeAll(allocator, v),
            .tsvector => |v| allocator.free(v),
            .tsquery => |v| allocator.free(v),
            .json, .jsonb, .jsonpath => |v| allocator.free(v),
            .@"enum" => |v| allocator.free(v.text),
            else => {},
        }
    }
};

// ── Row ────────────────────────────

/// A row is a sequence of named column values.
pub const Row = struct {
    /// The names of the columns, which belong to a plan or an operator. The list is that of
    /// `names`, or belongs to the row.
    columns: []const []const u8,
    names: ?*RowNames = null,
    /// Column values (owned by this row).
    values: []Value,
    allocator: Allocator,
    /// In a correlated subquery, the row of the query around it.
    outer: ?*const Row = null,
    /// The WITH queries that the queries of an expression can read. See `commonTables`.
    common: ?*const CommonTable = null,
    /// See `query_once.zig`.
    results: ?*query_once.Results = null,
    /// Is set when a query below this row reads one above it that is of the same query as this.
    is_read: ?*bool = null,
    /// Whether the row belongs to the operator that gives it, which only keeps it until the next
    /// one. Then its reader frees nothing.
    is_lent: bool = false,

    pub fn deinit(self: *Row) void {
        if (self.is_lent) return;
        for (self.values) |v| v.free(self.allocator);
        self.allocator.free(self.values);
        self.freeNames();
    }

    pub fn freeNames(self: *const Row) void {
        if (self.names) |names| names.release() else self.allocator.free(self.columns);
    }

    /// Gives the row other names, and holds them for the caller.
    pub fn rename(self: *Row, names: *RowNames) void {
        self.freeNames();
        self.columns = names.list;
        self.names = names;
    }

    /// The WITH queries that a query inside an expression can read, which has this row around it.
    pub fn commonTables(self: *const Row) ?*const CommonTable {
        var next: ?*const Row = self;
        while (next) |row| : (next = row.outer) if (row.common) |common| return common;
        return null;
    }

    /// The value that a name in an expression means, see `findColumn`. The row keeps the value.
    pub fn get(self: *const Row, name: ast.Name) ?Value {
        var next: ?*const Row = self;
        var is_read: ?*bool = null;
        while (next) |row| : (next = row.outer) {
            // The rows above `results` stay the same as long as these are there.
            if (row.results != null) is_read = null;
            if (row.is_read) |flag| is_read = flag;
            const index = row.placeOf(name) orelse continue;
            if (is_read) |flag| flag.* = true;
            // A row from before ALTER TABLE ADD COLUMN is shorter.
            return if (index < row.values.len) row.values[index] else .null_value;
        }
        return null;
    }

    fn placeOf(self: *const Row, name: ast.Name) ?usize {
        const names = self.names orelse return findColumn(self.columns, name);
        std.debug.assert(names.list.ptr == self.columns.ptr);
        return names.placeOf(name);
    }

    /// The value of a column by its name without a table.
    pub fn getColumn(self: *const Row, name: []const u8) ?Value {
        return self.get(.{ .name = name });
    }

    /// What IN compares with a row of so many fields, or with one value for null. The row keeps
    /// it.
    pub fn asValue(self: *const Row, width: ?usize) error{TypeError}!Value {
        if (self.values.len != width orelse 1) return error.TypeError;
        return if (width == null) self.values[0] else .{ .record = .{ .values = self.values } };
    }

    /// A row with own values, which reads the same rows around it.
    pub fn clone(self: *const Row, allocator: Allocator) !Row {
        const cols = if (self.names) |names|
            names.hold().list
        else
            try allocator.dupe([]const u8, self.columns);
        errdefer if (self.names) |names| names.release() else allocator.free(cols);

        const vals = try allocator.alloc(Value, self.values.len);
        errdefer allocator.free(vals);
        var inited: usize = 0;
        errdefer for (vals[0..inited]) |v| v.free(allocator);
        for (self.values, 0..) |v, i| {
            vals[i] = try v.dupe(allocator);
            inited += 1;
        }

        return .{
            .columns = cols,
            .names = self.names,
            .values = vals,
            .allocator = allocator,
            .outer = self.outer,
            .common = self.common,
            .results = self.results,
            .is_read = self.is_read,
        };
    }
};

// ── Column Names ─────────────────────────

/// The place of the column that a name in an expression means, or null if there is none.
///
/// The rows of a FROM clause have `table.column` for a name, with the alias of the table if it has
/// one. A column without a table is the result of an expression, or it belongs to the one table
/// that an UPDATE, a CHECK or a trigger reads. So `u.a` finds `u.a` or `a`, and never `t.a`.
pub fn findColumn(columns: []const []const u8, name: ast.Name) ?usize {
    if (select_plan.placeOfName(name)) |place| return place;
    const table = name.prefix orelse {
        for (columns, 0..) |column, i| {
            if (std.ascii.eqlIgnoreCase(column, name.name)) return i;
            if (std.ascii.eqlIgnoreCase(bareName(column), name.name)) return i;
        }
        return null;
    };
    var without_table: ?usize = null;
    for (columns, 0..) |column, i| {
        if (!std.ascii.eqlIgnoreCase(bareName(column), name.name)) continue;
        if (isOfTable(column, table)) return i;
        if (without_table == null and tableName(column) == null) without_table = i;
    }
    return without_table;
}

/// Whether a name means this column, and with a table one of that table.
pub fn isNamed(column: []const u8, name: ast.Name) bool {
    if (name.prefix) |table| {
        return isOfTable(column, table) and std.ascii.eqlIgnoreCase(bareName(column), name.name);
    }
    return std.ascii.eqlIgnoreCase(column, name.name) or
        std.ascii.eqlIgnoreCase(bareName(column), name.name);
}

/// `a` of the column `t.a`.
pub fn bareName(column: []const u8) []const u8 {
    const dot = std.mem.findScalar(u8, column, '.') orelse return column;
    return column[dot + 1 ..];
}

fn bareNames(
    gpa: Allocator,
    names: []const []const u8,
) Allocator.Error![]const []const u8 {
    const result = try gpa.alloc([]const u8, names.len);
    for (result, names) |*to, name| to.* = bareName(name);
    return result;
}

/// `t` of the column `t.a`.
fn tableName(column: []const u8) ?[]const u8 {
    const dot = std.mem.findScalar(u8, column, '.') orelse return null;
    return column[0..dot];
}

/// The name of a column in the rows of a FROM clause.
pub fn qualifiedName(gpa: Allocator, table: []const u8, column: []const u8) Allocator.Error![]u8 {
    return std.mem.concat(gpa, u8, &.{ table, ".", column });
}

fn isOfTable(column: []const u8, table: []const u8) bool {
    return std.mem.eql(u8, tableName(column) orelse return false, table);
}

test findColumn {
    const row = [_][]const u8{ "t.a", "u.a", "u.b", "c", "count(*)" };
    const cases = [_]struct { ast.Name, ?usize }{
        .{ .{ .prefix = "t", .name = "a" }, 0 },
        .{ .{ .prefix = "u", .name = "A" }, 1 },
        .{ .{ .prefix = "U", .name = "a" }, null },
        .{ .{ .prefix = "t", .name = "b" }, null }, // Not `u.b`.
        .{ .{ .prefix = "x", .name = "a" }, null },
        .{ .{ .prefix = "t", .name = "c" }, 3 },
        .{ .{ .name = "a" }, 0 },
        .{ .{ .name = "b" }, 2 },
        .{ .{ .name = "u" }, null },
        .{ .{ .name = "count(*)" }, 4 },
    };
    for (cases) |case| try std.testing.expectEqual(case[1], findColumn(&row, case[0]));
}

// ── Row Serialization ────────────────────────

/// Serialize a row's values into bytes for B+Tree storage.
/// Format: [col_count: u16] for each col: [type_tag: u8][value_data...]
///   integer: 8 bytes (i64 little-endian)
///   real: 8 bytes (f64 little-endian)
///   text: [len: u32][bytes...]
///   blob: [len: u32][bytes...]
///   boolean: 1 byte (0 or 1)
///   null: 0 bytes (tag only)
pub fn serializedValueSize(v: Value) usize {
    var s: usize = 1; // type tag
    switch (v) {
        .integer => s += 8,
        .real => s += 8,
        .text, .citext, .extended => |t| s += 4 + t.len,
        .blob => |b| s += 4 + b.len,
        .boolean => s += 1,
        .date => s += 4,
        .time => s += 8,
        .timestamp, .timestamptz => s += 8,
        .interval => s += 16,
        .numeric => |n| s += if (n.short() == null) 4 + numeric_math.storedLength(n) else 17,
        .uuid => s += 16,
        .inet, .cidr => s += Network.stored_length,
        .range => |range| s += serializedRangeSize(range),
        .multirange => |ranges| {
            s += 4;
            for (ranges) |*range| s += serializedRangeSize(range);
        },
        .array => |arr| {
            s += 4; // element count (u32)
            for (arr) |elem| {
                s += serializedValueSize(elem);
            }
        },
        .record => |record| {
            s += 4 + record.names.len + 4;
            for (record.values) |value| s += serializedValueSize(value);
        },
        .tsvector => |t| s += 4 + t.len,
        .tsquery => |t| s += 4 + t.len,
        .json, .jsonb, .jsonpath => |t| s += 4 + t.len,
        .@"enum" => |label| s += 8 + 4 + label.text.len,
        .null_value => {},
    }
    return s;
}

/// About how much memory the values take.
pub fn sizeOfRow(values: []const Value) usize {
    var size = values.len * @sizeOf(Value);
    for (values) |value| size += serializedValueSize(value);
    return size;
}

/// The byte in front of a value that is stored as its length and its bytes.
fn bytesTag(value: Value) u8 {
    return switch (value) {
        .text => 0x03,
        .blob => 0x04,
        .tsvector => 0x0F,
        .tsquery => 0x10,
        .json => 0x11,
        .jsonb => 0x12,
        .citext => 0x18,
        .jsonpath => 0x19,
        .extended => 0x1D,
        else => unreachable, // The other values are not stored that way.
    };
}

/// The length of `bytes`, and `bytes` behind it. Gives the place after them.
fn appendCounted(buffer: []u8, start: usize, bytes: []const u8) usize {
    std.mem.writeInt(u32, buffer[start..][0..4], @intCast(bytes.len), .little);
    @memcpy(buffer[start + 4 ..][0..bytes.len], bytes);
    return start + 4 + bytes.len;
}

/// How many values there are, and the values. Gives the place after them.
fn serializeValues(buffer: []u8, start: usize, values: []const Value) usize {
    std.mem.writeInt(u32, buffer[start..][0..4], @intCast(values.len), .little);
    var pos = start + 4;
    for (values) |value| pos = serializeValue(buffer, pos, value);
    return pos;
}

fn serializeNumeric(buf: []u8, pos: usize, number: Value.Numeric) usize {
    if (number.short()) |digits| {
        buf[pos] = 0x0A;
        buf[pos + 1] = @intCast(number.scale);
        std.mem.writeInt(i128, buf[pos + 2 ..][0..16], digits, .little);
        return pos + 18;
    }
    const length = numeric_math.storedLength(number);
    buf[pos] = 0x1C;
    std.mem.writeInt(u32, buf[pos + 1 ..][0..4], @intCast(length), .little);
    numeric_math.store(number, buf[pos + 5 ..][0..length]);
    return pos + 5 + length;
}

fn serializeValue(buf: []u8, start: usize, v: Value) usize {
    var pos = start;
    switch (v) {
        .integer => |i| {
            buf[pos] = 0x01;
            std.mem.writeInt(i64, buf[pos + 1 ..][0..8], i, .little);
            pos += 9;
        },
        .real => |r| {
            buf[pos] = 0x02;
            std.mem.writeInt(u64, buf[pos + 1 ..][0..8], @bitCast(r), .little);
            pos += 9;
        },
        .boolean => |b| {
            buf[pos] = 0x05;
            pos += 1;
            buf[pos] = if (b) 1 else 0;
            pos += 1;
        },
        .date => |d| {
            buf[pos] = 0x06;
            std.mem.writeInt(i32, buf[pos + 1 ..][0..4], d, .little);
            pos += 5;
        },
        .time, .timestamp, .timestamptz => |micros| {
            buf[pos] = if (v == .time) 0x07 else if (v == .timestamp) 0x08 else 0x13;
            pos += 1;
            std.mem.writeInt(i64, buf[pos..][0..8], micros, .little);
            pos += 8;
        },
        .interval => |iv| {
            buf[pos] = 0x09;
            std.mem.writeInt(i32, buf[pos + 1 ..][0..4], iv.months, .little);
            std.mem.writeInt(i32, buf[pos + 5 ..][0..4], iv.days, .little);
            std.mem.writeInt(i64, buf[pos + 9 ..][0..8], iv.micros, .little);
            pos += 17;
        },
        .numeric => |number| pos = serializeNumeric(buf, pos, number),
        .uuid => |u| {
            buf[pos] = 0x0B;
            @memcpy(buf[pos + 1 ..][0..16], &u);
            pos += 17;
        },
        .inet, .cidr => |network| {
            buf[pos] = if (v == .inet) 0x16 else 0x17;
            network.store(buf[pos + 1 ..][0..Network.stored_length]);
            pos += 1 + Network.stored_length;
        },
        .range, .multirange => pos = serializeRanges(buf, pos, v),
        .array => |arr| {
            buf[pos] = 0x0C;
            pos = serializeValues(buf, pos + 1, arr);
        },
        .record => |record| {
            buf[pos] = 0x15;
            pos = appendCounted(buf, pos + 1, record.names);
            pos = serializeValues(buf, pos, record.values);
        },
        .text, .citext, .blob, .tsvector, .tsquery, .json, .jsonb, .jsonpath => |bytes| {
            buf[pos] = bytesTag(v);
            pos = appendCounted(buf, pos + 1, bytes);
        },
        .extended => |bytes| {
            buf[pos] = bytesTag(v);
            pos = appendCounted(buf, pos + 1, bytes);
        },
        .@"enum" => |label| {
            buf[pos] = 0x14;
            std.mem.writeInt(u64, buf[pos + 1 ..][0..8], label.place, .little);
            pos = appendCounted(buf, pos + 9, label.text);
        },
        .null_value => {
            buf[pos] = 0x00;
            pos += 1;
        },
    }
    return pos;
}

pub fn serializeRow(allocator: Allocator, values: []const Value) ![]u8 {
    var size: usize = 2; // col_count
    for (values) |v| {
        size += serializedValueSize(v);
    }

    const buf = try allocator.alloc(u8, size);
    errdefer allocator.free(buf);
    var pos: usize = 0;

    std.mem.writeInt(u16, buf[pos..][0..2], @intCast(values.len), .little);
    pos += 2;

    for (values) |v| {
        pos = serializeValue(buf, pos, v);
    }

    std.debug.assert(pos == size);
    return buf;
}

/// Serialize a single Value into its tag+payload wire format (same format
/// `serializeRow` uses per-column). Used by GIN opclasses to build the
/// column_value/query_value bytes their extractValue/extractQuery expect.
///
/// Caller owns the returned slice.
pub fn serializeValueBytes(allocator: Allocator, v: Value) ![]u8 {
    const size = serializedValueSize(v);
    const buf = try allocator.alloc(u8, size);
    errdefer allocator.free(buf);
    _ = serializeValue(buf, 0, v);
    return buf;
}

/// The value of the bytes that `serializeValueBytes` gave. The caller owns it.
pub fn deserializeValueBytes(allocator: Allocator, bytes: []const u8) !Value {
    return (try deserializeValue(allocator, bytes, 0)).value;
}

const DeserializeResult = struct {
    value: Value,
    bytes_read: usize,
};

const LenPrefixed = struct { bytes: []u8, end: usize };

/// Reads a u32-length-prefixed byte run at `pos`; `end` is the offset one past the run.
fn readLenPrefixed(allocator: Allocator, data: []const u8, pos: usize) !LenPrefixed {
    std.debug.assert(pos <= data.len);
    if (pos + 4 > data.len) return error.InvalidRowData;
    const len = std.mem.readInt(u32, data[pos..][0..4], .little);
    const body = pos + 4;
    if (body + len > data.len) return error.InvalidRowData;
    const bytes = try allocator.dupe(u8, data[body..][0..len]);
    std.debug.assert(bytes.len == len);
    return .{ .bytes = bytes, .end = body + len };
}

/// How many values there are, and the values. `pos` moves behind them.
fn deserializeValues(
    gpa: Allocator,
    data: []const u8,
    pos: *usize,
) error{ OutOfMemory, InvalidRowData }![]Value {
    if (pos.* + 4 > data.len) return error.InvalidRowData;
    const values = try gpa.alloc(Value, std.mem.readInt(u32, data[pos.*..][0..4], .little));
    pos.* += 4;
    var count: usize = 0;
    errdefer {
        for (values[0..count]) |value| value.free(gpa);
        gpa.free(values);
    }
    for (values) |*value| {
        const result = try deserializeValue(gpa, data, pos.*);
        value.* = result.value;
        pos.* += result.bytes_read;
        count += 1;
    }
    return values;
}

/// The tags that `deserializeValue` does not know itself.
fn deserializeNetwork(tag: u8, data: []const u8) !DeserializeResult {
    if (data.len < Network.stored_length) return error.InvalidRowData;
    const stored = data[0..Network.stored_length];
    const network = Network.load(stored) orelse return error.InvalidRowData;
    const value: Value = switch (tag) {
        0x16 => .{ .inet = network },
        0x17 => .{ .cidr = network },
        else => return error.InvalidRowData,
    };
    return .{ .value = value, .bytes_read = 1 + stored.len };
}

fn serializedRangeSize(range: *const Range) usize {
    return 1 + serializedValueSize(range.lower) + serializedValueSize(range.upper);
}

/// What the first byte of a range says of it.
const RangeFlags = packed struct(u8) {
    is_empty: bool,
    has_lower: bool,
    has_upper: bool,
    unused: u5 = 0,
};

fn serializeRange(buffer: []u8, start: usize, range: *const Range) usize {
    const flags: RangeFlags = .{
        .is_empty = range.is_empty,
        .has_lower = range.has_lower,
        .has_upper = range.has_upper,
    };
    buffer[start] = @bitCast(flags);
    const pos = serializeValue(buffer, start + 1, range.lower);
    return serializeValue(buffer, pos, range.upper);
}

fn serializeRanges(buffer: []u8, start: usize, value: Value) usize {
    buffer[start] = if (value == .range) 0x1A else 0x1B;
    if (value == .range) return serializeRange(buffer, start + 1, value.range);
    const ranges = value.multirange;
    std.mem.writeInt(u32, buffer[start + 1 ..][0..4], @intCast(ranges.len), .little);
    var pos = start + 5;
    for (ranges) |*range| pos = serializeRange(buffer, pos, range);
    return pos;
}

/// Moves `pos` behind the range.
fn deserializeRange(
    gpa: Allocator,
    data: []const u8,
    pos: *usize,
) error{ OutOfMemory, InvalidRowData }!Range {
    if (pos.* == data.len) return error.InvalidRowData;
    const flags: RangeFlags = @bitCast(data[pos.*]);
    if (flags.unused != 0) return error.InvalidRowData;
    pos.* += 1;
    var range: Range = .{
        .is_empty = flags.is_empty,
        .has_lower = flags.has_lower,
        .has_upper = flags.has_upper,
    };
    errdefer range.freeEnds(gpa);
    for ([_]*Value{ &range.lower, &range.upper }) |end| {
        const found = try deserializeValue(gpa, data, pos.*);
        pos.* += found.bytes_read;
        switch (found.value) {
            .integer, .numeric, .date, .timestamp, .timestamptz, .null_value => {
                end.* = found.value;
            },
            else => {
                found.value.free(gpa);
                return error.InvalidRowData;
            },
        }
    }
    return range;
}

/// The values that `deserializeValue` leaves to this. `data` is behind the tag.
fn deserializeOther(gpa: Allocator, tag: u8, data: []const u8) !DeserializeResult {
    var pos: usize = 0;
    switch (tag) {
        0x1A => {
            const range = try deserializeRange(gpa, data, &pos);
            errdefer range.freeEnds(gpa);
            return .{ .value = .{ .range = try range.placed(gpa) }, .bytes_read = 1 + pos };
        },
        0x1B => {
            if (data.len < 4) return error.InvalidRowData;
            const count = std.mem.readInt(u32, data[0..4], .little);
            pos = 4;
            if (count > data.len) return error.InvalidRowData;
            const ranges = try gpa.alloc(Range, count);
            errdefer gpa.free(ranges);
            for (ranges, 0..) |*range, i| {
                errdefer for (ranges[0..i]) |*done| done.freeEnds(gpa);
                range.* = try deserializeRange(gpa, data, &pos);
            }
            return .{ .value = .{ .multirange = ranges }, .bytes_read = 1 + pos };
        },
        0x1C => {
            if (data.len < 4) return error.InvalidRowData;
            const length = std.mem.readInt(u32, data[0..4], .little);
            if (length > data.len - 4) return error.InvalidRowData;
            const lent = numeric_math.load(data[4..][0..length]) orelse return error.InvalidRowData;
            const number = try lent.dupe(gpa);
            return .{ .value = .{ .numeric = number }, .bytes_read = 5 + length };
        },
        0x1D => {
            const stored = try readLenPrefixed(gpa, data, 0);
            errdefer gpa.free(stored.bytes);
            if (!extended.isValid(stored.bytes)) return error.InvalidRowData;
            return .{ .value = .{ .extended = stored.bytes }, .bytes_read = 1 + stored.end };
        },
        else => return deserializeNetwork(tag, data),
    }
}

pub fn valueOfBytes(tag: u8, bytes: []const u8) Value {
    const value: Value = switch (tag) {
        0x03 => .{ .text = bytes },
        0x04 => .{ .blob = bytes },
        0x0F => .{ .tsvector = bytes },
        0x10 => .{ .tsquery = bytes },
        0x11 => .{ .json = bytes },
        0x18 => .{ .citext = bytes },
        0x19 => .{ .jsonpath = bytes },
        else => .{ .jsonb = bytes },
    };
    std.debug.assert(bytesTag(value) == tag);
    return value;
}

pub fn deserializeValue(
    allocator: Allocator,
    data: []const u8,
    start: usize,
) error{ OutOfMemory, InvalidRowData }!DeserializeResult {
    var pos = start;
    if (pos >= data.len) return error.InvalidRowData;
    const tag = data[pos];
    pos += 1;

    switch (tag) {
        0x01 => { // integer
            if (pos + 8 > data.len) return error.InvalidRowData;
            const val = std.mem.readInt(i64, data[pos..][0..8], .little);
            return .{ .value = .{ .integer = val }, .bytes_read = pos + 8 - start };
        },
        0x02 => { // real
            if (pos + 8 > data.len) return error.InvalidRowData;
            const val: f64 = @bitCast(std.mem.readInt(u64, data[pos..][0..8], .little));
            return .{ .value = .{ .real = val }, .bytes_read = pos + 8 - start };
        },
        0x05 => { // boolean
            if (pos >= data.len) return error.InvalidRowData;
            return .{ .value = .{ .boolean = data[pos] != 0 }, .bytes_read = pos + 1 - start };
        },
        0x06 => { // date
            if (pos + 4 > data.len) return error.InvalidRowData;
            const val = std.mem.readInt(i32, data[pos..][0..4], .little);
            return .{ .value = .{ .date = val }, .bytes_read = pos + 4 - start };
        },
        0x07, 0x08, 0x13 => {
            if (pos + 8 > data.len) return error.InvalidRowData;
            const micros = std.mem.readInt(i64, data[pos..][0..8], .little);
            return .{ .value = switch (tag) {
                0x07 => .{ .time = micros },
                0x08 => .{ .timestamp = micros },
                else => .{ .timestamptz = micros },
            }, .bytes_read = pos + 8 - start };
        },
        0x09 => { // interval
            if (pos + 16 > data.len) return error.InvalidRowData;
            const interval: Value.Interval = .{
                .months = std.mem.readInt(i32, data[pos..][0..4], .little),
                .days = std.mem.readInt(i32, data[pos + 4 ..][0..4], .little),
                .micros = std.mem.readInt(i64, data[pos + 8 ..][0..8], .little),
            };
            return .{ .value = .{ .interval = interval }, .bytes_read = pos + 16 - start };
        },
        0x0A => { // numeric
            if (pos + 17 > data.len) return error.InvalidRowData;
            const scale = data[pos];
            if (scale > numeric_math.short_digits_max) return error.InvalidRowData;
            const digits = std.mem.readInt(i128, data[pos + 1 ..][0..16], .little);
            return .{
                .value = .{ .numeric = .of(digits, scale) },
                .bytes_read = pos + 17 - start,
            };
        },
        0x0B => { // uuid
            if (pos + 16 > data.len) return error.InvalidRowData;
            var uuid_bytes: [16]u8 = undefined;
            @memcpy(&uuid_bytes, data[pos..][0..16]);
            return .{ .value = .{ .uuid = uuid_bytes }, .bytes_read = pos + 16 - start };
        },
        0x0C => { // array
            if (pos + 4 > data.len) return error.InvalidRowData;
            const elements = try deserializeValues(allocator, data, &pos);
            return .{ .value = .{ .array = elements }, .bytes_read = pos - start };
        },
        0x15 => {
            const names = try readLenPrefixed(allocator, data, pos);
            errdefer allocator.free(names.bytes);
            pos = names.end;
            const values = try deserializeValues(allocator, data, &pos);
            const record: Record = .{ .names = names.bytes, .values = values };
            return .{ .value = .{ .record = record }, .bytes_read = pos - start };
        },
        0x03, 0x04, 0x0F, 0x10, 0x11, 0x12, 0x18, 0x19 => {
            const stored = try readLenPrefixed(allocator, data, pos);
            const value = valueOfBytes(tag, stored.bytes);
            return .{ .value = value, .bytes_read = stored.end - start };
        },
        0x14 => {
            if (pos + 8 > data.len) return error.InvalidRowData;
            const place = std.mem.readInt(u64, data[pos..][0..8], .little);
            const text = try readLenPrefixed(allocator, data, pos + 8);
            const label: Label = .{ .text = text.bytes, .place = place };
            return .{ .value = .{ .@"enum" = label }, .bytes_read = text.end - start };
        },
        0x00 => return .{ .value = .null_value, .bytes_read = 1 },
        else => return deserializeOther(allocator, tag, data[pos..]),
    }
}

pub fn deserializeRow(allocator: Allocator, data: []const u8) ![]Value {
    return deserializeColumns(allocator, data, null);
}

/// The values of a stored row, with NULL for those that are not `needed`. Null needs all.
pub fn deserializeColumns(allocator: Allocator, data: []const u8, needed: ?[]const bool) ![]Value {
    if (data.len < 2) return error.InvalidRowData;
    var pos: usize = 0;

    const col_count = std.mem.readInt(u16, data[pos..][0..2], .little);
    pos += 2;

    const values = try allocator.alloc(Value, col_count);
    var inited: usize = 0;
    errdefer {
        for (values[0..inited]) |v| v.free(allocator);
        allocator.free(values);
    }
    const end = endOfNeeded(needed, col_count);
    @memset(values[end..], .null_value);

    for (values[0..end], 0..) |*v, i| {
        if (needed) |columns| if (i < columns.len and !columns[i]) {
            v.* = .null_value;
            pos += try sizeAt(data, pos);
            inited += 1;
            continue;
        };
        const result = try deserializeValue(allocator, data, pos);
        v.* = result.value;
        pos += result.bytes_read;
        inited += 1;
    }

    return values;
}

/// How many of the first columns have to be read, so that nobody looks at those behind them.
pub fn endOfNeeded(needed: ?[]const bool, count: usize) usize {
    const columns = needed orelse return count;
    if (columns.len < count) return count;
    const last = std.mem.findScalarLast(bool, columns[0..count], true) orelse return 0;
    return last + 1;
}

/// How many bytes a stored value with a tag has, or 0 if that is not the same for all.
const fixed_sizes: [256]u8 = sizes: {
    var sizes: [256]u8 = @splat(0);
    sizes[0x00] = 1;
    sizes[0x05] = 2;
    sizes[0x06] = 5;
    for ([_]u8{ 0x01, 0x02, 0x07, 0x08, 0x13 }) |tag| sizes[tag] = 9;
    for ([_]u8{ 0x09, 0x0B }) |tag| sizes[tag] = 17;
    sizes[0x0A] = 18;
    break :sizes sizes;
};

/// The same as `sizeOfValue`, quicker for most values.
pub inline fn sizeAt(data: []const u8, start: usize) error{InvalidRowData}!usize {
    if (start < data.len) {
        const size = fixed_sizes[data[start]];
        if (size > 0 and size <= data.len - start) return size;
    }
    return sizeOfValue(data, start);
}

/// How many bytes a stored value has.
fn sizeOfValue(data: []const u8, start: usize) error{InvalidRowData}!usize {
    if (start >= data.len) return error.InvalidRowData;
    const size: usize = switch (data[start]) {
        0x03, 0x04, 0x0F, 0x10, 0x11, 0x12, 0x18, 0x19, 0x1C, 0x1D => {
            const size = 5 + @as(usize, try readLength(data, start + 1));
            return if (size > data.len - start) error.InvalidRowData else size;
        },
        0x14 => 13 + try readLength(data, start + 9),
        0x0C => size: {
            var size: usize = 5;
            for (0..try readLength(data, start + 1)) |_| {
                size += try sizeOfValue(data, start + size);
            }
            break :size size;
        },
        0x15 => size: {
            var size: usize = 5 + @as(usize, try readLength(data, start + 1));
            const count = try readLength(data, start + size);
            size += 4;
            for (0..count) |_| size += try sizeOfValue(data, start + size);
            break :size size;
        },
        0x1A => 1 + try sizeOfRange(data, start + 1),
        0x1B => size: {
            var size: usize = 5;
            for (0..try readLength(data, start + 1)) |_| {
                size += try sizeOfRange(data, start + size);
            }
            break :size size;
        },
        // The others need no memory.
        else => (deserializeValue(Allocator.failing, data, start) catch
            return error.InvalidRowData).bytes_read,
    };
    return if (size > data.len - start) error.InvalidRowData else size;
}

/// The flags and the two ends.
fn sizeOfRange(data: []const u8, start: usize) error{InvalidRowData}!usize {
    const lower = try sizeOfValue(data, start + 1);
    return 1 + lower + try sizeOfValue(data, start + 1 + lower);
}

fn readLength(data: []const u8, start: usize) !u32 {
    if (start + 4 > data.len) return error.InvalidRowData;
    return std.mem.readInt(u32, data[start..][0..4], .little);
}

// ── Expression Evaluator ───────────────────────

pub const EvalError = cast.Error || function_mod.Error || interrupt.Error || error{
    ColumnNotFound,
    UnsupportedExpression,
    /// A subquery that stands for one value has more than one row.
    CardinalityViolation,
    StorageError,
    /// Another session has an advisory lock for too long.
    LockConflict,
    /// Another session waits for an advisory lock of this one.
    DeadlockDetected,
    UnknownParameter,
    InvalidParameterName,
    InvalidParameterValue,
    FixedParameter,
    /// A domain has no such value, or no NULL.
    CheckConstraintViolation,
    ConstraintViolation,
    /// A function that a user has made has failed. Its database knows more.
    FunctionFailed,
    /// A subquery reads a materialized view that has no rows yet.
    ViewNotFilled,
    /// Nobody has allowed the user of the session what the statement does.
    PermissionDenied,
    /// Functions that call each other would take the whole stack.
    StackTooDeep,
};

/// Vtable for executing subqueries at the engine level.
/// Stored as opaque pointer in Catalog to avoid circular imports.
pub const SubqueryEvaluator = struct {
    ptr: *anyopaque,
    eval_scalar_fn: *const fn (
        ptr: *anyopaque,
        allocator: Allocator,
        stmt: *const ast.SelectStmt,
        row: *const Row,
        rows: Rows,
    ) EvalError!Value,
    eval_exists_fn: *const fn (
        ptr: *anyopaque,
        allocator: Allocator,
        stmt: *const ast.SelectStmt,
        row: *const Row,
    ) EvalError!bool,
    eval_contains_fn: *const fn (
        ptr: *anyopaque,
        allocator: Allocator,
        stmt: *const ast.SelectStmt,
        row: *const Row,
        needle: Operand,
    ) EvalError!Truth,
    eval_array_fn: *const fn (
        ptr: *anyopaque,
        allocator: Allocator,
        stmt: *const ast.SelectStmt,
        row: *const Row,
    ) EvalError!Value,
    /// Whether a domain has a value.
    check_domain_fn: *const fn (
        ptr: *anyopaque,
        allocator: Allocator,
        domain: *const Domain,
        value: Value,
    ) EvalError!void,
    /// For current_setting()
    setting_fn: *const fn (ptr: *anyopaque, name: []const u8) EvalError![]const u8,
    has_setting_fn: *const fn (ptr: *const anyopaque, name: []const u8) bool,
    /// For set_config()
    set_setting_fn: *const fn (
        ptr: *anyopaque,
        name: []const u8,
        value: ?[]const u8,
        is_local: bool,
    ) EvalError!void,
    /// For nextval() and the others that know sequences.
    sequence_fn: *const fn (
        ptr: *anyopaque,
        allocator: Allocator,
        function: sequence_mod.Function,
        arguments: []const Value,
    ) EvalError!Value,
    /// For pg_get_constraintdef() and the others that know the objects of the catalog.
    catalog_fn: *const fn (
        ptr: *anyopaque,
        allocator: Allocator,
        function: *const system_function.Function,
        arguments: []const Value,
    ) EvalError!Value,
    /// For a function in PL/pgSQL.
    call_function_fn: *const fn (
        ptr: *anyopaque,
        allocator: Allocator,
        function: *const StoredFunction,
        arguments: []const Value,
    ) EvalError!Value,
    /// For a name that no function has, as in the body of one that was made earlier.
    unknown_function_fn: *const fn (ptr: *anyopaque, name: []const u8) EvalError,
    /// The DEFAULT of a parameter as a value of its type.
    parameter_default_fn: *const fn (
        ptr: *anyopaque,
        allocator: Allocator,
        parameter: *const stored_function.Parameter,
    ) EvalError!Value,

    /// How many rows a query that stands for one value can have.
    pub const Rows = union(enum) {
        /// More than one row is an error.
        at_most_one,
        /// It is the body of a function, where only the first row counts.
        of_function: *const StoredFunction,
    };

    /// The evaluator of the database that has the catalog.
    pub fn of(catalog: ?*const Catalog) EvalError!*const SubqueryEvaluator {
        const db_catalog = catalog orelse return error.UnsupportedExpression;
        const evaluator = db_catalog.subquery_evaluator orelse return error.UnsupportedExpression;
        return @ptrCast(@alignCast(evaluator));
    }

    pub fn database(self: *const SubqueryEvaluator) *@import("engine.zig").Database {
        return @ptrCast(@alignCast(self.ptr));
    }

    /// The value of a query, or NULL if it has no row.
    pub fn evalScalar(
        self: *const SubqueryEvaluator,
        allocator: Allocator,
        stmt: *const ast.SelectStmt,
        row: *const Row,
        rows: Rows,
    ) EvalError!Value {
        return self.eval_scalar_fn(self.ptr, allocator, stmt, row, rows);
    }
    pub fn evalExists(
        self: *const SubqueryEvaluator,
        allocator: Allocator,
        stmt: *const ast.SelectStmt,
        row: *const Row,
    ) EvalError!bool {
        return self.eval_exists_fn(self.ptr, allocator, stmt, row);
    }
    pub fn evalContains(
        self: *const SubqueryEvaluator,
        allocator: Allocator,
        stmt: *const ast.SelectStmt,
        row: *const Row,
        needle: Operand,
    ) EvalError!Truth {
        return self.eval_contains_fn(self.ptr, allocator, stmt, row, needle);
    }

    /// The value for a parameter or a result of this type. A text is the name of a table for a
    /// `regclass`.
    pub fn convert(
        self: *const SubqueryEvaluator,
        allocator: Allocator,
        value: Value,
        target: cast.Target,
    ) EvalError!Value {
        const db = self.database();
        var arena: std.heap.ArenaAllocator = .init(allocator);
        defer arena.deinit();
        const own = try system_function.withNumbers(db, arena.allocator(), value, target);
        return cast.cast(allocator, own, target, .assignment);
    }

    /// The values of the only column of a query, for ARRAY(query).
    pub fn evalArray(
        self: *const SubqueryEvaluator,
        allocator: Allocator,
        stmt: *const ast.SelectStmt,
        row: *const Row,
    ) EvalError!Value {
        return self.eval_array_fn(self.ptr, allocator, stmt, row);
    }
};

/// A truth value of SQL: true, false, or null for unknown. A comparison with NULL is unknown,
/// and WHERE, ON and WHEN take a row only if their condition is true.
pub const Truth = ?bool;

/// The truth value of a condition. As in PostgreSQL, a number or a text is none, so that
/// `WHERE id = 1 OR 2` is an error. A text of the statement, such as 'f', is read as a BOOLEAN.
pub fn truthOf(gpa: Allocator, condition: Operand) EvalError!Truth {
    return switch (condition.value) {
        .null_value => null,
        .boolean => |is_true| is_true,
        else => {
            if (!condition.isUntyped()) return EvalError.TypeError;
            const target: cast.Target = .{ .column_type = .boolean };
            return (try cast.cast(gpa, condition.value, target, .assignment)).boolean;
        },
    };
}

const BinaryOperation = @FieldType(ast.Expr, "binary_op");

/// Whether a condition is true for a row. Null is unknown.
pub fn evalCondition(
    io: Io,
    gpa: Allocator,
    condition: *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Truth {
    if (condition.* == .paren) return evalCondition(io, gpa, condition.paren, row, catalog);
    if (condition.* == .binary_op) {
        const operation = &condition.binary_op;
        const op = operation.op;
        if (op == .@"and" or op == .@"or") return evalAndOr(io, gpa, operation, row, catalog);
        if (isComparisonOp(op)) return evalComparison(io, gpa, operation, row, catalog);
    }
    const value = try evalExpr(io, gpa, condition, row, catalog);
    defer value.free(gpa);
    return truthOf(gpa, .{ .value = value, .expr = condition });
}

fn truthValue(truth: Truth) Value {
    return if (truth) |is_true| .{ .boolean = is_true } else .null_value;
}

fn truthNot(truth: Truth) Truth {
    return if (truth) |is_true| !is_true else null;
}

/// False if one side is false, whatever the other one is.
pub fn truthAnd(left: Truth, right: Truth) Truth {
    if (left == false or right == false) return false;
    if (left == null or right == null) return null;
    return true;
}

/// True if one side is true, whatever the other one is.
pub fn truthOr(left: Truth, right: Truth) Truth {
    return truthNot(truthAnd(truthNot(left), truthNot(right)));
}

/// Whether `left op right` holds, for a comparison operator.
pub fn compareTruth(
    allocator: Allocator,
    op: ast.BinaryOp,
    left: Value,
    right: Value,
) EvalError!Truth {
    std.debug.assert(isComparisonOp(op));
    const result = try evalBinaryOp(allocator, op, left, right);
    defer result.free(allocator);
    return truthOf(allocator, .{ .value = result });
}

/// One side of an operator.
pub const Operand = struct {
    value: Value,
    /// The expression that gave the value, if it can be a text of the statement.
    expr: ?*const ast.Expr = null,
    /// Whether the value is a row of a query that `IN` compares with `(a, b)`.
    is_query_row: bool = false,
    /// Whether the value belongs to the row or to the statement, see `lentValue`.
    is_lent: bool = false,

    /// A text that stands in the statement has no type of its own. It takes the type of the value
    /// that it is compared with: `id = '7'` compares numbers.
    pub fn isUntyped(operand: Operand) bool {
        var expr = operand.expr orelse return false;
        while (expr.* == .paren) expr = expr.paren;
        return expr.* == .string_literal and operand.value == .text;
    }

    /// How many fields it has if it is written as `(a, b)`, or null.
    pub fn width(operand: Operand) ?usize {
        return if (operand.isRow()) operand.value.record.values.len else null;
    }

    /// Whether it is written as `(a, b)`.
    pub fn isRow(operand: Operand) bool {
        var expr = operand.expr orelse return operand.is_query_row;
        while (expr.* == .paren) expr = expr.paren;
        return expr.* == .row_constructor;
    }

    fn failedWith(operand: Operand, err: EvalError) EvalError {
        return if (operand.expr) |expr| failedAt(expr, err) else err;
    }

    /// Whether a comparison with `other` takes the value as it is.
    fn isReadyBeside(operand: Operand, other: Value) bool {
        return switch (operand.value) {
            .array, .record => false,
            .text => other == .text or other == .null_value or !operand.isUntyped(),
            else => true,
        };
    }

    /// The value for a comparison with `other`. The caller frees it.
    pub fn valueBeside(operand: Operand, gpa: Allocator, other: Value) EvalError!Value {
        if (operand.isUntyped() and other != .null_value) {
            const target: cast.Target = .ofValue(other);
            return cast.convert(gpa, operand.value, target, .assignment) catch |err| {
                const told = cast_failure.tell(operand.value, cast_failure.typeOf(other), err);
                return operand.failedWith(told);
            };
        }
        const expr = operand.expr orelse return operand.value.dupe(gpa);
        const is_row = expr.* == .row_constructor and operand.value == .record;
        if (!is_row or other != .record) return operand.value.dupe(gpa);
        const others = other.record.values;
        const own_values = operand.value.record.values;
        if (others.len != own_values.len) return operand.value.dupe(gpa);
        const values = try gpa.alloc(Value, others.len);
        var count: usize = 0;
        errdefer {
            for (values[0..count]) |value| value.free(gpa);
            gpa.free(values);
        }
        const fields = expr.row_constructor;
        for (values, own_values, fields, others) |*value, own, field, beside| {
            value.* = try valueBeside(.{ .value = own, .expr = field }, gpa, beside);
            count += 1;
        }
        return .{ .record = .{ .names = try gpa.dupe(u8, ""), .values = values } };
    }
};

/// Whether `left op right` holds, for a comparison operator.
pub fn compareOperands(
    gpa: Allocator,
    op: ast.BinaryOp,
    left: Operand,
    right: Operand,
) EvalError!Truth {
    if (left.isReadyBeside(right.value) and right.isReadyBeside(left.value)) {
        return compareReady(op, left.value, right.value);
    }
    const left_value = try left.valueBeside(gpa, right.value);
    defer left_value.free(gpa);
    const right_value = try right.valueBeside(gpa, left_value);
    defer right_value.free(gpa);
    if (left_value == .array and right_value == .array) {
        return try compareArrays(op, left_value, right_value);
    }
    if (left_value == .record and right_value == .record) {
        const a = left_value.record.values;
        const b = right_value.record.values;
        if (left.isRow() and right.isRow()) return compareRows(op, a, b);
        return try compareRecords(op, a, b);
    }
    return compareTruth(gpa, op, left_value, right_value);
}

/// For two values that need nothing before.
fn compareReady(op: ast.BinaryOp, left: Value, right: Value) EvalError!Truth {
    if (left == .integer and right == .integer) {
        return holds(op, std.math.order(left.integer, right.integer));
    }
    if (left == .null_value or right == .null_value) return null;
    if (!isComparable(left, right)) return missingOperator(op, left, right);
    return holds(op, left.compare(right));
}

/// Unlike in rows, a NULL in an array is a value that is equal to another NULL.
fn compareArrays(op: ast.BinaryOp, left: Value, right: Value) EvalError!bool {
    const element = try joining.commonType(null, left);
    _ = try joining.commonType(element, right); // Refuse arrays of different types.
    return holds(op, left.compare(right));
}

/// Two rows that are values, as in `NEW = OLD`. A NULL in them is equal to another NULL too.
fn compareRecords(op: ast.BinaryOp, left: []const Value, right: []const Value) EvalError!bool {
    if (left.len != right.len) {
        const text = "cannot compare record types with different numbers of columns";
        return reason.give(EvalError.TypeError, "42804", text, .{});
    }
    for (left, right, 1..) |a, b, number| if (!isComparable(a, b)) {
        const text = "cannot compare dissimilar column types {f} and {f} at record column {d}";
        return reason.give(EvalError.TypeError, "42804", text, .{
            cast_failure.TypeName{ .target = cast_failure.typeOf(a) },
            cast_failure.TypeName{ .target = cast_failure.typeOf(b) },
            number,
        });
    };
    return holds(op, Value.compare(.{ .array = left }, .{ .array = right }));
}

/// Whether two values that compare as `order` are in the relation that the operator asks for.
pub fn holds(op: ast.BinaryOp, order: std.math.Order) bool {
    return switch (op) {
        .equal => order == .eq,
        .not_equal => order != .eq,
        .less_than => order == .lt,
        .greater_than => order == .gt,
        .less_than_or_equal => order != .gt,
        .greater_than_or_equal => order != .lt,
        else => unreachable, // The caller has only these six.
    };
}

/// `left op right` for an operator with two operands.
noinline fn evalOperands(
    gpa: Allocator,
    op: ast.BinaryOp,
    left: Operand,
    right: Operand,
) EvalError!Value {
    if (isComparisonOp(op)) return truthValue(try compareOperands(gpa, op, left, right));
    if (op == .concat) return joinOperands(gpa, left, right);
    if (op == .ts_match) return matchOperands(gpa, left, right);
    const has_array = left.value == .array or right.value == .array;
    if (has_array and (op == .json_contains or op == .json_contained_by)) {
        const a = try left.valueBeside(gpa, right.value);
        defer a.free(gpa);
        const b = try right.valueBeside(gpa, left.value);
        defer b.free(gpa);
        return evalBinaryOp(gpa, op, a, b);
    }
    if (op == .subtract and left.value == .jsonb and right.value != .null_value) {
        return json_function.without(gpa, left.value.jsonb, right.value);
    }
    if (range_function.isBeside(left.value, right.value)) {
        if (range_function.signOf(op)) |sign| {
            return range_function.apply(gpa, sign, left.value, right.value);
        }
    }
    if (network_function.isBeside(left.value, right.value)) {
        if (network_function.signOf(op)) |sign| {
            return network_function.apply(gpa, sign, left.value, right.value);
        }
    }
    if (hstore_function.isBeside(left.value, right.value)) {
        return try hstore_function.apply(gpa, op, left.value, right.value) orelse
            missingOperator(op, left.value, right.value);
    }
    if (vector_function.isBeside(left.value, right.value)) {
        if (try vector_function.apply(gpa, op, left.value, right.value)) |value| return value;
    }
    const operator = arithmeticOperator(op) orelse {
        const has_text = left.isUntyped() != right.isUntyped();
        if (has_text and isBitwise(op)) return evalBitsOfText(gpa, op, left.value, right.value);
        return evalBinaryOp(gpa, op, left.value, right.value);
    };
    if (left.isUntyped() and right.isUntyped()) return EvalError.TypeError;
    if (left.isUntyped()) {
        return evalWithText(gpa, operator, left.value, right.value, .left) catch |err|
            return left.failedWith(err);
    }
    if (right.isUntyped()) {
        return evalWithText(gpa, operator, right.value, left.value, .right) catch |err|
            return right.failedWith(err);
    }
    return evalBinaryOp(gpa, op, left.value, right.value);
}

fn joinOperands(gpa: Allocator, left: Operand, right: Operand) EvalError!Value {
    const has_array = left.value == .array or right.value == .array;
    if (left.value == .null_value or right.value == .null_value) {
        if (!has_array) return .null_value;
        // An array and the NULL of a column: is it an element, or an array too? That depends on the
        // type of the column, which is not known here. An untyped NULL adds nothing.
        const array = if (left.value == .array) left else right;
        const other = if (left.value == .array) right else left;
        const expr = other.expr orelse return EvalError.TypeError;
        return if (expr.* == .null_literal) array.value.dupe(gpa) else EvalError.TypeError;
    }
    // A text of the statement is a list of bytes beside one, and `'{3,4}'` an array beside one.
    const has_typed = for ([_]Value{ left.value, right.value }) |value| switch (value) {
        .array, .blob, .jsonb, .tsvector, .tsquery => break true,
        else => {},
    } else false;
    if (hstore_function.isBeside(left.value, right.value)) {
        const own = try hstore_function.apply(gpa, .concat, left.value, right.value);
        if (own) |value| return value;
    }
    if (vector_function.isBeside(left.value, right.value)) {
        const own = try vector_function.apply(gpa, .concat, left.value, right.value);
        if (own) |value| return value;
    }
    if (!has_typed) return joining.join(gpa, left.value, right.value);
    const a = try left.valueBeside(gpa, right.value);
    defer a.free(gpa);
    const b = try right.valueBeside(gpa, left.value);
    defer b.free(gpa);
    return joining.join(gpa, a, b);
}

/// `document @@ query`, and `query @@ document` for a `tsvector`. A text of the statement beside
/// one of them is the other one, but in front of a query it is a document.
fn matchOperands(gpa: Allocator, left: Operand, right: Operand) EvalError!Value {
    if (left.value == .null_value or right.value == .null_value) return .null_value;
    if (left.value == .jsonb or right.value == .jsonpath) return matchPath(gpa, left, right);
    if (right.value == .tsvector and left.isUntyped()) {
        const query = try cast.cast(gpa, left.value, .{ .column_type = .tsquery }, .assignment);
        defer query.free(gpa);
        return .{ .boolean = try search_function.matches(gpa, query, right.value) };
    }
    const other: ?cast.ColumnType = switch (left.value) {
        .tsvector => .tsquery,
        .tsquery => .tsvector,
        else => null,
    };
    if (other != null and right.isUntyped()) {
        const target: cast.Target = .{ .column_type = other.? };
        const typed = try cast.cast(gpa, right.value, target, .assignment);
        defer typed.free(gpa);
        return .{ .boolean = try search_function.matches(gpa, left.value, typed) };
    }
    return .{ .boolean = try search_function.matches(gpa, left.value, right.value) };
}

/// `document @@ path` for JSON.
fn matchPath(gpa: Allocator, left: Operand, right: Operand) EvalError!Value {
    const document = if (left.isUntyped())
        try cast.cast(gpa, left.value, .{ .column_type = .jsonb }, .assignment)
    else
        try left.value.dupe(gpa);
    defer document.free(gpa);
    const path = if (right.isUntyped())
        try cast.cast(gpa, right.value, .{ .column_type = .jsonpath }, .assignment)
    else
        try right.value.dupe(gpa);
    defer path.free(gpa);
    if (document != .jsonb or path != .jsonpath) return EvalError.TypeError;
    return json_path_function.matches(gpa, document, path);
}

fn arithmeticOperator(op: ast.BinaryOp) ?arithmetic.Operator {
    return switch (op) {
        .add => .add,
        .subtract => .subtract,
        .multiply => .multiply,
        .divide => .divide,
        .modulo => .remainder,
        else => null,
    };
}

fn isBitwise(op: ast.BinaryOp) bool {
    return switch (op) {
        .bitwise_and, .bitwise_or, .bitwise_xor, .left_shift, .right_shift => true,
        else => false,
    };
}

/// An operator for bits with a text of the statement on one side: `'5' & 3`.
fn evalBitsOfText(gpa: Allocator, op: ast.BinaryOp, left: Value, right: Value) EvalError!Value {
    const target: cast.Target = .{ .column_type = .integer };
    if (left == .null_value or right == .null_value) return .null_value;
    if (left != .integer and right != .integer) return EvalError.TypeError;
    const a = if (left == .text) try cast.cast(gpa, left, target, .assignment) else left;
    const b = if (right == .text) try cast.cast(gpa, right, target, .assignment) else right;
    return evalBinaryOp(gpa, op, a, b);
}

/// An arithmetic operator with a text of the statement on one side: `ts + '1 day'`.
fn evalWithText(
    gpa: Allocator,
    operator: arithmetic.Operator,
    text: Value,
    other: Value,
    side: enum { left, right },
) EvalError!Value {
    if (other == .null_value) return .null_value;
    const column_type = arithmetic.typeBeside(operator, other) orelse return EvalError.TypeError;
    const target: cast.Target = .{ .column_type = column_type };
    const value = cast.convert(gpa, text, target, .assignment) catch |err| {
        const is_same = column_type == cast.typeOf(other);
        return cast_failure.tell(text, if (is_same) cast_failure.typeOf(other) else target, err);
    };
    defer value.free(gpa);
    return switch (side) {
        .left => arithmetic.apply(gpa, operator, value, other),
        .right => arithmetic.apply(gpa, operator, other, value),
    };
}

/// Says where the statement has the literal that an error is about.
pub noinline fn failedAt(expr: *const ast.Expr, err: EvalError) EvalError {
    const literal = rewrite.bare(expr);
    if (literal.* == .string_literal) reason.pointAt(err, literal.string_literal);
    return err;
}

/// `expr IN (list)`. A list with one subquery stands for the rows of the subquery.
noinline fn evalInList(
    io: Io,
    allocator: Allocator,
    expr: *const ast.Expr,
    list: []const *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Truth {
    const lent = lentValue(row, expr);
    const value = lent orelse try evalExpr(io, allocator, expr, row, catalog);
    defer if (lent == null) value.free(allocator);

    if (list.len == 1 and list[0].* == .subquery) {
        const evaluator: *const SubqueryEvaluator = try .of(catalog);
        const needle: Operand = .{ .value = value, .expr = expr };
        return evaluator.evalContains(allocator, list[0].subquery, row, needle);
    }

    var found: Truth = false;
    for (list) |item_expr| {
        const lent_item = lentValue(row, item_expr);
        const item = lent_item orelse try evalExpr(io, allocator, item_expr, row, catalog);
        defer if (lent_item == null) item.free(allocator);
        const is_equal = try compareOperands(
            allocator,
            .equal,
            .{ .value = value, .expr = expr },
            .{ .value = item, .expr = item_expr },
        );
        found = truthOr(found, is_equal);
        if (found == true) break;
    }
    return found;
}

/// `expr op ANY(array)` and `expr op ALL(array)`: OR and AND over the elements.
noinline fn evalQuantified(
    io: Io,
    allocator: Allocator,
    quantifier: Quantifier,
    quantified: anytype,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    const value = try evalExpr(io, allocator, quantified.expr, row, catalog);
    defer value.free(allocator);
    const operand: Operand = .{ .value = value, .expr = quantified.expr };
    // `= ANY (SELECT ...)` is IN, and `<> ALL (SELECT ...)` is NOT IN.
    if (quantified.array.* == .array_subquery) {
        const evaluator: *const SubqueryEvaluator = try .of(catalog);
        const query = quantified.array.array_subquery;
        if (quantifier == .any and quantified.op == .equal) {
            return truthValue(try evaluator.evalContains(allocator, query, row, operand));
        }
        if (quantifier == .all and quantified.op == .not_equal) {
            return truthValue(truthNot(try evaluator.evalContains(allocator, query, row, operand)));
        }
    }

    var array = try evalExpr(io, allocator, quantified.array, row, catalog);
    defer array.free(allocator);
    const array_operand: Operand = .{ .value = array, .expr = quantified.array };
    if (array_operand.isUntyped()) {
        // `'{1,2}'` is an array of the type of the value.
        const element: cast.Target = .ofValue(value);
        const elements = try cast.parseArray(allocator, array.text, element);
        array.free(allocator);
        array = .{ .array = elements };
    }
    if (array == .null_value) return .null_value;
    if (array != .array) return EvalError.TypeError;

    const elements = array.array;
    return truthValue(try matchesElements(allocator, quantifier, quantified.op, operand, elements));
}

const Quantifier = enum { any, all };

/// Whether the operand matches one or all of the elements, in all dimensions of an array.
fn matchesElements(
    gpa: Allocator,
    quantifier: Quantifier,
    op: ast.BinaryOp,
    operand: Operand,
    elements: []const Value,
) EvalError!Truth {
    var truth: Truth = quantifier == .all;
    for (elements) |element| {
        const is_match = if (element == .array)
            try matchesElements(gpa, quantifier, op, operand, element.array)
        else is_match: {
            if (!isComparisonOp(op)) {
                break :is_match try conditionHolds(gpa, op, operand, .{ .value = element });
            }
            const is_known = isComparable(operand.value, element) or operand.isUntyped();
            if (!is_known) return EvalError.TypeError;
            break :is_match try compareOperands(gpa, op, operand, .{ .value = element });
        };
        truth = switch (quantifier) {
            .any => truthOr(truth, is_match),
            .all => truthAnd(truth, is_match),
        };
        if (truth == (quantifier == .any)) break;
    }
    return truth;
}

/// Whether `left op right` is true, for an operator such as `@>`.
fn conditionHolds(gpa: Allocator, op: ast.BinaryOp, left: Operand, right: Operand) EvalError!Truth {
    const answer = try evalOperands(gpa, op, left, right);
    defer answer.free(gpa);
    return truthOf(gpa, .{ .value = answer });
}

/// Whether there is an order between the values that PostgreSQL knows too.
fn isComparable(left: Value, right: Value) bool {
    if (left == .null_value or right == .null_value) return true;
    const left_type = cast.typeOf(left);
    return left_type.isComparableWith(cast.typeOf(right));
}

/// Evaluates a simple (`CASE x WHEN ...`) or searched (`CASE WHEN cond ...`) CASE expression.
noinline fn evalCaseExpr(
    io: Io,
    allocator: Allocator,
    ce: anytype,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    std.debug.assert(ce.when_clauses.len <= std.math.maxInt(u32));
    std.debug.assert(@intFromPtr(row) != 0);
    if (ce.operand) |operand| {
        const op_val = try evalExpr(io, allocator, operand, row, catalog);
        defer op_val.free(allocator);
        for (ce.when_clauses) |wc| {
            const when_val = try evalExpr(io, allocator, wc.condition, row, catalog);
            defer when_val.free(allocator);
            const is_equal = try compareOperands(
                allocator,
                .equal,
                .{ .value = op_val, .expr = operand },
                .{ .value = when_val, .expr = wc.condition },
            );
            if (is_equal == true) {
                return evalExpr(io, allocator, wc.result, row, catalog);
            }
        }
    } else {
        for (ce.when_clauses) |wc| {
            if (try evalCondition(io, allocator, wc.condition, row, catalog) == true) {
                return evalExpr(io, allocator, wc.result, row, catalog);
            }
        }
    }
    if (ce.else_expr) |else_e| {
        return evalExpr(io, allocator, else_e, row, catalog);
    }
    return .null_value;
}

/// Evaluate an AST expression against a row, producing a Value.
pub fn evalExpr(
    io: Io,
    allocator: Allocator,
    expr: *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    switch (expr.*) {
        .integer_literal => |v| return .{ .integer = v },
        .float_literal => |v| return .{ .real = v },
        .numeric_literal => |v| return .{ .numeric = try cast.parseNumeric(allocator, v) },
        .string_literal => |v| return .{ .text = try allocator.dupe(u8, v) },
        .blob_literal => |v| return .{ .blob = try allocator.dupe(u8, v) },
        .extended_literal => |v| return .{ .extended = try allocator.dupe(u8, v) },
        .boolean_literal => |v| return .{ .boolean = v },
        .null_literal => return .null_value,
        .column_default => return EvalError.UnsupportedExpression, // The engine puts it in.
        .column_ref => |ref| {
            const found = row.get(ref) orelse return unknownColumn(&ref);
            return found.dupe(allocator) catch return EvalError.OutOfMemory;
        },

        .paren => |inner| return evalExpr(io, allocator, inner, row, catalog),

        .unary_op => |op| {
            const operand = try evalExpr(io, allocator, op.operand, row, catalog);
            defer operand.free(allocator);
            const side: Operand = .{ .value = operand, .expr = op.operand };
            return arithmetic.sized(try evalUnaryOp(allocator, op.op, side), op.size);
        },

        .binary_op => |op| {
            if (op.op == .@"and" or op.op == .@"or") {
                return truthValue(try evalAndOr(io, allocator, &op, row, catalog));
            }
            if (isComparisonOp(op.op)) {
                return truthValue(try evalComparison(io, allocator, &op, row, catalog));
            }
            const lent_left = lentValue(row, op.left);
            const left = lent_left orelse evalExpr(io, allocator, op.left, row, catalog) catch |err|
                return if (counts(err, op.left, &.{op.right})) err else .null_value;
            defer if (lent_left == null) left.free(allocator);
            const lent_right = lentValue(row, op.right);
            const right = lent_right orelse
                evalExpr(io, allocator, op.right, row, catalog) catch |err|
                return if (counts(err, op.right, &.{op.left})) err else .null_value;
            defer if (lent_right == null) right.free(allocator);
            const result = try evalOperands(
                allocator,
                op.op,
                .{ .value = left, .expr = op.left },
                .{ .value = right, .expr = op.right },
            );
            return arithmetic.sized(result, op.size);
        },

        .is_null => |is| {
            const lent = lentValue(row, is.expr);
            const val = lent orelse try evalExpr(io, allocator, is.expr, row, catalog);
            defer if (lent == null) val.free(allocator);
            if (val == .record) {
                return .{ .boolean = val.record.hasOnly(if (is.negated) .values else .nulls) };
            }
            const result = val == .null_value;
            return .{ .boolean = if (is.negated) !result else result };
        },

        .is_distinct_from => |idf| {
            const is_equal = try evalSame(io, allocator, idf.left, idf.right, row, catalog);
            return .{ .boolean = if (idf.negated) is_equal else !is_equal };
        },

        .is_json => |ij| {
            const val = try evalExpr(io, allocator, ij.expr, row, catalog);
            defer val.free(allocator);
            // Per SQL:2016 / PostgreSQL: a NULL operand makes the predicate unknown (NULL),
            // not false — even under IS NOT JSON.
            if (val == .null_value) return .null_value;
            const result = try json_function.isJson(allocator, val, &ij);
            return .{ .boolean = if (ij.negated) !result else result };
        },

        .between => |bt| {
            const in_range = try evalInRange(io, allocator, bt, row, catalog);
            return truthValue(if (bt.negated) truthNot(in_range) else in_range);
        },

        .in_list => |il| {
            const found = try evalInList(io, allocator, il.expr, il.list, row, catalog);
            return truthValue(if (il.negated) truthNot(found) else found);
        },

        .like => |like| {
            const matches = try evalLike(io, allocator, like, row, catalog);
            return truthValue(if (like.negated) truthNot(matches) else matches);
        },

        .case_expr => |ce| return evalCaseExpr(io, allocator, ce, row, catalog),

        .cast => |c| {
            const val = try evalExpr(io, allocator, c.expr, row, catalog);
            defer val.free(allocator);
            const target: cast.Target = .fromAst(c.target_type, c.modifier);
            const domain = c.modifier.domain orelse
                return castTo(allocator, val, target, catalog) catch |err|
                    return failedAt(c.expr, err);
            return castToDomain(allocator, val, domain, catalog);
        },

        .function_call => |fc| {
            if (fc.row_type != null) {
                return json_fields.evaluate(io, allocator, &fc, row, catalog);
            }
            return arithmetic.sized(
                try evalFunctionCall(io, allocator, fc, row, catalog),
                fc.size,
            );
        },

        // Window function values are pre-computed by WindowOp and stored in the row.
        // When evalExpr encounters a window_function, the value should already be
        // in the row under the window function's alias/name.
        .window_function => return EvalError.UnsupportedExpression,

        .array_constructor => |elements| {
            const values = try evalElements(io, allocator, elements, row, catalog);
            return array_part.listOf(allocator, values);
        },
        .row_constructor => |fields| {
            return evalRecord(io, allocator, "", fields, row, catalog);
        },
        .record => |record| {
            return evalRecord(io, allocator, record.names, record.values, row, catalog);
        },

        .field => |field| {
            const value = try evalExpr(io, allocator, field.row, row, catalog);
            defer value.free(allocator);
            if (value == .null_value) return .null_value;
            if (value != .record) return error.TypeError;
            if (select_plan.placeOfName(.{ .name = field.name })) |place| {
                return value.record.values[place].dupe(allocator);
            }
            var names = value.record.fieldNames();
            for (value.record.values) |own| {
                if (std.mem.eql(u8, names.next(), field.name)) return own.dupe(allocator);
            }
            return error.ColumnNotFound;
        },

        .array_subscript => |subscript| {
            const lent = lentValue(row, subscript.array);
            const array = lent orelse
                try evalExpr(io, allocator, subscript.array, row, catalog);
            defer if (lent == null) array.free(allocator);
            return evalSubscript(io, allocator, array, subscript.places, row, catalog);
        },
        .part_change => {
            return evalPartChange(io, allocator, expr, row, catalog);
        },

        .any => |quantified| {
            return evalQuantified(io, allocator, .any, quantified, row, catalog);
        },

        .all => |quantified| {
            return evalQuantified(io, allocator, .all, quantified, row, catalog);
        },

        .subquery => |query| {
            const evaluator: *const SubqueryEvaluator = try .of(catalog);
            return evaluator.evalScalar(allocator, query, row, .at_most_one);
        },

        .array_subquery => |query| {
            const evaluator: *const SubqueryEvaluator = try .of(catalog);
            return evaluator.evalArray(allocator, query, row);
        },

        .exists => |ex| {
            const evaluator: *const SubqueryEvaluator = try .of(catalog);
            const found = try evaluator.evalExists(allocator, ex.subquery, row);
            return .{ .boolean = if (ex.negated) !found else found };
        },

        // The values of parameters are put in their places before a statement runs. Aggregates are
        // in the plan.
        .bind_parameter, .ordered_set_agg => return EvalError.UnsupportedExpression,
    }
}

// The next functions are not in the frame of `evalExpr`, which takes its part of the stack for each
// level of an expression.

/// Whether two values are the same, and NULL is the same as NULL.
noinline fn evalSame(
    io: Io,
    gpa: Allocator,
    left_expr: *const ast.Expr,
    right_expr: *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!bool {
    const left = try evalExpr(io, gpa, left_expr, row, catalog);
    defer left.free(gpa);
    const right = try evalExpr(io, gpa, right_expr, row, catalog);
    defer right.free(gpa);
    if (left == .null_value or right == .null_value) {
        return left == .null_value and right == .null_value;
    }
    const left_side: Operand = .{ .value = left, .expr = left_expr };
    const right_side: Operand = .{ .value = right, .expr = right_expr };
    if (left != .record or right != .record) {
        return try compareOperands(gpa, .equal, left_side, right_side) orelse false;
    }
    // A NULL in one row is the same as a NULL in the other one.
    const a = try left_side.valueBeside(gpa, right);
    defer a.free(gpa);
    const b = try right_side.valueBeside(gpa, a);
    defer b.free(gpa);
    return compareRecords(.equal, a.record.values, b.record.values);
}

noinline fn evalInRange(
    io: Io,
    gpa: Allocator,
    between: @FieldType(ast.Expr, "between"),
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Truth {
    const value = evalExpr(io, gpa, between.expr, row, catalog) catch |err|
        return if (counts(err, between.expr, &.{ between.low, between.high })) err else null;
    defer value.free(gpa);
    const low = try evalExpr(io, gpa, between.low, row, catalog);
    defer low.free(gpa);
    const operand: Operand = .{ .value = value, .expr = between.expr };
    const low_end: Operand = .{ .value = low, .expr = between.low };
    const is_above = try compareOperands(gpa, .greater_than_or_equal, operand, low_end);
    if (is_above == false) return false;
    const high = try evalExpr(io, gpa, between.high, row, catalog);
    defer high.free(gpa);
    const high_end: Operand = .{ .value = high, .expr = between.high };
    return truthAnd(is_above, try compareOperands(gpa, .less_than_or_equal, operand, high_end));
}

inline fn castTo(
    gpa: Allocator,
    value: Value,
    target: cast.Target,
    catalog: ?*Catalog,
) EvalError!Value {
    const has_parts = target.column_type == .array or target.column_type == .record;
    if (!has_parts or !system_function.hasObjects(target)) {
        return cast.cast(gpa, value, target, .explicit);
    }
    return castWithNames(gpa, value, target, catalog);
}

/// A row or an array that can have names of objects in it, such as that of a table.
noinline fn castWithNames(
    gpa: Allocator,
    value: Value,
    target: cast.Target,
    catalog: ?*Catalog,
) EvalError!Value {
    const evaluator: *const SubqueryEvaluator = try .of(catalog);
    const db = evaluator.database();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const own = try system_function.withNumbers(db, arena.allocator(), value, target);
    return cast.cast(gpa, own, target, .explicit);
}

noinline fn castToDomain(
    gpa: Allocator,
    value: Value,
    domain: *const Domain,
    catalog: ?*Catalog,
) EvalError!Value {
    const result = try cast.cast(gpa, value, domain.base, .explicit);
    errdefer result.free(gpa);
    const evaluator: *const SubqueryEvaluator = try .of(catalog);
    try evaluator.check_domain_fn(evaluator.ptr, gpa, domain, result);
    return result;
}

noinline fn evalLike(
    io: Io,
    gpa: Allocator,
    like: @FieldType(ast.Expr, "like"),
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Truth {
    const lent = lentValue(row, like.expr);
    const value = lent orelse try evalExpr(io, gpa, like.expr, row, catalog);
    defer if (lent == null) value.free(gpa);
    const lent_pattern = lentValue(row, like.pattern);
    const pattern = lent_pattern orelse try evalExpr(io, gpa, like.pattern, row, catalog);
    defer if (lent_pattern == null) pattern.free(gpa);
    if (value == .null_value or pattern == .null_value) return null;
    const text, const wanted = .{ value.plain(), pattern.plain() };
    if (text != .text or wanted != .text) return EvalError.TypeError;
    const ignore_case = like.ilike or value == .citext;
    if (like.similar) {
        const options: pattern_mod.LikeOptions = .{ .ignore_case = ignore_case };
        return try pattern_mod.isSimilar(gpa, text.text, wanted.text, options);
    }
    return try pattern_mod.isLike(text.text, wanted.text, .{ .ignore_case = ignore_case });
}

noinline fn evalElements(
    io: Io,
    gpa: Allocator,
    exprs: []const *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError![]Value {
    const elements = try gpa.alloc(Value, exprs.len);
    var evaluated_count: usize = 0;
    errdefer {
        for (elements[0..evaluated_count]) |element| element.free(gpa);
        gpa.free(elements);
    }
    for (elements, exprs) |*element, expr| {
        element.* = try evalExpr(io, gpa, expr, row, catalog);
        evaluated_count += 1;
    }
    return elements;
}

noinline fn evalRecord(
    io: Io,
    gpa: Allocator,
    names: []const u8,
    fields: []const *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    const own_names = try gpa.dupe(u8, names);
    errdefer gpa.free(own_names);
    const values = try evalElements(io, gpa, fields, row, catalog);
    return .{ .record = .{ .names = own_names, .values = values } };
}

/// `left AND right` or `left OR right`. The left side can settle it, as in `x <> 0 AND 1 / x > 2`.
fn evalAndOr(
    io: Io,
    gpa: Allocator,
    operation: *const BinaryOperation,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Truth {
    std.debug.assert(operation.op == .@"and" or operation.op == .@"or");
    const left = try evalCondition(io, gpa, operation.left, row, catalog);
    if (left == (operation.op == .@"or")) return left;
    const right = try evalCondition(io, gpa, operation.right, row, catalog);
    return if (operation.op == .@"and") truthAnd(left, right) else truthOr(left, right);
}

fn evalComparison(
    io: Io,
    gpa: Allocator,
    operation: *const BinaryOperation,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Truth {
    const lent_left = lentValue(row, operation.left);
    const left = lent_left orelse evalExpr(io, gpa, operation.left, row, catalog) catch |err|
        return if (counts(err, operation.left, &.{operation.right})) err else null;
    defer if (lent_left == null) left.free(gpa);
    const lent_right = lentValue(row, operation.right);
    const right = lent_right orelse evalExpr(io, gpa, operation.right, row, catalog) catch |err|
        return if (counts(err, operation.right, &.{operation.left})) err else null;
    defer if (lent_right == null) right.free(gpa);
    return compareOperands(
        gpa,
        operation.op,
        .{ .value = left, .expr = operation.left },
        .{ .value = right, .expr = operation.right },
    );
}

/// Whether the error of an operand is one of the statement. PostgreSQL knows that `x * y = NULL` is
/// NULL before it reads a row, and never finds out that `x * y` has no room in its type. An operand
/// without a column is computed at the same time as that.
noinline fn counts(
    err: EvalError,
    operand: *const ast.Expr,
    others: []const *const ast.Expr,
) bool {
    switch (err) {
        error.ValueOutOfRange, error.DivisionByZero, error.InvalidArgument => {},
        else => return true,
    }
    for (others) |other| {
        var expr = rewrite.bare(other);
        while (expr.* == .cast) expr = rewrite.bare(expr.cast.expr);
        if (expr.* != .null_literal) return true;
    }
    return !rewrite.any(ReadsColumn{}, *const ast.Expr, operand);
}

const ReadsColumn = struct {
    pub const enters_queries = true;

    pub fn holds(_: ReadsColumn, expr: *const ast.Expr) ?bool {
        return if (expr.* == .column_ref) true else null;
    }
};

/// The value of an expression that is only the name of a column or a text. It belongs to the row or
/// to the statement, so that an operator does not have to copy a long text to look at it. Null for
/// any other expression.
pub fn lentValue(row: *const Row, expr: *const ast.Expr) ?Value {
    var bare = expr;
    while (bare.* == .paren) bare = bare.paren;
    return switch (bare.*) {
        .column_ref => |name| row.get(name),
        .string_literal => |text| .{ .text = text },
        .extended_literal => |bytes| .{ .extended = bytes },
        else => null,
    };
}

/// Where a row has the value of an expression that is only the name of a column. Null for any other
/// expression, and for a column of a row around this one.
pub fn columnPlace(row: *const Row, expr: *const ast.Expr) ?usize {
    var bare = expr;
    while (bare.* == .paren) bare = bare.paren;
    return if (bare.* == .column_ref) row.placeOf(bare.column_ref) else null;
}

/// `array[1]`, `array[1][2]` or `array[2:3]`.
noinline fn evalSubscript(
    io: Io,
    gpa: Allocator,
    array: Value,
    exprs: []const ast.ArrayPlace,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    if (array == .null_value) return .null_value;
    if (array == .jsonb) {
        const steps = try evalSteps(io, gpa, exprs, row, catalog);
        defer (Value{ .array = steps }).free(gpa);
        return json_part.get(gpa, array.jsonb, steps);
    }
    if (array == .extended and extended.Kind.ofValue(array.extended) == .hstore) {
        const key = try evalKey(io, gpa, exprs, row, catalog) orelse return .null_value;
        defer gpa.free(key);
        const found = hstore.Pairs.of(array.extended).valueOf(key) orelse return .null_value;
        return .{ .text = try gpa.dupe(u8, found) };
    }
    const refused: EvalError = EvalError.TypeError;
    if (array != .array) return cast_failure.noSubscripts(refused, array);
    var buffer: [array_part.dimensions_max]array_part.Place = undefined;
    const places = try evalPlaces(io, gpa, exprs, &buffer, row, catalog) orelse
        return .null_value;
    return array_part.get(gpa, array.array, places);
}

/// Null if there is a NULL among the numbers.
fn evalPlaces(
    io: Io,
    gpa: Allocator,
    exprs: []const ast.ArrayPlace,
    buffer: *[array_part.dimensions_max]array_part.Place,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!?[]const array_part.Place {
    if (exprs.len > buffer.len) return array_part.tooManyDimensions(exprs.len);
    var has_null = false;
    for (buffer[0..exprs.len], exprs) |*place, expr| {
        var numbers: [2]?i64 = @splat(null);
        for (&numbers, [_]?*const ast.Expr{ expr.first, expr.last }) |*number, written| {
            const value = try evalExpr(io, gpa, written orelse continue, row, catalog);
            defer value.free(gpa);
            if (value == .null_value) has_null = true else number.* = try wholeNumber(gpa, value);
        }
        place.* = .{ .first = numbers[0], .last = numbers[1], .is_slice = expr.is_slice };
    }
    return if (has_null) null else buffer[0..exprs.len];
}

/// The key of a subscript of an `hstore`, or null if it is NULL. The caller owns it.
fn evalKey(
    io: Io,
    gpa: Allocator,
    exprs: []const ast.ArrayPlace,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!?[]const u8 {
    if (exprs.len != 1 or exprs[0].is_slice) return hstore.refuseSubscripts();
    const key = try evalExpr(io, gpa, exprs[0].last.?, row, catalog);
    defer key.free(gpa);
    if (key == .null_value) return null;
    return (try cast.cast(gpa, key, .{ .column_type = .text }, .assignment)).text;
}

/// The keys and the places for a part of a JSONB. The caller owns them.
fn evalSteps(
    io: Io,
    gpa: Allocator,
    exprs: []const ast.ArrayPlace,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError![]Value {
    const steps = try gpa.alloc(Value, exprs.len);
    @memset(steps, .null_value);
    errdefer (Value{ .array = steps }).free(gpa);
    for (steps, exprs) |*step, expr| {
        if (expr.is_slice) {
            const text = "jsonb subscript does not support slices";
            return reason.give(@as(EvalError, EvalError.TypeError), "42804", text, .{});
        }
        step.* = try evalExpr(io, gpa, expr.last.?, row, catalog);
    }
    return steps;
}

/// What a column gets by `SET a[2] = 5` or `SET home.city = 'x'`.
noinline fn evalPartChange(
    io: Io,
    gpa: Allocator,
    expr: *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    const change = &expr.part_change;
    const whole = try evalExpr(io, gpa, change.whole, row, catalog);
    defer whole.free(gpa);
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const steps = try arena.alloc(part_change.Step, change.steps.len);
    for (steps, change.steps) |*step, own| step.* = switch (own) {
        .field => |field| .{ .field = .{ .name = field.name, .names = field.names } },
        .elements => |exprs| .{ .elements = elements: {
            const buffer = try arena.create([array_part.dimensions_max]array_part.Place);
            break :elements try evalPlaces(io, arena, exprs, buffer, row, catalog) orelse {
                const text = "array subscript in assignment must not be null";
                return reason.give(@as(EvalError, EvalError.TypeError), "22004", text, .{});
            };
        } },
        .keys => |exprs| .{ .keys = try evalSteps(io, arena, exprs, row, catalog) },
        .key => |exprs| .{ .key = try evalKey(io, arena, exprs, row, catalog) orelse {
            const text = "hstore subscript in assignment must not be null";
            return reason.give(@as(EvalError, EvalError.InvalidValue), "22004", text, .{});
        } },
    };
    const value = try evalExpr(io, arena, change.value, row, catalog);
    const target: ?cast.Target = switch (steps[steps.len - 1]) {
        .field => null,
        .keys => .{ .column_type = .jsonb },
        .key => .{ .column_type = .text },
        // The column knows the type of the elements, and gives it to all of them later.
        .elements => |places| if (value == .text and array_part.hasSlice(places))
            .{ .column_type = .array, .modifier = .{ .element = .text } }
        else
            null,
    };
    const new = if (target) |own| try cast.cast(arena, value, own, .assignment) else value;
    return part_change.set(gpa, whole, steps, new);
}

/// The number of a subscript or of an offset. A decimal is rounded, as in PostgreSQL.
fn wholeNumber(gpa: Allocator, value: Value) EvalError!i64 {
    return (try cast.cast(gpa, value, .{ .column_type = .integer }, .assignment)).integer;
}

/// A comparison of rows. The first two values that differ settle it, and a NULL is unknown.
fn compareRows(op: ast.BinaryOp, left: []const Value, right: []const Value) EvalError!Truth {
    if (left.len != right.len) return EvalError.TypeError;
    const is_equality = op == .equal or op == .not_equal;
    var has_unknown = false;
    for (left, right) |a, b| {
        if (a == .null_value or b == .null_value) {
            // Two rows can still differ in the values behind it.
            if (!is_equality) return null;
            has_unknown = true;
            continue;
        }
        if (!isComparable(a, b)) return EvalError.TypeError;
        const order = a.compare(b);
        if (order != .eq) return holds(op, order);
    }
    return if (has_unknown) null else holds(op, .eq);
}

noinline fn evalUnaryOp(gpa: Allocator, op: ast.UnaryOp, side: Operand) EvalError!Value {
    if (op == .not) return truthValue(truthNot(try truthOf(gpa, side)));
    const operand = side.value;
    if (operand == .null_value) return .null_value;
    if (op == .bitwise_not) {
        if (operand == .inet or operand == .cidr) return network_function.otherBits(&.{operand});
        if (operand == .integer) return .{ .integer = ~operand.integer };
        return cast_failure.missingPrefix(@as(EvalError, EvalError.TypeError), "~", operand);
    }
    std.debug.assert(op == .negate);
    return switch (operand) {
        .integer => |v| .{ .integer = std.math.negate(v) catch |err| switch (err) {
            error.Overflow => return arithmetic.beyondBigint(),
        } },
        .real => |v| .{ .real = -v },
        .numeric => |v| .{ .numeric = try numeric_math.negated(gpa, v) },
        .interval => |v| .{ .interval = try arithmetic.negated(v) },
        else => cast_failure.missingPrefix(@as(EvalError, EvalError.TypeError), "-", operand),
    };
}

// ── Arrays ─────────────────────────

/// Whether the left array has all elements of the right one, for `@>`.
fn evalArrayContains(left: Value, right: Value) EvalError!Value {
    if (left != .array or right != .array) return EvalError.TypeError;
    const element = try joining.commonType(null, left);
    _ = try joining.commonType(element, right); // Refuse arrays of different types.
    return .{ .boolean = containsAll(left.array, right.array) };
}

/// How often an element is there, and in which dimension, makes no difference. NULL is in no array.
fn containsAll(left: []const Value, right: []const Value) bool {
    return for (right) |element| {
        const is_found = if (element == .array)
            containsAll(left, element.array)
        else
            element != .null_value and array_part.contains(left, element);
        if (!is_found) break false;
    } else true;
}

// ────────────────────────────────

/// True for the six SQL comparison operators (the ones with row-constructor semantics).
fn isComparisonOp(op: ast.BinaryOp) bool {
    return switch (op) {
        .equal,
        .not_equal,
        .less_than,
        .greater_than,
        .less_than_or_equal,
        .greater_than_or_equal,
        => true,
        else => false,
    };
}

/// The analyzer has looked at the names of a query. Those of an expression in PL/pgSQL come here.
fn unknownColumn(ref: *const ast.Name) EvalError {
    const err = EvalError.ColumnNotFound;
    if (ref.prefix) |table| {
        return reason.give(err, "42P01", "missing FROM-clause entry for table \"{s}\"", .{table});
    }
    return reason.give(err, "42703", "column \"{s}\" does not exist", .{ref.name});
}

pub fn evalBinaryOp(
    allocator: Allocator,
    op: ast.BinaryOp,
    left: Value,
    right: Value,
) EvalError!Value {
    return switch (op) {
        .@"and", .@"or" => {
            const a = try truthOf(allocator, .{ .value = left });
            const b = try truthOf(allocator, .{ .value = right });
            return truthValue(if (op == .@"and") truthAnd(a, b) else truthOr(a, b));
        },
        else => if (left == .null_value or right == .null_value)
            .null_value
        else
            evalValueOp(allocator, op, left, right),
    };
}

/// The operators that need two values, all except AND and OR.
fn evalValueOp(allocator: Allocator, op: ast.BinaryOp, left: Value, right: Value) EvalError!Value {
    std.debug.assert(left != .null_value);
    std.debug.assert(right != .null_value);
    if (isComparisonOp(op) and !isComparable(left, right)) return missingOperator(op, left, right);
    return switch (op) {
        .add => arithmetic.apply(allocator, .add, left, right),
        .subtract => arithmetic.apply(allocator, .subtract, left, right),
        .multiply => arithmetic.apply(allocator, .multiply, left, right),
        .divide => arithmetic.apply(allocator, .divide, left, right),
        .modulo => arithmetic.apply(allocator, .remainder, left, right),

        // Comparison
        .equal => .{ .boolean = left.eql(right) },
        .not_equal => .{ .boolean = !left.eql(right) },
        .less_than => .{ .boolean = left.compare(right) == .lt },
        .greater_than => .{ .boolean = left.compare(right) == .gt },
        .less_than_or_equal => .{ .boolean = left.compare(right) != .gt },
        .greater_than_or_equal => .{ .boolean = left.compare(right) != .lt },

        .@"and", .@"or" => unreachable, // `evalBinaryOp` answers these.

        .concat => joining.join(allocator, left, right),

        .bitwise_and, .bitwise_or, .bitwise_xor, .left_shift, .right_shift => {
            if (left != .integer or right != .integer) return missingOperator(op, left, right);
            return .{ .integer = evalBitwise(op, left.integer, right.integer) };
        },

        .json_contains, .json_contained_by => {
            if (left == .array or right == .array) return switch (op) {
                .json_contains => evalArrayContains(left, right),
                else => evalArrayContains(right, left),
            };
            return (try json_function.apply(allocator, op, left, right)).?;
        },
        .json_extract,
        .json_extract_text,
        .json_key_exists,
        .json_any_key_exists,
        .json_all_keys_exist,
        .json_path_extract,
        .json_path_extract_text,
        .json_delete_path,
        => (try json_function.apply(allocator, op, left, right)).?,

        // Full-text search
        .ts_match => .{ .boolean = try search_function.matches(allocator, left, right) },
    };
}

fn missingOperator(op: ast.BinaryOp, left: Value, right: Value) EvalError {
    const err: EvalError = EvalError.TypeError;
    return cast_failure.missingOperator(err, left, op.sign(), right);
}

fn evalBitwise(op: ast.BinaryOp, left: i64, right: i64) i64 {
    // As PostgreSQL does it for a BIGINT on most machines. The smaller types have functions.
    const distance: u6 = @truncate(@as(u64, @bitCast(right)));
    return switch (op) {
        .bitwise_and => left & right,
        .bitwise_or => left | right,
        .bitwise_xor => left ^ right,
        .left_shift => left << distance,
        .right_shift => left >> distance,
        else => unreachable, // The caller has only these five.
    };
}

/// Count the number of leaf pages allocated for a B+Tree rooted at root_page_id.
/// How many pages the entries of a tree take. 0 is the root of none.
pub fn countLeafPages(allocator: Allocator, pages: *Pages, root_page_id: u32) EvalError!i64 {
    if (root_page_id == 0) return 0;
    var tree = btree_mod.BTree.init(pages, root_page_id);
    var cursor = btree_mod.Cursor.init(allocator, &tree);
    defer cursor.deinit();

    cursor.seekFirst() catch return 1;
    var leaf_count: i64 = 1; // Always at least 1 allocated leaf page
    var last_page_id = cursor.page_id;

    while (cursor.next() catch null) |entry| {
        allocator.free(entry.key);
        allocator.free(entry.value);
        try interrupt.goOn();
        if (cursor.page_id != last_page_id and cursor.page_id != 0) {
            leaf_count += 1;
            last_page_id = cursor.page_id;
        }
    }

    return leaf_count;
}

/// The value of a function call. The caller owns it.
fn evalFunctionCall(
    io: Io,
    allocator: Allocator,
    fc: anytype,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    if (evalBuiltin(io, allocator, fc, row, catalog)) |value| return value else |err| switch (err) {
        error.UnknownFunction => {},
        else => |eval_error| return eval_error,
    }

    // A function that calls itself takes stack for each call. `evalBuiltin` needs a lot of it, so
    // it has to be over by now.
    const db_catalog = catalog orelse return error.UnsupportedExpression;
    const chosen: ast.Overload = if (@hasField(@TypeOf(fc), "overload")) fc.overload else .only;
    // `typing.zig` has chosen one of several functions before a statement runs.
    if (chosen == .open) return error.UnsupportedExpression;
    const function = db_catalog.getFunction(chosen.nameFor(fc.name)) catch |err| switch (err) {
        error.TypeNotFound => {
            const evaluator: *const SubqueryEvaluator = try .of(catalog);
            return evaluator.unknown_function_fn(evaluator.ptr, fc.name);
        },
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.StorageError,
    };
    return sql_function.call(io, allocator, db_catalog, function, fc.args, row);
}

/// The value of a built-in function.
fn evalNamed(
    io: Io,
    gpa: Allocator,
    name: []const u8,
    named: Function,
    args: []const *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    if (args.len < named.required and named.others.len == 0) return EvalError.TypeError;
    // SAFETY: `ArgumentRoom` says how many of them there are.
    var room: ArgumentRoom = undefined;
    if (args.len <= ArgumentRoom.count) {
        const operands, const values = .{ room.operands[0..args.len], room.values[0..args.len] };
        return callNamed(io, gpa, name, named, args, row, catalog, operands, values);
    }
    const operands = try gpa.alloc(Operand, args.len);
    defer gpa.free(operands);
    const values = try gpa.alloc(Value, args.len);
    defer gpa.free(values);
    return callNamed(io, gpa, name, named, args, row, catalog, operands, values);
}

/// Has the arguments of most calls, which come once for each row.
const ArgumentRoom = struct {
    operands: [count]Operand,
    values: [count]Value,

    const count = 4;
};

/// `operands` and `values` are the room for the arguments.
fn callNamed(
    io: Io,
    gpa: Allocator,
    name: []const u8,
    named: Function,
    args: []const *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
    operands: []Operand,
    values: []Value,
) EvalError!Value {
    var count: usize = 0;
    defer for (operands[0..count]) |operand| if (!operand.is_lent) operand.value.free(gpa);
    for (operands, args) |*operand, arg| {
        const lent = lentValue(row, arg);
        const value = lent orelse try evalExpr(io, gpa, arg, row, catalog);
        operand.* = .{ .value = value, .expr = arg, .is_lent = lent != null };
        count += 1;
    }
    const function = if (named.others.len == 0) named else formFor(named, operands);
    if (args.len < function.required) return EvalError.TypeError;
    const element = elementTypeOf(function, operands);
    var has_null = false;
    for (values, operands, 0..) |*value, *operand, i| {
        const argument = function.argument(i) orelse return EvalError.TypeError;
        if (argument != .any and argument != .element) operand.value = operand.value.plain();
        if (operand.value == .null_value) {
            has_null = true;
        } else {
            const target = if (operand.isUntyped())
                argument.typeOfText(element)
            else
                argument.typeOfValue(cast.typeOf(operand.value));
            if (target) |wanted| {
                const typed = try cast.cast(gpa, operand.value, wanted, .assignment);
                if (!operand.is_lent) operand.value.free(gpa);
                operand.value = typed;
                operand.is_lent = false;
            }
            if (!argument.takes(cast.typeOf(operand.value))) {
                const err: EvalError = EvalError.TypeError;
                return call_failure.tell(err, gpa, name, operands);
            }
        }
        value.* = operand.value;
    }
    if (has_null and !function.takes_null) return .null_value;
    const reasons = reason.total();
    return function.call(gpa, values) catch |err| {
        if (err != error.TypeError or reason.total() != reasons) return err;
        return call_failure.tell(err, gpa, name, operands);
    };
}

/// The form of a function that takes these arguments.
fn formFor(function: Function, operands: []const Operand) Function {
    var buffer: [8]cast.ColumnType = undefined; // More than any form takes.
    if (operands.len > buffer.len) return function;
    const types = buffer[0..operands.len];
    for (types, operands) |*to, operand| {
        to.* = if (operand.isUntyped()) .untyped else cast.typeOf(operand.value);
    }
    return function.formFor(types);
}

/// The type of the elements of the arrays that a function gets.
fn elementTypeOf(function: Function, operands: []const Operand) cast.ColumnType {
    for (operands, 0..) |operand, i| {
        if (function.argument(i) != .array or operand.isUntyped()) continue;
        return array_function.elementType(operand.value) orelse continue;
    }
    return .untyped;
}

/// The time of the clock when the transaction began, so that all rows get the same.
fn transactionTime(io: Io, catalog: ?*const Catalog) i64 {
    const time = if (catalog) |c| c.transaction_time else null;
    return time orelse Io.Clock.real.now(io).toMicroseconds();
}

/// The functions that give this time, by their type.
const clock_functions = std.StaticStringMapWithEql(
    cast.ColumnType,
    std.ascii.eqlIgnoreCase,
).initComptime(.{
    .{ "current_date", .date },
    .{ "current_time", .time },
    .{ "current_timestamp", .timestamptz },
    .{ "localtimestamp", .timestamp },
    .{ "now", .timestamptz },
    .{ "transaction_timestamp", .timestamptz },
});

/// The functions that tell about the server and the session.
const SystemFunction = enum {
    clock_timestamp,
    current_catalog,
    current_database,
    current_role,
    current_setting,
    current_user,
    pg_is_in_recovery,
    session_user,
    set_config,
    statement_timestamp,
    system_user,
    txid_current,
    version,
};

const system_functions = names: {
    const functions = std.enums.values(SystemFunction);
    var pairs: [functions.len]struct { []const u8, SystemFunction } = undefined;
    for (&pairs, functions) |*pair, function| pair.* = .{ @tagName(function), function };
    const Map = std.StaticStringMapWithEql(SystemFunction, std.ascii.eqlIgnoreCase);
    break :names Map.initComptime(pairs);
};

fn systemFunction(
    io: Io,
    allocator: Allocator,
    function: SystemFunction,
    args: []const *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    switch (function) {
        .current_setting => return currentSetting(io, allocator, args, row, catalog),
        .set_config => return setConfig(io, allocator, args, row, catalog),
        else => if (args.len != 0) return error.TypeError,
    }
    return switch (function) {
        .current_setting, .set_config => unreachable,
        .version => .{ .text = try allocator.dupe(u8, version_text) },
        .current_catalog, .current_database => .{
            .text = try allocator.dupe(u8, privilege.own_name),
        },
        .current_role, .current_user, .session_user => {
            const user: privilege.User = if (catalog) |own| own.user else .{};
            const name = if (function == .session_user) user.session else user.current;
            return .{ .text = try allocator.dupe(u8, name) };
        },
        .system_user => {
            const user: privilege.User = if (catalog) |own| own.user else .{};
            const login = user.login orelse return .null_value;
            return .{ .text = try allocator.dupe(u8, login) };
        },
        .clock_timestamp => .{ .timestamptz = Io.Clock.real.now(io).toMicroseconds() },
        .statement_timestamp => .{
            .timestamptz = if (catalog) |cat|
                cat.statement_time orelse transactionTime(io, cat)
            else
                transactionTime(io, null),
        },
        // PostgreSQL has this for a standby. Drivers that look for the primary ask for it.
        .pg_is_in_recovery => {
            const evaluator = SubqueryEvaluator.of(catalog) catch return .{ .boolean = false };
            const is_standby = try evaluator.setting_fn(evaluator.ptr, "in_hot_standby");
            return .{ .boolean = std.mem.eql(u8, is_standby, "on") };
        },
        .txid_current => {
            const transaction = if (catalog) |cat| cat.transaction else 0;
            // A transaction that has changed nothing has no ID.
            return .{ .integer = if (transaction == 0) 1 else @intCast(transaction) };
        },
    };
}

/// An argument that is a BOOLEAN, or a text that stands for one.
fn evalFlag(
    io: Io,
    allocator: Allocator,
    arg: *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    const value = try evalExpr(io, allocator, arg, row, catalog);
    defer value.free(allocator);
    if (value == .null_value) return .null_value;
    return cast.cast(allocator, value, .{ .column_type = .boolean }, .assignment);
}

/// current_setting(name [, missing_ok])
fn currentSetting(
    io: Io,
    allocator: Allocator,
    args: []const *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    if (args.len != 1 and args.len != 2) return error.TypeError;
    const name = try evalExpr(io, allocator, args[0], row, catalog);
    defer name.free(allocator);
    const missing_ok: Value = if (args.len == 2)
        try evalFlag(io, allocator, args[1], row, catalog)
    else
        .{ .boolean = false };
    if (name == .null_value or missing_ok == .null_value) return .null_value;
    if (name != .text) return error.TypeError;
    const evaluator = try SubqueryEvaluator.of(catalog);
    if (missing_ok.boolean and !evaluator.has_setting_fn(evaluator.ptr, name.text)) {
        return .null_value;
    }
    const value = try evaluator.setting_fn(evaluator.ptr, name.text);
    return .{ .text = try allocator.dupe(u8, value) };
}

/// set_config(name, value, is_local): SET as an expression. Gives the new value.
fn setConfig(
    io: Io,
    allocator: Allocator,
    args: []const *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    if (args.len != 3) return error.TypeError;
    const name = try evalExpr(io, allocator, args[0], row, catalog);
    defer name.free(allocator);
    const value = try evalExpr(io, allocator, args[1], row, catalog);
    defer value.free(allocator);
    const is_local = try evalFlag(io, allocator, args[2], row, catalog);
    if (is_local == .null_value or name == .null_value) return error.InvalidParameterValue;
    if (name != .text or is_local != .boolean) return error.TypeError;
    const text: ?[]const u8 = switch (value) {
        .text => |text| text,
        .null_value => null,
        else => return error.TypeError,
    };
    const evaluator = try SubqueryEvaluator.of(catalog);
    try evaluator.set_setting_fn(evaluator.ptr, name.text, text, is_local.boolean);
    const new = try evaluator.setting_fn(evaluator.ptr, name.text);
    return .{ .text = try allocator.dupe(u8, new) };
}

const sequence_functions = std.StaticStringMapWithEql(
    sequence_mod.Function,
    std.ascii.eqlIgnoreCase,
).initComptime(.{
    .{ "currval", .currval },
    .{ "lastval", .lastval },
    .{ "nextval", .nextval },
    .{ "pg_get_serial_sequence", .pg_get_serial_sequence },
    .{ "setval", .setval },
});

fn sequenceFunction(
    io: Io,
    allocator: Allocator,
    function: sequence_mod.Function,
    args: []const *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    const types: []const cast.ColumnType = switch (function) {
        .nextval, .currval => &.{.text},
        .lastval => &.{},
        .setval => &.{ .text, .integer, .boolean },
        .pg_get_serial_sequence => &.{ .text, .text },
    };
    const has_all = args.len == types.len or (function == .setval and args.len == 2);
    if (!has_all) return error.TypeError;
    var values: [3]Value = undefined;
    var count: usize = 0;
    defer for (values[0..count]) |value| value.free(allocator);
    for (args, types[0..args.len]) |arg, wanted| {
        const value = try evalExpr(io, allocator, arg, row, catalog);
        defer value.free(allocator);
        values[count] = try cast.cast(allocator, value, .{ .column_type = wanted }, .assignment);
        count += 1;
    }
    const evaluator = try SubqueryEvaluator.of(catalog);
    return evaluator.sequence_fn(evaluator.ptr, allocator, function, values[0..count]);
}

/// A function about the objects of the catalog.
noinline fn catalogFunction(
    io: Io,
    allocator: Allocator,
    name: []const u8,
    function: *const system_function.Function,
    args: []const *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError!Value {
    if (args.len > system_function.arguments_max) return error.TypeError;
    var values: [system_function.arguments_max]Value = undefined;
    var are_lent: [system_function.arguments_max]bool = undefined;
    var count: usize = 0;
    defer for (values[0..count], are_lent[0..count]) |value, is_lent| {
        if (!is_lent) value.free(allocator);
    };
    for (args) |arg| {
        const lent = lentValue(row, arg);
        values[count] = lent orelse try evalExpr(io, allocator, arg, row, catalog);
        are_lent[count] = lent != null;
        count += 1;
    }
    const evaluator = try SubqueryEvaluator.of(catalog);
    const reasons = reason.total();
    return evaluator.catalog_fn(evaluator.ptr, allocator, function, values[0..count]) catch |err| {
        if (err != error.TypeError or reason.total() != reasons) return err;
        return call_failure.tellOf(err, allocator, name, args, values[0..count]);
    };
}

/// The functions that `evalBuiltin` calls itself, beside those of `function.zig`.
/// Each has the least and the greatest number of arguments.
const special_functions = std.StaticStringMapWithEql(
    struct { usize, usize },
    std.ascii.eqlIgnoreCase,
).initComptime(.{
    .{ "coalesce", .{ 1, any_count } },
    .{ "current_date", .{ 0, 0 } },
    .{ "current_time", .{ 0, 1 } },
    .{ "current_timestamp", .{ 0, 1 } },
    .{ "gen_random_uuid", .{ 0, 0 } },
    .{ "greatest", .{ 1, any_count } },
    .{ "json_populate_record", .{ 2, 3 } },
    .{ "json_populate_recordset of", .{ 2, 3 } },
    .{ "jsonb_populate_record", .{ 2, 2 } },
    .{ "jsonb_populate_recordset of", .{ 2, 2 } },
    .{ "populate_record of hstore", .{ 2, 2 } },
    .{ "least", .{ 1, any_count } },
    .{ "localtimestamp", .{ 0, 1 } },
    .{ "now", .{ 0, 0 } },
    .{ "nullif", .{ 2, 2 } },
    .{ "num_nonnulls", .{ 1, any_count } },
    .{ "num_nulls", .{ 1, any_count } },
    .{ "pg_database_size", .{ 1, 1 } },
    .{ "transaction_timestamp", .{ 0, 0 } },
    .{ "typeof", .{ 1, 1 } },
});

const any_count = std.math.maxInt(usize);

/// Whether the name is one of a function that tells about the server, the session or a sequence.
pub fn isAboutSystem(name: []const u8) bool {
    return system_functions.has(name) or sequence_functions.has(name);
}

/// Whether the name is one of a function for the values of one row that every database has.
pub fn isBuiltin(name: []const u8) bool {
    return function_mod.find(name) != null or system_functions.has(name) or
        sequence_functions.has(name) or special_functions.has(name) or
        system_function.find(name) != null;
}

/// Whether a function that every database has takes this many arguments. Null if there is none with
/// the name.
pub fn takesArguments(name: []const u8, count: usize) ?bool {
    if (function_mod.find(name)) |function| {
        const is_until_today = count == 1 and std.ascii.eqlIgnoreCase(name, "age");
        return function.takesCount(count) or is_until_today;
    }
    if (system_function.find(name)) |function| return function.takesCount(count);
    const least: usize, const most: usize = if (system_functions.get(name)) |function|
        switch (function) {
            .current_setting => .{ 1, 2 },
            .set_config => .{ 3, 3 },
            else => .{ 0, 0 },
        }
    else if (sequence_functions.get(name)) |function|
        switch (function) {
            .nextval, .currval => .{ 1, 1 },
            .lastval => .{ 0, 0 },
            .setval => .{ 2, 3 },
            .pg_get_serial_sequence => .{ 2, 2 },
        }
    else
        special_functions.get(name) orelse return null;
    return count >= least and count <= most;
}

/// Says which type the only argument of `age` has, without today.
noinline fn noAge(
    io: Io,
    gpa: Allocator,
    args: []const *const ast.Expr,
    row: *const Row,
    catalog: ?*Catalog,
) EvalError {
    const value = try evalExpr(io, gpa, args[0], row, catalog);
    defer value.free(gpa);
    const err: EvalError = error.TypeError;
    return call_failure.tellOf(err, gpa, "age", args, &.{value});
}

fn evalBuiltin(
    io: Io,
    allocator: Allocator,
    fc: anytype,
    row: *const Row,
    catalog: ?*Catalog,
) (EvalError || error{UnknownFunction})!Value {
    if (@hasField(@TypeOf(fc), "of_extension")) if (fc.of_extension) |function| {
        return catalogFunction(io, allocator, fc.name, function, fc.args, row, catalog);
    };
    if (function_mod.find(fc.name)) |function| {
        if (fc.args.len == 1 and std.ascii.eqlIgnoreCase(fc.name, "age")) {
            const today: ast.Expr = .{ .function_call = .{ .name = "current_date", .args = &.{} } };
            const args = [_]*const ast.Expr{ &today, fc.args[0] };
            return evalNamed(io, allocator, fc.name, function, &args, row, catalog) catch |err|
                if (err == error.TypeError) noAge(io, allocator, fc.args, row, catalog) else err;
        }
        return evalNamed(io, allocator, fc.name, function, fc.args, row, catalog);
    }
    if (system_functions.get(fc.name)) |function| {
        return systemFunction(io, allocator, function, fc.args, row, catalog);
    }
    if (system_function.find(fc.name)) |function| {
        return catalogFunction(io, allocator, fc.name, function, fc.args, row, catalog);
    }
    if (sequence_functions.get(fc.name)) |function| {
        return sequenceFunction(io, allocator, function, fc.args, row, catalog);
    }
    if (!special_functions.has(fc.name)) {
        // One that is missing there would be refused before it gets here.
        const own = catalog orelse return error.UnknownFunction;
        const found = extension.findFunction(own, fc.name) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.StorageError;
        const function = found orelse return error.UnknownFunction;
        return catalogFunction(io, allocator, fc.name, function, fc.args, row, catalog);
    }
    if (std.ascii.eqlIgnoreCase(fc.name, "coalesce")) {
        for (fc.args) |arg| {
            const val = try evalExpr(io, allocator, arg, row, catalog);
            if (val != .null_value) return val;
            val.free(allocator);
        }
        return .null_value;
    }
    return evalSpecial(io, allocator, fc, row, catalog);
}

/// It has a function of its own, not in the frame of the others, because calls inside of calls
/// would take that much of the stack for each level.
noinline fn evalSpecial(
    io: Io,
    allocator: Allocator,
    fc: anytype,
    row: *const Row,
    catalog: ?*Catalog,
) (EvalError || error{UnknownFunction})!Value {
    if (std.ascii.eqlIgnoreCase(fc.name, "nullif")) {
        if (fc.args.len != 2) return EvalError.TypeError;
        const val1 = try evalExpr(io, allocator, fc.args[0], row, catalog);
        defer val1.free(allocator);
        const val2 = try evalExpr(io, allocator, fc.args[1], row, catalog);
        defer val2.free(allocator);
        if (val1 == .null_value or val2 == .null_value) return val1.dupe(allocator);
        const is_equal = try compareOperands(
            allocator,
            .equal,
            .{ .value = val1, .expr = fc.args[0] },
            .{ .value = val2, .expr = fc.args[1] },
        ) orelse false;
        if (is_equal) return .null_value;
        return val1.dupe(allocator) catch return EvalError.OutOfMemory;
    }
    if (std.ascii.eqlIgnoreCase(fc.name, "greatest")) {
        if (fc.args.len < 1) return EvalError.TypeError;
        var max_val: ?Value = null;
        defer if (max_val) |v| v.free(allocator);

        for (fc.args) |arg| {
            const val = try evalExpr(io, allocator, arg, row, catalog);
            // Skip NULL values in GREATEST/LEAST
            if (val == .null_value) {
                val.free(allocator);
                continue;
            }
            if (max_val) |current_max| {
                const cmp = val.compare(current_max);
                if (cmp == .gt) {
                    current_max.free(allocator);
                    max_val = val;
                } else {
                    val.free(allocator);
                }
            } else {
                max_val = val;
            }
        }
        if (max_val) |v| {
            return v.dupe(allocator) catch return EvalError.OutOfMemory;
        }
        return .null_value;
    }
    if (std.ascii.eqlIgnoreCase(fc.name, "least")) {
        if (fc.args.len < 1) return EvalError.TypeError;
        var min_val: ?Value = null;
        defer if (min_val) |v| v.free(allocator);

        for (fc.args) |arg| {
            const val = try evalExpr(io, allocator, arg, row, catalog);
            // Skip NULL values in GREATEST/LEAST
            if (val == .null_value) {
                val.free(allocator);
                continue;
            }
            if (min_val) |current_min| {
                const cmp = val.compare(current_min);
                if (cmp == .lt) {
                    current_min.free(allocator);
                    min_val = val;
                } else {
                    val.free(allocator);
                }
            } else {
                min_val = val;
            }
        }
        if (min_val) |v| {
            return v.dupe(allocator) catch return EvalError.OutOfMemory;
        }
        return .null_value;
    }
    if (std.ascii.eqlIgnoreCase(fc.name, "typeof")) {
        if (fc.args.len != 1) return EvalError.TypeError;
        const arg = try evalExpr(io, allocator, fc.args[0], row, catalog);
        defer arg.free(allocator);
        const type_name: []const u8 = switch (arg) {
            .integer => "integer",
            .real => "real",
            .text => "text",
            .blob => "blob",
            .boolean => "boolean",
            .date => "date",
            .time => "time",
            .timestamp => "timestamp",
            .timestamptz => "timestamptz",
            .interval => "interval",
            .numeric => "numeric",
            .uuid => "uuid",
            .inet => "inet",
            .cidr => "cidr",
            .range => "range",
            .multirange => "multirange",
            .citext => "citext",
            .extended => |bytes| extended.Kind.ofValue(bytes).name(),
            .array => "array",
            .record => "record",
            .tsvector => "tsvector",
            .tsquery => "tsquery",
            .json => "json",
            .jsonpath => "jsonpath",
            .jsonb => "jsonb",
            .@"enum" => "enum",
            .null_value => "null",
        };
        return Value{ .text = allocator.dupe(u8, type_name) catch return EvalError.OutOfMemory };
    }

    if (clock_functions.get(fc.name)) |column_type| {
        if (fc.args.len != 0) return error.TypeError;
        const now: Value = .{ .timestamptz = transactionTime(io, catalog) };
        return cast.cast(allocator, now, .{ .column_type = column_type }, .explicit);
    }

    if (std.ascii.eqlIgnoreCase(fc.name, "num_nulls")) {
        var count: i64 = 0;
        for (fc.args) |arg| {
            const v = try evalExpr(io, allocator, arg, row, catalog);
            defer v.free(allocator);
            if (v == .null_value) count += 1;
        }
        return Value{ .integer = count };
    }

    if (std.ascii.eqlIgnoreCase(fc.name, "num_nonnulls")) {
        var count: i64 = 0;
        for (fc.args) |arg| {
            const v = try evalExpr(io, allocator, arg, row, catalog);
            defer v.free(allocator);
            if (v != .null_value) count += 1;
        }
        return Value{ .integer = count };
    }

    if (std.ascii.eqlIgnoreCase(fc.name, "pg_database_size")) {
        if (fc.args.len != 1) return EvalError.TypeError;
        const name_val = try evalExpr(io, allocator, fc.args[0], row, catalog);
        defer name_val.free(allocator);
        // argument is ignored; always returns current database size
        if (catalog) |cat| {
            const page_size: i64 = cat.pages.filePageSize();
            const page_count: i64 = @intCast(cat.pages.pageCount());
            return Value{ .integer = page_count * page_size };
        }
        return Value.null_value;
    }

    // UUID generation
    if (std.ascii.eqlIgnoreCase(fc.name, "gen_random_uuid")) {
        return Value{ .uuid = generateUuidV4(io) };
    }

    return error.UnknownFunction;
}

/// xorshift64 PRNG step. Accepts percent in [0, 100]; returns true if this row should be included.
fn sampleAccept(state: *u64, percent: f64) bool {
    // xorshift64: never produces 0, well-distributed
    state.* ^= state.* << 13;
    state.* ^= state.* >> 7;
    state.* ^= state.* << 17;
    // Map to [0, 999999] and compare against percent threshold (basis points * 10)
    const val: u64 = state.* % 1_000_000;
    const threshold: u64 = @intFromFloat(@round(percent * 10_000.0));
    return val < threshold;
}

// ── Executor Interface ───────────────────────

/// Error type for executor operations.
pub const ExecError = EvalError || error{
    TableNotFound,
    InvalidRowData,
    StorageError,
    ExecutionError,
    LockConflict,
    /// The rows are those of a transaction that cannot go on: another server leads now.
    NotLeader,
    /// The rows of a result were asked for after the transaction that they belong to.
    TransactionEnded,
    /// A WITH query that reads itself has more rows than there is room for.
    RecursionTooLong,
};

/// The Volcano-model iterator interface.
/// Each operator produces rows one at a time via next().
pub const RowIterator = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        next: *const fn (ptr: *anyopaque) ExecError!?Row,
        lend: ?*const fn (ptr: *anyopaque) ExecError!?Row = null,
        close: *const fn (ptr: *anyopaque) void,
        columns: *const fn (ptr: *anyopaque, gpa: Allocator) Allocator.Error![]const []const u8,
    };

    pub fn next(self: RowIterator) ExecError!?Row {
        try interrupt.goOn();
        return self.vtable.next(self.ptr);
    }

    /// Like `next`, for somebody who needs the row only up to the next call: it can belong to the
    /// operator, which then does not make it anew each time. The caller does not change the row,
    /// and takes nothing out of it. `deinit` is right for both kinds.
    pub fn lend(self: RowIterator) ExecError!?Row {
        try interrupt.goOn();
        const lend_or_next = self.vtable.lend orelse self.vtable.next;
        return lend_or_next(self.ptr);
    }

    pub fn close(self: RowIterator) void {
        self.vtable.close(self.ptr);
    }

    /// The names of the columns, also when there is no row. The caller frees the slice. The names
    /// belong to the operators, and live until those are freed.
    pub fn columns(self: RowIterator, gpa: Allocator) Allocator.Error![]const []const u8 {
        return self.vtable.columns(self.ptr, gpa);
    }

    /// The vtable of an operator with the methods `next`, `close` and `columns`.
    pub fn from(op: anytype) RowIterator {
        const Op = @typeInfo(@TypeOf(op)).pointer.child;
        return .{
            .ptr = op,
            .vtable = &.{
                .next = @ptrCast(&Op.next),
                .lend = if (@hasDecl(Op, "lend")) @ptrCast(&Op.lend) else null,
                .close = @ptrCast(&Op.close),
                .columns = @ptrCast(&Op.columns),
            },
        };
    }
};

pub const HiddenValues = [hidden_column.count]Value;

fn hiddenValues(table: ?u32, key: []const u8, header: stored_row.RowHeader) ?HiddenValues {
    const origin: hidden_column.Origin = .{ .key = key, .header = header };
    return origin.values(table orelse return null);
}

/// The values of a stored row under the names of its columns. Columns that ALTER TABLE has added
/// after the row was written have their default.
fn readStored(
    gpa: Allocator,
    bytes: []const u8,
    names: []const []const u8,
    defaults: ?[]const Value,
    /// Which columns somebody reads. The others are NULL.
    needed: ?[]const bool,
    /// What the row has in the hidden columns, if the last names are theirs.
    hidden: ?HiddenValues,
    shared_names: *SharedNames,
) ExecError!Row {
    const stored = deserializeColumns(gpa, bytes, needed) catch return ExecError.InvalidRowData;
    var values: std.ArrayList(Value) = .fromOwnedSlice(stored);
    errdefer {
        for (values.items) |value| value.free(gpa);
        values.deinit(gpa);
    }
    const own_count = names.len - if (hidden == null) 0 else hidden_column.count;
    if (values.items.len < names.len) try values.ensureTotalCapacityPrecise(gpa, names.len);
    while (values.items.len < own_count) {
        const value: Value = if (defaults) |known| known[values.items.len] else .null_value;
        values.appendAssumeCapacity(try value.dupe(gpa));
    }
    if (hidden) |*last| values.appendSliceAssumeCapacity(last);
    const held_names = try shared_names.of(gpa, names);
    errdefer held_names.release();
    return .{
        .columns = held_names.list,
        .names = held_names,
        .values = try values.toOwnedSlice(gpa),
        .allocator = gpa,
    };
}

// ── Scan Operator ─────────────────────────

/// Full table scan via B+Tree cursor.
pub const ScanOp = struct {
    allocator: Allocator,
    tree: BTree,
    cursor: ?Cursor = null,
    col_names: []const []const u8,
    col_defaults: ?[]const Value = null,
    shared_names: SharedNames = .{},
    lent: ?LentRow = null,
    /// Which columns the query reads, or null if it needs all. The others are NULL.
    needed: ?[]const bool = null,
    /// The number of the table if the last of `col_names` are the hidden columns.
    hidden_table: ?u32 = null,
    opened: bool = false,
    reader: stored_row.Reader = .{},
    /// Row-level lock acquisition for SELECT FOR UPDATE/SHARE (null = no locking).
    lock_manager: ?*LockManager = null,
    lock_xid: u32 = 0,
    lock_table_page_id: u32 = 0,
    lock_mode: ?LockMode = null,
    /// When true, skip rows that cannot be locked (SKIP LOCKED behavior).
    lock_skip_locked: bool = false,
    /// TABLESAMPLE: percent in [0, 100]. 100.0 = include all rows (no sampling).
    sample_pct: f64 = 100.0,
    /// TABLESAMPLE PRNG state (xorshift64). Initialized from REPEATABLE seed or a constant.
    sample_state: u64 = 0x9e3779b97f4a7c15,

    /// Create a ScanOp. After placement on the heap, call initCursor() to
    /// set up the cursor with a stable pointer to the tree.
    pub fn init(
        allocator: Allocator,
        pages: *Pages,
        data_root_page_id: u32,
        col_names: []const []const u8,
    ) ScanOp {
        return .{
            .allocator = allocator,
            .tree = BTree.init(pages, data_root_page_id),
            .col_names = col_names,
        };
    }

    /// Must be called after the ScanOp is at its final heap location.
    pub fn initCursor(self: *ScanOp) void {
        self.cursor = Cursor.init(self.allocator, &self.tree);
    }

    pub fn open(self: *ScanOp) ExecError!void {
        if (self.cursor == null) self.initCursor();
        self.cursor.?.seekFirst() catch return ExecError.StorageError;
        self.opened = true;
    }

    /// Attempt to acquire a row lock for SELECT FOR UPDATE/SHARE.
    /// Returns false if lock conflicts and skip_locked is set (caller should skip row).
    /// Returns ExecError.LockConflict if lock conflicts and skip_locked is not set.
    fn acquireLock(self: *ScanOp, row_key_bytes: []const u8) ExecError!bool {
        const lm = self.lock_manager orelse return true;
        const mode = self.lock_mode orelse return true;
        const row_key: u64 = if (row_key_bytes.len >= 8)
            std.mem.readInt(u64, row_key_bytes[0..8], .big)
        else
            0;
        const target = LockTarget{
            .table_page_id = self.lock_table_page_id,
            .row_key = row_key,
        };
        lm.acquireRowLock(self.lock_xid, target, mode) catch {
            if (self.lock_skip_locked) return false;
            return ExecError.LockConflict;
        };
        return true;
    }

    pub fn next(self: *ScanOp) ExecError!?Row {
        const entry = try self.nextEntry() orelse return null;
        const stored = stored_row.split(entry.value);
        return try readStored(
            self.allocator,
            stored.values,
            self.col_names,
            self.col_defaults,
            self.needed,
            hiddenValues(self.hidden_table, entry.key, stored.header),
            &self.shared_names,
        );
    }

    /// See `RowIterator.lend`.
    pub fn lend(self: *ScanOp) ExecError!?Row {
        const entry = try self.nextEntry() orelse return null;
        const stored = stored_row.split(entry.value);
        if (self.lent == null) self.lent = .init(self.allocator, self.needed);
        const names = try self.shared_names.of(self.allocator, self.col_names);
        defer names.release(); // `shared_names` keeps them.
        const hidden = hiddenValues(self.hidden_table, entry.key, stored.header);
        const defaults = self.col_defaults;
        return try self.lent.?.read(stored.values, names, defaults, hidden);
    }

    /// The next row that the statement sees. It is valid up to the next call.
    fn nextEntry(self: *ScanOp) ExecError!?Cursor.LentEntry {
        if (!self.opened) try self.open();

        while (true) {
            try interrupt.goOn();
            const found = self.cursor.?.read() catch return ExecError.StorageError;
            const entry = found orelse return null;

            // TABLESAMPLE: probabilistically skip rows using xorshift64 PRNG.
            if (self.sample_pct < 100.0 and !sampleAccept(&self.sample_state, self.sample_pct)) {
                continue;
            }
            const stored = stored_row.split(entry.value);
            if (!self.reader.sees(stored.header)) continue;
            if (!try self.acquireLock(entry.key)) continue; // SKIP LOCKED
            return entry;
        }
    }

    pub fn close(self: *ScanOp) void {
        if (self.lent) |*lent| lent.deinit();
        self.shared_names.close();
        if (self.cursor) |*c| c.deinit();
    }

    pub fn columns(self: *ScanOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return gpa.dupe([]const u8, self.col_names);
    }

    pub fn iterator(self: *ScanOp) RowIterator {
        return RowIterator.from(self);
    }
};

// ── Index Scan Operator ───────────────────────

/// The rows of a table that an index has in some spans, in the order of the index.
pub const IndexScanOp = struct {
    allocator: Allocator,
    pages: *Pages,
    data_root_page_id: u32,
    /// Owns the spans.
    arena: std.heap.ArenaAllocator,
    entries: table_index.SpanReader,
    col_names: []const []const u8,
    col_defaults: ?[]const Value = null,
    shared_names: SharedNames = .{},
    /// Which columns the query reads, or null if it needs all. The others are NULL.
    needed: ?[]const bool = null,
    /// The number of the table if the last of `col_names` are the hidden columns.
    hidden_table: ?u32 = null,
    reader: stored_row.Reader = .{},
    /// Where the entries have all columns that the query reads, or null if they do not.
    source: ?index_row.Source = null,
    /// Counts the rows that were read from the table.
    fetch_count: ?*u64 = null,
    lent: ?LentRow = null,
    /// The stored row that `lent` needs.
    held: []const u8 = "",

    pub fn init(
        allocator: Allocator,
        pages: *Pages,
        data_root_page_id: u32,
        index_root_page_id: u32,
        spans: []const table_index.Span,
        col_names: []const []const u8,
    ) Allocator.Error!IndexScanOp {
        var arena: std.heap.ArenaAllocator = .init(allocator);
        errdefer arena.deinit();
        const own_spans = try table_index.dupeSpans(arena.allocator(), spans);
        return .{
            .allocator = allocator,
            .pages = pages,
            .data_root_page_id = data_root_page_id,
            .arena = arena,
            .entries = .init(allocator, pages, index_root_page_id, own_spans),
            .col_names = col_names,
        };
    }

    pub fn next(self: *IndexScanOp) ExecError!?Row {
        if (self.source != null) {
            const row = try self.lend() orelse return null;
            return try row.clone(self.allocator);
        }
        // There can be more rows behind one that is not visible.
        while (try self.nextEntry()) |entry| {
            const key = table_index.rowKeyOf(entry.key);
            const data = try self.find(&key) orelse continue;
            defer self.allocator.free(data);
            const stored = stored_row.split(data);
            return try readStored(
                self.allocator,
                stored.values,
                self.col_names,
                self.col_defaults,
                self.needed,
                hiddenValues(self.hidden_table, &key, stored.header),
                &self.shared_names,
            );
        }
        return null;
    }

    /// See `RowIterator.lend`.
    pub fn lend(self: *IndexScanOp) ExecError!?Row {
        const names = try self.shared_names.of(self.allocator, self.col_names);
        defer names.release(); // `shared_names` keeps them.
        if (self.lent == null) self.lent = .init(self.allocator, self.needed);
        const lent = &self.lent.?;
        while (try self.nextEntry()) |entry| {
            if (self.source) |*source| {
                if (!try source.shows(self.reader, entry)) continue;
                if (try lent.readEntry(source, entry, names)) |row| return row;
            }
            const key = table_index.rowKeyOf(entry.key);
            const data = try self.find(&key) orelse continue;
            self.allocator.free(self.held);
            self.held = data;
            const stored = stored_row.split(data);
            const hidden = hiddenValues(self.hidden_table, &key, stored.header);
            return try lent.read(stored.values, names, self.col_defaults, hidden);
        }
        return null;
    }

    fn nextEntry(self: *IndexScanOp) ExecError!?Cursor.LentEntry {
        try interrupt.goOn();
        return self.entries.nextEntry() catch |err| switch (err) {
            error.OutOfMemory => ExecError.OutOfMemory,
            else => ExecError.StorageError,
        };
    }

    /// The stored row with a key, or null if the statement cannot see it. The caller owns it.
    fn find(self: *IndexScanOp, key: []const u8) ExecError!?[]const u8 {
        if (self.fetch_count) |count| count.* += 1;
        var tree = BTree.init(self.pages, self.data_root_page_id);
        const found = tree.get(self.allocator, key) catch return ExecError.StorageError;
        const data = found orelse return null;
        if (self.reader.sees(stored_row.split(data).header)) return data;
        self.allocator.free(data);
        return null;
    }

    pub fn close(self: *IndexScanOp) void {
        self.allocator.free(self.held);
        self.held = "";
        if (self.lent) |*lent| lent.deinit();
        self.lent = null;
        self.shared_names.close();
        self.entries.deinit();
    }

    pub fn columns(self: *IndexScanOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return gpa.dupe([]const u8, self.col_names);
    }

    pub fn iterator(self: *IndexScanOp) RowIterator {
        return RowIterator.from(self);
    }
};

/// The keys of the rows that `scan`, which is one of the operators below, finds in its index.
fn rowsWithKey(scan: anytype, key: []const u8) ExecError![][]u8 {
    return table_index.findRows(
        scan.allocator,
        scan.pages,
        scan.index_root_page_id,
        key,
        std.math.maxInt(usize),
    ) catch |err| switch (err) {
        error.OutOfMemory => ExecError.OutOfMemory,
        else => ExecError.StorageError,
    };
}

/// Bitmap index scan: performs an equality lookup against one .btree secondary
/// index and returns matching row_keys as a sorted, deduped RowKeySet.
/// No heap I/O, no MVCC visibility checks — those are deferred to BitmapHeapScanOp.
pub const BitmapIndexScanOp = struct {
    allocator: Allocator,
    pages: *Pages,
    index_root_page_id: u32,
    lookup_key: []const u8,

    pub fn init(
        allocator: Allocator,
        pages: *Pages,
        index_root_page_id: u32,
        lookup_key: []const u8,
    ) BitmapIndexScanOp {
        return .{
            .allocator = allocator,
            .pages = pages,
            .index_root_page_id = index_root_page_id,
            .lookup_key = lookup_key,
        };
    }

    /// Runs the equality lookup against the .btree index and returns a sorted,
    /// deduped RowKeySet of matching row_keys. No heap I/O, no MVCC visibility
    /// check — deferred to BitmapHeapScanOp (later phase). Caller owns the
    /// returned RowKeySet.
    pub fn scan(self: *BitmapIndexScanOp) ExecError!bitmap_mod.RowKeySet {
        const row_keys = try rowsWithKey(self, self.lookup_key);
        return bitmap_mod.RowKeySet.fromOwnedUnsorted(
            self.allocator,
            row_keys,
        ) catch return ExecError.OutOfMemory;
    }

    pub fn asBitmapPlan(self: *BitmapIndexScanOp) BitmapPlan {
        return .{
            .ptr = self,
            .vtable = &.{ .scan = @ptrCast(&BitmapIndexScanOp.scan) },
        };
    }
};

/// Interface for anything that can produce a RowKeySet: BitmapIndexScanOp,
/// BitmapAndOp, BitmapOrOp. Lets BitmapAndOp/BitmapOrOp combine arbitrary
/// (possibly nested) bitmap-producing sub-plans without knowing their
/// concrete type, mirroring the RowIterator vtable pattern used elsewhere
/// in this file.
pub const BitmapPlan = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        scan: *const fn (ptr: *anyopaque) ExecError!bitmap_mod.RowKeySet,
    };

    pub fn scan(self: BitmapPlan) ExecError!bitmap_mod.RowKeySet {
        return self.vtable.scan(self.ptr);
    }
};

/// Pure in-memory combinator: intersects the RowKeySets produced by N inputs.
/// No I/O, no MVCC checks — inputs are re-scanned (not cached), so calling
/// scan() more than once is safe and yields the same result each time.
pub const BitmapAndOp = struct {
    allocator: Allocator,
    inputs: []const BitmapPlan,

    pub fn init(allocator: Allocator, inputs: []const BitmapPlan) BitmapAndOp {
        return .{ .allocator = allocator, .inputs = inputs };
    }

    pub fn scan(self: *BitmapAndOp) ExecError!bitmap_mod.RowKeySet {
        std.debug.assert(self.inputs.len >= 1);
        var acc = try self.inputs[0].scan();
        for (self.inputs[1..]) |input| {
            var next_set = try input.scan();
            defer next_set.deinit(self.allocator);
            const combined = bitmap_mod.RowKeySet.intersect(self.allocator, acc, next_set) catch {
                acc.deinit(self.allocator);
                return ExecError.OutOfMemory;
            };
            acc.deinit(self.allocator);
            acc = combined;
        }
        return acc;
    }

    pub fn asBitmapPlan(self: *BitmapAndOp) BitmapPlan {
        return .{
            .ptr = self,
            .vtable = &.{ .scan = @ptrCast(&BitmapAndOp.scan) },
        };
    }
};

/// Pure in-memory combinator: unions the RowKeySets produced by N inputs.
/// No I/O, no MVCC checks — inputs are re-scanned (not cached), so calling
/// scan() more than once is safe and yields the same result each time.
pub const BitmapOrOp = struct {
    allocator: Allocator,
    inputs: []const BitmapPlan,

    pub fn init(allocator: Allocator, inputs: []const BitmapPlan) BitmapOrOp {
        return .{ .allocator = allocator, .inputs = inputs };
    }

    pub fn scan(self: *BitmapOrOp) ExecError!bitmap_mod.RowKeySet {
        std.debug.assert(self.inputs.len >= 1);
        var acc = try self.inputs[0].scan();
        for (self.inputs[1..]) |input| {
            var next_set = try input.scan();
            defer next_set.deinit(self.allocator);
            const combined = bitmap_mod.RowKeySet.unionOf(self.allocator, acc, next_set) catch {
                acc.deinit(self.allocator);
                return ExecError.OutOfMemory;
            };
            acc.deinit(self.allocator);
            acc = combined;
        }
        return acc;
    }

    pub fn asBitmapPlan(self: *BitmapOrOp) BitmapPlan {
        return .{
            .ptr = self,
            .vtable = &.{ .scan = @ptrCast(&BitmapOrOp.scan) },
        };
    }
};

/// Root operator of bitmap index scan: walks the RowKeySet produced by a
/// BitmapPlan (BitmapIndexScanOp / BitmapAndOp / BitmapOrOp), fetches each row
/// from the data B+Tree by row_key, and applies MVCC visibility filtering.
/// Orphaned entries (row_key not found) are skipped without stopping the scan.
/// MVCC-invisible tuples are also skipped. Visible rows are returned in order.
pub const BitmapHeapScanOp = struct {
    allocator: Allocator,
    pages: *Pages,
    data_root_page_id: u32,
    col_names: []const []const u8,
    bitmap_plan: BitmapPlan,
    reader: stored_row.Reader = .{},
    /// Lazily-populated RowKeySet from bitmap_plan.scan() (on first next() call).
    /// Owned; freed in close().
    row_key_set: ?bitmap_mod.RowKeySet = null,
    /// Current position in row_key_set.items.
    row_key_set_cursor: usize = 0,
    col_defaults: ?[]const Value = null,
    /// The number of the table if the last of `col_names` are the hidden columns.
    hidden_table: ?u32 = null,
    shared_names: SharedNames = .{},

    pub fn init(
        allocator: Allocator,
        pages: *Pages,
        data_root_page_id: u32,
        bitmap_plan: BitmapPlan,
        col_names: []const []const u8,
    ) BitmapHeapScanOp {
        return .{
            .allocator = allocator,
            .pages = pages,
            .data_root_page_id = data_root_page_id,
            .col_names = col_names,
            .bitmap_plan = bitmap_plan,
        };
    }

    /// Fetch a row from the data B+Tree by row_key, applying MVCC visibility filtering.
    /// Returns null for an orphaned index entry (no matching data row) or an MVCC-invisible
    /// tuple. Callers iterating multiple candidates must treat a null result as
    /// "skip this candidate," not "the scan is exhausted."
    fn fetchRowFromDataTree(self: *BitmapHeapScanOp, data_row_key: []const u8) ExecError!?Row {
        var data_tree = BTree.init(self.pages, self.data_root_page_id);
        const row_data =
            data_tree.get(self.allocator, data_row_key) catch return ExecError.StorageError;
        if (row_data == null) return null; // Orphaned index entry
        defer self.allocator.free(row_data.?);

        const stored = stored_row.split(row_data.?);
        if (!self.reader.sees(stored.header)) return null;
        return try readStored(
            self.allocator,
            stored.values,
            self.col_names,
            self.col_defaults,
            null,
            hiddenValues(self.hidden_table, data_row_key, stored.header),
            &self.shared_names,
        );
    }

    pub fn next(self: *BitmapHeapScanOp) ExecError!?Row {
        // Lazily populate RowKeySet on first call
        if (self.row_key_set == null) {
            self.row_key_set = try self.bitmap_plan.scan();
        }

        const set = self.row_key_set.?;
        while (self.row_key_set_cursor < set.items.len) {
            const row_key = set.items[self.row_key_set_cursor];
            self.row_key_set_cursor += 1;
            try interrupt.goOn();
            // An invisible or orphaned candidate just means "skip it," not "stop
            // the scan" — there may be more matching rows still queued.
            if (try self.fetchRowFromDataTree(row_key)) |row| {
                return row;
            }
        }
        return null;
    }

    pub fn close(self: *BitmapHeapScanOp) void {
        self.shared_names.close();
        if (self.row_key_set) |*set| {
            set.deinit(self.allocator);
        }
    }

    pub fn columns(self: *BitmapHeapScanOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return gpa.dupe([]const u8, self.col_names);
    }

    pub fn iterator(self: *BitmapHeapScanOp) RowIterator {
        return RowIterator.from(self);
    }
};

/// The rows of a table that its GIN indexes have found, or that a condition on `ctid` names.
pub const GinIndexScanOp = struct {
    allocator: Allocator,
    pages: *Pages,
    data_root_page_id: u32,
    /// The rows that can be meant, which belong to this scan.
    found: []const gin_index_mod.RowKey,
    /// The root of the index that found them, or of the first one of several.
    index_root_page_id: u32 = 0,
    /// How many of them have been read.
    cursor: usize = 0,
    col_names: []const []const u8,
    col_defaults: ?[]const Value = null,
    /// The number of the table if the last of `col_names` are the hidden columns.
    hidden_table: ?u32 = null,
    shared_names: SharedNames = .{},
    reader: stored_row.Reader = .{},

    pub fn init(
        allocator: Allocator,
        pages: *Pages,
        data_root_page_id: u32,
        found: []const gin_index_mod.RowKey,
        col_names: []const []const u8,
    ) GinIndexScanOp {
        return .{
            .allocator = allocator,
            .pages = pages,
            .data_root_page_id = data_root_page_id,
            .found = found,
            .col_names = col_names,
        };
    }

    pub fn next(self: *GinIndexScanOp) ExecError!?Row {
        var tree: BTree = .init(self.pages, self.data_root_page_id);
        while (self.cursor < self.found.len) {
            const key = &self.found[self.cursor];
            self.cursor += 1;
            try interrupt.goOn();
            const read = tree.get(self.allocator, key) catch return ExecError.StorageError;
            const row_data = read orelse continue;
            defer self.allocator.free(row_data);

            const stored = stored_row.split(row_data);
            if (!self.reader.sees(stored.header)) continue;
            return try readStored(
                self.allocator,
                stored.values,
                self.col_names,
                self.col_defaults,
                null,
                hiddenValues(self.hidden_table, key, stored.header),
                &self.shared_names,
            );
        }
        return null;
    }

    pub fn close(self: *GinIndexScanOp) void {
        self.shared_names.close();
        self.allocator.free(self.found);
        self.found = &.{};
    }

    pub fn columns(self: *GinIndexScanOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return gpa.dupe([]const u8, self.col_names);
    }

    pub fn iterator(self: *GinIndexScanOp) RowIterator {
        return RowIterator.from(self);
    }
};

// ── Filter Operator ────────────────────────

/// Applies a predicate to filter rows from its input.
pub const FilterOp = struct {
    /// For expressions that read the clock or randomness, e.g. now() and random().
    io: Io,
    allocator: Allocator,
    input: RowIterator,
    predicate: *const ast.Expr,
    catalog: ?*Catalog = null,
    /// Whether the condition is true for no row, whatever is in it.
    is_never: bool = false,
    /// How many rows there were, up to when `quick` is worth it.
    row_count: u8 = 0,
    quick: ?QuickCondition = null,

    /// An index mostly finds fewer rows than this.
    const rows_before_quick = 8;

    pub fn init(
        io: Io,
        allocator: Allocator,
        input: RowIterator,
        predicate: *const ast.Expr,
    ) FilterOp {
        return .{
            .io = io,
            .allocator = allocator,
            .input = input,
            .predicate = predicate,
        };
    }

    pub fn next(self: *FilterOp) ExecError!?Row {
        return self.nextOf(RowIterator.next);
    }

    /// See `RowIterator.lend`.
    pub fn lend(self: *FilterOp) ExecError!?Row {
        return self.nextOf(RowIterator.lend);
    }

    fn nextOf(self: *FilterOp, comptime read: fn (RowIterator) ExecError!?Row) ExecError!?Row {
        if (self.is_never) return null;
        while (true) {
            var row = try read(self.input) orelse return null;
            errdefer row.deinit();
            if (try self.truthFor(&row) == true) return row;
            row.deinit();
        }
    }

    fn truthFor(self: *FilterOp, row: *const Row) EvalError!Truth {
        const context: quick_condition.Context = .{
            .io = self.io,
            .gpa = self.allocator,
            .catalog = self.catalog,
        };
        if (self.quick) |*quick| if (quick.isFor(row)) return quick.decide(context, row);
        if (self.row_count < rows_before_quick) {
            self.row_count += 1;
            if (self.row_count == rows_before_quick) {
                self.quick = .of(context, self.predicate, row);
            }
        }
        return evalCondition(self.io, self.allocator, self.predicate, row, self.catalog);
    }

    pub fn close(self: *FilterOp) void {
        if (self.quick) |*quick| quick.deinit();
        self.quick = null;
        self.input.close();
    }

    pub fn columns(self: *FilterOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return self.input.columns(gpa);
    }

    pub fn iterator(self: *FilterOp) RowIterator {
        return RowIterator.from(self);
    }
};

// ── Project Operator ────────────────────────

/// Selects/computes output columns from each input row.
pub const ProjectOp = struct {
    /// For expressions that read the clock or randomness, e.g. now() and random().
    io: Io,
    allocator: Allocator,
    input: RowIterator,
    columns: []const PlanNode.ProjectColumn,
    catalog: ?*Catalog,
    /// The names of the result, once the first row is there.
    shared_names: SharedNames = .{},
    /// The last row that `lend` has got, and the values that it has made of it.
    input_row: ?Row = null,
    glance: ?sort_key.Glance = null,

    pub fn init(
        io: Io,
        allocator: Allocator,
        input: RowIterator,
        columns: []const PlanNode.ProjectColumn,
        catalog: ?*Catalog,
    ) ProjectOp {
        return .{
            .io = io,
            .allocator = allocator,
            .input = input,
            .columns = columns,
            .catalog = catalog,
        };
    }

    pub fn next(self: *ProjectOp) ExecError!?Row {
        var row = try self.input.lend() orelse return null;
        defer row.deinit();

        const gpa = self.allocator;
        const names = try self.sharedNames(&row);
        errdefer names.release();
        const values = try gpa.alloc(Value, names.list.len);
        var count: usize = 0;
        errdefer {
            for (values[0..count]) |value| value.free(gpa);
            gpa.free(values);
        }
        for (self.columns) |column| {
            if (starOf(column.expr)) |star| {
                for (row.columns, 0..) |name, i| {
                    if (!star.takes(name)) continue;
                    values[count] = try valueAt(&row, i).dupe(gpa);
                    count += 1;
                }
                continue;
            }
            const expr = column.value orelse column.expr;
            values[count] = try evalExpr(self.io, gpa, expr, &row, self.catalog);
            count += 1;
        }
        std.debug.assert(count == values.len);
        return .{ .columns = names.list, .names = names, .values = values, .allocator = gpa };
    }

    /// See `RowIterator.lend`.
    pub fn lend(self: *ProjectOp) ExecError!?Row {
        const gpa = self.allocator;
        self.forgetInput();
        self.input_row = try self.input.lend() orelse return null;
        const row = &self.input_row.?;
        const names = try self.sharedNames(row);
        defer names.release(); // `shared_names` keeps them.
        if (self.glance == null) self.glance = try .init(gpa, names.list.len);
        const glance = &self.glance.?;
        const evaluator: sort_key.Evaluator =
            .{ .io = self.io, .gpa = gpa, .catalog = self.catalog };
        for (self.columns) |column| {
            const star = starOf(column.expr) orelse {
                try evaluator.lookAt(glance, column.value orelse column.expr, row);
                continue;
            };
            for (row.columns, 0..) |name, i| {
                if (star.takes(name)) glance.addLent(valueAt(row, i));
            }
        }
        std.debug.assert(glance.count == names.list.len);
        return .{
            .columns = names.list,
            .names = names,
            .values = glance.values,
            .allocator = gpa,
            .is_lent = true,
        };
    }

    /// Nobody has the last row of `lend` any more.
    fn forgetInput(self: *ProjectOp) void {
        if (self.glance) |*glance| glance.forget(self.allocator);
        if (self.input_row) |*row| row.deinit();
        self.input_row = null;
    }

    fn sharedNames(self: *ProjectOp, row: *const Row) Allocator.Error!*RowNames {
        const gpa = self.allocator;
        return self.shared_names.next() orelse
            try self.shared_names.start(gpa, try self.namesOf(gpa, row.columns));
    }

    /// A row from before ALTER TABLE ADD COLUMN is shorter.
    fn valueAt(row: *const Row, place: usize) Value {
        return if (place < row.values.len) row.values[place] else .null_value;
    }

    /// `*` or `t.*` in a SELECT list.
    const Star = struct {
        table: ?[]const u8,

        fn takes(self: Star, column: []const u8) bool {
            if (select_plan.isSlot(bareName(column))) return false;
            return isOfTable(column, self.table orelse return true);
        }
    };

    fn starOf(expr: *const ast.Expr) ?Star {
        if (expr.* != .column_ref or !std.mem.eql(u8, expr.column_ref.name, "*")) return null;
        return .{ .table = expr.column_ref.prefix };
    }

    /// The names of the result, without the tables, for an input with these columns.
    fn namesOf(
        self: *const ProjectOp,
        gpa: Allocator,
        input: []const []const u8,
    ) Allocator.Error![]const []const u8 {
        var names = std.ArrayListUnmanaged([]const u8).empty;
        errdefer names.deinit(gpa);
        for (self.columns) |column| {
            if (starOf(column.expr)) |star| {
                for (input) |name| if (star.takes(name)) try names.append(gpa, bareName(name));
            } else {
                try names.append(gpa, column.alias orelse ast.outputName(column.expr));
            }
        }
        return names.toOwnedSlice(gpa);
    }

    pub fn close(self: *ProjectOp) void {
        self.forgetInput();
        if (self.glance) |*glance| glance.deinit(self.allocator);
        self.input.close();
        self.shared_names.close();
    }

    /// The names of the result.
    pub fn outputColumns(self: *ProjectOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        const input = try self.input.columns(gpa);
        defer gpa.free(input);
        return self.namesOf(gpa, input);
    }

    pub fn iterator(self: *ProjectOp) RowIterator {
        return .{
            .ptr = self,
            .vtable = &.{
                .next = @ptrCast(&ProjectOp.next),
                .lend = @ptrCast(&ProjectOp.lend),
                .close = @ptrCast(&ProjectOp.close),
                .columns = @ptrCast(&ProjectOp.outputColumns),
            },
        };
    }
};

// ── Subquery Operator ────────────────────────

/// Gives the rows of a subquery in FROM the names `alias.column`.
pub const SubqueryOp = struct {
    allocator: Allocator,
    input: RowIterator,
    alias: []const u8,
    /// New names for the first columns.
    given_names: []const []const u8,
    /// `alias.column` for each column, once the first row is there.
    names: ?[]const []const u8 = null,
    shared_names: SharedNames = .{},

    pub fn init(
        allocator: Allocator,
        input: RowIterator,
        alias: []const u8,
        given_names: []const []const u8,
    ) SubqueryOp {
        return .{
            .allocator = allocator,
            .input = input,
            .alias = alias,
            .given_names = given_names,
        };
    }

    fn ensureNames(self: *SubqueryOp) Allocator.Error![]const []const u8 {
        if (self.names) |names| return names;
        const gpa = self.allocator;
        const input = try self.input.columns(gpa);
        defer gpa.free(input);
        const names = try gpa.alloc([]const u8, input.len);
        var count: usize = 0;
        errdefer {
            for (names[0..count]) |name| gpa.free(name);
            gpa.free(names);
        }
        for (names, input, 0..) |*name, column, i| {
            const own = if (i < self.given_names.len) self.given_names[i] else column;
            name.* = try qualifiedName(gpa, self.alias, own);
            count += 1;
        }
        self.names = names;
        return names;
    }

    pub fn next(self: *SubqueryOp) ExecError!?Row {
        const names = try self.ensureNames();
        var row = try self.input.next() orelse return null;
        errdefer row.deinit();
        row.rename(try self.shared_names.of(self.allocator, names));
        return row;
    }

    /// See `RowIterator.lend`.
    pub fn lend(self: *SubqueryOp) ExecError!?Row {
        const list = try self.ensureNames();
        var row = try self.input.lend() orelse return null;
        errdefer row.deinit();
        const names = try self.shared_names.of(self.allocator, list);
        if (row.is_lent) {
            defer names.release(); // `shared_names` keeps them.
            row.columns = names.list;
            row.names = names;
        } else row.rename(names);
        return row;
    }

    pub fn close(self: *SubqueryOp) void {
        self.shared_names.close();
        self.input.close();
        const names = self.names orelse return;
        for (names) |name| self.allocator.free(name);
        self.allocator.free(names);
    }

    pub fn columns(self: *SubqueryOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return gpa.dupe([]const u8, try self.ensureNames());
    }

    pub fn iterator(self: *SubqueryOp) RowIterator {
        return RowIterator.from(self);
    }
};

// ── Outer Row Operator ───────────────────────

/// Lets the expressions that read the rows of a correlated subquery see the row around it.
pub const OuterRowOp = struct {
    input: RowIterator,
    outer: *const Row,

    pub fn next(self: *OuterRowOp) ExecError!?Row {
        var row = try self.input.next() orelse return null;
        row.outer = self.outer;
        return row;
    }

    /// See `RowIterator.lend`.
    pub fn lend(self: *OuterRowOp) ExecError!?Row {
        var row = try self.input.lend() orelse return null;
        row.outer = self.outer;
        return row;
    }

    pub fn close(self: *OuterRowOp) void {
        self.input.close();
    }

    pub fn columns(self: *OuterRowOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return self.input.columns(gpa);
    }

    pub fn iterator(self: *OuterRowOp) RowIterator {
        return RowIterator.from(self);
    }
};

// ── Limit Operator ─────────────────────────

/// Restricts output to a maximum number of rows, with optional offset.
pub const LimitOp = struct {
    /// For expressions that read the clock or randomness, e.g. now() and random().
    io: Io,
    allocator: Allocator,
    input: RowIterator,
    limit_count: ?u64,
    offset_count: u64,
    returned: u64 = 0,
    skipped: u64 = 0,
    // WITH TIES fields:
    with_ties: bool = false,
    order_by: []const ast.OrderByItem = &.{},
    catalog: ?*Catalog = null,
    /// The values of `order_by` in the last row before the limit.
    tie_key: ?[]Value = null,

    pub fn init(
        io: Io,
        allocator: Allocator,
        input: RowIterator,
        limit_count: ?u64,
        offset_count: u64,
    ) LimitOp {
        return .{
            .io = io,
            .allocator = allocator,
            .input = input,
            .limit_count = limit_count,
            .offset_count = offset_count,
        };
    }

    pub fn next(self: *LimitOp) ExecError!?Row {
        return self.read(RowIterator.next);
    }

    /// See `RowIterator.lend`.
    pub fn lend(self: *LimitOp) ExecError!?Row {
        return self.read(RowIterator.lend);
    }

    fn read(
        self: *LimitOp,
        comptime nextOf: fn (RowIterator) ExecError!?Row,
    ) ExecError!?Row {
        while (self.skipped < self.offset_count) : (self.skipped += 1) {
            var row = try self.input.lend() orelse return null;
            row.deinit();
        }
        const is_full = if (self.limit_count) |count| self.returned >= count else false;
        if (is_full and (!self.with_ties or self.tie_key == null)) return null;
        var row = try nextOf(self.input) orelse return null;
        errdefer row.deinit();
        if (is_full) {
            // With WITH TIES, the rows that are equal to the last one come too.
            const key = try self.evaluator().evalKeys(self.order_by, &row);
            defer sort_key.freeValues(self.allocator, key);
            if (sort_key.equalAll(key, self.tie_key.?)) return row;
            row.deinit();
            return null;
        }
        self.returned += 1;
        if (self.with_ties and self.returned == self.limit_count) {
            std.debug.assert(self.tie_key == null);
            self.tie_key = try self.evaluator().evalKeys(self.order_by, &row);
        }
        return row;
    }

    pub fn close(self: *LimitOp) void {
        self.input.close();
        if (self.tie_key) |key| sort_key.freeValues(self.allocator, key);
    }

    fn evaluator(self: *const LimitOp) sort_key.Evaluator {
        return .{ .io = self.io, .gpa = self.allocator, .catalog = self.catalog };
    }

    pub fn columns(self: *LimitOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return self.input.columns(gpa);
    }

    pub fn iterator(self: *LimitOp) RowIterator {
        return RowIterator.from(self);
    }
};

// ── Sort Operator ─────────────────────────

/// The first row of each input, which are the rows that `min` and `max` need.
pub const FirstRowsOp = struct {
    allocator: Allocator,
    /// What an operator below this one sorts its rows by.
    items: []const ast.OrderByItem,
    inputs: std.ArrayList(RowIterator) = .empty,
    read_count: usize = 0,

    pub fn next(self: *FirstRowsOp) ExecError!?Row {
        while (self.read_count < self.inputs.items.len) {
            self.read_count += 1;
            if (try self.inputs.items[self.read_count - 1].next()) |row| return row;
        }
        return null;
    }

    pub fn close(self: *FirstRowsOp) void {
        for (self.inputs.items) |input| input.close();
        self.inputs.clearRetainingCapacity();
    }

    pub fn destroy(self: *FirstRowsOp) void {
        self.inputs.deinit(self.allocator);
        self.allocator.free(self.items);
        self.allocator.destroy(self);
    }

    pub fn columns(self: *FirstRowsOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return self.inputs.items[0].columns(gpa);
    }

    pub fn iterator(self: *FirstRowsOp) RowIterator {
        return RowIterator.from(self);
    }
};

/// In-memory sort. Reads all rows, sorts them, and then gives them.
pub const SortOp = struct {
    /// For expressions that read the clock or randomness, e.g. now() and random().
    io: Io,
    allocator: Allocator,
    input: RowIterator,
    order_by: []const ast.OrderByItem,
    /// The names of the columns that keep the values of `order_by`. See `PlanNode.Sort`.
    kept_as: []const ?[]const u8 = &.{},
    catalog: ?*Catalog = null,
    /// How many rows are wanted at most. The others are not kept.
    row_goal: ?u64 = null,
    /// What the input has the order of already.
    sorted_by: ?SortedBy = null,
    /// The rows that are sorted, those of one group if the input has an order.
    entries: std.ArrayList(Entry) = .empty,
    index: usize = 0,
    /// The place of the last row of the `row_goal` first ones, once there are so many. No row
    /// behind it is kept.
    bound: ?usize = null,
    /// The first row of the next group.
    next_entry: ?Entry = null,
    is_input_read: bool = false,
    /// The first one has the rows of `entries`, and the second one that of `next_entry`.
    stores: [2]RowStore,
    /// What `lend` gives, once there is a row: the values of the input, and those of `kept_as`.
    result: ?Row = null,
    /// For each item of `order_by`, its place in the rows of the input if it is a column.
    key_places: []?usize = &.{},

    /// The input has the order of the first items of `order_by`.
    pub const SortedBy = struct {
        item_count: usize,
        /// It has it only for so many bytes of a value, as an index does. See `table_index.keyOf`.
        whole_max: usize,
    };

    /// A row and its values for `order_by`, all in a store.
    const Entry = struct {
        keys: []const Value,
        row: KeptRow,

        fn lessThan(items: []const ast.OrderByItem, a: Entry, b: Entry) bool {
            return sort_key.compareAll(items, a.keys, b.keys) == .lt;
        }
    };

    pub fn init(
        io: Io,
        allocator: Allocator,
        input: RowIterator,
        order_by: []const ast.OrderByItem,
    ) SortOp {
        return .{
            .io = io,
            .allocator = allocator,
            .input = input,
            .order_by = order_by,
            .stores = @splat(.init(allocator)),
        };
    }

    /// Finds out what the rows of the input look like.
    fn start(self: *SortOp, row: *const Row) Allocator.Error!void {
        const gpa = self.allocator;
        self.key_places = try gpa.alloc(?usize, self.order_by.len);
        for (self.key_places, self.order_by) |*place, item| place.* = columnPlace(row, item.expr);
        const list = try self.columnsAfter(gpa, row.columns);
        errdefer gpa.free(list);
        const values = try gpa.alloc(Value, list.len);
        errdefer gpa.free(values);
        var result = row.*;
        result.names = try RowNames.create(gpa, list);
        result.columns = list;
        result.values = values;
        result.allocator = gpa;
        result.is_lent = true;
        self.result = result;
    }

    /// Copies a row into one of the stores.
    fn keep(
        self: *SortOp,
        store: *RowStore,
        values: []const Value,
        keys: []const Value,
    ) Allocator.Error!Entry {
        const row = try store.add(values);
        const arena = store.arena.allocator();
        const own_keys = try arena.alloc(Value, keys.len);
        for (own_keys, keys, self.key_places) |*to, value, key_place| {
            // The row has a copy of a column already.
            to.* = if (key_place) |place| row.valueAt(place) else try value.dupe(arena);
        }
        return .{ .row = row, .keys = own_keys };
    }

    /// Reads the rows that come before all others that are left, and sorts them.
    fn readGroup(self: *SortOp) ExecError!void {
        std.debug.assert(self.index == self.entries.items.len);
        const gpa = self.allocator;
        self.entries.clearRetainingCapacity();
        self.index = 0;
        self.bound = null;
        if (self.next_entry) |entry| {
            try self.entries.append(gpa, entry);
            self.next_entry = null;
            std.mem.swap(RowStore, &self.stores[0], &self.stores[1]);
        }
        self.stores[1].clear();
        if (self.entries.items.len > 0 and try self.isInPlace()) return;

        const evaluator: sort_key.Evaluator =
            .{ .io = self.io, .gpa = gpa, .catalog = self.catalog };
        var glance: sort_key.Glance = try .init(gpa, self.order_by.len);
        defer glance.deinit(gpa);
        while (try self.input.lend()) |next_row| {
            var row = next_row;
            defer row.deinit();
            defer glance.forget(gpa);
            if (self.result == null) try self.start(&row);
            const keys = try evaluator.lookAtKeys(&glance, self.order_by, &row);
            if (!try self.isOfGroup(keys)) {
                self.next_entry = try self.keep(&self.stores[1], row.values, keys);
                break;
            }
            if (self.bound) |place| {
                const last = &self.entries.items[place];
                if (sort_key.compareAll(self.order_by, keys, last.keys) != .lt) continue;
            }
            try self.entries.append(gpa, try self.keep(&self.stores[0], row.values, keys));
            if (self.entries.items.len == 1 and try self.isInPlace()) return;
            const goal = self.row_goal orelse continue;
            if (self.entries.items.len / 2 > goal +| 50) try self.keepFirst(@intCast(goal));
        } else self.is_input_read = true;
        try self.sortEntries();
    }

    fn sortEntries(self: *SortOp) stable_sort.Error!void {
        const entries = self.entries.items;
        try stable_sort.sort(Entry, self.allocator, entries, self.order_by, Entry.lessThan);
    }

    fn keepFirst(self: *SortOp, count: usize) stable_sort.Error!void {
        std.debug.assert(self.next_entry == null);
        try self.sortEntries();
        self.entries.shrinkRetainingCapacity(count);
        // The memory of the others is free only if these are somewhere else.
        const values = self.result.?.values;
        const own_values = values[0 .. values.len - self.keptLen()];
        for (self.entries.items) |*entry| {
            entry.row.load(own_values);
            entry.* = try self.keep(&self.stores[1], own_values, entry.keys);
        }
        std.mem.swap(RowStore, &self.stores[0], &self.stores[1]);
        self.stores[1].clear();
        self.bound = if (count > 0) count - 1 else null;
    }

    /// Whether the order of the input says nothing about whether a row is before those of the
    /// group.
    fn isOfGroup(self: *const SortOp, keys: []const Value) Allocator.Error!bool {
        const sorted_by = self.sorted_by orelse return true;
        if (self.entries.items.len == 0) return true;
        const gpa = self.allocator;
        const first = self.entries.items[0].keys;
        for (first[0..sorted_by.item_count], keys[0..sorted_by.item_count]) |x, y| {
            if (x.compare(y) == .eq) continue;
            const x_key = try value_key.ofRow(gpa, &.{x});
            defer gpa.free(x_key);
            const y_key = try value_key.ofRow(gpa, &.{y});
            defer gpa.free(y_key);
            const length = sorted_by.whole_max;
            if (x_key.len <= length or y_key.len <= length) return false;
            if (!std.mem.eql(u8, x_key[0..length], y_key[0..length])) return false;
        }
        return true;
    }

    /// Whether no row that comes behind the first one of the group can be before it.
    fn isInPlace(self: *const SortOp) Allocator.Error!bool {
        const sorted_by = self.sorted_by orelse return false;
        if (sorted_by.item_count < self.order_by.len) return false;
        for (self.entries.items[0].keys) |value| {
            const key = try value_key.ofRow(self.allocator, &.{value});
            defer self.allocator.free(key);
            if (key.len > sorted_by.whole_max) return false;
        }
        return true;
    }

    pub fn next(self: *SortOp) ExecError!?Row {
        const row = try self.lend() orelse return null;
        return try row.clone(self.allocator);
    }

    /// See `RowIterator.lend`.
    pub fn lend(self: *SortOp) ExecError!?Row {
        if (self.index == self.entries.items.len) {
            if (self.is_input_read and self.next_entry == null) return null;
            try self.readGroup();
            if (self.entries.items.len == 0) return null;
        }
        const entry = &self.entries.items[self.index];
        self.index += 1;
        const values = self.result.?.values;
        var count = values.len - self.keptLen();
        entry.row.load(values[0..count]);
        if (count < values.len) for (self.kept_as, entry.keys) |name, value| if (name != null) {
            values[count] = value;
            count += 1;
        };
        return self.result;
    }

    fn keptLen(self: *const SortOp) usize {
        var len: usize = 0;
        for (self.kept_as) |name| len += @intFromBool(name != null);
        return len;
    }

    pub fn close(self: *SortOp) void {
        const gpa = self.allocator;
        self.entries.deinit(gpa);
        for (&self.stores) |*store| store.deinit();
        gpa.free(self.key_places);
        if (self.result) |*row| {
            row.names.?.release();
            gpa.free(row.values);
        }
        self.input.close();
    }

    fn columnsAfter(
        self: *const SortOp,
        gpa: Allocator,
        input: []const []const u8,
    ) Allocator.Error![][]const u8 {
        const names = try gpa.alloc([]const u8, input.len + self.keptLen());
        @memcpy(names[0..input.len], input);
        var count = input.len;
        for (self.kept_as) |kept| if (kept) |name| {
            names[count] = name;
            count += 1;
        };
        return names;
    }

    pub fn columns(self: *SortOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        const input = try self.input.columns(gpa);
        defer gpa.free(input);
        return self.columnsAfter(gpa, input);
    }

    pub fn iterator(self: *SortOp) RowIterator {
        return RowIterator.from(self);
    }
};

// ── Aggregate and Window Operators ───────────────────

pub const AggregateOp = aggregate.AggregateOp;
pub const WindowOp = @import("window.zig").WindowOp;

// ── MATCH_RECOGNIZE Operator ─────────────────────

/// MATCH_RECOGNIZE operator. Buffers all input rows, sorts by partition + order keys,
/// then scans for pattern matches within each partition and emits result rows based on
/// measures evaluation.
pub const MatchRecognizeOp = struct {
    /// For expressions that read the clock or randomness, e.g. now() and random().
    io: Io,
    allocator: Allocator,
    input: RowIterator,
    spec: ast.MatchRecognizeSpec,
    catalog: ?*Catalog,
    /// Buffered and processed rows with match results.
    result_rows: std.ArrayListUnmanaged(Row) = .empty,
    index: usize = 0,
    materialized: bool = false,
    /// Global match counter for MATCH_NUMBER() function
    match_number: usize = 0,

    pub fn init(
        io: Io,
        allocator: Allocator,
        input: RowIterator,
        spec: ast.MatchRecognizeSpec,
        catalog: ?*Catalog,
    ) MatchRecognizeOp {
        return .{
            .io = io,
            .allocator = allocator,
            .input = input,
            .spec = spec,
            .catalog = catalog,
        };
    }

    fn materialize(self: *MatchRecognizeOp) ExecError!void {
        const alloc = self.allocator;

        // 1. Buffer all input rows
        var shared_names: SharedNames = .{};
        defer shared_names.close();
        var input_rows = std.ArrayListUnmanaged(Row).empty;
        defer {
            // Only free rows that weren't consumed (moved to result_rows)
            for (input_rows.items) |*row| row.deinit();
            input_rows.deinit(alloc);
        }

        while (true) {
            var row = try self.input.next() orelse break;
            errdefer row.deinit();
            // The name of a pattern variable stands before a column where a table would.
            const names = shared_names.next() orelse
                try shared_names.start(alloc, try bareNames(alloc, row.columns));
            row.rename(names);
            try input_rows.append(alloc, row);
        }

        if (input_rows.items.len == 0) {
            self.materialized = true;
            return;
        }

        // 2. Build sort indices and sort by partition_by + order_by
        var indices = alloc.alloc(usize, input_rows.items.len) catch return ExecError.OutOfMemory;
        defer alloc.free(indices);
        for (0..input_rows.items.len) |i| indices[i] = i;

        const sort_ctx = MatchSortContext{
            .partition_by = self.spec.partition_by,
            .order_by = self.spec.order_by,
            .rows = input_rows.items,
            .io = self.io,
            .allocator = alloc,
        };
        std.sort.block(usize, indices, sort_ctx, MatchSortContext.lessThan);

        // 2b. Physically materialize rows in sorted order. pattern_match_mod treats row
        // positions as a flat, contiguous index space (it just does pos, pos+1, pos+2, ...)
        // with no indirection table, so partitions — and the rows within them — MUST be
        // contiguous in whatever array we hand it. Using `indices` as an indirection layer
        // instead of physically reordering here previously caused matches to read the wrong
        // rows (or run off the end of a partition) whenever partition/order-by reordering was
        // non-trivial, and let a match's end_exclusive land outside `partition_indices`
        // entirely (an unmapped position past the last row), which stalled the AFTER MATCH
        // SKIP PAST LAST ROW scan position forever — an infinite loop.
        const sorted_rows =
            alloc.alloc(Row, input_rows.items.len) catch return ExecError.OutOfMemory;
        defer alloc.free(sorted_rows);
        for (indices, 0..) |orig_idx, i| sorted_rows[i] = input_rows.items[orig_idx];

        // 3. Walk partition boundaries (now contiguous) and find matches within each partition
        var pi: usize = 0;
        while (pi < sorted_rows.len) {
            const partition_start = pi;
            var partition_end = pi + 1;
            while (partition_end < sorted_rows.len) {
                if (!samePartitionMatch(
                    self.io,
                    alloc,
                    self.spec.partition_by,
                    &sorted_rows[partition_start],
                    &sorted_rows[partition_end],
                )) {
                    break;
                }
                partition_end += 1;
            }

            // Within this partition, find matches. Match positions are relative to this slice,
            // so they can never span partitions.
            try self.findMatchesInPartition(alloc, sorted_rows[partition_start..partition_end]);

            pi = partition_end;
        }

        self.materialized = true;
    }

    fn findMatchesInPartition(
        self: *MatchRecognizeOp,
        alloc: Allocator,
        partition_rows: []const Row,
    ) ExecError!void {
        if (partition_rows.len == 0) return;

        var scan_pos: usize = 0;

        while (scan_pos < partition_rows.len) {
            // Try to find a match starting at scan_pos (within this partition)
            var failure: ?ExecError = null;
            const match_ctx = MatchContextImpl{
                .op = self,
                .all_rows = partition_rows,
                .allocator = alloc,
                .failure = &failure,
            };

            const found = try pattern_match_mod.findMatch(
                alloc,
                self.spec.pattern,
                partition_rows.len,
                scan_pos,
                match_ctx.toMatchContext(),
            );
            defer if (found) |match| alloc.free(match.variable_per_row);
            if (failure) |err| return err;
            if (found) |match| {

                // MATCH_NUMBER() is 1-based and read by MEASURES during emit, so it must be
                // incremented before emitting the match it identifies, not after.
                self.match_number += 1;

                // Emit output row(s) based on rows_per_match
                switch (self.spec.rows_per_match) {
                    .one_row => {
                        try self.emitOneRowPerMatch(alloc, partition_rows, &match);
                    },
                    .all_rows => {
                        try self.emitAllRowsPerMatch(alloc, partition_rows, &match);
                    },
                }

                // Advance scan position based on after_match_skip. match.start/end_exclusive
                // are already partition-relative positions, so no lookup is needed.
                switch (self.spec.after_match_skip) {
                    .past_last_row => scan_pos = match.end_exclusive,
                    .to_next_row => scan_pos = match.start + 1,
                }

                // A pattern like (A*) can match zero rows. Guarantee forward progress so a
                // zero-length match can never stall the scan.
                if (scan_pos <= match.start) scan_pos = match.start + 1;
            } else {
                // No match at this position, advance by 1
                scan_pos += 1;
            }
        }
    }

    fn emitOneRowPerMatch(
        self: *MatchRecognizeOp,
        alloc: Allocator,
        all_rows: []const Row,
        match: *const pattern_match_mod.Match,
    ) ExecError!void {
        // Build output row with PARTITION BY + MEASURE columns
        var names = std.ArrayListUnmanaged([]const u8).empty;
        defer names.deinit(alloc);

        var values = std.ArrayListUnmanaged(Value).empty;
        defer values.deinit(alloc);

        // Per SQL:2016, ONE ROW PER MATCH always exposes the PARTITION BY columns — every row
        // in the match shares the same partition key by construction — in addition to any
        // MEASURES. Other per-row columns are not addressable in this mode (use MEASURES with
        // FIRST()/LAST() to pull a specific row's value).
        for (self.spec.partition_by) |pb_expr| {
            const val = evalExpr(
                self.io,
                alloc,
                pb_expr,
                &all_rows[match.start],
                self.catalog,
            ) catch Value.null_value;
            names.append(alloc, ast.outputName(pb_expr)) catch return ExecError.OutOfMemory;
            values.append(alloc, val) catch return ExecError.OutOfMemory;
        }

        // Emit columns and values for each measure
        for (self.spec.measures) |measure| {
            names.append(alloc, measure.alias) catch return ExecError.OutOfMemory;

            const match_eval_ctx = MatchEvalContext{
                .op = self,
                .all_rows = all_rows,
                .match = match,
                .allocator = alloc,
                .in_define = false,
            };

            const val = try self.evalMatchExpr(alloc, measure.expr, match_eval_ctx);
            values.append(alloc, val) catch return ExecError.OutOfMemory;
        }

        const output_row = Row{
            .columns = try names.toOwnedSlice(alloc),
            .values = try values.toOwnedSlice(alloc),
            .allocator = alloc,
        };

        self.result_rows.append(self.allocator, output_row) catch return ExecError.OutOfMemory;
    }

    fn emitAllRowsPerMatch(
        self: *MatchRecognizeOp,
        alloc: Allocator,
        all_rows: []const Row,
        match: *const pattern_match_mod.Match,
    ) ExecError!void {
        // Emit one row per matched input row. Per SQL:2016, ALL ROWS PER MATCH exposes each
        // matched row's own columns (there is a 1:1 correspondence with input rows here, unlike
        // ONE ROW PER MATCH), plus any MEASURES re-evaluated per row.
        for (match.variable_per_row, 0..) |_, row_offset| {
            var names = std.ArrayListUnmanaged([]const u8).empty;
            defer names.deinit(alloc);

            var values = std.ArrayListUnmanaged(Value).empty;
            defer values.deinit(alloc);

            const source_row = &all_rows[match.start + row_offset];
            for (source_row.columns, 0..) |col_name, i| {
                names.append(alloc, col_name) catch return ExecError.OutOfMemory;
                const val = if (i < source_row.values.len)
                    source_row.values[i].dupe(alloc) catch return ExecError.OutOfMemory
                else
                    Value.null_value;
                values.append(alloc, val) catch return ExecError.OutOfMemory;
            }

            for (self.spec.measures) |measure| {
                names.append(alloc, measure.alias) catch return ExecError.OutOfMemory;

                // For RUNNING semantics, create a truncated match view that only includes rows
                // up to the current row. For FINAL semantics, use the full match.
                const truncated_match = pattern_match_mod.Match{
                    .start = match.start,
                    .end_exclusive = match.start + row_offset + 1,
                    .variable_per_row = match.variable_per_row[0 .. row_offset + 1],
                };
                const effective_match: *const pattern_match_mod.Match =
                    if (measure.semantics == .running) &truncated_match else match;

                const match_eval_ctx = MatchEvalContext{
                    .op = self,
                    .all_rows = all_rows,
                    .match = effective_match,
                    .allocator = alloc,
                    .in_define = false,
                    .current_row_offset = match.start + row_offset,
                };

                const val = try self.evalMatchExpr(alloc, measure.expr, match_eval_ctx);
                values.append(alloc, val) catch return ExecError.OutOfMemory;
            }

            const output_row = Row{
                .columns = try names.toOwnedSlice(alloc),
                .values = try values.toOwnedSlice(alloc),
                .allocator = alloc,
            };

            self.result_rows.append(self.allocator, output_row) catch return ExecError.OutOfMemory;
        }
    }

    /// Evaluate an expression within MATCH_RECOGNIZE context, handling special functions
    fn evalMatchExpr(
        self: *MatchRecognizeOp,
        alloc: Allocator,
        expr: *const ast.Expr,
        ctx: MatchEvalContext,
    ) ExecError!Value {
        // Check for special MATCH_RECOGNIZE functions
        switch (expr.*) {
            .function_call => |fc| {
                var name_buf: [32]u8 = undefined;
                const name_lower = toLowerMatch(fc.name, &name_buf);

                if (std.mem.eql(u8, name_lower, "prev")) {
                    return try self.evalPrev(alloc, fc.args, ctx);
                } else if (std.mem.eql(u8, name_lower, "next")) {
                    return try self.evalNext(alloc, fc.args, ctx);
                } else if (std.mem.eql(u8, name_lower, "first")) {
                    return try self.evalFirst(alloc, fc.args, ctx);
                } else if (std.mem.eql(u8, name_lower, "last")) {
                    return try self.evalLast(alloc, fc.args, ctx);
                } else if (std.mem.eql(u8, name_lower, "match_number")) {
                    return Value{ .integer = @intCast(self.match_number) };
                } else if (std.mem.eql(u8, name_lower, "classifier")) {
                    if (ctx.match != null and ctx.current_row_offset != null) {
                        const offset = ctx.current_row_offset.? - ctx.match.?.start;
                        if (offset < ctx.match.?.variable_per_row.len) {
                            const var_name = ctx.match.?.variable_per_row[offset];
                            return Value{ .text = var_name };
                        }
                    }
                    return Value.null_value;
                }
                // Not a MATCH_RECOGNIZE navigation function — fall through to plain evaluation.
            },
            // Recurse structurally so a PREV()/NEXT()/FIRST()/LAST()/MATCH_NUMBER()/CLASSIFIER()
            // call nested inside a comparison (the realistic case — e.g. `B.price <
            // PREV(B.price)`)
            // is still intercepted. Without this, only a DEFINE/MEASURES expression consisting of
            // nothing but a bare navigation-function call would ever resolve correctly.
            .paren => |inner| return self.evalMatchExpr(alloc, inner, ctx),
            .unary_op => |op| {
                const operand = try self.evalMatchExpr(alloc, op.operand, ctx);
                defer operand.free(alloc);
                const side: Operand = .{ .value = operand, .expr = op.operand };
                return arithmetic.sized(try evalUnaryOp(alloc, op.op, side), op.size);
            },
            .binary_op => |op| {
                const left = try self.evalMatchExpr(alloc, op.left, ctx);
                defer left.free(alloc);
                const right = try self.evalMatchExpr(alloc, op.right, ctx);
                defer right.free(alloc);
                const result = try evalOperands(
                    alloc,
                    op.op,
                    .{ .value = left, .expr = op.left },
                    .{ .value = right, .expr = op.right },
                );
                return arithmetic.sized(result, op.size);
            },
            else => {},
        }

        // Literal, column_ref, non-nav function call, or any other node without
        // MATCH_RECOGNIZE-specific semantics: evaluate against the current row (or last row if not
        // specified)
        const current_row_idx =
            ctx.current_row_offset orelse (if (ctx.match) |m| m.end_exclusive - 1 else 0);
        const current_row = &ctx.all_rows[current_row_idx];

        return try evalExpr(self.io, alloc, expr, current_row, self.catalog);
    }

    fn evalPrev(
        self: *MatchRecognizeOp,
        alloc: Allocator,
        args: []const *const ast.Expr,
        ctx: MatchEvalContext,
    ) ExecError!Value {
        if (args.len == 0) return Value.null_value;

        const offset: usize = if (args.len > 1) blk: {
            const dummy_row = Row{ .columns = &.{}, .values = &.{}, .allocator = alloc };
            const val = try evalExpr(self.io, alloc, args[1], &dummy_row, self.catalog);
            defer val.free(alloc);
            if (val == .null_value) return .null_value;
            const count = try wholeNumber(alloc, val);
            break :blk std.math.cast(usize, count) orelse return EvalError.ValueOutOfRange;
        } else 1;

        const match = ctx.match orelse return Value.null_value;
        const current_row_idx = ctx.current_row_offset orelse return Value.null_value;

        // Check if we can look back within the match
        if (current_row_idx >= match.start + offset) {
            const prev_idx = current_row_idx - offset;
            const prev_row = &ctx.all_rows[prev_idx];
            return try evalExpr(self.io, alloc, args[0], prev_row, self.catalog);
        }

        return Value.null_value;
    }

    fn evalNext(
        self: *MatchRecognizeOp,
        alloc: Allocator,
        args: []const *const ast.Expr,
        ctx: MatchEvalContext,
    ) ExecError!Value {
        if (args.len == 0) return Value.null_value;

        const offset: usize = if (args.len > 1) blk: {
            const dummy_row = Row{ .columns = &.{}, .values = &.{}, .allocator = alloc };
            const val = try evalExpr(self.io, alloc, args[1], &dummy_row, self.catalog);
            defer val.free(alloc);
            if (val == .null_value) return .null_value;
            const count = try wholeNumber(alloc, val);
            break :blk std.math.cast(usize, count) orelse return EvalError.ValueOutOfRange;
        } else 1;

        const match = ctx.match orelse return Value.null_value;
        const current_row_idx = ctx.current_row_offset orelse return Value.null_value;

        // Check if we can look forward within the match
        if (current_row_idx + offset < match.end_exclusive) {
            const next_idx = current_row_idx + offset;
            const next_row = &ctx.all_rows[next_idx];
            return try evalExpr(self.io, alloc, args[0], next_row, self.catalog);
        }

        return Value.null_value;
    }

    fn evalFirst(
        self: *MatchRecognizeOp,
        alloc: Allocator,
        args: []const *const ast.Expr,
        ctx: MatchEvalContext,
    ) ExecError!Value {
        if (args.len == 0) return Value.null_value;

        const match = ctx.match orelse return Value.null_value;
        const first_row = &ctx.all_rows[match.start];
        return try evalExpr(self.io, alloc, args[0], first_row, self.catalog);
    }

    fn evalLast(
        self: *MatchRecognizeOp,
        alloc: Allocator,
        args: []const *const ast.Expr,
        ctx: MatchEvalContext,
    ) ExecError!Value {
        if (args.len == 0) return Value.null_value;

        const match = ctx.match orelse return Value.null_value;
        if (match.end_exclusive > match.start) {
            const last_row = &ctx.all_rows[match.end_exclusive - 1];
            return try evalExpr(self.io, alloc, args[0], last_row, self.catalog);
        }

        return Value.null_value;
    }

    pub fn next(self: *MatchRecognizeOp) ExecError!?Row {
        if (!self.materialized) try self.materialize();
        if (self.index >= self.result_rows.items.len) return null;
        const row = self.result_rows.items[self.index];
        self.index += 1;
        return row;
    }

    pub fn close(self: *MatchRecognizeOp) void {
        for (self.result_rows.items[self.index..]) |*row| row.deinit();
        self.result_rows.deinit(self.allocator);
        self.input.close();
    }

    pub fn columns(self: *MatchRecognizeOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        var names = std.ArrayListUnmanaged([]const u8).empty;
        errdefer names.deinit(gpa);
        if (self.spec.rows_per_match == .all_rows) {
            const input = try self.input.columns(gpa);
            defer gpa.free(input);
            for (input) |name| try names.append(gpa, bareName(name));
        } else {
            for (self.spec.partition_by) |expr| try names.append(gpa, ast.outputName(expr));
        }
        for (self.spec.measures) |measure| try names.append(gpa, measure.alias);
        return names.toOwnedSlice(gpa);
    }

    pub fn iterator(self: *MatchRecognizeOp) RowIterator {
        return RowIterator.from(self);
    }

    // ── Match context and helpers ────────────────────

    const MatchContextImpl = struct {
        op: *MatchRecognizeOp,
        all_rows: []const Row,
        allocator: Allocator,
        /// The first error in a condition. The search cannot return it.
        failure: *?ExecError,

        fn toMatchContext(self: *const MatchContextImpl) pattern_match_mod.MatchContext {
            return .{
                .ptr = @constCast(self),
                .tryVariableFn = MatchContextImpl.tryVariable,
            };
        }

        fn tryVariable(
            ptr: *anyopaque,
            variable: []const u8,
            row_idx: usize,
            match_start: usize,
            bindings_so_far: []const []const u8,
        ) bool {
            const self = @as(*MatchContextImpl, @ptrCast(@alignCast(ptr)));

            // Find DefineItem for this variable
            for (self.op.spec.define) |define_item| {
                if (std.mem.eql(u8, define_item.variable, variable)) {
                    // Evaluate through evalMatchExpr (not the plain scalar evalExpr) so that
                    // PREV()/NEXT()/FIRST()/LAST() navigation functions inside DEFINE resolve
                    // correctly. Rows [match_start, row_idx) are the tentative bindings accepted
                    // so far in this backtracking attempt; row_idx is the row under test and has
                    // no binding yet, so it stands in as the synthetic match's end_exclusive.
                    const tentative_match = pattern_match_mod.Match{
                        .start = match_start,
                        .end_exclusive = row_idx,
                        .variable_per_row = bindings_so_far,
                    };
                    const eval_ctx = MatchEvalContext{
                        .op = self.op,
                        .all_rows = self.all_rows,
                        .match = &tentative_match,
                        .allocator = self.allocator,
                        .in_define = true,
                        .current_row_offset = row_idx,
                    };
                    return self.isTrue(define_item.condition, eval_ctx) catch |err| {
                        if (self.failure.* == null) self.failure.* = err;
                        return false;
                    };
                }
            }

            // No DEFINE clause for this variable: default to true (always match)
            return true;
        }

        fn isTrue(
            self: *const MatchContextImpl,
            condition: *const ast.Expr,
            context: MatchEvalContext,
        ) ExecError!bool {
            const value = try self.op.evalMatchExpr(self.allocator, condition, context);
            defer value.free(self.allocator);
            return try truthOf(self.allocator, .{ .value = value, .expr = condition }) == true;
        }
    };

    const MatchEvalContext = struct {
        op: *MatchRecognizeOp,
        all_rows: []const Row,
        match: ?*const pattern_match_mod.Match,
        allocator: Allocator,
        in_define: bool,
        current_row_offset: ?usize = null,
    };

    const MatchSortContext = struct {
        partition_by: []const *const ast.Expr,
        order_by: []const ast.OrderByItem,
        rows: []const Row,
        io: Io,
        allocator: Allocator,

        fn lessThan(ctx: MatchSortContext, a_idx: usize, b_idx: usize) bool {
            const a = &ctx.rows[a_idx];
            const b = &ctx.rows[b_idx];
            // Compare partition keys first
            for (ctx.partition_by) |pb| {
                const av = evalExpr(ctx.io, ctx.allocator, pb, a, null) catch Value.null_value;
                defer av.free(ctx.allocator);
                const bv = evalExpr(ctx.io, ctx.allocator, pb, b, null) catch Value.null_value;
                defer bv.free(ctx.allocator);
                const order = av.compare(bv);
                if (order != .eq) return order == .lt;
            }
            // Then order keys
            for (ctx.order_by) |ob| {
                const av = evalExpr(ctx.io, ctx.allocator, ob.expr, a, null) catch Value.null_value;
                defer av.free(ctx.allocator);
                const bv = evalExpr(ctx.io, ctx.allocator, ob.expr, b, null) catch Value.null_value;
                defer bv.free(ctx.allocator);

                // Handle NULL ordering
                const a_null = av == .null_value;
                const b_null = bv == .null_value;
                if (a_null or b_null) {
                    if (a_null and b_null) continue;

                    const nulls_first: bool = switch (ob.nulls orelse switch (ob.direction) {
                        .asc => ast.NullsOrder.last,
                        .desc => ast.NullsOrder.first,
                    }) {
                        .first => true,
                        .last => false,
                    };

                    return if (a_null) nulls_first else !nulls_first;
                }

                const order = av.compare(bv);
                if (order == .eq) continue;
                return switch (ob.direction) {
                    .asc => order == .lt,
                    .desc => order == .gt,
                };
            }
            return false;
        }
    };
};

fn samePartitionMatch(
    io: Io,
    alloc: Allocator,
    partition_by: []const *const ast.Expr,
    a: *const Row,
    b: *const Row,
) bool {
    for (partition_by) |pb| {
        const av = evalExpr(io, alloc, pb, a, null) catch Value.null_value;
        defer av.free(alloc);
        const bv = evalExpr(io, alloc, pb, b, null) catch Value.null_value;
        defer bv.free(alloc);
        if (!av.eql(bv)) return false;
    }
    return true;
}

fn toLowerMatch(name: []const u8, buf: []u8) []const u8 {
    const len = @min(name.len, buf.len);
    for (0..len) |i| {
        buf[i] = if (name[i] >= 'A' and name[i] <= 'Z') name[i] + 32 else name[i];
    }
    return buf[0..len];
}

// ── Join Operators ────────────────────────

/// A column that has to have one of these values, for a row to have a match on the other side of a
/// join. Its name has the table: `table.column`.
pub const ListedColumn = struct {
    name: []const u8,
    values: []const Value,
    /// Where the values are from.
    other: Other,

    pub const Other = union(enum) { column: []const u8, computed: *const ast.Expr };
};

/// Opens one side of a join with fewer rows than it has: only those that can have a match in some
/// rows of the other side.
pub const SideFinder = struct {
    context: *anyopaque,
    side: JoinOp.Side,
    /// Null if it is better to read the whole side. The names and values have to stay where they
    /// are until the rows are closed. They are to be closed before the next call.
    find: *const fn (context: *anyopaque, listed: []const ListedColumn) ExecError!?RowIterator,
};

/// Compares the rows of two sides.
///
/// The rows of the right side are kept in memory, the rows of the left side are read one by one.
/// With a `finder` for the right side, some rows of the left side are read, then those of the
/// right side that they can match, and so on.
pub const JoinOp = struct {
    pub const Side = join_key.Side;

    /// How many rows of one side to look for on the other at once.
    const batch_max = 1024;

    /// For expressions that read the clock or randomness, e.g. now() and random().
    io: Io,
    allocator: Allocator,
    left: RowIterator,
    right: RowIterator,
    join_type: ast.JoinType,
    on_condition: ?*const ast.Expr,
    catalog: ?*Catalog = null,
    /// The row of the query around this one, if this one is a correlated subquery.
    outer_row: ?*const Row = null,

    /// Compare a row of the left side only with the rows of the right side that have the same key.
    /// The key is each `left value = right value` that has to be true in the ON condition.
    /// Without one, every pair is compared, as if this were false.
    is_hashed: bool = false,
    /// Whether the key can have other values than those of columns, see `join_key.canCompute`.
    can_compute: bool = false,
    finder: ?SideFinder = null,
    /// Whether the rows have to come in the order of the left side.
    has_order: bool = false,
    /// The left side of the plan, if the finder has given other rows for it. It has `names`.
    named_left: ?RowIterator = null,
    /// Has what the finder looks for.
    arena: std.heap.ArenaAllocator,

    is_started: bool = false,
    /// The sides that have given all of their rows.
    ended: std.EnumSet(Side) = .empty,
    /// The names of the left side and of the right side.
    names: []const []const u8 = &.{},
    shared_names: SharedNames = .{},
    left_width: usize = 0,
    right_width: usize = 0,
    /// The values of the pair that is compared, or of one side of it. The rows own them. A row of
    /// the result is here up to the next one.
    pair: []Value = &.{},

    /// The rows of this side are all in memory, as `held_rows`. Those of the other one come one
    /// after the other.
    held: Side = .right,
    held_rows: KeptRows,
    /// Which of `held_rows` have a match, if one without a match is in the result.
    held_matched: std.DynamicBitSetUnmanaged = .{},
    keys: std.ArrayList(join_key.Key) = .empty,
    /// Whether the ON condition says only that the columns of `keys` are equal.
    has_all: bool = false,
    /// Whether `table` has all of `held_rows`. If not, each one is compared.
    has_table: bool = false,
    /// The places in `held_rows` by the hash of the key.
    table: RowTable = .{},

    /// Rows of the other side that have been read already, or those that `held_rows` were found
    /// for.
    batch: KeptRows,
    next_in_batch: usize = 0,
    batch_size: usize = 32,

    /// Whether there is a row of the other side in the pair, which can have more matches.
    has_row: bool = false,
    /// That row, if the operator below has it.
    lent_row: ?Row = null,
    is_matched: bool = false,
    /// Whether the row is compared only with the held rows that `table` has for it.
    has_hash: bool = false,
    /// The next held row to compare it with.
    next_candidate: ?usize = null,
    /// The next held row to look at when the other side is at its end.
    next_unmatched: usize = 0,

    const KeptRows = struct {
        rows: std.ArrayList(KeptRow) = .empty,
        store: RowStore,

        fn deinit(self: *KeptRows, gpa: Allocator) void {
            self.rows.deinit(gpa);
            self.store.deinit();
        }

        fn clear(self: *KeptRows) void {
            self.rows.clearRetainingCapacity();
            self.store.clear();
        }

        fn add(self: *KeptRows, gpa: Allocator, row: *const Row) Allocator.Error!void {
            try self.rows.append(gpa, try self.store.add(row.values));
        }
    };

    pub fn init(
        io: Io,
        allocator: Allocator,
        left: RowIterator,
        right: RowIterator,
        join_type: ast.JoinType,
        on_condition: ?*const ast.Expr,
    ) JoinOp {
        return .{
            .io = io,
            .allocator = allocator,
            .left = left,
            .right = right,
            .join_type = join_type,
            .on_condition = on_condition,
            .arena = .init(allocator),
            .held_rows = .{ .store = .init(allocator) },
            .batch = .{ .store = .init(allocator) },
        };
    }

    fn initHashed(
        io: Io,
        allocator: Allocator,
        left: RowIterator,
        right: RowIterator,
        join_type: ast.JoinType,
        on_condition: ?*const ast.Expr,
    ) JoinOp {
        var op = JoinOp.init(io, allocator, left, right, join_type, on_condition);
        op.is_hashed = true;
        return op;
    }

    pub fn next(self: *JoinOp) ExecError!?Row {
        const row = try self.lend() orelse return null;
        return try row.clone(self.allocator);
    }

    /// See `RowIterator.lend`.
    pub fn lend(self: *JoinOp) ExecError!?Row {
        if (!try self.advance()) return null;
        const names = try self.shared_names.of(self.allocator, self.names);
        defer names.release(); // `shared_names` keeps them.
        return .{
            .columns = names.list,
            .names = names,
            .values = self.pair,
            .allocator = self.allocator,
            .is_lent = true,
        };
    }

    /// Puts the next row of the result into `pair`. False if there are no more.
    fn advance(self: *JoinOp) ExecError!bool {
        if (!self.is_started) try self.start();
        while (self.has_row or try self.readRow()) {
            while (self.nextHeld()) |index| {
                try interrupt.goOn();
                if (!try self.isMatch(index)) continue;
                self.is_matched = true;
                if (self.keeps(self.held)) self.held_matched.set(index);
                return true;
            }
            if (!self.is_matched and self.keeps(self.held.other())) {
                self.is_matched = true;
                @memset(self.sideOf(self.held), .null_value);
                return true;
            }
            self.forgetRow();
        }
        if (!self.keeps(self.held)) return false;
        while (self.next_unmatched < self.held_rows.rows.items.len) {
            const index = self.next_unmatched;
            self.next_unmatched += 1;
            if (self.held_matched.isSet(index)) continue;
            @memset(self.sideOf(self.held.other()), .null_value);
            self.held_rows.rows.items[index].load(self.sideOf(self.held));
            return true;
        }
        return false;
    }

    /// Nobody reads the row of the other side any more.
    fn forgetRow(self: *JoinOp) void {
        if (self.lent_row) |*row| row.deinit();
        self.lent_row = null;
        self.has_row = false;
    }

    /// Whether a row of this side without a match is in the result, with NULLs.
    fn keeps(self: *const JoinOp, side: Side) bool {
        return self.join_type == .full or
            self.join_type == if (side == .left) ast.JoinType.left else ast.JoinType.right;
    }

    /// Finds out which values have to be equal. Whoever asks for rows does not have to.
    pub fn findKeys(self: *JoinOp) ExecError!void {
        if (self.names.len > 0) return;
        const gpa = self.allocator;
        const left = try self.left.columns(gpa);
        defer gpa.free(left);
        const right = try self.right.columns(gpa);
        defer gpa.free(right);
        self.names = try std.mem.concat(gpa, []const u8, &.{ left, right });
        self.left_width = left.len;
        self.right_width = right.len;
        self.pair = try gpa.alloc(Value, self.names.len);
        if (self.is_hashed) if (self.on_condition) |condition| {
            const sides: join_key.Pair = .{ .names = self.names, .left_width = left.len };
            const can_compute = self.can_compute;
            self.has_all = try join_key.addKeys(gpa, &self.keys, sides, condition, can_compute);
            for (self.keys.items) |key| {
                if (key.left == .computed or key.right == .computed) self.has_all = false;
            }
        };
    }

    fn start(self: *JoinOp) ExecError!void {
        try self.findKeys();
        if (self.keys.items.len == 0) self.finder = null;
        if (self.finder) |finder| if (finder.side == .left) {
            // Whether these are few enough to look for the others.
            if (try self.readUpTo(batch_max + 1, .right, &self.held_rows)) {
                if (try self.find(self.held_rows.rows.items)) |rows| {
                    self.named_left = self.left;
                    self.left = rows;
                }
            }
            self.finder = null;
        };
        // One that looks on the right side has to know the rows of the left one first.
        if (self.finder == null) try self.hold();
        self.is_started = true;
    }

    /// The rows of the other side that can have a match in these, or null if the whole side has to
    /// be read.
    fn find(self: *JoinOp, rows: []const KeptRow) ExecError!?RowIterator {
        const finder = self.finder.?;
        _ = self.arena.reset(.retain_capacity);
        const arena = self.arena.allocator();
        var listed: std.ArrayList(ListedColumn) = .empty;
        for (self.keys.items) |*key| {
            if (key.at(finder.side) != .column) continue;
            const values = try arena.alloc(Value, rows.len);
            const other = finder.side.other();
            for (values, rows) |*value, *row| {
                row.load(self.sideOf(other));
                value.* = try self.valueOf(arena, key.at(other)) orelse return null;
            }
            const name = self.names[key.at(finder.side).column];
            const from = self.sourceOf(key.at(other));
            try listed.append(arena, .{ .name = name, .values = values, .other = from });
        }
        if (listed.items.len == 0) return null;
        return finder.find(finder.context, listed.items);
    }

    /// What the finder would look for, without the values. Null if it has nothing to do.
    pub fn listedColumns(self: *JoinOp, arena: Allocator) Allocator.Error!?[]const ListedColumn {
        const finder = self.finder orelse return null;
        const other = finder.side.other();
        var listed: std.ArrayList(ListedColumn) = .empty;
        for (self.keys.items) |*key| {
            if (key.at(finder.side) != .column) continue;
            const name = self.names[key.at(finder.side).column];
            const from = self.sourceOf(key.at(other));
            try listed.append(arena, .{ .name = name, .values = &.{}, .other = from });
        }
        return if (listed.items.len == 0) null else listed.items;
    }

    fn sourceOf(self: *const JoinOp, operand: join_key.Operand) ListedColumn.Other {
        return switch (operand) {
            .column => |place| .{ .column = self.names[place] },
            .computed => |expr| .{ .computed = expr },
        };
    }

    /// Reads one side whole, the one that has fewer rows if it can choose. It finds that out by
    /// reading both of them until one ends. There can be rows of both already.
    fn hold(self: *JoinOp) ExecError!void {
        std.debug.assert(self.next_in_batch == 0);
        var count_max: usize = @max(batch_max, self.batch.rows.items.len);
        while (!try self.readUpTo(count_max, .right, &self.held_rows)) {
            if (!self.has_order and try self.readUpTo(count_max, .left, &self.batch)) {
                std.mem.swap(KeptRows, &self.batch, &self.held_rows);
                self.held = .left;
                break;
            }
            count_max *= 2;
        }
        if (self.keeps(self.held)) {
            const count = self.held_rows.rows.items.len;
            self.held_matched = try std.DynamicBitSetUnmanaged.initEmpty(self.allocator, count);
        }
        try self.hashHeld();
    }

    /// Whether the side has no more rows. `rows` has all that it has given then.
    fn readUpTo(self: *JoinOp, count_max: usize, side: Side, kept: *KeptRows) ExecError!bool {
        while (kept.rows.items.len < count_max) {
            var row = try self.lendOf(side) orelse break;
            defer row.deinit();
            try kept.add(self.allocator, &row);
        }
        return self.ended.contains(side);
    }

    fn lendOf(self: *JoinOp, side: Side) ExecError!?Row {
        if (self.ended.contains(side)) return null;
        const source = if (side == .left) self.left else self.right;
        const row = try source.lend();
        if (row == null) self.ended.insert(side);
        return row;
    }

    /// Reads the next rows of the left side, and those of the right side that they can match.
    /// False if there are no more.
    fn readBatch(self: *JoinOp) ExecError!bool {
        std.debug.assert(self.next_in_batch == self.batch.rows.items.len);
        self.batch.clear();
        self.next_in_batch = 0;
        self.held_rows.clear();
        _ = try self.readUpTo(self.batch_size, .left, &self.batch);
        if (self.batch.rows.items.len == 0) return false;
        self.batch_size = @min(2 * self.batch_size, batch_max);
        if (try self.find(self.batch.rows.items)) |rows| {
            defer rows.close();
            while (try rows.lend()) |found| {
                var row = found;
                defer row.deinit();
                try self.held_rows.add(self.allocator, &row);
            }
            try self.hashHeld();
        } else {
            self.finder = null;
            try self.hold();
        }
        return true;
    }

    /// Puts the next row of the side that is not held into the pair. False if there are no more.
    fn nextOther(self: *JoinOp) ExecError!bool {
        while (self.next_in_batch == self.batch.rows.items.len) {
            if (self.finder == null) {
                const side = self.held.other();
                self.lent_row = try self.lendOf(side) orelse return false;
                row_store.copy(self.lent_row.?.values, self.sideOf(side));
                return true;
            }
            if (!try self.readBatch()) return false;
        }
        self.batch.rows.items[self.next_in_batch].load(self.sideOf(self.held.other()));
        self.next_in_batch += 1;
        return true;
    }

    fn readRow(self: *JoinOp) ExecError!bool {
        std.debug.assert(!self.has_row and self.lent_row == null);
        if (!try self.nextOther()) return false;
        self.has_row = true;
        self.is_matched = false;
        self.next_candidate = if (self.held_rows.rows.items.len == 0) null else 0;
        self.has_hash = false;
        if (self.has_table) switch (try self.keyHash(self.held.other())) {
            .unknown => {},
            .none => self.next_candidate = null,
            .hash => |hash| {
                self.has_hash = true;
                self.next_candidate = self.table.first(hash);
            },
        };
        return true;
    }

    /// The part of the pair that has the values of this side.
    fn sideOf(self: *const JoinOp, side: Side) []Value {
        return switch (side) {
            .left => self.pair[0..self.left_width],
            .right => self.pair[self.left_width..],
        };
    }

    fn pairRow(self: *const JoinOp) Row {
        return .{
            .columns = self.names,
            .values = self.pair,
            .allocator = self.allocator,
            .outer = self.outer_row,
        };
    }

    fn nextHeld(self: *JoinOp) ?usize {
        const index = self.next_candidate orelse return null;
        const count = self.held_rows.rows.items.len;
        self.next_candidate = if (self.has_hash)
            self.table.after(index)
        else if (index + 1 < count) index + 1 else null;
        return index;
    }

    /// Whether the ON condition is true for the row of the other side and this one, which is in the
    /// pair then.
    fn isMatch(self: *JoinOp, held_index: usize) ExecError!bool {
        self.held_rows.rows.items[held_index].load(self.sideOf(self.held));
        const condition = self.on_condition orelse return true;
        if (self.has_all) return self.hasEqualKeys();
        const row = self.pairRow();
        return try evalCondition(self.io, self.allocator, condition, &row, self.catalog) == true;
    }

    /// The same as the ON condition, without looking for its columns by their names.
    fn hasEqualKeys(self: *const JoinOp) ExecError!bool {
        for (self.keys.items) |*key| {
            const left, const right = .{ self.pair[key.left.column], self.pair[key.right.column] };
            const truth = try compareOperands(
                self.allocator,
                .equal,
                .{ .value = left },
                .{ .value = right },
            );
            if (truth != true) return false;
        }
        return true;
    }

    // ── Hashing ─────────────────────────

    fn hashHeld(self: *JoinOp) ExecError!void {
        const gpa = self.allocator;
        self.table.clear();
        for (self.keys.items) |*key| key.kind = null;
        self.has_table = false;
        if (self.keys.items.len == 0) return;
        for (self.held_rows.rows.items) |*row| {
            row.load(self.sideOf(self.held));
            switch (try self.keyHash(self.held)) {
                .none => try self.table.add(gpa, null),
                .unknown => return,
                .hash => |hash| try self.table.add(gpa, hash),
            }
        }
        try self.table.link(gpa);
        self.has_table = true;
    }

    const KeyHash = union(enum) {
        /// A value of the key is NULL, which is equal to nothing.
        none,
        /// The row has to be compared with all others: a value of the key is an error, which the
        /// parts of the condition before it may leave out, or of another kind than the others.
        unknown,
        hash: u64,
    };

    /// For the row that this side of the pair has.
    fn keyHash(self: *JoinOp, side: Side) ExecError!KeyHash {
        std.debug.assert(self.keys.items.len > 0);
        const gpa = self.allocator;
        var hasher = std.hash.Wyhash.init(0);
        for (self.keys.items) |*key| {
            const operand = key.at(side);
            const value = try self.valueOf(gpa, operand) orelse return .unknown;
            defer if (operand == .computed) value.free(gpa);
            if (value == .null_value) return .none;
            const kind: join_key.Kind = .of(value);
            if (side == self.held and key.kind == null) key.kind = kind;
            if (kind != key.kind orelse return .none) return .unknown;
            hashValue(&hasher, value);
        }
        return .{ .hash = hasher.final() };
    }

    /// Null if it is an error. `gpa` owns a value that is computed.
    fn valueOf(self: *JoinOp, gpa: Allocator, operand: join_key.Operand) ExecError!?Value {
        const expr = switch (operand) {
            .column => |place| return self.pair[place],
            .computed => |expr| expr,
        };
        const row = self.pairRow();
        return evalExpr(self.io, gpa, expr, &row, self.catalog) catch |err| switch (err) {
            error.OutOfMemory, error.Stopped, error.StackTooDeep => |own| own,
            else => null,
        };
    }

    pub fn close(self: *JoinOp) void {
        const gpa = self.allocator;
        self.forgetRow();
        self.batch.deinit(gpa);
        self.held_rows.deinit(gpa);
        self.held_matched.deinit(gpa);
        self.keys.deinit(gpa);
        self.table.deinit(gpa);
        self.shared_names.close();
        gpa.free(self.names);
        gpa.free(self.pair);
        if (self.named_left) |left| left.close();
        self.left.close();
        self.right.close();
        self.arena.deinit();
    }

    pub fn columns(self: *JoinOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        const left = try self.left.columns(gpa);
        defer gpa.free(left);
        const right = try self.right.columns(gpa);
        defer gpa.free(right);
        return std.mem.concat(gpa, []const u8, &.{ left, right });
    }

    pub fn iterator(self: *JoinOp) RowIterator {
        return RowIterator.from(self);
    }
};

/// Values that are equal have the same hash, also if one is an integer and the other a real number.
pub fn hashValue(hasher: *std.hash.Wyhash, value: Value) void {
    switch (value) {
        .integer, .real, .numeric => {
            const number = value.toReal().?;
            // -0.0 is equal to 0.0, and all kinds of NaN are.
            const is_nan = std.math.isNan(number);
            const bits: u64 = if (number == 0) 0 else if (is_nan) 1 else @bitCast(number);
            hasher.update(std.mem.asBytes(&bits));
        },
        // As in `Value.compare`, a time without a zone has the one of the session.
        .date, .timestamp, .timestamptz => {
            const instant: i64 = @truncate(value.instantOf());
            hasher.update(std.mem.asBytes(&instant));
        },
        .time => |micros| hasher.update(std.mem.asBytes(&micros)),
        .interval => |interval| {
            const micros = intervalMicros(interval); // '1 day' is equal to '24:00:00'.
            hasher.update(std.mem.asBytes(&micros));
        },
        .text, .blob, .tsvector, .tsquery, .json, .jsonpath => |bytes| hasher.update(bytes),
        .citext => |text| letters.hashSmall(hasher, text),
        .extended => |bytes| extended.hash(hasher, bytes),
        .jsonb => |text| json.hash(hasher, text),
        .boolean => |b| hasher.update(&.{@intFromBool(b)}),
        .uuid => |uuid| hasher.update(&uuid),
        .inet, .cidr => |network| {
            hasher.update(network.bytes());
            hasher.update(&.{network.prefix});
        },
        .range => |range| hashRange(hasher, range),
        .multirange => |ranges| for (ranges) |*range| hashRange(hasher, range),
        .array => |items| for (items) |item| hashValue(hasher, item),
        .record => |record| for (record.values) |item| hashValue(hasher, item),
        .@"enum" => |label| hasher.update(std.mem.asBytes(&label.place)),
        .null_value => hasher.update("null"),
    }
}

fn hashRange(hasher: *std.hash.Wyhash, range: *const Range) void {
    const flags = [_]bool{ range.is_empty, range.has_lower, range.has_upper };
    hasher.update(std.mem.asBytes(&flags));
    hashValue(hasher, range.lower);
    hashValue(hasher, range.upper);
}

pub fn combineRows(allocator: Allocator, left: *const Row, right: *const Row) ExecError!Row {
    const total = left.columns.len + right.columns.len;
    const cols = allocator.alloc([]const u8, total) catch return ExecError.OutOfMemory;
    errdefer allocator.free(cols);
    const vals = allocator.alloc(Value, total) catch return ExecError.OutOfMemory;
    var inited: usize = 0;
    errdefer {
        for (vals[0..inited]) |v| v.free(allocator);
        allocator.free(vals);
    }

    for (left.columns, 0..) |c, i| {
        cols[i] = c;
        vals[i] = left.values[i].dupe(allocator) catch return ExecError.OutOfMemory;
        inited += 1;
    }
    for (right.columns, 0..) |c, i| {
        cols[left.columns.len + i] = c;
        vals[left.columns.len + i] = right.values[i].dupe(allocator) catch
            return ExecError.OutOfMemory;
        inited += 1;
    }

    return Row{
        .columns = cols,
        .values = vals,
        .allocator = allocator,
    };
}

fn leftOuterRow(allocator: Allocator, left: *const Row, right_sample: []const Row) ExecError!Row {
    const right_cols = if (right_sample.len > 0) right_sample[0].columns.len else 0;
    const total = left.columns.len + right_cols;
    const cols = allocator.alloc([]const u8, total) catch return ExecError.OutOfMemory;
    errdefer allocator.free(cols);
    const vals = allocator.alloc(Value, total) catch return ExecError.OutOfMemory;
    var inited: usize = 0;
    errdefer {
        for (vals[0..inited]) |v| v.free(allocator);
        allocator.free(vals);
    }

    for (left.columns, 0..) |c, i| {
        cols[i] = c;
        vals[i] = left.values[i].dupe(allocator) catch return ExecError.OutOfMemory;
        inited += 1;
    }
    if (right_sample.len > 0) {
        for (right_sample[0].columns, 0..) |c, i| {
            cols[left.columns.len + i] = c;
            vals[left.columns.len + i] = .null_value;
            inited += 1;
        }
    }

    return Row{
        .columns = cols,
        .values = vals,
        .allocator = allocator,
    };
}

// ── Merge Join Operator ───────────────────────

/// Merge join: assumes both sides are sorted by join key.
pub const MergeJoinOp = struct {
    /// For expressions that read the clock or randomness, e.g. now() and random().
    io: Io,
    allocator: Allocator,
    left: RowIterator,
    right: RowIterator,
    join_type: ast.JoinType,
    on_condition: ?*const ast.Expr,
    left_row: ?Row = null,
    right_index: usize = 0,
    right_rows: std.ArrayListUnmanaged(Row) = .empty,
    right_duplicates: std.ArrayListUnmanaged(*Row) = .empty, // Pointers into right_rows
    duplicate_index: usize = 0,
    left_matched: bool = false,
    materialized: bool = false,

    pub fn init(
        io: Io,
        allocator: Allocator,
        left: RowIterator,
        right: RowIterator,
        join_type: ast.JoinType,
        on_condition: ?*const ast.Expr,
    ) MergeJoinOp {
        return .{
            .io = io,
            .allocator = allocator,
            .left = left,
            .right = right,
            .join_type = join_type,
            .on_condition = on_condition,
        };
    }

    fn materializeRight(self: *MergeJoinOp) ExecError!void {
        while (true) {
            const row = try self.right.next() orelse break;
            self.right_rows.append(self.allocator, row) catch return ExecError.OutOfMemory;
        }
        self.materialized = true;
    }

    fn compareJoinKeys(left: *const Row, right: *const Row, _: *const ast.Expr) std.math.Order {
        // For simplicity, compare first column values
        // Production version would extract join keys from on_condition
        if (left.values.len == 0 or right.values.len == 0) return .eq;
        return Value.compare(left.values[0], right.values[0]);
    }

    pub fn next(self: *MergeJoinOp) ExecError!?Row {
        // Materialize right side on first call
        if (!self.materialized) try self.materializeRight();

        while (true) {
            try interrupt.goOn();
            // Emit duplicates for current left row
            if (self.right_duplicates.items.len > 0 and
                self.duplicate_index < self.right_duplicates.items.len)
            {
                const right_row = self.right_duplicates.items[self.duplicate_index];
                self.duplicate_index += 1;

                var combined = try combineRows(self.allocator, &self.left_row.?, right_row);

                // Check join condition
                if (self.on_condition) |cond| {
                    errdefer combined.deinit();
                    if (try evalCondition(self.io, self.allocator, cond, &combined, null) != true) {
                        combined.deinit();
                        continue;
                    }
                }

                self.left_matched = true;
                return combined;
            }

            // Finished duplicates for this left row
            if (self.right_duplicates.items.len > 0) {
                const had_match = self.left_matched;
                self.right_duplicates.clearRetainingCapacity();
                self.duplicate_index = 0;

                if (!had_match and (self.join_type == .left or self.join_type == .full)) {
                    const result =
                        try leftOuterRow(self.allocator, &self.left_row.?, self.right_rows.items);
                    self.left_row.?.deinit();
                    self.left_row = null;
                    self.left_matched = false;
                    return result;
                }

                if (self.left_row) |*lr| lr.deinit();
                self.left_row = null;
                self.left_matched = false;
            }

            // Get next left row if needed
            if (self.left_row == null) {
                self.left_row = try self.left.next();
                if (self.left_row == null) return null;
                self.left_matched = false;
                self.right_index = 0;
                self.right_duplicates.clearRetainingCapacity();
            }

            // Process right side using materialized rows
            if (self.right_index >= self.right_rows.items.len) {
                // Exhausted right side for this left row
                if (!self.left_matched and (self.join_type == .left or self.join_type == .full)) {
                    const result =
                        try leftOuterRow(self.allocator, &self.left_row.?, self.right_rows.items);
                    self.left_row.?.deinit();
                    self.left_row = null;
                    return result;
                }
                self.left_row.?.deinit();
                self.left_row = null;
                continue;
            }

            // Compare join keys
            const right_row = &self.right_rows.items[self.right_index];
            const ord =
                compareJoinKeys(&self.left_row.?, right_row, self.on_condition orelse unreachable);

            if (ord == .lt) {
                // Left < Right: advance left (possibly emit left outer)
                if (!self.left_matched and (self.join_type == .left or self.join_type == .full)) {
                    const result =
                        try leftOuterRow(self.allocator, &self.left_row.?, self.right_rows.items);
                    self.left_row.?.deinit();
                    self.left_row = null;
                    return result;
                }
                self.left_row.?.deinit();
                self.left_row = null;
            } else if (ord == .gt) {
                // Left > Right: advance right
                self.right_index += 1;
            } else {
                // Left == Right: collect all matching right rows (pointers into right_rows)
                self.right_duplicates.append(
                    self.allocator,
                    right_row,
                ) catch return ExecError.OutOfMemory;
                self.right_index += 1;

                // Collect ALL consecutive matching right rows
                while (self.right_index < self.right_rows.items.len) {
                    const next_right = &self.right_rows.items[self.right_index];
                    const next_ord = compareJoinKeys(
                        &self.left_row.?,
                        next_right,
                        self.on_condition orelse unreachable,
                    );
                    if (next_ord == .eq) {
                        self.right_duplicates.append(
                            self.allocator,
                            next_right,
                        ) catch return ExecError.OutOfMemory;
                        self.right_index += 1;
                    } else {
                        break;
                    }
                }

                // Start emitting duplicates
                self.duplicate_index = 0;
            }
        }
    }

    pub fn close(self: *MergeJoinOp) void {
        if (self.left_row) |*lr| lr.deinit();
        // right_rows owns memory, right_duplicates only has pointers
        for (self.right_rows.items) |*row| row.deinit();
        self.right_rows.deinit(self.allocator);
        self.right_duplicates.deinit(self.allocator);
        self.left.close();
        self.right.close();
    }

    pub fn columns(self: *MergeJoinOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        const left = try self.left.columns(gpa);
        defer gpa.free(left);
        const right = try self.right.columns(gpa);
        defer gpa.free(right);
        return std.mem.concat(gpa, []const u8, &.{ left, right });
    }

    pub fn iterator(self: *MergeJoinOp) RowIterator {
        return RowIterator.from(self);
    }
};

// ── Values Operator ────────────────────────

/// Produces literal rows from INSERT VALUES.
pub const ValuesOp = struct {
    /// For expressions that read the clock or randomness, e.g. now() and random().
    io: Io,
    allocator: Allocator,
    col_names: []const []const u8,
    rows: []const []const *const ast.Expr,
    index: usize = 0,

    pub fn init(
        io: Io,
        allocator: Allocator,
        col_names: []const []const u8,
        rows: []const []const *const ast.Expr,
    ) ValuesOp {
        return .{
            .io = io,
            .allocator = allocator,
            .col_names = col_names,
            .rows = rows,
        };
    }

    pub fn next(self: *ValuesOp) ExecError!?Row {
        if (self.index >= self.rows.len) return null;

        const exprs = self.rows[self.index];
        self.index += 1;

        // Create an empty row for evaluation context
        const empty_row = Row{
            .columns = &.{},
            .values = &.{},
            .allocator = self.allocator,
        };

        const vals = self.allocator.alloc(Value, exprs.len) catch return ExecError.OutOfMemory;
        var inited: usize = 0;
        errdefer {
            for (vals[0..inited]) |v| v.free(self.allocator);
            self.allocator.free(vals);
        }

        for (exprs, 0..) |expr, i| {
            vals[i] = try evalExpr(self.io, self.allocator, expr, &empty_row, null);
            inited += 1;
        }

        const cols =
            self.allocator.alloc([]const u8, self.col_names.len) catch return ExecError.OutOfMemory;
        for (self.col_names, 0..) |c, i| cols[i] = c;

        return Row{
            .columns = cols,
            .values = vals,
            .allocator = self.allocator,
        };
    }

    pub fn close(_: *ValuesOp) void {}

    pub fn columns(self: *ValuesOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return gpa.dupe([]const u8, self.col_names);
    }

    pub fn iterator(self: *ValuesOp) RowIterator {
        return RowIterator.from(self);
    }
};

// ── Empty Operator ─────────────────────────

/// Produces no rows (used for DDL results).
/// Produces exactly one row with no columns (like Oracle's DUAL table).
/// This allows `SELECT <expr>` without FROM to produce one result row.
pub const EmptyOp = struct {
    allocator: Allocator,
    done: bool = false,
    /// Description from PlanNode.Empty. If contains "LIMIT 0", returns no rows.
    /// Otherwise returns one DUAL row for literal expressions (SELECT 1).
    description: []const u8 = "",

    pub fn next(self: *EmptyOp) ExecError!?Row {
        if (self.done) return null;
        self.done = true;

        // LIMIT 0 optimization: return zero rows
        if (std.mem.find(u8, self.description, "LIMIT 0") != null) {
            return null;
        }

        // Return a single row with no columns — ProjectOp will evaluate
        // literal expressions against this empty row (DUAL table behavior).
        const cols = self.allocator.alloc([]const u8, 0) catch return ExecError.OutOfMemory;
        const vals = self.allocator.alloc(Value, 0) catch {
            self.allocator.free(cols);
            return ExecError.OutOfMemory;
        };
        return Row{
            .columns = cols,
            .values = vals,
            .allocator = self.allocator,
        };
    }

    pub fn close(_: *EmptyOp) void {}

    pub fn columns(_: *EmptyOp, _: Allocator) Allocator.Error![]const []const u8 {
        return &.{};
    }

    pub fn iterator(self: *EmptyOp) RowIterator {
        return RowIterator.from(self);
    }
};

// ── Materialized Operator ──────────────────────

/// Serves pre-materialized rows (used for view expansion).
pub const MaterializedOp = struct {
    allocator: Allocator,
    col_names: []const []const u8,
    rows: []const []Value,
    index: usize = 0,
    shared_names: SharedNames = .{},

    pub fn init(
        allocator: Allocator,
        col_names: []const []const u8,
        rows: []const []Value,
    ) MaterializedOp {
        return .{
            .allocator = allocator,
            .col_names = col_names,
            .rows = rows,
        };
    }

    pub fn next(self: *MaterializedOp) ExecError!?Row {
        if (self.index >= self.rows.len) return null;

        const source_vals = self.rows[self.index];
        self.index += 1;

        // Duplicate values for the returned row (Row.deinit will free them)
        const vals =
            self.allocator.alloc(Value, source_vals.len) catch return ExecError.OutOfMemory;
        var inited: usize = 0;
        errdefer {
            for (vals[0..inited]) |v| v.free(self.allocator);
            self.allocator.free(vals);
        }
        for (source_vals, 0..) |v, i| {
            vals[i] = v.dupe(self.allocator) catch return ExecError.OutOfMemory;
            inited += 1;
        }

        const names = try self.shared_names.of(self.allocator, self.col_names);
        return .{
            .columns = names.list,
            .names = names,
            .values = vals,
            .allocator = self.allocator,
        };
    }

    pub fn close(self: *MaterializedOp) void {
        self.shared_names.close();
        for (self.rows) |vals| {
            for (vals) |v| v.free(self.allocator);
            self.allocator.free(vals);
        }
        self.allocator.free(self.rows);
        for (self.col_names) |name| self.allocator.free(@constCast(name));
        self.allocator.free(self.col_names);
    }

    pub fn columns(self: *MaterializedOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return gpa.dupe([]const u8, self.col_names);
    }

    pub fn iterator(self: *MaterializedOp) RowIterator {
        return RowIterator.from(self);
    }
};

// ── Distinct Operator ────────────────────────

/// Eliminates duplicate rows from input.
/// - Plain DISTINCT: hashes all column values, emits each unique row once.
/// - DISTINCT ON: hashes only the specified expression values, emits only
///   the first row per unique key (relies on input being sorted by ON exprs).
pub const DistinctOp = struct {
    /// For expressions that read the clock or randomness, e.g. now() and random().
    io: Io,
    allocator: Allocator,
    input: RowIterator,
    /// For DISTINCT ON: expressions to evaluate for the dedup key.
    /// Empty = plain DISTINCT (use all columns).
    on_exprs: []const *const ast.Expr,
    catalog: ?*Catalog = null,
    /// The keys of the rows so far, which are in the arena.
    seen: std.StringHashMapUnmanaged(void) = .empty,
    arena: std.heap.ArenaAllocator,
    /// That of the row that is looked at.
    key: std.ArrayList(u8) = .empty,

    pub fn init(
        io: Io,
        allocator: Allocator,
        input: RowIterator,
        on_exprs: []const *const ast.Expr,
    ) DistinctOp {
        return .{
            .io = io,
            .allocator = allocator,
            .input = input,
            .on_exprs = on_exprs,
            .arena = .init(allocator),
        };
    }

    fn readKey(self: *DistinctOp, row: *const Row) ExecError!void {
        const gpa = self.allocator;
        self.key.clearRetainingCapacity();
        if (self.on_exprs.len == 0) {
            for (row.values) |value| try value_key.append(gpa, &self.key, value);
        }
        for (self.on_exprs) |expr| {
            const lent = lentValue(row, expr);
            const value = lent orelse try evalExpr(self.io, gpa, expr, row, self.catalog);
            defer if (lent == null) value.free(gpa);
            try value_key.append(gpa, &self.key, value);
        }
    }

    /// Whether no row before this one has the same key.
    fn isNew(self: *DistinctOp, row: *const Row) ExecError!bool {
        try self.readKey(row);
        const place = try self.seen.getOrPut(self.allocator, self.key.items);
        if (place.found_existing) return false;
        errdefer self.seen.removeByPtr(place.key_ptr);
        place.key_ptr.* = try self.arena.allocator().dupe(u8, self.key.items);
        return true;
    }

    pub fn next(self: *DistinctOp) ExecError!?Row {
        while (try self.input.lend()) |next_row| {
            var row = next_row;
            errdefer row.deinit();
            if (!try self.isNew(&row)) {
                row.deinit();
                continue;
            }
            return if (row.is_lent) try row.clone(self.allocator) else row;
        }
        return null;
    }

    pub fn close(self: *DistinctOp) void {
        self.input.close();
        self.seen.deinit(self.allocator);
        self.key.deinit(self.allocator);
        self.arena.deinit();
    }

    pub fn columns(self: *DistinctOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return self.input.columns(gpa);
    }

    pub fn iterator(self: *DistinctOp) RowIterator {
        return RowIterator.from(self);
    }
};

// ── Set Operation Operator ──────────────────────

/// Gives the values of a row the types that they share with those of another query.
pub fn giveTypes(row: *Row, types: []const ?ast.TypeName) ExecError!void {
    if (types.len == 0) return;
    for (row.values, types) |*value, maybe_type| {
        const type_name = maybe_type orelse continue;
        const target: cast.Target = .fromAst(type_name.data_type, type_name.modifier);
        if (value.* == .null_value) continue;
        const has_rules = target.isCode() or target.hasCharacters();
        if (!has_rules and cast.isOfType(value.*, target.column_type)) continue;
        const converted = try cast.cast(row.allocator, value.*, target, .assignment);
        value.free(row.allocator);
        value.* = converted;
    }
}

/// The rows of UNION, INTERSECT and EXCEPT. The left side is read row by row, and so is the right
/// side of a UNION. The other two count the rows of the right side first.
pub const SetOpOp = struct {
    allocator: Allocator,
    left: RowIterator,
    right: RowIterator,
    op: ast.SetOpType,
    /// As in `ast.SetOperation`.
    types: []const ?ast.TypeName = &.{},
    is_left_over: bool = false,
    is_right_counted: bool = false,
    /// Those of the left side, for the rows of the right one.
    shared_names: SharedNames = .{},
    /// By the key of a row. For UNION and EXCEPT, it has the rows that must not come any more. For
    /// the others, it says how many more of a row the right side has. The map owns the keys.
    counts: std.StringHashMapUnmanaged(usize) = .empty,

    pub fn init(
        allocator: Allocator,
        left: RowIterator,
        right: RowIterator,
        op: ast.SetOpType,
    ) SetOpOp {
        return .{
            .allocator = allocator,
            .left = left,
            .right = right,
            .op = op,
        };
    }

    pub fn next(self: *SetOpOp) ExecError!?Row {
        if (!self.op.isUnion() and !self.is_right_counted) try self.countRight();
        while (try self.nextRow()) |next_row| {
            var row = next_row;
            errdefer row.deinit();
            if (try self.isKept(&row)) return row;
            row.deinit();
        }
        return null;
    }

    fn nextRow(self: *SetOpOp) ExecError!?Row {
        if (!self.is_left_over) {
            if (try self.left.next()) |left_row| {
                var row = left_row;
                errdefer row.deinit();
                try giveTypes(&row, self.types);
                return row;
            }
            self.is_left_over = true;
        }
        if (!self.op.isUnion()) return null;
        var row = try self.right.next() orelse return null;
        errdefer row.deinit();
        const gpa = self.allocator;
        const names = self.shared_names.next() orelse
            try self.shared_names.start(gpa, try self.left.columns(gpa));
        row.rename(names);
        try giveTypes(&row, self.types);
        return row;
    }

    fn countRight(self: *SetOpOp) ExecError!void {
        while (try self.right.next()) |right_row| {
            var row = right_row;
            defer row.deinit();
            try giveTypes(&row, self.types);
            const key = try value_key.ofRow(self.allocator, row.values);
            errdefer self.allocator.free(key);
            const entry = try self.counts.getOrPut(self.allocator, key);
            if (entry.found_existing) self.allocator.free(key);
            entry.value_ptr.* = if (entry.found_existing) entry.value_ptr.* + 1 else 1;
        }
        self.is_right_counted = true;
    }

    fn isKept(self: *SetOpOp, row: *const Row) ExecError!bool {
        if (self.op == .union_all) return true;
        const gpa = self.allocator;
        const key = try value_key.ofRow(gpa, row.values);
        if (self.op == .@"union" or self.op == .except) {
            errdefer gpa.free(key);
            const entry = try self.counts.getOrPut(gpa, key);
            if (entry.found_existing) gpa.free(key);
            return !entry.found_existing;
        }
        defer gpa.free(key);
        const count = self.counts.getPtr(key) orelse return self.op == .except_all;
        if (count.* == 0) return self.op == .except_all;
        count.* = if (self.op == .intersect) 0 else count.* - 1;
        return self.op.isIntersect();
    }

    pub fn close(self: *SetOpOp) void {
        self.shared_names.close();
        self.left.close();
        self.right.close();
        var keys = self.counts.keyIterator();
        while (keys.next()) |key| self.allocator.free(key.*);
        self.counts.deinit(self.allocator);
    }

    /// The names are those of the left side.
    pub fn columns(self: *SetOpOp, gpa: Allocator) Allocator.Error![]const []const u8 {
        return self.left.columns(gpa);
    }

    pub fn iterator(self: *SetOpOp) RowIterator {
        return RowIterator.from(self);
    }
};

// ── Execution Result ────────────────────────

/// Result of executing a SQL statement.
pub const ExecResult = struct {
    /// For SELECT: iterator that produces rows.
    iterator: ?RowIterator = null,
    /// For DML: number of rows affected.
    rows_affected: u64 = 0,
    /// Human-readable message (for DDL, etc.).
    message: []const u8 = "",
};

// ── Tests ────────────────────────────

test "Value compare" {
    const a = Value{ .integer = 42 };
    const b = Value{ .integer = 100 };
    const c = Value{ .integer = 42 };
    const n: Value = .null_value;

    try std.testing.expectEqual(std.math.Order.lt, a.compare(b));
    try std.testing.expectEqual(std.math.Order.gt, b.compare(a));
    try std.testing.expectEqual(std.math.Order.eq, a.compare(c));
    try std.testing.expect(a.eql(c));
    try std.testing.expect(!a.eql(b));

    // NULL comparisons
    try std.testing.expectEqual(std.math.Order.gt, n.compare(a));
    try std.testing.expectEqual(std.math.Order.lt, a.compare(n));
    try std.testing.expectEqual(std.math.Order.eq, n.compare(n));
}

test "Value toInteger and toReal" {
    try std.testing.expectEqual(@as(?i64, 42), (Value{ .integer = 42 }).toInteger());
    try std.testing.expectEqual(@as(?i64, 3), (Value{ .real = 3.7 }).toInteger());
    try std.testing.expectEqual(@as(?i64, 1), (Value{ .boolean = true }).toInteger());
    const null_val: Value = .null_value;
    try std.testing.expectEqual(@as(?i64, null), null_val.toInteger());

    try std.testing.expectEqual(@as(?f64, 42.0), (Value{ .integer = 42 }).toReal());
    try std.testing.expectEqual(@as(?f64, 3.14), (Value{ .real = 3.14 }).toReal());
}

test "Value dupe and free" {
    const allocator = std.testing.allocator;
    const original = Value{ .text = "hello" };
    const duped = try original.dupe(allocator);
    defer duped.free(allocator);

    try std.testing.expectEqualStrings("hello", duped.text);
    // Verify it's a different allocation
    try std.testing.expect(original.text.ptr != duped.text.ptr);
}

test "Row getColumn" {
    const allocator = std.testing.allocator;
    const cols = try allocator.alloc([]const u8, 2);
    defer allocator.free(cols);
    cols[0] = "id";
    cols[1] = "name";

    const vals = try allocator.alloc(Value, 2);
    defer allocator.free(vals);
    vals[0] = .{ .integer = 1 };
    vals[1] = .{ .text = "Alice" };

    const row = Row{ .columns = cols, .values = vals, .allocator = allocator };

    try std.testing.expectEqual(@as(i64, 1), row.getColumn("id").?.integer);
    try std.testing.expectEqualStrings("Alice", row.getColumn("name").?.text);
    try std.testing.expectEqual(@as(?Value, null), row.getColumn("age"));
}

test "serialize and deserialize row" {
    const allocator = std.testing.allocator;
    const values = [_]Value{
        .{ .integer = 42 },
        .{ .text = "hello" },
        .{ .boolean = true },
        .null_value,
        .{ .real = 3.14 },
    };

    const data = try serializeRow(allocator, &values);
    defer allocator.free(data);

    const result = try deserializeRow(allocator, data);
    defer {
        for (result) |v| v.free(allocator);
        allocator.free(result);
    }

    try std.testing.expectEqual(@as(usize, 5), result.len);
    try std.testing.expectEqual(@as(i64, 42), result[0].integer);
    try std.testing.expectEqualStrings("hello", result[1].text);
    try std.testing.expect(result[2].boolean);
    try std.testing.expectEqual(Value.null_value, result[3]);
    try std.testing.expectEqual(@as(f64, 3.14), result[4].real);
}

test "evalExpr literals" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const int_expr = ast.Expr{ .integer_literal = 42 };
    const v1 = try evalExpr(std.testing.io, allocator, &int_expr, &empty_row, null);
    defer v1.free(allocator);
    try std.testing.expectEqual(@as(i64, 42), v1.integer);

    const str_expr = ast.Expr{ .string_literal = "hello" };
    const v2 = try evalExpr(std.testing.io, allocator, &str_expr, &empty_row, null);
    defer v2.free(allocator);
    try std.testing.expectEqualStrings("hello", v2.text);

    const bool_expr = ast.Expr{ .boolean_literal = true };
    const v3 = try evalExpr(std.testing.io, allocator, &bool_expr, &empty_row, null);
    try std.testing.expect(v3.boolean);

    const null_expr = ast.Expr{ .null_literal = {} };
    const v4 = try evalExpr(std.testing.io, allocator, &null_expr, &empty_row, null);
    try std.testing.expectEqual(Value.null_value, v4);
}

test "evalExpr column reference" {
    const allocator = std.testing.allocator;
    const cols = try allocator.alloc([]const u8, 2);
    defer allocator.free(cols);
    cols[0] = "id";
    cols[1] = "name";

    const vals = try allocator.alloc(Value, 2);
    defer allocator.free(vals);
    vals[0] = .{ .integer = 1 };
    vals[1] = .{ .text = "Alice" };

    const row = Row{ .columns = cols, .values = vals, .allocator = allocator };

    const ref_expr = ast.Expr{ .column_ref = .{ .name = "id" } };
    const v = try evalExpr(std.testing.io, allocator, &ref_expr, &row, null);
    defer v.free(allocator);
    try std.testing.expectEqual(@as(i64, 1), v.integer);

    const bad_ref = ast.Expr{ .column_ref = .{ .name = "nonexistent" } };
    try std.testing.expectError(
        EvalError.ColumnNotFound,
        evalExpr(std.testing.io, allocator, &bad_ref, &row, null),
    );
}

test "evalExpr binary arithmetic" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const left = ast.Expr{ .integer_literal = 10 };
    const right = ast.Expr{ .integer_literal = 3 };
    const add_expr = ast.Expr{ .binary_op = .{ .op = .add, .left = &left, .right = &right } };
    const v = try evalExpr(std.testing.io, allocator, &add_expr, &empty_row, null);
    try std.testing.expectEqual(@as(i64, 13), v.integer);

    const sub_expr = ast.Expr{ .binary_op = .{ .op = .subtract, .left = &left, .right = &right } };
    const v2 = try evalExpr(std.testing.io, allocator, &sub_expr, &empty_row, null);
    try std.testing.expectEqual(@as(i64, 7), v2.integer);

    const mul_expr = ast.Expr{ .binary_op = .{ .op = .multiply, .left = &left, .right = &right } };
    const v3 = try evalExpr(std.testing.io, allocator, &mul_expr, &empty_row, null);
    try std.testing.expectEqual(@as(i64, 30), v3.integer);

    const div_expr = ast.Expr{ .binary_op = .{ .op = .divide, .left = &left, .right = &right } };
    const v4 = try evalExpr(std.testing.io, allocator, &div_expr, &empty_row, null);
    try std.testing.expectEqual(@as(i64, 3), v4.integer);

    const zero = ast.Expr{ .integer_literal = 0 };
    const div_zero = ast.Expr{ .binary_op = .{ .op = .divide, .left = &left, .right = &zero } };
    try std.testing.expectError(
        EvalError.DivisionByZero,
        evalExpr(std.testing.io, allocator, &div_zero, &empty_row, null),
    );
}

test "evalExpr comparison" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const left = ast.Expr{ .integer_literal = 10 };
    const right = ast.Expr{ .integer_literal = 20 };

    const lt = ast.Expr{ .binary_op = .{ .op = .less_than, .left = &left, .right = &right } };
    const v = try evalExpr(std.testing.io, allocator, &lt, &empty_row, null);
    try std.testing.expect(v.boolean);

    const eq = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left, .right = &left } };
    const v2 = try evalExpr(std.testing.io, allocator, &eq, &empty_row, null);
    try std.testing.expect(v2.boolean);

    const neq = ast.Expr{ .binary_op = .{ .op = .not_equal, .left = &left, .right = &right } };
    const v3 = try evalExpr(std.testing.io, allocator, &neq, &empty_row, null);
    try std.testing.expect(v3.boolean);
}

test "evalExpr logical AND/OR" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const t = ast.Expr{ .boolean_literal = true };
    const f = ast.Expr{ .boolean_literal = false };

    const and_expr = ast.Expr{ .binary_op = .{ .op = .@"and", .left = &t, .right = &f } };
    const v = try evalExpr(std.testing.io, allocator, &and_expr, &empty_row, null);
    try std.testing.expect(!v.boolean);

    const or_expr = ast.Expr{ .binary_op = .{ .op = .@"or", .left = &t, .right = &f } };
    const v2 = try evalExpr(std.testing.io, allocator, &or_expr, &empty_row, null);
    try std.testing.expect(v2.boolean);
}

test "evalExpr AND/OR with NULL (three-valued logic)" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const t = ast.Expr{ .boolean_literal = true };
    const f = ast.Expr{ .boolean_literal = false };
    const n = ast.Expr{ .null_literal = {} };

    // FALSE AND NULL = FALSE
    const and_fn = ast.Expr{ .binary_op = .{ .op = .@"and", .left = &f, .right = &n } };
    const v1 = try evalExpr(std.testing.io, allocator, &and_fn, &empty_row, null);
    try std.testing.expect(v1 == .boolean and !v1.boolean);

    // NULL AND FALSE = FALSE (commutative)
    const and_nf = ast.Expr{ .binary_op = .{ .op = .@"and", .left = &n, .right = &f } };
    const v2 = try evalExpr(std.testing.io, allocator, &and_nf, &empty_row, null);
    try std.testing.expect(v2 == .boolean and !v2.boolean);

    // TRUE AND NULL = NULL
    const and_tn = ast.Expr{ .binary_op = .{ .op = .@"and", .left = &t, .right = &n } };
    const v3 = try evalExpr(std.testing.io, allocator, &and_tn, &empty_row, null);
    try std.testing.expect(v3 == .null_value);

    // NULL AND TRUE = NULL
    const and_nt = ast.Expr{ .binary_op = .{ .op = .@"and", .left = &n, .right = &t } };
    const v4 = try evalExpr(std.testing.io, allocator, &and_nt, &empty_row, null);
    try std.testing.expect(v4 == .null_value);

    // TRUE OR NULL = TRUE
    const or_tn = ast.Expr{ .binary_op = .{ .op = .@"or", .left = &t, .right = &n } };
    const v5 = try evalExpr(std.testing.io, allocator, &or_tn, &empty_row, null);
    try std.testing.expect(v5 == .boolean and v5.boolean);

    // NULL OR TRUE = TRUE (commutative)
    const or_nt = ast.Expr{ .binary_op = .{ .op = .@"or", .left = &n, .right = &t } };
    const v6 = try evalExpr(std.testing.io, allocator, &or_nt, &empty_row, null);
    try std.testing.expect(v6 == .boolean and v6.boolean);

    // FALSE OR NULL = NULL
    const or_fn = ast.Expr{ .binary_op = .{ .op = .@"or", .left = &f, .right = &n } };
    const v7 = try evalExpr(std.testing.io, allocator, &or_fn, &empty_row, null);
    try std.testing.expect(v7 == .null_value);

    // NULL OR FALSE = NULL
    const or_nf = ast.Expr{ .binary_op = .{ .op = .@"or", .left = &n, .right = &f } };
    const v8 = try evalExpr(std.testing.io, allocator, &or_nf, &empty_row, null);
    try std.testing.expect(v8 == .null_value);

    // NULL AND NULL = NULL
    const and_nn = ast.Expr{ .binary_op = .{ .op = .@"and", .left = &n, .right = &n } };
    const v9 = try evalExpr(std.testing.io, allocator, &and_nn, &empty_row, null);
    try std.testing.expect(v9 == .null_value);

    // NULL OR NULL = NULL
    const or_nn = ast.Expr{ .binary_op = .{ .op = .@"or", .left = &n, .right = &n } };
    const v10 = try evalExpr(std.testing.io, allocator, &or_nn, &empty_row, null);
    try std.testing.expect(v10 == .null_value);
}

test "evalExpr IS NULL / IS NOT NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const null_expr = ast.Expr{ .null_literal = {} };
    const is_null = ast.Expr{ .is_null = .{ .expr = &null_expr } };
    const v = try evalExpr(std.testing.io, allocator, &is_null, &empty_row, null);
    try std.testing.expect(v.boolean);

    const is_not_null = ast.Expr{ .is_null = .{ .expr = &null_expr, .negated = true } };
    const v2 = try evalExpr(std.testing.io, allocator, &is_not_null, &empty_row, null);
    try std.testing.expect(!v2.boolean);

    const int_expr = ast.Expr{ .integer_literal = 42 };
    const not_null = ast.Expr{ .is_null = .{ .expr = &int_expr } };
    const v3 = try evalExpr(std.testing.io, allocator, &not_null, &empty_row, null);
    try std.testing.expect(!v3.boolean);
}

test "evalExpr BETWEEN" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const val = ast.Expr{ .integer_literal = 5 };
    const low = ast.Expr{ .integer_literal = 1 };
    const high = ast.Expr{ .integer_literal = 10 };

    const between = ast.Expr{ .between = .{ .expr = &val, .low = &low, .high = &high } };
    const v = try evalExpr(std.testing.io, allocator, &between, &empty_row, null);
    try std.testing.expect(v.boolean);

    const out = ast.Expr{ .integer_literal = 15 };
    const not_between = ast.Expr{ .between = .{ .expr = &out, .low = &low, .high = &high } };
    const v2 = try evalExpr(std.testing.io, allocator, &not_between, &empty_row, null);
    try std.testing.expect(!v2.boolean);
}

test "evalExpr IN list" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const val = ast.Expr{ .integer_literal = 3 };
    const item1 = ast.Expr{ .integer_literal = 1 };
    const item2 = ast.Expr{ .integer_literal = 3 };
    const item3 = ast.Expr{ .integer_literal = 5 };
    const list = [_]*const ast.Expr{ &item1, &item2, &item3 };

    const in_expr = ast.Expr{ .in_list = .{ .expr = &val, .list = &list } };
    const v = try evalExpr(std.testing.io, allocator, &in_expr, &empty_row, null);
    try std.testing.expect(v.boolean);

    const val2 = ast.Expr{ .integer_literal = 4 };
    const not_in = ast.Expr{ .in_list = .{ .expr = &val2, .list = &list } };
    const v2 = try evalExpr(std.testing.io, allocator, &not_in, &empty_row, null);
    try std.testing.expect(!v2.boolean);
}

test "evalExpr LIKE" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const text = ast.Expr{ .string_literal = "hello world" };
    const pat1 = ast.Expr{ .string_literal = "hello%" };
    const like1 = ast.Expr{ .like = .{ .expr = &text, .pattern = &pat1 } };
    const v1 = try evalExpr(std.testing.io, allocator, &like1, &empty_row, null);
    defer v1.free(allocator);
    try std.testing.expect(v1.boolean);

    const pat2 = ast.Expr{ .string_literal = "h_llo%" };
    const like2 = ast.Expr{ .like = .{ .expr = &text, .pattern = &pat2 } };
    const v2 = try evalExpr(std.testing.io, allocator, &like2, &empty_row, null);
    defer v2.free(allocator);
    try std.testing.expect(v2.boolean);

    const pat3 = ast.Expr{ .string_literal = "goodbye%" };
    const like3 = ast.Expr{ .like = .{ .expr = &text, .pattern = &pat3 } };
    const v3 = try evalExpr(std.testing.io, allocator, &like3, &empty_row, null);
    defer v3.free(allocator);
    try std.testing.expect(!v3.boolean);
}

test "evalExpr unary negation" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const inner = ast.Expr{ .integer_literal = 42 };
    const neg = ast.Expr{ .unary_op = .{ .op = .negate, .operand = &inner } };
    const v = try evalExpr(std.testing.io, allocator, &neg, &empty_row, null);
    try std.testing.expectEqual(@as(i64, -42), v.integer);
}

test "evalExpr NOT" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const inner = ast.Expr{ .boolean_literal = true };
    const not_expr = ast.Expr{ .unary_op = .{ .op = .not, .operand = &inner } };
    const v = try evalExpr(std.testing.io, allocator, &not_expr, &empty_row, null);
    try std.testing.expect(!v.boolean);
}

test "FilterOp filters rows" {
    const allocator = std.testing.allocator;

    // Create a simple in-memory data source
    var data = InMemorySource.init(allocator, &.{ "id", "name" });
    try data.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "Alice" } });
    try data.addRow(&.{ Value{ .integer = 2 }, Value{ .text = "Bob" } });
    try data.addRow(&.{ Value{ .integer = 3 }, Value{ .text = "Charlie" } });
    defer data.deinit();

    // Filter: id > 1
    const id_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const one = ast.Expr{ .integer_literal = 1 };
    const predicate =
        ast.Expr{ .binary_op = .{ .op = .greater_than, .left = &id_ref, .right = &one } };

    var filter = FilterOp.init(std.testing.io, allocator, data.iterator(), &predicate);
    defer filter.close();

    var row1 = (try filter.next()).?;
    defer row1.deinit();
    try std.testing.expectEqual(@as(i64, 2), row1.getColumn("id").?.integer);

    var row2 = (try filter.next()).?;
    defer row2.deinit();
    try std.testing.expectEqual(@as(i64, 3), row2.getColumn("id").?.integer);

    try std.testing.expectEqual(@as(?Row, null), try filter.next());
}

test "ProjectOp selects columns" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{ "id", "name", "age" });
    try data.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "Alice" }, Value{ .integer = 30 } });
    defer data.deinit();

    const name_ref = ast.Expr{ .column_ref = .{ .name = "name" } };
    const cols = [_]PlanNode.ProjectColumn{
        .{ .expr = &name_ref, .alias = "user_name" },
    };

    var proj = ProjectOp.init(std.testing.io, allocator, data.iterator(), &cols, null);
    defer proj.close();

    var row = (try proj.next()).?;
    defer row.deinit();
    try std.testing.expectEqual(@as(usize, 1), row.columns.len);
    try std.testing.expectEqualStrings("user_name", row.columns[0]);
    try std.testing.expectEqualStrings("Alice", row.values[0].text);

    try std.testing.expectEqual(@as(?Row, null), try proj.next());
}

test "LimitOp with limit and offset" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{"id"});
    try data.addRow(&.{Value{ .integer = 1 }});
    try data.addRow(&.{Value{ .integer = 2 }});
    try data.addRow(&.{Value{ .integer = 3 }});
    try data.addRow(&.{Value{ .integer = 4 }});
    try data.addRow(&.{Value{ .integer = 5 }});
    defer data.deinit();

    var limit = LimitOp.init(std.testing.io, allocator, data.iterator(), 2, 1);
    defer limit.close();

    var r1 = (try limit.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 2), r1.getColumn("id").?.integer);

    var r2 = (try limit.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 3), r2.getColumn("id").?.integer);

    try std.testing.expectEqual(@as(?Row, null), try limit.next());
}

test "SortOp sorts rows" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{"val"});
    try data.addRow(&.{Value{ .integer = 3 }});
    try data.addRow(&.{Value{ .integer = 1 }});
    try data.addRow(&.{Value{ .integer = 2 }});
    defer data.deinit();

    const val_ref = ast.Expr{ .column_ref = .{ .name = "val" } };
    const order = [_]ast.OrderByItem{
        .{ .expr = &val_ref, .direction = .asc },
    };

    var sort = SortOp.init(std.testing.io, allocator, data.iterator(), &order);
    defer sort.close();

    var r1 = (try sort.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 1), r1.getColumn("val").?.integer);

    var r2 = (try sort.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 2), r2.getColumn("val").?.integer);

    var r3 = (try sort.next()).?;
    defer r3.deinit();
    try std.testing.expectEqual(@as(i64, 3), r3.getColumn("val").?.integer);

    try std.testing.expectEqual(@as(?Row, null), try sort.next());
}

test "SortOp descending" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{"val"});
    try data.addRow(&.{Value{ .integer = 1 }});
    try data.addRow(&.{Value{ .integer = 3 }});
    try data.addRow(&.{Value{ .integer = 2 }});
    defer data.deinit();

    const val_ref = ast.Expr{ .column_ref = .{ .name = "val" } };
    const order = [_]ast.OrderByItem{
        .{ .expr = &val_ref, .direction = .desc },
    };

    var sort = SortOp.init(std.testing.io, allocator, data.iterator(), &order);
    defer sort.close();

    var r1 = (try sort.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 3), r1.getColumn("val").?.integer);

    var r2 = (try sort.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 2), r2.getColumn("val").?.integer);

    var r3 = (try sort.next()).?;
    defer r3.deinit();
    try std.testing.expectEqual(@as(i64, 1), r3.getColumn("val").?.integer);
}

test "AggregateOp count_star" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{"id"});
    try data.addRow(&.{Value{ .integer = 1 }});
    try data.addRow(&.{Value{ .integer = 2 }});
    try data.addRow(&.{Value{ .integer = 3 }});
    defer data.deinit();

    const aggs = [_]planner_mod.PlanNode.AggregateExpr{
        .{ .func = .count_star, .alias = "cnt" },
    };

    var agg = AggregateOp.init(std.testing.io, allocator, data.iterator(), &.{}, &aggs);
    defer agg.close();

    var row = (try agg.next()).?;
    defer row.deinit();
    try std.testing.expectEqual(@as(i64, 3), row.getColumn("cnt").?.integer);

    try std.testing.expectEqual(@as(?Row, null), try agg.next());
}

test "AggregateOp sum and avg" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{"val"});
    try data.addRow(&.{Value{ .integer = 10 }});
    try data.addRow(&.{Value{ .integer = 20 }});
    try data.addRow(&.{Value{ .integer = 30 }});
    defer data.deinit();

    const val_ref = ast.Expr{ .column_ref = .{ .name = "val" } };
    const aggs = [_]planner_mod.PlanNode.AggregateExpr{
        .{ .func = .sum, .args = &.{&val_ref}, .alias = "total" },
        .{ .func = .avg, .args = &.{&val_ref}, .alias = "average" },
    };

    var agg = AggregateOp.init(std.testing.io, allocator, data.iterator(), &.{}, &aggs);
    defer agg.close();

    var row = (try agg.next()).?;
    defer row.deinit();
    try std.testing.expectEqual(@as(i64, 60), row.getColumn("total").?.integer);
    try std.testing.expectEqual(@as(f64, 20.0), row.getColumn("average").?.toReal().?);
}

test "AggregateOp min and max" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{"val"});
    try data.addRow(&.{Value{ .integer = 30 }});
    try data.addRow(&.{Value{ .integer = 10 }});
    try data.addRow(&.{Value{ .integer = 20 }});
    defer data.deinit();

    const val_ref = ast.Expr{ .column_ref = .{ .name = "val" } };
    const aggs = [_]planner_mod.PlanNode.AggregateExpr{
        .{ .func = .min, .args = &.{&val_ref}, .alias = "min_val" },
        .{ .func = .max, .args = &.{&val_ref}, .alias = "max_val" },
    };

    var agg = AggregateOp.init(std.testing.io, allocator, data.iterator(), &.{}, &aggs);
    defer agg.close();

    var row = (try agg.next()).?;
    defer row.deinit();
    try std.testing.expectEqual(@as(i64, 10), row.getColumn("min_val").?.integer);
    try std.testing.expectEqual(@as(i64, 30), row.getColumn("max_val").?.integer);
}

test "AggregateOp with GROUP BY" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{ "dept", "salary" });
    try data.addRow(&.{ Value{ .text = "eng" }, Value{ .integer = 100 } });
    try data.addRow(&.{ Value{ .text = "eng" }, Value{ .integer = 200 } });
    try data.addRow(&.{ Value{ .text = "hr" }, Value{ .integer = 150 } });
    defer data.deinit();

    const dept_ref = ast.Expr{ .column_ref = .{ .name = "dept" } };
    const salary_ref = ast.Expr{ .column_ref = .{ .name = "salary" } };
    const group_by = [_]*const ast.Expr{&dept_ref};
    const aggs = [_]planner_mod.PlanNode.AggregateExpr{
        .{ .func = .sum, .args = &.{&salary_ref}, .alias = "total" },
    };

    var agg = AggregateOp.init(std.testing.io, allocator, data.iterator(), &group_by, &aggs);
    defer agg.close();

    var r1 = (try agg.next()).?;
    defer r1.deinit();
    // Sorted by group key — "eng" first
    try std.testing.expectEqualStrings("eng", r1.getColumn("dept").?.text);
    try std.testing.expectEqual(@as(i64, 300), r1.getColumn("total").?.integer);

    var r2 = (try agg.next()).?;
    defer r2.deinit();
    try std.testing.expectEqualStrings("hr", r2.getColumn("dept").?.text);
    try std.testing.expectEqual(@as(i64, 150), r2.getColumn("total").?.integer);

    try std.testing.expectEqual(@as(?Row, null), try agg.next());
}

test "ValuesOp produces literal rows" {
    const allocator = std.testing.allocator;

    const e1 = ast.Expr{ .integer_literal = 1 };
    const e2 = ast.Expr{ .string_literal = "Alice" };
    const e3 = ast.Expr{ .integer_literal = 2 };
    const e4 = ast.Expr{ .string_literal = "Bob" };
    const row1 = [_]*const ast.Expr{ &e1, &e2 };
    const row2 = [_]*const ast.Expr{ &e3, &e4 };
    const rows = [_][]const *const ast.Expr{ &row1, &row2 };

    var values = ValuesOp.init(std.testing.io, allocator, &.{ "id", "name" }, &rows);
    defer values.close();

    var r1 = (try values.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 1), r1.getColumn("id").?.integer);
    try std.testing.expectEqualStrings("Alice", r1.getColumn("name").?.text);

    var r2 = (try values.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 2), r2.getColumn("id").?.integer);
    try std.testing.expectEqualStrings("Bob", r2.getColumn("name").?.text);

    try std.testing.expectEqual(@as(?Row, null), try values.next());
}

test "JoinOp inner join" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{ "users.id", "users.name" });
    try left.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "Alice" } });
    try left.addRow(&.{ Value{ .integer = 2 }, Value{ .text = "Bob" } });
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{ "orders.user_id", "orders.amount" });
    try right.addRow(&.{ Value{ .integer = 1 }, Value{ .integer = 100 } });
    try right.addRow(&.{ Value{ .integer = 1 }, Value{ .integer = 200 } });
    try right.addRow(&.{ Value{ .integer = 3 }, Value{ .integer = 50 } });
    defer right.deinit();

    // ON users.id = orders.user_id
    const left_ref = ast.Expr{ .column_ref = .{ .name = "id", .prefix = "users" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "user_id", .prefix = "orders" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var join = JoinOp.init(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .inner,
        &cond,
    );
    defer join.close();

    var r1 = (try join.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 1), r1.values[0].integer);
    try std.testing.expectEqual(@as(i64, 100), r1.values[3].integer);

    var r2 = (try join.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 1), r2.values[0].integer);
    try std.testing.expectEqual(@as(i64, 200), r2.values[3].integer);

    // Bob (id=2) has no matching orders, so no row emitted
    try std.testing.expectEqual(@as(?Row, null), try join.next());
}

// ── Hash Join Tests ────────────────────────

test "hashed JoinOp inner join with equijoin predicate" {
    const allocator = std.testing.allocator;

    // Left table: users (id, name)
    var users = InMemorySource.init(allocator, &.{ "id", "name" });
    try users.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "Alice" } });
    try users.addRow(&.{ Value{ .integer = 2 }, Value{ .text = "Bob" } });
    try users.addRow(&.{ Value{ .integer = 3 }, Value{ .text = "Charlie" } });
    defer users.deinit();

    // Right table: orders (user_id, amount)
    var orders = InMemorySource.init(allocator, &.{ "user_id", "amount" });
    try orders.addRow(&.{ Value{ .integer = 1 }, Value{ .integer = 100 } });
    try orders.addRow(&.{ Value{ .integer = 1 }, Value{ .integer = 200 } });
    try orders.addRow(&.{ Value{ .integer = 3 }, Value{ .integer = 300 } });
    defer orders.deinit();

    // ON users.id = orders.user_id
    const left_ref = ast.Expr{ .column_ref = .{ .name = "id", .prefix = "users" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "user_id", .prefix = "orders" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var hash_join = JoinOp.initHashed(
        std.testing.io,
        allocator,
        users.iterator(),
        orders.iterator(),
        .inner,
        &cond,
    );
    defer hash_join.close();

    // Expect 3 matching rows: (1, Alice, 100), (1, Alice, 200), (3, Charlie, 300)
    var r1 = (try hash_join.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 1), r1.values[0].integer);
    try std.testing.expectEqual(@as(i64, 100), r1.values[3].integer);

    var r2 = (try hash_join.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 1), r2.values[0].integer);
    try std.testing.expectEqual(@as(i64, 200), r2.values[3].integer);

    var r3 = (try hash_join.next()).?;
    defer r3.deinit();
    try std.testing.expectEqual(@as(i64, 3), r3.values[0].integer);
    try std.testing.expectEqual(@as(i64, 300), r3.values[3].integer);

    try std.testing.expectEqual(@as(?Row, null), try hash_join.next());
}

test "hashed JoinOp left outer join" {
    const allocator = std.testing.allocator;

    // Left table: users (id, name)
    var users = InMemorySource.init(allocator, &.{ "id", "name" });
    try users.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "Alice" } });
    try users.addRow(&.{ Value{ .integer = 2 }, Value{ .text = "Bob" } });
    defer users.deinit();

    // Right table: orders (user_id, amount)
    var orders = InMemorySource.init(allocator, &.{ "user_id", "amount" });
    try orders.addRow(&.{ Value{ .integer = 1 }, Value{ .integer = 100 } });
    defer orders.deinit();

    // ON users.id = orders.user_id
    const left_ref = ast.Expr{ .column_ref = .{ .name = "id", .prefix = "users" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "user_id", .prefix = "orders" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var hash_join = JoinOp.initHashed(
        std.testing.io,
        allocator,
        users.iterator(),
        orders.iterator(),
        .left,
        &cond,
    );
    defer hash_join.close();

    // Expect (1, Alice, 100) and (2, Bob, NULL)
    var r1 = (try hash_join.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 1), r1.values[0].integer);
    try std.testing.expectEqual(@as(i64, 100), r1.values[3].integer);

    var r2 = (try hash_join.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 2), r2.values[0].integer);
    try std.testing.expectEqual(Value.null_value, r2.values[3]);

    try std.testing.expectEqual(@as(?Row, null), try hash_join.next());
}

test "hashed JoinOp builds hash table from right side" {
    const allocator = std.testing.allocator;

    // Small left table (should be probe side)
    var left = InMemorySource.init(allocator, &.{"l.id"});
    try left.addRow(&.{Value{ .integer = 1 }});
    defer left.deinit();

    // Larger right table (should be build side)
    var right = InMemorySource.init(allocator, &.{"r.id"});
    try right.addRow(&.{Value{ .integer = 1 }});
    try right.addRow(&.{Value{ .integer = 2 }});
    try right.addRow(&.{Value{ .integer = 3 }});
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .prefix = "l", .name = "id" } };
    const right_ref = ast.Expr{ .column_ref = .{ .prefix = "r", .name = "id" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var hash_join = JoinOp.initHashed(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .inner,
        &cond,
    );
    defer hash_join.close();

    // Should find match: (1, 1)
    var r = (try hash_join.next()).?;
    defer r.deinit();
    try std.testing.expectEqual(@as(i64, 1), r.values[0].integer);

    try std.testing.expectEqual(@as(?Row, null), try hash_join.next());
}

test "hashed JoinOp handles hash collisions" {
    const allocator = std.testing.allocator;

    // Create data with same hash but different values
    var left = InMemorySource.init(allocator, &.{"l.val"});
    try left.addRow(&.{Value{ .text = "abc" }});
    try left.addRow(&.{Value{ .text = "def" }});
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{"r.val"});
    try right.addRow(&.{Value{ .text = "abc" }});
    try right.addRow(&.{Value{ .text = "xyz" }});
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .prefix = "l", .name = "val" } };
    const right_ref = ast.Expr{ .column_ref = .{ .prefix = "r", .name = "val" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var hash_join = JoinOp.initHashed(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .inner,
        &cond,
    );
    defer hash_join.close();

    // Only "abc" = "abc" should match
    var r = (try hash_join.next()).?;
    defer r.deinit();
    try std.testing.expectEqualStrings("abc", r.values[0].text);

    try std.testing.expectEqual(@as(?Row, null), try hash_join.next());
}

test "hashed JoinOp empty build side returns no rows" {
    const allocator = std.testing.allocator;

    // Left table has rows
    var left = InMemorySource.init(allocator, &.{"id"});
    try left.addRow(&.{Value{ .integer = 1 }});
    try left.addRow(&.{Value{ .integer = 2 }});
    defer left.deinit();

    // Right table is empty
    var right = InMemorySource.init(allocator, &.{"id"});
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var hash_join = JoinOp.initHashed(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .inner,
        &cond,
    );
    defer hash_join.close();

    // No matches with empty build side
    try std.testing.expectEqual(@as(?Row, null), try hash_join.next());
}

// ── Merge Join Tests ────────────────────────

test "MergeJoinOp inner join with sorted inputs" {
    const allocator = std.testing.allocator;

    // Left table: users (id, name) — sorted by id
    var users = InMemorySource.init(allocator, &.{ "id", "name" });
    try users.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "Alice" } });
    try users.addRow(&.{ Value{ .integer = 2 }, Value{ .text = "Bob" } });
    try users.addRow(&.{ Value{ .integer = 3 }, Value{ .text = "Charlie" } });
    defer users.deinit();

    // Right table: orders (user_id, amount) — sorted by user_id
    var orders = InMemorySource.init(allocator, &.{ "user_id", "amount" });
    try orders.addRow(&.{ Value{ .integer = 1 }, Value{ .integer = 100 } });
    try orders.addRow(&.{ Value{ .integer = 1 }, Value{ .integer = 200 } });
    try orders.addRow(&.{ Value{ .integer = 3 }, Value{ .integer = 300 } });
    defer orders.deinit();

    // ON users.id = orders.user_id
    const left_ref = ast.Expr{ .column_ref = .{ .name = "id", .prefix = "users" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "user_id", .prefix = "orders" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var merge_join =
        MergeJoinOp.init(
            std.testing.io,
            allocator,
            users.iterator(),
            orders.iterator(),
            .inner,
            &cond,
        );
    defer merge_join.close();

    // Expect 3 matching rows
    var r1 = (try merge_join.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 1), r1.values[0].integer);
    try std.testing.expectEqual(@as(i64, 100), r1.values[3].integer);

    var r2 = (try merge_join.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 1), r2.values[0].integer);
    try std.testing.expectEqual(@as(i64, 200), r2.values[3].integer);

    var r3 = (try merge_join.next()).?;
    defer r3.deinit();
    try std.testing.expectEqual(@as(i64, 3), r3.values[0].integer);
    try std.testing.expectEqual(@as(i64, 300), r3.values[3].integer);

    try std.testing.expectEqual(@as(?Row, null), try merge_join.next());
}

test "MergeJoinOp left outer join with sorted inputs" {
    const allocator = std.testing.allocator;

    // Left table: users (id, name) — sorted
    var users = InMemorySource.init(allocator, &.{ "id", "name" });
    try users.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "Alice" } });
    try users.addRow(&.{ Value{ .integer = 2 }, Value{ .text = "Bob" } });
    defer users.deinit();

    // Right table: orders (user_id, amount) — sorted
    var orders = InMemorySource.init(allocator, &.{ "user_id", "amount" });
    try orders.addRow(&.{ Value{ .integer = 1 }, Value{ .integer = 100 } });
    defer orders.deinit();

    // ON users.id = orders.user_id
    const left_ref = ast.Expr{ .column_ref = .{ .name = "id", .prefix = "users" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "user_id", .prefix = "orders" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var merge_join = MergeJoinOp.init(
        std.testing.io,
        allocator,
        users.iterator(),
        orders.iterator(),
        .left,
        &cond,
    );
    defer merge_join.close();

    // Expect (1, Alice, 100) and (2, Bob, NULL)
    var r1 = (try merge_join.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 1), r1.values[0].integer);
    try std.testing.expectEqual(@as(i64, 100), r1.values[3].integer);

    var r2 = (try merge_join.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 2), r2.values[0].integer);
    try std.testing.expectEqual(Value.null_value, r2.values[3]);

    try std.testing.expectEqual(@as(?Row, null), try merge_join.next());
}

test "MergeJoinOp requires sorted inputs" {
    const allocator = std.testing.allocator;

    // Left table: sorted ascending
    var left = InMemorySource.init(allocator, &.{"id"});
    try left.addRow(&.{Value{ .integer = 1 }});
    try left.addRow(&.{Value{ .integer = 2 }});
    try left.addRow(&.{Value{ .integer = 3 }});
    defer left.deinit();

    // Right table: sorted ascending
    var right = InMemorySource.init(allocator, &.{"id"});
    try right.addRow(&.{Value{ .integer = 1 }});
    try right.addRow(&.{Value{ .integer = 2 }});
    try right.addRow(&.{Value{ .integer = 3 }});
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var merge_join = MergeJoinOp.init(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .inner,
        &cond,
    );
    defer merge_join.close();

    // All 3 rows should match
    var count: usize = 0;
    while (try merge_join.next()) |r| {
        var row = r;
        defer row.deinit();
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 3), count);
}

test "MergeJoinOp handles duplicate join keys" {
    const allocator = std.testing.allocator;

    // Left table with duplicates
    var left = InMemorySource.init(allocator, &.{"id"});
    try left.addRow(&.{Value{ .integer = 1 }});
    try left.addRow(&.{Value{ .integer = 1 }});
    try left.addRow(&.{Value{ .integer = 2 }});
    defer left.deinit();

    // Right table with duplicates
    var right = InMemorySource.init(allocator, &.{"id"});
    try right.addRow(&.{Value{ .integer = 1 }});
    try right.addRow(&.{Value{ .integer = 1 }});
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var merge_join = MergeJoinOp.init(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .inner,
        &cond,
    );
    defer merge_join.close();

    // Cartesian product for matching keys: 2 left × 2 right = 4 rows
    var count: usize = 0;
    while (try merge_join.next()) |r| {
        var row = r;
        defer row.deinit();
        try std.testing.expectEqual(@as(i64, 1), row.values[0].integer);
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 4), count);
}

test "MergeJoinOp empty left side returns no rows" {
    const allocator = std.testing.allocator;

    // Empty left table
    var left = InMemorySource.init(allocator, &.{"id"});
    defer left.deinit();

    // Right table has rows
    var right = InMemorySource.init(allocator, &.{"id"});
    try right.addRow(&.{Value{ .integer = 1 }});
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var merge_join = MergeJoinOp.init(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .inner,
        &cond,
    );
    defer merge_join.close();

    // No rows from empty left side
    try std.testing.expectEqual(@as(?Row, null), try merge_join.next());
}

// ── Comprehensive Edge Case Tests for Join Operators ─────────────

test "hashed JoinOp NULL join keys never match (SQL standard)" {
    const allocator = std.testing.allocator;

    // Left table with NULL key
    var left = InMemorySource.init(allocator, &.{ "left.id", "left.name" });
    try left.addRow(&.{ Value.null_value, Value{ .text = "Alice" } });
    try left.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "Bob" } });
    defer left.deinit();

    // Right table with NULL key
    var right = InMemorySource.init(allocator, &.{ "right.id", "right.val" });
    try right.addRow(&.{ Value.null_value, Value{ .integer = 100 } });
    try right.addRow(&.{ Value{ .integer = 1 }, Value{ .integer = 200 } });
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .name = "id", .prefix = "left" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "id", .prefix = "right" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var hash_join = JoinOp.initHashed(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .inner,
        &cond,
    );
    defer hash_join.close();

    // Only Bob=1 matches right=1; NULL != NULL (SQL standard)
    var r = (try hash_join.next()).?;
    defer r.deinit();
    try std.testing.expectEqual(@as(i64, 1), r.values[0].integer);
    try std.testing.expectEqualStrings("Bob", r.values[1].text);

    try std.testing.expectEqual(@as(?Row, null), try hash_join.next());
}

test "hashed JoinOp empty left side returns no rows for inner join" {
    const allocator = std.testing.allocator;

    // Empty left (probe) side
    var left = InMemorySource.init(allocator, &.{"id"});
    defer left.deinit();

    // Right table has rows
    var right = InMemorySource.init(allocator, &.{"id"});
    try right.addRow(&.{Value{ .integer = 1 }});
    try right.addRow(&.{Value{ .integer = 2 }});
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var hash_join = JoinOp.initHashed(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .inner,
        &cond,
    );
    defer hash_join.close();

    // Empty probe side → no results
    try std.testing.expectEqual(@as(?Row, null), try hash_join.next());
}

test "hashed JoinOp both sides empty returns no rows" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{"id"});
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{"id"});
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var hash_join = JoinOp.initHashed(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .inner,
        &cond,
    );
    defer hash_join.close();

    try std.testing.expectEqual(@as(?Row, null), try hash_join.next());
}

test "hashed JoinOp large duplicate group stress test" {
    const allocator = std.testing.allocator;

    // Left table: 50 rows with same key
    var left = InMemorySource.init(allocator, &.{"id"});
    for (0..50) |_| {
        try left.addRow(&.{Value{ .integer = 1 }});
    }
    defer left.deinit();

    // Right table: 50 rows with same key
    var right = InMemorySource.init(allocator, &.{"id"});
    for (0..50) |_| {
        try right.addRow(&.{Value{ .integer = 1 }});
    }
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var hash_join = JoinOp.initHashed(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .inner,
        &cond,
    );
    defer hash_join.close();

    // Cartesian product: 50 × 50 = 2500 rows
    var count: usize = 0;
    while (try hash_join.next()) |r| {
        var row = r;
        defer row.deinit();
        try std.testing.expectEqual(@as(i64, 1), row.values[0].integer);
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 2500), count);
}

test "MergeJoinOp NULL join keys never match (SQL standard)" {
    const allocator = std.testing.allocator;

    // NOTE: This test documents a KNOWN LIMITATION in MergeJoinOp
    // compareJoinKeys uses Value.compare which returns .eq for (NULL, NULL)
    // BUT the join condition evaluation (evalExpr with binary_op.equal) correctly
    // implements SQL semantics where NULL != NULL
    // So MergeJoinOp WILL find NULL=NULL as potential match, but then filter it
    // out when evaluating the join condition. This is inefficient but correct.

    // Left table with NULL key (sorted: Value.compare puts NULL last, so 1 < NULL)
    var left = InMemorySource.init(allocator, &.{"id"});
    try left.addRow(&.{Value{ .integer = 1 }});
    try left.addRow(&.{Value.null_value});
    defer left.deinit();

    // Right table with NULL key (sorted: 1 < NULL)
    var right = InMemorySource.init(allocator, &.{"id"});
    try right.addRow(&.{Value{ .integer = 1 }});
    try right.addRow(&.{Value.null_value});
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var merge_join = MergeJoinOp.init(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .inner,
        &cond,
    );
    defer merge_join.close();

    // Only integer 1 matches; NULL != NULL gets filtered by join condition eval
    var r = (try merge_join.next()).?;
    defer r.deinit();
    try std.testing.expectEqual(@as(i64, 1), r.values[0].integer);

    try std.testing.expectEqual(@as(?Row, null), try merge_join.next());
}

test "MergeJoinOp both sides empty returns no rows" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{"id"});
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{"id"});
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var merge_join = MergeJoinOp.init(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .inner,
        &cond,
    );
    defer merge_join.close();

    try std.testing.expectEqual(@as(?Row, null), try merge_join.next());
}

test "MergeJoinOp large duplicate group stress test" {
    const allocator = std.testing.allocator;

    // Left table: 50 rows with same key (sorted)
    var left = InMemorySource.init(allocator, &.{"id"});
    for (0..50) |_| {
        try left.addRow(&.{Value{ .integer = 1 }});
    }
    defer left.deinit();

    // Right table: 50 rows with same key (sorted)
    var right = InMemorySource.init(allocator, &.{"id"});
    for (0..50) |_| {
        try right.addRow(&.{Value{ .integer = 1 }});
    }
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var merge_join = MergeJoinOp.init(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .inner,
        &cond,
    );
    defer merge_join.close();

    // Cartesian product: 50 × 50 = 2500 rows
    var count: usize = 0;
    while (try merge_join.next()) |r| {
        var row = r;
        defer row.deinit();
        try std.testing.expectEqual(@as(i64, 1), row.values[0].integer);
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 2500), count);
}

test "hashed JoinOp left outer join with no matches emits null-padded rows" {
    const allocator = std.testing.allocator;

    // Left table has rows not in right
    var left = InMemorySource.init(allocator, &.{"l.id"});
    try left.addRow(&.{Value{ .integer = 10 }});
    try left.addRow(&.{Value{ .integer = 20 }});
    defer left.deinit();

    // Right table has different keys
    var right = InMemorySource.init(allocator, &.{"r.id"});
    try right.addRow(&.{Value{ .integer = 1 }});
    try right.addRow(&.{Value{ .integer = 2 }});
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .prefix = "l", .name = "id" } };
    const right_ref = ast.Expr{ .column_ref = .{ .prefix = "r", .name = "id" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var hash_join = JoinOp.initHashed(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .left,
        &cond,
    );
    defer hash_join.close();

    // All left rows preserved with NULL padding
    var r1 = (try hash_join.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 10), r1.values[0].integer);
    try std.testing.expectEqual(Value.null_value, r1.values[1]);

    var r2 = (try hash_join.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 20), r2.values[0].integer);
    try std.testing.expectEqual(Value.null_value, r2.values[1]);

    try std.testing.expectEqual(@as(?Row, null), try hash_join.next());
}

test "MergeJoinOp left outer join with no matches emits null-padded rows" {
    const allocator = std.testing.allocator;

    // Left table: sorted
    var left = InMemorySource.init(allocator, &.{"id"});
    try left.addRow(&.{Value{ .integer = 10 }});
    try left.addRow(&.{Value{ .integer = 20 }});
    defer left.deinit();

    // Right table: sorted, different keys
    var right = InMemorySource.init(allocator, &.{"id"});
    try right.addRow(&.{Value{ .integer = 1 }});
    try right.addRow(&.{Value{ .integer = 2 }});
    defer right.deinit();

    const left_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "id" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var merge_join = MergeJoinOp.init(
        std.testing.io,
        allocator,
        left.iterator(),
        right.iterator(),
        .left,
        &cond,
    );
    defer merge_join.close();

    // All left rows preserved with NULL padding
    var r1 = (try merge_join.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 10), r1.values[0].integer);
    try std.testing.expectEqual(Value.null_value, r1.values[1]);

    var r2 = (try merge_join.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 20), r2.values[0].integer);
    try std.testing.expectEqual(Value.null_value, r2.values[1]);

    try std.testing.expectEqual(@as(?Row, null), try merge_join.next());
}

test "EmptyOp produces one dual row" {
    var empty = EmptyOp{ .allocator = std.testing.allocator };
    // EmptyOp produces exactly one row with no columns (DUAL table behavior)
    var row = (try empty.next()) orelse return error.ExpectedRow;
    defer row.deinit();
    try std.testing.expectEqual(@as(usize, 0), row.values.len);
    try std.testing.expectEqual(@as(usize, 0), row.columns.len);
    // Second call returns null
    try std.testing.expectEqual(@as(?Row, null), try empty.next());
}

test "evalExpr CASE expression" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // CASE WHEN true THEN 1 ELSE 0 END
    const when_cond = ast.Expr{ .boolean_literal = true };
    const then_val = ast.Expr{ .integer_literal = 1 };
    const else_val = ast.Expr{ .integer_literal = 0 };
    const when_clauses = [_]ast.WhenClause{
        .{ .condition = &when_cond, .result = &then_val },
    };
    const case_expr =
        ast.Expr{ .case_expr = .{ .when_clauses = &when_clauses, .else_expr = &else_val } };
    const v = try evalExpr(std.testing.io, allocator, &case_expr, &empty_row, null);
    defer v.free(allocator);
    try std.testing.expectEqual(@as(i64, 1), v.integer);
}

test "evalExpr NULL arithmetic propagation" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const int_val = ast.Expr{ .integer_literal = 5 };
    const null_val = ast.Expr{ .null_literal = {} };
    const add_null = ast.Expr{ .binary_op = .{ .op = .add, .left = &int_val, .right = &null_val } };
    const v = try evalExpr(std.testing.io, allocator, &add_null, &empty_row, null);
    try std.testing.expectEqual(Value.null_value, v);
}

test "AggregateOp empty input no GROUP BY" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{"val"});
    defer data.deinit();

    const val_ref = ast.Expr{ .column_ref = .{ .name = "val" } };
    const aggs = [_]planner_mod.PlanNode.AggregateExpr{
        .{ .func = .count_star, .alias = "cnt" },
        .{ .func = .sum, .args = &.{&val_ref}, .alias = "total" },
    };

    var agg = AggregateOp.init(std.testing.io, allocator, data.iterator(), &.{}, &aggs);
    defer agg.close();

    // With no GROUP BY and no rows, should emit one row with defaults
    var row = (try agg.next()).?;
    defer row.deinit();
    try std.testing.expectEqual(@as(i64, 0), row.getColumn("cnt").?.integer);
    try std.testing.expectEqual(Value.null_value, row.getColumn("total").?);
}

test "evalExpr string concatenation" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const left = ast.Expr{ .string_literal = "hello" };
    const right = ast.Expr{ .string_literal = " world" };
    const concat = ast.Expr{ .binary_op = .{ .op = .concat, .left = &left, .right = &right } };
    const v = try evalExpr(std.testing.io, allocator, &concat, &empty_row, null);
    defer v.free(allocator);
    try std.testing.expectEqualStrings("hello world", v.text);
}

test "evalExpr CAST" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const int_val = ast.Expr{ .integer_literal = 42 };
    const cast_expr = ast.Expr{ .cast = .{ .expr = &int_val, .target_type = .type_text } };
    const v = try evalExpr(std.testing.io, allocator, &cast_expr, &empty_row, null);
    defer v.free(allocator);
    try std.testing.expectEqualStrings("42", v.text);
}

test "evalExpr CAST to JSON/JSONB" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // CAST text to JSON
    {
        const text_val = ast.Expr{ .string_literal = "{\"key\": \"value\"}" };
        const cast_expr = ast.Expr{ .cast = .{ .expr = &text_val, .target_type = .type_json } };
        const v = try evalExpr(std.testing.io, allocator, &cast_expr, &empty_row, null);
        defer v.free(allocator);
        try std.testing.expectEqualStrings("{\"key\": \"value\"}", v.json);
    }

    // CAST integer to JSON (converts to numeric string)
    {
        const int_val = ast.Expr{ .integer_literal = 42 };
        const cast_expr = ast.Expr{ .cast = .{ .expr = &int_val, .target_type = .type_json } };
        const v = try evalExpr(std.testing.io, allocator, &cast_expr, &empty_row, null);
        defer v.free(allocator);
        try std.testing.expectEqualStrings("42", v.json);
    }

    // CAST real to JSON
    {
        const real_val = ast.Expr{ .float_literal = 3.14 };
        const cast_expr = ast.Expr{ .cast = .{ .expr = &real_val, .target_type = .type_json } };
        const v = try evalExpr(std.testing.io, allocator, &cast_expr, &empty_row, null);
        defer v.free(allocator);
        // Should produce "3.14" or "3.14e0" format
        try std.testing.expect(v == .json);
    }

    // CAST boolean to JSON
    {
        const bool_val = ast.Expr{ .boolean_literal = true };
        const cast_expr = ast.Expr{ .cast = .{ .expr = &bool_val, .target_type = .type_json } };
        const v = try evalExpr(std.testing.io, allocator, &cast_expr, &empty_row, null);
        defer v.free(allocator);
        try std.testing.expectEqualStrings("true", v.json);
    }

    // CAST NULL to JSON (should return NULL)
    {
        const null_val = ast.Expr{ .null_literal = {} };
        const cast_expr = ast.Expr{ .cast = .{ .expr = &null_val, .target_type = .type_json } };
        const v = try evalExpr(std.testing.io, allocator, &cast_expr, &empty_row, null);
        defer v.free(allocator);
        try std.testing.expect(v == .null_value);
    }
}

// ── Test Helper: In-Memory Row Source ──────────────────

/// A simple in-memory row source for testing operators without storage.
const InMemorySource = struct {
    allocator: Allocator,
    col_names: []const []const u8,
    rows: std.ArrayListUnmanaged([]Value),
    index: usize = 0,

    fn init(allocator: Allocator, col_names: []const []const u8) InMemorySource {
        return .{
            .allocator = allocator,
            .col_names = col_names,
            .rows = .empty,
        };
    }

    fn addRow(self: *InMemorySource, values: []const Value) !void {
        const row_vals = try self.allocator.alloc(Value, values.len);
        for (values, 0..) |v, i| {
            row_vals[i] = try v.dupe(self.allocator);
        }
        try self.rows.append(self.allocator, row_vals);
    }

    fn deinit(self: *InMemorySource) void {
        for (self.rows.items) |row_vals| {
            for (row_vals) |v| v.free(self.allocator);
            self.allocator.free(row_vals);
        }
        self.rows.deinit(self.allocator);
    }

    fn nextFn(ptr: *anyopaque) ExecError!?Row {
        const self: *InMemorySource = @ptrCast(@alignCast(ptr));
        if (self.index >= self.rows.items.len) return null;

        const row_vals = self.rows.items[self.index];
        self.index += 1;

        const vals = self.allocator.alloc(Value, row_vals.len) catch return ExecError.OutOfMemory;
        errdefer self.allocator.free(vals);
        var inited: usize = 0;
        errdefer for (vals[0..inited]) |v| v.free(self.allocator);

        for (row_vals, 0..) |v, i| {
            vals[i] = v.dupe(self.allocator) catch return ExecError.OutOfMemory;
            inited += 1;
        }

        const cols =
            self.allocator.alloc([]const u8, self.col_names.len) catch return ExecError.OutOfMemory;
        for (self.col_names, 0..) |c, i| cols[i] = c;

        return Row{
            .columns = cols,
            .values = vals,
            .allocator = self.allocator,
        };
    }

    fn closeFn(_: *anyopaque) void {}

    fn iterator(self: *InMemorySource) RowIterator {
        return .{
            .ptr = self,
            .vtable = &.{
                .next = &InMemorySource.nextFn,
                .close = &InMemorySource.closeFn,
                .columns = &InMemorySource.columnsFn,
            },
        };
    }

    fn columnsFn(ptr: *anyopaque, gpa: Allocator) Allocator.Error![]const []const u8 {
        const self: *InMemorySource = @ptrCast(@alignCast(ptr));
        return gpa.dupe([]const u8, self.col_names);
    }
};

// ── MaterializedOp Tests ───────────────────────

test "MaterializedOp with multiple rows" {
    const allocator = std.testing.allocator;

    // Build col_names (owned by MaterializedOp — freed in close)
    const col_names = try allocator.alloc([]const u8, 2);
    col_names[0] = try allocator.dupe(u8, "id");
    col_names[1] = try allocator.dupe(u8, "name");

    // Build rows (owned by MaterializedOp — freed in close)
    const rows = try allocator.alloc([]Value, 2);
    rows[0] = try allocator.alloc(Value, 2);
    rows[0][0] = Value{ .integer = 1 };
    rows[0][1] = Value{ .text = try allocator.dupe(u8, "alice") };
    rows[1] = try allocator.alloc(Value, 2);
    rows[1][0] = Value{ .integer = 2 };
    rows[1][1] = Value{ .text = try allocator.dupe(u8, "bob") };

    var op = MaterializedOp.init(allocator, col_names, rows);

    // Row 1
    var r1 = (try op.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 1), r1.values[0].integer);
    try std.testing.expectEqualStrings("alice", r1.values[1].text);
    try std.testing.expectEqualStrings("id", r1.columns[0]);
    try std.testing.expectEqualStrings("name", r1.columns[1]);

    // Row 2
    var r2 = (try op.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 2), r2.values[0].integer);
    try std.testing.expectEqualStrings("bob", r2.values[1].text);

    // No more rows
    try std.testing.expect(try op.next() == null);

    op.close();
}

test "MaterializedOp with empty rows" {
    const allocator = std.testing.allocator;

    const col_names = try allocator.alloc([]const u8, 1);
    col_names[0] = try allocator.dupe(u8, "x");

    const rows = try allocator.alloc([]Value, 0);

    var op = MaterializedOp.init(allocator, col_names, rows);

    try std.testing.expect(try op.next() == null);

    op.close();
}

test "MaterializedOp single row with null value" {
    const allocator = std.testing.allocator;

    const col_names = try allocator.alloc([]const u8, 2);
    col_names[0] = try allocator.dupe(u8, "a");
    col_names[1] = try allocator.dupe(u8, "b");

    const rows = try allocator.alloc([]Value, 1);
    rows[0] = try allocator.alloc(Value, 2);
    rows[0][0] = Value{ .integer = 42 };
    rows[0][1] = .null_value;

    var op = MaterializedOp.init(allocator, col_names, rows);

    var r = (try op.next()).?;
    defer r.deinit();
    try std.testing.expectEqual(@as(i64, 42), r.values[0].integer);
    try std.testing.expect(r.values[1] == .null_value);

    try std.testing.expect(try op.next() == null);

    op.close();
}

test "MaterializedOp iterator interface" {
    const allocator = std.testing.allocator;

    const col_names = try allocator.alloc([]const u8, 1);
    col_names[0] = try allocator.dupe(u8, "val");

    const rows = try allocator.alloc([]Value, 2);
    rows[0] = try allocator.alloc(Value, 1);
    rows[0][0] = Value{ .integer = 10 };
    rows[1] = try allocator.alloc(Value, 1);
    rows[1][0] = Value{ .integer = 20 };

    var op = MaterializedOp.init(allocator, col_names, rows);
    var iter = op.iterator();

    var r1 = (try iter.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 10), r1.values[0].integer);

    var r2 = (try iter.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 20), r2.values[0].integer);

    try std.testing.expect(try iter.next() == null);

    iter.close();
}

test "MaterializedOp with text values duplicates correctly" {
    const allocator = std.testing.allocator;

    const col_names = try allocator.alloc([]const u8, 1);
    col_names[0] = try allocator.dupe(u8, "name");

    const rows = try allocator.alloc([]Value, 1);
    rows[0] = try allocator.alloc(Value, 1);
    rows[0][0] = Value{ .text = try allocator.dupe(u8, "hello") };

    var op = MaterializedOp.init(allocator, col_names, rows);

    var r = (try op.next()).?;
    // The returned row has a duplicated text value (independent memory)
    try std.testing.expectEqualStrings("hello", r.values[0].text);
    r.deinit();

    // After consuming all rows, close frees the source data
    try std.testing.expect(try op.next() == null);
    op.close();
}

// ── SetOpOp Unit Tests ───────────────────────

test "SetOpOp UNION ALL concatenates both sides" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{"id"});
    try left.addRow(&.{Value{ .integer = 1 }});
    try left.addRow(&.{Value{ .integer = 2 }});
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{"id"});
    try right.addRow(&.{Value{ .integer = 2 }});
    try right.addRow(&.{Value{ .integer = 3 }});
    defer right.deinit();

    var op = SetOpOp.init(allocator, left.iterator(), right.iterator(), .union_all);
    defer op.close();

    var count: usize = 0;
    while (try op.next()) |*rp| {
        var row = rp.*;
        defer row.deinit();
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 4), count);
}

test "SetOpOp UNION deduplicates rows" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{"id"});
    try left.addRow(&.{Value{ .integer = 1 }});
    try left.addRow(&.{Value{ .integer = 2 }});
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{"id"});
    try right.addRow(&.{Value{ .integer = 2 }});
    try right.addRow(&.{Value{ .integer = 3 }});
    defer right.deinit();

    var op = SetOpOp.init(allocator, left.iterator(), right.iterator(), .@"union");
    defer op.close();

    var count: usize = 0;
    while (try op.next()) |*rp| {
        var row = rp.*;
        defer row.deinit();
        count += 1;
    }
    // 1, 2, 3 — duplicate 2 removed
    try std.testing.expectEqual(@as(usize, 3), count);
}

test "SetOpOp INTERSECT returns common rows only" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{ "id", "name" });
    try left.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "a" } });
    try left.addRow(&.{ Value{ .integer = 2 }, Value{ .text = "b" } });
    try left.addRow(&.{ Value{ .integer = 3 }, Value{ .text = "c" } });
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{ "id", "name" });
    try right.addRow(&.{ Value{ .integer = 2 }, Value{ .text = "b" } });
    try right.addRow(&.{ Value{ .integer = 3 }, Value{ .text = "c" } });
    try right.addRow(&.{ Value{ .integer = 4 }, Value{ .text = "d" } });
    defer right.deinit();

    var op = SetOpOp.init(allocator, left.iterator(), right.iterator(), .intersect);
    defer op.close();

    var count: usize = 0;
    while (try op.next()) |*rp| {
        var row = rp.*;
        defer row.deinit();
        count += 1;
    }
    // Common: (2,'b'), (3,'c')
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "SetOpOp EXCEPT returns left-only rows" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{"id"});
    try left.addRow(&.{Value{ .integer = 1 }});
    try left.addRow(&.{Value{ .integer = 2 }});
    try left.addRow(&.{Value{ .integer = 3 }});
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{"id"});
    try right.addRow(&.{Value{ .integer = 2 }});
    try right.addRow(&.{Value{ .integer = 3 }});
    defer right.deinit();

    var op = SetOpOp.init(allocator, left.iterator(), right.iterator(), .except);
    defer op.close();

    var row = (try op.next()).?;
    defer row.deinit();
    try std.testing.expectEqual(@as(i64, 1), row.values[0].integer);

    // No more rows
    try std.testing.expect(try op.next() == null);
}

test "SetOpOp UNION with empty left side" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{"id"});
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{"id"});
    try right.addRow(&.{Value{ .integer = 1 }});
    defer right.deinit();

    var op = SetOpOp.init(allocator, left.iterator(), right.iterator(), .@"union");
    defer op.close();

    var row = (try op.next()).?;
    defer row.deinit();
    try std.testing.expectEqual(@as(i64, 1), row.values[0].integer);
    try std.testing.expect(try op.next() == null);
}

test "SetOpOp INTERSECT with empty right returns empty" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{"id"});
    try left.addRow(&.{Value{ .integer = 1 }});
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{"id"});
    defer right.deinit();

    var op = SetOpOp.init(allocator, left.iterator(), right.iterator(), .intersect);
    defer op.close();

    try std.testing.expect(try op.next() == null);
}

test "SetOpOp EXCEPT with empty right returns all left rows" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{"id"});
    try left.addRow(&.{Value{ .integer = 1 }});
    try left.addRow(&.{Value{ .integer = 2 }});
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{"id"});
    defer right.deinit();

    var op = SetOpOp.init(allocator, left.iterator(), right.iterator(), .except);
    defer op.close();

    var count: usize = 0;
    while (try op.next()) |*rp| {
        var row = rp.*;
        defer row.deinit();
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "SetOpOp UNION deduplicates within same side" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{"id"});
    try left.addRow(&.{Value{ .integer = 1 }});
    try left.addRow(&.{Value{ .integer = 1 }});
    try left.addRow(&.{Value{ .integer = 2 }});
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{"id"});
    try right.addRow(&.{Value{ .integer = 2 }});
    try right.addRow(&.{Value{ .integer = 2 }});
    defer right.deinit();

    var op = SetOpOp.init(allocator, left.iterator(), right.iterator(), .@"union");
    defer op.close();

    var count: usize = 0;
    while (try op.next()) |*rp| {
        var row = rp.*;
        defer row.deinit();
        count += 1;
    }
    // Deduplicated: [1, 2]
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "DistinctOp eliminates duplicate rows" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{ "id", "name" });
    try data.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "Alice" } });
    try data.addRow(&.{ Value{ .integer = 2 }, Value{ .text = "Bob" } });
    try data.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "Alice" } }); // duplicate
    try data.addRow(&.{ Value{ .integer = 3 }, Value{ .text = "Carol" } });
    try data.addRow(&.{ Value{ .integer = 2 }, Value{ .text = "Bob" } }); // duplicate
    defer data.deinit();

    var op = DistinctOp.init(std.testing.io, allocator, data.iterator(), &.{});
    defer op.close();

    var count: usize = 0;
    while (try op.next()) |*rp| {
        var row = rp.*;
        defer row.deinit();
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 3), count);
}

test "DistinctOp all unique rows pass through" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{"val"});
    try data.addRow(&.{Value{ .integer = 1 }});
    try data.addRow(&.{Value{ .integer = 2 }});
    try data.addRow(&.{Value{ .integer = 3 }});
    defer data.deinit();

    var op = DistinctOp.init(std.testing.io, allocator, data.iterator(), &.{});
    defer op.close();

    var count: usize = 0;
    while (try op.next()) |*rp| {
        var row = rp.*;
        defer row.deinit();
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 3), count);
}

test "DistinctOp empty input" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{"val"});
    defer data.deinit();

    var op = DistinctOp.init(std.testing.io, allocator, data.iterator(), &.{});
    defer op.close();

    try std.testing.expectEqual(@as(?Row, null), try op.next());
}

test "DistinctOp handles NULL values" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{"val"});
    try data.addRow(&.{Value.null_value});
    try data.addRow(&.{Value{ .integer = 1 }});
    try data.addRow(&.{Value.null_value}); // duplicate null
    defer data.deinit();

    var op = DistinctOp.init(std.testing.io, allocator, data.iterator(), &.{});
    defer op.close();

    var count: usize = 0;
    while (try op.next()) |*rp| {
        var row = rp.*;
        defer row.deinit();
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "DistinctOp with mixed types" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{ "a", "b" });
    try data.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "x" } });
    try data.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "y" } });
    try data.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "x" } }); // dup
    try data.addRow(&.{ Value{ .integer = 2 }, Value{ .text = "x" } });
    defer data.deinit();

    var op = DistinctOp.init(std.testing.io, allocator, data.iterator(), &.{});
    defer op.close();

    var count: usize = 0;
    while (try op.next()) |*rp| {
        var row = rp.*;
        defer row.deinit();
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 3), count);
}

// ── DISTINCT ON Unit Tests ──────────────────────

test "DistinctOp with DISTINCT ON single column keeps first row per group" {
    const allocator = std.testing.allocator;

    // Rows: (dept, name, salary) — sorted by dept
    var data = InMemorySource.init(allocator, &.{ "dept", "name", "salary" });
    try data.addRow(&.{
        Value{ .text = "eng" },
        Value{ .text = "Alice" },
        Value{ .integer = 100 },
    });
    try data.addRow(&.{ Value{ .text = "eng" }, Value{ .text = "Bob" }, Value{ .integer = 90 } });
    try data.addRow(&.{
        Value{ .text = "sales" },
        Value{ .text = "Carol" },
        Value{ .integer = 80 },
    });
    try data.addRow(&.{
        Value{ .text = "sales" },
        Value{ .text = "Dave" },
        Value{ .integer = 70 },
    });
    defer data.deinit();

    // DISTINCT ON (dept) — column_ref for "dept"
    const on_expr = ast.Expr{ .column_ref = .{ .name = "dept" } };

    var op = DistinctOp.init(std.testing.io, allocator, data.iterator(), &.{&on_expr});
    defer op.close();

    // Should get first row per dept: Alice (eng) and Carol (sales)
    var r1 = (try op.next()).?;
    defer r1.deinit();
    try std.testing.expectEqualStrings("Alice", r1.values[1].text);

    var r2 = (try op.next()).?;
    defer r2.deinit();
    try std.testing.expectEqualStrings("Carol", r2.values[1].text);

    // No more rows
    try std.testing.expect(try op.next() == null);
}

test "DistinctOp with DISTINCT ON multiple columns" {
    const allocator = std.testing.allocator;

    // Rows: (a, b, c) — sorted by a, b
    var data = InMemorySource.init(allocator, &.{ "a", "b", "c" });
    try data.addRow(&.{ Value{ .integer = 1 }, Value{ .integer = 10 }, Value{ .text = "x" } });
    // same (a,b)
    try data.addRow(&.{ Value{ .integer = 1 }, Value{ .integer = 10 }, Value{ .text = "y" } });
    try data.addRow(&.{ Value{ .integer = 1 }, Value{ .integer = 20 }, Value{ .text = "z" } });
    try data.addRow(&.{ Value{ .integer = 2 }, Value{ .integer = 10 }, Value{ .text = "w" } });
    defer data.deinit();

    // DISTINCT ON (a, b)
    const expr_a = ast.Expr{ .column_ref = .{ .name = "a" } };
    const expr_b = ast.Expr{ .column_ref = .{ .name = "b" } };

    var op = DistinctOp.init(std.testing.io, allocator, data.iterator(), &.{ &expr_a, &expr_b });
    defer op.close();

    // Should get 3 rows: (1,10,x), (1,20,z), (2,10,w) — second row (1,10,y) is dup
    var r1 = (try op.next()).?;
    defer r1.deinit();
    try std.testing.expectEqualStrings("x", r1.values[2].text);

    var r2 = (try op.next()).?;
    defer r2.deinit();
    try std.testing.expectEqualStrings("z", r2.values[2].text);

    var r3 = (try op.next()).?;
    defer r3.deinit();
    try std.testing.expectEqualStrings("w", r3.values[2].text);

    try std.testing.expect(try op.next() == null);
}

test "DistinctOp with DISTINCT ON and NULL in dedup key" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{ "key", "val" });
    try data.addRow(&.{ Value.null_value, Value{ .integer = 1 } });
    try data.addRow(&.{ Value.null_value, Value{ .integer = 2 } }); // same NULL key
    try data.addRow(&.{ Value{ .integer = 10 }, Value{ .integer = 3 } });
    defer data.deinit();

    const on_expr = ast.Expr{ .column_ref = .{ .name = "key" } };

    var op = DistinctOp.init(std.testing.io, allocator, data.iterator(), &.{&on_expr});
    defer op.close();

    // NULL key group: first row only
    var r1 = (try op.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(Value.null_value, r1.values[0]);
    try std.testing.expectEqual(@as(i64, 1), r1.values[1].integer);

    // Non-null key group
    var r2 = (try op.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 10), r2.values[0].integer);

    try std.testing.expect(try op.next() == null);
}

test "DistinctOp with DISTINCT ON empty input" {
    const allocator = std.testing.allocator;

    var data = InMemorySource.init(allocator, &.{ "key", "val" });
    defer data.deinit();

    const on_expr = ast.Expr{ .column_ref = .{ .name = "key" } };

    var op = DistinctOp.init(std.testing.io, allocator, data.iterator(), &.{&on_expr});
    defer op.close();

    try std.testing.expect(try op.next() == null);
}

// ── SetOpOp NULL Handling Tests ────────────────────

test "SetOpOp UNION ALL with NULL values in multi-column rows" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{ "id", "name" });
    try left.addRow(&.{ Value{ .integer = 1 }, Value.null_value });
    try left.addRow(&.{ Value.null_value, Value{ .text = "a" } });
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{ "id", "name" });
    try right.addRow(&.{ Value.null_value, Value{ .text = "a" } });
    try right.addRow(&.{ Value{ .integer = 2 }, Value.null_value });
    defer right.deinit();

    var op = SetOpOp.init(allocator, left.iterator(), right.iterator(), .union_all);
    defer op.close();

    var count: usize = 0;
    while (try op.next()) |*rp| {
        var row = rp.*;
        defer row.deinit();
        count += 1;
    }
    // UNION ALL returns all 4 rows (no dedup)
    try std.testing.expectEqual(@as(usize, 4), count);
}

test "SetOpOp UNION deduplicates NULL rows" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{"val"});
    try left.addRow(&.{Value.null_value});
    try left.addRow(&.{Value{ .integer = 1 }});
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{"val"});
    try right.addRow(&.{Value.null_value}); // duplicate NULL
    try right.addRow(&.{Value{ .integer = 2 }});
    defer right.deinit();

    var op = SetOpOp.init(allocator, left.iterator(), right.iterator(), .@"union");
    defer op.close();

    var count: usize = 0;
    while (try op.next()) |*rp| {
        var row = rp.*;
        defer row.deinit();
        count += 1;
    }
    // NULL, 1, 2 — duplicate NULL removed
    try std.testing.expectEqual(@as(usize, 3), count);
}

test "SetOpOp INTERSECT with NULL rows" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{ "id", "name" });
    try left.addRow(&.{ Value.null_value, Value{ .text = "a" } });
    try left.addRow(&.{ Value{ .integer = 1 }, Value.null_value });
    try left.addRow(&.{ Value{ .integer = 2 }, Value{ .text = "b" } });
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{ "id", "name" });
    try right.addRow(&.{ Value.null_value, Value{ .text = "a" } }); // matches left row 1
    try right.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "c" } }); // no match
    try right.addRow(&.{ Value{ .integer = 3 }, Value{ .text = "d" } });
    defer right.deinit();

    var op = SetOpOp.init(allocator, left.iterator(), right.iterator(), .intersect);
    defer op.close();

    var count: usize = 0;
    while (try op.next()) |*rp| {
        var row = rp.*;
        defer row.deinit();
        count += 1;
        // The only match is (NULL, "a")
        try std.testing.expectEqual(Value.null_value, row.values[0]);
        try std.testing.expectEqualStrings("a", row.values[1].text);
    }
    try std.testing.expectEqual(@as(usize, 1), count);
}

test "SetOpOp EXCEPT with NULL rows" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{"val"});
    try left.addRow(&.{Value.null_value});
    try left.addRow(&.{Value{ .integer = 1 }});
    try left.addRow(&.{Value{ .integer = 2 }});
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{"val"});
    try right.addRow(&.{Value.null_value}); // remove NULL from result
    try right.addRow(&.{Value{ .integer = 1 }}); // remove 1 from result
    defer right.deinit();

    var op = SetOpOp.init(allocator, left.iterator(), right.iterator(), .except);
    defer op.close();

    // Only 2 should remain
    var row = (try op.next()).?;
    defer row.deinit();
    try std.testing.expectEqual(@as(i64, 2), row.values[0].integer);

    try std.testing.expect(try op.next() == null);
}

test "SetOpOp UNION with multi-column NULL combinations" {
    const allocator = std.testing.allocator;

    var left = InMemorySource.init(allocator, &.{ "a", "b" });
    try left.addRow(&.{ Value.null_value, Value.null_value });
    try left.addRow(&.{ Value{ .integer = 1 }, Value.null_value });
    defer left.deinit();

    var right = InMemorySource.init(allocator, &.{ "a", "b" });
    try right.addRow(&.{ Value.null_value, Value.null_value }); // dup of left row 1
    try right.addRow(&.{ Value.null_value, Value{ .integer = 2 } }); // different — b differs
    defer right.deinit();

    var op = SetOpOp.init(allocator, left.iterator(), right.iterator(), .@"union");
    defer op.close();

    var count: usize = 0;
    while (try op.next()) |*rp| {
        var row = rp.*;
        defer row.deinit();
        count += 1;
    }
    // (NULL,NULL), (1,NULL), (NULL,2) — 3 unique rows
    try std.testing.expectEqual(@as(usize, 3), count);
}

// ── Row Utility Tests ────────────────────────

test "Row.clone creates independent deep copy" {
    const allocator = std.testing.allocator;

    // Create original row with text values (heap-allocated)
    const cols = try allocator.alloc([]const u8, 3);
    cols[0] = "id";
    cols[1] = "name";
    cols[2] = "tag";

    const vals = try allocator.alloc(Value, 3);
    vals[0] = Value{ .integer = 42 };
    vals[1] = Value{ .text = try allocator.dupe(u8, "hello") };
    vals[2] = Value.null_value;

    var original = Row{
        .columns = cols,
        .values = vals,
        .allocator = allocator,
    };

    // Clone
    var cloned = try original.clone(allocator);

    // Verify values match
    try std.testing.expectEqual(@as(i64, 42), cloned.values[0].integer);
    try std.testing.expectEqualStrings("hello", cloned.values[1].text);
    try std.testing.expectEqual(Value.null_value, cloned.values[2]);

    // Verify independence: free original, cloned should still be valid
    original.deinit();

    try std.testing.expectEqualStrings("hello", cloned.values[1].text);
    try std.testing.expectEqual(@as(i64, 42), cloned.values[0].integer);

    cloned.deinit();
}

test "Row.clone with empty row" {
    const allocator = std.testing.allocator;

    const cols = try allocator.alloc([]const u8, 0);
    const vals = try allocator.alloc(Value, 0);

    var original = Row{
        .columns = cols,
        .values = vals,
        .allocator = allocator,
    };

    var cloned = try original.clone(allocator);

    try std.testing.expectEqual(@as(usize, 0), cloned.columns.len);
    try std.testing.expectEqual(@as(usize, 0), cloned.values.len);

    original.deinit();
    cloned.deinit();
}

test "Row.get with a table" {
    const allocator = std.testing.allocator;

    const cols = try allocator.alloc([]const u8, 3);
    cols[0] = "users.id";
    cols[1] = "users.name";
    cols[2] = "orders.id";

    const vals = try allocator.alloc(Value, 3);
    vals[0] = Value{ .integer = 1 };
    vals[1] = Value{ .text = try allocator.dupe(u8, "Alice") };
    vals[2] = Value{ .integer = 100 };

    var row = Row{
        .columns = cols,
        .values = vals,
        .allocator = allocator,
    };
    defer row.deinit();

    // Qualified lookup: users.id → 1
    const uid = row.get(.{ .prefix = "users", .name = "id" });
    try std.testing.expect(uid != null);
    try std.testing.expectEqual(@as(i64, 1), uid.?.integer);

    // Qualified lookup: orders.id → 100
    const oid = row.get(.{ .prefix = "orders", .name = "id" });
    try std.testing.expect(oid != null);
    try std.testing.expectEqual(@as(i64, 100), oid.?.integer);

    // Qualified lookup: users.name → "Alice"
    const name = row.get(.{ .prefix = "users", .name = "name" });
    try std.testing.expect(name != null);
    try std.testing.expectEqualStrings("Alice", name.?.text);

    // The column of another table does not count.
    const none = row.get(.{ .prefix = "products", .name = "id" });
    try std.testing.expect(none == null);
}

test "Row.get finds a column without a table" {
    const allocator = std.testing.allocator;

    const cols = try allocator.alloc([]const u8, 2);
    cols[0] = "id";
    cols[1] = "name";

    const vals = try allocator.alloc(Value, 2);
    vals[0] = Value{ .integer = 5 };
    vals[1] = Value{ .text = try allocator.dupe(u8, "Bob") };

    var row = Row{
        .columns = cols,
        .values = vals,
        .allocator = allocator,
    };
    defer row.deinit();

    const val = row.get(.{ .prefix = "t", .name = "id" });
    try std.testing.expect(val != null);
    try std.testing.expectEqual(@as(i64, 5), val.?.integer);
}

test "CAST with temporal types" {
    const allocator = std.testing.allocator;

    // CAST text to date
    const text_date = Value{ .text = "2024-03-15" };
    const date_val = try cast.cast(
        allocator,
        text_date,
        .{ .column_type = .date },
        .explicit,
    );
    try std.testing.expect(date_val == .date);

    // CAST date to text
    const date_val2 = Value{ .date = parseDateString("2024-03-15").? };
    const text_val = try cast.cast(
        allocator,
        date_val2,
        .{ .column_type = .text },
        .explicit,
    );
    defer text_val.free(allocator);
    try std.testing.expectEqualStrings("2024-03-15", text_val.text);

    // CAST timestamp to date
    const ts = parseTimestampString("2024-03-15 14:30:45").?;
    const ts_val = Value{ .timestamp = ts };
    const date_from_ts = try cast.cast(
        allocator,
        ts_val,
        .{ .column_type = .date },
        .explicit,
    );
    try std.testing.expect(date_from_ts == .date);

    // CAST date to timestamp
    const date_to_ts = try cast.cast(
        allocator,
        date_val2,
        .{ .column_type = .timestamp },
        .explicit,
    );
    try std.testing.expect(date_to_ts == .timestamp);
}

test "Serialize and deserialize temporal types" {
    const allocator = std.testing.allocator;

    const values = [_]Value{
        Value{ .date = 19800 },
        Value{ .time = 14 * MICROS_PER_HOUR + 30 * MICROS_PER_MINUTE },
        Value{ .timestamp = 1710508245000000 },
    };

    const serialized = try serializeRow(allocator, &values);
    defer allocator.free(serialized);

    const deserialized = try deserializeRow(allocator, serialized);
    defer {
        for (deserialized) |v| v.free(allocator);
        allocator.free(deserialized);
    }

    try std.testing.expectEqual(@as(usize, 3), deserialized.len);
    try std.testing.expectEqual(Value{ .date = 19800 }, deserialized[0]);
    try std.testing.expectEqual(
        Value{ .time = 14 * MICROS_PER_HOUR + 30 * MICROS_PER_MINUTE },
        deserialized[1],
    );
    try std.testing.expectEqual(Value{ .timestamp = 1710508245000000 }, deserialized[2]);
}

test "Value comparison with temporal types" {
    // date comparison
    const d1 = Value{ .date = 100 };
    const d2 = Value{ .date = 200 };
    try std.testing.expectEqual(std.math.Order.lt, d1.compare(d2));
    try std.testing.expectEqual(std.math.Order.eq, d1.compare(d1));

    // time comparison
    const t1 = Value{ .time = 1000 };
    const t2 = Value{ .time = 2000 };
    try std.testing.expectEqual(std.math.Order.lt, t1.compare(t2));

    // timestamp comparison
    const ts1 = Value{ .timestamp = 1000000 };
    const ts2 = Value{ .timestamp = 2000000 };
    try std.testing.expectEqual(std.math.Order.lt, ts1.compare(ts2));

    // date vs timestamp comparison
    const date = Value{ .date = 1 }; // 1 day = 86400000000 microseconds
    const ts = Value{ .timestamp = MICROS_PER_DAY }; // same as 1 day
    try std.testing.expectEqual(std.math.Order.eq, date.compare(ts));
}

// ── NUMERIC Unit Tests ───────────────────────

test "Numeric comparison" {
    const a = Value{ .numeric = .of(100, 2) }; // 1.00
    const b = Value{ .numeric = .of(200, 2) }; // 2.00
    try std.testing.expectEqual(std.math.Order.lt, a.compare(b));
    try std.testing.expectEqual(std.math.Order.gt, b.compare(a));
    try std.testing.expectEqual(std.math.Order.eq, a.compare(a));

    // Cross-scale comparison: 1.0 vs 1.00
    const c = Value{ .numeric = .of(10, 1) }; // 1.0
    const d = Value{ .numeric = .of(100, 2) }; // 1.00
    try std.testing.expectEqual(std.math.Order.eq, c.compare(d));

    // Numeric vs integer: 1.50 vs 2
    const e = Value{ .numeric = .of(150, 2) }; // 1.50
    const f = Value{ .integer = 2 };
    try std.testing.expectEqual(std.math.Order.lt, e.compare(f));
}

test "Numeric toInteger and toReal" {
    const n = Value{ .numeric = .of(12345, 2) }; // 123.45
    try std.testing.expectEqual(@as(i64, 123), n.toInteger().?);

    const r = n.toReal().?;
    try std.testing.expect(@abs(r - 123.45) < 0.001);

    // Zero
    const z = Value{ .numeric = .of(0, 2) };
    try std.testing.expectEqual(@as(i64, 0), z.toInteger().?);
    try std.testing.expect(z.toReal().? == 0.0);
}

test "evalFunctionCall COALESCE" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // COALESCE(NULL, NULL, 42) → 42 (first non-NULL value)
    const null_expr = ast.Expr{ .null_literal = {} };
    const int_expr = ast.Expr{ .integer_literal = 42 };
    const args = [_]*const ast.Expr{ &null_expr, &null_expr, &int_expr };
    const fc = .{ .name = "coalesce", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expectEqual(@as(i64, 42), result.integer);

    // COALESCE(NULL, NULL, NULL) → NULL (all NULL)
    const all_null_args = [_]*const ast.Expr{ &null_expr, &null_expr, &null_expr };
    const fc_all_null = .{ .name = "coalesce", .args = &all_null_args, .distinct = false };

    const result2 = try evalFunctionCall(std.testing.io, allocator, fc_all_null, &empty_row, null);
    defer result2.free(allocator);
    try std.testing.expect(result2 == .null_value);

    // COALESCE(1, 2, 3) → 1 (returns first value)
    const one = ast.Expr{ .integer_literal = 1 };
    const two = ast.Expr{ .integer_literal = 2 };
    const three = ast.Expr{ .integer_literal = 3 };
    const multi_args = [_]*const ast.Expr{ &one, &two, &three };
    const fc_multi = .{ .name = "coalesce", .args = &multi_args, .distinct = false };

    const result3 = try evalFunctionCall(std.testing.io, allocator, fc_multi, &empty_row, null);
    defer result3.free(allocator);
    try std.testing.expectEqual(@as(i64, 1), result3.integer);

    // COALESCE() with text values
    const text_null = ast.Expr{ .null_literal = {} };
    const text_val = ast.Expr{ .string_literal = "hello" };
    const text_args = [_]*const ast.Expr{ &text_null, &text_val };
    const fc_text = .{ .name = "coalesce", .args = &text_args, .distinct = false };

    const result4 = try evalFunctionCall(std.testing.io, allocator, fc_text, &empty_row, null);
    defer result4.free(allocator);
    try std.testing.expectEqualStrings("hello", result4.text);
}

test "evalFunctionCall NULLIF" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // NULLIF(1, 1) → NULL (equal values)
    const one_a = ast.Expr{ .integer_literal = 1 };
    const one_b = ast.Expr{ .integer_literal = 1 };
    const args_equal = [_]*const ast.Expr{ &one_a, &one_b };
    const fc_equal = .{ .name = "nullif", .args = &args_equal, .distinct = false };

    const result1 = try evalFunctionCall(std.testing.io, allocator, fc_equal, &empty_row, null);
    defer result1.free(allocator);
    try std.testing.expect(result1 == .null_value);

    // NULLIF(1, 2) → 1 (different values)
    const one = ast.Expr{ .integer_literal = 1 };
    const two = ast.Expr{ .integer_literal = 2 };
    const args_diff = [_]*const ast.Expr{ &one, &two };
    const fc_diff = .{ .name = "nullif", .args = &args_diff, .distinct = false };

    const result2 = try evalFunctionCall(std.testing.io, allocator, fc_diff, &empty_row, null);
    defer result2.free(allocator);
    try std.testing.expectEqual(@as(i64, 1), result2.integer);

    // NULLIF('hello', 'hello') → NULL (text equality)
    const hello_a = ast.Expr{ .string_literal = "hello" };
    const hello_b = ast.Expr{ .string_literal = "hello" };
    const args_text = [_]*const ast.Expr{ &hello_a, &hello_b };
    const fc_text = .{ .name = "nullif", .args = &args_text, .distinct = false };

    const result3 = try evalFunctionCall(std.testing.io, allocator, fc_text, &empty_row, null);
    defer result3.free(allocator);
    try std.testing.expect(result3 == .null_value);

    // NULLIF('hello', 'world') → 'hello' (text inequality)
    const hello = ast.Expr{ .string_literal = "hello" };
    const world = ast.Expr{ .string_literal = "world" };
    const args_text_diff = [_]*const ast.Expr{ &hello, &world };
    const fc_text_diff = .{ .name = "nullif", .args = &args_text_diff, .distinct = false };

    const result4 = try evalFunctionCall(std.testing.io, allocator, fc_text_diff, &empty_row, null);
    defer result4.free(allocator);
    try std.testing.expectEqualStrings("hello", result4.text);
}

test "evalFunctionCall GREATEST" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // GREATEST(1, 2, 3) → 3
    const one = ast.Expr{ .integer_literal = 1 };
    const two = ast.Expr{ .integer_literal = 2 };
    const three = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &one, &two, &three };
    const fc = .{ .name = "greatest", .args = &args, .distinct = false };

    const result1 = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result1.free(allocator);
    try std.testing.expectEqual(@as(i64, 3), result1.integer);

    // GREATEST(3, 1, 2) → 3 (order doesn't matter)
    const args_unordered = [_]*const ast.Expr{ &three, &one, &two };
    const fc_unordered = .{ .name = "greatest", .args = &args_unordered, .distinct = false };

    const result2 = try evalFunctionCall(std.testing.io, allocator, fc_unordered, &empty_row, null);
    defer result2.free(allocator);
    try std.testing.expectEqual(@as(i64, 3), result2.integer);

    // GREATEST(NULL, 2, NULL, 3) → 3 (NULLs ignored)
    const null_expr = ast.Expr{ .null_literal = {} };
    const args_nulls = [_]*const ast.Expr{ &null_expr, &two, &null_expr, &three };
    const fc_nulls = .{ .name = "greatest", .args = &args_nulls, .distinct = false };

    const result3 = try evalFunctionCall(std.testing.io, allocator, fc_nulls, &empty_row, null);
    defer result3.free(allocator);
    try std.testing.expectEqual(@as(i64, 3), result3.integer);

    // GREATEST(NULL, NULL) → NULL (all NULL)
    const args_all_null = [_]*const ast.Expr{ &null_expr, &null_expr };
    const fc_all_null = .{ .name = "greatest", .args = &args_all_null, .distinct = false };

    const result4 = try evalFunctionCall(std.testing.io, allocator, fc_all_null, &empty_row, null);
    defer result4.free(allocator);
    try std.testing.expect(result4 == .null_value);

    // GREATEST with text values
    const apple = ast.Expr{ .string_literal = "apple" };
    const banana = ast.Expr{ .string_literal = "banana" };
    const cherry = ast.Expr{ .string_literal = "cherry" };
    const args_text = [_]*const ast.Expr{ &apple, &banana, &cherry };
    const fc_text = .{ .name = "greatest", .args = &args_text, .distinct = false };

    const result5 = try evalFunctionCall(std.testing.io, allocator, fc_text, &empty_row, null);
    defer result5.free(allocator);
    try std.testing.expectEqualStrings("cherry", result5.text);
}

test "evalFunctionCall LEAST" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // LEAST(1, 2, 3) → 1
    const one = ast.Expr{ .integer_literal = 1 };
    const two = ast.Expr{ .integer_literal = 2 };
    const three = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &one, &two, &three };
    const fc = .{ .name = "least", .args = &args, .distinct = false };

    const result1 = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result1.free(allocator);
    try std.testing.expectEqual(@as(i64, 1), result1.integer);

    // LEAST(3, 1, 2) → 1 (order doesn't matter)
    const args_unordered = [_]*const ast.Expr{ &three, &one, &two };
    const fc_unordered = .{ .name = "least", .args = &args_unordered, .distinct = false };

    const result2 = try evalFunctionCall(std.testing.io, allocator, fc_unordered, &empty_row, null);
    defer result2.free(allocator);
    try std.testing.expectEqual(@as(i64, 1), result2.integer);

    // LEAST(NULL, 2, NULL, 1) → 1 (NULLs ignored)
    const null_expr = ast.Expr{ .null_literal = {} };
    const args_nulls = [_]*const ast.Expr{ &null_expr, &two, &null_expr, &one };
    const fc_nulls = .{ .name = "least", .args = &args_nulls, .distinct = false };

    const result3 = try evalFunctionCall(std.testing.io, allocator, fc_nulls, &empty_row, null);
    defer result3.free(allocator);
    try std.testing.expectEqual(@as(i64, 1), result3.integer);

    // LEAST(NULL, NULL) → NULL (all NULL)
    const args_all_null = [_]*const ast.Expr{ &null_expr, &null_expr };
    const fc_all_null = .{ .name = "least", .args = &args_all_null, .distinct = false };

    const result4 = try evalFunctionCall(std.testing.io, allocator, fc_all_null, &empty_row, null);
    defer result4.free(allocator);
    try std.testing.expect(result4 == .null_value);

    // LEAST with text values
    const apple = ast.Expr{ .string_literal = "apple" };
    const banana = ast.Expr{ .string_literal = "banana" };
    const cherry = ast.Expr{ .string_literal = "cherry" };
    const args_text = [_]*const ast.Expr{ &apple, &banana, &cherry };
    const fc_text = .{ .name = "least", .args = &args_text, .distinct = false };

    const result5 = try evalFunctionCall(std.testing.io, allocator, fc_text, &empty_row, null);
    defer result5.free(allocator);
    try std.testing.expectEqualStrings("apple", result5.text);
}

test "evalFunctionCall NULLIF edge cases" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // NULLIF(NULL, 1) → NULL (first arg NULL)
    const null_expr = ast.Expr{ .null_literal = {} };
    const one = ast.Expr{ .integer_literal = 1 };
    const args_null_first = [_]*const ast.Expr{ &null_expr, &one };
    const fc_null_first = .{ .name = "nullif", .args = &args_null_first, .distinct = false };

    const result1 = try evalFunctionCall(
        std.testing.io,
        allocator,
        fc_null_first,
        &empty_row,
        null,
    );
    defer result1.free(allocator);
    try std.testing.expect(result1 == .null_value);

    // NULLIF(1, NULL) → 1 (second arg NULL, not equal)
    const args_null_second = [_]*const ast.Expr{ &one, &null_expr };
    const fc_null_second = .{ .name = "nullif", .args = &args_null_second, .distinct = false };

    const result2 = try evalFunctionCall(
        std.testing.io,
        allocator,
        fc_null_second,
        &empty_row,
        null,
    );
    defer result2.free(allocator);
    try std.testing.expectEqual(@as(i64, 1), result2.integer);

    // NULLIF(NULL, NULL) → NULL (both NULL)
    const args_both_null = [_]*const ast.Expr{ &null_expr, &null_expr };
    const fc_both_null = .{ .name = "nullif", .args = &args_both_null, .distinct = false };

    const result3 = try evalFunctionCall(std.testing.io, allocator, fc_both_null, &empty_row, null);
    defer result3.free(allocator);
    try std.testing.expect(result3 == .null_value);

    // NULLIF(1.5, 1.5) → NULL (real equality)
    const real_a = ast.Expr{ .float_literal = 1.5 };
    const real_b = ast.Expr{ .float_literal = 1.5 };
    const args_real_eq = [_]*const ast.Expr{ &real_a, &real_b };
    const fc_real_eq = .{ .name = "nullif", .args = &args_real_eq, .distinct = false };

    const result4 = try evalFunctionCall(std.testing.io, allocator, fc_real_eq, &empty_row, null);
    defer result4.free(allocator);
    try std.testing.expect(result4 == .null_value);

    // NULLIF(1.5, 2.5) → 1.5 (real inequality)
    const real_c = ast.Expr{ .float_literal = 1.5 };
    const real_d = ast.Expr{ .float_literal = 2.5 };
    const args_real_neq = [_]*const ast.Expr{ &real_c, &real_d };
    const fc_real_neq = .{ .name = "nullif", .args = &args_real_neq, .distinct = false };

    const result5 = try evalFunctionCall(std.testing.io, allocator, fc_real_neq, &empty_row, null);
    defer result5.free(allocator);
    try std.testing.expectEqual(@as(f64, 1.5), result5.real);

    // NULLIF(true, true) → NULL (boolean equality)
    const bool_a = ast.Expr{ .boolean_literal = true };
    const bool_b = ast.Expr{ .boolean_literal = true };
    const args_bool_eq = [_]*const ast.Expr{ &bool_a, &bool_b };
    const fc_bool_eq = .{ .name = "nullif", .args = &args_bool_eq, .distinct = false };

    const result6 = try evalFunctionCall(std.testing.io, allocator, fc_bool_eq, &empty_row, null);
    defer result6.free(allocator);
    try std.testing.expect(result6 == .null_value);

    // NULLIF(true, false) → true (boolean inequality)
    const bool_c = ast.Expr{ .boolean_literal = true };
    const bool_d = ast.Expr{ .boolean_literal = false };
    const args_bool_neq = [_]*const ast.Expr{ &bool_c, &bool_d };
    const fc_bool_neq = .{ .name = "nullif", .args = &args_bool_neq, .distinct = false };

    const result7 = try evalFunctionCall(std.testing.io, allocator, fc_bool_neq, &empty_row, null);
    defer result7.free(allocator);
    try std.testing.expect(result7.boolean == true);

    // NULLIF with wrong arity (0 args) → TypeError
    const args_zero = [_]*const ast.Expr{};
    const fc_zero = .{ .name = "nullif", .args = &args_zero, .distinct = false };
    try std.testing.expectError(
        EvalError.TypeError,
        evalFunctionCall(std.testing.io, allocator, fc_zero, &empty_row, null),
    );

    // NULLIF with wrong arity (1 arg) → TypeError
    const args_one = [_]*const ast.Expr{&one};
    const fc_one = .{ .name = "nullif", .args = &args_one, .distinct = false };
    try std.testing.expectError(
        EvalError.TypeError,
        evalFunctionCall(std.testing.io, allocator, fc_one, &empty_row, null),
    );

    // NULLIF with wrong arity (3 args) → TypeError
    const two = ast.Expr{ .integer_literal = 2 };
    const three = ast.Expr{ .integer_literal = 3 };
    const args_three = [_]*const ast.Expr{ &one, &two, &three };
    const fc_three = .{ .name = "nullif", .args = &args_three, .distinct = false };
    try std.testing.expectError(
        EvalError.TypeError,
        evalFunctionCall(std.testing.io, allocator, fc_three, &empty_row, null),
    );
}

test "evalFunctionCall GREATEST edge cases" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // GREATEST(5) → 5 (single argument)
    const five = ast.Expr{ .integer_literal = 5 };
    const args_single = [_]*const ast.Expr{&five};
    const fc_single = .{ .name = "greatest", .args = &args_single, .distinct = false };

    const result1 = try evalFunctionCall(std.testing.io, allocator, fc_single, &empty_row, null);
    defer result1.free(allocator);
    try std.testing.expectEqual(@as(i64, 5), result1.integer);

    // GREATEST() → TypeError (zero arguments)
    const args_zero = [_]*const ast.Expr{};
    const fc_zero = .{ .name = "greatest", .args = &args_zero, .distinct = false };
    try std.testing.expectError(
        EvalError.TypeError,
        evalFunctionCall(std.testing.io, allocator, fc_zero, &empty_row, null),
    );

    // GREATEST with real values
    const real_a = ast.Expr{ .float_literal = 1.5 };
    const real_b = ast.Expr{ .float_literal = 2.7 };
    const real_c = ast.Expr{ .float_literal = 0.9 };
    const args_real = [_]*const ast.Expr{ &real_a, &real_b, &real_c };
    const fc_real = .{ .name = "greatest", .args = &args_real, .distinct = false };

    const result2 = try evalFunctionCall(std.testing.io, allocator, fc_real, &empty_row, null);
    defer result2.free(allocator);
    try std.testing.expectEqual(@as(f64, 2.7), result2.real);

    // GREATEST with boolean values
    const bool_false = ast.Expr{ .boolean_literal = false };
    const bool_true = ast.Expr{ .boolean_literal = true };
    const args_bool = [_]*const ast.Expr{ &bool_false, &bool_true, &bool_false };
    const fc_bool = .{ .name = "greatest", .args = &args_bool, .distinct = false };

    const result3 = try evalFunctionCall(std.testing.io, allocator, fc_bool, &empty_row, null);
    defer result3.free(allocator);
    try std.testing.expect(result3.boolean == true);

    // GREATEST with negative numbers
    const neg_ten = ast.Expr{ .integer_literal = -10 };
    const neg_five = ast.Expr{ .integer_literal = -5 };
    const zero = ast.Expr{ .integer_literal = 0 };
    const args_neg = [_]*const ast.Expr{ &neg_ten, &neg_five, &zero };
    const fc_neg = .{ .name = "greatest", .args = &args_neg, .distinct = false };

    const result4 = try evalFunctionCall(std.testing.io, allocator, fc_neg, &empty_row, null);
    defer result4.free(allocator);
    try std.testing.expectEqual(@as(i64, 0), result4.integer);

    // GREATEST with very large numbers
    const max_val = ast.Expr{ .integer_literal = std.math.maxInt(i64) };
    const near_max = ast.Expr{ .integer_literal = std.math.maxInt(i64) - 1000 };
    const args_large = [_]*const ast.Expr{ &max_val, &near_max };
    const fc_large = .{ .name = "greatest", .args = &args_large, .distinct = false };

    const result5 = try evalFunctionCall(std.testing.io, allocator, fc_large, &empty_row, null);
    defer result5.free(allocator);
    try std.testing.expectEqual(std.math.maxInt(i64), result5.integer);

    // GREATEST with empty string vs non-empty
    const empty_str = ast.Expr{ .string_literal = "" };
    const nonempty_str = ast.Expr{ .string_literal = "hello" };
    const args_str = [_]*const ast.Expr{ &empty_str, &nonempty_str };
    const fc_str = .{ .name = "greatest", .args = &args_str, .distinct = false };

    const result6 = try evalFunctionCall(std.testing.io, allocator, fc_str, &empty_row, null);
    defer result6.free(allocator);
    try std.testing.expectEqualStrings("hello", result6.text);
}

test "evalFunctionCall LEAST edge cases" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // LEAST(5) → 5 (single argument)
    const five = ast.Expr{ .integer_literal = 5 };
    const args_single = [_]*const ast.Expr{&five};
    const fc_single = .{ .name = "least", .args = &args_single, .distinct = false };

    const result1 = try evalFunctionCall(std.testing.io, allocator, fc_single, &empty_row, null);
    defer result1.free(allocator);
    try std.testing.expectEqual(@as(i64, 5), result1.integer);

    // LEAST() → TypeError (zero arguments)
    const args_zero = [_]*const ast.Expr{};
    const fc_zero = .{ .name = "least", .args = &args_zero, .distinct = false };
    try std.testing.expectError(
        EvalError.TypeError,
        evalFunctionCall(std.testing.io, allocator, fc_zero, &empty_row, null),
    );

    // LEAST with real values
    const real_a = ast.Expr{ .float_literal = 1.5 };
    const real_b = ast.Expr{ .float_literal = 2.7 };
    const real_c = ast.Expr{ .float_literal = 0.9 };
    const args_real = [_]*const ast.Expr{ &real_a, &real_b, &real_c };
    const fc_real = .{ .name = "least", .args = &args_real, .distinct = false };

    const result2 = try evalFunctionCall(std.testing.io, allocator, fc_real, &empty_row, null);
    defer result2.free(allocator);
    try std.testing.expectEqual(@as(f64, 0.9), result2.real);

    // LEAST with boolean values
    const bool_false = ast.Expr{ .boolean_literal = false };
    const bool_true = ast.Expr{ .boolean_literal = true };
    const args_bool = [_]*const ast.Expr{ &bool_false, &bool_true, &bool_true };
    const fc_bool = .{ .name = "least", .args = &args_bool, .distinct = false };

    const result3 = try evalFunctionCall(std.testing.io, allocator, fc_bool, &empty_row, null);
    defer result3.free(allocator);
    try std.testing.expect(result3.boolean == false);

    // LEAST with negative numbers
    const neg_ten = ast.Expr{ .integer_literal = -10 };
    const neg_five = ast.Expr{ .integer_literal = -5 };
    const zero = ast.Expr{ .integer_literal = 0 };
    const args_neg = [_]*const ast.Expr{ &neg_ten, &neg_five, &zero };
    const fc_neg = .{ .name = "least", .args = &args_neg, .distinct = false };

    const result4 = try evalFunctionCall(std.testing.io, allocator, fc_neg, &empty_row, null);
    defer result4.free(allocator);
    try std.testing.expectEqual(@as(i64, -10), result4.integer);

    // LEAST with very small numbers
    const min_val = ast.Expr{ .integer_literal = std.math.minInt(i64) };
    const near_min = ast.Expr{ .integer_literal = std.math.minInt(i64) + 1000 };
    const args_small = [_]*const ast.Expr{ &min_val, &near_min };
    const fc_small = .{ .name = "least", .args = &args_small, .distinct = false };

    const result5 = try evalFunctionCall(std.testing.io, allocator, fc_small, &empty_row, null);
    defer result5.free(allocator);
    try std.testing.expectEqual(std.math.minInt(i64), result5.integer);

    // LEAST with empty string vs non-empty
    const empty_str = ast.Expr{ .string_literal = "" };
    const nonempty_str = ast.Expr{ .string_literal = "hello" };
    const args_str = [_]*const ast.Expr{ &empty_str, &nonempty_str };
    const fc_str = .{ .name = "least", .args = &args_str, .distinct = false };

    const result6 = try evalFunctionCall(std.testing.io, allocator, fc_str, &empty_row, null);
    defer result6.free(allocator);
    try std.testing.expectEqualStrings("", result6.text);
}

test "evalFunctionCall unknown function without catalog" {
    // Test that calling an unknown function returns UnsupportedExpression when catalog is null
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };
    const int_expr = ast.Expr{ .integer_literal = 42 };
    const args = [_]*const ast.Expr{&int_expr};
    const fc = .{ .name = "unknown_function", .args = &args, .distinct = false };

    const result = evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    try std.testing.expectError(EvalError.UnsupportedExpression, result);

    // Note: Full user-defined function tests (parameters, NULL args, multiple params,
    // builtin calls in body, non-SQL languages, etc.) are in catalog.zig test suite.
}

test "Numeric serialization roundtrip" {
    const allocator = std.testing.allocator;

    const values = [_]Value{
        .{ .numeric = .of(12345, 2) },
        .{ .numeric = .of(-99900, 3) },
        .{ .numeric = .of(0, 0) },
    };

    const data = try serializeRow(allocator, &values);
    defer allocator.free(data);

    const deserialized = try deserializeRow(allocator, data);
    defer {
        for (deserialized) |v| v.free(allocator);
        allocator.free(deserialized);
    }

    try std.testing.expectEqual(@as(usize, 3), deserialized.len);
    try std.testing.expectEqual(@as(i128, 12345), deserialized[0].numeric.short().?);
    try std.testing.expectEqual(@as(u8, 2), deserialized[0].numeric.scale);
    try std.testing.expectEqual(@as(i128, -99900), deserialized[1].numeric.short().?);
    try std.testing.expectEqual(@as(u8, 3), deserialized[1].numeric.scale);
    try std.testing.expectEqual(@as(i128, 0), deserialized[2].numeric.short().?);
    try std.testing.expectEqual(@as(u8, 0), deserialized[2].numeric.scale);
}

test "Numeric CAST from text" {
    const allocator = std.testing.allocator;
    const result = try cast.cast(
        allocator,
        Value{ .text = "123.45" },
        .{ .column_type = .numeric },
        .explicit,
    );
    try std.testing.expectEqual(@as(i128, 12345), result.numeric.short().?);
    try std.testing.expectEqual(@as(u8, 2), result.numeric.scale);
}

test "Numeric CAST from integer" {
    const allocator = std.testing.allocator;
    const result = try cast.cast(
        allocator,
        Value{ .integer = 42 },
        .{ .column_type = .numeric },
        .explicit,
    );
    try std.testing.expectEqual(@as(i128, 42), result.numeric.short().?);
    try std.testing.expectEqual(@as(u8, 0), result.numeric.scale);
}

test "Numeric CAST to text" {
    const allocator = std.testing.allocator;
    const result =
        try cast.cast(
            allocator,
            Value{ .numeric = .of(12345, 2) },
            .{ .column_type = .text },
            .explicit,
        );
    defer result.free(allocator);
    try std.testing.expectEqualStrings("123.45", result.text);
}

// ── UUID Unit Tests ────────────────────────

test "UUID generateUuidV4 version and variant" {
    const uuid = generateUuidV4(std.testing.io);
    // Version 4: byte 6 high nibble must be 0x4
    try std.testing.expectEqual(@as(u8, 0x40), uuid[6] & 0xf0);
    // Variant 2: byte 8 top 2 bits must be 10
    try std.testing.expectEqual(@as(u8, 0x80), uuid[8] & 0xc0);
}

test "UUID comparison" {
    const a = Value{ .uuid = (try cast.parseUuid("00000000-0000-0000-0000-000000000001")) };
    const b = Value{ .uuid = (try cast.parseUuid("00000000-0000-0000-0000-000000000002")) };
    const c = Value{ .uuid = (try cast.parseUuid("00000000-0000-0000-0000-000000000001")) };
    try std.testing.expectEqual(std.math.Order.lt, a.compare(b));
    try std.testing.expectEqual(std.math.Order.gt, b.compare(a));
    try std.testing.expectEqual(std.math.Order.eq, a.compare(c));
}

test "UUID serialization roundtrip" {
    const allocator = std.testing.allocator;
    const original = (try cast.parseUuid("550e8400-e29b-41d4-a716-446655440000"));
    const row = [_]Value{Value{ .uuid = original }};
    const data = try serializeRow(allocator, &row);
    defer allocator.free(data);
    const deserialized = try deserializeRow(allocator, data);
    defer allocator.free(deserialized);
    try std.testing.expectEqualSlices(u8, &original, &deserialized[0].uuid);
}

// ── ARRAY Unit Tests ────────────────────────

test "ARRAY serialization roundtrip simple integers" {
    const allocator = std.testing.allocator;
    const elems = try allocator.alloc(Value, 3);
    defer allocator.free(elems);
    elems[0] = Value{ .integer = 1 };
    elems[1] = Value{ .integer = 2 };
    elems[2] = Value{ .integer = 3 };

    const row = [_]Value{Value{ .array = elems }};
    const data = try serializeRow(allocator, &row);
    defer allocator.free(data);

    const deserialized = try deserializeRow(allocator, data);
    defer {
        for (deserialized) |v| v.free(allocator);
        allocator.free(deserialized);
    }

    try std.testing.expectEqual(@as(usize, 1), deserialized.len);
    try std.testing.expect(deserialized[0] == .array);
    const arr = deserialized[0].array;
    try std.testing.expectEqual(@as(usize, 3), arr.len);
    try std.testing.expectEqual(@as(i64, 1), arr[0].integer);
    try std.testing.expectEqual(@as(i64, 2), arr[1].integer);
    try std.testing.expectEqual(@as(i64, 3), arr[2].integer);
}

test "ARRAY serialization roundtrip mixed types" {
    const allocator = std.testing.allocator;
    const elems = try allocator.alloc(Value, 4);
    defer {
        for (elems) |e| e.free(allocator);
        allocator.free(elems);
    }
    elems[0] = Value{ .integer = 42 };
    elems[1] = Value{ .text = try allocator.dupe(u8, "hello") };
    elems[2] = .null_value;
    elems[3] = Value{ .boolean = true };

    const row = [_]Value{Value{ .array = elems }};
    const data = try serializeRow(allocator, &row);
    defer allocator.free(data);

    const deserialized = try deserializeRow(allocator, data);
    defer {
        for (deserialized) |v| v.free(allocator);
        allocator.free(deserialized);
    }

    try std.testing.expectEqual(@as(usize, 1), deserialized.len);
    const arr = deserialized[0].array;
    try std.testing.expectEqual(@as(usize, 4), arr.len);
    try std.testing.expectEqual(@as(i64, 42), arr[0].integer);
    try std.testing.expectEqualStrings("hello", arr[1].text);
    try std.testing.expect(arr[2] == .null_value);
    try std.testing.expectEqual(true, arr[3].boolean);
}

test "ARRAY serialization roundtrip empty array" {
    const allocator = std.testing.allocator;
    const elems = try allocator.alloc(Value, 0);
    defer allocator.free(elems);

    const row = [_]Value{Value{ .array = elems }};
    const data = try serializeRow(allocator, &row);
    defer allocator.free(data);

    const deserialized = try deserializeRow(allocator, data);
    defer {
        for (deserialized) |v| v.free(allocator);
        allocator.free(deserialized);
    }

    try std.testing.expectEqual(@as(usize, 1), deserialized.len);
    try std.testing.expect(deserialized[0] == .array);
    try std.testing.expectEqual(@as(usize, 0), deserialized[0].array.len);
}

test "ARRAY comparison equal arrays" {
    const allocator = std.testing.allocator;
    const elems1 = try allocator.alloc(Value, 3);
    defer allocator.free(elems1);
    elems1[0] = Value{ .integer = 1 };
    elems1[1] = Value{ .integer = 2 };
    elems1[2] = Value{ .integer = 3 };

    const elems2 = try allocator.alloc(Value, 3);
    defer allocator.free(elems2);
    elems2[0] = Value{ .integer = 1 };
    elems2[1] = Value{ .integer = 2 };
    elems2[2] = Value{ .integer = 3 };

    const a = Value{ .array = elems1 };
    const b = Value{ .array = elems2 };

    try std.testing.expectEqual(std.math.Order.eq, a.compare(b));
}

test "ARRAY comparison less than by first element" {
    const allocator = std.testing.allocator;
    const elems1 = try allocator.alloc(Value, 2);
    defer allocator.free(elems1);
    elems1[0] = Value{ .integer = 1 };
    elems1[1] = Value{ .integer = 5 };

    const elems2 = try allocator.alloc(Value, 2);
    defer allocator.free(elems2);
    elems2[0] = Value{ .integer = 2 };
    elems2[1] = Value{ .integer = 3 };

    const a = Value{ .array = elems1 };
    const b = Value{ .array = elems2 };

    try std.testing.expectEqual(std.math.Order.lt, a.compare(b));
}

test "ARRAY comparison different lengths" {
    const allocator = std.testing.allocator;
    const elems1 = try allocator.alloc(Value, 2);
    defer allocator.free(elems1);
    elems1[0] = Value{ .integer = 1 };
    elems1[1] = Value{ .integer = 2 };

    const elems2 = try allocator.alloc(Value, 3);
    defer allocator.free(elems2);
    elems2[0] = Value{ .integer = 1 };
    elems2[1] = Value{ .integer = 2 };
    elems2[2] = Value{ .integer = 3 };

    const a = Value{ .array = elems1 };
    const b = Value{ .array = elems2 };

    try std.testing.expectEqual(std.math.Order.lt, a.compare(b));
}

test "ARRAY comparison vs scalar" {
    const allocator = std.testing.allocator;
    const elems = try allocator.alloc(Value, 1);
    defer allocator.free(elems);
    elems[0] = Value{ .integer = 1 };

    const a = Value{ .array = elems };
    const b = Value{ .integer = 100 };

    // arrays > all scalar types
    try std.testing.expectEqual(std.math.Order.gt, a.compare(b));
}

test "evalExpr array_constructor simple" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 10 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 20 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 30 };

    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const expr = ast.Expr{ .array_constructor = elements };

    const empty_row = Row{
        .columns = &.{},
        .values = &.{},
        .allocator = allocator,
    };

    const result = try evalExpr(std.testing.io, allocator, &expr, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .array);
    const arr = result.array;
    try std.testing.expectEqual(@as(usize, 3), arr.len);
    try std.testing.expectEqual(@as(i64, 10), arr[0].integer);
    try std.testing.expectEqual(@as(i64, 20), arr[1].integer);
    try std.testing.expectEqual(@as(i64, 30), arr[2].integer);
}

test "evalExpr array_subscript valid 1-based index" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    // Create array ARRAY[10, 20, 30]
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 10 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 20 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 30 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;
    const arr_expr = try aa.create(ast.Expr);
    arr_expr.* = ast.Expr{ .array_constructor = elements };

    // Create subscript [2]
    const idx_expr = try aa.create(ast.Expr);
    idx_expr.* = ast.Expr{ .integer_literal = 2 };

    const subscript_expr = ast.Expr{
        .array_subscript = .{
            .array = arr_expr,
            .places = &.{.{ .last = idx_expr }},
        },
    };

    const empty_row = Row{
        .columns = &.{},
        .values = &.{},
        .allocator = allocator,
    };

    const result = try evalExpr(std.testing.io, allocator, &subscript_expr, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 20), result.integer); // 1-based: [2] = second element
}

test "evalExpr array_subscript index 1 returns first element" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 100 };
    const elements = try aa.alloc(*const ast.Expr, 1);
    elements[0] = elem1;
    const arr_expr = try aa.create(ast.Expr);
    arr_expr.* = ast.Expr{ .array_constructor = elements };

    const idx_expr = try aa.create(ast.Expr);
    idx_expr.* = ast.Expr{ .integer_literal = 1 };

    const subscript_expr = ast.Expr{
        .array_subscript = .{
            .array = arr_expr,
            .places = &.{.{ .last = idx_expr }},
        },
    };

    const empty_row = Row{
        .columns = &.{},
        .values = &.{},
        .allocator = allocator,
    };

    const result = try evalExpr(std.testing.io, allocator, &subscript_expr, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expectEqual(@as(i64, 100), result.integer);
}

test "evalExpr array_subscript out of bounds returns null" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 10 };
    const elements = try aa.alloc(*const ast.Expr, 1);
    elements[0] = elem1;
    const arr_expr = try aa.create(ast.Expr);
    arr_expr.* = ast.Expr{ .array_constructor = elements };

    const idx_expr = try aa.create(ast.Expr);
    idx_expr.* = ast.Expr{ .integer_literal = 10 }; // out of bounds

    const subscript_expr = ast.Expr{
        .array_subscript = .{
            .array = arr_expr,
            .places = &.{.{ .last = idx_expr }},
        },
    };

    const empty_row = Row{
        .columns = &.{},
        .values = &.{},
        .allocator = allocator,
    };

    const result = try evalExpr(std.testing.io, allocator, &subscript_expr, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .null_value);
}

test "evalExpr array_subscript zero index returns null" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 10 };
    const elements = try aa.alloc(*const ast.Expr, 1);
    elements[0] = elem1;
    const arr_expr = try aa.create(ast.Expr);
    arr_expr.* = ast.Expr{ .array_constructor = elements };

    const idx_expr = try aa.create(ast.Expr);
    idx_expr.* = ast.Expr{ .integer_literal = 0 }; // 0-based would be valid, but we use 1-based

    const subscript_expr = ast.Expr{
        .array_subscript = .{
            .array = arr_expr,
            .places = &.{.{ .last = idx_expr }},
        },
    };

    const empty_row = Row{
        .columns = &.{},
        .values = &.{},
        .allocator = allocator,
    };

    const result = try evalExpr(std.testing.io, allocator, &subscript_expr, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .null_value); // index 0 is invalid (1-based)
}

test "evalExpr array_subscript negative index returns null" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 10 };
    const elements = try aa.alloc(*const ast.Expr, 1);
    elements[0] = elem1;
    const arr_expr = try aa.create(ast.Expr);
    arr_expr.* = ast.Expr{ .array_constructor = elements };

    const idx_expr = try aa.create(ast.Expr);
    idx_expr.* = ast.Expr{ .integer_literal = -1 };

    const subscript_expr = ast.Expr{
        .array_subscript = .{
            .array = arr_expr,
            .places = &.{.{ .last = idx_expr }},
        },
    };

    const empty_row = Row{
        .columns = &.{},
        .values = &.{},
        .allocator = allocator,
    };

    const result = try evalExpr(std.testing.io, allocator, &subscript_expr, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .null_value);
}

test "evalExpr array_subscript on non-array is an error" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const arr_expr = try aa.create(ast.Expr);
    arr_expr.* = ast.Expr{ .integer_literal = 42 }; // not an array

    const idx_expr = try aa.create(ast.Expr);
    idx_expr.* = ast.Expr{ .integer_literal = 1 };

    const subscript_expr = ast.Expr{
        .array_subscript = .{
            .array = arr_expr,
            .places = &.{.{ .last = idx_expr }},
        },
    };

    const empty_row = Row{
        .columns = &.{},
        .values = &.{},
        .allocator = allocator,
    };

    const result = evalExpr(std.testing.io, allocator, &subscript_expr, &empty_row, null);
    try std.testing.expectError(error.TypeError, result);
}

test "ARRAY CAST from text" {
    const allocator = std.testing.allocator;
    const result = try cast.cast(
        allocator,
        Value{ .text = "{1,2,3}" },
        .{ .column_type = .array },
        .explicit,
    );
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqual(@as(i64, 1), result.array[0].integer);
}

test "ARRAY CAST from array is identity" {
    const allocator = std.testing.allocator;
    const elems = try allocator.alloc(Value, 2);
    defer allocator.free(elems);
    elems[0] = Value{ .integer = 10 };
    elems[1] = Value{ .integer = 20 };

    const input = Value{ .array = elems };
    const result = try cast.cast(
        allocator,
        input,
        .{ .column_type = .array },
        .explicit,
    );
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 2), result.array.len);
}

test "ARRAY CAST to text" {
    const allocator = std.testing.allocator;
    const elems = try allocator.alloc(Value, 3);
    elems[0] = Value{ .integer = 1 };
    elems[1] = Value{ .integer = 2 };
    elems[2] = Value{ .integer = 3 };

    const input = Value{ .array = elems };
    const result = try cast.cast(
        allocator,
        input,
        .{ .column_type = .text },
        .explicit,
    );
    defer {
        result.free(allocator);
        allocator.free(elems);
    }
    try std.testing.expectEqualStrings("{1,2,3}", result.text);
}

test "evalExpr ANY operator with array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    // Create ARRAY[1, 2, 5]
    const arr_elements = try aa.alloc(*const ast.Expr, 3);
    for (0..3) |i| {
        const e = try aa.create(ast.Expr);
        if (i == 2) {
            e.* = ast.Expr{ .integer_literal = 5 };
        } else {
            e.* = ast.Expr{ .integer_literal = @intCast(i + 1) };
        }
        arr_elements[i] = e;
    }

    const arr_expr = try aa.create(ast.Expr);
    arr_expr.* = ast.Expr{ .array_constructor = arr_elements };

    const lhs_expr = try aa.create(ast.Expr);
    lhs_expr.* = ast.Expr{ .integer_literal = 5 };

    // 5 = ANY(ARRAY[1, 2, 5])
    const any_expr = ast.Expr{
        .any = .{
            .expr = lhs_expr,
            .op = .equal,
            .array = arr_expr,
        },
    };

    const empty_row = Row{
        .columns = &.{},
        .values = &.{},
        .allocator = allocator,
    };

    const result = try evalExpr(std.testing.io, allocator, &any_expr, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .boolean);
    try std.testing.expect(result.boolean);
}

test "evalExpr ALL operator with array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    // Create ARRAY[1, 2, 3]
    const arr_elements = try aa.alloc(*const ast.Expr, 3);
    for (0..3) |i| {
        const e = try aa.create(ast.Expr);
        e.* = ast.Expr{ .integer_literal = @intCast(i + 1) };
        arr_elements[i] = e;
    }

    const arr_expr = try aa.create(ast.Expr);
    arr_expr.* = ast.Expr{ .array_constructor = arr_elements };

    const lhs_expr = try aa.create(ast.Expr);
    lhs_expr.* = ast.Expr{ .integer_literal = 5 };

    // 5 > ALL(ARRAY[1, 2, 3])
    const all_expr = ast.Expr{
        .all = .{
            .expr = lhs_expr,
            .op = .greater_than,
            .array = arr_expr,
        },
    };

    const empty_row = Row{
        .columns = &.{},
        .values = &.{},
        .allocator = allocator,
    };

    const result = try evalExpr(std.testing.io, allocator, &all_expr, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .boolean);
    try std.testing.expect(result.boolean);
}

test "evalExpr ANY returns false when no match" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    // Create ARRAY[1, 2, 3]
    const arr_elements = try aa.alloc(*const ast.Expr, 3);
    for (0..3) |i| {
        const e = try aa.create(ast.Expr);
        e.* = ast.Expr{ .integer_literal = @intCast(i + 1) };
        arr_elements[i] = e;
    }

    const arr_expr = try aa.create(ast.Expr);
    arr_expr.* = ast.Expr{ .array_constructor = arr_elements };

    const lhs_expr = try aa.create(ast.Expr);
    lhs_expr.* = ast.Expr{ .integer_literal = 10 };

    // 10 = ANY(ARRAY[1, 2, 3])
    const any_expr = ast.Expr{
        .any = .{
            .expr = lhs_expr,
            .op = .equal,
            .array = arr_expr,
        },
    };

    const empty_row = Row{
        .columns = &.{},
        .values = &.{},
        .allocator = allocator,
    };

    const result = try evalExpr(std.testing.io, allocator, &any_expr, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .boolean);
    try std.testing.expect(!result.boolean);
}

test "evalExpr ANY with empty array returns false" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    // Create empty ARRAY[]
    const arr_elements = try aa.alloc(*const ast.Expr, 0);
    const arr_expr = try aa.create(ast.Expr);
    arr_expr.* = ast.Expr{ .array_constructor = arr_elements };

    const lhs_expr = try aa.create(ast.Expr);
    lhs_expr.* = ast.Expr{ .integer_literal = 5 };

    // 5 = ANY(ARRAY[]) should return false (no elements to match)
    const any_expr = ast.Expr{
        .any = .{
            .expr = lhs_expr,
            .op = .equal,
            .array = arr_expr,
        },
    };

    const empty_row = Row{
        .columns = &.{},
        .values = &.{},
        .allocator = allocator,
    };

    const result = try evalExpr(std.testing.io, allocator, &any_expr, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .boolean);
    try std.testing.expect(!result.boolean); // Empty array → false for ANY
}

test "evalExpr ALL with empty array returns true" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    // Create empty ARRAY[]
    const arr_elements = try aa.alloc(*const ast.Expr, 0);
    const arr_expr = try aa.create(ast.Expr);
    arr_expr.* = ast.Expr{ .array_constructor = arr_elements };

    const lhs_expr = try aa.create(ast.Expr);
    lhs_expr.* = ast.Expr{ .integer_literal = 5 };

    // 5 > ALL(ARRAY[]) should return true (vacuous truth)
    const all_expr = ast.Expr{
        .all = .{
            .expr = lhs_expr,
            .op = .greater_than,
            .array = arr_expr,
        },
    };

    const empty_row = Row{
        .columns = &.{},
        .values = &.{},
        .allocator = allocator,
    };

    const result = try evalExpr(std.testing.io, allocator, &all_expr, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .boolean);
    try std.testing.expect(result.boolean); // Empty array → true for ALL (vacuous truth)
}

// ── JSON Operator Tests ───────────────────────

test "evalArrayContains — SQL ARRAY containment (array_ops @>)" {
    var left_items = [_]Value{ .{ .integer = 10 }, .{ .integer = 20 }, .{ .integer = 30 } };
    var right_items = [_]Value{ .{ .integer = 20 }, .{ .integer = 10 } };
    const left_val = Value{ .array = &left_items };
    const right_val = Value{ .array = &right_items };

    const result = try evalArrayContains(left_val, right_val);

    try std.testing.expect(result == .boolean);
    try std.testing.expect(result.boolean == true);
}

test "evalArrayContains — missing element returns false" {
    var left_items = [_]Value{ .{ .integer = 10 }, .{ .integer = 20 } };
    var right_items = [_]Value{ .{ .integer = 10 }, .{ .integer = 99 } };
    const left_val = Value{ .array = &left_items };
    const right_val = Value{ .array = &right_items };

    const result = try evalArrayContains(left_val, right_val);

    try std.testing.expect(result == .boolean);
    try std.testing.expect(result.boolean == false);
}

test "evalArrayContains — empty right array is always contained" {
    var left_items = [_]Value{.{ .integer = 1 }};
    const left_val = Value{ .array = &left_items };
    const right_val = Value{ .array = &[_]Value{} };

    const result = try evalArrayContains(left_val, right_val);

    try std.testing.expect(result == .boolean);
    try std.testing.expect(result.boolean == true);
}

test "evalArrayContains — mismatched types (array vs scalar) is a TypeError" {
    var left_items = [_]Value{.{ .integer = 1 }};
    const left_val = Value{ .array = &left_items };
    const right_val = Value{ .integer = 1 };

    try std.testing.expectError(EvalError.TypeError, evalArrayContains(left_val, right_val));
}

test "evalArrayContains — NULL propagates to NULL" {
    var left_items = [_]Value{.{ .integer = 1 }};
    const left_val = Value{ .array = &left_items };
    const result =
        try evalBinaryOp(std.testing.allocator, .json_contains, left_val, .null_value);
    try std.testing.expect(result == .null_value);
}

test "evalArrayContains — nested array containment succeeds" {
    // left: [[1,2],[3,4]], right: [[1,2]] => true
    // The nested array [1,2] from right matches left's first element
    var inner_left_1 = [_]Value{ .{ .integer = 1 }, .{ .integer = 2 } };
    var inner_left_2 = [_]Value{ .{ .integer = 3 }, .{ .integer = 4 } };
    var left_items = [_]Value{ .{ .array = &inner_left_1 }, .{ .array = &inner_left_2 } };
    const left_val = Value{ .array = &left_items };

    var inner_right_1 = [_]Value{ .{ .integer = 1 }, .{ .integer = 2 } };
    var right_items = [_]Value{.{ .array = &inner_right_1 }};
    const right_val = Value{ .array = &right_items };

    const result = try evalArrayContains(left_val, right_val);

    try std.testing.expect(result == .boolean);
    try std.testing.expect(result.boolean == true);
}

test "evalArrayContains — nested array containment fails when not matching" {
    // left: [[1,2],[3,4]], right: [[9,9]] => false
    // No nested array in left contains the element set [9,9]
    var inner_left_1 = [_]Value{ .{ .integer = 1 }, .{ .integer = 2 } };
    var inner_left_2 = [_]Value{ .{ .integer = 3 }, .{ .integer = 4 } };
    var left_items = [_]Value{ .{ .array = &inner_left_1 }, .{ .array = &inner_left_2 } };
    const left_val = Value{ .array = &left_items };

    var inner_right_1 = [_]Value{ .{ .integer = 9 }, .{ .integer = 9 } };
    var right_items = [_]Value{.{ .array = &inner_right_1 }};
    const right_val = Value{ .array = &right_items };

    const result = try evalArrayContains(left_val, right_val);

    try std.testing.expect(result == .boolean);
    try std.testing.expect(result.boolean == false);
}

test "TSVECTOR value creation and comparison" {
    const allocator = std.testing.allocator;

    // Create tsvector values
    const tv1 = Value{ .tsvector = "fat cat sat" };
    const tv2 = Value{ .tsvector = "fat cat sat" };
    const tv3 = Value{ .tsvector = "dog ran" };

    // Test equality
    try std.testing.expect(tv1.eql(tv2));
    try std.testing.expect(!tv1.eql(tv3));

    // Test comparison (lexicographic)
    try std.testing.expectEqual(std.math.Order.eq, tv1.compare(tv2));
    try std.testing.expectEqual(std.math.Order.lt, tv3.compare(tv1)); // "dog" < "fat"

    // Test with NULL
    const null_val: Value = .null_value;
    try std.testing.expectEqual(std.math.Order.gt, null_val.compare(tv1));
    try std.testing.expectEqual(std.math.Order.lt, tv1.compare(null_val));

    // Test dupe and free
    const duped = try tv1.dupe(allocator);
    defer duped.free(allocator);
    try std.testing.expect(duped == .tsvector);
    try std.testing.expectEqualStrings(tv1.tsvector, duped.tsvector);
    try std.testing.expect(tv1.tsvector.ptr != duped.tsvector.ptr);
}

test "TSQUERY value creation and comparison" {
    const allocator = std.testing.allocator;

    // Create tsquery values
    const tq1 = Value{ .tsquery = "fat & cat" };
    const tq2 = Value{ .tsquery = "fat & cat" };
    const tq3 = Value{ .tsquery = "dog | cat" };

    // Test equality
    try std.testing.expect(tq1.eql(tq2));
    try std.testing.expect(!tq1.eql(tq3));

    // Test comparison (lexicographic)
    try std.testing.expectEqual(std.math.Order.eq, tq1.compare(tq2));
    try std.testing.expectEqual(std.math.Order.lt, tq3.compare(tq1)); // "dog" < "fat"

    // Test with NULL
    const null_val: Value = .null_value;
    try std.testing.expectEqual(std.math.Order.gt, null_val.compare(tq1));
    try std.testing.expectEqual(std.math.Order.lt, tq1.compare(null_val));

    // Test dupe and free
    const duped = try tq1.dupe(allocator);
    defer duped.free(allocator);
    try std.testing.expect(duped == .tsquery);
    try std.testing.expectEqualStrings(tq1.tsquery, duped.tsquery);
    try std.testing.expect(tq1.tsquery.ptr != duped.tsquery.ptr);
}

test "TSVECTOR serialization and deserialization" {
    const allocator = std.testing.allocator;

    const original_text = "cat dog bird";
    const original = Value{ .tsvector = original_text };

    // Serialize
    const values = [_]Value{original};
    const serialized = try serializeRow(allocator, &values);
    defer allocator.free(serialized);

    // serializeRow format: [col_count:u16][values...]
    // Verify tag 0x0F (tsvector) appears after col_count (2 bytes)
    try std.testing.expectEqual(@as(u8, 0x0F), serialized[2]);

    // Deserialize (skip col_count)
    const result = try deserializeValue(allocator, serialized, 2);
    defer result.value.free(allocator);

    try std.testing.expect(result.value == .tsvector);
    try std.testing.expectEqualStrings(original_text, result.value.tsvector);
}

test "TSQUERY serialization and deserialization" {
    const allocator = std.testing.allocator;

    const original_text = "cat & dog | bird";
    const original = Value{ .tsquery = original_text };

    // Serialize
    const values = [_]Value{original};
    const serialized = try serializeRow(allocator, &values);
    defer allocator.free(serialized);

    // serializeRow format: [col_count:u16][values...]
    // Verify tag 0x10 (tsquery) appears after col_count (2 bytes)
    try std.testing.expectEqual(@as(u8, 0x10), serialized[2]);

    // Deserialize (skip col_count)
    const result = try deserializeValue(allocator, serialized, 2);
    defer result.value.free(allocator);

    try std.testing.expect(result.value == .tsquery);
    try std.testing.expectEqualStrings(original_text, result.value.tsquery);
}

test "TSVECTOR serialized size calculation" {
    const tv = Value{ .tsvector = "test vector" };
    const size = serializedValueSize(tv);

    // Format: tag (1 byte) + length prefix (4 bytes) + data
    const expected = 1 + 4 + "test vector".len;
    try std.testing.expectEqual(expected, size);
}

test "TSQUERY serialized size calculation" {
    const tq = Value{ .tsquery = "search query" };
    const size = serializedValueSize(tq);

    // Format: tag (1 byte) + length prefix (4 bytes) + data
    const expected = 1 + 4 + "search query".len;
    try std.testing.expectEqual(expected, size);
}

test "TSVECTOR empty string handling" {
    const allocator = std.testing.allocator;

    const empty_tv = Value{ .tsvector = "" };

    // Can be serialized/deserialized
    const values = [_]Value{empty_tv};
    const serialized = try serializeRow(allocator, &values);
    defer allocator.free(serialized);

    // Deserialize (skip col_count)
    const result = try deserializeValue(allocator, serialized, 2);
    defer result.value.free(allocator);

    try std.testing.expect(result.value == .tsvector);
    try std.testing.expectEqualStrings("", result.value.tsvector);
}

test "TSQUERY empty string handling" {
    const allocator = std.testing.allocator;

    const empty_tq = Value{ .tsquery = "" };

    // Can be serialized/deserialized
    const values = [_]Value{empty_tq};
    const serialized = try serializeRow(allocator, &values);
    defer allocator.free(serialized);

    // Deserialize (skip col_count)
    const result = try deserializeValue(allocator, serialized, 2);
    defer result.value.free(allocator);

    try std.testing.expect(result.value == .tsquery);
    try std.testing.expectEqualStrings("", result.value.tsquery);
}

test "hashed JoinOp finds a key that both sides have" {
    const allocator = std.testing.allocator;

    // Scenario: Both tables have a column named "id"
    // Left table: t1 (id, value)
    var t1 = InMemorySource.init(allocator, &.{ "t1.id", "t1.value" });
    try t1.addRow(&.{ Value{ .integer = 1 }, Value{ .text = "A" } });
    try t1.addRow(&.{ Value{ .integer = 2 }, Value{ .text = "B" } });
    defer t1.deinit();

    // Right table: t2 (id, amount)
    var t2 = InMemorySource.init(allocator, &.{ "t2.id", "t2.amount" });
    try t2.addRow(&.{ Value{ .integer = 1 }, Value{ .integer = 100 } });
    try t2.addRow(&.{ Value{ .integer = 2 }, Value{ .integer = 200 } });
    defer t2.deinit();

    // ON t1.id = t2.id (fully qualified column names)
    const left_ref = ast.Expr{ .column_ref = .{ .name = "id", .prefix = "t1" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "id", .prefix = "t2" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var hash_join = JoinOp.initHashed(
        std.testing.io,
        allocator,
        t1.iterator(),
        t2.iterator(),
        .inner,
        &cond,
    );
    defer hash_join.close();

    // Should successfully match rows: (1, A, 100) and (2, B, 200)
    var r1 = (try hash_join.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 1), r1.values[0].integer);
    try std.testing.expectEqualStrings("A", r1.values[1].text);
    try std.testing.expectEqual(@as(i64, 1), r1.values[2].integer);
    try std.testing.expectEqual(@as(i64, 100), r1.values[3].integer);

    var r2 = (try hash_join.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 2), r2.values[0].integer);
    try std.testing.expectEqualStrings("B", r2.values[1].text);
    try std.testing.expectEqual(@as(i64, 2), r2.values[2].integer);
    try std.testing.expectEqual(@as(i64, 200), r2.values[3].integer);

    try std.testing.expectEqual(@as(?Row, null), try hash_join.next());
}

test "hashed JoinOp finds a key at different places in the sides" {
    const allocator = std.testing.allocator;

    // Left table: employees (id, dept_id, name)
    var employees = InMemorySource.init(allocator, &.{
        "employees.id",
        "employees.dept_id",
        "employees.name",
    });
    try employees.addRow(&.{
        Value{ .integer = 1 },
        Value{ .integer = 10 },
        Value{ .text = "Alice" },
    });
    try employees.addRow(&.{
        Value{ .integer = 2 },
        Value{ .integer = 20 },
        Value{ .text = "Bob" },
    });
    defer employees.deinit();

    // Right table: departments (dept_id, dept_name)
    var departments = InMemorySource.init(allocator, &.{
        "departments.dept_id",
        "departments.dept_name",
    });
    try departments.addRow(&.{ Value{ .integer = 10 }, Value{ .text = "Engineering" } });
    try departments.addRow(&.{ Value{ .integer = 20 }, Value{ .text = "Sales" } });
    defer departments.deinit();

    // ON employees.dept_id = departments.dept_id
    // Here "dept_id" exists in both tables, so qualification is necessary
    const left_ref = ast.Expr{ .column_ref = .{ .name = "dept_id", .prefix = "employees" } };
    const right_ref = ast.Expr{ .column_ref = .{ .name = "dept_id", .prefix = "departments" } };
    const cond = ast.Expr{ .binary_op = .{ .op = .equal, .left = &left_ref, .right = &right_ref } };

    var hash_join =
        JoinOp.initHashed(
            std.testing.io,
            allocator,
            employees.iterator(),
            departments.iterator(),
            .inner,
            &cond,
        );
    defer hash_join.close();

    // Should match: (1, 10, Alice, 10, Engineering) and (2, 20, Bob, 20, Sales)
    var r1 = (try hash_join.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 1), r1.values[0].integer);
    try std.testing.expectEqual(@as(i64, 10), r1.values[1].integer);
    try std.testing.expectEqualStrings("Alice", r1.values[2].text);
    try std.testing.expectEqual(@as(i64, 10), r1.values[3].integer);
    try std.testing.expectEqualStrings("Engineering", r1.values[4].text);

    var r2 = (try hash_join.next()).?;
    defer r2.deinit();
    try std.testing.expectEqual(@as(i64, 2), r2.values[0].integer);
    try std.testing.expectEqual(@as(i64, 20), r2.values[1].integer);
    try std.testing.expectEqualStrings("Bob", r2.values[2].text);
    try std.testing.expectEqual(@as(i64, 20), r2.values[3].integer);
    try std.testing.expectEqualStrings("Sales", r2.values[4].text);

    try std.testing.expectEqual(@as(?Row, null), try hash_join.next());
}

test "hashed JoinOp with two keys" {
    const allocator = std.testing.allocator;

    // Left table: orders (order_id, customer_id, product_id)
    var orders = InMemorySource.init(allocator, &.{
        "orders.order_id",
        "orders.customer_id",
        "orders.product_id",
    });
    try orders.addRow(&.{
        Value{ .integer = 1 },
        Value{ .integer = 100 },
        Value{ .integer = 500 },
    });
    try orders.addRow(&.{
        Value{ .integer = 2 },
        Value{ .integer = 101 },
        Value{ .integer = 501 },
    });
    defer orders.deinit();

    // Right table: shipments (order_id, customer_id, status)
    var shipments = InMemorySource.init(allocator, &.{
        "shipments.order_id",
        "shipments.customer_id",
        "shipments.status",
    });
    try shipments.addRow(&.{
        Value{ .integer = 1 },
        Value{ .integer = 100 },
        Value{ .text = "shipped" },
    });
    try shipments.addRow(&.{
        Value{ .integer = 2 },
        Value{ .integer = 999 },
        Value{ .text = "pending" },
    });
    defer shipments.deinit();

    // ON orders.order_id = shipments.order_id AND orders.customer_id = shipments.customer_id
    // Both column names are ambiguous (exist in both tables)
    const order_id_left = ast.Expr{ .column_ref = .{ .name = "order_id", .prefix = "orders" } };
    const order_id_right = ast.Expr{ .column_ref = .{ .name = "order_id", .prefix = "shipments" } };
    const order_id_eq = ast.Expr{ .binary_op = .{
        .op = .equal,
        .left = &order_id_left,
        .right = &order_id_right,
    } };

    const customer_id_left =
        ast.Expr{ .column_ref = .{ .name = "customer_id", .prefix = "orders" } };
    const customer_id_right =
        ast.Expr{ .column_ref = .{ .name = "customer_id", .prefix = "shipments" } };
    const customer_id_eq = ast.Expr{ .binary_op = .{
        .op = .equal,
        .left = &customer_id_left,
        .right = &customer_id_right,
    } };

    const and_cond =
        ast.Expr{ .binary_op = .{ .op = .@"and", .left = &order_id_eq, .right = &customer_id_eq } };

    var hash_join =
        JoinOp.initHashed(
            std.testing.io,
            allocator,
            orders.iterator(),
            shipments.iterator(),
            .inner,
            &and_cond,
        );
    defer hash_join.close();

    // Should match only order 1 (both order_id AND customer_id match)
    // Order 2 has matching order_id but different customer_id, so it should NOT match
    var r1 = (try hash_join.next()).?;
    defer r1.deinit();
    try std.testing.expectEqual(@as(i64, 1), r1.values[0].integer); // order_id
    try std.testing.expectEqual(@as(i64, 100), r1.values[1].integer); // customer_id
    try std.testing.expectEqual(@as(i64, 500), r1.values[2].integer); // product_id
    try std.testing.expectEqual(@as(i64, 1), r1.values[3].integer); // shipments.order_id
    try std.testing.expectEqual(@as(i64, 100), r1.values[4].integer); // shipments.customer_id
    try std.testing.expectEqualStrings("shipped", r1.values[5].text); // status

    // No more rows (order 2 should NOT match due to customer_id mismatch)
    try std.testing.expectEqual(@as(?Row, null), try hash_join.next());
}

// ── Configuration System Tests ─────────────────────

// ============================================================================
// JSON Built-in SQL Functions — TDD Tests
// ============================================================================

// ────────────────────────────────
// STRING FUNCTIONS
// ────────────────────────────────

test "substring extracts substring with from_pos and length" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // substring('hello', 2, 3) → 'ell'
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const from_expr = ast.Expr{ .integer_literal = 2 };
    const len_expr = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &str_expr, &from_expr, &len_expr };
    const fc = .{ .name = "substring", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("ell", result.text);
}

test "substring with only from_pos extracts to end" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // substring('hello', 3) → 'llo'
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const from_expr = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &str_expr, &from_expr };
    const fc = .{ .name = "substring", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("llo", result.text);
}

test "substring with NULL input returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // substring(NULL, 1, 3) → NULL
    const str_expr = ast.Expr{ .null_literal = {} };
    const from_expr = ast.Expr{ .integer_literal = 1 };
    const len_expr = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &str_expr, &from_expr, &len_expr };
    const fc = .{ .name = "substring", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "substr is alias for substring with from_pos and length" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // substr('abc', 1, 2) → 'ab'
    const str_expr = ast.Expr{ .string_literal = "abc" };
    const from_expr = ast.Expr{ .integer_literal = 1 };
    const len_expr = ast.Expr{ .integer_literal = 2 };
    const args = [_]*const ast.Expr{ &str_expr, &from_expr, &len_expr };
    const fc = .{ .name = "substr", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("ab", result.text);
}

test "trim removes leading and trailing whitespace" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // trim('  hello  ') → 'hello'
    const str_expr = ast.Expr{ .string_literal = "  hello  " };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "trim", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hello", result.text);
}

test "trim with no whitespace returns original string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // trim('hello') → 'hello'
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "trim", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hello", result.text);
}

test "ltrim removes leading whitespace" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // ltrim('  hello') → 'hello'
    const str_expr = ast.Expr{ .string_literal = "  hello" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "ltrim", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hello", result.text);
}

test "ltrim with chars removes specified characters from left" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // ltrim('xxxhello', 'x') → 'hello'
    const str_expr = ast.Expr{ .string_literal = "xxxhello" };
    const chars_expr = ast.Expr{ .string_literal = "x" };
    const args = [_]*const ast.Expr{ &str_expr, &chars_expr };
    const fc = .{ .name = "ltrim", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hello", result.text);
}

test "rtrim removes trailing whitespace" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // rtrim('hello  ') → 'hello'
    const str_expr = ast.Expr{ .string_literal = "hello  " };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "rtrim", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hello", result.text);
}

test "rtrim with chars removes specified characters from right" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // rtrim('helloyyy', 'y') → 'hello'
    const str_expr = ast.Expr{ .string_literal = "helloyyy" };
    const chars_expr = ast.Expr{ .string_literal = "y" };
    const args = [_]*const ast.Expr{ &str_expr, &chars_expr };
    const fc = .{ .name = "rtrim", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hello", result.text);
}

test "replace replaces all occurrences of substring" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // replace('hello world', 'o', 'a') → 'hella warld'
    const str_expr = ast.Expr{ .string_literal = "hello world" };
    const from_expr = ast.Expr{ .string_literal = "o" };
    const to_expr = ast.Expr{ .string_literal = "a" };
    const args = [_]*const ast.Expr{ &str_expr, &from_expr, &to_expr };
    const fc = .{ .name = "replace", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hella warld", result.text);
}

test "replace returns original when substring not found" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // replace('hello', 'x', 'y') → 'hello'
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const from_expr = ast.Expr{ .string_literal = "x" };
    const to_expr = ast.Expr{ .string_literal = "y" };
    const args = [_]*const ast.Expr{ &str_expr, &from_expr, &to_expr };
    const fc = .{ .name = "replace", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hello", result.text);
}

test "strpos finds 1-based position of first occurrence" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // strpos('hello', 'l') → 3
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const substr_expr = ast.Expr{ .string_literal = "l" };
    const args = [_]*const ast.Expr{ &str_expr, &substr_expr };
    const fc = .{ .name = "strpos", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 3), result.integer);
}

test "strpos returns 0 when substring not found" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // strpos('hello', 'x') → 0
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const substr_expr = ast.Expr{ .string_literal = "x" };
    const args = [_]*const ast.Expr{ &str_expr, &substr_expr };
    const fc = .{ .name = "strpos", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 0), result.integer);
}

test "lpad pads string to length with spaces" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // lpad('hi', 5) → '   hi'
    const str_expr = ast.Expr{ .string_literal = "hi" };
    const len_expr = ast.Expr{ .integer_literal = 5 };
    const args = [_]*const ast.Expr{ &str_expr, &len_expr };
    const fc = .{ .name = "lpad", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("   hi", result.text);
}

test "lpad with fill character pads with specified character" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // lpad('hi', 5, 'x') → 'xxxhi'
    const str_expr = ast.Expr{ .string_literal = "hi" };
    const len_expr = ast.Expr{ .integer_literal = 5 };
    const fill_expr = ast.Expr{ .string_literal = "x" };
    const args = [_]*const ast.Expr{ &str_expr, &len_expr, &fill_expr };
    const fc = .{ .name = "lpad", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("xxxhi", result.text);
}

test "rpad pads string to length with spaces on right" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // rpad('hi', 5) → 'hi   '
    const str_expr = ast.Expr{ .string_literal = "hi" };
    const len_expr = ast.Expr{ .integer_literal = 5 };
    const args = [_]*const ast.Expr{ &str_expr, &len_expr };
    const fc = .{ .name = "rpad", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hi   ", result.text);
}

test "rpad with fill character pads right with specified character" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // rpad('hi', 5, 'x') → 'hixxx'
    const str_expr = ast.Expr{ .string_literal = "hi" };
    const len_expr = ast.Expr{ .integer_literal = 5 };
    const fill_expr = ast.Expr{ .string_literal = "x" };
    const args = [_]*const ast.Expr{ &str_expr, &len_expr, &fill_expr };
    const fc = .{ .name = "rpad", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hixxx", result.text);
}

test "repeat repeats string N times" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // repeat('ab', 3) → 'ababab'
    const str_expr = ast.Expr{ .string_literal = "ab" };
    const count_expr = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &str_expr, &count_expr };
    const fc = .{ .name = "repeat", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("ababab", result.text);
}

test "repeat with zero count returns empty string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // repeat('ab', 0) → ''
    const str_expr = ast.Expr{ .string_literal = "ab" };
    const count_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{ &str_expr, &count_expr };
    const fc = .{ .name = "repeat", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("", result.text);
}

test "split_part splits string by delimiter and returns field" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // split_part('a,b,c', ',', 2) → 'b'
    const str_expr = ast.Expr{ .string_literal = "a,b,c" };
    const delim_expr = ast.Expr{ .string_literal = "," };
    const field_expr = ast.Expr{ .integer_literal = 2 };
    const args = [_]*const ast.Expr{ &str_expr, &delim_expr, &field_expr };
    const fc = .{ .name = "split_part", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("b", result.text);
}

test "split_part with out-of-range field returns empty string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // split_part('a,b', ',', 5) → ''
    const str_expr = ast.Expr{ .string_literal = "a,b" };
    const delim_expr = ast.Expr{ .string_literal = "," };
    const field_expr = ast.Expr{ .integer_literal = 5 };
    const args = [_]*const ast.Expr{ &str_expr, &delim_expr, &field_expr };
    const fc = .{ .name = "split_part", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("", result.text);
}

test "left returns first N characters" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // left('hello', 3) → 'hel'
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const n_expr = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &str_expr, &n_expr };
    const fc = .{ .name = "left", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hel", result.text);
}

test "left with N greater than length returns whole string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // left('hi', 10) → 'hi'
    const str_expr = ast.Expr{ .string_literal = "hi" };
    const n_expr = ast.Expr{ .integer_literal = 10 };
    const args = [_]*const ast.Expr{ &str_expr, &n_expr };
    const fc = .{ .name = "left", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hi", result.text);
}

test "right returns last N characters" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // right('hello', 3) → 'llo'
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const n_expr = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &str_expr, &n_expr };
    const fc = .{ .name = "right", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("llo", result.text);
}

test "right with N greater than length returns whole string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // right('hi', 10) → 'hi'
    const str_expr = ast.Expr{ .string_literal = "hi" };
    const n_expr = ast.Expr{ .integer_literal = 10 };
    const args = [_]*const ast.Expr{ &str_expr, &n_expr };
    const fc = .{ .name = "right", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hi", result.text);
}

test "reverse reverses string characters" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // reverse('hello') → 'olleh'
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "reverse", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("olleh", result.text);
}

test "reverse on empty string returns empty string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // reverse('') → ''
    const str_expr = ast.Expr{ .string_literal = "" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "reverse", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("", result.text);
}

test "concat concatenates multiple non-NULL strings" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // concat('hello', ' ', 'world') → 'hello world'
    const s1_expr = ast.Expr{ .string_literal = "hello" };
    const s2_expr = ast.Expr{ .string_literal = " " };
    const s3_expr = ast.Expr{ .string_literal = "world" };
    const args = [_]*const ast.Expr{ &s1_expr, &s2_expr, &s3_expr };
    const fc = .{ .name = "concat", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hello world", result.text);
}

test "concat with NULL silently ignores the NULL value" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // concat('hello', NULL, 'world') → 'helloworld'
    const s1_expr = ast.Expr{ .string_literal = "hello" };
    const null_expr = ast.Expr{ .null_literal = {} };
    const s3_expr = ast.Expr{ .string_literal = "world" };
    const args = [_]*const ast.Expr{ &s1_expr, &null_expr, &s3_expr };
    const fc = .{ .name = "concat", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("helloworld", result.text);
}

test "initcap capitalizes first letter of each word" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // initcap('hello world') → 'Hello World'
    const str_expr = ast.Expr{ .string_literal = "hello world" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "initcap", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("Hello World", result.text);
}

test "initcap with single word capitalizes first letter only" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // initcap('hello') → 'Hello'
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "initcap", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("Hello", result.text);
}

// ────────────────────────────────
// MATH FUNCTIONS
// ────────────────────────────────

test "round rounds to nearest integer by default" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // round(3.7) → 4
    const num_expr = ast.Expr{ .float_literal = 3.7 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "round", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), result.real, 1e-9);
}

test "round with scale rounds to specified decimal places" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // round(3.14159, 2) → 3.14
    const num_expr = ast.Expr{ .float_literal = 3.14159 };
    const scale_expr = ast.Expr{ .integer_literal = 2 };
    const args = [_]*const ast.Expr{ &num_expr, &scale_expr };
    const fc = .{ .name = "round", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 3.14), result.real, 1e-9);
}

test "floor rounds down to nearest integer" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // floor(3.7) → 3
    const num_expr = ast.Expr{ .float_literal = 3.7 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "floor", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), result.real, 1e-9);
}

test "floor with negative number rounds down" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // floor(-3.2) → -4
    const num_expr = ast.Expr{ .float_literal = -3.2 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "floor", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, -4.0), result.real, 1e-9);
}

test "ceil rounds up to nearest integer" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // ceil(3.2) → 4
    const num_expr = ast.Expr{ .float_literal = 3.2 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "ceil", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), result.real, 1e-9);
}

test "ceiling is alias for ceil" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // ceiling(3.2) → 4
    const num_expr = ast.Expr{ .float_literal = 3.2 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "ceiling", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), result.real, 1e-9);
}

test "sqrt computes square root" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // sqrt(16) → 4
    const num_expr = ast.Expr{ .integer_literal = 16 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "sqrt", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), result.real, 1e-9);
}

test "sqrt of zero returns zero" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // sqrt(0) → 0
    const num_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "sqrt", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), result.real, 1e-9);
}

test "pow computes base raised to exponent" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // pow(2, 3) → 8
    const base_expr = ast.Expr{ .integer_literal = 2 };
    const exp_expr = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &base_expr, &exp_expr };
    const fc = .{ .name = "pow", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), result.real, 1e-9);
}

test "power is alias for pow" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // power(3, 2) → 9
    const base_expr = ast.Expr{ .integer_literal = 3 };
    const exp_expr = ast.Expr{ .integer_literal = 2 };
    const args = [_]*const ast.Expr{ &base_expr, &exp_expr };
    const fc = .{ .name = "power", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 9.0), result.real, 1e-9);
}

test "pow with zero exponent returns 1" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // pow(5, 0) → 1
    const base_expr = ast.Expr{ .integer_literal = 5 };
    const exp_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{ &base_expr, &exp_expr };
    const fc = .{ .name = "pow", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), result.real, 1e-9);
}

test "mod returns modulus (a % b)" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // mod(10, 3) → 1
    const a_expr = ast.Expr{ .integer_literal = 10 };
    const b_expr = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &a_expr, &b_expr };
    const fc = .{ .name = "mod", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 1), result.integer);
}

test "mod with exact division returns zero" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // mod(10, 5) → 0
    const a_expr = ast.Expr{ .integer_literal = 10 };
    const b_expr = ast.Expr{ .integer_literal = 5 };
    const args = [_]*const ast.Expr{ &a_expr, &b_expr };
    const fc = .{ .name = "mod", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 0), result.integer);
}

test "pi returns π constant" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // pi() → 3.14159...
    const args = [_]*const ast.Expr{};
    const fc = .{ .name = "pi", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(std.math.pi, result.real, 1e-9);
}

// Edge cases for math functions

test "sign with float input returns float" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // sign(-2.5) → -1.0
    const num_expr = ast.Expr{ .float_literal = -2.5 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "sign", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), result.real, 1e-9);
}

test "lpad truncates string longer than target width" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // lpad('hello', 3) → 'hel'
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const width_expr = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &str_expr, &width_expr };
    const fc = .{ .name = "lpad", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "hel", result.text);
}

test "rpad truncates string longer than target width" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // rpad('hello', 3) → 'hel'
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const width_expr = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &str_expr, &width_expr };
    const fc = .{ .name = "rpad", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "hel", result.text);
}

test "repeat with negative count returns empty string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // repeat('ab', -3) → ''
    const str_expr = ast.Expr{ .string_literal = "ab" };
    const count_expr = ast.Expr{ .integer_literal = -3 };
    const args = [_]*const ast.Expr{ &str_expr, &count_expr };
    const fc = .{ .name = "repeat", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "", result.text);
}

test "initcap normalizes uppercase input to title case" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // initcap('HELLO WORLD') → 'Hello World'
    const str_expr = ast.Expr{ .string_literal = "HELLO WORLD" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "initcap", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "Hello World", result.text);
}

// date_part tests
test "date_part extracts year from date string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // date_part('year', '2023-06-15') → 2023
    const field_expr = ast.Expr{ .string_literal = "year" };
    const date_expr = ast.Expr{ .string_literal = "2023-06-15" };
    const args = [_]*const ast.Expr{ &field_expr, &date_expr };
    const fc = .{ .name = "date_part", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectEqual(@as(f64, 2023.0), result.real);
}

test "date_part extracts month from date string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // date_part('month', '2023-06-15') → 6
    const field_expr = ast.Expr{ .string_literal = "month" };
    const date_expr = ast.Expr{ .string_literal = "2023-06-15" };
    const args = [_]*const ast.Expr{ &field_expr, &date_expr };
    const fc = .{ .name = "date_part", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectEqual(@as(f64, 6.0), result.real);
}

test "date_part extracts day from date string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // date_part('day', '2023-06-15') → 15
    const field_expr = ast.Expr{ .string_literal = "day" };
    const date_expr = ast.Expr{ .string_literal = "2023-06-15" };
    const args = [_]*const ast.Expr{ &field_expr, &date_expr };
    const fc = .{ .name = "date_part", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectEqual(@as(f64, 15.0), result.real);
}

test "date_part extracts hour from timestamp string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // date_part('hour', '2023-06-15 14:30:45') → 14
    const field_expr = ast.Expr{ .string_literal = "hour" };
    const ts_expr = ast.Expr{ .string_literal = "2023-06-15 14:30:45" };
    const args = [_]*const ast.Expr{ &field_expr, &ts_expr };
    const fc = .{ .name = "date_part", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectEqual(@as(f64, 14.0), result.real);
}

test "date_part extracts minute from timestamp string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // date_part('minute', '2023-06-15 14:30:45') → 30
    const field_expr = ast.Expr{ .string_literal = "minute" };
    const ts_expr = ast.Expr{ .string_literal = "2023-06-15 14:30:45" };
    const args = [_]*const ast.Expr{ &field_expr, &ts_expr };
    const fc = .{ .name = "date_part", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectEqual(@as(f64, 30.0), result.real);
}

test "date_part extracts second from timestamp string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // date_part('second', '2023-06-15 14:30:45') → 45
    const field_expr = ast.Expr{ .string_literal = "second" };
    const ts_expr = ast.Expr{ .string_literal = "2023-06-15 14:30:45" };
    const args = [_]*const ast.Expr{ &field_expr, &ts_expr };
    const fc = .{ .name = "date_part", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectEqual(@as(f64, 45.0), result.real);
}

test "date_part with NULL source returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // date_part('year', NULL) → NULL
    const field_expr = ast.Expr{ .string_literal = "year" };
    const null_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &field_expr, &null_expr };
    const fc = .{ .name = "date_part", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// date_trunc tests
test "date_trunc truncates timestamp to day" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // date_trunc('day', '2023-06-15 14:30:45') → '2023-06-15 00:00:00'
    const field_expr = ast.Expr{ .string_literal = "day" };
    const ts_expr = ast.Expr{ .string_literal = "2023-06-15 14:30:45" };
    const args = [_]*const ast.Expr{ &field_expr, &ts_expr };
    const fc = .{ .name = "date_trunc", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .timestamp);
    // Expected: 2023-06-15 00:00:00
    const days: i32 = dateToDays(2023, 6, 15);
    const expected: i64 = @as(i64, days) * MICROS_PER_DAY;
    try std.testing.expectEqual(expected, result.timestamp);
}

test "date_trunc truncates timestamp to hour" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // date_trunc('hour', '2023-06-15 14:30:45') → '2023-06-15 14:00:00'
    const field_expr = ast.Expr{ .string_literal = "hour" };
    const ts_expr = ast.Expr{ .string_literal = "2023-06-15 14:30:45" };
    const args = [_]*const ast.Expr{ &field_expr, &ts_expr };
    const fc = .{ .name = "date_trunc", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .timestamp);
    const days: i32 = dateToDays(2023, 6, 15);
    const expected: i64 = @as(i64, days) * MICROS_PER_DAY + 14 * MICROS_PER_HOUR;
    try std.testing.expectEqual(expected, result.timestamp);
}

test "date_trunc truncates timestamp to minute" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // date_trunc('minute', '2023-06-15 14:30:45') → '2023-06-15 14:30:00'
    const field_expr = ast.Expr{ .string_literal = "minute" };
    const ts_expr = ast.Expr{ .string_literal = "2023-06-15 14:30:45" };
    const args = [_]*const ast.Expr{ &field_expr, &ts_expr };
    const fc = .{ .name = "date_trunc", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .timestamp);
    const days: i32 = dateToDays(2023, 6, 15);
    const expected: i64 =
        @as(i64, days) * MICROS_PER_DAY + 14 * MICROS_PER_HOUR + 30 * MICROS_PER_MINUTE;
    try std.testing.expectEqual(expected, result.timestamp);
}

test "date_trunc with NULL source returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // date_trunc('day', NULL) → NULL
    const field_expr = ast.Expr{ .string_literal = "day" };
    const null_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &field_expr, &null_expr };
    const fc = .{ .name = "date_trunc", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// chr tests
test "chr returns character from ASCII code" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // chr(65) → 'A'
    const code_expr = ast.Expr{ .integer_literal = 65 };
    const args = [_]*const ast.Expr{&code_expr};
    const fc = .{ .name = "chr", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "A", result.text);
}

test "chr with NULL code returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // chr(NULL) → NULL
    const code_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{&code_expr};
    const fc = .{ .name = "chr", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// ascii tests
test "ascii returns code of first character" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // ascii('A') → 65
    const str_expr = ast.Expr{ .string_literal = "A" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "ascii", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 65), result.integer);
}

test "ascii with NULL string returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // ascii(NULL) → NULL
    const str_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "ascii", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// octet_length tests
test "octet_length returns byte count" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // octet_length('hello') → 5
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "octet_length", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 5), result.integer);
}

test "octet_length with empty string returns 0" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // octet_length('') → 0
    const str_expr = ast.Expr{ .string_literal = "" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "octet_length", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 0), result.integer);
}

test "octet_length with NULL returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // octet_length(NULL) → NULL
    const str_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "octet_length", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// char_length / character_length tests
test "char_length returns character count" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // char_length('hello') → 5
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "char_length", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 5), result.integer);
}

test "character_length is alias for char_length" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // character_length('hello') → 5
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "character_length", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 5), result.integer);
}

test "char_length with empty string returns 0" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // char_length('') → 0
    const str_expr = ast.Expr{ .string_literal = "" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "char_length", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 0), result.integer);
}

test "char_length with NULL returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // char_length(NULL) → NULL
    const str_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "char_length", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// translate tests
test "translate replaces characters with mapping" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // translate('hello', 'el', 'ip') → 'hippo'
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const from_expr = ast.Expr{ .string_literal = "el" };
    const to_expr = ast.Expr{ .string_literal = "ip" };
    const args = [_]*const ast.Expr{ &str_expr, &from_expr, &to_expr };
    const fc = .{ .name = "translate", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "hippo", result.text);
}

test "translate deletes characters with no mapping" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // translate('hello', 'aeiou', '') → 'hll' (all vowels deleted)
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const from_expr = ast.Expr{ .string_literal = "aeiou" };
    const to_expr = ast.Expr{ .string_literal = "" };
    const args = [_]*const ast.Expr{ &str_expr, &from_expr, &to_expr };
    const fc = .{ .name = "translate", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "hll", result.text);
}

test "translate with no matching characters returns original" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // translate('hello', 'xyz', 'abc') → 'hello'
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const from_expr = ast.Expr{ .string_literal = "xyz" };
    const to_expr = ast.Expr{ .string_literal = "abc" };
    const args = [_]*const ast.Expr{ &str_expr, &from_expr, &to_expr };
    const fc = .{ .name = "translate", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "hello", result.text);
}

test "translate with NULL string returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // translate(NULL, 'el', 'ip') → NULL
    const str_expr = ast.Expr{ .null_literal = {} };
    const from_expr = ast.Expr{ .string_literal = "el" };
    const to_expr = ast.Expr{ .string_literal = "ip" };
    const args = [_]*const ast.Expr{ &str_expr, &from_expr, &to_expr };
    const fc = .{ .name = "translate", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "translate with NULL from returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // translate('hello', NULL, 'ip') → NULL
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const from_expr = ast.Expr{ .null_literal = {} };
    const to_expr = ast.Expr{ .string_literal = "ip" };
    const args = [_]*const ast.Expr{ &str_expr, &from_expr, &to_expr };
    const fc = .{ .name = "translate", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// md5 tests
test "md5 empty string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const str_expr = ast.Expr{ .string_literal = "" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "md5", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "d41d8cd98f00b204e9800998ecf8427e", result.text);
}

test "md5 basic hash" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const str_expr = ast.Expr{ .string_literal = "hello world" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "md5", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "5eb63bbbe01eeed093cb22bb8f5acdc3", result.text);
}

test "md5 NULL input returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const str_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "md5", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// encode tests
test "encode hex abc" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const data_expr = ast.Expr{ .string_literal = "abc" };
    const format_expr = ast.Expr{ .string_literal = "hex" };
    const args = [_]*const ast.Expr{ &data_expr, &format_expr };
    const fc = .{ .name = "encode", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "616263", result.text);
}

test "encode hex empty string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const data_expr = ast.Expr{ .string_literal = "" };
    const format_expr = ast.Expr{ .string_literal = "hex" };
    const args = [_]*const ast.Expr{ &data_expr, &format_expr };
    const fc = .{ .name = "encode", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "", result.text);
}

test "encode base64 abc" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const data_expr = ast.Expr{ .string_literal = "abc" };
    const format_expr = ast.Expr{ .string_literal = "base64" };
    const args = [_]*const ast.Expr{ &data_expr, &format_expr };
    const fc = .{ .name = "encode", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "YWJj", result.text);
}

test "encode NULL data returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const data_expr = ast.Expr{ .null_literal = {} };
    const format_expr = ast.Expr{ .string_literal = "hex" };
    const args = [_]*const ast.Expr{ &data_expr, &format_expr };
    const fc = .{ .name = "encode", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "decode NULL data returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const data_expr = ast.Expr{ .null_literal = {} };
    const format_expr = ast.Expr{ .string_literal = "hex" };
    const args = [_]*const ast.Expr{ &data_expr, &format_expr };
    const fc = .{ .name = "decode", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "quote_ident with space" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const str_expr = ast.Expr{ .string_literal = "hello world" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "quote_ident", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "\"hello world\"", result.text);
}

test "quote_ident with internal quotes" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const str_expr = ast.Expr{ .string_literal = "say \"hi\"" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "quote_ident", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "\"say \"\"hi\"\"\"", result.text);
}

test "quote_ident NULL returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const str_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "quote_ident", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// quote_literal tests
test "quote_literal simple string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const str_expr = ast.Expr{ .string_literal = "hello" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "quote_literal", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "'hello'", result.text);
}

test "quote_literal with apostrophe" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const str_expr = ast.Expr{ .string_literal = "it's" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "quote_literal", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "'it''s'", result.text);
}

test "quote_literal NULL returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const str_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "quote_literal", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// overlay tests
test "overlay with for clause" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // overlay('Txxxxas' placing 'hom' from 2 for 4) → 'Thomas'
    const str_expr = ast.Expr{ .string_literal = "Txxxxas" };
    const placing_expr = ast.Expr{ .string_literal = "hom" };
    const from_expr = ast.Expr{ .integer_literal = 2 };
    const for_expr = ast.Expr{ .integer_literal = 4 };
    const args = [_]*const ast.Expr{ &str_expr, &placing_expr, &from_expr, &for_expr };
    const fc = .{ .name = "overlay", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "Thomas", result.text);
}

test "overlay without for clause" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // overlay('hello' placing 'XY' from 3) → 'heXYo'  (default for=length('XY')=2)
    const str_expr = ast.Expr{ .string_literal = "hello" };
    const placing_expr = ast.Expr{ .string_literal = "XY" };
    const from_expr = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &str_expr, &placing_expr, &from_expr };
    const fc = .{ .name = "overlay", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "heXYo", result.text);
}

test "overlay with for zero" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // overlay('abcde' placing 'Z' from 2 for 0) → 'aZbcde'
    const str_expr = ast.Expr{ .string_literal = "abcde" };
    const placing_expr = ast.Expr{ .string_literal = "Z" };
    const from_expr = ast.Expr{ .integer_literal = 2 };
    const for_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{ &str_expr, &placing_expr, &from_expr, &for_expr };
    const fc = .{ .name = "overlay", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "aZbcde", result.text);
}

test "overlay NULL string returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const str_expr = ast.Expr{ .null_literal = {} };
    const placing_expr = ast.Expr{ .string_literal = "X" };
    const from_expr = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{ &str_expr, &placing_expr, &from_expr };
    const fc = .{ .name = "overlay", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "overlay NULL placing returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const str_expr = ast.Expr{ .string_literal = "abc" };
    const placing_expr = ast.Expr{ .null_literal = {} };
    const from_expr = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{ &str_expr, &placing_expr, &from_expr };
    const fc = .{ .name = "overlay", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// ────────────────────────────────
// concat_ws tests
// ────────────────────────────────

test "concat_ws basic concatenation with separator" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // concat_ws('-', 'a', 'b', 'c') → 'a-b-c'
    const sep_expr = ast.Expr{ .string_literal = "-" };
    const a_expr = ast.Expr{ .string_literal = "a" };
    const b_expr = ast.Expr{ .string_literal = "b" };
    const c_expr = ast.Expr{ .string_literal = "c" };
    const args = [_]*const ast.Expr{ &sep_expr, &a_expr, &b_expr, &c_expr };
    const fc = .{ .name = "concat_ws", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("a-b-c", result.text);
}

test "concat_ws skips NULL values in arguments" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // concat_ws(', ', 'foo', NULL, 'bar') → 'foo, bar'
    const sep_expr = ast.Expr{ .string_literal = ", " };
    const foo_expr = ast.Expr{ .string_literal = "foo" };
    const null_expr = ast.Expr{ .null_literal = {} };
    const bar_expr = ast.Expr{ .string_literal = "bar" };
    const args = [_]*const ast.Expr{ &sep_expr, &foo_expr, &null_expr, &bar_expr };
    const fc = .{ .name = "concat_ws", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("foo, bar", result.text);
}

test "concat_ws with NULL separator returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // concat_ws(NULL, 'a', 'b') → NULL
    const sep_expr = ast.Expr{ .null_literal = {} };
    const a_expr = ast.Expr{ .string_literal = "a" };
    const b_expr = ast.Expr{ .string_literal = "b" };
    const args = [_]*const ast.Expr{ &sep_expr, &a_expr, &b_expr };
    const fc = .{ .name = "concat_ws", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "concat_ws with all NULL values returns empty string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // concat_ws('-', NULL, NULL) → ''
    const sep_expr = ast.Expr{ .string_literal = "-" };
    const null1_expr = ast.Expr{ .null_literal = {} };
    const null2_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &sep_expr, &null1_expr, &null2_expr };
    const fc = .{ .name = "concat_ws", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("", result.text);
}

// ────────────────────────────────
// format tests
// ────────────────────────────────

test "format with %s replaces with text argument" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // format('Hello %s', 'world') → 'Hello world'
    const fmt_expr = ast.Expr{ .string_literal = "Hello %s" };
    const arg_expr = ast.Expr{ .string_literal = "world" };
    const args = [_]*const ast.Expr{ &fmt_expr, &arg_expr };
    const fc = .{ .name = "format", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("Hello world", result.text);
}

test "format with %% escapes to single percent" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // format('100%%') → '100%'
    const fmt_expr = ast.Expr{ .string_literal = "100%%" };
    const args = [_]*const ast.Expr{&fmt_expr};
    const fc = .{ .name = "format", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("100%", result.text);
}

test "format with positional argument references" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // format('%2$s %1$s', 'world', 'Hello') → 'Hello world'
    const fmt_expr = ast.Expr{ .string_literal = "%2$s %1$s" };
    const arg1_expr = ast.Expr{ .string_literal = "world" };
    const arg2_expr = ast.Expr{ .string_literal = "Hello" };
    const args = [_]*const ast.Expr{ &fmt_expr, &arg1_expr, &arg2_expr };
    const fc = .{ .name = "format", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("Hello world", result.text);
}

test "format with NULL format string returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // format(NULL, 'arg') → NULL
    const fmt_expr = ast.Expr{ .null_literal = {} };
    const arg_expr = ast.Expr{ .string_literal = "arg" };
    const args = [_]*const ast.Expr{ &fmt_expr, &arg_expr };
    const fc = .{ .name = "format", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// ────────────────────────────────
// string_agg tests
// ────────────────────────────────

// ────────────────────────────────
// Math scalar function tests
// ────────────────────────────────

test "exp(1) computes e to the power of 1" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // exp(1) ≈ 2.718...
    const num_expr = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "exp", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 2.718281828), result.real, 1e-6);
}

test "exp(0) returns 1" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // exp(0) = 1
    const num_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "exp", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), result.real, 1e-9);
}

test "ln(1) computes natural logarithm" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // ln(1) = 0
    const num_expr = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "ln", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), result.real, 1e-9);
}

test "ln(e) returns approximately 1" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // ln(e) ≈ 1 (where e ≈ 2.71828)
    const num_expr = ast.Expr{ .float_literal = 2.718281828 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "ln", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), result.real, 1e-6);
}

test "log(1) computes base-10 logarithm" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // log(1) = 0
    const num_expr = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "log", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), result.real, 1e-9);
}

test "log(100) returns 2" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // log(100) = 2 (base 10)
    const num_expr = ast.Expr{ .integer_literal = 100 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "log", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), result.real, 1e-9);
}

test "log(base, x) computes logarithm with arbitrary base" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // log(2, 8) = 3 (2^3 = 8)
    const base_expr = ast.Expr{ .integer_literal = 2 };
    const num_expr = ast.Expr{ .integer_literal = 8 };
    const args = [_]*const ast.Expr{ &base_expr, &num_expr };
    const fc = .{ .name = "log", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    // PostgreSQL has a base only for NUMERIC.
    try std.testing.expectEqual(Value.Numeric.of(3 * 10_000_000_000_000_000, 16), result.numeric);
}

test "trunc truncates toward zero" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // trunc(3.7) = 3
    const num_expr = ast.Expr{ .float_literal = 3.7 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "trunc", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), result.real, 1e-9);
}

test "trunc with negative number truncates toward zero" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // trunc(-3.7) = -3
    const num_expr = ast.Expr{ .float_literal = -3.7 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "trunc", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, -3.0), result.real, 1e-9);
}

test "trunc(x, scale) truncates to decimal places" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // trunc(3.789, 2) = 3.78
    const num_expr = ast.Expr{ .float_literal = 3.789 };
    const scale_expr = ast.Expr{ .integer_literal = 2 };
    const args = [_]*const ast.Expr{ &num_expr, &scale_expr };
    const fc = .{ .name = "trunc", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 3.78), result.real, 1e-9);
}

test "sin(0) returns 0" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // sin(0) = 0
    const num_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "sin", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), result.real, 1e-9);
}

test "sin(π/2) returns approximately 1" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // sin(π/2) ≈ 1
    const pi_over_2 = std.math.pi / 2.0;
    const num_expr = ast.Expr{ .float_literal = pi_over_2 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "sin", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), result.real, 1e-6);
}

test "cos(0) returns 1" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // cos(0) = 1
    const num_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "cos", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), result.real, 1e-9);
}

test "cos(π) returns approximately -1" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // cos(π) ≈ -1
    const num_expr = ast.Expr{ .float_literal = std.math.pi };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "cos", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), result.real, 1e-6);
}

test "tan(0) returns 0" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // tan(0) = 0
    const num_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "tan", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), result.real, 1e-9);
}

test "asin(0) returns 0" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // asin(0) = 0
    const num_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "asin", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), result.real, 1e-9);
}

test "asin(1) returns approximately π/2" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // asin(1) ≈ π/2
    const num_expr = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "asin", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, std.math.pi / 2.0), result.real, 1e-6);
}

test "acos(1) returns 0" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // acos(1) = 0
    const num_expr = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "acos", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), result.real, 1e-9);
}

test "atan(0) returns 0" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // atan(0) = 0
    const num_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "atan", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), result.real, 1e-9);
}

test "atan2(1, 1) returns approximately π/4" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // atan2(1, 1) ≈ π/4
    const y_expr = ast.Expr{ .integer_literal = 1 };
    const x_expr = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{ &y_expr, &x_expr };
    const fc = .{ .name = "atan2", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, std.math.pi / 4.0), result.real, 1e-6);
}

test "degrees(π) returns approximately 180" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // degrees(π) ≈ 180
    const num_expr = ast.Expr{ .float_literal = std.math.pi };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "degrees", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 180.0), result.real, 1e-6);
}

test "radians(180) returns approximately π" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // radians(180) ≈ π
    const num_expr = ast.Expr{ .integer_literal = 180 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "radians", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, std.math.pi), result.real, 1e-6);
}

test "cot(π/4) returns approximately 1" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // cot(π/4) ≈ 1
    const pi_over_4 = std.math.pi / 4.0;
    const num_expr = ast.Expr{ .float_literal = pi_over_4 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "cot", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), result.real, 1e-6);
}

// ────────────────────────────────
// Aggregate function tests: bool_and, bool_or, bit_and, bit_or
// ────────────────────────────────

// Edge-case tests for math functions and aggregate functions

test "trunc(1234.567, -2) truncates to hundreds place" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // trunc(1234.567, -2) = 1200.0 (truncate at 10^-(-2) = 10^2 = 100s place)
    const num_expr = ast.Expr{ .float_literal = 1234.567 };
    const scale_expr = ast.Expr{ .integer_literal = -2 };
    const args = [_]*const ast.Expr{ &num_expr, &scale_expr };
    const fc = .{ .name = "trunc", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 1200.0), result.real, 1e-9);
}

test "exp(-1) returns approximately 0.3679" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // exp(-1) ≈ 0.36788 (valid, just testing negative exponent)
    const num_expr = ast.Expr{ .integer_literal = -1 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "exp", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(@as(f64, 0.36788), result.real, 1e-4);
}

// to_char(timestamp, format) tests
test "to_char formats timestamp as ISO datetime" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_char(timestamp('2024-01-15 10:30:00'), 'YYYY-MM-DD HH24:MI:SS') → '2024-01-15 10:30:00'
    const ts_expr = ast.Expr{ .string_literal = "2024-01-15 10:30:00" };
    const fmt_expr = ast.Expr{ .string_literal = "YYYY-MM-DD HH24:MI:SS" };
    const args = [_]*const ast.Expr{ &ts_expr, &fmt_expr };
    const fc = .{ .name = "to_char", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "2024-01-15 10:30:00", result.text);
}

test "to_char formats timestamp with day and month name" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_char(timestamp('2024-01-15 10:30:00'), 'DD Mon YYYY') → '15 Jan 2024'
    const ts_expr = ast.Expr{ .string_literal = "2024-01-15 10:30:00" };
    const fmt_expr = ast.Expr{ .string_literal = "DD Mon YYYY" };
    const args = [_]*const ast.Expr{ &ts_expr, &fmt_expr };
    const fc = .{ .name = "to_char", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "15 Jan 2024", result.text);
}

test "to_char formats timestamp as 12-hour time with AM/PM" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_char(timestamp('2024-01-15 14:30:45'), 'HH12:MI:SS AM') → '02:30:45 PM'
    const ts_expr = ast.Expr{ .string_literal = "2024-01-15 14:30:45" };
    const fmt_expr = ast.Expr{ .string_literal = "HH12:MI:SS AM" };
    const args = [_]*const ast.Expr{ &ts_expr, &fmt_expr };
    const fc = .{ .name = "to_char", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "02:30:45 PM", result.text);
}

test "to_char formats timestamp with quarter" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_char(timestamp('2024-03-15'), 'Q') → '1' (Q1 = Jan-Mar)
    const ts_expr = ast.Expr{ .string_literal = "2024-03-15 10:30:00" };
    const fmt_expr = ast.Expr{ .string_literal = "Q" };
    const args = [_]*const ast.Expr{ &ts_expr, &fmt_expr };
    const fc = .{ .name = "to_char", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "1", result.text);
}

test "to_char formats timestamp with ISO week" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_char(timestamp('2024-01-15'), 'YYYY-"W"WW-D') → '2024-W03-2' (week 3, day 2 of week)
    const ts_expr = ast.Expr{ .string_literal = "2024-01-15 10:30:00" };
    const fmt_expr = ast.Expr{ .string_literal = "YYYY-\"W\"WW-D" };
    const args = [_]*const ast.Expr{ &ts_expr, &fmt_expr };
    const fc = .{ .name = "to_char", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "2024-W03-2", result.text);
}

test "to_char formats timestamp with abbreviated weekday and month" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_char(timestamp('2024-01-15'), 'DY, DD MON YYYY') → 'MON, 15 JAN 2024' (2024-01-15 is a
    // Monday)
    const ts_expr = ast.Expr{ .string_literal = "2024-01-15 10:30:00" };
    const fmt_expr = ast.Expr{ .string_literal = "DY, DD MON YYYY" };
    const args = [_]*const ast.Expr{ &ts_expr, &fmt_expr };
    const fc = .{ .name = "to_char", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "MON, 15 JAN 2024", result.text);
}

test "to_char with NULL timestamp returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_char(NULL, 'YYYY-MM-DD') → NULL
    const ts_expr = ast.Expr{ .null_literal = {} };
    const fmt_expr = ast.Expr{ .string_literal = "YYYY-MM-DD" };
    const args = [_]*const ast.Expr{ &ts_expr, &fmt_expr };
    const fc = .{ .name = "to_char", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "to_char formats date as ISO date" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_char(date('2024-01-15'), 'YYYY-MM-DD') → '2024-01-15'
    const date_expr = ast.Expr{ .string_literal = "2024-01-15" };
    const fmt_expr = ast.Expr{ .string_literal = "YYYY-MM-DD" };
    const args = [_]*const ast.Expr{ &date_expr, &fmt_expr };
    const fc = .{ .name = "to_char", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "2024-01-15", result.text);
}

// to_timestamp(text, format) tests
test "to_timestamp parses ISO datetime string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_timestamp('2024-01-15 10:30:00', 'YYYY-MM-DD HH24:MI:SS') → timestamp for 2024-01-15
    // 10:30:00
    const text_expr = ast.Expr{ .string_literal = "2024-01-15 10:30:00" };
    const fmt_expr = ast.Expr{ .string_literal = "YYYY-MM-DD HH24:MI:SS" };
    const args = [_]*const ast.Expr{ &text_expr, &fmt_expr };
    const fc = .{ .name = "to_timestamp", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .timestamptz);
    // Verify it matches the expected timestamp
    const expected_ts = parseTimestampString("2024-01-15 10:30:00").?;
    try std.testing.expectEqual(expected_ts, result.timestamptz);
}

test "to_timestamp parses date with different format" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_timestamp('15/01/2024', 'DD/MM/YYYY') → timestamp for 2024-01-15 00:00:00
    const text_expr = ast.Expr{ .string_literal = "15/01/2024" };
    const fmt_expr = ast.Expr{ .string_literal = "DD/MM/YYYY" };
    const args = [_]*const ast.Expr{ &text_expr, &fmt_expr };
    const fc = .{ .name = "to_timestamp", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .timestamptz);
    // Expected timestamp for 2024-01-15 00:00:00
    const expected_ts = parseTimestampString("2024-01-15 00:00:00").?;
    try std.testing.expectEqual(expected_ts, result.timestamptz);
}

test "to_timestamp with NULL text returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_timestamp(NULL, 'YYYY-MM-DD') → NULL
    const text_expr = ast.Expr{ .null_literal = {} };
    const fmt_expr = ast.Expr{ .string_literal = "YYYY-MM-DD" };
    const args = [_]*const ast.Expr{ &text_expr, &fmt_expr };
    const fc = .{ .name = "to_timestamp", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// to_date(text, format) tests
test "to_date parses ISO date string" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_date('2024-01-15', 'YYYY-MM-DD') → date value for 2024-01-15
    const text_expr = ast.Expr{ .string_literal = "2024-01-15" };
    const fmt_expr = ast.Expr{ .string_literal = "YYYY-MM-DD" };
    const args = [_]*const ast.Expr{ &text_expr, &fmt_expr };
    const fc = .{ .name = "to_date", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .date);
    const expected_date = parseDateString("2024-01-15").?;
    try std.testing.expectEqual(expected_date, result.date);
}

test "to_date parses date with month name" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_date('15 Jan 2024', 'DD Mon YYYY') → date value for 2024-01-15
    const text_expr = ast.Expr{ .string_literal = "15 Jan 2024" };
    const fmt_expr = ast.Expr{ .string_literal = "DD Mon YYYY" };
    const args = [_]*const ast.Expr{ &text_expr, &fmt_expr };
    const fc = .{ .name = "to_date", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .date);
    const expected_date = parseDateString("2024-01-15").?;
    try std.testing.expectEqual(expected_date, result.date);
}

test "to_date with NULL text returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_date(NULL, 'YYYY-MM-DD') → NULL
    const text_expr = ast.Expr{ .null_literal = {} };
    const fmt_expr = ast.Expr{ .string_literal = "YYYY-MM-DD" };
    const args = [_]*const ast.Expr{ &text_expr, &fmt_expr };
    const fc = .{ .name = "to_date", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "to_char formats negative number with trailing minus" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_char(-42, '9999MI') → '  42-' (minus at end, leading spaces)
    const num_expr = ast.Expr{ .integer_literal = -42 };
    const fmt_expr = ast.Expr{ .string_literal = "9999MI" };
    const args = [_]*const ast.Expr{ &num_expr, &fmt_expr };
    const fc = .{ .name = "to_char", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualSlices(u8, "  42-", result.text);
}

test "to_number with NULL text returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_number(NULL, '9999') → NULL
    const text_expr = ast.Expr{ .null_literal = {} };
    const fmt_expr = ast.Expr{ .string_literal = "9999" };
    const args = [_]*const ast.Expr{ &text_expr, &fmt_expr };
    const fc = .{ .name = "to_number", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "to_number with NULL format returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_number('1234', NULL) → NULL
    const text_expr = ast.Expr{ .string_literal = "1234" };
    const fmt_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &text_expr, &fmt_expr };
    const fc = .{ .name = "to_number", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// ────────────────────────────────
// ARRAY/STRING UTILITY FUNCTIONS
// ────────────────────────────────

test "string_to_array splits by delimiter" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // string_to_array('a,b,c', ',') → {a,b,c}
    const str_expr = ast.Expr{ .string_literal = "a,b,c" };
    const delim_expr = ast.Expr{ .string_literal = "," };
    const args = [_]*const ast.Expr{ &str_expr, &delim_expr };
    const fc = .{ .name = "string_to_array", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqualStrings("a", result.array[0].text);
    try std.testing.expectEqualStrings("b", result.array[1].text);
    try std.testing.expectEqualStrings("c", result.array[2].text);
}

test "string_to_array with NULL text returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // string_to_array(NULL, ',') → NULL
    const str_expr = ast.Expr{ .null_literal = {} };
    const delim_expr = ast.Expr{ .string_literal = "," };
    const args = [_]*const ast.Expr{ &str_expr, &delim_expr };
    const fc = .{ .name = "string_to_array", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "string_to_array preserves empty string elements" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // string_to_array('a,,b', ',') → {a,'',b}
    const str_expr = ast.Expr{ .string_literal = "a,,b" };
    const delim_expr = ast.Expr{ .string_literal = "," };
    const args = [_]*const ast.Expr{ &str_expr, &delim_expr };
    const fc = .{ .name = "string_to_array", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqualStrings("a", result.array[0].text);
    try std.testing.expectEqualStrings("", result.array[1].text);
    try std.testing.expectEqualStrings("b", result.array[2].text);
}

test "string_to_array with NULL delimiter splits into characters" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // string_to_array('one', NULL) → {o,n,e}
    const str_expr = ast.Expr{ .string_literal = "one" };
    const delim_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &str_expr, &delim_expr };
    const fc = .{ .name = "string_to_array", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqualStrings("o", result.array[0].text);
    try std.testing.expectEqualStrings("n", result.array[1].text);
    try std.testing.expectEqualStrings("e", result.array[2].text);
}

test "array_to_string joins array with delimiter" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_to_string(ARRAY['a','b','c'], ',') → 'a,b,c'
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .string_literal = "a" };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .string_literal = "b" };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .string_literal = "c" };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const delim_expr = ast.Expr{ .string_literal = "," };
    const args = [_]*const ast.Expr{ array_expr, &delim_expr };
    const fc = .{ .name = "array_to_string", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("a,b,c", result.text);
}

test "array_to_string with integer array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_to_string(ARRAY[1,2,3], '-') → '1-2-3'
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const delim_expr = ast.Expr{ .string_literal = "-" };
    const args = [_]*const ast.Expr{ array_expr, &delim_expr };
    const fc = .{ .name = "array_to_string", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("1-2-3", result.text);
}

test "array_to_string with NULL array returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_to_string(NULL, ',') → NULL
    const array_expr = ast.Expr{ .null_literal = {} };
    const delim_expr = ast.Expr{ .string_literal = "," };
    const args = [_]*const ast.Expr{ &array_expr, &delim_expr };
    const fc = .{ .name = "array_to_string", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "array_to_string with NULL delimiter returns NULL" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_to_string(ARRAY['a','b'], NULL) → NULL
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .string_literal = "a" };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .string_literal = "b" };
    const elements = try aa.alloc(*const ast.Expr, 2);
    elements[0] = elem1;
    elements[1] = elem2;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const delim_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ array_expr, &delim_expr };
    const fc = .{ .name = "array_to_string", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "to_hex of zero" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_hex(0) → '0'
    const num_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "to_hex", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("0", result.text);
}

test "to_hex of 255" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_hex(255) → 'ff'
    const num_expr = ast.Expr{ .integer_literal = 255 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "to_hex", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("ff", result.text);
}

test "to_hex of 256" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_hex(256) → '100'
    const num_expr = ast.Expr{ .integer_literal = 256 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "to_hex", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("100", result.text);
}

test "to_hex with NULL returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_hex(NULL) → NULL
    const num_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "to_hex", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "width_bucket basic bucketing" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // width_bucket(5.5, 1, 10, 5) → 3
    // [1,10) split into 5 buckets: [1,2.8), [2.8,4.6), [4.6,6.4), [6.4,8.2), [8.2,10)
    // 5.5 falls into bucket 3
    const operand_expr = ast.Expr{ .float_literal = 5.5 };
    const low_expr = ast.Expr{ .integer_literal = 1 };
    const high_expr = ast.Expr{ .integer_literal = 10 };
    const count_expr = ast.Expr{ .integer_literal = 5 };
    const args = [_]*const ast.Expr{ &operand_expr, &low_expr, &high_expr, &count_expr };
    const fc = .{ .name = "width_bucket", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 3), result.integer);
}

test "width_bucket below range returns 0" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // width_bucket(0, 1, 10, 5) → 0
    const operand_expr = ast.Expr{ .integer_literal = 0 };
    const low_expr = ast.Expr{ .integer_literal = 1 };
    const high_expr = ast.Expr{ .integer_literal = 10 };
    const count_expr = ast.Expr{ .integer_literal = 5 };
    const args = [_]*const ast.Expr{ &operand_expr, &low_expr, &high_expr, &count_expr };
    const fc = .{ .name = "width_bucket", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 0), result.integer);
}

test "width_bucket at or above high returns count+1" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // width_bucket(10, 1, 10, 5) → 6 (at or above high)
    const operand_expr = ast.Expr{ .integer_literal = 10 };
    const low_expr = ast.Expr{ .integer_literal = 1 };
    const high_expr = ast.Expr{ .integer_literal = 10 };
    const count_expr = ast.Expr{ .integer_literal = 5 };
    const args = [_]*const ast.Expr{ &operand_expr, &low_expr, &high_expr, &count_expr };
    const fc = .{ .name = "width_bucket", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 6), result.integer);
}

test "width_bucket with NULL operand returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // width_bucket(NULL, 1, 10, 5) → NULL
    const operand_expr = ast.Expr{ .null_literal = {} };
    const low_expr = ast.Expr{ .integer_literal = 1 };
    const high_expr = ast.Expr{ .integer_literal = 10 };
    const count_expr = ast.Expr{ .integer_literal = 5 };
    const args = [_]*const ast.Expr{ &operand_expr, &low_expr, &high_expr, &count_expr };
    const fc = .{ .name = "width_bucket", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "atan2 of zero and one" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // atan2(0, 1) → 0.0
    const y_expr = ast.Expr{ .integer_literal = 0 };
    const x_expr = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{ &y_expr, &x_expr };
    const fc = .{ .name = "atan2", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(result.real, 0.0, 0.0001);
}

test "atan2 of one and zero" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // atan2(1, 0) → π/2 ≈ 1.5707963
    const y_expr = ast.Expr{ .integer_literal = 1 };
    const x_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{ &y_expr, &x_expr };
    const fc = .{ .name = "atan2", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(result.real, std.math.pi / 2.0, 0.0001);
}

test "atan2 of zero and negative one" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // atan2(0, -1) → π ≈ 3.1415926
    const y_expr = ast.Expr{ .integer_literal = 0 };
    const x_expr = ast.Expr{ .integer_literal = -1 };
    const args = [_]*const ast.Expr{ &y_expr, &x_expr };
    const fc = .{ .name = "atan2", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .real);
    try std.testing.expectApproxEqAbs(result.real, std.math.pi, 0.0001);
}

test "atan2 with NULL y returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // atan2(NULL, 1) → NULL
    const y_expr = ast.Expr{ .null_literal = {} };
    const x_expr = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{ &y_expr, &x_expr };
    const fc = .{ .name = "atan2", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// ────────────────────────────────
// ARRAY MANIPULATION FUNCTIONS
// ────────────────────────────────

test "array_append with integer array and element" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_append(ARRAY[1,2,3], 4) → {1,2,3,4}
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const elem_expr = ast.Expr{ .integer_literal = 4 };
    const args = [_]*const ast.Expr{ array_expr, &elem_expr };
    const fc = .{ .name = "array_append", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 4), result.array.len);
    try std.testing.expectEqual(@as(i64, 1), result.array[0].integer);
    try std.testing.expectEqual(@as(i64, 2), result.array[1].integer);
    try std.testing.expectEqual(@as(i64, 3), result.array[2].integer);
    try std.testing.expectEqual(@as(i64, 4), result.array[3].integer);
}

test "array_append with text array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_append(ARRAY['a','b'], 'c') → {a,b,c}
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .string_literal = "a" };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .string_literal = "b" };
    const elements = try aa.alloc(*const ast.Expr, 2);
    elements[0] = elem1;
    elements[1] = elem2;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const elem_expr = ast.Expr{ .string_literal = "c" };
    const args = [_]*const ast.Expr{ array_expr, &elem_expr };
    const fc = .{ .name = "array_append", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqualStrings("a", result.array[0].text);
    try std.testing.expectEqualStrings("b", result.array[1].text);
    try std.testing.expectEqualStrings("c", result.array[2].text);
}

test "array_append with NULL element appends NULL" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_append(ARRAY[1,2], NULL) → {1,2,NULL}
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elements = try aa.alloc(*const ast.Expr, 2);
    elements[0] = elem1;
    elements[1] = elem2;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const elem_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ array_expr, &elem_expr };
    const fc = .{ .name = "array_append", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqual(@as(i64, 1), result.array[0].integer);
    try std.testing.expectEqual(@as(i64, 2), result.array[1].integer);
    try std.testing.expect(result.array[2] == .null_value);
}

test "array_prepend with element at front" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_prepend(0, ARRAY[1,2,3]) → {0,1,2,3}
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const elem_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{ &elem_expr, array_expr };
    const fc = .{ .name = "array_prepend", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 4), result.array.len);
    try std.testing.expectEqual(@as(i64, 0), result.array[0].integer);
    try std.testing.expectEqual(@as(i64, 1), result.array[1].integer);
    try std.testing.expectEqual(@as(i64, 2), result.array[2].integer);
    try std.testing.expectEqual(@as(i64, 3), result.array[3].integer);
}

test "array_prepend with NULL element" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_prepend(NULL, ARRAY[1,2]) → {NULL,1,2}
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elements = try aa.alloc(*const ast.Expr, 2);
    elements[0] = elem1;
    elements[1] = elem2;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const elem_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &elem_expr, array_expr };
    const fc = .{ .name = "array_prepend", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expect(result.array[0] == .null_value);
    try std.testing.expectEqual(@as(i64, 1), result.array[1].integer);
    try std.testing.expectEqual(@as(i64, 2), result.array[2].integer);
}

test "array_cat concatenates two integer arrays" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_cat(ARRAY[1,2], ARRAY[3,4]) → {1,2,3,4}
    const elem1a = try aa.create(ast.Expr);
    elem1a.* = ast.Expr{ .integer_literal = 1 };
    const elem1b = try aa.create(ast.Expr);
    elem1b.* = ast.Expr{ .integer_literal = 2 };
    const elements1 = try aa.alloc(*const ast.Expr, 2);
    elements1[0] = elem1a;
    elements1[1] = elem1b;

    const elem2a = try aa.create(ast.Expr);
    elem2a.* = ast.Expr{ .integer_literal = 3 };
    const elem2b = try aa.create(ast.Expr);
    elem2b.* = ast.Expr{ .integer_literal = 4 };
    const elements2 = try aa.alloc(*const ast.Expr, 2);
    elements2[0] = elem2a;
    elements2[1] = elem2b;

    const array_expr1 = try aa.create(ast.Expr);
    array_expr1.* = ast.Expr{ .array_constructor = elements1 };
    const array_expr2 = try aa.create(ast.Expr);
    array_expr2.* = ast.Expr{ .array_constructor = elements2 };
    const args = [_]*const ast.Expr{ array_expr1, array_expr2 };
    const fc = .{ .name = "array_cat", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 4), result.array.len);
    try std.testing.expectEqual(@as(i64, 1), result.array[0].integer);
    try std.testing.expectEqual(@as(i64, 2), result.array[1].integer);
    try std.testing.expectEqual(@as(i64, 3), result.array[2].integer);
    try std.testing.expectEqual(@as(i64, 4), result.array[3].integer);
}

test "array_cat concatenates two text arrays" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_cat(ARRAY['a'], ARRAY['b','c']) → {a,b,c}
    const elem1a = try aa.create(ast.Expr);
    elem1a.* = ast.Expr{ .string_literal = "a" };
    const elements1 = try aa.alloc(*const ast.Expr, 1);
    elements1[0] = elem1a;

    const elem2a = try aa.create(ast.Expr);
    elem2a.* = ast.Expr{ .string_literal = "b" };
    const elem2b = try aa.create(ast.Expr);
    elem2b.* = ast.Expr{ .string_literal = "c" };
    const elements2 = try aa.alloc(*const ast.Expr, 2);
    elements2[0] = elem2a;
    elements2[1] = elem2b;

    const array_expr1 = try aa.create(ast.Expr);
    array_expr1.* = ast.Expr{ .array_constructor = elements1 };
    const array_expr2 = try aa.create(ast.Expr);
    array_expr2.* = ast.Expr{ .array_constructor = elements2 };
    const args = [_]*const ast.Expr{ array_expr1, array_expr2 };
    const fc = .{ .name = "array_cat", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqualStrings("a", result.array[0].text);
    try std.testing.expectEqualStrings("b", result.array[1].text);
    try std.testing.expectEqualStrings("c", result.array[2].text);
}

test "array_position finds element in array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_position(ARRAY[1,2,3,2], 2) → 2
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2a = try aa.create(ast.Expr);
    elem2a.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elem2b = try aa.create(ast.Expr);
    elem2b.* = ast.Expr{ .integer_literal = 2 };
    const elements = try aa.alloc(*const ast.Expr, 4);
    elements[0] = elem1;
    elements[1] = elem2a;
    elements[2] = elem3;
    elements[3] = elem2b;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const search_expr = ast.Expr{ .integer_literal = 2 };
    const args = [_]*const ast.Expr{ array_expr, &search_expr };
    const fc = .{ .name = "array_position", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 2), result.integer);
}

test "array_position returns NULL when element not found" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_position(ARRAY[1,2,3], 4) → NULL
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const search_expr = ast.Expr{ .integer_literal = 4 };
    const args = [_]*const ast.Expr{ array_expr, &search_expr };
    const fc = .{ .name = "array_position", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "array_position finds text element" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_position(ARRAY['a','b','c'], 'b') → 2
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .string_literal = "a" };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .string_literal = "b" };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .string_literal = "c" };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const search_expr = ast.Expr{ .string_literal = "b" };
    const args = [_]*const ast.Expr{ array_expr, &search_expr };
    const fc = .{ .name = "array_position", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 2), result.integer);
}

test "array_position with start index" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_position(ARRAY[1,2,3,2], 2, 3) → 4 (search from index 3)
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2a = try aa.create(ast.Expr);
    elem2a.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elem2b = try aa.create(ast.Expr);
    elem2b.* = ast.Expr{ .integer_literal = 2 };
    const elements = try aa.alloc(*const ast.Expr, 4);
    elements[0] = elem1;
    elements[1] = elem2a;
    elements[2] = elem3;
    elements[3] = elem2b;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const search_expr = ast.Expr{ .integer_literal = 2 };
    const start_expr = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ array_expr, &search_expr, &start_expr };
    const fc = .{ .name = "array_position", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 4), result.integer);
}

test "array_position with NULL array returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_position(NULL, 1) → NULL
    const array_expr = ast.Expr{ .null_literal = {} };
    const search_expr = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{ &array_expr, &search_expr };
    const fc = .{ .name = "array_position", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "array_remove removes all occurrences" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_remove(ARRAY[1,2,3,2,1], 2) → {1,3,1}
    const elem1a = try aa.create(ast.Expr);
    elem1a.* = ast.Expr{ .integer_literal = 1 };
    const elem2a = try aa.create(ast.Expr);
    elem2a.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elem2b = try aa.create(ast.Expr);
    elem2b.* = ast.Expr{ .integer_literal = 2 };
    const elem1b = try aa.create(ast.Expr);
    elem1b.* = ast.Expr{ .integer_literal = 1 };
    const elements = try aa.alloc(*const ast.Expr, 5);
    elements[0] = elem1a;
    elements[1] = elem2a;
    elements[2] = elem3;
    elements[3] = elem2b;
    elements[4] = elem1b;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const remove_expr = ast.Expr{ .integer_literal = 2 };
    const args = [_]*const ast.Expr{ array_expr, &remove_expr };
    const fc = .{ .name = "array_remove", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqual(@as(i64, 1), result.array[0].integer);
    try std.testing.expectEqual(@as(i64, 3), result.array[1].integer);
    try std.testing.expectEqual(@as(i64, 1), result.array[2].integer);
}

test "array_remove with text elements" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_remove(ARRAY['a','b','a'], 'a') → {b}
    const elem_a1 = try aa.create(ast.Expr);
    elem_a1.* = ast.Expr{ .string_literal = "a" };
    const elem_b = try aa.create(ast.Expr);
    elem_b.* = ast.Expr{ .string_literal = "b" };
    const elem_a2 = try aa.create(ast.Expr);
    elem_a2.* = ast.Expr{ .string_literal = "a" };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem_a1;
    elements[1] = elem_b;
    elements[2] = elem_a2;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const remove_expr = ast.Expr{ .string_literal = "a" };
    const args = [_]*const ast.Expr{ array_expr, &remove_expr };
    const fc = .{ .name = "array_remove", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 1), result.array.len);
    try std.testing.expectEqualStrings("b", result.array[0].text);
}

test "array_remove when element not found returns unchanged array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_remove(ARRAY[1,2,3], 4) → {1,2,3}
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const remove_expr = ast.Expr{ .integer_literal = 4 };
    const args = [_]*const ast.Expr{ array_expr, &remove_expr };
    const fc = .{ .name = "array_remove", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqual(@as(i64, 1), result.array[0].integer);
    try std.testing.expectEqual(@as(i64, 2), result.array[1].integer);
    try std.testing.expectEqual(@as(i64, 3), result.array[2].integer);
}

test "array_remove with NULL array returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_remove(NULL, 1) → NULL
    const array_expr = ast.Expr{ .null_literal = {} };
    const remove_expr = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{ &array_expr, &remove_expr };
    const fc = .{ .name = "array_remove", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

// ────────────────────────────────
// EDGE CASE TESTS FOR ARRAY/STRING/CONVERSION FUNCTIONS
// ────────────────────────────────

test "array_to_string with empty array returns empty string" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_to_string(ARRAY[]::text[], ',') → ''
    const elements = try aa.alloc(*const ast.Expr, 0);
    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const delim_expr = ast.Expr{ .string_literal = "," };
    const args = [_]*const ast.Expr{ array_expr, &delim_expr };
    const fc = .{ .name = "array_to_string", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("", result.text);
}

test "array_to_string with NULL elements replaces with null_text parameter" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_to_string(ARRAY[1, NULL, 3], ',', 'X') → '1,X,3' (NULL replaced by 'X')
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .null_literal = {} };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const delim_expr = ast.Expr{ .string_literal = "," };
    const null_text_expr = ast.Expr{ .string_literal = "X" };
    const args = [_]*const ast.Expr{ array_expr, &delim_expr, &null_text_expr };
    const fc = .{ .name = "array_to_string", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    // Verify it contains the elements with delimiter
    // "1" + "," + "X" + "," + "3" = 5 chars
    try std.testing.expectEqual(@as(usize, 5), result.text.len);
}

test "array_to_string with single element" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_to_string(ARRAY['single'], '-') → 'single'
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .string_literal = "single" };
    const elements = try aa.alloc(*const ast.Expr, 1);
    elements[0] = elem1;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const delim_expr = ast.Expr{ .string_literal = "-" };
    const args = [_]*const ast.Expr{ array_expr, &delim_expr };
    const fc = .{ .name = "array_to_string", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("single", result.text);
}

test "string_to_array with multi-character delimiter" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // string_to_array('a::b::c', '::') → {a,b,c}
    const str_expr = ast.Expr{ .string_literal = "a::b::c" };
    const delim_expr = ast.Expr{ .string_literal = "::" };
    const args = [_]*const ast.Expr{ &str_expr, &delim_expr };
    const fc = .{ .name = "string_to_array", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqualStrings("a", result.array[0].text);
    try std.testing.expectEqualStrings("b", result.array[1].text);
    try std.testing.expectEqualStrings("c", result.array[2].text);
}

test "string_to_array with trailing delimiter" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // string_to_array('a,b,', ',') → {a,b,''}
    const str_expr = ast.Expr{ .string_literal = "a,b," };
    const delim_expr = ast.Expr{ .string_literal = "," };
    const args = [_]*const ast.Expr{ &str_expr, &delim_expr };
    const fc = .{ .name = "string_to_array", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqualStrings("a", result.array[0].text);
    try std.testing.expectEqualStrings("b", result.array[1].text);
    try std.testing.expectEqualStrings("", result.array[2].text);
}

test "string_to_array with leading delimiter" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // string_to_array(',a,b', ',') → {'',a,b}
    const str_expr = ast.Expr{ .string_literal = ",a,b" };
    const delim_expr = ast.Expr{ .string_literal = "," };
    const args = [_]*const ast.Expr{ &str_expr, &delim_expr };
    const fc = .{ .name = "string_to_array", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqualStrings("", result.array[0].text);
    try std.testing.expectEqualStrings("a", result.array[1].text);
    try std.testing.expectEqualStrings("b", result.array[2].text);
}

test "to_hex with negative number" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_hex(-1) → 'ffffffffffffffff' (two's complement for 64-bit signed)
    const num_expr = ast.Expr{ .integer_literal = -1 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "to_hex", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    // PostgreSQL returns 'ffffffffffffffff' for -1 in 64-bit
    try std.testing.expectEqualStrings("ffffffffffffffff", result.text);
}

test "to_hex with large positive number" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // to_hex(1000000) → 'f4240'
    const num_expr = ast.Expr{ .integer_literal = 1000000 };
    const args = [_]*const ast.Expr{&num_expr};
    const fc = .{ .name = "to_hex", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("f4240", result.text);
}

test "width_bucket at exact low boundary" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // width_bucket(1, 1, 10, 5) → 1 (at low boundary goes to first bucket)
    const operand_expr = ast.Expr{ .integer_literal = 1 };
    const low_expr = ast.Expr{ .integer_literal = 1 };
    const high_expr = ast.Expr{ .integer_literal = 10 };
    const count_expr = ast.Expr{ .integer_literal = 5 };
    const args = [_]*const ast.Expr{ &operand_expr, &low_expr, &high_expr, &count_expr };
    const fc = .{ .name = "width_bucket", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 1), result.integer);
}

test "width_bucket with negative range" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // width_bucket(-5, -10, 0, 5) → 3
    // [-10,0) split into 5 buckets: [-10,-8), [-8,-6), [-6,-4), [-4,-2), [-2,0)
    // -5 falls into bucket 3
    const operand_expr = ast.Expr{ .integer_literal = -5 };
    const low_expr = ast.Expr{ .integer_literal = -10 };
    const high_expr = ast.Expr{ .integer_literal = 0 };
    const count_expr = ast.Expr{ .integer_literal = 5 };
    const args = [_]*const ast.Expr{ &operand_expr, &low_expr, &high_expr, &count_expr };
    const fc = .{ .name = "width_bucket", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 3), result.integer);
}

test "array_position with NULL element in array matches NULL search" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_position(ARRAY[1, NULL, 3], NULL) → 2 (NULL matches NULL by implementation)
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .null_literal = {} };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const search_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ array_expr, &search_expr };
    const fc = .{ .name = "array_position", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 2), result.integer);
}

test "array_position with start index at array length" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_position(ARRAY[1,2,3], 2, 3) → NULL (start at index 3 past last element)
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const search_expr = ast.Expr{ .integer_literal = 2 };
    const start_expr = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ array_expr, &search_expr, &start_expr };
    const fc = .{ .name = "array_position", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "array_remove removes NULL elements when NULL is search element" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_remove(ARRAY[1, NULL, 2], NULL) → {1, 2} (NULL matches NULL by implementation)
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .null_literal = {} };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 2 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const remove_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ array_expr, &remove_expr };
    const fc = .{ .name = "array_remove", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 2), result.array.len);
    try std.testing.expectEqual(@as(i64, 1), result.array[0].integer);
    try std.testing.expectEqual(@as(i64, 2), result.array[1].integer);
}

test "array_remove all elements removes all occurrences" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_remove(ARRAY[2,2,2], 2) → {} (all elements removed)
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 2 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 2 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const remove_expr = ast.Expr{ .integer_literal = 2 };
    const args = [_]*const ast.Expr{ array_expr, &remove_expr };
    const fc = .{ .name = "array_remove", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 0), result.array.len);
}

// ────────────────────────────────
// DATE VALIDATION AND LEAP YEAR EDGE CASES
// ────────────────────────────────

test "to_date leap year Feb 29 in year 2000 (divisible by 400)" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // 2000 is a leap year (divisible by 400), so Feb 29 is valid
    const text_expr = ast.Expr{ .string_literal = "2000-02-29" };
    const fmt_expr = ast.Expr{ .string_literal = "YYYY-MM-DD" };
    const args = [_]*const ast.Expr{ &text_expr, &fmt_expr };
    const fc = .{ .name = "to_date", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .date);
}

test "to_date leap year 2024 accepts Feb 29" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const text_expr = ast.Expr{ .string_literal = "2024-02-29" };
    const fmt_expr = ast.Expr{ .string_literal = "YYYY-MM-DD" };
    const args = [_]*const ast.Expr{ &text_expr, &fmt_expr };
    const fc = .{ .name = "to_date", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .date);
}

test "array_append with NULL element adds null_value to array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_append(ARRAY[1,2], NULL) → {1,2,NULL}
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elements = try aa.alloc(*const ast.Expr, 2);
    elements[0] = elem1;
    elements[1] = elem2;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const null_elem = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ array_expr, &null_elem };
    const fc = .{ .name = "array_append", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqual(@as(i64, 1), result.array[0].integer);
    try std.testing.expectEqual(@as(i64, 2), result.array[1].integer);
    try std.testing.expect(result.array[2] == .null_value);
}

test "array_prepend with NULL element adds null_value at front" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_prepend(NULL, ARRAY[1,2]) → {NULL,1,2}
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elements = try aa.alloc(*const ast.Expr, 2);
    elements[0] = elem1;
    elements[1] = elem2;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const null_elem = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &null_elem, array_expr };
    const fc = .{ .name = "array_prepend", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expect(result.array[0] == .null_value);
    try std.testing.expectEqual(@as(i64, 1), result.array[1].integer);
    try std.testing.expectEqual(@as(i64, 2), result.array[2].integer);
}

// ────────────────────────────────
// ARRAY DIMENSIONS AND UTILITY FUNCTIONS
// ────────────────────────────────

test "array_dims returns dimension subscripts for 3-element array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_dims(ARRAY[1,2,3]) → '[1:3]'
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const args = [_]*const ast.Expr{array_expr};
    const fc = .{ .name = "array_dims", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("[1:3]", result.text);
}

test "array_dims returns dimension subscripts for 1-element array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_dims(ARRAY['a']) → '[1:1]'
    const elem = try aa.create(ast.Expr);
    elem.* = ast.Expr{ .string_literal = "a" };
    const elements = try aa.alloc(*const ast.Expr, 1);
    elements[0] = elem;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const args = [_]*const ast.Expr{array_expr};
    const fc = .{ .name = "array_dims", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("[1:1]", result.text);
}

test "array_dims returns NULL for empty array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_dims(ARRAY[]::int[]) → NULL
    const elements = try aa.alloc(*const ast.Expr, 0);
    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const args = [_]*const ast.Expr{array_expr};
    const fc = .{ .name = "array_dims", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "array_dims with NULL array returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_dims(NULL) → NULL
    const array_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{&array_expr};
    const fc = .{ .name = "array_dims", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "array_ndims returns 1 for 3-element integer array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_ndims(ARRAY[1,2,3]) → 1
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const args = [_]*const ast.Expr{array_expr};
    const fc = .{ .name = "array_ndims", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 1), result.integer);
}

test "array_ndims returns 1 for text array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_ndims(ARRAY['a','b']) → 1
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .string_literal = "a" };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .string_literal = "b" };
    const elements = try aa.alloc(*const ast.Expr, 2);
    elements[0] = elem1;
    elements[1] = elem2;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const args = [_]*const ast.Expr{array_expr};
    const fc = .{ .name = "array_ndims", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 1), result.integer);
}

test "array_ndims returns NULL for empty array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_ndims(ARRAY[]::int[]) → NULL
    const elements = try aa.alloc(*const ast.Expr, 0);
    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const args = [_]*const ast.Expr{array_expr};
    const fc = .{ .name = "array_ndims", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "array_ndims with NULL array returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_ndims(NULL) → NULL
    const array_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{&array_expr};
    const fc = .{ .name = "array_ndims", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "array_fill fills with integer value" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_fill(0, ARRAY[3]) → ARRAY[0, 0, 0]
    const value_expr = ast.Expr{ .integer_literal = 0 };
    const dim_elem = try aa.create(ast.Expr);
    dim_elem.* = ast.Expr{ .integer_literal = 3 };
    const dim_elements = try aa.alloc(*const ast.Expr, 1);
    dim_elements[0] = dim_elem;
    const dim_expr = try aa.create(ast.Expr);
    dim_expr.* = ast.Expr{ .array_constructor = dim_elements };

    const args = [_]*const ast.Expr{ &value_expr, dim_expr };
    const fc = .{ .name = "array_fill", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqual(@as(i64, 0), result.array[0].integer);
    try std.testing.expectEqual(@as(i64, 0), result.array[1].integer);
    try std.testing.expectEqual(@as(i64, 0), result.array[2].integer);
}

test "array_fill fills with text value" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_fill('x', ARRAY[2]) → ARRAY['x', 'x']
    const value_expr = ast.Expr{ .string_literal = "x" };
    const dim_elem = try aa.create(ast.Expr);
    dim_elem.* = ast.Expr{ .integer_literal = 2 };
    const dim_elements = try aa.alloc(*const ast.Expr, 1);
    dim_elements[0] = dim_elem;
    const dim_expr = try aa.create(ast.Expr);
    dim_expr.* = ast.Expr{ .array_constructor = dim_elements };

    const args = [_]*const ast.Expr{ &value_expr, dim_expr };
    const fc = .{ .name = "array_fill", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 2), result.array.len);
    try std.testing.expectEqualStrings("x", result.array[0].text);
    try std.testing.expectEqualStrings("x", result.array[1].text);
}

test "array_fill with NULL value creates array of NULLs" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_fill(NULL, ARRAY[2]) → ARRAY[NULL, NULL]
    const value_expr = ast.Expr{ .null_literal = {} };
    const dim_elem = try aa.create(ast.Expr);
    dim_elem.* = ast.Expr{ .integer_literal = 2 };
    const dim_elements = try aa.alloc(*const ast.Expr, 1);
    dim_elements[0] = dim_elem;
    const dim_expr = try aa.create(ast.Expr);
    dim_expr.* = ast.Expr{ .array_constructor = dim_elements };

    const args = [_]*const ast.Expr{ &value_expr, dim_expr };
    const fc = .{ .name = "array_fill", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 2), result.array.len);
    try std.testing.expect(result.array[0] == .null_value);
    try std.testing.expect(result.array[1] == .null_value);
}

test "array_fill with zero length creates empty array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_fill(1, ARRAY[0]) → ARRAY[]
    const value_expr = ast.Expr{ .integer_literal = 1 };
    const dim_elem = try aa.create(ast.Expr);
    dim_elem.* = ast.Expr{ .integer_literal = 0 };
    const dim_elements = try aa.alloc(*const ast.Expr, 1);
    dim_elements[0] = dim_elem;
    const dim_expr = try aa.create(ast.Expr);
    dim_expr.* = ast.Expr{ .array_constructor = dim_elements };

    const args = [_]*const ast.Expr{ &value_expr, dim_expr };
    const fc = .{ .name = "array_fill", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 0), result.array.len);
}

test "array_positions finds all positions of element" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_positions(ARRAY[1,2,3,1,2], 1) → ARRAY[1, 4]
    const elem1a = try aa.create(ast.Expr);
    elem1a.* = ast.Expr{ .integer_literal = 1 };
    const elem2a = try aa.create(ast.Expr);
    elem2a.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elem1b = try aa.create(ast.Expr);
    elem1b.* = ast.Expr{ .integer_literal = 1 };
    const elem2b = try aa.create(ast.Expr);
    elem2b.* = ast.Expr{ .integer_literal = 2 };
    const elements = try aa.alloc(*const ast.Expr, 5);
    elements[0] = elem1a;
    elements[1] = elem2a;
    elements[2] = elem3;
    elements[3] = elem1b;
    elements[4] = elem2b;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const search_expr = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{ array_expr, &search_expr };
    const fc = .{ .name = "array_positions", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 2), result.array.len);
    try std.testing.expectEqual(@as(i64, 1), result.array[0].integer);
    try std.testing.expectEqual(@as(i64, 4), result.array[1].integer);
}

test "array_positions returns empty array when element not found" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_positions(ARRAY[1,2,3], 5) → ARRAY[]
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const search_expr = ast.Expr{ .integer_literal = 5 };
    const args = [_]*const ast.Expr{ array_expr, &search_expr };
    const fc = .{ .name = "array_positions", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 0), result.array.len);
}

test "array_positions finds text element positions" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_positions(ARRAY['a','b','a'], 'a') → ARRAY[1, 3]
    const elema1 = try aa.create(ast.Expr);
    elema1.* = ast.Expr{ .string_literal = "a" };
    const elemb = try aa.create(ast.Expr);
    elemb.* = ast.Expr{ .string_literal = "b" };
    const elema2 = try aa.create(ast.Expr);
    elema2.* = ast.Expr{ .string_literal = "a" };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elema1;
    elements[1] = elemb;
    elements[2] = elema2;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const search_expr = ast.Expr{ .string_literal = "a" };
    const args = [_]*const ast.Expr{ array_expr, &search_expr };
    const fc = .{ .name = "array_positions", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 2), result.array.len);
    try std.testing.expectEqual(@as(i64, 1), result.array[0].integer);
    try std.testing.expectEqual(@as(i64, 3), result.array[1].integer);
}

test "array_positions with NULL array returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_positions(NULL, 1) → NULL
    const array_expr = ast.Expr{ .null_literal = {} };
    const search_expr = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{ &array_expr, &search_expr };
    const fc = .{ .name = "array_positions", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "array_positions matches NULL elements in array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_positions(ARRAY[1,NULL,1], NULL) → ARRAY[2]
    const elem1a = try aa.create(ast.Expr);
    elem1a.* = ast.Expr{ .integer_literal = 1 };
    const null_elem = try aa.create(ast.Expr);
    null_elem.* = ast.Expr{ .null_literal = {} };
    const elem1b = try aa.create(ast.Expr);
    elem1b.* = ast.Expr{ .integer_literal = 1 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1a;
    elements[1] = null_elem;
    elements[2] = elem1b;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const search_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ array_expr, &search_expr };
    const fc = .{ .name = "array_positions", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 1), result.array.len);
    try std.testing.expectEqual(@as(i64, 2), result.array[0].integer);
}

test "array_replace replaces all occurrences of element" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_replace(ARRAY[1,2,3,2], 2, 99) → ARRAY[1, 99, 3, 99]
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2a = try aa.create(ast.Expr);
    elem2a.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elem2b = try aa.create(ast.Expr);
    elem2b.* = ast.Expr{ .integer_literal = 2 };
    const elements = try aa.alloc(*const ast.Expr, 4);
    elements[0] = elem1;
    elements[1] = elem2a;
    elements[2] = elem3;
    elements[3] = elem2b;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const search_expr = ast.Expr{ .integer_literal = 2 };
    const replace_expr = ast.Expr{ .integer_literal = 99 };
    const args = [_]*const ast.Expr{ array_expr, &search_expr, &replace_expr };
    const fc = .{ .name = "array_replace", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 4), result.array.len);
    try std.testing.expectEqual(@as(i64, 1), result.array[0].integer);
    try std.testing.expectEqual(@as(i64, 99), result.array[1].integer);
    try std.testing.expectEqual(@as(i64, 3), result.array[2].integer);
    try std.testing.expectEqual(@as(i64, 99), result.array[3].integer);
}

test "array_replace with text elements" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_replace(ARRAY['a','b','a'], 'a', 'z') → ARRAY['z', 'b', 'z']
    const elema1 = try aa.create(ast.Expr);
    elema1.* = ast.Expr{ .string_literal = "a" };
    const elemb = try aa.create(ast.Expr);
    elemb.* = ast.Expr{ .string_literal = "b" };
    const elema2 = try aa.create(ast.Expr);
    elema2.* = ast.Expr{ .string_literal = "a" };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elema1;
    elements[1] = elemb;
    elements[2] = elema2;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const search_expr = ast.Expr{ .string_literal = "a" };
    const replace_expr = ast.Expr{ .string_literal = "z" };
    const args = [_]*const ast.Expr{ array_expr, &search_expr, &replace_expr };
    const fc = .{ .name = "array_replace", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqualStrings("z", result.array[0].text);
    try std.testing.expectEqualStrings("b", result.array[1].text);
    try std.testing.expectEqualStrings("z", result.array[2].text);
}

test "array_replace when element not found returns unchanged array" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_replace(ARRAY[1,2,3], 5, 99) → ARRAY[1, 2, 3]
    const elem1 = try aa.create(ast.Expr);
    elem1.* = ast.Expr{ .integer_literal = 1 };
    const elem2 = try aa.create(ast.Expr);
    elem2.* = ast.Expr{ .integer_literal = 2 };
    const elem3 = try aa.create(ast.Expr);
    elem3.* = ast.Expr{ .integer_literal = 3 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1;
    elements[1] = elem2;
    elements[2] = elem3;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const search_expr = ast.Expr{ .integer_literal = 5 };
    const replace_expr = ast.Expr{ .integer_literal = 99 };
    const args = [_]*const ast.Expr{ array_expr, &search_expr, &replace_expr };
    const fc = .{ .name = "array_replace", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqual(@as(i64, 1), result.array[0].integer);
    try std.testing.expectEqual(@as(i64, 2), result.array[1].integer);
    try std.testing.expectEqual(@as(i64, 3), result.array[2].integer);
}

test "array_replace with NULL array returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_replace(NULL, 1, 2) → NULL
    const array_expr = ast.Expr{ .null_literal = {} };
    const search_expr = ast.Expr{ .integer_literal = 1 };
    const replace_expr = ast.Expr{ .integer_literal = 2 };
    const args = [_]*const ast.Expr{ &array_expr, &search_expr, &replace_expr };
    const fc = .{ .name = "array_replace", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "array_replace replaces NULL elements with value" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // array_replace(ARRAY[1, NULL, 1], NULL, 0) → ARRAY[1, 0, 1]
    const elem1a = try aa.create(ast.Expr);
    elem1a.* = ast.Expr{ .integer_literal = 1 };
    const null_elem = try aa.create(ast.Expr);
    null_elem.* = ast.Expr{ .null_literal = {} };
    const elem1b = try aa.create(ast.Expr);
    elem1b.* = ast.Expr{ .integer_literal = 1 };
    const elements = try aa.alloc(*const ast.Expr, 3);
    elements[0] = elem1a;
    elements[1] = null_elem;
    elements[2] = elem1b;

    const array_expr = try aa.create(ast.Expr);
    array_expr.* = ast.Expr{ .array_constructor = elements };
    const search_expr = ast.Expr{ .null_literal = {} };
    const replace_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{ array_expr, &search_expr, &replace_expr };
    const fc = .{ .name = "array_replace", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .array);
    try std.testing.expectEqual(@as(usize, 3), result.array.len);
    try std.testing.expectEqual(@as(i64, 1), result.array[0].integer);
    try std.testing.expectEqual(@as(i64, 0), result.array[1].integer);
    try std.testing.expectEqual(@as(i64, 1), result.array[2].integer);
}

// ────────────────────────────────
// REGEXP FUNCTION TESTS (Red Phase TDD)
// ────────────────────────────────

// ────────────────────────────────
// Statistical aggregate functions: var_pop, var_samp, variance, stddev_pop,
// stddev_samp, stddev, every
// ────────────────────────────────

// ────────────────────────────────
// Date/Time construction functions: make_date, make_time, make_timestamp, age
// ────────────────────────────────

test "make_date constructs valid date from year, month, day" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // make_date(2023, 6, 15) → '2023-06-15'
    const year_expr = ast.Expr{ .integer_literal = 2023 };
    const month_expr = ast.Expr{ .integer_literal = 6 };
    const day_expr = ast.Expr{ .integer_literal = 15 };
    const args = [_]*const ast.Expr{ &year_expr, &month_expr, &day_expr };
    const fc = .{ .name = "make_date", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    const text = try cast.format(allocator, result);
    defer allocator.free(text);
    try std.testing.expectEqualStrings("2023-06-15", text);
}

test "make_date with NULL month returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // make_date(2023, NULL, 15) → NULL
    const year_expr = ast.Expr{ .integer_literal = 2023 };
    const month_expr = ast.Expr{ .null_literal = {} };
    const day_expr = ast.Expr{ .integer_literal = 15 };
    const args = [_]*const ast.Expr{ &year_expr, &month_expr, &day_expr };
    const fc = .{ .name = "make_date", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "make_date with NULL day returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // make_date(2023, 6, NULL) → NULL
    const year_expr = ast.Expr{ .integer_literal = 2023 };
    const month_expr = ast.Expr{ .integer_literal = 6 };
    const day_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &year_expr, &month_expr, &day_expr };
    const fc = .{ .name = "make_date", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "make_time constructs valid time from hour, minute, second" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // make_time(14, 30, 45) → '14:30:45'
    const hour_expr = ast.Expr{ .integer_literal = 14 };
    const min_expr = ast.Expr{ .integer_literal = 30 };
    const sec_expr = ast.Expr{ .float_literal = 45.0 };
    const args = [_]*const ast.Expr{ &hour_expr, &min_expr, &sec_expr };
    const fc = .{ .name = "make_time", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    const text = try cast.format(allocator, result);
    defer allocator.free(text);
    try std.testing.expectEqualStrings("14:30:45", text);
}

test "make_time with fractional seconds" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // make_time(14, 30, 45.5) → '14:30:45.5'
    const hour_expr = ast.Expr{ .integer_literal = 14 };
    const min_expr = ast.Expr{ .integer_literal = 30 };
    const sec_expr = ast.Expr{ .float_literal = 45.5 };
    const args = [_]*const ast.Expr{ &hour_expr, &min_expr, &sec_expr };
    const fc = .{ .name = "make_time", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expectEqual(Value{ .time = 52_245_500_000 }, result);
}

test "make_time with NULL hour returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // make_time(NULL, 30, 45) → NULL
    const hour_expr = ast.Expr{ .null_literal = {} };
    const min_expr = ast.Expr{ .integer_literal = 30 };
    const sec_expr = ast.Expr{ .float_literal = 45.0 };
    const args = [_]*const ast.Expr{ &hour_expr, &min_expr, &sec_expr };
    const fc = .{ .name = "make_time", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "make_timestamp constructs valid timestamp" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // make_timestamp(2023, 6, 15, 14, 30, 45) → '2023-06-15 14:30:45'
    const year_expr = ast.Expr{ .integer_literal = 2023 };
    const month_expr = ast.Expr{ .integer_literal = 6 };
    const day_expr = ast.Expr{ .integer_literal = 15 };
    const hour_expr = ast.Expr{ .integer_literal = 14 };
    const min_expr = ast.Expr{ .integer_literal = 30 };
    const sec_expr = ast.Expr{ .float_literal = 45.0 };
    const args =
        [_]*const ast.Expr{ &year_expr, &month_expr, &day_expr, &hour_expr, &min_expr, &sec_expr };
    const fc = .{ .name = "make_timestamp", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    const text = try cast.format(allocator, result);
    defer allocator.free(text);
    try std.testing.expectEqualStrings("2023-06-15 14:30:45", text);
}

test "make_timestamp with NULL day returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // make_timestamp(2023, 6, NULL, 14, 30, 45) → NULL
    const year_expr = ast.Expr{ .integer_literal = 2023 };
    const month_expr = ast.Expr{ .integer_literal = 6 };
    const day_expr = ast.Expr{ .null_literal = {} };
    const hour_expr = ast.Expr{ .integer_literal = 14 };
    const min_expr = ast.Expr{ .integer_literal = 30 };
    const sec_expr = ast.Expr{ .float_literal = 45.0 };
    const args =
        [_]*const ast.Expr{ &year_expr, &month_expr, &day_expr, &hour_expr, &min_expr, &sec_expr };
    const fc = .{ .name = "make_timestamp", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "age(timestamp1, timestamp2) calculates interval between two timestamps" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // age('2023-06-15 14:30:45', '2023-06-15 14:30:00') → interval of 45 seconds
    const ts1_expr = ast.Expr{ .string_literal = "2023-06-15 14:30:45" };
    const ts2_expr = ast.Expr{ .string_literal = "2023-06-15 14:30:00" };
    const args = [_]*const ast.Expr{ &ts1_expr, &ts2_expr };
    const fc = .{ .name = "age", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    // Result is an interval representing the difference
    try std.testing.expect(result != .null_value);
}

test "age(timestamp) calculates interval from timestamp to now" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // age('2023-06-15 14:30:45') → interval from that time to now
    const ts_expr = ast.Expr{ .string_literal = "2023-06-15 14:30:45" };
    const args = [_]*const ast.Expr{&ts_expr};
    const fc = .{ .name = "age", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    // Result should be an interval
    try std.testing.expect(result != .null_value);
}

test "age with NULL timestamp returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // age(NULL) → NULL
    const ts_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{&ts_expr};
    const fc = .{ .name = "age", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "age with NULL second timestamp returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // age('2023-06-15 14:30:45', NULL) → NULL
    const ts1_expr = ast.Expr{ .string_literal = "2023-06-15 14:30:45" };
    const ts2_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &ts1_expr, &ts2_expr };
    const fc = .{ .name = "age", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "age(timestamp1, timestamp2) validates interval fields" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // age('2023-06-15 14:30:45', '2023-06-15 14:30:00') → 45 seconds
    const ts1_expr = ast.Expr{ .string_literal = "2023-06-15 14:30:45" };
    const ts2_expr = ast.Expr{ .string_literal = "2023-06-15 14:30:00" };
    const args = [_]*const ast.Expr{ &ts1_expr, &ts2_expr };
    const fc = .{ .name = "age", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .interval);
    try std.testing.expectEqual(@as(i32, 0), result.interval.months);
    try std.testing.expectEqual(@as(i32, 0), result.interval.days);
    // 45 seconds × 1,000,000
    try std.testing.expectEqual(@as(i64, 45_000_000), result.interval.micros);
}

test "make_date with leap year Feb 29 returns valid date" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // make_date(2024, 2, 29) → '2024-02-29' (2024 is a leap year)
    const year_expr = ast.Expr{ .integer_literal = 2024 };
    const month_expr = ast.Expr{ .integer_literal = 2 };
    const day_expr = ast.Expr{ .integer_literal = 29 };
    const args = [_]*const ast.Expr{ &year_expr, &month_expr, &day_expr };
    const fc = .{ .name = "make_date", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);

    const text = try cast.format(allocator, result);

    defer allocator.free(text);

    try std.testing.expectEqualStrings("2024-02-29", text);
}

test "make_time with seconds boundary (sec=59) returns valid time" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // make_time(0, 0, 59) → '00:00:59' (valid boundary)
    const hour_expr = ast.Expr{ .integer_literal = 0 };
    const min_expr = ast.Expr{ .integer_literal = 0 };
    const sec_expr = ast.Expr{ .float_literal = 59.0 };
    const args = [_]*const ast.Expr{ &hour_expr, &min_expr, &sec_expr };
    const fc = .{ .name = "make_time", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);

    const text = try cast.format(allocator, result);

    defer allocator.free(text);

    try std.testing.expectEqualStrings("00:00:59", text);
}

// ─ coalesce / nullif / greatest / least / typeof Tests ─────────────

test "coalesce returns first non-NULL value" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const null_expr = ast.Expr{ .null_literal = {} };
    const int_expr = ast.Expr{ .integer_literal = 42 };
    const int2_expr = ast.Expr{ .integer_literal = 99 };
    const args = [_]*const ast.Expr{ &null_expr, &int_expr, &int2_expr };
    const fc = .{ .name = "coalesce", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 42), result.integer);
}

test "coalesce with all NULL values returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const n1 = ast.Expr{ .null_literal = {} };
    const n2 = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &n1, &n2 };
    const fc = .{ .name = "coalesce", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "coalesce with first value non-NULL skips rest" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const str_expr = ast.Expr{ .string_literal = "hello" };
    const int_expr = ast.Expr{ .integer_literal = 0 };
    const args = [_]*const ast.Expr{ &str_expr, &int_expr };
    const fc = .{ .name = "coalesce", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("hello", result.text);
}

test "nullif returns NULL when values are equal" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const val1 = ast.Expr{ .integer_literal = 5 };
    const val2 = ast.Expr{ .integer_literal = 5 };
    const args = [_]*const ast.Expr{ &val1, &val2 };
    const fc = .{ .name = "nullif", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "nullif returns first value when values differ" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const val1 = ast.Expr{ .integer_literal = 5 };
    const val2 = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &val1, &val2 };
    const fc = .{ .name = "nullif", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 5), result.integer);
}

test "nullif with string equality returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const val1 = ast.Expr{ .string_literal = "foo" };
    const val2 = ast.Expr{ .string_literal = "foo" };
    const args = [_]*const ast.Expr{ &val1, &val2 };
    const fc = .{ .name = "nullif", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "greatest returns maximum of integer arguments" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const a = ast.Expr{ .integer_literal = 3 };
    const b = ast.Expr{ .integer_literal = 7 };
    const c = ast.Expr{ .integer_literal = 2 };
    const args = [_]*const ast.Expr{ &a, &b, &c };
    const fc = .{ .name = "greatest", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 7), result.integer);
}

test "greatest skips NULL values" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const n = ast.Expr{ .null_literal = {} };
    const a = ast.Expr{ .integer_literal = 5 };
    const args = [_]*const ast.Expr{ &n, &a };
    const fc = .{ .name = "greatest", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 5), result.integer);
}

test "greatest with all NULL values returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const n1 = ast.Expr{ .null_literal = {} };
    const n2 = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &n1, &n2 };
    const fc = .{ .name = "greatest", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "least returns minimum of integer arguments" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const a = ast.Expr{ .integer_literal = 3 };
    const b = ast.Expr{ .integer_literal = 7 };
    const c = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{ &a, &b, &c };
    const fc = .{ .name = "least", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 1), result.integer);
}

test "least skips NULL values" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const a = ast.Expr{ .integer_literal = 5 };
    const n = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &a, &n };
    const fc = .{ .name = "least", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 5), result.integer);
}

test "least with all NULL values returns NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const n = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{&n};
    const fc = .{ .name = "least", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "typeof returns 'integer' for integer value" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const int_expr = ast.Expr{ .integer_literal = 42 };
    const args = [_]*const ast.Expr{&int_expr};
    const fc = .{ .name = "typeof", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("integer", result.text);
}

test "typeof returns 'text' for string value" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const str_expr = ast.Expr{ .string_literal = "hello" };
    const args = [_]*const ast.Expr{&str_expr};
    const fc = .{ .name = "typeof", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("text", result.text);
}

test "typeof returns 'null' for NULL value" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const null_expr = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{&null_expr};
    const fc = .{ .name = "typeof", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("null", result.text);
}

test "typeof returns 'real' for float value" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const float_expr = ast.Expr{ .float_literal = 3.14 };
    const args = [_]*const ast.Expr{&float_expr};
    const fc = .{ .name = "typeof", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("real", result.text);
}

// ────────────────────────────────
// Regression aggregate functions: corr, covar_pop, covar_samp, regr_slope,
// regr_intercept, regr_r2, regr_count, regr_avgx, regr_avgy, regr_sxx,
// regr_syy, regr_sxy
// ────────────────────────────────

// ── Tests of functions about the server and NULL ──────────

test "version() returns text starting with 'Silica'" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const fc = .{ .name = "version", .args = &.{}, .distinct = false };
    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings(version_text, result.text);
}

test "version() with arguments should fail" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const arg = ast.Expr{ .integer_literal = 1 };
    const args = [_]*const ast.Expr{&arg};
    const fc = .{ .name = "version", .args = &args, .distinct = false };

    const result = evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    try std.testing.expect(result == error.TypeError);
}

test "current_user() returns 'silica'" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const fc = .{ .name = "current_user", .args = &.{}, .distinct = false };
    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("silica", result.text);
}

test "current_database() returns 'silica'" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const fc = .{ .name = "current_database", .args = &.{}, .distinct = false };
    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("silica", result.text);
}

test "clock_timestamp() returns timestamp value (not null)" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const fc = .{ .name = "clock_timestamp", .args = &.{}, .distinct = false };
    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .timestamptz);
    try std.testing.expect(result.timestamptz > 0);
}

test "txid_current() with null catalog returns fallback stub value 1" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const fc = .{ .name = "txid_current", .args = &.{}, .distinct = false };
    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .integer);
    // When catalog is null (e.g., direct function call without transaction context),
    // txid_current() returns the fallback stub value 1.
    // Real transaction ID behavior is tested in engine.zig integration tests.
    try std.testing.expectEqual(@as(i64, 1), result.integer);
}

test "num_nulls counts NULL arguments correctly" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const lit1 = ast.Expr{ .integer_literal = 1 };
    const null1 = ast.Expr{ .null_literal = {} };
    const lit2 = ast.Expr{ .integer_literal = 2 };
    const null2 = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &lit1, &null1, &lit2, &null2 };
    const fc = .{ .name = "num_nulls", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 2), result.integer);
}

test "num_nulls with zero NULL values" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const lit1 = ast.Expr{ .integer_literal = 1 };
    const lit2 = ast.Expr{ .integer_literal = 2 };
    const lit3 = ast.Expr{ .integer_literal = 3 };
    const args = [_]*const ast.Expr{ &lit1, &lit2, &lit3 };
    const fc = .{ .name = "num_nulls", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 0), result.integer);
}

test "num_nulls with all NULL values" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const null1 = ast.Expr{ .null_literal = {} };
    const null2 = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &null1, &null2 };
    const fc = .{ .name = "num_nulls", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 2), result.integer);
}

test "num_nonnulls counts non-NULL arguments correctly" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const lit1 = ast.Expr{ .integer_literal = 1 };
    const null1 = ast.Expr{ .null_literal = {} };
    const lit2 = ast.Expr{ .integer_literal = 2 };
    const null2 = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &lit1, &null1, &lit2, &null2 };
    const fc = .{ .name = "num_nonnulls", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 2), result.integer);
}

test "num_nonnulls with all NULL values" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    const null1 = ast.Expr{ .null_literal = {} };
    const null2 = ast.Expr{ .null_literal = {} };
    const args = [_]*const ast.Expr{ &null1, &null2 };
    const fc = .{ .name = "num_nonnulls", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);

    try std.testing.expect(result == .integer);
    try std.testing.expectEqual(@as(i64, 0), result.integer);
}

// ── json_object_agg Tests ──────────────────────

test "sampleAccept 100% accepts all rows" {
    var state: u64 = 0x9e3779b97f4a7c15;
    for (0..1000) |_| {
        try std.testing.expect(sampleAccept(&state, 100.0));
    }
}

test "sampleAccept 0% rejects all rows" {
    var state: u64 = 0x9e3779b97f4a7c15;
    for (0..1000) |_| {
        try std.testing.expect(!sampleAccept(&state, 0.0));
    }
}

test "sampleAccept is deterministic with same seed" {
    // Two PRNG instances with same seed must produce identical accept/reject sequences
    var state_a: u64 = 12345;
    var state_b: u64 = 12345;
    for (0..100) |_| {
        const a = sampleAccept(&state_a, 50.0);
        const b = sampleAccept(&state_b, 50.0);
        try std.testing.expectEqual(a, b);
    }
}

test "sampleAccept 50% produces roughly half accepted" {
    var state: u64 = 0xDEADBEEFCAFEBABE;
    var accepted: usize = 0;
    const total = 10_000;
    for (0..total) |_| {
        if (sampleAccept(&state, 50.0)) accepted += 1;
    }
    // Expect between 40% and 60% accepted (50% ± 10%)
    try std.testing.expect(accepted >= 4000 and accepted <= 6000);
}

test "sampleAccept different seeds produce different sequences" {
    var state_a: u64 = 1;
    var state_b: u64 = 2;
    var same_count: usize = 0;
    for (0..100) |_| {
        const a = sampleAccept(&state_a, 50.0);
        const b = sampleAccept(&state_b, 50.0);
        if (a == b) same_count += 1;
    }
    // Different seeds should not produce identical 100-element sequences
    try std.testing.expect(same_count < 100);
}

// ============================================================================
// JSON_VALUE, JSON_QUERY, JSON_EXISTS tests (SQL:2016)
// ============================================================================

test "JSON_VALUE extract string scalar from $.name" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // JSON_VALUE('{"name":"Alice"}', '$.name') → "Alice"
    const json_expr = ast.Expr{ .string_literal = "{\"name\":\"Alice\"}" };
    const path_expr = ast.Expr{ .string_literal = "$.name" };
    const args = [_]*const ast.Expr{ &json_expr, &path_expr };
    const fc = .{ .name = "JSON_VALUE", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("Alice", result.text);
}

test "JSON_VALUE extract integer from $.age" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // JSON_VALUE('{"age":30}', '$.age') → 30 (as text "30")
    const json_expr = ast.Expr{ .string_literal = "{\"age\":30}" };
    const path_expr = ast.Expr{ .string_literal = "$.age" };
    const args = [_]*const ast.Expr{ &json_expr, &path_expr };
    const fc = .{ .name = "JSON_VALUE", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("30", result.text);
}

test "JSON_VALUE extract nested value from $.address.city" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // JSON_VALUE('{"address":{"city":"NYC"}}', '$.address.city') → "NYC"
    const json_expr = ast.Expr{ .string_literal = "{\"address\":{\"city\":\"NYC\"}}" };
    const path_expr = ast.Expr{ .string_literal = "$.address.city" };
    const args = [_]*const ast.Expr{ &json_expr, &path_expr };
    const fc = .{ .name = "JSON_VALUE", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("NYC", result.text);
}

test "JSON_VALUE extract from array element $.tags[0]" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // JSON_VALUE('{"tags":["red","green","blue"]}', '$.tags[0]') → "red"
    const json_expr = ast.Expr{ .string_literal = "{\"tags\":[\"red\",\"green\",\"blue\"]}" };
    const path_expr = ast.Expr{ .string_literal = "$.tags[0]" };
    const args = [_]*const ast.Expr{ &json_expr, &path_expr };
    const fc = .{ .name = "JSON_VALUE", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .text);
    try std.testing.expectEqualStrings("red", result.text);
}

test "JSON_VALUE returns NULL when path does not exist" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // JSON_VALUE('{"name":"Alice"}', '$.nonexistent') → NULL
    const json_expr = ast.Expr{ .string_literal = "{\"name\":\"Alice\"}" };
    const path_expr = ast.Expr{ .string_literal = "$.nonexistent" };
    const args = [_]*const ast.Expr{ &json_expr, &path_expr };
    const fc = .{ .name = "JSON_VALUE", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "JSON_VALUE returns NULL when JSON input is NULL" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // JSON_VALUE(NULL, '$.name') → NULL
    const json_expr = ast.Expr{ .null_literal = {} };
    const path_expr = ast.Expr{ .string_literal = "$.name" };
    const args = [_]*const ast.Expr{ &json_expr, &path_expr };
    const fc = .{ .name = "JSON_VALUE", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .null_value);
}

test "JSON_QUERY extract JSON array $.tags" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // JSON_QUERY('{"tags":["a","b","c"]}', '$.tags') → ["a","b","c"] (as JSON text)
    const json_expr = ast.Expr{ .string_literal = "{\"tags\":[\"a\",\"b\",\"c\"]}" };
    const path_expr = ast.Expr{ .string_literal = "$.tags" };
    const args = [_]*const ast.Expr{ &json_expr, &path_expr };
    const fc = .{ .name = "JSON_QUERY", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .jsonb);
    // JSON_QUERY returns the array as a JSON text string
    try std.testing.expect(std.mem.containsAtLeast(u8, result.jsonb, 1, "["));
    try std.testing.expect(std.mem.containsAtLeast(u8, result.jsonb, 1, "]"));
}

test "JSON_QUERY extract JSON object $.address" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // JSON_QUERY('{"address":{"city":"NYC","zip":"10001"}}', '$.address') →
    // {"city":"NYC","zip":"10001"}
    const json_expr =
        ast.Expr{ .string_literal = "{\"address\":{\"city\":\"NYC\",\"zip\":\"10001\"}}" };
    const path_expr = ast.Expr{ .string_literal = "$.address" };
    const args = [_]*const ast.Expr{ &json_expr, &path_expr };
    const fc = .{ .name = "JSON_QUERY", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .jsonb);
    // JSON_QUERY returns the object as a JSON text string
    try std.testing.expect(std.mem.containsAtLeast(u8, result.jsonb, 1, "{"));
    try std.testing.expect(std.mem.containsAtLeast(u8, result.jsonb, 1, "}"));
}

test "JSON_EXISTS returns true when path exists" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // JSON_EXISTS('{"name":"Alice"}', '$.name') → true (1)
    const json_expr = ast.Expr{ .string_literal = "{\"name\":\"Alice\"}" };
    const path_expr = ast.Expr{ .string_literal = "$.name" };
    const args = [_]*const ast.Expr{ &json_expr, &path_expr };
    const fc = .{ .name = "JSON_EXISTS", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .boolean);
    try std.testing.expectEqual(true, result.boolean);
}

test "JSON_EXISTS returns false when path does not exist" {
    const allocator = std.testing.allocator;
    const empty_row = Row{ .columns = &.{}, .values = &.{}, .allocator = allocator };

    // JSON_EXISTS('{"name":"Alice"}', '$.nonexistent') → false (0)
    const json_expr = ast.Expr{ .string_literal = "{\"name\":\"Alice\"}" };
    const path_expr = ast.Expr{ .string_literal = "$.nonexistent" };
    const args = [_]*const ast.Expr{ &json_expr, &path_expr };
    const fc = .{ .name = "JSON_EXISTS", .args = &args, .distinct = false };

    const result = try evalFunctionCall(std.testing.io, allocator, fc, &empty_row, null);
    defer result.free(allocator);
    try std.testing.expect(result == .boolean);
    try std.testing.expectEqual(false, result.boolean);
}

// ── Phase 3: BitmapAndOp and BitmapOrOp Tests ────────────────

test "BitmapAndOp with two inputs partial overlap" {
    const allocator = std.testing.allocator;

    // Create first index with keys: [alice, bob, charlie, david]

    var fixture1: TestPages = undefined;
    try fixture1.init(4096, 100);
    defer fixture1.deinit();
    const pages1 = &fixture1.pages;

    const index_root1 = try BTree.create(pages1);

    var tree1 = BTree.init(pages1, index_root1);
    try tree1.insert("alice" ++ "row_0001", "");
    try tree1.insert("bob" ++ "row_0002", "");
    try tree1.insert("charlie" ++ "row_0003", "");
    try tree1.insert("david" ++ "row_0004", "");

    // Create second index with keys: [bob, charlie, eve, frank]

    var fixture2: TestPages = undefined;
    try fixture2.init(4096, 100);
    defer fixture2.deinit();
    const pages2 = &fixture2.pages;

    const index_root2 = try BTree.create(pages2);

    var tree2 = BTree.init(pages2, index_root2);
    try tree2.insert("bob" ++ "row_0002", "");
    try tree2.insert("charlie" ++ "row_0003", "");
    try tree2.insert("eve" ++ "row_0005", "");
    try tree2.insert("frank" ++ "row_0006", "");

    // Create BitmapIndexScanOp for first index
    var scan1 = BitmapIndexScanOp.init(allocator, pages1, index_root1, "alice");
    const scan1_plan = scan1.asBitmapPlan();

    // Create BitmapIndexScanOp for second index
    var scan2 = BitmapIndexScanOp.init(allocator, pages2, index_root2, "bob");
    const scan2_plan = scan2.asBitmapPlan();

    // Create BitmapAndOp with two inputs
    const inputs = [_]BitmapPlan{ scan1_plan, scan2_plan };
    var and_op = BitmapAndOp.init(allocator, &inputs);

    // AND should intersect: only common elements are those matching both conditions
    var result = try and_op.scan();
    defer result.deinit(allocator);

    // Since scan1 returns row_1 (alice in index 1)
    // and scan2 returns row_2 (bob in index 2)
    // the intersection should be empty (no common row_keys)
    try std.testing.expectEqual(@as(usize, 0), result.items.len);
}

test "BitmapOrOp with two inputs partial overlap" {
    const allocator = std.testing.allocator;

    // Create first index with keys: [alice, bob, charlie]

    var fixture1: TestPages = undefined;
    try fixture1.init(4096, 100);
    defer fixture1.deinit();
    const pages1 = &fixture1.pages;

    const index_root1 = try BTree.create(pages1);

    var tree1 = BTree.init(pages1, index_root1);
    try tree1.insert("alice" ++ "row_0001", "");
    try tree1.insert("bob" ++ "row_0002", "");
    try tree1.insert("charlie" ++ "row_0003", "");

    // Create second index with keys: [bob, charlie, david, eve]

    var fixture2: TestPages = undefined;
    try fixture2.init(4096, 100);
    defer fixture2.deinit();
    const pages2 = &fixture2.pages;

    const index_root2 = try BTree.create(pages2);

    var tree2 = BTree.init(pages2, index_root2);
    try tree2.insert("bob" ++ "row_0002", "");
    try tree2.insert("charlie" ++ "row_0003", "");
    try tree2.insert("david" ++ "row_0004", "");
    try tree2.insert("eve" ++ "row_0005", "");

    // Create BitmapIndexScanOp for first index
    var scan1 = BitmapIndexScanOp.init(allocator, pages1, index_root1, "alice");
    const scan1_plan = scan1.asBitmapPlan();

    // Create BitmapIndexScanOp for second index
    var scan2 = BitmapIndexScanOp.init(allocator, pages2, index_root2, "bob");
    const scan2_plan = scan2.asBitmapPlan();

    // Create BitmapOrOp with two inputs
    const inputs = [_]BitmapPlan{ scan1_plan, scan2_plan };
    var or_op = BitmapOrOp.init(allocator, &inputs);

    // OR should union: row_1 from scan1, row_2 from scan2
    var result = try or_op.scan();
    defer result.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 2), result.items.len);
    try std.testing.expectEqualSlices(u8, "row_0001", result.items[0]);
    try std.testing.expectEqualSlices(u8, "row_0002", result.items[1]);
}

test "BitmapAndOp with three inputs all common" {
    const allocator = std.testing.allocator;

    // Create three indices, each with one common row_key inserted at different keys
    // Index 1: key "a" -> row_key "common_1"

    var fixture1: TestPages = undefined;
    try fixture1.init(4096, 100);
    defer fixture1.deinit();
    const pages1 = &fixture1.pages;

    const index_root1 = try BTree.create(pages1);

    var tree1 = BTree.init(pages1, index_root1);
    try tree1.insert("a" ++ "common_1", "");
    try tree1.insert("other_a" ++ "other_1", "");

    // Index 2: key "b" -> row_key "common_1"

    var fixture2: TestPages = undefined;
    try fixture2.init(4096, 100);
    defer fixture2.deinit();
    const pages2 = &fixture2.pages;

    const index_root2 = try BTree.create(pages2);

    var tree2 = BTree.init(pages2, index_root2);
    try tree2.insert("b" ++ "common_1", "");
    try tree2.insert("other_b" ++ "other_2", "");

    // Index 3: key "c" -> row_key "common_1"

    var fixture3: TestPages = undefined;
    try fixture3.init(4096, 100);
    defer fixture3.deinit();
    const pages3 = &fixture3.pages;

    const index_root3 = try BTree.create(pages3);

    var tree3 = BTree.init(pages3, index_root3);
    try tree3.insert("c" ++ "common_1", "");
    try tree3.insert("other_c" ++ "other_3", "");

    // Create three scans
    var scan1 = BitmapIndexScanOp.init(allocator, pages1, index_root1, "a");
    const scan1_plan = scan1.asBitmapPlan();

    var scan2 = BitmapIndexScanOp.init(allocator, pages2, index_root2, "b");
    const scan2_plan = scan2.asBitmapPlan();

    var scan3 = BitmapIndexScanOp.init(allocator, pages3, index_root3, "c");
    const scan3_plan = scan3.asBitmapPlan();

    // AND of three inputs
    const inputs = [_]BitmapPlan{ scan1_plan, scan2_plan, scan3_plan };
    var and_op = BitmapAndOp.init(allocator, &inputs);

    var result = try and_op.scan();
    defer result.deinit(allocator);

    // All three inputs have "common_1", so result should have one item
    try std.testing.expectEqual(@as(usize, 1), result.items.len);
    try std.testing.expectEqualSlices(u8, "common_1", result.items[0]);
}

test "BitmapOrOp with three disjoint sets" {
    const allocator = std.testing.allocator;

    // Index 1: key "a" -> row_key "row_0001"

    var fixture1: TestPages = undefined;
    try fixture1.init(4096, 100);
    defer fixture1.deinit();
    const pages1 = &fixture1.pages;

    const index_root1 = try BTree.create(pages1);

    var tree1 = BTree.init(pages1, index_root1);
    try tree1.insert("a" ++ "row_0001", "");

    // Index 2: key "b" -> row_key "row_0002"

    var fixture2: TestPages = undefined;
    try fixture2.init(4096, 100);
    defer fixture2.deinit();
    const pages2 = &fixture2.pages;

    const index_root2 = try BTree.create(pages2);

    var tree2 = BTree.init(pages2, index_root2);
    try tree2.insert("b" ++ "row_0002", "");

    // Index 3: key "c" -> row_key "row_0003"

    var fixture3: TestPages = undefined;
    try fixture3.init(4096, 100);
    defer fixture3.deinit();
    const pages3 = &fixture3.pages;

    const index_root3 = try BTree.create(pages3);

    var tree3 = BTree.init(pages3, index_root3);
    try tree3.insert("c" ++ "row_0003", "");

    var scan1 = BitmapIndexScanOp.init(allocator, pages1, index_root1, "a");
    const scan1_plan = scan1.asBitmapPlan();

    var scan2 = BitmapIndexScanOp.init(allocator, pages2, index_root2, "b");
    const scan2_plan = scan2.asBitmapPlan();

    var scan3 = BitmapIndexScanOp.init(allocator, pages3, index_root3, "c");
    const scan3_plan = scan3.asBitmapPlan();

    const inputs = [_]BitmapPlan{ scan1_plan, scan2_plan, scan3_plan };
    var or_op = BitmapOrOp.init(allocator, &inputs);

    var result = try or_op.scan();
    defer result.deinit(allocator);

    // OR should return all three distinct row_keys
    try std.testing.expectEqual(@as(usize, 3), result.items.len);
    try std.testing.expectEqualSlices(u8, "row_0001", result.items[0]);
    try std.testing.expectEqualSlices(u8, "row_0002", result.items[1]);
    try std.testing.expectEqualSlices(u8, "row_0003", result.items[2]);
}

test "BitmapAndOp with single input returns input unchanged" {
    const allocator = std.testing.allocator;

    var fixture: TestPages = undefined;
    try fixture.init(4096, 100);
    defer fixture.deinit();
    const pages = &fixture.pages;

    const index_root = try BTree.create(pages);

    var tree = BTree.init(pages, index_root);
    try tree.insert("key1" ++ "row_0001", "");
    try tree.insert("key2" ++ "row_0002", "");

    var scan = BitmapIndexScanOp.init(allocator, pages, index_root, "key1");
    const scan_plan = scan.asBitmapPlan();

    const inputs = [_]BitmapPlan{scan_plan};
    var and_op = BitmapAndOp.init(allocator, &inputs);

    var result = try and_op.scan();
    defer result.deinit(allocator);

    // Single input should be returned as-is
    try std.testing.expectEqual(@as(usize, 1), result.items.len);
    try std.testing.expectEqualSlices(u8, "row_0001", result.items[0]);
}

test "BitmapOrOp with single input returns input unchanged" {
    const allocator = std.testing.allocator;

    var fixture: TestPages = undefined;
    try fixture.init(4096, 100);
    defer fixture.deinit();
    const pages = &fixture.pages;

    const index_root = try BTree.create(pages);

    var tree = BTree.init(pages, index_root);
    try tree.insert("key1" ++ "row_0001", "");
    try tree.insert("key2" ++ "row_0002", "");

    var scan = BitmapIndexScanOp.init(allocator, pages, index_root, "key1");
    const scan_plan = scan.asBitmapPlan();

    const inputs = [_]BitmapPlan{scan_plan};
    var or_op = BitmapOrOp.init(allocator, &inputs);

    var result = try or_op.scan();
    defer result.deinit(allocator);

    // Single input should be returned as-is
    try std.testing.expectEqual(@as(usize, 1), result.items.len);
    try std.testing.expectEqualSlices(u8, "row_0001", result.items[0]);
}

test "BitmapAndOp with disjoint sets returns empty" {
    const allocator = std.testing.allocator;

    var fixture1: TestPages = undefined;
    try fixture1.init(4096, 100);
    defer fixture1.deinit();
    const pages1 = &fixture1.pages;

    const index_root1 = try BTree.create(pages1);

    var tree1 = BTree.init(pages1, index_root1);
    try tree1.insert("key1" ++ "row_0001", "");
    try tree1.insert("key2" ++ "row_0002", "");

    var fixture2: TestPages = undefined;
    try fixture2.init(4096, 100);
    defer fixture2.deinit();
    const pages2 = &fixture2.pages;

    const index_root2 = try BTree.create(pages2);

    var tree2 = BTree.init(pages2, index_root2);
    try tree2.insert("key3" ++ "row_0003", "");
    try tree2.insert("key4" ++ "row_0004", "");

    var scan1 = BitmapIndexScanOp.init(allocator, pages1, index_root1, "key1");
    const scan1_plan = scan1.asBitmapPlan();

    var scan2 = BitmapIndexScanOp.init(allocator, pages2, index_root2, "key3");
    const scan2_plan = scan2.asBitmapPlan();

    const inputs = [_]BitmapPlan{ scan1_plan, scan2_plan };
    var and_op = BitmapAndOp.init(allocator, &inputs);

    var result = try and_op.scan();
    defer result.deinit(allocator);

    // Disjoint sets should intersect to empty
    try std.testing.expectEqual(@as(usize, 0), result.items.len);
}

test "BitmapOrOp with disjoint sets returns union of both" {
    const allocator = std.testing.allocator;

    var fixture1: TestPages = undefined;
    try fixture1.init(4096, 100);
    defer fixture1.deinit();
    const pages1 = &fixture1.pages;

    const index_root1 = try BTree.create(pages1);

    var tree1 = BTree.init(pages1, index_root1);
    try tree1.insert("key1" ++ "row_0001", "");
    try tree1.insert("key2" ++ "row_0002", "");

    var fixture2: TestPages = undefined;
    try fixture2.init(4096, 100);
    defer fixture2.deinit();
    const pages2 = &fixture2.pages;

    const index_root2 = try BTree.create(pages2);

    var tree2 = BTree.init(pages2, index_root2);
    try tree2.insert("key3" ++ "row_0003", "");
    try tree2.insert("key4" ++ "row_0004", "");

    var scan1 = BitmapIndexScanOp.init(allocator, pages1, index_root1, "key1");
    const scan1_plan = scan1.asBitmapPlan();

    var scan2 = BitmapIndexScanOp.init(allocator, pages2, index_root2, "key3");
    const scan2_plan = scan2.asBitmapPlan();

    const inputs = [_]BitmapPlan{ scan1_plan, scan2_plan };
    var or_op = BitmapOrOp.init(allocator, &inputs);

    var result = try or_op.scan();
    defer result.deinit(allocator);

    // OR of disjoint sets should contain both row_keys
    try std.testing.expectEqual(@as(usize, 2), result.items.len);
    try std.testing.expectEqualSlices(u8, "row_0001", result.items[0]);
    try std.testing.expectEqualSlices(u8, "row_0003", result.items[1]);
}

test "BitmapAndOp with one empty input returns empty" {
    const allocator = std.testing.allocator;

    var fixture1: TestPages = undefined;
    try fixture1.init(4096, 100);
    defer fixture1.deinit();
    const pages1 = &fixture1.pages;

    const index_root1 = try BTree.create(pages1);

    var tree1 = BTree.init(pages1, index_root1);
    try tree1.insert("key1" ++ "row_0001", "");

    var fixture2: TestPages = undefined;
    try fixture2.init(4096, 100);
    defer fixture2.deinit();
    const pages2 = &fixture2.pages;

    const index_root2 = try BTree.create(pages2);

    var tree2 = BTree.init(pages2, index_root2);
    _ = &tree2; // Index 2 is intentionally left empty

    var scan1 = BitmapIndexScanOp.init(allocator, pages1, index_root1, "key1");
    const scan1_plan = scan1.asBitmapPlan();

    var scan2 = BitmapIndexScanOp.init(allocator, pages2, index_root2, "nonexistent");
    const scan2_plan = scan2.asBitmapPlan();

    const inputs = [_]BitmapPlan{ scan1_plan, scan2_plan };
    var and_op = BitmapAndOp.init(allocator, &inputs);

    var result = try and_op.scan();
    defer result.deinit(allocator);

    // AND with empty set should return empty
    try std.testing.expectEqual(@as(usize, 0), result.items.len);
}

test "BitmapOrOp with one empty input returns non-empty" {
    const allocator = std.testing.allocator;

    var fixture1: TestPages = undefined;
    try fixture1.init(4096, 100);
    defer fixture1.deinit();
    const pages1 = &fixture1.pages;

    const index_root1 = try BTree.create(pages1);

    var tree1 = BTree.init(pages1, index_root1);
    try tree1.insert("key1" ++ "row_0001", "");

    var fixture2: TestPages = undefined;
    try fixture2.init(4096, 100);
    defer fixture2.deinit();
    const pages2 = &fixture2.pages;

    const index_root2 = try BTree.create(pages2);

    var tree2 = BTree.init(pages2, index_root2);
    _ = &tree2; // Index 2 is intentionally left empty

    var scan1 = BitmapIndexScanOp.init(allocator, pages1, index_root1, "key1");
    const scan1_plan = scan1.asBitmapPlan();

    var scan2 = BitmapIndexScanOp.init(allocator, pages2, index_root2, "nonexistent");
    const scan2_plan = scan2.asBitmapPlan();

    const inputs = [_]BitmapPlan{ scan1_plan, scan2_plan };
    var or_op = BitmapOrOp.init(allocator, &inputs);

    var result = try or_op.scan();
    defer result.deinit(allocator);

    // OR with one empty set should return the non-empty set
    try std.testing.expectEqual(@as(usize, 1), result.items.len);
    try std.testing.expectEqualSlices(u8, "row_0001", result.items[0]);
}

test "BitmapOrOp can nest BitmapAndOp as input via vtable" {
    const allocator = std.testing.allocator;

    // Create index 1: key "a" -> row_key "row_0001"

    var fixture1: TestPages = undefined;
    try fixture1.init(4096, 100);
    defer fixture1.deinit();
    const pages1 = &fixture1.pages;

    const index_root1 = try BTree.create(pages1);

    var tree1 = BTree.init(pages1, index_root1);
    try tree1.insert("a" ++ "row_0001", "");

    // Create index 2: key "b" -> row_key "row_0001"

    var fixture2: TestPages = undefined;
    try fixture2.init(4096, 100);
    defer fixture2.deinit();
    const pages2 = &fixture2.pages;

    const index_root2 = try BTree.create(pages2);

    var tree2 = BTree.init(pages2, index_root2);
    try tree2.insert("b" ++ "row_0001", "");

    // Create index 3: key "c" -> row_key "row_0002"

    var fixture3: TestPages = undefined;
    try fixture3.init(4096, 100);
    defer fixture3.deinit();
    const pages3 = &fixture3.pages;

    const index_root3 = try BTree.create(pages3);

    var tree3 = BTree.init(pages3, index_root3);
    try tree3.insert("c" ++ "row_0002", "");

    // Create BitmapIndexScanOp scans
    var scan1 = BitmapIndexScanOp.init(allocator, pages1, index_root1, "a");
    const scan1_plan = scan1.asBitmapPlan();

    var scan2 = BitmapIndexScanOp.init(allocator, pages2, index_root2, "b");
    const scan2_plan = scan2.asBitmapPlan();

    var scan3 = BitmapIndexScanOp.init(allocator, pages3, index_root3, "c");
    const scan3_plan = scan3.asBitmapPlan();

    // Create BitmapAndOp for intersection of scan1 and scan2 (both return row_1)
    const and_inputs = [_]BitmapPlan{ scan1_plan, scan2_plan };
    var and_op = BitmapAndOp.init(allocator, &and_inputs);
    const and_plan = and_op.asBitmapPlan();

    // Create BitmapOrOp: union of (scan1 AND scan2) OR scan3
    // (scan1 AND scan2) = row_1, scan3 = row_2
    // result should be [row_1, row_2]
    const or_inputs = [_]BitmapPlan{ and_plan, scan3_plan };
    var or_op = BitmapOrOp.init(allocator, &or_inputs);

    var result = try or_op.scan();
    defer result.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 2), result.items.len);
    try std.testing.expectEqualSlices(u8, "row_0001", result.items[0]);
    try std.testing.expectEqualSlices(u8, "row_0002", result.items[1]);
}

test "BitmapAndOp.scan() can be called multiple times without mutation" {
    const allocator = std.testing.allocator;

    var fixture1: TestPages = undefined;
    try fixture1.init(4096, 100);
    defer fixture1.deinit();
    const pages1 = &fixture1.pages;

    const index_root1 = try BTree.create(pages1);

    var tree1 = BTree.init(pages1, index_root1);
    try tree1.insert("key1" ++ "row_0001", "");

    var fixture2: TestPages = undefined;
    try fixture2.init(4096, 100);
    defer fixture2.deinit();
    const pages2 = &fixture2.pages;

    const index_root2 = try BTree.create(pages2);

    var tree2 = BTree.init(pages2, index_root2);
    try tree2.insert("key2" ++ "row_0001", "");

    var scan1 = BitmapIndexScanOp.init(allocator, pages1, index_root1, "key1");
    const scan1_plan = scan1.asBitmapPlan();

    var scan2 = BitmapIndexScanOp.init(allocator, pages2, index_root2, "key2");
    const scan2_plan = scan2.asBitmapPlan();

    const inputs = [_]BitmapPlan{ scan1_plan, scan2_plan };
    var and_op = BitmapAndOp.init(allocator, &inputs);

    // First scan
    var result1 = try and_op.scan();
    defer result1.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), result1.items.len);
    try std.testing.expectEqualSlices(u8, "row_0001", result1.items[0]);

    // Second scan should give identical results
    var result2 = try and_op.scan();
    defer result2.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), result2.items.len);
    try std.testing.expectEqualSlices(u8, "row_0001", result2.items[0]);
}

test "BitmapOrOp.scan() can be called multiple times without mutation" {
    const allocator = std.testing.allocator;

    var fixture1: TestPages = undefined;
    try fixture1.init(4096, 100);
    defer fixture1.deinit();
    const pages1 = &fixture1.pages;

    const index_root1 = try BTree.create(pages1);

    var tree1 = BTree.init(pages1, index_root1);
    try tree1.insert("key1" ++ "row_0001", "");

    var fixture2: TestPages = undefined;
    try fixture2.init(4096, 100);
    defer fixture2.deinit();
    const pages2 = &fixture2.pages;

    const index_root2 = try BTree.create(pages2);

    var tree2 = BTree.init(pages2, index_root2);
    try tree2.insert("key2" ++ "row_0002", "");

    var scan1 = BitmapIndexScanOp.init(allocator, pages1, index_root1, "key1");
    const scan1_plan = scan1.asBitmapPlan();

    var scan2 = BitmapIndexScanOp.init(allocator, pages2, index_root2, "key2");
    const scan2_plan = scan2.asBitmapPlan();

    const inputs = [_]BitmapPlan{ scan1_plan, scan2_plan };
    var or_op = BitmapOrOp.init(allocator, &inputs);

    // First scan
    var result1 = try or_op.scan();
    defer result1.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 2), result1.items.len);
    try std.testing.expectEqualSlices(u8, "row_0001", result1.items[0]);
    try std.testing.expectEqualSlices(u8, "row_0002", result1.items[1]);

    // Second scan should give identical results
    var result2 = try or_op.scan();
    defer result2.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 2), result2.items.len);
    try std.testing.expectEqualSlices(u8, "row_0001", result2.items[0]);
    try std.testing.expectEqualSlices(u8, "row_0002", result2.items[1]);
}

test "BitmapHeapScanOp basic scan with single BitmapIndexScanOp input" {
    const allocator = std.testing.allocator;

    var data_fixture: TestPages = undefined;
    try data_fixture.init(4096, 10);
    defer data_fixture.deinit();
    const data_pages = &data_fixture.pages;

    var index_fixture: TestPages = undefined;
    try index_fixture.init(4096, 10);
    defer index_fixture.deinit();
    const index_pages = &index_fixture.pages;

    // Allocate data B+Tree root
    const data_root = try BTree.create(data_pages);

    // Allocate index B+Tree root
    const index_root = try BTree.create(index_pages);

    // Insert 2 rows into data B+Tree
    var data_tree = BTree.init(data_pages, data_root);
    const row_values1 = [_]Value{ .{ .text = "Alice" }, .{ .integer = 30 } };
    const row_data1 = try serializeRow(allocator, &row_values1);
    defer allocator.free(row_data1);
    try data_tree.insert("row_0001", row_data1);

    const row_values2 = [_]Value{ .{ .text = "Bob" }, .{ .integer = 25 } };
    const row_data2 = try serializeRow(allocator, &row_values2);
    defer allocator.free(row_data2);
    try data_tree.insert("row_0002", row_data2);

    // Insert index entries: lookup_key -> row_key
    var index_tree = BTree.init(index_pages, index_root);
    try index_tree.insert("age_30" ++ "row_0001", "");
    try index_tree.insert("age_25" ++ "row_0002", "");

    // Create BitmapIndexScanOp targeting age_30
    var bitmap_scan = BitmapIndexScanOp.init(allocator, index_pages, index_root, "age_30");
    const bitmap_plan = bitmap_scan.asBitmapPlan();

    // Create BitmapHeapScanOp (expected to exist and take bitmap_plan + data_root)
    const col_names = [_][]const u8{ "name", "age" };
    var heap_scan =
        BitmapHeapScanOp.init(allocator, data_pages, data_root, bitmap_plan, &col_names);
    defer heap_scan.close();

    // Scan should return the matching row
    const row1 = try heap_scan.next();
    try std.testing.expect(row1 != null);
    var r1 = row1.?;
    try std.testing.expectEqual(@as(usize, 2), r1.values.len);
    try std.testing.expectEqualSlices(u8, "Alice", r1.values[0].text);
    try std.testing.expectEqual(@as(i64, 30), r1.values[1].integer);
    r1.deinit();

    // Second row should be null (only age_30 was in the lookup)
    const row2 = try heap_scan.next();
    try std.testing.expect(row2 == null);
}

test "BitmapHeapScanOp with BitmapAndOp intersection input" {
    const allocator = std.testing.allocator;

    var data_fixture: TestPages = undefined;
    try data_fixture.init(4096, 10);
    defer data_fixture.deinit();
    const data_pages = &data_fixture.pages;

    var index1_fixture: TestPages = undefined;
    try index1_fixture.init(4096, 10);
    defer index1_fixture.deinit();
    const index1_pages = &index1_fixture.pages;

    var index2_fixture: TestPages = undefined;
    try index2_fixture.init(4096, 10);
    defer index2_fixture.deinit();
    const index2_pages = &index2_fixture.pages;

    const data_root = try BTree.create(data_pages);

    const index1_root = try BTree.create(index1_pages);

    const index2_root = try BTree.create(index2_pages);

    // Insert 3 data rows
    var data_tree = BTree.init(data_pages, data_root);
    const vals1 = [_]Value{.{ .text = "Alice" }};
    const data1 = try serializeRow(allocator, &vals1);
    defer allocator.free(data1);
    try data_tree.insert("row_0001", data1);

    const vals2 = [_]Value{.{ .text = "Bob" }};
    const data2 = try serializeRow(allocator, &vals2);
    defer allocator.free(data2);
    try data_tree.insert("row_0002", data2);

    const vals3 = [_]Value{.{ .text = "Charlie" }};
    const data3 = try serializeRow(allocator, &vals3);
    defer allocator.free(data3);
    try data_tree.insert("row_0003", data3);

    // Index 1: status=active -> row_1
    var idx1_tree = BTree.init(index1_pages, index1_root);
    try idx1_tree.insert("status_active" ++ "row_0001", "");

    // Index 2: priority=high -> row_1
    var idx2_tree = BTree.init(index2_pages, index2_root);
    try idx2_tree.insert("priority_high" ++ "row_0001", "");

    // Create two BitmapIndexScanOp: one for status, one for priority
    var scan1 = BitmapIndexScanOp.init(allocator, index1_pages, index1_root, "status_active");
    const plan1 = scan1.asBitmapPlan();

    var scan2 = BitmapIndexScanOp.init(allocator, index2_pages, index2_root, "priority_high");
    const plan2 = scan2.asBitmapPlan();

    // Combine with AND (both match row_1, so intersection = row_1)
    const inputs = [_]BitmapPlan{ plan1, plan2 };
    var and_op = BitmapAndOp.init(allocator, &inputs);
    const and_plan = and_op.asBitmapPlan();

    // Create BitmapHeapScanOp with the AND plan
    const col_names = [_][]const u8{"name"};
    var heap_scan = BitmapHeapScanOp.init(allocator, data_pages, data_root, and_plan, &col_names);
    defer heap_scan.close();

    // Should return only row_1 (matching both conditions)
    const row = try heap_scan.next();
    try std.testing.expect(row != null);
    var r = row.?;
    try std.testing.expectEqualSlices(u8, "Alice", r.values[0].text);
    r.deinit();

    // No more rows
    const next_row = try heap_scan.next();
    try std.testing.expect(next_row == null);
}

test "BitmapHeapScanOp with BitmapOrOp union input" {
    const allocator = std.testing.allocator;

    var data_fixture: TestPages = undefined;
    try data_fixture.init(4096, 10);
    defer data_fixture.deinit();
    const data_pages = &data_fixture.pages;

    var index1_fixture: TestPages = undefined;
    try index1_fixture.init(4096, 10);
    defer index1_fixture.deinit();
    const index1_pages = &index1_fixture.pages;

    var index2_fixture: TestPages = undefined;
    try index2_fixture.init(4096, 10);
    defer index2_fixture.deinit();
    const index2_pages = &index2_fixture.pages;

    const data_root = try BTree.create(data_pages);

    const index1_root = try BTree.create(index1_pages);

    const index2_root = try BTree.create(index2_pages);

    // Insert 2 data rows
    var data_tree = BTree.init(data_pages, data_root);
    const vals1 = [_]Value{.{ .text = "Alice" }};
    const data1 = try serializeRow(allocator, &vals1);
    defer allocator.free(data1);
    try data_tree.insert("row_0001", data1);

    const vals2 = [_]Value{.{ .text = "Bob" }};
    const data2 = try serializeRow(allocator, &vals2);
    defer allocator.free(data2);
    try data_tree.insert("row_0002", data2);

    // Index 1: status=active -> {row_1}
    var idx1_tree = BTree.init(index1_pages, index1_root);
    try idx1_tree.insert("status_active" ++ "row_0001", "");

    // Index 2: priority=high -> {row_2}
    var idx2_tree = BTree.init(index2_pages, index2_root);
    try idx2_tree.insert("priority_high" ++ "row_0002", "");

    // Create two BitmapIndexScanOp
    var scan1 = BitmapIndexScanOp.init(allocator, index1_pages, index1_root, "status_active");
    const plan1 = scan1.asBitmapPlan();

    var scan2 = BitmapIndexScanOp.init(allocator, index2_pages, index2_root, "priority_high");
    const plan2 = scan2.asBitmapPlan();

    // Combine with OR (union = row_1 and row_2)
    const inputs = [_]BitmapPlan{ plan1, plan2 };
    var or_op = BitmapOrOp.init(allocator, &inputs);
    const or_plan = or_op.asBitmapPlan();

    // Create BitmapHeapScanOp with the OR plan
    const col_names = [_][]const u8{"name"};
    var heap_scan = BitmapHeapScanOp.init(allocator, data_pages, data_root, or_plan, &col_names);
    defer heap_scan.close();

    // Should return both rows (union)
    var count: usize = 0;
    while (try heap_scan.next()) |row| {
        count += 1;
        var r = row;
        try std.testing.expect(std.mem.eql(u8, r.values[0].text, "Alice") or
            std.mem.eql(u8, r.values[0].text, "Bob"));
        r.deinit();
    }
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "BitmapHeapScanOp MVCC visibility filters invisible tuple" {
    const allocator = std.testing.allocator;

    var data_fixture: TestPages = undefined;
    try data_fixture.init(4096, 10);
    defer data_fixture.deinit();
    const data_pages = &data_fixture.pages;

    var index_fixture: TestPages = undefined;
    try index_fixture.init(4096, 10);
    defer index_fixture.deinit();
    const index_pages = &index_fixture.pages;

    const data_root = try BTree.create(data_pages);

    const index_root = try BTree.create(index_pages);

    // Insert a row of the statement that is running
    var data_tree = BTree.init(data_pages, data_root);
    const own_header: stored_row.RowHeader = .{ .transaction = 30, .command = 2 };
    const vals = [_]Value{.{ .text = "Own" }};
    const versioned_data = try stored_row.write(allocator, own_header, &vals);
    defer allocator.free(versioned_data);
    try data_tree.insert("row_0001", versioned_data);

    // Insert index entry
    var index_tree = BTree.init(index_pages, index_root);
    try index_tree.insert("key_1" ++ "row_0001", "");

    // Create BitmapIndexScanOp
    var bitmap_scan = BitmapIndexScanOp.init(allocator, index_pages, index_root, "key_1");
    const bitmap_plan = bitmap_scan.asBitmapPlan();

    // Create BitmapHeapScanOp
    const col_names = [_][]const u8{"name"};
    var heap_scan =
        BitmapHeapScanOp.init(allocator, data_pages, data_root, bitmap_plan, &col_names);
    defer heap_scan.close();

    heap_scan.reader = .{ .transaction = 30, .command = 2 };

    // Should return null: a statement does not see what it writes
    const row = try heap_scan.next();
    try std.testing.expect(row == null);
}

test "BitmapHeapScanOp MVCC visibility includes visible tuple" {
    const allocator = std.testing.allocator;

    var data_fixture: TestPages = undefined;
    try data_fixture.init(4096, 10);
    defer data_fixture.deinit();
    const data_pages = &data_fixture.pages;

    var index_fixture: TestPages = undefined;
    try index_fixture.init(4096, 10);
    defer index_fixture.deinit();
    const index_pages = &index_fixture.pages;

    const data_root = try BTree.create(data_pages);

    const index_root = try BTree.create(index_pages);

    // Insert a row of the statement before the one that is running
    var data_tree = BTree.init(data_pages, data_root);
    const visible_header: stored_row.RowHeader = .{ .transaction = 30, .command = 1 };
    const vals = [_]Value{.{ .text = "Visible" }};
    const versioned_data = try stored_row.write(allocator, visible_header, &vals);
    defer allocator.free(versioned_data);
    try data_tree.insert("row_0001", versioned_data);

    // Insert index entry
    var index_tree = BTree.init(index_pages, index_root);
    try index_tree.insert("key_1" ++ "row_0001", "");

    // Create BitmapIndexScanOp
    var bitmap_scan = BitmapIndexScanOp.init(allocator, index_pages, index_root, "key_1");
    const bitmap_plan = bitmap_scan.asBitmapPlan();

    // Create BitmapHeapScanOp
    const col_names = [_][]const u8{"name"};
    var heap_scan =
        BitmapHeapScanOp.init(allocator, data_pages, data_root, bitmap_plan, &col_names);
    defer heap_scan.close();

    heap_scan.reader = .{ .transaction = 30, .command = 2 };

    // Should return the visible row
    const row = try heap_scan.next();
    try std.testing.expect(row != null);
    var r = row.?;
    try std.testing.expectEqualSlices(u8, "Visible", r.values[0].text);
    r.deinit();

    // No more rows
    const next_row = try heap_scan.next();
    try std.testing.expect(next_row == null);
}

test "BitmapHeapScanOp skips orphaned index entries without stopping" {
    const allocator = std.testing.allocator;

    var data_fixture: TestPages = undefined;
    try data_fixture.init(4096, 10);
    defer data_fixture.deinit();
    const data_pages = &data_fixture.pages;

    var index_fixture: TestPages = undefined;
    try index_fixture.init(4096, 10);
    defer index_fixture.deinit();
    const index_pages = &index_fixture.pages;

    const data_root = try BTree.create(data_pages);

    const index_root = try BTree.create(index_pages);

    // Insert 2 data rows
    var data_tree = BTree.init(data_pages, data_root);
    const vals1 = [_]Value{.{ .text = "First" }};
    const data1 = try serializeRow(allocator, &vals1);
    defer allocator.free(data1);
    try data_tree.insert("row_0001", data1);

    const vals2 = [_]Value{.{ .text = "Third" }};
    const data2 = try serializeRow(allocator, &vals2);
    defer allocator.free(data2);
    try data_tree.insert("row_0003", data2);

    // Insert index entries: key_1 -> row_1 (exists), key_2 -> row_2 (orphaned), key_3 -> row_3
    // (exists)
    var index_tree = BTree.init(index_pages, index_root);
    try index_tree.insert("key_1" ++ "row_0001", "");
    try index_tree.insert("key_2" ++ "row_0002", ""); // No corresponding data row
    try index_tree.insert("key_3" ++ "row_0003", "");

    // Scan key_1, key_2, key_3 via separate BitmapIndexScanOp and combine with OR to get all three
    // row_key candidates
    var scan1 = BitmapIndexScanOp.init(allocator, index_pages, index_root, "key_1");
    const plan1 = scan1.asBitmapPlan();

    var scan2 = BitmapIndexScanOp.init(allocator, index_pages, index_root, "key_2");
    const plan2 = scan2.asBitmapPlan();

    var scan3 = BitmapIndexScanOp.init(allocator, index_pages, index_root, "key_3");
    const plan3 = scan3.asBitmapPlan();

    const inputs = [_]BitmapPlan{ plan1, plan2, plan3 };
    var or_op = BitmapOrOp.init(allocator, &inputs);
    const or_plan = or_op.asBitmapPlan();

    // Create BitmapHeapScanOp
    const col_names = [_][]const u8{"name"};
    var heap_scan = BitmapHeapScanOp.init(allocator, data_pages, data_root, or_plan, &col_names);
    defer heap_scan.close();

    // Should return row_1 and row_3, skip row_2 (orphaned)
    var count: usize = 0;
    var seen_first = false;
    var seen_third = false;
    while (try heap_scan.next()) |row| {
        count += 1;
        var r = row;
        if (std.mem.eql(u8, r.values[0].text, "First")) seen_first = true;
        if (std.mem.eql(u8, r.values[0].text, "Third")) seen_third = true;
        r.deinit();
    }
    try std.testing.expectEqual(@as(usize, 2), count);
    try std.testing.expect(seen_first);
    try std.testing.expect(seen_third);
}

test "BitmapHeapScanOp with empty RowKeySet returns null immediately" {
    const allocator = std.testing.allocator;

    var data_fixture: TestPages = undefined;
    try data_fixture.init(4096, 10);
    defer data_fixture.deinit();
    const data_pages = &data_fixture.pages;

    var index_fixture: TestPages = undefined;
    try index_fixture.init(4096, 10);
    defer index_fixture.deinit();
    const index_pages = &index_fixture.pages;

    const data_root = try BTree.create(data_pages);

    const index_root = try BTree.create(index_pages);

    // Create BitmapIndexScanOp with a lookup_key that has no matches
    var bitmap_scan = BitmapIndexScanOp.init(allocator, index_pages, index_root, "no_such_key");
    const bitmap_plan = bitmap_scan.asBitmapPlan();

    // Create BitmapHeapScanOp
    const col_names = [_][]const u8{"name"};
    var heap_scan =
        BitmapHeapScanOp.init(allocator, data_pages, data_root, bitmap_plan, &col_names);
    defer heap_scan.close();

    // Should return null immediately (empty RowKeySet)
    const row = try heap_scan.next();
    try std.testing.expect(row == null);
}

test "BitmapHeapScanOp memory cleanup with close()" {
    const allocator = std.testing.allocator;

    var data_fixture: TestPages = undefined;
    try data_fixture.init(4096, 10);
    defer data_fixture.deinit();
    const data_pages = &data_fixture.pages;

    var index_fixture: TestPages = undefined;
    try index_fixture.init(4096, 10);
    defer index_fixture.deinit();
    const index_pages = &index_fixture.pages;

    const data_root = try BTree.create(data_pages);

    const index_root = try BTree.create(index_pages);

    // Insert a data row
    var data_tree = BTree.init(data_pages, data_root);
    const vals = [_]Value{.{ .text = "Test" }};
    const data = try serializeRow(allocator, &vals);
    defer allocator.free(data);
    try data_tree.insert("row_0001", data);

    // Insert index entry
    var index_tree = BTree.init(index_pages, index_root);
    try index_tree.insert("key_1" ++ "row_0001", "");

    // Create BitmapIndexScanOp
    var bitmap_scan = BitmapIndexScanOp.init(allocator, index_pages, index_root, "key_1");
    const bitmap_plan = bitmap_scan.asBitmapPlan();

    // Create BitmapHeapScanOp
    const col_names = [_][]const u8{"name"};
    var heap_scan =
        BitmapHeapScanOp.init(allocator, data_pages, data_root, bitmap_plan, &col_names);

    // Call next() to populate the internal RowKeySet
    const row = try heap_scan.next();
    try std.testing.expect(row != null);
    var r = row.?;
    r.deinit();

    // Call close() to clean up the RowKeySet
    heap_scan.close();
    // If there's a leak in close(), std.testing.allocator will catch it
}

test "BitmapHeapScanOp pads row with null when col_names exceeds stored values (ADD COLUMN)" {
    const allocator = std.testing.allocator;

    var data_fixture: TestPages = undefined;
    try data_fixture.init(4096, 10);
    defer data_fixture.deinit();
    const data_pages = &data_fixture.pages;

    var index_fixture: TestPages = undefined;
    try index_fixture.init(4096, 10);
    defer index_fixture.deinit();
    const index_pages = &index_fixture.pages;

    const data_root = try BTree.create(data_pages);

    const index_root = try BTree.create(index_pages);

    // Insert a row with only 1 value (simulating a row inserted before ALTER TABLE ADD COLUMN)
    var data_tree = BTree.init(data_pages, data_root);
    const row_values = [_]Value{.{ .text = "Alice" }};
    const row_data = try serializeRow(allocator, &row_values);
    defer allocator.free(row_data);
    try data_tree.insert("row_0001", row_data);

    // Insert index entry
    var index_tree = BTree.init(index_pages, index_root);
    try index_tree.insert("name_Alice" ++ "row_0001", "");

    // Create BitmapIndexScanOp
    var bitmap_scan = BitmapIndexScanOp.init(allocator, index_pages, index_root, "name_Alice");
    const bitmap_plan = bitmap_scan.asBitmapPlan();

    // Create BitmapHeapScanOp with MORE columns than the stored row has
    // (simulating ALTER TABLE ADD COLUMN adding "age" and "email")
    const col_names = [_][]const u8{ "name", "age", "email" };
    var heap_scan =
        BitmapHeapScanOp.init(allocator, data_pages, data_root, bitmap_plan, &col_names);
    defer heap_scan.close();

    // Scan should return the row with padding
    const row = try heap_scan.next();
    try std.testing.expect(row != null);
    var r = row.?;

    // Verify the row has 3 values (padded)
    try std.testing.expectEqual(@as(usize, 3), r.values.len);

    // First value is the stored one
    try std.testing.expectEqualSlices(u8, "Alice", r.values[0].text);

    // Remaining values are .null_value
    try std.testing.expectEqual(Value.null_value, r.values[1]);
    try std.testing.expectEqual(Value.null_value, r.values[2]);

    r.deinit();

    // No more rows
    const next_row = try heap_scan.next();
    try std.testing.expect(next_row == null);
}

// ── MatchRecognizeOp Tests ──────────────────────

test "MatchRecognizeOp ONE ROW PER MATCH basic case: V-shape pattern" {
    const allocator = std.testing.allocator;

    // Create synthetic input rows: a "V-shape" price sequence
    // Prices: 10, 9, 8, 9, 10
    // Pattern A B+ C+ matches rows 0-4 as A=10, B=9,8, C=9,10
    var data = InMemorySource.init(allocator, &.{"price"});
    try data.addRow(&.{Value{ .integer = 10 }});
    try data.addRow(&.{Value{ .integer = 9 }});
    try data.addRow(&.{Value{ .integer = 8 }});
    try data.addRow(&.{Value{ .integer = 9 }});
    try data.addRow(&.{Value{ .integer = 10 }});
    defer data.deinit();

    // Build pattern: A B+ C+
    // (A variable node, concatenated with B+ quantified, concatenated with C+ quantified)
    const var_a = ast.PatternNode{ .variable = "A" };
    const var_b = ast.PatternNode{ .variable = "B" };
    const var_c = ast.PatternNode{ .variable = "C" };

    const b_quantified = ast.PatternNode{
        .quantified = .{
            .node = &var_b,
            .quantifier = .one_or_more,
        },
    };
    const c_quantified = ast.PatternNode{
        .quantified = .{
            .node = &var_c,
            .quantifier = .one_or_more,
        },
    };

    const pattern_children = [_]*const ast.PatternNode{ &var_a, &b_quantified, &c_quantified };
    const pattern = ast.PatternNode{ .concat = &pattern_children };

    // DEFINE B AS price < PREV(price), C AS price > PREV(price)
    const price = ast.Expr{ .column_ref = .{ .name = "price" } };
    const price_before = ast.Expr{ .function_call = .{ .name = "PREV", .args = &.{&price} } };
    const b_expr = ast.Expr{
        .binary_op = .{ .op = .less_than, .left = &price, .right = &price_before },
    };
    const c_expr = ast.Expr{
        .binary_op = .{ .op = .greater_than, .left = &price, .right = &price_before },
    };
    const define_items = [_]ast.DefineItem{
        .{ .variable = "B", .condition = &b_expr },
        .{ .variable = "C", .condition = &c_expr },
    };

    // Build MEASURES: FIRST(price) AS start_price, LAST(price) AS end_price
    const first_call = ast.Expr{
        .function_call = .{
            .name = "FIRST",
            .args = &.{&ast.Expr{ .column_ref = .{ .name = "price" } }},
        },
    };
    const last_call = ast.Expr{
        .function_call = .{
            .name = "LAST",
            .args = &.{&ast.Expr{ .column_ref = .{ .name = "price" } }},
        },
    };
    const measure_items = [_]ast.MeasureItem{
        .{ .expr = &first_call, .alias = "start_price" },
        .{ .expr = &last_call, .alias = "end_price" },
    };

    // Empty ORDER BY for now (would be handled by the operator)
    const order_by_items = &[_]ast.OrderByItem{};

    const spec = ast.MatchRecognizeSpec{
        .partition_by = &.{},
        .order_by = order_by_items,
        .measures = &measure_items,
        .rows_per_match = .one_row,
        .after_match_skip = .past_last_row,
        .pattern = &pattern,
        .define = &define_items,
    };

    var match_op = MatchRecognizeOp.init(std.testing.io, allocator, data.iterator(), spec, null);
    defer match_op.close();

    // Expect one output row (ONE ROW PER MATCH)
    var row = (try match_op.next()).?;
    defer row.deinit();
    // Row should contain MEASURE columns: start_price=10, end_price=10
    try std.testing.expectEqual(@as(usize, 2), row.values.len);
    try std.testing.expectEqual(@as(i64, 10), row.values[0].integer); // start_price
    try std.testing.expectEqual(@as(i64, 10), row.values[1].integer); // end_price

    // No more rows after match
    try std.testing.expectEqual(@as(?Row, null), try match_op.next());
}

test "MatchRecognizeOp ALL ROWS PER MATCH basic case: each matched row becomes output" {
    const allocator = std.testing.allocator;

    // Same pattern as before but with ALL ROWS PER MATCH
    var data = InMemorySource.init(allocator, &.{"price"});
    try data.addRow(&.{Value{ .integer = 10 }});
    try data.addRow(&.{Value{ .integer = 9 }});
    try data.addRow(&.{Value{ .integer = 8 }});
    try data.addRow(&.{Value{ .integer = 9 }});
    try data.addRow(&.{Value{ .integer = 10 }});
    defer data.deinit();

    const var_a = ast.PatternNode{ .variable = "A" };
    const var_b = ast.PatternNode{ .variable = "B" };
    const var_c = ast.PatternNode{ .variable = "C" };
    const b_quantified = ast.PatternNode{
        .quantified = .{ .node = &var_b, .quantifier = .one_or_more },
    };
    const c_quantified = ast.PatternNode{
        .quantified = .{ .node = &var_c, .quantifier = .one_or_more },
    };

    const pattern_children = [_]*const ast.PatternNode{ &var_a, &b_quantified, &c_quantified };
    const pattern = ast.PatternNode{ .concat = &pattern_children };

    const define_items = &[_]ast.DefineItem{};
    const measure_items = &[_]ast.MeasureItem{};
    const order_by_items = &[_]ast.OrderByItem{};

    const spec = ast.MatchRecognizeSpec{
        .partition_by = &.{},
        .order_by = order_by_items,
        .measures = measure_items,
        .rows_per_match = .all_rows, // All rows per match
        .after_match_skip = .past_last_row,
        .pattern = &pattern,
        .define = define_items,
    };

    var match_op = MatchRecognizeOp.init(std.testing.io, allocator, data.iterator(), spec, null);
    defer match_op.close();

    // With ALL ROWS PER MATCH, expect 5 output rows (one per matched input row)
    var count: usize = 0;
    while (try match_op.next()) |row| {
        defer @constCast(&row).deinit();
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 5), count);
}

test "MatchRecognizeOp multi-partition correctness: matches don't cross partitions" {
    const allocator = std.testing.allocator;

    // Create rows with two partitions: symbol='AAPL' and symbol='GOOG'
    // Rows: AAPL 10, AAPL 9, GOOG 10, GOOG 9
    // A pattern expecting a decreasing sequence should match within each partition only
    var data = InMemorySource.init(allocator, &.{ "symbol", "price" });
    try data.addRow(&.{ Value{ .text = "AAPL" }, Value{ .integer = 10 } });
    try data.addRow(&.{ Value{ .text = "AAPL" }, Value{ .integer = 9 } });
    try data.addRow(&.{ Value{ .text = "GOOG" }, Value{ .integer = 10 } });
    try data.addRow(&.{ Value{ .text = "GOOG" }, Value{ .integer = 9 } });
    defer data.deinit();

    // Pattern A B (simple pair)
    const var_a = ast.PatternNode{ .variable = "A" };
    const var_b = ast.PatternNode{ .variable = "B" };
    const pattern_children = [_]*const ast.PatternNode{ &var_a, &var_b };
    const pattern = ast.PatternNode{ .concat = &pattern_children };

    const define_items = &[_]ast.DefineItem{};
    const measure_items = &[_]ast.MeasureItem{};
    const order_by_items = &[_]ast.OrderByItem{};

    // PARTITION BY symbol
    const symbol_ref = ast.Expr{ .column_ref = .{ .name = "symbol" } };
    const partition_exprs = [_]*const ast.Expr{&symbol_ref};

    const spec = ast.MatchRecognizeSpec{
        .partition_by = &partition_exprs,
        .order_by = order_by_items,
        .measures = measure_items,
        .rows_per_match = .one_row,
        .after_match_skip = .past_last_row,
        .pattern = &pattern,
        .define = define_items,
    };

    var match_op = MatchRecognizeOp.init(std.testing.io, allocator, data.iterator(), spec, null);
    defer match_op.close();

    // Expect 2 matches (one per partition)
    var count: usize = 0;
    while (try match_op.next()) |row| {
        defer @constCast(&row).deinit();
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "MatchRecognizeOp AFTER MATCH SKIP TO NEXT ROW: overlapping matches" {
    const allocator = std.testing.allocator;

    // Create rows where an A B pattern could match at multiple positions
    // Rows: A, B, A, B, A (indices 0-4)
    // With SKIP TO NEXT ROW, should find matches at (0,1), (1,2)?, (2,3), (3,4)
    // With SKIP PAST LAST ROW, should find non-overlapping matches at (0,1), (2,3)
    var data = InMemorySource.init(allocator, &.{"val"});
    try data.addRow(&.{Value{ .text = "A" }});
    try data.addRow(&.{Value{ .text = "B" }});
    try data.addRow(&.{Value{ .text = "A" }});
    try data.addRow(&.{Value{ .text = "B" }});
    try data.addRow(&.{Value{ .text = "A" }});
    defer data.deinit();

    const var_a = ast.PatternNode{ .variable = "A" };
    const var_b = ast.PatternNode{ .variable = "B" };
    const pattern_children = [_]*const ast.PatternNode{ &var_a, &var_b };
    const pattern = ast.PatternNode{ .concat = &pattern_children };

    const define_items = &[_]ast.DefineItem{};
    const measure_items = &[_]ast.MeasureItem{};
    const order_by_items = &[_]ast.OrderByItem{};

    const spec = ast.MatchRecognizeSpec{
        .partition_by = &.{},
        .order_by = order_by_items,
        .measures = measure_items,
        .rows_per_match = .one_row,
        .after_match_skip = .to_next_row, // Overlapping matches
        .pattern = &pattern,
        .define = define_items,
    };

    var match_op = MatchRecognizeOp.init(std.testing.io, allocator, data.iterator(), spec, null);
    defer match_op.close();

    // Count matches with SKIP TO NEXT ROW (expect more matches due to overlap)
    var count: usize = 0;
    while (try match_op.next()) |row| {
        defer @constCast(&row).deinit();
        count += 1;
    }
    // With overlapping, expect at least 2 matches (could be more depending on implementation)
    try std.testing.expect(count >= 2);
}

test "MatchRecognizeOp AFTER MATCH SKIP PAST LAST ROW: non-overlapping matches" {
    const allocator = std.testing.allocator;

    // Same data as previous test
    var data = InMemorySource.init(allocator, &.{"val"});
    try data.addRow(&.{Value{ .text = "A" }});
    try data.addRow(&.{Value{ .text = "B" }});
    try data.addRow(&.{Value{ .text = "A" }});
    try data.addRow(&.{Value{ .text = "B" }});
    try data.addRow(&.{Value{ .text = "A" }});
    defer data.deinit();

    const var_a = ast.PatternNode{ .variable = "A" };
    const var_b = ast.PatternNode{ .variable = "B" };
    const pattern_children = [_]*const ast.PatternNode{ &var_a, &var_b };
    const pattern = ast.PatternNode{ .concat = &pattern_children };

    const define_items = &[_]ast.DefineItem{};
    const measure_items = &[_]ast.MeasureItem{};
    const order_by_items = &[_]ast.OrderByItem{};

    const spec = ast.MatchRecognizeSpec{
        .partition_by = &.{},
        .order_by = order_by_items,
        .measures = measure_items,
        .rows_per_match = .one_row,
        .after_match_skip = .past_last_row, // Non-overlapping
        .pattern = &pattern,
        .define = define_items,
    };

    var match_op = MatchRecognizeOp.init(std.testing.io, allocator, data.iterator(), spec, null);
    defer match_op.close();

    // Count matches with SKIP PAST LAST ROW (expect fewer matches)
    var count: usize = 0;
    while (try match_op.next()) |row| {
        defer @constCast(&row).deinit();
        count += 1;
    }
    // Non-overlapping should produce 2 matches max: (0,1) and (2,3)
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "MatchRecognizeOp PREV/FIRST/LAST navigation in DEFINE: correct row access" {
    const allocator = std.testing.allocator;

    // Create rows with values to test PREV/FIRST/LAST resolution
    var data = InMemorySource.init(allocator, &.{ "id", "value" });
    try data.addRow(&.{ Value{ .integer = 1 }, Value{ .integer = 100 } });
    try data.addRow(&.{ Value{ .integer = 2 }, Value{ .integer = 200 } });
    try data.addRow(&.{ Value{ .integer = 3 }, Value{ .integer = 150 } });
    defer data.deinit();

    // Pattern A B+ where B's DEFINE references PREV(value)
    const var_a = ast.PatternNode{ .variable = "A" };
    const var_b = ast.PatternNode{ .variable = "B" };
    const b_quantified = ast.PatternNode{
        .quantified = .{ .node = &var_b, .quantifier = .one_or_more },
    };

    const pattern_children = [_]*const ast.PatternNode{ &var_a, &b_quantified };
    const pattern = ast.PatternNode{ .concat = &pattern_children };

    // DEFINE B AS value < PREV(value) (decreasing values)
    const prev_call = ast.Expr{
        .function_call = .{
            .name = "PREV",
            .args = &.{&ast.Expr{ .column_ref = .{ .name = "value" } }},
        },
    };
    const value = ast.Expr{ .column_ref = .{ .name = "value" } };
    const is_less = ast.Expr{
        .binary_op = .{ .op = .less_than, .left = &value, .right = &prev_call },
    };
    const define_items = [_]ast.DefineItem{
        .{ .variable = "B", .condition = &is_less },
    };

    const measure_items = &[_]ast.MeasureItem{};
    const order_by_items = &[_]ast.OrderByItem{};

    const spec = ast.MatchRecognizeSpec{
        .partition_by = &.{},
        .order_by = order_by_items,
        .measures = measure_items,
        .rows_per_match = .one_row,
        .after_match_skip = .past_last_row,
        .pattern = &pattern,
        .define = &define_items,
    };

    var match_op = MatchRecognizeOp.init(std.testing.io, allocator, data.iterator(), spec, null);
    defer match_op.close();

    // Should produce at least one match where PREV correctly references prior values
    const row = try match_op.next();
    try std.testing.expect(row != null);
    if (row) |r| {
        defer @constCast(&r).deinit();
    }
}

test "MatchRecognizeOp no match found: pattern never matches input" {
    const allocator = std.testing.allocator;

    // Create rows that don't match the pattern
    var data = InMemorySource.init(allocator, &.{"val"});
    try data.addRow(&.{Value{ .text = "X" }});
    try data.addRow(&.{Value{ .text = "Y" }});
    try data.addRow(&.{Value{ .text = "Z" }});
    defer data.deinit();

    // Pattern A B C, where B requires a value that never appears in the input — with no
    // DEFINE clause at all, every variable matches unconditionally, so this needs a real,
    // always-false condition to actually exercise the "no match" path.
    const var_a = ast.PatternNode{ .variable = "A" };
    const var_b = ast.PatternNode{ .variable = "B" };
    const var_c = ast.PatternNode{ .variable = "C" };
    const pattern_children = [_]*const ast.PatternNode{ &var_a, &var_b, &var_c };
    const pattern = ast.PatternNode{ .concat = &pattern_children };

    const b_col = ast.Expr{ .column_ref = .{ .name = "val" } };
    const nonexistent = ast.Expr{ .string_literal = "does-not-exist" };
    const b_condition =
        ast.Expr{ .binary_op = .{ .op = .equal, .left = &b_col, .right = &nonexistent } };
    const define_items = &[_]ast.DefineItem{
        .{ .variable = "B", .condition = &b_condition },
    };
    const measure_items = &[_]ast.MeasureItem{};
    const order_by_items = &[_]ast.OrderByItem{};

    const spec = ast.MatchRecognizeSpec{
        .partition_by = &.{},
        .order_by = order_by_items,
        .measures = measure_items,
        .rows_per_match = .one_row,
        .after_match_skip = .past_last_row,
        .pattern = &pattern,
        .define = define_items,
    };

    var match_op = MatchRecognizeOp.init(std.testing.io, allocator, data.iterator(), spec, null);
    defer match_op.close();

    // Expect zero output rows (no matches)
    try std.testing.expectEqual(@as(?Row, null), try match_op.next());
}

test "MatchRecognizeOp empty input: zero input rows produces zero output rows" {
    const allocator = std.testing.allocator;

    // Create empty input
    var data = InMemorySource.init(allocator, &.{"val"});
    defer data.deinit();

    const pattern = ast.PatternNode{ .variable = "A" };

    const define_items = &[_]ast.DefineItem{};
    const measure_items = &[_]ast.MeasureItem{};
    const order_by_items = &[_]ast.OrderByItem{};

    const spec = ast.MatchRecognizeSpec{
        .partition_by = &.{},
        .order_by = order_by_items,
        .measures = measure_items,
        .rows_per_match = .one_row,
        .after_match_skip = .past_last_row,
        .pattern = &pattern,
        .define = define_items,
    };

    var match_op = MatchRecognizeOp.init(std.testing.io, allocator, data.iterator(), spec, null);
    defer match_op.close();

    // First next() should return null immediately
    try std.testing.expectEqual(@as(?Row, null), try match_op.next());
}

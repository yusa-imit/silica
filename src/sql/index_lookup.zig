//! Which index has the rows that a condition wants, and the values to look for in it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const IndexInfo = catalog.IndexInfo;
const TableInfo = catalog.TableInfo;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const executor = @import("executor.zig");
const Row = executor.Row;
const Value = executor.Value;
const index_search = @import("index_search.zig");
const rewrite = @import("rewrite.zig");
const time_zone = @import("time_zone.zig");
const stability = @import("stability.zig");

/// A condition for the rows of a table, taken apart.
pub const Condition = struct {
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    /// What the statement calls the table.
    name: []const u8,
    /// All of them are true if the condition is. Those of the rules of the table come last.
    parts: []const *const Expr,
    /// How many of them the statement has.
    own_count: usize,
    /// What each column of the table has to be equal to, in the form that an index of the column
    /// has. Null for a column that the condition says nothing about.
    known: []?Value,
    /// The row of the query around this one, whose values are constants here.
    outer: ?*const Row = null,
    /// Keeps the answers of the queries in the rules. Null if none of them may run.
    rule_scope: ?*const Row = null,
    /// What else the rows have to have in some columns.
    listed: []const ListedColumn = &.{},
    /// Whether the queries behind IN may run to have their rows looked for.
    runs_lists: bool = false,
    /// About how many rows somebody has to look at if they do not.
    row_count: f64 = std.math.inf(f64),
    use: Use = .search,

    pub const Use = enum {
        /// EXPLAIN takes any value for one that nobody knows yet.
        search,
        /// Only values that stay the same each time that the operators are made.
        certain,
    };

    pub const ListedColumn = struct {
        place: u16,
        values: []const Value,
        other: executor.ListedColumn.Other,
    };

    /// `condition` is null if all rows of the table are wanted.
    pub fn read(
        db: *Database,
        arena: *ast.AstArena,
        table: *const TableInfo,
        name: []const u8,
        condition: ?*const Expr,
        outer: ?*const Row,
    ) EngineError!Condition {
        return readFor(db, arena, table, name, condition, outer, .search);
    }

    pub fn readFor(
        db: *Database,
        arena: *ast.AstArena,
        table: *const TableInfo,
        name: []const u8,
        condition: ?*const Expr,
        outer: ?*const Row,
        use: Use,
    ) EngineError!Condition {
        const gpa = arena.allocator();
        var parts: std.ArrayList(*const Expr) = .empty;
        if (condition) |expr| try addParts(gpa, &parts, expr);
        const known = try gpa.alloc(?Value, table.columns.len);
        @memset(known, null);
        var self: Condition = .{
            .db = db,
            .arena = arena,
            .table = table,
            .name = name,
            .parts = parts.items,
            .own_count = parts.items.len,
            .known = known,
            .outer = outer,
            .use = use,
        };
        for (parts.items) |part| try self.learn(part, known);
        return self;
    }

    /// Adds what the table asks of each row that the statement can see, as its policies do. A rule
    /// has the names of the table itself. The answers of its queries stay in `scope`.
    pub fn addRules(
        self: *Condition,
        rules: []const *const Expr,
        scope: ?*const Row,
    ) EngineError!void {
        if (rules.len == 0) return;
        const gpa = self.arena.allocator();
        var parts: std.ArrayList(*const Expr) = .empty;
        try parts.appendSlice(gpa, self.parts);
        var unnamer: Unnamer = .{ .arena = gpa };
        for (rules) |rule| try addParts(gpa, &parts, try unnamer.expr(rule));
        self.parts = parts.items;
        // Those that read tables with rules like this one would run without an end.
        const depth_max = 2;
        self.rule_scope = if (self.db.policy_depth < depth_max) scope else null;
        for (self.ruleParts()) |part| try self.learn(part, self.known);
    }

    pub fn ruleParts(self: *const Condition) []const *const Expr {
        return self.parts[@min(self.own_count, self.parts.len)..];
    }

    fn isInRule(self: *const Condition, query: *const ast.SelectStmt) bool {
        for (self.ruleParts()) |part| {
            if (rewrite.any(HasQuery{ .query = query }, *const Expr, part)) return true;
        }
        return false;
    }

    fn addParts(
        gpa: Allocator,
        parts: *std.ArrayList(*const Expr),
        condition: *const Expr,
    ) Allocator.Error!void {
        const expr = rewrite.bare(condition);
        if (expr.* != .binary_op or expr.binary_op.op != .@"and") return parts.append(gpa, expr);
        try addParts(gpa, parts, expr.binary_op.left);
        try addParts(gpa, parts, expr.binary_op.right);
    }

    /// Note the value that a part of the condition gives to a column.
    fn learn(self: *const Condition, part: *const Expr, known: []?Value) EngineError!void {
        const truth: Truth = .of(part);
        if (self.placeOf(truth.expr)) |place| {
            if (self.table.columns[place].column_type != .boolean) return;
            known[place] = .{ .boolean = truth.value };
            return;
        }
        if (part.* != .binary_op or part.binary_op.op != .equal) return;
        const left = part.binary_op.left;
        const right = part.binary_op.right;
        const place, const other = if (self.placeOf(left)) |place|
            .{ place, right }
        else if (self.placeOf(right)) |place|
            .{ place, left }
        else
            return;
        const target: cast.Target = .ofColumn(&self.table.columns[place]);
        const constant = try self.valueFor(target, other) orelse return;
        if (constant == .null_value) return;
        known[place] = valueToFind(target, constant) orelse return;
    }

    /// The place of the column of the table that an expression is, or null.
    pub fn placeOf(self: *const Condition, expr: *const Expr) ?u16 {
        const inner = rewrite.bare(expr);
        if (inner.* != .column_ref) return null;
        const column = inner.column_ref;
        return if (isOfTable(column, self.name)) self.table.columnIndex(column.name) else null;
    }

    /// As `valueOfConstant`. For EXPLAIN, the answers of queries and the rows around the query stay
    /// unknown. Then any value of the type is as good.
    pub fn valueFor(
        self: *const Condition,
        target: cast.Target,
        expr: *const Expr,
    ) EngineError!?Value {
        if (self.use == .certain) {
            const is_known = !rewrite.any(ReadsColumn{}, *const Expr, expr) and
                rewrite.bare(expr).* != .subquery;
            return if (is_known) self.valueOfConstant(expr) else null;
        }
        const explanation = self.db.explanation orelse return self.valueOfConstant(expr);
        if (!explanation.isDry()) return self.valueOfConstant(expr);
        const inner = rewrite.bare(expr);
        if (inner.* == .subquery) {
            return if (try self.unknownRow(inner.subquery) == null) null else sampleOf(target);
        }
        if (!rewrite.any(ReadsColumn{}, *const Expr, expr)) return self.valueOfConstant(expr);
        if (rewrite.any(NeedsRow{ .condition = self }, *const Expr, expr)) return null;
        if (try stability.changing(self.db, expr, .in_statement) != null) return null;
        return sampleOf(target);
    }

    /// The value of an expression that is the same for all rows, or null.
    pub fn valueOfConstant(self: *const Condition, expr: *const Expr) EngineError!?Value {
        const inner = rewrite.bare(expr);
        if (literalValue(inner)) |value| return value;
        if (inner.* == .subquery) {
            const row = try self.unknownRow(inner.subquery) orelse return null;
            const depth = @intFromBool(self.isInRule(inner.subquery));
            self.db.policy_depth += depth;
            defer self.db.policy_depth -= depth;
            return self.db.valueOnce(inner.subquery, &row);
        }
        if (rewrite.any(NeedsRow{ .condition = self }, *const Expr, expr)) return null;
        if (try stability.changing(self.db, expr, .in_statement) != null) return null;
        const gpa = self.arena.allocator();
        const none: Row = .{ .columns = &.{}, .values = &.{}, .allocator = gpa };
        // An error belongs to the rows, and there may be none.
        return self.db.valueOf(gpa, expr, self.outer orelse &none) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
    }

    /// The rows of the query that a column has to be IN, or null if they are not the same for all
    /// rows of the table. They stay as long as the operators around the table.
    pub fn listOf(
        self: *const Condition,
        target: cast.Target,
        query: *const ast.SelectStmt,
    ) EngineError!?[]const Value {
        if (!self.runs_lists or self.use == .certain) return null;
        const row = try self.unknownRow(query) orelse return null;
        if (try self.db.isProbed(query, &row, self.row_count)) return null;
        if (self.db.explanation) |explanation| if (explanation.isDry()) {
            const sample = sampleOf(target) orelse return null;
            return try self.arena.allocator().dupe(Value, &.{sample});
        };
        const depth = @intFromBool(self.isInRule(query));
        self.db.policy_depth += depth;
        defer self.db.policy_depth -= depth;
        const list = try self.db.listOnce(query, &row) orelse return null;
        return list.values.items;
    }

    /// As `listOf`, for the values of the expression that `side` means in rows for which EXISTS is
    /// true.
    pub fn listOfExists(
        self: *const Condition,
        target: cast.Target,
        query: *const ast.SelectStmt,
        side: anytype,
    ) EngineError!?[]const Value {
        if (!self.runs_lists or self.use == .certain) return null;
        const row = try self.rowOfNulls(query) orelse return null;
        const depth = @intFromBool(self.isInRule(query));
        self.db.policy_depth += depth;
        defer self.db.policy_depth -= depth;
        const arena = self.arena.allocator();
        const sample = sampleOf(target);
        return self.db.valuesForExists(arena, query, &row, side, self.row_count, sample);
    }

    /// Whether a part of the condition gives a column its value.
    pub fn gives(self: *const Condition, part: *const Expr, place: u16) EngineError!bool {
        const known = try self.arena.allocator().alloc(?Value, self.known.len);
        @memset(known, null);
        try self.learn(part, known);
        return known[place] != null;
    }

    /// Whether a query has the values for a column.
    pub fn hasLists(self: *const Condition) bool {
        for (self.parts) |part| switch (part.*) {
            .in_list => |list| {
                const is_query = list.list.len == 1 and list.list[0].* == .subquery;
                if (is_query and !list.negated) return true;
            },
            .any => |any| if (any.op == .equal and any.array.* == .array_subquery) return true,
            .exists => |exists| if (!exists.negated) return true,
            else => {},
        };
        return false;
    }

    /// A row of the table for a query that may not need it. A query that reads it has no answer
    /// yet. Null if this one does for sure.
    fn unknownRow(self: *const Condition, query: *const ast.SelectStmt) EngineError!?Row {
        const reads_table = ReadsTable{ .name = self.name };
        if (rewrite.any(reads_table, *const ast.SelectStmt, query)) return null;
        return self.rowOfNulls(query);
    }

    fn rowOfNulls(self: *const Condition, query: *const ast.SelectStmt) EngineError!?Row {
        const own_outer = if (self.isInRule(query)) self.rule_scope else self.outer;
        const outer = own_outer orelse return null;
        const expr: Expr = .{ .subquery = query };
        if (try stability.changing(self.db, &expr, .in_statement) != null) return null;
        const gpa = self.arena.allocator();
        const names = try gpa.alloc([]const u8, self.table.columns.len);
        const values = try gpa.alloc(Value, names.len);
        @memset(values, .null_value);
        for (names, self.table.columns) |*name, *column| {
            name.* = try executor.qualifiedName(gpa, self.name, column.name);
        }
        return .{ .columns = names, .values = values, .allocator = gpa, .outer = outer };
    }

    /// The type of `expr` if it is the column `i` of the index, and the index has all rows that the
    /// condition wants.
    pub fn typeIn(
        self: *const Condition,
        index: *const IndexInfo,
        i: usize,
        expr: *const Expr,
    ) EngineError!?cast.Target {
        if (index.isPlain()) {
            const place = self.placeOf(expr) orelse return null;
            if (place != index.columnAt(i)) return null;
            return .ofColumn(&self.table.columns[place]);
        }
        const rule = try self.db.index_rules.of(self.db, self.table, index);
        defer rule.release();
        if (!try self.impliesAll(rule.condition)) return null;
        if (rule.expressions[i]) |typed| {
            return if (self.same(typed.expr, expr)) typed.type else null;
        }
        const place = self.placeOf(expr) orelse return null;
        return if (place == index.columnAt(i)) .ofColumn(&self.table.columns[place]) else null;
    }

    // ── What follows from the condition ──

    /// Whether an expression of an index is the same as one of the statement. The first has no
    /// name of the table with the columns.
    pub fn same(self: *const Condition, indexed: *const Expr, expr: *const Expr) bool {
        const a = rewrite.bare(indexed);
        const b = rewrite.bare(expr);
        if (a.* != .column_ref or b.* != .column_ref) return rewrite.equal(self, Expr, a.*, b.*);
        return isOfTable(b.column_ref, self.name) and
            std.mem.eql(u8, a.column_ref.name, b.column_ref.name);
    }

    /// Whether the condition of an index is true for every row that this one is true for. No if
    /// it cannot tell.
    pub fn impliesAll(self: *const Condition, wanted: ?*const Expr) EngineError!bool {
        var parts: std.ArrayList(*const Expr) = .empty;
        try addParts(self.arena.allocator(), &parts, wanted orelse return true);
        for (parts.items) |part| if (!try self.implies(part)) return false;
        return true;
    }

    fn implies(self: *const Condition, wanted: *const Expr) EngineError!bool {
        const truth: Truth = .of(wanted);
        for (self.parts) |part| {
            const other: Truth = .of(part);
            if (truth.value == other.value and self.same(truth.expr, other.expr)) return true;
        }
        if (wanted.* == .is_null and wanted.is_null.negated) {
            const expr = wanted.is_null.expr;
            for (self.parts) |part| if (self.needsValue(part, expr)) return true;
            // NULL is equal to nothing.
            for (self.listed) |*own| {
                const column = rewrite.bare(expr);
                if (column.* != .column_ref) break;
                if (self.table.columnIndex(column.column_ref.name) == own.place) return true;
            }
        }
        if (wanted.* == .binary_op and wanted.binary_op.op == .@"or") {
            if (try self.impliesAll(wanted.binary_op.left)) return true;
            if (try self.impliesAll(wanted.binary_op.right)) return true;
        }
        return try self.isTrueForKnown(wanted) or try index_search.isWithin(self, wanted);
    }

    /// Whether a part of the condition is not true for a row where `indexed` is NULL.
    fn needsValue(self: *const Condition, part: *const Expr, indexed: *const Expr) bool {
        return switch (part.*) {
            .binary_op => |operation| switch (operation.op) {
                .equal,
                .not_equal,
                .less_than,
                .greater_than,
                .less_than_or_equal,
                .greater_than_or_equal,
                => self.same(indexed, operation.left) or self.same(indexed, operation.right),
                else => false,
            },
            .in_list => |list| self.same(indexed, list.expr),
            .between => |range| self.same(indexed, range.expr),
            .like => |like| self.same(indexed, like.expr),
            else => false,
        };
    }

    /// Whether `wanted` is true for the values that the condition gives to the columns.
    fn isTrueForKnown(self: *const Condition, wanted: *const Expr) EngineError!bool {
        if (rewrite.any(ReadsUnknown{ .condition = self }, *const Expr, wanted)) return false;
        const gpa = self.arena.allocator();
        const names = try gpa.alloc([]const u8, self.known.len);
        const values = try gpa.alloc(Value, names.len);
        for (names, values, self.table.columns, self.known) |*name, *value, *column, known| {
            name.* = column.name;
            value.* = known orelse .null_value;
        }
        const row = Database.borrowedRow(gpa, names, values);
        return self.db.isTrue(gpa, wanted, &row) catch |err|
            if (err == error.OutOfMemory) error.OutOfMemory else false;
    }
};

/// Copies an expression without the names of tables, where only one is meant.
pub const Unnamer = struct {
    arena: Allocator,

    pub const Error = Allocator.Error;
    pub const enters_queries = false;

    pub fn expr(self: *Unnamer, from: *const Expr) Error!*const Expr {
        if (from.* != .column_ref) return rewrite.children(self.arena, self, from);
        const copy = try self.arena.create(Expr);
        copy.* = from.*;
        copy.column_ref.prefix = null;
        return copy;
    }
};

const HasQuery = struct {
    query: *const ast.SelectStmt,

    pub const enters_queries = true;

    pub fn holds(_: HasQuery, _: *const Expr) ?bool {
        return null;
    }

    pub fn holdsForQuery(self: HasQuery, query: *const ast.SelectStmt) bool {
        return query == self.query;
    }
};

/// Finds a column whose value nobody knows, or one with values that are equal and still differ, as
/// 1.5 and 1.50 do.
const ReadsUnknown = struct {
    condition: *const Condition,

    pub const enters_queries = true;

    pub fn holds(self: ReadsUnknown, expr: *const Expr) ?bool {
        if (expr.* != .column_ref) return null;
        const table = self.condition.table;
        const place = table.columnIndex(expr.column_ref.name) orelse return true;
        if (self.condition.known[place] == null) return true;
        return switch (table.columns[place].column_type) {
            .integer, .boolean, .text, .@"enum", .date, .time, .timestamp, .timestamptz => false,
            .uuid, .inet, .cidr => false,
            else => true,
        };
    }
};

const ReadsColumn = struct {
    pub const enters_queries = true;

    pub fn holds(_: ReadsColumn, expr: *const Expr) ?bool {
        return if (expr.* == .column_ref) true else null;
    }
};

/// Finds what has no value without a row of the table, or another one for each row.
const NeedsRow = struct {
    condition: *const Condition,

    pub const enters_queries = true;

    pub fn holds(self: NeedsRow, expr: *const Expr) ?bool {
        return switch (expr.*) {
            .column_ref => self.condition.outer == null or self.condition.placeOf(expr) != null,
            .bind_parameter, .subquery, .exists, .array_subquery => true,
            .window_function, .ordered_set_agg => true,
            else => null,
        };
    }

    pub fn holdsForQuery(_: NeedsRow, _: *const ast.SelectStmt) bool {
        return true;
    }
};

/// Whether a query names a column with the name of a table around it.
const ReadsTable = struct {
    name: []const u8,

    pub const enters_queries = true;

    pub fn holds(self: ReadsTable, expr: *const Expr) ?bool {
        if (expr.* != .column_ref) return null;
        const prefix = expr.column_ref.prefix orelse return null;
        return if (std.mem.eql(u8, prefix, self.name)) true else null;
    }
};

/// A condition as an expression that is true or false: `NOT a` and `a = false` are the same.
const Truth = struct {
    expr: *const Expr,
    value: bool,

    fn of(condition: *const Expr) Truth {
        var expr = rewrite.bare(condition);
        var value = true;
        while (true) switch (expr.*) {
            .unary_op => |operation| {
                if (operation.op != .not) break;
                expr = rewrite.bare(operation.operand);
                value = !value;
            },
            .binary_op => |operation| {
                if (operation.op != .equal) break;
                const right = rewrite.bare(operation.right);
                if (right.* != .boolean_literal) break;
                expr = rewrite.bare(operation.left);
                value = value == right.boolean_literal;
            },
            else => break,
        };
        return .{ .expr = expr, .value = value };
    }
};

// ── ON CONFLICT ──

/// Whether ON CONFLICT means this unique index with the columns that it names.
pub fn isMeant(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    index: *const IndexInfo,
    wanted: *const ast.ConflictIndex,
) EngineError!bool {
    const gpa = arena.allocator();
    var places: std.ArrayList(u16) = .empty;
    var expressions: std.ArrayList(*const Expr) = .empty;
    for (wanted.items) |*item| {
        if (item.column()) |name| {
            const place = table.columnIndex(name) orelse return db.noColumn(table.name, name);
            if (std.mem.findScalar(u16, places.items, place) == null) try places.append(gpa, place);
        } else if (index.expressions.len > 0) {
            try expressions.append(gpa, try db.typedRowExpr(arena, table, &.{}, item.expr));
        } else return false;
    }
    if (index.isPlain()) return index.hasColumns(places.items);
    const none: Expr = .{ .boolean_literal = true };
    const given = if (wanted.condition) |condition|
        try db.typedRowExpr(arena, table, &.{}, condition)
    else
        &none;
    const condition: Condition = try .read(db, arena, table, table.name, given, null);
    const rule = try db.index_rules.of(db, table, index);
    defer rule.release();
    var column_count: usize = 0;
    for (rule.expressions, 0..) |indexed, i| {
        if (indexed) |typed| {
            for (expressions.items) |expr| {
                if (condition.same(typed.expr, expr)) break;
            } else return false;
        } else {
            if (std.mem.findScalar(u16, places.items, index.columnAt(i)) == null) return false;
            column_count += 1;
        }
    }
    if (column_count != places.items.len) return false;
    for (expressions.items) |expr| {
        for (rule.expressions) |indexed| {
            if (condition.same((indexed orelse continue).expr, expr)) break;
        } else return false;
    }
    return condition.impliesAll(rule.condition);
}

// ── Constants ──

/// `column = constant`. The value belongs to the statement.
pub const Equality = struct { column_name: []const u8, constant: Value };

/// The column and the constant of `column = constant` or `constant = column`. Null for any other
/// condition, also for one about another table than `table`.
pub fn equalityOf(expr: *const Expr, table: []const u8) ?Equality {
    if (expr.* != .binary_op or expr.binary_op.op != .equal) return null;
    const op = expr.binary_op;
    const column, const constant = if (op.left.* == .column_ref)
        .{ op.left.column_ref, op.right }
    else if (op.right.* == .column_ref)
        .{ op.right.column_ref, op.left }
    else
        return null;
    if (!isOfTable(column, table)) return null;
    return .{
        .column_name = column.name,
        .constant = literalValue(constant) orelse return null,
    };
}

/// Whether a column can be one of the table that a statement calls `table`.
fn isOfTable(column: ast.Name, table: []const u8) bool {
    return std.mem.eql(u8, column.prefix orelse return true, table);
}

/// The value of a number or a text of the statement, also under a CAST if the value needs no memory
/// of its own: `'2024-01-31'::date`, or a parameter that is a date.
fn literalValue(expr: *const Expr) ?Value {
    const conversion = switch (expr.*) {
        .integer_literal => |number| return .{ .integer = number },
        .string_literal => |text| return .{ .text = text },
        .cast => |conversion| conversion,
        else => return null,
    };
    const value = literalValue(conversion.expr) orelse return null;
    const target: cast.Target = .fromAst(conversion.target_type, conversion.modifier);
    if (target.modifier.domain != null) return null; // It can refuse the value.
    if (target.column_type == .citext) {
        const own = value.plain();
        return if (own == .text) .{ .citext = own.text } else null;
    }
    if (target.column_type == .@"enum") {
        const enumeration = target.modifier.enumeration orelse return null;
        if (value != .text) return null;
        return .{ .@"enum" = enumeration.find(value.text) orelse return null };
    }
    var no_memory: [0]u8 = .{};
    var no_allocator: std.heap.FixedBufferAllocator = .init(&no_memory);
    return cast.convert(no_allocator.allocator(), value, target, .explicit) catch null;
}

/// Some value of a type. Null for a type that has none here.
pub fn sampleOf(target: cast.Target) ?Value {
    const samples = [_]Value{
        .{ .integer = 1 }, // Most tables begin to count there.
        .{ .text = "" },
        .{ .boolean = true },
        .{ .text = "2000-01-01" },
        .{ .text = "00:00" },
        .{ .text = "00000000000000000000000000000000" },
    };
    for (samples) |sample| if (valueToFind(target, sample)) |value| return value;
    return null;
}

/// The value to look for in an index of values of a type to find the rows that are equal to the
/// constant. Null if the index cannot tell. The value belongs to the statement.
pub fn valueToFind(target: cast.Target, constant: Value) ?Value {
    switch (target.column_type) {
        .untyped => return constant,
        .text => return if (constant == .text) constant else null,
        // A text of the statement is one too. Another text would have made one of the column.
        .citext => {
            const own = constant.plain();
            return if (own == .text) .{ .citext = own.text } else null;
        },
        .extended => return if (constant == .extended) constant else null,
        .@"enum" => return if (constant == .@"enum") constant else null,
        .range => return if (constant == .range) constant else null,
        .multirange => return if (constant == .multirange) constant else null,
        // A number that is too large for the column is in no row, and so not in the index either.
        .integer => if (constant == .integer) return constant,
        // These need memory for their value.
        .json, .jsonb, .jsonpath, .blob, .array, .record, .tsvector, .tsquery => return null,
        .date, .timestamp => if (constant == .timestamptz) {
            if (!time_zone.session.keepsOrderAt(constant.timestamptz)) return null;
        },
        else => {},
    }
    // No type that is left allocates memory.
    var no_memory: [0]u8 = .{};
    var no_allocator: std.heap.FixedBufferAllocator = .init(&no_memory);
    const gpa = no_allocator.allocator();
    const any: cast.Target = .{ .column_type = target.column_type };
    const exact = cast.convert(gpa, constant, any, .assignment) catch return null;
    const value = cast.convert(gpa, exact, target, .assignment) catch return null;
    // A number that the column cannot hold, such as 1.5 for an INTEGER, was rounded.
    const is_same = value.eql(exact) and (constant == .text or value.eql(constant));
    return if (is_same) value else null;
}

// ── Tests ────────────────────────────

const testing = std.testing;

test "equalityOf: column = integer" {
    const left = Expr{ .column_ref = .{ .name = "id" } };
    const right = Expr{ .integer_literal = 42 };
    const expr = Expr{ .binary_op = .{ .op = .equal, .left = &left, .right = &right } };
    const result = equalityOf(&expr, "t");
    try testing.expect(result != null);
    try testing.expectEqualStrings("id", result.?.column_name);
    try testing.expectEqual(@as(i64, 42), result.?.constant.integer);
}

test "equalityOf: integer = column (reversed)" {
    const left = Expr{ .integer_literal = 7 };
    const right = Expr{ .column_ref = .{ .name = "age" } };
    const expr = Expr{ .binary_op = .{ .op = .equal, .left = &left, .right = &right } };
    const result = equalityOf(&expr, "t");
    try testing.expect(result != null);
    try testing.expectEqualStrings("age", result.?.column_name);
    try testing.expectEqual(@as(i64, 7), result.?.constant.integer);
}

test "equalityOf: column = string" {
    const left = Expr{ .column_ref = .{ .name = "name" } };
    const right = Expr{ .string_literal = "Alice" };
    const expr = Expr{ .binary_op = .{ .op = .equal, .left = &left, .right = &right } };
    const result = equalityOf(&expr, "t");
    try testing.expect(result != null);
    try testing.expectEqualStrings("name", result.?.column_name);
    try testing.expectEqualStrings("Alice", result.?.constant.text);
}

test "equalityOf: returns null for non-equality" {
    const left = Expr{ .column_ref = .{ .name = "id" } };
    const right = Expr{ .integer_literal = 5 };
    const expr = Expr{
        .binary_op = .{ .op = .greater_than, .left = &left, .right = &right },
    };
    const result = equalityOf(&expr, "t");
    try testing.expect(result == null);
}

test "equalityOf: a column with the name of its table" {
    const left = Expr{ .column_ref = .{ .name = "id", .prefix = "t" } };
    const right = Expr{ .integer_literal = 5 };
    const expr = Expr{ .binary_op = .{ .op = .equal, .left = &left, .right = &right } };
    try testing.expectEqual(5, equalityOf(&expr, "t").?.constant.integer);
    try testing.expectEqual(null, equalityOf(&expr, "u"));
}

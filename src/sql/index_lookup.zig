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
const rewrite = @import("rewrite.zig");
const stability = @import("stability.zig");
const table_index = @import("table_index.zig");

/// An index that has all rows with these values, and the rows that a condition is true for are
/// among them.
pub const Lookup = struct {
    index: *const IndexInfo,
    /// Those of its first columns.
    values: []const Value,

    /// Whether no more than one row can have the values.
    pub fn findsOne(self: *const Lookup) bool {
        return self.values.len == self.index.columnCount() and self.index.allowsOne();
    }

    /// What the entries of the rows begin with.
    pub fn key(self: *const Lookup, gpa: Allocator, db: *Database) ![]u8 {
        return table_index.keyOf(gpa, db.pages, self.values, self.index.columnCount());
    }
};

/// `column <op> wanted` for an index that lists what is in the values.
pub const ListLookup = struct {
    index: *const IndexInfo,
    op: ast.BinaryOp,
    wanted: *const Expr,
    /// The type of the values that the index has lists of.
    type: cast.Target,
};

/// A condition for the rows of a table, taken apart.
pub const Condition = struct {
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    /// What the statement calls the table.
    name: []const u8,
    /// All of them are true if the condition is.
    parts: []const *const Expr,
    /// What each column of the table has to be equal to, in the form that an index of the column
    /// has. Null for a column that the condition says nothing about.
    known: []const ?Value,

    pub fn read(
        db: *Database,
        arena: *ast.AstArena,
        table: *const TableInfo,
        name: []const u8,
        condition: *const Expr,
    ) EngineError!Condition {
        const gpa = arena.allocator();
        var parts: std.ArrayList(*const Expr) = .empty;
        try addParts(gpa, &parts, condition);
        const known = try gpa.alloc(?Value, table.columns.len);
        @memset(known, null);
        var self: Condition = .{
            .db = db,
            .arena = arena,
            .table = table,
            .name = name,
            .parts = parts.items,
            .known = known,
        };
        for (parts.items) |part| try self.learn(part, known);
        return self;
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
        const constant = try self.constantOf(other) orelse return;
        known[place] = valueToFind(target, constant) orelse return;
    }

    fn placeOf(self: *const Condition, expr: *const Expr) ?u16 {
        const inner = rewrite.bare(expr);
        if (inner.* != .column_ref) return null;
        const column = inner.column_ref;
        return if (isOfTable(column, self.name)) self.table.columnIndex(column.name) else null;
    }

    /// The value of an expression that is the same for all rows, or null.
    fn constantOf(self: *const Condition, expr: *const Expr) EngineError!?Value {
        if (literalValue(rewrite.bare(expr))) |value| return value;
        if (rewrite.any(NeedsRow{}, *const Expr, expr)) return null;
        if (try stability.changing(self.db, expr, .in_statement) != null) return null;
        const gpa = self.arena.allocator();
        const row: Row = .{ .columns = &.{}, .values = &.{}, .allocator = gpa };
        // An error belongs to the rows, and there may be none.
        const value = self.db.valueOf(gpa, expr, &row) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        return if (value == .null_value) null else value;
    }

    /// The index that finds the rows with the most columns. Best is one that allows only one row
    /// with the values, and one that does not have all rows of the table comes before one that has.
    pub fn findIndex(self: *const Condition) EngineError!?Lookup {
        var best: ?Lookup = null;
        for (self.table.indexes) |*index| {
            if (index.state != .valid or !index.hasRowEntries()) continue;
            const values = try self.valuesFor(index) orelse continue;
            if (values.len == 0) continue;
            const found: Lookup = .{ .index = index, .values = values };
            if (found.findsOne()) return found;
            const other = best orelse {
                best = found;
                continue;
            };
            const is_smaller = index.condition.len > 0 and other.index.condition.len == 0;
            const has_more = values.len > other.values.len;
            if (has_more or (is_smaller and values.len == other.values.len)) best = found;
        }
        return best;
    }

    /// The values of the first columns of an index, as many as the condition tells. Null if the
    /// index may not have all rows that the condition wants.
    fn valuesFor(self: *const Condition, index: *const IndexInfo) EngineError!?[]const Value {
        const values = try self.arena.allocator().alloc(Value, index.columnCount());
        if (index.isPlain()) {
            for (values, 0..) |*value, i| {
                value.* = self.known[index.columnAt(i)] orelse return values[0..i];
            }
            return values;
        }
        const rule = try self.db.index_rules.of(self.db, self.table, index);
        defer rule.release();
        if (!try self.impliesAll(rule.condition)) return null;
        for (values, rule.expressions, 0..) |*value, expression, i| {
            const found = if (expression) |typed|
                try self.valueOf(typed.expr, typed.type)
            else
                self.known[index.columnAt(i)];
            value.* = found orelse return values[0..i];
        }
        return values;
    }

    /// What an expression of an index has to be equal to, or null.
    fn valueOf(self: *const Condition, indexed: *const Expr, target: cast.Target) !?Value {
        for (self.parts) |part| {
            if (part.* != .binary_op or part.binary_op.op != .equal) continue;
            const operation = part.binary_op;
            const other = if (self.same(indexed, operation.left))
                operation.right
            else if (self.same(indexed, operation.right))
                operation.left
            else
                continue;
            const constant = try self.constantOf(other) orelse continue;
            if (valueToFind(target, constant)) |value| return value;
        }
        return null;
    }

    /// The index that lists what the condition wants to be in the values.
    pub fn findList(self: *const Condition) EngineError!?ListLookup {
        for (self.parts) |part| {
            if (part.* != .binary_op) continue;
            const operation = part.binary_op;
            if (operation.op != .json_contains and operation.op != .ts_match) continue;
            for (self.table.indexes) |*index| {
                if (index.state != .valid or index.hasRowEntries()) continue;
                return .{
                    .index = index,
                    .op = operation.op,
                    .wanted = operation.right,
                    .type = try self.listedType(index, operation.left) orelse continue,
                };
            }
        }
        return null;
    }

    /// The type of `expr` if the index has lists of its values for all rows that the condition
    /// wants.
    fn listedType(
        self: *const Condition,
        index: *const IndexInfo,
        expr: *const Expr,
    ) EngineError!?cast.Target {
        if (index.isPlain()) {
            const place = self.placeOf(expr) orelse return null;
            if (place != index.columnAt(0)) return null;
            return .ofColumn(&self.table.columns[place]);
        }
        const rule = try self.db.index_rules.of(self.db, self.table, index);
        defer rule.release();
        if (!try self.impliesAll(rule.condition)) return null;
        if (rule.expressions[0]) |typed| {
            return if (self.same(typed.expr, expr)) typed.type else null;
        }
        const place = self.placeOf(expr) orelse return null;
        return if (place == index.columnAt(0)) .ofColumn(&self.table.columns[place]) else null;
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
    fn impliesAll(self: *const Condition, wanted: ?*const Expr) EngineError!bool {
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
            for (self.parts) |part| if (self.needsValue(part, wanted.is_null.expr)) return true;
        }
        if (wanted.* == .binary_op and wanted.binary_op.op == .@"or") {
            if (try self.impliesAll(wanted.binary_op.left)) return true;
            if (try self.impliesAll(wanted.binary_op.right)) return true;
        }
        return self.isTrueForKnown(wanted);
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
            .uuid => false,
            else => true,
        };
    }
};

/// Finds what has no value without a row, or another one for each row.
const NeedsRow = struct {
    pub const enters_queries = true;

    pub fn holds(_: NeedsRow, expr: *const Expr) ?bool {
        return switch (expr.*) {
            .column_ref, .bind_parameter, .subquery, .exists, .array_subquery => true,
            .window_function, .ordered_set_agg => true,
            else => null,
        };
    }

    pub fn holdsForQuery(_: NeedsRow, _: *const ast.SelectStmt) bool {
        return true;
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
    const condition: Condition = try .read(db, arena, table, table.name, given);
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
    if (target.column_type == .@"enum") {
        const enumeration = target.modifier.enumeration orelse return null;
        if (value != .text) return null;
        return .{ .@"enum" = enumeration.find(value.text) orelse return null };
    }
    var no_memory: [0]u8 = .{};
    var no_allocator: std.heap.FixedBufferAllocator = .init(&no_memory);
    return cast.cast(no_allocator.allocator(), value, target, .explicit) catch null;
}

/// The value to look for in an index of values of a type to find the rows that are equal to the
/// constant. Null if the index cannot tell. The value belongs to the statement.
pub fn valueToFind(target: cast.Target, constant: Value) ?Value {
    switch (target.column_type) {
        .untyped => return constant,
        .text => return if (constant == .text) constant else null,
        .@"enum" => return if (constant == .@"enum") constant else null,
        // A number that is too large for the column is in no row, and so not in the index either.
        .integer => if (constant == .integer) return constant,
        // These need memory for their value.
        .json, .jsonb, .blob, .array, .tsvector, .tsquery => return null,
        else => {},
    }
    // No type that is left allocates memory.
    var no_memory: [0]u8 = .{};
    var no_allocator: std.heap.FixedBufferAllocator = .init(&no_memory);
    const gpa = no_allocator.allocator();
    const any: cast.Target = .{ .column_type = target.column_type };
    const exact = cast.cast(gpa, constant, any, .assignment) catch return null;
    const value = cast.cast(gpa, exact, target, .assignment) catch return null;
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

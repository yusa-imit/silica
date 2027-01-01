//! What an index has of a row, if it has the values of expressions, or only the rows that meet a
//! condition: `CREATE UNIQUE INDEX ON users (lower(email)) WHERE deleted_at IS NULL`. The catalog
//! keeps both as SQL.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Expr = ast.Expr;
const cast = @import("cast.zig");
const cast_failure = @import("cast_failure.zig");
const catalog = @import("catalog.zig");
const IndexInfo = catalog.IndexInfo;
const IndexType = catalog.IndexType;
const TableInfo = catalog.TableInfo;
const engine = @import("engine.zig");
const hidden_column = @import("hidden_column.zig");
const graph_entries = @import("graph_entries.zig");
const notice = @import("notice.zig");
const schema = @import("schema.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const Value = @import("executor.zig").Value;
const stability = @import("stability.zig");
const stored_time = @import("stored_time.zig");
const extension_mod = @import("extension.zig");
const system_operators = @import("system_operators.zig");
const system_types = @import("system_types.zig");
const table_rules = @import("table_rules.zig");
const TypedExpr = table_rules.TypedExpr;
const typing = @import("typing.zig");

/// The expressions of an index, ready for rows.
pub const Rule = struct {
    arena: ast.AstArena,
    /// The names of the columns of a row.
    names: []const []const u8 = &.{},
    /// For each column of the index its expression, or null for a column of the table.
    expressions: []const ?TypedExpr = &.{},
    condition: ?*const Expr = null,
    /// The version of the catalog that it comes from.
    table_version: u64,
    /// How many hold it. An expression can call a function that changes tables.
    user_count: u32 = 1,

    /// The caller has to `release` it.
    pub fn open(
        db: *Database,
        table: *const TableInfo,
        index: *const IndexInfo,
    ) EngineError!*Rule {
        const rule = try db.allocator.create(Rule);
        rule.* = .{
            .arena = .init(db.allocator),
            .table_version = db.catalog.table_version,
        };
        errdefer rule.release();
        try rule.read(db, table, index);
        return rule;
    }

    pub fn release(self: *Rule) void {
        self.user_count -= 1;
        if (self.user_count > 0) return;
        const gpa = self.arena.arena.child_allocator;
        self.arena.deinit();
        gpa.destroy(self);
    }

    fn read(
        self: *Rule,
        db: *Database,
        table: *const TableInfo,
        index: *const IndexInfo,
    ) EngineError!void {
        const gpa = self.arena.allocator();
        const names = try gpa.alloc([]const u8, table.columns.len);
        for (names, table.columns) |*name, *column| name.* = try gpa.dupe(u8, column.name);
        self.names = names;
        const expressions = try gpa.alloc(?TypedExpr, index.columnCount());
        for (expressions, 0..) |*expression, i| expression.* = switch (index.partAt(i)) {
            .column => null,
            .expression => |sql| try self.typed(db, table, sql),
        };
        self.expressions = expressions;
        if (index.condition.len == 0) return;
        const sql = try gpa.dupe(u8, index.condition);
        self.condition = try db.storedExpr(&self.arena, table, &.{}, sql);
    }

    fn typed(
        self: *Rule,
        db: *Database,
        table: *const TableInfo,
        text: []const u8,
    ) EngineError!TypedExpr {
        // The nodes of the expression have parts of its text.
        const sql = try self.arena.allocator().dupe(u8, text);
        const expr = try db.storedExpr(&self.arena, table, &.{}, sql);
        const found = typing.typeIn(&self.arena, db.typeSource(), expr, table) catch |err|
            return db.typingError(err);
        return .{ .expr = expr, .type = found };
    }
};

/// The rules that a statement has read. They are gone with it.
pub const Rules = struct {
    gpa: Allocator,
    /// By the names of their indexes, which are in the rules.
    known: std.StringHashMapUnmanaged(*Rule) = .empty,

    pub fn init(gpa: Allocator) Rules {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *Rules) void {
        self.forget();
        self.known.deinit(self.gpa);
    }

    pub fn forget(self: *Rules) void {
        if (self.known.size == 0) return;
        var rules = self.known.valueIterator();
        while (rules.next()) |rule| rule.*.release();
        self.known.clearRetainingCapacity();
    }

    /// The caller has to `release` it.
    pub fn of(
        self: *Rules,
        db: *Database,
        table: *const TableInfo,
        index: *const IndexInfo,
    ) EngineError!*Rule {
        if (self.known.get(index.index_name)) |rule| {
            if (rule.table_version == db.catalog.table_version) {
                rule.user_count += 1;
                return rule;
            }
            // Its name can be the one of another index now.
            self.forget();
        }
        const rule: *Rule = try .open(db, table, index);
        errdefer rule.release();
        const name = try rule.arena.allocator().dupe(u8, index.index_name);
        // To read the rule can have added others, but not this one.
        try self.known.putNoClobber(self.gpa, name, rule);
        rule.user_count += 1;
        return rule;
    }
};

/// The values of a row in the columns of an index, or null if the index does not have the row. They
/// belong to `scratch` and to the row.
pub fn valuesOf(
    db: *Database,
    scratch: Allocator,
    table: *const TableInfo,
    index: *const IndexInfo,
    row: []const Value,
) EngineError!?[]const Value {
    const values = try scratch.alloc(Value, index.columnCount());
    if (index.isPlain()) {
        for (values, 0..) |*value, i| value.* = row[index.columnAt(i)];
        return values;
    }
    const rule = try db.index_rules.of(db, table, index);
    defer rule.release();
    const whole = Database.borrowedRow(scratch, rule.names, row);
    if (rule.condition) |condition| {
        if (!try db.isTrue(scratch, condition, &whole)) return null;
    }
    for (values, 0..) |*value, i| {
        const expression = rule.expressions[i] orelse {
            value.* = row[index.columnAt(i)];
            continue;
        };
        const found = try db.valueOf(scratch, expression.expr, &whole);
        value.* = try valueAs(scratch, found, expression.type);
    }
    return values;
}

/// Equal values have the same key only if they have the same type.
fn valueAs(gpa: Allocator, value: Value, target: cast.Target) EngineError!Value {
    if (target.column_type == .untyped) return value;
    return cast.cast(gpa, value, target, .assignment) catch |err| engine.evalError(err);
}

// ── CREATE INDEX ──

/// What CREATE INDEX says of the rows, for the catalog.
pub const Definition = struct {
    /// The name, the pages and the method are for the caller.
    index: IndexInfo,
    /// The types of its columns.
    types: []const catalog.ColumnType,
    targets: []const cast.Target,
};

/// `arena` owns the result.
pub fn define(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    stmt: *const ast.CreateIndexStmt,
    method: IndexType,
    /// What the expressions are for.
    use: Use,
) EngineError!Definition {
    const gpa = arena.allocator();
    const places = try gpa.alloc(u16, stmt.columns.len);
    const orders = try gpa.alloc(IndexInfo.Order, places.len);
    const classes = try gpa.alloc([]const u8, places.len);
    var expressions: std.ArrayList([]const u8) = .empty;
    const types = try gpa.alloc(catalog.ColumnType, places.len);
    const targets = try gpa.alloc(cast.Target, places.len);
    for (stmt.columns, places, orders, classes, 0..) |*item, *place, *order, *class, i| {
        order.* = .of(item);
        const target: cast.Target = if (item.column()) |name| column: {
            place.* = table.columnIndex(name) orelse {
                if (hidden_column.Column.named(name) == null) return db.noColumn(table.name, name);
                // It can change without the index.
                const text = "index creation on system columns is not supported";
                return db.refuse("0A000", name, text, .{});
            };
            if (std.mem.findScalar(u16, places[0..i], place.*) != null) {
                const text = "column \"{s}\" specified more than once";
                return db.refuse("42701", name, text, .{name});
            }
            break :column .ofColumn(&table.columns[place.*]);
        } else expression: {
            place.* = IndexInfo.expression_place;
            try expressions.append(gpa, try settled(db, arena, table, item.sql));
            break :expression (try checkedExpr(db, arena, table, item.sql, use)).type;
        };
        types[i] = target.column_type;
        targets[i] = target;
        if (target.column_type == .extended) try checkClass(db, method, item, target);
        class.* = try className(db, method, item.class orelse "", target);
    }
    var condition: []const u8 = "";
    if (stmt.condition) |own| {
        try checkCondition(db, arena, table, own.sql);
        condition = try settled(db, arena, table, own.sql);
    }
    const has_orders = !std.mem.allEqual(IndexInfo.Order, orders, .{});
    const has_classes = for (classes) |class| {
        if (class.len > 0) break true;
    } else false;
    const is_column = places[0] != IndexInfo.expression_place;
    return .{ .types = types, .targets = targets, .index = .{
        .column_name = if (is_column) table.columns[places[0]].name else "",
        .column_index = places[0],
        .other_columns = places[1..],
        .expressions = expressions.items,
        .condition = condition,
        .orders = if (has_orders) orders else &.{},
        .classes = if (has_classes) classes else &.{},
        .root_page_id = 0,
    } };
}

/// The kind of index with a name such as `gist`.
pub fn methodNamed(db: *Database, name: []const u8) EngineError!IndexType {
    for (std.enums.values(IndexType)) |method| {
        if (!std.ascii.eqlIgnoreCase(name, @tagName(method))) continue;
        const extension = extension_mod.find(method.extension() orelse return method).?;
        const is_there = extension_mod.isThere(&db.catalog, extension) catch |err|
            return Database.catalogError(err);
        if (is_there) return method;
    }
    return db.refuse("42704", name, "access method \"{s}\" does not exist", .{name});
}

/// What the columns of an index are called in the name of one that has none, each only once.
pub fn namesOf(arena: Allocator, stmt: *const ast.CreateIndexStmt) Allocator.Error![][]const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    for (stmt.columns) |*item| {
        const name = ast.indexedName(item.expr);
        try names.append(arena, try uniqueName(arena, names.items, name));
    }
    for (stmt.included_columns) |name| {
        try names.append(arena, try uniqueName(arena, names.items, name));
    }
    return names.items;
}

/// An index of what is in the values does not know the values themselves.
pub fn checkForParts(
    db: *Database,
    stmt: *const ast.CreateIndexStmt,
    method: IndexType,
    class: catalog.GinOpClass,
) EngineError!void {
    var has_order, var has_nulls = .{ false, false };
    for (stmt.columns) |*item| {
        if (item.direction == .desc) has_order = true;
        if (item.nulls != null) has_nulls = true;
    }
    const what = if (stmt.unique)
        "unique indexes"
    else if (stmt.included_columns.len > 0 and class != .range_ops)
        "included columns"
    else if (has_order)
        "ASC/DESC options"
    else if (has_nulls)
        "NULLS FIRST/LAST options"
    else
        return;
    const text = "access method \"{t}\" does not support {s}";
    return db.refuse("0A000", "", text, .{ method, what });
}

/// The text for the catalog.
fn settled(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    sql: []const u8,
) EngineError![]const u8 {
    const columns = try db.rowColumns(arena.allocator(), table, &.{});
    return stored_time.settledExpr(db, arena, columns, sql, .{ .column_type = .untyped });
}

/// The name of an operator class that is not the usual one of the type, or an empty one.
fn className(
    db: *Database,
    method: IndexType,
    name: []const u8,
    target: cast.Target,
) EngineError![]const u8 {
    if (name.len == 0) return "";
    const class = try findClass(db, method, name) orelse {
        const text = "operator class \"{s}\" does not exist for access method \"{t}\"";
        return db.refuse("42704", name, text, .{ name, method });
    };
    if (!class.takes(numberOf(target))) {
        const text = "operator class \"{s}\" does not accept data type {f}";
        return db.refuse("42804", name, text, .{ name, cast_failure.TypeName{ .target = target } });
    }
    return if (class.isDefault()) "" else class.name;
}

/// The number of a type for the operator classes.
fn numberOf(target: cast.Target) u32 {
    if (target.column_type == .extended) if (target.extendedKind()) |kind| {
        return kind.numbers().type;
    };
    return system_types.numberOf(target) orelse 0;
}

/// Refuse a value whose type has no usual operator class if the statement names none.
fn checkClass(
    db: *Database,
    method: IndexType,
    item: *const ast.IndexItem,
    target: cast.Target,
) EngineError!void {
    if (item.class != null) return;
    if (system_operators.numberFor(method, numberOf(target)) != 0) return;
    const text = "data type {f} has no default operator class for access method \"{t}\"";
    const name: cast_failure.TypeName = .{ .target = target };
    const err = db.refuse("42704", "", text, .{ name, method });
    db.detail.suggest("You must specify an operator class for the index or define a " ++
        "default operator class for the data type.", .{});
    return err;
}

/// What the kinds of indexes want of their columns that have no entries, or those of a graph.
pub fn checkOfExtension(
    db: *Database,
    stmt: *const ast.CreateIndexStmt,
    definition: *const Definition,
    method: IndexType,
) EngineError!void {
    switch (method) {
        .btree, .hash, .gist, .gin => return,
        .brin, .hnsw, .ivfflat => {},
    }
    try checkForParts(db, stmt, method, .none);
    if (method != .brin and stmt.columns.len > 1) {
        const text = "access method \"{t}\" does not support multicolumn indexes";
        return db.refuse("0A000", "", text, .{method});
    }
    for (definition.targets, stmt.columns) |*target, *item| {
        try checkClass(db, method, item, target.*);
        if (method == .brin) continue;
        const dimensions = target.modifier.length;
        if (dimensions == 0) return db.refuse("22023", "", "column does not have dimensions", .{});
        const max: u32 = if (target.extendedKind() == .halfvec) 4000 else 2000;
        if (dimensions <= max) continue;
        const text = "column cannot have more than {d} dimensions for {t} index";
        return db.refuse("54000", "", text, .{ max, method });
    }
}

/// The user hears that an index without entries makes nothing faster.
pub fn tellIdle(
    db: *Database,
    stmt: *const ast.CreateIndexStmt,
    method: IndexType,
) EngineError!void {
    if (method == .hnsw) {
        const text = "index \"{s}\" is only a name: silica reads every row of a partitioned table";
        return notice.tell(db, text, .{schema.ownName(stmt.name)});
    }
    const text = "index \"{s}\" is only a name: silica has no {t} indexes, and reads every row";
    try notice.tell(db, text, .{ schema.ownName(stmt.name), method });
}

fn findClass(
    db: *Database,
    method: IndexType,
    name: []const u8,
) EngineError!?*const system_operators.Class {
    const class = system_operators.find(method, name) orelse return null;
    const extension = extension_mod.find(class.extension orelse return class).?;
    const is_there = extension_mod.isThere(&db.catalog, extension) catch |err|
        return Database.catalogError(err);
    return if (is_there) class else null;
}

fn checkCondition(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    sql: []const u8,
) EngineError!void {
    const found = (try checkedExpr(db, arena, table, sql, .predicate)).type;
    if (found.column_type == .boolean or found.column_type == .untyped) return;
    const text = "argument of WHERE must be type boolean, not type {f}";
    const name: cast_failure.TypeName = .{ .target = found };
    return db.failAs("42804", error.TypeMismatch, "", text, .{name});
}

pub const Use = enum {
    expression,
    predicate,
    partition_key,

    /// As the errors call it.
    fn name(self: Use) []const u8 {
        return switch (self) {
            .expression => "index expression",
            .predicate => "index predicate",
            .partition_key => "partition key expression",
        };
    }
};

const changing_text = "functions in {s} must be marked IMMUTABLE";

/// An expression that has the same value whenever the index reads a row.
fn checkedExpr(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    sql: []const u8,
    use: Use,
) EngineError!TypedExpr {
    const typed = try table_rules.usingExpr(db, arena, table, sql, switch (use) {
        .expression => .index,
        .predicate => .index_condition,
        .partition_key => .partition_key,
    });
    if (try stability.changing(db, typed.expr, .always)) |name| {
        const err = db.refuse("42P17", name, changing_text, .{use.name()});
        db.detail.explain("{s}() is not.", .{name});
        return err;
    }
    if (try stored_time.changesWithSession(db, arena, table, sql, typed.type)) {
        const err = db.refuse("42P17", "", changing_text, .{use.name()});
        db.detail.explain(stored_time.why_changing, .{});
        db.detail.suggest(stored_time.how_to_fix, .{});
        return err;
    }
    return typed;
}

/// The statement that makes an index as this one, without a name.
pub fn statementOf(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    index: *const IndexInfo,
) EngineError!ast.CreateIndexStmt {
    const gpa = arena.allocator();
    const items = try gpa.alloc(ast.IndexItem, index.columnCount());
    for (items, 0..) |*item, i| {
        item.* = switch (index.partAt(i)) {
            .column => |place| try .ofColumn(arena, try gpa.dupe(u8, table.columns[place].name)),
            .expression => |text| expression: {
                const sql = try gpa.dupe(u8, text);
                break :expression .{ .expr = try db.parseStoredExpr(arena, sql), .sql = sql };
            },
        };
        const order = index.orderAt(i);
        item.direction = if (order.is_descending) .desc else .asc;
        // Only an order that is not the usual one is worth words.
        const is_usual = order.has_nulls_first == order.is_descending;
        item.nulls = if (is_usual) null else if (order.has_nulls_first) .first else .last;
        item.class = if (index.classAt(i)) |class| try gpa.dupe(u8, class) else null;
    }
    const included = try gpa.alloc([]const u8, index.included_columns.len);
    for (included, index.included_columns) |*to, name| to.* = try gpa.dupe(u8, name);
    const sql = try gpa.dupe(u8, index.condition);
    return .{
        .name = "",
        .table = table.name,
        .unique = index.is_unique,
        .columns = items,
        .included_columns = included,
        .are_nulls_equal = index.are_nulls_equal,
        .index_type = @tagName(index.index_type),
        .graph = if (index.entries() == .graph and !index.isIdle())
            graph_entries.optionsOf(db.pages, index) catch |err| return Database.rowWriteError(err)
        else
            .{},
        .condition = if (sql.len == 0)
            null
        else
            .{ .expr = try db.parseStoredExpr(arena, sql), .sql = sql },
    };
}

/// The names that PostgreSQL gives to the columns of an index.
pub fn columnNames(
    gpa: Allocator,
    table: *const TableInfo,
    index: *const IndexInfo,
    rule: *const Rule,
) Allocator.Error![]const []const u8 {
    const names = try gpa.alloc([]const u8, index.columnCount());
    for (names, rule.expressions, 0..) |*name, expression, i| {
        const own = if (expression) |typed|
            try gpa.dupe(u8, ast.indexedName(typed.expr))
        else
            table.columns[index.columnAt(i)].name;
        name.* = try uniqueName(gpa, names[0..i], own);
    }
    return names;
}

/// `lower`, and `lower1` for the second one.
pub fn uniqueName(
    gpa: Allocator,
    taken: []const []const u8,
    wanted: []const u8,
) Allocator.Error![]const u8 {
    var number: u32 = 0;
    while (true) : (number += 1) {
        const name = if (number == 0)
            wanted
        else
            try std.fmt.allocPrint(gpa, "{s}{d}", .{ wanted, number });
        for (taken) |other| {
            if (std.mem.eql(u8, name, other)) break;
        } else return name;
    }
}

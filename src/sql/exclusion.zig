//! EXCLUDE: a constraint that keeps rows apart by other operators than `=`, such as
//! `EXCLUDE USING gist (room WITH =, during WITH &&)`, with which no room has two bookings at a
//! time. For two rows, the operators must not all be true. One is not for a row with a NULL.
//!
//! Its index has the name of the constraint, and says which columns and rows it is about. The
//! constraint has the operators. As with a UNIQUE, an index has the entries of the rows that are
//! there, so a new row asks it for one that it cannot be with.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const access = @import("access.zig");
const ast = @import("ast.zig");
const btree = @import("../storage/btree.zig");
const cast = @import("cast.zig");
const cast_failure = @import("cast_failure.zig");
const TypeName = cast_failure.TypeName;
const catalog = @import("catalog.zig");
const IndexInfo = catalog.IndexInfo;
const IndexType = catalog.IndexType;
const table_rules = @import("table_rules.zig");
const TableInfo = catalog.TableInfo;
const constraint_mod = @import("constraint.zig");
const Constraint = constraint_mod.Constraint;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const index_build = @import("index_build.zig");
const index_rule = @import("index_rule.zig");
const interrupt = @import("interrupt.zig");
const range_entries = @import("range_entries.zig");
const range_function = @import("range_function.zig");
const range_mod = @import("range.zig");
const Relation = range_mod.Relation;
const schema = @import("schema.zig");
const relation_mod = @import("relation.zig");
const system_operators = @import("system_operators.zig");
const system_types = @import("system_types.zig");
const table_index = @import("table_index.zig");
const RowKey = table_index.RowKey;
const Span = table_index.Span;
const Value = @import("executor.zig").Value;

/// An operator that says the same of two values in either order.
pub const Sign = enum {
    equal,
    differs,
    overlaps,
    touches,

    const all = std.StaticStringMap(Sign).initComptime(.{
        .{ "=", .equal }, .{ "<>", .differs }, .{ "&&", .overlaps }, .{ "-|-", .touches },
    });

    /// Only for those of a constraint, which are known.
    pub fn of(text: []const u8) Sign {
        return all.get(text).?;
    }

    pub fn relation(self: Sign) ?Relation {
        return switch (self) {
            .equal, .differs => null,
            .overlaps => .overlaps,
            .touches => .touches,
        };
    }

    fn has(self: Sign, a: Value, b: Value) bool {
        return switch (self) {
            .equal => a.compare(b) == .eq,
            .differs => a.compare(b) != .eq,
            .overlaps, .touches => self.relation().?.has(
                range_mod.partsOf(a),
                range_mod.partsOf(b),
            ),
        };
    }
};

/// The operators of the columns of an index, or null if it is not that of an EXCLUDE.
pub fn signsOf(table: *const TableInfo, index: *const IndexInfo) ?[]const []const u8 {
    if (index.is_unique) return null;
    for (table.constraints) |*constraint| {
        if (constraint.rule != .exclusion) continue;
        if (table.isNamedLike(index, constraint.name)) return constraint.rule.exclusion;
    }
    return null;
}

// ── Definition ──

/// Adds those of a new table. Its other constraints are there already.
pub fn addAll(
    db: *Database,
    arena: *ast.AstArena,
    name: []const u8,
    definitions: []const ast.TableConstraint,
) EngineError!void {
    for (definitions) |*definition| {
        if (definition.rule != .exclusion) continue;
        const table = try db.openTable(name);
        defer table.deinit(db.allocator);
        try add(db, arena, &table, definition);
    }
}

pub fn add(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    definition: *const ast.TableConstraint,
) EngineError!void {
    const gpa = arena.allocator();
    if (table.isPartitioned()) {
        const text = "exclusion constraints are not supported on partitioned tables";
        return db.refuse("0A000", "", text, .{});
    }
    const exclusion = &definition.rule.exclusion;
    if (definition.name) |name| try constraint_mod.checkName(db, table, name, true);
    const stmt = &exclusion.index;
    const method: IndexType = if (stmt.index_type) |name|
        try index_rule.methodNamed(db, name)
    else
        .btree;
    if (method == .gin or method == .hnsw or !method.hasEntries()) {
        const text = "access method \"{t}\" does not support exclusion constraints";
        return db.refuse("0A000", "", text, .{method});
    }
    try db.checkIndexWidth(stmt.columns.len + stmt.included_columns.len);
    for (stmt.columns) |*item| if (item.column()) |column| {
        if (table.columnIndex(column) != null) continue;
        const text = "column \"{s}\" named in key does not exist";
        return db.fail(EngineError.ColumnNotFound, column, text, .{column});
    };
    try table_rules.checkKeyColumns(db, table, stmt.included_columns);
    const made = try index_rule.define(db, arena, table, stmt, method, .expression);
    for (exclusion.signs, made.targets) |sign, target| try checkSign(db, gpa, method, sign, target);

    const constraint: Constraint = .{
        .name = definition.name orelse try madeName(db, gpa, table, stmt),
        .rule = .{ .exclusion = exclusion.signs },
        .flags = definition.flags,
    };
    var index = made.index;
    index.index_name = try schema.beside(gpa, table.name, constraint.name);
    index.index_type = method;
    index.included_columns = stmt.included_columns;
    const class: catalog.GinOpClass = .ofIndex(method, made.targets, made.index.classes);
    // An index of trigrams does not know which texts are equal, so this one has the texts.
    index.gin_opclass = if (class == .range_ops) class else .none;
    if (class != .none) try index_rule.checkForParts(db, stmt, method, class);
    index = try db.emptyIndex(index);

    var altered = table.*;
    altered.constraints =
        try std.mem.concat(gpa, Constraint, &.{ table.constraints, &.{constraint} });
    altered.indexes = try std.mem.concat(gpa, IndexInfo, &.{ table.indexes, &.{index} });
    const own = &altered.indexes[altered.indexes.len - 1];
    try index_build.fill(db, &altered, own, .refuse_duplicates);
    try checkRows(db, &altered, own);
    db.catalog.replaceTable(&altered) catch |err| return Database.catalogError(err);
}

fn madeName(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    stmt: *const ast.CreateIndexStmt,
) EngineError![]const u8 {
    const names = try index_rule.namesOf(gpa, stmt);
    const middle = try std.mem.join(gpa, "_", names);
    var number: usize = 0;
    while (true) : (number += 1) {
        const own = schema.ownName(table.name);
        const name = try constraint_mod.joinedName(gpa, own, middle, "excl", number);
        if (table.findConstraint(name) != null) continue;
        const whole = try schema.beside(gpa, table.name, name);
        if (try relation_mod.kindOf(db, whole) == null) return name;
    }
}

/// Whether an index of the method can keep values of the type apart by this operator.
fn checkSign(
    db: *Database,
    arena: Allocator,
    method: IndexType,
    sign: []const u8,
    target: cast.Target,
) EngineError!void {
    const type_name: TypeName = .{ .target = target };
    const is_range = range_function.isRange(target);
    // That of the operator, which works for all ranges.
    const own_name = if (target.column_type == .range)
        "anyrange"
    else if (target.column_type == .multirange)
        "anymultirange"
    else
        try std.fmt.allocPrint(arena, "{f}", .{type_name});
    const others = [_][]const u8{ "<", "<=", ">", ">=", "<<", ">>", "&<", "&>", "@>", "<@" };
    const is_other = for (others, 0..) |other, i| {
        if (std.mem.eql(u8, sign, other)) break i < 4 or is_range;
    } else false;
    if (is_other) {
        const text = "operator {s}({s},{s}) is not commutative";
        const err = db.refuse("42809", sign, text, .{ sign, own_name, own_name });
        db.detail.explain(
            "Only commutative operators can be used in exclusion constraints.",
            .{},
        );
        return err;
    }
    const known = Sign.all.get(sign);
    if (known == null or (known.?.relation() != null and !is_range)) {
        const text = "operator does not exist: {f} {s} {f}";
        const err = db.refuse("42883", sign, text, .{ type_name, sign, type_name });
        db.detail.suggest("No operator matches the given name and argument types. " ++
            "You might need to add explicit type casts.", .{});
        return err;
    }
    const has_sign = switch (known.?) {
        .equal => true,
        .differs => method == .gist and !is_range,
        .overlaps, .touches => method == .gist,
    };
    if (has_sign) return;
    const number = system_types.numberOf(target) orelse 0;
    const class = system_operators.findNumber(system_operators.numberFor(method, number));
    const text = "operator {s}({s},{s}) is not a member of operator family \"{s}\"";
    const family = if (class) |found| found.family else "";
    const err = db.refuse("42809", sign, text, .{ sign, own_name, own_name, family });
    db.detail.explain("The exclusion operator must be related to the index operator class for " ++
        "the constraint.", .{});
    return err;
}

/// The same constraint for a table that is like this one. Names belong to `table`.
pub fn definitionOf(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    constraint: *const Constraint,
) EngineError!ast.TableConstraint {
    const index = for (table.indexes) |*index| {
        if (table.isNamedLike(index, constraint.name)) break index;
    } else return EngineError.StorageError;
    const gpa = arena.allocator();
    const signs = try gpa.alloc([]const u8, constraint.rule.exclusion.len);
    for (signs, constraint.rule.exclusion) |*to, sign| to.* = try gpa.dupe(u8, sign);
    return .{ .flags = constraint.flags, .rule = .{ .exclusion = .{
        .index = try index_rule.statementOf(db, arena, table, index),
        .signs = signs,
    } } };
}

/// The rows that are there have to fulfil a new constraint.
fn checkRows(db: *Database, table: *const TableInfo, index: *const IndexInfo) EngineError!void {
    var scan: Database.RowScan = undefined;
    try scan.init(db, table);
    defer scan.deinit();
    while (try scan.next()) |stored| {
        try interrupt.goOn();
        const scratch = scan.scratch.allocator();
        const values = try index_rule.valuesOf(db, scratch, table, index, stored.values) orelse
            continue;
        if (try findOther(db, scratch, table, index, values)) |other| {
            return isBroken(db, table, index, values, other, .making_index);
        }
    }
}

/// DO UPDATE needs one row to change, and a new row can be in the way of several.
pub fn checkUpdate(
    db: *Database,
    table: *const TableInfo,
    target: ?ast.ConflictTarget,
) EngineError!void {
    const named = target orelse return;
    if (named != .constraint) return;
    const constraint = table.findConstraint(named.constraint) orelse return;
    if (constraint.rule != .exclusion) return;
    const text = "ON CONFLICT DO UPDATE not supported with exclusion constraints";
    return db.refuse("42809", "", text, .{});
}

// ── Rows ──

/// A row that a new one with these values in the columns of the index cannot be with.
pub const Conflict = struct {
    key: RowKey,
    /// Those of the columns of the index.
    values: []const Value,
};

/// `scratch` owns the values of the result.
pub fn find(
    db: *Database,
    scratch: Allocator,
    table: *const TableInfo,
    index: *const IndexInfo,
    values: []const Value,
) EngineError!?Conflict {
    const signs = try scratch.alloc(Sign, values.len);
    for (signs, signsOf(table, index).?) |*sign, text| sign.* = .of(text);
    return findNext(db, scratch, table, index, signs, values, null);
}

/// The same for a row that is in the index already.
pub fn findOther(
    db: *Database,
    scratch: Allocator,
    table: *const TableInfo,
    index: *const IndexInfo,
    values: []const Value,
) EngineError!?Conflict {
    const signs = try scratch.alloc(Sign, values.len);
    @memset(signs, .equal);
    // Another statement can have changed it since.
    const own = try findNext(db, scratch, table, index, signs, values, null) orelse return null;
    for (signs, signsOf(table, index).?) |*sign, text| sign.* = .of(text);
    return findNext(db, scratch, table, index, signs, values, &own.key);
}

/// A row other than `own` for which all operators are true.
fn findNext(
    db: *Database,
    scratch: Allocator,
    table: *const TableInfo,
    index: *const IndexInfo,
    signs: []const Sign,
    values: []const Value,
    own: ?*const RowKey,
) EngineError!?Conflict {
    for (values) |value| if (value == .null_value) return null;
    const spans = spansOf(db, scratch, table, index, signs, values) catch |err|
        return Database.rowWriteError(err);
    var entries: table_index.SpanReader =
        .init(db.allocator, db.pages, index.root_page_id, spans);
    defer entries.deinit();
    var tree: btree.BTree = .init(db.pages, table.data_root_page_id);
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    while (entries.next() catch |err| return Database.rowWriteError(err)) |key| {
        try interrupt.goOn();
        if (own) |known| if (std.mem.eql(u8, known, &key)) continue;
        _ = arena.reset(.retain_capacity);
        const gpa = arena.allocator();
        const data = tree.get(gpa, &key) catch |err| return Database.rowWriteError(err);
        const row = Database.readRow(gpa, table, data orelse return EngineError.StorageError) catch
            return EngineError.StorageError;
        const others = try index_rule.valuesOf(db, gpa, table, index, row.values) orelse continue;
        const is_apart = for (signs, values, others) |sign, value, other| {
            if (other == .null_value or !sign.has(other, value)) break true;
        } else false;
        if (is_apart) continue;
        const copies = try scratch.alloc(Value, others.len);
        for (copies, others) |*copy, other| copy.* = try other.dupe(scratch);
        return .{ .key = key, .values = copies };
    }
    return null;
}

/// The entries of all rows for which the operators are true, and of some others.
fn spansOf(
    db: *Database,
    scratch: Allocator,
    table: *const TableInfo,
    index: *const IndexInfo,
    signs: []const Sign,
    values: []const Value,
) ![]const Span {
    var spans: std.ArrayList(Span) = .empty;
    if (index.entries() == .ranges) {
        const layout: range_entries.Layout = try .of(db, table, index);
        const place = layout.place;
        const group = try layout.groupOf(scratch, db.pages, values);
        const wanted: range_entries.Wanted = if (signs[place].relation()) |relation|
            .{ .relation = relation }
        else
            .equal;
        const is_limited =
            try range_entries.addSpans(scratch, &spans, group, wanted, values[place]);
        assert(is_limited); // Only `@>` and `<@` can ask for all of them.
        return table_index.joinSpans(spans.items);
    }
    const count = for (signs, 0..) |sign, i| {
        if (sign != .equal) break i;
    } else signs.len;
    const key = if (count == 0)
        ""
    else
        try table_index.keyOf(scratch, db.pages, values[0..count], values.len);
    const all: Span = try .ofPrefix(scratch, key);
    if (count == signs.len) return scratch.dupe(Span, &.{all});
    // The operator is `<>`. Those with the same value are between the others.
    const longer = values[0 .. count + 1];
    const same: Span =
        try .ofPrefix(scratch, try table_index.keyOf(scratch, db.pages, longer, values.len));
    try spans.append(scratch, .{ .low = all.low, .high = same.low });
    if (same.high) |high| try spans.append(scratch, .{ .low = high, .high = all.high });
    return table_index.joinSpans(spans.items);
}

/// The error for a row that cannot be with another one.
pub fn isBroken(
    db: *Database,
    table: *const TableInfo,
    index: *const IndexInfo,
    values: []const Value,
    other: Conflict,
    when: enum { writing_row, making_index },
) EngineError {
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const name = schema.ownName(index.index_name);
    const violation = EngineError.UniqueConstraintViolation;
    const err = switch (when) {
        .writing_row => db.failAs(
            "23P01",
            violation,
            "",
            "conflicting key value violates exclusion constraint \"{s}\"",
            .{name},
        ),
        .making_index => db.failAs(
            "23P01",
            violation,
            "",
            "could not create exclusion constraint \"{s}\"",
            .{name},
        ),
    };
    db.detail.about(.{ .table = table.name, .constraint = name });
    if (!try access.mayShow(db, table, .{ .index = index })) {
        db.detail.explain("{s}", .{switch (when) {
            .writing_row => "Key conflicts with existing key.",
            .making_index => "Key conflicts exist.",
        }});
        return err;
    }
    const gpa = arena.allocator();
    const own = Database.keyText(gpa, table, index, values) catch return EngineError.OutOfMemory;
    const others = Database.keyText(gpa, table, index, other.values) catch
        return EngineError.OutOfMemory;
    switch (when) {
        .writing_row => db.detail.explain(
            "Key {f} conflicts with existing key {f}.",
            .{ own, others },
        ),
        .making_index => db.detail.explain("Key {f} conflicts with key {f}.", .{ own, others }),
    }
    return err;
}

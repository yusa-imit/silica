//! Foreign keys: columns of a table, the child, that name a row of another table, the parent. Both
//! can be the same table. What a statement does with the rows is in `cascade.zig`.
//!
//! Both tables know of a foreign key. The child has it as a constraint, and the parent has the name
//! of the child. So a write sees in its own table whether there is anything to look after.

const std = @import("std");
const Allocator = std.mem.Allocator;

const access = @import("access.zig");
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const ColumnInfo = catalog.ColumnInfo;
const Constraint = catalog.Constraint;
const TypeName = @import("cast_failure.zig").TypeName;
const constraint_mod = @import("constraint.zig");
const column_names = @import("column_names.zig");
const deferrable_key = @import("deferrable_key.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const ForeignKey = catalog.ForeignKey;
const IndexInfo = catalog.IndexInfo;
const StoredEntry = Database.RowScan.StoredEntry;
const partition_alter = @import("partition_alter.zig");
const partition_define = @import("partition_define.zig");
const relation = @import("relation.zig");
const schema = @import("schema.zig");
const table_index = @import("table_index.zig");
const materialized_view = @import("materialized_view.zig");
const temporary = @import("temporary.zig");
const TableInfo = catalog.TableInfo;
const Value = @import("executor.zig").Value;

pub fn hasAny(table: *const TableInfo) bool {
    for (table.constraints) |constraint| if (constraint.rule == .foreign_key) return true;
    return false;
}

// ── Definition ──

/// The foreign keys of a new table. `gpa` is an arena.
pub fn ofTable(
    db: *Database,
    gpa: Allocator,
    stmt: *const ast.CreateTableStmt,
) EngineError![]Constraint {
    const table = catalog.tableFromAst(gpa, null, stmt) catch |err|
        return Database.catalogError(err);
    var keys: std.ArrayList(Constraint) = .empty;
    for (stmt.columns) |*definition| {
        try keys.appendSlice(gpa, try ofColumn(db, gpa, &table, definition));
    }
    for (stmt.table_constraints) |constraint| {
        if (constraint.rule != .foreign_key) continue;
        const definition = constraint.rule.foreign_key;
        const key = try resolve(db, gpa, &table, constraint.name, definition);
        try keys.append(gpa, .{
            .name = constraint.name orelse "",
            .rule = .{ .foreign_key = key },
            .flags = constraint.flags,
        });
    }
    return keys.items;
}

/// The foreign keys of a new column. `table` has it already.
pub fn ofColumn(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    definition: *const ast.ColumnDef,
) EngineError![]Constraint {
    var keys: std.ArrayList(Constraint) = .empty;
    for (definition.constraints) |constraint| {
        if (constraint.rule != .foreign_key) continue;
        const key = try resolve(db, gpa, table, constraint.name, .{
            .columns = try gpa.dupe([]const u8, &.{definition.name}),
            .references = constraint.rule.foreign_key,
        });
        try keys.append(gpa, .{
            .name = constraint.name orelse "",
            .rule = .{ .foreign_key = key },
            .flags = constraint.flags,
        });
    }
    return keys.items;
}

/// Find what a foreign key names, or refuse one that could not be kept.
fn resolve(
    db: *Database,
    gpa: Allocator,
    child: *const TableInfo,
    name: ?[]const u8,
    definition: ast.ForeignKey,
) EngineError!ForeignKey {
    const references = &definition.references;
    if (std.mem.eql(u8, references.table, child.name)) {
        return resolveIn(db, gpa, child, child, name, definition);
    }
    try checkKind(db, references.table);
    const parent = try db.openTable(references.table);
    defer parent.deinit(db.allocator);
    try materialized_view.checkUse(db, &parent, .reference);
    return resolveIn(db, gpa, child, &parent, name, definition);
}

fn checkKind(db: *Database, name: []const u8) EngineError!void {
    const kind = try relation.kindOf(db, name) orelse return;
    if (kind != .view and kind != .sequence) return;
    const text = "referenced relation \"{s}\" is not a table";
    return db.refuse("42809", name, text, .{schema.ownName(name)});
}

fn resolveIn(
    db: *Database,
    gpa: Allocator,
    child: *const TableInfo,
    parent: *const TableInfo,
    /// Null if the statement gives none.
    name: ?[]const u8,
    definition: ast.ForeignKey,
) EngineError!ForeignKey {
    const invalid = EngineError.InvalidForeignKey;
    const references = &definition.references;
    const parent_name = schema.ownName(parent.name);
    const own_key = if (references.columns.len > 0) references.columns else parent.primaryKey();
    const named = own_key orelse {
        const text = "there is no primary key for referenced table \"{s}\"";
        return db.failAs("42704", invalid, references.table, text, .{parent_name});
    };
    try checkNames(db, child, definition.columns, "referencing-columns");
    try checkNames(db, parent, named, "referenced-columns");
    const child_places = try placesOf(gpa, child, definition.columns);
    const parent_places = try placesOf(gpa, parent, named);
    const index = uniqueIndex(parent, parent_places) orelse {
        const text = "there is no unique constraint matching given keys for referenced table " ++
            "\"{s}\"";
        return db.fail(invalid, references.table, text, .{parent_name});
    };
    if (deferrable_key.isIndex(parent, &index)) {
        const kind = if (references.columns.len > 0) "unique constraint" else "primary key";
        const text = "cannot use a deferrable {s} for referenced table \"{s}\"";
        return db.refuse("55000", references.table, text, .{ kind, parent_name });
    }
    if (child_places.len != parent_places.len) {
        const text = "number of referencing and referenced columns for foreign key disagree";
        return db.fail(invalid, references.table, text, .{});
    }

    const changes_child = references.on_update != .no_action and references.on_update != .restrict;
    const clears_child =
        references.on_delete == .set_null or references.on_delete == .set_default;
    const columns = try gpa.alloc([]const u8, child_places.len);
    const parent_columns = try gpa.alloc([]const u8, child_places.len);
    for (columns, parent_columns, child_places, parent_places) |*own, *other, from, to| {
        const column = &child.columns[from];
        // The action could not write it.
        if (column.flags.is_generated and (changes_child or clears_child)) {
            const text = "a foreign key cannot change column \"{s}\", which is a generated column";
            return db.refuse("42601", column.name, text, .{column.name});
        }
        own.* = try gpa.dupe(u8, column.name);
        other.* = try gpa.dupe(u8, parent.columns[to].name);
    }
    const key: ForeignKey = .{
        .columns = columns,
        .parent = references.table,
        .parent_columns = parent_columns,
        .is_full = references.is_full,
        .on_delete = references.on_delete,
        .on_update = references.on_update,
        .cleared_columns = try clearedColumns(db, gpa, child, columns, references),
    };
    for (child_places, parent_places) |from, to| {
        const column = &child.columns[from];
        const wanted = &parent.columns[to];
        if (canName(column, wanted)) continue;
        const new: Constraint = .{ .rule = .{ .foreign_key = key } };
        const own_name = name orelse try constraint_mod.madeName(gpa, child, &new, 0);
        return cannotName(db, own_name, column, wanted);
    }
    return key;
}

fn cannotName(
    db: *Database,
    name: []const u8,
    column: *const ColumnInfo,
    wanted: *const ColumnInfo,
) EngineError {
    const text = "foreign key constraint \"{s}\" cannot be implemented";
    const err = db.fail(EngineError.TypeMismatch, column.name, text, .{name});
    const own_type: TypeName = .{ .target = .ofColumn(column) };
    const wanted_type: TypeName = .{ .target = .ofColumn(wanted) };
    const why = "Key columns \"{s}\" and \"{s}\" are of incompatible types: {f} and {f}.";
    db.detail.explain(why, .{ column.name, wanted.name, own_type, wanted_type });
    return err;
}

fn checkNames(
    db: *Database,
    table: *const TableInfo,
    names: []const []const u8,
    comptime which: []const u8,
) EngineError!void {
    for (names, 0..) |name, i| {
        if (table.columnIndex(name) == null) {
            const text = "column \"{s}\" referenced in foreign key constraint does not exist";
            return db.fail(EngineError.ColumnNotFound, name, text, .{name});
        }
        for (names[0..i]) |other| if (std.ascii.eqlIgnoreCase(name, other)) {
            const text = "foreign key " ++ which ++ " list must not contain duplicates";
            return db.fail(EngineError.InvalidForeignKey, name, text, .{});
        };
    }
}

/// The places of columns in their table. None can be there twice.
/// The columns of `ON DELETE SET NULL (column)`, each of them once.
fn clearedColumns(
    db: *Database,
    gpa: Allocator,
    child: *const TableInfo,
    key: []const []const u8,
    references: *const ast.References,
) EngineError![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    for (references.cleared_columns) |name| {
        const place = child.columnIndex(name) orelse {
            const text = "column \"{s}\" referenced in foreign key constraint does not exist";
            return db.failAs("42703", EngineError.ColumnNotFound, name, text, .{name});
        };
        const own_name = child.columns[place].name;
        if (!column_names.has(key, own_name)) {
            const text = "column \"{s}\" referenced in ON DELETE SET action must be part of " ++
                "foreign key";
            return db.refuse("42P10", name, text, .{own_name});
        }
        if (column_names.has(names.items, own_name)) continue;
        try names.append(gpa, try gpa.dupe(u8, own_name));
    }
    return names.toOwnedSlice(gpa);
}

fn placesOf(
    gpa: Allocator,
    table: *const TableInfo,
    names: []const []const u8,
) EngineError![]const u16 {
    const places = try gpa.alloc(u16, names.len);
    for (places, names, 0..) |*place, name, i| {
        place.* = table.columnIndex(name) orelse return EngineError.ColumnNotFound;
        if (std.mem.findScalar(u16, places[0..i], place.*) != null) {
            return EngineError.InvalidForeignKey;
        }
    }
    return places;
}

/// The index that allows no two rows with the same values in these columns.
fn uniqueIndex(table: *const TableInfo, places: []const u16) ?IndexInfo {
    var deferrable: ?IndexInfo = null;
    for (table.indexes) |*index| {
        if (!index.hasColumns(places) or !index.allowsOne()) continue;
        if (index.state != .valid) continue; // Partitions are without it.
        if (!deferrable_key.isIndex(table, index)) return index.*;
        deferrable = index.*;
    }
    return deferrable;
}

/// Whether the values of a column can be those of another one without a loss. As in PostgreSQL, a
/// NUMERIC cannot name an INTEGER: which one would 1.5 be?
fn canName(child: *const ColumnInfo, parent: *const ColumnInfo) bool {
    if (isSameType(child, parent)) return true;
    return switch (parent.column_type) {
        .numeric => child.column_type == .integer,
        .real => child.column_type == .integer or child.column_type == .numeric,
        .timestamp => child.column_type == .date or child.column_type == .timestamptz,
        .timestamptz => child.column_type == .date or child.column_type == .timestamp,
        else => false,
    };
}

/// Whether equal values of two columns have the same key in an index.
fn isSameType(a: *const ColumnInfo, b: *const ColumnInfo) bool {
    if (a.column_type == .untyped or b.column_type == .untyped) return true;
    if (a.column_type != b.column_type) return false;
    return a.column_type != .array or a.modifier.element == b.modifier.element;
}

// ── Rows ──

/// A foreign key with the places of its columns.
pub const Reference = struct {
    /// The name of the constraint.
    name: []const u8,
    flags: ast.ConstraintFlags,
    key: ForeignKey,
    child: *const TableInfo,
    parent: *const TableInfo,
    /// The unique index of the parent.
    index: IndexInfo,
    /// The columns of the child, in the order in which `index` has those of the parent.
    places: []const u16,
    /// The ones of `places` that ON DELETE SET NULL or SET DEFAULT changes.
    cleared_places: []const u16,
    /// Finds the rows of the child with a key, if there is one.
    child_index: ?ChildIndex,

    pub const ChildIndex = struct {
        index: IndexInfo,
        /// For each of its first columns, the one of the parent with the same values.
        parent_places: []const u16,
    };

    /// `gpa` is an arena. The tables have to live as long as the result.
    pub fn init(
        gpa: Allocator,
        constraint: Constraint,
        child: *const TableInfo,
        parent: *const TableInfo,
    ) EngineError!Reference {
        const key = constraint.rule.foreign_key;
        const child_places = try placesOf(gpa, child, key.columns);
        const parent_places = try placesOf(gpa, parent, key.parent_columns);
        const index = uniqueIndex(parent, parent_places) orelse return EngineError.StorageError;
        const places = try gpa.alloc(u16, child_places.len);
        for (places, 0..) |*place, i| {
            const at = std.mem.findScalar(u16, parent_places, index.columnAt(i)) orelse
                return EngineError.StorageError;
            place.* = child_places[at];
        }
        const cleared = key.cleared_columns;
        return .{
            .name = constraint.name,
            .flags = constraint.flags,
            .key = key,
            .child = child,
            .parent = parent,
            .index = index,
            .places = places,
            .cleared_places = if (cleared.len > 0) try placesOf(gpa, child, cleared) else places,
            .child_index = try findChildIndex(gpa, child, parent, child_places, parent_places),
        };
    }

    fn findChildIndex(
        gpa: Allocator,
        child: *const TableInfo,
        parent: *const TableInfo,
        child_places: []const u16,
        parent_places: []const u16,
    ) EngineError!?ChildIndex {
        for (child_places, parent_places) |from, to| {
            if (!isSameType(&child.columns[from], &parent.columns[to])) return null;
        }
        const count = child_places.len;
        const order = try gpa.alloc(u16, count);
        for (child.indexes) |index| {
            if (index.state != .valid or !index.hasRowEntries() or !index.isPlain()) continue;
            if (index.columnCount() < count) continue;
            // An index has no column twice, so these are all of the key.
            for (order, 0..) |*place, i| {
                const at = std.mem.findScalar(u16, child_places, index.columnAt(i)) orelse break;
                place.* = parent_places[at];
            } else return .{ .index = index, .parent_places = order };
        }
        return null;
    }

    /// The key of the row that a row of the child names. Null if one of the values is NULL: then it
    /// names none. But with MATCH FULL all of them have to be NULL for that.
    pub fn keyOfChild(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        row: []const Value,
    ) EngineError!?[]const u8 {
        const values = try self.valuesOfChild(gpa, row) orelse return null;
        return table_index.keyOf(gpa, db.pages, values, values.len) catch |err|
            return Database.rowWriteError(err);
    }

    /// The values of the row that a row of the child names, in the order of `index`.
    fn valuesOfChild(
        self: *const Reference,
        gpa: Allocator,
        row: []const Value,
    ) EngineError!?[]const Value {
        const values = try gpa.alloc(Value, self.places.len);
        const is_mixed = self.isMixed(row);
        for (values, self.places, 0..) |*value, place, i| {
            value.* = row[place];
            if (value.* == .null_value) if (is_mixed) continue else return null;
            const column = &self.parent.columns[self.index.columnAt(i)];
            if (isSameType(&self.child.columns[place], column)) continue;
            // Without the length or the scale of the column, which could change the value.
            const target: cast.Target = .{ .column_type = column.column_type };
            value.* = cast.cast(gpa, value.*, target, .assignment) catch |err|
                return engine.evalError(err);
        }
        return values;
    }

    /// Whether a row of the child has a NULL and another value where MATCH FULL forbids both.
    fn isMixed(self: *const Reference, row: []const Value) bool {
        if (!self.key.is_full) return false;
        var null_count: usize = 0;
        for (self.places) |place| null_count += @intFromBool(row[place] == .null_value);
        return null_count > 0 and null_count < self.places.len;
    }

    /// Whether the row that a row of the child names is there. Yes if it names none.
    pub fn hasParentOf(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        row: []const Value,
    ) EngineError!bool {
        const values = try self.valuesOfChild(gpa, row) orelse return true;
        return self.isThere(db, gpa, values);
    }

    /// Whether a row of the parent has a key. `values` have the order of `index`.
    fn isThere(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        values: []const Value,
    ) EngineError!bool {
        for (values) |value| if (value == .null_value) return false;
        const index = try self.indexFor(db, gpa, values) orelse return false;
        const key = table_index.keyOf(gpa, db.pages, values, values.len) catch |err|
            return Database.rowWriteError(err);
        const root = index.root_page_id;
        const found = table_index.findRow(db.allocator, db.pages, root, key) catch |err|
            return Database.rowWriteError(err);
        db.usage.noteSearch(root, @intFromBool(found != null), @intFromBool(found != null));
        db.allocator.free(found orelse return false);
        return true;
    }

    /// The index that would have a key: that of the parent, or of a partition of it. Null if no
    /// partition takes the key, which has all that they are divided by.
    fn indexFor(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        values: []const Value,
    ) EngineError!?*const IndexInfo {
        if (!self.parent.isPartitioned()) return &self.index;
        const row = try gpa.alloc(Value, self.parent.columns.len);
        @memset(row, .null_value);
        for (values, 0..) |value, i| row[self.index.columnAt(i)] = value;
        const name = self.parent.name;
        const leaf = try db.partition_routes.leafFor(db, gpa, name, row) orelse return null;
        for (leaf.indexes) |*index| {
            if (!index.allowsOne() or !index.isPlain()) continue;
            if (index.columnCount() != values.len) continue;
            const has_order = for (0..values.len) |i| {
                if (index.columnAt(i) != self.index.columnAt(i)) break false;
            } else true;
            if (has_order) return index;
        }
        return EngineError.StorageError;
    }

    /// The key by which rows of the child name a row of the parent. Null if none can.
    pub fn keyOfParent(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        row: []const Value,
    ) EngineError!?[]const u8 {
        const values = try self.valuesOfParent(gpa, row) orelse return null;
        return table_index.keyOf(gpa, db.pages, values, values.len) catch |err|
            return Database.rowWriteError(err);
    }

    fn valuesOfParent(
        self: *const Reference,
        gpa: Allocator,
        row: []const Value,
    ) Allocator.Error!?[]const Value {
        const values = try gpa.alloc(Value, self.places.len);
        for (values, 0..) |*value, i| {
            value.* = row[self.index.columnAt(i)];
            if (value.* == .null_value) return null;
        }
        return values;
    }

    /// Whether a row of the parent has the key that `row` had there. No if a value is NULL.
    pub fn hasKeyOf(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        row: []const Value,
    ) EngineError!bool {
        const values = try self.valuesOfParent(gpa, row) orelse return false;
        return self.isThere(db, gpa, values);
    }

    /// Refuse a row of the child that names a row which is not there.
    pub fn check(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        row: []const Value,
    ) EngineError!void {
        if (!try self.hasParentOf(db, gpa, row)) return self.noParent(db, gpa, row);
    }

    /// See the function with the same name.
    fn checkGoing(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        partition_name: []const u8,
    ) EngineError!void {
        var scan: Database.RowScan = undefined;
        try scan.init(db, self.child);
        defer scan.deinit();
        while (try scan.next()) |row| {
            const values = try self.valuesOfChild(scan.scratch.allocator(), row.values) orelse
                continue;
            if (!try self.isThere(db, scan.scratch.allocator(), values)) continue;
            const text = "removing partition \"{s}\" violates foreign key constraint \"{s}\"";
            const args = .{ schema.ownName(partition_name), self.name };
            const err = db.fail(EngineError.ForeignKeyViolation, "", text, args);
            const child = schema.ownName(try self.tableOfKey(db, gpa));
            const parent_row = try gpa.alloc(Value, self.parent.columns.len);
            @memset(parent_row, .null_value);
            for (values, 0..) |value, i| parent_row[self.index.columnAt(i)] = value;
            const key = try keyText(gpa, self.parent, self.key.parent_columns, parent_row);
            db.detail.explain("Key {f} is still referenced from table \"{s}\".", .{ key, child });
            db.detail.about(.{ .table = self.child.name, .constraint = self.name });
            return err;
        }
    }

    /// The rows of the child that name the row with `key`, but not more than `count_max`. `old` is
    /// that row, of which only the key matters. `gpa` is an arena.
    pub fn rowsWith(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        key: []const u8,
        old: []const Value,
        count_max: usize,
    ) EngineError![]const StoredEntry {
        var rows: std.ArrayList(StoredEntry) = .empty;
        var scan: Database.RowScan = undefined;
        try scan.init(db, self.child);
        defer scan.deinit();
        const found = self.child_index orelse {
            while (try scan.next()) |row| {
                const own = try self.keyOfChild(db, scan.scratch.allocator(), row.values);
                if (!std.mem.eql(u8, own orelse continue, key)) continue;
                try rows.append(gpa, try row.dupe(gpa));
                if (rows.items.len == count_max) break;
            }
            return rows.items;
        };

        const values = try gpa.alloc(Value, found.parent_places.len);
        for (values, found.parent_places) |*value, place| value.* = old[place];
        const column_count = found.index.columnCount();
        const child_key = table_index.keyOf(gpa, db.pages, values, column_count) catch |err|
            return Database.rowWriteError(err);
        const root = found.index.root_page_id;
        const row_keys = table_index.findRows(gpa, db.pages, root, child_key, count_max) catch |err|
            return Database.rowWriteError(err);
        db.usage.noteSearch(root, row_keys.len, row_keys.len);
        for (row_keys) |row_key| {
            const row = try scan.find(row_key) orelse continue;
            try rows.append(gpa, try row.dupe(gpa));
        }
        return rows.items;
    }

    /// The error for a row of the child.
    pub fn noParent(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        row: []const Value,
    ) EngineError {
        const text = "insert or update on table \"{s}\" violates foreign key constraint \"{s}\"";
        const args = .{ schema.ownName(self.child.name), self.name };
        const err = db.fail(EngineError.ForeignKeyViolation, "", text, args);
        db.detail.about(.{ .table = self.child.name, .constraint = self.name });
        if (self.isMixed(row)) {
            const why = "MATCH FULL does not allow mixing of null and nonnull key values.";
            db.detail.explain(why, .{});
            return err;
        }
        const key = try keyText(gpa, self.child, self.key.columns, row);
        const parent = schema.ownName(self.parent.name);
        if (try access.mayShow(db, self.child, .{ .columns = self.key.columns }))
            db.detail.explain("Key {f} is not present in table \"{s}\".", .{ key, parent })
        else
            db.detail.explain("Key is not present in table \"{s}\".", .{parent});
        return err;
    }

    /// The error for a row of the parent that has to stay.
    pub fn isNamed(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        row: []const Value,
    ) EngineError {
        const text = "update or delete on table \"{s}\" violates foreign key constraint \"{s}\" " ++
            "on table \"{s}\"";
        const child_name = try self.tableOfKey(db, gpa);
        const child = schema.ownName(child_name);
        const args = .{ schema.ownName(self.parent.name), self.name, child };
        const err = db.fail(EngineError.ForeignKeyViolation, "", text, args);
        const key = try keyText(gpa, self.parent, self.key.parent_columns, row);
        db.detail.about(.{ .table = child_name, .constraint = self.name });
        if (try access.mayShow(db, self.parent, .{ .columns = self.key.parent_columns }))
            db.detail.explain("Key {f} is still referenced from table \"{s}\".", .{ key, child })
        else
            db.detail.explain("Key is still referenced from table \"{s}\".", .{child});
        return err;
    }

    /// The table that has the key. For a partition, it is the one that it has the key from.
    pub fn tableOfKey(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
    ) EngineError![]const u8 {
        const key = &self.key;
        var result = self.child.name;
        var next = self.child.parent;
        while (next.len > 0) {
            const table = try db.openTable(next);
            defer table.deinit(db.allocator);
            const has_key = for (table.constraints) |*constraint| {
                if (constraint.rule != .foreign_key) continue;
                const own = &constraint.rule.foreign_key;
                if (!std.mem.eql(u8, own.parent, key.parent)) continue;
                if (own.columns.len != key.columns.len) continue;
                for (own.columns, key.columns) |a, b| {
                    if (!std.mem.eql(u8, a, b)) break;
                } else break true;
            } else false;
            if (!has_key) break;
            result = try gpa.dupe(u8, table.name);
            next = try gpa.dupe(u8, table.parent);
        }
        return result;
    }

    fn keyText(
        gpa: Allocator,
        table: *const TableInfo,
        names: []const []const u8,
        row: []const Value,
    ) EngineError!engine.KeyText {
        const values = try gpa.alloc(Value, names.len);
        for (values, names) |*value, name| {
            value.* = row[table.columnIndex(name) orelse return EngineError.ColumnNotFound];
        }
        return .init(gpa, names, values);
    }
};

// ── Changes of tables ──

/// The foreign keys that ALTER TABLE gives to a table with rows.
pub const Added = struct {
    references: []const Reference,
    /// Those that are not the table itself.
    parents: []const TableInfo,

    /// `gpa` is an arena. `child` has to live as long as the result.
    pub fn init(
        db: *Database,
        gpa: Allocator,
        child: *const TableInfo,
        keys: []const Constraint,
    ) EngineError!Added {
        const references = try gpa.alloc(Reference, keys.len);
        const parents = try gpa.alloc(TableInfo, keys.len);
        var parent_count: usize = 0;
        errdefer for (parents[0..parent_count]) |*parent| parent.deinit(db.allocator);
        for (references, keys) |*reference, key| {
            const named = key.rule.foreign_key.parent;
            const parent = if (std.mem.eql(u8, named, child.name)) child else other: {
                const parent = &parents[parent_count];
                parent.* = db.catalog.getTable(named) catch |err|
                    return Database.catalogError(err);
                parent_count += 1;
                break :other parent;
            };
            reference.* = try .init(gpa, key, child, parent);
        }
        return .{ .references = references, .parents = parents[0..parent_count] };
    }

    pub fn deinit(self: *const Added, db: *Database) void {
        for (self.parents) |*parent| parent.deinit(db.allocator);
    }

    pub fn check(
        self: *const Added,
        db: *Database,
        gpa: Allocator,
        row: []const Value,
    ) EngineError!void {
        for (self.references) |*reference| {
            // A new column that is UNIQUE and names itself. Its index has no pages yet.
            const has_pages = reference.index.root_page_id != 0 or reference.parent.isPartitioned();
            if (!has_pages) continue;
            try reference.check(db, gpa, row);
        }
    }
};

/// ALTER TABLE ... ADD FOREIGN KEY. The rows that are there have to follow it.
pub fn addToTable(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    name: []const u8,
    definition: ast.ForeignKey,
    flags: ast.ConstraintFlags,
) EngineError!void {
    const own_name = if (name.len > 0) name else null;
    const key = try resolve(db, gpa, table, own_name, definition);
    var keys = [_]Constraint{
        .{ .name = name, .rule = .{ .foreign_key = key }, .flags = flags },
    };
    try giveNames(db, gpa, table, &keys);
    try checkRows(db, gpa, table, &keys);
    try add(db, gpa, table.name, &keys);
}

/// The rows that are there have to follow the foreign keys, but not those that are NOT VALID.
pub fn checkRows(
    db: *Database,
    gpa: Allocator,
    child: *const TableInfo,
    keys: []const Constraint,
) EngineError!void {
    var valid: std.ArrayList(Constraint) = .empty;
    for (keys) |key| if (!key.flags.is_not_valid) try valid.append(gpa, key);
    if (valid.items.len == 0) return;
    const added: Added = try .init(db, gpa, child, valid.items);
    defer added.deinit(db);
    var scan: Database.RowScan = undefined;
    try scan.init(db, child);
    defer scan.deinit();
    while (try scan.next()) |row| try added.check(db, scan.scratch.allocator(), row.values);
}

/// For a table with columns that have got another type: their foreign keys, and those that name
/// them, have to fit still, and so do the values.
pub fn checkAgain(
    db: *Database,
    gpa: Allocator,
    table_name: []const u8,
    columns: []const []const u8,
) EngineError!void {
    const table = try db.openTable(table_name);
    defer table.deinit(db.allocator);
    try checkKeys(db, gpa, &table, table_name, columns);
    for (table.children) |name| {
        if (std.mem.eql(u8, name, table_name)) continue;
        const child = try db.openTable(name);
        defer child.deinit(db.allocator);
        try checkKeys(db, gpa, &child, table_name, columns);
    }
}

/// `child` can be the table with the changed columns itself.
fn checkKeys(
    db: *Database,
    gpa: Allocator,
    child: *const TableInfo,
    table_name: []const u8,
    changed: []const []const u8,
) EngineError!void {
    var keys: std.ArrayList(Constraint) = .empty;
    for (child.constraints) |constraint| {
        if (constraint.rule != .foreign_key) continue;
        const key = &constraint.rule.foreign_key;
        const is_changed = for (key.columns, key.parent_columns) |name, parent_name| {
            if (std.mem.eql(u8, child.name, table_name) and column_names.has(changed, name)) {
                break true;
            }
            if (std.mem.eql(u8, key.parent, table_name) and
                column_names.has(changed, parent_name)) break true;
        } else false;
        if (is_changed) try keys.append(gpa, constraint);
    }
    if (keys.items.len == 0) return;
    const added: Added = try .init(db, gpa, child, keys.items);
    defer added.deinit(db);
    for (added.references, keys.items) |*reference, *key| {
        for (reference.places, 0..) |from, i| {
            const column = &child.columns[from];
            const wanted = &reference.parent.columns[reference.index.columnAt(i)];
            if (!canName(column, wanted)) return cannotName(db, key.name, column, wanted);
        }
    }
    try checkRows(db, gpa, child, keys.items);
}

pub fn giveNames(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    keys: []Constraint,
) EngineError!void {
    constraint_mod.giveNames(gpa, &db.catalog, table, keys) catch |err|
        return Database.catalogError(err);
}

/// Store new foreign keys, which have names. The rows of the table have to follow them already.
pub fn add(
    db: *Database,
    gpa: Allocator,
    table_name: []const u8,
    keys: []const Constraint,
) EngineError!void {
    if (keys.len == 0) return;
    const is_temporary = temporary.isName(table_name);
    for (keys) |*key| {
        if (temporary.isName(key.rule.foreign_key.parent) == is_temporary) continue;
        const kind = if (is_temporary) "temporary" else "permanent";
        const text = "constraints on {s} tables may reference only {s} tables";
        return db.refuse("42P16", "", text, .{ kind, kind });
    }
    try changeTable(db, gpa, table_name, AddConstraints{ .constraints = keys });
    for (keys) |*key| {
        const parent = key.rule.foreign_key.parent;
        try changeTable(db, gpa, parent, AddChild{ .name = table_name });
    }
}

/// Store another version of a table. `change` has a function that makes it.
fn changeTable(
    db: *Database,
    gpa: Allocator,
    name: []const u8,
    change: anytype,
) EngineError!void {
    const table = db.catalog.getTable(name) catch |err| return Database.catalogError(err);
    defer table.deinit(db.allocator);
    var altered = table;
    try change.apply(gpa, &altered);
    db.catalog.replaceTable(&altered) catch |err| return Database.catalogError(err);
}

const AddConstraints = struct {
    constraints: []const Constraint,

    fn apply(self: AddConstraints, gpa: Allocator, table: *TableInfo) Allocator.Error!void {
        const old = table.constraints;
        table.constraints = try std.mem.concat(gpa, Constraint, &.{ old, self.constraints });
    }
};

const AddChild = struct {
    name: []const u8,

    fn apply(self: AddChild, gpa: Allocator, table: *TableInfo) Allocator.Error!void {
        if (hasTable(table.children, self.name)) return;
        table.children = try std.mem.concat(gpa, []const u8, &.{ table.children, &.{self.name} });
    }
};

const RemoveChild = struct {
    name: []const u8,

    fn apply(self: RemoveChild, gpa: Allocator, table: *TableInfo) Allocator.Error!void {
        var rest: std.ArrayList([]const u8) = .empty;
        for (table.children) |name| {
            if (!std.mem.eql(u8, name, self.name)) try rest.append(gpa, name);
        }
        table.children = rest.items;
    }
};

/// Gives a table another name wherever a table mentions it.
const RenameTable = struct {
    old: []const u8,
    new: []const u8,

    fn apply(self: RenameTable, gpa: Allocator, table: *TableInfo) Allocator.Error!void {
        const children = try gpa.dupe([]const u8, table.children);
        for (children) |*name| {
            if (std.mem.eql(u8, name.*, self.old)) name.* = self.new;
        }
        const constraints = try gpa.dupe(Constraint, table.constraints);
        for (constraints) |*constraint| {
            if (constraint.rule != .foreign_key) continue;
            const key = &constraint.rule.foreign_key;
            if (std.mem.eql(u8, key.parent, self.old)) key.parent = self.new;
        }
        table.children = children;
        table.constraints = constraints;
    }
};

/// Gives a column of `parent` another name in the foreign keys that name it.
const RenameColumn = struct {
    parent: []const u8,
    old: []const u8,
    new: []const u8,

    fn apply(self: RenameColumn, gpa: Allocator, table: *TableInfo) Allocator.Error!void {
        const constraints = try gpa.dupe(Constraint, table.constraints);
        for (constraints) |*constraint| {
            if (constraint.rule != .foreign_key) continue;
            const key = &constraint.rule.foreign_key;
            if (!std.mem.eql(u8, key.parent, self.parent)) continue;
            key.parent_columns =
                try column_names.renamed(gpa, key.parent_columns, self.old, self.new);
        }
        table.constraints = constraints;
    }
};

pub fn hasTable(names: []const []const u8, wanted: []const u8) bool {
    for (names) |name| if (std.mem.eql(u8, name, wanted)) return true;
    return false;
}

/// The other tables that a table names in its foreign keys, or that name it.
fn neighbors(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
) EngineError![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    try names.appendSlice(gpa, table.children);
    for (table.constraints) |constraint| {
        if (constraint.rule != .foreign_key) continue;
        try names.append(gpa, constraint.rule.foreign_key.parent);
    }
    var others: std.ArrayList([]const u8) = .empty;
    for (names.items) |name| {
        if (std.mem.eql(u8, name, table.name) or hasTable(others.items, name)) continue;
        const found = try openTable(db, name) orelse continue;
        found.deinit(db.allocator);
        try others.append(gpa, name);
    }
    return others.items;
}

/// `table` is the table with its old name. The catalog has the new one already.
pub fn renameTable(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    new_name: []const u8,
) EngineError!void {
    const change: RenameTable = .{ .old = table.name, .new = new_name };
    if (hasTable(table.children, table.name)) try changeTable(db, gpa, new_name, change);
    for (try neighbors(db, gpa, table)) |name| try changeTable(db, gpa, name, change);
}

/// `table` is the table before the change. The catalog has the new name of the column already.
pub fn renameColumn(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    old_name: []const u8,
    new_name: []const u8,
) EngineError!void {
    const change: RenameColumn = .{ .parent = table.name, .old = old_name, .new = new_name };
    if (hasTable(table.children, table.name)) try changeTable(db, gpa, table.name, change);
    for (try neighbors(db, gpa, table)) |name| try changeTable(db, gpa, name, change);
}

/// The foreign keys that name the rows of a table, one after another.
const Naming = struct {
    db: *Database,
    parent: *const TableInfo,
    /// How many of the children have been opened, the last one of them in `child`.
    opened: usize = 0,
    child: ?TableInfo = null,
    constraint: usize = 0,

    fn next(self: *Naming) EngineError!?*const Constraint {
        while (true) {
            if (self.child) |*child| {
                while (self.constraint < child.constraints.len) {
                    const constraint = &child.constraints[self.constraint];
                    self.constraint += 1;
                    if (constraint.rule != .foreign_key) continue;
                    const parent = constraint.rule.foreign_key.parent;
                    if (std.mem.eql(u8, parent, self.parent.name)) return constraint;
                }
            }
            if (self.opened == self.parent.children.len) return null;
            const name = self.parent.children[self.opened];
            self.close();
            self.opened += 1;
            self.constraint = 0;
            self.child = try openTable(self.db, name);
        }
    }

    fn close(self: *Naming) void {
        if (self.child) |*child| child.deinit(self.db.allocator);
        self.child = null;
    }
};

/// Null if a table is not there. A damaged table can be dropped, and then its neighbors still have
/// its name.
pub fn openTable(db: *Database, name: []const u8) EngineError!?TableInfo {
    return db.catalog.getTable(name) catch |err| switch (err) {
        error.TableNotFound => null,
        else => Database.catalogError(err),
    };
}

/// A foreign key, with the table that has it.
pub const Needing = struct { table: []const u8, constraint: []const u8 };

/// Whether a partition has the key from its parent.
pub fn isFromParent(db: *Database, key: *const Needing) EngineError!bool {
    const table = try db.openTable(key.table);
    defer table.deinit(db.allocator);
    if (!table.isPartition()) return false;
    const parent = try db.openTable(table.parent);
    defer parent.deinit(db.allocator);
    const constraint = table.findConstraint(key.constraint) orelse return false;
    return partition_alter.originOf(&parent, &table, constraint) != null;
}

/// The foreign keys of other tables that name `parent`, or all of them that name one of its
/// columns. `gpa` is an arena.
pub fn namingOf(
    db: *Database,
    gpa: Allocator,
    parent: *const TableInfo,
    column: ?[]const u8,
) EngineError![]const Needing {
    var found: std.ArrayList(Needing) = .empty;
    var naming: Naming = .{ .db = db, .parent = parent };
    defer naming.close();
    while (try naming.next()) |constraint| {
        const child = naming.child.?.name;
        if (column) |name| {
            const names = constraint.rule.foreign_key.parent_columns;
            if (!column_names.has(names, name)) continue;
        } else if (std.mem.eql(u8, child, parent.name)) continue;
        try found.append(gpa, .{
            .table = try gpa.dupe(u8, child),
            .constraint = try gpa.dupe(u8, constraint.name),
        });
    }
    return found.items;
}

/// Whether two foreign keys say the same.
pub fn areSame(a: *const Constraint, b: *const Constraint) bool {
    const one = &a.rule.foreign_key;
    const other = &b.rule.foreign_key;
    return std.mem.eql(u8, one.parent, other.parent) and one.is_full == other.is_full and
        one.on_delete == other.on_delete and one.on_update == other.on_update and
        haveSameNames(one.columns, other.columns) and
        haveSameNames(one.cleared_columns, other.cleared_columns) and
        haveSameNames(one.parent_columns, other.parent_columns);
}

fn haveSameNames(a: []const []const u8, b: []const []const u8) bool {
    if (a.len != b.len) return false;
    return for (a, b) |x, y| {
        if (!std.mem.eql(u8, x, y)) break false;
    } else true;
}

/// Refuses to take a partition away from its table if rows name one of its rows. The rows would
/// have no parent then.
pub fn checkGoing(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    partition_name: []const u8,
) EngineError!void {
    var naming: Naming = .{ .db = db, .parent = table };
    defer naming.close();
    while (try naming.next()) |constraint| {
        const child = &naming.child.?;
        if (child.isPartitioned()) continue; // Its partitions have the rows and the key.
        for (try partition_define.leavesOf(db, gpa, partition_name)) |leaf| {
            const parent = try db.openTable(leaf);
            defer parent.deinit(db.allocator);
            const reference: Reference = try .init(gpa, constraint.*, child, &parent);
            try reference.checkGoing(db, gpa, partition_name);
        }
    }
    if (!table.isPartition()) return;
    const above = try db.openTable(table.parent);
    defer above.deinit(db.allocator);
    try checkGoing(db, gpa, &above, partition_name);
}

/// The foreign keys that find no unique index in `parent` for the columns that they name. `gpa` is
/// an arena.
pub fn needing(
    db: *Database,
    gpa: Allocator,
    parent: *const TableInfo,
) EngineError![]const Needing {
    var found: std.ArrayList(Needing) = .empty;
    var naming: Naming = .{ .db = db, .parent = parent };
    defer naming.close();
    while (try naming.next()) |constraint| {
        const names = constraint.rule.foreign_key.parent_columns;
        const places = try placesOf(gpa, parent, names);
        if (uniqueIndex(parent, places) != null) continue;
        try found.append(gpa, .{
            .table = try gpa.dupe(u8, naming.child.?.name),
            .constraint = try gpa.dupe(u8, constraint.name),
        });
    }
    return found.items;
}

/// Tell the parents of a table that only the foreign keys in `rest` are left.
pub fn forget(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    rest: []const Constraint,
) EngineError!void {
    var kept: std.ArrayList([]const u8) = .empty;
    for (rest) |constraint| {
        if (constraint.rule != .foreign_key) continue;
        try kept.append(gpa, constraint.rule.foreign_key.parent);
    }
    for (table.constraints) |constraint| {
        if (constraint.rule != .foreign_key) continue;
        const parent = constraint.rule.foreign_key.parent;
        if (hasTable(kept.items, parent)) continue;
        try kept.append(gpa, parent);
        const found = try openTable(db, parent) orelse continue;
        found.deinit(db.allocator);
        try changeTable(db, gpa, parent, RemoveChild{ .name = table.name });
    }
}

/// The tables that name rows of a table. For a partition, they name its parent, which can be among
/// `names`. `gpa` is an arena.
pub fn namingRowsOf(
    db: *Database,
    gpa: Allocator,
    names: []const []const u8,
    name: []const u8,
) EngineError![]const []const u8 {
    var all: std.ArrayList([]const u8) = .empty;
    var next = name;
    while (next.len > 0) {
        const table = try db.openTable(next);
        defer table.deinit(db.allocator);
        for (table.children) |child| try all.append(gpa, try gpa.dupe(u8, child));
        next = try gpa.dupe(u8, table.parent);
        if (hasTable(names, next)) break;
    }
    return all.items;
}

/// Refuse to remove all rows of tables that others name. As in PostgreSQL, those have to be among
/// the tables, whatever their rows are.
pub fn checkTruncate(db: *Database, names: []const []const u8) EngineError!void {
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    for (names) |name| {
        for (try namingRowsOf(db, arena.allocator(), names, name)) |child| {
            if (hasTable(names, child)) continue;
            const text = "cannot truncate a table referenced in a foreign key constraint";
            const err = db.failAs("0A000", EngineError.DependentObjects, name, text, .{});
            const own_child = schema.ownName(child);
            const explanation = "Table \"{s}\" references \"{s}\".";
            db.detail.explain(explanation, .{ own_child, schema.ownName(name) });
            const hint = "Truncate table \"{s}\" at the same time, or use TRUNCATE ... CASCADE.";
            db.detail.suggest(hint, .{own_child});
            return err;
        }
    }
}

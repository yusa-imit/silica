//! Foreign keys: columns of a table, the child, that name a row of another table, the parent. Both
//! can be the same table. What a statement does with the rows is in `cascade.zig`.
//!
//! Both tables know of a foreign key. The child has it as a constraint, and the parent has the name
//! of the child. So a write sees in its own table whether there is anything to look after.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const ColumnInfo = catalog.ColumnInfo;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const ForeignKey = catalog.ForeignKey;
const IndexInfo = catalog.IndexInfo;
const table_index = @import("table_index.zig");
const TableConstraintInfo = catalog.TableConstraintInfo;
const TableInfo = catalog.TableInfo;
const Value = @import("executor.zig").Value;

pub fn hasAny(table: *const TableInfo) bool {
    for (table.table_constraints) |constraint| if (constraint == .foreign_key) return true;
    return false;
}

// ── Definition ──

/// The foreign keys of a new table. `gpa` is an arena.
pub fn ofTable(
    db: *Database,
    gpa: Allocator,
    stmt: *const ast.CreateTableStmt,
) EngineError![]const ForeignKey {
    const table = catalog.tableFromAst(gpa, stmt) catch |err| return Database.catalogError(err);
    var keys: std.ArrayList(ForeignKey) = .empty;
    for (stmt.columns) |*definition| {
        try keys.appendSlice(gpa, try ofColumn(db, gpa, &table, definition));
    }
    for (stmt.table_constraints) |constraint| {
        if (constraint != .foreign_key) continue;
        try keys.append(gpa, try resolve(db, gpa, &table, constraint.foreign_key));
    }
    return keys.items;
}

/// The foreign keys of a new column. `table` has it already.
pub fn ofColumn(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    definition: *const ast.ColumnDef,
) EngineError![]const ForeignKey {
    var keys: std.ArrayList(ForeignKey) = .empty;
    for (definition.constraints) |constraint| {
        if (constraint != .foreign_key) continue;
        try keys.append(gpa, try resolve(db, gpa, table, .{
            .columns = try gpa.dupe([]const u8, &.{definition.name}),
            .references = constraint.foreign_key,
        }));
    }
    return keys.items;
}

/// Find what a foreign key names, or refuse one that could not be kept.
pub fn resolve(
    db: *Database,
    gpa: Allocator,
    child: *const TableInfo,
    definition: ast.ForeignKey,
) EngineError!ForeignKey {
    const references = &definition.references;
    if (std.mem.eql(u8, references.table, child.name)) {
        return resolveIn(db, gpa, child, child, definition);
    }
    const parent = try db.openTable(references.table);
    defer parent.deinit(db.allocator);
    return resolveIn(db, gpa, child, &parent, definition);
}

fn resolveIn(
    db: *Database,
    gpa: Allocator,
    child: *const TableInfo,
    parent: *const TableInfo,
    definition: ast.ForeignKey,
) EngineError!ForeignKey {
    const invalid = EngineError.InvalidForeignKey;
    const references = &definition.references;
    const named = if (references.columns.len > 0)
        references.columns
    else
        try primaryKey(gpa, parent) orelse {
            const text = "\"{s}\" has no PRIMARY KEY, so REFERENCES has to name columns";
            return db.failAs("42704", invalid, references.table, text, .{references.table});
        };
    try checkNames(db, child, definition.columns);
    try checkNames(db, parent, named);
    const child_places = try placesOf(gpa, child, definition.columns);
    const parent_places = try placesOf(gpa, parent, named);
    if (child_places.len != parent_places.len) {
        const text = "a foreign key has {d} columns, and names {d} of \"{s}\"";
        const args = .{ child_places.len, parent_places.len, references.table };
        return db.fail(invalid, references.table, text, args);
    }
    if (uniqueIndex(parent, parent_places) == null) {
        const text = "the columns that a foreign key names are no PRIMARY KEY or UNIQUE of \"{s}\"";
        return db.fail(invalid, references.table, text, .{references.table});
    }

    const changes_child = references.on_update != .no_action and references.on_update != .restrict;
    const clears_child =
        references.on_delete == .set_null or references.on_delete == .set_default;
    const columns = try gpa.alloc([]const u8, child_places.len);
    const parent_columns = try gpa.alloc([]const u8, child_places.len);
    for (columns, parent_columns, child_places, parent_places) |*name, *parent_name, from, to| {
        const column = &child.columns[from];
        const wanted = &parent.columns[to];
        if (!canName(column, wanted)) {
            const text = "column \"{s}\" is {t}, and cannot name \"{s}\" of \"{s}\", which is {t}";
            return db.fail(EngineError.TypeMismatch, column.name, text, .{
                column.name, column.column_type, wanted.name, parent.name, wanted.column_type,
            });
        }
        // The action could not write it.
        if (column.flags.is_generated and (changes_child or clears_child)) {
            const text = "a foreign key cannot change column \"{s}\", which is a generated column";
            return db.refuse("42601", column.name, text, .{column.name});
        }
        name.* = try gpa.dupe(u8, column.name);
        parent_name.* = try gpa.dupe(u8, parent.columns[to].name);
    }
    return .{
        .columns = columns,
        .parent = references.table,
        .parent_columns = parent_columns,
        .on_delete = references.on_delete,
        .on_update = references.on_update,
    };
}

fn primaryKey(gpa: Allocator, table: *const TableInfo) Allocator.Error!?[]const []const u8 {
    for (table.columns) |column| {
        if (column.flags.primary_key) return try gpa.dupe([]const u8, &.{column.name});
    }
    for (table.table_constraints) |constraint| {
        if (constraint == .primary_key) return constraint.primary_key;
    }
    return null;
}

fn checkNames(db: *Database, table: *const TableInfo, names: []const []const u8) EngineError!void {
    for (names, 0..) |name, i| {
        if (table.columnIndex(name) == null) return db.noColumn(table.name, name);
        for (names[0..i]) |other| if (std.ascii.eqlIgnoreCase(name, other)) {
            const text = "column \"{s}\" appears twice in a foreign key";
            return db.fail(EngineError.InvalidForeignKey, name, text, .{name});
        };
    }
}

/// The places of columns in their table. None can be there twice.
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
    for (table.indexes) |index| {
        if (index.hasColumns(places) and Database.isUniqueIndex(table, index)) return index;
    }
    return null;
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
    key: ForeignKey,
    child: *const TableInfo,
    parent: *const TableInfo,
    /// The unique index of the parent.
    index: IndexInfo,
    /// The columns of the child, in the order in which `index` has those of the parent.
    places: []const u16,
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
        key: ForeignKey,
        child: *const TableInfo,
        parent: *const TableInfo,
    ) EngineError!Reference {
        const child_places = try placesOf(gpa, child, key.columns);
        const parent_places = try placesOf(gpa, parent, key.parent_columns);
        const index = uniqueIndex(parent, parent_places) orelse return EngineError.StorageError;
        const places = try gpa.alloc(u16, child_places.len);
        for (places, 0..) |*place, i| {
            const at = std.mem.findScalar(u16, parent_places, index.columnAt(i)) orelse
                return EngineError.StorageError;
            place.* = child_places[at];
        }
        return .{
            .key = key,
            .child = child,
            .parent = parent,
            .index = index,
            .places = places,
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
            if (index.state != .valid or !index.hasRowEntries()) continue;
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
    /// names none.
    pub fn keyOfChild(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        row: []const Value,
    ) EngineError!?[]const u8 {
        const values = try gpa.alloc(Value, self.places.len);
        for (values, self.places, 0..) |*value, place, i| {
            value.* = row[place];
            if (value.* == .null_value) return null;
            const column = &self.parent.columns[self.index.columnAt(i)];
            if (isSameType(&self.child.columns[place], column)) continue;
            // Without the length or the scale of the column, which could change the value.
            const target: cast.Target = .{ .column_type = column.column_type };
            value.* = cast.cast(gpa, value.*, target, .assignment) catch |err|
                return engine.evalError(err);
        }
        return table_index.keyOf(gpa, db.pages, values, values.len) catch |err|
            return Database.rowWriteError(err);
    }

    /// The key by which rows of the child name a row of the parent. Null if none can.
    pub fn keyOfParent(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        row: []const Value,
    ) EngineError!?[]const u8 {
        const values = try gpa.alloc(Value, self.places.len);
        for (values, 0..) |*value, i| {
            value.* = row[self.index.columnAt(i)];
            if (value.* == .null_value) return null;
        }
        return table_index.keyOf(gpa, db.pages, values, values.len) catch |err|
            return Database.rowWriteError(err);
    }

    pub fn hasParent(self: *const Reference, db: *Database, key: []const u8) EngineError!bool {
        const root = self.index.root_page_id;
        const found = table_index.findRow(db.allocator, db.pages, root, key) catch |err|
            return Database.rowWriteError(err);
        db.allocator.free(found orelse return false);
        return true;
    }

    /// Refuse a row of the child that names a row which is not there.
    pub fn check(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        row: []const Value,
    ) EngineError!void {
        const key = try self.keyOfChild(db, gpa, row) orelse return;
        if (!try self.hasParent(db, key)) return self.noParent(db, gpa, row);
    }

    /// The error for a row of the child.
    pub fn noParent(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        row: []const Value,
    ) EngineError {
        const values = try gpa.alloc(Value, self.places.len);
        for (values, self.places) |*value, place| value.* = row[place];
        const text = "foreign key of \"{s}\": \"{s}\" has no row with {f}";
        const args = .{ self.child.name, self.parent.name, try self.keyText(gpa, values) };
        return db.fail(EngineError.ForeignKeyViolation, "", text, args);
    }

    /// The error for a row of the parent that has to stay.
    pub fn isNamed(
        self: *const Reference,
        db: *Database,
        gpa: Allocator,
        row: []const Value,
    ) EngineError {
        const values = try gpa.alloc(Value, self.places.len);
        for (values, 0..) |*value, i| value.* = row[self.index.columnAt(i)];
        const text = "foreign key of \"{s}\": it still names the row of \"{s}\" with {f}";
        const args = .{ self.child.name, self.parent.name, try self.keyText(gpa, values) };
        return db.fail(EngineError.ForeignKeyViolation, "", text, args);
    }

    fn keyText(
        self: *const Reference,
        gpa: Allocator,
        values: []const Value,
    ) Allocator.Error!engine.KeyText {
        const names = try gpa.alloc([]const u8, values.len);
        for (names, 0..) |*name, i| name.* = self.parent.columns[self.index.columnAt(i)].name;
        return .init(gpa, names, values);
    }
};

// ── Changes of tables ──

/// The foreign keys that ALTER TABLE gives to a table with rows.
pub const Added = struct {
    keys: []const ForeignKey,
    references: []const Reference,
    /// Those that are not the table itself.
    parents: []const TableInfo,

    /// `gpa` is an arena. `child` has to live as long as the result.
    pub fn init(
        db: *Database,
        gpa: Allocator,
        child: *const TableInfo,
        keys: []const ForeignKey,
    ) EngineError!Added {
        const references = try gpa.alloc(Reference, keys.len);
        const parents = try gpa.alloc(TableInfo, keys.len);
        var parent_count: usize = 0;
        errdefer for (parents[0..parent_count]) |*parent| parent.deinit(db.allocator);
        for (references, keys) |*reference, key| {
            const parent = if (std.mem.eql(u8, key.parent, child.name)) child else other: {
                const parent = &parents[parent_count];
                parent.* = db.catalog.getTable(key.parent) catch |err|
                    return Database.catalogError(err);
                parent_count += 1;
                break :other parent;
            };
            reference.* = try .init(gpa, key, child, parent);
        }
        return .{ .keys = keys, .references = references, .parents = parents[0..parent_count] };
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
            if (reference.index.root_page_id == 0) continue;
            try reference.check(db, gpa, row);
        }
    }
};

/// Store new foreign keys. The rows of the table have to follow them already.
pub fn add(
    db: *Database,
    gpa: Allocator,
    table_name: []const u8,
    keys: []const ForeignKey,
) EngineError!void {
    if (keys.len == 0) return;
    const constraints = try gpa.alloc(TableConstraintInfo, keys.len);
    for (constraints, keys) |*constraint, key| constraint.* = .{ .foreign_key = key };
    try changeTable(db, gpa, table_name, AddConstraints{ .constraints = constraints });
    for (keys) |key| try changeTable(db, gpa, key.parent, AddChild{ .name = table_name });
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
    constraints: []const TableConstraintInfo,

    fn apply(self: AddConstraints, gpa: Allocator, table: *TableInfo) Allocator.Error!void {
        const old = table.table_constraints;
        table.table_constraints =
            try std.mem.concat(gpa, TableConstraintInfo, &.{ old, self.constraints });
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
        const constraints = try gpa.dupe(TableConstraintInfo, table.table_constraints);
        for (constraints) |*constraint| {
            if (constraint.* != .foreign_key) continue;
            const key = &constraint.foreign_key;
            if (std.mem.eql(u8, key.parent, self.old)) key.parent = self.new;
        }
        table.children = children;
        table.table_constraints = constraints;
    }
};

/// Gives a column of `parent` another name in the foreign keys that name it.
const RenameColumn = struct {
    parent: []const u8,
    old: []const u8,
    new: []const u8,

    fn apply(self: RenameColumn, gpa: Allocator, table: *TableInfo) Allocator.Error!void {
        const constraints = try gpa.dupe(TableConstraintInfo, table.table_constraints);
        for (constraints) |*constraint| {
            if (constraint.* != .foreign_key) continue;
            const key = &constraint.foreign_key;
            if (!std.mem.eql(u8, key.parent, self.parent)) continue;
            key.parent_columns =
                try Database.renameInNames(gpa, key.parent_columns, self.old, self.new);
        }
        table.table_constraints = constraints;
    }
};

fn hasTable(names: []const []const u8, wanted: []const u8) bool {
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
    for (table.table_constraints) |constraint| {
        if (constraint == .foreign_key) try names.append(gpa, constraint.foreign_key.parent);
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

    fn next(self: *Naming) EngineError!?*const ForeignKey {
        while (true) {
            if (self.child) |*child| {
                while (self.constraint < child.table_constraints.len) {
                    const constraint = &child.table_constraints[self.constraint];
                    self.constraint += 1;
                    if (constraint.* != .foreign_key) continue;
                    const key = &constraint.foreign_key;
                    if (std.mem.eql(u8, key.parent, self.parent.name)) return key;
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

/// Refuse to drop a table while another one names it. `name` is the one in the statement.
pub fn checkDrop(db: *Database, name: []const u8, table: *const TableInfo) EngineError!void {
    var naming: Naming = .{ .db = db, .parent = table };
    defer naming.close();
    while (try naming.next()) |_| {
        const child = naming.child.?.name;
        if (std.mem.eql(u8, child, table.name)) continue;
        return isNeeded(db, name, "table", name, child);
    }
}

fn isNeeded(
    db: *Database,
    part: []const u8,
    comptime kind: []const u8,
    name: []const u8,
    child: []const u8,
) EngineError {
    const text = "a foreign key of \"{s}\" needs the " ++ kind ++ " \"{s}\"";
    return db.fail(EngineError.DependentObjects, part, text, .{ child, name });
}

/// Tell the parents of a table that only the foreign keys in `rest` are left.
pub fn forget(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    rest: []const TableConstraintInfo,
) EngineError!void {
    var kept: std.ArrayList([]const u8) = .empty;
    for (rest) |constraint| {
        if (constraint == .foreign_key) try kept.append(gpa, constraint.foreign_key.parent);
    }
    for (table.table_constraints) |constraint| {
        if (constraint != .foreign_key) continue;
        const parent = constraint.foreign_key.parent;
        if (hasTable(kept.items, parent)) continue;
        try kept.append(gpa, parent);
        const found = try openTable(db, parent) orelse continue;
        found.deinit(db.allocator);
        try changeTable(db, gpa, parent, RemoveChild{ .name = table.name });
    }
}

/// Refuse to remove all rows of tables that others name. As in PostgreSQL, those have to be among
/// the tables, whatever their rows are.
pub fn checkTruncate(db: *Database, names: []const []const u8) EngineError!void {
    for (names) |name| {
        const table = try db.openTable(name);
        defer table.deinit(db.allocator);
        for (table.children) |child| {
            if (hasTable(names, child)) continue;
            const text = "a foreign key of \"{s}\" names rows of \"{s}\", TRUNCATE both together";
            return db.failAs("0A000", EngineError.DependentObjects, name, text, .{ child, name });
        }
    }
}

/// Refuse to drop a column that a foreign key names.
pub fn checkDropColumn(
    db: *Database,
    table: *const TableInfo,
    column: []const u8,
) EngineError!void {
    var naming: Naming = .{ .db = db, .parent = table };
    defer naming.close();
    while (try naming.next()) |key| {
        if (!Database.hasName(key.parent_columns, column)) continue;
        return isNeeded(db, column, "column", column, naming.child.?.name);
    }
}

/// Refuse to drop an index if a foreign key finds its rows by it. `rest` is the table without it.
pub fn checkDropIndex(
    db: *Database,
    gpa: Allocator,
    rest: *const TableInfo,
    index_name: []const u8,
) EngineError!void {
    var naming: Naming = .{ .db = db, .parent = rest };
    defer naming.close();
    while (try naming.next()) |key| {
        const places = try placesOf(gpa, rest, key.parent_columns);
        if (uniqueIndex(rest, places) != null) continue;
        return isNeeded(db, index_name, "index", index_name, naming.child.?.name);
    }
}

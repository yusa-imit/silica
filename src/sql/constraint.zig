//! The constraints of a table. Each has a name: the one of the statement, or one that is made of
//! the table and its columns as in PostgreSQL, such as `orders_pkey`, `orders_number_key`,
//! `orders_total_check` and `orders_customer_id_fkey`. The index behind a PRIMARY KEY or a UNIQUE
//! has the name of its constraint.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const catalog = @import("catalog.zig");
const Catalog = catalog.Catalog;
const ColumnInfo = catalog.ColumnInfo;
const column_names = @import("column_names.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const exclusion = @import("exclusion.zig");
const foreign_key = @import("foreign_key.zig");
const IndexInfo = catalog.IndexInfo;
const index_build = @import("index_build.zig");
const index_rule = @import("index_rule.zig");
const notice = @import("notice.zig");
const partition_define = @import("partition_define.zig");
const relation = @import("relation.zig");
const schema = @import("schema.zig");
const system_catalog = @import("system_catalog.zig");
const table_record = @import("table_record.zig");
const table_rules = @import("table_rules.zig");
const TableInfo = catalog.TableInfo;

/// As long as a name can be in PostgreSQL.
const made_name_max = 63;

pub const Constraint = struct {
    /// Empty only until `giveNames` has run.
    name: []const u8 = "",
    rule: Rule,
    flags: ast.ConstraintFlags = .{},
    /// What its index is to have, up to when that is made. Later the index itself says it.
    index: ast.KeyIndex = .{},

    pub const Rule = union(enum) {
        primary_key: []const []const u8,
        unique: []const []const u8,
        /// The condition as SQL.
        check: []const u8,
        foreign_key: ForeignKey,
        /// The operators of the columns of its index, see `exclusion.zig`.
        exclusion: []const []const u8,
    };

    /// The columns whose values may be in one row only.
    pub fn keyColumns(self: *const Constraint) ?[]const []const u8 {
        return switch (self.rule) {
            .primary_key, .unique => |names| names,
            .check, .foreign_key, .exclusion => null,
        };
    }

    /// Whether it has an index with its name.
    pub fn hasIndex(self: *const Constraint) bool {
        return self.keyColumns() != null or self.rule == .exclusion;
    }

    pub fn dupe(self: *const Constraint, gpa: Allocator) Allocator.Error!Constraint {
        const name = try gpa.dupe(u8, self.name);
        errdefer gpa.free(name);
        return .{ .name = name, .flags = self.flags, .rule = switch (self.rule) {
            .primary_key => |names| .{ .primary_key = try dupeNames(gpa, names) },
            .unique => |names| .{ .unique = try dupeNames(gpa, names) },
            .check => |sql| .{ .check = try gpa.dupe(u8, sql) },
            .foreign_key => |*key| .{ .foreign_key = try key.dupe(gpa) },
            .exclusion => |signs| .{ .exclusion = try dupeNames(gpa, signs) },
        } };
    }

    pub fn deinit(self: *const Constraint, gpa: Allocator) void {
        gpa.free(self.name);
        switch (self.rule) {
            .primary_key, .unique, .exclusion => |names| freeNames(gpa, names),
            .check => |sql| gpa.free(sql),
            .foreign_key => |*key| key.deinit(gpa),
        }
    }
};

/// The columns of a row that name a row of the table `parent`.
pub const ForeignKey = struct {
    columns: []const []const u8,
    parent: []const u8,
    /// Those that hold the values of `columns`, in the same order. They have a unique index.
    parent_columns: []const []const u8,
    /// Either all of `columns` are NULL or none.
    is_full: bool = false,
    on_delete: ast.ForeignKeyAction,
    on_update: ast.ForeignKeyAction,
    /// The ones of `columns` that `on_delete` sets to NULL or to their defaults. Empty for all.
    cleared_columns: []const []const u8 = &.{},

    fn dupe(self: *const ForeignKey, gpa: Allocator) Allocator.Error!ForeignKey {
        const columns = try dupeNames(gpa, self.columns);
        errdefer freeNames(gpa, columns);
        const parent = try gpa.dupe(u8, self.parent);
        errdefer gpa.free(parent);
        const parent_columns = try dupeNames(gpa, self.parent_columns);
        errdefer freeNames(gpa, parent_columns);
        return .{
            .columns = columns,
            .parent = parent,
            .parent_columns = parent_columns,
            .is_full = self.is_full,
            .on_delete = self.on_delete,
            .on_update = self.on_update,
            .cleared_columns = try dupeNames(gpa, self.cleared_columns),
        };
    }

    fn deinit(self: *const ForeignKey, gpa: Allocator) void {
        freeNames(gpa, self.columns);
        gpa.free(self.parent);
        freeNames(gpa, self.parent_columns);
        freeNames(gpa, self.cleared_columns);
    }
};

fn dupeNames(gpa: Allocator, names: []const []const u8) Allocator.Error![]const []const u8 {
    var copies: std.ArrayList([]const u8) = try .initCapacity(gpa, names.len);
    errdefer {
        for (copies.items) |name| gpa.free(name);
        copies.deinit(gpa);
    }
    for (names) |name| copies.appendAssumeCapacity(try gpa.dupe(u8, name));
    return copies.toOwnedSlice(gpa);
}

pub fn freeNames(gpa: Allocator, names: []const []const u8) void {
    for (names) |name| gpa.free(name);
    gpa.free(names);
}

// ── What a statement describes ──

/// The constraints in the order of the statement, without the foreign keys (`foreign_key.zig`).
pub const List = struct {
    arena: Allocator,
    items: std.ArrayList(Constraint) = .empty,

    pub fn ofTable(arena: Allocator, stmt: *const ast.CreateTableStmt) Allocator.Error!List {
        var list: List = .{ .arena = arena };
        for (stmt.columns) |*definition| try list.addColumn(definition);
        for (stmt.table_constraints) |*definition| try list.addRule(definition);
        return list;
    }

    pub fn addColumn(self: *List, definition: *const ast.ColumnDef) Allocator.Error!void {
        for (definition.constraints) |constraint| {
            const columns = &.{definition.name};
            const rule: Constraint.Rule = switch (constraint.rule) {
                .primary_key => .{ .primary_key = try self.arena.dupe([]const u8, columns) },
                .unique => .{ .unique = try self.arena.dupe([]const u8, columns) },
                .check => |check| .{ .check = check.sql },
                .not_null, .default, .foreign_key => continue,
            };
            try self.add(.{
                .name = constraint.name orelse "",
                .rule = rule,
                .flags = constraint.flags,
                .index = if (constraint.rule == .unique) constraint.rule.unique else .{},
            });
        }
    }

    fn addRule(self: *List, definition: *const ast.TableConstraint) Allocator.Error!void {
        const rule: Constraint.Rule = switch (definition.rule) {
            .primary_key => |key| .{ .primary_key = key.columns },
            .unique => |key| .{ .unique = key.columns },
            .check => |check| .{ .check = check.sql },
            .foreign_key, .exclusion => return,
        };
        try self.add(.{
            .name = definition.name orelse "",
            .rule = rule,
            .flags = definition.flags,
            .index = switch (definition.rule) {
                .primary_key, .unique => |key| key.index,
                else => .{},
            },
        });
    }

    /// A UNIQUE with the columns of another key says nothing new. As in PostgreSQL, one of the two
    /// is left: the PRIMARY KEY if there is one, with the first of the names. Both stay if only one
    /// is DEFERRABLE, or if their indexes differ.
    fn add(self: *List, new: Constraint) Allocator.Error!void {
        if (new.keyColumns()) |names| for (self.items.items) |*old| {
            const old_names = old.keyColumns() orelse continue;
            if (old.flags != new.flags) continue;
            if (old.index.are_nulls_equal != new.index.are_nulls_equal) continue;
            if (!areEqual(old_names, names)) continue;
            if (!areEqual(old.index.included_columns, new.index.included_columns)) continue;
            return merge(old, new);
        };
        try self.items.append(self.arena, new);
    }

    fn areEqual(old: []const []const u8, new: []const []const u8) bool {
        if (old.len != new.len) return false;
        for (old, new) |a, b| if (!std.ascii.eqlIgnoreCase(a, b)) return false;
        return true;
    }

    /// As `add`, for a constraint of an old record, where one index served all keys that have the
    /// same columns, in whatever order.
    pub fn addOld(self: *List, rule: Constraint.Rule) Allocator.Error!void {
        const new: Constraint = .{ .rule = rule };
        if (new.keyColumns()) |names| for (self.items.items) |*old| {
            const old_names = old.keyColumns() orelse continue;
            if (old_names.len != names.len) continue;
            for (names) |name| {
                if (!column_names.has(old_names, name)) break;
            } else return merge(old, new);
        };
        try self.items.append(self.arena, new);
    }

    fn merge(old: *Constraint, new: Constraint) void {
        const is_better = new.rule == .primary_key;
        if (old.name.len == 0 or (is_better and new.name.len > 0)) old.name = new.name;
        if (is_better) old.rule = new.rule;
    }
};

/// The index that a PRIMARY KEY or a UNIQUE needs, without its pages. Null for the others.
pub fn indexOf(
    arena: Allocator,
    table: *const TableInfo,
    constraint: *const Constraint,
) error{ OutOfMemory, ColumnNotFound }!?IndexInfo {
    const names = constraint.keyColumns() orelse return null;
    const places = try arena.alloc(u16, names.len);
    for (places, names) |*place, name| {
        place.* = table.columnIndex(name) orelse return error.ColumnNotFound;
    }
    return .{
        .index_name = try schema.beside(arena, table.name, constraint.name),
        .column_name = table.columns[places[0]].name,
        .column_index = places[0],
        .other_columns = places[1..],
        .root_page_id = 0,
        .included_columns = constraint.index.included_columns,
        .is_unique = true,
        .are_nulls_equal = constraint.index.are_nulls_equal,
    };
}

// ── Names ──

/// Names the constraints of `new` that have no name yet. `table` has the columns that they name,
/// and the constraints that are there. `others` is null if the names of other tables do not matter.
/// Those in other schemas never do.
pub fn giveNames(
    arena: Allocator,
    others: ?*Catalog,
    table: *const TableInfo,
    new: []Constraint,
) !void {
    var taken: std.StringHashMapUnmanaged(void) = .empty;
    for (new) |*constraint| {
        if (constraint.name.len > 0) continue;
        if (taken.size == 0) {
            if (others) |tables| {
                try collectNames(arena, tables, schema.split(table.name).schema, &taken);
            }
            for (table.constraints) |*old| try taken.put(arena, old.name, {});
            for (table.indexes) |*index| {
                try taken.put(arena, schema.ownName(index.index_name), {});
            }
            for (new) |*other| try taken.put(arena, other.name, {});
        }
        var number: usize = 0;
        constraint.name = while (true) : (number += 1) {
            const name = try madeName(arena, table, constraint, number);
            if (!taken.contains(name)) break name;
        };
        try taken.put(arena, constraint.name, {});
    }
}

/// The names of all tables, views and sequences of a schema, and of their indexes and constraints.
fn collectNames(
    arena: Allocator,
    tables: *Catalog,
    wanted: []const u8,
    names: *std.StringHashMapUnmanaged(void),
) !void {
    for ([_]Catalog.EntryKind{ .view, .sequence }) |kind| {
        for (try tables.listEntries(arena, kind)) |entry| {
            const name = schema.split(entry.name);
            if (name.isIn(wanted)) try names.put(arena, name.own, {});
        }
    }
    for (try tables.listEntries(arena, .table)) |entry| {
        const name = schema.split(entry.name);
        if (!name.isIn(wanted)) continue;
        try names.put(arena, name.own, {});
        // A damaged table has no names to keep.
        const table = table_record.read(arena, entry.name, entry.value) catch |err|
            if (err == error.OutOfMemory) return err else continue;
        for (table.constraints) |*constraint| try names.put(arena, constraint.name, {});
        for (table.indexes) |*index| {
            try names.put(arena, schema.ownName(index.index_name), {});
        }
    }
}

/// The name of a constraint that has none, as PostgreSQL makes it. `number` is behind it if
/// something has the name already.
pub fn madeName(
    arena: Allocator,
    table: *const TableInfo,
    constraint: *const Constraint,
    number: usize,
) Allocator.Error![]const u8 {
    const rule = &constraint.rule;
    const only: [1][]const u8 = .{if (rule.* == .check) onlyColumn(table, rule.check) else ""};
    const columns: []const []const u8 = switch (rule.*) {
        .primary_key => &.{},
        .unique => |names| try indexNames(arena, names, table.keyIndexOf(constraint)),
        .check => if (only[0].len > 0) &only else &.{},
        .foreign_key => |*key| key.columns,
        .exclusion => &.{}, // It gets its name with its index.
    };
    const label = switch (rule.*) {
        .primary_key => "pkey",
        .unique => "key",
        .check => "check",
        .foreign_key => "fkey",
        .exclusion => "excl",
    };
    const middle = try std.mem.join(arena, "_", columns);
    return joinedName(arena, schema.ownName(table.name), middle, label, number);
}

/// What the columns of the index of a key are called, each only once.
fn indexNames(
    arena: Allocator,
    keys: []const []const u8,
    index: ast.KeyIndex,
) Allocator.Error![]const []const u8 {
    if (index.included_columns.len == 0) return keys;
    var names: std.ArrayList([]const u8) = .empty;
    try names.appendSlice(arena, keys);
    for (index.included_columns) |name| {
        try names.append(arena, try index_rule.uniqueName(arena, names.items, name));
    }
    return names.items;
}

/// `first_middle_label`, or `first_label` if `middle` is empty.
pub fn joinedName(
    arena: Allocator,
    first: []const u8,
    middle: []const u8,
    label: []const u8,
    number: usize,
) Allocator.Error![]const u8 {
    const suffix = if (number == 0)
        label
    else
        try std.fmt.allocPrint(arena, "{s}{d}", .{ label, number });

    // Both parts end early if there is no room for them, the longer one first.
    var room: usize = made_name_max - suffix.len - 1;
    if (middle.len == 0) {
        return std.fmt.allocPrint(arena, "{s}_{s}", .{ start(first, room), suffix });
    }
    room -= 1;
    var first_len = first.len;
    var middle_len = middle.len;
    if (first_len + middle_len > room) {
        const half = room / 2;
        if (middle_len <= half) {
            first_len = room - middle_len;
        } else if (first_len <= room - half) {
            middle_len = room - first_len;
        } else {
            first_len = half;
            middle_len = room - half;
        }
    }
    const parts = .{ start(first, first_len), start(middle, middle_len), suffix };
    return std.fmt.allocPrint(arena, "{s}_{s}_{s}", parts);
}

/// The first `len` bytes of a name, without a part of a character at the end.
fn start(name: []const u8, len: usize) []const u8 {
    if (name.len <= len) return name;
    var end = len;
    while (end > 0 and name[end] & 0xC0 == 0x80) end -= 1;
    return name[0..end];
}

/// The column that a condition reads, or an empty text if it reads none or more than one.
pub fn onlyColumn(table: *const TableInfo, sql: []const u8) []const u8 {
    var only: []const u8 = "";
    for (table.columns) |*column| {
        if (!column_names.isIn(sql, column.name)) continue;
        if (only.len > 0) return "";
        only = column.name;
    }
    return only;
}

/// Refuse a name that something else has. An index is a relation, as a table is.
pub fn checkName(
    db: *Database,
    table: *const TableInfo,
    name: []const u8,
    is_key: bool,
) EngineError!void {
    if (is_key and try isRelationBeside(db, table.name, name)) return db.tableExists(name);
    const has_name = table.findConstraint(name) != null or try hasTrigger(db, table.name, name);
    if (has_name) return exists(db, table.name, name);
}

/// Whether the table has a constraint trigger with the name.
fn hasTrigger(db: *Database, table: []const u8, name: []const u8) EngineError!bool {
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const trigger = db.catalog.findTrigger(arena.allocator(), table, name) catch |err|
        return Database.catalogError(err);
    return if (trigger) |own| own.constraint != null else false;
}

pub fn exists(db: *Database, table: []const u8, name: []const u8) EngineError {
    const text = "constraint \"{s}\" for relation \"{s}\" already exists";
    return db.refuse("42710", name, text, .{ name, schema.ownName(table) });
}

/// Whether a table, a view, an index or a sequence has the name, or a table of the system.
pub fn isRelation(db: *Database, name: []const u8) EngineError!bool {
    return system_catalog.has(name) or try relation.kindOf(db, name) != null;
}

/// As `isRelation`, for a name in the schema of `other`.
fn isRelationBeside(db: *Database, other: []const u8, name: []const u8) EngineError!bool {
    const full = try schema.beside(db.allocator, other, name);
    defer if (full.ptr != name.ptr) db.allocator.free(full);
    return isRelation(db, full);
}

pub fn isTableOrIndex(db: *Database, name: []const u8) EngineError!bool {
    if (system_catalog.has(name)) return true;
    if (db.catalog.tableExists(name) catch |err| return Database.catalogError(err)) return true;
    if (db.catalog.viewExists(name) catch |err| return Database.catalogError(err)) return true;
    const found = try db.findNamedIndex(name) orelse return false;
    found.table.deinit(db.allocator);
    return true;
}

pub fn notFound(db: *Database, table: []const u8, name: []const u8) EngineError {
    const text = "constraint \"{s}\" of relation \"{s}\" does not exist";
    return db.refuse("42704", name, text, .{ name, schema.ownName(table) });
}

// ── ALTER TABLE ──

/// What a table has with one more column.
pub const WithColumn = struct {
    /// The constraints behind the new column.
    new: []const Constraint,
    constraints: []const Constraint,
    /// Those of `new` have no pages yet.
    indexes: []const IndexInfo,
};

/// `table` has the new column already, but not its constraints. The foreign keys are not among them
/// (`foreign_key.zig`).
pub fn ofNewColumn(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    definition: *const ast.ColumnDef,
) EngineError!WithColumn {
    for (definition.constraints) |constraint| {
        const is_key = constraint.rule == .primary_key or constraint.rule == .unique;
        if (constraint.name) |name| try checkName(db, table, name, is_key);
        if (constraint.rule == .primary_key and table.primaryKey() != null) {
            return table_rules.hasPrimaryKey(db, table.name);
        }
    }
    var list: List = .{ .arena = gpa };
    try list.addColumn(definition);
    const new = list.items.items;
    giveNames(gpa, &db.catalog, table, new) catch |err| return Database.catalogError(err);
    var indexes: std.ArrayList(IndexInfo) = .empty;
    try indexes.appendSlice(gpa, table.indexes);
    for (new) |*constraint| {
        const index = indexOf(gpa, table, constraint) catch |err|
            return Database.catalogError(err);
        if (index) |planned| try indexes.append(gpa, planned);
    }
    return .{
        .new = new,
        .constraints = try std.mem.concat(gpa, Constraint, &.{ table.constraints, new }),
        .indexes = indexes.items,
    };
}

/// The rows that are there have to fulfil a new constraint. The partitions of the table get the
/// index of a key too.
pub fn add(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    definition: *const ast.TableConstraint,
) EngineError!void {
    try addAlone(db, arena, table, definition);
    if (!table.isPartitioned()) return;
    const altered = try db.openTable(table.name);
    defer altered.deinit(db.allocator);
    for (altered.indexes[table.indexes.len..]) |*index| {
        try partition_define.spreadIndex(db, arena, table.name, index.index_name);
    }
}

pub fn addAlone(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    definition: *const ast.TableConstraint,
) EngineError!void {
    if (definition.rule == .exclusion) return exclusion.add(db, arena, table, definition);
    const gpa = arena.allocator();
    if (definition.name) |name| {
        const is_key = definition.rule == .primary_key or definition.rule == .unique;
        try checkName(db, table, name, is_key);
    }
    const name = definition.name orelse "";
    if (definition.rule == .foreign_key) {
        const key = definition.rule.foreign_key;
        return foreign_key.addToTable(db, gpa, table, name, key, definition.flags);
    }
    var list: List = .{ .arena = gpa };
    try list.addRule(definition);
    const new = list.items.items;
    assert(new.len == 1);
    giveNames(gpa, &db.catalog, table, new) catch |err| return Database.catalogError(err);

    var altered = table.*;
    altered.constraints = try std.mem.concat(gpa, Constraint, &.{ table.constraints, new });
    switch (new[0].rule) {
        .primary_key => |names| {
            if (table.primaryKey() != null) return table_rules.hasPrimaryKey(db, table.name);
            try table_rules.checkKey(db, table, &definition.rule.primary_key);
            altered.columns = try withoutNull(db, gpa, table, names);
        },
        .unique => try table_rules.checkKey(db, table, &definition.rule.unique),
        .check => |sql| if (definition.flags.is_not_valid)
            try table_rules.checkCondition(db, arena, table, sql)
        else
            try checkRows(db, arena, table, new[0].name, sql),
        .foreign_key, .exclusion => unreachable, // SAFETY: they have other ways, see above.
    }
    const planned = indexOf(gpa, table, &new[0]) catch |err|
        return Database.catalogError(err);
    if (planned) |without_pages| {
        var index = without_pages;
        if (table.isPartitioned()) {
            try partition_define.checkUnique(db, &altered, &index);
        } else {
            index = try db.emptyIndex(index);
            try index_build.fill(db, &altered, &index, .refuse_duplicates);
        }
        altered.indexes = try std.mem.concat(gpa, IndexInfo, &.{ table.indexes, &.{index} });
    }
    db.catalog.replaceTable(&altered) catch |err| return Database.catalogError(err);
}

/// `ADD CONSTRAINT name UNIQUE USING INDEX index`. The index is there already, and gets the name of
/// its constraint.
pub fn addToIndex(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    key: *const ast.KeyOfIndex,
) EngineError!void {
    const gpa = arena.allocator();
    const place = try placeOfIndex(db, table, key.index);
    const indexes = try gpa.dupe(IndexInfo, table.indexes);
    const index = &indexes[place];
    try checkIndex(db, table, index);
    const own_name = schema.ownName(index.index_name);
    const name = key.name orelse own_name;
    const is_renamed = !std.mem.eql(u8, name, own_name);
    if (key.is_primary and table.primaryKey() != null) {
        return table_rules.hasPrimaryKey(db, table.name);
    }
    if (is_renamed) {
        const text = "ALTER TABLE / ADD CONSTRAINT USING INDEX will rename index " ++
            "\"{s}\" to \"{s}\"";
        try notice.tell(db, text, .{ own_name, name });
    }
    try checkName(db, table, name, is_renamed);

    const names = try gpa.alloc([]const u8, 1 + index.other_columns.len);
    names[0] = table.columns[index.column_index].name;
    for (names[1..], index.other_columns) |*column, other| column.* = table.columns[other].name;
    var altered = table.*;
    if (key.is_primary) altered.columns = try withoutNull(db, gpa, table, names);
    if (is_renamed) {
        const full = try schema.beside(gpa, table.name, name);
        db.catalog.moveComment(index.index_name, full) catch |err|
            return Database.catalogError(err);
        index.index_name = full;
    }
    const new: Constraint = .{
        .name = name,
        .flags = key.flags,
        .rule = if (key.is_primary) .{ .primary_key = names } else .{ .unique = names },
    };
    altered.indexes = indexes;
    altered.constraints = try std.mem.concat(gpa, Constraint, &.{ table.constraints, &.{new} });
    db.catalog.replaceTable(&altered) catch |err| return Database.catalogError(err);
}

/// The place of an index among those of its table.
fn placeOfIndex(db: *Database, table: *const TableInfo, name: []const u8) EngineError!usize {
    for (table.indexes, 0..) |*index, place| {
        if (table.isNamedLike(index, name)) return place;
    }
    const full = try schema.beside(db.allocator, table.name, name);
    defer if (full.ptr != name.ptr) db.allocator.free(full);
    if (try relation.kindOf(db, full) == .index) {
        const text = "index \"{s}\" does not belong to table \"{s}\"";
        return db.refuse("55000", name, text, .{ name, schema.ownName(table.name) });
    }
    return db.refuse("42704", name, "index \"{s}\" does not exist", .{name});
}

/// Whether a constraint can have an index that CREATE INDEX has made.
fn checkIndex(db: *Database, table: *const TableInfo, index: *const IndexInfo) EngineError!void {
    const name = schema.ownName(index.index_name);
    const why = "Cannot create a primary key or unique constraint using such an index.";
    if (table.constraintOf(index) != null) {
        const text = "index \"{s}\" is already associated with a constraint";
        return db.refuse("55000", name, text, .{name});
    }
    if (!index.is_unique) {
        const err = db.refuse("42809", name, "\"{s}\" is not a unique index", .{name});
        db.detail.explain(why, .{});
        return err;
    }
    if (index.expressions.len > 0) {
        const err = db.refuse("42809", name, "index \"{s}\" contains expressions", .{name});
        db.detail.explain(why, .{});
        return err;
    }
    if (index.condition.len > 0) {
        const err = db.refuse("42809", name, "\"{s}\" is a partial index", .{name});
        db.detail.explain(why, .{});
        return err;
    }
    for (index.orders, 1..) |order, number| if (order != IndexInfo.Order{}) {
        const text = "index \"{s}\" column number {d} does not have default sorting behavior";
        const err = db.refuse("42809", name, text, .{ name, number });
        db.detail.explain(why, .{});
        return err;
    };
}

/// The columns of a table, with NOT NULL for those of a new PRIMARY KEY.
fn withoutNull(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    names: []const []const u8,
) EngineError![]const ColumnInfo {
    const columns = try gpa.dupe(ColumnInfo, table.columns);
    for (names) |name| {
        const place = table.columnIndex(name) orelse return db.noColumn(table.name, name);
        if (columns[place].flags.not_null) continue;
        try db.checkNoNull(table, place);
        columns[place].flags.not_null = true;
    }
    return columns;
}

fn checkRows(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    name: []const u8,
    sql: []const u8,
) EngineError!void {
    try table_rules.checkCondition(db, arena, table, sql);
    const condition = try db.storedExpr(arena, table, &.{}, sql);
    const names = try arena.allocator().alloc([]const u8, table.columns.len);
    for (names, table.columns) |*column_name, *column| column_name.* = column.name;
    var scan: Database.RowScan = undefined;
    try scan.init(db, table);
    defer scan.deinit();
    while (try scan.next()) |stored| {
        const row = Database.borrowedRow(scan.scratch.allocator(), names, stored.values);
        if (try db.truthOf(scan.scratch.allocator(), condition, &row) != false) continue;
        return isBroken(db, table.name, name);
    }
}

/// The error for a row that was there before its table got a CHECK.
pub fn isBroken(db: *Database, table: []const u8, name: []const u8) EngineError {
    const text = "check constraint \"{s}\" of relation \"{s}\" is violated by some row";
    const args = .{ name, schema.ownName(table) };
    const err = db.fail(EngineError.CheckConstraintViolation, "", text, args);
    db.detail.about(.{ .table = table, .constraint = name });
    return err;
}

pub fn drop(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    part: *const ast.DroppedPart,
) EngineError!void {
    const name = part.name;
    const dropped = table.findConstraint(name) orelse {
        if (try hasTrigger(db, table.name, name)) {
            const own = schema.ownName(table.name);
            const text = "cannot drop constraint {s} on table {s} because trigger {s} on table " ++
                "{s} requires it";
            const err = db.refuse("2BP01", name, text, .{ name, own, name, own });
            db.detail.suggest("You can drop trigger {s} on table {s} instead.", .{ name, own });
            return err;
        }
        if (!part.if_exists) return notFound(db, table.name, name);
        const text = "constraint \"{s}\" of relation \"{s}\" does not exist";
        return notice.skip(db, "00000", text, .{ name, schema.ownName(table.name) });
    };
    var altered = table.*;
    var constraints: std.ArrayList(Constraint) = .empty;
    for (table.constraints) |*constraint| {
        if (constraint != dropped) try constraints.append(gpa, constraint.*);
    }
    altered.constraints = constraints.items;
    if (dropped.hasIndex()) {
        var indexes: std.ArrayList(IndexInfo) = .empty;
        for (table.indexes) |index| {
            if (!table.isNamedLike(&index, dropped.name)) try indexes.append(gpa, index);
        }
        altered.indexes = indexes.items;
        // The foreign keys that find their rows by the index.
        const others = try foreign_key.needing(db, gpa, &altered);
        if (others.len > 0 and !part.cascade) {
            const args = .{ name, table.name };
            const what = try std.fmt.allocPrint(gpa, "constraint {s} on table {s}", args);
            const index = try std.fmt.allocPrint(gpa, "index {s}", .{dropped.name});
            return relation.refusePart(db, gpa, name, what, index, others);
        }
        try tellAll(db, gpa, others);
        try dropAll(db, gpa, others);
        // One of them can be a constraint of this table.
        if (others.len > 0) {
            const again = try db.openTable(table.name);
            defer again.deinit(db.allocator);
            return drop(db, gpa, &again, &.{ .name = name, .if_exists = part.if_exists });
        }
    }
    db.catalog.replaceTable(&altered) catch |err| return Database.catalogError(err);
    try foreign_key.forget(db, gpa, table, altered.constraints);
}

/// Tells the user which foreign keys a CASCADE drops. Those of a partition go with its parent.
pub fn tellAll(db: *Database, gpa: Allocator, keys: []const foreign_key.Needing) EngineError!void {
    for (keys) |*key| {
        if (try foreign_key.isFromParent(db, key)) continue;
        const args = .{ key.constraint, schema.shown(key.table) };
        const what = try std.fmt.allocPrint(gpa, "constraint {s} on table {f}", args);
        try notice.tellCascade(db, what);
    }
}

/// Drops foreign keys, for a CASCADE.
pub fn dropAll(db: *Database, gpa: Allocator, keys: []const foreign_key.Needing) EngineError!void {
    for (keys) |key| {
        const child = try db.openTable(key.table);
        defer child.deinit(db.allocator);
        try drop(db, gpa, &child, &.{ .name = key.constraint });
    }
}

/// VALIDATE CONSTRAINT looks at the rows that NOT VALID has passed over.
pub fn validate(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    name: []const u8,
) EngineError!void {
    const constraint = table.findConstraint(name) orelse return notFound(db, table.name, name);
    if (constraint.hasIndex()) {
        const text = "constraint \"{s}\" of relation \"{s}\" is not a foreign key or check " ++
            "constraint";
        return db.refuse("42809", name, text, .{ name, schema.ownName(table.name) });
    }
    if (!constraint.flags.is_not_valid) return;
    var changed = constraint.*;
    changed.flags.is_not_valid = false;
    switch (constraint.rule) {
        .primary_key, .unique, .exclusion => unreachable, // SAFETY: they have an index.
        .check => |sql| try checkRows(db, arena, table, name, sql),
        .foreign_key => try foreign_key.checkRows(db, arena.allocator(), table, &.{changed}),
    }
    try replace(db, arena.allocator(), table, changed);
}

/// ALTER CONSTRAINT
pub fn alter(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    name: []const u8,
    flags: ast.ConstraintFlags,
) EngineError!void {
    const constraint = table.findConstraint(name) orelse other: {
        if (!try hasTrigger(db, table.name, name)) return notFound(db, table.name, name);
        break :other null;
    };
    if (constraint == null or constraint.?.rule != .foreign_key) {
        const text = "constraint \"{s}\" of relation \"{s}\" is not a foreign key constraint";
        return db.refuse("42809", name, text, .{ name, schema.ownName(table.name) });
    }
    var changed = constraint.?.*;
    changed.flags.is_deferrable = flags.is_deferrable;
    changed.flags.is_deferred = flags.is_deferred;
    try replace(db, gpa, table, changed);
}

/// Put a constraint in the place of the one with the same name.
fn replace(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    changed: Constraint,
) EngineError!void {
    const constraints = try gpa.dupe(Constraint, table.constraints);
    for (constraints) |*constraint| {
        if (std.mem.eql(u8, constraint.name, changed.name)) constraint.* = changed;
    }
    var altered = table.*;
    altered.constraints = constraints;
    db.catalog.replaceTable(&altered) catch |err| return Database.catalogError(err);
}

pub fn rename(
    db: *Database,
    gpa: Allocator,
    table: *const TableInfo,
    names: *const ast.NewName,
) EngineError!void {
    const old_name = names.old_name;
    const new_name = names.new_name;
    const renamed = table.findConstraint(old_name) orelse {
        if (!try hasTrigger(db, table.name, old_name)) return notFound(db, table.name, old_name);
        const text = "constraint \"{s}\" of relation \"{s}\" has its name from a trigger";
        const own = schema.ownName(table.name);
        const err = db.refuse("0A000", old_name, text, .{ old_name, own });
        db.detail.suggest("Use ALTER TRIGGER ... RENAME TO instead.", .{});
        return err;
    };
    try checkName(db, table, new_name, renamed.hasIndex());
    const constraints = try gpa.dupe(Constraint, table.constraints);
    for (constraints) |*constraint| {
        if (std.mem.eql(u8, constraint.name, old_name)) constraint.name = new_name;
    }
    const indexes = try gpa.dupe(IndexInfo, table.indexes);
    for (indexes) |*index| {
        if (!table.isNamedLike(index, old_name)) continue;
        const old_index_name = index.index_name;
        index.index_name = try schema.beside(gpa, table.name, new_name);
        db.catalog.moveComment(old_index_name, index.index_name) catch |err|
            return Database.catalogError(err);
        try partition_define.renameIndex(db, gpa, table.name, old_index_name, index.index_name);
    }
    var altered = table.*;
    altered.constraints = constraints;
    altered.indexes = indexes;
    db.catalog.moveDescription(
        &.{ .kind = .constraint, .owner = table.name, .name = old_name },
        &.{ .kind = .constraint, .owner = table.name, .name = new_name },
    ) catch |err| return Database.catalogError(err);
    db.catalog.replaceTable(&altered) catch |err| return Database.catalogError(err);
}
